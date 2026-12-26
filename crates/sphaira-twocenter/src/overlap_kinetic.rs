//! Two-center overlap (`S`) and kinetic (`T`) kernels and drivers
//! (`two-center-overlap-kinetic.md`).

use std::f64::consts::PI;
use std::sync::Arc;

use sphaira_atomdata::{
    BesselParams, SpeciesData, WaveNumberTable, radial_to_wavenumber, real_ylm_into,
    real_ylm_with_gradient_into, spherical_bessel_j,
};
use sphaira_blocks::{BlockMatrix, col_major_index};
use sphaira_comm::{PairId, Spin};
use sphaira_structure::{AtomPartition, OrbitalLayout, PairGraph, Structure};

use crate::derivative::spherical_bessel_j_derivative;
use crate::error::TwoCenterError;
use crate::gaunt::{RealGauntTable, two_center_phase};

#[cfg(test)]
pub(crate) mod tests;

/// Lower bound `k_min = 1e-6` bohr^-1 of the wave-number integration
/// (`two-center-overlap-kinetic.md`, "Numerical parameters" (b); `neutral-atom.md` §1.4).
pub const K_MIN_DEFAULT: f64 = 1e-6;

/// Distance threshold below which `τ` is treated as `τ = 0`
/// (`two-center-overlap-kinetic.md`, "Special cases", `τ = 0`).
pub const TAU_ZERO_THRESHOLD: f64 = 1e-10;

/// A 1D wave-number quadrature rule `(k_q, w_q)` with precomputed `w_q * k_q^2` and `w_q * k_q^4`.
#[derive(Clone, Debug)]
pub struct QuadratureGrid {
    /// Nodes `k_q` (bohr^-1).
    pub nodes: Vec<f64>,
    /// Quadrature weights `w_q`.
    pub weights: Vec<f64>,
    /// Precomputed `w_q * k_q^2`.
    pub w_k2: Vec<f64>,
    /// Precomputed `w_q * k_q^4`.
    pub w_k4: Vec<f64>,
}

impl QuadratureGrid {
    /// Builds a uniform trapezoidal rule on `[k_min, k_max]` with `n_intervals` equal intervals
    /// (`two-center-overlap-kinetic.md`, "Numerical parameters" (b)).
    ///
    /// # Errors
    ///
    /// [`TwoCenterError::InvalidParameter`] if `n_intervals == 0` or `k_min >= k_max`.
    pub fn uniform_trapezoid(
        k_min: f64,
        k_max: f64,
        n_intervals: usize,
    ) -> Result<Self, TwoCenterError> {
        if n_intervals == 0 || !k_min.is_finite() || !k_max.is_finite() || k_min >= k_max {
            return Err(TwoCenterError::InvalidParameter {
                detail: format!(
                    "invalid uniform k-grid: k_min={k_min}, k_max={k_max}, n_intervals={n_intervals}"
                ),
            });
        }
        let dk = (k_max - k_min) / (n_intervals as f64);
        let n = n_intervals + 1;
        let mut nodes = Vec::with_capacity(n);
        let mut weights = Vec::with_capacity(n);
        let mut w_k2 = Vec::with_capacity(n);
        let mut w_k4 = Vec::with_capacity(n);
        for j in 0..n {
            let k = k_min + dk * (j as f64);
            let w = if j == 0 || j == n_intervals {
                0.5 * dk
            } else {
                dk
            };
            let k2 = k * k;
            nodes.push(k);
            weights.push(w);
            w_k2.push(w * k2);
            w_k4.push(w * k2 * k2);
        }
        Ok(Self {
            nodes,
            weights,
            w_k2,
            w_k4,
        })
    }

    /// Builds a Gauss–Legendre quadrature grid on `[a, b]` using `tsci_specials::roots_legendre`
    /// (`shinaoka/sphaira-rs#13`; `neutral-atom.md` §1.4, §3.3, §8).
    ///
    /// # Errors
    ///
    /// [`TwoCenterError::InvalidParameter`] if `order == 0` or `a >= b`, or
    /// [`TwoCenterError::Quadrature`] if `roots_legendre` fails.
    pub fn gauss_legendre(a: f64, b: f64, order: usize) -> Result<Self, TwoCenterError> {
        if order == 0 || !a.is_finite() || !b.is_finite() || a >= b {
            return Err(TwoCenterError::InvalidParameter {
                detail: format!("invalid Gauss-Legendre interval [{a}, {b}] with order {order}"),
            });
        }
        let rule =
            tsci_specials::roots_legendre(order).map_err(|e| TwoCenterError::Quadrature {
                detail: format!("roots_legendre({order}) failed: {e}"),
            })?;
        let half = 0.5 * (b - a);
        let mid = 0.5 * (a + b);
        let mut nodes = Vec::with_capacity(order);
        let mut weights = Vec::with_capacity(order);
        let mut w_k2 = Vec::with_capacity(order);
        let mut w_k4 = Vec::with_capacity(order);
        for (&t, &wt) in rule.nodes().iter().zip(rule.weights()) {
            let k = mid + half * t;
            let w = half * wt;
            let k2 = k * k;
            nodes.push(k);
            weights.push(w);
            w_k2.push(w * k2);
            w_k4.push(w * k2 * k2);
        }
        Ok(Self {
            nodes,
            weights,
            w_k2,
            w_k4,
        })
    }

    /// Number of quadrature points.
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    /// Returns `true` if the grid has zero points.
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }
}

/// One radial shell's angular momentum `l` and spherical Bessel transform `R~(k_q)` evaluated on
/// a [`QuadratureGrid`].
#[derive(Clone, Debug)]
pub struct ShellWaveTable {
    /// Angular momentum `l`.
    pub l: usize,
    /// `R~(k_q)` at each node of the associated [`QuadratureGrid`].
    pub values: Vec<f64>,
}

impl ShellWaveTable {
    /// Evaluates a [`WaveNumberTable`] on `grid.nodes`.
    pub fn from_wavenumber_table(table: &WaveNumberTable, grid: &QuadratureGrid) -> Self {
        let values = grid.nodes.iter().map(|&k| table.eval(k)).collect();
        Self {
            l: table.l(),
            values,
        }
    }
}

/// Precomputed basis radial wave-number tables for one species (`two-center-overlap-kinetic.md`).
#[derive(Clone, Debug)]
pub struct SpeciesBasisWaveTables {
    /// PAO cutoff radius `r_c` (bohr).
    pub cutoff_radius: f64,
    /// Total number of orbitals `Σ (2l + 1)`.
    pub n_orbitals: usize,
    /// Largest `l` among selected basis shells.
    pub l_max: usize,
    /// Selected basis radial functions transformed onto the uniform `S`/`T`/`V_NL` k-grid.
    pub shells: Vec<ShellWaveTable>,
    /// Underlying [`WaveNumberTable`]s (reused to sample onto the `V_NA` Gauss–Legendre k-grid).
    pub raw_tables: Vec<WaveNumberTable>,
}

impl SpeciesBasisWaveTables {
    /// Transforms every selected basis radial function of `species` onto the uniform `k_grid`
    /// (`two-center-overlap-kinetic.md`, "Numerical parameters" (a)).
    pub fn build(species: &SpeciesData, bessel: &BesselParams, k_grid: &QuadratureGrid) -> Self {
        let r_upper = species.transform_radius();
        let selected = species.selected_radial();
        let mut raw_tables = Vec::with_capacity(selected.len());
        let mut shells = Vec::with_capacity(selected.len());
        let mut n_orbitals = 0usize;
        let mut l_max = 0usize;
        for (i, rad) in selected.iter().enumerate() {
            let table = radial_to_wavenumber(species.basis_radial(i), rad.l, r_upper, bessel);
            let shell = ShellWaveTable::from_wavenumber_table(&table, k_grid);
            raw_tables.push(table);
            shells.push(shell);
            n_orbitals += 2 * rad.l + 1;
            if rad.l > l_max {
                l_max = rad.l;
            }
        }
        Self {
            cutoff_radius: species.cutoff_radius(),
            n_orbitals,
            l_max,
            shells,
            raw_tables,
        }
    }
}

/// Reusable scratch buffers for `eval_overlap_block`, avoiding per-pair allocations in the
/// force contraction kernels.
#[derive(Default)]
pub(crate) struct OverlapBlockScratch {
    ylm: Vec<Vec<f64>>,
    ylm_grad: Vec<Vec<[f64; 3]>>,
    wk2_jl: Vec<Vec<f64>>,
    wk4_jl: Vec<Vec<f64>>,
    wk2_jlp: Vec<Vec<f64>>,
    wk4_jlp: Vec<Vec<f64>>,
}

impl OverlapBlockScratch {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    fn prepare(&mut self, big_l_max: usize, nk: usize, want_t: bool, want_grad: bool) {
        if self.ylm.len() <= big_l_max {
            self.ylm.resize_with(big_l_max + 1, Vec::new);
        }
        if want_grad && self.ylm_grad.len() <= big_l_max {
            self.ylm_grad.resize_with(big_l_max + 1, Vec::new);
        }
        for big_l in 0..=big_l_max {
            let deg = 2 * big_l + 1;
            if self.ylm[big_l].len() < deg {
                self.ylm[big_l].resize(deg, 0.0);
            }
            if want_grad && self.ylm_grad[big_l].len() < deg {
                self.ylm_grad[big_l].resize(deg, [0.0; 3]);
            }
        }
        let ensure_rows = |rows: &mut Vec<Vec<f64>>, want: bool| {
            if !want {
                return;
            }
            if rows.len() <= big_l_max {
                rows.resize_with(big_l_max + 1, Vec::new);
            }
            for row in rows.iter_mut().take(big_l_max + 1) {
                if row.len() < nk {
                    row.resize(nk, 0.0);
                }
            }
        };
        ensure_rows(&mut self.wk2_jl, true);
        ensure_rows(&mut self.wk4_jl, want_t);
        ensure_rows(&mut self.wk2_jlp, want_grad);
        ensure_rows(&mut self.wk4_jlp, want_t && want_grad);
    }
}

/// Shared value-and-gradient kernel for overlap-like two-center blocks (`S`, `T`, projector
/// overlaps and `V_NA` projector overlaps).
///
/// Writes the value block (column-major) into `out_s` (and `out_t` when `Some`) and, when
/// requested, the gradient `∇_τ` of each entry into `out_ds` (and `out_dt`). The radial derivative
/// uses `j_L'` and the angular derivative uses `real_ylm_with_gradient` (Cartesian and regular at
/// the poles; `two-center-overlap-kinetic.md`, "Derivatives with respect to the interatomic
/// vector"; `neutral-atom.md` §7.1–7.2).
#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_overlap_block(
    shells_a: &[ShellWaveTable],
    shells_b: &[ShellWaveTable],
    r_cut: f64,
    tau: [f64; 3],
    k_grid: &QuadratureGrid,
    gaunt: &RealGauntTable,
    out_s: &mut [f64],
    mut out_t: Option<&mut [f64]>,
    mut out_ds: Option<&mut [[f64; 3]]>,
    mut out_dt: Option<&mut [[f64; 3]]>,
    scratch: &mut OverlapBlockScratch,
) {
    let n_a: usize = shells_a.iter().map(|s| 2 * s.l + 1).sum();
    let n_b: usize = shells_b.iter().map(|s| 2 * s.l + 1).sum();
    assert_eq!(out_s.len(), n_a * n_b, "out_s size mismatch");
    if let Some(ref t) = out_t {
        assert_eq!(t.len(), n_a * n_b, "out_t size mismatch");
    }
    if let Some(ref ds) = out_ds {
        assert_eq!(ds.len(), n_a * n_b, "out_ds size mismatch");
    }
    if let Some(ref dt) = out_dt {
        assert_eq!(dt.len(), n_a * n_b, "out_dt size mismatch");
    }

    // INVARIANT: semantic zero-fill before accumulating sparse Gaunt contributions (or exact 0
    // when `dist >= r_cut` or `n_a == 0` / `n_b == 0`).
    out_s.fill(0.0);
    if let Some(ref mut t) = out_t {
        t.fill(0.0);
    }
    if let Some(ref mut ds) = out_ds {
        ds.fill([0.0; 3]);
    }
    if let Some(ref mut dt) = out_dt {
        dt.fill([0.0; 3]);
    }
    if n_a == 0 || n_b == 0 {
        return;
    }

    let dist = (tau[0] * tau[0] + tau[1] * tau[1] + tau[2] * tau[2]).sqrt();
    if dist >= r_cut {
        return;
    }

    let want_t = out_t.is_some();
    let want_ds = out_ds.is_some();
    let want_dt = out_dt.is_some();
    let want_grad = want_ds || want_dt;

    // Special case `tau < 1e-10` bohr (`two-center-overlap-kinetic.md`, "Special cases").
    // The value is direction-independent; the gradient of the `L = 1` term is the finite linear
    // limit `j_1(kτ) Y_{1λ}(τ̂) → (k/3) c_1 τ_λ` (nonzero for shell pairs with `|l_a - l_b| = 1`).
    if dist < TAU_ZERO_THRESHOLD {
        let c1 = (3.0 / (4.0 * PI)).sqrt();
        let mut off_a = 0usize;
        for sa in shells_a {
            let deg_a = 2 * sa.l + 1;
            let mut off_b = 0usize;
            for sb in shells_b {
                let deg_b = 2 * sb.l + 1;
                if sa.l == sb.l {
                    let mut i0 = 0.0;
                    let mut i2 = 0.0;
                    for q in 0..k_grid.len() {
                        let prod = sa.values[q] * sb.values[q];
                        i0 += k_grid.w_k2[q] * prod;
                        if want_t {
                            i2 += k_grid.w_k4[q] * prod;
                        }
                    }
                    let s_val = (2.0 / PI) * i0;
                    let t_val = (1.0 / PI) * i2;
                    for mu in 0..deg_a {
                        let idx = col_major_index(off_a + mu, off_b + mu, n_a);
                        out_s[idx] = s_val;
                        if let Some(ref mut t) = out_t {
                            t[idx] = t_val;
                        }
                    }
                }
                if want_grad {
                    for (big_l, entries) in gaunt.l_blocks(sa.l, sb.l) {
                        if *big_l != 1 {
                            continue;
                        }
                        let phase = two_center_phase(sa.l, sb.l, 1);
                        let mut i0p = 0.0;
                        let mut i2p = 0.0;
                        for q in 0..k_grid.len() {
                            let prod = sa.values[q] * sb.values[q];
                            let kq = k_grid.nodes[q];
                            i0p += k_grid.w_k2[q] * kq * (1.0 / 3.0) * prod;
                            if want_dt {
                                i2p += k_grid.w_k4[q] * kq * (1.0 / 3.0) * prod;
                            }
                        }
                        let s_rad_p = 8.0 * phase * i0p;
                        let t_rad_p = 4.0 * phase * i2p;
                        for e in entries {
                            let idx = col_major_index(off_a + e.mu1, off_b + e.mu2, n_a);
                            let d = e.lambda;
                            if let Some(ref mut ds) = out_ds {
                                ds[idx][d] += s_rad_p * e.coeff * c1;
                            }
                            if let Some(ref mut dt) = out_dt {
                                dt[idx][d] += t_rad_p * e.coeff * c1;
                            }
                        }
                    }
                }
                off_b += deg_b;
            }
            off_a += deg_a;
        }
        return;
    }
    let l_max_a = shells_a.iter().map(|s| s.l).max().unwrap_or(0);
    let l_max_b = shells_b.iter().map(|s| s.l).max().unwrap_or(0);
    let big_l_max = l_max_a + l_max_b;
    let nk = k_grid.len();
    scratch.prepare(big_l_max, nk, want_t, want_grad);

    let inv_dist = 1.0 / dist;
    let u = [tau[0] * inv_dist, tau[1] * inv_dist, tau[2] * inv_dist];

    // Real spherical harmonics and their Cartesian gradients for L = 0..=big_l_max.
    for big_l in 0..=big_l_max {
        let deg = 2 * big_l + 1;
        if want_grad {
            real_ylm_with_gradient_into(
                big_l,
                tau,
                &mut scratch.ylm[big_l][..deg],
                &mut scratch.ylm_grad[big_l][..deg],
            );
        } else {
            real_ylm_into(big_l, tau, &mut scratch.ylm[big_l][..deg]);
        }
    }

    // Precompute w_q * k_q^2 * j_L(k_q * dist), plus the derivative factors when requested.
    for q in 0..nk {
        let x = k_grid.nodes[q] * dist;
        let wk2 = k_grid.w_k2[q];
        let wk4 = k_grid.w_k4[q];
        let kq = k_grid.nodes[q];
        for big_l in 0..=big_l_max {
            let jl = spherical_bessel_j(big_l, x);
            scratch.wk2_jl[big_l][q] = wk2 * jl;
            if want_t {
                scratch.wk4_jl[big_l][q] = wk4 * jl;
            }
            if want_grad {
                let jlp = spherical_bessel_j_derivative(big_l, x);
                scratch.wk2_jlp[big_l][q] = wk2 * kq * jlp;
                if want_t {
                    scratch.wk4_jlp[big_l][q] = wk4 * kq * jlp;
                }
            }
        }
    }

    let mut off_a = 0usize;
    for sa in shells_a {
        let deg_a = 2 * sa.l + 1;
        let mut off_b = 0usize;
        for sb in shells_b {
            let deg_b = 2 * sb.l + 1;
            for (big_l, entries) in gaunt.l_blocks(sa.l, sb.l) {
                let big_l = *big_l;
                let phase = two_center_phase(sa.l, sb.l, big_l);
                let mut i0 = 0.0;
                let mut i2 = 0.0;
                let mut i0p = 0.0;
                let mut i2p = 0.0;
                let j2 = &scratch.wk2_jl[big_l][..nk];
                if want_t {
                    let j4 = &scratch.wk4_jl[big_l][..nk];
                    if want_grad {
                        let j2p = &scratch.wk2_jlp[big_l][..nk];
                        let j4p = &scratch.wk4_jlp[big_l][..nk];
                        for (((((&j2q, &j4q), &saq), &sbq), &j2pq), &j4pq) in j2
                            .iter()
                            .zip(j4)
                            .zip(&sa.values)
                            .zip(&sb.values)
                            .zip(j2p)
                            .zip(j4p)
                        {
                            let prod = saq * sbq;
                            i0 += j2q * prod;
                            i2 += j4q * prod;
                            i0p += j2pq * prod;
                            i2p += j4pq * prod;
                        }
                    } else {
                        for ((&j2q, &j4q), (&saq, &sbq)) in
                            j2.iter().zip(j4).zip(sa.values.iter().zip(&sb.values))
                        {
                            let prod = saq * sbq;
                            i0 += j2q * prod;
                            i2 += j4q * prod;
                        }
                    }
                } else if want_grad {
                    let j2p = &scratch.wk2_jlp[big_l][..nk];
                    for ((&j2q, &j2pq), (&saq, &sbq)) in
                        j2.iter().zip(j2p).zip(sa.values.iter().zip(&sb.values))
                    {
                        let prod = saq * sbq;
                        i0 += j2q * prod;
                        i0p += j2pq * prod;
                    }
                } else {
                    for (&j2q, (&saq, &sbq)) in j2.iter().zip(sa.values.iter().zip(&sb.values)) {
                        i0 += j2q * (saq * sbq);
                    }
                }
                let s_rad = 8.0 * phase * i0;
                let t_rad = 4.0 * phase * i2;
                let s_rad_p = 8.0 * phase * i0p;
                let t_rad_p = 4.0 * phase * i2p;
                let y_l = &scratch.ylm[big_l][..2 * big_l + 1];

                // contraction-kernel-ok: sparse exact real-Gaunt angular accumulation (a handful of
                // `(L, mu, lambda)` entries per shell pair); there is no dense operand to hand to
                // tenferro-einsum.
                for e in entries {
                    let coeff = e.coeff;
                    let y_val = y_l[e.lambda];
                    let idx = col_major_index(off_a + e.mu1, off_b + e.mu2, n_a);
                    out_s[idx] += s_rad * coeff * y_val;
                    if let Some(ref mut t_buf) = out_t {
                        t_buf[idx] += t_rad * coeff * y_val;
                    }
                    if let Some(ref mut ds) = out_ds {
                        let gy = scratch.ylm_grad[big_l][e.lambda];
                        for d in 0..3 {
                            ds[idx][d] += coeff * (s_rad_p * y_val * u[d] + s_rad * gy[d]);
                        }
                    }
                    if let Some(ref mut dt) = out_dt {
                        let gy = scratch.ylm_grad[big_l][e.lambda];
                        for d in 0..3 {
                            dt[idx][d] += coeff * (t_rad_p * y_val * u[d] + t_rad * gy[d]);
                        }
                    }
                }
            }
            off_b += deg_b;
        }
        off_a += deg_a;
    }
}

/// Pure two-center kernel computing column-major overlap `S` (and optionally kinetic `T`) blocks
/// between two sets of shells separated by `tau = R_J + L - R_I`
/// (`two-center-overlap-kinetic.md` §2–4, "Special cases").
///
/// * For `‖tau‖ >= r_cut`: fills `out_s` (and `out_t`, if provided) with exact `0.0`.
/// * For `‖tau‖ < 1e-10`: uses the closed `tau = 0` formula independent of direction.
/// * Otherwise evaluates `S` and `T` via `RealGauntTable` and spherical Bessel functions on `k_grid`.
///
/// # Panics
///
/// If `out_s.len() != n_a * n_b` or `out_t` has length `!= n_a * n_b`, or if `gaunt` does not
/// cover the shells' angular momenta.
#[allow(clippy::too_many_arguments)]
// INVARIANT: pure kernel takes explicit inputs and output buffers per data-structures §9.
pub fn overlap_and_kinetic_block_on_kgrid(
    shells_a: &[ShellWaveTable],
    shells_b: &[ShellWaveTable],
    r_cut: f64,
    tau: [f64; 3],
    k_grid: &QuadratureGrid,
    gaunt: &RealGauntTable,
    out_s: &mut [f64],
    out_t: Option<&mut [f64]>,
) {
    let mut scratch = OverlapBlockScratch::new();
    eval_overlap_block(
        shells_a,
        shells_b,
        r_cut,
        tau,
        k_grid,
        gaunt,
        out_s,
        out_t,
        None,
        None,
        &mut scratch,
    );
}

/// Pure two-center kernel computing the column-major overlap block `S`, its kinetic block `T`,
/// and both gradients with respect to `tau = R_J + L - R_I`
/// (`two-center-overlap-kinetic.md`, "Derivatives with respect to the interatomic vector").
///
/// Values and gradients are produced together by `eval_overlap_block` from the same radial
/// integrals; the radial derivative uses `j_L'` and the angular derivative uses
/// `real_ylm_with_gradient` (regular at the poles).
///
/// # Panics
///
/// If any output slice length differs from `n_a * n_b`, or if `gaunt` does not cover the shells'
/// angular momenta.
#[allow(clippy::too_many_arguments)]
pub fn overlap_and_kinetic_block_with_gradient_on_kgrid(
    shells_a: &[ShellWaveTable],
    shells_b: &[ShellWaveTable],
    r_cut: f64,
    tau: [f64; 3],
    k_grid: &QuadratureGrid,
    gaunt: &RealGauntTable,
    out_s: &mut [f64],
    out_t: &mut [f64],
    out_ds: &mut [[f64; 3]],
    out_dt: &mut [[f64; 3]],
) {
    let mut scratch = OverlapBlockScratch::new();
    eval_overlap_block(
        shells_a,
        shells_b,
        r_cut,
        tau,
        k_grid,
        gaunt,
        out_s,
        Some(out_t),
        Some(out_ds),
        Some(out_dt),
        &mut scratch,
    );
}

/// Pure two-center kernel computing only the overlap-like block and its gradient with respect to
/// `tau` (used by the nonlocal and neutral-atom projector overlaps).
///
/// # Panics
///
/// If `out_value` or `out_grad` length differs from `n_a * n_b`, or if `gaunt` does not cover the
/// shells' angular momenta.
#[allow(clippy::too_many_arguments)]
pub fn overlap_block_with_gradient_on_kgrid(
    shells_a: &[ShellWaveTable],
    shells_b: &[ShellWaveTable],
    r_cut: f64,
    tau: [f64; 3],
    k_grid: &QuadratureGrid,
    gaunt: &RealGauntTable,
    out_value: &mut [f64],
    out_grad: &mut [[f64; 3]],
) {
    let mut scratch = OverlapBlockScratch::new();
    eval_overlap_block(
        shells_a,
        shells_b,
        r_cut,
        tau,
        k_grid,
        gaunt,
        out_value,
        None,
        Some(out_grad),
        None,
        &mut scratch,
    );
}

/// Computes the distributed overlap (`S`, 1 spin) and kinetic (`T`, `n_spin` spins)
/// [`BlockMatrix`]es for the rows owned by `rank` (no communication; `data-structures.md` §8).
///
/// # Errors
///
/// [`TwoCenterError::SpeciesOutOfRange`], [`TwoCenterError::Mismatch`], or [`TwoCenterError::Blocks`].
#[allow(clippy::too_many_arguments)]
// INVARIANT: driver takes explicit immutable inputs per data-structures §9 (no global state).
pub fn compute_overlap_and_kinetic(
    structure: &Structure,
    graph: Arc<PairGraph>,
    layout: Arc<OrbitalLayout>,
    partition: Arc<AtomPartition>,
    rank: usize,
    n_spin: usize,
    species_basis: &[SpeciesBasisWaveTables],
    k_grid: &QuadratureGrid,
    gaunt: &RealGauntTable,
) -> Result<(BlockMatrix<f64>, BlockMatrix<f64>), TwoCenterError> {
    validate_species_tables(structure, &layout, species_basis)?;

    let mut overlap = BlockMatrix::<f64>::zeros(
        Arc::clone(&graph),
        Arc::clone(&layout),
        Arc::clone(&partition),
        rank,
        1,
    )?;
    let mut kinetic = BlockMatrix::<f64>::zeros(graph, layout, partition, rank, n_spin)?;

    let spin0 = Spin::new(0);
    for local_idx in 0..overlap.n_local_pairs() {
        let pair: PairId = overlap.local_pairs()[local_idx];
        let row_atom = overlap.graph().pair_row(pair);
        let col_atom = overlap.graph().pair_col(pair);
        let cell = overlap.graph().pair_cell(pair);

        let sp_i = &species_basis[structure.species(row_atom).index()];
        let sp_j = &species_basis[structure.species(col_atom).index()];
        let tau = structure.displacement(row_atom, col_atom, cell);
        let r_cut = sp_i.cutoff_radius + sp_j.cutoff_radius;

        let s_blk = overlap.local_block_mut(spin0, local_idx);
        let t_blk = kinetic.local_block_mut(spin0, local_idx);
        overlap_and_kinetic_block_on_kgrid(
            &sp_i.shells,
            &sp_j.shells,
            r_cut,
            tau,
            k_grid,
            gaunt,
            s_blk,
            Some(t_blk),
        );
    }

    if n_spin == 2 {
        let s0 = kinetic.spin_values(Spin::new(0)).to_vec();
        kinetic.spin_values_mut(Spin::new(1)).copy_from_slice(&s0);
    }

    Ok((overlap, kinetic))
}

pub(crate) fn validate_species_tables(
    structure: &Structure,
    layout: &OrbitalLayout,
    species_basis: &[SpeciesBasisWaveTables],
) -> Result<(), TwoCenterError> {
    if structure.n_atoms() != layout.n_atoms() {
        return Err(TwoCenterError::Mismatch {
            detail: format!(
                "Structure has {} atoms, OrbitalLayout has {}",
                structure.n_atoms(),
                layout.n_atoms()
            ),
        });
    }
    for (i, &sp) in structure.species_ids().iter().enumerate() {
        let atom = sphaira_comm::AtomId::new(i);
        if sp.index() >= species_basis.len() {
            return Err(TwoCenterError::SpeciesOutOfRange {
                atom,
                species: sp,
                n_species: species_basis.len(),
            });
        }
        let expected = species_basis[sp.index()].n_orbitals;
        let got = layout.atom_n_orbitals(atom);
        if got != expected {
            return Err(TwoCenterError::Mismatch {
                detail: format!(
                    "atom {i} has {got} orbitals in OrbitalLayout, but species {:?} has {expected}",
                    sp
                ),
            });
        }
    }
    Ok(())
}
