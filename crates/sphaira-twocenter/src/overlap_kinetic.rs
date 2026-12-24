//! Two-center overlap (`S`) and kinetic (`T`) kernels and drivers
//! (`two-center-overlap-kinetic.md`).

use std::f64::consts::PI;
use std::sync::Arc;

use sphaira_atomdata::{
    BesselParams, SpeciesData, WaveNumberTable, radial_to_wavenumber, real_ylm_into,
    spherical_bessel_j,
};
use sphaira_blocks::{BlockMatrix, col_major_index};
use sphaira_comm::{PairId, Spin};
use sphaira_structure::{AtomPartition, OrbitalLayout, PairGraph, Structure};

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
    mut out_t: Option<&mut [f64]>,
) {
    let n_a: usize = shells_a.iter().map(|s| 2 * s.l + 1).sum();
    let n_b: usize = shells_b.iter().map(|s| 2 * s.l + 1).sum();
    assert_eq!(out_s.len(), n_a * n_b, "out_s size mismatch");
    if let Some(ref t) = out_t {
        assert_eq!(t.len(), n_a * n_b, "out_t size mismatch");
    }

    // INVARIANT: semantic zero-fill before accumulating sparse Gaunt contributions (or exact 0
    // when `dist >= r_cut` or `n_a == 0` / `n_b == 0`).
    out_s.fill(0.0);
    if let Some(ref mut t) = out_t {
        t.fill(0.0);
    }
    if n_a == 0 || n_b == 0 {
        return;
    }

    let dist = (tau[0] * tau[0] + tau[1] * tau[1] + tau[2] * tau[2]).sqrt();
    if dist >= r_cut {
        return;
    }

    // Special case `tau < 1e-10` bohr (`two-center-overlap-kinetic.md`, "Special cases").
    if dist < TAU_ZERO_THRESHOLD {
        let mut off_a = 0usize;
        for sa in shells_a {
            let deg_a = 2 * sa.l + 1;
            let mut off_b = 0usize;
            for sb in shells_b {
                let deg_b = 2 * sb.l + 1;
                if sa.l == sb.l {
                    let mut i0 = 0.0;
                    let mut i2 = 0.0;
                    let want_t = out_t.is_some();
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
                off_b += deg_b;
            }
            off_a += deg_a;
        }
        return;
    }

    let l_max_a = shells_a.iter().map(|s| s.l).max().unwrap_or(0);
    let l_max_b = shells_b.iter().map(|s| s.l).max().unwrap_or(0);
    let big_l_max = l_max_a + l_max_b;

    // Real spherical harmonics S_{L, lambda}(tau_hat) for L = 0..=big_l_max.
    let mut ylm_tau: Vec<Vec<f64>> = Vec::with_capacity(big_l_max + 1);
    for big_l in 0..=big_l_max {
        let mut y = vec![0.0; 2 * big_l + 1];
        real_ylm_into(big_l, tau, &mut y);
        ylm_tau.push(y);
    }

    // Precompute w_q * k_q^2 * j_L(k_q * dist) (and w_q * k_q^4 * j_L when T is requested).
    let nk = k_grid.len();
    let want_t = out_t.is_some();
    let mut wk2_jl = vec![vec![0.0; nk]; big_l_max + 1];
    let mut wk4_jl = if want_t {
        vec![vec![0.0; nk]; big_l_max + 1]
    } else {
        Vec::new()
    };
    for q in 0..nk {
        let x = k_grid.nodes[q] * dist;
        let wk2 = k_grid.w_k2[q];
        let wk4 = k_grid.w_k4[q];
        for big_l in 0..=big_l_max {
            let jl = spherical_bessel_j(big_l, x);
            wk2_jl[big_l][q] = wk2 * jl;
            if want_t {
                wk4_jl[big_l][q] = wk4 * jl;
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
                let j2 = &wk2_jl[big_l];
                if want_t {
                    let j4 = &wk4_jl[big_l];
                    for q in 0..nk {
                        let prod = sa.values[q] * sb.values[q];
                        i0 += j2[q] * prod;
                        i2 += j4[q] * prod;
                    }
                } else {
                    for (&j2q, (&saq, &sbq)) in
                        j2.iter().zip(sa.values.iter().zip(&sb.values)).take(nk)
                    {
                        i0 += j2q * (saq * sbq);
                    }
                }
                let s_rad = 8.0 * phase * i0;
                let t_rad = 4.0 * phase * i2;
                let y_l = &ylm_tau[big_l];

                // contraction-kernel-ok: sparse exact real-Gaunt angular accumulation (a handful of
                // `(L, mu, lambda)` entries per shell pair, both branches below); there is no dense
                // operand to hand to tenferro-einsum.
                if let Some(ref mut t_buf) = out_t {
                    for e in entries {
                        let ang = e.coeff * y_l[e.lambda];
                        let idx = col_major_index(off_a + e.mu1, off_b + e.mu2, n_a);
                        out_s[idx] += s_rad * ang;
                        t_buf[idx] += t_rad * ang;
                    }
                } else {
                    for e in entries {
                        let ang = e.coeff * y_l[e.lambda];
                        let idx = col_major_index(off_a + e.mu1, off_b + e.mu2, n_a);
                        out_s[idx] += s_rad * ang;
                    }
                }
            }
            off_b += deg_b;
        }
        off_a += deg_a;
    }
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
