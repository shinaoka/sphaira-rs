//! Neutral-atom potential `V_NA(r)`, projector expansion, same-atom direct k-space formula, and
//! `V_NA` driver (`neutral-atom.md` §1–§4, §8).

use std::collections::HashMap;
use std::f64::consts::PI;
use std::sync::Arc;

use sphaira_atomdata::{
    DEFAULT_BUFFER_L, InnerBehavior, RadialTable, SpeciesData, real_ylm_into, spherical_bessel_j,
};
use sphaira_blocks::{BlockMatrix, col_major_index};
use sphaira_comm::{Cell, PairId, Spin};
use sphaira_structure::{AtomPartition, OrbitalLayout, PairGraph, Structure};

use crate::contract::BatchedProjectorContractions;
use crate::error::TwoCenterError;
use crate::gaunt::{RealGauntTable, damping_factor};
use crate::overlap_kinetic::{
    QuadratureGrid, ShellWaveTable, SpeciesBasisWaveTables, TAU_ZERO_THRESHOLD,
    overlap_and_kinetic_block_on_kgrid, validate_species_tables,
};

#[cfg(test)]
mod tests;

/// Default number of radial projector functions per `l` (`scf.RadialF.VNA = 12`,
/// `neutral-atom.md` §3.4, §8).
pub const DEFAULT_VNA_N_RAD: usize = 12;

/// Default Gauss–Legendre quadrature order for `V_NA` radial and wavenumber integrals
/// (`neutral-atom.md` §1.4, §3.3, §8).
pub const DEFAULT_VNA_GL_POINTS: usize = 300;

/// Default threshold below which `|c_{lζ}|` projector terms are discarded (`neutral-atom.md` §3.3, §8).
pub const DEFAULT_VNA_C_THRESHOLD: f64 = 1e-15;

/// Numerical parameters for the neutral-atom potential and its projector expansion
/// (`neutral-atom.md` §3.4, §8).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VnaParams {
    /// `scf.BufferL.VNA` (default 6): `L_max = max_l_basis + buffer_l`.
    pub buffer_l: usize,
    /// `scf.RadialF.VNA` (default 12): number of radial seed functions per `l`.
    pub n_rad: usize,
    /// Gauss–Legendre points for radial orthogonalization and transforms (default 300).
    pub n_gl_radial: usize,
    /// Gauss–Legendre points for the wavenumber interval `[1e-6, k_max]` (default 300).
    pub n_gl_k: usize,
    /// Discard threshold for `|c_{lζ}|` (default `1e-15`).
    pub c_threshold: f64,
}

impl Default for VnaParams {
    fn default() -> Self {
        Self {
            buffer_l: DEFAULT_BUFFER_L,
            n_rad: DEFAULT_VNA_N_RAD,
            n_gl_radial: DEFAULT_VNA_GL_POINTS,
            n_gl_k: DEFAULT_VNA_GL_POINTS,
            c_threshold: DEFAULT_VNA_C_THRESHOLD,
        }
    }
}

/// Renormalized atomic valence density `n^a_I`, atomic Hartree potential `V^a_{H,I}` (after
/// asymptotic correction), and neutral-atom potential `V^{na}_I` for one species
/// (`neutral-atom.md` §1.1–1.3).
#[derive(Clone, Debug)]
pub struct AtomicElectrostatics {
    /// Valence charge `Z_v` (0 for empty atoms).
    pub valence_charge: f64,
    /// PAO cutoff radius `r_c` (bohr).
    pub cutoff_radius: f64,
    /// Asymptotic correction factor `s_I = -V_loc(r_*) / V_H^a(r_*)` (`1.0` for empty atoms).
    pub asymptotic_scale: f64,
    /// Renormalized atomic valence density `n^a_I(r)` (bohr^-3), `None` for empty atoms.
    pub renorm_density: Option<RadialTable>,
    /// Atomic Hartree potential `s_I V^a_{H,I}(r)` on the VPS grid, `None` for empty atoms.
    pub atomic_hartree: Option<RadialTable>,
    /// Smoothly truncated neutral-atom potential `V^{na}_I(r)` on the VPS grid, `None` for empty
    /// atoms.
    pub v_na: Option<RadialTable>,
}

impl AtomicElectrostatics {
    /// Builds `n^a`, `V^a_H` (with asymptotic correction), and `V^{na}` for `species`
    /// (`neutral-atom.md` §1.1–1.3).
    ///
    /// # Errors
    ///
    /// [`TwoCenterError::AtomData`] or [`TwoCenterError::InvalidParameter`] if radial tables are
    /// malformed.
    pub fn build(species: &SpeciesData) -> Result<Self, TwoCenterError> {
        let r_c = species.cutoff_radius();
        let z_v = species.valence_charge();
        let is_empty_atom = species.pao().atom_species == 0.0 || z_v == 0.0;
        let raw_density = match species.pao().valence_density.as_ref() {
            Some(d) if !is_empty_atom => d,
            _ => {
                return Ok(Self {
                    valence_charge: 0.0,
                    cutoff_radius: r_c,
                    asymptotic_scale: 1.0,
                    renorm_density: None,
                    atomic_hartree: None,
                    v_na: None,
                });
            }
        };

        // 1. Renormalize n^a(r) so 4π ∫_0^{r_c} r^2 n^a(r) dr = Z_v (`neutral-atom.md` §1.2), using
        // the same GL3 log-grid quadrature and cutoff as `atomic_hartree_on_log_grid`.
        let q_raw = integrate_4pi_r2_on_log_grid(&raw_density.clone().with_cutoff(r_c));
        if !q_raw.is_finite() || q_raw <= 0.0 {
            return Err(TwoCenterError::InvalidParameter {
                detail: format!("atomic valence density integral is non-positive ({q_raw})"),
            });
        }
        let scale_n = z_v / q_raw;
        let renorm_vals: Vec<f64> = raw_density.values().iter().map(|&v| v * scale_n).collect();
        let renorm_density =
            RadialTable::new(*raw_density.grid(), renorm_vals, InnerBehavior::Constant)?
                .with_cutoff(r_c);

        // 2. Compute V^a_H(r) on the PAO grid, then evaluate on the VPS grid (`neutral-atom.md` §1.1).
        let vh_on_pao = atomic_hartree_on_log_grid(&renorm_density, z_v)?;

        let vps_loc = &species.vps().local_potential;
        let vps_grid = *vps_loc.grid();
        let n_vps = vps_grid.len();
        let mut vh_vps_vals = Vec::with_capacity(n_vps);
        for i in 0..n_vps {
            let r = vps_grid.r(i);
            let vh = if r >= r_c || r > vh_on_pao.grid().r_last() {
                z_v / r
            } else {
                vh_on_pao.eval(r)
            };
            vh_vps_vals.push(vh);
        }

        // 3. Asymptotic correction s_I = -V_loc(r_*) / V^a_H(r_*) at VPS point closest to r_c (§1.3).
        let mut best_idx = 0usize;
        let mut best_diff = f64::INFINITY;
        for i in 0..n_vps {
            let diff = (vps_grid.r(i) - r_c).abs();
            if diff < best_diff {
                best_diff = diff;
                best_idx = i;
            }
        }
        let vloc_rc = vps_loc.values()[best_idx];
        let vh_rc = vh_vps_vals[best_idx];
        let s_i = if vh_rc.abs() > 1e-30 {
            -vloc_rc / vh_rc
        } else {
            1.0
        };
        for v in &mut vh_vps_vals {
            *v *= s_i;
        }
        let atomic_hartree =
            RadialTable::new(vps_grid, vh_vps_vals.clone(), InnerBehavior::EvenQuadratic)?;

        // 4. Smooth Fermi-type truncation V^{na}_I(r) (`neutral-atom.md` §1.3 step 3).
        let mut vna_vals = Vec::with_capacity(n_vps);
        for (i, &vh_val) in vh_vps_vals.iter().enumerate() {
            let r = vps_grid.r(i);
            if r <= r_c {
                let raw = vps_loc.values()[i] + vh_val;
                let fermi = 1.0 / (1.0 + (20.0 * (r - r_c)).exp());
                vna_vals.push(raw * fermi);
            } else {
                vna_vals.push(0.0);
            }
        }
        let v_na =
            RadialTable::new(vps_grid, vna_vals, InnerBehavior::EvenQuadratic)?.with_cutoff(r_c);

        Ok(Self {
            valence_charge: z_v,
            cutoff_radius: r_c,
            asymptotic_scale: s_i,
            renorm_density: Some(renorm_density),
            atomic_hartree: Some(atomic_hartree),
            v_na: Some(v_na),
        })
    }

    /// Evaluates the atomic Hartree potential `V^a_H(r)` (`Z_v / r` outside the VPS grid;
    /// `energy-force.md`, "Screened interatomic terms").
    pub fn eval_atomic_hartree(&self, r: f64) -> f64 {
        match self.atomic_hartree.as_ref() {
            None => 0.0,
            Some(table) => {
                if r <= table.grid().r_last() {
                    table.eval(r)
                } else {
                    self.valence_charge / r
                }
            }
        }
    }

    /// Evaluates the renormalized atomic density `n^a(r)` (`0` outside `r_c`).
    pub fn eval_density(&self, r: f64) -> f64 {
        match self.renorm_density.as_ref() {
            None => 0.0,
            Some(table) => table.eval(r),
        }
    }
}

/// High-order 3-point Gauss–Legendre integral `4π ∫_0^∞ r^2 f(r) dr` on the log grid of `table`.
fn integrate_4pi_r2_on_log_grid(table: &RadialTable) -> f64 {
    const GL3_X: [f64; 3] = [-0.774_596_669_241_483_4, 0.0, 0.774_596_669_241_483_4];
    const GL3_W: [f64; 3] = [
        0.555_555_555_555_555_6,
        0.888_888_888_888_888_8,
        0.555_555_555_555_555_6,
    ];
    let grid = *table.grid();
    let n = grid.len();
    let half_dx = 0.5 * grid.dx();
    let r0 = grid.r(0);
    let mut sum = r0.powi(3) * table.eval(r0) / 3.0;
    for i in 0..(n - 1) {
        let mid_x = grid.x(i) + half_dx;
        for q in 0..3 {
            let r = (mid_x + half_dx * GL3_X[q]).exp();
            sum += half_dx * GL3_W[q] * r * r * r * table.eval(r);
        }
    }
    4.0 * PI * sum
}

/// Computes `V^a_H(r) = (4π / r) ∫_0^r r'^2 n(r') dr' + 4π ∫_r^∞ r' n(r') dr'` on the log grid
/// of `density` (`neutral-atom.md` §1.1), using 3-point Gauss–Legendre quadrature in `x = ln r`
/// on each grid sub-interval for high-order accuracy.
pub fn atomic_hartree_on_log_grid(
    density: &RadialTable,
    z_v: f64,
) -> Result<RadialTable, TwoCenterError> {
    // 3-point Gauss-Legendre nodes and weights on [-1, 1] (exact for degree <= 5 polynomials).
    const GL3_X: [f64; 3] = [-0.774_596_669_241_483_4, 0.0, 0.774_596_669_241_483_4];
    const GL3_W: [f64; 3] = [
        0.555_555_555_555_555_6,
        0.888_888_888_888_888_8,
        0.555_555_555_555_555_6,
    ];

    let grid = *density.grid();
    let n = grid.len();
    let dx = grid.dx();
    let half_dx = 0.5 * dx;

    let mut seg_inner = vec![0.0; n - 1];
    let mut seg_outer = vec![0.0; n - 1];
    for i in 0..(n - 1) {
        let mid_x = grid.x(i) + half_dx;
        let mut s_in = 0.0;
        let mut s_out = 0.0;
        for q in 0..3 {
            let x = mid_x + half_dx * GL3_X[q];
            let r = x.exp();
            let nr = density.eval(r);
            let w = half_dx * GL3_W[q];
            // dr = r dx, so r^2 n dr = r^3 n dx and r n dr = r^2 n dx.
            let r2 = r * r;
            s_in += w * r2 * r * nr;
            s_out += w * r2 * nr;
        }
        seg_inner[i] = s_in;
        seg_outer[i] = s_out;
    }

    // Inner integral I_in(i) = ∫_0^{r_i} r'^2 n(r') dr'.
    // On [0, r_0], n is constant = density.eval(r_0), so ∫_0^{r_0} r'^2 n dr' = r_0^3 n(r_0) / 3.
    let r0 = grid.r(0);
    let mut inner = vec![0.0; n];
    inner[0] = r0.powi(3) * density.eval(r0) / 3.0;
    for i in 0..(n - 1) {
        inner[i + 1] = inner[i] + seg_inner[i];
    }

    // Outer integral I_out(i) = ∫_{r_i}^{r_{n-1}} r' n(r') dr'.
    let mut outer = vec![0.0; n];
    for i in (0..(n - 1)).rev() {
        outer[i] = outer[i + 1] + seg_outer[i];
    }

    let mut vh = Vec::with_capacity(n);
    for i in 0..n {
        let r = grid.r(i);
        if let Some(rc) = density.cutoff()
            && r >= rc
        {
            vh.push(z_v / r);
            continue;
        }
        vh.push(4.0 * PI * (inner[i] / r + outer[i]));
    }
    Ok(RadialTable::new(grid, vh, InnerBehavior::EvenQuadratic)?)
}

/// Precomputed neutral-atom tables (both projector expansion and direct same-atom tables) for one
/// species on the shared Gauss–Legendre wavenumber grid (`neutral-atom.md` §1.4, §3, §4).
#[derive(Clone, Debug)]
pub struct VnaSpeciesTable {
    /// PAO cutoff radius `r_c` (bohr).
    pub cutoff_radius: f64,
    /// `V~^{na}_K(k_q)` on the GL wavenumber grid (`neutral-atom.md` §1.4).
    pub v_na_k: Vec<f64>,
    /// Selected basis radial functions `R~_a(k_q)` evaluated on the GL wavenumber grid.
    pub basis_shells_k: Vec<ShellWaveTable>,
    /// Projector expansion shells `b~_{K, lζ}(k_q)` (`V^{na}_K * R_bar_{K, lζ}`) on the GL k-grid.
    pub projector_shells_k: Vec<ShellWaveTable>,
    /// Inverse norms `1 / c_{K, lζ}` expanded per `(l, ζ, m)` channel.
    pub channel_inv_c: Vec<f64>,
    /// Same-atom `P~^{ab}_L(k_q)` tables indexed by `(ia * n_shells + ib)` -> Vec of `(L, Vec<f64>)`.
    pub same_atom_p_k: Vec<Vec<(usize, Vec<f64>)>>,
    /// One-center same-atom integral `∫ r^2 R_a(r) R_b(r) V^{na}_I(r) dr` for `ia * n_shells + ib`
    /// (`l_a == l_b` only; 0 otherwise).
    pub same_atom_onsite: Vec<f64>,
}

impl VnaSpeciesTable {
    /// Builds the neutral-atom projector expansion and direct same-atom tables for `species`
    /// (`neutral-atom.md` §1.4, §3.1–3.5, §4).
    ///
    /// # Errors
    ///
    /// [`TwoCenterError::Quadrature`] or [`TwoCenterError::InvalidParameter`] if quadrature setup
    /// fails.
    pub fn build(
        species: &SpeciesData,
        electro: &AtomicElectrostatics,
        basis_wave: &SpeciesBasisWaveTables,
        l_max_vna: usize,
        params: &VnaParams,
        k_grid_gl: &QuadratureGrid,
    ) -> Result<Self, TwoCenterError> {
        let r_c = species.cutoff_radius();
        let n_shells = basis_wave.shells.len();
        let nk = k_grid_gl.len();

        // Radial Gauss–Legendre quadrature on [r_min_pao, r_c] for basis R~_a(k_q) and
        // same-atom P~^{ab}_L(k_q) on the shared GL k-grid (consistent with projector b~(k_q)).
        let pao = species.pao();
        let r_min_pao = pao.radial[0][0].grid().r_min();
        let r_grid_pao = QuadratureGrid::gauss_legendre(r_min_pao, r_c, params.n_gl_radial)?;

        // Pre-evaluate selected basis radial functions on `r_grid_pao`.
        let basis_r: Vec<Vec<f64>> = (0..n_shells)
            .map(|i| {
                let tbl = species.basis_radial(i);
                r_grid_pao.nodes.iter().map(|&r| tbl.eval(r)).collect()
            })
            .collect();

        // Precompute j_L(k_q * r_p) for L up to 2 * basis l_max on (k_grid_gl, r_grid_pao).
        let max_prod_l = 2 * basis_wave.l_max;
        let mut pao_bessel_tables: Vec<Vec<Vec<f64>>> = Vec::with_capacity(max_prod_l + 1);
        for big_l in 0..=max_prod_l {
            let mut tbl = vec![vec![0.0; r_grid_pao.len()]; nk];
            for q in 0..nk {
                let k = k_grid_gl.nodes[q];
                for p in 0..r_grid_pao.len() {
                    tbl[q][p] = spherical_bessel_j(big_l, k * r_grid_pao.nodes[p]);
                }
            }
            pao_bessel_tables.push(tbl);
        }

        // Compute basis wave tables R~_a(k_q) directly on the GL radial grid so Parseval identity
        // ⟨φ_a | β_a⟩ = c_a holds without 1DFFT uniform-trapezoid mismatch.
        let mut basis_shells_k = Vec::with_capacity(n_shells);
        for ia in 0..n_shells {
            let la = basis_wave.shells[ia].l;
            let jl_table = &pao_bessel_tables[la];
            let mut values = vec![0.0; nk];
            for q in 0..nk {
                let jl_q = &jl_table[q];
                let mut sum = 0.0;
                for p in 0..r_grid_pao.len() {
                    sum += r_grid_pao.w_k2[p] * basis_r[ia][p] * jl_q[p];
                }
                values[q] = sum;
            }
            basis_shells_k.push(ShellWaveTable { l: la, values });
        }

        // Precompute P~^{ab}_L(k_q) and one-center onsite integrals (`neutral-atom.md` §4).
        let mut same_atom_p_k = Vec::with_capacity(n_shells * n_shells);
        let mut same_atom_onsite = vec![0.0; n_shells * n_shells];
        let vna_on_pao_r: Vec<f64> = match electro.v_na.as_ref() {
            Some(v) => r_grid_pao.nodes.iter().map(|&r| v.eval(r)).collect(),
            None => vec![0.0; r_grid_pao.len()],
        };

        for ia in 0..n_shells {
            let la = basis_wave.shells[ia].l;
            for ib in 0..n_shells {
                let lb = basis_wave.shells[ib].l;
                if la == lb {
                    let mut onsite = 0.0;
                    for p in 0..r_grid_pao.len() {
                        onsite +=
                            r_grid_pao.w_k2[p] * basis_r[ia][p] * basis_r[ib][p] * vna_on_pao_r[p];
                    }
                    same_atom_onsite[ia * n_shells + ib] = onsite;
                }

                let mut l_list = Vec::new();
                let mut big_l = la.abs_diff(lb);
                while big_l <= la + lb {
                    let mut pk = vec![0.0; nk];
                    let jl_table = &pao_bessel_tables[big_l];
                    for q in 0..nk {
                        let jl_q = &jl_table[q];
                        let mut sum = 0.0;
                        for p in 0..r_grid_pao.len() {
                            sum += r_grid_pao.w_k2[p] * basis_r[ia][p] * basis_r[ib][p] * jl_q[p];
                        }
                        pk[q] = sum;
                    }
                    l_list.push((big_l, pk));
                    big_l += 2;
                }
                same_atom_p_k.push(l_list);
            }
        }

        // If empty atom (v_na is None), V_NA potential and projectors vanish identically.
        let vna_table = match electro.v_na.as_ref() {
            Some(v) => v,
            None => {
                return Ok(Self {
                    cutoff_radius: r_c,
                    v_na_k: vec![0.0; nk],
                    basis_shells_k,
                    projector_shells_k: Vec::new(),
                    channel_inv_c: Vec::new(),
                    same_atom_p_k,
                    same_atom_onsite,
                });
            }
        };

        // Radial GL grid over the active support [r_min_vps, min(r_c, r_last_vps)] (since V^{na}
        // and PAOs are strictly 0 for r > r_c, concentrating all 300 GL points on [r_min_vps, r_c]
        // gives maximal accuracy while computing the exact same integral as [r_min_vps, r_last_vps]).
        let vps_grid = vna_table.grid();
        let r_hi = r_c.min(vps_grid.r_last());
        let r_grid_vna =
            QuadratureGrid::gauss_legendre(vps_grid.r_min(), r_hi, params.n_gl_radial)?;
        let nr = r_grid_vna.len();
        let vna_r: Vec<f64> = r_grid_vna
            .nodes
            .iter()
            .map(|&r| vna_table.eval(r))
            .collect();

        // Transform V^{na}_K(r) -> V~^{na}_K(k_q) (`neutral-atom.md` §1.4).
        let mut v_na_k = vec![0.0; nk];
        for q in 0..nk {
            let k = k_grid_gl.nodes[q];
            let mut sum = 0.0;
            for p in 0..nr {
                sum +=
                    r_grid_vna.w_k2[p] * vna_r[p] * spherical_bessel_j(0, k * r_grid_vna.nodes[p]);
            }
            v_na_k[q] = sum;
        }

        // Build projector expansion via V^{na}-weighted Gram–Schmidt (`neutral-atom.md` §3.1–3.3).
        let (projector_shells_k, channel_inv_c) =
            build_vna_projectors(pao, &r_grid_vna, &vna_r, l_max_vna, params, k_grid_gl);

        Ok(Self {
            cutoff_radius: r_c,
            v_na_k,
            basis_shells_k,
            projector_shells_k,
            channel_inv_c,
            same_atom_p_k,
            same_atom_onsite,
        })
    }
}

/// Builds the Gram–Schmidt orthonormalized (under `(·, ·)_V`) neutral-atom projectors for
/// `l = 0..=l_max_vna`, `ζ = 0..params.n_rad` (`neutral-atom.md` §3.1–3.3).
fn build_vna_projectors(
    pao: &sphaira_atomdata::PaoFile,
    r_grid: &QuadratureGrid,
    vna_r: &[f64],
    l_max_vna: usize,
    params: &VnaParams,
    k_grid_gl: &QuadratureGrid,
) -> (Vec<ShellWaveTable>, Vec<f64>) {
    let nr = r_grid.len();
    let nk = k_grid_gl.len();
    let lp = pao.lmax;
    let mp = pao.mul;

    let mut projector_shells_k = Vec::new();
    let mut channel_inv_c = Vec::new();

    for l in 0..=l_max_vna {
        let mut kept_rbar: Vec<Vec<f64>> = Vec::new();
        let mut kept_c: Vec<f64> = Vec::new();

        for zeta in 0..params.n_rad {
            // Seed function χ_{l, zeta}(r) (`neutral-atom.md` §3.2).
            let mut chi = vec![0.0; nr];
            for p in 0..nr {
                let r = r_grid.nodes[p];
                let u = vna_r[p] / 10.0 + 1e-13;
                chi[p] = if l <= lp && zeta < mp {
                    pao.radial[l][zeta].eval(r)
                } else if l <= lp {
                    pao.radial[l][0].eval(r) * u.powi(zeta as i32)
                } else if zeta < mp {
                    pao.radial[lp][zeta].eval(r) * r.powi((l - lp) as i32)
                } else {
                    pao.radial[lp][mp - 1].eval(r) * u.powi((zeta - mp + 1) as i32)
                };
            }

            // Normalize seed with ordinary L^2(r^2 dr) norm (`neutral-atom.md` §3.3).
            let mut norm2 = 0.0;
            for p in 0..nr {
                norm2 += r_grid.w_k2[p] * chi[p] * chi[p];
            }
            if !norm2.is_finite() || norm2 <= 1e-30 {
                continue;
            }
            let inv_norm = 1.0 / norm2.sqrt();
            for v in &mut chi {
                *v *= inv_norm;
            }

            // Two-pass modified Gram–Schmidt with indefinite inner product `(f, g)_V = ∫ r^2 f V^{na} g dr`.
            let mut rbar = chi;
            for _pass in 0..2 {
                for (prev, &c_prev) in kept_rbar.iter().zip(&kept_c) {
                    let mut ip = 0.0;
                    for p in 0..nr {
                        ip += r_grid.w_k2[p] * prev[p] * vna_r[p] * rbar[p];
                    }
                    let coeff = ip / c_prev;
                    for p in 0..nr {
                        rbar[p] -= coeff * prev[p];
                    }
                }
            }

            let mut c_zeta = 0.0;
            for p in 0..nr {
                c_zeta += r_grid.w_k2[p] * rbar[p] * vna_r[p] * rbar[p];
            }
            if !c_zeta.is_finite() || c_zeta.abs() < params.c_threshold {
                continue;
            }

            // Transform projector radial function `b(r) = V^{na}(r) * rbar(r)` onto `k_grid_gl` (§3.5).
            let mut bk = vec![0.0; nk];
            for q in 0..nk {
                let k = k_grid_gl.nodes[q];
                let mut sum = 0.0;
                for p in 0..nr {
                    sum += r_grid.w_k2[p]
                        * vna_r[p]
                        * rbar[p]
                        * spherical_bessel_j(l, k * r_grid.nodes[p]);
                }
                bk[q] = sum;
            }

            let inv_c = 1.0 / c_zeta;
            for _ in 0..(2 * l + 1) {
                channel_inv_c.push(inv_c);
            }
            projector_shells_k.push(ShellWaveTable { l, values: bk });
            kept_rbar.push(rbar);
            kept_c.push(c_zeta);
        }
    }

    (projector_shells_k, channel_inv_c)
}

/// Pure kernel computing the same-atom neutral-atom block contribution
/// `⟨φ_{I a} | V^{na}_K(· - τ_{IK}) | φ_{I b}⟩` for a single neighbor `K`
/// (`neutral-atom.md` §4).
///
/// * If `‖τ_{IK}‖ >= r_{c,I} + r_{c,K}`: adds nothing.
/// * If `‖τ_{IK}‖ < 1e-10` (one-center `K == I`): adds the exact diagonal `∫ r^2 R_a R_b V^{na}_I dr`.
/// * Otherwise evaluates the direct k-space formula of `neutral-atom.md` §4 on `k_grid_gl`.
///
/// # Panics
///
/// If `out.len() != n_I * n_I` for the shell layout of `vna_i`, or if `gaunt` does not cover
/// `l_a + l_b` for the shells present.
pub fn vna_same_atom_neighbor_add_into(
    vna_i: &VnaSpeciesTable,
    vna_k: &VnaSpeciesTable,
    tau_ik: [f64; 3],
    k_grid_gl: &QuadratureGrid,
    gaunt: &RealGauntTable,
    out: &mut [f64],
) {
    let shells = &vna_i.basis_shells_k;
    let n_shells = shells.len();
    let n_i: usize = shells.iter().map(|s| 2 * s.l + 1).sum();
    assert_eq!(out.len(), n_i * n_i, "same-atom V_NA block size mismatch");
    if n_i == 0 {
        return;
    }

    let dist = (tau_ik[0] * tau_ik[0] + tau_ik[1] * tau_ik[1] + tau_ik[2] * tau_ik[2]).sqrt();
    let r_cut = vna_i.cutoff_radius + vna_k.cutoff_radius;
    if dist >= r_cut {
        return;
    }

    if dist < TAU_ZERO_THRESHOLD {
        // One-center term (K == I): δ_{ll'} δ_{μμ'} ∫ r^2 R_a R_b V^{na}_I dr.
        let mut off_a = 0usize;
        for ia in 0..n_shells {
            let la = shells[ia].l;
            let deg_a = 2 * la + 1;
            let mut off_b = 0usize;
            for ib in 0..n_shells {
                let lb = shells[ib].l;
                let deg_b = 2 * lb + 1;
                if la == lb {
                    let val = vna_i.same_atom_onsite[ia * n_shells + ib];
                    for mu in 0..deg_a {
                        out[col_major_index(off_a + mu, off_b + mu, n_i)] += val;
                    }
                }
                off_b += deg_b;
            }
            off_a += deg_a;
        }
        return;
    }

    let l_max = shells.iter().map(|s| s.l).max().unwrap_or(0);
    let big_l_max = 2 * l_max;
    let nk = k_grid_gl.len();

    let mut ylm_tau: Vec<Vec<f64>> = Vec::with_capacity(big_l_max + 1);
    for big_l in 0..=big_l_max {
        let mut y = vec![0.0; 2 * big_l + 1];
        real_ylm_into(big_l, tau_ik, &mut y);
        ylm_tau.push(y);
    }

    let mut wk2_vna_jl = vec![vec![0.0; nk]; big_l_max + 1];
    for q in 0..nk {
        let x = k_grid_gl.nodes[q] * dist;
        let fac = k_grid_gl.w_k2[q] * vna_k.v_na_k[q];
        for (big_l, row) in wk2_vna_jl.iter_mut().enumerate() {
            row[q] = fac * spherical_bessel_j(big_l, x);
        }
    }

    let mut off_a = 0usize;
    for ia in 0..n_shells {
        let la = shells[ia].l;
        let deg_a = 2 * la + 1;
        let mut off_b = 0usize;
        for ib in 0..n_shells {
            let lb = shells[ib].l;
            let deg_b = 2 * lb + 1;
            let p_list = &vna_i.same_atom_p_k[ia * n_shells + ib];
            for (big_l, pk) in p_list {
                let big_l = *big_l;
                let wj = &wk2_vna_jl[big_l];
                let mut rad_int = 0.0;
                for q in 0..nk {
                    rad_int += wj[q] * pk[q];
                }
                let coeff = 8.0 * rad_int;
                let y_l = &ylm_tau[big_l];
                // contraction-kernel-ok: sparse exact real-Gaunt angular accumulation (a handful of
                // `(L, mu, lambda)` entries per shell pair); there is no dense operand to hand to
                // tenferro-einsum.
                for e in gaunt.entries(la, lb, big_l) {
                    let idx = col_major_index(off_a + e.mu1, off_b + e.mu2, n_i);
                    out[idx] += coeff * e.coeff * y_l[e.lambda];
                }
            }
            off_b += deg_b;
        }
        off_a += deg_a;
    }
}

/// Pure kernel computing the neutral-atom projector overlap block
/// `A^K_{a, lζm}(τ_{IK}) = ⟨φ_{I a} | β^K_{lζm}(· - τ_{IK})⟩` (`n_I × M_K`, column-major)
/// (`neutral-atom.md` §3.5).
///
/// # Panics
///
/// If `gaunt` does not cover the angular momenta of `basis_shells_k` and `proj_shells_k`
/// (see [`overlap_and_kinetic_block_on_kgrid`]).
pub fn vna_projector_overlap_block(
    basis_shells_k: &[ShellWaveTable],
    proj_shells_k: &[ShellWaveTable],
    r_cut: f64,
    tau_ik: [f64; 3],
    k_grid_gl: &QuadratureGrid,
    gaunt: &RealGauntTable,
) -> Vec<f64> {
    let n_basis: usize = basis_shells_k.iter().map(|s| 2 * s.l + 1).sum();
    let n_proj: usize = proj_shells_k.iter().map(|s| 2 * s.l + 1).sum();
    let mut out = vec![0.0; n_basis * n_proj];
    overlap_and_kinetic_block_on_kgrid(
        basis_shells_k,
        proj_shells_k,
        r_cut,
        tau_ik,
        k_grid_gl,
        gaunt,
        &mut out,
        None,
    );
    out
}

/// Computes the distributed neutral-atom potential [`BlockMatrix`] `V_NA` for the rows owned by
/// `rank` (`neutral-atom.md` §2, §3.5–3.6, §4; `data-structures.md` §8).
///
/// * Same-atom blocks (`J == I` and `L == [0, 0, 0]`) use the direct k-space formula (§4) summed
///   over all `K` in row `I`, with **no** damping function applied.
/// * All other blocks (`J != I` or `L != [0, 0, 0]`) use the projector expansion (§3) over third
///   atoms `K` in `graph.common_neighbors(pair)` (PAO cutoffs), batched via `tenferro-einsum`,
///   and multiplied by the C² damping function **after** the `K` sum (§3.6).
/// * Column-atom projector overlaps are recomputed locally by the row owner (no messages).
///
/// # Errors
///
/// [`TwoCenterError::SpeciesOutOfRange`], [`TwoCenterError::Mismatch`],
/// [`TwoCenterError::Contraction`], or [`TwoCenterError::Blocks`].
#[allow(clippy::too_many_arguments)]
// INVARIANT: driver takes explicit immutable inputs per data-structures §9 (no global state).
pub fn compute_vna(
    structure: &Structure,
    graph: Arc<PairGraph>,
    layout: Arc<OrbitalLayout>,
    partition: Arc<AtomPartition>,
    rank: usize,
    n_spin: usize,
    species_basis: &[SpeciesBasisWaveTables],
    species_vna: &[VnaSpeciesTable],
    k_grid_gl: &QuadratureGrid,
    gaunt: &RealGauntTable,
) -> Result<BlockMatrix<f64>, TwoCenterError> {
    validate_species_tables(structure, &layout, species_basis)?;
    if species_vna.len() != species_basis.len() {
        return Err(TwoCenterError::Mismatch {
            detail: format!(
                "V_NA table count {} != basis table count {}",
                species_vna.len(),
                species_basis.len()
            ),
        });
    }

    let mut vna = BlockMatrix::<f64>::zeros(graph, layout, partition, rank, n_spin)?;
    let mut cache: HashMap<PairId, Vec<f64>> = HashMap::new();
    let mut batch = BatchedProjectorContractions::new();
    let spin0 = Spin::new(0);
    let zero_cell = Cell::new([0, 0, 0]);

    for local_idx in 0..vna.n_local_pairs() {
        let pair = vna.local_pairs()[local_idx];
        let row_atom = vna.graph().pair_row(pair);
        let col_atom = vna.graph().pair_col(pair);
        let cell = vna.graph().pair_cell(pair);

        if row_atom == col_atom && cell == zero_cell {
            // Same-atom block: direct k-space formula summed over all K in row I (no damping).
            let sp_i = &species_vna[structure.species(row_atom).index()];
            let graph_ref = Arc::clone(vna.graph());
            let row_neighbors: Vec<PairId> = graph_ref.row_pairs(row_atom).collect();
            let blk = vna.local_block_mut(spin0, local_idx);
            for pair_ik in row_neighbors {
                let k_atom = graph_ref.pair_col(pair_ik);
                let cell_ik = graph_ref.pair_cell(pair_ik);
                let sp_k = &species_vna[structure.species(k_atom).index()];
                let tau_ik = structure.displacement(row_atom, k_atom, cell_ik);
                vna_same_atom_neighbor_add_into(sp_i, sp_k, tau_ik, k_grid_gl, gaunt, blk);
            }
        } else {
            // Different-atom (or periodic-image) block: projector expansion over common neighbors K.
            let n_i = vna.layout().atom_n_orbitals(row_atom);
            let n_j = vna.layout().atom_n_orbitals(col_atom);
            let common = vna.graph().common_neighbors(pair);
            for (pair_ik, pair_jk) in common {
                let k_atom = vna.graph().pair_col(pair_ik);
                let sp_k_idx = structure.species(k_atom).index();
                let vna_k = &species_vna[sp_k_idx];
                if vna_k.channel_inv_c.is_empty() {
                    continue;
                }

                cache.entry(pair_ik).or_insert_with(|| {
                    eval_pair_vna_overlap(
                        structure,
                        vna.graph(),
                        pair_ik,
                        species_vna,
                        k_grid_gl,
                        gaunt,
                    )
                });
                cache.entry(pair_jk).or_insert_with(|| {
                    eval_pair_vna_overlap(
                        structure,
                        vna.graph(),
                        pair_jk,
                        species_vna,
                        k_grid_gl,
                        gaunt,
                    )
                });

                batch.push(
                    local_idx,
                    n_i,
                    n_j,
                    vna_k.channel_inv_c.len(),
                    &cache[&pair_ik],
                    &cache[&pair_jk],
                    &vna_k.channel_inv_c,
                );
            }
        }
    }

    batch.execute(|local_idx, contrib| {
        let dst = vna.local_block_mut(spin0, local_idx);
        for (d, &c) in dst.iter_mut().zip(contrib) {
            *d += c;
        }
    })?;

    // Apply C² damping AFTER the K sum, and NEVER to same-atom blocks (`neutral-atom.md` §3.6).
    for local_idx in 0..vna.n_local_pairs() {
        let pair = vna.local_pairs()[local_idx];
        let row_atom = vna.graph().pair_row(pair);
        let col_atom = vna.graph().pair_col(pair);
        let cell = vna.graph().pair_cell(pair);
        if row_atom == col_atom && cell == zero_cell {
            continue;
        }
        let tau = structure.displacement(row_atom, col_atom, cell);
        let dist = (tau[0] * tau[0] + tau[1] * tau[1] + tau[2] * tau[2]).sqrt();
        let r_cut = species_vna[structure.species(row_atom).index()].cutoff_radius
            + species_vna[structure.species(col_atom).index()].cutoff_radius;
        let damp = damping_factor(dist, r_cut);
        if damp != 1.0 {
            for v in vna.local_block_mut(spin0, local_idx) {
                *v *= damp;
            }
        }
    }

    if n_spin == 2 {
        let s0 = vna.spin_values(Spin::new(0)).to_vec();
        vna.spin_values_mut(Spin::new(1)).copy_from_slice(&s0);
    }

    Ok(vna)
}

fn eval_pair_vna_overlap(
    structure: &Structure,
    graph: &PairGraph,
    pair_ak: PairId,
    species_vna: &[VnaSpeciesTable],
    k_grid_gl: &QuadratureGrid,
    gaunt: &RealGauntTable,
) -> Vec<f64> {
    let atom_a = graph.pair_row(pair_ak);
    let atom_k = graph.pair_col(pair_ak);
    let cell = graph.pair_cell(pair_ak);
    let vna_a = &species_vna[structure.species(atom_a).index()];
    let vna_k = &species_vna[structure.species(atom_k).index()];
    let tau = structure.displacement(atom_a, atom_k, cell);
    let r_cut = vna_a.cutoff_radius + vna_k.cutoff_radius;
    vna_projector_overlap_block(
        &vna_a.basis_shells_k,
        &vna_k.projector_shells_k,
        r_cut,
        tau,
        k_grid_gl,
        gaunt,
    )
}
