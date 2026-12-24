//! Neutral-atom potential `V_NA(r)`, projector expansion, same-atom direct k-space formula, and
//! `V_NA` driver (`neutral-atom.md` §1–§4, §8).

use std::collections::HashMap;
use std::f64::consts::PI;
use std::sync::Arc;

use sphaira_atomdata::{
    BesselParams, DEFAULT_BUFFER_L, InnerBehavior, Interpolation, LogGrid, OuterBehavior,
    RadialTable, SpeciesData, real_ylm_into, spherical_bessel_j,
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
/// (`neutral-atom.md` §1.4, §1.5 (iv), §3.3, §8).
pub const DEFAULT_VNA_GL_POINTS: usize = 300;

/// Gauss–Legendre points of each of the two integrals of the atomic Hartree potential
/// (`neutral-atom.md` §1.5 (ii)).
pub const HARTREE_GL_POINTS: usize = 1500;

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
    /// Renormalized atomic valence density `n^a_I(r)` (bohr^-3), not cut at `r_c`, `None` for
    /// empty atoms.
    pub renorm_density: Option<RadialTable>,
    /// Atomic Hartree potential `s_I V^a_{H,I}(r)` on the VPS grid, `None` for empty atoms.
    pub atomic_hartree: Option<RadialTable>,
    /// Smoothly truncated neutral-atom potential `V^{na}_I(r)` on the VPS grid, `None` for empty
    /// atoms.
    pub v_na: Option<RadialTable>,
}

impl AtomicElectrostatics {
    /// Builds `n^a`, `V^a_H` (with asymptotic correction), and `V^{na}` for `species`
    /// (`neutral-atom.md` §1.1–1.3, with the quadrature and interpolation of §1.5 (i)–(iii)).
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

        // 1. Renormalize n^a so that the plain sum 4π Δ Σ r_i^3 n(r_i) over all table points
        // equals Z_v (`neutral-atom.md` §1.2).
        let q_raw = plain_sum_4pi_r2(raw_density);
        if !q_raw.is_finite() || q_raw <= 0.0 {
            return Err(TwoCenterError::InvalidParameter {
                detail: format!("atomic valence density integral is non-positive ({q_raw})"),
            });
        }
        let scale_n = z_v / q_raw;
        let renorm_vals: Vec<f64> = raw_density.values().iter().map(|&v| v * scale_n).collect();
        let renorm_density = RadialTable::new(
            *raw_density.grid(),
            renorm_vals,
            InnerBehavior::EvenQuadratic,
        )?
        .with_outer(OuterBehavior::Constant)
        .with_interpolation(Interpolation::CubicInLnR);

        // 2. V^a_H at every point of the VPS grid (`neutral-atom.md` §1.3 step 1, §1.5 (ii)).
        let vps_loc = &species.vps().local_potential;
        let vps_grid = *vps_loc.grid();
        let n_vps = vps_grid.len();
        let radii: Vec<f64> = (0..n_vps).map(|i| vps_grid.r(i)).collect();
        let mut vh_vps_vals = atomic_hartree_at(&renorm_density, &radii)?;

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
            RadialTable::new(vps_grid, vh_vps_vals.clone(), InnerBehavior::EvenQuadratic)?
                .with_interpolation(Interpolation::CubicInLnR);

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

    /// Evaluates the renormalized atomic density `n^a(r)` (not cut at `r_c`; beyond the table
    /// it keeps the last value, `neutral-atom.md` §1.5 (i)).
    pub fn eval_density(&self, r: f64) -> f64 {
        match self.renorm_density.as_ref() {
            None => 0.0,
            Some(table) => table.eval(r),
        }
    }
}

/// `4π Δ Σ_i r_i^3 f(r_i)` over all points of the log grid, with no reduced end weights and no
/// cut (`neutral-atom.md` §1.2).
fn plain_sum_4pi_r2(table: &RadialTable) -> f64 {
    let grid = table.grid();
    let sum: f64 = table
        .values()
        .iter()
        .enumerate()
        .map(|(i, &v)| grid.r(i).powi(3) * v)
        .sum();
    4.0 * PI * grid.dx() * sum
}

/// Atomic Hartree potential at each radius `R` of `radii` (`neutral-atom.md` §1.5 (ii)):
/// `V(R) = (4π/R) ∫_{x_1}^{ln R} e^{3x} n dx + 4π ∫_{ln R}^{x_N} e^{2x} n dx`, where `x_1`, `x_N`
/// are the ends of the density table in `ln r`. Each integral has its own
/// [`HARTREE_GL_POINTS`]-point Gauss–Legendre rule in `x`; the part inside the first grid point is
/// dropped.
///
/// # Errors
///
/// [`TwoCenterError::Quadrature`] if the Gauss–Legendre rule cannot be built.
pub fn atomic_hartree_at(density: &RadialTable, radii: &[f64]) -> Result<Vec<f64>, TwoCenterError> {
    let rule = QuadratureGrid::gauss_legendre(-1.0, 1.0, HARTREE_GL_POINTS)?;
    let grid: LogGrid = *density.grid();
    let x_first = grid.x(0);
    let x_last = grid.x(grid.len() - 1);
    let integral = |a: f64, b: f64, power: f64| -> f64 {
        let half = 0.5 * (b - a);
        let mid = 0.5 * (a + b);
        let sum: f64 = rule
            .nodes
            .iter()
            .zip(&rule.weights)
            .map(|(&t, &w)| {
                let x = mid + half * t;
                w * (power * x).exp() * density.eval(x.exp())
            })
            .sum();
        half * sum
    };
    Ok(radii
        .iter()
        .map(|&r| {
            let x = r.ln();
            4.0 * PI * (integral(x_first, x, 3.0) / r + integral(x, x_last, 2.0))
        })
        .collect())
}

/// Precomputed neutral-atom tables (both projector expansion and direct same-atom tables) for one
/// species on the shared Gauss–Legendre wavenumber grid (`neutral-atom.md` §1.4, §3, §4).
#[derive(Clone, Debug)]
pub struct VnaSpeciesTable {
    /// PAO cutoff radius `r_c` (bohr).
    pub cutoff_radius: f64,
    /// `V~^{na}_K(k_q)` on the GL wavenumber grid (`neutral-atom.md` §1.4).
    pub v_na_k: Vec<f64>,
    /// Selected basis radial functions `R~_a(k_q)` on the GL wavenumber grid, interpolated from
    /// the equally spaced table (`neutral-atom.md` §1.5 (iv)).
    pub basis_shells_k: Vec<ShellWaveTable>,
    /// Projector expansion shells `b~_{K, lζ}(k_q)` (`V^{na}_K * R_bar_{K, lζ}`) on the GL k-grid.
    pub projector_shells_k: Vec<ShellWaveTable>,
    /// Inverse norms `1 / c_{K, lζ}` expanded per `(l, ζ, m)` channel.
    pub channel_inv_c: Vec<f64>,
    /// Same-atom `P~^{ab}_L(k_q)` tables indexed by `(ia * n_shells + ib)` -> Vec of `(L, Vec<f64>)`.
    pub same_atom_p_k: Vec<Vec<(usize, Vec<f64>)>>,
}

impl VnaSpeciesTable {
    /// Builds the neutral-atom projector expansion and direct same-atom tables for `species`
    /// (`neutral-atom.md` §1.4, §1.5 (iv)–(v), §3.1–3.5, §4).
    ///
    /// `bessel` gives `1DFFT.NumGridR` for the transform of `V^{na}`; `basis_wave` must have been
    /// built with the same parameters.
    ///
    /// # Errors
    ///
    /// [`TwoCenterError::Quadrature`], [`TwoCenterError::InvalidParameter`] or
    /// [`TwoCenterError::AtomData`] if quadrature or table setup fails.
    pub fn build(
        species: &SpeciesData,
        electro: &AtomicElectrostatics,
        basis_wave: &SpeciesBasisWaveTables,
        bessel: &BesselParams,
        l_max_vna: usize,
        params: &VnaParams,
        k_grid_gl: &QuadratureGrid,
    ) -> Result<Self, TwoCenterError> {
        let r_c = species.cutoff_radius();
        let r_upper = species.transform_radius();
        let n_shells = basis_wave.shells.len();
        let nk = k_grid_gl.len();

        // Basis transforms for the projector overlaps: interpolated, not transformed directly.
        let basis_shells_k: Vec<ShellWaveTable> = basis_wave
            .raw_tables
            .iter()
            .map(|t| ShellWaveTable::from_wavenumber_table(t, k_grid_gl))
            .collect();

        // P~^{ab}_L(k_q): Gauss–Legendre in r from the first VPS point to r_c + 0.5.
        let r_first_vps = species.vps().local_potential.grid().r_min();
        let r_grid_p = QuadratureGrid::gauss_legendre(r_first_vps, r_upper, params.n_gl_radial)?;
        let basis_r: Vec<Vec<f64>> = (0..n_shells)
            .map(|i| {
                let tbl = species.basis_radial(i);
                r_grid_p.nodes.iter().map(|&r| tbl.eval(r)).collect()
            })
            .collect();
        let bessel_p: Vec<Vec<Vec<f64>>> = (0..=2 * basis_wave.l_max)
            .map(|big_l| bessel_on_grids(big_l, k_grid_gl, &r_grid_p))
            .collect();
        let mut same_atom_p_k = Vec::with_capacity(n_shells * n_shells);
        for ia in 0..n_shells {
            let la = basis_wave.shells[ia].l;
            for ib in 0..n_shells {
                let lb = basis_wave.shells[ib].l;
                let l_list = (la.abs_diff(lb)..=la + lb)
                    .step_by(2)
                    .map(|big_l| {
                        let pk = bessel_p[big_l]
                            .iter()
                            .map(|jl_q| {
                                (0..r_grid_p.len())
                                    .map(|p| {
                                        r_grid_p.w_k2[p] * basis_r[ia][p] * basis_r[ib][p] * jl_q[p]
                                    })
                                    .sum()
                            })
                            .collect();
                        (big_l, pk)
                    })
                    .collect();
                same_atom_p_k.push(l_list);
            }
        }

        // If empty atom (v_na is None), V_NA potential and projectors vanish identically.
        let Some(vna_table) = electro.v_na.as_ref() else {
            return Ok(Self {
                cutoff_radius: r_c,
                v_na_k: vec![0.0; nk],
                basis_shells_k,
                projector_shells_k: Vec::new(),
                channel_inv_c: Vec::new(),
                same_atom_p_k,
            });
        };

        // V~^{na}_K(k_q): trapezoidal rule equally spaced in sqrt(r), from the first PAO point to
        // r_c + 0.5 (`neutral-atom.md` §1.5 (iv)).
        let r_first_pao = species.pao().radial[0][0].grid().r_min();
        let n_s = bessel.num_grid_r;
        let s0 = r_first_pao.sqrt();
        let ds = (r_upper.sqrt() - s0) / n_s as f64;
        let mut v_na_k = vec![0.0; nk];
        for j in 0..=n_s {
            let s = s0 + ds * j as f64;
            let r = s * s;
            let end = if j == 0 || j == n_s { 0.5 } else { 1.0 };
            // dr = 2 s ds.
            let wg = end * ds * 2.0 * s * r * r * vna_table.eval(r);
            for (v, &k) in v_na_k.iter_mut().zip(&k_grid_gl.nodes) {
                *v += wg * spherical_bessel_j(0, k * r);
            }
        }

        let (projector_shells_k, channel_inv_c) = build_vna_projectors(
            species.pao(),
            vna_table,
            r_upper,
            l_max_vna,
            params,
            k_grid_gl,
        )?;

        Ok(Self {
            cutoff_radius: r_c,
            v_na_k,
            basis_shells_k,
            projector_shells_k,
            channel_inv_c,
            same_atom_p_k,
        })
    }
}

/// `j_l(k_q r_p)` indexed `[q][p]`.
fn bessel_on_grids(l: usize, k_grid: &QuadratureGrid, r_grid: &QuadratureGrid) -> Vec<Vec<f64>> {
    k_grid
        .nodes
        .iter()
        .map(|&k| {
            r_grid
                .nodes
                .iter()
                .map(|&r| spherical_bessel_j(l, k * r))
                .collect()
        })
        .collect()
}

/// Builds the `(·, ·)_V`-orthogonal neutral-atom projectors for `l = 0..=l_max_vna`,
/// `ζ = 0..params.n_rad` (`neutral-atom.md` §3.1–3.3, §1.5 (v)).
///
/// Seeds, `R̄` and the products with `V^{na}` are tables on the VPS grid, the products being formed
/// at the grid points; integrals interpolate these tables by §1.5 (iii). In the Gram–Schmidt
/// coefficient `(R̄_η, χ_ζ)_V` the product table is `V^{na} χ_ζ`, and in the norm `c` it is
/// `V^{na} R̄`.
fn build_vna_projectors(
    pao: &sphaira_atomdata::PaoFile,
    vna: &RadialTable,
    r_upper: f64,
    l_max_vna: usize,
    params: &VnaParams,
    k_grid_gl: &QuadratureGrid,
) -> Result<(Vec<ShellWaveTable>, Vec<f64>), TwoCenterError> {
    let grid = *vna.grid();
    let n = grid.len();
    let radii: Vec<f64> = (0..n).map(|i| grid.r(i)).collect();
    let vna_on_grid: Vec<f64> = radii.iter().map(|&r| vna.eval(r)).collect();

    // Orthogonalization over the full VPS range; transform up to r_c + 0.5.
    let ortho = QuadratureGrid::gauss_legendre(grid.r_min(), grid.r_last(), params.n_gl_radial)?;
    let transform = QuadratureGrid::gauss_legendre(grid.r_min(), r_upper, params.n_gl_radial)?;

    let on_nodes = |values: &[f64], nodes: &[f64]| -> Result<Vec<f64>, TwoCenterError> {
        let table = RadialTable::new(grid, values.to_vec(), InnerBehavior::Constant)?;
        Ok(nodes.iter().map(|&r| table.eval(r)).collect())
    };
    let integral = |f: &[f64], g: &[f64]| -> f64 {
        (0..ortho.len()).map(|p| ortho.w_k2[p] * f[p] * g[p]).sum()
    };

    let lp = pao.lmax;
    let mp = pao.mul;
    let mut projector_shells_k = Vec::new();
    let mut channel_inv_c = Vec::new();

    for l in 0..=l_max_vna {
        let bessel_t = bessel_on_grids(l, k_grid_gl, &transform);
        // Kept (R̄ on the VPS grid, R̄ on the orthogonalization nodes, c).
        let mut kept: Vec<(Vec<f64>, Vec<f64>, f64)> = Vec::new();

        for zeta in 0..params.n_rad {
            // Seed function χ_{l, zeta} on the VPS grid (`neutral-atom.md` §3.2).
            let mut chi: Vec<f64> = (0..n)
                .map(|i| {
                    let r = radii[i];
                    let u = vna_on_grid[i] / 10.0 + 1e-13;
                    if l <= lp && zeta < mp {
                        pao.radial[l][zeta].eval(r)
                    } else if l <= lp {
                        pao.radial[l][0].eval(r) * u.powi(zeta as i32)
                    } else if zeta < mp {
                        pao.radial[lp][zeta].eval(r) * r.powi((l - lp) as i32)
                    } else {
                        pao.radial[lp][mp - 1].eval(r) * u.powi((zeta - mp + 1) as i32)
                    }
                })
                .collect();

            // Normalize the seed with the ordinary norm (`neutral-atom.md` §3.3).
            let chi_nodes = on_nodes(&chi, &ortho.nodes)?;
            let norm2 = integral(&chi_nodes, &chi_nodes);
            if !norm2.is_finite() || norm2 <= 1e-30 {
                continue;
            }
            let inv_norm = 1.0 / norm2.sqrt();
            for v in &mut chi {
                *v *= inv_norm;
            }
            let v_chi: Vec<f64> = chi.iter().zip(&vna_on_grid).map(|(a, b)| a * b).collect();
            let v_chi_nodes = on_nodes(&v_chi, &ortho.nodes)?;

            // Classical Gram–Schmidt with the original seed in the coefficients (§3.3).
            let mut rbar = chi;
            for (prev, prev_nodes, c_prev) in &kept {
                let coeff = integral(prev_nodes, &v_chi_nodes) / c_prev;
                for (x, &p) in rbar.iter_mut().zip(prev) {
                    *x -= coeff * p;
                }
            }

            let v_rbar: Vec<f64> = rbar.iter().zip(&vna_on_grid).map(|(a, b)| a * b).collect();
            let v_table = RadialTable::new(grid, v_rbar, InnerBehavior::Constant)?;
            let v_nodes: Vec<f64> = ortho.nodes.iter().map(|&r| v_table.eval(r)).collect();
            let rbar_nodes = on_nodes(&rbar, &ortho.nodes)?;
            let c_zeta = integral(&v_nodes, &rbar_nodes);
            if !c_zeta.is_finite() || c_zeta.abs() < params.c_threshold {
                continue;
            }

            // Transform b(r) = V^{na} R̄ onto the GL k-grid (§3.5, §1.5 (iv)).
            let v_transform: Vec<f64> = transform.nodes.iter().map(|&r| v_table.eval(r)).collect();
            let values = bessel_t
                .iter()
                .map(|jl_q| {
                    (0..transform.len())
                        .map(|p| transform.w_k2[p] * v_transform[p] * jl_q[p])
                        .sum()
                })
                .collect();

            channel_inv_c.extend(std::iter::repeat_n(1.0 / c_zeta, 2 * l + 1));
            projector_shells_k.push(ShellWaveTable { l, values });
            kept.push((rbar, rbar_nodes, c_zeta));
        }
    }

    Ok((projector_shells_k, channel_inv_c))
}

/// Pure kernel computing the same-atom neutral-atom block contribution
/// `⟨φ_{I a} | V^{na}_K(· - τ_{IK}) | φ_{I b}⟩` for a single neighbor `K`
/// (`neutral-atom.md` §4).
///
/// * If `‖τ_{IK}‖ >= r_{c,I} + r_{c,K}`: adds nothing.
/// * If `‖τ_{IK}‖ < 1e-10` (one-center `K == I`): the same wavenumber sum at `τ = 0`, where only
///   `L = 0` survives: `δ_{ll'} δ_{mm'} (2/π) Σ_q w_q k_q^2 P~^{ab}_0 V~^{na}` (§1.5 (vi)).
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
        // One-center term (K == I), evaluated as a wavenumber sum (`neutral-atom.md` §1.5 (vi)).
        let mut off_a = 0usize;
        for ia in 0..n_shells {
            let la = shells[ia].l;
            let deg_a = 2 * la + 1;
            let mut off_b = 0usize;
            for (ib, shell_b) in shells.iter().enumerate() {
                let lb = shell_b.l;
                let deg_b = 2 * lb + 1;
                if la == lb {
                    // INVARIANT: for l_a == l_b the first entry of the list is L = 0.
                    let pk0 = &vna_i.same_atom_p_k[ia * n_shells + ib][0].1;
                    let val = 2.0 / PI
                        * (0..k_grid_gl.len())
                            .map(|q| k_grid_gl.w_k2[q] * vna_k.v_na_k[q] * pk0[q])
                            .sum::<f64>();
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
        for (ib, shell_b) in shells.iter().enumerate() {
            let lb = shell_b.l;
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
