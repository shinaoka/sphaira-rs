//! Forces from the real-space grid terms (`energy-force.md`, "Derivatives of grid terms",
//! items 1–5; `grid-poisson-xc.md` §6, §4.5, §4.7).
//!
//! For the forces the grid points stay fixed; only functions attached to atoms move. Each function
//! returns the force `F_K = -∂U/∂R_K` (Hartree/bohr), one `[f64; 3]` per atom in `Structure`
//! order, for one energy term. Kernels 1–4 also return their part of the stress in the same pass
//! ([`GridForces`]):
//!
//! 1. [`compute_basis_grid_forces`] — movement of the basis functions at fixed density matrix
//!    `ρ`:
//!    `+2 g_s ΔV Σ_p Σ_σ V_σ(r_p) Σ_α ∇φ_{Kα} Σ_{Jβ} ρ^σ_{Kα,Jβ} φ_{Jβ}`, with
//!    `V_σ = δV_H + v_{xc,σ}` (plus `V_NA` when `scf.ProExpn.VNA off`).
//! 2. [`compute_atomic_density_grid_forces`] — movement of `n^a` in `δn`:
//!    `-ΔV Σ_p δV_H ∇n^a_K`.
//! 3. [`compute_partial_core_grid_forces`] — movement of the partial-core density:
//!    `+ΔV Σ_p Σ_σ v_{xc,σ} ∇n^{pcc}_{K,σ}`, where `n^{pcc}_{K,σ}` is the per-spin share used
//!    in the energy (`PccOpenCore`).
//! 4. [`compute_v_na_grid_forces`] — movement of `V_NA` in grid mode:
//!    `+ΔV Σ_p n ∇V_{NA,K}`.
//! 5. [`compute_atomic_xc_grid_term_forces`] and [`compute_atomic_xc_quadrature_term_forces`]
//!    — movement of the atomic-density XC correction `ΔE_xc^(0)` (`grid-poisson-xc.md` §4.7):
//!    `-ΔV Σ_p v^CA(n̂) ∇n̂_K` and the atom-centred quadrature pair forces
//!    `+∫ n̂_I (dε^CA/dn) ∇n̂_J` on `J` (opposite on `I`), where `n̂ = n^a + n^pcc`.
//!
//! The functions of item 5 have variants that return the stress in the same pass
//! ([`compute_atomic_xc_grid_term_forces_and_stress`] and
//! [`compute_atomic_xc_quadrature_term_forces_and_stress`]; `energy-force.md`, "Stress", row
//! "Atomic-density correction").
//!
//! Grid potentials are brought to the atom spheres with the existing [`SpherePlan::gather_into`]
//! plan. Gradients of `n^a`, `n^{pcc}`, and `V_NA` are derivatives of the same radial
//! interpolants that build the fields; orbital gradients are evaluated on the fly from the
//! derivative of the same radial interpolant and `real_ylm_with_gradient` (no second orbital
//! cache).
//!
//! For collinear GGA, the 27-point `v_{xc,σ}` is already the exact derivative of the discretized
//! GGA energy (`grid-poisson-xc.md` §4.5), so no separate GGA force term is added.

use sphaira_atomdata::SpeciesData;
use sphaira_blocks::BlockMatrix;
use sphaira_comm::{Cell, Comm, Spin};
use sphaira_structure::{AtomPartition, PairGraph, Structure};
use tenferro_cpu::CpuEngine;
use tenferro_einsum::EinsumOps;
use tenferro_tensor::Tensor;

use crate::constants::{PccOpenCore, SpeciesGridTables, validate_constant_inputs};
use crate::density::{validate_block_sphere_inputs, validate_driver_plan};
use crate::error::{GridError, agree};
use crate::field::{RealField, check_comm};
use crate::plans::SpherePlan;
use crate::spec::vec_norm;
use crate::spheres::{AtomSpheres, eval_species_orbitals_at, eval_species_orbitals_gradient_batch};
use crate::xc::{
    AtomicXcQuadrature, LDA_CA_DENSITY_THRESHOLD, LebedevRule, compute_atomic_xc_grid_term,
    eval_lda_ca_pz,
};

#[cfg(test)]
pub(crate) mod tests;

/// Forces and stress of one energy term, evaluated in the same pass (`energy-force.md`, "Stress",
/// "Relation to the force kernels").
#[derive(Clone, Debug, PartialEq)]
pub struct ForcesAndStress {
    /// `F_K = -∂U/∂R_K` (Hartree/bohr) of each atom in `Structure` order.
    pub forces: Vec<[f64; 3]>,
    /// `stress[γ][η] = Σ_γη = ∂U/∂ε_γη` in Hartree: not divided by the cell volume, and not
    /// symmetrized (the book symmetrizes the total).
    pub stress: [[f64; 3]; 3],
}

/// Radial gradient `(df/dr) * (disp / |disp|)` of a radial function evaluated at `disp`.
#[inline]
fn radial_gradient(disp: [f64; 3], df_dr: f64) -> [f64; 3] {
    let r = vec_norm(disp);
    if r == 0.0 {
        [0.0; 3]
    } else {
        let s = df_dr / r;
        [s * disp[0], s * disp[1], s * disp[2]]
    }
}

/// Forces and stress of the functions that move with the atoms, for one grid term, identical on
/// every rank.
#[derive(Clone, Debug, PartialEq)]
pub struct GridForces {
    /// `F_K = -∂U/∂R_K` (Hartree/bohr), one per atom in `Structure` order, at fixed grid points.
    pub forces: Vec<[f64; 3]>,
    /// Stress `Σ_γη = Σ_K Σ_p f_{K,γ}(r_p) (r_p - R_K)_η` (Hartree), indexed `[γ][η]`, where
    /// `f_K(r_p)` is the summand of `F_K` and `r_p - R_K` is the vector to the periodic image of
    /// `K` whose sphere contains the point (`energy-force.md`, "Relation to the force kernels").
    /// It is the strain derivative of the term when atoms and grid points move with the cell, for
    /// the movement of these functions only: the volume, Hartree-kernel and GGA terms are in
    /// [`crate::stress`]. Not symmetrized.
    pub stress: [[f64; 3]; 3],
}

/// Force and stress of one atom in one grid term.
#[derive(Clone, Copy, Default)]
struct AtomTerm {
    force: [f64; 3],
    stress: [[f64; 3]; 3],
}

impl AtomTerm {
    /// Number of values in the reduction buffer.
    const LEN: usize = 12;

    /// Adds the force summand `f` of the sphere point at `disp = r_p - R_K`.
    #[inline]
    fn add_point(&mut self, f: [f64; 3], disp: [f64; 3]) {
        for (dst, x) in self.force.iter_mut().zip(f) {
            *dst += x;
        }
        self.add_point_stress(f, disp);
    }

    #[inline]
    fn add_point_stress(&mut self, f: [f64; 3], disp: [f64; 3]) {
        for (row, x) in self.stress.iter_mut().zip(f) {
            for (dst, d) in row.iter_mut().zip(disp) {
                *dst += x * d;
            }
        }
    }

    fn scaled(self, scale: f64) -> Self {
        Self {
            force: self.force.map(|x| scale * x),
            stress: self.stress.map(|row| row.map(|x| scale * x)),
        }
    }
}

/// Deterministic ordered all-reduce of the per-atom terms. The stress is reduced per atom and
/// then summed in atom order, so that it does not depend on how the atoms are distributed.
fn reduce_atom_terms<C: Comm>(comm: &C, local: &[AtomTerm]) -> GridForces {
    let mut flat = Vec::with_capacity(AtomTerm::LEN * local.len());
    for term in local {
        flat.extend_from_slice(&term.force);
        flat.extend_from_slice(term.stress.as_flattened());
    }
    let mut global = vec![0.0f64; flat.len()];
    if !flat.is_empty() {
        comm.allreduce_ordered(&flat, &mut global);
    }
    let mut out = GridForces {
        forces: Vec::with_capacity(local.len()),
        stress: [[0.0; 3]; 3],
    };
    for atom in global.as_chunks::<{ AtomTerm::LEN }>().0 {
        out.forces.push([atom[0], atom[1], atom[2]]);
        for (dst, x) in out.stress.as_flattened_mut().iter_mut().zip(&atom[3..]) {
            *dst += x;
        }
    }
    out
}

/// Deterministic ordered all-reduce of a per-atom force array replicated on every rank.
fn allreduce_forces<C: Comm>(comm: &C, local: Vec<[f64; 3]>) -> Vec<[f64; 3]> {
    let n_atoms = local.len();
    if n_atoms == 0 {
        return Vec::new();
    }
    let mut flat = Vec::with_capacity(3 * n_atoms);
    for f in &local {
        flat.extend_from_slice(f);
    }
    let mut global = vec![0.0f64; 3 * n_atoms];
    comm.allreduce_ordered(&flat, &mut global);
    global.as_chunks::<3>().0.to_vec()
}

/// Adds `a_γ b_η` to `stress[γ][η]`.
#[inline]
fn add_outer(stress: &mut [[f64; 3]; 3], a: [f64; 3], b: [f64; 3]) {
    for (row, &a_g) in stress.iter_mut().zip(&a) {
        for (dst, &b_h) in row.iter_mut().zip(&b) {
            *dst += a_g * b_h;
        }
    }
}

/// Deterministic ordered all-reduce of a stress tensor.
fn allreduce_stress<C: Comm>(comm: &C, local: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut global = [[0.0f64; 3]; 3];
    comm.allreduce_ordered(local.as_flattened(), global.as_flattened_mut());
    global
}

/// Validates the communicator, sphere plan, and sphere geometry shared by all force kernels.
fn validate_force_plan<C: Comm>(
    comm: &C,
    spheres: &AtomSpheres,
    plan: &SpherePlan,
) -> Result<(), GridError> {
    check_comm(comm, plan.rank(), plan.grid_partition().n_ranks())?;
    validate_driver_plan(spheres, plan)
}

/// Agrees on the input validation of all ranks before the first collective exchange, and on the
/// number of spin channels, which decides how many exchanges follow. `local` is the validated
/// spin count of this rank. Collective.
pub(crate) fn agree_on_inputs<C: Comm>(
    comm: &C,
    local: Result<usize, GridError>,
) -> Result<usize, GridError> {
    let n_spin = agree(comm, local)?;
    let counts = comm.allgather_count(n_spin);
    if counts.iter().any(|&c| c != n_spin) {
        return Err(GridError::GridMismatch {
            detail: format!("the ranks passed different spin counts {counts:?}"),
        });
    }
    Ok(n_spin)
}

/// Evaluates `W_{αm} = Σ_β ρ_{αβ} φ_{Jβ}(m)` via `tenferro-einsum`, returning column-major
/// `[n_i, n_active]` values.
fn eval_pair_weight(
    engine: &mut CpuEngine,
    n_i: usize,
    n_j: usize,
    phi_j_t: &Tensor,
    rho_block: &[f64],
) -> Result<Vec<f64>, GridError> {
    #[cfg(test)]
    tests::late_failure::injected_failure()?;
    let rho_t = Tensor::from_vec_col_major(vec![n_i, n_j], rho_block.to_vec()).map_err(|e| {
        GridError::Contraction {
            detail: format!("failed to build rho block tensor [{n_i}, {n_j}]: {e}"),
        }
    })?;
    let w = [&rho_t, phi_j_t]
        .einsum("ij,jm->im", engine)
        .map_err(|e| GridError::Contraction {
            detail: format!("einsum ij,jm->im failed for [{n_i}, {n_j}]: {e}"),
        })?;
    let slice = w.as_slice::<f64>().map_err(|e| GridError::Contraction {
        detail: format!("failed to read f64 slice from force einsum output: {e}"),
    })?;
    Ok(slice.to_vec())
}

/// Adds `v_p Σ_α W_{αm} ∇φ_α(r_p)` over the points `(m, p)` of one pair and spin to `term`.
/// `weight` is `W_{αm}` (column-major, `n_i` rows), `grad` holds `n_i` gradients per sphere point.
fn add_basis_points(
    points: impl Iterator<Item = (usize, usize)>,
    n_i: usize,
    weight: &[f64],
    grad: &[[f64; 3]],
    potential: &[f64],
    disps: &[[f64; 3]],
    term: &mut AtomTerm,
) {
    let mut contrib = [0.0f64; 3];
    // contraction-kernel-ok: scalar three-component accumulation over sphere points whose stress
    // needs the point-wise force summand; the dense contraction with the density matrix is in
    // `eval_pair_weight`.
    for (m, pt) in points {
        let v = potential[pt];
        if v == 0.0 {
            continue;
        }
        let w_pt = &weight[m * n_i..(m + 1) * n_i];
        let g_pt = &grad[pt * n_i..(pt + 1) * n_i];
        let mut f_pt = [0.0f64; 3];
        for (&w, g) in w_pt.iter().zip(g_pt) {
            for axis in 0..3 {
                let f = v * w * g[axis];
                contrib[axis] += f;
                f_pt[axis] += f;
            }
        }
        term.add_point_stress(f_pt, disps[pt]);
    }
    for (dst, x) in term.force.iter_mut().zip(contrib) {
        *dst += x;
    }
}

/// Force on every atom, and stress, from the movement of basis functions at fixed density
/// matrix `ρ` (`energy-force.md`, "Derivatives of grid terms", item 1):
///
/// ```text
/// F_K = +2 g_s ΔV Σ_p Σ_σ V_σ(r_p) Σ_α ∇φ_{Kα}(r_p - R_K)
///       Σ_{Jβ} ρ^σ_{Kα,Jβ} φ_{Jβ}(r_p - R_J - L)
/// ```
///
/// `potential` holds the effective potential `V_σ = δV_H + v_{xc,σ}` (plus `V_NA` when
/// `scf.ProExpn.VNA off`), with the same spin count as `rho` (`g_s = 2` for `n_spin == 1`,
/// `g_s = 1` for `n_spin == 2`). The density matrix is assumed symmetric in the sense of
/// `energy-force.md` (the factor 2 combines row `K` and its transpose). Orbital gradients are
/// evaluated on the fly from the same radial interpolant used for the orbital values and
/// `real_ylm_with_gradient`.
///
/// Returns the forces and the stress of this term ([`GridForces`]).
///
/// # Errors
///
/// * [`GridError::PeerRankFailed`] if another rank fails; the ranks agree on this before each
///   collective exchange that a failed rank would miss.
/// * [`GridError::CommMismatch`] / [`GridError::GridMismatch`] if `comm`, `spheres`, `plan`,
///   `structure`, `species`, `rho`, or `potential` disagree.
/// * [`GridError::MissingOrbitalCache`] if `spheres` was built without cached row orbitals.
/// * [`GridError::Structure`] if `structure` references an out-of-range species.
/// * [`GridError::Contraction`] if `tenferro-einsum` reports an error.
pub fn compute_basis_grid_forces<C: Comm>(
    comm: &C,
    structure: &Structure,
    species: &[SpeciesData],
    spheres: &AtomSpheres,
    plan: &SpherePlan,
    rho: &BlockMatrix<f64>,
    potential: &RealField,
) -> Result<GridForces, GridError> {
    let valid = (|| {
        validate_force_plan(comm, spheres, plan)?;
        validate_block_sphere_inputs(structure, species, spheres, rho.graph(), rho.layout(), rho)?;
        if potential.spec() != spheres.spec() {
            return Err(GridError::GridMismatch {
                detail: "effective potential GridSpec does not match AtomSpheres GridSpec"
                    .to_string(),
            });
        }
        if potential.n_spin() != rho.n_spin() {
            return Err(GridError::GridMismatch {
                detail: format!(
                    "effective potential n_spin ({}) != density matrix n_spin ({})",
                    potential.n_spin(),
                    rho.n_spin()
                ),
            });
        }
        plan.validate_field_and_comm(comm, potential, Spin::new(0))?;
        Ok(rho.n_spin())
    })();
    let n_spin = agree_on_inputs(comm, valid)?;
    let n_total_pts = spheres.n_points();
    let mut sphere_potential = vec![0.0f64; n_spin * n_total_pts];
    for s in 0..n_spin {
        let dst = &mut sphere_potential[s * n_total_pts..(s + 1) * n_total_pts];
        plan.gather_into(comm, potential, Spin::new(s), dst)?;
    }

    // The contractions below can fail on one rank: the ranks agree again before the reduction.
    let local = (|| -> Result<Vec<AtomTerm>, GridError> {
        let dv = spheres.spec().voxel_volume();
        let g_s = if n_spin == 1 { 2.0 } else { 1.0 };
        let precision = spheres.precision();
        let mut engine = CpuEngine::serial();
        let mut terms = vec![AtomTerm::default(); structure.n_atoms()];

        let mut grad_i: Vec<[f64; 3]> = Vec::new();
        let mut active_pts: Vec<usize> = Vec::new();
        let mut phi_j_buf: Vec<f64> = Vec::new();
        let mut local_pair_idx = 0usize;

        for (li, &atom_i) in spheres.local_atoms().iter().enumerate() {
            let atom_range = spheres.atom_range(li);
            let atom_start = atom_range.start;
            let n_pts_i = atom_range.len();
            let row_disps = spheres.atom_point_disps(li);
            let row_orbs = spheres
                .atom_orbital_values(li)
                .ok_or(GridError::MissingOrbitalCache)?;
            let n_i = spheres.atom_n_orbitals(li);
            let sp_i = &species[structure.species(atom_i).index()];

            grad_i.clear();
            if n_pts_i > 0 && n_i > 0 {
                grad_i.resize(n_pts_i * n_i, [0.0; 3]);
                eval_species_orbitals_gradient_batch(sp_i, row_disps, &mut grad_i);
            }

            let self_tensor = if n_pts_i > 0 && n_i > 0 {
                Some(
                    Tensor::from_vec_col_major(vec![n_i, n_pts_i], row_orbs.to_vec()).map_err(
                        |e| GridError::Contraction {
                            detail: format!(
                                "failed to build self-pair row tensor [{n_i}, {n_pts_i}]: {e}"
                            ),
                        },
                    )?,
                )
            } else {
                None
            };

            let mut term = AtomTerm::default();
            for pair in rho.graph().row_pairs(atom_i) {
                debug_assert_eq!(rho.local_pairs()[local_pair_idx], pair);
                let col_atom = rho.graph().pair_col(pair);
                let cell = rho.graph().pair_cell(pair);
                let col_sp = &species[structure.species(col_atom).index()];
                let n_j = col_sp.num_basis_functions();

                if n_pts_i == 0 || n_i == 0 || n_j == 0 {
                    local_pair_idx += 1;
                    continue;
                }

                if col_atom == atom_i && cell == Cell::new([0, 0, 0]) {
                    let phi_j_t = self_tensor
                        .as_ref()
                        .expect("n_pts_i > 0 and n_i > 0 guarantees self_tensor is Some");
                    for s in 0..n_spin {
                        let rho_blk = rho.local_block(Spin::new(s), local_pair_idx);
                        let w = eval_pair_weight(&mut engine, n_i, n_j, phi_j_t, rho_blk)?;
                        let pot_s = &sphere_potential
                            [s * n_total_pts + atom_start..s * n_total_pts + atom_start + n_pts_i];
                        add_basis_points(
                            (0..n_pts_i).map(|pt| (pt, pt)),
                            n_i,
                            &w,
                            &grad_i,
                            pot_s,
                            row_disps,
                            &mut term,
                        );
                    }
                } else {
                    let tau_ij = structure.displacement(atom_i, col_atom, cell);
                    let rc_j = col_sp.cutoff_radius();
                    let rc_j2 = rc_j * rc_j;

                    active_pts.clear();
                    phi_j_buf.clear();
                    for (pt, &d_i) in row_disps.iter().enumerate() {
                        let d_j = [d_i[0] - tau_ij[0], d_i[1] - tau_ij[1], d_i[2] - tau_ij[2]];
                        let dist2 = d_j[0] * d_j[0] + d_j[1] * d_j[1] + d_j[2] * d_j[2];
                        if dist2 < rc_j2 {
                            active_pts.push(pt);
                            let start = phi_j_buf.len();
                            phi_j_buf.resize(start + n_j, 0.0);
                            eval_species_orbitals_at(
                                col_sp,
                                d_j,
                                precision,
                                &mut phi_j_buf[start..start + n_j],
                            );
                        }
                    }
                    let n_active = active_pts.len();
                    if n_active > 0 {
                        let phi_j_t = Tensor::from_vec_col_major(
                            vec![n_j, n_active],
                            phi_j_buf.clone(),
                        )
                        .map_err(|e| GridError::Contraction {
                            detail: format!(
                                "failed to build active phi_j tensor [{n_j}, {n_active}]: {e}"
                            ),
                        })?;
                        for s in 0..n_spin {
                            let rho_blk = rho.local_block(Spin::new(s), local_pair_idx);
                            let w = eval_pair_weight(&mut engine, n_i, n_j, &phi_j_t, rho_blk)?;
                            let pot_s = &sphere_potential[s * n_total_pts + atom_start
                                ..s * n_total_pts + atom_start + n_pts_i];
                            add_basis_points(
                                active_pts.iter().copied().enumerate(),
                                n_i,
                                &w,
                                &grad_i,
                                pot_s,
                                row_disps,
                                &mut term,
                            );
                        }
                    }
                }

                local_pair_idx += 1;
            }
            let scale = 2.0 * g_s * dv;
            terms[atom_i.index()] = term.scaled(scale);
        }
        debug_assert_eq!(local_pair_idx, rho.n_local_pairs());
        Ok(terms)
    })();
    let terms = agree(comm, local)?;
    Ok(reduce_atom_terms(comm, &terms))
}

/// Force on every atom, and stress, from the movement of the atomic density `n^a` in `δn`
/// (`energy-force.md`, "Derivatives of grid terms", item 2):
///
/// ```text
/// F_K = -ΔV Σ_p δV_H(r_p) ∇n^a_K(r_p - R_K)
/// ```
///
/// `delta_v_h` is the difference-density Hartree potential (`n_spin == 1`). The gradient is the
/// derivative of the same radial interpolant that builds `n^a` in [`crate::build_atomic_density`].
///
/// # Errors
///
/// * [`GridError::PeerRankFailed`] if another rank fails; the ranks agree on this before each
///   collective exchange that a failed rank would miss.
/// * [`GridError::CommMismatch`] / [`GridError::GridMismatch`] if `comm`, `structure`, `tables`,
///   `spheres`, `plan`, or `delta_v_h` disagree.
/// * [`GridError::InvalidParameter`] if `delta_v_h.n_spin() != 1`.
/// * [`GridError::Structure`] if `structure` references an out-of-range species.
pub fn compute_atomic_density_grid_forces<C: Comm>(
    comm: &C,
    structure: &Structure,
    tables: &[SpeciesGridTables],
    spheres: &AtomSpheres,
    plan: &SpherePlan,
    delta_v_h: &RealField,
) -> Result<GridForces, GridError> {
    let valid = (|| {
        validate_force_plan(comm, spheres, plan)?;
        validate_constant_inputs(structure, tables, spheres, plan)?;
        if delta_v_h.n_spin() != 1 {
            return Err(GridError::InvalidParameter {
                detail: format!(
                    "delta_v_h must have n_spin == 1, got {}",
                    delta_v_h.n_spin()
                ),
            });
        }
        if delta_v_h.spec() != spheres.spec() {
            return Err(GridError::GridMismatch {
                detail: "delta_v_h GridSpec does not match AtomSpheres GridSpec".to_string(),
            });
        }
        plan.validate_field_and_comm(comm, delta_v_h, Spin::new(0))?;
        Ok(delta_v_h.n_spin())
    })();
    agree_on_inputs(comm, valid)?;
    let n_pts = spheres.n_points();
    let mut sphere_v = vec![0.0f64; n_pts];
    plan.gather_into(comm, delta_v_h, Spin::new(0), &mut sphere_v)?;

    let dv = spheres.spec().voxel_volume();
    let mut terms = vec![AtomTerm::default(); structure.n_atoms()];
    for (li, &atom) in spheres.local_atoms().iter().enumerate() {
        let table = &tables[structure.species(atom).index()];
        let range = spheres.atom_range(li);
        let disps = spheres.atom_point_disps(li);
        let mut term = AtomTerm::default();
        for (q, &disp) in disps.iter().enumerate() {
            let (_, df) = table.eval_atomic_density_with_derivative(vec_norm(disp));
            let grad = radial_gradient(disp, df);
            let w = -dv * sphere_v[range.start + q];
            term.add_point(grad.map(|g| w * g), disp);
        }
        terms[atom.index()] = term;
    }
    Ok(reduce_atom_terms(comm, &terms))
}

/// Force on every atom, and stress, from the movement of the partial-core density
/// (`energy-force.md`, "Derivatives of grid terms", item 3):
///
/// ```text
/// F_K = +ΔV Σ_p Σ_σ v_{xc,σ}(r_p) ∇n^{pcc}_{K,σ}(r_p - R_K)
/// ```
///
/// `v_xc` has the same spin count as the energy (`n_spin == 1` or `2`). For each species the
/// per-spin share `n^{pcc}_{K,σ}` follows `open_core` (`PccOpenCore::spin_weights`), matching
/// [`crate::build_pcc_density`]; the `n_spin == 1` channel carries half the partial core per
/// spin and is doubled by `g_s = 2`. The gradient is the derivative of the same grid radial
/// interpolant that builds `n^pcc` in [`crate::build_pcc_density`].
///
/// # Errors
///
/// * [`GridError::PeerRankFailed`] if another rank fails; the ranks agree on this before each
///   collective exchange that a failed rank would miss.
/// * [`GridError::CommMismatch`] / [`GridError::GridMismatch`] if `comm`, `structure`, `tables`,
///   `open_core`, `spheres`, `plan`, or `v_xc` disagree.
/// * [`GridError::InvalidSpinCount`] if `v_xc.n_spin()` is not `1` or `2`.
/// * [`GridError::InvalidParameter`] if `open_core.len() != tables.len()`, or if any non-balanced
///   `PccOpenCore` is used with `n_spin == 1`.
/// * [`GridError::Structure`] if `structure` references an out-of-range species.
pub fn compute_partial_core_grid_forces<C: Comm>(
    comm: &C,
    structure: &Structure,
    tables: &[SpeciesGridTables],
    open_core: &[PccOpenCore],
    spheres: &AtomSpheres,
    plan: &SpherePlan,
    v_xc: &RealField,
) -> Result<GridForces, GridError> {
    let valid = (|| {
        validate_force_plan(comm, spheres, plan)?;
        validate_constant_inputs(structure, tables, spheres, plan)?;
        let n_spin = v_xc.n_spin();
        if n_spin != 1 && n_spin != 2 {
            return Err(GridError::InvalidSpinCount { n_spin });
        }
        if open_core.len() != tables.len() {
            return Err(GridError::InvalidParameter {
                detail: format!(
                    "open_core length ({}) does not match species tables length ({})",
                    open_core.len(),
                    tables.len()
                ),
            });
        }
        if n_spin == 1 && open_core.iter().any(|&oc| oc != PccOpenCore::Balanced) {
            return Err(GridError::InvalidParameter {
            detail: "scf.pcc.opencore (+1/-1) is only valid for spin-polarized calculations (n_spin = 2)"
                .to_string(),
        });
        }
        if v_xc.spec() != spheres.spec() {
            return Err(GridError::GridMismatch {
                detail: "v_xc GridSpec does not match AtomSpheres GridSpec".to_string(),
            });
        }
        plan.validate_field_and_comm(comm, v_xc, Spin::new(0))?;
        Ok(n_spin)
    })();
    let n_spin = agree_on_inputs(comm, valid)?;
    let n_pts = spheres.n_points();
    let mut sphere_v = vec![0.0f64; n_spin * n_pts];
    for s in 0..n_spin {
        let dst = &mut sphere_v[s * n_pts..(s + 1) * n_pts];
        plan.gather_into(comm, v_xc, Spin::new(s), dst)?;
    }

    let dv = spheres.spec().voxel_volume();
    let g_s = if n_spin == 1 { 2.0 } else { 1.0 };
    let mut terms = vec![AtomTerm::default(); structure.n_atoms()];
    for (li, &atom) in spheres.local_atoms().iter().enumerate() {
        let sp_id = structure.species(atom).index();
        let table = &tables[sp_id];
        let weights = open_core[sp_id].spin_weights();
        let range = spheres.atom_range(li);
        let disps = spheres.atom_point_disps(li);
        let mut term = AtomTerm::default();
        for (q, &disp) in disps.iter().enumerate() {
            let (_, df) = table.eval_pcc_density_with_derivative(vec_norm(disp));
            let grad = radial_gradient(disp, df);
            let pt = range.start + q;
            let mut v_weighted = 0.0f64;
            for s in 0..n_spin {
                v_weighted += g_s * weights[s] * sphere_v[s * n_pts + pt];
            }
            let w = dv * v_weighted;
            term.add_point(grad.map(|g| w * g), disp);
        }
        terms[atom.index()] = term;
    }
    Ok(reduce_atom_terms(comm, &terms))
}

/// Force on every atom, and stress, from the movement of the grid neutral-atom potential `V_NA`
/// in grid mode (`energy-force.md`, "Derivatives of grid terms", item 4):
///
/// ```text
/// F_K = +ΔV Σ_p n(r_p) ∇V_{NA,K}(r_p - R_K)
/// ```
///
/// `density` holds the valence electron density (`n_spin == 1` stores `n/2`, so `n = 2 n_0`;
/// `n_spin == 2` stores `[n_↑, n_↓]`). The gradient is the derivative of the same radial
/// interpolant that builds `V_NA` in [`crate::build_v_na_grid`].
///
/// # Errors
///
/// * [`GridError::PeerRankFailed`] if another rank fails; the ranks agree on this before each
///   collective exchange that a failed rank would miss.
/// * [`GridError::CommMismatch`] / [`GridError::GridMismatch`] if `comm`, `structure`, `tables`,
///   `spheres`, `plan`, or `density` disagree.
/// * [`GridError::InvalidSpinCount`] if `density.n_spin()` is not `1` or `2`.
/// * [`GridError::Structure`] if `structure` references an out-of-range species.
pub fn compute_v_na_grid_forces<C: Comm>(
    comm: &C,
    structure: &Structure,
    tables: &[SpeciesGridTables],
    spheres: &AtomSpheres,
    plan: &SpherePlan,
    density: &RealField,
) -> Result<GridForces, GridError> {
    let valid = (|| {
        validate_force_plan(comm, spheres, plan)?;
        validate_constant_inputs(structure, tables, spheres, plan)?;
        let n_spin = density.n_spin();
        if n_spin != 1 && n_spin != 2 {
            return Err(GridError::InvalidSpinCount { n_spin });
        }
        if density.spec() != spheres.spec() {
            return Err(GridError::GridMismatch {
                detail: "density GridSpec does not match AtomSpheres GridSpec".to_string(),
            });
        }
        plan.validate_field_and_comm(comm, density, Spin::new(0))?;
        Ok(n_spin)
    })();
    let n_spin = agree_on_inputs(comm, valid)?;
    let n_pts = spheres.n_points();
    let mut sphere_n = vec![0.0f64; n_pts];
    let mut spin_buf = vec![0.0f64; n_pts];
    for s in 0..n_spin {
        spin_buf.fill(0.0);
        plan.gather_into(comm, density, Spin::new(s), &mut spin_buf)?;
        let scale = if n_spin == 1 { 2.0 } else { 1.0 };
        for (dst, &v) in sphere_n.iter_mut().zip(&spin_buf) {
            *dst += scale * v;
        }
    }

    let dv = spheres.spec().voxel_volume();
    let mut terms = vec![AtomTerm::default(); structure.n_atoms()];
    for (li, &atom) in spheres.local_atoms().iter().enumerate() {
        let table = &tables[structure.species(atom).index()];
        let range = spheres.atom_range(li);
        let disps = spheres.atom_point_disps(li);
        let mut term = AtomTerm::default();
        for (q, &disp) in disps.iter().enumerate() {
            let (_, df) = table.eval_v_na_with_derivative(vec_norm(disp));
            let grad = radial_gradient(disp, df);
            let w = dv * sphere_n[range.start + q];
            term.add_point(grad.map(|g| w * g), disp);
        }
        terms[atom.index()] = term;
    }
    Ok(reduce_atom_terms(comm, &terms))
}

/// Evaluates `n̂(r) = n^a(r) + n^{pcc}(r)` and `d n̂/dr` using the atom-centred partial-core
/// table of `E_xc^(0)` (`grid-poisson-xc.md` §4.7 rule 2).
#[inline]
fn atom_centered_n_hat_with_derivative(table: &SpeciesGridTables, r: f64) -> (f64, f64) {
    let (na, dna) = table.eval_atomic_density_with_derivative(r);
    let (npcc, dnpcc) = table.eval_atom_centered_pcc_density_with_derivative(r);
    (na + npcc, dna + dnpcc)
}

/// Force on every atom from the grid term of the atomic-density XC correction
/// (`energy-force.md`, "Derivatives of grid terms", item 5; `grid-poisson-xc.md` §4.7, §6):
///
/// ```text
/// F_K = -ΔV Σ_p v^CA(n̂(r_p)) ∇n̂_K(r_p - R_K),
/// n̂ = n^a + n^pcc,   n̂_K = n^a_K + n^pcc_K,   v^CA = d(n ε^CA)/dn.
/// ```
///
/// `atomic_density` is the total `n^a` field (`n_spin == 1`); `pcc_density` is the per-spin
/// `n^pcc` field (`n_spin == 1` stores half per spin, `n_spin == 2` stores both channels, and
/// their sum is the total `n^pcc`). The gradient of `n̂_K` is the derivative of the VPS-table
/// radial interpolant used for the grid term (`grid-poisson-xc.md` §4.7 rule 1).
///
/// Returns one `[f64; 3]` force per atom in `Structure` order, replicated on every rank via an
/// ordered reduction.
///
/// # Errors
///
/// * [`GridError::PeerRankFailed`] if another rank fails; the ranks agree on this before each
///   collective exchange that a failed rank would miss.
/// * [`GridError::CommMismatch`] / [`GridError::GridMismatch`] if `comm`, `structure`, `tables`,
///   `spheres`, `plan`, `atomic_density`, or `pcc_density` disagree.
/// * [`GridError::InvalidParameter`] if `atomic_density.n_spin() != 1`.
/// * [`GridError::InvalidSpinCount`] if `pcc_density.n_spin()` is not `1` or `2`.
/// * [`GridError::Structure`] if `structure` references an out-of-range species.
pub fn compute_atomic_xc_grid_term_forces<C: Comm>(
    comm: &C,
    structure: &Structure,
    tables: &[SpeciesGridTables],
    spheres: &AtomSpheres,
    plan: &SpherePlan,
    atomic_density: &RealField,
    pcc_density: &RealField,
) -> Result<Vec<[f64; 3]>, GridError> {
    let local = atomic_xc_grid_term_local(
        comm,
        structure,
        tables,
        spheres,
        plan,
        atomic_density,
        pcc_density,
    )?;
    Ok(allreduce_forces(comm, local.forces))
}

/// Forces and stress of the grid term `-E_xc^{grid,0}` of the atomic-density XC correction, in one
/// pass over the atom spheres (`energy-force.md`, "Stress", row "Atomic-density correction", grid
/// part; `grid-poisson-xc.md` §4.7):
///
/// ```text
/// Σ_γη = -δ_γη ΔV Σ_p n̂ ε^CA(n̂) - ΔV Σ_p v^CA(n̂) ∂n̂/∂ε_γη,
/// ∂n̂/∂ε_γη = Σ_K ∂_γ n̂_K(r_p - R_K) (r_p - R_K)_η.
/// ```
///
/// The grid points and the grid origin are strained together with the cell and the atoms, at fixed
/// division numbers. `r_p - R_K` is the vector to the periodic image that the sphere point belongs
/// to. The gradient is that of the VPS-table interpolant (`grid-poisson-xc.md` §4.7 rule 1).
///
/// The result is replicated on every rank. The forces are bitwise those of
/// [`compute_atomic_xc_grid_term_forces`].
///
/// # Errors
///
/// Those of [`compute_atomic_xc_grid_term_forces`].
pub fn compute_atomic_xc_grid_term_forces_and_stress<C: Comm>(
    comm: &C,
    structure: &Structure,
    tables: &[SpeciesGridTables],
    spheres: &AtomSpheres,
    plan: &SpherePlan,
    atomic_density: &RealField,
    pcc_density: &RealField,
) -> Result<ForcesAndStress, GridError> {
    let local = atomic_xc_grid_term_local(
        comm,
        structure,
        tables,
        spheres,
        plan,
        atomic_density,
        pcc_density,
    )?;
    let forces = allreduce_forces(comm, local.forces);
    let mut stress = allreduce_stress(comm, &local.stress);
    // Volume term: the energy itself. The ranks agreed above on everything this call validates, so
    // no rank returns before its reduction.
    let grid_energy = compute_atomic_xc_grid_term(comm, atomic_density, pcc_density)?;
    for (axis, row) in stress.iter_mut().enumerate() {
        row[axis] -= grid_energy;
    }
    Ok(ForcesAndStress { forces, stress })
}

/// This rank's share of the forces of [`compute_atomic_xc_grid_term_forces`] and of the
/// moving-density part of the stress (no volume term). Collective: validates, then gathers `n̂`.
fn atomic_xc_grid_term_local<C: Comm>(
    comm: &C,
    structure: &Structure,
    tables: &[SpeciesGridTables],
    spheres: &AtomSpheres,
    plan: &SpherePlan,
    atomic_density: &RealField,
    pcc_density: &RealField,
) -> Result<ForcesAndStress, GridError> {
    let valid = (|| {
        validate_force_plan(comm, spheres, plan)?;
        validate_constant_inputs(structure, tables, spheres, plan)?;
        if atomic_density.n_spin() != 1 {
            return Err(GridError::InvalidParameter {
                detail: format!(
                    "atomic_density n^a must have n_spin == 1 (total density), got {}",
                    atomic_density.n_spin()
                ),
            });
        }
        let pcc_spin = pcc_density.n_spin();
        if pcc_spin != 1 && pcc_spin != 2 {
            return Err(GridError::InvalidSpinCount { n_spin: pcc_spin });
        }
        if atomic_density.spec() != spheres.spec() || pcc_density.spec() != spheres.spec() {
            return Err(GridError::GridMismatch {
                detail:
                    "atomic-density XC correction force fields do not match AtomSpheres GridSpec"
                        .to_string(),
            });
        }
        if atomic_density.partition() != pcc_density.partition()
            || atomic_density.rank() != pcc_density.rank()
        {
            return Err(GridError::GridMismatch {
                detail: "atomic_density and pcc_density have incompatible grid partitions or ranks"
                    .to_string(),
            });
        }
        plan.validate_field_and_comm(comm, atomic_density, Spin::new(0))?;
        plan.validate_field_and_comm(comm, pcc_density, Spin::new(0))?;
        Ok(pcc_spin)
    })();
    let pcc_spin = agree_on_inputs(comm, valid)?;
    let n_pts = spheres.n_points();
    let mut sphere_na = vec![0.0f64; n_pts];
    plan.gather_into(comm, atomic_density, Spin::new(0), &mut sphere_na)?;
    let mut sphere_pcc = vec![0.0f64; n_pts];
    let mut spin_buf = vec![0.0f64; n_pts];
    if pcc_spin == 1 {
        plan.gather_into(comm, pcc_density, Spin::new(0), &mut spin_buf)?;
        for (dst, &v) in sphere_pcc.iter_mut().zip(&spin_buf) {
            *dst = 2.0 * v;
        }
    } else {
        for s in 0..2 {
            plan.gather_into(comm, pcc_density, Spin::new(s), &mut spin_buf)?;
            for (dst, &v) in sphere_pcc.iter_mut().zip(&spin_buf) {
                *dst += v;
            }
        }
    }

    let dv = spheres.spec().voxel_volume();
    let mut forces = vec![[0.0; 3]; structure.n_atoms()];
    let mut stress = [[0.0f64; 3]; 3];
    for (li, &atom) in spheres.local_atoms().iter().enumerate() {
        let table = &tables[structure.species(atom).index()];
        let range = spheres.atom_range(li);
        let disps = spheres.atom_point_disps(li);
        let mut force = [0.0f64; 3];
        // contraction-kernel-ok: scalar three-component force accumulation over sphere points;
        // this is a weighted sum of radial gradients, not a dense tensor contraction.
        for (q, &disp) in disps.iter().enumerate() {
            let pt = range.start + q;
            let n_hat = sphere_na[pt] + sphere_pcc[pt];
            let v_ca = eval_lda_ca_pz(n_hat).v_xc[0];
            if v_ca == 0.0 {
                continue;
            }
            let r = vec_norm(disp);
            let (_, dna) = table.eval_atomic_density_with_derivative(r);
            let (_, dpcc) = table.eval_pcc_density_with_derivative(r);
            let grad = radial_gradient(disp, dna + dpcc);
            let w = -dv * v_ca;
            force[0] += w * grad[0];
            force[1] += w * grad[1];
            force[2] += w * grad[2];
            add_outer(&mut stress, [w * grad[0], w * grad[1], w * grad[2]], disp);
        }
        forces[atom.index()] = force;
    }
    Ok(ForcesAndStress { forces, stress })
}

/// Force on every atom from the atom-centred quadrature term of the atomic-density XC correction
/// (`energy-force.md`, "Derivatives of grid terms", item 5; `grid-poisson-xc.md` §4.7, §6):
///
/// ```text
/// F_J += +∫ n̂_I(x) (dε^CA/dn)(n̂(R_I + x)) ∇n̂_J(R_I + x - R_J) d³x,
/// F_I -= same,
/// n̂ = n^a + n^pcc.
/// ```
///
/// The quadrature points move with the central atom `I`, so each neighbour image `(J, L)` gives
/// the opposite pair force on `I`. Both the weight `n̂_I` and the neighbour `n̂_J` use the
/// PAO-grid partial-core interpolant of `E_xc^(0)` (`grid-poisson-xc.md` §4.7 rule 2). Neighbours
/// are found from the species table cutoffs with the same `PairGraph` rule as
/// [`crate::compute_atomic_xc_quadrature_term`].
///
/// Returns one `[f64; 3]` force per atom in `Structure` order, replicated on every rank via an
/// ordered reduction.
///
/// # Errors
///
/// * [`GridError::PeerRankFailed`] if another rank fails; the ranks agree on this before each
///   collective exchange that a failed rank would miss.
/// * [`GridError::Structure`] if an atom's species is out of range or the neighbour graph
///   cannot be built from the table cutoffs.
/// * [`GridError::InvalidParameter`] if `quadrature.n_radial == 0`, `quadrature.n_lebedev` is
///   unsupported, or `roots_legendre` fails.
/// * [`GridError::CommMismatch`] / [`GridError::GridMismatch`] if `comm`, `structure`, `graph`,
///   `atom_partition`, and `tables` are inconsistent.
pub fn compute_atomic_xc_quadrature_term_forces<C: Comm>(
    comm: &C,
    structure: &Structure,
    graph: &PairGraph,
    atom_partition: &AtomPartition,
    tables: &[SpeciesGridTables],
    quadrature: AtomicXcQuadrature,
) -> Result<Vec<[f64; 3]>, GridError> {
    let local = atomic_xc_quadrature_term_local(
        comm,
        structure,
        graph,
        atom_partition,
        tables,
        quadrature,
    )?;
    Ok(allreduce_forces(comm, local.forces))
}

/// Forces and stress of the atom-centred quadrature term `E_xc^(0)` of the atomic-density XC
/// correction, in one pass over the quadrature points (`energy-force.md`, "Stress", row
/// "Atomic-density correction", atom-centered part; `grid-poisson-xc.md` §4.7):
///
/// ```text
/// Σ_γη = Σ_I Σ_{(J,L)≠(I,0)} (∂E_I/∂τ_γ) τ_η,   τ = R_J + L - R_I,
/// ∂E_I/∂τ_γ = -∫ n̂_I(x) (dε^CA/dn) ∂_γ n̂_J(x - τ) d³x.
/// ```
///
/// The quadrature sphere around `I` is not strained; only the vectors `τ` to the neighbours
/// change. There is therefore no volume term. The neighbours include the periodic images of `I`,
/// which exert no force but do contribute to the stress. The gradient is that of the PAO-grid
/// partial-core interpolant (`grid-poisson-xc.md` §4.7 rule 2).
///
/// The result is replicated on every rank. The forces are bitwise those of
/// [`compute_atomic_xc_quadrature_term_forces`]. The stress is symmetric only up to the error of
/// the angular quadrature, because a finite Lebedev rule is not rotationally invariant.
///
/// # Errors
///
/// Those of [`compute_atomic_xc_quadrature_term_forces`].
pub fn compute_atomic_xc_quadrature_term_forces_and_stress<C: Comm>(
    comm: &C,
    structure: &Structure,
    graph: &PairGraph,
    atom_partition: &AtomPartition,
    tables: &[SpeciesGridTables],
    quadrature: AtomicXcQuadrature,
) -> Result<ForcesAndStress, GridError> {
    let local = atomic_xc_quadrature_term_local(
        comm,
        structure,
        graph,
        atom_partition,
        tables,
        quadrature,
    )?;
    Ok(ForcesAndStress {
        forces: allreduce_forces(comm, local.forces),
        stress: allreduce_stress(comm, &local.stress),
    })
}

/// This rank's share of the forces and stress of
/// [`compute_atomic_xc_quadrature_term_forces_and_stress`]. Collective: the ranks agree on the
/// validation.
fn atomic_xc_quadrature_term_local<C: Comm>(
    comm: &C,
    structure: &Structure,
    graph: &PairGraph,
    atom_partition: &AtomPartition,
    tables: &[SpeciesGridTables],
    quadrature: AtomicXcQuadrature,
) -> Result<ForcesAndStress, GridError> {
    let prepared = (|| {
        if quadrature.n_radial == 0 {
            return Err(GridError::InvalidParameter {
                detail: "radial Gauss-Legendre order must be >= 1".to_string(),
            });
        }
        if comm.size() != atom_partition.n_ranks() {
            return Err(GridError::CommMismatch {
                detail: format!(
                    "comm.size() ({}) != AtomPartition n_ranks ({})",
                    comm.size(),
                    atom_partition.n_ranks()
                ),
            });
        }
        if structure.n_atoms() != graph.n_atoms() || structure.n_atoms() != atom_partition.n_atoms()
        {
            return Err(GridError::GridMismatch {
                detail: format!(
                    "atom count mismatch: structure={}, graph={}, atom_partition={}",
                    structure.n_atoms(),
                    graph.n_atoms(),
                    atom_partition.n_atoms()
                ),
            });
        }
        structure.validate_species_count(tables.len())?;
        let atom_cutoffs: Vec<_> = structure
            .species_ids()
            .iter()
            .map(|species| tables[species.index()].cutoff_radius())
            .collect();
        let quadrature_graph = PairGraph::from_atom_cutoffs(structure, &atom_cutoffs)?;

        let gl_rule = tsci_specials::roots_legendre(quadrature.n_radial).map_err(|e| {
            GridError::InvalidParameter {
                detail: format!("roots_legendre({}) failed: {e}", quadrature.n_radial),
            }
        })?;
        let leb = LebedevRule::new(quadrature.n_lebedev)?;
        Ok((quadrature_graph, gl_rule, leb))
    })();
    let (quadrature_graph, gl_rule, leb) = agree(comm, prepared)?;
    let leb_pts = leb.points();
    let leb_wts = leb.weights();

    let zero_cell = Cell::new([0, 0, 0]);
    let mut forces = vec![[0.0; 3]; structure.n_atoms()];
    let mut stress = [[0.0f64; 3]; 3];
    let mut neighbors: Vec<([f64; 3], usize, f64, usize)> = Vec::new();
    let mut grad_buf: Vec<[f64; 3]> = Vec::new();
    // `-∂E_I/∂τ` of each neighbour image of the current atom `I`.
    let mut pair_forces: Vec<[f64; 3]> = Vec::new();

    for &atom_i in atom_partition.local_atoms(comm.rank()) {
        let sp_i = structure.species(atom_i).index();
        let tab_i = &tables[sp_i];
        let rc_i = tab_i.cutoff_radius();
        if rc_i <= 0.0 {
            continue;
        }

        neighbors.clear();
        for pair in quadrature_graph.row_pairs(atom_i) {
            let atom_j = quadrature_graph.pair_col(pair);
            let cell = quadrature_graph.pair_cell(pair);
            if atom_j == atom_i && cell == zero_cell {
                continue;
            }
            let sp_j = structure.species(atom_j).index();
            let rc_j = tables[sp_j].cutoff_radius();
            if rc_j <= 0.0 {
                continue;
            }
            let tau = structure.displacement(atom_i, atom_j, cell);
            neighbors.push((tau, sp_j, rc_j * rc_j, atom_j.index()));
        }
        if neighbors.is_empty() {
            continue;
        }
        grad_buf.resize(neighbors.len(), [0.0; 3]);
        pair_forces.clear();
        pair_forces.resize(neighbors.len(), [0.0; 3]);

        let half_rc = 0.5 * rc_i;
        for (&t_q, &w_q) in gl_rule.nodes().iter().zip(gl_rule.weights()) {
            let r = half_rc * (1.0 + t_q);
            let (n_hat_i, _) = atom_centered_n_hat_with_derivative(tab_i, r);
            if n_hat_i == 0.0 {
                continue;
            }
            let w_rad = half_rc * w_q * r * r;

            for (&u, &w_ang) in leb_pts.iter().zip(leb_wts) {
                let x = [r * u[0], r * u[1], r * u[2]];
                let mut n_hat_tot = n_hat_i;
                for (idx, &(tau, sp_j, rc_j_sq, _)) in neighbors.iter().enumerate() {
                    let y = [x[0] - tau[0], x[1] - tau[1], x[2] - tau[2]];
                    let dist_sq = y[0] * y[0] + y[1] * y[1] + y[2] * y[2];
                    if dist_sq < rc_j_sq {
                        let dist = dist_sq.sqrt();
                        let (n_j, dn_j) = atom_centered_n_hat_with_derivative(&tables[sp_j], dist);
                        n_hat_tot += n_j;
                        grad_buf[idx] = radial_gradient(y, dn_j);
                    } else {
                        grad_buf[idx] = [0.0; 3];
                    }
                }
                let pt = eval_lda_ca_pz(n_hat_tot);
                let deps_dn = if n_hat_tot > LDA_CA_DENSITY_THRESHOLD {
                    (pt.v_xc[0] - pt.eps_xc) / n_hat_tot
                } else {
                    0.0
                };
                let w = w_rad * w_ang * n_hat_i * deps_dn;
                if w == 0.0 {
                    continue;
                }
                // contraction-kernel-ok: scalar pair-force accumulation over quadrature points
                // and neighbour images; no dense tensor contraction is involved.
                for (idx, &(_, _, _, atom_j)) in neighbors.iter().enumerate() {
                    let g = grad_buf[idx];
                    let pair_force = &mut pair_forces[idx];
                    pair_force[0] += w * g[0];
                    pair_force[1] += w * g[1];
                    pair_force[2] += w * g[2];
                    // A periodic image of the central atom moves with it, so its relative
                    // displacement is constant and its pair force cancels. Under strain the
                    // displacement does change, so the image counts for the stress above.
                    if atom_j == atom_i.index() {
                        continue;
                    }
                    forces[atom_j][0] += w * g[0];
                    forces[atom_j][1] += w * g[1];
                    forces[atom_j][2] += w * g[2];
                    forces[atom_i.index()][0] -= w * g[0];
                    forces[atom_i.index()][1] -= w * g[1];
                    forces[atom_i.index()][2] -= w * g[2];
                }
            }
        }
        for (&(tau, ..), f) in neighbors.iter().zip(&pair_forces) {
            add_outer(&mut stress, [-f[0], -f[1], -f[2]], tau);
        }
    }
    Ok(ForcesAndStress { forces, stress })
}
