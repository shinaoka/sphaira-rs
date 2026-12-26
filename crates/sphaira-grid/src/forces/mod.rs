//! Forces from the real-space grid terms (`energy-force.md`, "Derivatives of grid terms",
//! items 1–4; `grid-poisson-xc.md` §6, §4.5, §4.7).
//!
//! Grid points stay fixed; only functions attached to atoms move. Each function returns the
//! force `F_K = -∂U/∂R_K` (Hartree/bohr), one `[f64; 3]` per atom in `Structure` order, for one
//! energy term:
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
use sphaira_structure::Structure;
use tenferro_cpu::CpuEngine;
use tenferro_einsum::EinsumOps;
use tenferro_tensor::Tensor;

use crate::constants::{PccOpenCore, SpeciesGridTables, validate_constant_inputs};
use crate::density::{validate_block_sphere_inputs, validate_driver_plan};
use crate::error::GridError;
use crate::field::RealField;
use crate::plans::SpherePlan;
use crate::spec::vec_norm;
use crate::spheres::{AtomSpheres, eval_species_orbitals_at, eval_species_orbitals_gradient_batch};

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
    global.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect()
}

/// Validates the communicator, sphere plan, and sphere geometry shared by all force kernels.
fn validate_force_plan<C: Comm>(
    comm: &C,
    spheres: &AtomSpheres,
    plan: &SpherePlan,
) -> Result<(), GridError> {
    if comm.rank() != plan.rank() || comm.size() != plan.grid_partition().n_ranks() {
        return Err(GridError::CommMismatch {
            detail: format!(
                "comm (rank {}, size {}) does not match SpherePlan (rank {}, n_ranks {})",
                comm.rank(),
                comm.size(),
                plan.rank(),
                plan.grid_partition().n_ranks()
            ),
        });
    }
    validate_driver_plan(spheres, plan)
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

/// Force on every atom from the movement of basis functions at fixed density matrix `ρ`
/// (`energy-force.md`, "Derivatives of grid terms", item 1):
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
/// Returns one `[f64; 3]` force per atom in `Structure` order, replicated on every rank via an
/// ordered reduction.
///
/// # Errors
///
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
) -> Result<Vec<[f64; 3]>, GridError> {
    validate_force_plan(comm, spheres, plan)?;
    validate_block_sphere_inputs(structure, species, spheres, rho.graph(), rho.layout(), rho)?;
    if potential.spec() != spheres.spec() {
        return Err(GridError::GridMismatch {
            detail: "effective potential GridSpec does not match AtomSpheres GridSpec".to_string(),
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

    let n_spin = rho.n_spin();
    let n_total_pts = spheres.n_points();
    let mut sphere_potential = vec![0.0f64; n_spin * n_total_pts];
    for s in 0..n_spin {
        let dst = &mut sphere_potential[s * n_total_pts..(s + 1) * n_total_pts];
        plan.gather_into(comm, potential, Spin::new(s), dst)?;
    }

    let dv = spheres.spec().voxel_volume();
    let g_s = if n_spin == 1 { 2.0 } else { 1.0 };
    let precision = spheres.precision();
    let mut engine = CpuEngine::serial();
    let mut forces = vec![[0.0; 3]; structure.n_atoms()];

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
                Tensor::from_vec_col_major(vec![n_i, n_pts_i], row_orbs.to_vec()).map_err(|e| {
                    GridError::Contraction {
                        detail: format!(
                            "failed to build self-pair row tensor [{n_i}, {n_pts_i}]: {e}"
                        ),
                    }
                })?,
            )
        } else {
            None
        };

        let mut force = [0.0f64; 3];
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
                    let mut contrib = [0.0f64; 3];
                    for pt in 0..n_pts_i {
                        let v = pot_s[pt];
                        if v == 0.0 {
                            continue;
                        }
                        let base = pt * n_i;
                        for a in 0..n_i {
                            let wv = w[base + a];
                            let g = grad_i[base + a];
                            contrib[0] += v * wv * g[0];
                            contrib[1] += v * wv * g[1];
                            contrib[2] += v * wv * g[2];
                        }
                    }
                    force[0] += contrib[0];
                    force[1] += contrib[1];
                    force[2] += contrib[2];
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
                    let phi_j_t =
                        Tensor::from_vec_col_major(vec![n_j, n_active], phi_j_buf.clone())
                            .map_err(|e| GridError::Contraction {
                                detail: format!(
                                    "failed to build active phi_j tensor [{n_j}, {n_active}]: {e}"
                                ),
                            })?;
                    for s in 0..n_spin {
                        let rho_blk = rho.local_block(Spin::new(s), local_pair_idx);
                        let w = eval_pair_weight(&mut engine, n_i, n_j, &phi_j_t, rho_blk)?;
                        let pot_s = &sphere_potential
                            [s * n_total_pts + atom_start..s * n_total_pts + atom_start + n_pts_i];
                        let mut contrib = [0.0f64; 3];
                        for (m, &pt) in active_pts.iter().enumerate() {
                            let v = pot_s[pt];
                            if v == 0.0 {
                                continue;
                            }
                            let base_w = m * n_i;
                            let base_g = pt * n_i;
                            for a in 0..n_i {
                                let wv = w[base_w + a];
                                let g = grad_i[base_g + a];
                                contrib[0] += v * wv * g[0];
                                contrib[1] += v * wv * g[1];
                                contrib[2] += v * wv * g[2];
                            }
                        }
                        force[0] += contrib[0];
                        force[1] += contrib[1];
                        force[2] += contrib[2];
                    }
                }
            }

            local_pair_idx += 1;
        }
        debug_assert_eq!(local_pair_idx, rho.n_local_pairs());
        let scale = 2.0 * g_s * dv;
        forces[atom_i.index()] = [scale * force[0], scale * force[1], scale * force[2]];
    }

    Ok(allreduce_forces(comm, forces))
}

/// Force on every atom from the movement of the atomic density `n^a` in `δn`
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
) -> Result<Vec<[f64; 3]>, GridError> {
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
    let n_pts = spheres.n_points();
    let mut sphere_v = vec![0.0f64; n_pts];
    plan.gather_into(comm, delta_v_h, Spin::new(0), &mut sphere_v)?;

    let dv = spheres.spec().voxel_volume();
    let mut forces = vec![[0.0; 3]; structure.n_atoms()];
    for (li, &atom) in spheres.local_atoms().iter().enumerate() {
        let table = &tables[structure.species(atom).index()];
        let range = spheres.atom_range(li);
        let disps = spheres.atom_point_disps(li);
        let mut force = [0.0f64; 3];
        for (q, &disp) in disps.iter().enumerate() {
            let (_, df) = table.eval_atomic_density_with_derivative(vec_norm(disp));
            let grad = radial_gradient(disp, df);
            let w = -dv * sphere_v[range.start + q];
            force[0] += w * grad[0];
            force[1] += w * grad[1];
            force[2] += w * grad[2];
        }
        forces[atom.index()] = force;
    }
    Ok(allreduce_forces(comm, forces))
}

/// Force on every atom from the movement of the partial-core density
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
) -> Result<Vec<[f64; 3]>, GridError> {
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
    let n_pts = spheres.n_points();
    let mut sphere_v = vec![0.0f64; n_spin * n_pts];
    for s in 0..n_spin {
        let dst = &mut sphere_v[s * n_pts..(s + 1) * n_pts];
        plan.gather_into(comm, v_xc, Spin::new(s), dst)?;
    }

    let dv = spheres.spec().voxel_volume();
    let g_s = if n_spin == 1 { 2.0 } else { 1.0 };
    let mut forces = vec![[0.0; 3]; structure.n_atoms()];
    for (li, &atom) in spheres.local_atoms().iter().enumerate() {
        let sp_id = structure.species(atom).index();
        let table = &tables[sp_id];
        let weights = open_core[sp_id].spin_weights();
        let range = spheres.atom_range(li);
        let disps = spheres.atom_point_disps(li);
        let mut force = [0.0f64; 3];
        for (q, &disp) in disps.iter().enumerate() {
            let (_, df) = table.eval_pcc_density_with_derivative(vec_norm(disp));
            let grad = radial_gradient(disp, df);
            let pt = range.start + q;
            let mut v_weighted = 0.0f64;
            for s in 0..n_spin {
                v_weighted += g_s * weights[s] * sphere_v[s * n_pts + pt];
            }
            let w = dv * v_weighted;
            force[0] += w * grad[0];
            force[1] += w * grad[1];
            force[2] += w * grad[2];
        }
        forces[atom.index()] = force;
    }
    Ok(allreduce_forces(comm, forces))
}

/// Force on every atom from the movement of the grid neutral-atom potential `V_NA` in grid mode
/// (`energy-force.md`, "Derivatives of grid terms", item 4):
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
) -> Result<Vec<[f64; 3]>, GridError> {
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
    let mut forces = vec![[0.0; 3]; structure.n_atoms()];
    for (li, &atom) in spheres.local_atoms().iter().enumerate() {
        let table = &tables[structure.species(atom).index()];
        let range = spheres.atom_range(li);
        let disps = spheres.atom_point_disps(li);
        let mut force = [0.0f64; 3];
        for (q, &disp) in disps.iter().enumerate() {
            let (_, df) = table.eval_v_na_with_derivative(vec_norm(disp));
            let grad = radial_gradient(disp, df);
            let w = dv * sphere_n[range.start + q];
            force[0] += w * grad[0];
            force[1] += w * grad[1];
            force[2] += w * grad[2];
        }
        forces[atom.index()] = force;
    }
    Ok(allreduce_forces(comm, forces))
}
