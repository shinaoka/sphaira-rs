//! Matrix elements of a real-space grid potential into a [`BlockMatrix`]
//! (`grid-poisson-xc.md` §5.2, `data-structures.md` §6.3, §7.2, §8).
//!
//! Computes, for each spin channel `σ in 0..n_spin` and each locally owned pair `(I, J, L)`,
//!
//! ```text
//! H^{grid,σ}_{Iα, Jβ}(L) = ΔV Σ_q φ_{Iα}(r_q - R_I) V^grid_σ(r_q) φ_{Jβ}(r_q - R_J - L)
//! ```
//!
//! over the grid points `r_q` in the intersection of the cutoff spheres of atoms `I` and `J + L`.
//!
//! - Potential values on the sphere points of owned row atoms are fetched from grid owners by
//!   `SphereGather` ([`SpherePlan::gather_into`]).
//! - Column-atom orbital values `φ_{Jβ}(r_q - R_J - L)` are evaluated on the fly through the same
//!   pure kernel ([`eval_species_orbitals_at`]) and [`crate::OrbitalPrecision`] as the cached
//!   row-atom orbital values.
//! - Contractions `(ΔV V Φ_I) Φ_J^T` go through `tenferro-einsum`.
//! - Together with [`crate::build_electron_density`], the two operations form an exact discrete
//!   adjoint pair: `⟨ρ, H^{grid}[V]⟩ = ΔV ⟨n[ρ], V⟩`.

use std::sync::Arc;

use sphaira_atomdata::SpeciesData;
use sphaira_blocks::BlockMatrix;
use sphaira_comm::{Cell, Comm, Spin};
use sphaira_structure::{OrbitalLayout, PairGraph, Structure};
use tenferro_cpu::CpuEngine;
use tenferro_einsum::EinsumOps;
use tenferro_tensor::Tensor;

use crate::density::{validate_block_sphere_inputs, validate_driver_plan};
use crate::error::GridError;
use crate::field::{RealField, check_comm};
use crate::plans::SpherePlan;
use crate::spheres::{AtomSpheres, eval_species_orbitals_at};

#[cfg(test)]
mod tests;

/// Pure single-pair kernel (no communication): computes the grid potential matrix-element block
/// `H_{αβ} = ΔV Σ_q φ_{Iα}(q) V(q) φ_{Jβ}(q)` on `n_pts` active intersection points, overwriting
/// `out` without reading it (`grid-poisson-xc.md` §5.2).
///
/// * `phi_i`: column-major `[n_i, n_pts]` row-atom orbital values `φ_{Iα}(q)`.
/// * `phi_j`: column-major `[n_j, n_pts]` column-atom orbital values `φ_{Jβ}(q)`.
/// * `potential_vals`: length `n_pts` potential values `V(q)`.
/// * `voxel_volume`: grid voxel volume `ΔV` (bohr³).
/// * `out`: column-major `[n_i, n_j]` output block.
///
/// # Errors
///
/// * [`GridError::BufferLengthMismatch`] if any slice length disagrees with `(n_i, n_j, n_pts)`.
/// * [`GridError::Contraction`] if `tenferro-einsum` reports an error.
///
/// # Examples
///
/// ```
/// use sphaira_grid::matrix_element_pair_into;
///
/// // Constant potential c = 3.0 on 2 grid points with ΔV = 0.5 scales the discrete overlap.
/// let phi_i = [1.0, 2.0];
/// let phi_j = [0.5, -1.0];
/// let pot = [3.0, 3.0];
/// let mut out = [0.0];
/// matrix_element_pair_into(1, 1, 2, &phi_i, &phi_j, &pot, 0.5, &mut out).unwrap();
/// // 0.5 * (1.0 * 3.0 * 0.5 + 2.0 * 3.0 * (-1.0)) = 0.5 * (1.5 - 6.0) = -2.25
/// assert!((out[0] - (-2.25)).abs() < 1e-14);
/// ```
#[allow(clippy::too_many_arguments)]
// INVARIANT: pure single-pair kernel with explicit dimensions and slices (`data-structures.md` §9).
pub fn matrix_element_pair_into(
    n_i: usize,
    n_j: usize,
    n_pts: usize,
    phi_i: &[f64],
    phi_j: &[f64],
    potential_vals: &[f64],
    voxel_volume: f64,
    out: &mut [f64],
) -> Result<(), GridError> {
    if phi_i.len() != n_i * n_pts {
        return Err(GridError::BufferLengthMismatch {
            context: "matrix_element_pair_into(phi_i)",
            expected: n_i * n_pts,
            actual: phi_i.len(),
        });
    }
    if phi_j.len() != n_j * n_pts {
        return Err(GridError::BufferLengthMismatch {
            context: "matrix_element_pair_into(phi_j)",
            expected: n_j * n_pts,
            actual: phi_j.len(),
        });
    }
    if potential_vals.len() != n_pts {
        return Err(GridError::BufferLengthMismatch {
            context: "matrix_element_pair_into(potential_vals)",
            expected: n_pts,
            actual: potential_vals.len(),
        });
    }
    if out.len() != n_i * n_j {
        return Err(GridError::BufferLengthMismatch {
            context: "matrix_element_pair_into(out)",
            expected: n_i * n_j,
            actual: out.len(),
        });
    }
    if n_i == 0 || n_j == 0 || n_pts == 0 {
        out.fill(0.0);
        return Ok(());
    }

    let mut weighted_i = vec![0.0f64; n_i * n_pts];
    for (q, &v) in potential_vals.iter().enumerate() {
        let w = voxel_volume * v;
        let base = q * n_i;
        for a in 0..n_i {
            weighted_i[base + a] = w * phi_i[base + a];
        }
    }

    let mut engine = CpuEngine::serial();
    let phi_j_t = Tensor::from_vec_col_major(vec![n_j, n_pts], phi_j.to_vec()).map_err(|e| {
        GridError::Contraction {
            detail: format!("failed to build phi_j tensor [{n_j}, {n_pts}]: {e}"),
        }
    })?;
    let blk = eval_pair_matrix_element(&mut engine, n_i, n_pts, weighted_i, &phi_j_t)?;
    out.copy_from_slice(&blk);
    Ok(())
}

/// Pure local kernel (no communication): computes the grid potential matrix elements for all
/// locally owned pairs from already-gathered sphere potential values `sphere_potential` (length
/// `out.n_spin() * spheres.n_points()`, spin-major), overwriting `out` without reading it
/// (`grid-poisson-xc.md` §5.2, `data-structures.md` §6.3).
///
/// # Errors
///
/// * [`GridError::MissingOrbitalCache`] if `spheres` was built without cached row orbitals.
/// * [`GridError::Structure`] if `structure` references an out-of-range species.
/// * [`GridError::GridMismatch`] if `spheres`, `out`, `structure`, or `species` disagree.
/// * [`GridError::BufferLengthMismatch`] if `sphere_potential.len() != out.n_spin() * spheres.n_points()`.
/// * [`GridError::Contraction`] if `tenferro-einsum` reports an error.
pub fn eval_grid_matrix_elements_into(
    structure: &Structure,
    species: &[SpeciesData],
    spheres: &AtomSpheres,
    sphere_potential: &[f64],
    out: &mut BlockMatrix<f64>,
) -> Result<(), GridError> {
    out.zero_mut();
    eval_grid_matrix_elements_add_into(structure, species, spheres, sphere_potential, out)
}

/// Pure local kernel (no communication): computes the grid potential matrix elements from
/// `sphere_potential` and **accumulates** them into `out` (`grid-poisson-xc.md` §5.2).
///
/// # Errors
///
/// Same as [`eval_grid_matrix_elements_into`].
pub fn eval_grid_matrix_elements_add_into(
    structure: &Structure,
    species: &[SpeciesData],
    spheres: &AtomSpheres,
    sphere_potential: &[f64],
    out: &mut BlockMatrix<f64>,
) -> Result<(), GridError> {
    let graph = Arc::clone(out.graph());
    let layout = Arc::clone(out.layout());
    validate_block_sphere_inputs(structure, species, spheres, &graph, &layout, out)?;

    let n_spin = out.n_spin();
    let n_total_pts = spheres.n_points();
    let expected = n_spin * n_total_pts;
    if sphere_potential.len() != expected {
        return Err(GridError::BufferLengthMismatch {
            context: "eval_grid_matrix_elements_add_into",
            expected,
            actual: sphere_potential.len(),
        });
    }

    let dv = spheres.spec().voxel_volume();
    let precision = spheres.precision();
    let mut engine = CpuEngine::serial();

    let mut active_pts: Vec<usize> = Vec::new();
    let mut phi_j_buf: Vec<f64> = Vec::new();
    let mut weighted_i_buf: Vec<f64> = Vec::new();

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

        for pair in graph.row_pairs(atom_i) {
            debug_assert_eq!(out.local_pairs()[local_pair_idx], pair);
            let col_atom = graph.pair_col(pair);
            let cell = graph.pair_cell(pair);
            let col_sp = &species[structure.species(col_atom).index()];
            let n_j = col_sp.num_basis_functions();

            if n_pts_i == 0 || n_i == 0 || n_j == 0 {
                local_pair_idx += 1;
                continue;
            }

            if col_atom == atom_i && cell == Cell::new([0, 0, 0]) {
                // Self-pair: column orbitals equal cached row orbitals bit-for-bit.
                let phi_j_t = self_tensor
                    .as_ref()
                    .expect("n_pts_i > 0 and n_i > 0 guarantees self_tensor is Some");
                for s in 0..n_spin {
                    let v_atom = &sphere_potential
                        [s * n_total_pts + atom_start..s * n_total_pts + atom_start + n_pts_i];
                    weighted_i_buf.resize(n_i * n_pts_i, 0.0);
                    for (pt, &v) in v_atom.iter().enumerate() {
                        let w = dv * v;
                        let base = pt * n_i;
                        for a in 0..n_i {
                            weighted_i_buf[base + a] = w * row_orbs[base + a];
                        }
                    }
                    let blk = eval_pair_matrix_element(
                        &mut engine,
                        n_i,
                        n_pts_i,
                        weighted_i_buf.clone(),
                        phi_j_t,
                    )?;
                    let dst = out.local_block_mut(Spin::new(s), local_pair_idx);
                    for (d, &val) in dst.iter_mut().zip(&blk) {
                        *d += val;
                    }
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
                        let v_atom = &sphere_potential
                            [s * n_total_pts + atom_start..s * n_total_pts + atom_start + n_pts_i];
                        weighted_i_buf.clear();
                        weighted_i_buf.reserve(n_i * n_active);
                        for &pt in &active_pts {
                            let w = dv * v_atom[pt];
                            let base = pt * n_i;
                            for a in 0..n_i {
                                weighted_i_buf.push(w * row_orbs[base + a]);
                            }
                        }
                        let blk = eval_pair_matrix_element(
                            &mut engine,
                            n_i,
                            n_active,
                            weighted_i_buf.clone(),
                            &phi_j_t,
                        )?;
                        let dst = out.local_block_mut(Spin::new(s), local_pair_idx);
                        for (d, &val) in dst.iter_mut().zip(&blk) {
                            *d += val;
                        }
                    }
                }
            }

            local_pair_idx += 1;
        }
    }
    debug_assert_eq!(local_pair_idx, out.n_local_pairs());
    Ok(())
}

/// Builds the grid potential matrix elements `H^{grid,σ}` into a new [`BlockMatrix<f64>`] using
/// `SphereGather` (`grid-poisson-xc.md` §5.2, `data-structures.md` §6.3, §7.2, §8).
///
/// The returned matrix has `n_spin == potential.n_spin()`, `partition == spheres.atom_partition()`,
/// and `rank == spheres.rank()`.
///
/// # Errors
///
/// * [`GridError::MissingOrbitalCache`] if `spheres` has no cached row orbitals.
/// * [`GridError::CommMismatch`] / [`GridError::GridMismatch`] if `comm`, `spheres`, `plan`,
///   `potential`, `graph`, `layout`, `structure`, or `species` disagree.
/// * [`GridError::Structure`] if `structure` references an out-of-range species.
/// * [`GridError::Blocks`] if [`BlockMatrix::zeros`] fails.
/// * [`GridError::Contraction`] if `tenferro-einsum` reports an error.
#[allow(clippy::too_many_arguments)]
// INVARIANT: thin driver taking explicit replicated inputs and precomputed plans (`data-structures.md` §9).
pub fn build_grid_matrix_elements<C: Comm>(
    comm: &C,
    structure: &Structure,
    species: &[SpeciesData],
    graph: Arc<PairGraph>,
    layout: Arc<OrbitalLayout>,
    spheres: &AtomSpheres,
    plan: &SpherePlan,
    potential: &RealField,
) -> Result<BlockMatrix<f64>, GridError> {
    let mut out = BlockMatrix::zeros(
        graph,
        layout,
        Arc::clone(spheres.atom_partition()),
        spheres.rank(),
        potential.n_spin(),
    )?;
    build_grid_matrix_elements_into(comm, structure, species, spheres, plan, potential, &mut out)?;
    Ok(out)
}

/// Evaluates the grid potential matrix elements of `potential` using `SphereGather` and overwrites
/// `out` without reading its prior values (`grid-poisson-xc.md` §5.2, `data-structures.md` §7.2).
///
/// # Errors
///
/// Same as [`build_grid_matrix_elements`], plus [`GridError::GridMismatch`] if `out` disagrees
/// with `potential.n_spin()`, `spheres`, or `plan`.
#[allow(clippy::too_many_arguments)]
// INVARIANT: thin driver taking explicit replicated inputs and precomputed plans (`data-structures.md` §9).
pub fn build_grid_matrix_elements_into<C: Comm>(
    comm: &C,
    structure: &Structure,
    species: &[SpeciesData],
    spheres: &AtomSpheres,
    plan: &SpherePlan,
    potential: &RealField,
    out: &mut BlockMatrix<f64>,
) -> Result<(), GridError> {
    out.zero_mut();
    build_grid_matrix_elements_add_into(comm, structure, species, spheres, plan, potential, out)
}

/// Evaluates the grid potential matrix elements of `potential` using `SphereGather` and
/// **accumulates** them into `out` (`grid-poisson-xc.md` §5.2, `data-structures.md` §7.2).
///
/// # Errors
///
/// Same as [`build_grid_matrix_elements_into`].
#[allow(clippy::too_many_arguments)]
// INVARIANT: thin driver taking explicit replicated inputs and precomputed plans (`data-structures.md` §9).
pub fn build_grid_matrix_elements_add_into<C: Comm>(
    comm: &C,
    structure: &Structure,
    species: &[SpeciesData],
    spheres: &AtomSpheres,
    plan: &SpherePlan,
    potential: &RealField,
    out: &mut BlockMatrix<f64>,
) -> Result<(), GridError> {
    check_comm(comm, plan.rank(), plan.grid_partition().n_ranks())?;
    validate_driver_plan(spheres, plan)?;
    if potential.spec() != spheres.spec() {
        return Err(GridError::GridMismatch {
            detail: "potential RealField GridSpec does not match AtomSpheres GridSpec".to_string(),
        });
    }
    if potential.n_spin() != out.n_spin() {
        return Err(GridError::GridMismatch {
            detail: format!(
                "potential RealField n_spin ({}) != output BlockMatrix n_spin ({})",
                potential.n_spin(),
                out.n_spin()
            ),
        });
    }
    let n_spin = potential.n_spin();
    let n_pts = spheres.n_points();
    let mut sphere_potential = vec![0.0f64; n_spin * n_pts];
    for s in 0..n_spin {
        let dst = &mut sphere_potential[s * n_pts..(s + 1) * n_pts];
        plan.gather_into(comm, potential, Spin::new(s), dst)?;
    }
    eval_grid_matrix_elements_add_into(structure, species, spheres, &sphere_potential, out)
}

/// Evaluates `H_{ij} = Σ_m weighted_i[i, m] * phi_j[j, m]` via `tenferro-einsum`.
fn eval_pair_matrix_element(
    engine: &mut CpuEngine,
    n_i: usize,
    n_active: usize,
    weighted_i: Vec<f64>,
    phi_j_t: &Tensor,
) -> Result<Vec<f64>, GridError> {
    let a = Tensor::from_vec_col_major(vec![n_i, n_active], weighted_i).map_err(|e| {
        GridError::Contraction {
            detail: format!("failed to build weighted phi_i tensor [{n_i}, {n_active}]: {e}"),
        }
    })?;
    let out = [&a, phi_j_t]
        .einsum("im,jm->ij", engine)
        .map_err(|e| GridError::Contraction {
            detail: format!("einsum im,jm->ij failed for [{n_i}, {n_active}]: {e}"),
        })?;
    let slice = out.as_slice::<f64>().map_err(|e| GridError::Contraction {
        detail: format!("failed to read f64 slice from matrix-element einsum output: {e}"),
    })?;
    Ok(slice.to_vec())
}
