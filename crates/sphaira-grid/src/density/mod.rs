//! Electron density on the real-space grid from a block density matrix
//! (`grid-poisson-xc.md` §2.1, `density-mixing.md` §3, `data-structures.md` §6.3, §7.2, §8).
//!
//! Computes, for each spin channel `σ in 0..n_spin`,
//!
//! ```text
//! n_σ(r_n) = Σ_{I α} Σ_{J β, L} ρ^σ_{Iα, Jβ}(L) φ_{Iα}(r_n - R_I) φ_{Jβ}(r_n - R_J - L)
//! ```
//!
//! directly on the grid points in the intersection of the cutoff spheres of atoms `I` and `J + L`.
//!
//! - Spin convention (`grid-poisson-xc.md` §2.1, `density-mixing.md` §3):
//!   - `n_spin == 1` (non-spin-polarized): `rho` holds one per-spin channel `ρ^↑ = ρ^↓`, and the
//!     returned [`RealField`] has `n_spin == 1` holding `n_↑(r) = n_↓(r) = n(r) / 2` (so
//!     `2 * ΔV Σ n_0` approximates `N_e`).
//!   - `n_spin == 2` (collinear spin-polarized): `rho` holds `(ρ^↑, ρ^↓)` and the returned
//!     [`RealField`] has `n_spin == 2` holding `(n_↑, n_↓)` (so `ΔV Σ (n_↑ + n_↓)` approximates
//!     `N_e`).
//! - The density is **not** renormalized to `N_e` (`grid-poisson-xc.md` §2.1).
//! - Both cached row-atom orbitals and on-the-fly column-atom orbitals go through the same pure
//!   kernel ([`eval_species_orbitals_at`]) and the same [`crate::OrbitalPrecision`].
//! - All contractions `(ρ_{IJ} Φ_J)` go through `tenferro-einsum`.

use std::sync::Arc;

use sphaira_atomdata::SpeciesData;
use sphaira_blocks::BlockMatrix;
use sphaira_comm::{Cell, Comm, Spin};
use sphaira_structure::{OrbitalLayout, PairGraph, Structure};
use tenferro_cpu::CpuEngine;
use tenferro_einsum::EinsumOps;
use tenferro_tensor::Tensor;

use crate::error::GridError;
use crate::field::{RealField, check_comm};
use crate::plans::SpherePlan;
use crate::spheres::{AtomSpheres, eval_species_orbitals_at};

#[cfg(test)]
mod tests;

/// Pure single-pair kernel (no communication): accumulates the density contribution of one
/// `(I, J, L)` block on `n_pts` active intersection points into `out` (`grid-poisson-xc.md` §2.1,
/// `density-mixing.md` §3).
///
/// * `phi_i`: column-major `[n_i, n_pts]` row-atom orbital values `φ_{Iα}(q)`.
/// * `phi_j`: column-major `[n_j, n_pts]` column-atom orbital values `φ_{Jβ}(q)`.
/// * `rho_block`: column-major `[n_i, n_j]` density-matrix block `ρ^σ_{Iα, Jβ}(L)`.
/// * `out`: length `n_pts`; `out[q] += Σ_{α, β} φ_{Iα}(q) ρ_{αβ} φ_{Jβ}(q)`.
///
/// # Errors
///
/// * [`GridError::BufferLengthMismatch`] if any slice length disagrees with `(n_i, n_j, n_pts)`.
/// * [`GridError::Contraction`] if `tenferro-einsum` reports an error.
///
/// # Examples
///
/// ```
/// use sphaira_grid::{density_pair_add_into, matrix_element_pair_into};
///
/// // 2 row orbitals, 2 column orbitals, 3 active grid points, voxel volume ΔV = 0.25.
/// let phi_i = [1.0, -0.5, 0.25, 0.75, -0.4, 0.6];
/// let phi_j = [0.3, 0.8, -0.6, 0.2, 0.5, -0.9];
/// let rho = [0.4, -0.1, -0.1, 0.7]; // column-major 2x2
/// let pot = [1.2, -0.8, 0.5];
/// let dv = 0.25;
///
/// let mut n_pts_val = [0.0; 3];
/// density_pair_add_into(2, 2, 3, &phi_i, &phi_j, &rho, &mut n_pts_val).unwrap();
///
/// let mut h_blk = [0.0; 4];
/// matrix_element_pair_into(2, 2, 3, &phi_i, &phi_j, &pot, dv, &mut h_blk).unwrap();
///
/// // Exact discrete adjointness: Tr(ρ H_blk) == ΔV Σ n_q V_q.
/// let tr_rho_h: f64 = rho.iter().zip(&h_blk).map(|(a, b)| a * b).sum();
/// let grid_ip: f64 = dv * n_pts_val.iter().zip(&pot).map(|(a, b)| a * b).sum::<f64>();
/// assert!((tr_rho_h - grid_ip).abs() < 1e-14);
/// ```
pub fn density_pair_add_into(
    n_i: usize,
    n_j: usize,
    n_pts: usize,
    phi_i: &[f64],
    phi_j: &[f64],
    rho_block: &[f64],
    out: &mut [f64],
) -> Result<(), GridError> {
    if phi_i.len() != n_i * n_pts {
        return Err(GridError::BufferLengthMismatch {
            context: "density_pair_add_into(phi_i)",
            expected: n_i * n_pts,
            actual: phi_i.len(),
        });
    }
    if phi_j.len() != n_j * n_pts {
        return Err(GridError::BufferLengthMismatch {
            context: "density_pair_add_into(phi_j)",
            expected: n_j * n_pts,
            actual: phi_j.len(),
        });
    }
    if rho_block.len() != n_i * n_j {
        return Err(GridError::BufferLengthMismatch {
            context: "density_pair_add_into(rho_block)",
            expected: n_i * n_j,
            actual: rho_block.len(),
        });
    }
    if out.len() != n_pts {
        return Err(GridError::BufferLengthMismatch {
            context: "density_pair_add_into(out)",
            expected: n_pts,
            actual: out.len(),
        });
    }
    if n_i == 0 || n_j == 0 || n_pts == 0 {
        return Ok(());
    }

    let mut engine = CpuEngine::serial();
    let phi_i_t = Tensor::from_vec_col_major(vec![n_i, n_pts], phi_i.to_vec()).map_err(|e| {
        GridError::Contraction {
            detail: format!("failed to build phi_i tensor [{n_i}, {n_pts}]: {e}"),
        }
    })?;
    let phi_j_t = Tensor::from_vec_col_major(vec![n_j, n_pts], phi_j.to_vec()).map_err(|e| {
        GridError::Contraction {
            detail: format!("failed to build phi_j tensor [{n_j}, {n_pts}]: {e}"),
        }
    })?;
    let contrib = eval_pair_density_contrib(&mut engine, n_i, n_j, &phi_i_t, &phi_j_t, rho_block)?;
    for (dst, &val) in out.iter_mut().zip(&contrib) {
        *dst += val;
    }
    Ok(())
}

/// Pure local kernel (no communication): evaluates the per-spin sphere-point electron density
/// contributions for all atoms owned by `spheres.rank()`, overwriting `out` without reading it
/// (`grid-poisson-xc.md` §2.1, `density-mixing.md` §3, `data-structures.md` §6.3).
///
/// `out` has length `rho.n_spin() * spheres.n_points()` in spin-major order
/// (`out[spin * spheres.n_points() + q]`).
///
/// # Errors
///
/// * [`GridError::MissingOrbitalCache`] if `spheres` was built without cached row orbitals.
/// * [`GridError::Structure`] if `structure` references an out-of-range species.
/// * [`GridError::GridMismatch`] if `spheres`, `rho`, `structure`, or `species` disagree.
/// * [`GridError::BufferLengthMismatch`] if `out.len() != rho.n_spin() * spheres.n_points()`.
/// * [`GridError::Contraction`] if `tenferro-einsum` reports an error.
pub fn eval_density_on_spheres_into(
    structure: &Structure,
    species: &[SpeciesData],
    spheres: &AtomSpheres,
    rho: &BlockMatrix<f64>,
    out: &mut [f64],
) -> Result<(), GridError> {
    validate_block_sphere_inputs(structure, species, spheres, rho.graph(), rho.layout(), rho)?;
    let n_spin = rho.n_spin();
    let n_total_pts = spheres.n_points();
    let expected = n_spin * n_total_pts;
    if out.len() != expected {
        return Err(GridError::BufferLengthMismatch {
            context: "eval_density_on_spheres_into",
            expected,
            actual: out.len(),
        });
    }
    // INVARIANT: semantic zero-fill before accumulating pair contributions onto each sphere point.
    out.fill(0.0);

    let graph = rho.graph();
    let precision = spheres.precision();
    let mut engine = CpuEngine::serial();

    // Reusable scratch buffers hoisted outside per-atom and per-pair loops.
    let mut active_pts: Vec<usize> = Vec::new();
    let mut phi_j_buf: Vec<f64> = Vec::new();
    let mut phi_i_buf: Vec<f64> = Vec::new();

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
            debug_assert_eq!(rho.local_pairs()[local_pair_idx], pair);
            let col_atom = graph.pair_col(pair);
            let cell = graph.pair_cell(pair);
            let col_sp = &species[structure.species(col_atom).index()];
            let n_j = col_sp.num_basis_functions();

            if n_pts_i == 0 || n_i == 0 || n_j == 0 {
                local_pair_idx += 1;
                continue;
            }

            if col_atom == atom_i && cell == Cell::new([0, 0, 0]) {
                // Self-pair: tau_ij == 0, so column orbitals are bit-for-bit identical to cached
                // row orbitals across all `n_pts_i` points.
                let phi_t = self_tensor
                    .as_ref()
                    .expect("n_pts_i > 0 and n_i > 0 guarantees self_tensor is Some");
                for s in 0..n_spin {
                    let rho_blk = rho.local_block(Spin::new(s), local_pair_idx);
                    let contrib =
                        eval_pair_density_contrib(&mut engine, n_i, n_j, phi_t, phi_t, rho_blk)?;
                    let dst = &mut out
                        [s * n_total_pts + atom_start..s * n_total_pts + atom_start + n_pts_i];
                    for (d, &v) in dst.iter_mut().zip(&contrib) {
                        *d += v;
                    }
                }
            } else {
                let tau_ij = structure.displacement(atom_i, col_atom, cell);
                let rc_j = col_sp.cutoff_radius();
                let rc_j2 = rc_j * rc_j;

                active_pts.clear();
                phi_j_buf.clear();
                phi_i_buf.clear();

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
                        let row_start = pt * n_i;
                        phi_i_buf.extend_from_slice(&row_orbs[row_start..row_start + n_i]);
                    }
                }

                let n_active = active_pts.len();
                if n_active > 0 {
                    let phi_i_t =
                        Tensor::from_vec_col_major(vec![n_i, n_active], phi_i_buf.clone())
                            .map_err(|e| GridError::Contraction {
                                detail: format!(
                                    "failed to build active phi_i tensor [{n_i}, {n_active}]: {e}"
                                ),
                            })?;
                    let phi_j_t =
                        Tensor::from_vec_col_major(vec![n_j, n_active], phi_j_buf.clone())
                            .map_err(|e| GridError::Contraction {
                                detail: format!(
                                    "failed to build active phi_j tensor [{n_j}, {n_active}]: {e}"
                                ),
                            })?;

                    for s in 0..n_spin {
                        let rho_blk = rho.local_block(Spin::new(s), local_pair_idx);
                        let contrib = eval_pair_density_contrib(
                            &mut engine,
                            n_i,
                            n_j,
                            &phi_i_t,
                            &phi_j_t,
                            rho_blk,
                        )?;
                        let spin_dst = &mut out
                            [s * n_total_pts + atom_start..s * n_total_pts + atom_start + n_pts_i];
                        for (&pt, &v) in active_pts.iter().zip(&contrib) {
                            spin_dst[pt] += v;
                        }
                    }
                }
            }

            local_pair_idx += 1;
        }
    }
    debug_assert_eq!(local_pair_idx, rho.n_local_pairs());
    Ok(())
}

/// Builds the distributed real-space electron density `n_σ(r)` from block density matrix `rho`
/// using `spheres` and `plan` (`SphereScatterAdd`) (`grid-poisson-xc.md` §2.1,
/// `density-mixing.md` §3, `data-structures.md` §6.3, §7.2, §8).
///
/// The returned [`RealField`] has `n_spin == rho.n_spin()`:
/// * `n_spin == 1`: stores the per-spin density `n_↑ = n_↓ = n / 2` (so `2 * integral` approximates
///   `N_e`).
/// * `n_spin == 2`: stores `n_↑` in `Spin(0)` and `n_↓` in `Spin(1)`.
///
/// # Errors
///
/// * [`GridError::MissingOrbitalCache`] if `spheres` has no cached row orbitals.
/// * [`GridError::CommMismatch`] / [`GridError::GridMismatch`] if `comm`, `spheres`, `plan`,
///   `rho`, `structure`, or `species` disagree.
/// * [`GridError::Structure`] if `structure` references an out-of-range species.
/// * [`GridError::Contraction`] if `tenferro-einsum` reports an error.
pub fn build_electron_density<C: Comm>(
    comm: &C,
    structure: &Structure,
    species: &[SpeciesData],
    spheres: &AtomSpheres,
    plan: &SpherePlan,
    rho: &BlockMatrix<f64>,
) -> Result<RealField, GridError> {
    let mut out = RealField::zeros(
        Arc::clone(spheres.spec()),
        Arc::clone(plan.grid_partition()),
        plan.rank(),
        rho.n_spin(),
    )?;
    build_electron_density_into(comm, structure, species, spheres, plan, rho, &mut out)?;
    Ok(out)
}

/// Evaluates the distributed real-space electron density `n_σ(r)` from `rho` and writes it into
/// `out`, overwriting `out` without reading its prior contents (`grid-poisson-xc.md` §2.1,
/// `density-mixing.md` §3, `data-structures.md` §7.2).
///
/// # Errors
///
/// Same as [`build_electron_density`], plus [`GridError::GridMismatch`] if `out` disagrees with
/// `spheres`, `plan`, or `rho.n_spin()`.
pub fn build_electron_density_into<C: Comm>(
    comm: &C,
    structure: &Structure,
    species: &[SpeciesData],
    spheres: &AtomSpheres,
    plan: &SpherePlan,
    rho: &BlockMatrix<f64>,
    out: &mut RealField,
) -> Result<(), GridError> {
    check_comm(comm, plan.rank(), plan.grid_partition().n_ranks())?;
    validate_driver_plan(spheres, plan)?;
    if out.n_spin() != rho.n_spin() {
        return Err(GridError::GridMismatch {
            detail: format!(
                "output RealField n_spin ({}) != rho n_spin ({})",
                out.n_spin(),
                rho.n_spin()
            ),
        });
    }
    if out.spec() != spheres.spec()
        || out.partition() != plan.grid_partition()
        || out.rank() != plan.rank()
    {
        return Err(GridError::GridMismatch {
            detail: "output RealField layout does not match AtomSpheres / SpherePlan".to_string(),
        });
    }

    let n_spin = rho.n_spin();
    let n_pts = spheres.n_points();
    let mut sphere_vals = vec![0.0f64; n_spin * n_pts];
    eval_density_on_spheres_into(structure, species, spheres, rho, &mut sphere_vals)?;

    out.fill_zero_mut();
    for s in 0..n_spin {
        let spin_slice = &sphere_vals[s * n_pts..(s + 1) * n_pts];
        plan.scatter_add_into(comm, spin_slice, out, Spin::new(s))?;
    }
    Ok(())
}

/// Evaluates `contrib[m] = Σ_{i, j} phi_i[i, m] * rho[i, j] * phi_j[j, m]` via `tenferro-einsum`.
fn eval_pair_density_contrib(
    engine: &mut CpuEngine,
    n_i: usize,
    n_j: usize,
    phi_i_t: &Tensor,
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
    let contrib_t =
        [phi_i_t, &w]
            .einsum("im,im->m", engine)
            .map_err(|e| GridError::Contraction {
                detail: format!("einsum im,im->m failed for [{n_i}, n_active]: {e}"),
            })?;
    let slice = contrib_t
        .as_slice::<f64>()
        .map_err(|e| GridError::Contraction {
            detail: format!("failed to read f64 slice from density einsum output: {e}"),
        })?;
    Ok(slice.to_vec())
}

pub(crate) fn validate_driver_plan(
    spheres: &AtomSpheres,
    plan: &SpherePlan,
) -> Result<(), GridError> {
    if spheres.rank() != plan.rank() {
        return Err(GridError::GridMismatch {
            detail: format!(
                "AtomSpheres rank ({}) != SpherePlan rank ({})",
                spheres.rank(),
                plan.rank()
            ),
        });
    }
    if spheres.n_points() != plan.n_sphere_points() {
        return Err(GridError::GridMismatch {
            detail: format!(
                "AtomSpheres n_points ({}) != SpherePlan n_sphere_points ({})",
                spheres.n_points(),
                plan.n_sphere_points()
            ),
        });
    }
    if spheres.spec().divisions() != plan.grid_partition().divisions() {
        return Err(GridError::GridMismatch {
            detail: format!(
                "AtomSpheres divisions {:?} != SpherePlan divisions {:?}",
                spheres.spec().divisions(),
                plan.grid_partition().divisions()
            ),
        });
    }
    Ok(())
}

pub(crate) fn validate_block_sphere_inputs(
    structure: &Structure,
    species: &[SpeciesData],
    spheres: &AtomSpheres,
    graph: &PairGraph,
    layout: &OrbitalLayout,
    mat: &BlockMatrix<f64>,
) -> Result<(), GridError> {
    structure.validate_species_count(species.len())?;
    if !spheres.has_orbital_cache() {
        return Err(GridError::MissingOrbitalCache);
    }
    let n_atoms = structure.n_atoms();
    if spheres.atom_partition().n_atoms() != n_atoms
        || graph.n_atoms() != n_atoms
        || layout.n_atoms() != n_atoms
    {
        return Err(GridError::GridMismatch {
            detail: format!(
                "atom count mismatch: structure={n_atoms}, spheres={}, graph={}, layout={}",
                spheres.atom_partition().n_atoms(),
                graph.n_atoms(),
                layout.n_atoms()
            ),
        });
    }
    if spheres.atom_partition() != mat.partition() {
        return Err(GridError::GridMismatch {
            detail: "AtomSpheres AtomPartition does not match BlockMatrix AtomPartition"
                .to_string(),
        });
    }
    if spheres.rank() != mat.rank() {
        return Err(GridError::GridMismatch {
            detail: format!(
                "AtomSpheres rank ({}) != BlockMatrix rank ({})",
                spheres.rank(),
                mat.rank()
            ),
        });
    }
    for i in 0..n_atoms {
        let atom = sphaira_comm::AtomId::new(i);
        let expected_orb = species[structure.species(atom).index()].num_basis_functions();
        let actual_orb = layout.atom_n_orbitals(atom);
        if actual_orb != expected_orb {
            return Err(GridError::GridMismatch {
                detail: format!(
                    "OrbitalLayout atom {i} has {actual_orb} orbitals, but species has {expected_orb}"
                ),
            });
        }
    }
    for (li, &atom) in spheres.local_atoms().iter().enumerate() {
        let expected_orb = species[structure.species(atom).index()].num_basis_functions();
        let cached_orb = spheres.atom_n_orbitals(li);
        if cached_orb != expected_orb {
            return Err(GridError::GridMismatch {
                detail: format!(
                    "AtomSpheres local atom {li} (AtomId {}) has {cached_orb} cached orbitals, but species has {expected_orb}",
                    atom.index()
                ),
            });
        }
    }
    Ok(())
}
