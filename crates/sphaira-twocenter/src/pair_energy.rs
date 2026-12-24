//! Screened interatomic core-core and neutral-atom Hartree pair energies (`Ucore` and `UH0`)
//! with species-pair screening factors `s_IJ` frozen at the first structure
//! (`energy-force.md`, "Screened interatomic terms: Ucore and UH0"; `data-structures.md` §4, §8.1).

use std::f64::consts::{PI, TAU};

use sphaira_comm::{Cell, Comm, SpeciesId};
use sphaira_structure::{AtomPartition, FrozenSettings, PairGraph, Structure};

use crate::error::TwoCenterError;
use crate::neutral_atom::AtomicElectrostatics;
use crate::overlap_kinetic::QuadratureGrid;

#[cfg(test)]
mod tests;

/// Default radial Gauss–Legendre order for cylindrical pair quadrature (`energy-force.md`).
pub const PAIR_ENERGY_GL_RHO_POINTS: usize = 150;

/// Target `z` grid spacing `π / sqrt(9600)` bohr (`energy-force.md`).
const Z_SPACING_TARGET: f64 = PI / 97.979_589_711_327_12;

/// Screened atom-pair energy components `Ucore` and `UH0` (Hartree)
/// (`energy-force.md`, "Output energy components" and "Screened interatomic terms").
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PairEnergy {
    /// Point-charge core repulsion `Ucore = (1/2) Σ_{I, (J,L) != (I,0)} Z_I Z_J / ‖τ_{IJL}‖`.
    pub u_core: f64,
    /// Screened atomic Hartree pair energy `UH0 = -(1/2) Σ_{I,J,L} s_{IJ} J_{IJ}(d)` (symmetrized).
    pub u_h0: f64,
}

impl PairEnergy {
    /// Screened sum `Ucore + UH0` (which is independent of pair-range truncation and continuous at
    /// the cutoff boundary).
    pub fn total(self) -> f64 {
        self.u_core + self.u_h0
    }
}

/// Odd number of uniform `z`-grid points on `[-r_cut, r_cut]` including both ends, taking the
/// largest odd count not exceeding `floor(2 * r_cut / Z_SPACING_TARGET) + 1` (at least 3).
///
/// For any `x = r_cut / h >= 0`, the largest odd integer `<= floor(2x) + 1` equals
/// `2 * floor(x) + 1`.
fn pair_energy_z_points(r_cut: f64) -> usize {
    let half_steps = ((r_cut / Z_SPACING_TARGET).floor() as usize).max(1);
    2 * half_steps + 1
}

/// Evaluates the cylindrical-coordinate Coulomb integral
/// `J_{IJ}(d) = ∫ d^3 r n^a_I(r) V^a_{H,J}(r - d ẑ)` (`energy-force.md`, "Screened interatomic
/// terms: Ucore and UH0").
///
/// Uses an odd-point uniform trapezoidal rule in `z ∈ [-r_{c,I}, r_{c,I}]` (target spacing
/// `π / sqrt(9600) ≈ 0.032` bohr, rounded down to the largest odd point count `<= floor(2 r_c / h) + 1`)
/// and 150-point Gauss–Legendre in `ρ ∈ [0, r_{c,I}]` (`tsci_specials::roots_legendre`). The whole
/// cylinder is integrated: the density is not cut at `r_{c,I}` (`neutral-atom.md` §1.5 (ii)).
///
/// # Errors
///
/// [`TwoCenterError::Quadrature`] or [`TwoCenterError::InvalidParameter`].
pub fn coulomb_pair_integral_j(
    density_i: impl Fn(f64) -> f64,
    hartree_j: impl Fn(f64) -> f64,
    r_cut_i: f64,
    distance: f64,
) -> Result<f64, TwoCenterError> {
    if !r_cut_i.is_finite() || r_cut_i < 0.0 || !distance.is_finite() || distance < 0.0 {
        return Err(TwoCenterError::InvalidParameter {
            detail: format!("invalid pair integral arguments: r_cut_i={r_cut_i}, d={distance}"),
        });
    }
    if r_cut_i == 0.0 {
        return Ok(0.0);
    }

    let rho_grid = QuadratureGrid::gauss_legendre(0.0, r_cut_i, PAIR_ENERGY_GL_RHO_POINTS)?;
    let n_z = pair_energy_z_points(r_cut_i);
    let dz = (2.0 * r_cut_i) / ((n_z - 1) as f64);

    let mut total = 0.0;
    for iz in 0..n_z {
        let z = -r_cut_i + (iz as f64) * dz;
        let wz = if iz == 0 || iz == n_z - 1 {
            0.5 * dz
        } else {
            dz
        };
        let z2 = z * z;
        let zd = z - distance;
        let zd2 = zd * zd;
        let mut rho_sum = 0.0;
        for q in 0..rho_grid.len() {
            let rho = rho_grid.nodes[q];
            let rho2 = rho * rho;
            let r_i = (rho2 + z2).sqrt();
            let r_j = (rho2 + zd2).sqrt();
            rho_sum += rho_grid.weights[q] * rho * density_i(r_i) * hartree_j(r_j);
        }
        total += wz * rho_sum;
    }

    Ok(TAU * total)
}

/// Computes the species-pair screening table `s_{IJ} = (Z_I Z_J / (r_{c,I} + r_{c,J})) / J_{IJ}(r_{c,I} + r_{c,J})`
/// at the first geometry (`energy-force.md`, "Screened interatomic terms: Ucore and UH0").
///
/// The returned `n_species × n_species` row-major vector is stored in [`FrozenSettings`] and
/// kept fixed across subsequent geometries.
///
/// # Errors
///
/// [`TwoCenterError::Quadrature`] or [`TwoCenterError::InvalidParameter`].
pub fn compute_screening_factors(
    electrostatics: &[AtomicElectrostatics],
) -> Result<Vec<f64>, TwoCenterError> {
    let n = electrostatics.len();
    let mut table = vec![1.0; n * n];
    for si in 0..n {
        let ei = &electrostatics[si];
        for sj in 0..n {
            let ej = &electrostatics[sj];
            if ei.valence_charge == 0.0 || ej.valence_charge == 0.0 {
                table[si * n + sj] = 1.0;
                continue;
            }
            let d_cut = ei.cutoff_radius + ej.cutoff_radius;
            let j_cut = coulomb_pair_integral_j(
                |r| ei.eval_density(r),
                |r| ej.eval_atomic_hartree(r),
                ei.cutoff_radius,
                d_cut,
            )?;
            let target = ei.valence_charge * ej.valence_charge / d_cut;
            table[si * n + sj] = if j_cut.abs() > 1e-30 {
                target / j_cut
            } else {
                1.0
            };
        }
    }
    Ok(table)
}

/// Computes `Ucore` and `UH0` over the pair graph using the frozen `s_IJ` table in `frozen`
/// (`energy-force.md`, "Screened interatomic terms: Ucore and UH0"; `data-structures.md` §8.1).
///
/// Row owners sum over their owned atoms in increasing `AtomId` and `PairId` order, then combine
/// `[u_core, u_h0]` across ranks with [`Comm::allreduce_ordered`] (bitwise repeatable at fixed `P`).
///
/// # Errors
///
/// * [`TwoCenterError::Mismatch`] if `comm`, `partition`, `graph`, `structure`, `electrostatics`,
///   or `frozen` screening factors are inconsistent or missing.
/// * [`TwoCenterError::Quadrature`] or [`TwoCenterError::InvalidParameter`].
pub fn compute_pair_energy<C: Comm>(
    structure: &Structure,
    graph: &PairGraph,
    partition: &AtomPartition,
    electrostatics: &[AtomicElectrostatics],
    frozen: &FrozenSettings,
    comm: &C,
) -> Result<PairEnergy, TwoCenterError> {
    if comm.size() != partition.n_ranks() {
        return Err(TwoCenterError::Mismatch {
            detail: format!(
                "comm.size() = {}, partition has {} ranks",
                comm.size(),
                partition.n_ranks()
            ),
        });
    }
    if structure.n_atoms() != graph.n_atoms() || structure.n_atoms() != partition.n_atoms() {
        return Err(TwoCenterError::Mismatch {
            detail: format!(
                "atom count mismatch: structure={}, graph={}, partition={}",
                structure.n_atoms(),
                graph.n_atoms(),
                partition.n_atoms()
            ),
        });
    }
    if frozen.screening_table().is_none() || frozen.n_species() != electrostatics.len() {
        return Err(TwoCenterError::Mismatch {
            detail: format!(
                "FrozenSettings must hold an {}x{} screening table s_IJ computed at the first structure",
                electrostatics.len(),
                electrostatics.len()
            ),
        });
    }
    for (i, &sp) in structure.species_ids().iter().enumerate() {
        if sp.index() >= electrostatics.len() {
            return Err(TwoCenterError::SpeciesOutOfRange {
                atom: sphaira_comm::AtomId::new(i),
                species: sp,
                n_species: electrostatics.len(),
            });
        }
    }

    let zero_cell = Cell::new([0, 0, 0]);
    let mut local_u_core = 0.0;
    let mut local_u_h0 = 0.0;

    // Cache self-energy J_{ss}(0) per species since it depends only on species.
    let mut self_j: Vec<Option<f64>> = vec![None; electrostatics.len()];

    for &row_atom in partition.local_atoms(comm.rank()) {
        let sp_i = structure.species(row_atom);
        let ei = &electrostatics[sp_i.index()];

        for pair in graph.row_pairs(row_atom) {
            let col_atom = graph.pair_col(pair);
            let cell = graph.pair_cell(pair);
            let sp_j = structure.species(col_atom);
            let ej = &electrostatics[sp_j.index()];

            if row_atom == col_atom && cell == zero_cell {
                let j0 = match self_j[sp_i.index()] {
                    Some(v) => v,
                    None => {
                        let v = if ei.valence_charge == 0.0 {
                            0.0
                        } else {
                            coulomb_pair_integral_j(
                                |r| ei.eval_density(r),
                                |r| ei.eval_atomic_hartree(r),
                                ei.cutoff_radius,
                                0.0,
                            )?
                        };
                        self_j[sp_i.index()] = Some(v);
                        v
                    }
                };
                local_u_h0 += -0.5 * j0;
            } else {
                if ei.valence_charge == 0.0 || ej.valence_charge == 0.0 {
                    continue;
                }
                let tau = structure.displacement(row_atom, col_atom, cell);
                let dist = (tau[0] * tau[0] + tau[1] * tau[1] + tau[2] * tau[2]).sqrt();
                if dist <= 0.0 {
                    return Err(TwoCenterError::InvalidParameter {
                        detail: format!(
                            "coincident distinct atoms in pair ({row_atom:?}, {col_atom:?}, {cell:?})"
                        ),
                    });
                }

                local_u_core += 0.5 * ei.valence_charge * ej.valence_charge / dist;

                let s_ij = frozen
                    .screening_factor(SpeciesId::new(sp_i.index()), SpeciesId::new(sp_j.index()))
                    .unwrap_or(1.0);
                let s_ji = frozen
                    .screening_factor(SpeciesId::new(sp_j.index()), SpeciesId::new(sp_i.index()))
                    .unwrap_or(1.0);
                let j_ij = coulomb_pair_integral_j(
                    |r| ei.eval_density(r),
                    |r| ej.eval_atomic_hartree(r),
                    ei.cutoff_radius,
                    dist,
                )?;
                let j_ji = coulomb_pair_integral_j(
                    |r| ej.eval_density(r),
                    |r| ei.eval_atomic_hartree(r),
                    ej.cutoff_radius,
                    dist,
                )?;
                // Symmetrized pair average with endpoint-exact screening factors.
                local_u_h0 += -0.25 * (s_ij * j_ij + s_ji * j_ji);
            }
        }
    }

    let mut global = [0.0f64; 2];
    comm.allreduce_ordered(&[local_u_core, local_u_h0], &mut global);
    Ok(PairEnergy {
        u_core: global[0],
        u_h0: global[1],
    })
}
