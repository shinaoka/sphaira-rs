//! Screened interatomic core-core and neutral-atom Hartree pair energies (`Ucore` and `UH0`)
//! with species-pair screening factors `s_IJ` frozen at the first structure
//! (`energy-force.md`, "Screened interatomic terms: Ucore and UH0"; `data-structures.md` §4, §8.1).

use std::f64::consts::{PI, TAU};

use sphaira_comm::{AtomId, Cell, Comm};
use sphaira_structure::{AtomPartition, FrozenSettings, PairGraph, Structure};

use crate::derivative::strain_derivative_add_into;
use crate::error::{TwoCenterError, agree_result};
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

/// Precomputed cylindrical quadrature of [`coulomb_pair_integral_j`] and
/// [`coulomb_pair_integral_j_derivative`] for one density cutoff radius `r_{c,I}`.
struct PairQuadrature {
    r_cut: f64,
    rho_nodes: Vec<f64>,
    rho_weights: Vec<f64>,
    z_nodes: Vec<f64>,
    z_weights: Vec<f64>,
}

impl PairQuadrature {
    fn new(r_cut_i: f64) -> Result<Self, TwoCenterError> {
        if !r_cut_i.is_finite() || r_cut_i < 0.0 {
            return Err(TwoCenterError::InvalidParameter {
                detail: format!("invalid pair integral cutoff radius: r_cut_i={r_cut_i}"),
            });
        }
        if r_cut_i == 0.0 {
            return Ok(Self {
                r_cut: 0.0,
                rho_nodes: Vec::new(),
                rho_weights: Vec::new(),
                z_nodes: Vec::new(),
                z_weights: Vec::new(),
            });
        }

        let rho_grid = QuadratureGrid::gauss_legendre(0.0, r_cut_i, PAIR_ENERGY_GL_RHO_POINTS)?;
        let n_z = pair_energy_z_points(r_cut_i);
        let dz = (2.0 * r_cut_i) / ((n_z - 1) as f64);
        let mut z_nodes = Vec::with_capacity(n_z);
        let mut z_weights = Vec::with_capacity(n_z);
        for iz in 0..n_z {
            z_nodes.push(-r_cut_i + (iz as f64) * dz);
            z_weights.push(if iz == 0 || iz == n_z - 1 {
                0.5 * dz
            } else {
                dz
            });
        }
        Ok(Self {
            r_cut: r_cut_i,
            rho_nodes: rho_grid.nodes,
            rho_weights: rho_grid.weights,
            z_nodes,
            z_weights,
        })
    }

    fn integrate(
        &self,
        distance: f64,
        mut integrand: impl FnMut(f64, f64, f64) -> f64,
    ) -> Result<f64, TwoCenterError> {
        if !distance.is_finite() || distance < 0.0 {
            return Err(TwoCenterError::InvalidParameter {
                detail: format!("invalid pair integral distance: d={distance}"),
            });
        }
        if self.r_cut == 0.0 {
            return Ok(0.0);
        }

        let mut total = 0.0;
        for (iz, &z) in self.z_nodes.iter().enumerate() {
            let wz = self.z_weights[iz];
            let z2 = z * z;
            let zd = z - distance;
            let zd2 = zd * zd;
            let mut rho_sum = 0.0;
            for q in 0..self.rho_nodes.len() {
                let rho = self.rho_nodes[q];
                let rho2 = rho * rho;
                let r_i = (rho2 + z2).sqrt();
                let r_j = (rho2 + zd2).sqrt();
                rho_sum += self.rho_weights[q] * rho * integrand(z, r_i, r_j);
            }
            total += wz * rho_sum;
        }
        Ok(TAU * total)
    }
}

fn eval_j(
    quadrature: &PairQuadrature,
    density_i: impl Fn(f64) -> f64,
    hartree_j: impl Fn(f64) -> f64,
    distance: f64,
) -> Result<f64, TwoCenterError> {
    quadrature.integrate(distance, |_, r_i, r_j| density_i(r_i) * hartree_j(r_j))
}

fn eval_j_derivative(
    quadrature: &PairQuadrature,
    density_i: impl Fn(f64) -> f64,
    hartree_j: impl Fn(f64) -> (f64, f64),
    distance: f64,
) -> Result<f64, TwoCenterError> {
    quadrature.integrate(distance, |z, r_i, r_j| {
        let (_, dv_dr) = hartree_j(r_j);
        density_i(r_i) * dv_dr * (distance - z) / r_j
    })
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
    let quadrature = PairQuadrature::new(r_cut_i)?;
    eval_j(&quadrature, density_i, hartree_j, distance)
}

/// Evaluates `dJ_{IJ}/dd` on the same cylindrical quadrature as [`coulomb_pair_integral_j`],
/// with `n^a_I` fixed and `V^a_{H,J}` moved (`energy-force.md`, "Derivatives of screened
/// interatomic terms"):
///
/// ```text
/// dJ_{IJ}/dd = ∫ d^3 r n^a_I(r) (dV^a_{H,J}/dr)(r_j) (d - z) / r_j,
/// r_j = |r - d ẑ|.
/// ```
///
/// `hartree_j` returns `(V^a_{H,J}, dV^a_{H,J}/dr)` from the same interpolant, e.g.
/// [`AtomicElectrostatics::eval_atomic_hartree_with_derivative`].
///
/// # Errors
///
/// [`TwoCenterError::Quadrature`] or [`TwoCenterError::InvalidParameter`].
pub fn coulomb_pair_integral_j_derivative(
    density_i: impl Fn(f64) -> f64,
    hartree_j: impl Fn(f64) -> (f64, f64),
    r_cut_i: f64,
    distance: f64,
) -> Result<f64, TwoCenterError> {
    let quadrature = PairQuadrature::new(r_cut_i)?;
    eval_j_derivative(&quadrature, density_i, hartree_j, distance)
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

/// Validates the shared inputs of [`compute_pair_energy`] and [`compute_pair_energy_forces`].
fn validate_pair_inputs<C: Comm>(
    structure: &Structure,
    graph: &PairGraph,
    partition: &AtomPartition,
    electrostatics: &[AtomicElectrostatics],
    frozen: &FrozenSettings,
    comm: &C,
) -> Result<(), TwoCenterError> {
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
    Ok(())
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
/// * [`TwoCenterError::SpeciesOutOfRange`] if `structure` references an out-of-range species.
/// * [`TwoCenterError::PeerRankFailed`] if another rank fails, including in input validation;
///   the ranks agree on this before the all-reduce of the energies.
/// * [`TwoCenterError::Quadrature`] or [`TwoCenterError::InvalidParameter`].
pub fn compute_pair_energy<C: Comm>(
    structure: &Structure,
    graph: &PairGraph,
    partition: &AtomPartition,
    electrostatics: &[AtomicElectrostatics],
    frozen: &FrozenSettings,
    comm: &C,
) -> Result<PairEnergy, TwoCenterError> {
    let local = (|| -> Result<[f64; 2], TwoCenterError> {
        validate_pair_inputs(structure, graph, partition, electrostatics, frozen, comm)?;
        let quadratures: Vec<PairQuadrature> = electrostatics
            .iter()
            .map(|e| PairQuadrature::new(e.cutoff_radius))
            .collect::<Result<_, _>>()?;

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
                                eval_j(
                                    &quadratures[sp_i.index()],
                                    |r| ei.eval_density(r),
                                    |r| ei.eval_atomic_hartree(r),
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

                    let s_ij = frozen.screening_factor(sp_i, sp_j).unwrap_or(1.0);
                    let s_ji = frozen.screening_factor(sp_j, sp_i).unwrap_or(1.0);
                    let j_ij = eval_j(
                        &quadratures[sp_i.index()],
                        |r| ei.eval_density(r),
                        |r| ej.eval_atomic_hartree(r),
                        dist,
                    )?;
                    let j_ji = eval_j(
                        &quadratures[sp_j.index()],
                        |r| ej.eval_density(r),
                        |r| ei.eval_atomic_hartree(r),
                        dist,
                    )?;
                    // Symmetrized pair average with endpoint-exact screening factors.
                    local_u_h0 += -0.25 * (s_ij * j_ij + s_ji * j_ji);
                }
            }
        }
        Ok([local_u_core, local_u_h0])
    })();
    let local = agree_result(comm, local)?;

    let mut global = [0.0f64; 2];
    comm.allreduce_ordered(&local, &mut global);
    Ok(PairEnergy {
        u_core: global[0],
        u_h0: global[1],
    })
}

/// Computes the force `F_K = -∂(Ucore + UH0)/∂R_K` (Hartree/bohr) on every atom from the
/// screened interatomic terms (`energy-force.md`, "Derivatives of screened interatomic terms"),
/// over the same pairs as [`compute_pair_energy`].
///
/// For each directed pair `(I, J, L)` owned by the local atom row, with
/// `τ = R_J + L - R_I` and `d = ‖τ‖`:
///
/// ```text
/// F_I += -Z_I Z_J τ / d^3
///        - 0.5 [s_IJ dJ_IJ/dd + s_JI dJ_JI/dd] τ / d
/// ```
///
/// The row sum accounts for the transposed pair `(J, I, -L)`; same-atom pairs (`I = J`,
/// including periodic images) do not depend on `R_I` and contribute nothing. `s_IJ` is frozen
/// and not differentiated. Each atom is owned by one rank; owned rows are gathered with
/// [`Comm::allgatherv`] and restored to `Structure` order, returning one `[f64; 3]` per atom
/// replicated on every rank.
///
/// # Errors
///
/// * [`TwoCenterError::Mismatch`] if `comm`, `partition`, `graph`, `structure`, `electrostatics`,
///   or `frozen` screening factors are inconsistent or missing.
/// * [`TwoCenterError::SpeciesOutOfRange`] if `structure` references an out-of-range species.
/// * [`TwoCenterError::PeerRankFailed`] if another rank fails, including in input validation;
///   the ranks agree on this before the all-gather of the owned rows (a rank without atoms
///   sends none).
/// * [`TwoCenterError::Quadrature`] or [`TwoCenterError::InvalidParameter`].
pub fn compute_pair_energy_forces<C: Comm>(
    structure: &Structure,
    graph: &PairGraph,
    partition: &AtomPartition,
    electrostatics: &[AtomicElectrostatics],
    frozen: &FrozenSettings,
    comm: &C,
) -> Result<Vec<[f64; 3]>, TwoCenterError> {
    pair_energy_derivatives(
        structure,
        graph,
        partition,
        electrostatics,
        frozen,
        comm,
        false,
    )
    .map(|(forces, _)| forces)
}

/// Forces of [`compute_pair_energy_forces`] and the strain derivative of `Ucore + UH0` (Hartree, not
/// symmetrized; `energy-force.md`, "Stress": "Contributions of each term"), over the same pairs as
/// [`compute_pair_energy`]:
///
/// ```text
/// Σ_γη = Σ_{I,(J,L) != (I,0)} { -(1/2) Z_I Z_J / d^3
///                               - (1/4) [s_IJ dJ_IJ/dd + s_JI dJ_JI/dd] / d } τ_γ τ_η
/// ```
///
/// `s_IJ` is a constant. Pairs of an atom with its own periodic image give no force, but they do
/// contribute here. Returns `(forces, stress)`; the forces are bitwise those of
/// [`compute_pair_energy_forces`].
///
/// # Errors
///
/// Those of [`compute_pair_energy_forces`].
pub fn compute_pair_energy_forces_and_stress<C: Comm>(
    structure: &Structure,
    graph: &PairGraph,
    partition: &AtomPartition,
    electrostatics: &[AtomicElectrostatics],
    frozen: &FrozenSettings,
    comm: &C,
) -> Result<(Vec<[f64; 3]>, [[f64; 3]; 3]), TwoCenterError> {
    pair_energy_derivatives(
        structure,
        graph,
        partition,
        electrostatics,
        frozen,
        comm,
        true,
    )
}

fn pair_energy_derivatives<C: Comm>(
    structure: &Structure,
    graph: &PairGraph,
    partition: &AtomPartition,
    electrostatics: &[AtomicElectrostatics],
    frozen: &FrozenSettings,
    comm: &C,
    with_stress: bool,
) -> Result<(Vec<[f64; 3]>, [[f64; 3]; 3]), TwoCenterError> {
    let zero_cell = Cell::new([0, 0, 0]);
    let mut local_stress = [[0.0f64; 3]; 3];
    let local = (|| -> Result<Vec<[f64; 3]>, TwoCenterError> {
        validate_pair_inputs(structure, graph, partition, electrostatics, frozen, comm)?;
        let quadratures: Vec<PairQuadrature> = electrostatics
            .iter()
            .map(|e| PairQuadrature::new(e.cutoff_radius))
            .collect::<Result<_, _>>()?;

        let owned = partition.local_atoms(comm.rank());
        let mut local = Vec::with_capacity(owned.len());
        for &row_atom in owned {
            let sp_i = structure.species(row_atom);
            let ei = &electrostatics[sp_i.index()];
            let mut force = [0.0f64; 3];

            for pair in graph.row_pairs(row_atom) {
                let col_atom = graph.pair_col(pair);
                let cell = graph.pair_cell(pair);
                // Same-atom pairs do not depend on the atom position: a periodic image gives no
                // force, but it is strained; the self term I = J, L = 0 contributes to neither.
                let same_atom = row_atom == col_atom;
                if same_atom && (!with_stress || cell == zero_cell) {
                    continue;
                }
                let sp_j = structure.species(col_atom);
                let ej = &electrostatics[sp_j.index()];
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

                let inv_d = 1.0 / dist;
                let inv_d3 = inv_d * inv_d * inv_d;
                let core_coeff = -ei.valence_charge * ej.valence_charge * inv_d3;

                let s_ij = frozen.screening_factor(sp_i, sp_j).unwrap_or(1.0);
                let s_ji = frozen.screening_factor(sp_j, sp_i).unwrap_or(1.0);
                let dj_ij = eval_j_derivative(
                    &quadratures[sp_i.index()],
                    |r| ei.eval_density(r),
                    |r| ej.eval_atomic_hartree_with_derivative(r),
                    dist,
                )?;
                let dj_ji = eval_j_derivative(
                    &quadratures[sp_j.index()],
                    |r| ej.eval_density(r),
                    |r| ei.eval_atomic_hartree_with_derivative(r),
                    dist,
                )?;
                let coeff = core_coeff - 0.5 * (s_ij * dj_ij + s_ji * dj_ji) * inv_d;
                if !same_atom {
                    force[0] += coeff * tau[0];
                    force[1] += coeff * tau[1];
                    force[2] += coeff * tau[2];
                }
                if with_stress {
                    // `coeff τ` is the force on I from (I, J, L) and its transposed pair together;
                    // the stress sum visits both, so each adds half.
                    let du_dtau = tau.map(|t| 0.5 * coeff * t);
                    strain_derivative_add_into(&mut local_stress, du_dtau, tau);
                }
            }
            local.push(force);
        }
        Ok(local)
    })();
    let local = agree_result(comm, local)?;

    let counts: Vec<usize> = (0..comm.size())
        .map(|rank| 3 * partition.local_atoms(rank).len())
        .collect();
    let mut gathered = vec![0.0f64; counts.iter().sum()];
    comm.allgatherv(local.as_flattened(), &counts, &mut gathered);

    let mut rank_offsets = Vec::with_capacity(counts.len());
    let mut offset = 0usize;
    for &count in &counts {
        rank_offsets.push(offset);
        offset += count;
    }
    let mut rank_seen = vec![0usize; counts.len()];
    let mut forces = Vec::with_capacity(structure.n_atoms());
    for atom_index in 0..structure.n_atoms() {
        let atom = AtomId::new(atom_index);
        let rank = partition.owner(atom);
        let k = rank_seen[rank];
        debug_assert_eq!(partition.local_atoms(rank)[k], atom);
        let base = rank_offsets[rank] + 3 * k;
        forces.push([gathered[base], gathered[base + 1], gathered[base + 2]]);
        rank_seen[rank] += 1;
    }

    let mut stress = [[0.0f64; 3]; 3];
    if with_stress {
        comm.allreduce_ordered(local_stress.as_flattened(), stress.as_flattened_mut());
    }
    Ok((forces, stress))
}
