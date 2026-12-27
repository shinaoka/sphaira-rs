//! Atomic-density correction to the exchange-correlation energy `ΔE_xc^(0)`
//! (`grid-poisson-xc.md` §4.7; `energy-force.md`, "Atomic-density correction to
//! exchange-correlation", book commit `6626e0e5`).
//!
//! Computes:
//! ```text
//! ΔE_xc^(0) = E_xc^(0) - E_xc^{grid,0}
//!
//! E_xc^{grid,0} = ΔV Σ_p (n^a + n^pcc) ε^CA_xc(n^a + n^pcc)
//! E_xc^(0)      = Σ_I ∫_{‖x‖ < r_{c,I}} n̂_I(‖x‖) ε^CA_xc(n̂(R_I + x)) d³x
//! ```
//! where `n̂_I = n^a_I + n^pcc_I` enters the atom-centered term **both as weight and inside
//! `ε^CA_xc`**, and `ε^CA_xc` is always the unpolarized Ceperley–Alder PZ81 LDA (threshold
//! `1e-15` bohr⁻³) regardless of `scf.XcType`.
//!
//! The `n^pcc_I` of the atom-centered term is tabulated on the PAO radial grid
//! ([`SpeciesGridTables::eval_atom_centered_pcc_density`]); the grid term interpolates the VPS
//! table directly.

use sphaira_comm::{Cell, Comm, Spin};
use sphaira_structure::{AtomPartition, PairGraph, Structure};

use crate::constants::SpeciesGridTables;
use crate::error::GridError;
use crate::field::RealField;
use crate::xc::functionals::eval_lda_ca_pz;
use crate::xc::lebedev::{DEFAULT_LEBEDEV_POINTS, LebedevRule};

/// Density at `r_s = 1`. Probe for `sphaira-rs#113`, not for merging: both terms print the
/// electrons on the side `r_s >= 1`, which the discontinuity of PZ81 multiplies.
const DENSITY_AT_RS_ONE: f64 = 3.0 / (4.0 * std::f64::consts::PI);

/// Default number of radial Gauss–Legendre points on `[0, r_{c,I}]` (`grid-poisson-xc.md` §4.7).
pub const DEFAULT_RADIAL_GL_POINTS: usize = 150;

/// Quadrature settings for the atom-centered part of `ΔE_xc^(0)` (`grid-poisson-xc.md` §4.7).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AtomicXcQuadrature {
    /// Number of radial Gauss–Legendre points on `[0, r_{c,I}]` (default `150`).
    pub n_radial: usize,
    /// Number of Lebedev angular points (`scf.Num.Leb.Grid`, default `590`).
    pub n_lebedev: usize,
}

impl Default for AtomicXcQuadrature {
    fn default() -> Self {
        Self {
            n_radial: DEFAULT_RADIAL_GL_POINTS,
            n_lebedev: DEFAULT_LEBEDEV_POINTS,
        }
    }
}

/// Constant atomic-density exchange-correlation correction `ΔE_xc^(0)` (Hartree)
/// (`grid-poisson-xc.md` §4.7; `energy-force.md`, "Atomic-density correction to
/// exchange-correlation").
///
/// Built once per structure and added to `U_xc` when `scf.Exc0.correction.flag` is on (half to
/// `Uxc0` and half to `Uxc1`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AtomicXcCorrection {
    /// Fine atom-centered spherical quadrature term `E_xc^(0)` (Ha).
    pub atomic_energy: f64,
    /// Coarse real-space grid term `ΔV Σ_p (n^a + n^pcc) ε^CA_xc(n^a + n^pcc)` (Ha).
    pub grid_energy: f64,
    /// Net correction `ΔE_xc^(0) = atomic_energy - grid_energy` (Ha).
    pub delta_e_xc0: f64,
}

/// Computes the coarse real-space grid part `E_xc^{grid,0} = ΔV Σ_p (n^a + n^pcc) ε^CA_xc(n^a + n^pcc)`
/// (`grid-poisson-xc.md` §4.7; `energy-force.md`).
///
/// Handles both unpolarized (`pcc_density.n_spin() == 1`, where the channel stores `0.5 * n^pcc`)
/// and collinear spin-polarized (`pcc_density.n_spin() == 2`, including open-core PCC where
/// `n^pcc = pcc[0] + pcc[1]`). Uses [`Comm::allreduce_ordered`] for bitwise repeatability at fixed
/// rank count.
///
/// # Errors
///
/// * [`GridError::InvalidSpinCount`] / [`GridError::InvalidParameter`] if `atomic_density` does
///   not have `n_spin == 1`.
/// * [`GridError::GridMismatch`] if `atomic_density` and `pcc_density` disagree on grid spec,
///   partition, or rank.
/// * [`GridError::CommMismatch`] if `comm` disagrees with the fields' partition or rank.
///
/// # Examples
///
/// ```
/// # use std::sync::Arc;
/// # use sphaira_comm::SpeciesId;
/// # use sphaira_grid::{GridPartition, GridSpec, RealField};
/// # use sphaira_structure::Structure;
/// # let cell = [[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]];
/// # let structure = Structure::new(cell, vec![[0.0; 3]], vec![SpeciesId::new(0)], vec![[0.5; 2]])?;
/// # let spec = Arc::new(GridSpec::from_divisions(&structure, [4; 3], None)?);
/// # let pcc = RealField::zeros(spec.clone(), Arc::new(GridPartition::new(spec.divisions(), 1)?), 0, 1)?;
/// use sphaira_comm::{SelfComm, Spin};
/// use sphaira_grid::compute_atomic_xc_grid_term;
///
/// let mut atomic_density = pcc.clone();
/// atomic_density.spin_slice_mut(Spin::new(0)).fill(0.25);
/// assert!(compute_atomic_xc_grid_term(&SelfComm, &atomic_density, &pcc)? < 0.0);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn compute_atomic_xc_grid_term<C: Comm>(
    comm: &C,
    atomic_density: &RealField,
    pcc_density: &RealField,
) -> Result<f64, GridError> {
    if atomic_density.n_spin() != 1 {
        return Err(GridError::InvalidParameter {
            detail: format!(
                "atomic_density n^a must have n_spin == 1 (total density), got {}",
                atomic_density.n_spin()
            ),
        });
    }
    if atomic_density.spec() != pcc_density.spec()
        || atomic_density.partition() != pcc_density.partition()
        || atomic_density.rank() != pcc_density.rank()
    {
        return Err(GridError::GridMismatch {
            detail:
                "atomic_density and pcc_density have incompatible grid specs, partitions, or ranks"
                    .to_string(),
        });
    }
    if comm.size() != atomic_density.partition().n_ranks() || comm.rank() != atomic_density.rank() {
        return Err(GridError::CommMismatch {
            detail: format!(
                "comm (rank {}, size {}) does not match field (rank {}, n_ranks {})",
                comm.rank(),
                comm.size(),
                atomic_density.rank(),
                atomic_density.partition().n_ranks()
            ),
        });
    }

    let na = atomic_density.spin_slice(Spin::new(0));
    let mut dilute = 0.0f64;
    let mut dense_points = 0usize;
    let local_sum = if pcc_density.n_spin() == 1 {
        let pcc_half = pcc_density.spin_slice(Spin::new(0));
        let mut acc = 0.0f64;
        for (&na_p, &pcc_h) in na.iter().zip(pcc_half) {
            let n_hat = na_p + 2.0 * pcc_h;
            if n_hat <= DENSITY_AT_RS_ONE {
                dilute += n_hat;
            } else {
                dense_points += 1;
            }
            let pt = eval_lda_ca_pz(n_hat);
            acc += n_hat * pt.eps_xc;
        }
        acc
    } else {
        let pcc_up = pcc_density.spin_slice(Spin::new(0));
        let pcc_dn = pcc_density.spin_slice(Spin::new(1));
        let mut acc = 0.0f64;
        for ((&na_p, &pu), &pd) in na.iter().zip(pcc_up).zip(pcc_dn) {
            let n_hat = na_p + (pu + pd);
            let pt = eval_lda_ca_pz(n_hat);
            acc += n_hat * pt.eps_xc;
        }
        acc
    };

    let mut total = [0.0f64];
    comm.allreduce_ordered(&[local_sum], &mut total);
    let voxel = atomic_density.spec().voxel_volume();
    println!("PROBE grid dilute {:.15e} dense_points {dense_points}", voxel * dilute);
    Ok(voxel * total[0])
}

/// Computes the fine atom-centered spherical quadrature term
/// `E_xc^(0) = Σ_I ∫_{‖x‖ < r_{c,I}} n̂_I(‖x‖) ε^CA_xc(n̂(R_I + x)) d³x`
/// (`grid-poisson-xc.md` §4.7; `energy-force.md`).
///
/// Uses `quadrature.n_radial`-point Gauss–Legendre on `[0, r_{c,I}]`
/// (`tsci_specials::roots_legendre`) and `quadrature.n_lebedev`-point Lebedev angular quadrature.
/// Row owners sum over their owned atoms in deterministic `AtomId` order and combine across ranks
/// via [`Comm::allreduce_ordered`]. The supplied `graph` is checked only for its atom count;
/// quadrature neighbors are rebuilt from the species table cutoffs.
///
/// # Errors
///
/// * [`GridError::Structure`] if an atom's species is out of range or the neighbor graph
///   cannot be built from the table cutoffs (for example, if periodic image indices overflow).
/// * [`GridError::InvalidParameter`] if `quadrature.n_radial == 0`, `quadrature.n_lebedev` is
///   unsupported, or `roots_legendre` fails.
/// * [`GridError::CommMismatch`] / [`GridError::GridMismatch`] if `comm`, `structure`, `graph`,
///   `atom_partition`, and `tables` are inconsistent.
///
/// # Examples
///
/// ```
/// # use sphaira_comm::SpeciesId;
/// # use sphaira_structure::{AtomPartition, OrbitalLayout, PairGraph, Structure};
/// # let cell = [[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]];
/// # let structure = Structure::new(cell, vec![[0.0; 3]], vec![SpeciesId::new(0)], vec![[0.0; 2]])?;
/// # let graph = PairGraph::from_atom_cutoffs(&structure, &[1.0])?;
/// # let atoms = AtomPartition::new(&structure, &OrbitalLayout::from_counts(vec![1]), &graph, 1)?;
/// use sphaira_comm::SelfComm;
/// use sphaira_grid::{compute_atomic_xc_quadrature_term, AtomicXcQuadrature, SpeciesGridTables};
///
/// // An empty atom contributes no XC energy.
/// let tables = [SpeciesGridTables::from_tables(0.0, 1.0, None, None, None)?];
/// let energy = compute_atomic_xc_quadrature_term(
///     &SelfComm, &structure, &graph, &atoms, &tables, AtomicXcQuadrature::default(),
/// )?;
/// assert_eq!(energy, 0.0);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn compute_atomic_xc_quadrature_term<C: Comm>(
    comm: &C,
    structure: &Structure,
    graph: &PairGraph,
    atom_partition: &AtomPartition,
    tables: &[SpeciesGridTables],
    quadrature: AtomicXcQuadrature,
) -> Result<f64, GridError> {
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
    if structure.n_atoms() != graph.n_atoms() || structure.n_atoms() != atom_partition.n_atoms() {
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
    let leb_pts = leb.points();
    let leb_wts = leb.weights();
    let leb_weight_sum: f64 = leb_wts.iter().copied().sum();

    let zero_cell = Cell::new([0, 0, 0]);
    let mut local_energy = 0.0f64;
    let mut dilute = 0.0f64;
    let mut neighbors: Vec<([f64; 3], usize, f64)> = Vec::new();

    for &atom_i in atom_partition.local_atoms(comm.rank()) {
        let sp_i = structure.species(atom_i).index();
        let tab_i = &tables[sp_i];
        let rc_i = tab_i.cutoff_radius();
        if rc_i <= 0.0 {
            continue;
        }

        // Collect all non-self neighbor images (J, L) within pair range of atom I.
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
            neighbors.push((tau, sp_j, rc_j * rc_j));
        }

        let half_rc = 0.5 * rc_i;
        let mut atom_sum = 0.0f64;

        for (&t_q, &w_q) in gl_rule.nodes().iter().zip(gl_rule.weights()) {
            let r = half_rc * (1.0 + t_q);
            let n_hat_i = tab_i.eval_atomic_density(r) + tab_i.eval_atom_centered_pcc_density(r);
            if n_hat_i == 0.0 {
                continue;
            }
            let w_rad = half_rc * w_q * r * r;

            if neighbors.is_empty() {
                // Isolated atom: spherically symmetric integrand; angular weights sum to 4π.
                let pt = eval_lda_ca_pz(n_hat_i);
                atom_sum += w_rad * leb_weight_sum * n_hat_i * pt.eps_xc;
                continue;
            }

            let mut shell_sum = 0.0f64;
            for (&u, &w_ang) in leb_pts.iter().zip(leb_wts) {
                let x0 = r * u[0];
                let x1 = r * u[1];
                let x2 = r * u[2];
                let mut n_hat_tot = n_hat_i;
                for &(tau, sp_j, rc_j_sq) in &neighbors {
                    let dx = x0 - tau[0];
                    let dy = x1 - tau[1];
                    let dz = x2 - tau[2];
                    let dist_sq = dx * dx + dy * dy + dz * dz;
                    if dist_sq < rc_j_sq {
                        let dist = dist_sq.sqrt();
                        let tab_j = &tables[sp_j];
                        n_hat_tot += tab_j.eval_atomic_density(dist)
                            + tab_j.eval_atom_centered_pcc_density(dist);
                    }
                }
                if n_hat_tot <= DENSITY_AT_RS_ONE {
                    dilute += w_rad * w_ang * n_hat_i;
                }
                let pt = eval_lda_ca_pz(n_hat_tot);
                shell_sum += w_ang * n_hat_i * pt.eps_xc;
            }
            atom_sum += w_rad * shell_sum;
        }
        local_energy += atom_sum;
    }

    let mut total = [0.0f64];
    comm.allreduce_ordered(&[local_energy], &mut total);
    println!("PROBE quadrature dilute {dilute:.15e}");
    Ok(total[0])
}

/// Computes the complete constant atomic-density XC correction `ΔE_xc^(0) = E_xc^(0) - E_xc^{grid,0}`
/// (`grid-poisson-xc.md` §4.7; `energy-force.md`, "Atomic-density correction to
/// exchange-correlation").
///
/// # Errors
///
/// Any error from [`compute_atomic_xc_grid_term`] or [`compute_atomic_xc_quadrature_term`].
///
/// # Examples
///
/// ```
/// # use std::sync::Arc;
/// # use sphaira_comm::SpeciesId;
/// # use sphaira_grid::{GridPartition, GridSpec, RealField, SpeciesGridTables};
/// # use sphaira_structure::{AtomPartition, OrbitalLayout, PairGraph, Structure};
/// # let cell = [[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]];
/// # let structure = Structure::new(cell, vec![[0.0; 3]], vec![SpeciesId::new(0)], vec![[0.0; 2]])?;
/// # let graph = PairGraph::from_atom_cutoffs(&structure, &[1.0])?;
/// # let atoms = AtomPartition::new(&structure, &OrbitalLayout::from_counts(vec![1]), &graph, 1)?;
/// # let spec = Arc::new(GridSpec::from_divisions(&structure, [4; 3], None)?);
/// # let atomic_density = RealField::zeros(spec.clone(), Arc::new(GridPartition::new(spec.divisions(), 1)?), 0, 1)?;
/// # let pcc = atomic_density.clone();
/// # let tables = [SpeciesGridTables::from_tables(0.0, 1.0, None, None, None)?];
/// use sphaira_comm::SelfComm;
/// use sphaira_grid::{compute_atomic_xc_correction, AtomicXcQuadrature};
///
/// let correction = compute_atomic_xc_correction(
///     &SelfComm, &structure, &graph, &atoms, &tables, &atomic_density, &pcc,
///     AtomicXcQuadrature::default(),
/// )?;
/// assert_eq!(correction.delta_e_xc0, 0.0);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[allow(clippy::too_many_arguments)]
// INVARIANT: thin driver taking explicit replicated inputs and distributed constant fields per `data-structures.md` §8.1.
pub fn compute_atomic_xc_correction<C: Comm>(
    comm: &C,
    structure: &Structure,
    graph: &PairGraph,
    atom_partition: &AtomPartition,
    tables: &[SpeciesGridTables],
    atomic_density: &RealField,
    pcc_density: &RealField,
    quadrature: AtomicXcQuadrature,
) -> Result<AtomicXcCorrection, GridError> {
    let grid_energy = compute_atomic_xc_grid_term(comm, atomic_density, pcc_density)?;
    let atomic_energy = compute_atomic_xc_quadrature_term(
        comm,
        structure,
        graph,
        atom_partition,
        tables,
        quadrature,
    )?;
    Ok(AtomicXcCorrection {
        atomic_energy,
        grid_energy,
        delta_e_xc0: atomic_energy - grid_energy,
    })
}
