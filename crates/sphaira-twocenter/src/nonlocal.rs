//! Nonlocal pseudopotential (`V_NL`) projector overlaps and driver
//! (`nonlocal-pseudopotential.md` §1.3, §3, §4, §7).

use std::collections::HashMap;
use std::sync::Arc;

use sphaira_atomdata::{BesselParams, SpeciesData, radial_to_wavenumber};
use sphaira_blocks::BlockMatrix;
use sphaira_comm::{PairId, Spin};
use sphaira_structure::{AtomPartition, OrbitalLayout, PairGraph, Structure};

use crate::contract::BatchedProjectorContractions;
use crate::error::TwoCenterError;
use crate::gaunt::{RealGauntTable, damping_factor};
use crate::overlap_kinetic::{
    OverlapBlockScratch, QuadratureGrid, ShellWaveTable, SpeciesBasisWaveTables,
    eval_overlap_block, overlap_and_kinetic_block_on_kgrid, validate_species_tables,
};

#[cfg(test)]
mod tests;

/// Precomputed scalar-relativistic nonlocal projector wave-number tables for one species
/// (`nonlocal-pseudopotential.md` §1.3, §4.2, §7).
#[derive(Clone, Debug)]
pub struct NonlocalSpeciesTable {
    /// PAO cutoff radius `r_c` (bohr), used for pair selection (`nonlocal-pseudopotential.md` §3.3).
    pub cutoff_radius: f64,
    /// Largest projector angular momentum `l_p` (0 if no projectors).
    pub l_max: usize,
    /// Total number of projector angular channels `Σ_p (2 l_p + 1)`.
    pub n_channels: usize,
    /// Scalar projectors transformed onto the uniform `V_NL` k-grid.
    pub shells: Vec<ShellWaveTable>,
    /// Diagonal projector energies `ε_p` expanded per `(p, μ)` channel (length `n_channels`).
    pub channel_energies: Vec<f64>,
}

impl NonlocalSpeciesTable {
    /// Builds the scalar-relativistic projector table of `species` (`JAveraging::Projector`,
    /// `nonlocal-pseudopotential.md` §4.2, §7).
    pub fn build(species: &SpeciesData, bessel: &BesselParams, k_grid: &QuadratureGrid) -> Self {
        let r_upper = species.transform_radius();
        let mut shells = Vec::with_capacity(species.scalar_projectors().len());
        let mut channel_energies = Vec::new();
        let mut l_max = 0usize;

        for proj in species.scalar_projectors() {
            let table = radial_to_wavenumber(&proj.radial, proj.l, r_upper, bessel);
            shells.push(ShellWaveTable::from_wavenumber_table(&table, k_grid));
            let deg = 2 * proj.l + 1;
            for _ in 0..deg {
                channel_energies.push(proj.energy);
            }
            if proj.l > l_max {
                l_max = proj.l;
            }
        }

        Self {
            cutoff_radius: species.cutoff_radius(),
            l_max,
            n_channels: channel_energies.len(),
            shells,
            channel_energies,
        }
    }
}

/// Pure kernel computing the real-space projector overlap block
/// `C^K_{a, pμ}(τ_{IK}) = ⟨φ_{I a} | β^K_{pμ}(· - τ_{IK})⟩` in column-major order (`n_I × M_K`)
/// (`nonlocal-pseudopotential.md` §3.1).
pub fn projector_overlap_block(
    basis_shells: &[ShellWaveTable],
    proj_shells: &[ShellWaveTable],
    r_cut: f64,
    tau_ik: [f64; 3],
    k_grid: &QuadratureGrid,
    gaunt: &RealGauntTable,
) -> Vec<f64> {
    let n_basis: usize = basis_shells.iter().map(|s| 2 * s.l + 1).sum();
    let n_proj: usize = proj_shells.iter().map(|s| 2 * s.l + 1).sum();
    let mut out = vec![0.0; n_basis * n_proj];
    overlap_and_kinetic_block_on_kgrid(
        basis_shells,
        proj_shells,
        r_cut,
        tau_ik,
        k_grid,
        gaunt,
        &mut out,
        None,
    );
    out
}

/// Pure kernel computing the projector overlap block `C^K_{a,pμ}(τ_{IK})` and its gradient with
/// respect to `τ_{IK}` (`nonlocal-pseudopotential.md` §3.1, §6;
/// `two-center-overlap-kinetic.md`, "Derivatives with respect to the interatomic vector").
///
/// Writes the column-major `n_basis × n_proj` values into `out_value` and `∇_τ` into `out_grad`.
/// Values and gradients come from the same [`eval_overlap_block`] evaluation.
///
/// # Panics
///
/// If `out_value` or `out_grad` length differs from `n_basis * n_proj`, or if `gaunt` does not
/// cover the shells' angular momenta.
#[allow(clippy::too_many_arguments)]
// INVARIANT: pure kernel takes explicit inputs and output buffers per data-structures §9.
pub fn projector_overlap_block_with_gradient(
    basis_shells: &[ShellWaveTable],
    proj_shells: &[ShellWaveTable],
    r_cut: f64,
    tau_ik: [f64; 3],
    k_grid: &QuadratureGrid,
    gaunt: &RealGauntTable,
    out_value: &mut [f64],
    out_grad: &mut [[f64; 3]],
) {
    let mut scratch = OverlapBlockScratch::new();
    eval_overlap_block(
        basis_shells,
        proj_shells,
        r_cut,
        tau_ik,
        k_grid,
        gaunt,
        out_value,
        None,
        Some(out_grad),
        None,
        &mut scratch,
    );
}

/// Computes the distributed scalar-relativistic nonlocal pseudopotential [`BlockMatrix`] `V_NL`
/// for the rows owned by `rank` (`nonlocal-pseudopotential.md` §3.2–3.4; `data-structures.md` §8).
///
/// * Third atoms `K` are the intersection `graph.common_neighbors(pair)` (PAO cutoffs, not
///   projector extents; §3.3).
/// * Column-atom projector overlaps `⟨φ_J | β^K⟩` are recomputed locally by the row owner (no
///   communication), cached per `PairId` within the rank.
/// * Small-block contractions `(C_IK diag(ε_K)) @ C_JK^T` are batched via `tenferro-einsum`.
/// * The C² damping function is applied per pair **after** the sum over `K` (§3.4).
///
/// # Errors
///
/// [`TwoCenterError::SpeciesOutOfRange`], [`TwoCenterError::Mismatch`],
/// [`TwoCenterError::Contraction`], or [`TwoCenterError::Blocks`].
#[allow(clippy::too_many_arguments)]
// INVARIANT: driver takes explicit immutable inputs per data-structures §9 (no global state).
pub fn compute_vnl(
    structure: &Structure,
    graph: Arc<PairGraph>,
    layout: Arc<OrbitalLayout>,
    partition: Arc<AtomPartition>,
    rank: usize,
    n_spin: usize,
    species_basis: &[SpeciesBasisWaveTables],
    species_nl: &[NonlocalSpeciesTable],
    k_grid: &QuadratureGrid,
    gaunt: &RealGauntTable,
) -> Result<BlockMatrix<f64>, TwoCenterError> {
    validate_species_tables(structure, &layout, species_basis)?;
    if species_nl.len() != species_basis.len() {
        return Err(TwoCenterError::Mismatch {
            detail: format!(
                "nonlocal table count {} != basis table count {}",
                species_nl.len(),
                species_basis.len()
            ),
        });
    }

    let mut vnl = BlockMatrix::<f64>::zeros(graph, layout, partition, rank, n_spin)?;
    let mut cache: HashMap<PairId, Vec<f64>> = HashMap::new();
    let mut batch = BatchedProjectorContractions::new();

    for local_idx in 0..vnl.n_local_pairs() {
        let pair = vnl.local_pairs()[local_idx];
        let row_atom = vnl.graph().pair_row(pair);
        let col_atom = vnl.graph().pair_col(pair);
        let n_i = vnl.layout().atom_n_orbitals(row_atom);
        let n_j = vnl.layout().atom_n_orbitals(col_atom);

        let common = vnl.graph().common_neighbors(pair);
        for (pair_ik, pair_jk) in common {
            let k_atom = vnl.graph().pair_col(pair_ik);
            let sp_k_idx = structure.species(k_atom).index();
            let nl_k = &species_nl[sp_k_idx];
            if nl_k.n_channels == 0 {
                continue;
            }

            cache.entry(pair_ik).or_insert_with(|| {
                eval_pair_projector_overlap(
                    structure,
                    vnl.graph(),
                    pair_ik,
                    species_basis,
                    species_nl,
                    k_grid,
                    gaunt,
                )
            });
            cache.entry(pair_jk).or_insert_with(|| {
                eval_pair_projector_overlap(
                    structure,
                    vnl.graph(),
                    pair_jk,
                    species_basis,
                    species_nl,
                    k_grid,
                    gaunt,
                )
            });

            let c_ik = &cache[&pair_ik];
            let c_jk = &cache[&pair_jk];
            batch.push(
                local_idx,
                n_i,
                n_j,
                nl_k.n_channels,
                c_ik,
                c_jk,
                &nl_k.channel_energies,
            );
        }
    }

    let spin0 = Spin::new(0);
    batch.execute(|local_idx, contrib| {
        let dst = vnl.local_block_mut(spin0, local_idx);
        for (d, &c) in dst.iter_mut().zip(contrib) {
            *d += c;
        }
    })?;

    // Apply C² pair damping AFTER summing over all third atoms K (`nonlocal-pseudopotential.md` §3.4).
    for local_idx in 0..vnl.n_local_pairs() {
        let pair = vnl.local_pairs()[local_idx];
        let row_atom = vnl.graph().pair_row(pair);
        let col_atom = vnl.graph().pair_col(pair);
        let cell = vnl.graph().pair_cell(pair);
        let tau = structure.displacement(row_atom, col_atom, cell);
        let dist = (tau[0] * tau[0] + tau[1] * tau[1] + tau[2] * tau[2]).sqrt();
        let r_cut = species_basis[structure.species(row_atom).index()].cutoff_radius
            + species_basis[structure.species(col_atom).index()].cutoff_radius;
        let damp = damping_factor(dist, r_cut);
        if damp != 1.0 {
            for v in vnl.local_block_mut(spin0, local_idx) {
                *v *= damp;
            }
        }
    }

    if n_spin == 2 {
        let s0 = vnl.spin_values(Spin::new(0)).to_vec();
        vnl.spin_values_mut(Spin::new(1)).copy_from_slice(&s0);
    }

    Ok(vnl)
}

fn eval_pair_projector_overlap(
    structure: &Structure,
    graph: &PairGraph,
    pair_ak: PairId,
    species_basis: &[SpeciesBasisWaveTables],
    species_nl: &[NonlocalSpeciesTable],
    k_grid: &QuadratureGrid,
    gaunt: &RealGauntTable,
) -> Vec<f64> {
    let atom_a = graph.pair_row(pair_ak);
    let atom_k = graph.pair_col(pair_ak);
    let cell = graph.pair_cell(pair_ak);
    let basis_a = &species_basis[structure.species(atom_a).index()];
    let nl_k = &species_nl[structure.species(atom_k).index()];
    let tau = structure.displacement(atom_a, atom_k, cell);
    let r_cut = basis_a.cutoff_radius + nl_k.cutoff_radius;
    projector_overlap_block(&basis_a.shells, &nl_k.shells, r_cut, tau, k_grid, gaunt)
}
