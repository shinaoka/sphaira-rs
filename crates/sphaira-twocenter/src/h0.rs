//! Structure-only Hamiltonian `H0 = T + V_NL + V_NA` and precomputed two-center species tables
//! (`data-structures.md` §4, §8).

use std::sync::Arc;

use sphaira_atomdata::{BesselParams, GlobalTables, SpeciesData};
use sphaira_blocks::BlockMatrix;
use sphaira_structure::{AtomPartition, OrbitalLayout, PairGraph, Structure};

use crate::error::TwoCenterError;
use crate::gaunt::RealGauntTable;
use crate::neutral_atom::{AtomicElectrostatics, VnaParams, VnaSpeciesTable, compute_vna};
use crate::nonlocal::{NonlocalSpeciesTable, compute_vnl};
use crate::overlap_kinetic::{
    K_MIN_DEFAULT, QuadratureGrid, SpeciesBasisWaveTables, compute_overlap_and_kinetic,
};

#[cfg(test)]
mod tests;

/// Precomputed species-level wave-number, nonlocal projector, neutral-atom and Gaunt tables
/// replicated on every rank (`data-structures.md` §4, §8).
///
/// Built once from `&[SpeciesData]` and reused for any geometry of the same species set.
#[derive(Clone, Debug)]
pub struct TwoCenterTables {
    /// Bessel radial-transform parameters (`1DFFT.*`).
    pub bessel_params: BesselParams,
    /// Neutral-atom expansion parameters (`scf.BufferL.VNA`, `scf.RadialF.VNA`, GL orders).
    pub vna_params: VnaParams,
    /// Maximum angular momentum of the neutral-atom expansion (`max_l_basis + buffer_l`).
    pub vna_l_max: usize,
    /// Uniform trapezoidal wavenumber grid for `S`, `T`, and `V_NL`.
    pub k_grid_uniform: QuadratureGrid,
    /// Gauss–Legendre wavenumber grid for `V_NA`.
    pub k_grid_gl: QuadratureGrid,
    /// Sparse real Gaunt table covering basis, nonlocal projectors and neutral-atom projectors.
    pub gaunt: RealGauntTable,
    /// Basis wave-number tables per species.
    pub species_basis: Vec<SpeciesBasisWaveTables>,
    /// Scalar nonlocal projector tables per species.
    pub species_nl: Vec<NonlocalSpeciesTable>,
    /// Renormalized atomic density, Hartree potential and neutral-atom potential per species.
    pub electrostatics: Vec<AtomicElectrostatics>,
    /// Neutral-atom projector-expansion and same-atom tables per species.
    pub species_vna: Vec<VnaSpeciesTable>,
}

impl TwoCenterTables {
    /// Builds all replicated two-center species tables with default [`VnaParams`] and the
    /// parameters in `global` (`data-structures.md` §4).
    ///
    /// # Errors
    ///
    /// [`TwoCenterError::Quadrature`], [`TwoCenterError::InvalidParameter`], or
    /// [`TwoCenterError::AtomData`].
    pub fn build(species: &[SpeciesData], global: &GlobalTables) -> Result<Self, TwoCenterError> {
        let vna_params = VnaParams {
            buffer_l: global
                .neutral_atom_l_max()
                .saturating_sub(global.l_max_basis()),
            ..VnaParams::default()
        };
        Self::build_with_params(species, *global.bessel_params(), vna_params)
    }

    /// Builds all replicated two-center species tables with explicit [`BesselParams`] and
    /// [`VnaParams`].
    ///
    /// # Errors
    ///
    /// [`TwoCenterError::Quadrature`], [`TwoCenterError::InvalidParameter`], or
    /// [`TwoCenterError::AtomData`].
    pub fn build_with_params(
        species: &[SpeciesData],
        bessel_params: BesselParams,
        vna_params: VnaParams,
    ) -> Result<Self, TwoCenterError> {
        let k_max = bessel_params.k_max();
        let k_grid_uniform =
            QuadratureGrid::uniform_trapezoid(K_MIN_DEFAULT, k_max, bessel_params.num_grid_r)?;
        let k_grid_gl = QuadratureGrid::gauss_legendre(K_MIN_DEFAULT, k_max, vna_params.n_gl_k)?;

        let species_basis: Vec<SpeciesBasisWaveTables> = species
            .iter()
            .map(|s| SpeciesBasisWaveTables::build(s, &bessel_params, &k_grid_uniform))
            .collect();
        let species_nl: Vec<NonlocalSpeciesTable> = species
            .iter()
            .map(|s| NonlocalSpeciesTable::build(s, &bessel_params, &k_grid_uniform))
            .collect();
        let electrostatics: Vec<AtomicElectrostatics> = species
            .iter()
            .map(AtomicElectrostatics::build)
            .collect::<Result<Vec<_>, _>>()?;

        let l_max_basis = species_basis.iter().map(|s| s.l_max).max().unwrap_or(0);
        let l_max_nl = species_nl.iter().map(|s| s.l_max).max().unwrap_or(0);
        let vna_l_max = l_max_basis + vna_params.buffer_l;

        let species_vna: Vec<VnaSpeciesTable> = species
            .iter()
            .zip(electrostatics.iter())
            .zip(species_basis.iter())
            .map(|((s, e), b)| {
                VnaSpeciesTable::build(s, e, b, &bessel_params, vna_l_max, &vna_params, &k_grid_gl)
            })
            .collect::<Result<Vec<_>, _>>()?;

        let l2_max = l_max_basis.max(l_max_nl).max(vna_l_max);
        let gaunt = RealGauntTable::new(l_max_basis, l2_max);

        Ok(Self {
            bessel_params,
            vna_params,
            vna_l_max,
            k_grid_uniform,
            k_grid_gl,
            gaunt,
            species_basis,
            species_nl,
            electrostatics,
            species_vna,
        })
    }
}

/// Structure-only matrices built once per geometry (`data-structures.md` §8):
/// `S`, `T`, `V_NL`, `V_NA`, and `H0 = T + V_NL + V_NA`.
#[derive(Clone, Debug)]
pub struct H0Matrices {
    /// Overlap matrix `S` (`n_spin = 1`).
    pub overlap: BlockMatrix<f64>,
    /// Kinetic energy matrix `T`.
    pub kinetic: BlockMatrix<f64>,
    /// Scalar nonlocal pseudopotential matrix `V_NL`.
    pub v_nl: BlockMatrix<f64>,
    /// Neutral-atom potential matrix `V_NA` (same-atom direct + off-site projector expansion).
    pub v_na: BlockMatrix<f64>,
    /// Structure-only Hamiltonian `H0 = T + V_NL + V_NA`.
    pub h0: BlockMatrix<f64>,
}

/// Computes `S`, `T`, `V_NL`, `V_NA`, and `H0 = T + V_NL + V_NA` for the rows owned by `rank`
/// without any communication (`data-structures.md` §8).
///
/// # Examples
///
/// ```
/// use std::path::Path;
/// use std::sync::Arc;
/// use sphaira_atomdata::{GlobalTables, SpeciesData};
/// use sphaira_comm::{SelfComm, SpeciesId};
/// use sphaira_structure::{AtomPartition, OrbitalLayout, PairGraph, Structure};
/// use sphaira_twocenter::{TwoCenterTables, compute_h0};
///
/// let data = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/DFT_DATA19");
/// let h = SpeciesData::from_files(
///     "H5.0-s1",
///     false,
///     &data.join("PAO"),
///     &data.join("VPS/H_PBE19.vps"),
/// )
/// .unwrap();
/// let species = [h];
/// let global = GlobalTables::new(&species);
/// let tables = TwoCenterTables::build(&species, &global).unwrap();
///
/// let lattice = [[20.0, 0.0, 0.0], [0.0, 20.0, 0.0], [0.0, 0.0, 20.0]];
/// let s = Structure::new(
///     lattice,
///     vec![[0.0, 0.0, 0.0], [1.4, 0.0, 0.0]],
///     vec![SpeciesId::new(0), SpeciesId::new(0)],
///     vec![[0.5, 0.5], [0.5, 0.5]],
/// )
/// .unwrap();
/// let layout = Arc::new(OrbitalLayout::new(&s, &species).unwrap());
/// let graph = Arc::new(PairGraph::from_species(&s, &species).unwrap());
/// let part = Arc::new(AtomPartition::new(&s, &layout, &graph, 1).unwrap());
///
/// let res = compute_h0(&s, graph, layout, part, 0, 1, &tables).unwrap();
/// res.overlap.check_hermitian(&SelfComm, 1e-12).unwrap();
/// res.h0.check_hermitian(&SelfComm, 1e-12).unwrap();
/// ```
///
/// # Errors
///
/// [`TwoCenterError::SpeciesOutOfRange`], [`TwoCenterError::Mismatch`],
/// [`TwoCenterError::Contraction`], or [`TwoCenterError::Blocks`].
pub fn compute_h0(
    structure: &Structure,
    graph: Arc<PairGraph>,
    layout: Arc<OrbitalLayout>,
    partition: Arc<AtomPartition>,
    rank: usize,
    n_spin: usize,
    tables: &TwoCenterTables,
) -> Result<H0Matrices, TwoCenterError> {
    let (overlap, kinetic) = compute_overlap_and_kinetic(
        structure,
        Arc::clone(&graph),
        Arc::clone(&layout),
        Arc::clone(&partition),
        rank,
        n_spin,
        &tables.species_basis,
        &tables.k_grid_uniform,
        &tables.gaunt,
    )?;

    let v_nl = compute_vnl(
        structure,
        Arc::clone(&graph),
        Arc::clone(&layout),
        Arc::clone(&partition),
        rank,
        n_spin,
        &tables.species_basis,
        &tables.species_nl,
        &tables.k_grid_uniform,
        &tables.gaunt,
    )?;

    let v_na = compute_vna(
        structure,
        graph,
        layout,
        partition,
        rank,
        n_spin,
        &tables.species_basis,
        &tables.species_vna,
        &tables.k_grid_gl,
        &tables.gaunt,
    )?;

    let mut h0 = kinetic.zeros_like();
    kinetic.add_into(&v_nl, &mut h0)?;
    h0.axpy_mut(1.0, &v_na)?;

    Ok(H0Matrices {
        overlap,
        kinetic,
        v_nl,
        v_na,
        h0,
    })
}
