//! Two-center integrals (`S`, `T`), nonlocal pseudopotential (`V_NL`), neutral-atom potential
//! (`V_NA`), screened pair energies (`Ucore + UH0`), and structure-only Hamiltonian
//! `H0 = T + V_NL + V_NA`.
//!
//! Built against the specification book commit recorded in `SPEC_VERSION` (`34c1c3c`):
//! * `two-center-overlap-kinetic.md`
//! * `nonlocal-pseudopotential.md` (§1.3, §3, §4, §7)
//! * `neutral-atom.md` (§1–§4, §8, with the quadrature and interpolation of §1.5)
//! * `energy-force.md` ("Screened interatomic terms: Ucore and UH0")
//! * `data-structures.md` (§4, §8, §8.1)

pub(crate) mod contract;
pub mod error;
pub mod gaunt;
pub mod h0;
pub mod neutral_atom;
pub mod nonlocal;
pub mod overlap_kinetic;
pub mod pair_energy;

pub use error::TwoCenterError;
pub use gaunt::{RealGauntEntry, RealGauntTable, damping_factor};
pub use h0::{H0Matrices, TwoCenterTables, compute_h0};
pub use neutral_atom::{
    AtomicElectrostatics, DEFAULT_VNA_C_THRESHOLD, DEFAULT_VNA_GL_POINTS, DEFAULT_VNA_N_RAD,
    HARTREE_GL_POINTS, VnaOverlapPrecision, VnaParams, VnaSpeciesTable, atomic_hartree_at,
    compute_vna, vna_projector_overlap_block, vna_same_atom_neighbor_add_into,
};
pub use nonlocal::{NonlocalSpeciesTable, compute_vnl, projector_overlap_block};
pub use overlap_kinetic::{
    K_MIN_DEFAULT, QuadratureGrid, ShellWaveTable, SpeciesBasisWaveTables, TAU_ZERO_THRESHOLD,
    compute_overlap_and_kinetic, overlap_and_kinetic_block_on_kgrid,
};
pub use pair_energy::{
    PAIR_ENERGY_GL_RHO_POINTS, PairEnergy, compute_pair_energy, compute_pair_energy_forces,
    compute_screening_factors, coulomb_pair_integral_j, coulomb_pair_integral_j_derivative,
};
