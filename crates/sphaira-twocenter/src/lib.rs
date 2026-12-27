//! Two-center integrals (`S`, `T`), nonlocal pseudopotential (`V_NL`), neutral-atom potential
//! (`V_NA`), screened pair energies (`Ucore + UH0`), and structure-only Hamiltonian
//! `H0 = T + V_NL + V_NA`, with the forces and the stress of these terms.
//!
//! Built against the specification book commit recorded in `SPEC_VERSION`:
//! * `two-center-overlap-kinetic.md`
//! * `nonlocal-pseudopotential.md` (§1.3, §3, §4, §7)
//! * `neutral-atom.md` (§1–§4, §8, with the quadrature and interpolation of §1.5)
//! * `energy-force.md` ("Screened interatomic terms: Ucore and UH0", "Forces", "Stress")
//! * `data-structures.md` (§4, §8, §8.1)

pub(crate) mod contract;
mod derivative;
pub mod error;
pub mod forces;
pub mod gaunt;
pub mod h0;
pub mod neutral_atom;
pub mod nonlocal;
pub mod overlap_kinetic;
pub mod pair_energy;

pub use error::TwoCenterError;
pub use forces::{
    ForcesAndStress, compute_kinetic_forces, compute_kinetic_forces_and_stress,
    compute_pulay_forces, compute_pulay_forces_and_stress, compute_vna_forces,
    compute_vna_forces_and_stress, compute_vnl_forces, compute_vnl_forces_and_stress,
};
pub use gaunt::{RealGauntEntry, RealGauntTable, damping_factor, damping_factor_derivative};
pub use h0::{H0Matrices, TwoCenterTables, compute_h0};
pub use neutral_atom::{
    AtomicElectrostatics, DEFAULT_VNA_C_THRESHOLD, DEFAULT_VNA_GL_POINTS, DEFAULT_VNA_N_RAD,
    HARTREE_GL_POINTS, VnaOverlapPrecision, VnaParams, VnaSpeciesTable, atomic_hartree_at,
    compute_vna, vna_projector_overlap_block, vna_projector_overlap_block_with_gradient,
    vna_same_atom_neighbor_add_into, vna_same_atom_neighbor_with_gradient_add_into,
};
pub use nonlocal::{
    NonlocalSpeciesTable, compute_vnl, projector_overlap_block,
    projector_overlap_block_with_gradient,
};
pub use overlap_kinetic::{
    K_MIN_DEFAULT, QuadratureGrid, ShellWaveTable, SpeciesBasisWaveTables, TAU_ZERO_THRESHOLD,
    compute_overlap_and_kinetic, overlap_and_kinetic_block_on_kgrid,
    overlap_and_kinetic_block_with_gradient_on_kgrid, overlap_block_with_gradient_on_kgrid,
};
pub use pair_energy::{
    PAIR_ENERGY_GL_RHO_POINTS, PairEnergy, compute_pair_energy, compute_pair_energy_forces,
    compute_pair_energy_forces_and_stress, compute_screening_factors, coulomb_pair_integral_j,
    coulomb_pair_integral_j_derivative,
};
