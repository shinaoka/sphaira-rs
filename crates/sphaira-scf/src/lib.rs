//! Eigenproblem, occupations, mixing, total energy and the SCF loop.
//!
//! The eigenvalue stage of one iteration ([`EigenStage`]: the generalized eigenproblem with
//! regularization of `S`, chemical potential, occupations, density matrix), the mixing methods
//! `Simple`, `RMM-DIIS`, `Kerker` and `RMM-DIISK` ([`Mixer`]), the total-energy terms
//! ([`EnergyTerms`]) and the collinear Cluster SCF ([`ClusterScf`]).

pub mod driver;
pub mod eigen;
pub mod energy;
pub mod error;
pub mod mixing;
pub mod occupation;
pub mod stage;

pub use driver::{ClusterScf, IterationRecord, ScfParams, ScfResult};
pub use eigen::{OverlapReport, OverlapTransform, Regularization};
pub use energy::EnergyTerms;
pub use error::ScfError;
pub use mixing::{
    DensityVector, HamiltonianVector, KerkerMetric, MixVector, Mixer, MixingMethod, MixingParams,
    RecipDensityVector, adjust_weight, automatic_kerker_factor, kerker_q0, pulay_beta,
    pulay_beta_diisk, pulay_coefficients,
};
pub use occupation::{OccupationParams, Occupations, chemical_potential, fermi, thermal_energy};
pub use stage::{
    EigenSet, EigenStage, LocalEigen, SolverPath, StageScalar, StepOutput, StepParams,
};
