//! Eigenproblem, occupations, mixing, total energy and the SCF loop.
//!
//! The eigenvalue stage of one iteration ([`EigenStage`]: the generalized eigenproblem with
//! regularization of `S`, chemical potential, occupations, density matrix), the mixing methods
//! `Simple`, `RMM-DIIS`, `Kerker` and `RMM-DIISK` ([`Mixer`]), the total-energy terms
//! ([`EnergyTerms`]) and the collinear `Cluster` and non-spin-polarized `Band` SCF ([`Scf`]).

pub mod driver;
pub mod eigen;
pub mod energy;
pub mod error;
pub mod mixing;
pub mod occupation;
pub mod stage;

pub use driver::{ClusterScf, IterationRecord, Scf, ScfParams, ScfResult};
pub use eigen::{OverlapReport, OverlapTransform, Regularization};
pub use energy::EnergyTerms;
pub use error::ScfError;
pub use mixing::{
    DensityVector, HamiltonianVector, MixVector, Mixer, MixingMethod, MixingParams,
    RecipDensityVector, RecipMetric, adjust_weight, auto_kerker_factor, kerker_metric, kerker_q0,
    pulay_beta, pulay_beta_recip, pulay_coefficients,
};
pub use occupation::{OccupationParams, Occupations, chemical_potential, fermi, thermal_energy};
pub use stage::{
    EigenSet, EigenStage, LocalEigen, SolverPath, StageScalar, StepOutput, StepParams,
};
