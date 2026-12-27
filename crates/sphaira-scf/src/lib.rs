//! Eigenproblem, occupations, mixing, total energy and the SCF loop.
//!
//! The eigenvalue stage of one iteration ([`EigenStage`]: the generalized eigenproblem with
//! regularization of `S`, chemical potential, occupations, density matrix), the mixing methods
//! `Simple`, `RMM-DIIS`, `Kerker` and `RMM-DIISK` ([`Mixer`]), the total-energy terms
//! ([`EnergyTerms`]), the collinear `Cluster` and `Band` SCF ([`Scf`]), its forces ([`Forces`])
//! and its stress ([`Stress`]).

pub mod driver;
pub mod eigen;
pub mod energy;
pub mod error;
pub mod forces;
pub mod mixing;
pub mod occupation;
pub mod stage;
pub mod stress;

pub use driver::{ClusterScf, IterationRecord, Scf, ScfParams, ScfResult};
pub use eigen::{OverlapReport, OverlapTransform, Regularization};
pub use energy::EnergyTerms;
pub use error::ScfError;
pub use forces::{FinalState, Forces};
pub use mixing::{
    DensityVector, HamiltonianVector, MixVector, Mixer, MixingMethod, MixingParams,
    RecipDensityVector, RecipMetric, adjust_weight, auto_kerker_factor, kerker_metric, kerker_q0,
    pulay_beta, pulay_beta_recip, pulay_coefficients,
};
pub use occupation::{OccupationParams, Occupations, chemical_potential, fermi, thermal_energy};
pub use stage::{
    EigenSet, EigenStage, LocalEigen, SolverPath, StageScalar, StepOutput, StepParams,
};
pub use stress::Stress;
