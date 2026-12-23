//! Eigenproblem, occupations, mixing, total energy and the SCF loop.
//!
//! Implemented so far: the eigenvalue stage of one iteration ([`EigenStage`]) — the generalized
//! eigenproblem with regularization of `S` (`generalized-eigen.md`), the chemical potential and
//! occupations and the real-space density matrix (`density-mixing.md` §1, §2).

pub mod eigen;
pub mod error;
pub mod occupation;
pub mod stage;

pub use eigen::{OverlapReport, OverlapTransform, Regularization};
pub use error::ScfError;
pub use occupation::{OccupationParams, Occupations, chemical_potential, fermi, thermal_energy};
pub use stage::{
    EigenSet, EigenStage, LocalEigen, SolverPath, StageScalar, StepOutput, StepParams,
};
