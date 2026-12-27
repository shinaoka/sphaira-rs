//! Pure-function geometry optimizers for atomic coordinates (`geometry-md.md` §4).
//!
//! The crate provides the methods `Opt` (steepest descent), `DIIS`, `BFGS`, `RF` and `EF` on
//! top of one GDIIS routine, with the maximum displacement of `0.5` bohr, the per-method
//! convergence rules of §4.1, the Schlegel and identity initial Hessians of §4.9, fixed
//! Cartesian components (§4.10), the `Recommended` / `Compatible` switches of §11, and a
//! serializable state for restarts (§4.11).
//!
//! The optimizer is a pure function of `(x, gradient, energy)` and its own state: it has no
//! knowledge of the SCF, the grid, files or `Comm`. Dense symmetric eigenproblems and linear
//! solves go through tenferro-rs.
//!
//! The variable vector is general: [`ConvergenceRule`], [`DisplacementRule`] and
//! [`InitialHessian`] are separate traits, so the same GDIIS, BFGS and RF code can be used for
//! lattice vectors plus fractional coordinates.

pub mod bfgs;
pub mod error;
pub mod gdiis;
pub mod hessian;
mod linalg;
pub mod optimizer;
pub mod rf;
pub mod rule;

pub use bfgs::{bfgs_update_hessian, bfgs_update_inverse_hessian};
pub use error::OptError;
pub use gdiis::{GdiisResult, HistoryPoint, gdiis, gdiis_coefficients};
pub use hessian::{IdentityHessian, InitialHessian, SchlegelHessian, SchlegelPair};
pub use optimizer::{
    CartesianOptimizer, CompatibilityMode, OptimizationMethod, Optimizer, OptimizerConfig,
    OptimizerState, StepOutcome,
};
pub use rf::{RfStep, rf_step};
pub use rule::{
    CartesianConvergence, CartesianConvergenceKind, ConvergenceRule, DisplacementRule,
    MaxComponentDisplacement,
};
