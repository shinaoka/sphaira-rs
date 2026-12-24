//! Typed errors of `sphaira-scf`.

use sphaira_blocks::BlocksError;
use sphaira_grid::GridError;
use sphaira_structure::StructureError;
use sphaira_twocenter::TwoCenterError;
use thiserror::Error;

/// Errors of the eigenvalue stage.
#[derive(Debug, Error)]
pub enum ScfError {
    /// A block matrix or dense linear algebra operation failed.
    #[error("block or dense matrix operation failed: {0}")]
    Blocks(#[from] BlocksError),
    /// A replicated object could not be built.
    #[error("invalid structure object: {0}")]
    Structure(#[from] StructureError),
    /// The inputs of the eigenvalue stage do not fit together.
    #[error("inconsistent eigenvalue stage input: {detail}")]
    Input {
        /// What does not fit.
        detail: String,
    },
    /// The overlap matrix has an eigenvalue that the regularization rule cannot handle.
    #[error(
        "overlap matrix is singular or indefinite (eigenvalue {eigenvalue:e}); use Regularization::Floor or Drop"
    )]
    SingularOverlap {
        /// The offending eigenvalue of `S`.
        eigenvalue: f64,
    },
    /// The eigensolver returned non-finite or unordered results.
    #[error("eigensolver returned non-finite or unordered results; check H and S")]
    BadEigenpairs,
    /// The computed states cannot hold the requested number of electrons.
    #[error(
        "{n_electrons} electrons do not fit into the computed states (capacity {capacity}); compute more states"
    )]
    ElectronCount {
        /// Requested number of electrons.
        n_electrons: f64,
        /// Largest number of electrons the computed states hold.
        capacity: f64,
    },
    /// The bisection for the chemical potential did not reach its tolerance.
    #[error(
        "chemical potential bisection did not converge: |N(mu) - N_e| = {residual:e} after {iterations} iterations"
    )]
    ChemicalPotential {
        /// Last electron-number residual.
        residual: f64,
        /// Iterations performed.
        iterations: usize,
    },
    /// A grid stage failed.
    #[error("grid stage failed: {0}")]
    Grid(#[from] GridError),
    /// A two-center stage failed.
    #[error("two-center stage failed: {0}")]
    TwoCenter(#[from] TwoCenterError),
    /// Another rank of the communicator failed in the same collective stage.
    #[error("another rank failed in this stage; see its error")]
    RemoteFailure,
}
