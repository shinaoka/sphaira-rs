//! Typed errors of `sphaira-opt`.

use thiserror::Error;

/// Errors returned by the optimizer and its dense linear algebra helpers.
#[derive(Debug, Error)]
pub enum OptError {
    /// A vector or matrix has the wrong length.
    #[error("{name} has length {found}; expected {expected} for the current problem")]
    DimensionMismatch {
        /// Name of the offending value.
        name: &'static str,
        /// Required length.
        expected: usize,
        /// Supplied length.
        found: usize,
    },
    /// The optimizer configuration is invalid.
    #[error(
        "invalid optimizer configuration: {detail}; fix the configuration before constructing the optimizer"
    )]
    InvalidConfig {
        /// Description of the invalid setting.
        detail: String,
    },
    /// An input vector contains a non-finite value.
    #[error("non-finite value in {name} at index {index}; pass finite inputs")]
    NonFiniteInput {
        /// Name of the offending input.
        name: &'static str,
        /// Index of the first non-finite entry.
        index: usize,
    },
    /// The GDIIS history was empty.
    #[error("GDIIS history is empty; pass at least one coordinate/gradient pair")]
    EmptyHistory,
    /// The Schlegel model was given an atomic number outside its period table.
    #[error(
        "atomic number {atomic_number} of atom {atom} is outside the Schlegel period table (1..=103); pass a supported element"
    )]
    InvalidAtomicNumber {
        /// Atom index.
        atom: usize,
        /// Atomic number `Z`.
        atomic_number: u8,
    },
    /// A Schlegel pair refers to an atom that does not exist.
    #[error("Schlegel pair refers to atom {atom}; the model has {n_atoms} atoms")]
    PairAtomOutOfRange {
        /// Offending atom index.
        atom: usize,
        /// Number of atoms in the model.
        n_atoms: usize,
    },
    /// A Schlegel pair has zero distance.
    #[error(
        "Schlegel pair ({atom_i}, {atom_j}) has zero distance; separate the atoms or remove the pair"
    )]
    ZeroPairDistance {
        /// First atom index.
        atom_i: usize,
        /// Second atom index.
        atom_j: usize,
    },
    /// The rational-function eigenproblem did not yield a usable step.
    #[error(
        "RF step failed: {detail}; check that the Hessian is finite and the gradient is nonzero"
    )]
    RfStepFailure {
        /// Description of the failure.
        detail: String,
    },
    /// A BFGS update denominator is zero.
    #[error("BFGS update denominator {name} is zero; supply a step with nonzero curvature")]
    ZeroUpdateDenominator {
        /// Name of the zero denominator.
        name: &'static str,
    },
    /// The optimizer state is missing a quantity required by its current stage.
    #[error(
        "invalid optimizer state: {detail}; restart from a serialized state or rebuild the optimizer"
    )]
    InternalState {
        /// Description of the missing or inconsistent state.
        detail: String,
    },
    /// The dense linear algebra backend (tenferro-rs) failed.
    #[error("dense linear algebra failed: {source}")]
    Backend {
        /// Underlying backend error.
        #[source]
        source: Box<dyn std::error::Error + Send + Sync>,
    },
}

pub(crate) fn backend<E: std::error::Error + Send + Sync + 'static>(source: E) -> OptError {
    OptError::Backend {
        source: Box::new(source),
    }
}
