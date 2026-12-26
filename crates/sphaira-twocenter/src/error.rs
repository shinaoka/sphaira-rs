//! Typed errors of `sphaira-twocenter`.

use sphaira_atomdata::AtomDataError;
use sphaira_blocks::BlocksError;
use sphaira_comm::{AtomId, SpeciesId};
use thiserror::Error;

/// Errors returned by two-center integral kernels, neutral-atom tables, pair energies and H0
/// drivers.
#[derive(Debug, Error)]
pub enum TwoCenterError {
    /// Species index on an atom exceeds the provided species table.
    #[error(
        "atom {atom:?} references {species:?}, but only {n_species} species tables were provided; build tables for all species in the structure"
    )]
    SpeciesOutOfRange {
        /// Atom with out-of-range species ID.
        atom: AtomId,
        /// Out-of-range species ID.
        species: SpeciesId,
        /// Number of available species tables.
        n_species: usize,
    },
    /// Structure, graph, layout, partition or output matrix disagree on dimensions or ownership.
    #[error(
        "structure/matrix mismatch: {detail}; construct all inputs from the same Structure and AtomPartition"
    )]
    Mismatch {
        /// Description of the mismatch.
        detail: String,
    },
    /// Invalid numerical parameter (e.g. non-positive quadrature order or cutoff).
    #[error("invalid parameter: {detail}")]
    InvalidParameter {
        /// Description of the invalid parameter.
        detail: String,
    },
    /// Quadrature node/weight generation failed in `tsci-specials`.
    #[error("Gauss–Legendre quadrature generation failed: {detail}")]
    Quadrature {
        /// Underlying failure message.
        detail: String,
    },
    /// Another rank failed locally before a collective reduction.
    #[error(
        "another rank failed while evaluating a two-center term; inspect the failing rank's error"
    )]
    PeerRankFailed,
    /// Batched contraction failed in `tenferro-einsum`.
    #[error("batched contraction failed: {detail}")]
    Contraction {
        /// Underlying failure message.
        detail: String,
    },
    /// Underlying `sphaira-blocks` error.
    #[error(transparent)]
    Blocks(#[from] BlocksError),
    /// Underlying `sphaira-atomdata` error.
    #[error(transparent)]
    AtomData(#[from] AtomDataError),
}
