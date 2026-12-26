//! Typed errors of `sphaira-twocenter`.

use sphaira_atomdata::AtomDataError;
use sphaira_blocks::BlocksError;
use sphaira_comm::{AtomId, Comm, SpeciesId};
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
    /// Another rank failed locally before a collective exchange of results.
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

/// Makes a rank-local failure visible on every rank before a collective exchange of
/// results, so that no rank waits in it for a rank that returned early. Collective.
pub(crate) fn agree_result<T, C: Comm>(
    comm: &C,
    local: Result<T, TwoCenterError>,
) -> Result<T, TwoCenterError> {
    let failed = [u64::from(local.is_err())];
    let mut total = [0u64];
    comm.allreduce_ordered(&failed, &mut total);
    match local {
        Ok(_) if total[0] != 0 => Err(TwoCenterError::PeerRankFailed),
        other => other,
    }
}
