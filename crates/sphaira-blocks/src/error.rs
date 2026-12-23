//! Typed errors of `sphaira-blocks`.

use sphaira_comm::{PairId, Spin};
use thiserror::Error;

/// Errors returned by [`crate::BlockMatrix`] and sparse block format operations.
#[derive(Debug, Error)]
pub enum BlocksError {
    /// Invalid number of spin channels (collinear scope supports 1 or 2).
    #[error("invalid spin count {n_spin}; collinear scope supports n_spin = 1 or 2")]
    InvalidSpinCount {
        /// The offending spin count.
        n_spin: usize,
    },
    /// Spin index out of range for the matrix.
    #[error("spin index {} out of range for n_spin = {n_spin}; use a spin in 0..{n_spin}", spin.index())]
    SpinOutOfRange {
        /// The offending spin channel.
        spin: Spin,
        /// Number of spin channels on the matrix.
        n_spin: usize,
    },
    /// Rank index out of range for the partition.
    #[error(
        "rank {rank} out of range for partition with {n_ranks} ranks; pass comm.rank() in 0..{n_ranks}"
    )]
    RankOutOfRange {
        /// The offending rank.
        rank: usize,
        /// Number of ranks in the partition.
        n_ranks: usize,
    },
    /// Graph, layout and partition passed to a constructor disagree on atom counts.
    #[error(
        "structure object mismatch: {detail}; construct graph, layout and partition from the same Structure"
    )]
    ObjectMismatch {
        /// Description of the mismatch.
        detail: String,
    },
    /// Two [`crate::BlockMatrix`] operands do not share a compatible layout/partition/rank/spin.
    #[error(
        "incompatible BlockMatrix operands: {detail}; operands must share graph, layout, partition, rank and n_spin"
    )]
    IncompatibleMatrix {
        /// Description of the incompatibility.
        detail: String,
    },
    /// Communicator rank or size does not match the matrix partition.
    #[error(
        "communicator mismatch: {detail}; pass the communicator matching this BlockMatrix's partition and rank"
    )]
    CommMismatch {
        /// Description of the mismatch.
        detail: String,
    },
    /// Tolerance passed to a Hermiticity check is negative or non-finite.
    #[error("invalid Hermiticity tolerance {tol}; pass a finite non-negative tolerance")]
    InvalidTolerance {
        /// The offending tolerance.
        tol: f64,
    },
    /// Matrix failed a Hermiticity check (`max |O(p) - O(p^T)†| > tol`).
    #[error(
        "BlockMatrix is not Hermitian: max |O(p) - O(p^T)†| = {max_abs_error:.3e} > tol {tol:.3e} (worst at spin {}, pair {}, orb ({row_orb}, {col_orb}))",
        spin.index(),
        pair.index()
    )]
    NonHermitian {
        /// Maximum absolute Hermiticity residual across all ranks and spins.
        max_abs_error: f64,
        /// Tolerance that was exceeded.
        tol: f64,
        /// Spin channel of the worst violation.
        spin: Spin,
        /// Pair of the worst violation.
        pair: PairId,
        /// Row orbital index inside the block.
        row_orb: usize,
        /// Column orbital index inside the block.
        col_orb: usize,
    },
    /// Matrix failed a Hermiticity check because its maximum residual is `NaN` (a `NaN` entry is
    /// never within any tolerance, not even an infinite one).
    #[error(
        "BlockMatrix is not Hermitian: max |O(p) - O(p^T)†| is NaN, so it cannot be compared with tol {tol:.3e} (worst at spin {}, pair {}, orb ({row_orb}, {col_orb}))",
        spin.index(),
        pair.index()
    )]
    NonHermitianNaN {
        /// Tolerance that was supplied.
        tol: f64,
        /// Spin channel of the `NaN` residual.
        spin: Spin,
        /// Pair of the `NaN` residual.
        pair: PairId,
        /// Row orbital index inside the block.
        row_orb: usize,
        /// Column orbital index inside the block.
        col_orb: usize,
    },
    /// Malformed or incompatible sparse block format payload.
    #[error("invalid sparse block format: {detail}")]
    Format {
        /// Description of the format or validation error.
        detail: String,
    },
    /// The dense linear algebra backend (tenferro-rs) failed.
    #[error("dense linear algebra failed: {source}")]
    Backend {
        /// Underlying backend error.
        #[source]
        source: Box<dyn std::error::Error + Send + Sync>,
    },
    /// Underlying I/O error while reading or writing sparse block data.
    #[error("I/O error while reading/writing sparse block format: {source}")]
    Io {
        /// Underlying I/O error.
        #[source]
        source: std::io::Error,
    },
}
