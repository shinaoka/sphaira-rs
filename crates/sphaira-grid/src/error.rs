//! Typed errors of `sphaira-grid`.

use sphaira_atomdata::AtomDataError;
use sphaira_blocks::BlocksError;
use sphaira_comm::{AtomId, Comm, Spin};
use sphaira_structure::StructureError;
use thiserror::Error;

/// Errors returned by `sphaira-grid` constructors, plans and constant-field builders.
#[derive(Debug, Error)]
pub enum GridError {
    /// Energy cutoff is not positive and finite.
    #[error(
        "invalid energy cutoff {cutoff_ry} Ry; pass a finite positive cutoff (`scf.energycutoff` > 0)"
    )]
    InvalidEnergyCutoff {
        /// The offending cutoff in Rydberg.
        cutoff_ry: f64,
    },
    /// Smooth-number target is not positive and finite, or result overflows `usize`.
    #[error("invalid smooth-number target: {detail}")]
    InvalidSmoothTarget {
        /// Description of the invalid target.
        detail: String,
    },
    /// Grid division numbers contain zero, overflow `usize`, or are not of the form `2^p 3^q 5^r 7^s`.
    #[error(
        "invalid grid divisions {divisions:?}: {detail}; each division must be a positive integer of the form 2^p 3^q 5^r 7^s"
    )]
    InvalidDivisions {
        /// The offending division triple.
        divisions: [usize; 3],
        /// Reason the triple was rejected.
        detail: String,
    },
    /// Grid origin contains a NaN or infinite coordinate.
    #[error("non-finite grid origin {origin:?}; all three coordinates (bohr) must be finite")]
    NonFiniteOrigin {
        /// The offending origin vector.
        origin: [f64; 3],
    },
    /// Cluster box or default origin requires at least one atom.
    #[error(
        "structure has no atoms; at least one atom is required to determine the default grid origin or cluster box"
    )]
    EmptyStructure,
    /// Atom cutoff radius is negative, zero (when positive is required), or non-finite.
    #[error(
        "invalid cutoff radius {radius} bohr for atom {}; pass a finite non-negative cutoff radius",
        atom.index()
    )]
    InvalidCutoffRadius {
        /// The offending atom.
        atom: AtomId,
        /// The offending radius in bohr.
        radius: f64,
    },
    /// Partition requested with zero ranks.
    #[error("partition requires at least 1 rank, got 0; pass comm.size() >= 1")]
    ZeroRanks,
    /// Process grid has a zero dimension or disagrees with the rank count.
    #[error(
        "invalid pencil process grid {process_grid:?} for {n_ranks} ranks; both dimensions must be >= 1 with p0 * p1 == n_ranks"
    )]
    InvalidProcessGrid {
        /// The offending 2D process grid `[p0, p1]`.
        process_grid: [usize; 2],
        /// Expected total rank count.
        n_ranks: usize,
    },
    /// Rank index out of range for a partition.
    #[error(
        "rank {rank} out of range for partition with {n_ranks} ranks; pass comm.rank() in 0..{n_ranks}"
    )]
    RankOutOfRange {
        /// The offending rank.
        rank: usize,
        /// Number of ranks in the partition.
        n_ranks: usize,
    },
    /// Invalid spin count (collinear scope supports 1 or 2).
    #[error("invalid spin count {n_spin}; collinear scope supports n_spin = 1 or 2")]
    InvalidSpinCount {
        /// The offending spin count.
        n_spin: usize,
    },
    /// Spin channel index out of range for a field.
    #[error(
        "spin index {} out of range for n_spin = {n_spin}; pass a Spin in 0..{n_spin}",
        spin.index()
    )]
    SpinOutOfRange {
        /// The offending spin channel.
        spin: Spin,
        /// Number of spin channels on the field.
        n_spin: usize,
    },
    /// Grid specification, partition, or spectrum layout mismatch between operands or plans.
    #[error("grid/partition mismatch: {detail}")]
    GridMismatch {
        /// Description of the mismatch.
        detail: String,
    },
    /// Communicator rank or size does not match a field or plan.
    #[error(
        "communicator mismatch: {detail}; pass the communicator matching the partition and rank"
    )]
    CommMismatch {
        /// Description of the mismatch.
        detail: String,
    },
    /// Caller-supplied slice or buffer has the wrong length.
    #[error("buffer length mismatch in {context}: expected {expected} elements, got {actual}")]
    BufferLengthMismatch {
        /// Operation or container name.
        context: &'static str,
        /// Expected element count.
        expected: usize,
        /// Actual element count.
        actual: usize,
    },
    /// Invalid physical or configuration parameter.
    #[error("invalid grid parameter: {detail}")]
    InvalidParameter {
        /// Description of the invalid parameter.
        detail: String,
    },
    /// AtomSpheres was constructed geometry-only without cached row-atom orbital values.
    #[error(
        "AtomSpheres has no cached orbital values; construct it with AtomSpheres::new instead of AtomSpheres::from_cutoffs"
    )]
    MissingOrbitalCache,
    /// Dense tensor contraction failed in `tenferro-einsum`.
    #[error("tensor contraction failed in tenferro-einsum: {detail}")]
    Contraction {
        /// Underlying contraction error description.
        detail: String,
    },
    /// Underlying error from `sphaira-atomdata`.
    #[error("atomdata error: {0}")]
    AtomData(#[from] AtomDataError),
    /// Underlying error from `sphaira-structure`.
    #[error("structure error: {0}")]
    Structure(#[from] StructureError),
    /// Local 1D real-to-complex FFT error from `pencil-fft`.
    #[error("local R2C FFT error: {0}")]
    LocalR2cFft(#[from] pencil_fft::LocalR2cError),
    /// Local multidimensional complex-to-complex FFT error from `pencil-fft`.
    #[error("local C2C FFT error: {0}")]
    LocalC2cFft(#[from] pencil_fft::LocalC2cNdError),
    /// A collective operation was abandoned because it failed on another rank.
    #[error("the operation failed on another rank; see that rank's error")]
    PeerRankFailed,
    /// pencil-rs could not build the MPI process topology.
    #[cfg(feature = "mpi")]
    #[error("pencil topology error: {0}")]
    PencilTopology(#[from] pencil_array::TopologyError),
    /// pencil-rs rejected a pencil decomposition.
    #[cfg(feature = "mpi")]
    #[error("pencil error: {0}")]
    Pencil(#[from] pencil_array::PencilError),
    /// pencil-rs rejected the batch (spin) shape of a pencil array (size overflow).
    #[cfg(feature = "mpi")]
    #[error("pencil shape error: {0}")]
    PencilShape(#[from] pencil_array::ShapeError),
    /// Redistribution between two pencils failed in pencil-rs.
    #[cfg(feature = "mpi")]
    #[error("pencil redistribution error: {0}")]
    PencilRemap(#[from] pencil_array::SpatialRemapError),
    /// Distributed complex-to-complex FFT error from `pencil-fft`.
    #[cfg(feature = "mpi")]
    #[error("distributed FFT error: {0}")]
    DistributedFft(#[from] pencil_fft::FftError),
    /// Underlying error from `sphaira-blocks`.
    #[error("blocks error: {0}")]
    Blocks(#[from] BlocksError),
}

/// Fails on every rank if `local` failed on any rank, so that no rank enters a collective alone.
/// Collective.
pub(crate) fn agree<T, C: Comm>(comm: &C, local: Result<T, GridError>) -> Result<T, GridError> {
    let mut failed = [0u64];
    comm.allreduce_ordered(&[u64::from(local.is_err())], &mut failed);
    match local {
        Ok(_) if failed[0] != 0 => Err(GridError::PeerRankFailed),
        other => other,
    }
}
