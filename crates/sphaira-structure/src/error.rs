//! Typed errors of `sphaira-structure`.

use sphaira_comm::{AtomId, SpeciesId};
use thiserror::Error;

/// Errors returned when constructing replicated structure objects, pair graphs, k meshes, or
/// partitions.
#[derive(Debug, Clone, PartialEq, Error)]
pub enum StructureError {
    /// A lattice vector contains a non-finite entry.
    #[error(
        "lattice vector {axis} contains a non-finite value ({vector:?}); provide finite coordinates in bohr"
    )]
    NonFiniteLattice {
        /// Lattice axis index (`0..3`).
        axis: usize,
        /// The offending vector.
        vector: [f64; 3],
    },
    /// The three lattice vectors are linearly dependent (zero or near-zero cell volume).
    #[error(
        "lattice vectors are singular (volume = {volume:.3e} bohr^3); provide three linearly independent lattice vectors"
    )]
    SingularLattice {
        /// Absolute cell volume `|a1 · (a2 × a3)|`.
        volume: f64,
    },
    /// Atomic arrays passed to [`crate::Structure::new`] have mismatched lengths.
    #[error(
        "atom array length mismatch: {positions} positions, {species} species IDs, {init_electrons} initial electron pairs; pass one entry per atom for all three"
    )]
    AtomCountMismatch {
        /// Number of atomic positions.
        positions: usize,
        /// Number of species assignments.
        species: usize,
        /// Number of initial `(up, down)` electron entries.
        init_electrons: usize,
    },
    /// An atomic position contains a non-finite coordinate.
    #[error(
        "atom {atom:?} has a non-finite position ({position:?}); provide finite Cartesian coordinates in bohr"
    )]
    NonFinitePosition {
        /// The offending atom.
        atom: AtomId,
        /// The offending position.
        position: [f64; 3],
    },
    /// Initial up/down electron count is negative or non-finite.
    #[error(
        "atom {atom:?} has invalid initial electron counts (up = {up}, down = {down}); both must be finite and non-negative"
    )]
    InvalidInitialElectrons {
        /// The offending atom.
        atom: AtomId,
        /// Initial spin-up electrons.
        up: f64,
        /// Initial spin-down electrons.
        down: f64,
    },
    /// A species ID referenced by an atom is out of range for the provided species slice.
    #[error(
        "atom {atom:?} references {species:?}, but only {n_species} species were provided; supply data for every referenced species"
    )]
    SpeciesOutOfRange {
        /// The atom with the out-of-range species ID.
        atom: AtomId,
        /// The referenced species ID.
        species: SpeciesId,
        /// Number of species available.
        n_species: usize,
    },
    /// A per-atom slice has the wrong length.
    #[error(
        "expected {expected} per-atom values, found {found}; pass one entry per atom in the structure"
    )]
    PerAtomLengthMismatch {
        /// Expected number of atoms.
        expected: usize,
        /// Provided length.
        found: usize,
    },
    /// A cutoff radius is negative or non-finite.
    #[error(
        "atom {atom:?} has invalid cutoff radius {radius}; cutoff radii must be finite and non-negative"
    )]
    InvalidCutoffRadius {
        /// The offending atom.
        atom: AtomId,
        /// The offending cutoff radius.
        radius: f64,
    },
    /// Integer lattice translation indices overflow `i32`.
    #[error(
        "lattice translation index overflowed 32-bit range ({detail}); check lattice size, positions and cutoff radii"
    )]
    CellOverflow {
        /// Detail of the overflow site.
        detail: String,
    },
    /// Invalid grid divisions in [`crate::FrozenSettings`].
    #[error(
        "grid divisions {divisions:?} must all be positive; provide non-zero division counts along all three axes"
    )]
    InvalidGridDivisions {
        /// The offending division counts.
        divisions: [usize; 3],
    },
    /// Non-finite grid origin in [`crate::FrozenSettings`].
    #[error(
        "grid origin {origin:?} contains a non-finite value; provide finite coordinates in bohr"
    )]
    NonFiniteGridOrigin {
        /// The offending origin.
        origin: [f64; 3],
    },
    /// Cannot compute a default grid origin for a structure with zero atoms.
    #[error(
        "cannot compute default grid origin for an empty structure; provide at least one atom or an explicit origin"
    )]
    EmptyStructure,
    /// Screening factor table `s_IJ` has the wrong length or non-finite entries.
    #[error("invalid screening factor table: {detail}")]
    InvalidScreeningTable {
        /// Description of the violation.
        detail: String,
    },
    /// Invalid k-point grid division counts.
    #[error(
        "k-point grid divisions {divisions:?} must all be positive; provide at least 1 division per axis"
    )]
    InvalidKGrid {
        /// The offending k-grid divisions.
        divisions: [usize; 3],
    },
    /// Invalid number of ranks (must be at least 1).
    #[error("partition requires at least 1 rank, got 0; pass communicator size >= 1")]
    ZeroRanks,
    /// A rank index in a partition assignment is out of range.
    #[error("rank {rank} is out of range for {n_ranks} ranks; assign owners in 0..{n_ranks}")]
    RankOutOfRange {
        /// The offending rank.
        rank: usize,
        /// Total number of ranks.
        n_ranks: usize,
    },
    /// Invalid number of spin channels for `KTaskPartition` (must be 1 or 2).
    #[error("invalid spin count {n_spin}; collinear scope supports n_spin = 1 or 2")]
    InvalidSpinCount {
        /// The offending spin count.
        n_spin: usize,
    },
    /// Mismatch in atom count between objects passed to a partition builder.
    #[error(
        "atom count mismatch between {lhs} ({lhs_count}) and {rhs} ({rhs_count}); build all objects from the same Structure"
    )]
    ObjectAtomCountMismatch {
        /// First object name.
        lhs: &'static str,
        /// Atom count of the first object.
        lhs_count: usize,
        /// Second object name.
        rhs: &'static str,
        /// Atom count of the second object.
        rhs_count: usize,
    },
}
