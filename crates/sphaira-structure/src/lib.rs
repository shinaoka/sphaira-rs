//! Replicated structure objects, pair graph, k mesh and partitions.
//!
//! Implements the replicated objects and partitions of `data-structures.md` (§4, §4.1, §5),
//! pair-inclusion rules of `two-center-overlap-kinetic.md` ("Range of atom pairs") and
//! `sparse-block-format.md`, grid-origin freezing of `grid-poisson-xc.md` (§1.4), screening-table
//! freezing of `energy-force.md` ("Screened interatomic terms: Ucore and UH0"), and k-point mesh
//! generation of `kpoints-bloch.md`. [`units`] holds the unit factors of `geometry-md.md` §2.
//!
//! Units are Hartree atomic units (bohr for lengths).

pub mod error;
pub mod kmesh;
pub mod pair_graph;
pub mod partition;
pub mod structure;
pub mod units;

pub use error::StructureError;
pub use kmesh::{KGridMethod, KMesh, KPoint};
pub use pair_graph::PairGraph;
pub use partition::{AtomPartition, KTaskPartition};
pub use structure::{FrozenSettings, OrbitalLayout, Structure};
