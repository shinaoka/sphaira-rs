//! Distributed real-space block matrices and sparse block format import/export.
//!
//! Implements `BlockMatrix<T>` of `data-structures.md` (§4.1, §6.1, §7.3), the sparse block
//! format of `sparse-block-format.md`, the Bloch sum of `kpoints-bloch.md` and the plans
//! `BlockAllgather` and `BlockReduceScatter` of `data-structures.md` §7.2.

pub mod bloch;
pub mod dense;
pub mod density;
pub mod error;
pub mod matrix;
pub mod scalar;
pub mod sparse_format;

pub use bloch::GatheredBlocks;
pub use dense::{DenseMatrix, KScalar};
pub use density::{accumulate_pair_blocks_add_into, reduce_scatter, weighted_projector};
pub use error::BlocksError;
pub use matrix::{BlockMatrix, HermiticityReport, HermiticityViolation, col_major_index};
pub use scalar::BlockScalar;
pub use sparse_format::{SparseBlockData, SparseBlockStructure};
/// The tenferro-rs CPU engine the dense operations run on.
pub use tenferro_cpu::CpuEngine;
