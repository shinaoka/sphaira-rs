//! Distributed real-space block matrices and sparse block format import/export.
//!
//! Implements `BlockMatrix<T>` of `data-structures.md` (§4.1, §6.1, §7.3) and the sparse block
//! format of `sparse-block-format.md`.

pub mod error;
pub mod matrix;
pub mod scalar;
pub mod sparse_format;

pub use error::BlocksError;
pub use matrix::{BlockMatrix, HermiticityReport, HermiticityViolation, col_major_index};
pub use scalar::BlockScalar;
pub use sparse_format::{SparseBlockData, SparseBlockStructure};
