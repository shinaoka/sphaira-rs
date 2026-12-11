//! Sparse block format import and export (`sparse-block-format.md`; `data-structures.md` §6.1).
//!
//! Separates the pair/orbital **structure** ([`SparseBlockStructure`]) from the **values**
//! ([`SparseBlockData`]), storing both `(I, J, n)` and `(J, I, -n)` with column-major `n_I × n_J`
//! blocks per spin channel.
//!
//! Includes a self-contained deterministic binary wire format (`write_binary` / `read_binary`)
//! for round-trip serialization while the M0 HDF5 fixture schema (`shinaoka/sphaira-rs#2`) is
//! pending.

use std::collections::BTreeSet;
use std::fmt;
use std::io::{Read, Write};
use std::sync::Arc;

use sphaira_comm::{AtomId, Cell, Comm, PairId, Spin};
use sphaira_structure::{AtomPartition, OrbitalLayout, PairGraph};

use crate::error::BlocksError;
use crate::matrix::{BlockMatrix, build_local_block_layout};
use crate::scalar::BlockScalar;

#[cfg(test)]
mod tests;

const MAGIC: [u8; 8] = *b"SPHBLK\0\0";
const FORMAT_VERSION: u32 = 1;

/// Replicated structure part of the sparse block format (`sparse-block-format.md`, "Separation of
/// structure and values").
///
/// Stores the per-atom orbital counts, the directed atom-pair list `(I, J, n)` with integer cell
/// translations `n = (n_1, n_2, n_3)`, and the column-major block offsets in the flat value array.
/// The pair list is closed under transpose — every `(I, J, n)` is accompanied by `(J, I, -n)` — as
/// [`Self::new`] enforces and the format requires.
#[derive(Clone, PartialEq, Eq)]
pub struct SparseBlockStructure {
    atom_n_orbitals: Vec<usize>,
    pair_row: Vec<AtomId>,
    pair_col: Vec<AtomId>,
    pair_cell: Vec<Cell>,
    block_offsets: Vec<usize>,
}

impl fmt::Debug for SparseBlockStructure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SparseBlockStructure")
            .field("n_atoms", &self.n_atoms())
            .field("n_pairs", &self.n_pairs())
            .field("total_len", &self.total_len())
            .finish()
    }
}

impl SparseBlockStructure {
    /// Builds a [`SparseBlockStructure`] from per-atom orbital counts and an explicit pair list.
    ///
    /// The pair list must be closed under transpose: every `(I, J, n)` needs its `(J, I, -n)`
    /// counterpart, because the format stores both orientations and a standalone structure (one not
    /// checked against a [`PairGraph`] by [`BlockMatrix::import_sparse`]) would otherwise describe a
    /// matrix that cannot be Hermitian.
    ///
    /// # Errors
    ///
    /// [`BlocksError::Format`] if any pair references an out-of-range atom, contains a duplicate
    /// `(I, J, n)` entry, is missing its `(J, I, -n)` transpose, has a cell translation whose
    /// negation overflows `i32`, or overflows buffer length calculations.
    pub fn new(
        atom_n_orbitals: Vec<usize>,
        pairs: Vec<(AtomId, AtomId, Cell)>,
    ) -> Result<Self, BlocksError> {
        let n_atoms = atom_n_orbitals.len();
        let mut seen = BTreeSet::new();
        let mut pair_row = Vec::with_capacity(pairs.len());
        let mut pair_col = Vec::with_capacity(pairs.len());
        let mut pair_cell = Vec::with_capacity(pairs.len());
        let mut block_offsets = Vec::with_capacity(pairs.len() + 1);
        block_offsets.push(0);
        let mut total = 0usize;

        for (idx, (row, col, cell)) in pairs.into_iter().enumerate() {
            if row.index() >= n_atoms || col.index() >= n_atoms {
                return Err(BlocksError::Format {
                    detail: format!(
                        "pair {idx} ({row:?}, {col:?}, {cell:?}) references atom out of range 0..{n_atoms}"
                    ),
                });
            }
            if !seen.insert((row, col, cell)) {
                return Err(BlocksError::Format {
                    detail: format!("duplicate pair ({row:?}, {col:?}, {cell:?}) at index {idx}"),
                });
            }
            if cell.get().iter().any(|&n| n.checked_neg().is_none()) {
                return Err(BlocksError::Format {
                    detail: format!(
                        "cell translation {cell:?} at pair {idx} cannot be negated, so the format's (J, I, -n) transpose is unrepresentable"
                    ),
                });
            }
            let ni = atom_n_orbitals[row.index()];
            let nj = atom_n_orbitals[col.index()];
            let blk_len = ni.checked_mul(nj).ok_or_else(|| BlocksError::Format {
                detail: format!("block size overflow ({ni} * {nj}) at pair {idx}"),
            })?;
            total = total
                .checked_add(blk_len)
                .ok_or_else(|| BlocksError::Format {
                    detail: "total sparse block value length overflowed usize".to_string(),
                })?;
            pair_row.push(row);
            pair_col.push(col);
            pair_cell.push(cell);
            block_offsets.push(total);
        }

        // The format stores both `(I, J, n)` and `(J, I, -n)`; require closure under transpose so a
        // standalone structure is self-consistent (negation cannot overflow: checked above).
        for (idx, ((&row, &col), &cell)) in
            pair_row.iter().zip(&pair_col).zip(&pair_cell).enumerate()
        {
            let [n0, n1, n2] = cell.get();
            let transpose = Cell::new([-n0, -n1, -n2]);
            if !seen.contains(&(col, row, transpose)) {
                return Err(BlocksError::Format {
                    detail: format!(
                        "pair {idx} ({row:?}, {col:?}, {cell:?}) has no transpose ({col:?}, {row:?}, {transpose:?}) in the pair list; the format stores both orientations"
                    ),
                });
            }
        }

        Ok(Self {
            atom_n_orbitals,
            pair_row,
            pair_col,
            pair_cell,
            block_offsets,
        })
    }

    /// Builds the canonical [`SparseBlockStructure`] in [`PairGraph`] order (`0..graph.n_pairs()`).
    ///
    /// # Errors
    ///
    /// [`BlocksError::ObjectMismatch`] if `graph.n_atoms() != layout.n_atoms()`.
    ///
    /// # Panics
    ///
    /// If a block element count or the total value length overflows `usize` (no `OrbitalLayout`
    /// that fits in memory can reach this).
    pub fn from_graph_and_layout(
        graph: &PairGraph,
        layout: &OrbitalLayout,
    ) -> Result<Self, BlocksError> {
        if graph.n_atoms() != layout.n_atoms() {
            return Err(BlocksError::ObjectMismatch {
                detail: format!(
                    "graph has {} atoms, layout has {}",
                    graph.n_atoms(),
                    layout.n_atoms()
                ),
            });
        }
        let n_pairs = graph.n_pairs();
        let mut pair_row = Vec::with_capacity(n_pairs);
        let mut pair_col = Vec::with_capacity(n_pairs);
        let mut pair_cell = Vec::with_capacity(n_pairs);
        let mut block_offsets = Vec::with_capacity(n_pairs + 1);
        block_offsets.push(0);
        let mut total = 0usize;

        for p_idx in 0..n_pairs {
            let p = PairId::new(p_idx);
            let row = graph.pair_row(p);
            let col = graph.pair_col(p);
            let cell = graph.pair_cell(p);
            let blk_len = layout
                .atom_n_orbitals(row)
                .checked_mul(layout.atom_n_orbitals(col))
                .expect("block element count overflowed usize");
            total = total
                .checked_add(blk_len)
                .expect("total sparse block value length overflowed usize");
            pair_row.push(row);
            pair_col.push(col);
            pair_cell.push(cell);
            block_offsets.push(total);
        }

        Ok(Self {
            atom_n_orbitals: layout.counts().to_vec(),
            pair_row,
            pair_col,
            pair_cell,
            block_offsets,
        })
    }

    /// Number of atoms.
    pub fn n_atoms(&self) -> usize {
        self.atom_n_orbitals.len()
    }

    /// Number of directed atom pairs.
    pub fn n_pairs(&self) -> usize {
        self.pair_row.len()
    }

    /// Per-atom orbital counts.
    pub fn atom_n_orbitals(&self) -> &[usize] {
        &self.atom_n_orbitals
    }

    /// Pair triple `(I, J, n)` at position `idx`.
    ///
    /// # Panics
    ///
    /// If `idx >= self.n_pairs()`.
    pub fn pair(&self, idx: usize) -> (AtomId, AtomId, Cell) {
        (self.pair_row[idx], self.pair_col[idx], self.pair_cell[idx])
    }

    /// Block offsets in the value array (length `n_pairs() + 1`).
    pub fn block_offsets(&self) -> &[usize] {
        &self.block_offsets
    }

    /// Total number of scalar entries per spin channel across all pairs.
    pub fn total_len(&self) -> usize {
        // INVARIANT: `block_offsets` always has length `n_pairs + 1 >= 1`.
        *self
            .block_offsets
            .last()
            .expect("block_offsets is never empty")
    }
}

/// Complete sparse block matrix payload (structure + values) in the book's sparse block format
/// (`sparse-block-format.md`; `data-structures.md` §6.1).
///
/// # Examples
///
/// ```
/// use std::sync::Arc;
/// use sphaira_comm::{AtomId, Cell, SelfComm, SpeciesId, Spin};
/// use sphaira_structure::{AtomPartition, OrbitalLayout, PairGraph, Structure};
/// use sphaira_blocks::{BlockMatrix, SparseBlockData};
///
/// let lattice = [[20.0, 0.0, 0.0], [0.0, 20.0, 0.0], [0.0, 0.0, 20.0]];
/// let s = Structure::new(
///     lattice,
///     vec![[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
///     vec![SpeciesId::new(0); 2],
///     vec![[1.0, 1.0]; 2],
/// )
/// .unwrap();
/// let layout = Arc::new(OrbitalLayout::from_counts(vec![2, 1]));
/// let graph = Arc::new(PairGraph::from_atom_cutoffs(&s, &[2.0, 2.0]).unwrap());
/// let part = Arc::new(AtomPartition::new(&s, &layout, &graph, 1).unwrap());
///
/// let mut mat = BlockMatrix::<f64>::zeros(graph.clone(), layout.clone(), part.clone(), 0, 1).unwrap();
/// let p = graph.find_pair(AtomId::new(0), AtomId::new(1), Cell::new([0, 0, 0])).unwrap();
/// mat.block_mut(Spin::new(0), p).unwrap().copy_from_slice(&[1.25, -2.5]);
///
/// let exported = mat.export_sparse(&SelfComm).unwrap();
/// let mut bytes = Vec::new();
/// exported.write_binary(&mut bytes).unwrap();
/// let decoded = SparseBlockData::<f64>::read_binary(&mut bytes.as_slice()).unwrap();
/// let restored = BlockMatrix::import_sparse(&decoded, graph, layout, part, 0).unwrap();
/// assert_eq!(restored, mat);
/// ```
#[derive(Clone, PartialEq)]
pub struct SparseBlockData<T: BlockScalar> {
    structure: SparseBlockStructure,
    values: Vec<Vec<T>>,
}

impl<T: BlockScalar> fmt::Debug for SparseBlockData<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SparseBlockData")
            .field("n_atoms", &self.structure.n_atoms())
            .field("n_pairs", &self.structure.n_pairs())
            .field("n_spin", &self.values.len())
            .field("total_len", &self.structure.total_len())
            .finish()
    }
}

impl<T: BlockScalar> SparseBlockData<T> {
    /// Combines a [`SparseBlockStructure`] with `n_spin` (`1` or `2`) flat value arrays.
    ///
    /// # Errors
    ///
    /// * [`BlocksError::InvalidSpinCount`] if `values.len()` is not `1` or `2`.
    /// * [`BlocksError::Format`] if any spin value slice does not have length `structure.total_len()`.
    pub fn new(structure: SparseBlockStructure, values: Vec<Vec<T>>) -> Result<Self, BlocksError> {
        let n_spin = values.len();
        if n_spin != 1 && n_spin != 2 {
            return Err(BlocksError::InvalidSpinCount { n_spin });
        }
        let expected = structure.total_len();
        for (s, vals) in values.iter().enumerate() {
            if vals.len() != expected {
                return Err(BlocksError::Format {
                    detail: format!(
                        "spin {s} has {} values, expected {expected} from structure",
                        vals.len()
                    ),
                });
            }
        }
        Ok(Self { structure, values })
    }

    /// Structure part of the sparse block payload.
    pub fn structure(&self) -> &SparseBlockStructure {
        &self.structure
    }

    /// Number of spin channels (`1` or `2`).
    pub fn n_spin(&self) -> usize {
        self.values.len()
    }

    /// Flat value array for `spin`.
    ///
    /// # Panics
    ///
    /// If `spin.index() >= self.n_spin()`.
    pub fn spin_values(&self, spin: Spin) -> &[T] {
        &self.values[spin.index()]
    }

    /// Column-major block slice at pair index `idx` for `spin`.
    ///
    /// # Panics
    ///
    /// If `spin.index() >= self.n_spin()` or `idx >= self.structure().n_pairs()`.
    pub fn block(&self, spin: Spin, idx: usize) -> &[T] {
        let start = self.structure.block_offsets[idx];
        let end = self.structure.block_offsets[idx + 1];
        &self.values[spin.index()][start..end]
    }

    /// Serializes this payload in deterministic little-endian binary format.
    ///
    /// Layout:
    /// * 8-byte magic `"SPHBLK\0\0"`, `u32` version (`1`), `u32` scalar kind (`0` = `f64`, `1` = `Complex<f64>`)
    /// * `u64` `n_atoms`, `u64` `n_pairs`, `u64` `n_spin`
    /// * `n_atoms` × `u64` orbital counts
    /// * `n_pairs` × `(u64 row, u64 col, i32 n0, i32 n1, i32 n2)`
    /// * `n_spin` × `total_len` IEEE-754 little-endian scalars
    ///
    /// # Errors
    ///
    /// [`BlocksError::Io`] on write failure.
    pub fn write_binary(&self, writer: &mut impl Write) -> Result<(), BlocksError> {
        let mut buf = Vec::new();
        buf.extend_from_slice(&MAGIC);
        buf.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
        buf.extend_from_slice(&T::FORMAT_KIND.to_le_bytes());
        buf.extend_from_slice(&(self.structure.n_atoms() as u64).to_le_bytes());
        buf.extend_from_slice(&(self.structure.n_pairs() as u64).to_le_bytes());
        buf.extend_from_slice(&(self.n_spin() as u64).to_le_bytes());

        for &n_orb in self.structure.atom_n_orbitals() {
            buf.extend_from_slice(&(n_orb as u64).to_le_bytes());
        }
        for idx in 0..self.structure.n_pairs() {
            let (row, col, cell) = self.structure.pair(idx);
            let [n0, n1, n2] = cell.get();
            buf.extend_from_slice(&(row.index() as u64).to_le_bytes());
            buf.extend_from_slice(&(col.index() as u64).to_le_bytes());
            buf.extend_from_slice(&n0.to_le_bytes());
            buf.extend_from_slice(&n1.to_le_bytes());
            buf.extend_from_slice(&n2.to_le_bytes());
        }
        for spin_vals in &self.values {
            for &v in spin_vals {
                v.write_le_bytes(&mut buf);
            }
        }
        writer
            .write_all(&buf)
            .map_err(|source| BlocksError::Io { source })
    }

    /// Reads and validates a [`SparseBlockData`] payload produced by [`Self::write_binary`].
    ///
    /// Reads the reader to EOF and requires the payload to end exactly after the last value, so a
    /// stream of concatenated records cannot be read one after another; frame the records
    /// externally (e.g. with a length prefix) if that is needed.
    ///
    /// # Errors
    ///
    /// * [`BlocksError::Io`] on underlying read error.
    /// * [`BlocksError::Format`] if the header, version, scalar kind, structure or byte length is
    ///   invalid or truncated.
    /// * [`BlocksError::InvalidSpinCount`] if `n_spin` is not `1` or `2`.
    pub fn read_binary(reader: &mut impl Read) -> Result<Self, BlocksError> {
        let mut bytes = Vec::new();
        reader
            .read_to_end(&mut bytes)
            .map_err(|source| BlocksError::Io { source })?;

        let mut cursor = 0usize;
        let magic = read_slice(&bytes, &mut cursor, 8, "magic header")?;
        if magic != MAGIC {
            return Err(BlocksError::Format {
                detail: format!("bad magic header {magic:?}; expected {MAGIC:?}"),
            });
        }
        let version = read_u32(&bytes, &mut cursor, "version")?;
        if version != FORMAT_VERSION {
            return Err(BlocksError::Format {
                detail: format!("unsupported format version {version}; expected {FORMAT_VERSION}"),
            });
        }
        let kind = read_u32(&bytes, &mut cursor, "scalar kind")?;
        if kind != T::FORMAT_KIND {
            return Err(BlocksError::Format {
                detail: format!(
                    "scalar kind mismatch: payload has kind {kind}, expected {} ({})",
                    T::FORMAT_KIND,
                    T::NAME
                ),
            });
        }

        let n_atoms = read_usize(&bytes, &mut cursor, "n_atoms")?;
        let n_pairs = read_usize(&bytes, &mut cursor, "n_pairs")?;
        let n_spin = read_usize(&bytes, &mut cursor, "n_spin")?;
        if n_spin != 1 && n_spin != 2 {
            return Err(BlocksError::InvalidSpinCount { n_spin });
        }

        let mut atom_n_orbitals = Vec::with_capacity(n_atoms.min(bytes.len() / 8));
        for _ in 0..n_atoms {
            atom_n_orbitals.push(read_usize(&bytes, &mut cursor, "atom_n_orbitals")?);
        }

        let mut pairs = Vec::with_capacity(n_pairs.min(bytes.len() / 28));
        for _ in 0..n_pairs {
            let row = AtomId::new(read_usize(&bytes, &mut cursor, "pair_row")?);
            let col = AtomId::new(read_usize(&bytes, &mut cursor, "pair_col")?);
            let n0 = read_i32(&bytes, &mut cursor, "pair_cell[0]")?;
            let n1 = read_i32(&bytes, &mut cursor, "pair_cell[1]")?;
            let n2 = read_i32(&bytes, &mut cursor, "pair_cell[2]")?;
            pairs.push((row, col, Cell::new([n0, n1, n2])));
        }

        let structure = SparseBlockStructure::new(atom_n_orbitals, pairs)?;
        let total_len = structure.total_len();
        let expected_val_bytes = n_spin
            .checked_mul(total_len)
            .and_then(|n| n.checked_mul(T::BYTE_LEN))
            .ok_or_else(|| BlocksError::Format {
                detail: "value byte count overflowed usize".to_string(),
            })?;
        let remaining = bytes.len() - cursor;
        if remaining != expected_val_bytes {
            return Err(BlocksError::Format {
                detail: format!(
                    "value payload has {remaining} bytes, expected {expected_val_bytes} bytes"
                ),
            });
        }

        let mut values = Vec::with_capacity(n_spin);
        for _ in 0..n_spin {
            let mut spin_vals = Vec::with_capacity(total_len);
            for _ in 0..total_len {
                let raw = read_slice(&bytes, &mut cursor, T::BYTE_LEN, "scalar value")?;
                spin_vals.push(T::from_le_bytes(raw));
            }
            values.push(spin_vals);
        }

        Self::new(structure, values)
    }
}

impl<T: BlockScalar> BlockMatrix<T> {
    /// Gathers every rank's blocks into a replicated [`SparseBlockData`] in canonical global
    /// [`PairId`] order (`sparse-block-format.md`; `data-structures.md` §6.1).
    ///
    /// Because output blocks are placed by global `PairId`, the returned [`SparseBlockData`] is
    /// bitwise identical on every rank and independent of the rank count `P` and [`AtomPartition`].
    ///
    /// # Errors
    ///
    /// * [`BlocksError::CommMismatch`] if `comm` does not match the matrix partition and rank.
    /// * [`BlocksError::ObjectMismatch`] if `graph` and `layout` disagree on `n_atoms` (unreachable
    ///   for a matrix built by [`BlockMatrix::zeros`], which validates the same triple).
    ///
    /// # Panics
    ///
    /// If the packed block layout overflows `usize` (see [`BlockMatrix::zeros`]).
    pub fn export_sparse<C: Comm>(&self, comm: &C) -> Result<SparseBlockData<T>, BlocksError> {
        self.check_comm(comm)?;

        let structure = SparseBlockStructure::from_graph_and_layout(self.graph(), self.layout())?;
        let total_len = structure.total_len();
        let p_size = comm.size();

        // Replicated layout per rank tells us exact receive counts and PairIds without extra comms.
        let rank_layouts: Vec<(Vec<PairId>, Vec<usize>)> = (0..p_size)
            .map(|r| build_local_block_layout(self.graph(), self.layout(), self.partition(), r))
            .collect();
        let counts: Vec<usize> = rank_layouts
            .iter()
            .map(|(_, offs)| *offs.last().expect("offsets is non-empty"))
            .collect();

        let mut values = Vec::with_capacity(self.n_spin());
        // INVARIANT: overwritten completely by `allgatherv` (`counts` sums to `total_len`).
        let mut gathered = vec![T::zero(); total_len];

        for s in 0..self.n_spin() {
            let spin = Spin::new(s);
            comm.allgatherv(self.spin_values(spin), &counts, &mut gathered);

            // Place each rank's blocks into global `PairId` order.
            // INVARIANT: every global `PairId` is owned by exactly one rank, so `ordered` is
            // completely overwritten.
            let mut ordered = vec![T::zero(); total_len];
            let mut rank_disp = 0usize;
            for r in 0..p_size {
                let (ref pairs, ref offs) = rank_layouts[r];
                for (local_idx, &p) in pairs.iter().enumerate() {
                    let src_start = rank_disp + offs[local_idx];
                    let src_end = rank_disp + offs[local_idx + 1];
                    let dst_start = structure.block_offsets[p.index()];
                    let dst_end = structure.block_offsets[p.index() + 1];
                    ordered[dst_start..dst_end].copy_from_slice(&gathered[src_start..src_end]);
                }
                rank_disp += counts[r];
            }
            debug_assert_eq!(rank_disp, total_len);
            values.push(ordered);
        }

        SparseBlockData::new(structure, values)
    }

    /// Imports a replicated [`SparseBlockData`] into a distributed [`BlockMatrix`] on `rank`
    /// (`sparse-block-format.md`; `data-structures.md` §6.1).
    ///
    /// Pairs in `data` may appear in any order; this function validates that the orbital counts and
    /// pair set match `(graph, layout)` exactly, and extracts only the blocks owned by `rank`.
    ///
    /// # Errors
    ///
    /// * [`BlocksError::ObjectMismatch`], [`BlocksError::RankOutOfRange`],
    ///   [`BlocksError::InvalidSpinCount`] from [`BlockMatrix::zeros`].
    /// * [`BlocksError::Format`] if `data`'s atom orbital counts or pair set do not match
    ///   `(graph, layout)`.
    ///
    /// # Panics
    ///
    /// If the packed block layout overflows `usize` (inherited from [`BlockMatrix::zeros`]).
    pub fn import_sparse(
        data: &SparseBlockData<T>,
        graph: Arc<PairGraph>,
        layout: Arc<OrbitalLayout>,
        partition: Arc<AtomPartition>,
        rank: usize,
    ) -> Result<Self, BlocksError> {
        let mut mat = Self::zeros(
            Arc::clone(&graph),
            Arc::clone(&layout),
            partition,
            rank,
            data.n_spin(),
        )?;

        let st = data.structure();
        if st.atom_n_orbitals() != layout.counts() {
            return Err(BlocksError::Format {
                detail: format!(
                    "atom orbital counts {:?} do not match OrbitalLayout {:?}",
                    st.atom_n_orbitals(),
                    layout.counts()
                ),
            });
        }
        if st.n_pairs() != graph.n_pairs() {
            return Err(BlocksError::Format {
                detail: format!(
                    "sparse payload has {} pairs, but PairGraph has {}",
                    st.n_pairs(),
                    graph.n_pairs()
                ),
            });
        }

        // Validate every pair in `data` belongs to `graph` (uniqueness was checked in
        // `SparseBlockStructure::new`, so matching count + membership proves set equality).
        for idx in 0..st.n_pairs() {
            let (row, col, cell) = st.pair(idx);
            let pair = graph
                .find_pair(row, col, cell)
                .ok_or_else(|| BlocksError::Format {
                    detail: format!(
                        "pair ({row:?}, {col:?}, {cell:?}) at index {idx} is not present in PairGraph"
                    ),
                })?;
            if let Some(local_idx) = mat.local_pair_index(pair) {
                for s in 0..data.n_spin() {
                    let spin = Spin::new(s);
                    mat.local_block_mut(spin, local_idx)
                        .copy_from_slice(data.block(spin, idx));
                }
            }
        }

        Ok(mat)
    }
}

fn read_slice<'a>(
    bytes: &'a [u8],
    cursor: &mut usize,
    len: usize,
    what: &str,
) -> Result<&'a [u8], BlocksError> {
    let end = cursor.checked_add(len).ok_or_else(|| BlocksError::Format {
        detail: format!("offset overflow while reading {what}"),
    })?;
    if end > bytes.len() {
        return Err(BlocksError::Format {
            detail: format!(
                "unexpected EOF while reading {what}: needed {len} bytes, only {} remaining",
                bytes.len() - *cursor
            ),
        });
    }
    let slice = &bytes[*cursor..end];
    *cursor = end;
    Ok(slice)
}

fn read_u32(bytes: &[u8], cursor: &mut usize, what: &str) -> Result<u32, BlocksError> {
    let s = read_slice(bytes, cursor, 4, what)?;
    Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn read_i32(bytes: &[u8], cursor: &mut usize, what: &str) -> Result<i32, BlocksError> {
    let s = read_slice(bytes, cursor, 4, what)?;
    Ok(i32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn read_usize(bytes: &[u8], cursor: &mut usize, what: &str) -> Result<usize, BlocksError> {
    let s = read_slice(bytes, cursor, 8, what)?;
    let v = u64::from_le_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]]);
    usize::try_from(v).map_err(|_| BlocksError::Format {
        detail: format!("{what} value {v} exceeds platform usize"),
    })
}
