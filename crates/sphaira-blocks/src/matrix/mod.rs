//! Distributed real-space [`BlockMatrix`] (`data-structures.md` §4.1, §6.1, §7.3).

use std::fmt;
use std::sync::Arc;

use sphaira_comm::{Comm, PairId, Spin};
use sphaira_structure::{AtomPartition, OrbitalLayout, PairGraph};

use crate::error::BlocksError;
use crate::scalar::BlockScalar;

#[cfg(test)]
mod tests;

/// Column-major linear index of entry `(row, col)` in a block with `n_rows` rows
/// (`data-structures.md` §6.1; `REPOSITORY_RULES.md`, "Dense matrices are column-major").
#[inline]
pub const fn col_major_index(row: usize, col: usize, n_rows: usize) -> usize {
    row + col * n_rows
}

/// Location of the largest Hermiticity mismatch found by [`BlockMatrix::hermiticity_report`].
///
/// Each transpose pair `{p, p^T}` is compared exactly once, in the canonical orientation
/// `p <= p^T`: `pair` is that canonical `p`, and `row_orb`/`col_orb` index into `O(p)`
/// (`row_orb ∈ 0..n_I`, `col_orb ∈ 0..n_J` of `p = (I, J, n)`). The mismatch is therefore
/// `|O(p)[row_orb, col_orb] - conj(O(p^T)[col_orb, row_orb])|`, and the same location is reported on
/// every rank regardless of which rank owns which orientation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HermiticityViolation {
    /// Spin channel of the mismatch.
    pub spin: Spin,
    /// Global pair ID of the canonical orientation (`p <= p^T`) whose block was measured.
    pub pair: PairId,
    /// Row orbital index `α ∈ 0..n_I`.
    pub row_orb: usize,
    /// Column orbital index `β ∈ 0..n_J`.
    pub col_orb: usize,
}

/// Result of checking Hermiticity `O_{Iα, Jβ}(L) == conj(O_{Jβ, Iα}(-L))` across all ranks via
/// [`PairGraph::pair_transpose`] (`data-structures.md` §4.1, §6.1).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HermiticityReport {
    /// Maximum `|O(p) - O(p^T)†|` over all spins, pairs and orbital entries across all ranks.
    /// Zero for an empty matrix or an exactly Hermitian matrix.
    pub max_abs_error: f64,
    /// Location of the maximum mismatch (present whenever there is at least one entry).
    pub worst: Option<HermiticityViolation>,
}

/// Distributed real-space block matrix `O(L)` for the row atoms owned by `rank`
/// (`data-structures.md` §6.1).
///
/// Shares the replicated [`PairGraph`], [`OrbitalLayout`] and [`AtomPartition`]. Stores `n_spin`
/// (`1` or `2`) flat value arrays packing the column-major `n_I × n_J` blocks of every locally
/// owned [`PairId`] in strictly increasing `PairId` order (equivalently increasing owned `AtomId`
/// and sorted `(J, n)` within each row).
///
/// `block_offset` depends on the owning rank and lives here rather than in [`PairGraph`]
/// (`data-structures.md` §4.1).
///
/// # Panics
///
/// The block accessors (`spin_values`, `block`, `local_block`, …) are infallible by design and panic
/// on an out-of-range [`Spin`] or local index; the same misuse fed through an ordering API
/// (`inner_product_spin`) instead returns [`BlocksError::SpinOutOfRange`]. The panic-based accessors
/// keep the hot read/write paths free of `Result`, so they are only reachable with indices the
/// caller already knows are valid.
///
/// # Examples
///
/// ```
/// use std::sync::Arc;
/// use sphaira_comm::{AtomId, Cell, SelfComm, SpeciesId, Spin};
/// use sphaira_structure::{AtomPartition, OrbitalLayout, PairGraph, Structure};
/// use sphaira_blocks::{BlockMatrix, col_major_index};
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
/// let mut mat = BlockMatrix::<f64>::zeros(graph.clone(), layout, part, 0, 1).unwrap();
/// let p01 = graph.find_pair(AtomId::new(0), AtomId::new(1), Cell::new([0, 0, 0])).unwrap();
/// let p10 = graph.pair_transpose(p01);
/// // Set (0, 1) block (2x1) and its transpose (1, 0) block (1x2) symmetrically.
/// mat.block_mut(Spin::new(0), p01).unwrap()[col_major_index(0, 0, 2)] = 3.0;
/// mat.block_mut(Spin::new(0), p01).unwrap()[col_major_index(1, 0, 2)] = -1.5;
/// mat.block_mut(Spin::new(0), p10).unwrap()[col_major_index(0, 0, 1)] = 3.0;
/// mat.block_mut(Spin::new(0), p10).unwrap()[col_major_index(0, 1, 1)] = -1.5;
///
/// let comm = SelfComm;
/// let report = mat.check_hermitian(&comm, 1e-14).unwrap();
/// assert_eq!(report.max_abs_error, 0.0);
/// let ip = mat.inner_product(&mat, &comm).unwrap();
/// assert!((ip - 2.0 * (9.0 + 2.25)).abs() < 1e-14);
/// ```
#[derive(Clone, PartialEq)]
pub struct BlockMatrix<T: BlockScalar> {
    graph: Arc<PairGraph>,
    layout: Arc<OrbitalLayout>,
    partition: Arc<AtomPartition>,
    rank: usize,
    n_spin: usize,
    /// Locally owned pairs in strictly increasing `PairId` order.
    local_pairs: Vec<PairId>,
    /// Packed block offsets in `values[spin]` (length `local_pairs.len() + 1`).
    block_offsets: Vec<usize>,
    /// `values[spin]` has length `*block_offsets.last().unwrap()`.
    values: Vec<Vec<T>>,
}

impl<T: BlockScalar> fmt::Debug for BlockMatrix<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BlockMatrix")
            .field("rank", &self.rank)
            .field("n_ranks", &self.partition.n_ranks())
            .field("n_spin", &self.n_spin)
            .field("n_local_pairs", &self.local_pairs.len())
            .field("local_len", &self.local_len())
            .finish()
    }
}

impl<T: BlockScalar> BlockMatrix<T> {
    /// Creates a zero-initialized [`BlockMatrix`] for `rank` (`data-structures.md` §6.1).
    ///
    /// # Errors
    ///
    /// * [`BlocksError::InvalidSpinCount`] if `n_spin` is not `1` or `2`.
    /// * [`BlocksError::RankOutOfRange`] if `rank >= partition.n_ranks()`.
    /// * [`BlocksError::ObjectMismatch`] if `graph`, `layout` and `partition` disagree on `n_atoms`.
    ///
    /// # Panics
    ///
    /// If the packed local block layout overflows `usize` (an orbital count product or the summed
    /// buffer length exceeds `usize::MAX`), which no feasible system reaches.
    pub fn zeros(
        graph: Arc<PairGraph>,
        layout: Arc<OrbitalLayout>,
        partition: Arc<AtomPartition>,
        rank: usize,
        n_spin: usize,
    ) -> Result<Self, BlocksError> {
        if n_spin != 1 && n_spin != 2 {
            return Err(BlocksError::InvalidSpinCount { n_spin });
        }
        if rank >= partition.n_ranks() {
            return Err(BlocksError::RankOutOfRange {
                rank,
                n_ranks: partition.n_ranks(),
            });
        }
        let n_atoms = graph.n_atoms();
        if layout.n_atoms() != n_atoms || partition.n_atoms() != n_atoms {
            return Err(BlocksError::ObjectMismatch {
                detail: format!(
                    "graph has {n_atoms} atoms, layout has {}, partition has {}",
                    layout.n_atoms(),
                    partition.n_atoms()
                ),
            });
        }

        let (local_pairs, block_offsets) =
            build_local_block_layout(&graph, &layout, &partition, rank);
        let local_len = *block_offsets.last().expect("block_offsets is non-empty");
        // INVARIANT: semantic zero-fill requested explicitly by `BlockMatrix::zeros`.
        let values = (0..n_spin).map(|_| vec![T::zero(); local_len]).collect();

        Ok(Self {
            graph,
            layout,
            partition,
            rank,
            n_spin,
            local_pairs,
            block_offsets,
            values,
        })
    }

    /// Creates a zero-initialized matrix sharing this matrix's graph, layout, partition, rank and
    /// spin count.
    pub fn zeros_like(&self) -> Self {
        let local_len = self.local_len();
        // INVARIANT: semantic zero-fill requested explicitly by `zeros_like`.
        let values = (0..self.n_spin)
            .map(|_| vec![T::zero(); local_len])
            .collect();
        Self {
            graph: Arc::clone(&self.graph),
            layout: Arc::clone(&self.layout),
            partition: Arc::clone(&self.partition),
            rank: self.rank,
            n_spin: self.n_spin,
            local_pairs: self.local_pairs.clone(),
            block_offsets: self.block_offsets.clone(),
            values,
        }
    }

    /// Shared pair graph.
    pub fn graph(&self) -> &Arc<PairGraph> {
        &self.graph
    }

    /// Shared orbital layout.
    pub fn layout(&self) -> &Arc<OrbitalLayout> {
        &self.layout
    }

    /// Shared atom partition.
    pub fn partition(&self) -> &Arc<AtomPartition> {
        &self.partition
    }

    /// Rank that owns the blocks stored in `self`.
    pub fn rank(&self) -> usize {
        self.rank
    }

    /// Number of spin channels (`1` or `2`).
    pub fn n_spin(&self) -> usize {
        self.n_spin
    }

    /// Number of pairs owned by this rank.
    pub fn n_local_pairs(&self) -> usize {
        self.local_pairs.len()
    }

    /// Total number of stored scalar entries per spin on this rank.
    pub fn local_len(&self) -> usize {
        // INVARIANT: `block_offsets` always has length `local_pairs.len() + 1 >= 1`.
        *self
            .block_offsets
            .last()
            .expect("block_offsets is never empty")
    }

    /// Locally owned [`PairId`]s, in strictly increasing `PairId` order.
    pub fn local_pairs(&self) -> &[PairId] {
        &self.local_pairs
    }

    /// Maps a global [`PairId`] to its local index `0..n_local_pairs()`, or `None` if not owned by
    /// this rank.
    pub fn local_pair_index(&self, pair: PairId) -> Option<usize> {
        self.local_pairs.binary_search(&pair).ok()
    }

    /// Start offset of `pair` in `spin_values(spin)` (`data-structures.md` §4.1 `block_offset[p]`),
    /// or `None` if `pair` is not owned by this rank.
    pub fn block_offset(&self, pair: PairId) -> Option<usize> {
        self.local_pair_index(pair)
            .map(|idx| self.block_offsets[idx])
    }

    /// Start offset of local pair `local_idx` in `spin_values(spin)`.
    ///
    /// `local_idx` may be `0..=n_local_pairs()`: the last value is the exclusive end offset (equal
    /// to [`Self::local_len`]).
    ///
    /// # Panics
    ///
    /// If `local_idx > self.n_local_pairs()`.
    pub fn local_block_offset(&self, local_idx: usize) -> usize {
        self.block_offsets[local_idx]
    }

    /// Shape `(n_I, n_J)` of the block for `pair = (I, J, n)`.
    ///
    /// # Panics
    ///
    /// If `pair.index() >= self.graph().n_pairs()`.
    pub fn block_shape(&self, pair: PairId) -> (usize, usize) {
        let row = self.graph.pair_row(pair);
        let col = self.graph.pair_col(pair);
        (
            self.layout.atom_n_orbitals(row),
            self.layout.atom_n_orbitals(col),
        )
    }

    /// Flat packed values of `spin` on this rank (column-major blocks in increasing local `PairId`
    /// order).
    ///
    /// # Panics
    ///
    /// If `spin.index() >= self.n_spin()`.
    pub fn spin_values(&self, spin: Spin) -> &[T] {
        &self.values[spin.index()]
    }

    /// Mutable flat packed values of `spin` on this rank.
    ///
    /// # Panics
    ///
    /// If `spin.index() >= self.n_spin()`.
    pub fn spin_values_mut(&mut self, spin: Spin) -> &mut [T] {
        &mut self.values[spin.index()]
    }

    /// Column-major block slice of length `n_I * n_J` for `(spin, pair)`, or `None` if `pair` is
    /// not owned by this rank.
    ///
    /// # Panics
    ///
    /// If `spin.index() >= self.n_spin()`.
    pub fn block(&self, spin: Spin, pair: PairId) -> Option<&[T]> {
        let idx = self.local_pair_index(pair)?;
        Some(self.local_block(spin, idx))
    }

    /// Mutable column-major block slice of length `n_I * n_J` for `(spin, pair)`, or `None` if
    /// `pair` is not owned by this rank.
    ///
    /// # Panics
    ///
    /// If `spin.index() >= self.n_spin()`.
    pub fn block_mut(&mut self, spin: Spin, pair: PairId) -> Option<&mut [T]> {
        let idx = self.local_pair_index(pair)?;
        Some(self.local_block_mut(spin, idx))
    }

    /// Column-major block slice for local pair index `local_idx` (`0..n_local_pairs()`).
    ///
    /// # Panics
    ///
    /// If `spin.index() >= self.n_spin()` or `local_idx >= self.n_local_pairs()`.
    pub fn local_block(&self, spin: Spin, local_idx: usize) -> &[T] {
        let start = self.block_offsets[local_idx];
        let end = self.block_offsets[local_idx + 1];
        &self.values[spin.index()][start..end]
    }

    /// Mutable column-major block slice for local pair index `local_idx` (`0..n_local_pairs()`).
    ///
    /// # Panics
    ///
    /// If `spin.index() >= self.n_spin()` or `local_idx >= self.n_local_pairs()`.
    pub fn local_block_mut(&mut self, spin: Spin, local_idx: usize) -> &mut [T] {
        let start = self.block_offsets[local_idx];
        let end = self.block_offsets[local_idx + 1];
        &mut self.values[spin.index()][start..end]
    }

    /// Returns `true` if `self` and `other` share the same graph, orbital layout, partition, rank
    /// and spin count (`data-structures.md` §5).
    pub fn is_compatible(&self, other: &Self) -> bool {
        self.rank == other.rank
            && self.n_spin == other.n_spin
            && (Arc::ptr_eq(&self.graph, &other.graph) || self.graph == other.graph)
            && (Arc::ptr_eq(&self.layout, &other.layout) || self.layout == other.layout)
            && (Arc::ptr_eq(&self.partition, &other.partition) || self.partition == other.partition)
    }

    fn check_compatible(&self, other: &Self) -> Result<(), BlocksError> {
        if self.is_compatible(other) {
            return Ok(());
        }
        let detail = if self.rank != other.rank {
            format!("rank {} != {}", self.rank, other.rank)
        } else if self.n_spin != other.n_spin {
            format!("n_spin {} != {}", self.n_spin, other.n_spin)
        } else if self.partition != other.partition {
            "different AtomPartition".to_string()
        } else if self.layout != other.layout {
            "different OrbitalLayout".to_string()
        } else {
            "different PairGraph".to_string()
        };
        Err(BlocksError::IncompatibleMatrix { detail })
    }

    pub(crate) fn check_comm<C: Comm>(&self, comm: &C) -> Result<(), BlocksError> {
        if comm.size() != self.partition.n_ranks() {
            return Err(BlocksError::CommMismatch {
                detail: format!(
                    "comm.size() = {}, partition has {} ranks",
                    comm.size(),
                    self.partition.n_ranks()
                ),
            });
        }
        if comm.rank() != self.rank {
            return Err(BlocksError::CommMismatch {
                detail: format!("comm.rank() = {}, matrix rank = {}", comm.rank(), self.rank),
            });
        }
        Ok(())
    }

    /// Sets every local entry across all spins to zero.
    pub fn zero_mut(&mut self) {
        for spin_vals in &mut self.values {
            spin_vals.fill(T::zero());
        }
    }

    /// Scales every local entry in place: `self *= alpha` (`data-structures.md` §6.1).
    pub fn scale_mut(&mut self, alpha: T) {
        for spin_vals in &mut self.values {
            for v in spin_vals.iter_mut() {
                *v = v.mul(alpha);
            }
        }
    }

    /// Returns a scaled copy `self * alpha` (`data-structures.md` §6.1).
    pub fn scale(&self, alpha: T) -> Self {
        let mut out = self.clone();
        out.scale_mut(alpha);
        out
    }

    /// In-place AXPY: `self += alpha * x` (`data-structures.md` §6.1).
    ///
    /// # Errors
    ///
    /// [`BlocksError::IncompatibleMatrix`] if `self` and `x` are not compatible.
    pub fn axpy_mut(&mut self, alpha: T, x: &Self) -> Result<(), BlocksError> {
        self.check_compatible(x)?;
        for (dst_spin, src_spin) in self.values.iter_mut().zip(&x.values) {
            for (d, &s) in dst_spin.iter_mut().zip(src_spin) {
                *d = d.add(alpha.mul(s));
            }
        }
        Ok(())
    }

    /// Returns `self + alpha * x` (`data-structures.md` §6.1).
    ///
    /// # Errors
    ///
    /// [`BlocksError::IncompatibleMatrix`] if `self` and `x` are not compatible.
    pub fn axpy(&self, alpha: T, x: &Self) -> Result<Self, BlocksError> {
        self.check_compatible(x)?;
        let mut out = self.clone();
        out.axpy_mut(alpha, x)?;
        Ok(out)
    }

    /// Overwrites `out` with `self + other` without reading `out`'s previous values.
    ///
    /// # Errors
    ///
    /// [`BlocksError::IncompatibleMatrix`] if `self`, `other` and `out` are not all compatible.
    pub fn add_into(&self, other: &Self, out: &mut Self) -> Result<(), BlocksError> {
        self.check_compatible(other)?;
        self.check_compatible(out)?;
        for s in 0..self.n_spin {
            for ((o, &a), &b) in out.values[s]
                .iter_mut()
                .zip(&self.values[s])
                .zip(&other.values[s])
            {
                *o = a.add(b);
            }
        }
        Ok(())
    }

    /// Deterministic ordered inner product `⟨self, other⟩_spin = Σ_{p, α, β} conj(self) * other`
    /// for one spin channel across all ranks (`data-structures.md` §6.1, §7.3).
    ///
    /// # Accumulation order
    ///
    /// 1. Within each rank `r`, terms are accumulated sequentially in strictly increasing local
    ///    [`PairId`] order (increasing owned `AtomId`, then sorted `(J, n)` within each row), and
    ///    within each block in column-major order (`β` outer, `α` inner).
    /// 2. Across ranks, partial sums are combined with [`Comm::allreduce_ordered`] in strictly
    ///    increasing rank order `((p_0 + p_1) + p_2) + ...`.
    ///
    /// Repeated runs at fixed rank count `P` are bitwise identical; runs at different `P` agree
    /// within floating-point rounding tolerance.
    ///
    /// # Errors
    ///
    /// * [`BlocksError::SpinOutOfRange`] if `spin.index() >= self.n_spin()`.
    /// * [`BlocksError::IncompatibleMatrix`] if `self` and `other` are incompatible.
    /// * [`BlocksError::CommMismatch`] if `comm` does not match the matrix partition and rank.
    pub fn inner_product_spin<C: Comm>(
        &self,
        other: &Self,
        spin: Spin,
        comm: &C,
    ) -> Result<T, BlocksError> {
        if spin.index() >= self.n_spin {
            return Err(BlocksError::SpinOutOfRange {
                spin,
                n_spin: self.n_spin,
            });
        }
        self.check_compatible(other)?;
        self.check_comm(comm)?;

        let local =
            local_spin_inner_product(&self.values[spin.index()], &other.values[spin.index()]);
        let mut global = [T::zero()];
        comm.allreduce_ordered(&[local], &mut global);
        Ok(global[0])
    }

    /// Deterministic ordered inner product `⟨self, other⟩ = Σ_{spin} ⟨self, other⟩_spin` across
    /// all spins and all ranks (`data-structures.md` §6.1, §7.3).
    ///
    /// # Accumulation order
    ///
    /// Each spin channel is accumulated within a rank in increasing local `PairId` and column-major
    /// element order, reduced across ranks in increasing rank order in a single
    /// [`Comm::allreduce_ordered`] call, and then summed across spins in increasing `Spin` order
    /// (`0..n_spin`). Thus `inner_product` is bitwise identical to summing
    /// [`Self::inner_product_spin`] over `0..n_spin`.
    ///
    /// # Errors
    ///
    /// * [`BlocksError::IncompatibleMatrix`] if `self` and `other` are incompatible.
    /// * [`BlocksError::CommMismatch`] if `comm` does not match the matrix partition and rank.
    pub fn inner_product<C: Comm>(&self, other: &Self, comm: &C) -> Result<T, BlocksError> {
        self.check_compatible(other)?;
        self.check_comm(comm)?;

        let mut local = [T::zero(); 2];
        let mut global = [T::zero(); 2];
        for (s, slot) in local.iter_mut().enumerate().take(self.n_spin) {
            *slot = local_spin_inner_product(&self.values[s], &other.values[s]);
        }
        comm.allreduce_ordered(&local[..self.n_spin], &mut global[..self.n_spin]);
        let mut total = global[0];
        for &g in &global[1..self.n_spin] {
            total = total.add(g);
        }
        Ok(total)
    }

    /// Measures Hermiticity `max |O_{Iα, Jβ}(L) - conj(O_{Jβ, Iα}(-L))|` across all ranks via
    /// [`PairGraph::pair_transpose`] (`data-structures.md` §4.1, §6.1; `sparse-block-format.md`).
    ///
    /// Pairs whose transpose resides on the same rank are compared locally without communication;
    /// cross-rank transpose blocks are exchanged with one [`Comm::alltoallv`], and per-rank maxima
    /// are gathered deterministically in rank order.
    ///
    /// Every transpose pair `{p, p^T}` is measured exactly once, in the canonical orientation
    /// `p <= p^T` (a self-transpose pair `p == p^T` once). The local phase and the exchanged phase
    /// evaluate the same expression on the same two blocks, so neither the set of measurements nor
    /// the bit pattern of [`HermiticityReport::max_abs_error`] depends on the rank count.
    ///
    /// [`HermiticityReport::worst`] is the *first* measurement that attains the maximum (under the
    /// fold in the third bullet), so unlike the maximum itself its location follows the visiting
    /// order below.
    ///
    /// * A measurement replaces the current worst when it is strictly larger. In addition the
    ///   `is_worse` helper makes a `NaN` residual win over every non-`NaN` one and never be
    ///   displaced (only the first `NaN` encountered is kept), so a `NaN` pins the location to its
    ///   first occurrence rather than to a comparison result.
    /// * Within one rank, the pairs whose transpose it also owns are measured first, in increasing
    ///   `PairId`; the pairs it receives for comparison follow, ordered by increasing source rank
    ///   and, per source, by increasing `PairId` of the *received partner block* `p^T` — that is
    ///   the sort key, not the reported `q`.
    /// * Across ranks, every rank folds the gathered per-rank maxima over `0..P` with the same
    ///   `is_worse` rule, so the lowest rank attaining the maximum wins among non-`NaN` maxima;
    ///   a `NaN` gathered from a higher rank therefore displaces a numeric maximum from a lower
    ///   one.
    ///
    /// All ranks run the identical fold, hence the reported location is identical on every rank of
    /// one run at a fixed rank count `P`. The tie-break, however, depends on the rank count: with
    /// exactly tied residuals the location reported at `P = 1` can differ from the one at `P = 2`.
    ///
    /// # Errors
    ///
    /// [`BlocksError::CommMismatch`] if `comm` does not match the matrix partition and rank.
    pub fn hermiticity_report<C: Comm>(&self, comm: &C) -> Result<HermiticityReport, BlocksError> {
        self.check_comm(comm)?;

        let mut max_err = 0.0f64;
        let mut worst: Option<HermiticityViolation> = None;

        // 1. Check pairs whose transpose is owned by the same rank locally.
        for (local_idx, &p) in self.local_pairs.iter().enumerate() {
            let col = self.graph.pair_col(p);
            if self.partition.owner(col) != self.rank {
                continue;
            }
            let pt = self.graph.pair_transpose(p);
            // Compare each transpose pair once, in the canonical orientation `p <= p^T`.
            if p > pt {
                continue;
            }
            // INVARIANT: `pair_row(pt) == col`, which is owned by `self.rank`, so `pt` is local.
            let local_idx_t = self
                .local_pair_index(pt)
                .expect("transpose of same-rank pair must be local");
            let (n_i, n_j) = self.block_shape(p);
            for s in 0..self.n_spin {
                let spin = Spin::new(s);
                let blk = self.local_block(spin, local_idx);
                let blk_t = self.local_block(spin, local_idx_t);
                update_hermiticity_max(blk, blk_t, n_i, n_j, spin, p, &mut max_err, &mut worst);
            }
        }

        // 2. Exchange cross-rank blocks via `alltoallv` when `P > 1`.
        let p_size = comm.size();
        if p_size > 1 {
            let mut send_pairs_by_dst: Vec<Vec<(usize, PairId)>> = vec![Vec::new(); p_size];
            let mut send_counts = vec![0usize; p_size];
            for (local_idx, &p) in self.local_pairs.iter().enumerate() {
                let dst = self.partition.owner(self.graph.pair_col(p));
                if dst != self.rank {
                    let blk_len = self.block_offsets[local_idx + 1] - self.block_offsets[local_idx];
                    send_counts[dst] += self.n_spin * blk_len;
                    send_pairs_by_dst[dst].push((local_idx, p));
                }
            }

            let total_send: usize = send_counts.iter().sum();
            let mut send_buf = Vec::with_capacity(total_send);
            for entries in &send_pairs_by_dst {
                // `local_pairs` is already in increasing `PairId` order, so `entries` is too.
                for &(local_idx, _) in entries {
                    for s in 0..self.n_spin {
                        send_buf.extend_from_slice(self.local_block(Spin::new(s), local_idx));
                    }
                }
            }

            // For every local pair `q` whose column lives on `src != self.rank`, `p = transpose(q)`
            // lives on `src` and has column on `self.rank`. Sorting by `p` matches `src`'s send order.
            let mut recv_pairs_by_src: Vec<Vec<(PairId, usize)>> = vec![Vec::new(); p_size];
            let mut recv_counts = vec![0usize; p_size];
            for (local_idx_q, &q) in self.local_pairs.iter().enumerate() {
                let src = self.partition.owner(self.graph.pair_col(q));
                if src != self.rank {
                    let p = self.graph.pair_transpose(q);
                    let blk_len =
                        self.block_offsets[local_idx_q + 1] - self.block_offsets[local_idx_q];
                    recv_counts[src] += self.n_spin * blk_len;
                    recv_pairs_by_src[src].push((p, local_idx_q));
                }
            }
            for entries in &mut recv_pairs_by_src {
                entries.sort_unstable_by_key(|&(p, _)| p);
            }

            let total_recv: usize = recv_counts.iter().sum();
            // INVARIANT: overwritten completely by `alltoallv`.
            let mut recv_buf = vec![T::zero(); total_recv];
            comm.alltoallv(&send_buf, &send_counts, &mut recv_buf, &recv_counts);

            let mut cursor = 0usize;
            for entries in &recv_pairs_by_src {
                for &(p_from_src, local_idx_q) in entries {
                    let q = self.local_pairs[local_idx_q];
                    let (n_row_q, n_col_q) = self.block_shape(q);
                    let blk_len = n_row_q * n_col_q;
                    for s in 0..self.n_spin {
                        let spin = Spin::new(s);
                        let blk_q = self.local_block(spin, local_idx_q);
                        let blk_p = &recv_buf[cursor..cursor + blk_len];
                        cursor += blk_len;
                        // The rank owning the canonical orientation `q < p_from_src` measures the
                        // pair; the other side only ships its block. Both sides agree on the
                        // canonical orientation, so the report is rank-independent.
                        if q > p_from_src {
                            continue;
                        }
                        update_hermiticity_max(
                            blk_q,
                            blk_p,
                            n_row_q,
                            n_col_q,
                            spin,
                            q,
                            &mut max_err,
                            &mut worst,
                        );
                    }
                }
            }
            debug_assert_eq!(cursor, total_recv);

            // 3. Gather per-rank maxima in rank order and pick the global worst deterministically.
            let mut all_err = vec![0.0f64; p_size];
            let ones = vec![1usize; p_size];
            comm.allgatherv(&[max_err], &ones, &mut all_err);

            let local_meta: [u64; 5] = match worst {
                Some(v) => [
                    1,
                    v.spin.index() as u64,
                    v.pair.index() as u64,
                    v.row_orb as u64,
                    v.col_orb as u64,
                ],
                None => [0; 5],
            };
            let mut all_meta = vec![0u64; 5 * p_size];
            let fives = vec![5usize; p_size];
            comm.allgatherv(&local_meta, &fives, &mut all_meta);

            let mut global_err = 0.0f64;
            let mut global_worst: Option<HermiticityViolation> = None;
            for r in 0..p_size {
                let has_entry = all_meta[5 * r] != 0;
                if !has_entry {
                    continue;
                }
                let err = all_err[r];
                if global_worst.is_none() || is_worse(err, global_err) {
                    global_err = err;
                    global_worst = Some(HermiticityViolation {
                        spin: Spin::new(all_meta[5 * r + 1] as usize),
                        pair: PairId::new(all_meta[5 * r + 2] as usize),
                        row_orb: all_meta[5 * r + 3] as usize,
                        col_orb: all_meta[5 * r + 4] as usize,
                    });
                }
            }
            max_err = global_err;
            worst = global_worst;
        }

        Ok(HermiticityReport {
            max_abs_error: max_err,
            worst,
        })
    }

    /// Asserts Hermiticity within `tol` across all ranks (`data-structures.md` §6.1).
    ///
    /// Returns the [`HermiticityReport`] on success.
    ///
    /// `tol` takes part in no reduction, but it must be identical on all ranks, because the
    /// validation is rank-local and precedes any communication: every rank checks `tol` first, and
    /// the ranks that accept it then enter [`Self::hermiticity_report`], whose `alltoallv` and
    /// `allgatherv` run only when `P > 1`. A rank that rejects `tol` returns
    /// [`BlocksError::InvalidTolerance`] while its peers are still inside those collectives — a
    /// deadlock under MPI, which [`sphaira_comm::SimComm`] reports as a panic instead of blocking.
    /// At `P == 1` nothing is collective, so the failure stays local. The same deadlock class
    /// arises for [`BlocksError::CommMismatch`]: it is likewise rank-local, and `check_comm` raises
    /// it inside [`Self::hermiticity_report`] before those collectives, so a rank whose `comm`
    /// disagrees returns while its peers are inside them. Derive `tol` from a value all ranks
    /// agree on.
    ///
    /// # Errors
    ///
    /// * [`BlocksError::InvalidTolerance`] if `tol` is negative or non-finite.
    /// * [`BlocksError::CommMismatch`] if `comm` does not match the matrix partition and rank.
    /// * [`BlocksError::NonHermitian`] if `max_abs_error > tol`.
    /// * [`BlocksError::NonHermitianNaN`] if `max_abs_error` is `NaN` (never within any `tol`).
    pub fn check_hermitian<C: Comm>(
        &self,
        comm: &C,
        tol: f64,
    ) -> Result<HermiticityReport, BlocksError> {
        if !tol.is_finite() || tol < 0.0 {
            return Err(BlocksError::InvalidTolerance { tol });
        }
        let report = self.hermiticity_report(comm)?;
        if report.max_abs_error.is_nan() {
            let v = report.worst.unwrap_or(HermiticityViolation {
                spin: Spin::new(0),
                pair: PairId::new(0),
                row_orb: 0,
                col_orb: 0,
            });
            return Err(BlocksError::NonHermitianNaN {
                tol,
                spin: v.spin,
                pair: v.pair,
                row_orb: v.row_orb,
                col_orb: v.col_orb,
            });
        }
        if report.max_abs_error > tol {
            let v = report.worst.unwrap_or(HermiticityViolation {
                spin: Spin::new(0),
                pair: PairId::new(0),
                row_orb: 0,
                col_orb: 0,
            });
            return Err(BlocksError::NonHermitian {
                max_abs_error: report.max_abs_error,
                tol,
                spin: v.spin,
                pair: v.pair,
                row_orb: v.row_orb,
                col_orb: v.col_orb,
            });
        }
        Ok(report)
    }
}

pub(crate) fn build_local_block_layout(
    graph: &PairGraph,
    layout: &OrbitalLayout,
    partition: &AtomPartition,
    rank: usize,
) -> (Vec<PairId>, Vec<usize>) {
    // # Panics
    //
    // If a block element count or the summed buffer length overflows `usize`.
    let mut local_pairs = Vec::new();
    let mut block_offsets = Vec::new();
    block_offsets.push(0);
    let mut offset = 0usize;

    // `partition.local_atoms(rank)` is strictly increasing in `AtomId`, and `graph.row_pairs(atom)`
    // is contiguous and strictly increasing in `PairId`, so `local_pairs` is strictly sorted.
    for &atom in partition.local_atoms(rank) {
        let ni = layout.atom_n_orbitals(atom);
        for p in graph.row_pairs(atom) {
            let nj = layout.atom_n_orbitals(graph.pair_col(p));
            let blk_len = ni
                .checked_mul(nj)
                .expect("block element count overflowed usize");
            offset = offset
                .checked_add(blk_len)
                .expect("local BlockMatrix buffer size overflowed usize");
            local_pairs.push(p);
            block_offsets.push(offset);
        }
    }
    (local_pairs, block_offsets)
}

fn local_spin_inner_product<T: BlockScalar>(lhs: &[T], rhs: &[T]) -> T {
    debug_assert_eq!(lhs.len(), rhs.len());
    let mut acc = T::zero();
    for (&a, &b) in lhs.iter().zip(rhs) {
        acc = acc.add(a.conj().mul(b));
    }
    acc
}

#[allow(clippy::too_many_arguments)]
// INVARIANT: internal helper aggregating block comparison state cleanly without extra allocation.
fn update_hermiticity_max<T: BlockScalar>(
    blk: &[T],
    blk_t: &[T],
    n_i: usize,
    n_j: usize,
    spin: Spin,
    pair: PairId,
    max_err: &mut f64,
    worst: &mut Option<HermiticityViolation>,
) {
    debug_assert_eq!(blk.len(), n_i * n_j);
    debug_assert_eq!(blk_t.len(), n_j * n_i);
    for col in 0..n_j {
        for row in 0..n_i {
            let a = blk[col_major_index(row, col, n_i)];
            let b = blk_t[col_major_index(col, row, n_j)].conj();
            let err = a.sub(b).abs();
            if worst.is_none() || is_worse(err, *max_err) {
                *max_err = err;
                *worst = Some(HermiticityViolation {
                    spin,
                    pair,
                    row_orb: row,
                    col_orb: col,
                });
            }
        }
    }
}

#[inline]
fn is_worse(candidate: f64, current: f64) -> bool {
    if candidate.is_nan() {
        !current.is_nan()
    } else if current.is_nan() {
        false
    } else {
        candidate > current
    }
}
