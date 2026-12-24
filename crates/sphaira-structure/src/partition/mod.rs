//! Explicit ownership partitions for atoms and k-point tasks (`data-structures.md` §5, §6.4).

use sphaira_comm::{AtomId, KIndex, KTask, Spin};

use crate::error::StructureError;
use crate::pair_graph::PairGraph;
use crate::structure::{OrbitalLayout, Structure};

#[cfg(test)]
mod tests;

/// Distribution of row atoms across ranks (`data-structures.md` §5).
///
/// Atoms are sorted along a 3D Morton (Z-order) space-filling curve over folded fractional
/// coordinates (ties broken by [`AtomId`]), then split into contiguous ranges balanced by row cost
/// `Σ_{p ∈ row I} n_I n_J` using exact minimax partitioning.
///
/// Within each rank, [`AtomPartition::local_atoms`] returns owned atoms in strictly increasing
/// [`AtomId`] order so deterministic local reductions follow `data-structures.md` §7.3.
///
/// # Examples
///
/// ```
/// use sphaira_comm::{AtomId, SpeciesId};
/// use sphaira_structure::{AtomPartition, OrbitalLayout, PairGraph, Structure};
///
/// let lattice = [[20.0, 0.0, 0.0], [0.0, 20.0, 0.0], [0.0, 0.0, 20.0]];
/// let s = Structure::new(
///     lattice,
///     vec![[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [6.0, 0.0, 0.0]],
///     vec![SpeciesId::new(0); 3],
///     vec![[1.0, 1.0]; 3],
/// )
/// .unwrap();
/// let layout = OrbitalLayout::from_counts(vec![4, 4, 4]);
/// let graph = PairGraph::from_atom_cutoffs(&s, &[2.0, 2.0, 2.0]).unwrap();
/// let part = AtomPartition::new(&s, &layout, &graph, 5).unwrap();
///
/// assert_eq!(part.n_ranks(), 5);
/// // Every atom has exactly one owner, and ranks 3..5 are empty.
/// for i in 0..3 {
///     let a = AtomId::new(i);
///     let r = part.owner(a);
///     assert!(part.local_atoms(r).contains(&a));
/// }
/// assert!(part.local_atoms(3).is_empty());
/// assert!(part.local_atoms(4).is_empty());
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AtomPartition {
    n_ranks: usize,
    owners: Vec<usize>,
    /// Owned atoms per rank, sorted in increasing `AtomId` order.
    local_atoms: Vec<Vec<AtomId>>,
    /// Space-filling-curve ordering of all atoms (length `n_atoms`).
    sfc_order: Vec<AtomId>,
    /// Contiguous range offsets into `sfc_order` per rank (length `n_ranks + 1`).
    sfc_rank_offsets: Vec<usize>,
    /// Total cost `Σ n_I n_J` assigned to each rank.
    rank_costs: Vec<u64>,
}

impl AtomPartition {
    /// Builds a space-filling-curve balanced [`AtomPartition`] for `n_ranks` ranks
    /// (`data-structures.md` §5).
    ///
    /// # Errors
    ///
    /// * [`StructureError::ZeroRanks`] if `n_ranks == 0`.
    /// * [`StructureError::ObjectAtomCountMismatch`] if `structure`, `layout` and `graph` do not
    ///   have the same number of atoms.
    pub fn new(
        structure: &Structure,
        layout: &OrbitalLayout,
        graph: &PairGraph,
        n_ranks: usize,
    ) -> Result<Self, StructureError> {
        if n_ranks == 0 {
            return Err(StructureError::ZeroRanks);
        }
        let n_atoms = structure.n_atoms();
        if layout.n_atoms() != n_atoms {
            return Err(StructureError::ObjectAtomCountMismatch {
                lhs: "Structure",
                lhs_count: n_atoms,
                rhs: "OrbitalLayout",
                rhs_count: layout.n_atoms(),
            });
        }
        if graph.n_atoms() != n_atoms {
            return Err(StructureError::ObjectAtomCountMismatch {
                lhs: "Structure",
                lhs_count: n_atoms,
                rhs: "PairGraph",
                rhs_count: graph.n_atoms(),
            });
        }

        // Row cost: sum_{p in row I} n_I * n_J.
        let row_costs: Vec<u64> = (0..n_atoms)
            .map(|i| {
                let row = AtomId::new(i);
                let ni = layout.atom_n_orbitals(row) as u64;
                graph
                    .row_pairs(row)
                    .map(|p| {
                        let nj = layout.atom_n_orbitals(graph.pair_col(p)) as u64;
                        ni.saturating_mul(nj)
                    })
                    .fold(0u64, u64::saturating_add)
            })
            .collect();

        // Sort atoms along a 3D Morton space-filling curve over folded fractional coordinates.
        let mut keyed: Vec<(u64, AtomId)> = (0..n_atoms)
            .map(|i| {
                let atom = AtomId::new(i);
                let s = structure.cartesian_to_fractional(structure.position(atom));
                let key = morton_key_3d(s);
                (key, atom)
            })
            .collect();
        keyed.sort_unstable();
        let sfc_order: Vec<AtomId> = keyed.iter().map(|&(_, a)| a).collect();

        let ordered_weights: Vec<u64> = sfc_order.iter().map(|a| row_costs[a.index()]).collect();
        // If all weights are 0 (e.g. zero orbitals), fall back to unit weight per atom for
        // splitting while still reporting the true 0 costs.
        let split_weights: Vec<u64> = if ordered_weights.iter().all(|&w| w == 0) {
            vec![1u64; n_atoms]
        } else {
            ordered_weights.clone()
        };

        let sfc_rank_offsets = balanced_contiguous_splits(&split_weights, n_ranks);

        let mut owners = vec![0usize; n_atoms];
        let mut local_atoms = vec![Vec::new(); n_ranks];
        let mut rank_costs = vec![0u64; n_ranks];

        for rank in 0..n_ranks {
            let start = sfc_rank_offsets[rank];
            let end = sfc_rank_offsets[rank + 1];
            let mut atoms = sfc_order[start..end].to_vec();
            let mut cost = 0u64;
            for &a in &atoms {
                owners[a.index()] = rank;
                cost = cost.saturating_add(row_costs[a.index()]);
            }
            // Deterministic local iteration order: increasing `AtomId` (`data-structures.md` §7.3).
            atoms.sort_unstable();
            local_atoms[rank] = atoms;
            rank_costs[rank] = cost;
        }

        Ok(Self {
            n_ranks,
            owners,
            local_atoms,
            sfc_order,
            sfc_rank_offsets,
            rank_costs,
        })
    }

    /// Number of ranks in the partition.
    pub fn n_ranks(&self) -> usize {
        self.n_ranks
    }

    /// Total number of atoms partitioned.
    pub fn n_atoms(&self) -> usize {
        self.owners.len()
    }

    /// Owning rank of `atom` in `0..n_ranks()`.
    ///
    /// # Panics
    ///
    /// If `atom.index() >= self.n_atoms()`.
    pub fn owner(&self, atom: AtomId) -> usize {
        self.owners[atom.index()]
    }

    /// Atoms owned by `rank`, in strictly increasing [`AtomId`] order.
    ///
    /// # Panics
    ///
    /// If `rank >= self.n_ranks()`.
    pub fn local_atoms(&self, rank: usize) -> &[AtomId] {
        &self.local_atoms[rank]
    }

    /// Space-filling-curve ordering of all atoms.
    pub fn sfc_order(&self) -> &[AtomId] {
        &self.sfc_order
    }

    /// Contiguous range in [`Self::sfc_order`] owned by `rank`.
    ///
    /// # Panics
    ///
    /// If `rank >= self.n_ranks()`.
    pub fn sfc_range(&self, rank: usize) -> std::ops::Range<usize> {
        self.sfc_rank_offsets[rank]..self.sfc_rank_offsets[rank + 1]
    }

    /// Sum of row costs `Σ n_I n_J` owned by `rank`.
    ///
    /// # Panics
    ///
    /// If `rank >= self.n_ranks()`.
    pub fn rank_cost(&self, rank: usize) -> u64 {
        self.rank_costs[rank]
    }
}

/// Distribution of `(KIndex, Spin)` tasks across k groups of size 1 (`data-structures.md` §5,
/// §6.4).
///
/// k points are assigned round robin over ranks (`k_owner(k) = k.index() % n_ranks`), with both
/// spin channels of a given k point owned by the same rank so `S(k)` is decomposed once.
///
/// # Examples
///
/// ```
/// use sphaira_comm::{KIndex, Spin};
/// use sphaira_structure::KTaskPartition;
///
/// let part = KTaskPartition::new(5, 2, 3).unwrap();
/// // k = 0 and k = 3 live on rank 0, both spins together.
/// assert_eq!(part.k_owner(KIndex::new(0)), 0);
/// assert_eq!(part.k_owner(KIndex::new(3)), 0);
/// assert_eq!(
///     part.owner(part.task_of(KIndex::new(3), Spin::new(0))),
///     part.owner(part.task_of(KIndex::new(3), Spin::new(1)))
/// );
/// assert_eq!(part.local_k_points(0), &[KIndex::new(0), KIndex::new(3)]);
/// assert_eq!(part.local_tasks(0).len(), 4);
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KTaskPartition {
    n_k: usize,
    n_spin: usize,
    n_ranks: usize,
    k_owners: Vec<usize>,
    local_k: Vec<Vec<KIndex>>,
    local_tasks: Vec<Vec<KTask>>,
}

impl KTaskPartition {
    /// Builds a round-robin [`KTaskPartition`] over `n_ranks` k groups of size 1
    /// (`data-structures.md` §5, §6.4).
    ///
    /// # Errors
    ///
    /// * [`StructureError::InvalidSpinCount`] if `n_spin` is not `1` or `2`.
    /// * [`StructureError::ZeroRanks`] if `n_ranks == 0`.
    pub fn new(n_k: usize, n_spin: usize, n_ranks: usize) -> Result<Self, StructureError> {
        if n_ranks == 0 {
            return Err(StructureError::ZeroRanks);
        }
        let k_owners = (0..n_k).map(|ik| ik % n_ranks).collect();
        Self::from_k_owners(k_owners, n_spin, n_ranks)
    }

    /// Builds a [`KTaskPartition`] from an explicit owner rank for each k point
    /// (`data-structures.md` §5, §6.4).
    ///
    /// Both spin channels of k point `k` are assigned to `k_owners[k]` so `S(k)` is decomposed
    /// once. Local lists are stored in strictly increasing [`KIndex`] / [`KTask`] order.
    ///
    /// # Errors
    ///
    /// * [`StructureError::InvalidSpinCount`] if `n_spin` is not `1` or `2`.
    /// * [`StructureError::ZeroRanks`] if `n_ranks == 0`.
    /// * [`StructureError::RankOutOfRange`] if any owner in `k_owners` is `>= n_ranks`.
    pub fn from_k_owners(
        k_owners: Vec<usize>,
        n_spin: usize,
        n_ranks: usize,
    ) -> Result<Self, StructureError> {
        if n_spin != 1 && n_spin != 2 {
            return Err(StructureError::InvalidSpinCount { n_spin });
        }
        if n_ranks == 0 {
            return Err(StructureError::ZeroRanks);
        }

        let n_k = k_owners.len();
        let mut local_k = vec![Vec::new(); n_ranks];
        let mut local_tasks = vec![Vec::new(); n_ranks];
        for (ik, &owner) in k_owners.iter().enumerate() {
            if owner >= n_ranks {
                return Err(StructureError::RankOutOfRange {
                    rank: owner,
                    n_ranks,
                });
            }
            local_k[owner].push(KIndex::new(ik));
            for s in 0..n_spin {
                local_tasks[owner].push(KTask::new(ik * n_spin + s));
            }
        }

        Ok(Self {
            n_k,
            n_spin,
            n_ranks,
            k_owners,
            local_k,
            local_tasks,
        })
    }

    /// Number of k points.
    pub fn n_k(&self) -> usize {
        self.n_k
    }

    /// Number of spin channels (`1` or `2`).
    pub fn n_spin(&self) -> usize {
        self.n_spin
    }

    /// Total number of `(k, spin)` tasks (`n_k * n_spin`).
    pub fn n_tasks(&self) -> usize {
        self.n_k * self.n_spin
    }

    /// Number of ranks (k groups of size 1).
    pub fn n_ranks(&self) -> usize {
        self.n_ranks
    }

    /// Flattens `(k, spin)` into a [`KTask`] (`k.index() * n_spin + spin.index()`).
    ///
    /// # Panics
    ///
    /// If `k.index() >= self.n_k()` or `spin.index() >= self.n_spin()`.
    pub fn task_of(&self, k: KIndex, spin: Spin) -> KTask {
        assert!(k.index() < self.n_k, "KIndex out of range");
        assert!(spin.index() < self.n_spin, "Spin out of range");
        KTask::new(k.index() * self.n_spin + spin.index())
    }

    /// Splits a [`KTask`] back into `(KIndex, Spin)`.
    ///
    /// # Panics
    ///
    /// If `task.index() >= self.n_tasks()`.
    pub fn decode_task(&self, task: KTask) -> (KIndex, Spin) {
        assert!(task.index() < self.n_tasks(), "KTask out of range");
        (
            KIndex::new(task.index() / self.n_spin),
            Spin::new(task.index() % self.n_spin),
        )
    }

    /// Owning rank of k point `k` (shared by all spins of `k`).
    ///
    /// # Panics
    ///
    /// If `k.index() >= self.n_k()`.
    pub fn k_owner(&self, k: KIndex) -> usize {
        self.k_owners[k.index()]
    }

    /// Owning rank of `task`.
    ///
    /// # Panics
    ///
    /// If `task.index() >= self.n_tasks()`.
    pub fn owner(&self, task: KTask) -> usize {
        let (k, _) = self.decode_task(task);
        self.k_owner(k)
    }

    /// k points owned by `rank`, in increasing [`KIndex`] order.
    ///
    /// # Panics
    ///
    /// If `rank >= self.n_ranks()`.
    pub fn local_k_points(&self, rank: usize) -> &[KIndex] {
        &self.local_k[rank]
    }

    /// [`KTask`]s owned by `rank`, in increasing [`KTask`] order.
    ///
    /// # Panics
    ///
    /// If `rank >= self.n_ranks()`.
    pub fn local_tasks(&self, rank: usize) -> &[KTask] {
        &self.local_tasks[rank]
    }
}

/// 63-bit 3D Morton (Z-order) space-filling-curve key for fractional coordinates folded into
/// `[0, 1)^3`.
fn morton_key_3d(frac: [f64; 3]) -> u64 {
    const SCALE: f64 = (1u32 << 21) as f64;
    const MAX_COORD: u32 = (1u32 << 21) - 1;
    let q = |x: f64| -> u64 {
        let f = (x - x.floor()).clamp(0.0, 1.0 - f64::EPSILON);
        let c = ((f * SCALE).floor() as u32).min(MAX_COORD);
        spread_bits_21(c)
    };
    q(frac[0]) | (q(frac[1]) << 1) | (q(frac[2]) << 2)
}

/// Interleaves the lower 21 bits of `v` with two zero bits between each pair of bits.
fn spread_bits_21(v: u32) -> u64 {
    let mut x = u64::from(v) & 0x1f_ffff;
    x = (x | (x << 32)) & 0x001f_0000_0000_ffff;
    x = (x | (x << 16)) & 0x001f_0000_ff00_00ff;
    x = (x | (x << 8)) & 0x100f_00f0_0f00_f00f;
    x = (x | (x << 4)) & 0x10c3_0c30_c30c_30c3;
    x = (x | (x << 2)) & 0x1249_2492_4924_9249;
    x
}

/// Exact minimax partition of `weights` into `n_ranks` contiguous ranges.
///
/// Returns `offsets` of length `n_ranks + 1` with `offsets[0] == 0` and
/// `offsets[n_ranks] == weights.len()`.
fn balanced_contiguous_splits(weights: &[u64], n_ranks: usize) -> Vec<usize> {
    let n = weights.len();
    let mut offsets = vec![0usize; n_ranks + 1];
    if n == 0 {
        return offsets;
    }

    let mut lo: u128 = weights.iter().copied().map(u128::from).max().unwrap_or(0);
    let mut hi: u128 = weights.iter().copied().map(u128::from).sum();

    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if can_pack(weights, n_ranks, mid) {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    let cap = lo;

    let mut pos = 0usize;
    for (rank, slot) in offsets.iter_mut().enumerate().take(n_ranks) {
        *slot = pos;
        let rem_ranks = n_ranks - rank;
        let mut acc: u128 = 0;
        while pos < n {
            let w = u128::from(weights[pos]);
            if acc > 0 && acc + w > cap {
                break;
            }
            // Leave at least one item for each remaining rank when enough items exist,
            // without ever violating the optimal minimax cap.
            if acc > 0 && (n - pos) <= (rem_ranks - 1) {
                break;
            }
            acc += w;
            pos += 1;
        }
    }
    // INVARIANT: `can_pack(weights, n_ranks, cap)` is true, so all `n` items have been placed.
    debug_assert_eq!(pos, n);
    offsets[n_ranks] = n;
    offsets
}

fn can_pack(weights: &[u64], n_ranks: usize, cap: u128) -> bool {
    let mut bins = 1usize;
    let mut acc: u128 = 0;
    for &w in weights {
        let w = u128::from(w);
        if w > cap {
            return false;
        }
        if acc + w > cap {
            bins += 1;
            if bins > n_ranks {
                return false;
            }
            acc = w;
        } else {
            acc += w;
        }
    }
    true
}
