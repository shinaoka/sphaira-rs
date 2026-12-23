//! Explicit rank-count-only pencil partition of a 3D grid (`data-structures.md` §5, §6.2).
//!
//! Decomposes the first two spatial axes `(i_1, i_2)` across a 2D process grid `[P_0, P_1]`
//! (`P_0 * P_1 == n_ranks`) using the floor partition rule
//! `floor(N * c / P)..floor(N * (c + 1) / P)`, keeping the fastest row-major axis `i_3`
//! contiguous within each rank. Every grid point has exactly one owning rank; ranks whose local
//! range is empty are supported cleanly.
//!
//! This is a local stand-in for the pencil geometry of `pencil-array`, kept because `pencil-array`
//! compiles only with a system MPI while `SelfComm` and `SimComm` must work without one.

use std::ops::Range;

use sphaira_comm::GridIndex;

use crate::error::GridError;

#[cfg(test)]
mod tests;

/// Partitions `0..length` into `parts` contiguous half-open ranges using the floor rule
/// `floor(length * coord / parts)..floor(length * (coord + 1) / parts)`.
///
/// Empty ranges occur naturally when `parts > length`.
///
/// # Panics
///
/// If `parts == 0` or `coord >= parts`.
///
/// # Examples
///
/// ```
/// use sphaira_grid::floor_partition_range;
///
/// assert_eq!(floor_partition_range(5, 3, 0), 0..1);
/// assert_eq!(floor_partition_range(5, 3, 1), 1..3);
/// assert_eq!(floor_partition_range(5, 3, 2), 3..5);
/// // More ranks than items: some ranks own empty ranges.
/// assert_eq!(floor_partition_range(3, 5, 0), 0..0);
/// assert_eq!(floor_partition_range(3, 5, 1), 0..1);
/// ```
pub fn floor_partition_range(length: usize, parts: usize, coord: usize) -> Range<usize> {
    assert!(parts > 0, "parts must be positive");
    assert!(coord < parts, "coord ({coord}) must be < parts ({parts})");
    let boundary = |pos: usize| ((length as u128 * pos as u128) / (parts as u128)) as usize;
    boundary(coord)..boundary(coord + 1)
}

/// Exact O(1) inverse of [`floor_partition_range`]: returns the unique `coord in 0..parts` whose
/// range contains `index`.
fn floor_partition_owner(index: usize, length: usize, parts: usize) -> usize {
    debug_assert!(index < length && parts > 0);
    // `floor(L * c / P) <= i  <=>  L * c <= (i + 1) * P - 1  <=>  c <= ((i + 1) * P - 1) / L`.
    let num = (index as u128 + 1) * (parts as u128) - 1;
    (num / (length as u128)) as usize
}

/// Selects a balanced 2D process grid `[p0, p1]` with `p0 * p1 == n_ranks` and `p0 >= p1`.
///
/// # Panics
///
/// If `n_ranks == 0`.
pub fn balanced_process_grid(n_ranks: usize) -> [usize; 2] {
    assert!(n_ranks > 0, "n_ranks must be positive");
    let mut d = (n_ranks as f64).sqrt().floor() as usize;
    while d > 1 && !n_ranks.is_multiple_of(d) {
        d -= 1;
    }
    let p1 = d.max(1);
    let p0 = n_ranks / p1;
    [p0, p1]
}

/// Pencil decomposition of a 3D grid `(N_1, N_2, N_3)` across `n_ranks` ranks
/// (`data-structures.md` §5, §6.2).
///
/// Axes `0` and `1` are split across a 2D Cartesian process grid `[p0, p1]` (`p0 * p1 == n_ranks`)
/// by [`floor_partition_range`]; axis `2` (`0..N_3`) remains wholly local on each rank so every
/// row-major pencil along the fastest axis is contiguous in memory.
///
/// Rank `r` has 2D process coordinates `[r / p1, r % p1]`.
///
/// # Examples
///
/// ```
/// use sphaira_comm::GridIndex;
/// use sphaira_grid::GridPartition;
///
/// let part = GridPartition::new([4, 3, 2], 5).unwrap();
/// assert_eq!(part.n_ranks(), 5);
/// let mut seen = vec![0usize; part.n_points()];
/// for r in 0..part.n_ranks() {
///     for g in part.local_indices(r) {
///         assert_eq!(part.owner(g), r);
///         seen[g.index()] += 1;
///     }
/// }
/// assert!(seen.iter().all(|&c| c == 1));
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GridPartition {
    divisions: [usize; 3],
    n_points: usize,
    n_ranks: usize,
    process_grid: [usize; 2],
}

impl GridPartition {
    /// Builds a [`GridPartition`] over `n_ranks` ranks using [`balanced_process_grid`].
    ///
    /// # Errors
    ///
    /// * [`GridError::ZeroRanks`] if `n_ranks == 0`.
    /// * [`GridError::InvalidDivisions`] if any division is 0 or `N1 * N2 * N3` overflows `usize`.
    pub fn new(divisions: [usize; 3], n_ranks: usize) -> Result<Self, GridError> {
        if n_ranks == 0 {
            return Err(GridError::ZeroRanks);
        }
        Self::with_process_grid(divisions, balanced_process_grid(n_ranks))
    }

    /// Builds a [`GridPartition`] with an explicit 2D process grid `[p0, p1]`.
    ///
    /// # Errors
    ///
    /// * [`GridError::InvalidProcessGrid`] if `p0 == 0`, `p1 == 0`, or `p0 * p1` overflows `usize`.
    /// * [`GridError::InvalidDivisions`] if any division is 0 or `N1 * N2 * N3` overflows `usize`.
    pub fn with_process_grid(
        divisions: [usize; 3],
        process_grid: [usize; 2],
    ) -> Result<Self, GridError> {
        if divisions.contains(&0) {
            return Err(GridError::InvalidDivisions {
                divisions,
                detail: "grid dimensions must all be >= 1".to_string(),
            });
        }
        let n_points = divisions[0]
            .checked_mul(divisions[1])
            .and_then(|v| v.checked_mul(divisions[2]))
            .ok_or_else(|| GridError::InvalidDivisions {
                divisions,
                detail: "total grid point count N1 * N2 * N3 overflowed usize".to_string(),
            })?;
        let [p0, p1] = process_grid;
        if p0 == 0 || p1 == 0 {
            return Err(GridError::InvalidProcessGrid {
                process_grid,
                n_ranks: 0,
            });
        }
        let n_ranks = p0.checked_mul(p1).ok_or(GridError::InvalidProcessGrid {
            process_grid,
            n_ranks: 0,
        })?;
        Ok(Self {
            divisions,
            n_points,
            n_ranks,
            process_grid,
        })
    }

    /// Global grid dimensions `[N_1, N_2, N_3]`.
    pub fn divisions(&self) -> [usize; 3] {
        self.divisions
    }

    /// Total number of global grid points `N_1 * N_2 * N_3`.
    pub fn n_points(&self) -> usize {
        self.n_points
    }

    /// Total number of ranks `P = p0 * p1`.
    pub fn n_ranks(&self) -> usize {
        self.n_ranks
    }

    /// 2D process grid `[p0, p1]` decomposing axes `(0, 1)`.
    pub fn process_grid(&self) -> [usize; 2] {
        self.process_grid
    }

    /// 2D Cartesian process coordinates `[c0, c1]` of `rank`.
    ///
    /// # Panics
    ///
    /// If `rank >= self.n_ranks()`.
    pub fn rank_coords(&self, rank: usize) -> [usize; 2] {
        assert!(
            rank < self.n_ranks,
            "rank {rank} out of bounds for n_ranks = {}",
            self.n_ranks
        );
        let p1 = self.process_grid[1];
        [rank / p1, rank % p1]
    }

    /// Rank number for 2D Cartesian process coordinates `[c0, c1]`.
    ///
    /// # Panics
    ///
    /// If `coords[0] >= p0` or `coords[1] >= p1`.
    pub fn rank_at(&self, coords: [usize; 2]) -> usize {
        let [p0, p1] = self.process_grid;
        assert!(
            coords[0] < p0 && coords[1] < p1,
            "process coords {coords:?} out of bounds for process_grid {:?}",
            self.process_grid
        );
        coords[0] * p1 + coords[1]
    }

    /// Half-open global coordinate ranges owned by `rank`.
    ///
    /// # Panics
    ///
    /// If `rank >= self.n_ranks()`.
    pub fn local_ranges(&self, rank: usize) -> [Range<usize>; 3] {
        let [c0, c1] = self.rank_coords(rank);
        let [p0, p1] = self.process_grid;
        [
            floor_partition_range(self.divisions[0], p0, c0),
            floor_partition_range(self.divisions[1], p1, c1),
            0..self.divisions[2],
        ]
    }

    /// Local spatial shape `[l0, l1, l2]` owned by `rank`.
    ///
    /// Note: if either `l0 == 0` or `l1 == 0`, the rank owns zero grid points
    /// (`local_len(rank) == 0`).
    ///
    /// # Panics
    ///
    /// If `rank >= self.n_ranks()`.
    pub fn local_shape(&self, rank: usize) -> [usize; 3] {
        let [r0, r1, r2] = self.local_ranges(rank);
        [r0.len(), r1.len(), r2.len()]
    }

    /// Number of grid points owned by `rank`.
    ///
    /// # Panics
    ///
    /// If `rank >= self.n_ranks()`.
    pub fn local_len(&self, rank: usize) -> usize {
        let [l0, l1, l2] = self.local_shape(rank);
        l0 * l1 * l2
    }

    /// Owning rank of global grid coordinates `[i0, i1, i2]`.
    ///
    /// # Panics
    ///
    /// If any `coords[d] >= self.divisions()[d]`.
    pub fn owner_coords(&self, coords: [usize; 3]) -> usize {
        let [n0, n1, n2] = self.divisions;
        assert!(
            coords[0] < n0 && coords[1] < n1 && coords[2] < n2,
            "grid coordinates {coords:?} out of bounds for divisions {:?}",
            self.divisions
        );
        let [p0, p1] = self.process_grid;
        let c0 = floor_partition_owner(coords[0], n0, p0);
        let c1 = floor_partition_owner(coords[1], n1, p1);
        c0 * p1 + c1
    }

    /// Owning rank of global row-major [`GridIndex`].
    ///
    /// # Panics
    ///
    /// If `idx.index() >= self.n_points()`.
    pub fn owner(&self, idx: GridIndex) -> usize {
        self.owner_coords(self.decode_index(idx))
    }

    /// Row-major local offset of global coordinates `coords` on `rank`, or `None` if `coords` is
    /// not owned by `rank`.
    ///
    /// # Panics
    ///
    /// If `rank >= self.n_ranks()`.
    pub fn local_offset(&self, rank: usize, coords: [usize; 3]) -> Option<usize> {
        let [r0, r1, r2] = self.local_ranges(rank);
        if !r0.contains(&coords[0]) || !r1.contains(&coords[1]) || !r2.contains(&coords[2]) {
            return None;
        }
        let l1 = r1.len();
        let l2 = r2.len();
        Some(((coords[0] - r0.start) * l1 + (coords[1] - r1.start)) * l2 + (coords[2] - r2.start))
    }

    /// Row-major local offset of global [`GridIndex`] on `rank`, or `None` if not owned by `rank`.
    ///
    /// # Panics
    ///
    /// If `rank >= self.n_ranks()` or `idx.index() >= self.n_points()`.
    pub fn local_offset_of(&self, rank: usize, idx: GridIndex) -> Option<usize> {
        self.local_offset(rank, self.decode_index(idx))
    }

    /// Global coordinates `[i0, i1, i2]` corresponding to `local_idx` on `rank`.
    ///
    /// # Panics
    ///
    /// If `rank >= self.n_ranks()` or `local_idx >= self.local_len(rank)`.
    pub fn global_coords_of_local(&self, rank: usize, local_idx: usize) -> [usize; 3] {
        let [r0, r1, r2] = self.local_ranges(rank);
        let (l0, l1, l2) = (r0.len(), r1.len(), r2.len());
        let local_len = l0 * l1 * l2;
        assert!(
            local_idx < local_len,
            "local_idx {local_idx} out of bounds for rank {rank} local_len {local_len}"
        );
        let li2 = local_idx % l2;
        let rem = local_idx / l2;
        let li1 = rem % l1;
        let li0 = rem / l1;
        [r0.start + li0, r1.start + li1, r2.start + li2]
    }

    /// Global row-major [`GridIndex`] corresponding to `local_idx` on `rank`.
    ///
    /// # Panics
    ///
    /// If `rank >= self.n_ranks()` or `local_idx >= self.local_len(rank)`.
    pub fn global_index_of_local(&self, rank: usize, local_idx: usize) -> GridIndex {
        self.encode_coords(self.global_coords_of_local(rank, local_idx))
    }

    /// Iterator over every global [`GridIndex`] owned by `rank`, in row-major local memory order.
    ///
    /// # Panics
    ///
    /// If `rank >= self.n_ranks()`.
    pub fn local_indices(&self, rank: usize) -> impl Iterator<Item = GridIndex> + '_ {
        let [r0, r1, r2] = self.local_ranges(rank);
        let n1 = self.divisions[1];
        let n2 = self.divisions[2];
        r0.flat_map(move |i0| {
            let r1 = r1.clone();
            let r2 = r2.clone();
            r1.flat_map(move |i1| {
                let base = (i0 * n1 + i1) * n2;
                r2.clone().map(move |i2| GridIndex::new(base + i2))
            })
        })
    }

    /// Builds a matching partition with a different axis-2 extent (for example, `N_3 / 2 + 1` for
    /// half-spectrum reciprocal fields sharing the same `[p0, p1]` pencil split on axes `(0, 1)`).
    ///
    /// # Errors
    ///
    /// [`GridError::InvalidDivisions`] if `new_n2 == 0` or total size overflows `usize`.
    pub fn with_axis2_len(&self, new_n2: usize) -> Result<Self, GridError> {
        Self::with_process_grid(
            [self.divisions[0], self.divisions[1], new_n2],
            self.process_grid,
        )
    }

    fn decode_index(&self, idx: GridIndex) -> [usize; 3] {
        let lin = idx.index();
        assert!(
            lin < self.n_points,
            "GridIndex({lin}) out of bounds for n_points = {}",
            self.n_points
        );
        let [_, n1, n2] = self.divisions;
        let i2 = lin % n2;
        let rem = lin / n2;
        let i1 = rem % n1;
        let i0 = rem / n1;
        [i0, i1, i2]
    }

    fn encode_coords(&self, coords: [usize; 3]) -> GridIndex {
        let [_, n1, n2] = self.divisions;
        GridIndex::new((coords[0] * n1 + coords[1]) * n2 + coords[2])
    }
}
