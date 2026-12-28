//! Precomputed communication plans between atom spheres and grid pencils, and width-1 periodic
//! grid halos (`data-structures.md` §2, §6.2, §7.2–§7.3).
//!
//! - [`SpherePlan`] is one precomputed `alltoallv` plan used in both directions:
//!   - **SphereGather** ([`SpherePlan::gather`], [`SpherePlan::gather_into`]): grid owners ->
//!     sphere points of owned atoms.
//!   - **SphereScatterAdd** ([`SpherePlan::scatter_add`], [`SpherePlan::scatter_add_into`]):
//!     sphere points of owned atoms -> grid owners, accumulated in deterministic order (within a
//!     rank by increasing `AtomId` and sorted sphere-point order; across ranks in increasing source
//!     rank `0..P`).
//!
//!   The two directions form an exact algebraic adjoint pair `⟨G x, y⟩ = ⟨x, S y⟩`.
//! - [`HaloPlan`] exchanges a width-1 periodic boundary layer around each rank's local grid pencil
//!   **including all face, edge, and corner points** (all 26 neighbors, covering the 27-point
//!   stencil of both GGA gradient rules, `grid-poisson-xc.md` §4.5).

use std::fmt;
use std::sync::Arc;

use sphaira_comm::{Comm, GridIndex, Spin};

use crate::error::GridError;
use crate::field::{RealField, check_comm, check_spin};
use crate::partition::GridPartition;
use crate::spheres::AtomSpheres;

#[cfg(test)]
mod tests;

/// One precomputed communication plan serving as both `SphereGather` (grid -> spheres) and
/// `SphereScatterAdd` (spheres -> grid, deterministic order) (`data-structures.md` §7.2–§7.3).
///
/// Requests from overlapping spheres or multiple periodic images of the same folded [`GridIndex`]
/// on one rank are deduplicated per destination grid owner so each unique `(rank, GridIndex)` pair
/// is transferred once per collective `alltoallv`. On scatter-add, local sphere points are summed
/// into the unique slot in deterministic sphere order before `alltoallv`, and received blocks are
/// accumulated on the grid owner in strictly increasing source-rank order `0..P`.
#[derive(Clone, PartialEq, Eq)]
pub struct SpherePlan {
    grid_partition: Arc<GridPartition>,
    rank: usize,
    n_sphere_points: usize,
    /// Number of unique grid points this rank (as grid owner) sends to each atom-owner rank `r`
    /// during gather (and receives from `r` during scatter-add).
    grid_send_counts: Vec<usize>,
    /// Local row-major grid offsets packed by increasing atom-owner rank `r`, and strictly
    /// increasing `GridIndex` within each `r`.
    grid_send_local_offsets: Vec<usize>,
    /// Number of unique grid points this rank (as atom owner) receives from each grid-owner rank
    /// `p` during gather (and sends to `p` during scatter-add).
    sphere_recv_counts: Vec<usize>,
    /// Total number of unique grid points requested by this rank's atom spheres.
    n_unique_requested: usize,
    /// Maps each local sphere point `q in 0..n_sphere_points` to its slot in
    /// `0..n_unique_requested`.
    sphere_to_unique: Vec<usize>,
}

impl fmt::Debug for SpherePlan {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SpherePlan")
            .field("rank", &self.rank)
            .field("n_ranks", &self.grid_partition.n_ranks())
            .field("n_sphere_points", &self.n_sphere_points)
            .field("n_unique_requested", &self.n_unique_requested)
            .field("grid_send_total", &self.grid_send_local_offsets.len())
            .finish()
    }
}

impl SpherePlan {
    /// Builds a [`SpherePlan`] collectively across `comm` from `grid_partition` and this rank's
    /// [`AtomSpheres`] (`data-structures.md` §7.2).
    ///
    /// # Errors
    ///
    /// * [`GridError::CommMismatch`] if `comm` disagrees with `grid_partition` or `spheres`.
    /// * [`GridError::GridMismatch`] if `grid_partition` and `spheres.spec()` have different
    ///   divisions.
    pub fn build<C: Comm>(
        comm: &C,
        grid_partition: Arc<GridPartition>,
        spheres: &AtomSpheres,
    ) -> Result<Self, GridError> {
        let rank = comm.rank();
        let n_ranks = comm.size();
        if grid_partition.n_ranks() != n_ranks {
            return Err(GridError::CommMismatch {
                detail: format!(
                    "comm.size() ({n_ranks}) != GridPartition n_ranks ({})",
                    grid_partition.n_ranks()
                ),
            });
        }
        if spheres.rank() != rank {
            return Err(GridError::CommMismatch {
                detail: format!(
                    "comm.rank() ({rank}) != AtomSpheres rank ({})",
                    spheres.rank()
                ),
            });
        }
        if spheres.atom_partition().n_ranks() != n_ranks {
            return Err(GridError::CommMismatch {
                detail: format!(
                    "comm.size() ({n_ranks}) != AtomPartition n_ranks ({})",
                    spheres.atom_partition().n_ranks()
                ),
            });
        }
        if grid_partition.divisions() != spheres.spec().divisions() {
            return Err(GridError::GridMismatch {
                detail: format!(
                    "GridPartition divisions {:?} != AtomSpheres GridSpec divisions {:?}",
                    grid_partition.divisions(),
                    spheres.spec().divisions()
                ),
            });
        }

        // Group requested folded GridIndexes by their owning grid rank, deduplicate and sort.
        let point_grids = spheres.point_grids();
        let n_sphere_points = point_grids.len();
        let mut by_owner: Vec<Vec<usize>> = vec![Vec::new(); n_ranks];
        for &g in point_grids {
            let owner = grid_partition.owner(g);
            by_owner[owner].push(g.index());
        }
        let mut sphere_recv_counts = vec![0usize; n_ranks];
        let mut owner_displs = vec![0usize; n_ranks];
        let mut req_indices = Vec::new();
        for owner in 0..n_ranks {
            let list = &mut by_owner[owner];
            list.sort_unstable();
            list.dedup();
            owner_displs[owner] = req_indices.len();
            sphere_recv_counts[owner] = list.len();
            req_indices.extend_from_slice(list);
        }
        let n_unique_requested = req_indices.len();

        // Map every sphere point q to its deduplicated unique slot.
        let mut sphere_to_unique = Vec::with_capacity(n_sphere_points);
        for &g in point_grids {
            let owner = grid_partition.owner(g);
            let list = &by_owner[owner];
            let pos = list
                .binary_search(&g.index())
                .expect("grid index was inserted into its owner's deduplicated list");
            sphere_to_unique.push(owner_displs[owner] + pos);
        }

        // Exchange request counts and requested GridIndexes so every grid owner learns what to send.
        let grid_send_counts = comm.alltoall_counts(&sphere_recv_counts);
        let total_grid_send: usize = grid_send_counts.iter().sum();
        let mut recv_grid_indices = vec![0usize; total_grid_send];
        comm.alltoallv(
            &req_indices,
            &sphere_recv_counts,
            &mut recv_grid_indices,
            &grid_send_counts,
        );

        let mut grid_send_local_offsets = Vec::with_capacity(total_grid_send);
        for g_raw in recv_grid_indices {
            let g = GridIndex::new(g_raw);
            let off = grid_partition
                .local_offset_of(rank, g)
                .expect("every requested GridIndex must belong to its designated grid owner");
            grid_send_local_offsets.push(off);
        }

        Ok(Self {
            grid_partition,
            rank,
            n_sphere_points,
            grid_send_counts,
            grid_send_local_offsets,
            sphere_recv_counts,
            n_unique_requested,
            sphere_to_unique,
        })
    }

    /// Shared grid partition of this plan.
    pub fn grid_partition(&self) -> &Arc<GridPartition> {
        &self.grid_partition
    }

    /// Owning rank.
    pub fn rank(&self) -> usize {
        self.rank
    }

    /// Number of sphere points on this rank (length of sphere-side buffers).
    pub fn n_sphere_points(&self) -> usize {
        self.n_sphere_points
    }

    /// Number of unique folded grid points requested by this rank's spheres.
    pub fn n_unique_requested(&self) -> usize {
        self.n_unique_requested
    }

    /// Per-destination counts sent by this rank as grid owner during gather (and received during
    /// scatter-add).
    pub fn grid_send_counts(&self) -> &[usize] {
        &self.grid_send_counts
    }

    /// Per-source counts received by this rank as atom owner during gather (and sent during
    /// scatter-add).
    pub fn sphere_recv_counts(&self) -> &[usize] {
        &self.sphere_recv_counts
    }

    /// `SphereGather` (`data-structures.md` §7.2): gathers `field` (for `spin`) from grid owners
    /// to this rank's sphere points, returning a `Vec<f64>` of length `n_sphere_points()`.
    ///
    /// # Errors
    ///
    /// * [`GridError::CommMismatch`] if `comm` disagrees with this plan or `field`.
    /// * [`GridError::GridMismatch`] if `field` has a different partition or rank.
    /// * [`GridError::SpinOutOfRange`] if `spin.index() >= field.n_spin()`.
    pub fn gather<C: Comm>(
        &self,
        comm: &C,
        field: &RealField,
        spin: Spin,
    ) -> Result<Vec<f64>, GridError> {
        let mut out = vec![0.0f64; self.n_sphere_points];
        self.gather_into(comm, field, spin, &mut out)?;
        Ok(out)
    }

    /// `SphereGather` overwriting caller-provided `out` (`out.len() == n_sphere_points()`) without
    /// reading it (`data-structures.md` §7.2).
    ///
    /// # Errors
    ///
    /// Same as [`Self::gather`], plus [`GridError::BufferLengthMismatch`] if
    /// `out.len() != self.n_sphere_points()`.
    pub fn gather_into<C: Comm>(
        &self,
        comm: &C,
        field: &RealField,
        spin: Spin,
        out: &mut [f64],
    ) -> Result<(), GridError> {
        self.validate_field_and_comm(comm, field, spin)?;
        if out.len() != self.n_sphere_points {
            return Err(GridError::BufferLengthMismatch {
                context: "SpherePlan::gather_into",
                expected: self.n_sphere_points,
                actual: out.len(),
            });
        }
        let grid_slice = field.spin_slice(spin);
        let mut send_buf = Vec::with_capacity(self.grid_send_local_offsets.len());
        for &off in &self.grid_send_local_offsets {
            send_buf.push(grid_slice[off]);
        }
        let mut unique_buf = vec![0.0f64; self.n_unique_requested];
        comm.alltoallv(
            &send_buf,
            &self.grid_send_counts,
            &mut unique_buf,
            &self.sphere_recv_counts,
        );
        for (dst, &u) in out.iter_mut().zip(&self.sphere_to_unique) {
            *dst = unique_buf[u];
        }
        Ok(())
    }

    /// `SphereScatterAdd` (`data-structures.md` §7.2–§7.3): scatters `sphere_values` from atom
    /// owners and **accumulates** into `field` (for `spin`) on grid owners in deterministic order.
    ///
    /// Within each rank, sphere points are accumulated in fixed order (increasing `AtomId` and
    /// sorted sphere-point order); across ranks, received blocks are added in strictly increasing
    /// source-rank order `0..P`.
    ///
    /// # Errors
    ///
    /// Same as [`Self::gather`], plus [`GridError::BufferLengthMismatch`] if
    /// `sphere_values.len() != self.n_sphere_points()`.
    pub fn scatter_add_into<C: Comm>(
        &self,
        comm: &C,
        sphere_values: &[f64],
        field: &mut RealField,
        spin: Spin,
    ) -> Result<(), GridError> {
        self.validate_field_and_comm(comm, field, spin)?;
        if sphere_values.len() != self.n_sphere_points {
            return Err(GridError::BufferLengthMismatch {
                context: "SpherePlan::scatter_add_into",
                expected: self.n_sphere_points,
                actual: sphere_values.len(),
            });
        }

        // Local deterministic reduction per unique requested GridIndex.
        let mut unique_buf = vec![0.0f64; self.n_unique_requested];
        for (&u, &val) in self.sphere_to_unique.iter().zip(sphere_values) {
            unique_buf[u] += val;
        }

        // Reverse direction of the same alltoallv plan.
        let mut recv_buf = vec![0.0f64; self.grid_send_local_offsets.len()];
        comm.alltoallv(
            &unique_buf,
            &self.sphere_recv_counts,
            &mut recv_buf,
            &self.grid_send_counts,
        );

        // `alltoallv` packs blocks by strictly increasing source rank 0..P.
        let grid_slice = field.spin_slice_mut(spin);
        for (&off, &val) in self.grid_send_local_offsets.iter().zip(&recv_buf) {
            grid_slice[off] += val;
        }
        Ok(())
    }

    /// Convenience wrapper that allocates a zero-initialized single-spin [`RealField`] and applies
    /// [`Self::scatter_add_into`].
    ///
    /// # Errors
    ///
    /// Any error of [`RealField::zeros`] or [`Self::scatter_add_into`].
    pub fn scatter_add<C: Comm>(
        &self,
        comm: &C,
        spec: Arc<crate::spec::GridSpec>,
        sphere_values: &[f64],
    ) -> Result<RealField, GridError> {
        let mut field = RealField::zeros(spec, Arc::clone(&self.grid_partition), self.rank, 1)?;
        self.scatter_add_into(comm, sphere_values, &mut field, Spin::new(0))?;
        Ok(field)
    }

    pub(crate) fn validate_field_and_comm<C: Comm>(
        &self,
        comm: &C,
        field: &RealField,
        spin: Spin,
    ) -> Result<(), GridError> {
        check_comm(comm, self.rank, self.grid_partition.n_ranks())?;
        check_spin(spin, field.n_spin())?;
        if field.rank() != self.rank || field.partition() != &self.grid_partition {
            return Err(GridError::GridMismatch {
                detail: "RealField partition or rank does not match SpherePlan".to_string(),
            });
        }
        Ok(())
    }
}

/// Width-1 padded local grid buffer populated by [`HaloPlan`] (`data-structures.md` §6.2,
/// `grid-poisson-xc.md` §4.5).
///
/// For a non-empty local pencil of shape `[l0, l1, l2]`, stores a row-major buffer of shape
/// `[l0 + 2, l1 + 2, l2 + 2]`, where owned interior point `[li0, li1, li2]` lives at
/// `[li0 + 1, li1 + 1, li2 + 1]` and all 26 face, edge, and corner neighbors (`offset in -1..=1`)
/// sit at `[li0 + 1 + o0, li1 + 1 + o1, li2 + 1 + o2]`. For an empty rank, `padded_shape` is
/// `[0, 0, 0]` and `data` is empty.
#[derive(Clone, PartialEq)]
pub struct HaloBuffer {
    local_shape: [usize; 3],
    padded_shape: [usize; 3],
    data: Vec<f64>,
}

impl fmt::Debug for HaloBuffer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HaloBuffer")
            .field("local_shape", &self.local_shape)
            .field("padded_shape", &self.padded_shape)
            .field("data_len", &self.data.len())
            .finish()
    }
}

impl HaloBuffer {
    /// Allocates a zero-filled [`HaloBuffer`] matching `plan`.
    pub fn zeros(plan: &HaloPlan) -> Self {
        let p = plan.padded_shape;
        Self {
            local_shape: plan.local_shape,
            padded_shape: p,
            data: vec![0.0; p[0] * p[1] * p[2]],
        }
    }

    /// Owned interior shape `[l0, l1, l2]`.
    pub fn local_shape(&self) -> [usize; 3] {
        self.local_shape
    }

    /// Padded buffer shape (`[l0 + 2, l1 + 2, l2 + 2]`, or `[0, 0, 0]` on an empty rank).
    pub fn padded_shape(&self) -> [usize; 3] {
        self.padded_shape
    }

    /// Backing row-major padded slice.
    pub fn raw_data(&self) -> &[f64] {
        &self.data
    }

    /// Reads padded coordinates `[p0, p1, p2]`.
    ///
    /// # Panics
    ///
    /// If any `p_d >= self.padded_shape()[d]`.
    #[inline]
    pub fn get_padded(&self, p0: usize, p1: usize, p2: usize) -> f64 {
        let [s0, s1, s2] = self.padded_shape;
        debug_assert!(p0 < s0 && p1 < s1 && p2 < s2);
        self.data[(p0 * s1 + p1) * s2 + p2]
    }

    /// Reads the periodic neighbor at `offset` (`each component in -1..=1`) relative to owned
    /// interior point `local_coords = [li0, li1, li2]`.
    ///
    /// # Panics
    ///
    /// If `local_coords` is out of range for `local_shape()` or any `offset[d]` is outside
    /// `-1..=1`.
    #[inline]
    pub fn neighbor(&self, local_coords: [usize; 3], offset: [isize; 3]) -> f64 {
        assert!(
            local_coords[0] < self.local_shape[0]
                && local_coords[1] < self.local_shape[1]
                && local_coords[2] < self.local_shape[2],
            "local_coords {local_coords:?} out of bounds for local_shape {:?}",
            self.local_shape
        );
        assert!(
            offset.iter().all(|&o| (-1..=1).contains(&o)),
            "halo offset {offset:?} must be within -1..=1"
        );
        let p0 = (local_coords[0] as isize + 1 + offset[0]) as usize;
        let p1 = (local_coords[1] as isize + 1 + offset[1]) as usize;
        let p2 = (local_coords[2] as isize + 1 + offset[2]) as usize;
        self.get_padded(p0, p1, p2)
    }

    /// Extracts the 27-point stencil around `local_coords` in row-major `(j, k, l) in {-1, 0, 1}^3`
    /// order (`grid-poisson-xc.md` §4.5).
    ///
    /// # Panics
    ///
    /// If `local_coords` is out of range for `local_shape()`.
    pub fn stencil_27(&self, local_coords: [usize; 3]) -> [f64; 27] {
        let mut out = [0.0f64; 27];
        let mut idx = 0usize;
        for j in -1..=1 {
            for k in -1..=1 {
                for l in -1..=1 {
                    out[idx] = self.neighbor(local_coords, [j, k, l]);
                    idx += 1;
                }
            }
        }
        out
    }
}

/// Precomputed width-1 periodic halo exchange plan including face, edge, and corner points
/// (`data-structures.md` §6.2, `grid-poisson-xc.md` §4.5).
///
/// Built once per grid partition and reused across every pass and spin channel of the GGA
/// gradient/divergence evaluation (default Voronoi rule or 27-point comparison option). Boundary points owned by this rank itself (for example
/// periodic wrapping along the local `i_3` axis or single-rank runs) are satisfied by direct local
/// copies with zero communication.
#[derive(Clone, PartialEq, Eq)]
pub struct HaloPlan {
    grid_partition: Arc<GridPartition>,
    rank: usize,
    local_shape: [usize; 3],
    padded_shape: [usize; 3],
    /// Local boundary copies `(src_local_offset, dst_padded_offset)` for wrapped points owned by
    /// this rank.
    local_copies: Vec<(usize, usize)>,
    /// Counts sent to each peer rank during `alltoallv`.
    send_counts: Vec<usize>,
    /// Local grid offsets packed by destination peer rank.
    send_local_offsets: Vec<usize>,
    /// Counts received from each peer rank during `alltoallv`.
    recv_counts: Vec<usize>,
    /// Total unique remote halo values received by this rank.
    n_remote_unique: usize,
    /// Unpack map `(unique_recv_slot, dst_padded_offset)` for remote halo boundary points.
    remote_unpack: Vec<(usize, usize)>,
}

impl fmt::Debug for HaloPlan {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HaloPlan")
            .field("rank", &self.rank)
            .field("n_ranks", &self.grid_partition.n_ranks())
            .field("local_shape", &self.local_shape)
            .field("padded_shape", &self.padded_shape)
            .field("n_local_copies", &self.local_copies.len())
            .field("n_remote_unique", &self.n_remote_unique)
            .field("send_total", &self.send_local_offsets.len())
            .finish()
    }
}

impl HaloPlan {
    /// Builds a width-1 periodic [`HaloPlan`] (including all face, edge, and corner points)
    /// collectively across `comm` (`data-structures.md` §6.2).
    ///
    /// # Errors
    ///
    /// [`GridError::CommMismatch`] if `comm.size() != grid_partition.n_ranks()`.
    pub fn build<C: Comm>(comm: &C, grid_partition: Arc<GridPartition>) -> Result<Self, GridError> {
        let rank = comm.rank();
        let n_ranks = comm.size();
        if grid_partition.n_ranks() != n_ranks {
            return Err(GridError::CommMismatch {
                detail: format!(
                    "comm.size() ({n_ranks}) != GridPartition n_ranks ({})",
                    grid_partition.n_ranks()
                ),
            });
        }

        let divs = grid_partition.divisions();
        let ranges = grid_partition.local_ranges(rank);
        let local_shape = grid_partition.local_shape(rank);
        let is_empty = grid_partition.local_len(rank) == 0;
        let padded_shape = if is_empty {
            [0, 0, 0]
        } else {
            [local_shape[0] + 2, local_shape[1] + 2, local_shape[2] + 2]
        };

        let mut local_copies = Vec::new();
        let mut remote_requests: Vec<(usize, usize, usize)> = Vec::new(); // (owner, g_raw, dst_padded_off)
        let mut by_owner: Vec<Vec<usize>> = vec![Vec::new(); n_ranks];

        if !is_empty {
            let [s0, s1, s2] = padded_shape;
            let [n0, n1, n2] = divs;
            for p0 in 0..s0 {
                let is_b0 = p0 == 0 || p0 == s0 - 1;
                let g0 =
                    (ranges[0].start as isize + p0 as isize - 1).rem_euclid(n0 as isize) as usize;
                for p1 in 0..s1 {
                    let is_b1 = p1 == 0 || p1 == s1 - 1;
                    let g1 = (ranges[1].start as isize + p1 as isize - 1).rem_euclid(n1 as isize)
                        as usize;
                    for p2 in 0..s2 {
                        let is_b2 = p2 == 0 || p2 == s2 - 1;
                        if !(is_b0 || is_b1 || is_b2) {
                            continue;
                        }
                        let g2 = (ranges[2].start as isize + p2 as isize - 1)
                            .rem_euclid(n2 as isize) as usize;
                        let dst_off = (p0 * s1 + p1) * s2 + p2;
                        let owner = grid_partition.owner_coords([g0, g1, g2]);
                        if owner == rank {
                            let src_off = grid_partition
                                .local_offset(rank, [g0, g1, g2])
                                .expect("owner == rank guarantees local_offset is Some");
                            local_copies.push((src_off, dst_off));
                        } else {
                            let g_raw = (g0 * n1 + g1) * n2 + g2;
                            by_owner[owner].push(g_raw);
                            remote_requests.push((owner, g_raw, dst_off));
                        }
                    }
                }
            }
        }

        let mut recv_counts = vec![0usize; n_ranks];
        let mut owner_displs = vec![0usize; n_ranks];
        let mut req_indices = Vec::new();
        for owner in 0..n_ranks {
            let list = &mut by_owner[owner];
            list.sort_unstable();
            list.dedup();
            owner_displs[owner] = req_indices.len();
            recv_counts[owner] = list.len();
            req_indices.extend_from_slice(list);
        }
        let n_remote_unique = req_indices.len();

        let mut remote_unpack = Vec::with_capacity(remote_requests.len());
        for (owner, g_raw, dst_off) in remote_requests {
            let pos = by_owner[owner]
                .binary_search(&g_raw)
                .expect("halo index was inserted into owner list");
            remote_unpack.push((owner_displs[owner] + pos, dst_off));
        }

        let send_counts = comm.alltoall_counts(&recv_counts);
        let total_send: usize = send_counts.iter().sum();
        let mut send_grid_indices = vec![0usize; total_send];
        comm.alltoallv(
            &req_indices,
            &recv_counts,
            &mut send_grid_indices,
            &send_counts,
        );

        let mut send_local_offsets = Vec::with_capacity(total_send);
        for g_raw in send_grid_indices {
            let off = grid_partition
                .local_offset_of(rank, GridIndex::new(g_raw))
                .expect("requested halo GridIndex must belong to this rank");
            send_local_offsets.push(off);
        }

        Ok(Self {
            grid_partition,
            rank,
            local_shape,
            padded_shape,
            local_copies,
            send_counts,
            send_local_offsets,
            recv_counts,
            n_remote_unique,
            remote_unpack,
        })
    }

    /// Shared grid partition.
    pub fn grid_partition(&self) -> &Arc<GridPartition> {
        &self.grid_partition
    }

    /// Owning rank.
    pub fn rank(&self) -> usize {
        self.rank
    }

    /// Padded halo buffer shape (`[l0 + 2, l1 + 2, l2 + 2]`, or `[0, 0, 0]` on an empty rank).
    pub fn padded_shape(&self) -> [usize; 3] {
        self.padded_shape
    }

    /// Number of boundary points satisfied via local periodic copies.
    pub fn n_local_copies(&self) -> usize {
        self.local_copies.len()
    }

    /// Per-peer counts sent during halo exchange.
    pub fn send_counts(&self) -> &[usize] {
        &self.send_counts
    }

    /// Per-peer counts received during halo exchange.
    pub fn recv_counts(&self) -> &[usize] {
        &self.recv_counts
    }

    /// Exchanges the width-1 halo for `spin` and returns a freshly populated [`HaloBuffer`].
    ///
    /// # Errors
    ///
    /// * [`GridError::CommMismatch`] if `comm` disagrees with this plan or `field`.
    /// * [`GridError::GridMismatch`] if `field` has a different partition or rank.
    /// * [`GridError::SpinOutOfRange`] if `spin.index() >= field.n_spin()`.
    pub fn exchange<C: Comm>(
        &self,
        comm: &C,
        field: &RealField,
        spin: Spin,
    ) -> Result<HaloBuffer, GridError> {
        let mut buf = HaloBuffer::zeros(self);
        self.exchange_into(comm, field, spin, &mut buf)?;
        Ok(buf)
    }

    /// Exchanges the width-1 halo for `spin`, overwriting caller-provided `out` without reading it.
    ///
    /// # Errors
    ///
    /// Same as [`Self::exchange`], plus [`GridError::GridMismatch`] if `out` was not allocated for
    /// this plan's shape.
    pub fn exchange_into<C: Comm>(
        &self,
        comm: &C,
        field: &RealField,
        spin: Spin,
        out: &mut HaloBuffer,
    ) -> Result<(), GridError> {
        check_comm(comm, self.rank, self.grid_partition.n_ranks())?;
        check_spin(spin, field.n_spin())?;
        if field.rank() != self.rank || field.partition() != &self.grid_partition {
            return Err(GridError::GridMismatch {
                detail: "RealField partition or rank does not match HaloPlan".to_string(),
            });
        }
        if out.padded_shape != self.padded_shape || out.local_shape != self.local_shape {
            return Err(GridError::GridMismatch {
                detail: format!(
                    "HaloBuffer shape {:?} does not match HaloPlan padded_shape {:?}",
                    out.padded_shape, self.padded_shape
                ),
            });
        }

        let src = field.spin_slice(spin);

        // 1. Copy interior owned values.
        let [l0, l1, l2] = self.local_shape;
        let [_, s1, s2] = self.padded_shape;
        if l0 > 0 && l1 > 0 && l2 > 0 {
            for i0 in 0..l0 {
                for i1 in 0..l1 {
                    let src_start = (i0 * l1 + i1) * l2;
                    let dst_start = ((i0 + 1) * s1 + (i1 + 1)) * s2 + 1;
                    out.data[dst_start..dst_start + l2]
                        .copy_from_slice(&src[src_start..src_start + l2]);
                }
            }
        }

        // 2. Local periodic boundary copies.
        for &(src_off, dst_off) in &self.local_copies {
            out.data[dst_off] = src[src_off];
        }

        // 3. Remote boundary exchange via alltoallv.
        let mut send_buf = Vec::with_capacity(self.send_local_offsets.len());
        for &off in &self.send_local_offsets {
            send_buf.push(src[off]);
        }
        let mut recv_buf = vec![0.0f64; self.n_remote_unique];
        comm.alltoallv(
            &send_buf,
            &self.send_counts,
            &mut recv_buf,
            &self.recv_counts,
        );
        for &(slot, dst_off) in &self.remote_unpack {
            out.data[dst_off] = recv_buf[slot];
        }
        Ok(())
    }
}
