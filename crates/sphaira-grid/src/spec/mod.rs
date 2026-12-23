//! Replicated real-space grid specification (`grid-poisson-xc.md` §1, `data-structures.md` §3–§4).
//!
//! Implements division-number selection (`2^p 3^q 5^r 7^s` nearest on a logarithmic scale),
//! fixed division numbers (`scf.Ngrid`), default and fixed grid origins (`scf.fixed.grid`),
//! automatic rectangular cluster boxes, and row-major `GridIndex` conversions.

use std::f64::consts::{PI, TAU};

use sphaira_comm::{AtomId, GridIndex, SpeciesId};
use sphaira_structure::{FrozenSettings, Structure};

use crate::error::GridError;

#[cfg(test)]
mod tests;

/// Default `scf.energycutoff` in Rydberg (`grid-poisson-xc.md` §1.2).
pub const DEFAULT_ENERGY_CUTOFF_RY: f64 = 220.0;

/// Returns `true` iff `n >= 1` is of the form `2^p 3^q 5^r 7^s` with `p, q, r, s >= 0`
/// (`grid-poisson-xc.md` §1.2–§1.3).
///
/// # Examples
///
/// ```
/// use sphaira_grid::is_smooth_2357;
///
/// assert!(is_smooth_2357(1));
/// assert!(is_smooth_2357(40));
/// assert!(is_smooth_2357(63));
/// assert!(!is_smooth_2357(0));
/// assert!(!is_smooth_2357(11));
/// assert!(!is_smooth_2357(52));
/// ```
pub const fn is_smooth_2357(mut n: usize) -> bool {
    if n == 0 {
        return false;
    }
    while n.is_multiple_of(2) {
        n /= 2;
    }
    while n.is_multiple_of(3) {
        n /= 3;
    }
    while n.is_multiple_of(5) {
        n /= 5;
    }
    while n.is_multiple_of(7) {
        n /= 7;
    }
    n == 1
}

/// Finds the integer `N = 2^p 3^q 5^r 7^s` (`p, q, r, s >= 0`) minimizing `|ln N - ln target|`
/// (`grid-poisson-xc.md` §1.2).
///
/// # Errors
///
/// [`GridError::InvalidSmoothTarget`] if `target` is non-finite, `<= 0.0`, or too large to fit
/// in `usize`.
///
/// # Examples
///
/// ```
/// use sphaira_grid::nearest_smooth_2357;
///
/// assert_eq!(nearest_smooth_2357(38.9848).unwrap(), 40);
/// assert_eq!(nearest_smooth_2357(14.7194).unwrap(), 15);
/// ```
pub fn nearest_smooth_2357(target: f64) -> Result<usize, GridError> {
    if !target.is_finite() || target <= 0.0 {
        return Err(GridError::InvalidSmoothTarget {
            detail: format!("target {target} must be finite and positive"),
        });
    }
    if target <= 1.0 {
        return Ok(1);
    }
    let upper_f = (2.0 * target).ceil();
    if !upper_f.is_finite() || upper_f > (usize::MAX as f64) {
        return Err(GridError::InvalidSmoothTarget {
            detail: format!("target {target} exceeds representable usize range"),
        });
    }
    // Powers of 2 bracket `target` within a factor of 2, so the global minimizer of
    // `|ln N - ln target|` is guaranteed to lie in `1..=ceil(2 * target)`.
    let upper = (upper_f as u128).min(usize::MAX as u128);
    let ln_target = target.ln();

    let mut best_n = 1u128;
    let mut best_err = f64::INFINITY;

    let mut p2 = 1u128;
    while p2 <= upper {
        let mut p23 = p2;
        while p23 <= upper {
            let mut p235 = p23;
            while p235 <= upper {
                let mut n = p235;
                while n <= upper {
                    let err = ((n as f64).ln() - ln_target).abs();
                    if err < best_err || (err == best_err && n < best_n) {
                        best_err = err;
                        best_n = n;
                    }
                    match n.checked_mul(7) {
                        Some(next) if next <= upper => n = next,
                        _ => break,
                    }
                }
                match p235.checked_mul(5) {
                    Some(next) if next <= upper => p235 = next,
                    _ => break,
                }
            }
            match p23.checked_mul(3) {
                Some(next) if next <= upper => p23 = next,
                _ => break,
            }
        }
        match p2.checked_mul(2) {
            Some(next) if next <= upper => p2 = next,
            _ => break,
        }
    }

    usize::try_from(best_n).map_err(|_| GridError::InvalidSmoothTarget {
        detail: format!("smooth division {best_n} exceeds usize::MAX"),
    })
}

/// Finds the smallest integer `N = 2^p 3^q 5^r 7^s` (`p, q, r, s >= 0`) with `N >= min_n`
/// (`grid-poisson-xc.md` §1.5).
///
/// # Errors
///
/// [`GridError::InvalidSmoothTarget`] if the smallest smooth integer `>= min_n` exceeds
/// `usize::MAX`.
///
/// # Examples
///
/// ```
/// use sphaira_grid::smallest_smooth_2357_at_least;
///
/// assert_eq!(smallest_smooth_2357_at_least(52).unwrap(), 54);
/// assert_eq!(smallest_smooth_2357_at_least(62).unwrap(), 63);
/// ```
pub fn smallest_smooth_2357_at_least(min_n: usize) -> Result<usize, GridError> {
    if min_n <= 1 {
        return Ok(1);
    }
    let min_u = min_n as u128;
    // The next power of two >= min_n is always smooth and <= 2 * min_n.
    let upper =
        min_u
            .checked_next_power_of_two()
            .ok_or_else(|| GridError::InvalidSmoothTarget {
                detail: format!("minimum {min_n} exceeds representable smooth integer range"),
            })?;
    let mut best = upper;

    let mut p2 = 1u128;
    while p2 <= upper {
        let mut p23 = p2;
        while p23 <= upper {
            let mut p235 = p23;
            while p235 <= upper {
                let mut n = p235;
                while n <= upper {
                    if n >= min_u && n < best {
                        best = n;
                    }
                    match n.checked_mul(7) {
                        Some(next) if next <= upper => n = next,
                        _ => break,
                    }
                }
                match p235.checked_mul(5) {
                    Some(next) if next <= upper => p235 = next,
                    _ => break,
                }
            }
            match p23.checked_mul(3) {
                Some(next) if next <= upper => p23 = next,
                _ => break,
            }
        }
        match p2.checked_mul(2) {
            Some(next) if next <= upper => p2 = next,
            _ => break,
        }
    }

    usize::try_from(best).map_err(|_| GridError::InvalidSmoothTarget {
        detail: format!("smooth division {best} exceeds usize::MAX"),
    })
}

/// Replicated real-space grid specification (`grid-poisson-xc.md` §1, `data-structures.md` §3–§4).
///
/// Divides each unit-cell lattice vector `a_i` into `N_i` equal intervals `h_i = a_i / N_i`.
/// Grid points are indexed in row-major order `(i_1, i_2, i_3)` with `i_d in 0..N_d`
/// (`GridIndex = (i_1 * N_2 + i_2) * N_3 + i_3`) and sit at
/// `r_n = O + n_1 h_1 + n_2 h_2 + n_3 h_3`.
///
/// # Examples
///
/// ```
/// use sphaira_comm::SpeciesId;
/// use sphaira_grid::GridSpec;
/// use sphaira_structure::Structure;
///
/// let lattice = [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]];
/// let s = Structure::new(
///     lattice,
///     vec![[0.0, 0.0, 0.0]],
///     vec![SpeciesId::new(0)],
///     vec![[0.5, 0.5]],
/// )
/// .unwrap();
/// let grid = GridSpec::from_energy_cutoff(&s, 150.0, None).unwrap();
/// assert_eq!(grid.divisions(), [40, 40, 40]);
/// assert!((grid.actual_cutoffs_ry()[0] - 157.91367041742973).abs() < 1e-10);
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct GridSpec {
    divisions: [usize; 3],
    n_points: usize,
    lattice: [[f64; 3]; 3],
    reciprocal: [[f64; 3]; 3],
    step_vectors: [[f64; 3]; 3],
    grid_reciprocal: [[f64; 3]; 3],
    volume: f64,
    voxel_volume: f64,
    origin: [f64; 3],
    actual_cutoffs_ry: [f64; 3],
}

impl GridSpec {
    /// Builds a [`GridSpec`] from `structure` and `energy_cutoff_ry` (`scf.energycutoff`, Ry)
    /// (`grid-poisson-xc.md` §1.1–§1.2, §1.4).
    ///
    /// Each division number `N_i` is the integer `2^p 3^q 5^r 7^s` nearest on a logarithmic scale
    /// to `N_i^* = 2 sqrt(E) / ||b_i||`. If `fixed_origin` is `None`, the default centroid origin
    /// of §1.4 is computed from `structure`.
    ///
    /// # Errors
    ///
    /// * [`GridError::InvalidEnergyCutoff`] if `energy_cutoff_ry` is non-finite or `<= 0.0`.
    /// * [`GridError::NonFiniteOrigin`] if `fixed_origin` has a non-finite entry.
    /// * [`GridError::EmptyStructure`] if `fixed_origin` is `None` and `structure` has zero atoms.
    /// * [`GridError::InvalidDivisions`] / [`GridError::InvalidSmoothTarget`] on overflow.
    pub fn from_energy_cutoff(
        structure: &Structure,
        energy_cutoff_ry: f64,
        fixed_origin: Option<[f64; 3]>,
    ) -> Result<Self, GridError> {
        validate_energy_cutoff(energy_cutoff_ry)?;
        let recip = structure.reciprocal_lattice();
        let two_sqrt_e = 2.0 * energy_cutoff_ry.sqrt();
        let mut divisions = [0usize; 3];
        for i in 0..3 {
            let b_norm = vec_norm(recip[i]);
            let target = two_sqrt_e / b_norm;
            divisions[i] = nearest_smooth_2357(target)?;
        }
        Self::from_divisions(structure, divisions, fixed_origin)
    }

    /// Builds a [`GridSpec`] with explicit fixed division numbers `scf.Ngrid`
    /// (`grid-poisson-xc.md` §1.3–§1.4).
    ///
    /// Every entry of `divisions` must be a positive integer of the form `2^p 3^q 5^r 7^s`.
    ///
    /// # Errors
    ///
    /// * [`GridError::InvalidDivisions`] if any entry is 0, not `2^p 3^q 5^r 7^s`, or `N1*N2*N3`
    ///   overflows `usize`.
    /// * [`GridError::NonFiniteOrigin`] if `fixed_origin` has a non-finite entry.
    /// * [`GridError::EmptyStructure`] if `fixed_origin` is `None` and `structure` has zero atoms.
    pub fn from_divisions(
        structure: &Structure,
        divisions: [usize; 3],
        fixed_origin: Option<[f64; 3]>,
    ) -> Result<Self, GridError> {
        for (axis, &n) in divisions.iter().enumerate() {
            if !is_smooth_2357(n) {
                return Err(GridError::InvalidDivisions {
                    divisions,
                    detail: format!("axis {axis} division {n} is not of the form 2^p 3^q 5^r 7^s"),
                });
            }
        }
        let n_points = divisions[0]
            .checked_mul(divisions[1])
            .and_then(|v| v.checked_mul(divisions[2]))
            .ok_or_else(|| GridError::InvalidDivisions {
                divisions,
                detail: "total grid point count N1 * N2 * N3 overflowed usize".to_string(),
            })?;

        let origin = match fixed_origin {
            Some(o) => {
                if !o.iter().all(|x| x.is_finite()) {
                    return Err(GridError::NonFiniteOrigin { origin: o });
                }
                o
            }
            None => {
                if structure.n_atoms() == 0 {
                    return Err(GridError::EmptyStructure);
                }
                FrozenSettings::default_grid_origin(structure, divisions)?
            }
        };

        let lattice = *structure.lattice();
        let reciprocal = *structure.reciprocal_lattice();
        let mut step_vectors = [[0.0; 3]; 3];
        let mut grid_reciprocal = [[0.0; 3]; 3];
        let mut actual_cutoffs_ry = [0.0; 3];
        for i in 0..3 {
            let nf = divisions[i] as f64;
            let inv_n = 1.0 / nf;
            for d in 0..3 {
                step_vectors[i][d] = lattice[i][d] * inv_n;
                grid_reciprocal[i][d] = reciprocal[i][d] * nf;
            }
            let half_g = 0.5 * vec_norm(grid_reciprocal[i]);
            actual_cutoffs_ry[i] = half_g * half_g;
        }
        let volume = structure.volume();
        let voxel_volume = volume / (n_points as f64);

        Ok(Self {
            divisions,
            n_points,
            lattice,
            reciprocal,
            step_vectors,
            grid_reciprocal,
            volume,
            voxel_volume,
            origin,
            actual_cutoffs_ry,
        })
    }

    /// Builds a [`GridSpec`] honoring any frozen division numbers and/or frozen grid origin stored
    /// in `frozen` (`data-structures.md` §4, `grid-poisson-xc.md` §1.3–§1.4).
    ///
    /// When `frozen.grid_divisions()` is `Some(divs)`, those division numbers are kept fixed and
    /// `energy_cutoff_ry` is ignored. When `frozen.grid_origin()` is `Some(origin)`, that origin
    /// is kept fixed instead of recomputing the centroid of `structure`.
    ///
    /// # Errors
    ///
    /// Same failure conditions as [`Self::from_divisions`] / [`Self::from_energy_cutoff`].
    pub fn from_frozen(
        structure: &Structure,
        frozen: &FrozenSettings,
        energy_cutoff_ry: f64,
    ) -> Result<Self, GridError> {
        let fixed_origin = frozen.grid_origin();
        match frozen.grid_divisions() {
            Some(divs) => Self::from_divisions(structure, divs, fixed_origin),
            None => Self::from_energy_cutoff(structure, energy_cutoff_ry, fixed_origin),
        }
    }

    /// Computes the automatic rectangular lattice and smooth division numbers for an isolated
    /// cluster (`grid-poisson-xc.md` §1.5).
    ///
    /// 1. Extent `min_I (R_{Iα} - r_{c,I})` to `max_I (R_{Iα} + r_{c,I})` per Cartesian axis `α`.
    /// 2. `L_α = 1.10 * (max_α - min_α)`.
    /// 3. `h = π / sqrt(E + 0.001)`; smallest smooth `j = 2^p 3^q 5^r 7^s` with `j >= floor(L_α/h)`
    ///    and `j * h >= L_α`; edge length `= j * h`.
    ///
    /// # Errors
    ///
    /// * [`GridError::EmptyStructure`] if `positions` is empty.
    /// * [`GridError::InvalidParameter`] if `cutoffs.len() != positions.len()` or any position is
    ///   non-finite.
    /// * [`GridError::InvalidCutoffRadius`] if any cutoff is negative or non-finite, or if an axis
    ///   extent is non-positive.
    /// * [`GridError::InvalidEnergyCutoff`] if `energy_cutoff_ry` is non-finite or `<= 0.0`.
    pub fn cluster_box(
        positions: &[[f64; 3]],
        cutoffs: &[f64],
        energy_cutoff_ry: f64,
    ) -> Result<([[f64; 3]; 3], [usize; 3]), GridError> {
        validate_energy_cutoff(energy_cutoff_ry)?;
        if positions.is_empty() {
            return Err(GridError::EmptyStructure);
        }
        if cutoffs.len() != positions.len() {
            return Err(GridError::InvalidParameter {
                detail: format!(
                    "cutoffs length ({}) does not match positions length ({})",
                    cutoffs.len(),
                    positions.len()
                ),
            });
        }
        let mut min_c = [f64::INFINITY; 3];
        let mut max_c = [f64::NEG_INFINITY; 3];
        for (i, (&pos, &rc)) in positions.iter().zip(cutoffs).enumerate() {
            if !pos.iter().all(|x| x.is_finite()) {
                return Err(GridError::InvalidParameter {
                    detail: format!("atom {i} has non-finite position {pos:?}"),
                });
            }
            if !rc.is_finite() || rc < 0.0 {
                return Err(GridError::InvalidCutoffRadius {
                    atom: AtomId::new(i),
                    radius: rc,
                });
            }
            for d in 0..3 {
                min_c[d] = min_c[d].min(pos[d] - rc);
                max_c[d] = max_c[d].max(pos[d] + rc);
            }
        }

        let h = PI / (energy_cutoff_ry + 0.001).sqrt();
        let mut lattice = [[0.0; 3]; 3];
        let mut divisions = [0usize; 3];
        for d in 0..3 {
            let extent = max_c[d] - min_c[d];
            if !extent.is_finite() || extent <= 0.0 {
                return Err(GridError::InvalidParameter {
                    detail: format!(
                        "cluster extent along axis {d} is non-positive ({extent}); ensure positive PAO cutoff radii"
                    ),
                });
            }
            let target_len = 1.10 * extent;
            let floor_ratio = (target_len / h).floor();
            if !floor_ratio.is_finite() || floor_ratio < 0.0 || floor_ratio > (usize::MAX as f64) {
                return Err(GridError::InvalidSmoothTarget {
                    detail: format!("cluster box division target overflow on axis {d}"),
                });
            }
            let mut candidate_min = (floor_ratio as usize).max(1);
            // Step 3 of grid-poisson-xc.md §1.5: smallest smooth j >= floor(L/h) with j * h >= L.
            let j = loop {
                let cand = smallest_smooth_2357_at_least(candidate_min)?;
                if (cand as f64) * h >= target_len {
                    break cand;
                }
                candidate_min =
                    cand.checked_add(1)
                        .ok_or_else(|| GridError::InvalidSmoothTarget {
                            detail: format!("cluster box division overflow on axis {d}"),
                        })?;
            };
            divisions[d] = j;
            lattice[d][d] = (j as f64) * h;
        }
        Ok((lattice, divisions))
    }

    /// Builds both the cluster [`Structure`] (with the automatic rectangular box) and its
    /// [`GridSpec`] (`grid-poisson-xc.md` §1.4–§1.5).
    ///
    /// # Errors
    ///
    /// Any error of [`Self::cluster_box`], [`Structure::new`], or [`Self::from_divisions`].
    pub fn for_cluster(
        positions: Vec<[f64; 3]>,
        species: Vec<SpeciesId>,
        init_electrons: Vec<[f64; 2]>,
        cutoffs: &[f64],
        energy_cutoff_ry: f64,
        fixed_origin: Option<[f64; 3]>,
    ) -> Result<(Structure, Self), GridError> {
        let (lattice, divisions) = Self::cluster_box(&positions, cutoffs, energy_cutoff_ry)?;
        let structure = Structure::new(lattice, positions, species, init_electrons)?;
        let grid = Self::from_divisions(&structure, divisions, fixed_origin)?;
        Ok((structure, grid))
    }

    /// Division numbers `[N_1, N_2, N_3]`.
    pub fn divisions(&self) -> [usize; 3] {
        self.divisions
    }

    /// Total number of grid points `N_1 * N_2 * N_3`.
    pub fn n_points(&self) -> usize {
        self.n_points
    }

    /// Unit-cell lattice vectors `[a_1, a_2, a_3]` in bohr.
    pub fn lattice(&self) -> &[[f64; 3]; 3] {
        &self.lattice
    }

    /// Unit-cell reciprocal lattice vectors `[b_1, b_2, b_3]` (`a_i · b_j = 2π δ_{ij}`, bohr^-1).
    pub fn reciprocal_lattice(&self) -> &[[f64; 3]; 3] {
        &self.reciprocal
    }

    /// Grid step vectors `h_i = a_i / N_i` in bohr (`grid-poisson-xc.md` §1.1).
    pub fn step_vectors(&self) -> &[[f64; 3]; 3] {
        &self.step_vectors
    }

    /// Grid reciprocal vectors `g_i = N_i b_i` in bohr^-1 (`h_i · g_j = 2π δ_{ij}`, §1.1).
    pub fn grid_reciprocal_vectors(&self) -> &[[f64; 3]; 3] {
        &self.grid_reciprocal
    }

    /// Unit-cell volume `Ω` in bohr³.
    pub fn volume(&self) -> f64 {
        self.volume
    }

    /// Grid-voxel volume `ΔV = Ω / (N_1 N_2 N_3)` in bohr³ (`grid-poisson-xc.md` §1.1).
    pub fn voxel_volume(&self) -> f64 {
        self.voxel_volume
    }

    /// Grid origin `O` in bohr (`grid-poisson-xc.md` §1.4).
    pub fn origin(&self) -> [f64; 3] {
        self.origin
    }

    /// Actual per-direction energy cutoffs `E_i = (N_i ||b_i|| / 2)^2` in Ry (§1.2).
    pub fn actual_cutoffs_ry(&self) -> [f64; 3] {
        self.actual_cutoffs_ry
    }

    /// Mean actual cutoff `(E_1 + E_2 + E_3) / 3` in Ry, reported when `scf.Ngrid` fixes `N_i`
    /// (§1.3).
    pub fn mean_cutoff_ry(&self) -> f64 {
        (self.actual_cutoffs_ry[0] + self.actual_cutoffs_ry[1] + self.actual_cutoffs_ry[2]) / 3.0
    }

    /// Encodes grid coordinates `[i_1, i_2, i_3]` into a row-major [`GridIndex`]
    /// (`data-structures.md` §3).
    ///
    /// # Panics
    ///
    /// If any `coords[d] >= self.divisions()[d]`.
    pub fn linear_index(&self, coords: [usize; 3]) -> GridIndex {
        let [n0, n1, n2] = self.divisions;
        assert!(
            coords[0] < n0 && coords[1] < n1 && coords[2] < n2,
            "grid coordinates {coords:?} out of bounds for divisions {:?}",
            self.divisions
        );
        GridIndex::new((coords[0] * n1 + coords[1]) * n2 + coords[2])
    }

    /// Decodes a row-major [`GridIndex`] into `[i_1, i_2, i_3]` (`data-structures.md` §3).
    ///
    /// # Panics
    ///
    /// If `idx.index() >= self.n_points()`.
    pub fn coords_of(&self, idx: GridIndex) -> [usize; 3] {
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

    /// Wraps signed integer grid coordinates `[n_1, n_2, n_3]` periodically into
    /// `[0..N_1, 0..N_2, 0..N_3]` (`grid-poisson-xc.md` §1.1).
    pub fn wrap_coords(&self, coords: [isize; 3]) -> [usize; 3] {
        [
            coords[0].rem_euclid(self.divisions[0] as isize) as usize,
            coords[1].rem_euclid(self.divisions[1] as isize) as usize,
            coords[2].rem_euclid(self.divisions[2] as isize) as usize,
        ]
    }

    /// Cartesian position `r_n = O + n_1 h_1 + n_2 h_2 + n_3 h_3` (bohr) of grid point `coords`
    /// (`grid-poisson-xc.md` §1.1).
    ///
    /// # Panics
    ///
    /// If any `coords[d] >= self.divisions()[d]`.
    pub fn position(&self, coords: [usize; 3]) -> [f64; 3] {
        let [n0, n1, n2] = self.divisions;
        assert!(
            coords[0] < n0 && coords[1] < n1 && coords[2] < n2,
            "grid coordinates {coords:?} out of bounds for divisions {:?}",
            self.divisions
        );
        let (f0, f1, f2) = (coords[0] as f64, coords[1] as f64, coords[2] as f64);
        let [h0, h1, h2] = self.step_vectors;
        let o = self.origin;
        [
            o[0] + (f0 * h0[0] + f1 * h1[0]) + f2 * h2[0],
            o[1] + (f0 * h0[1] + f1 * h1[1]) + f2 * h2[1],
            o[2] + (f0 * h0[2] + f1 * h1[2]) + f2 * h2[2],
        ]
    }

    /// Cartesian position (bohr) of grid point `idx` (`grid-poisson-xc.md` §1.1).
    ///
    /// # Panics
    ///
    /// If `idx.index() >= self.n_points()`.
    pub fn position_of(&self, idx: GridIndex) -> [f64; 3] {
        self.position(self.coords_of(idx))
    }

    /// Converts a Cartesian vector `v` (bohr) to grid-step coordinates `u` with `v = Σ u_i h_i`.
    pub fn cartesian_to_grid_coords(&self, v: [f64; 3]) -> [f64; 3] {
        let inv_tau = 1.0 / TAU;
        [
            dot(self.grid_reciprocal[0], v) * inv_tau,
            dot(self.grid_reciprocal[1], v) * inv_tau,
            dot(self.grid_reciprocal[2], v) * inv_tau,
        ]
    }

    /// Builds the 27-point Cartesian polynomial gradient fit operator associated with this grid's
    /// step vectors `h_1, h_2, h_3` (`grid-poisson-xc.md` §4.5, `data-structures.md` §6.2).
    ///
    /// # Errors
    ///
    /// [`GridError::InvalidParameter`] if the step vectors are degenerate.
    pub fn grad_fit_27(&self) -> Result<crate::xc::GradFit27, GridError> {
        crate::xc::GradFit27::from_grid_spec(self)
    }
}

fn validate_energy_cutoff(cutoff_ry: f64) -> Result<(), GridError> {
    if !cutoff_ry.is_finite() || cutoff_ry <= 0.0 {
        return Err(GridError::InvalidEnergyCutoff { cutoff_ry });
    }
    Ok(())
}

pub(crate) fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

pub(crate) fn vec_norm(v: [f64; 3]) -> f64 {
    dot(v, v).sqrt()
}
