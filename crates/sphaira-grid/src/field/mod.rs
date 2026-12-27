//! Distributed real-space and reciprocal-space grid fields (`data-structures.md` §6.2,
//! `grid-poisson-xc.md` §3.1, `density-mixing.md` §4).
//!
//! Layout contract (`SPEC_VERSION = 34c1c3c`, `REPOSITORY_RULES.md`):
//! - Spatial storage is row-major `(i_1, i_2, i_3)` with `i_3` fastest.
//! - Spin is the leading dimension: element `(spin, li_0, li_1, li_2)` sits at
//!   `spin * local_len + (li_0 * l_1 + li_1) * l_2 + li_2`.
//! - [`RecipField`] fixes the normalized forward DFT convention `1 / (N_1 N_2 N_3)` of
//!   `grid-poisson-xc.md` §3.1; conversion to/from the unnormalized forward DFT of
//!   `density-mixing.md` §4 is explicit via [`RecipField::to_mixing_unnormalized`] and
//!   [`RecipField::from_mixing_unnormalized`] ([`MixingRecipField`]).
//! - Half-spectrum (`SpectrumKind::HalfLastAxis`) inner products weight conjugate pairs
//!   explicitly (`1.0` on self-conjugate planes `kappa_3 = 0` and even Nyquist `N_3/2`, `2.0`
//!   elsewhere).

use std::fmt;
use std::ops::Range;
use std::sync::Arc;

use num_complex::Complex;
use sphaira_comm::{Comm, Spin};

use crate::error::GridError;
use crate::partition::GridPartition;
use crate::spec::GridSpec;

#[cfg(test)]
mod tests;

/// Wavenumber integer mapping `kappa_i in 0..N_i -> k_i` (`grid-poisson-xc.md` §3.1).
///
/// Both conventions map the sole mode on a singleton axis to zero: it is constant along
/// that axis. The book's OpenMx formula instead gives `-1` for `N = 1`.
/// For `N > 1`, the default [`Self::OpenMx`] maps `kappa < N/2` to `kappa` and
/// `kappa >= N/2` to `kappa - N` (integer division). [`Self::Symmetric`] is the
/// `[Design]` option; it differs from `OpenMx` only for odd `N > 1`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum GIndexConvention {
    /// `k = 0` for `N = 1`; otherwise `k = kappa` if `kappa < N/2`, else `kappa - N`
    /// (`grid-poisson-xc.md` §3.1 `[Convention]`, except for the singleton case).
    #[default]
    OpenMx,
    /// Symmetric convention: `k = kappa` if `kappa <= (N - 1)/2`, else `kappa - N`
    /// (`grid-poisson-xc.md` §3.1 `[Design]` option).
    Symmetric,
}

impl GIndexConvention {
    /// Maps a 1D FFT index `kappa in 0..n` to its signed integer wavenumber `k`.
    ///
    /// # Panics
    ///
    /// If `n == 0` or `kappa >= n`.
    pub const fn map_index(self, kappa: usize, n: usize) -> isize {
        assert!(n > 0, "grid division n must be positive");
        assert!(kappa < n, "FFT index kappa out of range for n");
        if n == 1 {
            return 0;
        }
        let is_positive = match self {
            Self::OpenMx => kappa < n / 2,
            Self::Symmetric => kappa <= (n - 1) / 2,
        };
        if is_positive {
            kappa as isize
        } else {
            kappa as isize - n as isize
        }
    }

    /// Maps a 3D FFT index triple `kappa` to signed integer wavenumbers `[k_1, k_2, k_3]`.
    ///
    /// # Panics
    ///
    /// If any `divisions[d] == 0` or `kappa[d] >= divisions[d]`.
    pub const fn map_coords(self, kappa: [usize; 3], divisions: [usize; 3]) -> [isize; 3] {
        [
            self.map_index(kappa[0], divisions[0]),
            self.map_index(kappa[1], divisions[1]),
            self.map_index(kappa[2], divisions[2]),
        ]
    }

    /// Computes the reciprocal lattice vector `G = k_1 b_1 + k_2 b_2 + k_3 b_3` (bohr^-1) for FFT
    /// index `kappa` (`grid-poisson-xc.md` §3.1).
    ///
    /// # Panics
    ///
    /// If any `kappa[d] >= spec.divisions()[d]`.
    pub fn g_vector(self, spec: &GridSpec, kappa: [usize; 3]) -> [f64; 3] {
        let [k0, k1, k2] = self.map_coords(kappa, spec.divisions());
        let [b0, b1, b2] = *spec.reciprocal_lattice();
        let (f0, f1, f2) = (k0 as f64, k1 as f64, k2 as f64);
        [
            (f0 * b0[0] + f1 * b1[0]) + f2 * b2[0],
            (f0 * b0[1] + f1 * b1[1]) + f2 * b2[1],
            (f0 * b0[2] + f1 * b1[2]) + f2 * b2[2],
        ]
    }
}

/// Full-spectrum vs real-to-complex half-spectrum storage layout (`data-structures.md` §6.2).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SpectrumKind {
    /// Full 3D complex spectrum `[N_1, N_2, N_3]`. Every mode has conjugate weight `1.0`.
    Full,
    /// Real-to-complex half-spectrum along the fastest (last) axis: `[N_1, N_2, N_3 / 2 + 1]`.
    /// Conjugate pairs are weighted by `2.0` in inner products, and self-conjugate planes
    /// (`kappa_3 == 0` and even Nyquist `kappa_3 == N_3 / 2`) by `1.0`.
    HalfLastAxis,
}

impl SpectrumKind {
    /// Reciprocal-grid dimensions corresponding to real-grid `real_divisions`.
    pub const fn recip_divisions(self, real_divisions: [usize; 3]) -> [usize; 3] {
        match self {
            Self::Full => real_divisions,
            Self::HalfLastAxis => [
                real_divisions[0],
                real_divisions[1],
                real_divisions[2] / 2 + 1,
            ],
        }
    }

    /// Conjugate-pair multiplicity weight for a mode at last-axis index `kappa_last` when the
    /// full real grid has last-axis length `n_last` (`data-structures.md` §6.2).
    ///
    /// # Panics
    ///
    /// If `n_last == 0` or `kappa_last` is out of range for `self`.
    pub const fn conjugate_weight(self, kappa_last: usize, n_last: usize) -> f64 {
        assert!(n_last > 0, "n_last must be positive");
        match self {
            Self::Full => {
                assert!(kappa_last < n_last, "kappa_last out of range");
                1.0
            }
            Self::HalfLastAxis => {
                assert!(
                    kappa_last <= n_last / 2,
                    "kappa_last out of half-spectrum range"
                );
                if kappa_last == 0 || (n_last.is_multiple_of(2) && kappa_last == n_last / 2) {
                    1.0
                } else {
                    2.0
                }
            }
        }
    }
}

/// Distributed real-space scalar field on the grid (`data-structures.md` §6.2).
///
/// Spin is the leading axis (`n_spin` = 1 or 2); within each spin channel, owned grid points are
/// stored in row-major `(i_1, i_2, i_3)` order matching [`GridPartition::local_indices`].
///
/// # Examples
///
/// ```
/// use std::sync::Arc;
/// use sphaira_comm::{SelfComm, SpeciesId, Spin};
/// use sphaira_grid::{GridPartition, GridSpec, RealField};
/// use sphaira_structure::Structure;
///
/// let s = Structure::new(
///     [[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
///     vec![[0.0, 0.0, 0.0]],
///     vec![SpeciesId::new(0)],
///     vec![[0.5, 0.5]],
/// )
/// .unwrap();
/// let spec = Arc::new(GridSpec::from_divisions(&s, [4, 4, 4], None).unwrap());
/// let part = Arc::new(GridPartition::new(spec.divisions(), 1).unwrap());
/// let mut f = RealField::zeros(Arc::clone(&spec), Arc::clone(&part), 0, 1).unwrap();
/// f.spin_slice_mut(Spin::new(0)).fill(2.5);
/// let comm = SelfComm;
/// // Integral of constant 2.5 over volume 64 bohr^3 is 160.
/// assert!((f.integral(&comm, Spin::new(0)).unwrap() - 160.0).abs() < 1e-12);
/// ```
#[derive(Clone, PartialEq)]
pub struct RealField {
    spec: Arc<GridSpec>,
    partition: Arc<GridPartition>,
    rank: usize,
    n_spin: usize,
    data: Vec<f64>,
}

impl fmt::Debug for RealField {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RealField")
            .field("divisions", &self.spec.divisions())
            .field("rank", &self.rank)
            .field("n_ranks", &self.partition.n_ranks())
            .field("local_shape", &self.local_shape())
            .field("n_spin", &self.n_spin)
            .field("data_len", &self.data.len())
            .finish()
    }
}

impl RealField {
    /// Creates a zero-filled [`RealField`] on `rank` (`data-structures.md` §6.2).
    ///
    /// # Errors
    ///
    /// * [`GridError::InvalidSpinCount`] if `n_spin` is not `1` or `2`.
    /// * [`GridError::RankOutOfRange`] if `rank >= partition.n_ranks()`.
    /// * [`GridError::GridMismatch`] if `partition.divisions() != spec.divisions()`.
    pub fn zeros(
        spec: Arc<GridSpec>,
        partition: Arc<GridPartition>,
        rank: usize,
        n_spin: usize,
    ) -> Result<Self, GridError> {
        validate_real_layout(&spec, &partition, rank, n_spin)?;
        let len = n_spin * partition.local_len(rank);
        Ok(Self {
            spec,
            partition,
            rank,
            n_spin,
            data: vec![0.0; len],
        })
    }

    /// Wraps an existing spin-major, row-major buffer as a [`RealField`].
    ///
    /// # Errors
    ///
    /// Same as [`Self::zeros`], plus [`GridError::BufferLengthMismatch`] if
    /// `data.len() != n_spin * partition.local_len(rank)`.
    pub fn from_data(
        spec: Arc<GridSpec>,
        partition: Arc<GridPartition>,
        rank: usize,
        n_spin: usize,
        data: Vec<f64>,
    ) -> Result<Self, GridError> {
        validate_real_layout(&spec, &partition, rank, n_spin)?;
        let expected = n_spin * partition.local_len(rank);
        if data.len() != expected {
            return Err(GridError::BufferLengthMismatch {
                context: "RealField::from_data",
                expected,
                actual: data.len(),
            });
        }
        Ok(Self {
            spec,
            partition,
            rank,
            n_spin,
            data,
        })
    }

    /// Extracts `rank`'s local slice from replicated global row-major arrays (one slice of length
    /// `spec.n_points()` per spin channel).
    ///
    /// # Errors
    ///
    /// Same as [`Self::zeros`], plus [`GridError::BufferLengthMismatch`] if `full_per_spin.len()
    /// != n_spin` or any spin slice does not have length `spec.n_points()`.
    pub fn scatter_from_full(
        spec: Arc<GridSpec>,
        partition: Arc<GridPartition>,
        rank: usize,
        full_per_spin: &[&[f64]],
    ) -> Result<Self, GridError> {
        let n_spin = full_per_spin.len();
        validate_real_layout(&spec, &partition, rank, n_spin)?;
        let n_points = spec.n_points();
        for slice in full_per_spin {
            if slice.len() != n_points {
                return Err(GridError::BufferLengthMismatch {
                    context: "RealField::scatter_from_full",
                    expected: n_points,
                    actual: slice.len(),
                });
            }
        }
        let local_len = partition.local_len(rank);
        let mut data = Vec::with_capacity(n_spin * local_len);
        for slice in full_per_spin {
            for g in partition.local_indices(rank) {
                data.push(slice[g.index()]);
            }
        }
        Ok(Self {
            spec,
            partition,
            rank,
            n_spin,
            data,
        })
    }

    /// Shared grid specification.
    pub fn spec(&self) -> &Arc<GridSpec> {
        &self.spec
    }

    /// Shared grid partition.
    pub fn partition(&self) -> &Arc<GridPartition> {
        &self.partition
    }

    /// Owning rank of this local piece.
    pub fn rank(&self) -> usize {
        self.rank
    }

    /// Number of spin channels (`1` or `2`).
    pub fn n_spin(&self) -> usize {
        self.n_spin
    }

    /// Number of locally owned grid points per spin channel.
    pub fn local_len(&self) -> usize {
        self.partition.local_len(self.rank)
    }

    /// Local spatial dimensions `[l0, l1, l2]`.
    pub fn local_shape(&self) -> [usize; 3] {
        self.partition.local_shape(self.rank)
    }

    /// Half-open global coordinate ranges owned by this rank.
    pub fn local_ranges(&self) -> [Range<usize>; 3] {
        self.partition.local_ranges(self.rank)
    }

    /// Immutable slice of the local row-major grid values for `spin`.
    ///
    /// # Panics
    ///
    /// If `spin.index() >= self.n_spin()`.
    pub fn spin_slice(&self, spin: Spin) -> &[f64] {
        assert!(
            spin.index() < self.n_spin,
            "spin {} out of range for n_spin = {}",
            spin.index(),
            self.n_spin
        );
        let len = self.local_len();
        let start = spin.index() * len;
        &self.data[start..start + len]
    }

    /// Mutable slice of the local row-major grid values for `spin`.
    ///
    /// # Panics
    ///
    /// If `spin.index() >= self.n_spin()`.
    pub fn spin_slice_mut(&mut self, spin: Spin) -> &mut [f64] {
        assert!(
            spin.index() < self.n_spin,
            "spin {} out of range for n_spin = {}",
            spin.index(),
            self.n_spin
        );
        let len = self.local_len();
        let start = spin.index() * len;
        &mut self.data[start..start + len]
    }

    /// Full backing buffer in spin-major, row-major order.
    pub fn raw_data(&self) -> &[f64] {
        &self.data
    }

    /// Mutable backing buffer in spin-major, row-major order.
    pub fn raw_data_mut(&mut self) -> &mut [f64] {
        &mut self.data
    }

    /// Local-only global lookup: returns `Some(value)` if `coords` is owned by this rank, else
    /// `None`.
    ///
    /// # Panics
    ///
    /// If `spin.index() >= self.n_spin()`.
    pub fn get_global(&self, spin: Spin, coords: [usize; 3]) -> Option<f64> {
        let off = self.partition.local_offset(self.rank, coords)?;
        Some(self.spin_slice(spin)[off])
    }

    /// Zeroes all locally stored entries across all spin channels.
    pub fn fill_zero_mut(&mut self) {
        self.data.fill(0.0);
    }

    /// Multiplies all entries by `alpha` in place.
    pub fn scale_mut(&mut self, alpha: f64) {
        for v in &mut self.data {
            *v *= alpha;
        }
    }

    /// Adds `alpha * other` to `self` in place (`self += alpha * other`).
    ///
    /// # Errors
    ///
    /// [`GridError::GridMismatch`] if `self` and `other` differ in spec, partition, rank, or
    /// `n_spin`.
    pub fn axpy_mut(&mut self, alpha: f64, other: &Self) -> Result<(), GridError> {
        self.check_compatible(other)?;
        for (dst, &src) in self.data.iter_mut().zip(&other.data) {
            *dst += alpha * src;
        }
        Ok(())
    }

    /// Deterministic global sum `Σ_n f_spin(r_n)` (`data-structures.md` §7.3).
    ///
    /// Sums locally in row-major order and combines across ranks via [`Comm::allreduce_ordered`].
    ///
    /// # Errors
    ///
    /// * [`GridError::SpinOutOfRange`] if `spin.index() >= self.n_spin()`.
    /// * [`GridError::CommMismatch`] if `comm` does not match this field's rank or rank count.
    pub fn sum_ordered<C: Comm>(&self, comm: &C, spin: Spin) -> Result<f64, GridError> {
        check_spin(spin, self.n_spin)?;
        check_comm(comm, self.rank, self.partition.n_ranks())?;
        let local_sum: f64 = self.spin_slice(spin).iter().copied().sum();
        let mut total = [0.0f64];
        comm.allreduce_ordered(&[local_sum], &mut total);
        Ok(total[0])
    }

    /// Deterministic global volume integral `ΔV Σ_n f_spin(r_n)` (`grid-poisson-xc.md` §1.1,
    /// `data-structures.md` §7.3).
    ///
    /// # Errors
    ///
    /// Same as [`Self::sum_ordered`].
    pub fn integral<C: Comm>(&self, comm: &C, spin: Spin) -> Result<f64, GridError> {
        Ok(self.spec.voxel_volume() * self.sum_ordered(comm, spin)?)
    }

    /// Deterministic global inner product `Σ_spin Σ_n self(r_n) * other(r_n)`
    /// (`data-structures.md` §7.3).
    ///
    /// # Errors
    ///
    /// * [`GridError::GridMismatch`] if `self` and `other` are incompatible.
    /// * [`GridError::CommMismatch`] if `comm` does not match this field's rank or rank count.
    pub fn inner_product<C: Comm>(&self, comm: &C, other: &Self) -> Result<f64, GridError> {
        self.check_compatible(other)?;
        check_comm(comm, self.rank, self.partition.n_ranks())?;
        let mut local = 0.0f64;
        for (&a, &b) in self.data.iter().zip(&other.data) {
            local += a * b;
        }
        let mut total = [0.0f64];
        comm.allreduce_ordered(&[local], &mut total);
        Ok(total[0])
    }

    /// Gathers a full row-major global array of length `spec.n_points()` for `spin` onto every
    /// rank.
    ///
    /// Intended for tests (comparing results across `P = 1, 2, 3, 5`) and local-path drivers
    /// (`data-structures.md` §7.1).
    ///
    /// # Errors
    ///
    /// * [`GridError::SpinOutOfRange`] if `spin.index() >= self.n_spin()`.
    /// * [`GridError::CommMismatch`] if `comm` does not match this field's rank or rank count.
    pub fn gather_full<C: Comm>(&self, comm: &C, spin: Spin) -> Result<Vec<f64>, GridError> {
        check_spin(spin, self.n_spin)?;
        check_comm(comm, self.rank, self.partition.n_ranks())?;
        let p = self.partition.n_ranks();
        let counts: Vec<usize> = (0..p).map(|r| self.partition.local_len(r)).collect();
        let mut packed = vec![0.0f64; self.spec.n_points()];
        comm.allgatherv(self.spin_slice(spin), &counts, &mut packed);

        let mut full = vec![0.0f64; self.spec.n_points()];
        let mut offset = 0usize;
        for r in 0..p {
            let block = &packed[offset..offset + counts[r]];
            for (g, &val) in self.partition.local_indices(r).zip(block) {
                full[g.index()] = val;
            }
            offset += counts[r];
        }
        Ok(full)
    }

    fn check_compatible(&self, other: &Self) -> Result<(), GridError> {
        if self.spec.divisions() != other.spec.divisions() {
            return Err(GridError::GridMismatch {
                detail: format!(
                    "RealField divisions {:?} != {:?}",
                    self.spec.divisions(),
                    other.spec.divisions()
                ),
            });
        }
        if self.partition != other.partition {
            return Err(GridError::GridMismatch {
                detail: "RealField operands have different GridPartitions".to_string(),
            });
        }
        if self.rank != other.rank {
            return Err(GridError::GridMismatch {
                detail: format!("RealField rank {} != {}", self.rank, other.rank),
            });
        }
        if self.n_spin != other.n_spin {
            return Err(GridError::GridMismatch {
                detail: format!("RealField n_spin {} != {}", self.n_spin, other.n_spin),
            });
        }
        Ok(())
    }
}

/// Distributed reciprocal-space scalar field in the canonical normalized forward-DFT convention
/// (`data-structures.md` §6.2, `grid-poisson-xc.md` §3.1).
///
/// Stores `f~(G) = (1 / N_g) Σ_n f(r_n) exp(-i G · r_n)` where `N_g = N_1 N_2 N_3`.
/// Spin is the leading axis; spatial storage is row-major over either the full spectrum
/// (`[N_1, N_2, N_3]`) or the R2C half-spectrum (`[N_1, N_2, N_3 / 2 + 1]`).
///
/// Conversion to the unnormalized forward DFT of `density-mixing.md` §4 is explicit via
/// [`Self::to_mixing_unnormalized`] and [`Self::from_mixing_unnormalized`].
///
/// # Examples
///
/// ```
/// use std::sync::Arc;
/// use num_complex::Complex;
/// use sphaira_comm::{SelfComm, SpeciesId, Spin};
/// use sphaira_grid::{GIndexConvention, GridPartition, GridSpec, RecipField, SpectrumKind};
/// use sphaira_structure::Structure;
///
/// let s = Structure::new(
///     [[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
///     vec![[0.0, 0.0, 0.0]],
///     vec![SpeciesId::new(0)],
///     vec![[0.5, 0.5]],
/// )
/// .unwrap();
/// let spec = Arc::new(GridSpec::from_divisions(&s, [4, 4, 4], None).unwrap());
/// let rpart = Arc::new(GridPartition::new(SpectrumKind::HalfLastAxis.recip_divisions([4, 4, 4]), 1).unwrap());
/// let mut rf = RecipField::zeros(
///     Arc::clone(&spec),
///     Arc::clone(&rpart),
///     0,
///     1,
///     SpectrumKind::HalfLastAxis,
///     GIndexConvention::OpenMx,
/// )
/// .unwrap();
/// // Set mode (0, 0, 1) to 1.0 (conjugate pair weight = 2.0 in half spectrum).
/// rf.spin_slice_mut(Spin::new(0))[1] = Complex::new(1.0, 0.0);
/// assert!((rf.inner_product(&SelfComm, &rf).unwrap() - 2.0).abs() < 1e-15);
/// // Named conversion to mixing convention scales by N_g = 64.
/// let mix = rf.to_mixing_unnormalized();
/// assert!((mix.spin_slice(Spin::new(0))[1].re - 64.0).abs() < 1e-12);
/// ```
#[derive(Clone, PartialEq)]
pub struct RecipField {
    spec: Arc<GridSpec>,
    partition: Arc<GridPartition>,
    rank: usize,
    n_spin: usize,
    spectrum: SpectrumKind,
    g_convention: GIndexConvention,
    data: Vec<Complex<f64>>,
}

impl fmt::Debug for RecipField {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RecipField")
            .field("real_divisions", &self.spec.divisions())
            .field("recip_divisions", &self.partition.divisions())
            .field("spectrum", &self.spectrum)
            .field("g_convention", &self.g_convention)
            .field("rank", &self.rank)
            .field("n_ranks", &self.partition.n_ranks())
            .field("local_shape", &self.local_shape())
            .field("n_spin", &self.n_spin)
            .field("data_len", &self.data.len())
            .finish()
    }
}

impl RecipField {
    /// Creates a zero-filled [`RecipField`] on `rank` (`data-structures.md` §6.2).
    ///
    /// # Errors
    ///
    /// * [`GridError::InvalidSpinCount`] if `n_spin` is not `1` or `2`.
    /// * [`GridError::RankOutOfRange`] if `rank >= partition.n_ranks()`.
    /// * [`GridError::GridMismatch`] if `partition.divisions() != spectrum.recip_divisions(spec.divisions())`.
    pub fn zeros(
        spec: Arc<GridSpec>,
        partition: Arc<GridPartition>,
        rank: usize,
        n_spin: usize,
        spectrum: SpectrumKind,
        g_convention: GIndexConvention,
    ) -> Result<Self, GridError> {
        validate_recip_layout(&spec, &partition, rank, n_spin, spectrum)?;
        let len = n_spin * partition.local_len(rank);
        Ok(Self {
            spec,
            partition,
            rank,
            n_spin,
            spectrum,
            g_convention,
            data: vec![Complex::new(0.0, 0.0); len],
        })
    }

    /// Wraps an existing spin-major, row-major complex buffer as a [`RecipField`].
    ///
    /// # Errors
    ///
    /// Same as [`Self::zeros`], plus [`GridError::BufferLengthMismatch`] if
    /// `data.len() != n_spin * partition.local_len(rank)`.
    pub fn from_data(
        spec: Arc<GridSpec>,
        partition: Arc<GridPartition>,
        rank: usize,
        n_spin: usize,
        spectrum: SpectrumKind,
        g_convention: GIndexConvention,
        data: Vec<Complex<f64>>,
    ) -> Result<Self, GridError> {
        validate_recip_layout(&spec, &partition, rank, n_spin, spectrum)?;
        let expected = n_spin * partition.local_len(rank);
        if data.len() != expected {
            return Err(GridError::BufferLengthMismatch {
                context: "RecipField::from_data",
                expected,
                actual: data.len(),
            });
        }
        Ok(Self {
            spec,
            partition,
            rank,
            n_spin,
            spectrum,
            g_convention,
            data,
        })
    }

    /// Shared real-space grid specification.
    pub fn spec(&self) -> &Arc<GridSpec> {
        &self.spec
    }

    /// Shared reciprocal-space grid partition.
    pub fn partition(&self) -> &Arc<GridPartition> {
        &self.partition
    }

    /// Owning rank of this local piece.
    pub fn rank(&self) -> usize {
        self.rank
    }

    /// Number of spin channels (`1` or `2`).
    pub fn n_spin(&self) -> usize {
        self.n_spin
    }

    /// Full vs half-spectrum layout.
    pub fn spectrum(&self) -> SpectrumKind {
        self.spectrum
    }

    /// Wavenumber integer mapping convention (`grid-poisson-xc.md` §3.1).
    pub fn g_convention(&self) -> GIndexConvention {
        self.g_convention
    }

    /// Number of locally owned reciprocal modes per spin channel.
    pub fn local_len(&self) -> usize {
        self.partition.local_len(self.rank)
    }

    /// Local spatial shape `[l0, l1, l2]` of the reciprocal pencil.
    pub fn local_shape(&self) -> [usize; 3] {
        self.partition.local_shape(self.rank)
    }

    /// Half-open global reciprocal coordinate ranges owned by this rank.
    pub fn local_ranges(&self) -> [Range<usize>; 3] {
        self.partition.local_ranges(self.rank)
    }

    /// Immutable slice of local row-major complex values for `spin`.
    ///
    /// # Panics
    ///
    /// If `spin.index() >= self.n_spin()`.
    pub fn spin_slice(&self, spin: Spin) -> &[Complex<f64>] {
        assert!(
            spin.index() < self.n_spin,
            "spin {} out of range for n_spin = {}",
            spin.index(),
            self.n_spin
        );
        let len = self.local_len();
        let start = spin.index() * len;
        &self.data[start..start + len]
    }

    /// Mutable slice of local row-major complex values for `spin`.
    ///
    /// # Panics
    ///
    /// If `spin.index() >= self.n_spin()`.
    pub fn spin_slice_mut(&mut self, spin: Spin) -> &mut [Complex<f64>] {
        assert!(
            spin.index() < self.n_spin,
            "spin {} out of range for n_spin = {}",
            spin.index(),
            self.n_spin
        );
        let len = self.local_len();
        let start = spin.index() * len;
        &mut self.data[start..start + len]
    }

    /// Full backing buffer in spin-major, row-major order.
    pub fn raw_data(&self) -> &[Complex<f64>] {
        &self.data
    }

    /// Mutable backing buffer in spin-major, row-major order.
    pub fn raw_data_mut(&mut self) -> &mut [Complex<f64>] {
        &mut self.data
    }

    /// Extracts `rank`'s local slice from replicated global row-major reciprocal arrays (one
    /// slice of length `partition.n_points()` per spin channel).
    ///
    /// # Errors
    ///
    /// Same as [`Self::zeros`], plus [`GridError::BufferLengthMismatch`] if `full_per_spin.len()
    /// != n_spin` or any spin slice does not have length `partition.n_points()`.
    pub fn scatter_from_full(
        spec: Arc<GridSpec>,
        partition: Arc<GridPartition>,
        rank: usize,
        spectrum: SpectrumKind,
        g_convention: GIndexConvention,
        full_per_spin: &[&[Complex<f64>]],
    ) -> Result<Self, GridError> {
        let n_spin = full_per_spin.len();
        validate_recip_layout(&spec, &partition, rank, n_spin, spectrum)?;
        let n_points = partition.n_points();
        for slice in full_per_spin {
            if slice.len() != n_points {
                return Err(GridError::BufferLengthMismatch {
                    context: "RecipField::scatter_from_full",
                    expected: n_points,
                    actual: slice.len(),
                });
            }
        }
        let local_len = partition.local_len(rank);
        let mut data = Vec::with_capacity(n_spin * local_len);
        for slice in full_per_spin {
            for g in partition.local_indices(rank) {
                data.push(slice[g.index()]);
            }
        }
        Ok(Self {
            spec,
            partition,
            rank,
            n_spin,
            spectrum,
            g_convention,
            data,
        })
    }

    /// Gathers a full row-major global reciprocal array of length `partition.n_points()` for
    /// `spin` onto every rank.
    ///
    /// # Errors
    ///
    /// * [`GridError::SpinOutOfRange`] if `spin.index() >= self.n_spin()`.
    /// * [`GridError::CommMismatch`] if `comm` does not match this field's rank or rank count.
    pub fn gather_full<C: Comm>(
        &self,
        comm: &C,
        spin: Spin,
    ) -> Result<Vec<Complex<f64>>, GridError> {
        check_spin(spin, self.n_spin)?;
        check_comm(comm, self.rank, self.partition.n_ranks())?;
        let p = self.partition.n_ranks();
        let counts: Vec<usize> = (0..p).map(|r| self.partition.local_len(r)).collect();
        let n_recip = self.partition.n_points();
        // Comm::allgatherv requires an initialized receive slice.
        let mut packed = vec![Complex::new(0.0, 0.0); n_recip];
        comm.allgatherv(self.spin_slice(spin), &counts, &mut packed);

        let offsets: Vec<usize> = counts
            .iter()
            .scan(0, |offset, &count| {
                let start = *offset;
                *offset += count;
                Some(start)
            })
            .collect();
        let [p0, p1] = self.partition.process_grid();
        let row_runs: Vec<_> = (0..p1)
            .filter_map(|c1| {
                let [_, n1, n2] = self.partition.local_shape(self.partition.rank_at([0, c1]));
                (n1 != 0).then_some((c1, n1 * n2))
            })
            .collect();
        let mut full = Vec::with_capacity(n_recip);
        // INVARIANT: each axis-0 slab has the same axis-1 split. Append each slab's
        // rows in order, taking one contiguous axis-1/2 run from each pencil per row.
        for c0 in 0..p0 {
            let first_rank = self.partition.rank_at([c0, 0]);
            let [rows, _, _] = self.partition.local_shape(first_rank);
            for row in 0..rows {
                for &(c1, width) in &row_runs {
                    let start = offsets[first_rank + c1] + row * width;
                    full.extend_from_slice(&packed[start..start + width]);
                }
            }
        }
        Ok(full)
    }

    /// Signed integer wavenumber triple `[k_1, k_2, k_3]` of local mode `local_idx`.
    ///
    /// # Panics
    ///
    /// If `local_idx >= self.local_len()`.
    pub fn g_coords_of_local(&self, local_idx: usize) -> [isize; 3] {
        let kappa = self.partition.global_coords_of_local(self.rank, local_idx);
        self.g_convention.map_coords(kappa, self.spec.divisions())
    }

    /// Cartesian reciprocal vector `G` (bohr^-1) of local mode `local_idx`.
    ///
    /// # Panics
    ///
    /// If `local_idx >= self.local_len()`.
    pub fn g_vector_of_local(&self, local_idx: usize) -> [f64; 3] {
        let kappa = self.partition.global_coords_of_local(self.rank, local_idx);
        self.g_convention.g_vector(&self.spec, kappa)
    }

    /// Conjugate-pair weight (`1.0` or `2.0`) of local mode `local_idx` (`data-structures.md`
    /// §6.2).
    ///
    /// # Panics
    ///
    /// If `local_idx >= self.local_len()`.
    pub fn conjugate_weight_of_local(&self, local_idx: usize) -> f64 {
        let kappa = self.partition.global_coords_of_local(self.rank, local_idx);
        self.spectrum
            .conjugate_weight(kappa[2], self.spec.divisions()[2])
    }

    /// Multiplies all entries by real scalar `alpha` in place.
    pub fn scale_mut(&mut self, alpha: f64) {
        for z in &mut self.data {
            *z *= alpha;
        }
    }

    /// Multiplies every local mode across all spin channels by a real diagonal factor
    /// `factor(k, G)` (`data-structures.md` §6.2, §6.5).
    ///
    /// For [`SpectrumKind::HalfLastAxis`], conjugate pairs `(kappa, -kappa mod N)` use the
    /// symmetrized multiplier `0.5 * (factor(k, G) + factor(k_conj, G_conj))` so the inverse
    /// real-to-complex transform matches taking the real part of the inverse full-spectrum
    /// transform even on skewed cells or odd grids under [`GIndexConvention::OpenMx`].
    pub fn apply_real_multiplier_mut<F>(&mut self, mut factor: F)
    where
        F: FnMut([isize; 3], [f64; 3]) -> f64,
    {
        apply_real_multiplier_local(
            &self.spec,
            &self.partition,
            self.rank,
            self.n_spin,
            self.spectrum,
            self.g_convention,
            &mut self.data,
            &mut factor,
        );
    }

    /// Adds `alpha * other` to `self` in place (`self += alpha * other`).
    ///
    /// # Errors
    ///
    /// [`GridError::GridMismatch`] if `self` and `other` differ in spec, partition, spectrum,
    /// G-index convention, rank, or `n_spin`.
    pub fn axpy_mut(&mut self, alpha: f64, other: &Self) -> Result<(), GridError> {
        self.check_compatible(other)?;
        for (dst, &src) in self.data.iter_mut().zip(&other.data) {
            *dst += src * alpha;
        }
        Ok(())
    }

    /// Deterministic global inner product
    /// `Σ_spin Σ_G w_conj(G) Re(conj(self(G)) * other(G))` (`data-structures.md` §6.2, §7.3).
    ///
    /// For a real-space field represented in [`SpectrumKind::HalfLastAxis`], the explicit
    /// conjugate-pair weights make this agree with the full-spectrum inner product.
    ///
    /// # Errors
    ///
    /// * [`GridError::GridMismatch`] if `self` and `other` are incompatible.
    /// * [`GridError::CommMismatch`] if `comm` does not match this field's rank or rank count.
    pub fn inner_product<C: Comm>(&self, comm: &C, other: &Self) -> Result<f64, GridError> {
        self.weighted_inner_product(comm, other, |_, _| 1.0)
    }

    /// Deterministic global diagonal-metric inner product
    /// `Σ_spin Σ_G w_conj(G) metric(k, G) Re(conj(self(G)) * other(G))` (`data-structures.md`
    /// §6.2, §6.5, §7.3).
    ///
    /// `metric` receives the signed integer wavenumbers `k = [k_1, k_2, k_3]` and Cartesian
    /// reciprocal vector `G = k_1 b_1 + k_2 b_2 + k_3 b_3` (bohr^-1).
    ///
    /// # Errors
    ///
    /// * [`GridError::GridMismatch`] if `self` and `other` are incompatible.
    /// * [`GridError::CommMismatch`] if `comm` does not match this field's rank or rank count.
    pub fn weighted_inner_product<C, F>(
        &self,
        comm: &C,
        other: &Self,
        mut metric: F,
    ) -> Result<f64, GridError>
    where
        C: Comm,
        F: FnMut([isize; 3], [f64; 3]) -> f64,
    {
        let [total] = self.weighted_inner_products(comm, other, |k, g| [metric(k, g)])?;
        Ok(total)
    }

    /// [`Self::weighted_inner_product`] for `N` metrics in one pass over the modes and one
    /// reduction.
    pub(crate) fn weighted_inner_products<const N: usize, C, F>(
        &self,
        comm: &C,
        other: &Self,
        mut metric: F,
    ) -> Result<[f64; N], GridError>
    where
        C: Comm,
        F: FnMut([isize; 3], [f64; 3]) -> [f64; N],
    {
        self.check_compatible(other)?;
        check_comm(comm, self.rank, self.partition.n_ranks())?;
        let local = weighted_inner_product_local(
            &self.spec,
            &self.partition,
            self.rank,
            self.n_spin,
            self.spectrum,
            self.g_convention,
            &self.data,
            &other.data,
            &mut metric,
        );
        let mut total = [0.0f64; N];
        comm.allreduce_ordered(&local, &mut total);
        Ok(total)
    }

    /// Converts from the normalized forward DFT (`1 / N_g`, `grid-poisson-xc.md` §3.1) to the
    /// unnormalized forward DFT of `density-mixing.md` §4 by scaling by `N_g = N_1 N_2 N_3`
    /// (`data-structures.md` §6.2).
    pub fn to_mixing_unnormalized(&self) -> MixingRecipField {
        let scale = self.spec.n_points() as f64;
        let data = self.data.iter().map(|&z| z * scale).collect();
        MixingRecipField {
            inner: RecipField {
                spec: Arc::clone(&self.spec),
                partition: Arc::clone(&self.partition),
                rank: self.rank,
                n_spin: self.n_spin,
                spectrum: self.spectrum,
                g_convention: self.g_convention,
                data,
            },
        }
    }

    /// Consuming variant of [`Self::to_mixing_unnormalized`].
    pub fn into_mixing_unnormalized(mut self) -> MixingRecipField {
        let scale = self.spec.n_points() as f64;
        self.scale_mut(scale);
        MixingRecipField { inner: self }
    }

    /// Converts from the mixing chapter's unnormalized forward DFT (`density-mixing.md` §4) back
    /// to the canonical normalized forward DFT (`1 / N_g`, `grid-poisson-xc.md` §3.1)
    /// (`data-structures.md` §6.2).
    pub fn from_mixing_unnormalized(mixing: &MixingRecipField) -> Self {
        mixing.to_normalized()
    }

    fn check_compatible(&self, other: &Self) -> Result<(), GridError> {
        if self.spec.divisions() != other.spec.divisions() {
            return Err(GridError::GridMismatch {
                detail: format!(
                    "RecipField real divisions {:?} != {:?}",
                    self.spec.divisions(),
                    other.spec.divisions()
                ),
            });
        }
        if self.partition != other.partition {
            return Err(GridError::GridMismatch {
                detail: "RecipField operands have different GridPartitions".to_string(),
            });
        }
        if self.spectrum != other.spectrum {
            return Err(GridError::GridMismatch {
                detail: format!(
                    "RecipField spectrum {:?} != {:?}",
                    self.spectrum, other.spectrum
                ),
            });
        }
        if self.g_convention != other.g_convention {
            return Err(GridError::GridMismatch {
                detail: format!(
                    "RecipField GIndexConvention {:?} != {:?}",
                    self.g_convention, other.g_convention
                ),
            });
        }
        if self.rank != other.rank {
            return Err(GridError::GridMismatch {
                detail: format!("RecipField rank {} != {}", self.rank, other.rank),
            });
        }
        if self.n_spin != other.n_spin {
            return Err(GridError::GridMismatch {
                detail: format!("RecipField n_spin {} != {}", self.n_spin, other.n_spin),
            });
        }
        Ok(())
    }
}

/// Reciprocal-space field in the unnormalized forward-DFT convention of `density-mixing.md` §4
/// (`f~_mix(G) = Σ_p f(r_p) exp(-i G · r_p) = N_g * f~(G)`, `data-structures.md` §6.2).
///
/// Kept as a distinct type from [`RecipField`] so normalized and unnormalized spectra can never be
/// mixed silently. Convert explicitly with [`RecipField::to_mixing_unnormalized`] and
/// [`MixingRecipField::to_normalized`].
#[derive(Clone, PartialEq)]
pub struct MixingRecipField {
    inner: RecipField,
}

impl fmt::Debug for MixingRecipField {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MixingRecipField")
            .field("real_divisions", &self.inner.spec.divisions())
            .field("recip_divisions", &self.inner.partition.divisions())
            .field("spectrum", &self.inner.spectrum)
            .field("g_convention", &self.inner.g_convention)
            .field("rank", &self.inner.rank)
            .field("n_ranks", &self.inner.partition.n_ranks())
            .field("n_spin", &self.inner.n_spin)
            .finish()
    }
}

impl MixingRecipField {
    /// Converts back to the canonical normalized [`RecipField`] (`1 / N_g`).
    pub fn to_normalized(&self) -> RecipField {
        let inv_n = 1.0 / (self.inner.spec.n_points() as f64);
        let data = self.inner.data.iter().map(|&z| z * inv_n).collect();
        RecipField {
            spec: Arc::clone(&self.inner.spec),
            partition: Arc::clone(&self.inner.partition),
            rank: self.inner.rank,
            n_spin: self.inner.n_spin,
            spectrum: self.inner.spectrum,
            g_convention: self.inner.g_convention,
            data,
        }
    }

    /// Consuming variant of [`Self::to_normalized`].
    pub fn into_normalized(mut self) -> RecipField {
        let inv_n = 1.0 / (self.inner.spec.n_points() as f64);
        self.inner.scale_mut(inv_n);
        self.inner
    }

    /// Shared real-space grid specification.
    pub fn spec(&self) -> &Arc<GridSpec> {
        self.inner.spec()
    }

    /// Shared reciprocal-space grid partition.
    pub fn partition(&self) -> &Arc<GridPartition> {
        self.inner.partition()
    }

    /// Owning rank of this local piece.
    pub fn rank(&self) -> usize {
        self.inner.rank()
    }

    /// Number of locally owned reciprocal modes per spin channel.
    pub fn local_len(&self) -> usize {
        self.inner.local_len()
    }

    /// Number of spin channels (`1` or `2`).
    pub fn n_spin(&self) -> usize {
        self.inner.n_spin()
    }

    /// Full vs half-spectrum layout.
    pub fn spectrum(&self) -> SpectrumKind {
        self.inner.spectrum()
    }

    /// Wavenumber integer mapping convention.
    pub fn g_convention(&self) -> GIndexConvention {
        self.inner.g_convention()
    }

    /// Immutable slice of local row-major unnormalized complex values for `spin`.
    ///
    /// # Panics
    ///
    /// If `spin.index() >= self.n_spin()`.
    pub fn spin_slice(&self, spin: Spin) -> &[Complex<f64>] {
        self.inner.spin_slice(spin)
    }

    /// Mutable slice of local row-major unnormalized complex values for `spin`.
    ///
    /// # Panics
    ///
    /// If `spin.index() >= self.n_spin()`.
    pub fn spin_slice_mut(&mut self, spin: Spin) -> &mut [Complex<f64>] {
        self.inner.spin_slice_mut(spin)
    }

    /// Multiplies all entries by real scalar `alpha` in place.
    pub fn scale_mut(&mut self, alpha: f64) {
        self.inner.scale_mut(alpha);
    }

    /// Adds `alpha * other` to `self` in place (`self += alpha * other`).
    ///
    /// # Errors
    ///
    /// Same as [`RecipField::axpy_mut`].
    pub fn axpy_mut(&mut self, alpha: f64, other: &Self) -> Result<(), GridError> {
        self.inner.axpy_mut(alpha, &other.inner)
    }

    /// Multiplies every local mode across all spin channels by a real diagonal factor
    /// `factor(k, G)` (`data-structures.md` §6.2, §6.5).
    ///
    /// Delegates to [`RecipField::apply_real_multiplier_mut`].
    pub fn apply_real_multiplier_mut<F>(&mut self, factor: F)
    where
        F: FnMut([isize; 3], [f64; 3]) -> f64,
    {
        self.inner.apply_real_multiplier_mut(factor);
    }

    /// Deterministic conjugate-pair-weighted global inner product with unit metric
    /// (`data-structures.md` §6.2).
    ///
    /// # Errors
    ///
    /// Same as [`RecipField::inner_product`].
    pub fn inner_product<C: Comm>(&self, comm: &C, other: &Self) -> Result<f64, GridError> {
        self.inner.inner_product(comm, &other.inner)
    }

    /// Deterministic conjugate-pair-weighted global inner product with diagonal metric
    /// (`density-mixing.md` §4, `data-structures.md` §6.2, §6.5).
    ///
    /// # Errors
    ///
    /// Same as [`RecipField::weighted_inner_product`].
    pub fn weighted_inner_product<C, F>(
        &self,
        comm: &C,
        other: &Self,
        metric: F,
    ) -> Result<f64, GridError>
    where
        C: Comm,
        F: FnMut([isize; 3], [f64; 3]) -> f64,
    {
        self.inner
            .weighted_inner_product(comm, &other.inner, metric)
    }
}

#[allow(clippy::too_many_arguments)]
// INVARIANT: internal helper sharing validated `RecipField` metadata to avoid duplicating inner-product loops.
fn weighted_inner_product_local<const N: usize, F>(
    spec: &GridSpec,
    partition: &GridPartition,
    rank: usize,
    n_spin: usize,
    spectrum: SpectrumKind,
    g_convention: GIndexConvention,
    lhs: &[Complex<f64>],
    rhs: &[Complex<f64>],
    metric: &mut F,
) -> [f64; N]
where
    F: FnMut([isize; 3], [f64; 3]) -> [f64; N],
{
    let [r0, r1, r2] = partition.local_ranges(rank);
    let local_len = partition.local_len(rank);
    if local_len == 0 {
        return [0.0; N];
    }
    let real_divs = spec.divisions();
    let [n0, n1, n2] = real_divs;
    let [b0, b1, b2] = *spec.reciprocal_lattice();

    let mut sum = [0.0f64; N];
    let mut local_idx = 0usize;
    for kappa0 in r0 {
        let k0 = g_convention.map_index(kappa0, n0);
        let f0 = k0 as f64;
        let conj_kappa0 = if kappa0 == 0 { 0 } else { n0 - kappa0 };
        let conj_k0 = g_convention.map_index(conj_kappa0, n0);
        let cf0 = conj_k0 as f64;
        for kappa1 in r1.clone() {
            let k1 = g_convention.map_index(kappa1, n1);
            let f1 = k1 as f64;
            let g01 = [
                f0 * b0[0] + f1 * b1[0],
                f0 * b0[1] + f1 * b1[1],
                f0 * b0[2] + f1 * b1[2],
            ];
            let conj_kappa1 = if kappa1 == 0 { 0 } else { n1 - kappa1 };
            let conj_k1 = g_convention.map_index(conj_kappa1, n1);
            let cf1 = conj_k1 as f64;
            let cg01 = [
                cf0 * b0[0] + cf1 * b1[0],
                cf0 * b0[1] + cf1 * b1[1],
                cf0 * b0[2] + cf1 * b1[2],
            ];
            for kappa2 in r2.clone() {
                let k2 = g_convention.map_index(kappa2, n2);
                let f2 = k2 as f64;
                let g_vec = [
                    g01[0] + f2 * b2[0],
                    g01[1] + f2 * b2[1],
                    g01[2] + f2 * b2[2],
                ];
                let w = if spectrum.conjugate_weight(kappa2, n2) == 2.0 {
                    // Explicit conjugate-pair weight: sum metric(k, G) and metric(k_conj, G_conj)
                    // so Nyquist planes on non-orthogonal cells and odd-N OpenMx boundary modes
                    // match the full-spectrum weighted inner product exactly.
                    let conj_kappa2 = n2 - kappa2;
                    let conj_k2 = g_convention.map_index(conj_kappa2, n2);
                    let cf2 = conj_k2 as f64;
                    let cg_vec = [
                        cg01[0] + cf2 * b2[0],
                        cg01[1] + cf2 * b2[1],
                        cg01[2] + cf2 * b2[2],
                    ];
                    let mut w = metric([k0, k1, k2], g_vec);
                    for (x, c) in w
                        .iter_mut()
                        .zip(metric([conj_k0, conj_k1, conj_k2], cg_vec))
                    {
                        *x += c;
                    }
                    w
                } else {
                    metric([k0, k1, k2], g_vec)
                };
                for s in 0..n_spin {
                    let off = s * local_len + local_idx;
                    let a = lhs[off];
                    let b = rhs[off];
                    // Re(conj(a) * b) = a.re * b.re + a.im * b.im.
                    let product = a.re * b.re + a.im * b.im;
                    for (x, w) in sum.iter_mut().zip(w) {
                        *x += w * product;
                    }
                }
                local_idx += 1;
            }
        }
    }
    sum
}

#[allow(clippy::too_many_arguments)]
// INVARIANT: internal helper sharing validated `RecipField` metadata to apply diagonal real multipliers.
fn apply_real_multiplier_local<F>(
    spec: &GridSpec,
    partition: &GridPartition,
    rank: usize,
    n_spin: usize,
    spectrum: SpectrumKind,
    g_convention: GIndexConvention,
    data: &mut [Complex<f64>],
    factor: &mut F,
) where
    F: FnMut([isize; 3], [f64; 3]) -> f64,
{
    let [r0, r1, r2] = partition.local_ranges(rank);
    let local_len = partition.local_len(rank);
    if local_len == 0 {
        return;
    }
    let [n0, n1, n2] = spec.divisions();
    let [b0, b1, b2] = *spec.reciprocal_lattice();

    let mut local_idx = 0usize;
    for kappa0 in r0 {
        let k0 = g_convention.map_index(kappa0, n0);
        let f0 = k0 as f64;
        let ck0 = if kappa0 == 0 { 0 } else { n0 - kappa0 };
        let conj_k0 = g_convention.map_index(ck0, n0);
        let cf0 = conj_k0 as f64;
        for kappa1 in r1.clone() {
            let k1 = g_convention.map_index(kappa1, n1);
            let f1 = k1 as f64;
            let g01 = [
                f0 * b0[0] + f1 * b1[0],
                f0 * b0[1] + f1 * b1[1],
                f0 * b0[2] + f1 * b1[2],
            ];
            let ck1 = if kappa1 == 0 { 0 } else { n1 - kappa1 };
            let conj_k1 = g_convention.map_index(ck1, n1);
            let cf1 = conj_k1 as f64;
            let cg01 = [
                cf0 * b0[0] + cf1 * b1[0],
                cf0 * b0[1] + cf1 * b1[1],
                cf0 * b0[2] + cf1 * b1[2],
            ];
            for kappa2 in r2.clone() {
                let k2 = g_convention.map_index(kappa2, n2);
                let f2 = k2 as f64;
                let g_vec = [
                    g01[0] + f2 * b2[0],
                    g01[1] + f2 * b2[1],
                    g01[2] + f2 * b2[2],
                ];
                let scale = match spectrum {
                    SpectrumKind::Full => factor([k0, k1, k2], g_vec),
                    SpectrumKind::HalfLastAxis => {
                        let m_pos = factor([k0, k1, k2], g_vec);
                        let ck2 = if kappa2 == 0 { 0 } else { n2 - kappa2 };
                        if ck0 == kappa0 && ck1 == kappa1 && ck2 == kappa2 {
                            m_pos
                        } else {
                            let conj_k2 = g_convention.map_index(ck2, n2);
                            let cf2 = conj_k2 as f64;
                            let cg_vec = [
                                cg01[0] + cf2 * b2[0],
                                cg01[1] + cf2 * b2[1],
                                cg01[2] + cf2 * b2[2],
                            ];
                            0.5 * (m_pos + factor([conj_k0, conj_k1, conj_k2], cg_vec))
                        }
                    }
                };
                for s in 0..n_spin {
                    data[s * local_len + local_idx] *= scale;
                }
                local_idx += 1;
            }
        }
    }
}

pub(crate) fn validate_spin_count(n_spin: usize) -> Result<(), GridError> {
    if n_spin != 1 && n_spin != 2 {
        return Err(GridError::InvalidSpinCount { n_spin });
    }
    Ok(())
}

pub(crate) fn check_spin(spin: Spin, n_spin: usize) -> Result<(), GridError> {
    if spin.index() >= n_spin {
        return Err(GridError::SpinOutOfRange { spin, n_spin });
    }
    Ok(())
}

pub(crate) fn check_comm<C: Comm>(comm: &C, rank: usize, n_ranks: usize) -> Result<(), GridError> {
    if comm.size() != n_ranks {
        return Err(GridError::CommMismatch {
            detail: format!(
                "comm.size() ({}) != partition n_ranks ({n_ranks})",
                comm.size()
            ),
        });
    }
    if comm.rank() != rank {
        return Err(GridError::CommMismatch {
            detail: format!("comm.rank() ({}) != object rank ({rank})", comm.rank()),
        });
    }
    Ok(())
}

fn validate_real_layout(
    spec: &GridSpec,
    partition: &GridPartition,
    rank: usize,
    n_spin: usize,
) -> Result<(), GridError> {
    validate_spin_count(n_spin)?;
    if rank >= partition.n_ranks() {
        return Err(GridError::RankOutOfRange {
            rank,
            n_ranks: partition.n_ranks(),
        });
    }
    if partition.divisions() != spec.divisions() {
        return Err(GridError::GridMismatch {
            detail: format!(
                "partition divisions {:?} != GridSpec divisions {:?}",
                partition.divisions(),
                spec.divisions()
            ),
        });
    }
    Ok(())
}

fn validate_recip_layout(
    spec: &GridSpec,
    partition: &GridPartition,
    rank: usize,
    n_spin: usize,
    spectrum: SpectrumKind,
) -> Result<(), GridError> {
    validate_spin_count(n_spin)?;
    if rank >= partition.n_ranks() {
        return Err(GridError::RankOutOfRange {
            rank,
            n_ranks: partition.n_ranks(),
        });
    }
    let expected = spectrum.recip_divisions(spec.divisions());
    if partition.divisions() != expected {
        return Err(GridError::GridMismatch {
            detail: format!(
                "reciprocal partition divisions {:?} != expected {:?} for {:?} on real grid {:?}",
                partition.divisions(),
                expected,
                spectrum,
                spec.divisions()
            ),
        });
    }
    Ok(())
}
