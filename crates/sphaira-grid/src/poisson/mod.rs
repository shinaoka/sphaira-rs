//! 3D FFT and Poisson solver built on `pencil-fft` (`grid-poisson-xc.md` §3.1–§3.3,
//! `data-structures.md` §3, §6.2, §7.1, §7.3): [`LocalPoissonSolver`] without MPI and, with
//! feature `mpi`, the distributed `MpiPoissonSolver`.
//!
//! # Layout at the `pencil-fft` boundary (`data-structures.md` §3)
//!
//! [`RealField`] and [`RecipField`] store data in spin-major, row-major spatial order
//! `(n_spin, N_1, N_2, N_3)` with `i_3` fastest. `pencil-fft` is column-major with extra batch
//! dimensions last, so the same contiguous buffer is element-for-element a column-major array of
//! shape `(N_3, N_2, N_1, n_spin)` — no copy or transpose is needed. Spatial axes are handed to
//! `pencil-fft` in reversed order in one place (inside [`LocalPoissonSolver`]).
//!
//! # Conventions (`grid-poisson-xc.md` §3.1–§3.3)
//!
//! - Forward DFT uses the negative exponent and carries the `1 / (N_1 N_2 N_3)` normalization.
//! - Inverse DFT uses the positive exponent without normalization and takes the real part.
//! - Periodic Poisson sets `G = 0` to `0` (`δṼ_H(G) = 4π / ‖G‖² · δñ(G)` for `G ≠ 0`).
//! - Spherical Coulomb cutoff (`scf.coulomb.cutoff on`) uses
//!   `4π (1 − cos(G R_c)) / G² = 8π sin²(G R_c / 2) / G²` for `G ≠ 0` and `2π R_c²` at `G = 0`,
//!   where `R_c` defaults to half the length of the shortest lattice vector.
//! - For odd `N_i` under [`GIndexConvention::OpenMx`] (and Nyquist planes of skewed cells),
//!   taking the real part of the inverse transform averages the kernel over conjugate pairs
//!   `(G, -G)` (`grid-poisson-xc.md` §3.1); the half-spectrum solver applies this exact
//!   conjugate-averaged kernel so half-spectrum and full-spectrum solves agree to machine
//!   precision.

use std::f64::consts::PI;
use std::fmt;
use std::ops::Range;
use std::sync::Arc;

use num_complex::Complex;
use pencil_fft::{LocalC2cNdPlan, LocalR2cPlan};
use sphaira_comm::{Comm, Spin};

use crate::error::{GridError, agree};
use crate::field::{GIndexConvention, RealField, RecipField, SpectrumKind, check_comm};
use crate::partition::GridPartition;
use crate::spec::{GridSpec, vec_norm};

#[cfg(feature = "mpi")]
mod distributed;
#[cfg(test)]
mod tests;

#[cfg(feature = "mpi")]
pub use distributed::MpiPoissonSolver;

/// Coulomb kernel truncation mode (`grid-poisson-xc.md` §3.1, §3.3).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum CoulombCutoff {
    /// Standard periodic Coulomb kernel: `4π / ‖G‖²` for `G ≠ 0`, `0` for `G = 0`
    /// (`scf.coulomb.cutoff off`, §3.1).
    #[default]
    None,
    /// Spherical Coulomb cutoff (`scf.coulomb.cutoff on`, §3.3) with `R_c` equal to half the
    /// length of the shortest lattice vector of the unit cell.
    SphericalAuto,
    /// Spherical Coulomb cutoff (§3.3) with an explicit finite positive cutoff radius `R_c`
    /// (bohr), at most `sqrt(f64::MAX / (4π))` so the DC kernel stays finite.
    SphericalRadius(f64),
}

impl CoulombCutoff {
    /// Resolves the effective spherical cutoff radius `R_c` (bohr) for `spec`, or `None` for the
    /// periodic kernel (`grid-poisson-xc.md` §3.3).
    ///
    /// # Errors
    ///
    /// [`GridError::InvalidParameter`] if [`Self::SphericalRadius`] is non-finite, `<= 0.0`,
    /// or above `sqrt(f64::MAX / (4π))`.
    pub fn effective_radius(self, spec: &GridSpec) -> Result<Option<f64>, GridError> {
        match self {
            Self::None => Ok(None),
            Self::SphericalAuto => {
                let lat = spec.lattice();
                let min_len = vec_norm(lat[0]).min(vec_norm(lat[1])).min(vec_norm(lat[2]));
                Ok(Some(0.5 * min_len))
            }
            Self::SphericalRadius(rc) => {
                let max_radius = (f64::MAX / (4.0 * PI)).sqrt();
                if !rc.is_finite() || rc <= 0.0 || rc > max_radius {
                    return Err(GridError::InvalidParameter {
                        detail: format!(
                            "spherical Coulomb cutoff radius {rc} bohr must be finite, positive, and at most {max_radius:e} bohr"
                        ),
                    });
                }
                Ok(Some(rc))
            }
        }
    }
}

/// Configuration for a Poisson solve (`grid-poisson-xc.md` §3.1–§3.3).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PoissonConfig {
    /// Coulomb kernel truncation (`scf.coulomb.cutoff`, default [`CoulombCutoff::None`]).
    pub cutoff: CoulombCutoff,
    /// Wavenumber mapping for odd division numbers (default [`GIndexConvention::OpenMx`]).
    pub g_convention: GIndexConvention,
}

/// Evaluates the reciprocal-space Coulomb kernel `K(G)` (Hartree · bohr³) for a single mode
/// (`grid-poisson-xc.md` §3.1, §3.3).
///
/// - When `is_zero_g` is `true`: returns `0.0` for periodic (`cutoff_radius == None`), or
///   `2π R_c²` for spherical cutoff (`Some(R_c)`).
/// - When `is_zero_g` is `false`: returns `4π / ‖G‖²` for periodic, or
///   `4π (1 − cos(‖G‖ R_c)) / ‖G‖² = 8π sin²(‖G‖ R_c / 2) / ‖G‖²` for spherical cutoff.
///
/// # Examples
///
/// ```
/// use std::f64::consts::PI;
/// use sphaira_grid::coulomb_kernel;
///
/// assert_eq!(coulomb_kernel([0.0, 0.0, 0.0], true, None), 0.0);
/// assert!((coulomb_kernel([0.0, 0.0, 0.0], true, Some(5.0)) - 50.0 * PI).abs() < 1e-13);
/// assert!((coulomb_kernel([2.0, 0.0, 0.0], false, None) - PI).abs() < 1e-14);
/// ```
pub fn coulomb_kernel(g_vec: [f64; 3], is_zero_g: bool, cutoff_radius: Option<f64>) -> f64 {
    if is_zero_g {
        return match cutoff_radius {
            None => 0.0,
            Some(rc) => 2.0 * PI * rc * rc,
        };
    }
    let g2 = g_vec[0] * g_vec[0] + g_vec[1] * g_vec[1] + g_vec[2] * g_vec[2];
    match cutoff_radius {
        None => 4.0 * PI / g2,
        Some(rc) => {
            // 1 - cos(G R_c) = 2 sin^2(G R_c / 2) avoids cancellation for small G R_c.
            let s = (0.5 * g2.sqrt() * rc).sin();
            8.0 * PI * s * s / g2
        }
    }
}

/// Output of a Poisson solve (`grid-poisson-xc.md` §3.1–§3.3).
#[derive(Clone, Debug)]
pub struct PoissonSolution {
    /// Hartree potential `δV_H(r)` on the real-space grid (Hartree, `n_spin = 1`).
    pub potential: RealField,
    /// Hartree energy `E_{δH} = (1/2) ΔV Σ_n δn(r_n) δV_H(r_n)` (Hartree).
    pub energy: f64,
}

/// 3D grid FFT and Poisson solver interface (`data-structures.md` §3, §6.2, §7.1;
/// `grid-poisson-xc.md` §3.1–§3.3).
///
/// Separating the solver from [`Comm`] lets single-rank (`SelfComm`) and thread-simulated
/// (`SimComm`) runs use [`LocalPoissonSolver`] without MPI, while `MpiPoissonSolver` (feature
/// `mpi`) implements the same trait, distributed, for `MpiComm`.
pub trait PoissonSolver<C: Comm> {
    /// Grid specification this solver was constructed for.
    fn spec(&self) -> &Arc<GridSpec>;

    /// Poisson kernel configuration (Coulomb cutoff and wavenumber index convention).
    fn config(&self) -> PoissonConfig;

    /// Spectrum storage layout produced by [`Self::forward_fft`] and consumed by
    /// [`Self::inverse_fft`].
    fn spectrum_kind(&self) -> SpectrumKind;

    /// Computes the normalized forward 3D DFT (`1 / N_g`, negative exponent,
    /// `grid-poisson-xc.md` §3.1, `data-structures.md` §6.2) of `input`.
    ///
    /// Supports `n_spin = 1` and `n_spin = 2`. The returned [`RecipField`] uses the same
    /// 2D process-grid partition on axes `(0, 1)` as `input`, with axis 2 adjusted to
    /// `self.spectrum_kind().recip_divisions(self.spec().divisions())[2]`.
    ///
    /// # Errors
    ///
    /// Returns [`GridError`] if `input` does not match this solver's [`GridSpec`], contains
    /// non-finite values, disagrees with `comm`, or if the FFT backend fails.
    fn forward_fft(&mut self, comm: &C, input: &RealField) -> Result<RecipField, GridError>;

    /// Computes the unnormalized inverse 3D DFT (positive exponent, real part,
    /// `grid-poisson-xc.md` §3.1, `data-structures.md` §6.2) of `input` into a [`RealField`]
    /// distributed with `real_partition`.
    ///
    /// Supports `n_spin = 1` and `n_spin = 2`.
    ///
    /// # Errors
    ///
    /// Returns [`GridError`] if `input` or `real_partition` does not match this solver's
    /// [`GridSpec`] or [`SpectrumKind`], if `input` contains non-finite values, if `comm`
    /// disagrees with the field/partition, or if the FFT backend fails.
    fn inverse_fft(
        &mut self,
        comm: &C,
        input: &RecipField,
        real_partition: Arc<GridPartition>,
    ) -> Result<RealField, GridError>;

    /// Solves the Poisson equation for `delta_n` (`n_spin = 1`) and returns `(δV_H, E_{δH})`
    /// (`grid-poisson-xc.md` §3.1–§3.3).
    ///
    /// # Errors
    ///
    /// Same as [`Self::solve_into`].
    fn solve(&mut self, comm: &C, delta_n: &RealField) -> Result<PoissonSolution, GridError> {
        let mut potential = RealField::zeros(
            Arc::clone(delta_n.spec()),
            Arc::clone(delta_n.partition()),
            delta_n.rank(),
            1,
        )?;
        let energy = self.solve_into(comm, delta_n, &mut potential)?;
        Ok(PoissonSolution { potential, energy })
    }

    /// Solves the Poisson equation for `delta_n` (`n_spin = 1`), overwriting `potential_out`
    /// without reading its prior contents, and returns the Hartree energy `E_{δH}` in Hartree
    /// (`grid-poisson-xc.md` §3.1–§3.3).
    ///
    /// # Errors
    ///
    /// Returns [`GridError`] if `delta_n` or `potential_out` does not match this solver's
    /// [`GridSpec`], if either does not have `n_spin == 1`, if their partitions/ranks differ, if
    /// `comm` disagrees, if `delta_n` contains non-finite values, or if the FFT backend fails.
    fn solve_into(
        &mut self,
        comm: &C,
        delta_n: &RealField,
        potential_out: &mut RealField,
    ) -> Result<f64, GridError>;

    /// Explicit strain derivative of the Hartree energy of `delta_n` (`n_spin = 1`) at fixed grid
    /// values, without the volume term: transforms `delta_n` with [`Self::forward_fft`] and
    /// evaluates [`hartree_stress_recip`]. Collective.
    ///
    /// # Errors
    ///
    /// Same as [`Self::forward_fft`] and [`hartree_stress_recip`].
    fn hartree_stress(
        &mut self,
        comm: &C,
        delta_n: &RealField,
    ) -> Result<[[f64; 3]; 3], GridError> {
        let cutoff = self.config().cutoff;
        let valid = validate_hartree_stress(
            comm,
            delta_n.n_spin(),
            delta_n.rank(),
            delta_n.partition().n_ranks(),
            cutoff,
        );
        agree(comm, valid)?;
        let recip = self.forward_fft(comm, delta_n)?;
        hartree_stress_recip(comm, &recip, cutoff)
    }
}

/// Whether `index` is the DC (constant) Fourier mode on a grid of `divisions`: every component is
/// zero modulo its division number (`grid-poisson-xc.md` §3.1).
///
/// Accepts raw FFT indices `kappa` or mapped wavenumbers `k` of either [`GIndexConvention`], since
/// the two are congruent modulo `N_i`. Both conventions map a singleton axis to zero.
fn is_dc_mode(index: [isize; 3], divisions: [usize; 3]) -> bool {
    index
        .iter()
        .zip(divisions)
        .all(|(&i, n)| i.rem_euclid(n as isize) == 0)
}

/// Computes the Hartree energy `E_{δH}` directly in reciprocal space via Parseval's identity
/// (`grid-poisson-xc.md` §3.2–§3.3, `data-structures.md` §6.2, §7.3):
///
/// `E_{δH} = (Ω / 2) Σ_G w_conj(G) K(G) |δñ(G)|²`
///
/// `delta_n_recip` must have `n_spin == 1`. Uses deterministic ordered reductions via
/// [`RecipField::weighted_inner_product`].
///
/// # Errors
///
/// * [`GridError::InvalidSpinCount`] if `delta_n_recip.n_spin() != 1`.
/// * [`GridError::InvalidParameter`] if `cutoff` is invalid.
/// * [`GridError::CommMismatch`] if `comm` does not match `delta_n_recip`.
pub fn hartree_energy_recip<C: Comm>(
    comm: &C,
    delta_n_recip: &RecipField,
    cutoff: CoulombCutoff,
) -> Result<f64, GridError> {
    if delta_n_recip.n_spin() != 1 {
        return Err(GridError::InvalidSpinCount {
            n_spin: delta_n_recip.n_spin(),
        });
    }
    let cutoff_radius = cutoff.effective_radius(delta_n_recip.spec())?;
    let divisions = delta_n_recip.spec().divisions();
    let weighted = delta_n_recip.weighted_inner_product(comm, delta_n_recip, |k, g| {
        coulomb_kernel(g, is_dc_mode(k, divisions), cutoff_radius)
    })?;
    Ok(0.5 * delta_n_recip.spec().volume() * weighted)
}

/// Reciprocal-space term of the Hartree stress (`energy-force.md`, "Contributions of each term",
/// row `E_δee`), in Hartree:
///
/// `Σ_γη = 4π Ω Σ_{G≠0} |δñ(G)|² G_γ G_η / G⁴`
///
/// This is the strain derivative of the kernel `4π / G²` at fixed `δñ(G)`. Every mode gets the
/// same `G` as in the energy ([`hartree_energy_recip`]), including the Nyquist index and, for odd
/// divisions, both members of a conjugate pair with different `‖G‖` (`grid-poisson-xc.md` §3.1).
/// The volume term is [`volume_stress`](crate::volume_stress) of the Hartree energy `UH1`; the
/// movement of the density is in the grid force kernels. The result is symmetric.
///
/// # Errors
///
/// * [`GridError::InvalidSpinCount`] if `delta_n_recip.n_spin() != 1`.
/// * [`GridError::InvalidParameter`] if `cutoff` is not [`CoulombCutoff::None`]: the book does not
///   specify the stress of the truncated kernel.
/// * [`GridError::CommMismatch`] if `comm` does not match `delta_n_recip`.
/// * [`GridError::PeerRankFailed`] if one of the above happened on another rank only.
pub fn hartree_stress_recip<C: Comm>(
    comm: &C,
    delta_n_recip: &RecipField,
    cutoff: CoulombCutoff,
) -> Result<[[f64; 3]; 3], GridError> {
    let valid = validate_hartree_stress(
        comm,
        delta_n_recip.n_spin(),
        delta_n_recip.rank(),
        delta_n_recip.partition().n_ranks(),
        cutoff,
    );
    agree(comm, valid)?;
    let divisions = delta_n_recip.spec().divisions();
    let sums: [f64; 6] =
        delta_n_recip.weighted_inner_products(comm, delta_n_recip, |k, [x, y, z]| {
            if is_dc_mode(k, divisions) {
                return [0.0; 6];
            }
            let g2 = x * x + y * y + z * z;
            let inv_g4 = 1.0 / (g2 * g2);
            [x * x, y * y, z * z, x * y, x * z, y * z].map(|gg| gg * inv_g4)
        })?;
    let scale = 4.0 * PI * delta_n_recip.spec().volume();
    let [xx, yy, zz, xy, xz, yz] = sums.map(|s| scale * s);
    Ok([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])
}

/// Validates the input of the Hartree stress before any FFT or collective transform.
fn validate_hartree_stress<C: Comm>(
    comm: &C,
    n_spin: usize,
    rank: usize,
    n_ranks: usize,
    cutoff: CoulombCutoff,
) -> Result<(), GridError> {
    if n_spin != 1 {
        Err(GridError::InvalidSpinCount { n_spin })
    } else if cutoff != CoulombCutoff::None {
        Err(GridError::InvalidParameter {
            detail: "the Hartree stress is only available for the periodic Coulomb kernel; \
                     set `scf.coulomb.cutoff off`"
                .to_string(),
        })
    } else {
        check_comm(comm, rank, n_ranks)
    }
}

/// Reverses spatial dimensions `[N_1, N_2, N_3]` (row-major) into column-major order
/// `[N_3, N_2, N_1, n_spin]` for `pencil-fft` (`data-structures.md` §3).
///
/// This is the single place where row-major grid axes are converted to `pencil-fft`'s
/// column-major axis order.
const fn col_major_shape(spatial_row_major: [usize; 3], n_spin: usize) -> [usize; 4] {
    [
        spatial_row_major[2],
        spatial_row_major[1],
        spatial_row_major[0],
        n_spin,
    ]
}

/// Local (MPI-free) 3D FFT and Poisson solver backed by `pencil-fft`
/// (`grid-poisson-xc.md` §3.1–§3.3, `data-structures.md` §3, §6.2, §7.1).
///
/// Uses the same axis layout for contiguous single-rank fields with `SelfComm`:
/// row-major `(n_spin, N_1, N_2, N_3)` is handed to `pencil-fft` as column-major
/// `(N_3, N_2, N_1, n_spin)`. Supports multi-rank `SimComm` (or any [`Comm`]) by gathering
/// the full grid, running the identical local transform, and extracting each rank's local slice.
///
/// By default ([`Self::new`]) uses real-to-complex half-spectrum storage along axis 3
/// ([`SpectrumKind::HalfLastAxis`]); [`Self::with_spectrum`] also supports full 3D complex
/// storage ([`SpectrumKind::Full`]).
///
/// # Examples
///
/// ```
/// use std::f64::consts::PI;
/// use std::sync::Arc;
/// use sphaira_comm::{SelfComm, SpeciesId, Spin};
/// use sphaira_grid::{
///     GridPartition, GridSpec, LocalPoissonSolver, PoissonConfig, PoissonSolver, RealField,
/// };
/// use sphaira_structure::Structure;
///
/// // Periodic cosine mode delta_n(r) = cos(G_0 . r) + c -> delta_V_H(r) = 4 pi cos(G_0 . r) / G_0^2.
/// let s = Structure::new(
///     [[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
///     vec![[0.0, 0.0, 0.0]],
///     vec![SpeciesId::new(0)],
///     vec![[0.5, 0.5]],
/// )
/// .unwrap();
/// let spec = Arc::new(GridSpec::from_divisions(&s, [8, 8, 8], None).unwrap());
/// let part = Arc::new(GridPartition::new(spec.divisions(), 1).unwrap());
/// let mut delta_n = RealField::zeros(Arc::clone(&spec), Arc::clone(&part), 0, 1).unwrap();
/// let g0 = spec.reciprocal_lattice()[0];
/// let g0_sq = g0[0] * g0[0] + g0[1] * g0[1] + g0[2] * g0[2];
/// for (off, gidx) in part.local_indices(0).enumerate() {
///     let r = spec.position_of(gidx);
///     delta_n.spin_slice_mut(Spin::new(0))[off] = (g0[0] * r[0]).cos() + 3.5;
/// }
/// let mut solver = LocalPoissonSolver::new(Arc::clone(&spec), PoissonConfig::default()).unwrap();
/// let sol = solver.solve(&SelfComm, &delta_n).unwrap();
/// let expected_e = PI * spec.volume() / g0_sq;
/// assert!((sol.energy - expected_e).abs() < 1e-12);
/// for (off, gidx) in part.local_indices(0).enumerate() {
///     let r = spec.position_of(gidx);
///     let expected = (4.0 * PI / g0_sq) * (g0[0] * r[0]).cos();
///     let got = sol.potential.spin_slice(Spin::new(0))[off];
///     assert!((got - expected).abs() < 1e-12);
/// }
/// ```
pub struct LocalPoissonSolver {
    spec: Arc<GridSpec>,
    config: PoissonConfig,
    cutoff_radius: Option<f64>,
    spectrum: SpectrumKind,
    backend: LocalFftBackend,
}

enum LocalFftBackend {
    HalfLastAxis {
        r2c: LocalR2cPlan<f64>,
        real_line: Vec<f64>,
        complex_line: Vec<Complex<f64>>,
        r2c_scratch: Vec<Complex<f64>>,
        /// 2D C2C plan along reversed axes `(i_2, i_1)` = col-major axes `[1, 2]` for `n_spin = 1`.
        c2c_1spin: LocalC2cNdPlan<f64>,
        /// Lazily built 2D C2C plan along col-major axes `[1, 2]` for `n_spin = 2`.
        c2c_2spin: Option<LocalC2cNdPlan<f64>>,
        /// Reusable single-spin reciprocal workspace (`N_1 * N_2 * (N_3 / 2 + 1)`).
        recip_work: Vec<Complex<f64>>,
    },
    Full {
        /// 3D C2C plan along reversed axes `(i_3, i_2, i_1)` = col-major axes `[0, 1, 2]` for `n_spin = 1`.
        c2c_1spin: LocalC2cNdPlan<f64>,
        /// Lazily built 3D C2C plan for `n_spin = 2`.
        c2c_2spin: Option<LocalC2cNdPlan<f64>>,
        /// Reusable single-spin complex workspace (`N_1 * N_2 * N_3`).
        recip_work: Vec<Complex<f64>>,
    },
}

impl fmt::Debug for LocalPoissonSolver {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LocalPoissonSolver")
            .field("divisions", &self.spec.divisions())
            .field("config", &self.config)
            .field("cutoff_radius", &self.cutoff_radius)
            .field("spectrum", &self.spectrum)
            .finish()
    }
}

impl LocalPoissonSolver {
    /// Builds a [`LocalPoissonSolver`] using real-to-complex half-spectrum storage along axis 3
    /// ([`SpectrumKind::HalfLastAxis`], `data-structures.md` §3, §6.2).
    ///
    /// # Errors
    ///
    /// * [`GridError::InvalidParameter`] if `config.cutoff` has an invalid explicit radius.
    /// * [`GridError::LocalR2cFft`] / [`GridError::LocalC2cFft`] if `pencil-fft` plan creation
    ///   fails.
    pub fn new(spec: Arc<GridSpec>, config: PoissonConfig) -> Result<Self, GridError> {
        Self::with_spectrum(spec, config, SpectrumKind::HalfLastAxis)
    }

    /// Builds a [`LocalPoissonSolver`] with an explicit [`SpectrumKind`]
    /// ([`SpectrumKind::HalfLastAxis`] or [`SpectrumKind::Full`]).
    ///
    /// # Errors
    ///
    /// Same as [`Self::new`].
    pub fn with_spectrum(
        spec: Arc<GridSpec>,
        config: PoissonConfig,
        spectrum: SpectrumKind,
    ) -> Result<Self, GridError> {
        let cutoff_radius = config.cutoff.effective_radius(&spec)?;
        let divs = spec.divisions();
        let backend = match spectrum {
            SpectrumKind::HalfLastAxis => {
                let r2c = LocalR2cPlan::<f64>::new(divs[2])?;
                let real_line = vec![0.0f64; r2c.real_len()];
                let complex_line = vec![Complex::new(0.0, 0.0); r2c.complex_len()];
                let r2c_scratch = vec![Complex::new(0.0, 0.0); r2c.scratch_len()];
                let recip_divs = SpectrumKind::HalfLastAxis.recip_divisions(divs);
                let cm_shape = col_major_shape(recip_divs, 1);
                // Reversed spatial axes: col-major [N_3h, N_2, N_1, 1]; transform axes 1 (N_2) and 2 (N_1).
                let c2c_1spin = LocalC2cNdPlan::<f64>::new_col_major(&cm_shape, &[1, 2])?;
                let recip_len = recip_divs[0] * recip_divs[1] * recip_divs[2];
                LocalFftBackend::HalfLastAxis {
                    r2c,
                    real_line,
                    complex_line,
                    r2c_scratch,
                    c2c_1spin,
                    c2c_2spin: None,
                    recip_work: vec![Complex::new(0.0, 0.0); recip_len],
                }
            }
            SpectrumKind::Full => {
                let cm_shape = col_major_shape(divs, 1);
                // Reversed spatial axes: col-major [N_3, N_2, N_1, 1]; transform axes 0, 1, 2.
                let c2c_1spin = LocalC2cNdPlan::<f64>::new_col_major(&cm_shape, &[0, 1, 2])?;
                LocalFftBackend::Full {
                    c2c_1spin,
                    c2c_2spin: None,
                    recip_work: vec![Complex::new(0.0, 0.0); spec.n_points()],
                }
            }
        };
        Ok(Self {
            spec,
            config,
            cutoff_radius,
            spectrum,
            backend,
        })
    }

    /// Resolved spherical Coulomb cutoff radius `R_c` (bohr), or `None` for the periodic kernel.
    pub fn cutoff_radius(&self) -> Option<f64> {
        self.cutoff_radius
    }

    /// Runs the normalized forward 3D DFT on a contiguous global row-major buffer
    /// `real_in` of length `n_spin * N_1 * N_2 * N_3` into `recip_out` of length
    /// `n_spin * N_1 * N_2 * N_3_recip`.
    fn forward_global_into(
        &mut self,
        n_spin: usize,
        real_in: &[f64],
        recip_out: &mut [Complex<f64>],
    ) -> Result<(), GridError> {
        check_real_finite(real_in)?;
        let divs = self.spec.divisions();
        let inv_ng = 1.0 / (self.spec.n_points() as f64);

        match &mut self.backend {
            LocalFftBackend::HalfLastAxis {
                r2c,
                real_line,
                r2c_scratch,
                c2c_1spin,
                c2c_2spin,
                ..
            } => {
                // Step 1: 1D R2C along fastest axis i_3 (contiguous in row-major = col-major axis 0).
                r2c.forward(real_in, recip_out, real_line, r2c_scratch)?;
                // Step 2: 2D C2C along axes i_2, i_1 (col-major axes 1, 2) with spin as trailing batch axis.
                let plan = select_c2c_plan(
                    c2c_1spin,
                    c2c_2spin,
                    n_spin,
                    SpectrumKind::HalfLastAxis.recip_divisions(divs),
                    &[1, 2],
                )?;
                plan.forward(recip_out)?;
            }
            LocalFftBackend::Full {
                c2c_1spin,
                c2c_2spin,
                ..
            } => {
                for (dst, &src) in recip_out.iter_mut().zip(real_in) {
                    *dst = Complex::new(src, 0.0);
                }
                let plan = select_c2c_plan(c2c_1spin, c2c_2spin, n_spin, divs, &[0, 1, 2])?;
                plan.forward(recip_out)?;
            }
        }

        // Canonical normalized forward DFT (`grid-poisson-xc.md` §3.1, `data-structures.md` §6.2).
        for z in recip_out.iter_mut() {
            *z *= inv_ng;
        }
        Ok(())
    }

    /// Runs the unnormalized inverse 3D DFT (positive exponent, real part) from a mutable
    /// contiguous global row-major buffer `recip_work` of length `n_spin * N_1 * N_2 * N_3_recip`
    /// into `real_out` of length `n_spin * N_1 * N_2 * N_3`.
    fn inverse_global_in_place_work(
        &mut self,
        n_spin: usize,
        recip_work: &mut [Complex<f64>],
        real_out: &mut [f64],
    ) -> Result<(), GridError> {
        check_complex_finite(recip_work)?;
        let divs = self.spec.divisions();
        let [n0, n1, n2] = divs;

        match &mut self.backend {
            LocalFftBackend::HalfLastAxis {
                r2c,
                complex_line,
                r2c_scratch,
                c2c_1spin,
                c2c_2spin,
                ..
            } => {
                let recip_divs = SpectrumKind::HalfLastAxis.recip_divisions(divs);
                let plan = select_c2c_plan(c2c_1spin, c2c_2spin, n_spin, recip_divs, &[1, 2])?;
                // `LocalC2cNdPlan::inverse` applies positive exponent and divides by `n0 * n1`.
                plan.inverse(recip_work)?;
                let undo_c2c_norm = (n0 * n1) as f64;
                let n2_half = recip_divs[2];
                let even_n2 = n2.is_multiple_of(2);
                let nyq = n2 / 2;
                for line in recip_work.chunks_exact_mut(n2_half) {
                    for z in line.iter_mut() {
                        *z *= undo_c2c_norm;
                    }
                    // Taking the real part of the inverse DFT drops Im at the self-conjugate
                    // endpoints (DC and even Nyquist), which also satisfies `LocalR2cPlan`'s
                    // strict-zero imaginary endpoint requirement after 2D C2C roundoff.
                    line[0].im = 0.0;
                    if even_n2 {
                        line[nyq].im = 0.0;
                    }
                }
                // Raw positive-exponent C2R backward along fastest axis i_3.
                r2c.backward(recip_work, real_out, complex_line, r2c_scratch)?;
            }
            LocalFftBackend::Full {
                c2c_1spin,
                c2c_2spin,
                ..
            } => {
                let plan = select_c2c_plan(c2c_1spin, c2c_2spin, n_spin, divs, &[0, 1, 2])?;
                // `LocalC2cNdPlan::inverse` applies positive exponent and divides by `n0 * n1 * n2`.
                plan.inverse(recip_work)?;
                let undo_norm = self.spec.n_points() as f64;
                for (dst, src) in real_out.iter_mut().zip(recip_work.iter()) {
                    *dst = src.re * undo_norm;
                }
            }
        }
        Ok(())
    }

    /// Solves the Poisson equation on contiguous single-spin global slices `delta_n_global` ->
    /// `potential_global`.
    fn solve_global_into(
        &mut self,
        delta_n_global: &[f64],
        potential_global: &mut [f64],
    ) -> Result<(), GridError> {
        check_real_finite(delta_n_global)?;
        let divs = self.spec.divisions();
        let [n0, n1, n2] = divs;
        let ng = self.spec.n_points();
        let inv_ng = 1.0 / (ng as f64);
        let spec = Arc::clone(&self.spec);
        let g_conv = self.config.g_convention;
        let cutoff_radius = self.cutoff_radius;

        match &mut self.backend {
            LocalFftBackend::HalfLastAxis {
                r2c,
                real_line,
                complex_line,
                r2c_scratch,
                c2c_1spin,
                recip_work,
                ..
            } => {
                // 1. Normalized forward 3D R2C FFT into reusable `recip_work`.
                r2c.forward(delta_n_global, recip_work, real_line, r2c_scratch)?;
                c2c_1spin.forward(recip_work)?;

                // 2. Multiply by conjugate-averaged Coulomb kernel * (1 / N_g) * (N_1 * N_2).
                // Combining `inv_ng` (forward normalization) with `N_1 * N_2` (undoing
                // `LocalC2cNdPlan::inverse`'s normalization) leaves a single `1 / N_3` factor.
                let combined_scale = inv_ng * ((n0 * n1) as f64);
                let modes = [0..n0, 0..n1, 0..n2 / 2 + 1];
                apply_kernel_half(
                    &spec,
                    g_conv,
                    cutoff_radius,
                    combined_scale,
                    &modes,
                    recip_work,
                );

                // 3. Inverse 2D C2C along (i_2, i_1) + raw backward 1D C2R along i_3.
                c2c_1spin.inverse(recip_work)?;
                let n2_half = n2 / 2 + 1;
                let even_n2 = n2.is_multiple_of(2);
                let nyq = n2 / 2;
                for line in recip_work.chunks_exact_mut(n2_half) {
                    // INVARIANT: the kernel is real and conjugate-symmetric, so DC and even
                    // Nyquist imaginary parts are purely floating-point roundoff (~1e-16).
                    line[0].im = 0.0;
                    if even_n2 {
                        line[nyq].im = 0.0;
                    }
                }
                r2c.backward(recip_work, potential_global, complex_line, r2c_scratch)?;
            }
            LocalFftBackend::Full {
                c2c_1spin,
                recip_work,
                ..
            } => {
                // 1. Forward 3D C2C FFT into reusable `recip_work`.
                for (dst, &src) in recip_work.iter_mut().zip(delta_n_global) {
                    *dst = Complex::new(src, 0.0);
                }
                c2c_1spin.forward(recip_work)?;

                // 2. Multiply by literal §3.1 kernel K(G). Forward `1 / N_g` cancels
                // `LocalC2cNdPlan::inverse`'s `1 / N_g` factor when we multiply by `N_g` on
                // inverse; wait: `forward` is unnormalized and `inverse` divides by `N_g`, so
                // `inverse(K * forward(delta_n))` ALREADY has the exact `1 / N_g` factor!
                let modes = [0..n0, 0..n1, 0..n2];
                apply_kernel_full(&spec, g_conv, cutoff_radius, 1.0, &modes, recip_work);

                // 3. Inverse 3D C2C FFT and take the real part (`grid-poisson-xc.md` §3.1).
                c2c_1spin.inverse(recip_work)?;
                for (dst, src) in potential_global.iter_mut().zip(recip_work.iter()) {
                    *dst = src.re;
                }
            }
        }
        Ok(())
    }

    fn check_spec_matches(&self, other: &GridSpec, context: &str) -> Result<(), GridError> {
        if other != self.spec.as_ref() {
            return Err(GridError::GridMismatch {
                detail: format!("{context}: field GridSpec does not match LocalPoissonSolver"),
            });
        }
        Ok(())
    }
}

impl<C: Comm> PoissonSolver<C> for LocalPoissonSolver {
    fn spec(&self) -> &Arc<GridSpec> {
        &self.spec
    }

    fn config(&self) -> PoissonConfig {
        self.config
    }

    fn spectrum_kind(&self) -> SpectrumKind {
        self.spectrum
    }

    fn forward_fft(&mut self, comm: &C, input: &RealField) -> Result<RecipField, GridError> {
        self.check_spec_matches(input.spec(), "LocalPoissonSolver::forward_fft")?;
        check_comm(comm, input.rank(), input.partition().n_ranks())?;

        let n_spin = input.n_spin();
        let recip_n2 = self.spectrum.recip_divisions(self.spec.divisions())[2];
        let recip_part = Arc::new(input.partition().with_axis2_len(recip_n2)?);
        let recip_global_len = recip_part.n_points();

        if comm.size() == 1 {
            // Zero-copy single-rank path: `input.raw_data()` is already global row-major
            // `(n_spin, N_1, N_2, N_3)` = column-major `(N_3, N_2, N_1, n_spin)`.
            let mut recip_data = vec![Complex::new(0.0, 0.0); n_spin * recip_global_len];
            self.forward_global_into(n_spin, input.raw_data(), &mut recip_data)?;
            RecipField::from_data(
                Arc::clone(&self.spec),
                recip_part,
                input.rank(),
                n_spin,
                self.spectrum,
                self.config.g_convention,
                recip_data,
            )
        } else {
            // Multi-rank local path (e.g. `SimComm`): gather full grid per spin, transform,
            // extract this rank's local pencil.
            let ng = self.spec.n_points();
            let mut real_global = Vec::with_capacity(n_spin * ng);
            for s in 0..n_spin {
                let full_s = input.gather_full(comm, Spin::new(s))?;
                real_global.extend_from_slice(&full_s);
            }
            let mut recip_global = vec![Complex::new(0.0, 0.0); n_spin * recip_global_len];
            self.forward_global_into(n_spin, &real_global, &mut recip_global)?;

            let slices: Vec<&[Complex<f64>]> = (0..n_spin)
                .map(|s| &recip_global[s * recip_global_len..(s + 1) * recip_global_len])
                .collect();
            RecipField::scatter_from_full(
                Arc::clone(&self.spec),
                recip_part,
                input.rank(),
                self.spectrum,
                self.config.g_convention,
                &slices,
            )
        }
    }

    fn inverse_fft(
        &mut self,
        comm: &C,
        input: &RecipField,
        real_partition: Arc<GridPartition>,
    ) -> Result<RealField, GridError> {
        self.check_spec_matches(input.spec(), "LocalPoissonSolver::inverse_fft")?;
        if input.spectrum() != self.spectrum {
            return Err(GridError::GridMismatch {
                detail: format!(
                    "LocalPoissonSolver::inverse_fft: input spectrum {:?} != solver spectrum {:?}",
                    input.spectrum(),
                    self.spectrum
                ),
            });
        }
        if real_partition.divisions() != self.spec.divisions() {
            return Err(GridError::GridMismatch {
                detail: format!(
                    "LocalPoissonSolver::inverse_fft: real_partition divisions {:?} != {:?}",
                    real_partition.divisions(),
                    self.spec.divisions()
                ),
            });
        }
        check_comm(comm, input.rank(), input.partition().n_ranks())?;
        if real_partition.n_ranks() != comm.size() {
            return Err(GridError::CommMismatch {
                detail: format!(
                    "real_partition n_ranks ({}) != comm.size() ({})",
                    real_partition.n_ranks(),
                    comm.size()
                ),
            });
        }

        let n_spin = input.n_spin();
        let ng = self.spec.n_points();

        if comm.size() == 1 {
            let mut work = input.raw_data().to_vec();
            let mut real_data = vec![0.0f64; n_spin * ng];
            self.inverse_global_in_place_work(n_spin, &mut work, &mut real_data)?;
            RealField::from_data(
                Arc::clone(&self.spec),
                real_partition,
                input.rank(),
                n_spin,
                real_data,
            )
        } else {
            let recip_global_len = input.partition().n_points();
            let mut work = Vec::with_capacity(n_spin * recip_global_len);
            for s in 0..n_spin {
                let full_s = input.gather_full(comm, Spin::new(s))?;
                work.extend_from_slice(&full_s);
            }
            let mut real_global = vec![0.0f64; n_spin * ng];
            self.inverse_global_in_place_work(n_spin, &mut work, &mut real_global)?;

            let slices: Vec<&[f64]> = (0..n_spin)
                .map(|s| &real_global[s * ng..(s + 1) * ng])
                .collect();
            RealField::scatter_from_full(
                Arc::clone(&self.spec),
                real_partition,
                input.rank(),
                &slices,
            )
        }
    }

    fn solve_into(
        &mut self,
        comm: &C,
        delta_n: &RealField,
        potential_out: &mut RealField,
    ) -> Result<f64, GridError> {
        self.check_spec_matches(delta_n.spec(), "LocalPoissonSolver::solve_into (delta_n)")?;
        self.check_spec_matches(
            potential_out.spec(),
            "LocalPoissonSolver::solve_into (potential_out)",
        )?;
        if delta_n.n_spin() != 1 {
            return Err(GridError::InvalidSpinCount {
                n_spin: delta_n.n_spin(),
            });
        }
        if potential_out.n_spin() != 1 {
            return Err(GridError::InvalidSpinCount {
                n_spin: potential_out.n_spin(),
            });
        }
        if delta_n.partition() != potential_out.partition()
            || delta_n.rank() != potential_out.rank()
        {
            return Err(GridError::GridMismatch {
                detail: "delta_n and potential_out have different partitions or ranks".to_string(),
            });
        }
        check_comm(comm, delta_n.rank(), delta_n.partition().n_ranks())?;

        let spin0 = Spin::new(0);
        if comm.size() == 1 {
            // Single-rank zero-copy path: pass local (= global) slices directly.
            self.solve_global_into(
                delta_n.spin_slice(spin0),
                potential_out.spin_slice_mut(spin0),
            )?;
        } else {
            // Multi-rank local path (e.g. `SimComm`): gather full grid, solve locally, extract
            // this rank's local pencil into `potential_out`.
            let full_dn = delta_n.gather_full(comm, spin0)?;
            let mut full_vh = vec![0.0f64; self.spec.n_points()];
            self.solve_global_into(&full_dn, &mut full_vh)?;

            let rank = potential_out.rank();
            let part = Arc::clone(potential_out.partition());
            let dst = potential_out.spin_slice_mut(spin0);
            for (local_off, gidx) in part.local_indices(rank).enumerate() {
                dst[local_off] = full_vh[gidx.index()];
            }
        }

        // Deterministic Hartree energy via ordered real-space inner product (`grid-poisson-xc.md`
        // §3.2, `data-structures.md` §7.3).
        let ip = delta_n.inner_product(comm, potential_out)?;
        Ok(0.5 * self.spec.voxel_volume() * ip)
    }
}

fn select_c2c_plan<'a>(
    c2c_1spin: &'a mut LocalC2cNdPlan<f64>,
    c2c_2spin: &'a mut Option<LocalC2cNdPlan<f64>>,
    n_spin: usize,
    spatial_row_major: [usize; 3],
    axes: &[usize],
) -> Result<&'a mut LocalC2cNdPlan<f64>, GridError> {
    match n_spin {
        1 => Ok(c2c_1spin),
        2 => {
            if c2c_2spin.is_none() {
                let cm_shape = col_major_shape(spatial_row_major, 2);
                *c2c_2spin = Some(LocalC2cNdPlan::<f64>::new_col_major(&cm_shape, axes)?);
            }
            Ok(c2c_2spin.as_mut().expect("just initialized"))
        }
        other => Err(GridError::InvalidSpinCount { n_spin: other }),
    }
}

/// Multiplies the box `ranges` of a half-spectrum `[N_1, N_2, N_3/2 + 1]` (row-major within the
/// box, global mode indices) by `scale * K_sym(kappa)`, where
/// `K_sym(kappa) = 0.5 * (K(kappa) + K(-kappa mod N))` matches taking the real part of the full
/// 3D inverse transform (`grid-poisson-xc.md` §3.1).
fn apply_kernel_half(
    spec: &GridSpec,
    g_conv: GIndexConvention,
    cutoff_radius: Option<f64>,
    scale: f64,
    ranges: &[Range<usize>; 3],
    recip: &mut [Complex<f64>],
) {
    let [n0, n1, n2] = spec.divisions();
    let [r0, r1, r2] = ranges;
    let [b0, b1, b2] = *spec.reciprocal_lattice();

    let mut idx = 0usize;
    for kappa0 in r0.clone() {
        let f0 = g_conv.map_index(kappa0, n0) as f64;
        let ck0 = if kappa0 == 0 { 0 } else { n0 - kappa0 };
        let cf0 = g_conv.map_index(ck0, n0) as f64;
        for kappa1 in r1.clone() {
            let f1 = g_conv.map_index(kappa1, n1) as f64;
            let g01 = [
                f0 * b0[0] + f1 * b1[0],
                f0 * b0[1] + f1 * b1[1],
                f0 * b0[2] + f1 * b1[2],
            ];
            let ck1 = if kappa1 == 0 { 0 } else { n1 - kappa1 };
            let cf1 = g_conv.map_index(ck1, n1) as f64;
            let cg01 = [
                cf0 * b0[0] + cf1 * b1[0],
                cf0 * b0[1] + cf1 * b1[1],
                cf0 * b0[2] + cf1 * b1[2],
            ];
            for kappa2 in r2.clone() {
                let kappa = [kappa0 as isize, kappa1 as isize, kappa2 as isize];
                let k_val = if is_dc_mode(kappa, [n0, n1, n2]) {
                    coulomb_kernel([0.0, 0.0, 0.0], true, cutoff_radius)
                } else {
                    let f2 = g_conv.map_index(kappa2, n2) as f64;
                    let g = [
                        g01[0] + f2 * b2[0],
                        g01[1] + f2 * b2[1],
                        g01[2] + f2 * b2[2],
                    ];
                    let k_pos = coulomb_kernel(g, false, cutoff_radius);
                    let ck2 = if kappa2 == 0 { 0 } else { n2 - kappa2 };
                    if ck0 == kappa0 && ck1 == kappa1 && ck2 == kappa2 {
                        k_pos
                    } else {
                        let cf2 = g_conv.map_index(ck2, n2) as f64;
                        let cg = [
                            cg01[0] + cf2 * b2[0],
                            cg01[1] + cf2 * b2[1],
                            cg01[2] + cf2 * b2[2],
                        ];
                        let k_neg = coulomb_kernel(cg, false, cutoff_radius);
                        0.5 * (k_pos + k_neg)
                    }
                };
                recip[idx] *= scale * k_val;
                idx += 1;
            }
        }
    }
}

/// Multiplies the box `ranges` of a full spectrum `[N_1, N_2, N_3]` (row-major within the box,
/// global mode indices) by `scale * K(kappa)` directly
/// (`grid-poisson-xc.md` §3.1, §3.3).
fn apply_kernel_full(
    spec: &GridSpec,
    g_conv: GIndexConvention,
    cutoff_radius: Option<f64>,
    scale: f64,
    ranges: &[Range<usize>; 3],
    recip: &mut [Complex<f64>],
) {
    let [n0, n1, n2] = spec.divisions();
    let [r0, r1, r2] = ranges;
    let [b0, b1, b2] = *spec.reciprocal_lattice();

    let mut idx = 0usize;
    for kappa0 in r0.clone() {
        let f0 = g_conv.map_index(kappa0, n0) as f64;
        for kappa1 in r1.clone() {
            let f1 = g_conv.map_index(kappa1, n1) as f64;
            let g01 = [
                f0 * b0[0] + f1 * b1[0],
                f0 * b0[1] + f1 * b1[1],
                f0 * b0[2] + f1 * b1[2],
            ];
            for kappa2 in r2.clone() {
                let kappa = [kappa0 as isize, kappa1 as isize, kappa2 as isize];
                let k_val = if is_dc_mode(kappa, [n0, n1, n2]) {
                    coulomb_kernel([0.0, 0.0, 0.0], true, cutoff_radius)
                } else {
                    let f2 = g_conv.map_index(kappa2, n2) as f64;
                    let g = [
                        g01[0] + f2 * b2[0],
                        g01[1] + f2 * b2[1],
                        g01[2] + f2 * b2[2],
                    ];
                    coulomb_kernel(g, false, cutoff_radius)
                };
                recip[idx] *= scale * k_val;
                idx += 1;
            }
        }
    }
}

fn check_real_finite(values: &[f64]) -> Result<(), GridError> {
    if let Some(pos) = values.iter().position(|v| !v.is_finite()) {
        return Err(GridError::InvalidParameter {
            detail: format!("non-finite real grid value at flat index {pos}"),
        });
    }
    Ok(())
}

fn check_complex_finite(values: &[Complex<f64>]) -> Result<(), GridError> {
    if let Some(pos) = values
        .iter()
        .position(|z| !z.re.is_finite() || !z.im.is_finite())
    {
        return Err(GridError::InvalidParameter {
            detail: format!("non-finite reciprocal grid value at flat index {pos}"),
        });
    }
    Ok(())
}
