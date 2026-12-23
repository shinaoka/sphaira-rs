//! Distributed 3D FFT and Poisson solver over [`MpiComm`] (`data-structures.md` §3, §7.1;
//! `grid-poisson-xc.md` §3.1–§3.3). Feature `mpi`.
//!
//! # Decomposition
//!
//! pencil-rs sees the grid in reversed axis order `(N_3, N_2, N_1)` with spin as the trailing
//! batch axis (`data-structures.md` §3). The process grid `[p0, p1]` of the [`GridPartition`]
//! splits `N_1` and `N_2`; `i_3` stays local. A solve is
//!
//! 1. local transform along `i_3` (real-to-complex for [`SpectrumKind::HalfLastAxis`]),
//! 2. distributed complex transform (pencil-fft, `MPI_Alltoallv` transposes) along `i_2`, `i_1`
//!    (for [`SpectrumKind::Full`] all three axes go through pencil-fft),
//! 3. the kernel on the modes this rank owns in the output pencil, the same code as
//!    [`LocalPoissonSolver`](super::LocalPoissonSolver),
//! 4. the two transforms backwards, which return to the input pencil.
//!
//! The solver neither gathers nor replicates the global grid: every rank allocates and
//! transforms only its own local pencil. Because [`GridPartition`] uses the floor partition rule
//! along `N_1` (across `p0`) and `N_2` (across `p1`), layouts where both distributed axes are
//! undivided — `(p0 == 1 || N_1 == 1) && (p1 == 1 || N_2 == 1)`, such as single-rank runs,
//! `[1, N_2, N_3]` on `[p0, 1]`, `[N_1, 1, N_3]` on `[1, p1]`, or `[1, 1, N_3]` on any
//! `[p0, p1]` — give zero cells to the other ranks and leave rank `[p0 - 1, p1 - 1]` owning
//! every cell of the input pencil (and similarly in a transposed pencil whenever both of its
//! distributed axes have length `1` or process count `1`). [`PoissonSolver::forward_fft`] and
//! [`PoissonSolver::inverse_fft`] additionally redistribute between the output pencil of the
//! transform and the [`RecipField`] layout (the real-space process grid).

use std::fmt;
use std::ops::Range;
use std::sync::Arc;

use num_complex::Complex;
use pencil_array::{ExtraShape, MpiTopology, Pencil, PencilArray, SpatialRemapPlan};
use pencil_fft::{AxisSelection, C2cOutOfPlaceWorkspace, C2cPlan, DistributedLayout, LocalR2cPlan};
use sphaira_comm::{Comm, MpiComm, Spin};

use super::{
    PoissonConfig, PoissonSolver, apply_kernel_full, apply_kernel_half, check_complex_finite,
    check_real_finite,
};
use crate::error::GridError;
use crate::field::{RealField, RecipField, SpectrumKind, check_comm, validate_spin_count};
use crate::partition::GridPartition;
use crate::spec::GridSpec;

/// Distributed FFT and Poisson solver over [`MpiComm`] (`data-structures.md` §7.1;
/// `grid-poisson-xc.md` §3.1–§3.3). Feature `mpi`.
///
/// Gives the same conventions and results as [`LocalPoissonSolver`](super::LocalPoissonSolver)
/// (to rounding), without gathering or replicating the global grid: each rank holds only its own
/// pencil of the [`GridPartition`] (layouts with `(p0 == 1 || N_1 == 1) && (p1 == 1 || N_2 == 1)`,
/// such as `[1, N_2, N_3]` on `[p0, 1]`, still leave one rank owning every cell under the floor
/// partition).
///
/// Construction and every transform are **collective**: all ranks of the communicator must call
/// them in the same order with the same [`GridSpec`], partition, configuration, spectrum kind and
/// spin count. Every call must be given the communicator the solver was built on. An invalid
/// argument or a non-finite value on any rank makes the call fail on every rank. The solver owns
/// MPI communicators and must be dropped before MPI is finalized.
///
/// # Examples
///
/// ```
/// use std::sync::Arc;
/// use sphaira_comm::{Comm, MpiComm, SpeciesId, Spin};
/// use sphaira_grid::{
///     GridPartition, GridSpec, MpiPoissonSolver, PoissonConfig, PoissonSolver, RealField,
/// };
/// use sphaira_structure::Structure;
///
/// let universe = mpi::initialize().unwrap();
/// let comm = MpiComm::from_communicator(universe.world());
/// let s = Structure::new(
///     [[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
///     vec![[0.0, 0.0, 0.0]],
///     vec![SpeciesId::new(0)],
///     vec![[0.5, 0.5]],
/// )
/// .unwrap();
/// let spec = Arc::new(GridSpec::from_divisions(&s, [8, 8, 8], None).unwrap());
/// let part = Arc::new(GridPartition::new(spec.divisions(), comm.size()).unwrap());
/// let mut delta_n =
///     RealField::zeros(Arc::clone(&spec), Arc::clone(&part), comm.rank(), 1).unwrap();
/// delta_n.spin_slice_mut(Spin::new(0)).fill(1.0);
/// let mut solver = MpiPoissonSolver::new(
///     &comm,
///     Arc::clone(&spec),
///     Arc::clone(&part),
///     PoissonConfig::default(),
/// )
/// .unwrap();
/// // A constant density has only the G = 0 mode, which the periodic kernel removes.
/// let solution = solver.solve(&comm, &delta_n).unwrap();
/// assert!(solution.energy.abs() < 1e-12);
/// ```
pub struct MpiPoissonSolver {
    spec: Arc<GridSpec>,
    config: PoissonConfig,
    cutoff_radius: Option<f64>,
    spectrum: SpectrumKind,
    partition: Arc<GridPartition>,
    recip_partition: Arc<GridPartition>,
    rank: usize,
    /// Input pencil `(N_3 or N_3/2+1, N_2, N_1)` with `N_1`, `N_2` distributed.
    pencil: Arc<Pencil<3, 2>>,
    /// Local real transform along `i_3`; `None` for [`SpectrumKind::Full`].
    line: Option<LineR2c>,
    one_spin: SpinStage,
    two_spin: Option<SpinStage>,
}

struct LineR2c {
    plan: LocalR2cPlan<f64>,
    real_line: Vec<f64>,
    complex_line: Vec<Complex<f64>>,
    scratch: Vec<Complex<f64>>,
}

/// Plans and buffers for one spin count.
struct SpinStage {
    plan: C2cPlan<f64, 3, 2>,
    work: C2cOutOfPlaceWorkspace<f64, 3, 2>,
    /// Input pencil: same layout as [`RecipField`].
    layers: PencilArray<Complex<f64>, 3, 2>,
    /// Output pencil of the distributed transform.
    modes: PencilArray<Complex<f64>, 3, 2>,
    /// Redistribution `(modes -> layers, layers -> modes)`, built on first use.
    remaps: Option<(Remap, Remap)>,
}

type Remap = SpatialRemapPlan<Complex<f64>, 3, 2>;

impl fmt::Debug for MpiPoissonSolver {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MpiPoissonSolver")
            .field("divisions", &self.spec.divisions())
            .field("process_grid", &self.partition.process_grid())
            .field("rank", &self.rank)
            .field("config", &self.config)
            .field("cutoff_radius", &self.cutoff_radius)
            .field("spectrum", &self.spectrum)
            .finish_non_exhaustive()
    }
}

/// Fails on every rank if `local` failed on any rank, so that no rank enters a collective alone.
fn agree(comm: &MpiComm, local: Result<(), GridError>) -> Result<(), GridError> {
    let mut failed = [0u64];
    comm.allreduce_ordered(&[u64::from(local.is_err())], &mut failed);
    local?;
    if failed[0] != 0 {
        return Err(GridError::PeerRankFailed);
    }
    Ok(())
}

/// Checks collectively that every rank passed the same `n_spin` before local preflight or
/// collective FFT plans run.
fn agree_spin_count(comm: &MpiComm, n_spin: usize, context: &str) -> Result<(), GridError> {
    let counts = comm.allgather_count(n_spin);
    if let Some((peer_rank, peer_n_spin)) = counts
        .iter()
        .copied()
        .enumerate()
        .find(|&(_, c)| c != n_spin)
    {
        return Err(GridError::GridMismatch {
            detail: format!(
                "{context}: spin count mismatch across MPI ranks \
                 (rank {} has n_spin = {n_spin}, rank {peer_rank} has n_spin = {peer_n_spin})",
                comm.rank()
            ),
        });
    }
    Ok(())
}

/// Logical pencil ranges `[r_3, r_2, r_1]` in grid axis order `[r_1, r_2, r_3]`.
fn grid_order(ranges: &[Range<usize>; 3]) -> [Range<usize>; 3] {
    [ranges[2].clone(), ranges[1].clone(), ranges[0].clone()]
}

impl SpinStage {
    /// Collective.
    fn new(
        pencil: &Arc<Pencil<3, 2>>,
        spectrum: SpectrumKind,
        n_spin: usize,
    ) -> Result<Self, GridError> {
        let selection = match spectrum {
            // `N_3/2 + 1` (axis 0) was transformed locally.
            // INVARIANT: axes 1 and 2 are distinct and below 3, so the selection is valid.
            SpectrumKind::HalfLastAxis => {
                AxisSelection::from_indices([1, 2]).expect("valid axis selection")
            }
            SpectrumKind::Full => AxisSelection::all(),
        };
        let layout = DistributedLayout {
            permute_dims: false,
            ..DistributedLayout::default()
        };
        let plan = C2cPlan::<f64, 3, 2>::from_pencil_with_selection_and_layout(
            Arc::clone(pencil),
            ExtraShape::new([n_spin])?,
            selection,
            layout,
        )?;
        let work = plan.allocate_out_of_place_workspace()?;
        let layers = plan.allocate_input()?;
        let modes = plan.allocate_output()?;
        Ok(Self {
            plan,
            work,
            layers,
            modes,
            remaps: None,
        })
    }

    /// Collective.
    fn remaps(&mut self) -> Result<&mut (Remap, Remap), GridError> {
        if self.remaps.is_none() {
            let prepare = |from: &Arc<Pencil<3, 2>>, to: &Arc<Pencil<3, 2>>| {
                Remap::prepare(
                    Arc::clone(from),
                    Arc::clone(to),
                    self.plan.extra_shape().clone(),
                    [1; 3],
                    [0; 3],
                    Complex::new(0.0, 0.0),
                )
            };
            let input = self.plan.input_pencil();
            let output = self.plan.output_pencil();
            self.remaps = Some((prepare(output, input)?, prepare(input, output)?));
        }
        Ok(self.remaps.as_mut().expect("just initialized"))
    }

    /// Unnormalized forward transform of `real` (`n_spin` local real pencils) into `self.modes`.
    fn forward(&mut self, line: Option<&mut LineR2c>, real: &[f64]) -> Result<(), GridError> {
        match line {
            Some(line) => line.plan.forward(
                real,
                self.layers.as_mut_slice(),
                &mut line.real_line,
                &mut line.scratch,
            )?,
            None => {
                for (dst, &src) in self.layers.as_mut_slice().iter_mut().zip(real) {
                    *dst = Complex::new(src, 0.0);
                }
            }
        }
        self.plan
            .forward(&self.layers, &mut self.modes, &mut self.work)?;
        Ok(())
    }

    /// Unnormalized inverse transform (real part) of `self.modes` into `real`.
    fn backward(
        &mut self,
        line: Option<&mut LineR2c>,
        n3: usize,
        real: &mut [f64],
    ) -> Result<(), GridError> {
        self.plan
            .backward(&self.modes, &mut self.layers, &mut self.work)?;
        match line {
            Some(line) => {
                for z in self.layers.as_mut_slice().chunks_exact_mut(n3 / 2 + 1) {
                    // INVARIANT: taking the real part of the inverse DFT drops Im at the
                    // self-conjugate endpoints (DC and even Nyquist), which the strict C2R
                    // transform requires to be zero (same step as the local solver).
                    z[0].im = 0.0;
                    if n3.is_multiple_of(2) {
                        z[n3 / 2].im = 0.0;
                    }
                }
                line.plan.backward(
                    self.layers.as_mut_slice(),
                    real,
                    &mut line.complex_line,
                    &mut line.scratch,
                )?;
            }
            None => {
                for (dst, src) in real.iter_mut().zip(self.layers.as_slice()) {
                    *dst = src.re;
                }
            }
        }
        Ok(())
    }
}

impl MpiPoissonSolver {
    /// Builds a solver with half-spectrum storage along axis 3
    /// ([`SpectrumKind::HalfLastAxis`]) for fields distributed by `partition`
    /// (`data-structures.md` §3, §7.1). Collective on `comm`.
    ///
    /// # Errors
    ///
    /// Same as [`Self::with_spectrum`].
    pub fn new(
        comm: &MpiComm,
        spec: Arc<GridSpec>,
        partition: Arc<GridPartition>,
        config: PoissonConfig,
    ) -> Result<Self, GridError> {
        Self::with_spectrum(comm, spec, partition, config, SpectrumKind::HalfLastAxis)
    }

    /// Builds a solver with an explicit [`SpectrumKind`]. Collective on `comm`.
    ///
    /// # Errors
    ///
    /// * [`GridError::InvalidParameter`] if `config.cutoff` has an invalid explicit radius.
    /// * [`GridError::GridMismatch`] if `partition` does not have the divisions of `spec`.
    /// * [`GridError::CommMismatch`] if `partition.n_ranks() != comm.size()`.
    /// * [`GridError::PeerRankFailed`] if one of the above happened on another rank only.
    /// * [`GridError::PencilTopology`], [`GridError::Pencil`], [`GridError::DistributedFft`] or
    ///   [`GridError::LocalR2cFft`] if pencil-rs cannot build the plans.
    pub fn with_spectrum(
        comm: &MpiComm,
        spec: Arc<GridSpec>,
        partition: Arc<GridPartition>,
        config: PoissonConfig,
        spectrum: SpectrumKind,
    ) -> Result<Self, GridError> {
        let radius = config.cutoff.effective_radius(&spec);
        let local = if partition.divisions() != spec.divisions() {
            Err(GridError::GridMismatch {
                detail: format!(
                    "MpiPoissonSolver: partition divisions {:?} != GridSpec divisions {:?}",
                    partition.divisions(),
                    spec.divisions()
                ),
            })
        } else if partition.n_ranks() != comm.size() {
            Err(GridError::CommMismatch {
                detail: format!(
                    "MpiPoissonSolver: partition n_ranks ({}) != comm.size() ({})",
                    partition.n_ranks(),
                    comm.size()
                ),
            })
        } else {
            radius
                .as_ref()
                .map(|_| ())
                .map_err(|e| GridError::InvalidParameter {
                    detail: e.to_string(),
                })
        };
        agree(comm, local)?;
        let cutoff_radius = radius?;

        let [n1, n2, n3] = spec.divisions();
        let [_, _, n3_recip] = spectrum.recip_divisions(spec.divisions());
        let recip_partition = Arc::new(partition.with_axis2_len(n3_recip)?);
        // pencil-fft takes only its default input decomposition: topology axis 0 splits pencil
        // axis 1 (`N_2`), topology axis 1 splits pencil axis 2 (`N_1`). So the topology is
        // `[p1, p0]`, and rank `c0 * p1 + c1` of `comm` needs coordinates `[c1, c0]`. The MPI
        // Cartesian topology numbers ranks row-major without reordering, so reorder the ranks
        // by `c1 * p0 + c0` first. Like `GridPartition`, `Pencil::new_default` uses the floor
        // partition, so layouts with `(p0 == 1 || n1 == 1) && (p1 == 1 || n2 == 1)` (such as
        // `[1, 4, 5]` on `[2, 1]`) are accepted as-is, leaving rank `[p0 - 1, p1 - 1]` with all
        // cells and the remaining ranks with empty pencils.
        let [p0, p1] = partition.process_grid();
        let rank = comm.rank();
        let [c0, c1] = partition.rank_coords(rank);
        let key = i32::try_from(c1 * p0 + c0).expect("MPI ranks fit in i32");
        let reordered = comm.split(0, key);
        let topology = MpiTopology::<2>::new(reordered.communicator(), [p1, p0])?;
        let pencil = Pencil::<3, 2>::new_default(topology, [n3_recip, n2, n1])?;
        debug_assert_eq!(
            grid_order(pencil.local_ranges()),
            recip_partition.local_ranges(rank)
        );

        let line = match spectrum {
            SpectrumKind::HalfLastAxis => {
                let plan = LocalR2cPlan::<f64>::new(n3)?;
                Some(LineR2c {
                    real_line: vec![0.0; plan.real_len()],
                    complex_line: vec![Complex::new(0.0, 0.0); plan.complex_len()],
                    scratch: vec![Complex::new(0.0, 0.0); plan.scratch_len()],
                    plan,
                })
            }
            SpectrumKind::Full => None,
        };
        let one_spin = SpinStage::new(&pencil, spectrum, 1)?;
        Ok(Self {
            spec,
            config,
            cutoff_radius,
            spectrum,
            partition,
            recip_partition,
            rank,
            pencil,
            line,
            one_spin,
            two_spin: None,
        })
    }

    /// Resolved spherical Coulomb cutoff radius `R_c` (bohr), or `None` for the periodic kernel.
    pub fn cutoff_radius(&self) -> Option<f64> {
        self.cutoff_radius
    }

    fn check_real(
        &self,
        comm: &MpiComm,
        field: &RealField,
        context: &str,
    ) -> Result<(), GridError> {
        if field.spec() != &self.spec || field.partition() != &self.partition {
            return Err(GridError::GridMismatch {
                detail: format!("{context}: field grid or partition does not match the solver"),
            });
        }
        check_comm(comm, field.rank(), self.partition.n_ranks())?;
        check_comm(comm, self.rank, self.partition.n_ranks())
    }

    /// The stage and line transform for `n_spin` (`1` or `2`, validated by the field types).
    /// Collective the first time `n_spin == 2` is requested.
    fn stage(
        &mut self,
        n_spin: usize,
    ) -> Result<(&mut SpinStage, Option<&mut LineR2c>), GridError> {
        validate_spin_count(n_spin)?;
        let stage = if n_spin == 1 {
            &mut self.one_spin
        } else {
            if self.two_spin.is_none() {
                self.two_spin = Some(SpinStage::new(&self.pencil, self.spectrum, 2)?);
            }
            self.two_spin.as_mut().expect("just initialized")
        };
        Ok((stage, self.line.as_mut()))
    }
}

impl PoissonSolver<MpiComm> for MpiPoissonSolver {
    fn spec(&self) -> &Arc<GridSpec> {
        &self.spec
    }

    fn config(&self) -> PoissonConfig {
        self.config
    }

    fn spectrum_kind(&self) -> SpectrumKind {
        self.spectrum
    }

    fn forward_fft(&mut self, comm: &MpiComm, input: &RealField) -> Result<RecipField, GridError> {
        let n_spin = input.n_spin();
        agree_spin_count(comm, n_spin, "MpiPoissonSolver::forward_fft")?;
        let local = self
            .check_real(comm, input, "MpiPoissonSolver::forward_fft")
            .and_then(|()| check_real_finite(input.raw_data()));
        agree(comm, local)?;

        let inv_ng = 1.0 / (self.spec.n_points() as f64);
        let (stage, line) = self.stage(n_spin)?;
        stage.forward(line, input.raw_data())?;
        stage.remaps()?;
        let (to_layers, _) = stage.remaps.as_mut().expect("just initialized");
        to_layers.apply_views(stage.modes.view(), stage.layers.view_mut())?;
        let data = stage
            .layers
            .as_slice()
            .iter()
            .map(|&z| z * inv_ng)
            .collect();
        RecipField::from_data(
            Arc::clone(&self.spec),
            Arc::clone(&self.recip_partition),
            self.rank,
            n_spin,
            self.spectrum,
            self.config.g_convention,
            data,
        )
    }

    fn inverse_fft(
        &mut self,
        comm: &MpiComm,
        input: &RecipField,
        real_partition: Arc<GridPartition>,
    ) -> Result<RealField, GridError> {
        let n_spin = input.n_spin();
        agree_spin_count(comm, n_spin, "MpiPoissonSolver::inverse_fft")?;
        let local = if input.spec() != &self.spec
            || input.spectrum() != self.spectrum
            || input.partition() != &self.recip_partition
            || real_partition != self.partition
        {
            Err(GridError::GridMismatch {
                detail: "MpiPoissonSolver::inverse_fft: input grid, spectrum or partition does \
                         not match the solver"
                    .to_string(),
            })
        } else {
            check_comm(comm, input.rank(), self.partition.n_ranks())
                .and_then(|()| check_comm(comm, self.rank, self.partition.n_ranks()))
                .and_then(|()| check_complex_finite(input.raw_data()))
        };
        agree(comm, local)?;

        let n3 = self.spec.divisions()[2];
        let mut output =
            RealField::zeros(Arc::clone(&self.spec), real_partition, self.rank, n_spin)?;
        let (stage, line) = self.stage(n_spin)?;
        stage
            .layers
            .as_mut_slice()
            .copy_from_slice(input.raw_data());
        stage.remaps()?;
        let (_, to_modes) = stage.remaps.as_mut().expect("just initialized");
        to_modes.apply_views(stage.layers.view(), stage.modes.view_mut())?;
        stage.backward(line, n3, output.raw_data_mut())?;
        Ok(output)
    }

    fn solve_into(
        &mut self,
        comm: &MpiComm,
        delta_n: &RealField,
        potential_out: &mut RealField,
    ) -> Result<f64, GridError> {
        let local = self
            .check_real(comm, delta_n, "MpiPoissonSolver::solve_into (delta_n)")
            .and_then(|()| {
                self.check_real(
                    comm,
                    potential_out,
                    "MpiPoissonSolver::solve_into (potential_out)",
                )
            })
            .and_then(|()| {
                for n_spin in [delta_n.n_spin(), potential_out.n_spin()] {
                    if n_spin != 1 {
                        return Err(GridError::InvalidSpinCount { n_spin });
                    }
                }
                check_real_finite(delta_n.raw_data())
            });
        agree(comm, local)?;

        let spec = Arc::clone(&self.spec);
        let g_convention = self.config.g_convention;
        let cutoff_radius = self.cutoff_radius;
        let spectrum = self.spectrum;
        let inv_ng = 1.0 / (spec.n_points() as f64);
        let spin0 = Spin::new(0);

        let (stage, mut line) = self.stage(1)?;
        stage.forward(line.as_deref_mut(), delta_n.spin_slice(spin0))?;
        let modes = grid_order(stage.plan.output_pencil().local_ranges());
        let apply = match spectrum {
            SpectrumKind::HalfLastAxis => apply_kernel_half,
            SpectrumKind::Full => apply_kernel_full,
        };
        apply(
            &spec,
            g_convention,
            cutoff_radius,
            inv_ng,
            &modes,
            stage.modes.as_mut_slice(),
        );
        stage.backward(
            line,
            spec.divisions()[2],
            potential_out.spin_slice_mut(spin0),
        )?;

        let ip = delta_n.inner_product(comm, potential_out)?;
        Ok(0.5 * spec.voxel_volume() * ip)
    }
}
