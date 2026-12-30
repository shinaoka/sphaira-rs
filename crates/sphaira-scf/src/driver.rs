//! Collinear `Cluster` and `Band` SCF driver (`density-mixing.md`, "Overview of the SCF
//! loop"; `data-structures.md` §8).
//!
//! One iteration is the sequence of stages: Hamiltonian of the input density, Hamiltonian mixing
//! (first stage of `RMM-DIIS`), eigenproblem and output density matrix (`f64` for `Cluster` or
//! `1 1 1` k-grid, `Complex<f64>` for `Band`), output density and energy terms, convergence check,
//! mixing (`ρ` for `Simple`/`RMM-DIIS`, or `n_out(r) -> FFT -> mix -> inverse FFT -> n_in` for
//! `Kerker`/`RMM-DIISK`), next input density.
//!
//! The energy terms of an iteration are evaluated with the output density matrix: traces with
//! `ρ_out`, grid terms with the density built from `ρ_out`.

use std::sync::Arc;

use num_complex::Complex;
use sphaira_atomdata::{GlobalTables, SpeciesData};
use sphaira_blocks::BlockMatrix;
use sphaira_comm::{Comm, Spin};
use sphaira_grid::{
    AtomSpheres, AtomicXcCorrection, AtomicXcQuadrature, ConstantFields, GgaGradient,
    GgaGradientRule, GridPartition, GridSpec, HaloPlan, LocalPoissonSolver, OrbitalPrecision,
    PccOpenCore, PoissonConfig, PoissonSolver, RealField, RecipField, SpeciesGridTables,
    SpherePlan, XcFunctional, XcGridOutput, ZetaClampRule, build_electron_density,
    build_grid_matrix_elements_add_into, compute_atomic_xc_correction, compute_u_h1, compute_u_xc,
    compute_xc_grid,
};
use sphaira_structure::{
    AtomPartition, FrozenSettings, KGridMethod, KMesh, KTaskPartition, OrbitalLayout, PairGraph,
    Structure,
};
use sphaira_twocenter::{
    H0Matrices, PairEnergy, TwoCenterTables, VnaOverlapPrecision, VnaParams, compute_h0,
    compute_pair_energy, compute_screening_factors,
};

use crate::eigen::Regularization;
use crate::energy::{
    EnergyTerms, atom_spin_populations, spin_density_integral, total_density_integral, trace,
};
use crate::error::ScfError;
use crate::forces::FinalState;
use crate::mixing::{Mixer, MixingParams};
use crate::occupation::{Occupations, thermal_energy};
use crate::stage::{EigenStage, SolverPath, StageScalar, StepParams};

/// Run parameters of [`Scf`].
#[derive(Clone, Debug, PartialEq)]
pub struct ScfParams {
    /// `scf.XcType`.
    pub xc: XcFunctional,
    /// `scf.EigenvalueSolver` (`Cluster` or `Band`).
    pub solver: SolverPath,
    /// `scf.Kgrid`; ignored for `Cluster`, and `[1, 1, 1]` with `Band` switches to the real
    /// `Cluster` path (`kpoints-bloch.md`).
    pub kgrid: [usize; 3],
    /// `scf.Generation.Kpoint` (`GCenter` or `Regular`).
    pub kgrid_method: KGridMethod,
    /// `scf.SpinPolarization`: `false` for non-spin-polarized (`n_spin = 1`), `true` for collinear
    /// spin-polarized (`n_spin = 2`).
    pub spin_polarized: bool,
    /// Per-species `scf.pcc.opencore` flags; empty defaults to [`PccOpenCore::Balanced`] for every
    /// species.
    pub pcc_open_core: Vec<PccOpenCore>,
    /// `scf.energycutoff` in Ry; ignored when `ngrid` is set.
    pub energy_cutoff_ry: f64,
    /// `scf.Ngrid`.
    pub ngrid: Option<[usize; 3]>,
    /// `scf.fixed.grid`: grid origin in bohr; `None` for the default origin, which follows the
    /// centroid of the atoms (`grid-poisson-xc.md` §1.4). Fix it to compare the energies of
    /// displaced atoms, for example with [`Scf::forces`].
    pub grid_origin: Option<[f64; 3]>,
    /// `scf.ElectronicTemperature` in K.
    pub temperature: f64,
    /// `scf.system.charge` (positive removes electrons).
    pub charge: f64,
    /// `scf.maxIter`.
    pub max_iterations: usize,
    /// `scf.criterion` in Hartree.
    pub criterion: f64,
    /// `scf.ProExpn.VNA`: neutral-atom potential by projector expansion (`true`) or on the grid.
    pub vna_projector: bool,
    /// Number of Lebedev angular points for the atom-centered atomic-density XC correction
    /// (`scf.Num.Leb.Grid`, `grid-poisson-xc.md` §4.7). The default is
    /// [`sphaira_grid::DEFAULT_LEBEDEV_POINTS`] (`590`); other values must be in
    /// [`sphaira_grid::SUPPORTED_LEBEDEV_ORDERS`].
    pub n_lebedev: usize,
    /// Precision of the projector overlaps of the neutral-atom expansion (`neutral-atom.md` §1.5).
    /// `F32` is the reference's storage; its rounding (about `1e-8` Ha in `Utot`) limits finite
    /// differences of the energy, for which `F64` is needed.
    pub vna_overlap_precision: VnaOverlapPrecision,
    /// Precision of the orbital values on the grid; `F32` is the reference's storage.
    pub orbital_precision: OrbitalPrecision,
    /// `ζ` clamp rule for `LSDA-PW` and `GGA-PBE` correlation (`grid-poisson-xc.md` §4.3).
    /// Defaults to the symmetric rule with bound [`sphaira_grid::DEFAULT_ZETA_BOUND`]; select
    /// [`ZetaClampRule::Reference`] for comparisons with the reference fixtures. Ignored by
    /// `LDA` and `LSDA-CA`.
    pub zeta_clamp: ZetaClampRule,
    /// GGA density-gradient rule (`grid-poisson-xc.md` §4.5). Defaults to the orientation-independent
    /// Voronoi-neighbour rule; select [`GgaGradientRule::Fit27`] for comparisons with the reference
    /// fixtures.
    pub gga_gradient: GgaGradientRule,
    /// Optional fixed Voronoi face coefficients `c_d` from an unstrained grid, in the 27-point
    /// stencil order of [`GgaGradient::weights`] (`grid-poisson-xc.md` §4.5.3). Used by
    /// finite-difference stress tests and cell optimization to hold `c_d` fixed under strain.
    /// `None` recomputes them from the grid metric. Must be `None` unless `gga_gradient` is
    /// [`GgaGradientRule::Voronoi`].
    pub gga_voronoi_coefficients: Option<[f64; 27]>,
    /// `scf.Mixing.*`.
    pub mixing: MixingParams,
}

impl ScfParams {
    /// Number of spin channels (`1` when `spin_polarized == false`, `2` when `true`).
    pub const fn n_spin(&self) -> usize {
        if self.spin_polarized { 2 } else { 1 }
    }
}

/// What one iteration reports.
#[derive(Clone, Debug, PartialEq)]
pub struct IterationRecord {
    /// Iteration number `n >= 1`.
    pub iteration: usize,
    /// NormRD after this iteration (square root of the most recent squared norm).
    pub norm_rd: f64,
    /// Simple-mixing weight after this iteration ([`Mixer::weight`]).
    pub mixing_weight: f64,
    /// Mulliken population of each atom (both spins) of the output density matrix.
    pub populations: Vec<f64>,
    /// Per-atom spin-resolved Mulliken populations `[up, down]` (`up + down == populations[i]`,
    /// `up - down` is the local spin moment in `μ_B`).
    pub spin_populations: Vec<[f64; 2]>,
    /// Total spin magnetic moment `Σ_I (q_I^↑ - q_I^↓)` in `μ_B`.
    pub total_spin_moment: f64,
    /// Chemical potential in Hartree.
    pub mu: f64,
    /// Per-channel band energies `[up, down]` in Hartree (`band_energy_spin[0] +
    /// band_energy_spin[1] == energy.u_ele`).
    pub band_energy_spin: [f64; 2],
    /// Energy terms of the output density matrix.
    pub energy: EnergyTerms,
}

/// Result of [`Scf::run`].
#[derive(Clone, Debug)]
pub struct ScfResult {
    /// Whether the criterion was met within `scf.maxIter`.
    pub converged: bool,
    /// One record per iteration.
    pub history: Vec<IterationRecord>,
    /// Output density matrix of the last iteration (per spin).
    pub density: BlockMatrix<f64>,
    /// Energy-weighted density matrix, density and potentials of [`Self::density`], used by
    /// [`Scf::forces`] and [`Scf::forces_and_stress`]; `None` if no iteration ran.
    pub final_state: Option<FinalState>,
    /// Number of eigenvalues of `S` that the regularization modified, over all k points
    /// (`generalized-eigen.md`, "Reporting"). The forces and the stress are not derivatives of
    /// the free energy unless it is `0`.
    pub overlap_modified: usize,
}

/// Structure-dependent data of a collinear `Cluster` or `Band` SCF, built once per geometry.
///
/// All methods taking a communicator are collective.
pub struct Scf<'a> {
    pub(crate) structure: &'a Structure,
    pub(crate) species: &'a [SpeciesData],
    pub(crate) params: ScfParams,
    pub(crate) tables: TwoCenterTables,
    pub(crate) frozen: FrozenSettings,
    pub(crate) grid_tables: Vec<SpeciesGridTables>,
    pub(crate) open_core: Vec<PccOpenCore>,
    mesh: KMesh,
    solver_path: SolverPath,
    n_electrons: f64,
    graph: Arc<PairGraph>,
    matrices: H0Matrices,
    pairs: PairEnergy,
    pub(crate) spheres: AtomSpheres,
    pub(crate) plan: SpherePlan,
    grid_partition: Arc<GridPartition>,
    pub(crate) fields: ConstantFields,
    pub(crate) correction: AtomicXcCorrection,
    pub(crate) halo: HaloPlan,
    pub(crate) gga_gradient: Option<GgaGradient>,
    pub(crate) poisson: LocalPoissonSolver,
}

/// Compatibility alias for [`Scf`].
pub type ClusterScf<'a> = Scf<'a>;

impl std::fmt::Debug for Scf<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Scf")
            .field("params", &self.params)
            .field("solver_path", &self.solver_path)
            .field("n_k", &self.mesh.n_k())
            .field("n_electrons", &self.n_electrons)
            .field("n_pairs", &self.graph.n_pairs())
            .finish_non_exhaustive()
    }
}

/// Potentials of one input density.
struct Potentials {
    delta_v_h: RealField,
    xc: XcGridOutput,
}

impl<'a> Scf<'a> {
    /// Builds the pair graph, k mesh, `S`, `H0`, the pair energies, the grid with its plans and
    /// constant fields, and the atomic-density XC correction.
    ///
    /// # Errors
    ///
    /// - [`ScfError::Input`] if `params.spin_polarized` is combined with a functional that does
    ///   not support spin polarization, or if `params.pcc_open_core` is neither empty nor of
    ///   length `species.len()`.
    /// - Errors of the structure, k-mesh, two-center and grid builders.
    pub fn new<C: Comm>(
        structure: &'a Structure,
        species: &'a [SpeciesData],
        params: ScfParams,
        comm: &C,
    ) -> Result<Self, ScfError> {
        let n_spin = params.n_spin();
        if params.spin_polarized && !params.xc.supports_spin_polarized() {
            return Err(ScfError::Input {
                detail: "scf.XcType LDA cannot be combined with scf.SpinPolarization on; use LSDA-CA, LSDA-PW or GGA-PBE"
                    .to_string(),
            });
        }
        let open_core = if params.pcc_open_core.is_empty() {
            vec![PccOpenCore::Balanced; species.len()]
        } else if params.pcc_open_core.len() == species.len() {
            params.pcc_open_core.clone()
        } else {
            return Err(ScfError::Input {
                detail: format!(
                    "pcc_open_core length ({}) must be 0 or match species.len() ({})",
                    params.pcc_open_core.len(),
                    species.len()
                ),
            });
        };
        let mesh = match params.solver {
            SolverPath::Cluster => KMesh::gamma(),
            SolverPath::Band => KMesh::generate(params.kgrid, params.kgrid_method, true)?,
        };
        let solver_path = SolverPath::select(params.solver, &mesh);

        let layout = Arc::new(OrbitalLayout::new(structure, species)?);
        let graph = Arc::new(PairGraph::from_species(structure, species)?);
        let atoms = Arc::new(AtomPartition::new(structure, &layout, &graph, comm.size())?);
        let global = GlobalTables::new(species);
        let tables = TwoCenterTables::build_with_params(
            species,
            *global.bessel_params(),
            VnaParams {
                buffer_l: global
                    .neutral_atom_l_max()
                    .saturating_sub(global.l_max_basis()),
                overlap_precision: params.vna_overlap_precision,
                ..VnaParams::default()
            },
        )?;
        let matrices = compute_h0(
            structure,
            Arc::clone(&graph),
            Arc::clone(&layout),
            Arc::clone(&atoms),
            comm.rank(),
            n_spin,
            &tables,
        )?;
        let screening = compute_screening_factors(&tables.electrostatics)?;
        let frozen = FrozenSettings::new(None, None, species.len(), Some(screening))?;
        let pairs = compute_pair_energy(
            structure,
            &graph,
            &atoms,
            &tables.electrostatics,
            &frozen,
            comm,
        )?;

        let spec = Arc::new(match params.ngrid {
            Some(divisions) => GridSpec::from_divisions(structure, divisions, params.grid_origin)?,
            None => GridSpec::from_energy_cutoff(
                structure,
                params.energy_cutoff_ry,
                params.grid_origin,
            )?,
        });
        let grid_partition = Arc::new(GridPartition::new(spec.divisions(), comm.size())?);
        let spheres = AtomSpheres::new(
            Arc::clone(&spec),
            structure,
            species,
            Arc::clone(&atoms),
            comm.rank(),
            params.orbital_precision,
        )?;
        let plan = SpherePlan::build(comm, Arc::clone(&grid_partition), &spheres)?;
        let grid_tables = species
            .iter()
            .zip(&tables.electrostatics)
            .map(|(s, e)| SpeciesGridTables::from_electrostatics(s, e))
            .collect::<Result<Vec<_>, _>>()?;
        let fields = ConstantFields::build(
            comm,
            structure,
            &grid_tables,
            &open_core,
            &spheres,
            &plan,
            n_spin,
            !params.vna_projector,
        )?;
        let correction = compute_atomic_xc_correction(
            comm,
            structure,
            &graph,
            &atoms,
            &grid_tables,
            &fields.atomic_density,
            &fields.pcc_density,
            AtomicXcQuadrature {
                n_lebedev: params.n_lebedev,
                ..AtomicXcQuadrature::default()
            },
        )?;
        let halo = HaloPlan::build(comm, Arc::clone(&grid_partition))?;
        let gga_gradient = if params.xc.is_gga() {
            match (params.gga_gradient, params.gga_voronoi_coefficients) {
                (GgaGradientRule::Voronoi, Some(coefficients)) => {
                    Some(GgaGradient::voronoi_with_fixed_coefficients(
                        *spec.step_vectors(),
                        coefficients,
                    )?)
                }
                (_, Some(_)) => {
                    return Err(ScfError::Input {
                        detail:
                            "gga_voronoi_coefficients is only valid with gga_gradient = voronoi"
                                .to_string(),
                    });
                }
                (rule, None) => Some(GgaGradient::from_grid_spec(&spec, rule)?),
            }
        } else {
            if params.gga_voronoi_coefficients.is_some() {
                return Err(ScfError::Input {
                    detail: "gga_voronoi_coefficients is only valid for GGA-PBE".to_string(),
                });
            }
            None
        };
        let poisson = LocalPoissonSolver::new(spec, PoissonConfig::default())?;

        let n_valence: f64 = structure
            .species_ids()
            .iter()
            .map(|s| species[s.index()].valence_charge())
            .sum();
        let n_electrons = n_valence - params.charge;
        Ok(Self {
            structure,
            species,
            params,
            tables,
            frozen,
            grid_tables,
            open_core,
            mesh,
            solver_path,
            n_electrons,
            graph,
            matrices,
            pairs,
            spheres,
            plan,
            grid_partition,
            fields,
            correction,
            halo,
            gga_gradient,
            poisson,
        })
    }

    /// Number of electrons `N_e`.
    pub fn n_electrons(&self) -> f64 {
        self.n_electrons
    }

    /// Grid division numbers.
    pub fn grid_divisions(&self) -> [usize; 3] {
        self.spheres.spec().divisions()
    }

    /// Grid origin in bohr, usable as [`ScfParams::grid_origin`] of a displaced structure.
    pub fn grid_origin(&self) -> [f64; 3] {
        self.spheres.spec().origin()
    }

    /// The GGA density-gradient operator of this grid (`grid-poisson-xc.md` §4.5), or `None` for
    /// the LDA and LSDA functionals.
    pub fn gga_gradient(&self) -> Option<&GgaGradient> {
        self.gga_gradient.as_ref()
    }

    /// Irreducible k-point mesh.
    pub fn kmesh(&self) -> &KMesh {
        &self.mesh
    }

    /// Active solver path (`Cluster` for real Γ-point arithmetic, `Band` for complex k-point
    /// arithmetic).
    pub fn solver_path(&self) -> SolverPath {
        self.solver_path
    }

    /// Atom-centered atomic-density XC quadrature with the configured angular grid.
    pub(crate) fn atomic_xc_quadrature(&self) -> AtomicXcQuadrature {
        AtomicXcQuadrature {
            n_lebedev: self.params.n_lebedev,
            ..AtomicXcQuadrature::default()
        }
    }

    /// `δn = n - n^a`, where `n = 2 n_0` (`n_spin = 1`) or `n = n_↑ + n_↓` (`n_spin = 2`).
    pub(crate) fn difference_density(&self, density: &RealField) -> Result<RealField, ScfError> {
        let mut delta_n = self.fields.atomic_density.clone();
        delta_n.scale_mut(-1.0);
        if density.n_spin() == 1 {
            delta_n.axpy_mut(2.0, density)?;
        } else {
            let dst = delta_n.spin_slice_mut(Spin::new(0));
            let up = density.spin_slice(Spin::new(0));
            let dn = density.spin_slice(Spin::new(1));
            for ((d, &u), &v) in dst.iter_mut().zip(up).zip(dn) {
                *d += u + v;
            }
        }
        Ok(delta_n)
    }

    fn potentials<C: Comm>(
        &mut self,
        density: &RealField,
        comm: &C,
    ) -> Result<Potentials, ScfError> {
        let delta_n = self.difference_density(density)?;
        let delta_v_h = self.poisson.solve(comm, &delta_n)?.potential;
        let gga_ctx = self
            .gga_gradient
            .as_ref()
            .map(|gradient| (&self.halo, gradient));
        let xc = compute_xc_grid(
            comm,
            self.params.xc,
            density,
            &self.fields.pcc_density,
            gga_ctx,
            self.params.zeta_clamp,
        )?;
        Ok(Potentials { delta_v_h, xc })
    }

    fn hamiltonian<C: Comm>(
        &self,
        potentials: &Potentials,
        comm: &C,
    ) -> Result<BlockMatrix<f64>, ScfError> {
        let local = self.local_potential(&potentials.delta_v_h, &potentials.xc.v_xc);
        let mut h = if self.params.vna_projector {
            self.matrices.h0.clone()
        } else {
            self.matrices.kinetic.axpy(1.0, &self.matrices.v_nl)?
        };
        build_grid_matrix_elements_add_into(
            comm,
            self.structure,
            self.species,
            &self.spheres,
            &self.plan,
            &local,
            &mut h,
        )?;
        Ok(h)
    }

    fn density<C: Comm>(&self, rho: &BlockMatrix<f64>, comm: &C) -> Result<RealField, ScfError> {
        Ok(build_electron_density(
            comm,
            self.structure,
            self.species,
            &self.spheres,
            &self.plan,
            rho,
        )?)
    }

    /// Energy terms of the output density matrix `rho` with density `out`, whose potentials are
    /// `out_potentials`; `h_potentials` are those of the Hamiltonian (double counting).
    fn energy<C: Comm>(
        &self,
        occupations: &Occupations,
        rho: &BlockMatrix<f64>,
        out: &RealField,
        out_potentials: &Potentials,
        h_potentials: &Potentials,
        comm: &C,
    ) -> Result<EnergyTerms, ScfError> {
        let u_xc = compute_u_xc(
            comm,
            out,
            &self.fields.pcc_density,
            &out_potentials.xc.eps_xc,
            Some(&self.correction),
        )?;
        let u_na = match (&self.fields.v_na, self.params.vna_projector) {
            (Some(v_na), false) => total_density_integral(out, v_na, comm),
            _ => trace(rho, &self.matrices.v_na, comm)?,
        };
        Ok(EnergyTerms {
            u_ele: occupations.band_energy,
            entropy_energy: thermal_energy(self.params.temperature) * occupations.entropy,
            u_kin: trace(rho, &self.matrices.kinetic, comm)?,
            u_h0: self.pairs.u_h0,
            u_h1: compute_u_h1(
                comm,
                out,
                &self.fields.atomic_density,
                &out_potentials.delta_v_h,
            )?,
            u_na,
            u_nl: trace(rho, &self.matrices.v_nl, comm)?,
            u_xc0: u_xc.u_xc0,
            u_xc1: u_xc.u_xc1,
            u_core: self.pairs.u_core,
            double_counting_hartree: total_density_integral(out, &h_potentials.delta_v_h, comm),
            double_counting_xc: spin_density_integral(out, &h_potentials.xc.v_xc, comm),
        })
    }

    /// Runs the SCF from the atomic densities with the default round-robin [`KTaskPartition`],
    /// calling `report` after every iteration.
    ///
    /// Convergence (`density-mixing.md` §5): `n >= 2`, `|ΔU_ele| < c` and `N < 10 c`, checked
    /// before mixing with the most recent squared norm `N`.
    ///
    /// # Errors
    ///
    /// Errors of the stages. Not converging within `scf.maxIter` is not an error.
    pub fn run<C: Comm>(
        &mut self,
        comm: &C,
        report: impl FnMut(&IterationRecord),
    ) -> Result<ScfResult, ScfError> {
        let tasks = KTaskPartition::new(self.mesh.n_k(), self.params.n_spin(), comm.size())?;
        self.run_with_k_partition(tasks, comm, report)
    }

    /// Runs the SCF using an explicit [`KTaskPartition`] for distributing k points over ranks.
    ///
    /// # Errors
    ///
    /// Errors of the stages, including [`ScfError::Input`] if `tasks` does not match the k mesh
    /// or communicator size.
    pub fn run_with_k_partition<C: Comm>(
        &mut self,
        tasks: KTaskPartition,
        comm: &C,
        report: impl FnMut(&IterationRecord),
    ) -> Result<ScfResult, ScfError> {
        match self.solver_path {
            SolverPath::Cluster => {
                let stage = EigenStage::<f64>::with_partition(
                    &self.matrices.overlap,
                    self.mesh.clone(),
                    tasks,
                    self.params.n_spin(),
                    Regularization::RULE_A,
                    comm,
                )?;
                self.run_stage(stage, comm, report)
            }
            SolverPath::Band => {
                let stage = EigenStage::<Complex<f64>>::with_partition(
                    &self.matrices.overlap,
                    self.mesh.clone(),
                    tasks,
                    self.params.n_spin(),
                    Regularization::RULE_A,
                    comm,
                )?;
                self.run_stage(stage, comm, report)
            }
        }
    }

    fn run_stage<T: StageScalar, C: Comm>(
        &mut self,
        mut stage: EigenStage<T>,
        comm: &C,
        mut report: impl FnMut(&IterationRecord),
    ) -> Result<ScfResult, ScfError> {
        let mut mixer = Mixer::new(self.params.mixing)?;
        let n_orbitals: usize = self.structure.species_ids().iter().fold(0, |acc, s| {
            acc + self.species[s.index()].num_basis_functions()
        });

        let mut input = self.fields.initial_density.clone();
        let mut input_recip: Option<RecipField> = None;

        let mut history: Vec<IterationRecord> = Vec::new();
        let mut density = self.matrices.h0.zeros_like();
        let mut final_state = None;
        let modified: usize = stage.overlap_reports().iter().map(|r| r.n_modified).sum();
        let mut total_modified = [0u64];
        comm.allreduce_ordered(&[modified as u64], &mut total_modified);
        let mut converged = false;
        for n in 1..=self.params.max_iterations {
            let potentials = self.potentials(&input, comm)?;
            let mut h = self.hamiltonian(&potentials, comm)?;
            mixer.mix_hamiltonian(n, &mut h, comm)?;
            let step = stage.step(
                &h,
                &StepParams {
                    n_electrons: self.n_electrons,
                    temperature: self.params.temperature,
                    n_states: T::PATH.number_of_states(self.n_electrons, n_orbitals, n == 1),
                },
                comm,
            )?;
            density = step.density;
            let u_ele = step.occupations.band_energy;
            let band_energy_spin = step.occupations.band_energy_spin;

            let out = self.density(&density, comm)?;
            let out_potentials = self.potentials(&out, comm)?;
            let energy = self.energy(
                &step.occupations,
                &density,
                &out,
                &out_potentials,
                &potentials,
                comm,
            )?;

            converged = n >= 2
                && history
                    .last()
                    .is_some_and(|p| (u_ele - p.energy.u_ele).abs() < self.params.criterion)
                && mixer.norm() < 10.0 * self.params.criterion;
            if !converged {
                if mixer.mixes_recip_density() {
                    let in_g = match input_recip.take() {
                        Some(g) => g,
                        None => self.poisson.forward_fft(comm, &input)?,
                    };
                    let out_g = self.poisson.forward_fft(comm, &out)?;
                    let next_g = mixer.mix_recip_density(n, &in_g, &out_g, comm)?;
                    if n > 1 {
                        input = self.poisson.inverse_fft(
                            comm,
                            &next_g,
                            Arc::clone(&self.grid_partition),
                        )?;
                    }
                    input_recip = Some(next_g);
                } else {
                    let next = mixer.mix_density(n, &density, comm)?;
                    // Unmixed output: its density is already known. All ranks must agree, because
                    // building the density is collective and a rank without atoms sees no change.
                    let mut changed = [0u64];
                    comm.allreduce_ordered(&[u64::from(next != density)], &mut changed);
                    input = if changed[0] == 0 {
                        out.clone()
                    } else {
                        self.density(&next, comm)?
                    };
                }
            }
            let spin_populations = atom_spin_populations(&density, &self.matrices.overlap, comm)?;
            let populations: Vec<f64> = spin_populations.iter().map(|[u, d]| u + d).collect();
            let total_spin_moment: f64 = spin_populations.iter().map(|[u, d]| u - d).sum();
            let record = IterationRecord {
                iteration: n,
                norm_rd: mixer.norm().sqrt(),
                mixing_weight: mixer.weight(),
                populations,
                spin_populations,
                total_spin_moment,
                mu: step.occupations.mu,
                band_energy_spin,
                energy,
            };
            final_state = Some(FinalState {
                energy_density: step.energy_density,
                electron_density: out,
                delta_v_h: out_potentials.delta_v_h,
                v_xc: out_potentials.xc.v_xc,
                xc_grid_energy: out_potentials.xc.grid_energy.total,
            });
            report(&record);
            history.push(record);
            if converged {
                break;
            }
        }
        Ok(ScfResult {
            converged,
            history,
            density,
            final_state,
            overlap_modified: total_modified[0] as usize,
        })
    }
}
