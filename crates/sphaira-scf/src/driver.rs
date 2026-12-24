//! The collinear Cluster SCF (`density-mixing.md`, "Overview of the SCF loop";
//! `data-structures.md` §8), supporting both non-spin-polarized (`n_spin = 1`) and collinear
//! spin-polarized (`n_spin = 2`) calculations.
//!
//! One iteration is the sequence of stages: Hamiltonian of the input density, Hamiltonian mixing
//! (first stage of `RMM-DIIS`), eigenproblem and output density matrix, output density and energy
//! terms, convergence check, mixing (density matrix or reciprocal-space density), next input
//! density.
//!
//! The energy terms of an iteration are evaluated with the output density matrix: traces with
//! `ρ_out`, grid terms with the density built from `ρ_out`.

use std::sync::Arc;

use sphaira_atomdata::{GlobalTables, SpeciesData};
use sphaira_blocks::BlockMatrix;
use sphaira_comm::{Comm, Spin};
use sphaira_grid::{
    AtomSpheres, AtomicXcCorrection, AtomicXcQuadrature, ConstantFields, GradFit27, GridPartition,
    GridSpec, HaloPlan, LocalPoissonSolver, OrbitalPrecision, PccOpenCore, PoissonConfig,
    PoissonSolver, RealField, SpeciesGridTables, SpherePlan, XcFunctional, XcGridOutput,
    build_electron_density, build_grid_matrix_elements_add_into, compute_atomic_xc_correction,
    compute_u_h1, compute_u_xc, compute_xc_grid,
};
use sphaira_structure::{
    AtomPartition, FrozenSettings, KMesh, OrbitalLayout, PairGraph, Structure,
};
use sphaira_twocenter::{
    H0Matrices, PairEnergy, TwoCenterTables, compute_h0, compute_pair_energy,
    compute_screening_factors,
};

use crate::eigen::Regularization;
use crate::energy::{
    EnergyTerms, atom_spin_populations, spin_density_integral, total_density_integral, trace,
};
use crate::error::ScfError;
use crate::mixing::{Mixer, MixingParams};
use crate::stage::{EigenStage, SolverPath, StepParams};

/// Run parameters of [`ClusterScf`].
#[derive(Clone, Debug, PartialEq)]
pub struct ScfParams {
    /// `scf.XcType`.
    pub xc: XcFunctional,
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
    /// Precision of the orbital values on the grid; `F32` is the reference's storage.
    pub orbital_precision: OrbitalPrecision,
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
    /// Energy terms of the output density matrix.
    pub energy: EnergyTerms,
}

/// Result of [`ClusterScf::run`].
#[derive(Clone, Debug)]
pub struct ScfResult {
    /// Whether the criterion was met within `scf.maxIter`.
    pub converged: bool,
    /// One record per iteration.
    pub history: Vec<IterationRecord>,
    /// Output density matrix of the last iteration (per spin).
    pub density: BlockMatrix<f64>,
}

/// Structure-dependent data of a Cluster SCF, built once per geometry.
///
/// All methods taking a communicator are collective.
pub struct ClusterScf<'a> {
    structure: &'a Structure,
    species: &'a [SpeciesData],
    params: ScfParams,
    n_electrons: f64,
    graph: Arc<PairGraph>,
    matrices: H0Matrices,
    pairs: PairEnergy,
    spheres: AtomSpheres,
    plan: SpherePlan,
    grid_partition: Arc<GridPartition>,
    fields: ConstantFields,
    correction: AtomicXcCorrection,
    halo: HaloPlan,
    fit: GradFit27,
    poisson: LocalPoissonSolver,
}

impl std::fmt::Debug for ClusterScf<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ClusterScf")
            .field("params", &self.params)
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

impl<'a> ClusterScf<'a> {
    /// Builds the pair graph, `S`, `H0`, the pair energies, the grid with its plans and constant
    /// fields, and the atomic-density XC correction.
    ///
    /// # Errors
    ///
    /// Errors of the structure, two-center and grid builders.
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
        let layout = Arc::new(OrbitalLayout::new(structure, species)?);
        let graph = Arc::new(PairGraph::from_species(structure, species)?);
        let atoms = Arc::new(AtomPartition::new(structure, &layout, &graph, comm.size())?);
        let global = GlobalTables::new(species);
        let tables = TwoCenterTables::build(species, &global)?;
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
            Some(divisions) => GridSpec::from_divisions(structure, divisions, None)?,
            None => GridSpec::from_energy_cutoff(structure, params.energy_cutoff_ry, None)?,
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
            .map(SpeciesGridTables::from_species)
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
            AtomicXcQuadrature::default(),
        )?;
        let halo = HaloPlan::build(comm, Arc::clone(&grid_partition))?;
        let fit = GradFit27::from_grid_spec(&spec)?;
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
            fit,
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

    fn potentials<C: Comm>(
        &mut self,
        density: &RealField,
        comm: &C,
    ) -> Result<Potentials, ScfError> {
        // δn = n - n^a, where n = 2 n_0 (n_spin = 1) or n = n_↑ + n_↓ (n_spin = 2).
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
        let delta_v_h = self.poisson.solve(comm, &delta_n)?.potential;
        let xc = compute_xc_grid(
            comm,
            self.params.xc,
            density,
            &self.fields.pcc_density,
            Some((&self.halo, &self.fit)),
        )?;
        Ok(Potentials { delta_v_h, xc })
    }

    fn hamiltonian<C: Comm>(
        &self,
        potentials: &Potentials,
        comm: &C,
    ) -> Result<BlockMatrix<f64>, ScfError> {
        let mut local = potentials.xc.v_xc.clone();
        let dvh = potentials.delta_v_h.spin_slice(Spin::new(0));
        for s in 0..local.n_spin() {
            for (dst, &v) in local.spin_slice_mut(Spin::new(s)).iter_mut().zip(dvh) {
                *dst += v;
            }
        }
        let mut h = if self.params.vna_projector {
            self.matrices.h0.clone()
        } else {
            if let Some(v_na) = &self.fields.v_na {
                let vna = v_na.spin_slice(Spin::new(0));
                for s in 0..local.n_spin() {
                    for (dst, &v) in local.spin_slice_mut(Spin::new(s)).iter_mut().zip(vna) {
                        *dst += v;
                    }
                }
            }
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
        u_ele: f64,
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
            u_ele,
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

    /// Runs the SCF from the atomic densities, calling `report` after every iteration.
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
        mut report: impl FnMut(&IterationRecord),
    ) -> Result<ScfResult, ScfError> {
        let n_spin = self.params.n_spin();
        let mut mixer = Mixer::new(self.params.mixing)?;
        let mut stage = EigenStage::<f64>::new(
            &self.matrices.overlap,
            KMesh::gamma(),
            n_spin,
            Regularization::RULE_A,
            comm,
        )?;
        let n_orbitals: usize = self.structure.species_ids().iter().fold(0, |acc, s| {
            acc + self.species[s.index()].num_basis_functions()
        });

        let mut input = self.fields.initial_density.clone();
        let mut history: Vec<IterationRecord> = Vec::new();
        let mut density = self.matrices.h0.zeros_like();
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
                    n_states: SolverPath::Cluster.number_of_states(
                        self.n_electrons,
                        n_orbitals,
                        n == 1,
                    ),
                },
                comm,
            )?;
            density = step.density;
            let u_ele = step.occupations.band_energy;

            let out = self.density(&density, comm)?;
            let out_potentials = self.potentials(&out, comm)?;
            let energy = self.energy(u_ele, &density, &out, &out_potentials, &potentials, comm)?;

            converged = n >= 2
                && history
                    .last()
                    .is_some_and(|p| (u_ele - p.energy.u_ele).abs() < self.params.criterion)
                && mixer.norm() < 10.0 * self.params.criterion;
            if !converged {
                if mixer.method().is_reciprocal_density() {
                    let n_in_g = self
                        .poisson
                        .forward_fft(comm, &input)?
                        .into_mixing_unnormalized();
                    let n_out_g = self
                        .poisson
                        .forward_fft(comm, &out)?
                        .into_mixing_unnormalized();
                    let next_g = mixer.mix_recip_density(n, &n_in_g, &n_out_g, comm)?;
                    input = if n == 1 {
                        input
                    } else {
                        self.poisson.inverse_fft(
                            comm,
                            &next_g.into_normalized(),
                            Arc::clone(&self.grid_partition),
                        )?
                    };
                } else {
                    let next = mixer.mix_density(n, &density, comm)?;
                    // Unmixed output: its density is already known.
                    input = if next == density {
                        out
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
                energy,
            };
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
        })
    }
}
