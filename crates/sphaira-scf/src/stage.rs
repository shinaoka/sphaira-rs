//! The eigenvalue stage of one SCF iteration: Bloch sums, eigenproblems, occupations and the new
//! density matrix (`data-structures.md` §6.4, §7.2, §8).

use std::sync::Arc;

use num_complex::Complex;
use sphaira_blocks::{
    BlockMatrix, CpuEngine, DenseMatrix, GatheredBlocks, KScalar, accumulate_pair_blocks_add_into,
    reduce_scatter, weighted_projector,
};
use sphaira_comm::{Comm, KIndex, Spin};
use sphaira_structure::{KMesh, KTaskPartition};

use crate::eigen::{OverlapReport, OverlapTransform, Regularization};
use crate::error::ScfError;
use crate::occupation::{OccupationParams, Occupations, chemical_potential};

/// Which of the two dense solver paths is used (`kpoints-bloch.md`, "Calculation types and
/// matrix types").
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SolverPath {
    /// Γ point, real symmetric matrices.
    Cluster,
    /// k points, complex Hermitian matrices.
    Band,
}

impl SolverPath {
    /// The path actually taken: `Band` with a `1 1 1` mesh switches to the real `Cluster` path.
    pub fn select(requested: Self, mesh: &KMesh) -> Self {
        if mesh.divisions() == [1, 1, 1] {
            Self::Cluster
        } else {
            requested
        }
    }

    /// Initial bisection interval of the chemical potential in Hartree (`density-mixing.md` §1).
    pub fn mu_interval(self) -> [f64; 2] {
        match self {
            Self::Cluster => [-30.0, 30.0],
            Self::Band => [-20.0, 20.0],
        }
    }

    /// Number of eigenpairs `n_st` computed in a collinear calculation
    /// (`generalized-eigen.md`, "Number of eigenpairs to compute").
    pub fn number_of_states(
        self,
        n_electrons: f64,
        n_orbitals: usize,
        first_iteration: bool,
    ) -> usize {
        let half = n_electrons / 2.0;
        let wanted = match self {
            Self::Cluster if first_iteration => return n_orbitals,
            Self::Cluster => half.floor() + (0.1 * n_orbitals as f64).floor().max(400.0),
            Self::Band => {
                let x = 0.2 * n_electrons;
                let x = if x < 50.0 { 100.0 } else { x };
                (half + x.floor()).floor()
            }
        };
        (wanted.max(0.0) as usize).min(n_orbitals)
    }
}

/// Eigenpairs of one local k point.
#[derive(Clone, Debug)]
pub struct LocalEigen<T> {
    /// The k point.
    pub k: KIndex,
    /// Ascending eigenvalues per spin.
    pub values: Vec<Vec<f64>>,
    /// `n_orb × n_st` coefficients per spin, `C† S_eff C = I`.
    pub vectors: Vec<DenseMatrix<T>>,
}

/// Eigenpairs of the k points of this rank and the eigenvalues of all of them
/// (`data-structures.md` §6.4): `T = f64` for Cluster, `Complex<f64>` for Band.
#[derive(Clone, Debug)]
pub struct EigenSet<T> {
    local: Vec<LocalEigen<T>>,
    eigenvalues: Vec<Vec<Vec<f64>>>,
}

impl<T> EigenSet<T> {
    /// Eigenpairs of the local k points, in increasing [`KIndex`] order.
    pub fn local(&self) -> &[LocalEigen<T>] {
        &self.local
    }

    /// Eigenvalues `[k][spin][ν]` of every k point, identical on all ranks.
    pub fn eigenvalues(&self) -> &[Vec<Vec<f64>>] {
        &self.eigenvalues
    }
}

/// Parameters of [`EigenStage::step`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StepParams {
    /// Number of electrons `N_e`.
    pub n_electrons: f64,
    /// Electronic temperature in Kelvin.
    pub temperature: f64,
    /// Number of eigenpairs per k point and spin.
    pub n_states: usize,
}

/// Output of [`EigenStage::step`].
#[derive(Clone, Debug)]
pub struct StepOutput<T> {
    /// Eigenpairs.
    pub eigen: EigenSet<T>,
    /// Chemical potential, occupations and band energy.
    pub occupations: Occupations,
    /// Density matrix per spin (occupations `f ≤ 1`).
    pub density: BlockMatrix<f64>,
    /// Energy-weighted density matrix per spin.
    pub energy_density: BlockMatrix<f64>,
}

/// State of the eigenvalue stage that lives for the whole SCF: the k partition and the
/// transformations `X(k)` of the local k points, shared by both spins.
///
/// All methods taking a communicator are collective.
#[derive(Debug)]
pub struct EigenStage<T> {
    mesh: KMesh,
    tasks: KTaskPartition,
    path: SolverPath,
    overlap: BlockMatrix<f64>,
    n_spin: usize,
    transforms: Vec<OverlapTransform<T>>,
    engine: CpuEngine,
}

/// A scalar type of the stage and the solver path it belongs to.
pub trait StageScalar: KScalar {
    /// `Cluster` for real, `Band` for complex arithmetic.
    const PATH: SolverPath;
}

impl StageScalar for f64 {
    const PATH: SolverPath = SolverPath::Cluster;
}

impl StageScalar for Complex<f64> {
    const PATH: SolverPath = SolverPath::Band;
}

/// Makes a rank-local failure visible on every rank, so that no rank waits in a later collective.
fn agree<R, C: Comm>(result: Result<R, ScfError>, comm: &C) -> Result<R, ScfError> {
    let failed = [u64::from(result.is_err())];
    let mut total = [0u64];
    comm.allreduce_ordered(&failed, &mut total);
    match result {
        Ok(_) if total[0] != 0 => Err(ScfError::RemoteFailure),
        other => other,
    }
}

impl<T: StageScalar> EigenStage<T> {
    /// Gathers `S`, builds `S(k)` for the local k points and decomposes it.
    ///
    /// `n_spin` is the number of spin channels of the Hamiltonians to be solved. The real stage
    /// (`T = f64`) accepts only the Γ point mesh.
    ///
    /// # Errors
    ///
    /// * [`ScfError::Input`] if `overlap` has more than one spin channel or `T = f64` with a k
    ///   mesh other than `1 1 1`.
    /// * Errors of [`KTaskPartition::new`], [`GatheredBlocks::allgather`] and
    ///   [`OverlapTransform::new`]; [`ScfError::RemoteFailure`] if another rank failed.
    pub fn new<C: Comm>(
        overlap: &BlockMatrix<f64>,
        mesh: KMesh,
        n_spin: usize,
        regularization: Regularization,
        comm: &C,
    ) -> Result<Self, ScfError> {
        let tasks = KTaskPartition::new(mesh.n_k(), n_spin, comm.size())?;
        Self::with_partition(overlap, mesh, tasks, n_spin, regularization, comm)
    }

    /// Same as [`Self::new`], using an explicit [`KTaskPartition`] for the k points
    /// (`data-structures.md` §5, §6.4).
    ///
    /// # Errors
    ///
    /// Same as [`Self::new`], plus [`ScfError::Input`] if `tasks` disagrees with `mesh`,
    /// `n_spin` or `comm.size()`.
    pub fn with_partition<C: Comm>(
        overlap: &BlockMatrix<f64>,
        mesh: KMesh,
        tasks: KTaskPartition,
        n_spin: usize,
        regularization: Regularization,
        comm: &C,
    ) -> Result<Self, ScfError> {
        if overlap.n_spin() != 1 {
            return Err(ScfError::Input {
                detail: "the overlap matrix has one spin channel".to_string(),
            });
        }
        let path = T::PATH;
        if path == SolverPath::Cluster && mesh.points().iter().any(|p| p.fractional != [0.0; 3]) {
            return Err(ScfError::Input {
                detail: "the real path needs the Γ point only".to_string(),
            });
        }
        if tasks.n_k() != mesh.n_k() || tasks.n_spin() != n_spin || tasks.n_ranks() != comm.size() {
            return Err(ScfError::Input {
                detail: format!(
                    "KTaskPartition (n_k={}, n_spin={}, n_ranks={}) does not match stage (n_k={}, n_spin={}, comm.size()={})",
                    tasks.n_k(),
                    tasks.n_spin(),
                    tasks.n_ranks(),
                    mesh.n_k(),
                    n_spin,
                    comm.size()
                ),
            });
        }
        let gathered = GatheredBlocks::allgather(overlap, comm)?;
        let mut engine = CpuEngine::serial();
        let transforms = tasks
            .local_k_points(comm.rank())
            .iter()
            .map(|&k| {
                let s = gathered.bloch_sum::<T>(Spin::new(0), mesh.point(k).fractional);
                OverlapTransform::new(&mut engine, &s, regularization)
            })
            .collect::<Result<Vec<_>, _>>();
        let transforms = agree(transforms, comm)?;
        Ok(Self {
            mesh,
            tasks,
            path,
            overlap: overlap.clone(),
            n_spin,
            transforms,
            engine,
        })
    }

    /// The k mesh.
    pub fn mesh(&self) -> &KMesh {
        &self.mesh
    }

    /// The k-task partition.
    pub fn tasks(&self) -> &KTaskPartition {
        &self.tasks
    }

    /// Regularization reports of the local k points, in increasing [`KIndex`] order.
    pub fn overlap_reports(&self) -> Vec<OverlapReport> {
        self.transforms
            .iter()
            .map(OverlapTransform::report)
            .collect()
    }

    /// Solves `H(k) c = ε S(k) c` for the local k points and gathers all eigenvalues.
    ///
    /// # Errors
    ///
    /// * [`ScfError::Input`] if `h` does not live on the same graph, layout and partition as `S`
    ///   or has another number of spins.
    /// * Errors of [`GatheredBlocks::allgather`] and [`OverlapTransform::solve`];
    ///   [`ScfError::RemoteFailure`] if another rank failed.
    pub fn solve<C: Comm>(
        &mut self,
        h: &BlockMatrix<f64>,
        n_states: usize,
        comm: &C,
    ) -> Result<EigenSet<T>, ScfError> {
        if h.n_spin() != self.n_spin
            || h.graph() != self.overlap.graph()
            || h.layout() != self.overlap.layout()
            || h.partition() != self.overlap.partition()
        {
            return Err(ScfError::Input {
                detail: "H must have the graph, layout, partition of S and the stage's spins"
                    .to_string(),
            });
        }
        let gathered = GatheredBlocks::allgather(h, comm)?;
        let local = self.solve_local(&gathered, n_states, comm.rank());
        let local = agree(local, comm)?;
        let eigenvalues = self.gather_eigenvalues(&local, comm);
        Ok(EigenSet { local, eigenvalues })
    }

    fn solve_local(
        &mut self,
        h: &GatheredBlocks,
        n_states: usize,
        rank: usize,
    ) -> Result<Vec<LocalEigen<T>>, ScfError> {
        let mut out = Vec::with_capacity(self.transforms.len());
        for (&k, transform) in self.tasks.local_k_points(rank).iter().zip(&self.transforms) {
            let q = self.mesh.point(k).fractional;
            let mut values = Vec::with_capacity(self.n_spin);
            let mut vectors = Vec::with_capacity(self.n_spin);
            for s in 0..self.n_spin {
                let hk = h.bloch_sum::<T>(Spin::new(s), q);
                let (e, c) = transform.solve(&mut self.engine, &hk, n_states)?;
                values.push(e);
                vectors.push(c);
            }
            out.push(LocalEigen { k, values, vectors });
        }
        Ok(out)
    }

    fn gather_eigenvalues<C: Comm>(&self, local: &[LocalEigen<T>], comm: &C) -> Vec<Vec<Vec<f64>>> {
        // Payload: per local k and spin, the count followed by the values.
        let mut send = Vec::new();
        for eigen in local {
            for values in &eigen.values {
                send.push(values.len() as f64);
                send.extend_from_slice(values);
            }
        }
        let counts = comm.allgather_count(send.len());
        let mut recv = vec![0.0; counts.iter().sum()];
        comm.allgatherv(&send, &counts, &mut recv);

        let mut out = vec![Vec::new(); self.mesh.n_k()];
        let mut pos = 0;
        for rank in 0..comm.size() {
            for &k in self.tasks.local_k_points(rank) {
                for _ in 0..self.n_spin {
                    let len = recv[pos] as usize;
                    out[k.index()].push(recv[pos + 1..pos + 1 + len].to_vec());
                    pos += 1 + len;
                }
            }
        }
        out
    }

    /// Chemical potential and occupations of `eigen`, with the interval of this path.
    ///
    /// # Errors
    ///
    /// Errors of [`chemical_potential`].
    pub fn occupy(
        &self,
        eigen: &EigenSet<T>,
        n_electrons: f64,
        temperature: f64,
    ) -> Result<Occupations, ScfError> {
        let weights: Vec<usize> = self
            .mesh
            .points()
            .iter()
            .map(|p| p.integer_weight)
            .collect();
        chemical_potential(
            &eigen.eigenvalues,
            &weights,
            &OccupationParams {
                n_electrons,
                temperature,
                interval: self.path.mu_interval(),
            },
        )
    }

    /// Density matrix and energy-weighted density matrix on the pair graph, delivered to the row
    /// owners (`density-mixing.md` §2).
    ///
    /// # Errors
    ///
    /// Errors of the dense backend and of `BlockReduceScatter`.
    pub fn density<C: Comm>(
        &mut self,
        eigen: &EigenSet<T>,
        occupations: &Occupations,
        comm: &C,
    ) -> Result<(BlockMatrix<f64>, BlockMatrix<f64>), ScfError> {
        let local = self.local_contributions(eigen, occupations);
        let (rho, erho) = agree(local, comm)?;
        let total = self.mesh.total_integer_weight() as f64;
        let scatter = |contributions: &[Vec<Vec<f64>>]| -> Result<BlockMatrix<f64>, ScfError> {
            let mut m = reduce_scatter(
                Arc::clone(self.overlap.graph()),
                Arc::clone(self.overlap.layout()),
                Arc::clone(self.overlap.partition()),
                &self.tasks,
                self.n_spin,
                contributions,
                comm,
            )?;
            // Integer weights are normalized once, at the end.
            m.scale_mut(1.0 / total);
            Ok(m)
        };
        Ok((scatter(&rho)?, scatter(&erho)?))
    }

    #[allow(clippy::type_complexity)]
    // INVARIANT: `[k][spin][values]` pair consumed immediately by `density`.
    fn local_contributions(
        &mut self,
        eigen: &EigenSet<T>,
        occupations: &Occupations,
    ) -> Result<(Vec<Vec<Vec<f64>>>, Vec<Vec<Vec<f64>>>), ScfError> {
        let graph = self.overlap.graph();
        let layout = self.overlap.layout();
        let len: usize = (0..graph.n_pairs())
            .map(|p| {
                let pair = sphaira_comm::PairId::new(p);
                layout.atom_n_orbitals(graph.pair_row(pair))
                    * layout.atom_n_orbitals(graph.pair_col(pair))
            })
            .sum();
        let mut rho = Vec::with_capacity(eigen.local.len());
        let mut erho = Vec::with_capacity(eigen.local.len());
        for local in &eigen.local {
            let point = self.mesh.point(local.k);
            let weight = point.integer_weight as f64;
            let mut rho_k = vec![vec![0.0; len]; self.n_spin];
            let mut erho_k = vec![vec![0.0; len]; self.n_spin];
            for s in 0..self.n_spin {
                let f = &occupations.f[local.k.index()][s];
                let fe: Vec<f64> = f.iter().zip(&local.values[s]).map(|(f, e)| f * e).collect();
                for (factors, out) in [(f.as_slice(), &mut rho_k[s]), (&fe, &mut erho_k[s])] {
                    let p = weighted_projector(&mut self.engine, &local.vectors[s], factors)?;
                    accumulate_pair_blocks_add_into(
                        graph,
                        layout,
                        point.fractional,
                        weight,
                        &p,
                        out,
                    );
                }
            }
            rho.push(rho_k);
            erho.push(erho_k);
        }
        Ok((rho, erho))
    }

    /// One non-self-consistent step: eigenpairs, `μ`, occupations and the new density matrix.
    ///
    /// # Errors
    ///
    /// Errors of [`Self::solve`], [`Self::occupy`] and [`Self::density`].
    pub fn step<C: Comm>(
        &mut self,
        h: &BlockMatrix<f64>,
        params: &StepParams,
        comm: &C,
    ) -> Result<StepOutput<T>, ScfError> {
        let eigen = self.solve(h, params.n_states, comm)?;
        let occupations = self.occupy(&eigen, params.n_electrons, params.temperature)?;
        let (density, energy_density) = self.density(&eigen, &occupations, comm)?;
        Ok(StepOutput {
            eigen,
            occupations,
            density,
            energy_density,
        })
    }
}
