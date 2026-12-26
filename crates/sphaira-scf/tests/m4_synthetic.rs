//! M4 invariants on a small synthetic periodic system (`#5`, "Tests"); needs no fixtures.

use std::collections::BTreeMap;
use std::sync::Arc;

use num_complex::Complex;
use sphaira_blocks::{BlockMatrix, CpuEngine, DenseMatrix, GatheredBlocks, KScalar};
use sphaira_comm::{Comm, PairId, SelfComm, SimComm, SpeciesId, Spin};
use sphaira_scf::{
    EigenStage, OccupationParams, OverlapTransform, Regularization, ScfError, SolverPath,
    StageScalar, StepParams, chemical_potential,
};
use sphaira_structure::{AtomPartition, KGridMethod, KMesh, OrbitalLayout, PairGraph, Structure};

type C64 = Complex<f64>;
/// `(density or energy density, pair, spin)`.
type Key = (usize, usize, usize);

const N_ELECTRONS: f64 = 6.0;
type Objects = (Arc<PairGraph>, Arc<OrbitalLayout>, Structure);

/// Three atoms (2, 1, 2 orbitals) in a small cell, so that pairs reach several images.
fn objects() -> Objects {
    objects_in(5.0)
}

/// The same atoms in a cell so large that every atom pair occurs once and no image is reached.
fn molecule() -> Objects {
    objects_in(40.0)
}

fn objects_in(a: f64) -> Objects {
    let structure = Structure::new(
        [[a, 0.0, 0.0], [1.0, a, 0.0], [0.0, 0.5, a]],
        vec![[0.0, 0.0, 0.0], [1.7, 0.3, 0.2], [2.9, 2.4, 2.1]],
        vec![SpeciesId::new(0); 3],
        vec![[1.0, 1.0]; 3],
    )
    .unwrap();
    let layout = Arc::new(OrbitalLayout::from_counts(vec![2, 1, 2]));
    let graph = Arc::new(PairGraph::from_atom_cutoffs(&structure, &[2.6; 3]).unwrap());
    (graph, layout, structure)
}

/// A Hermitian real-space matrix: `value(p, a, b)` on the canonical pair `p <= p^T`, mirrored.
fn matrix(
    objects: Objects,
    rank: usize,
    n_ranks: usize,
    n_spin: usize,
    value: impl Fn(usize, PairId, usize, usize) -> f64,
) -> BlockMatrix<f64> {
    let (graph, layout, structure) = objects;
    let part = Arc::new(AtomPartition::new(&structure, &layout, &graph, n_ranks).unwrap());
    let mut m =
        BlockMatrix::<f64>::zeros(Arc::clone(&graph), Arc::clone(&layout), part, rank, n_spin)
            .unwrap();
    for s in 0..n_spin {
        for i in 0..m.n_local_pairs() {
            let p = m.local_pairs()[i];
            let pt = graph.pair_transpose(p);
            let (ni, nj) = m.block_shape(p);
            let block = m.local_block_mut(Spin::new(s), i);
            for a in 0..ni {
                for b in 0..nj {
                    block[a + b * ni] = if p < pt {
                        value(s, p, a, b)
                    } else if pt < p {
                        value(s, pt, b, a)
                    } else {
                        value(s, p, a.min(b), a.max(b))
                    };
                }
            }
        }
    }
    m
}

fn noise(seed: usize) -> f64 {
    ((seed as f64) * 12.9898).sin()
}

fn overlap(rank: usize, n_ranks: usize) -> BlockMatrix<f64> {
    overlap_on(objects(), rank, n_ranks)
}

fn overlap_on(objects: Objects, rank: usize, n_ranks: usize) -> BlockMatrix<f64> {
    let graph = Arc::clone(&objects.0);
    matrix(objects, rank, n_ranks, 1, move |_, p, a, b| {
        let onsite = graph.pair_row(p) == graph.pair_col(p) && graph.pair_cell(p).get() == [0; 3];
        if onsite && a == b {
            1.0
        } else {
            0.01 * noise(17 * p.index() + 5 * a + b)
        }
    })
}

fn hamiltonian(rank: usize, n_ranks: usize, n_spin: usize) -> BlockMatrix<f64> {
    hamiltonian_on(objects(), rank, n_ranks, n_spin)
}

fn hamiltonian_on(
    objects: Objects,
    rank: usize,
    n_ranks: usize,
    n_spin: usize,
) -> BlockMatrix<f64> {
    let graph = Arc::clone(&objects.0);
    matrix(objects, rank, n_ranks, n_spin, move |s, p, a, b| {
        let onsite = graph.pair_row(p) == graph.pair_col(p) && graph.pair_cell(p).get() == [0; 3];
        let base = 0.05 * noise(31 * p.index() + 7 * a + b + 101 * s);
        if onsite && a == b {
            base - 1.0 + 0.3 * (graph.pair_row(p).index() + 2 * a) as f64
        } else {
            base
        }
    })
}

fn adjoint_error(m: &DenseMatrix<C64>) -> f64 {
    let n = m.n_rows();
    (0..n * n)
        .map(|i| (m.get(i % n, i / n) - m.get(i / n, i % n).conj()).norm())
        .inspect(|d| assert!(d.is_finite(), "non-finite adjoint difference {d}"))
        .fold(0.0, f64::max)
}

fn params() -> StepParams {
    StepParams {
        n_electrons: N_ELECTRONS,
        temperature: 3000.0,
        n_states: 5,
    }
}

#[test]
fn bloch_sum_is_hermitian_periodic_and_real_at_gamma() {
    let gathered = GatheredBlocks::allgather(&hamiltonian(0, 1, 1), &SelfComm).unwrap();
    let q = [0.2, -0.4, 0.1];
    let hk = gathered.bloch_sum::<C64>(Spin::new(0), q);
    assert!(adjoint_error(&hk) < 1e-15);
    let shifted = gathered.bloch_sum::<C64>(Spin::new(0), [1.2, -1.4, 2.1]);
    let gamma_c = gathered.bloch_sum::<C64>(Spin::new(0), [0.0; 3]);
    let gamma_r = gathered.bloch_sum::<f64>(Spin::new(0), [0.0; 3]);
    for (a, b) in hk.data().iter().zip(shifted.data()) {
        assert!((a - b).norm() < 1e-13);
    }
    for (c, &r) in gamma_c.data().iter().zip(gamma_r.data()) {
        assert_eq!((c.re, c.im), (r, 0.0));
    }
}

/// `C† S(k) C = 1`, `H C = S C E`, electron count and sum rules, for one and two spins.
fn check_step<T: StageScalar>(mesh: KMesh, n_spin: usize, inner: impl Fn(&[T], &[T]) -> C64) {
    let s = overlap(0, 1);
    let h = hamiltonian(0, 1, n_spin);
    let mut stage =
        EigenStage::<T>::new(&s, mesh, n_spin, Regularization::default(), &SelfComm).unwrap();
    let out = stage.step(&h, &params(), &SelfComm).unwrap();
    assert!(stage.overlap_reports().iter().all(|r| r.n_modified == 0));

    let gs = GatheredBlocks::allgather(&s, &SelfComm).unwrap();
    let gh = GatheredBlocks::allgather(&h, &SelfComm).unwrap();
    let mut engine = CpuEngine::serial();
    for local in out.eigen.local() {
        let q = stage.mesh().point(local.k).fractional;
        let sk = gs.bloch_sum::<T>(Spin::new(0), q);
        for spin in 0..n_spin {
            let c = &local.vectors[spin];
            let hk = gh.bloch_sum::<T>(Spin::new(spin), q);
            let sc = T::contract(&mut engine, &sk, 1, c, 0).unwrap();
            let hc = T::contract(&mut engine, &hk, 1, c, 0).unwrap();
            for i in 0..c.n_cols() {
                for (j, &value) in local.values[spin][..c.n_cols()].iter().enumerate() {
                    let expected = if i == j { 1.0 } else { 0.0 };
                    assert!((inner(c.column(i), sc.column(j)) - expected).norm() < 1e-12);
                    let residual = inner(c.column(i), hc.column(j)) - expected * value;
                    assert!(residual.norm() < 1e-12);
                }
            }
        }
    }

    let g_s = if n_spin == 1 { 2.0 } else { 1.0 };
    let occ = &out.occupations;
    assert!((occ.n_electrons - N_ELECTRONS).abs() < 1e-12);
    let trace = |a: &BlockMatrix<f64>, b: &BlockMatrix<f64>, spin: usize| {
        a.spin_values(Spin::new(spin))
            .iter()
            .zip(b.spin_values(Spin::new(spin.min(b.n_spin() - 1))))
            .map(|(x, y)| x * y)
            .sum::<f64>()
    };
    let spins = 0..n_spin;
    let n_e: f64 = spins
        .clone()
        .map(|i| g_s * trace(&out.density, &s, i))
        .sum();
    let band: f64 = spins
        .clone()
        .map(|i| g_s * trace(&out.density, &h, i))
        .sum();
    let band_e: f64 = spins.map(|i| g_s * trace(&out.energy_density, &s, i)).sum();
    assert!((n_e - N_ELECTRONS).abs() < 1e-12, "{n_e}");
    assert!((band - occ.band_energy).abs() < 1e-12);
    assert!((band_e - occ.band_energy).abs() < 1e-12);
    assert_eq!(
        occ.band_energy_spin[0] + occ.band_energy_spin[1],
        occ.band_energy
    );
    for (spin, &band_energy) in occ.band_energy_spin.iter().enumerate().take(n_spin) {
        let h_identity = trace(&out.density, &h, spin);
        let es_identity = trace(&out.energy_density, &s, spin);
        assert!((band_energy - h_identity).abs() < 1e-12);
        assert!((band_energy - es_identity).abs() < 1e-12);
    }
    if n_spin == 1 {
        assert_eq!(occ.band_energy_spin[0], occ.band_energy_spin[1]);
    }
    out.density.check_hermitian(&SelfComm, 1e-12).unwrap();
}

fn band_mesh() -> KMesh {
    KMesh::generate([3, 2, 2], KGridMethod::GCenter, true).unwrap()
}

#[test]
fn eigenvectors_are_s_orthonormal_and_sum_rules_hold() {
    let real = |a: &[f64], b: &[f64]| Complex::new(a.iter().zip(b).map(|(x, y)| x * y).sum(), 0.0);
    let complex = |a: &[C64], b: &[C64]| a.iter().zip(b).map(|(x, y)| x.conj() * y).sum();
    for n_spin in [1, 2] {
        check_step::<f64>(KMesh::gamma(), n_spin, real);
        check_step::<C64>(band_mesh(), n_spin, complex);
    }
}

#[test]
fn complex_path_at_gamma_equals_real_path() {
    let s = overlap(0, 1);
    let h = hamiltonian(0, 1, 1);
    let mut real =
        EigenStage::<f64>::new(&s, KMesh::gamma(), 1, Regularization::default(), &SelfComm)
            .unwrap();
    let mut complex =
        EigenStage::<C64>::new(&s, KMesh::gamma(), 1, Regularization::default(), &SelfComm)
            .unwrap();
    let a = real.step(&h, &params(), &SelfComm).unwrap();
    let b = complex.step(&h, &params(), &SelfComm).unwrap();
    for (x, y) in a.eigen.eigenvalues()[0][0]
        .iter()
        .zip(&b.eigen.eigenvalues()[0][0])
    {
        assert!((x - y).abs() < 1e-12);
    }
    let diff = a.density.axpy(-1.0, &b.density).unwrap();
    assert!(
        diff.spin_values(Spin::new(0))
            .iter()
            .all(|d| d.abs() < 1e-12)
    );
}

/// `ρ S ρ = ρ` for an insulator at low temperature (`density-mixing.md` §2, "Sum rules"). A
/// molecule, so that the pair graph holds the whole of `ρ` and nothing is truncated.
#[test]
fn insulator_density_matrix_is_idempotent() {
    let s = overlap_on(molecule(), 0, 1);
    let h = hamiltonian_on(molecule(), 0, 1, 1);
    let mut stage =
        EigenStage::<f64>::new(&s, KMesh::gamma(), 1, Regularization::default(), &SelfComm)
            .unwrap();
    let params = StepParams {
        n_electrons: 8.0,
        temperature: 100.0,
        n_states: 5,
    };
    let out = stage.step(&h, &params, &SelfComm).unwrap();
    let occupied = &out.occupations.f[0][0];
    assert!(
        occupied
            .iter()
            .enumerate()
            .all(|(i, &f)| (f - f64::from(u8::from(i < 4))).abs() < 1e-14),
        "not an insulator: {occupied:?}"
    );

    let dense = |m: &BlockMatrix<f64>| {
        GatheredBlocks::allgather(m, &SelfComm)
            .unwrap()
            .bloch_sum::<f64>(Spin::new(0), [0.0; 3])
    };
    let (rho, s) = (dense(&out.density), dense(&s));
    let mut engine = CpuEngine::serial();
    let rho_s = f64::contract(&mut engine, &rho, 1, &s, 0).unwrap();
    let rho_s_rho = f64::contract(&mut engine, &rho_s, 1, &rho, 0).unwrap();
    for (a, b) in rho_s_rho.data().iter().zip(rho.data()) {
        assert!((a - b).abs() < 1e-10, "{a} vs {b}");
    }
}

/// Merging `±k` into one point of weight 2 does not change the density matrices
/// (`density-mixing.md`, "Tests").
#[test]
fn time_reversal_reduction_does_not_change_the_density_matrix() {
    let s = overlap(0, 1);
    let h = hamiltonian(0, 1, 1);
    let step = |time_reversal| {
        let mesh = KMesh::generate([3, 2, 2], KGridMethod::GCenter, time_reversal).unwrap();
        let n_k = mesh.n_k();
        let mut stage =
            EigenStage::<C64>::new(&s, mesh, 1, Regularization::default(), &SelfComm).unwrap();
        (n_k, stage.step(&h, &params(), &SelfComm).unwrap())
    };
    let ((n_reduced, reduced), (n_full, full)) = (step(true), step(false));
    assert!(n_reduced < n_full);
    for (a, b) in [
        (&reduced.density, &full.density),
        (&reduced.energy_density, &full.energy_density),
    ] {
        let diff = a.axpy(-1.0, b).unwrap();
        for d in diff.spin_values(Spin::new(0)) {
            assert!(d.abs() < 1e-12, "{d:e}");
        }
    }
}

/// Eigenvalues and `mu` (replicated) and every entry of the density and energy-weighted density
/// matrices, collected from their row owners, as bit patterns of a `P`-rank run.
fn distributed<T: StageScalar>(p: usize, mesh: &KMesh) -> (Vec<u64>, BTreeMap<Key, Vec<u64>>) {
    let results = SimComm::run(p, |comm| {
        let s = overlap(comm.rank(), comm.size());
        let h = hamiltonian(comm.rank(), comm.size(), 2);
        let mut stage =
            EigenStage::<T>::new(&s, mesh.clone(), 2, Regularization::default(), comm).unwrap();
        let out = stage.step(&h, &params(), comm).unwrap();
        let replicated: Vec<u64> = out
            .eigen
            .eigenvalues()
            .iter()
            .flatten()
            .flatten()
            .chain([&out.occupations.mu])
            .map(|v| v.to_bits())
            .collect();
        let mut blocks = BTreeMap::new();
        for (which, m) in [&out.density, &out.energy_density].into_iter().enumerate() {
            for (i, &pair) in m.local_pairs().iter().enumerate() {
                for spin in 0..2 {
                    let values = m.local_block(Spin::new(spin), i);
                    let bits = values.iter().map(|v| v.to_bits()).collect();
                    blocks.insert((which, pair.index(), spin), bits);
                }
            }
        }
        (replicated, blocks)
    });
    let replicated = results[0].0.clone();
    let mut all = BTreeMap::new();
    for (values, blocks) in results {
        assert_eq!(values, replicated, "eigenvalues and mu are replicated");
        for (key, block) in blocks {
            assert!(all.insert(key, block).is_none(), "one owner per block");
        }
    }
    let (graph, ..) = objects();
    assert_eq!(all.len(), 4 * graph.n_pairs());
    (replicated, all)
}

#[test]
fn density_matrix_is_bitwise_independent_of_the_rank_count() {
    let mesh = band_mesh();
    let reference = distributed::<C64>(1, &mesh);
    for p in [2, 3, 5] {
        assert_eq!(distributed::<C64>(p, &mesh), reference, "P = {p}");
    }
    let gamma = KMesh::gamma();
    let reference = distributed::<f64>(1, &gamma);
    for p in [2, 3, 5] {
        assert_eq!(
            distributed::<f64>(p, &gamma),
            reference,
            "P = {p} (Cluster)"
        );
    }
}

/// `S` with two eigenvalues `1e-12` and `-1e-12`, as `U diag(λ) U^T`.
fn nearly_singular_s() -> DenseMatrix<f64> {
    let lambda = [-1e-12, 1e-12, 0.5, 1.0, 2.0];
    let n = lambda.len();
    let mut engine = CpuEngine::serial();
    let sym = DenseMatrix::from_vec(
        n,
        n,
        (0..n * n)
            .map(|i| noise((i % n).min(i / n) * n + (i % n).max(i / n) + 1))
            .collect(),
    );
    let (_, u) = f64::eigh(&mut engine, &sym).unwrap();
    let mut left = u.clone();
    for (j, &l) in lambda.iter().enumerate() {
        left.data_mut()[j * n..(j + 1) * n]
            .iter_mut()
            .for_each(|v| *v *= l);
    }
    f64::contract(&mut engine, &left, 1, &u, 1).unwrap()
}

#[test]
fn regularization_rules_follow_the_table() {
    let s = nearly_singular_s();
    let mut engine = CpuEngine::serial();
    let mut transform =
        |r| OverlapTransform::<f64>::new(&mut engine, &s, r).map(|t| (t.report(), t));

    assert!(transform(Regularization::Cholesky).is_err());
    // Rule A replaces only the negative eigenvalue and keeps 1e-12.
    let (a, _) = transform(Regularization::RULE_A).unwrap();
    assert_eq!((a.n_modified, a.dimension), (1, 5));
    assert!((a.s_change_norm - 1e-10).abs() < 2e-12);
    assert!((a.lambda_min + 1e-12).abs() < 1e-14);
    // Rule B replaces both small eigenvalues.
    let (b, b_t) = transform(Regularization::default()).unwrap();
    assert_eq!((b.n_modified, b.dimension), (2, 5));
    // Rule C removes them and reduces the dimension.
    let (c, c_t) = transform(Regularization::Drop { threshold: 1e-9 }).unwrap();
    assert_eq!((c.n_modified, c.dimension), (2, 3));
    // Rule D takes absolute values.
    let (d, _) = transform(Regularization::Abs).unwrap();
    assert_eq!((d.n_modified, d.dimension), (1, 5));
    assert!((d.s_change_norm - 2e-12).abs() < 1e-14);

    // Low levels unrelated to the dependent directions agree between rules B and C.
    let h = DenseMatrix::from_vec(
        5,
        5,
        (0..25)
            .map(|i| if i % 6 == 0 { (i / 6) as f64 } else { 0.0 })
            .collect(),
    );
    let (eb, _) = b_t.solve(&mut engine, &h, 5).unwrap();
    let (ec, cc) = c_t.solve(&mut engine, &h, 5).unwrap();
    assert_eq!((eb.len(), ec.len(), cc.n_cols()), (5, 3, 3));
    let sc = f64::contract(&mut engine, &s, 1, &cc, 0).unwrap();
    for i in 0..3 {
        for j in 0..3 {
            let dot: f64 = cc
                .column(i)
                .iter()
                .zip(sc.column(j))
                .map(|(x, y)| x * y)
                .sum();
            assert!((dot - f64::from(u8::from(i == j))).abs() < 1e-12);
        }
    }
    // A subset of eigenpairs equals the lowest of all of them.
    let (e2, _) = c_t.solve(&mut engine, &h, 2).unwrap();
    assert_eq!(e2.as_slice(), &ec[..2]);
    // An exactly zero eigenvalue is an error for rule A.
    let zero = DenseMatrix::from_vec(2, 2, vec![0.0, 0.0, 0.0, 1.0]);
    assert!(matches!(
        OverlapTransform::<f64>::new(&mut engine, &zero, Regularization::RULE_A),
        Err(ScfError::SingularOverlap { .. })
    ));
}

#[test]
fn chemical_potential_warns_and_rejects_impossible_counts() {
    let eigenvalues = vec![vec![vec![-0.5, 0.5]]];
    let mut p = OccupationParams {
        n_electrons: 2.0,
        temperature: 300.0,
        interval: SolverPath::Cluster.mu_interval(),
    };
    let occ = chemical_potential(&eigenvalues, &[1], &p).unwrap();
    assert!((occ.n_electrons - 2.0).abs() < 1e-12);
    assert_eq!(occ.mu, 0.0);
    assert_eq!(
        occ.band_energy,
        2.0 * (-0.5 * occ.f[0][0][0] + 0.5 * occ.f[0][0][1])
    );
    assert_eq!(
        occ.band_energy_spin,
        [0.5 * occ.band_energy, 0.5 * occ.band_energy]
    );
    assert_eq!(occ.last_state_warning, None);
    // Half filling of the upper level: its occupation is reported.
    p.n_electrons = 3.0;
    let occ = chemical_potential(&eigenvalues, &[1], &p).unwrap();
    assert!((occ.last_state_warning.unwrap() - 0.5).abs() < 1e-12);
    p.n_electrons = 5.0;
    assert!(matches!(
        chemical_potential(&eigenvalues, &[1], &p),
        Err(ScfError::ElectronCount { .. })
    ));
}

#[test]
fn chemical_potential_rejects_zero_weight_and_nonfinite_residual() {
    let p = OccupationParams {
        n_electrons: 1.0,
        temperature: 300.0,
        interval: SolverPath::Cluster.mu_interval(),
    };
    assert!(matches!(
        chemical_potential(&[vec![vec![0.0]]], &[0], &p),
        Err(ScfError::Input { .. })
    ));
    assert!(matches!(
        chemical_potential(&[vec![vec![f64::NAN]]], &[1], &p),
        Err(ScfError::ChemicalPotential { residual, .. }) if !residual.is_finite()
    ));
}

#[test]
fn number_of_states_and_path_selection_follow_the_chapter() {
    assert_eq!(SolverPath::Cluster.number_of_states(8.0, 1000, true), 1000);
    assert_eq!(SolverPath::Cluster.number_of_states(8.0, 1000, false), 404);
    assert_eq!(SolverPath::Cluster.number_of_states(8.0, 8, false), 8);
    assert_eq!(SolverPath::Band.number_of_states(8.0, 1000, false), 104);
    assert_eq!(SolverPath::Band.number_of_states(1000.0, 5000, false), 700);
    assert_eq!(
        SolverPath::select(SolverPath::Band, &KMesh::gamma()),
        SolverPath::Cluster
    );
    let s = overlap(0, 1);
    assert!(matches!(
        EigenStage::<f64>::new(&s, band_mesh(), 1, Regularization::default(), &SelfComm),
        Err(ScfError::Input { .. })
    ));
}

/// Entropy in units of `k_B` (`energy-force.md`, "Electronic temperature and forces"): `ln 2` per
/// half-filled spin orbital, `0` in a gap.
#[test]
fn entropy_of_half_filled_and_gapped_levels() {
    let occupations = |levels: Vec<f64>, n_electrons: f64| {
        chemical_potential(
            &[vec![levels]],
            &[1],
            &OccupationParams {
                n_electrons,
                temperature: 300.0,
                interval: [-30.0, 30.0],
            },
        )
        .unwrap()
    };
    let half = occupations(vec![0.1], 1.0).entropy;
    assert!((half - 2.0 * 2.0f64.ln()).abs() < 1e-12, "{half}");
    let gapped = occupations(vec![-0.5, 0.5], 2.0).entropy;
    assert!((0.0..1e-20).contains(&gapped), "{gapped:e}");
}
