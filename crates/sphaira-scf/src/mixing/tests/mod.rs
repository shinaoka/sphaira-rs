use std::sync::Arc;

use sphaira_blocks::{BlockMatrix, CpuEngine};
use sphaira_comm::{SelfComm, SpeciesId, Spin};
use sphaira_structure::{AtomPartition, OrbitalLayout, PairGraph, Structure};

use super::*;

/// One atom with two orbitals: a 2x2 block matrix.
fn block(values: [f64; 4]) -> BlockMatrix<f64> {
    let cell = [[20.0, 0.0, 0.0], [0.0, 20.0, 0.0], [0.0, 0.0, 20.0]];
    let structure = Structure::new(
        cell,
        vec![[0.0; 3]],
        vec![SpeciesId::new(0)],
        vec![[0.5; 2]],
    )
    .unwrap();
    let layout = Arc::new(OrbitalLayout::from_counts(vec![2]));
    let graph = Arc::new(PairGraph::from_atom_cutoffs(&structure, &[1.0]).unwrap());
    let partition = Arc::new(AtomPartition::new(&structure, &layout, &graph, 1).unwrap());
    let mut m = BlockMatrix::zeros(graph, layout, partition, 0, 1).unwrap();
    m.spin_values_mut(Spin::new(0)).copy_from_slice(&values);
    m
}

const FIXED_POINT: [f64; 4] = [1.0, -0.5, -0.5, 2.0];

/// `x_out = x* + J (x_in - x*)` with diagonal `J`.
fn map(x: &BlockMatrix<f64>) -> BlockMatrix<f64> {
    let jacobian = [-1.5, 0.6, 0.6, -0.4];
    let mut out = x.clone();
    for ((o, &j), &f) in out
        .spin_values_mut(Spin::new(0))
        .iter_mut()
        .zip(&jacobian)
        .zip(&FIXED_POINT)
    {
        *o = f + j * (*o - f);
    }
    out
}

/// Iterates the map through the mixer and returns the iteration at which the input is within
/// `tolerance` of the fixed point.
fn iterations(params: MixingParams, tolerance: f64, limit: usize) -> Option<usize> {
    let mut mixer = Mixer::new(params).unwrap();
    let mut input = block([0.0; 4]);
    for n in 1..=limit {
        let out = map(&input);
        input = mixer.mix_density(n, &out, &SelfComm).unwrap();
        let error = input
            .spin_values(Spin::new(0))
            .iter()
            .zip(&FIXED_POINT)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        if error < tolerance {
            return Some(n);
        }
    }
    None
}

#[test]
fn rmm_diis_solves_a_linear_fixed_point_problem() {
    let params = MixingParams {
        method: MixingMethod::RmmDiis,
        history: 7,
        start_pulay: 5,
        ..MixingParams::default()
    };
    // Three distinct eigenvalues of J: Pulay is exact once the history spans them.
    let n = iterations(params, 1e-10, 30).expect("converges");
    assert!(n <= 12, "converged only at iteration {n}");
}

#[test]
fn simple_mixing_solves_a_linear_fixed_point_problem() {
    // w < 2 / (1 - lambda_min) = 0.8 keeps every mode contracting. The tolerance stays above the
    // absolute `1e-9` floor of the weight adjustment, below which `w` drops to its minimum.
    assert!(iterations(MixingParams::default(), 1e-4, 100).is_some());
}

#[test]
fn hamiltonian_stage_mixes_with_weight_one_then_the_adjusted_weight() {
    let mut mixer = Mixer::new(MixingParams {
        method: MixingMethod::RmmDiis,
        start_pulay: 5,
        ..MixingParams::default()
    })
    .unwrap();
    let mut h = block([1.0, 0.0, 0.0, 1.0]);
    mixer.mix_hamiltonian(1, &mut h, &SelfComm).unwrap();
    assert_eq!((mixer.norm(), h.spin_values(Spin::new(0))[0]), (1.0, 1.0));
    // Residual (0.5, 0, 0, 0): N = 0.25 / N_atom, w = 0.3 * 1 / (1 - 0.25) = 0.4.
    let mut h = block([1.5, 0.0, 0.0, 1.0]);
    mixer.mix_hamiltonian(2, &mut h, &SelfComm).unwrap();
    assert_eq!(mixer.norm(), 0.25);
    assert!((mixer.weight() - 0.4).abs() < 1e-15);
    assert!((h.spin_values(Spin::new(0))[0] - 1.2).abs() < 1e-15);
    // n > P/2: H is left alone.
    let mut h = block([3.0, 0.0, 0.0, 1.0]);
    mixer.mix_hamiltonian(3, &mut h, &SelfComm).unwrap();
    assert_eq!(h.spin_values(Spin::new(0))[0], 3.0);
}

#[test]
fn density_residual_is_taken_against_the_first_output_after_the_hamiltonian_stage() {
    let mut mixer = Mixer::new(MixingParams {
        method: MixingMethod::RmmDiis,
        start_pulay: 5,
        ..MixingParams::default()
    })
    .unwrap();
    for (n, x) in [(1, 1.0), (2, 2.0)] {
        let next = mixer
            .mix_density(n, &block([x, 0.0, 0.0, 0.0]), &SelfComm)
            .unwrap();
        assert_eq!(next.spin_values(Spin::new(0))[0], x);
    }
    mixer
        .mix_density(3, &block([4.0, 0.0, 0.0, 0.0]), &SelfComm)
        .unwrap();
    assert_eq!(mixer.norm(), 9.0);
}

#[test]
fn pulay_coefficients_match_the_closed_form() {
    let a = vec![
        vec![2.0, 0.5, 0.1],
        vec![0.5, 1.0, 0.2],
        vec![0.1, 0.2, 3.0],
    ];
    let alpha = pulay_coefficients(&mut CpuEngine::serial(), &a).unwrap();
    assert!((alpha.iter().sum::<f64>() - 1.0).abs() < 1e-13);
    // Stationarity: (A alpha)_i is the same for every i.
    let gradient: Vec<f64> = a
        .iter()
        .map(|row| row.iter().zip(&alpha).map(|(a, x)| a * x).sum())
        .collect();
    assert!((gradient[0] - gradient[1]).abs() < 1e-13);
    assert!((gradient[0] - gradient[2]).abs() < 1e-13);
}

#[test]
fn pulay_coefficients_fall_back_for_vanishing_residuals() {
    let a = vec![vec![0.0; 3]; 3];
    let alpha = pulay_coefficients(&mut CpuEngine::serial(), &a).unwrap();
    assert_eq!(alpha, vec![0.1, 0.9, 0.0]);
}

#[test]
fn pulay_coefficients_fall_back_for_a_singular_system() {
    // Two identical residuals: the bordered matrix has two equal rows.
    let a = vec![vec![1.0, 1.0], vec![1.0, 1.0]];
    let alpha = pulay_coefficients(&mut CpuEngine::serial(), &a).unwrap();
    assert_eq!(alpha, vec![0.1, 0.9]);
}

#[test]
fn beta_table_and_weight_bounds() {
    assert_eq!(
        [1.0, 0.05, 0.005, 5e-4, 5e-5].map(pulay_beta),
        [0.5, 0.6, 0.7, 0.8, 1.0]
    );
    assert_eq!(
        [1.0, 1e-3, 1e-5, 1e-7, 1e-9, 1e-11].map(pulay_beta_diisk),
        [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    );
    assert_eq!(adjust_weight(0.01, 1.0, 1e-9, 0.001, 0.4), 0.001);
    assert_eq!(adjust_weight(0.2, 0.5, 0.5, 0.001, 0.4), 0.2);
}

#[test]
fn automatic_kerker_factor_matches_book_examples() {
    use std::f64::consts::TAU;

    // Isotropic cubic cell: q_0 = γ b_min = 0.5 bohr^-1 independent of box size.
    let cubic = [
        [TAU / 18.0, 0.0, 0.0],
        [0.0, TAU / 18.0, 0.0],
        [0.0, 0.0, TAU / 18.0],
    ];
    assert!((kerker_q0(&cubic, None) - 0.5).abs() < 1e-14);
    assert!((automatic_kerker_factor(&cubic) - 0.5 / (TAU / 18.0)).abs() < 1e-14);

    // Rectangular 5 x 5 x 40 bohr box: book gives q_0 ≈ 1.32 bohr^-1 (`density-mixing.md` §4).
    // Exact value: b_bar = (8 + 8 + 1) / 120 * 2pi, delta_b = 14 / 120 * 2pi,
    // q_0 = 0.5 * (2 * 14 / 17 + 1) = 45 / 34 ≈ 1.323529...
    let rect = [
        [TAU / 5.0, 0.0, 0.0],
        [0.0, TAU / 5.0, 0.0],
        [0.0, 0.0, TAU / 40.0],
    ];
    let q0 = kerker_q0(&rect, None);
    assert!((q0 - 45.0 / 34.0).abs() < 1e-12, "q0 = {q0}");
    // Explicit Kerker factor multiplies b_min.
    assert!((kerker_q0(&rect, Some(2.0)) - 2.0 * (TAU / 40.0)).abs() < 1e-14);
}

#[test]
fn rmm_diis_two_spin_sums_both_channels_in_norm() {
    let cell = [[20.0, 0.0, 0.0], [0.0, 20.0, 0.0], [0.0, 0.0, 20.0]];
    let structure = Structure::new(
        cell,
        vec![[0.0; 3]],
        vec![SpeciesId::new(0)],
        vec![[0.6, 0.4]],
    )
    .unwrap();
    let layout = Arc::new(OrbitalLayout::from_counts(vec![1]));
    let graph = Arc::new(PairGraph::from_atom_cutoffs(&structure, &[1.0]).unwrap());
    let partition = Arc::new(AtomPartition::new(&structure, &layout, &graph, 1).unwrap());
    let make = |u: f64, d: f64| {
        let mut m = BlockMatrix::zeros(
            Arc::clone(&graph),
            Arc::clone(&layout),
            Arc::clone(&partition),
            0,
            2,
        )
        .unwrap();
        m.spin_values_mut(Spin::new(0))[0] = u;
        m.spin_values_mut(Spin::new(1))[0] = d;
        m
    };
    let mut mixer = Mixer::new(MixingParams {
        method: MixingMethod::Simple,
        ..MixingParams::default()
    })
    .unwrap();
    let _ = mixer.mix_density(1, &make(1.0, 2.0), &SelfComm).unwrap();
    let _ = mixer.mix_density(2, &make(4.0, 6.0), &SelfComm).unwrap();
    // Residual is (3, 4) -> squared norm = 9 + 16 = 25.
    assert!((mixer.norm() - 25.0).abs() < 1e-14);
}

#[test]
fn kerker_and_rmm_diisk_converge_and_agree_across_ranks() {
    use sphaira_comm::SimComm;
    use sphaira_grid::{
        GridPartition, GridSpec, LocalPoissonSolver, PoissonConfig, PoissonSolver, RealField,
    };

    let cell = [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]];
    let structure = Structure::new(
        cell,
        vec![[0.0; 3]],
        vec![SpeciesId::new(0)],
        vec![[0.6, 0.4]],
    )
    .unwrap();
    let spec = Arc::new(GridSpec::from_divisions(&structure, [4, 4, 4], None).unwrap());
    let ng = spec.n_points();
    let target_u: Vec<f64> = (0..ng)
        .map(|i| 0.2 + 0.05 * (i as f64 * 0.3).sin())
        .collect();
    let target_d: Vec<f64> = (0..ng)
        .map(|i| 0.1 + 0.04 * (i as f64 * 0.5).cos())
        .collect();
    let init_u = vec![0.15; ng];
    let init_d = vec![0.15; ng];

    let run_method = |p: usize, method: MixingMethod, every_pulay: usize| {
        SimComm::run(p, |comm| {
            let part = Arc::new(GridPartition::new(spec.divisions(), p).unwrap());
            let mut solver =
                LocalPoissonSolver::new(Arc::clone(&spec), PoissonConfig::default()).unwrap();
            let target = RealField::scatter_from_full(
                Arc::clone(&spec),
                Arc::clone(&part),
                comm.rank(),
                &[&target_u, &target_d],
            )
            .unwrap();
            let target_g = solver
                .forward_fft(comm, &target)
                .unwrap()
                .into_mixing_unnormalized();
            let mut input_g = solver
                .forward_fft(
                    comm,
                    &RealField::scatter_from_full(
                        Arc::clone(&spec),
                        Arc::clone(&part),
                        comm.rank(),
                        &[&init_u, &init_d],
                    )
                    .unwrap(),
                )
                .unwrap()
                .into_mixing_unnormalized();
            let mut mixer = Mixer::new(MixingParams {
                method,
                init_weight: 0.2,
                min_weight: 0.01,
                max_weight: 0.5,
                history: 10,
                start_pulay: 4,
                every_pulay,
                kerker_factor: None,
            })
            .unwrap();
            // Linear fixed-point map in reciprocal space: n_out = n* - 0.5 (n_in - n*).
            for n in 1..=25 {
                let mut out_g = target_g.clone();
                let mut diff = input_g.clone();
                diff.axpy_mut(-1.0, &target_g).unwrap();
                out_g.axpy_mut(-0.5, &diff).unwrap();
                input_g = mixer.mix_recip_density(n, &input_g, &out_g, comm).unwrap();
            }
            let back = solver
                .inverse_fft(comm, &input_g.into_normalized(), part)
                .unwrap();
            let g0 = back.gather_full(comm, Spin::new(0)).unwrap();
            let g1 = back.gather_full(comm, Spin::new(1)).unwrap();
            (mixer.norm(), g0, g1)
        })
    };

    for &(method, every_pulay, tol) in &[
        (MixingMethod::RmmDiisk, 1, 1e-10),
        (MixingMethod::RmmDiisk, 2, 1e-8),
        (MixingMethod::Kerker, 1, 1e-4),
    ] {
        let ref_run = &run_method(1, method, every_pulay)[0];
        let err_u = ref_run
            .1
            .iter()
            .zip(&target_u)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        let err_d = ref_run
            .2
            .iter()
            .zip(&target_d)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        assert!(
            err_u < tol && err_d < tol,
            "{method:?} E={every_pulay}: err_u={err_u:.3e} err_d={err_d:.3e}"
        );
        for p in [2, 3] {
            for (norm, g0, g1) in run_method(p, method, every_pulay) {
                assert!(
                    (norm - ref_run.0).abs() <= 1e-12 * ref_run.0.max(1.0),
                    "{method:?} P={p}: norm {norm} vs {}",
                    ref_run.0
                );
                let du = g0
                    .iter()
                    .zip(&ref_run.1)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0, f64::max);
                let dd = g1
                    .iter()
                    .zip(&ref_run.2)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0, f64::max);
                assert!(
                    du < 1e-12 && dd < 1e-12,
                    "{method:?} P={p}: du={du} dd={dd}"
                );
            }
        }
    }
}
