use std::f64::consts::TAU;
use std::sync::Arc;

use sphaira_blocks::{BlockMatrix, CpuEngine};
use sphaira_comm::{SelfComm, SimComm, SpeciesId, Spin};
use sphaira_grid::{
    GridPartition, GridSpec, LocalPoissonSolver, PoissonConfig, PoissonSolver, RealField,
    SpectrumKind,
};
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
        [1.0, 1e-3, 1e-5, 1e-7, 1e-9, 1e-11].map(pulay_beta_recip),
        [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    );
    assert_eq!(adjust_weight(0.01, 1.0, 1e-9, 0.001, 0.4), 0.001);
    assert_eq!(adjust_weight(0.2, 0.5, 0.5, 0.001, 0.4), 0.2);
}

#[test]
fn auto_kerker_factor_matches_book_analytic_cases() {
    // Cubic lattice: q_0 = 0.5 bohr^-1 independent of cell size (`density-mixing.md` Tests).
    for a in [5.0, 10.0, 23.7] {
        let b = TAU / a;
        let recip = [[b, 0.0, 0.0], [0.0, b, 0.0], [0.0, 0.0, b]];
        assert!((kerker_q0(&recip, None) - 0.5).abs() < 1e-14);
        assert!((auto_kerker_factor(&recip) - 0.5 / b).abs() < 1e-14);
        // Explicit gamma scales with b_min.
        assert!((kerker_q0(&recip, Some(0.8)) - 0.8 * b).abs() < 1e-14);
    }

    // 5 x 5 x 40 bohr rectangular box (`density-mixing.md` §4 example: 22.5 / 17 ≈ 1.3235 bohr^-1).
    let recip_box = [
        [TAU / 5.0, 0.0, 0.0],
        [0.0, TAU / 5.0, 0.0],
        [0.0, 0.0, TAU / 40.0],
    ];
    let expected_q0 = 22.5 / 17.0;
    assert!((kerker_q0(&recip_box, None) - expected_q0).abs() < 1e-12);

    // General orthorhombic cell: direct formula check.
    let recip_ortho = [[1.2, 0.0, 0.0], [0.0, 2.5, 0.0], [0.0, 0.0, 0.7]];
    let b_bar = (1.2 + 2.5 + 0.7) / 3.0;
    let delta_b = ((2.5 - 1.2) + (2.5 - 0.7) + (1.2 - 0.7)) / 3.0;
    let expected = 0.5 * (2.0 * delta_b / b_bar + 1.0);
    assert!((kerker_q0(&recip_ortho, None) - expected).abs() < 1e-12);
    assert!((auto_kerker_factor(&recip_ortho) - expected / 0.7).abs() < 1e-12);
}

#[test]
fn recip_mix_vector_matches_full_complex_spectrum_for_kerker_and_diisk() {
    // Non-orthogonal cell with even and odd divisions exercises conjugate-pair weights, Nyquist
    // planes, G = 0 weights (1.0 vs 0.5) and both norm normalizations (1/N_g vs 1/(N_g N_s)).
    let s = Structure::new(
        [[5.0, 0.6, 0.0], [0.3, 4.8, -0.4], [0.0, 0.5, 6.2]],
        vec![[0.0; 3]],
        vec![SpeciesId::new(0)],
        vec![[0.5, 0.5]],
    )
    .unwrap();

    for divs in [[4, 3, 4], [3, 4, 5]] {
        let spec = Arc::new(GridSpec::from_divisions(&s, divs, None).unwrap());
        let ng = spec.n_points();
        let q0 = kerker_q0(spec.reciprocal_lattice(), None);
        let a0: Vec<f64> = (0..ng).map(|i| ((i as f64) * 0.31).sin() + 0.4).collect();
        let a1: Vec<f64> = (0..ng).map(|i| ((i as f64) * 0.47).cos() - 0.25).collect();
        let b0: Vec<f64> = (0..ng).map(|i| ((i as f64) * 0.59).sin() - 0.15).collect();
        let b1: Vec<f64> = (0..ng).map(|i| ((i as f64) * 0.19).cos() + 0.35).collect();

        for n_spin in [1usize, 2usize] {
            let a_slices: Vec<&[f64]> = if n_spin == 1 {
                vec![&a0]
            } else {
                vec![&a0, &a1]
            };
            let b_slices: Vec<&[f64]> = if n_spin == 1 {
                vec![&b0]
            } else {
                vec![&b0, &b1]
            };

            let part1 = Arc::new(GridPartition::new(divs, 1).unwrap());
            let ra1 =
                RealField::scatter_from_full(Arc::clone(&spec), Arc::clone(&part1), 0, &a_slices)
                    .unwrap();
            let rb1 =
                RealField::scatter_from_full(Arc::clone(&spec), Arc::clone(&part1), 0, &b_slices)
                    .unwrap();
            let mut full_solver = LocalPoissonSolver::with_spectrum(
                Arc::clone(&spec),
                PoissonConfig::default(),
                SpectrumKind::Full,
            )
            .unwrap();
            let fa = full_solver.forward_fft(&SelfComm, &ra1).unwrap();
            let fb = full_solver.forward_fft(&SelfComm, &rb1).unwrap();

            for metric in [RecipMetric::kerker(q0), RecipMetric::rmm_diisk(q0)] {
                let va_full = RecipDensityVector::from_recip_field(&fa, metric);
                let vb_full = RecipDensityVector::from_recip_field(&fb, metric);
                let full_ip = va_full.inner(&vb_full, &SelfComm).unwrap();
                let full_norm = va_full.residual_norm(&SelfComm).unwrap();

                // Verify the explicit G = 0 weight and per-method norm denominator directly on the
                // full spectrum.
                let mut direct_ip = 0.0;
                let mut direct_norm = 0.0;
                for local_idx in 0..fa.local_len() {
                    let k = fa.g_coords_of_local(local_idx);
                    let g = fa.g_vector_of_local(local_idx);
                    let w = metric.weight(k, g);
                    if k == [0, 0, 0] {
                        assert_eq!(w, metric.g0_weight);
                    }
                    for sp in 0..n_spin {
                        let za = fa.spin_slice(Spin::new(sp))[local_idx] * ng as f64;
                        let zb = fb.spin_slice(Spin::new(sp))[local_idx] * ng as f64;
                        direct_ip += w * (za.re * zb.re + za.im * zb.im);
                        direct_norm += w * (za.re * za.re + za.im * za.im);
                    }
                }
                let denom = if metric.divide_by_n_spin {
                    (ng * n_spin) as f64
                } else {
                    ng as f64
                };
                assert!((full_ip - direct_ip).abs() <= 1e-11 * direct_ip.abs().max(1.0));
                assert!((full_norm - direct_norm / denom).abs() <= 1e-11 * full_norm.max(1.0));

                // Half-spectrum distributed over P = 1, 2, 3, 5 ranks matches full spectrum.
                let mut full_pre = va_full.clone();
                full_pre.precondition_mut();
                let full_pre_real = full_solver
                    .inverse_fft(&SelfComm, &full_pre.into_recip_field(), Arc::clone(&part1))
                    .unwrap();

                for p in [1, 2, 3, 5] {
                    let res = SimComm::run(p, |comm| {
                        let part = Arc::new(GridPartition::new(divs, p).unwrap());
                        let ra = RealField::scatter_from_full(
                            Arc::clone(&spec),
                            Arc::clone(&part),
                            comm.rank(),
                            &a_slices,
                        )
                        .unwrap();
                        let rb = RealField::scatter_from_full(
                            Arc::clone(&spec),
                            Arc::clone(&part),
                            comm.rank(),
                            &b_slices,
                        )
                        .unwrap();
                        let mut half_solver = LocalPoissonSolver::with_spectrum(
                            Arc::clone(&spec),
                            PoissonConfig::default(),
                            SpectrumKind::HalfLastAxis,
                        )
                        .unwrap();
                        let ha = half_solver.forward_fft(comm, &ra).unwrap();
                        let hb = half_solver.forward_fft(comm, &rb).unwrap();
                        let va = RecipDensityVector::from_recip_field(&ha, metric);
                        let vb = RecipDensityVector::from_recip_field(&hb, metric);
                        let ip = va.inner(&vb, comm).unwrap();
                        let norm = va.residual_norm(comm).unwrap();
                        let mut pre = va.clone();
                        pre.precondition_mut();
                        let pre_real = half_solver
                            .inverse_fft(comm, &pre.into_recip_field(), Arc::clone(&part))
                            .unwrap();
                        let pre_s0 = pre_real.gather_full(comm, Spin::new(0)).unwrap();
                        (ip, norm, pre_s0)
                    });
                    for (ip, norm, pre_s0) in res {
                        assert!(
                            (ip - full_ip).abs() <= 1e-11 * full_ip.abs().max(1.0),
                            "divs={divs:?} n_spin={n_spin} P={p}: ip {ip} vs {full_ip}"
                        );
                        assert!(
                            (norm - full_norm).abs() <= 1e-11 * full_norm.max(1.0),
                            "divs={divs:?} n_spin={n_spin} P={p}: norm {norm} vs {full_norm}"
                        );
                        let max_pre_err = pre_s0
                            .iter()
                            .zip(full_pre_real.spin_slice(Spin::new(0)))
                            .map(|(x, y)| (x - y).abs())
                            .fold(0.0f64, f64::max);
                        assert!(max_pre_err < 1e-11, "P={p}: max_pre_err={max_pre_err:e}");
                    }
                }
            }
        }
    }
}

#[test]
fn kerker_and_rmm_diisk_solve_a_reciprocal_linear_model_and_agree_across_ranks() {
    // Linear map in reciprocal space: n_out(G) = n*(G) + J(G) (n_in(G) - n*(G))
    // with a Thomas–Fermi-like response J(G) = -q_tf^2 / (G^2 + 0.1) at G != 0, J(0) = -0.2.
    let s = Structure::new(
        [[6.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 6.0]],
        vec![[0.0; 3]],
        vec![SpeciesId::new(0)],
        vec![[0.5, 0.5]],
    )
    .unwrap();
    let divs = [4, 4, 4];
    let spec = Arc::new(GridSpec::from_divisions(&s, divs, None).unwrap());
    let ng = spec.n_points();
    let target: Vec<f64> = (0..ng)
        .map(|i| 1.0 + 0.2 * ((i as f64) * 0.37).sin())
        .collect();
    let init: Vec<f64> = (0..ng)
        .map(|i| 0.8 + 0.1 * ((i as f64) * 0.23).cos())
        .collect();

    let run_model =
        |method: MixingMethod, every_pulay: usize, p: usize| -> Vec<(f64, f64, Vec<f64>)> {
            let params = MixingParams {
                method,
                init_weight: 0.3,
                min_weight: 0.001,
                max_weight: 0.6,
                history: 6,
                start_pulay: 4,
                every_pulay,
                kerker_factor: None,
            };
            SimComm::run(p, |comm| {
                let part = Arc::new(GridPartition::new(divs, p).unwrap());
                let mut solver =
                    LocalPoissonSolver::new(Arc::clone(&spec), PoissonConfig::default()).unwrap();
                let mut n_in = RealField::scatter_from_full(
                    Arc::clone(&spec),
                    Arc::clone(&part),
                    comm.rank(),
                    &[&init],
                )
                .unwrap();
                let n_star = RealField::scatter_from_full(
                    Arc::clone(&spec),
                    Arc::clone(&part),
                    comm.rank(),
                    &[&target],
                )
                .unwrap();
                let n_star_g = solver.forward_fft(comm, &n_star).unwrap();
                let mut n_in_g = solver.forward_fft(comm, &n_in).unwrap();
                let mut mixer = Mixer::new(params).unwrap();
                for n in 1..=20 {
                    // n_out(G) = n*(G) + J(G) * (n_in(G) - n*(G))
                    let mut diff = n_in_g.clone();
                    diff.axpy_mut(-1.0, &n_star_g).unwrap();
                    diff.apply_real_multiplier_mut(|k, g| {
                        if k == [0, 0, 0] {
                            -0.2
                        } else {
                            let g2 = g[0] * g[0] + g[1] * g[1] + g[2] * g[2];
                            -1.5 / (g2 + 0.5)
                        }
                    });
                    let mut n_out_g = n_star_g.clone();
                    n_out_g.axpy_mut(1.0, &diff).unwrap();
                    let next_g = mixer.mix_recip_density(n, &n_in_g, &n_out_g, comm).unwrap();
                    if n > 1 {
                        n_in = solver
                            .inverse_fft(comm, &next_g, Arc::clone(&part))
                            .unwrap();
                    }
                    n_in_g = next_g;
                }
                let final_real = n_in.gather_full(comm, Spin::new(0)).unwrap();
                (mixer.norm(), mixer.weight(), final_real)
            })
        };

    for (method, every) in [
        (MixingMethod::Kerker, 1),
        (MixingMethod::RmmDiisk, 1),
        (MixingMethod::RmmDiisk, 2),
    ] {
        let ref_out = &run_model(method, every, 1)[0];
        let max_err = ref_out
            .2
            .iter()
            .zip(&target)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        let tol = if method == MixingMethod::Kerker {
            1e-3
        } else {
            1e-9
        };
        assert!(
            max_err < tol,
            "method={method:?} every={every}: max_err={max_err:e}, norm={:e}",
            ref_out.0
        );
        for p in [2, 3, 5] {
            for (norm, weight, field) in run_model(method, every, p) {
                assert!((norm - ref_out.0).abs() <= 1e-11 * ref_out.0.max(1.0));
                assert!((weight - ref_out.1).abs() <= 1e-12);
                let diff = field
                    .iter()
                    .zip(&ref_out.2)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f64, f64::max);
                assert!(diff < 1e-11, "method={method:?} P={p}: diff={diff:e}");
            }
        }
    }
}
