//! Acceptance tests of the optimizers (`geometry-md.md` §4, §11).

use sphaira_opt::{
    CartesianOptimizer, CompatibilityMode, IdentityHessian, InitialHessian, OptimizationMethod,
    OptimizerConfig, SchlegelHessian, SchlegelPair, StepOutcome,
};

const METHODS: [OptimizationMethod; 5] = [
    OptimizationMethod::Opt,
    OptimizationMethod::Diis,
    OptimizationMethod::Bfgs,
    OptimizationMethod::Rf,
    OptimizationMethod::Ef,
];

fn max_abs(values: &[f64]) -> f64 {
    values.iter().map(|v| v.abs()).fold(0.0, f64::max)
}

fn quadratic_hessian() -> Vec<Vec<f64>> {
    let dim = 9;
    let mut h = vec![vec![0.0; dim]; dim];
    for i in 0..dim {
        h[i][i] = 1.5;
        if i + 1 < dim {
            h[i][i + 1] = 0.25;
            h[i + 1][i] = 0.25;
        }
    }
    h
}

fn quadratic_energy_gradient(x: &[f64], x_star: &[f64]) -> (f64, Vec<f64>) {
    let h = quadratic_hessian();
    let dim = x.len();
    let delta: Vec<f64> = (0..dim).map(|i| x[i] - x_star[i]).collect();
    let mut g = vec![0.0; dim];
    for i in 0..dim {
        for j in 0..dim {
            g[i] += h[i][j] * delta[j];
        }
    }
    let energy = 0.5 * delta.iter().zip(g.iter()).map(|(a, b)| a * b).sum::<f64>();
    (energy, g)
}

fn run_to_convergence<F>(
    opt: &mut CartesianOptimizer<IdentityHessian>,
    x0: &[f64],
    mut evaluate: F,
    max_steps: usize,
) -> (Vec<f64>, usize)
where
    F: FnMut(&[f64]) -> (f64, Vec<f64>),
{
    let mut x = x0.to_vec();
    for step in 0..max_steps {
        let (energy, g) = evaluate(&x);
        match opt.step(&x, &g, energy).unwrap() {
            StepOutcome::Converged => return (x, step),
            StepOutcome::Next(next) => x = next,
        }
    }
    let (_, g) = evaluate(&x);
    panic!(
        "did not converge in {max_steps} steps; max force {:e}",
        max_abs(&g)
    );
}

#[test]
fn all_methods_converge_on_quadratic_model() {
    let x_star = vec![0.5, -0.3, 0.2, 0.4, -0.1, 0.25, -0.35, 0.15, 0.45];
    let x0 = vec![0.0; 9];
    for method in METHODS {
        let config = OptimizerConfig::new(method, 3);
        let mut opt =
            CartesianOptimizer::new_cartesian(config, vec![false; 9], IdentityHessian).unwrap();
        let (x, steps) = run_to_convergence(
            &mut opt,
            &x0,
            |x| quadratic_energy_gradient(x, &x_star),
            1000,
        );
        let (_, g) = quadratic_energy_gradient(&x, &x_star);
        let force = max_abs(&g);
        assert!(
            force < 0.0003,
            "{method:?} finished in {steps} steps with max force {force:e}"
        );
        let distance = max_abs(
            &x.iter()
                .zip(x_star.iter())
                .map(|(a, b)| a - b)
                .collect::<Vec<_>>(),
        );
        assert!(
            distance < 1e-2,
            "{method:?} distance to minimum {distance:e}"
        );
    }
}

fn morse_energy_gradient(x: &[f64]) -> (f64, Vec<f64>) {
    let d = 0.2_f64;
    let a = 1.0_f64;
    let r_e = 1.5_f64;
    let mut energy = 0.0;
    let mut g = vec![0.0; 9];
    for i in 0..3 {
        for j in (i + 1)..3 {
            let diff = [
                x[3 * i] - x[3 * j],
                x[3 * i + 1] - x[3 * j + 1],
                x[3 * i + 2] - x[3 * j + 2],
            ];
            let r = (diff[0] * diff[0] + diff[1] * diff[1] + diff[2] * diff[2]).sqrt();
            let u = [diff[0] / r, diff[1] / r, diff[2] / r];
            let exp = (-a * (r - r_e)).exp();
            let one_minus = 1.0 - exp;
            energy += d * one_minus * one_minus;
            let dvdr = 2.0 * d * a * one_minus * exp;
            for alpha in 0..3 {
                g[3 * i + alpha] += dvdr * u[alpha];
                g[3 * j + alpha] -= dvdr * u[alpha];
            }
        }
    }
    (energy, g)
}

fn schlegel_cluster() -> SchlegelHessian {
    let mut pairs = Vec::new();
    for i in 0..3 {
        for j in 0..3 {
            if i != j {
                pairs.push(SchlegelPair {
                    atom_i: i,
                    atom_j: j,
                    shift: [0.0; 3],
                });
            }
        }
    }
    SchlegelHessian::new(vec![1, 1, 1], pairs).unwrap()
}

#[test]
fn all_methods_converge_on_morse_cluster() {
    let x0 = vec![
        0.0, 0.0, 0.0, // atom 0
        1.53, 0.04, 0.0, // atom 1
        0.72, 1.35, -0.03, // atom 2
    ];
    for method in METHODS {
        let config = OptimizerConfig::new(method, 3);
        let mut opt =
            CartesianOptimizer::new_cartesian(config, vec![false; 9], schlegel_cluster()).unwrap();
        let mut x = x0.clone();
        let mut converged = false;
        for _ in 0..2000 {
            let (energy, g) = morse_energy_gradient(&x);
            match opt.step(&x, &g, energy).unwrap() {
                StepOutcome::Converged => {
                    converged = true;
                    break;
                }
                StepOutcome::Next(next) => x = next,
            }
        }
        assert!(
            converged,
            "{method:?} did not converge on the Morse cluster"
        );
        let (energy, g) = morse_energy_gradient(&x);
        assert!(
            max_abs(&g) < 0.0003,
            "{method:?} max force {:e}",
            max_abs(&g)
        );
        assert!(energy.abs() < 1e-4, "{method:?} energy {energy:e}");
        for i in 0..3 {
            for j in (i + 1)..3 {
                let r = ((x[3 * i] - x[3 * j]).powi(2)
                    + (x[3 * i + 1] - x[3 * j + 1]).powi(2)
                    + (x[3 * i + 2] - x[3 * j + 2]).powi(2))
                .sqrt();
                assert!(
                    (r - 1.5).abs() < 1e-2,
                    "{method:?} pair ({i},{j}) distance {r}"
                );
            }
        }
    }
}

#[test]
fn already_converged_at_first_step() {
    let x = vec![0.0; 9];
    let g = vec![1e-5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    for method in METHODS {
        let config = OptimizerConfig::new(method, 3);
        let mut opt =
            CartesianOptimizer::new_cartesian(config, vec![false; 9], IdentityHessian).unwrap();
        assert_eq!(opt.step(&x, &g, 0.0).unwrap(), StepOutcome::Converged);
        assert_eq!(opt.state().step_count(), 0);
    }
}

#[test]
fn all_components_fixed_converges_immediately() {
    let x = vec![0.2, -0.1, 0.3];
    let g = vec![1.0, 1.0, 1.0];
    for method in METHODS {
        let config = OptimizerConfig::new(method, 1);
        let mut opt =
            CartesianOptimizer::new_cartesian(config, vec![true; 3], IdentityHessian).unwrap();
        assert_eq!(opt.step(&x, &g, 0.0).unwrap(), StepOutcome::Converged);
    }
}

#[test]
fn fixed_coordinates_stay_bitwise_unchanged() {
    let x_star = vec![0.5, -0.3, 0.2, 0.4, -0.1, 0.25, -0.35, 0.15, 0.45];
    let x0 = vec![0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9];
    let fixed = vec![true, false, true, false, true, false, false, false, true];
    for method in METHODS {
        let config = OptimizerConfig::new(method, 3);
        let mut opt =
            CartesianOptimizer::new_cartesian(config, fixed.clone(), IdentityHessian).unwrap();
        let mut x = x0.clone();
        for _ in 0..20 {
            let (energy, g) = quadratic_energy_gradient(&x, &x_star);
            match opt.step(&x, &g, energy).unwrap() {
                StepOutcome::Converged => break,
                StepOutcome::Next(next) => {
                    for i in 0..x.len() {
                        if fixed[i] {
                            assert_eq!(
                                next[i].to_bits(),
                                x0[i].to_bits(),
                                "{method:?} component {i}"
                            );
                        }
                    }
                    x = next;
                }
            }
        }
    }
}

#[test]
fn same_gradient_twice_uses_compatibility_modes() {
    let g = vec![1.0, 0.0, 0.0];
    for method in [
        OptimizationMethod::Diis,
        OptimizationMethod::Bfgs,
        OptimizationMethod::Rf,
        OptimizationMethod::Ef,
    ] {
        let mut config = OptimizerConfig::new(method, 1);
        config.mode = CompatibilityMode::Compatible;
        let mut compatible =
            CartesianOptimizer::new_cartesian(config, vec![false; 3], IdentityHessian).unwrap();
        let StepOutcome::Next(x1) = compatible.step(&[0.0; 3], &g, 0.0).unwrap() else {
            panic!("{method:?} converged on step 1");
        };
        assert_eq!(
            compatible.step(&x1, &g, 0.0).unwrap(),
            StepOutcome::Converged,
            "{method:?} compatible singular GDIIS"
        );

        let mut config = OptimizerConfig::new(method, 1);
        config.mode = CompatibilityMode::Recommended;
        let mut recommended =
            CartesianOptimizer::new_cartesian(config, vec![false; 3], IdentityHessian).unwrap();
        let StepOutcome::Next(x1) = recommended.step(&[0.0; 3], &g, 0.0).unwrap() else {
            panic!("{method:?} converged on step 1");
        };
        let StepOutcome::Next(x2) = recommended.step(&x1, &g, 0.0).unwrap() else {
            panic!("{method:?} recommended singular GDIIS did not fall back");
        };
        assert!(x2.iter().all(|v| v.is_finite()));
        assert!(x2 != x1, "{method:?} fallback did not move");
    }
}

#[test]
fn negative_curvature_switches_rf_and_ef_behavior() {
    let g0 = vec![1.0, 0.0, 0.0];
    let g1 = vec![2.0, 0.0, 0.0];

    let mut config = OptimizerConfig::new(OptimizationMethod::Rf, 1);
    config.mode = CompatibilityMode::Recommended;
    let mut rf_recommended =
        CartesianOptimizer::new_cartesian(config, vec![false; 3], IdentityHessian).unwrap();
    let StepOutcome::Next(x1) = rf_recommended.step(&[0.0; 3], &g0, 0.0).unwrap() else {
        panic!("RF converged on step 1");
    };
    assert!((x1[0] - 0.0).abs() > 0.1);
    let StepOutcome::Next(_) = rf_recommended.step(&x1, &g1, 0.0).unwrap() else {
        panic!("RF recommended did not step");
    };
    let expected_identity = vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    assert_eq!(rf_recommended.state().hessian().unwrap(), expected_identity);

    let mut config = OptimizerConfig::new(OptimizationMethod::Rf, 1);
    config.mode = CompatibilityMode::Compatible;
    let mut rf_compatible =
        CartesianOptimizer::new_cartesian(config, vec![false; 3], IdentityHessian).unwrap();
    let StepOutcome::Next(x1c) = rf_compatible.step(&[0.0; 3], &g0, 0.0).unwrap() else {
        panic!("RF compatible converged on step 1");
    };
    let StepOutcome::Next(_) = rf_compatible.step(&x1c, &g1, 0.0).unwrap() else {
        panic!("RF compatible did not step");
    };
    let compatible_h = rf_compatible.state().hessian().unwrap();
    assert!(
        (compatible_h[0] - 1e10).abs() < 1e-6,
        "RF compatible clamped entry {}",
        compatible_h[0]
    );
    let mut expected_compatible = vec![0.0; 9];
    expected_compatible[0] = compatible_h[0];
    expected_compatible[4] = 1.0;
    expected_compatible[8] = 1.0;
    assert_eq!(compatible_h, expected_compatible.as_slice());

    let config = OptimizerConfig::new(OptimizationMethod::Ef, 1);
    let mut ef =
        CartesianOptimizer::new_cartesian(config, vec![false; 3], IdentityHessian).unwrap();
    let StepOutcome::Next(x1e) = ef.step(&[0.0; 3], &g0, 0.0).unwrap() else {
        panic!("EF converged on step 1");
    };
    let StepOutcome::Next(_) = ef.step(&x1e, &g1, 0.0).unwrap() else {
        panic!("EF did not step");
    };
    assert_eq!(ef.state().hessian().unwrap(), expected_identity);
}

#[test]
fn restart_is_bitwise_identical() {
    let x_star = vec![0.5, -0.3, 0.2, 0.4, -0.1, 0.25, -0.35, 0.15, 0.45];
    let x0 = vec![0.0; 9];
    let stop_after = 3;
    let total_steps = 8;
    for method in METHODS {
        let config = OptimizerConfig::new(method, 3);
        let mut continuous =
            CartesianOptimizer::new_cartesian(config.clone(), vec![false; 9], IdentityHessian)
                .unwrap();
        let mut x = x0.clone();
        let mut continuous_positions = Vec::new();
        for _ in 0..total_steps {
            let (energy, g) = quadratic_energy_gradient(&x, &x_star);
            match continuous.step(&x, &g, energy).unwrap() {
                StepOutcome::Converged => {
                    continuous_positions.push(x.clone());
                }
                StepOutcome::Next(next) => {
                    x = next;
                    continuous_positions.push(x.clone());
                }
            }
        }

        let mut split =
            CartesianOptimizer::new_cartesian(config, vec![false; 9], IdentityHessian).unwrap();
        let mut x = x0.clone();
        for _ in 0..stop_after {
            let (energy, g) = quadratic_energy_gradient(&x, &x_star);
            if let StepOutcome::Next(next) = split.step(&x, &g, energy).unwrap() {
                x = next;
            }
        }
        let json = serde_json::to_string(&split).unwrap();
        let mut restored: CartesianOptimizer<IdentityHessian> =
            serde_json::from_str(&json).unwrap();
        for (step, expected) in continuous_positions
            .iter()
            .enumerate()
            .take(total_steps)
            .skip(stop_after)
        {
            let (energy, g) = quadratic_energy_gradient(&x, &x_star);
            match restored.step(&x, &g, energy).unwrap() {
                StepOutcome::Converged => {}
                StepOutcome::Next(next) => x = next,
            }
            let bits_now: Vec<u64> = x.iter().map(|v| v.to_bits()).collect();
            let bits_cont: Vec<u64> = expected.iter().map(|v| v.to_bits()).collect();
            assert_eq!(
                bits_now, bits_cont,
                "{method:?} diverged after restart at step {step}"
            );
        }
    }
}

#[test]
fn schlegel_model_builds_through_initial_hessian_trait() {
    let model = SchlegelHessian::new(
        vec![1, 1],
        vec![
            SchlegelPair {
                atom_i: 0,
                atom_j: 1,
                shift: [0.0; 3],
            },
            SchlegelPair {
                atom_i: 1,
                atom_j: 0,
                shift: [0.0; 3],
            },
        ],
    )
    .unwrap();
    let h = model
        .build(&[0.0, 0.0, 0.0, 1.0, 0.0, 0.0], &[false; 6])
        .unwrap();
    let d = 1.0 - (-0.2573);
    let k = 1.734 / (d * d * d);
    let expected = vec![
        0.1 + k,
        0.0,
        0.0,
        -k,
        0.0,
        0.0, // column 0
        0.0,
        0.1,
        0.0,
        0.0,
        0.0,
        0.0, // column 1
        0.0,
        0.0,
        0.1,
        0.0,
        0.0,
        0.0, // column 2
        -k,
        0.0,
        0.0,
        0.1 + k,
        0.0,
        0.0, // column 3
        0.0,
        0.0,
        0.0,
        0.0,
        0.1,
        0.0, // column 4
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.1, // column 5
    ];
    assert_eq!(h, expected);
}

#[test]
fn quasi_newton_caps_total_displacement_from_current_x() {
    let mut config = OptimizerConfig::new(OptimizationMethod::Bfgs, 1);
    config.mode = CompatibilityMode::Recommended;
    let mut opt =
        CartesianOptimizer::new_cartesian(config, vec![false; 3], IdentityHessian).unwrap();
    let StepOutcome::Next(x1) = opt.step(&[0.0; 3], &[1.0, 0.0, 0.0], 0.0).unwrap() else {
        panic!("BFGS converged on step 1");
    };
    assert!((x1[0] + 0.5).abs() < 1e-14, "step 1 x {}", x1[0]);
    let StepOutcome::Next(x2) = opt.step(&x1, &[0.99, 0.0, 0.0], 0.0).unwrap() else {
        panic!("BFGS converged on step 2");
    };
    assert!((x2[0] + 1.0).abs() < 1e-12, "capped x {}", x2[0]);
    assert_eq!(x2[1], 0.0);
    assert_eq!(x2[2], 0.0);
    assert!(opt.state().last_max_displacement() <= 0.5 + 1e-14);
}

#[test]
fn singular_gdiis_fallback_resumes_quasi_newton_on_step_3() {
    let g = vec![1.0, 0.0, 0.0];
    for method in [
        OptimizationMethod::Diis,
        OptimizationMethod::Bfgs,
        OptimizationMethod::Rf,
        OptimizationMethod::Ef,
    ] {
        let mut config = OptimizerConfig::new(method, 1);
        config.mode = CompatibilityMode::Recommended;
        let mut opt =
            CartesianOptimizer::new_cartesian(config, vec![false; 3], IdentityHessian).unwrap();
        let StepOutcome::Next(x1) = opt.step(&[0.0; 3], &g, 0.0).unwrap() else {
            panic!("{method:?} converged on step 1");
        };
        let StepOutcome::Next(x2) = opt.step(&x1, &g, 0.0).unwrap() else {
            panic!("{method:?} did not fall back on step 2");
        };
        assert!(
            (x2[0] - (x1[0] - 0.5)).abs() < 1e-14,
            "{method:?} fallback is not steepest descent"
        );
        assert_eq!(opt.state().stage_step(), 0, "{method:?} stage not reset");
        let StepOutcome::Next(x3) = opt.step(&x2, &g, 0.0).unwrap() else {
            panic!("{method:?} converged on step 3");
        };
        assert_eq!(
            opt.state().stage_step(),
            1,
            "{method:?} did not resume quasi-Newton at k = 1 on step 3"
        );
        match method {
            OptimizationMethod::Bfgs => {
                assert!(
                    opt.state().inverse_hessian().is_some(),
                    "BFGS inverse Hessian missing on step 3"
                );
            }
            OptimizationMethod::Rf | OptimizationMethod::Ef => {
                assert!(
                    opt.state().hessian().is_some(),
                    "{method:?} Hessian missing on step 3"
                );
            }
            _ => {}
        }
        assert!(x3.iter().all(|v| v.is_finite()));
    }
}

#[test]
fn rf_recommended_skips_update_on_zero_curvature() {
    let mut config = OptimizerConfig::new(OptimizationMethod::Rf, 1);
    config.mode = CompatibilityMode::Recommended;
    let mut opt =
        CartesianOptimizer::new_cartesian(config, vec![false; 3], IdentityHessian).unwrap();
    let StepOutcome::Next(x1) = opt.step(&[0.0; 3], &[1.0, 0.0, 0.0], 0.0).unwrap() else {
        panic!("RF converged on step 1");
    };
    // g1 - g0 is orthogonal to x1 - x0, so dx·dg == 0.
    let StepOutcome::Next(_) = opt.step(&x1, &[1.0, 1.0, 0.0], 0.0).unwrap() else {
        panic!("RF did not step on step 2");
    };
    let identity = vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    assert_eq!(opt.state().hessian().unwrap(), identity.as_slice());
}

#[test]
fn maximum_displacement_is_capped_at_half_bohr() {
    let g = vec![10.0, 5.0, 0.0];

    let config = OptimizerConfig::new(OptimizationMethod::Opt, 1);
    let mut opt =
        CartesianOptimizer::new_cartesian(config, vec![false; 3], IdentityHessian).unwrap();
    let StepOutcome::Next(next) = opt.step(&[0.0; 3], &g, 0.0).unwrap() else {
        panic!("Opt converged");
    };
    // Opt scales by the per-atom gradient norm sqrt(10^2 + 5^2) = 5 sqrt(5).
    let norm = (10.0_f64.powi(2) + 5.0_f64.powi(2)).sqrt();
    assert!(
        (next[0] + 0.5 * 10.0 / norm).abs() < 1e-14,
        "SD capped x {}",
        next[0]
    );
    assert!(
        (next[1] + 0.5 * 5.0 / norm).abs() < 1e-14,
        "SD capped y {}",
        next[1]
    );

    let config = OptimizerConfig::new(OptimizationMethod::Bfgs, 1);
    let mut opt =
        CartesianOptimizer::new_cartesian(config, vec![false; 3], IdentityHessian).unwrap();
    let StepOutcome::Next(next) = opt.step(&[0.0; 3], &g, 0.0).unwrap() else {
        panic!("BFGS converged");
    };
    assert!((next[0] + 0.5).abs() < 1e-14, "QN capped x {}", next[0]);
    assert!((next[1] + 0.25).abs() < 1e-14, "QN capped y {}", next[1]);
}

#[test]
fn steepest_descent_prefactor_rules() {
    let config = OptimizerConfig::new(OptimizationMethod::Opt, 1);
    let mut opt =
        CartesianOptimizer::new_cartesian(config, vec![false; 3], IdentityHessian).unwrap();
    let g = vec![0.01, 0.0, 0.0];
    let initial = 1.0 / (1.5 * 0.529177249);
    let mut x = vec![0.0; 3];
    let energies = [1.0, 1.0, 1.1, 1.0, 0.9];
    for (i, &energy) in energies.iter().enumerate() {
        let StepOutcome::Next(next) = opt.step(&x, &g, energy).unwrap() else {
            panic!("Opt converged at step {}", i + 1);
        };
        x = next;
        match i {
            0 => assert!((opt.state().steepest_descent_prefactor() - initial).abs() < 1e-14),
            2 => {
                // n = 3 > n = 2: halve s.
                assert!((opt.state().steepest_descent_prefactor() - initial / 2.0).abs() < 1e-14);
            }
            4 => {
                // n = 5 mod 4 = 1 and two consecutive decreases: multiply by 2.5.
                assert!(
                    (opt.state().steepest_descent_prefactor() - initial / 2.0 * 2.5).abs() < 1e-14
                );
            }
            _ => {}
        }
    }
}

#[test]
fn steepest_descent_switches_to_quasi_newton_at_start_diis() {
    let mut config = OptimizerConfig::new(OptimizationMethod::Bfgs, 1);
    config.start_diis = 3;
    let mut opt =
        CartesianOptimizer::new_cartesian(config, vec![false; 3], IdentityHessian).unwrap();
    let mut x = vec![0.0; 3];
    for step in 1..=4 {
        let g = vec![0.01 * (step as f64 + 1.0), 0.0, 0.0];
        let StepOutcome::Next(next) = opt.step(&x, &g, 1.0).unwrap() else {
            panic!("converged at step {step}");
        };
        x = next;
        match step {
            1 | 2 => assert_eq!(opt.state().stage_step(), step),
            3 | 4 => assert_eq!(opt.state().stage_step(), step - 2),
            _ => unreachable!(),
        }
    }
}

#[test]
fn steepest_descent_stays_until_start_diis_when_every_diis_is_smaller() {
    let mut config = OptimizerConfig::new(OptimizationMethod::Bfgs, 1);
    config.start_diis = 5;
    config.every_diis = 2;
    let mut opt =
        CartesianOptimizer::new_cartesian(config, vec![false; 3], IdentityHessian).unwrap();
    let mut x = vec![0.0; 3];
    for step in 1..=5 {
        let g = vec![0.01 * (step as f64 + 1.0), 0.0, 0.0];
        let StepOutcome::Next(next) = opt.step(&x, &g, 1.0).unwrap() else {
            panic!("converged at step {step}");
        };
        x = next;
        if step < 5 {
            assert_eq!(
                opt.state().stage_step(),
                step,
                "left steepest descent before start_diis at step {step}"
            );
        } else {
            assert_eq!(
                opt.state().stage_step(),
                1,
                "did not enter quasi-Newton at start_diis"
            );
        }
    }
}

#[test]
fn every_diis_switches_between_stages() {
    let mut config = OptimizerConfig::new(OptimizationMethod::Bfgs, 1);
    config.every_diis = 2;
    let mut opt =
        CartesianOptimizer::new_cartesian(config, vec![false; 3], IdentityHessian).unwrap();
    let mut x = vec![0.0; 3];
    for step in 1..=3 {
        let g = vec![0.01 * (step as f64 + 1.0), 0.0, 0.0];
        let StepOutcome::Next(next) = opt.step(&x, &g, 1.0).unwrap() else {
            panic!("converged at step {step}");
        };
        x = next;
        match step {
            1 | 2 => assert_eq!(opt.state().stage_step(), step),
            3 => assert_eq!(opt.state().stage_step(), 1),
            _ => unreachable!(),
        }
    }
    assert!((opt.state().steepest_descent_prefactor() - 1.0 / (1.5 * 0.529177249)).abs() < 1e-14);
}

#[test]
fn ef_prefactor_decays_when_energy_rises() {
    let config = OptimizerConfig::new(OptimizationMethod::Ef, 1);
    let mut opt =
        CartesianOptimizer::new_cartesian(config, vec![false; 3], IdentityHessian).unwrap();
    let mut x = vec![0.0; 3];
    let energies = [1.0, 1.1, 0.9, 1.2];
    for (i, &energy) in energies.iter().enumerate() {
        let g = vec![0.01 * (i as f64 + 1.0), 0.0, 0.0];
        let StepOutcome::Next(next) = opt.step(&x, &g, energy).unwrap() else {
            panic!("EF converged at step {}", i + 1);
        };
        x = next;
        match i {
            0 => assert!((opt.state().ef_prefactor() - 2.0).abs() < 1e-14),
            1 => assert!((opt.state().ef_prefactor() - 1.9).abs() < 1e-14),
            2 => assert!((opt.state().ef_prefactor() - 1.9).abs() < 1e-14),
            3 => assert!((opt.state().ef_prefactor() - 1.805).abs() < 1e-14),
            _ => unreachable!(),
        }
    }
}
