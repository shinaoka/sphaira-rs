use std::f64::consts::TAU;
use std::sync::Arc;

use sphaira_comm::{Comm, SelfComm, SimComm, SpeciesId, Spin};
use sphaira_structure::Structure;

use crate::error::GridError;
use crate::field::RealField;
use crate::partition::GridPartition;
use crate::plans::HaloPlan;
use crate::spec::GridSpec;
use crate::test_util::max_finite_residual;
use crate::xc::{GradFit27, XcFunctional, ZetaClampRule, compute_xc_grid};

#[test]
fn grad_fit_27_exact_for_quadratic_polynomials_on_skewed_cell() {
    // Exact skewed step matrix from book `tools/check_grid_poisson_xc.py`.
    let h = [[0.20, 0.0, 0.0], [0.07, 0.19, 0.0], [0.03, 0.05, 0.21]];
    let fit = GradFit27::from_step_vectors(h).unwrap();

    // Arbitrary quadratic polynomial: c0 + c1 x + c2 y + c3 z + c4 x^2 + c5 y^2 + c6 z^2
    // + c7 x y + c8 y z + c9 z x.
    let c = [0.7, -1.2, 0.85, -0.4, 0.6, -0.9, 0.35, 1.1, -0.55, 0.45];
    let poly2 = |r: [f64; 3]| -> f64 {
        let [x, y, z] = r;
        c[0] + c[1] * x
            + c[2] * y
            + c[3] * z
            + c[4] * x * x
            + c[5] * y * y
            + c[6] * z * z
            + c[7] * x * y
            + c[8] * y * z
            + c[9] * z * x
    };
    let grad2 = |r: [f64; 3]| -> [f64; 3] {
        let [x, y, z] = r;
        [
            c[1] + 2.0 * c[4] * x + c[7] * y + c[9] * z,
            c[2] + 2.0 * c[5] * y + c[7] * x + c[8] * z,
            c[3] + 2.0 * c[6] * z + c[8] * y + c[9] * x,
        ]
    };

    let r0 = [0.3, -0.2, 0.5];
    let mut stencil = [0.0f64; 27];
    let mut m = 0usize;
    for j in -1..=1 {
        for k in -1..=1 {
            for l in -1..=1 {
                let r = [
                    r0[0] + (j as f64) * h[0][0] + (k as f64) * h[1][0] + (l as f64) * h[2][0],
                    r0[1] + (j as f64) * h[0][1] + (k as f64) * h[1][1] + (l as f64) * h[2][1],
                    r0[2] + (j as f64) * h[0][2] + (k as f64) * h[1][2] + (l as f64) * h[2][2],
                ];
                stencil[m] = poly2(r);
                m += 1;
            }
        }
    }
    let got = fit.eval_stencil(&stencil);
    let exact = grad2(r0);
    let err = max_finite_residual((0..3).map(|d| (got[d] - exact[d]).abs()));
    assert!(err < 1e-13, "skewed quadratic gradient error {err:.3e}");

    // Verify conditioning on a fine skewed grid (h ~ 0.04 bohr).
    let h_fine = [
        [0.04, 0.005, 0.0],
        [0.012, 0.038, 0.004],
        [0.006, 0.01, 0.042],
    ];
    let fit_fine = GradFit27::from_step_vectors(h_fine).unwrap();
    let mut stencil_fine = [0.0f64; 27];
    let mut m = 0usize;
    for j in -1..=1 {
        for k in -1..=1 {
            for l in -1..=1 {
                let r = [
                    r0[0]
                        + (j as f64) * h_fine[0][0]
                        + (k as f64) * h_fine[1][0]
                        + (l as f64) * h_fine[2][0],
                    r0[1]
                        + (j as f64) * h_fine[0][1]
                        + (k as f64) * h_fine[1][1]
                        + (l as f64) * h_fine[2][1],
                    r0[2]
                        + (j as f64) * h_fine[0][2]
                        + (k as f64) * h_fine[1][2]
                        + (l as f64) * h_fine[2][2],
                ];
                stencil_fine[m] = poly2(r);
                m += 1;
            }
        }
    }
    let got_fine = fit_fine.eval_stencil(&stencil_fine);
    let err_fine = max_finite_residual((0..3).map(|d| (got_fine[d] - exact[d]).abs()));
    assert!(
        err_fine < 1e-12,
        "fine skewed quadratic gradient error {err_fine:.3e}"
    );
}

#[test]
fn grad_fit_27_matches_central_differences_on_orthogonal_grid_and_is_antisymmetric() {
    let h = [[0.20, 0.0, 0.0], [0.0, 0.25, 0.0], [0.0, 0.0, 0.30]];
    let fit = GradFit27::from_step_vectors(h).unwrap();
    let w = fit.weights();

    // Central difference indices in row-major (j, k, l) ∈ {-1, 0, 1}^3:
    // center (0,0,0) = 13; (+1,0,0) = 22, (-1,0,0) = 4; (0,+1,0) = 16, (0,-1,0) = 10;
    // (0,0,+1) = 14, (0,0,-1) = 12.
    let expected_pairs = [
        (0, 22, 4, 1.0 / (2.0 * 0.20)),
        (1, 16, 10, 1.0 / (2.0 * 0.25)),
        (2, 14, 12, 1.0 / (2.0 * 0.30)),
    ];
    for (axis, plus_idx, minus_idx, val) in expected_pairs {
        for (m, &wm) in w[axis].iter().enumerate() {
            let exp = if m == plus_idx {
                val
            } else if m == minus_idx {
                -val
            } else {
                0.0
            };
            assert!(
                (wm - exp).abs() < 1e-13,
                "axis={axis} m={m}: got {wm} expected {exp}",
            );
        }
    }

    // Even on a skewed cell, inversion symmetry d_{-m} = -d_m implies w[axis][26 - m] == -w[axis][m],
    // making the discrete gradient operator exactly skew-adjoint (D^T = -D) on any periodic grid.
    let h_skew = [[0.20, 0.0, 0.0], [0.07, 0.19, 0.0], [0.03, 0.05, 0.21]];
    let fit_skew = GradFit27::from_step_vectors(h_skew).unwrap();
    for axis in 0..3 {
        for m in 0..27 {
            let sum = fit_skew.weights()[axis][m] + fit_skew.weights()[axis][26 - m];
            assert!(
                sum.abs() < 1e-13,
                "skew antisymmetry violated for axis={axis} m={m}: {sum:.3e}"
            );
        }
    }
}

#[test]
fn gga_same_partition_different_fit_step_vector_returns_grid_mismatch() {
    let structure = Structure::new(
        [[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
        vec![[0.0; 3]],
        vec![SpeciesId::new(0)],
        vec![[0.5, 0.5]],
    )
    .unwrap();
    let spec = Arc::new(GridSpec::from_divisions(&structure, [4; 3], None).unwrap());
    let partition = Arc::new(GridPartition::new(spec.divisions(), 1).unwrap());
    let halo = HaloPlan::build(&SelfComm, Arc::clone(&partition)).unwrap();
    let pcc = RealField::zeros(Arc::clone(&spec), partition, 0, 1).unwrap();
    let mut density = pcc.clone();
    density.spin_slice_mut(Spin::new(0)).fill(0.1);
    let matching_fit = GradFit27::from_grid_spec(&spec).unwrap();
    let mut wrong_steps = *spec.step_vectors();
    wrong_steps[0][0] *= 1.25;
    let wrong_fit = GradFit27::from_step_vectors(wrong_steps).unwrap();
    let evaluate = |fit| {
        compute_xc_grid(
            &SelfComm,
            XcFunctional::GgaPbe,
            &density,
            &pcc,
            Some((&halo, fit)),
            ZetaClampRule::Symmetric,
        )
    };
    assert!(evaluate(&matching_fit).is_ok());
    assert!(matches!(
        evaluate(&wrong_fit),
        Err(GridError::GridMismatch { .. })
    ));
}

/// Verifies the discrete variational derivative identity for the two-pass GGA-PBE potential:
/// `d E_xc[n + ε δn] / dε |_{ε=0} == ΔV Σ_{p,σ} v_{xc,σ}(r_p) δn_σ(r_p)`
/// on a **skewed non-orthogonal** periodic cell for both unpolarized and spin-polarized densities.
#[test]
fn gga_pbe_two_pass_potential_matches_discrete_variational_derivative_on_skewed_grid() {
    let lattice = [[6.0, 0.0, 0.0], [1.4, 5.6, 0.0], [0.8, 1.1, 6.3]];
    let s = Structure::new(
        lattice,
        vec![[0.0, 0.0, 0.0]],
        vec![SpeciesId::new(0)],
        vec![[0.5, 0.5]],
    )
    .unwrap();
    let spec = Arc::new(GridSpec::from_divisions(&s, [8, 9, 10], Some([0.0; 3])).unwrap());
    let part = Arc::new(GridPartition::new(spec.divisions(), 1).unwrap());
    let halo = HaloPlan::build(&SelfComm, Arc::clone(&part)).unwrap();
    let fit = GradFit27::from_grid_spec(&spec).unwrap();
    let [n0, n1, n2] = spec.divisions();

    let build_periodic = |f: &dyn Fn(f64, f64, f64) -> f64| -> Vec<f64> {
        let mut out = Vec::with_capacity(spec.n_points());
        for i0 in 0..n0 {
            let u0 = (i0 as f64) / (n0 as f64);
            for i1 in 0..n1 {
                let u1 = (i1 as f64) / (n1 as f64);
                for i2 in 0..n2 {
                    let u2 = (i2 as f64) / (n2 as f64);
                    out.push(f(u0, u1, u2));
                }
            }
        }
        out
    };

    // Smooth strictly positive spin-polarized density + PCC + smooth perturbation δn.
    let nu_vec = build_periodic(&|u0, u1, u2| {
        0.12 + 0.04 * (TAU * u0).cos() + 0.025 * (TAU * (u1 - u2)).sin()
    });
    let nd_vec = build_periodic(&|u0, u1, u2| {
        0.06 + 0.02 * (TAU * u1).cos() + 0.015 * (TAU * (u0 + u2)).sin()
    });
    let pcc_u = build_periodic(&|u0, u1, u2| 0.015 + 0.005 * (TAU * (u0 + u1 + u2)).cos());
    let pcc_d = build_periodic(&|u0, u1, _u2| 0.010 + 0.004 * (TAU * (u0 - u1)).cos());
    // Use a perturbation with non-vanishing integral projection and optimal central-FD step 1e-5
    // (avoiding catastrophic cancellation in E ~ O(10 Ha)).
    let dnu_vec = build_periodic(&|u0, u1, u2| {
        0.15 + 0.08 * (TAU * (2.0 * u0 - u1)).sin() + 0.06 * (TAU * u2).cos()
    });
    let dnd_vec = build_periodic(&|u0, u1, u2| {
        -0.05 + 0.07 * (TAU * (u1 + u2)).cos() - 0.05 * (TAU * u0).sin()
    });

    let dens =
        RealField::scatter_from_full(Arc::clone(&spec), Arc::clone(&part), 0, &[&nu_vec, &nd_vec])
            .unwrap();
    let pcc =
        RealField::scatter_from_full(Arc::clone(&spec), Arc::clone(&part), 0, &[&pcc_u, &pcc_d])
            .unwrap();
    let delta_n = RealField::scatter_from_full(
        Arc::clone(&spec),
        Arc::clone(&part),
        0,
        &[&dnu_vec, &dnd_vec],
    )
    .unwrap();

    let out = compute_xc_grid(
        &SelfComm,
        XcFunctional::GgaPbe,
        &dens,
        &pcc,
        Some((&halo, &fit)),
        ZetaClampRule::Symmetric,
    )
    .unwrap();
    let analytic_dir_deriv =
        spec.voxel_volume() * out.v_xc.inner_product(&SelfComm, &delta_n).unwrap();

    let eps = 1e-5;
    let mut dens_p = dens.clone();
    dens_p.axpy_mut(eps, &delta_n).unwrap();
    let mut dens_m = dens.clone();
    dens_m.axpy_mut(-eps, &delta_n).unwrap();

    let ep = compute_xc_grid(
        &SelfComm,
        XcFunctional::GgaPbe,
        &dens_p,
        &pcc,
        Some((&halo, &fit)),
        ZetaClampRule::Symmetric,
    )
    .unwrap()
    .grid_energy
    .total;
    let em = compute_xc_grid(
        &SelfComm,
        XcFunctional::GgaPbe,
        &dens_m,
        &pcc,
        Some((&halo, &fit)),
        ZetaClampRule::Symmetric,
    )
    .unwrap()
    .grid_energy
    .total;
    let fd_dir_deriv = (ep - em) / (2.0 * eps);
    let rel = (analytic_dir_deriv - fd_dir_deriv).abs() / analytic_dir_deriv.abs();
    assert!(
        rel < 1e-8,
        "GGA-PBE skewed two-pass variational derivative mismatch: analytic={analytic_dir_deriv:.12} fd={fd_dir_deriv:.12} rel={rel:.3e}"
    );
}

#[test]
fn distributed_xc_grid_matches_across_ranks_including_empty_ranks_and_is_bitwise_repeatable() {
    let lattice = [[5.5, 0.0, 0.0], [1.0, 5.2, 0.0], [0.5, 0.9, 5.8]];
    let s = Structure::new(
        lattice,
        vec![[0.0, 0.0, 0.0]],
        vec![SpeciesId::new(0)],
        vec![[0.5, 0.5]],
    )
    .unwrap();
    // Compare across P = 1, 2, 3, 5 and P = 9 (which has empty ranks on 2D pencils of 4x5x6).
    let spec = Arc::new(GridSpec::from_divisions(&s, [2, 3, 4], Some([0.0; 3])).unwrap());
    let [n0, n1, n2] = spec.divisions();
    let fit = Arc::new(GradFit27::from_grid_spec(&spec).unwrap());

    let mut nu_full = Vec::with_capacity(spec.n_points());
    let mut nd_full = Vec::with_capacity(spec.n_points());
    let mut pu_full = Vec::with_capacity(spec.n_points());
    let mut pd_full = Vec::with_capacity(spec.n_points());
    for i0 in 0..n0 {
        let u0 = (i0 as f64) / (n0 as f64);
        for i1 in 0..n1 {
            let u1 = (i1 as f64) / (n1 as f64);
            for i2 in 0..n2 {
                let u2 = (i2 as f64) / (n2 as f64);
                nu_full.push(0.10 + 0.03 * (TAU * u0).cos() + 0.02 * (TAU * u2).sin());
                nd_full.push(0.05 + 0.02 * (TAU * u1).sin() + 0.01 * (TAU * u0).cos());
                pu_full.push(0.01 + 0.003 * (TAU * (u0 + u1)).cos());
                pd_full.push(0.008 + 0.002 * (TAU * u2).cos());
            }
        }
    }

    // Reference on P = 1 (SelfComm).
    let p1 = Arc::new(GridPartition::new(spec.divisions(), 1).unwrap());
    let halo1 = HaloPlan::build(&SelfComm, Arc::clone(&p1)).unwrap();
    let d1 =
        RealField::scatter_from_full(Arc::clone(&spec), Arc::clone(&p1), 0, &[&nu_full, &nd_full])
            .unwrap();
    let pcc1 =
        RealField::scatter_from_full(Arc::clone(&spec), Arc::clone(&p1), 0, &[&pu_full, &pd_full])
            .unwrap();

    // Error checks: LDA rejects n_spin == 2; GGA rejects missing context.
    assert!(
        compute_xc_grid(
            &SelfComm,
            XcFunctional::LdaCaPz,
            &d1,
            &pcc1,
            None,
            ZetaClampRule::Symmetric,
        )
        .is_err()
    );
    assert!(
        compute_xc_grid(
            &SelfComm,
            XcFunctional::GgaPbe,
            &d1,
            &pcc1,
            None,
            ZetaClampRule::Symmetric,
        )
        .is_err()
    );

    let ref_pbe = compute_xc_grid(
        &SelfComm,
        XcFunctional::GgaPbe,
        &d1,
        &pcc1,
        Some((&halo1, &fit)),
        ZetaClampRule::Symmetric,
    )
    .unwrap();
    let ref_ca = compute_xc_grid(
        &SelfComm,
        XcFunctional::LsdaCaPz,
        &d1,
        &pcc1,
        None,
        ZetaClampRule::Symmetric,
    )
    .unwrap();

    let ref_pbe_vu = ref_pbe.v_xc.gather_full(&SelfComm, Spin::new(0)).unwrap();
    let ref_pbe_vd = ref_pbe.v_xc.gather_full(&SelfComm, Spin::new(1)).unwrap();
    let ref_pbe_eps = ref_pbe.eps_xc.gather_full(&SelfComm, Spin::new(0)).unwrap();
    let ref_ca_vu = ref_ca.v_xc.gather_full(&SelfComm, Spin::new(0)).unwrap();

    // Compare across P = 1, 2, 3, 5 and P = 9 (2x3 = 6 pencils < 9 => exercises empty ranks).
    for &n_ranks in &[1usize, 2, 3, 5, 9] {
        let run_once = || {
            let part = Arc::new(GridPartition::new(spec.divisions(), n_ranks).unwrap());
            let spec_c = Arc::clone(&spec);
            let fit_c = Arc::clone(&fit);
            let nu_c = nu_full.clone();
            let nd_c = nd_full.clone();
            let pu_c = pu_full.clone();
            let pd_c = pd_full.clone();
            SimComm::run(n_ranks, move |comm| {
                let r = comm.rank();
                let halo = HaloPlan::build(comm, Arc::clone(&part)).unwrap();
                let d = RealField::scatter_from_full(
                    Arc::clone(&spec_c),
                    Arc::clone(&part),
                    r,
                    &[&nu_c, &nd_c],
                )
                .unwrap();
                let pcc = RealField::scatter_from_full(
                    Arc::clone(&spec_c),
                    Arc::clone(&part),
                    r,
                    &[&pu_c, &pd_c],
                )
                .unwrap();
                let pbe = compute_xc_grid(
                    comm,
                    XcFunctional::GgaPbe,
                    &d,
                    &pcc,
                    Some((&halo, &fit_c)),
                    ZetaClampRule::Symmetric,
                )
                .unwrap();
                let ca = compute_xc_grid(
                    comm,
                    XcFunctional::LsdaCaPz,
                    &d,
                    &pcc,
                    None,
                    ZetaClampRule::Symmetric,
                )
                .unwrap();
                let vu = pbe.v_xc.gather_full(comm, Spin::new(0)).unwrap();
                let vd = pbe.v_xc.gather_full(comm, Spin::new(1)).unwrap();
                let eps = pbe.eps_xc.gather_full(comm, Spin::new(0)).unwrap();
                let ca_vu = ca.v_xc.gather_full(comm, Spin::new(0)).unwrap();
                (pbe.grid_energy, ca.grid_energy, vu, vd, eps, ca_vu)
            })
        };

        let first = run_once();
        let second = run_once();
        for r in 0..n_ranks {
            // Bitwise repeatability at fixed P.
            assert_eq!(first[r].0.u_xc0.to_bits(), second[r].0.u_xc0.to_bits());
            assert_eq!(first[r].0.u_xc1.to_bits(), second[r].0.u_xc1.to_bits());
            assert_eq!(first[r].1.total.to_bits(), second[r].1.total.to_bits());
            assert_eq!(first[r].2, second[r].2);
            // Rank-count independence vs P = 1.
            assert!(
                (first[r].0.total - ref_pbe.grid_energy.total).abs() < 1e-12,
                "P={n_ranks} rank={r}: PBE energy mismatch"
            );
            assert!(
                (first[r].1.total - ref_ca.grid_energy.total).abs() < 1e-12,
                "P={n_ranks} rank={r}: LSDA-CA energy mismatch"
            );
            for i in 0..spec.n_points() {
                assert!((first[r].2[i] - ref_pbe_vu[i]).abs() < 1e-13);
                assert!((first[r].3[i] - ref_pbe_vd[i]).abs() < 1e-13);
                assert!((first[r].4[i] - ref_pbe_eps[i]).abs() < 1e-13);
                assert!((first[r].5[i] - ref_ca_vu[i]).abs() < 1e-13);
            }
        }
    }
}

#[test]
fn grad_fit_27_strain_weights_match_strained_fit() {
    for h in [
        [[0.20, 0.0, 0.0], [0.07, 0.19, 0.0], [0.03, 0.05, 0.21]],
        [[0.9, 0.05, -0.02], [0.17, 1.1, 0.06], [-0.1, 0.13, 0.7]],
        [[0.04, 0.0, 0.0], [0.0, 0.05, 0.0], [0.0, 0.0, 0.03]],
    ] {
        let fit = GradFit27::from_step_vectors(h).unwrap();
        let scale = max_finite_residual(fit.weights().as_flattened().iter().map(|w| w.abs()));
        for gamma in 0..3 {
            for eta in 0..3 {
                let got = &fit.strain_weights()[gamma][eta];
                // One component of a general strain: x_γ → x_γ + ε x_η.
                let strained = |eps: f64| {
                    let mut steps = h;
                    for v in &mut steps {
                        v[gamma] += eps * v[eta];
                    }
                    *GradFit27::from_step_vectors(steps).unwrap().weights()
                };
                let eps = 1e-5;
                let (plus, minus) = (strained(eps), strained(-eps));
                for a in 0..3 {
                    let fd_error = max_finite_residual(
                        (0..27)
                            .map(|m| (got[a][m] - (plus[a][m] - minus[a][m]) / (2.0 * eps)).abs()),
                    );
                    assert!(
                        fd_error < 1e-8 * scale,
                        "h={h:?} [{gamma}][{eta}] a={a}: {fd_error:.3e}, scale {scale:.3e}"
                    );
                    if gamma == eta {
                        let error = max_finite_residual((0..27).map(|m| {
                            let want = if a == gamma {
                                -fit.weights()[a][m]
                            } else {
                                0.0
                            };
                            (got[a][m] - want).abs()
                        }));
                        assert!(
                            error < 1e-12 * scale,
                            "h={h:?} diagonal {gamma}, a={a}: {error:.3e}, scale {scale:.3e}"
                        );
                    }
                }
            }
        }
        // A shear is not a rotation of the weights, even on the orthogonal grid: a covariant
        // gradient would give w^{01}_1 = -w_0, which the 27-point fit does not satisfy.
        let non_covariance = max_finite_residual(
            (0..27).map(|m| (fit.strain_weights()[0][1][1][m] + fit.weights()[0][m]).abs()),
        );
        assert!(non_covariance > 0.1 * scale, "{non_covariance:.3e}");
    }
}

#[test]
fn grad_fit_27_shear_strain_weights_are_not_transposed_on_skewed_cell() {
    // Non-orthogonal cell: the off-diagonal indices (0, 1) and (1, 0) are not interchangeable,
    // so a transposed strain_weights index fails this finite difference.
    let h = [[0.20, 0.0, 0.0], [0.07, 0.19, 0.0], [0.03, 0.05, 0.21]];
    let fit = GradFit27::from_step_vectors(h).unwrap();
    let scale = max_finite_residual(fit.weights().as_flattened().iter().map(|w| w.abs()));
    let eps = 1e-5;
    for gamma in 0..3 {
        for eta in 0..3 {
            if gamma == eta {
                continue;
            }
            let strained = |e: f64| {
                let mut steps = h;
                for v in &mut steps {
                    v[gamma] += e * v[eta];
                }
                *GradFit27::from_step_vectors(steps).unwrap().weights()
            };
            let plus = strained(eps);
            let minus = strained(-eps);
            let fd_error = |weights: &[[f64; 27]; 3]| -> f64 {
                let mut max = 0.0f64;
                for a in 0..3 {
                    for m in 0..27 {
                        let fd = (plus[a][m] - minus[a][m]) / (2.0 * eps);
                        max = max.max((weights[a][m] - fd).abs());
                    }
                }
                max
            };
            let stored = &fit.strain_weights()[gamma][eta];
            let transposed = &fit.strain_weights()[eta][gamma];
            let error = fd_error(stored);
            assert!(
                error < 1e-8 * scale,
                "[{gamma}][{eta}] does not match the strained fit: {error:.3e}"
            );
            let transposed_error = fd_error(transposed);
            assert!(
                transposed_error > 1e-3 * scale,
                "[{gamma}][{eta}] vs transposed [{eta}][{gamma}]: {transposed_error:.3e}"
            );
        }
    }
}
