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
use crate::xc::{GgaGradient, GgaGradientRule, XcFunctional, ZetaClampRule, compute_xc_grid};

#[test]
fn grad_fit_27_exact_for_quadratic_polynomials_on_skewed_cell() {
    // Exact skewed step matrix from book `tools/check_grid_poisson_xc.py`.
    let h = [[0.20, 0.0, 0.0], [0.07, 0.19, 0.0], [0.03, 0.05, 0.21]];
    let fit = GgaGradient::from_step_vectors(h, GgaGradientRule::Fit27).unwrap();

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
    let fit_fine = GgaGradient::from_step_vectors(h_fine, GgaGradientRule::Fit27).unwrap();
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
    let fit = GgaGradient::from_step_vectors(h, GgaGradientRule::Fit27).unwrap();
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
    let fit_skew = GgaGradient::from_step_vectors(h_skew, GgaGradientRule::Fit27).unwrap();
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
    let matching_fit = GgaGradient::from_grid_spec(&spec, GgaGradientRule::Fit27).unwrap();
    let mut wrong_steps = *spec.step_vectors();
    wrong_steps[0][0] *= 1.25;
    let wrong_fit = GgaGradient::from_step_vectors(wrong_steps, GgaGradientRule::Fit27).unwrap();
    let evaluate = |fit| {
        compute_xc_grid(
            &SelfComm,
            XcFunctional::GgaPbe,
            &density,
            &pcc,
            Some((&halo, fit)),
            ZetaClampRule::default(),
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
    let fit = GgaGradient::from_grid_spec(&spec, GgaGradientRule::Fit27).unwrap();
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
        ZetaClampRule::default(),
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
        ZetaClampRule::default(),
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
        ZetaClampRule::default(),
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
    let fit = Arc::new(GgaGradient::from_grid_spec(&spec, GgaGradientRule::Fit27).unwrap());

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
            ZetaClampRule::default(),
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
            ZetaClampRule::default(),
        )
        .is_err()
    );

    let ref_pbe = compute_xc_grid(
        &SelfComm,
        XcFunctional::GgaPbe,
        &d1,
        &pcc1,
        Some((&halo1, &fit)),
        ZetaClampRule::default(),
    )
    .unwrap();
    let ref_ca = compute_xc_grid(
        &SelfComm,
        XcFunctional::LsdaCaPz,
        &d1,
        &pcc1,
        None,
        ZetaClampRule::default(),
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
                    ZetaClampRule::default(),
                )
                .unwrap();
                let ca = compute_xc_grid(
                    comm,
                    XcFunctional::LsdaCaPz,
                    &d,
                    &pcc,
                    None,
                    ZetaClampRule::default(),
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

fn voronoi(h: [[f64; 3]; 3]) -> GgaGradient {
    GgaGradient::from_step_vectors(h, GgaGradientRule::Voronoi).unwrap()
}

fn quadratic_stencil(h: [[f64; 3]; 3], r0: [f64; 3], poly: impl Fn([f64; 3]) -> f64) -> [f64; 27] {
    let mut stencil = [0.0f64; 27];
    let mut m = 0usize;
    for j in -1..=1 {
        for k in -1..=1 {
            for l in -1..=1 {
                let r = [
                    r0[0] + j as f64 * h[0][0] + k as f64 * h[1][0] + l as f64 * h[2][0],
                    r0[1] + j as f64 * h[0][1] + k as f64 * h[1][1] + l as f64 * h[2][1],
                    r0[2] + j as f64 * h[0][2] + k as f64 * h[1][2] + l as f64 * h[2][2],
                ];
                stencil[m] = poly(r);
                m += 1;
            }
        }
    }
    stencil
}

#[test]
fn voronoi_gradient_exact_for_quadratic_polynomials_on_skewed_cell() {
    let h = [[0.20, 0.0, 0.0], [0.07, 0.19, 0.0], [0.03, 0.05, 0.21]];
    let fit = voronoi(h);
    let c = [0.7, -1.2, 0.85, -0.4, 0.6, -0.9, 0.35, 1.1, -0.55, 0.45];
    let poly2 = |[x, y, z]: [f64; 3]| -> f64 {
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
    let grad2 = |[x, y, z]: [f64; 3]| -> [f64; 3] {
        [
            c[1] + 2.0 * c[4] * x + c[7] * y + c[9] * z,
            c[2] + 2.0 * c[5] * y + c[7] * x + c[8] * z,
            c[3] + 2.0 * c[6] * z + c[8] * y + c[9] * x,
        ]
    };
    let r0 = [0.3, -0.2, 0.5];
    let got = fit.eval_stencil(&quadratic_stencil(h, r0, poly2));
    let exact = grad2(r0);
    let err = max_finite_residual((0..3).map(|d| (got[d] - exact[d]).abs()));
    assert!(
        err < 1e-13,
        "Voronoi skewed quadratic gradient error {err:.3e}"
    );

    for m in 0..27 {
        if m == 13 {
            continue;
        }
        let sum = fit.weights()[0][m] + fit.weights()[0][26 - m];
        let sum_y = fit.weights()[1][m] + fit.weights()[1][26 - m];
        let sum_z = fit.weights()[2][m] + fit.weights()[2][26 - m];
        assert!(
            sum.abs() < 1e-13 && sum_y.abs() < 1e-13 && sum_z.abs() < 1e-13,
            "Voronoi antisymmetry violated at m={m}: {sum:.3e} {sum_y:.3e} {sum_z:.3e}"
        );
    }
}

#[test]
fn voronoi_gradient_matches_central_differences_on_orthogonal_and_fcc_grids() {
    let h = [[0.20, 0.0, 0.0], [0.0, 0.25, 0.0], [0.0, 0.0, 0.30]];
    let fit = voronoi(h);
    let expected = [
        (0usize, 22usize, 4usize, 1.0 / (2.0 * 0.20)),
        (1, 16, 10, 1.0 / (2.0 * 0.25)),
        (2, 14, 12, 1.0 / (2.0 * 0.30)),
    ];
    for (axis, plus, minus, value) in expected {
        for m in 0..27 {
            let want = if m == plus {
                value
            } else if m == minus {
                -value
            } else {
                0.0
            };
            assert!(
                (fit.weights()[axis][m] - want).abs() < 1e-13,
                "orthogonal Voronoi axis={axis} m={m}: got {} want {want}",
                fit.weights()[axis][m]
            );
        }
    }

    let fcc = [[0.0, 2.7, 2.7], [2.7, 0.0, 2.7], [2.7, 2.7, 0.0]];
    let fit_fcc = voronoi(fcc);
    let mut norms = Vec::new();
    for m in 0..27 {
        let w = [
            fit_fcc.weights()[0][m],
            fit_fcc.weights()[1][m],
            fit_fcc.weights()[2][m],
        ];
        let norm = (w[0] * w[0] + w[1] * w[1] + w[2] * w[2]).sqrt();
        if norm > 1e-14 {
            norms.push(norm);
        }
    }
    assert_eq!(norms.len(), 12, "fcc Voronoi neighbours: {norms:?}");
    let (min, max) = norms.iter().fold((f64::INFINITY, 0.0f64), |(lo, hi), &x| {
        (lo.min(x), hi.max(x))
    });
    assert!(
        max - min < 1e-12,
        "fcc Voronoi weights are not equal: min={min:.15} max={max:.15}"
    );
}

#[test]
fn voronoi_gradient_is_rotation_covariant() {
    let h = [[0.20, 0.0, 0.0], [0.07, 0.19, 0.0], [0.03, 0.05, 0.21]];
    let fit = voronoi(h);
    let axis = {
        let v = [1.0f64, 2.0, 3.0];
        let n = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        [v[0] / n, v[1] / n, v[2] / n]
    };
    let angle = 0.7f64;
    let (s, c) = (angle.sin(), angle.cos());
    let [x, y, z] = axis;
    let r = [
        [
            c + (1.0 - c) * x * x,
            (1.0 - c) * x * y - s * z,
            (1.0 - c) * x * z + s * y,
        ],
        [
            (1.0 - c) * x * y + s * z,
            c + (1.0 - c) * y * y,
            (1.0 - c) * y * z - s * x,
        ],
        [
            (1.0 - c) * x * z - s * y,
            (1.0 - c) * y * z + s * x,
            c + (1.0 - c) * z * z,
        ],
    ];
    let apply = |v: [f64; 3]| -> [f64; 3] {
        std::array::from_fn(|i| r[i][0] * v[0] + r[i][1] * v[1] + r[i][2] * v[2])
    };
    let hr = h.map(apply);
    let fit_r = voronoi(hr);
    for m in 0..27 {
        let w = [
            fit.weights()[0][m],
            fit.weights()[1][m],
            fit.weights()[2][m],
        ];
        let wr = [
            fit_r.weights()[0][m],
            fit_r.weights()[1][m],
            fit_r.weights()[2][m],
        ];
        let expected = apply(w);
        for axis in 0..3 {
            assert!(
                (wr[axis] - expected[axis]).abs() < 1e-12,
                "Voronoi rotation covariance m={m} axis={axis}: {} vs {}",
                wr[axis],
                expected[axis]
            );
        }
    }
}

#[test]
fn voronoi_fixed_coefficients_transform_with_the_grid() {
    let h = [[0.20, 0.0, 0.0], [0.07, 0.19, 0.0], [0.03, 0.05, 0.21]];
    let base = voronoi(h);
    let coefficients = *base.voronoi_coefficients().unwrap();
    let eps = 1e-3;
    let strain = [
        [eps, 0.5 * eps, 0.0],
        [0.5 * eps, -0.5 * eps, 0.25 * eps],
        [0.0, 0.25 * eps, 0.3 * eps],
    ];
    let apply = |v: [f64; 3]| -> [f64; 3] {
        std::array::from_fn(|g| v[g] + (0..3).map(|e| strain[g][e] * v[e]).sum::<f64>())
    };
    let hs = h.map(apply);
    let strained = GgaGradient::voronoi_with_fixed_coefficients(hs, coefficients).unwrap();
    let inv_t: [[f64; 3]; 3] = {
        let mut a = [[0.0f64; 3]; 3];
        for g in 0..3 {
            for e in 0..3 {
                a[g][e] = (if g == e { 1.0 } else { 0.0 }) + strain[g][e];
            }
        }
        // (I + eps)^{-T} by series is accurate to O(eps^2) ~ 1e-6; use exact 3x3 inverse via
        // Cramer's rule for the check.
        let m = a;
        let cof = |i: usize, j: usize| -> f64 {
            let rows: Vec<usize> = (0..3).filter(|&x| x != i).collect();
            let cols: Vec<usize> = (0..3).filter(|&x| x != j).collect();
            let s = m[rows[0]][cols[0]] * m[rows[1]][cols[1]]
                - m[rows[0]][cols[1]] * m[rows[1]][cols[0]];
            if (i + j).is_multiple_of(2) { s } else { -s }
        };
        let det = m[0][0] * cof(0, 0) + m[0][1] * cof(0, 1) + m[0][2] * cof(0, 2);
        let inv: [[f64; 3]; 3] = std::array::from_fn(|i| std::array::from_fn(|j| cof(j, i) / det));
        std::array::from_fn(|i| std::array::from_fn(|j| inv[j][i]))
    };
    for m in 0..27 {
        let w = [
            base.weights()[0][m],
            base.weights()[1][m],
            base.weights()[2][m],
        ];
        let ws = [
            strained.weights()[0][m],
            strained.weights()[1][m],
            strained.weights()[2][m],
        ];
        let expected: [f64; 3] = std::array::from_fn(|a| (0..3).map(|b| inv_t[a][b] * w[b]).sum());
        for axis in 0..3 {
            assert!(
                (ws[axis] - expected[axis]).abs() < 1e-12,
                "fixed-c Voronoi transform m={m} axis={axis}: {} vs {}",
                ws[axis],
                expected[axis]
            );
        }
    }
}

#[test]
fn voronoi_rejects_a_neighbour_outside_the_27_point_stencil() {
    let h = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [2.4, 0.1, 1.0]];
    let result = GgaGradient::from_step_vectors(h, GgaGradientRule::Voronoi);
    assert!(
        matches!(result, Err(GridError::InvalidParameter { .. })),
        "expected an error for a non-reduced basis, got {result:?}"
    );
}

#[test]
fn voronoi_fixed_coefficients_reject_asymmetric_pairs_and_center() {
    let h = [[0.20, 0.0, 0.0], [0.07, 0.19, 0.0], [0.03, 0.05, 0.21]];
    let coefficients = *voronoi(h).voronoi_coefficients().unwrap();
    let mut asymmetric = coefficients;
    asymmetric[0] += 1.0;
    assert!(matches!(
        GgaGradient::voronoi_with_fixed_coefficients(h, asymmetric),
        Err(GridError::InvalidParameter { .. })
    ));
    let mut center = coefficients;
    center[13] = 1.0;
    assert!(matches!(
        GgaGradient::voronoi_with_fixed_coefficients(h, center),
        Err(GridError::InvalidParameter { .. })
    ));
}
