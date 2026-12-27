use std::f64::consts::{PI, TAU};
use std::sync::Arc;

use num_complex::Complex;
use sphaira_comm::{Comm, SelfComm, SimComm, SpeciesId, Spin};
use sphaira_structure::Structure;

use super::*;

fn skewed_spec(divs: [usize; 3]) -> Arc<GridSpec> {
    let s = Structure::new(
        [[6.5, 0.7, -0.2], [0.4, 5.8, 0.5], [-0.3, 0.6, 7.2]],
        vec![[0.1, -0.2, 0.3]],
        vec![SpeciesId::new(0)],
        vec![[0.5, 0.5]],
    )
    .unwrap();
    Arc::new(GridSpec::from_divisions(&s, divs, None).unwrap())
}

fn cubic_spec(edge: f64, divs: [usize; 3], origin: Option<[f64; 3]>) -> Arc<GridSpec> {
    let s = Structure::new(
        [[edge, 0.0, 0.0], [0.0, edge, 0.0], [0.0, 0.0, edge]],
        vec![[0.0, 0.0, 0.0]],
        vec![SpeciesId::new(0)],
        vec![[0.5, 0.5]],
    )
    .unwrap();
    Arc::new(GridSpec::from_divisions(&s, divs, origin).unwrap())
}

/// Direct O(N^2) normalized 3D forward DFT (`1 / (N_1 N_2 N_3)`, negative exponent) on row-major
/// `(i_1, i_2, i_3)` input.
fn direct_dft_3d_normalized(divs: [usize; 3], real: &[f64]) -> Vec<Complex<f64>> {
    let [n0, n1, n2] = divs;
    let ng = n0 * n1 * n2;
    let inv_ng = 1.0 / (ng as f64);
    let mut out = vec![Complex::new(0.0, 0.0); ng];
    for k0 in 0..n0 {
        for k1 in 0..n1 {
            for k2 in 0..n2 {
                let mut acc = Complex::new(0.0, 0.0);
                for i0 in 0..n0 {
                    for i1 in 0..n1 {
                        for i2 in 0..n2 {
                            let phase = -TAU
                                * ((k0 * i0) as f64 / n0 as f64
                                    + (k1 * i1) as f64 / n1 as f64
                                    + (k2 * i2) as f64 / n2 as f64);
                            let idx = (i0 * n1 + i1) * n2 + i2;
                            acc += Complex::from_polar(real[idx], phase);
                        }
                    }
                }
                out[(k0 * n1 + k1) * n2 + k2] = acc * inv_ng;
            }
        }
    }
    out
}

/// High-accuracy `erf(x)` for `x >= 0` using Taylor series for small `x` and continued fraction
/// for `erfc(x)` at larger `x` (accurate to `< 1e-15` across all `x >= 0`).
fn erf_approx(x: f64) -> f64 {
    assert!(x >= 0.0 && x.is_finite());
    if x == 0.0 {
        return 0.0;
    }
    if x < 2.2 {
        // erf(x) = (2/sqrt(pi)) * exp(-x^2) * sum_{k=0}^\infty (2^k x^{2k+1}) / (2k+1)!!
        let x2 = x * x;
        let mut term = x;
        let mut sum = term;
        for k in 1..60 {
            term *= 2.0 * x2 / ((2 * k + 1) as f64);
            sum += term;
            if term.abs() <= 1e-17 * sum.abs() {
                break;
            }
        }
        (2.0 / PI.sqrt()) * (-x2).exp() * sum
    } else if x > 6.5 {
        1.0
    } else {
        // Laplace continued fraction for erfc(x) = (exp(-x^2) / sqrt(pi)) / (x + (1/2)/(x + 1/(x + ...)))
        // Evaluate bottom-up with enough depth for < 1e-16 accuracy at x >= 2.2.
        let mut cf = x;
        for k in (1..=80).rev() {
            cf = x + (0.5 * (k as f64)) / cf;
        }
        let erfc = (-x * x).exp() / (PI.sqrt() * cf);
        1.0 - erfc
    }
}

fn max_abs_diff_f64(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    let mut max_d = 0.0f64;
    for (&x, &y) in a.iter().zip(b) {
        assert!(x.is_finite() && y.is_finite(), "non-finite value: {x}, {y}");
        let d = (x - y).abs();
        if d > max_d {
            max_d = d;
        }
    }
    max_d
}

fn max_abs_diff_complex(a: &[Complex<f64>], b: &[Complex<f64>]) -> f64 {
    assert_eq!(a.len(), b.len());
    let mut max_d = 0.0f64;
    for (&x, &y) in a.iter().zip(b) {
        assert!(
            x.re.is_finite() && x.im.is_finite() && y.re.is_finite() && y.im.is_finite(),
            "non-finite complex value: {x}, {y}"
        );
        let d = (x - y).norm();
        if d > max_d {
            max_d = d;
        }
    }
    max_d
}

#[test]
fn forward_and_inverse_fft_match_direct_sum_on_3x4x5_and_5x3x4() {
    // data-structures.md §3 & issue #28: reversed-axis pencil-fft boundary on three different,
    // partly odd division numbers, for n_spin = 1 and n_spin = 2, HalfLastAxis and Full.
    for divs in [[3, 4, 5], [5, 3, 4]] {
        let spec = skewed_spec(divs);
        let part = Arc::new(GridPartition::new(divs, 1).unwrap());
        let ng = spec.n_points();
        let s0: Vec<f64> = (0..ng)
            .map(|i| ((i as f64) * 0.31 + 0.1).sin() + 0.25 * ((i as f64) * 0.17).cos())
            .collect();
        let s1: Vec<f64> = (0..ng)
            .map(|i| ((i as f64) * 0.47 - 0.2).cos() - 0.35 * ((i as f64) * 0.23).sin())
            .collect();

        let ref0 = direct_dft_3d_normalized(divs, &s0);
        let ref1 = direct_dft_3d_normalized(divs, &s1);

        let [n0, n1, n2] = divs;
        let n2_half = n2 / 2 + 1;
        let half_slice = |full: &[Complex<f64>]| -> Vec<Complex<f64>> {
            let mut out = Vec::with_capacity(n0 * n1 * n2_half);
            for k0 in 0..n0 {
                for k1 in 0..n1 {
                    for k2 in 0..n2_half {
                        out.push(full[(k0 * n1 + k1) * n2 + k2]);
                    }
                }
            }
            out
        };
        let ref0_half = half_slice(&ref0);
        let ref1_half = half_slice(&ref1);

        for spectrum in [SpectrumKind::HalfLastAxis, SpectrumKind::Full] {
            let mut solver = LocalPoissonSolver::with_spectrum(
                Arc::clone(&spec),
                PoissonConfig::default(),
                spectrum,
            )
            .unwrap();

            // n_spin = 1
            let f1 = RealField::from_data(Arc::clone(&spec), Arc::clone(&part), 0, 1, s0.clone())
                .unwrap();
            let r1 = solver.forward_fft(&SelfComm, &f1).unwrap();
            let expected0 = match spectrum {
                SpectrumKind::HalfLastAxis => &ref0_half,
                SpectrumKind::Full => &ref0,
            };
            let fwd_err = max_abs_diff_complex(r1.spin_slice(Spin::new(0)), expected0);
            assert!(
                fwd_err < 1e-13,
                "divs={divs:?}, spectrum={spectrum:?}, n_spin=1 forward err = {fwd_err:.3e}"
            );
            let back1 = solver
                .inverse_fft(&SelfComm, &r1, Arc::clone(&part))
                .unwrap();
            let rt_err = max_abs_diff_f64(back1.spin_slice(Spin::new(0)), &s0);
            assert!(
                rt_err < 1e-13,
                "divs={divs:?}, spectrum={spectrum:?}, n_spin=1 roundtrip err = {rt_err:.3e}"
            );

            // n_spin = 2 (exercises spin as the trailing column-major batch axis in pencil-fft).
            let mut both = Vec::with_capacity(2 * ng);
            both.extend_from_slice(&s0);
            both.extend_from_slice(&s1);
            let f2 =
                RealField::from_data(Arc::clone(&spec), Arc::clone(&part), 0, 2, both).unwrap();
            let r2 = solver.forward_fft(&SelfComm, &f2).unwrap();
            let expected1 = match spectrum {
                SpectrumKind::HalfLastAxis => &ref1_half,
                SpectrumKind::Full => &ref1,
            };
            let e0 = max_abs_diff_complex(r2.spin_slice(Spin::new(0)), expected0);
            let e1 = max_abs_diff_complex(r2.spin_slice(Spin::new(1)), expected1);
            assert!(
                e0 < 1e-13 && e1 < 1e-13,
                "divs={divs:?}, spectrum={spectrum:?}, n_spin=2 forward errs = ({e0:.3e}, {e1:.3e})"
            );
            let back2 = solver
                .inverse_fft(&SelfComm, &r2, Arc::clone(&part))
                .unwrap();
            let rt0 = max_abs_diff_f64(back2.spin_slice(Spin::new(0)), &s0);
            let rt1 = max_abs_diff_f64(back2.spin_slice(Spin::new(1)), &s1);
            assert!(
                rt0 < 1e-13 && rt1 < 1e-13,
                "divs={divs:?}, spectrum={spectrum:?}, n_spin=2 roundtrip errs = ({rt0:.3e}, {rt1:.3e})"
            );
        }
    }
}

#[test]
fn half_and_full_spectra_agree_on_inner_products_and_poisson_for_odd_skewed_grid() {
    // Issue #28 Done when: inner products of half and full spectra agree; also verify
    // HalfLastAxis and Full Poisson solves agree identically on odd divisions and skewed cells
    // for both OpenMx and Symmetric G-index conventions.
    let divs = [5, 7, 9];
    let spec = skewed_spec(divs);
    let part = Arc::new(GridPartition::new(divs, 1).unwrap());
    let ng = spec.n_points();
    let a_vals: Vec<f64> = (0..ng)
        .map(|i| ((i as f64) * 0.27).sin() + 0.4 * ((i as f64) * 0.61).cos() + 0.3)
        .collect();
    let b_vals: Vec<f64> = (0..ng)
        .map(|i| ((i as f64) * 0.41).cos() - 0.5 * ((i as f64) * 0.19).sin() - 0.2)
        .collect();
    let fa = RealField::from_data(Arc::clone(&spec), Arc::clone(&part), 0, 1, a_vals).unwrap();
    let fb = RealField::from_data(Arc::clone(&spec), Arc::clone(&part), 0, 1, b_vals).unwrap();

    for g_convention in [GIndexConvention::OpenMx, GIndexConvention::Symmetric] {
        for cutoff in [CoulombCutoff::None, CoulombCutoff::SphericalAuto] {
            let cfg = PoissonConfig {
                cutoff,
                g_convention,
            };
            let mut half_solver = LocalPoissonSolver::with_spectrum(
                Arc::clone(&spec),
                cfg,
                SpectrumKind::HalfLastAxis,
            )
            .unwrap();
            let mut full_solver =
                LocalPoissonSolver::with_spectrum(Arc::clone(&spec), cfg, SpectrumKind::Full)
                    .unwrap();

            let ra_half = half_solver.forward_fft(&SelfComm, &fa).unwrap();
            let rb_half = half_solver.forward_fft(&SelfComm, &fb).unwrap();
            let ra_full = full_solver.forward_fft(&SelfComm, &fa).unwrap();
            let rb_full = full_solver.forward_fft(&SelfComm, &fb).unwrap();

            let ip_half = ra_half.inner_product(&SelfComm, &rb_half).unwrap();
            let ip_full = ra_full.inner_product(&SelfComm, &rb_full).unwrap();
            assert!(
                (ip_half - ip_full).abs() < 1e-13,
                "inner product mismatch: half={ip_half}, full={ip_full}"
            );

            let e_recip_half = hartree_energy_recip(&SelfComm, &ra_half, cutoff).unwrap();
            let e_recip_full = hartree_energy_recip(&SelfComm, &ra_full, cutoff).unwrap();
            assert!(
                (e_recip_half - e_recip_full).abs() <= 1e-13 * e_recip_full.abs().max(1.0),
                "Parseval Hartree energy mismatch ({g_convention:?}, {cutoff:?}): half={e_recip_half}, full={e_recip_full}"
            );

            let sol_half = half_solver.solve(&SelfComm, &fa).unwrap();
            let sol_full = full_solver.solve(&SelfComm, &fa).unwrap();
            let pot_diff = max_abs_diff_f64(
                sol_half.potential.spin_slice(Spin::new(0)),
                sol_full.potential.spin_slice(Spin::new(0)),
            );
            assert!(
                pot_diff < 1e-12,
                "potential mismatch ({g_convention:?}, {cutoff:?}): max|dV|={pot_diff:.3e}"
            );
            assert!(
                (sol_half.energy - sol_full.energy).abs() <= 1e-13 * sol_full.energy.abs().max(1.0),
                "real-space energy mismatch ({g_convention:?}, {cutoff:?}): half={}, full={}",
                sol_half.energy,
                sol_full.energy
            );
            assert!(
                (sol_half.energy - e_recip_half).abs() <= 1e-13 * e_recip_half.abs().max(1.0),
                "real vs recip Parseval energy mismatch ({g_convention:?}, {cutoff:?}): real={}, recip={}",
                sol_half.energy,
                e_recip_half
            );
        }
    }
}

#[test]
fn periodic_poisson_cosine_plus_constant_on_distorted_cell() {
    // grid-poisson-xc.md §7: distorted unit cell, delta_n = cos(G_0 . r) + c ->
    // delta_V_H = 4 pi cos(G_0 . r) / G_0^2 (the constant c vanishes), tol 1e-12.
    let divs = [6, 9, 10];
    let spec = skewed_spec(divs);
    let part = Arc::new(GridPartition::new(divs, 1).unwrap());
    let b = spec.reciprocal_lattice();
    // Pick G_0 = 2 b_1 - b_2 + b_3 (well inside Nyquist for [6, 9, 10]).
    let g0 = [
        2.0 * b[0][0] - b[1][0] + b[2][0],
        2.0 * b[0][1] - b[1][1] + b[2][1],
        2.0 * b[0][2] - b[1][2] + b[2][2],
    ];
    let g0_sq = g0[0] * g0[0] + g0[1] * g0[1] + g0[2] * g0[2];
    let constant_offset = 4.25;

    let mut dn_data = Vec::with_capacity(spec.n_points());
    let mut expected_vh = Vec::with_capacity(spec.n_points());
    for gidx in part.local_indices(0) {
        let r = spec.position_of(gidx);
        let phase = g0[0] * r[0] + g0[1] * r[1] + g0[2] * r[2];
        dn_data.push(phase.cos() + constant_offset);
        expected_vh.push((4.0 * PI / g0_sq) * phase.cos());
    }
    let dn = RealField::from_data(Arc::clone(&spec), Arc::clone(&part), 0, 1, dn_data).unwrap();
    let mut solver = LocalPoissonSolver::new(Arc::clone(&spec), PoissonConfig::default()).unwrap();
    let sol = solver.solve(&SelfComm, &dn).unwrap();

    let max_err = max_abs_diff_f64(sol.potential.spin_slice(Spin::new(0)), &expected_vh);
    assert!(max_err < 1e-12, "max|dV_H| = {max_err:.3e} >= 1e-12");

    // Unit-cell mean of delta_V_H must be 0 (G = 0 set to zero).
    let mean_vh =
        sol.potential.sum_ordered(&SelfComm, Spin::new(0)).unwrap() / (spec.n_points() as f64);
    assert!(mean_vh.abs() < 1e-13, "mean delta_V_H = {mean_vh:.3e}");

    // Analytic Hartree energy: (Omega / 2) * (1/2) * (4 pi / G_0^2) = pi Omega / G_0^2.
    let expected_energy = PI * spec.volume() / g0_sq;
    assert!(
        (sol.energy - expected_energy).abs() < 1e-12,
        "E_dH = {}, expected = {}",
        sol.energy,
        expected_energy
    );
}

#[test]
fn singleton_axis_cosine_matches_analytic_potential() {
    let divs = [4, 4, 1];
    let spec = cubic_spec(4.0, divs, None);
    let part = Arc::new(GridPartition::new(divs, 1).unwrap());
    let density: Vec<_> = part
        .local_indices(0)
        .map(|idx| (TAU * spec.position_of(idx)[0] / 4.0).cos())
        .collect();
    let g_sq = (TAU / 4.0).powi(2);
    let expected: Vec<_> = density.iter().map(|&d| 4.0 * PI / g_sq * d).collect();
    let field = RealField::from_data(Arc::clone(&spec), part, 0, 1, density).unwrap();

    for spectrum in [SpectrumKind::HalfLastAxis, SpectrumKind::Full] {
        let mut solver = LocalPoissonSolver::with_spectrum(
            Arc::clone(&spec),
            PoissonConfig::default(),
            spectrum,
        )
        .unwrap();
        let solution = solver.solve(&SelfComm, &field).unwrap();
        let error = max_abs_diff_f64(solution.potential.spin_slice(Spin::new(0)), &expected);
        assert!(error < 1e-12, "{spectrum:?}: max potential error {error:e}");
    }
}

#[test]
fn periodic_sum_of_gaussians_matches_analytic_potential_and_energy() {
    // Issue #28 Done when: periodic sum of Gaussians against the analytic potential.
    // Neutral difference of two concentric Gaussians g_{a1}(r) - g_{a2}(r) has zero multipole
    // moments and super-exponentially decaying potential, so its periodic potential is
    // (erf(sqrt(a1) r) - erf(sqrt(a2) r)) / r - (pi / Omega) * (1/a2 - 1/a1) to < 1e-10.
    let edge = 16.0;
    let divs = [36, 36, 36];
    let spec = cubic_spec(edge, divs, Some([-0.5 * edge; 3]));
    let part = Arc::new(GridPartition::new(divs, 1).unwrap());
    let a1 = 0.7;
    let a2 = 0.45;
    let pref1 = (a1 / PI).powf(1.5);
    let pref2 = (a2 / PI).powf(1.5);
    let zero_mode_shift = (PI / spec.volume()) * (1.0 / a2 - 1.0 / a1);

    let mut dn_data = Vec::with_capacity(spec.n_points());
    let mut expected_vh = Vec::with_capacity(spec.n_points());
    for gidx in part.local_indices(0) {
        let p = spec.position_of(gidx);
        let r2 = p[0] * p[0] + p[1] * p[1] + p[2] * p[2];
        let r = r2.sqrt();
        dn_data.push(pref1 * (-a1 * r2).exp() - pref2 * (-a2 * r2).exp());
        let v_iso = if r < 1e-12 {
            2.0 * (a1.sqrt() - a2.sqrt()) / PI.sqrt()
        } else {
            (erf_approx(a1.sqrt() * r) - erf_approx(a2.sqrt() * r)) / r
        };
        expected_vh.push(v_iso - zero_mode_shift);
    }

    let dn = RealField::from_data(Arc::clone(&spec), Arc::clone(&part), 0, 1, dn_data).unwrap();
    let mut solver = LocalPoissonSolver::new(Arc::clone(&spec), PoissonConfig::default()).unwrap();
    let sol = solver.solve(&SelfComm, &dn).unwrap();

    let max_err = max_abs_diff_f64(sol.potential.spin_slice(Spin::new(0)), &expected_vh);
    assert!(
        max_err < 1e-8,
        "periodic neutral Gaussian pair max|dV_H| = {max_err:.3e}"
    );

    let expected_energy =
        (a1 / TAU).sqrt() + (a2 / TAU).sqrt() - 2.0 * (a1 * a2 / (PI * (a1 + a2))).sqrt();
    let e_err = (sol.energy - expected_energy).abs();
    assert!(
        e_err < 1e-9,
        "periodic neutral Gaussian pair |dE| = {e_err:.3e} (got {}, expected {})",
        sol.energy,
        expected_energy
    );
}

#[test]
fn spherical_coulomb_cutoff_isolated_gaussian_and_periodic_shift() {
    // grid-poisson-xc.md §3.3 & §7: isolated unit-charge Gaussian with spherical Coulomb cutoff
    // matches erf(sqrt(alpha) r) / r inside r < L/2 - 4 and self-energy sqrt(alpha / (2 pi)).
    // Fast unit-test grid (L = 18, 48^3, alpha = 1.2); exact book 24 bohr / 96^3 benchmark is in
    // integration tests.
    let edge = 18.0;
    let divs = [48, 48, 48];
    let spec = cubic_spec(edge, divs, Some([-0.5 * edge; 3]));
    let part = Arc::new(GridPartition::new(divs, 1).unwrap());
    let alpha = 1.2;
    let pref = (alpha / PI).powf(1.5);

    let mut dn_data = Vec::with_capacity(spec.n_points());
    for gidx in part.local_indices(0) {
        let p = spec.position_of(gidx);
        let r2 = p[0] * p[0] + p[1] * p[1] + p[2] * p[2];
        dn_data.push(pref * (-alpha * r2).exp());
    }
    let dn = RealField::from_data(Arc::clone(&spec), Arc::clone(&part), 0, 1, dn_data).unwrap();

    let cfg_cut = PoissonConfig {
        cutoff: CoulombCutoff::SphericalAuto,
        g_convention: GIndexConvention::OpenMx,
    };
    let mut solver_cut = LocalPoissonSolver::new(Arc::clone(&spec), cfg_cut).unwrap();
    assert!((solver_cut.cutoff_radius().unwrap() - 0.5 * edge).abs() < 1e-14);
    let sol_cut = solver_cut.solve(&SelfComm, &dn).unwrap();

    let r_limit = 0.5 * edge - 4.0;
    let mut max_v_err = 0.0f64;
    let vh_slice = sol_cut.potential.spin_slice(Spin::new(0));
    for (off, gidx) in part.local_indices(0).enumerate() {
        let p = spec.position_of(gidx);
        let r = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
        if r < r_limit {
            let expected = if r < 1e-12 {
                2.0 * (alpha / PI).sqrt()
            } else {
                erf_approx(alpha.sqrt() * r) / r
            };
            let err = (vh_slice[off] - expected).abs();
            assert!(err.is_finite());
            if err > max_v_err {
                max_v_err = err;
            }
        }
    }
    assert!(
        max_v_err < 1e-8,
        "spherical cutoff isolated Gaussian max|dV_H| (r < {r_limit}) = {max_v_err:.3e}"
    );

    let expected_self = (alpha / TAU).sqrt();
    assert!(
        (sol_cut.energy - expected_self).abs() < 1e-8,
        "spherical cutoff self-energy = {}, expected = {} (diff = {:.3e})",
        sol_cut.energy,
        expected_self,
        (sol_cut.energy - expected_self).abs()
    );

    // Without cutoff (periodic, G=0 zeroed), exact Ewald energy for a unit-charge Gaussian
    // of width alpha in a cubic cell of side L is:
    //   sqrt(alpha / (2 pi)) - alpha_M / (2 L) + pi / (alpha L^3).
    let mut solver_per =
        LocalPoissonSolver::new(Arc::clone(&spec), PoissonConfig::default()).unwrap();
    let sol_per = solver_per.solve(&SelfComm, &dn).unwrap();
    let expected_per =
        expected_self - 2.837_297_479_485_49 / (2.0 * edge) + PI / (alpha * edge * edge * edge);
    assert!(
        (sol_per.energy - expected_per).abs() < 1e-8,
        "periodic self-energy = {}, expected = {} (diff = {:.3e})",
        sol_per.energy,
        expected_per,
        (sol_per.energy - expected_per).abs()
    );
}

#[test]
fn odd_vs_even_wavenumber_mapping_matches_book_section_3_1() {
    // grid-poisson-xc.md §3.1 & §7:
    // - N = 16 (even): OpenMx and Symmetric agree to < 1e-12.
    // - N = 15 (odd), edge 10 bohr, exp(-3 r^2): OpenMx and Symmetric differ only in the
    //   highest-wavenumber component, giving ~5e-5 Ha difference in E_{dH}.
    let run_pair = |n: usize| -> (f64, f64, f64) {
        let edge = 10.0;
        let spec = cubic_spec(edge, [n, n, n], Some([-0.5 * edge; 3]));
        let part = Arc::new(GridPartition::new([n, n, n], 1).unwrap());
        let dn_data: Vec<f64> = part
            .local_indices(0)
            .map(|gidx| {
                let p = spec.position_of(gidx);
                let r2 = p[0] * p[0] + p[1] * p[1] + p[2] * p[2];
                (-3.0 * r2).exp()
            })
            .collect();
        let dn = RealField::from_data(Arc::clone(&spec), part, 0, 1, dn_data).unwrap();

        let mut s_omx = LocalPoissonSolver::new(
            Arc::clone(&spec),
            PoissonConfig {
                cutoff: CoulombCutoff::None,
                g_convention: GIndexConvention::OpenMx,
            },
        )
        .unwrap();
        let mut s_sym = LocalPoissonSolver::new(
            Arc::clone(&spec),
            PoissonConfig {
                cutoff: CoulombCutoff::None,
                g_convention: GIndexConvention::Symmetric,
            },
        )
        .unwrap();
        let sol_omx = s_omx.solve(&SelfComm, &dn).unwrap();
        let sol_sym = s_sym.solve(&SelfComm, &dn).unwrap();
        let v_diff = max_abs_diff_f64(
            sol_omx.potential.spin_slice(Spin::new(0)),
            sol_sym.potential.spin_slice(Spin::new(0)),
        );
        (sol_omx.energy, sol_sym.energy, v_diff)
    };

    let (e16_omx, e16_sym, v16_diff) = run_pair(16);
    assert!((e16_omx - e16_sym).abs() < 1e-14);
    assert!(v16_diff < 1e-14);

    let (e15_omx, e15_sym, _v15_diff) = run_pair(15);
    let de15 = (e15_omx - e15_sym).abs();
    // Book §3.1: "example: edge 10 bohr, N = 15, exp(-3 r^2) gives a difference of 5e-5 Ha in E_{dH}".
    assert!(
        de15 > 1e-5 && de15 < 1e-4,
        "expected ~5e-5 Ha difference for N=15, got {de15:.3e} Ha (omx={e15_omx}, sym={e15_sym})"
    );
}

#[test]
fn sim_comm_multi_rank_and_empty_ranks_match_serial_and_repeat_bitwise() {
    // data-structures.md §7.1, §7.3, §9: SimComm P = 1, 2, 3, 5 and P = 20 (empty ranks on 3x4x5).
    let divs = [3, 4, 5];
    let spec = skewed_spec(divs);
    let ng = spec.n_points();
    let dn0: Vec<f64> = (0..ng)
        .map(|i| ((i as f64) * 0.29).sin() + 0.3 * ((i as f64) * 0.13).cos())
        .collect();
    let dn1: Vec<f64> = (0..ng)
        .map(|i| ((i as f64) * 0.51).cos() - 0.2 * ((i as f64) * 0.37).sin())
        .collect();

    let cfg = PoissonConfig {
        cutoff: CoulombCutoff::SphericalAuto,
        g_convention: GIndexConvention::OpenMx,
    };

    // Serial reference.
    let part1 = Arc::new(GridPartition::new(divs, 1).unwrap());
    let f1 =
        RealField::from_data(Arc::clone(&spec), Arc::clone(&part1), 0, 1, dn0.clone()).unwrap();
    let mut ref_solver = LocalPoissonSolver::new(Arc::clone(&spec), cfg).unwrap();
    let ref_sol = ref_solver.solve(&SelfComm, &f1).unwrap();
    let ref_vh = ref_sol.potential.spin_slice(Spin::new(0)).to_vec();

    for p in [1, 2, 3, 5, 20] {
        let run_once = || {
            SimComm::run(p, |comm| {
                let r = comm.rank();
                let part = Arc::new(GridPartition::new(divs, p).unwrap());
                let f =
                    RealField::scatter_from_full(Arc::clone(&spec), Arc::clone(&part), r, &[&dn0])
                        .unwrap();
                let mut solver = LocalPoissonSolver::new(Arc::clone(&spec), cfg).unwrap();
                let sol = solver.solve(comm, &f).unwrap();
                let gathered_vh = sol.potential.gather_full(comm, Spin::new(0)).unwrap();

                // Also test 2-spin forward/inverse FFT roundtrip across SimComm.
                let f2 = RealField::scatter_from_full(
                    Arc::clone(&spec),
                    Arc::clone(&part),
                    r,
                    &[&dn0, &dn1],
                )
                .unwrap();
                let rf2 = solver.forward_fft(comm, &f2).unwrap();
                let rt2 = solver.inverse_fft(comm, &rf2, Arc::clone(&part)).unwrap();
                let rt_s0 = rt2.gather_full(comm, Spin::new(0)).unwrap();
                let rt_s1 = rt2.gather_full(comm, Spin::new(1)).unwrap();

                let rf1 = solver.forward_fft(comm, &f).unwrap();
                let e_recip = hartree_energy_recip(comm, &rf1, cfg.cutoff).unwrap();

                (sol.energy, e_recip, gathered_vh, rt_s0, rt_s1)
            })
        };

        let first = run_once();
        let second = run_once();
        for (a, b) in first.iter().zip(&second) {
            // Bitwise repeatability at fixed P.
            assert_eq!(a.0.to_bits(), b.0.to_bits());
            assert_eq!(a.1.to_bits(), b.1.to_bits());
            let a_bits: Vec<u64> = a.2.iter().map(|x| x.to_bits()).collect();
            let b_bits: Vec<u64> = b.2.iter().map(|x| x.to_bits()).collect();
            assert_eq!(a_bits, b_bits);
        }

        for (e_real, e_recip, gathered_vh, rt_s0, rt_s1) in &first {
            let e_scale = ref_sol.energy.abs().max(1.0);
            assert!(
                (e_real - ref_sol.energy).abs() <= 1e-13 * e_scale,
                "P={p}: real energy {e_real} vs serial {}",
                ref_sol.energy
            );
            assert!(
                (e_recip - ref_sol.energy).abs() <= 1e-13 * e_scale,
                "P={p}: recip energy {e_recip} vs serial {}",
                ref_sol.energy
            );
            assert!(max_abs_diff_f64(gathered_vh, &ref_vh) < 1e-13);
            assert!(max_abs_diff_f64(rt_s0, &dn0) < 1e-13);
            assert!(max_abs_diff_f64(rt_s1, &dn1) < 1e-13);
        }
    }
}

/// A solver whose FFT panics: `hartree_stress` must validate before transforming.
struct NoFftSolver {
    spec: Arc<GridSpec>,
    config: PoissonConfig,
}

impl<C: Comm> PoissonSolver<C> for NoFftSolver {
    fn spec(&self) -> &Arc<GridSpec> {
        &self.spec
    }

    fn config(&self) -> PoissonConfig {
        self.config
    }

    fn spectrum_kind(&self) -> SpectrumKind {
        SpectrumKind::HalfLastAxis
    }

    fn forward_fft(&mut self, _comm: &C, _input: &RealField) -> Result<RecipField, GridError> {
        panic!("hartree_stress ran forward_fft before validating its input")
    }

    fn inverse_fft(
        &mut self,
        _comm: &C,
        _input: &RecipField,
        _real_partition: Arc<GridPartition>,
    ) -> Result<RealField, GridError> {
        unimplemented!()
    }

    fn solve_into(
        &mut self,
        _comm: &C,
        _delta_n: &RealField,
        _potential_out: &mut RealField,
    ) -> Result<f64, GridError> {
        unimplemented!()
    }
}

#[test]
fn hartree_stress_validates_spin_and_cutoff_before_forward_fft() {
    let spec = skewed_spec([4, 5, 6]);
    let part = Arc::new(GridPartition::new([4, 5, 6], 1).unwrap());
    let field = |n_spin| RealField::zeros(Arc::clone(&spec), Arc::clone(&part), 0, n_spin).unwrap();
    let mut periodic = NoFftSolver {
        spec: Arc::clone(&spec),
        config: PoissonConfig::default(),
    };
    assert!(matches!(
        periodic.hartree_stress(&SelfComm, &field(2)),
        Err(GridError::InvalidSpinCount { n_spin: 2 })
    ));
    let mut cutoff = NoFftSolver {
        spec: Arc::clone(&spec),
        config: PoissonConfig {
            cutoff: CoulombCutoff::SphericalAuto,
            ..PoissonConfig::default()
        },
    };
    assert!(matches!(
        cutoff.hartree_stress(&SelfComm, &field(1)),
        Err(GridError::InvalidParameter { .. })
    ));
}

#[test]
fn hartree_parseval_matches_solve_on_singleton_axes() {
    // Both conventions map the sole mode on a length-one axis to zero. Check that
    // the solver and Parseval agree for both DC kernel values (§3.2).
    for divs in [[1, 1, 1], [1, 4, 5], [4, 1, 5], [4, 5, 1]] {
        let spec = cubic_spec(5.0, divs, None);
        let part = Arc::new(GridPartition::new(divs, 1).unwrap());
        let dn: Vec<f64> = (0..spec.n_points())
            .map(|i| 2.5 + 0.4 * ((i as f64) * 0.7).sin())
            .collect();
        let f = RealField::from_data(Arc::clone(&spec), Arc::clone(&part), 0, 1, dn).unwrap();
        for cutoff in [CoulombCutoff::None, CoulombCutoff::SphericalRadius(2.0)] {
            for g_convention in [GIndexConvention::OpenMx, GIndexConvention::Symmetric] {
                for spectrum in [SpectrumKind::HalfLastAxis, SpectrumKind::Full] {
                    let cfg = PoissonConfig {
                        cutoff,
                        g_convention,
                    };
                    let mut solver =
                        LocalPoissonSolver::with_spectrum(Arc::clone(&spec), cfg, spectrum)
                            .unwrap();
                    let e_real = solver.solve(&SelfComm, &f).unwrap().energy;
                    let recip = solver.forward_fft(&SelfComm, &f).unwrap();
                    let e_recip = hartree_energy_recip(&SelfComm, &recip, cutoff).unwrap();
                    let residual = (e_recip - e_real).abs();
                    assert!(
                        residual <= 1e-12 * e_real.abs().max(1.0),
                        "{divs:?} {cutoff:?} {g_convention:?} {spectrum:?}: \
                         solve {e_real}, Parseval {e_recip}, |diff| {residual:.3e}"
                    );
                }
            }
        }
    }
}

#[test]
fn degenerate_1x1x1_grid_and_error_paths() {
    let spec1 = cubic_spec(5.0, [1, 1, 1], None);
    let part1 = Arc::new(GridPartition::new([1, 1, 1], 1).unwrap());
    let f = RealField::from_data(Arc::clone(&spec1), Arc::clone(&part1), 0, 1, vec![2.5]).unwrap();

    // Periodic: G = 0 is zeroed.
    let mut s_per = LocalPoissonSolver::new(Arc::clone(&spec1), PoissonConfig::default()).unwrap();
    let sol_per = s_per.solve(&SelfComm, &f).unwrap();
    assert_eq!(sol_per.potential.spin_slice(Spin::new(0)), &[0.0]);
    assert_eq!(sol_per.energy, 0.0);

    // Spherical cutoff: G = 0 gets 2 pi R_c^2.
    let rc = 2.0;
    let mut s_cut = LocalPoissonSolver::new(
        Arc::clone(&spec1),
        PoissonConfig {
            cutoff: CoulombCutoff::SphericalRadius(rc),
            g_convention: GIndexConvention::OpenMx,
        },
    )
    .unwrap();
    let sol_cut = s_cut.solve(&SelfComm, &f).unwrap();
    let expected_v = 2.0 * PI * rc * rc * 2.5;
    assert!((sol_cut.potential.spin_slice(Spin::new(0))[0] - expected_v).abs() < 1e-12);

    // Invalid spherical cutoff radius.
    for bad in [0.0, -1.0, f64::NAN, f64::INFINITY, f64::MAX] {
        let err = LocalPoissonSolver::new(
            Arc::clone(&spec1),
            PoissonConfig {
                cutoff: CoulombCutoff::SphericalRadius(bad),
                g_convention: GIndexConvention::OpenMx,
            },
        )
        .unwrap_err();
        assert!(matches!(err, GridError::InvalidParameter { .. }));
    }

    // n_spin == 2 rejected by solve and hartree_energy_recip.
    let f2 = RealField::zeros(Arc::clone(&spec1), Arc::clone(&part1), 0, 2).unwrap();
    assert!(matches!(
        s_per.solve(&SelfComm, &f2),
        Err(GridError::InvalidSpinCount { n_spin: 2 })
    ));
    let rf2 = s_per.forward_fft(&SelfComm, &f2).unwrap();
    assert!(matches!(
        hartree_energy_recip(&SelfComm, &rf2, CoulombCutoff::None),
        Err(GridError::InvalidSpinCount { n_spin: 2 })
    ));

    // Non-finite real input rejected.
    let f_nan =
        RealField::from_data(Arc::clone(&spec1), Arc::clone(&part1), 0, 1, vec![f64::NAN]).unwrap();
    assert!(matches!(
        s_per.solve(&SelfComm, &f_nan),
        Err(GridError::InvalidParameter { .. })
    ));
    assert!(matches!(
        s_per.forward_fft(&SelfComm, &f_nan),
        Err(GridError::InvalidParameter { .. })
    ));

    // Mismatched GridSpec rejected.
    let other_spec = cubic_spec(6.0, [2, 2, 2], None);
    let other_part = Arc::new(GridPartition::new([2, 2, 2], 1).unwrap());
    let f_other = RealField::zeros(other_spec, other_part, 0, 1).unwrap();
    assert!(matches!(
        s_per.solve(&SelfComm, &f_other),
        Err(GridError::GridMismatch { .. })
    ));
}
