use crate::xc::functionals::{
    DEFAULT_ZETA_BOUND, LDA_CA_DENSITY_THRESHOLD, PW_PBE_DENSITY_THRESHOLD, ZetaClampRule,
    eval_gga_pbe, eval_gga_pbe_unpolarized, eval_lda_ca_pz, eval_lsda_ca_pz, eval_lsda_pw92,
};

/// Compares all four functionals against the libxc 7.1.2 reference table in `grid-poisson-xc.md`
/// §7 (book commit `34c1c3c`).
///
/// Reference functionals in libxc 7.1.2 (Hartree atomic units):
/// - `LDA,PZ`: `LDA_X` + `LDA_C_PZ`
/// - `LDA,PW`: `LDA_X` + `LDA_C_PW`
/// - `PBE,PBE`: `GGA_X_PBE` + `GGA_C_PBE`
#[test]
fn book_section_7_libxc_7_1_2_reference_table() {
    // Unpolarized PZ81 (covers both r_s >= 1 and r_s < 1 at n = 10).
    let pz_unpol = [
        (1e-4_f64, -0.049_573_512_3, -0.064_495_851_8),
        (1e-2_f64, -0.197_098_319_1, -0.256_400_060_9),
        (1.0_f64, -0.809_196_567_7, -1.063_566_902_1),
        (10.0_f64, -1.681_953_187_2, -2.221_551_660_0),
    ];
    for (n, ref_eps, ref_v) in pz_unpol {
        let pt = eval_lda_ca_pz(n);
        let rel_eps = (pt.eps_xc - ref_eps).abs() / ref_eps.abs();
        let rel_v = (pt.v_xc[0] - ref_v).abs() / ref_v.abs();
        println!("LDA,PZ  n={n:<6} rel_eps={rel_eps:.2e} rel_v={rel_v:.2e}");
        assert!(
            rel_eps < 2e-9,
            "LDA PZ n={n}: eps={} ref={ref_eps} rel={rel_eps:.3e}",
            pt.eps_xc
        );
        assert!(
            rel_v < 2e-9,
            "LDA PZ n={n}: v={} ref={ref_v} rel={rel_v:.3e}",
            pt.v_xc[0]
        );
        assert_eq!(pt.v_xc[0], pt.v_xc[1]);

        // Unpolarized LSDA-CA must agree with LDA-CA to machine precision.
        let lsda = eval_lsda_ca_pz(0.5 * n, 0.5 * n);
        assert!((lsda.eps_xc - pt.eps_xc).abs() < 1e-14);
        assert!((lsda.v_xc[0] - pt.v_xc[0]).abs() < 1e-14);
        assert!((lsda.v_xc[1] - pt.v_xc[1]).abs() < 1e-14);
    }

    // Unpolarized PW92.
    let pw_unpol = [
        (1e-2_f64, -0.196_815_366_0, -0.256_032_945_6),
        (1.0_f64, -0.809_759_080_0, -1.064_202_242_2),
    ];
    for (n, ref_eps, ref_v) in pw_unpol {
        let pt = eval_lsda_pw92(0.5 * n, 0.5 * n, ZetaClampRule::default());
        let rel_eps = (pt.eps_xc - ref_eps).abs() / ref_eps.abs();
        let rel_v = (pt.v_xc[0] - ref_v).abs() / ref_v.abs();
        println!("LDA,PW  n={n:<6} rel_eps={rel_eps:.2e} rel_v={rel_v:.2e}");
        assert!(
            rel_eps < 2e-7,
            "LSDA PW n={n}: eps={} ref={ref_eps} rel={rel_eps:.3e}",
            pt.eps_xc
        );
        assert!(
            rel_v < 2e-7,
            "LSDA PW n={n}: v={} ref={ref_v} rel={rel_v:.3e}",
            pt.v_xc[0]
        );
        assert!((pt.v_xc[0] - pt.v_xc[1]).abs() < 1e-15);
    }

    // Polarized PZ81 (n_up = 0.08, n_dn = 0.02).
    let pz_pol = eval_lsda_ca_pz(0.08, 0.02);
    let ref_pz_pol = (-0.416_726_361_9, -0.574_925_405_7, -0.432_628_946_6);
    println!(
        "LSDA,PZ (0.08,0.02) rel_eps={:.2e} rel_vu={:.2e} rel_vd={:.2e}",
        (pz_pol.eps_xc - ref_pz_pol.0).abs() / ref_pz_pol.0.abs(),
        (pz_pol.v_xc[0] - ref_pz_pol.1).abs() / ref_pz_pol.1.abs(),
        (pz_pol.v_xc[1] - ref_pz_pol.2).abs() / ref_pz_pol.2.abs(),
    );
    assert!(
        (pz_pol.eps_xc - ref_pz_pol.0).abs() / ref_pz_pol.0.abs() < 2e-9,
        "PZ pol eps={} ref={}",
        pz_pol.eps_xc,
        ref_pz_pol.0
    );
    assert!(
        (pz_pol.v_xc[0] - ref_pz_pol.1).abs() / ref_pz_pol.1.abs() < 2e-9,
        "PZ pol v_up={} ref={}",
        pz_pol.v_xc[0],
        ref_pz_pol.1
    );
    assert!(
        (pz_pol.v_xc[1] - ref_pz_pol.2).abs() / ref_pz_pol.2.abs() < 2e-9,
        "PZ pol v_dn={} ref={}",
        pz_pol.v_xc[1],
        ref_pz_pol.2
    );

    // Polarized PW92 (n_up = 0.08, n_dn = 0.02).
    // Note: §4.2 uses exact f''(0) = 1.70992093416137 while libxc LDA_C_PW uses 1.709921.
    let pw_pol = eval_lsda_pw92(0.08, 0.02, ZetaClampRule::default());
    let ref_pw_pol = (-0.417_579_479_8, -0.577_261_758_7, -0.429_785_676_7);
    println!(
        "LSDA,PW (0.08,0.02) rel_eps={:.2e} rel_vu={:.2e} rel_vd={:.2e}",
        (pw_pol.eps_xc - ref_pw_pol.0).abs() / ref_pw_pol.0.abs(),
        (pw_pol.v_xc[0] - ref_pw_pol.1).abs() / ref_pw_pol.1.abs(),
        (pw_pol.v_xc[1] - ref_pw_pol.2).abs() / ref_pw_pol.2.abs(),
    );
    assert!(
        (pw_pol.eps_xc - ref_pw_pol.0).abs() / ref_pw_pol.0.abs() < 2e-7,
        "PW pol eps={} ref={}",
        pw_pol.eps_xc,
        ref_pw_pol.0
    );
    assert!(
        (pw_pol.v_xc[0] - ref_pw_pol.1).abs() / ref_pw_pol.1.abs() < 2e-7,
        "PW pol v_up={} ref={}",
        pw_pol.v_xc[0],
        ref_pw_pol.1
    );
    assert!(
        (pw_pol.v_xc[1] - ref_pw_pol.2).abs() / ref_pw_pol.2.abs() < 2e-7,
        "PW pol v_dn={} ref={}",
        pw_pol.v_xc[1],
        ref_pw_pol.2
    );

    // Unpolarized GGA-PBE (libxc 7.1.2 convention: eps, de/dn, de/d(|grad n|^2)).
    // Per §4.2, PW92 Table I 6-digit coefficients differ from libxc's analytic constants by ~3e-7.
    let pbe_cases = [
        (
            0.1_f64,
            0.1_f64,
            -0.396_918_281_6,
            -0.514_908_531_6,
            -0.015_691_775_5,
        ),
        (
            1.0_f64,
            0.5_f64,
            -0.809_774_583_1,
            -1.064_145_635_5,
            -0.000_124_577_3,
        ),
    ];
    for (n, g, ref_eps, ref_vn, ref_vsig) in pbe_cases {
        let (eps, vn, vsig) = eval_gga_pbe_unpolarized(n, g);
        let rel_eps = (eps - ref_eps).abs() / ref_eps.abs();
        let rel_vn = (vn - ref_vn).abs() / ref_vn.abs();
        let rel_vsig = (vsig - ref_vsig).abs() / ref_vsig.abs();
        assert!(
            rel_eps < 5e-7,
            "PBE n={n} |g|={g}: eps={eps} ref={ref_eps} rel={rel_eps:.3e}"
        );
        assert!(
            rel_vn < 5e-7,
            "PBE n={n} |g|={g}: vn={vn} ref={ref_vn} rel={rel_vn:.3e}"
        );
        let abs_vsig = (vsig - ref_vsig).abs();
        println!(
            "PBE     n={n:<4} |g|={g:<4} rel_eps={rel_eps:.2e} rel_vn={rel_vn:.2e} abs_vsig={abs_vsig:.2e} rel_vsig={rel_vsig:.2e}"
        );
        assert!(
            rel_vsig < 1e-6,
            "PBE n={n} |g|={g}: vsig={vsig} ref={ref_vsig} rel={rel_vsig:.3e} abs={abs_vsig:.3e}"
        );
    }
}

#[test]
fn lda_potentials_match_finite_differences_of_energy_density() {
    // 1. Unpolarized LDA CA-PZ across r_s > 1 and r_s < 1.
    for &n in &[1e-5, 1e-3, 0.05, 0.2, 0.25, 1.0, 5.0, 20.0] {
        let h = 1e-6 * n;
        let ep = (n + h) * eval_lda_ca_pz(n + h).eps_xc;
        let em = (n - h) * eval_lda_ca_pz(n - h).eps_xc;
        let fd = (ep - em) / (2.0 * h);
        let v = eval_lda_ca_pz(n).v_xc[0];
        let rel = (v - fd).abs() / v.abs();
        assert!(
            rel < 1e-9,
            "LDA CA-PZ FD at n={n}: v={v} fd={fd} rel={rel:.3e}"
        );
    }

    // 2. Spin-polarized LSDA-CA and LSDA-PW across varied (n_up, n_dn) in both r_s branches.
    let samples: [(f64, f64); 6] = [
        (0.08, 0.02),
        (0.5, 0.5),
        (0.003, 0.0005),
        (2.0, 0.7),
        (0.01, 0.15),
        (0.45, 0.05),
    ];
    for &(nu, nd) in &samples {
        let n = nu + nd;
        // Optimal central-FD step O(eps_mach^(1/3) * n) avoids catastrophic cancellation in e_xc.
        let hu = (1e-5 * n).min(0.1 * nu);
        let hd = (1e-5 * n).min(0.1 * nd);

        // LSDA-CA
        let ca = eval_lsda_ca_pz(nu, nd);
        let e_up_p = (nu + hu + nd) * eval_lsda_ca_pz(nu + hu, nd).eps_xc;
        let e_up_m = (nu - hu + nd) * eval_lsda_ca_pz(nu - hu, nd).eps_xc;
        let fd_up = (e_up_p - e_up_m) / (2.0 * hu);
        let e_dn_p = (nu + nd + hd) * eval_lsda_ca_pz(nu, nd + hd).eps_xc;
        let e_dn_m = (nu + nd - hd) * eval_lsda_ca_pz(nu, nd - hd).eps_xc;
        let fd_dn = (e_dn_p - e_dn_m) / (2.0 * hd);
        assert!(
            (ca.v_xc[0] - fd_up).abs() / ca.v_xc[0].abs() < 1e-9,
            "LSDA-CA v_up at ({nu},{nd}): {} vs {fd_up}",
            ca.v_xc[0]
        );
        assert!(
            (ca.v_xc[1] - fd_dn).abs() / ca.v_xc[1].abs() < 1e-9,
            "LSDA-CA v_dn at ({nu},{nd}): {} vs {fd_dn}",
            ca.v_xc[1]
        );

        // LSDA-PW
        let pw = eval_lsda_pw92(nu, nd, ZetaClampRule::default());
        let e_up_p = (nu + hu + nd) * eval_lsda_pw92(nu + hu, nd, ZetaClampRule::default()).eps_xc;
        let e_up_m = (nu - hu + nd) * eval_lsda_pw92(nu - hu, nd, ZetaClampRule::default()).eps_xc;
        let fd_up = (e_up_p - e_up_m) / (2.0 * hu);
        let e_dn_p = (nu + nd + hd) * eval_lsda_pw92(nu, nd + hd, ZetaClampRule::default()).eps_xc;
        let e_dn_m = (nu + nd - hd) * eval_lsda_pw92(nu, nd - hd, ZetaClampRule::default()).eps_xc;
        let fd_dn = (e_dn_p - e_dn_m) / (2.0 * hd);
        assert!(
            (pw.v_xc[0] - fd_up).abs() / pw.v_xc[0].abs() < 1e-9,
            "LSDA-PW v_up at ({nu},{nd}): {} vs {fd_up}",
            pw.v_xc[0]
        );
        assert!(
            (pw.v_xc[1] - fd_dn).abs() / pw.v_xc[1].abs() < 1e-9,
            "LSDA-PW v_dn at ({nu},{nd}): {} vs {fd_dn}",
            pw.v_xc[1]
        );
    }
}

#[test]
fn gga_pbe_partial_derivatives_match_finite_differences_and_symmetries() {
    let cases = [
        // Unpolarized
        (0.05, 0.05, [0.04, -0.02, 0.03], [0.04, -0.02, 0.03]),
        // Moderately polarized, non-collinear gradients
        (0.08, 0.02, [0.05, 0.01, -0.02], [-0.01, 0.03, 0.02]),
        // High density (r_s < 1), strongly polarized (|ζ| < 0.99)
        (1.8, 0.2, [0.7, -0.3, 0.4], [0.1, 0.2, -0.05]),
        // Low density, inverted polarization (n_dn > n_up)
        (
            0.002,
            0.009,
            [0.001, 0.0005, -0.0003],
            [-0.002, 0.004, 0.001],
        ),
    ];

    for &(nu, nd, gu, gd) in &cases {
        let n = nu + nd;
        let pt = eval_gga_pbe(n, nu, nd, gu, gd, ZetaClampRule::default());

        // Density derivatives ∂e/∂n_up, ∂e/∂n_dn (step O(eps_mach^(1/3) * n)).
        let hu = (1e-5 * n).min(0.1 * nu);
        let ep = (nu + hu + nd)
            * eval_gga_pbe(n + hu, nu + hu, nd, gu, gd, ZetaClampRule::default()).eps_xc;
        let em = (nu - hu + nd)
            * eval_gga_pbe(n - hu, nu - hu, nd, gu, gd, ZetaClampRule::default()).eps_xc;
        let fd_nu = (ep - em) / (2.0 * hu);
        assert!(
            (pt.de_dn[0] - fd_nu).abs() / pt.de_dn[0].abs() < 1e-8,
            "PBE de/dnu at ({nu},{nd}): {} vs {fd_nu}",
            pt.de_dn[0]
        );

        let hd = (1e-5 * n).min(0.1 * nd);
        let ep = (nu + nd + hd)
            * eval_gga_pbe(n + hd, nu, nd + hd, gu, gd, ZetaClampRule::default()).eps_xc;
        let em = (nu + nd - hd)
            * eval_gga_pbe(n - hd, nu, nd - hd, gu, gd, ZetaClampRule::default()).eps_xc;
        let fd_nd = (ep - em) / (2.0 * hd);
        assert!(
            (pt.de_dn[1] - fd_nd).abs() / pt.de_dn[1].abs() < 1e-8,
            "PBE de/dnd at ({nu},{nd}): {} vs {fd_nd}",
            pt.de_dn[1]
        );

        // Gradient derivatives ∂e/∂(∇n_up) and ∂e/∂(∇n_dn) via 4th-order central difference.
        let g_scale = (gu[0] * gu[0]
            + gu[1] * gu[1]
            + gu[2] * gu[2]
            + gd[0] * gd[0]
            + gd[1] * gd[1]
            + gd[2] * gd[2])
            .sqrt()
            .max(1e-3);
        // The energy is O(1) while some derivatives are O(1e-4), so a small step is limited by
        // round-off (1e-4 gives rel 2e-8 at (1.8,0.2)) and a large one by O(h^4) truncation at
        // low density (3e-3 gives 1e-8). At 1e-3 the worst case over all points is 3e-9.
        let hg = 1e-3 * g_scale;
        for axis in 0..3 {
            let eval_gu = |delta: f64| {
                let mut g = gu;
                g[axis] += delta;
                n * eval_gga_pbe(n, nu, nd, g, gd, ZetaClampRule::default()).eps_xc
            };
            let fd = (-eval_gu(2.0 * hg) + 8.0 * eval_gu(hg) - 8.0 * eval_gu(-hg)
                + eval_gu(-2.0 * hg))
                / (12.0 * hg);
            let err = (pt.de_dgrad[0][axis] - fd).abs();
            let scale = pt.de_dgrad[0][axis].abs().max(1e-8);
            assert!(
                err / scale < 1e-8,
                "PBE de/dgu[{axis}] at ({nu},{nd}): {} vs {fd} (err={err:.3e})",
                pt.de_dgrad[0][axis]
            );

            let eval_gd = |delta: f64| {
                let mut g = gd;
                g[axis] += delta;
                n * eval_gga_pbe(n, nu, nd, gu, g, ZetaClampRule::default()).eps_xc
            };
            let fd = (-eval_gd(2.0 * hg) + 8.0 * eval_gd(hg) - 8.0 * eval_gd(-hg)
                + eval_gd(-2.0 * hg))
                / (12.0 * hg);
            let err = (pt.de_dgrad[1][axis] - fd).abs();
            let scale = pt.de_dgrad[1][axis].abs().max(1e-8);
            assert!(
                err / scale < 1e-8,
                "PBE de/dgd[{axis}] at ({nu},{nd}): {} vs {fd} (err={err:.3e})",
                pt.de_dgrad[1][axis]
            );
        }

        // Exact consistency between de_dgrad and libxc-style v_sigma = [v_uu, v_ud, v_dd].
        for axis in 0..3 {
            let recon_u = 2.0 * pt.v_sigma[0] * gu[axis] + pt.v_sigma[1] * gd[axis];
            let recon_d = 2.0 * pt.v_sigma[2] * gd[axis] + pt.v_sigma[1] * gu[axis];
            assert!((pt.de_dgrad[0][axis] - recon_u).abs() < 1e-14);
            assert!((pt.de_dgrad[1][axis] - recon_d).abs() < 1e-14);
        }

        // Spin-swap symmetry (for |ζ| <= DEFAULT_ZETA_BOUND).
        let swapped = eval_gga_pbe(n, nd, nu, gd, gu, ZetaClampRule::default());
        assert!((swapped.eps_xc - pt.eps_xc).abs() < 1e-14);
        assert!((swapped.de_dn[0] - pt.de_dn[1]).abs() < 1e-14);
        assert!((swapped.de_dn[1] - pt.de_dn[0]).abs() < 1e-14);
        for axis in 0..3 {
            assert!((swapped.de_dgrad[0][axis] - pt.de_dgrad[1][axis]).abs() < 1e-14);
            assert!((swapped.de_dgrad[1][axis] - pt.de_dgrad[0][axis]).abs() < 1e-14);
        }
    }

    // Zero-gradient limit of GGA-PBE reduces cleanly to LSDA-PW without NaN/Inf.
    let pbe_zero = eval_gga_pbe(
        0.2,
        0.14,
        0.06,
        [0.0; 3],
        [0.0; 3],
        ZetaClampRule::default(),
    );
    let pw = eval_lsda_pw92(0.14, 0.06, ZetaClampRule::default());
    assert!((pbe_zero.eps_xc - pw.eps_xc).abs() < 1e-14);
    assert!((pbe_zero.de_dn[0] - pw.v_xc[0]).abs() < 1e-14);
    assert!((pbe_zero.de_dn[1] - pw.v_xc[1]).abs() < 1e-14);
    assert_eq!(pbe_zero.de_dgrad, [[0.0; 3]; 2]);
}

#[test]
fn small_density_thresholds_and_clamping_follow_section_4_3() {
    // LDA: <= 1e-15 -> 0.
    let z = eval_lda_ca_pz(LDA_CA_DENSITY_THRESHOLD);
    assert_eq!(z.eps_xc, 0.0);
    assert_eq!(z.v_xc, [0.0, 0.0]);
    let pos = eval_lda_ca_pz(1.01 * LDA_CA_DENSITY_THRESHOLD);
    assert!(pos.eps_xc < 0.0 && pos.eps_xc.is_finite());
    assert!(pos.v_xc[0] < 0.0 && pos.v_xc[0].is_finite());

    // LSDA-CA: < 1e-15 -> 0; |ζ| > 1 clamped to ±(1 - 1e-15).
    let z_ca = eval_lsda_ca_pz(0.4e-15, 0.4e-15);
    assert_eq!(z_ca.eps_xc, 0.0);
    assert_eq!(z_ca.v_xc, [0.0, 0.0]);
    let over_pos = eval_lsda_ca_pz(0.1, -1e-4);
    assert!(over_pos.eps_xc.is_finite() && over_pos.v_xc.iter().all(|v| v.is_finite()));
    let over_neg = eval_lsda_ca_pz(-1e-4, 0.1);
    assert!(over_neg.eps_xc.is_finite() && over_neg.v_xc.iter().all(|v| v.is_finite()));
    assert!((over_pos.eps_xc - over_neg.eps_xc).abs() < 1e-14);

    // LSDA-PW: < 1e-14 -> 0; reference rule clamps ζ > 0.99 to 0.99, ζ < -1 to -0.99.
    let z_pw = eval_lsda_pw92(0.4e-14, 0.4e-14, ZetaClampRule::Reference);
    assert_eq!(z_pw.eps_xc, 0.0);
    let hi_z = eval_lsda_pw92(0.999, 0.001, ZetaClampRule::Reference);
    let hi_z2 = eval_lsda_pw92(0.998, 0.002, ZetaClampRule::Reference);
    assert!(hi_z.eps_xc.is_finite() && hi_z2.eps_xc.is_finite());
    let neg_over = eval_lsda_pw92(-1e-3, 0.1, ZetaClampRule::Reference);
    assert!(neg_over.eps_xc.is_finite() && neg_over.v_xc.iter().all(|v| v.is_finite()));
    assert_eq!(ZetaClampRule::Reference.clamp(-1.0), -1.0);

    // GGA-PBE: threshold is checked on VALENCE density before adding PCC!
    // Even if PCC makes n_up + n_dn = 1.0, valence_total < 1e-14 must zero everything.
    let masked = eval_gga_pbe(
        0.5 * PW_PBE_DENSITY_THRESHOLD,
        0.5,
        0.5,
        [0.1, 0.2, 0.3],
        [0.1, 0.2, 0.3],
        ZetaClampRule::Reference,
    );
    assert_eq!(masked.eps_xc, 0.0);
    assert_eq!(masked.de_dn, [0.0, 0.0]);
    assert_eq!(masked.de_dgrad, [[0.0; 3]; 2]);
    assert_eq!(masked.v_sigma, [0.0; 3]);

    // Active GGA-PBE point with zero/negative minority spin and zero gradient stays finite via floors.
    let floored = eval_gga_pbe(
        0.05,
        0.05,
        -1e-10,
        [0.0; 3],
        [0.0; 3],
        ZetaClampRule::Reference,
    );
    assert!(floored.eps_xc.is_finite());
    assert!(floored.de_dn.iter().all(|v| v.is_finite()));
    assert!(floored.v_sigma.iter().all(|v| v.is_finite()));
}

#[test]
fn lsda_pw_clamp_region_potentials_match_finite_differences() {
    // The symmetric 0.99 rule: ζ ≈ +0.998, -0.998, +0.995, -0.995 (inside the clamp), ζ ≈ ±0.985
    // (just outside the clamp edge), and (0.08, 0.02) (ζ = 0.6, unclamped control). Fourth-order
    // central differences use h = 1e-3 * n_σ, small enough that all ±h and ±2h points stay on the
    // same side of the clamp edge and well inside the positive-density region. The tolerance is
    // relative error < 1e-9 against the returned per-spin potentials.
    let rule = ZetaClampRule::symmetric(0.99);
    let edge = |zeta: f64| 0.1 * (1.0 - zeta) / (1.0 + zeta);
    let cases: [(f64, f64); 7] = [
        (0.1, 1e-4),
        (1e-4, 0.1),
        (0.1, edge(0.995)),
        (edge(0.995), 0.1),
        (0.1, edge(0.985)),
        (edge(0.985), 0.1),
        (0.08, 0.02),
    ];
    for &(nu, nd) in &cases {
        let pt = eval_lsda_pw92(nu, nd, rule);
        let hu = 1e-3 * nu;
        let hd = 1e-3 * nd;

        let e_up = |delta: f64| {
            let n = nu + delta + nd;
            n * eval_lsda_pw92(nu + delta, nd, rule).eps_xc
        };
        let fd_up = fd4(hu, e_up);
        let e_dn = |delta: f64| {
            let n = nu + nd + delta;
            n * eval_lsda_pw92(nu, nd + delta, rule).eps_xc
        };
        let fd_dn = fd4(hd, e_dn);

        let rel_up = (pt.v_xc[0] - fd_up).abs() / pt.v_xc[0].abs();
        let rel_dn = (pt.v_xc[1] - fd_dn).abs() / pt.v_xc[1].abs();
        println!(
            "LSDA-PW clamp FD ({nu},{nd}): v_up={} fd_up={fd_up} rel_up={rel_up:.3e}; \
             v_dn={} fd_dn={fd_dn} rel_dn={rel_dn:.3e}",
            pt.v_xc[0], pt.v_xc[1]
        );
        assert!(
            rel_up < 1e-9,
            "LSDA-PW v_up at ({nu},{nd}): {} vs fd {fd_up} rel={rel_up:.3e}",
            pt.v_xc[0]
        );
        assert!(
            rel_dn < 1e-9,
            "LSDA-PW v_dn at ({nu},{nd}): {} vs fd {fd_dn} rel={rel_dn:.3e}",
            pt.v_xc[1]
        );
    }
}

/// Step for a density component `v` whose variation moves `ζ` by `|dζ/dv|`, keeping ±2h on the
/// same side of the clamp edge at distance `dist` in `ζ`. Near the default bound the minority
/// spin is tiny, so a fixed relative step is too small to beat round-off.
fn near_bound_step(v: f64, dzeta_dv: f64, dist: f64, n: f64) -> f64 {
    (0.02 * v).min(0.25 * dist / dzeta_dv).min(1e-3 * n)
}

#[test]
fn lsda_pw_default_bound_clamp_potentials_match_finite_differences() {
    // Both sides of the default bound 0.999999 and both spin signs. The clamp region is only
    // 1e-6 wide in ζ, so the finite-difference step is adapted to stay on one side of the edge;
    // the residual tolerance 1e-6 is set by round-off and truncation in the minority-spin
    // derivative (its density is about 2.5e-8 bohr⁻³).
    let rule = ZetaClampRule::default();
    let bound = DEFAULT_ZETA_BOUND;
    let edge = |zeta: f64| 0.1 * (1.0 - zeta) / (1.0 + zeta);
    let near = 5e-7;
    let cases: [(f64, f64); 5] = [
        (0.1, edge(bound + near)),
        (edge(bound + near), 0.1),
        (0.1, edge(bound - 1e-5)),
        (edge(bound - 1e-5), 0.1),
        (0.08, 0.02),
    ];
    for &(nu, nd) in &cases {
        let n = nu + nd;
        let zeta = (nu - nd) / n;
        let dist = (zeta.abs() - bound).abs();
        let pt = eval_lsda_pw92(nu, nd, rule);
        let hu = near_bound_step(nu, 2.0 * nd / (n * n), dist, n);
        let hd = near_bound_step(nd, 2.0 * nu / (n * n), dist, n);

        let e_up = |delta: f64| {
            let n = nu + delta + nd;
            n * eval_lsda_pw92(nu + delta, nd, rule).eps_xc
        };
        let fd_up = fd4(hu, e_up);
        let e_dn = |delta: f64| {
            let n = nu + nd + delta;
            n * eval_lsda_pw92(nu, nd + delta, rule).eps_xc
        };
        let fd_dn = fd4(hd, e_dn);

        let rel_up = (pt.v_xc[0] - fd_up).abs() / pt.v_xc[0].abs();
        let rel_dn = (pt.v_xc[1] - fd_dn).abs() / pt.v_xc[1].abs();
        println!(
            "LSDA-PW default-bound FD ({nu},{nd}): v_up={} fd_up={fd_up} rel_up={rel_up:.3e}; \
             v_dn={} fd_dn={fd_dn} rel_dn={rel_dn:.3e}",
            pt.v_xc[0], pt.v_xc[1]
        );
        assert!(
            rel_up < 1e-6,
            "LSDA-PW default-bound v_up at ({nu},{nd}): {} vs fd {fd_up} rel={rel_up:.3e}",
            pt.v_xc[0]
        );
        assert!(
            rel_dn < 1e-6,
            "LSDA-PW default-bound v_dn at ({nu},{nd}): {} vs fd {fd_dn} rel={rel_dn:.3e}",
            pt.v_xc[1]
        );
    }
}

#[test]
fn gga_pbe_clamp_region_density_potentials_match_finite_differences() {
    // The symmetric 0.99 rule: same clamp-region and clamp-edge densities as the LSDA-PW check,
    // with nonzero gradients so the PBE gradient-correction H term is active too. Fourth-order
    // central differences with h = 1e-3 * n_σ, tolerance relative error < 1e-9 for de_dn per spin.
    let rule = ZetaClampRule::symmetric(0.99);
    let edge = |zeta: f64| 0.1 * (1.0 - zeta) / (1.0 + zeta);
    let gu_edge = [0.04, -0.02, 0.03];
    let gd_edge = [-0.01, 0.02, -0.01];
    let cases: [(f64, f64, [f64; 3], [f64; 3]); 7] = [
        (0.1, 1e-4, gu_edge, gd_edge),
        (1e-4, 0.1, gd_edge, gu_edge),
        (0.1, edge(0.995), gu_edge, gd_edge),
        (edge(0.995), 0.1, gd_edge, gu_edge),
        (0.1, edge(0.985), gu_edge, gd_edge),
        (edge(0.985), 0.1, gd_edge, gu_edge),
        (0.08, 0.02, [0.05, 0.01, -0.02], [-0.01, 0.03, 0.02]),
    ];
    for &(nu, nd, gu, gd) in &cases {
        let pt = eval_gga_pbe(nu + nd, nu, nd, gu, gd, rule);
        let hu = 1e-3 * nu;
        let hd = 1e-3 * nd;

        let e_up = |delta: f64| {
            let n = nu + delta + nd;
            n * eval_gga_pbe(n, nu + delta, nd, gu, gd, rule).eps_xc
        };
        let fd_up = fd4(hu, e_up);
        let e_dn = |delta: f64| {
            let n = nu + nd + delta;
            n * eval_gga_pbe(n, nu, nd + delta, gu, gd, rule).eps_xc
        };
        let fd_dn = fd4(hd, e_dn);

        let rel_up = (pt.de_dn[0] - fd_up).abs() / pt.de_dn[0].abs();
        let rel_dn = (pt.de_dn[1] - fd_dn).abs() / pt.de_dn[1].abs();
        println!(
            "GGA-PBE clamp FD ({nu},{nd}): de/dn_up={} fd={fd_up} rel={rel_up:.3e}; \
             de/dn_dn={} fd={fd_dn} rel={rel_dn:.3e}",
            pt.de_dn[0], pt.de_dn[1]
        );
        assert!(
            rel_up < 1e-9,
            "GGA-PBE de/dn_up at ({nu},{nd}): {} vs fd {fd_up} rel={rel_up:.3e}",
            pt.de_dn[0]
        );
        assert!(
            rel_dn < 1e-9,
            "GGA-PBE de/dn_dn at ({nu},{nd}): {} vs fd {fd_dn} rel={rel_dn:.3e}",
            pt.de_dn[1]
        );
    }
}

#[test]
fn gga_pbe_default_bound_density_potentials_match_finite_differences() {
    // Same near-default-bound densities as the LSDA-PW check, with nonzero gradients.
    let rule = ZetaClampRule::default();
    let bound = DEFAULT_ZETA_BOUND;
    let edge = |zeta: f64| 0.1 * (1.0 - zeta) / (1.0 + zeta);
    let grads = |nu: f64, nd: f64| {
        (
            [0.4 * nu, -0.2 * nu, 0.3 * nu],
            [-0.1 * nd, 0.2 * nd, -0.1 * nd],
        )
    };
    let near = 5e-7;
    let cases = [
        (0.1, edge(bound + near)),
        (edge(bound + near), 0.1),
        (0.1, edge(bound - 1e-5)),
        (edge(bound - 1e-5), 0.1),
        (0.08, 0.02),
    ]
    .map(|(nu, nd)| {
        let (gu, gd) = if (nu, nd) == (0.08, 0.02) {
            ([0.05, 0.01, -0.02], [-0.01, 0.03, 0.02])
        } else {
            grads(nu, nd)
        };
        (nu, nd, gu, gd)
    });
    for &(nu, nd, gu, gd) in &cases {
        let n = nu + nd;
        let zeta = (nu - nd) / n;
        let dist = (zeta.abs() - bound).abs();
        let pt = eval_gga_pbe(n, nu, nd, gu, gd, rule);
        let hu = near_bound_step(nu, 2.0 * nd / (n * n), dist, n);
        let hd = near_bound_step(nd, 2.0 * nu / (n * n), dist, n);

        let e_up = |delta: f64| {
            let n = nu + delta + nd;
            n * eval_gga_pbe(n, nu + delta, nd, gu, gd, rule).eps_xc
        };
        let fd_up = fd4(hu, e_up);
        let e_dn = |delta: f64| {
            let n = nu + nd + delta;
            n * eval_gga_pbe(n, nu, nd + delta, gu, gd, rule).eps_xc
        };
        let fd_dn = fd4(hd, e_dn);

        let rel_up = (pt.de_dn[0] - fd_up).abs() / pt.de_dn[0].abs();
        let rel_dn = (pt.de_dn[1] - fd_dn).abs() / pt.de_dn[1].abs();
        println!(
            "GGA-PBE default-bound FD ({nu},{nd}): de/dn_up={} fd={fd_up} rel={rel_up:.3e}; \
             de/dn_dn={} fd={fd_dn} rel={rel_dn:.3e}",
            pt.de_dn[0], pt.de_dn[1]
        );
        assert!(
            rel_up < 1e-6,
            "GGA-PBE default-bound de/dn_up at ({nu},{nd}): {} vs fd {fd_up} rel={rel_up:.3e}",
            pt.de_dn[0]
        );
        assert!(
            rel_dn < 1e-6,
            "GGA-PBE default-bound de/dn_dn at ({nu},{nd}): {} vs fd {fd_dn} rel={rel_dn:.3e}",
            pt.de_dn[1]
        );

        // Gradient derivatives, which enter the GGA forces and stress.
        let g_scale = (gu[0] * gu[0]
            + gu[1] * gu[1]
            + gu[2] * gu[2]
            + gd[0] * gd[0]
            + gd[1] * gd[1]
            + gd[2] * gd[2])
            .sqrt()
            .max(1e-3);
        for (spin, spin_n) in [nu, nd].into_iter().enumerate() {
            // The exchange reduced gradient is s = |∇ñ_σ| / (k_F(2 n_σ) · 2 n_σ). For a minority
            // spin near ζ = 1, k_F(2 n_σ) · 2 n_σ is tiny, so a step based on the total gradient
            // averages the exchange derivative away; use that scale as the upper bound. The
            // resulting minority step leaves a finite-difference round-off residual of order
            // 1e-4, covered by the looser tolerance for that spin.
            let rho = 2.0 * spin_n;
            let pi = std::f64::consts::PI;
            let kf = (3.0 * pi * pi * rho).cbrt();
            let hg = (1e-3 * g_scale).min(3e-2 * kf * rho);
            let tol = if spin_n < 1e-3 * n { 2e-4 } else { 1e-8 };
            for (axis, &derivative) in pt.de_dgrad[spin].iter().enumerate() {
                let eval = |delta: f64| {
                    let mut g = if spin == 0 { gu } else { gd };
                    g[axis] += delta;
                    let (gu, gd) = if spin == 0 { (g, gd) } else { (gu, g) };
                    n * eval_gga_pbe(n, nu, nd, gu, gd, rule).eps_xc
                };
                let fd = fd4(hg, eval);
                let scale = derivative.abs().max(1e-8);
                let err = (derivative - fd).abs();
                assert!(
                    err / scale < tol,
                    "GGA-PBE default-bound de/dgrad[{spin}][{axis}] at ({nu},{nd}): {derivative} vs fd {fd} err={err:.3e}"
                );
            }
        }
    }
}

/// Fourth-order central-difference stencil for `f'(0)`.
fn fd4(h: f64, f: impl Fn(f64) -> f64) -> f64 {
    (-f(2.0 * h) + 8.0 * f(h) - 8.0 * f(-h) + f(-2.0 * h)) / (12.0 * h)
}

#[test]
fn reference_clamp_region_potentials_keep_book_values() {
    // Base (`origin/main`) values at the clamp-region densities: under Reference the book
    // potential, including the ζ-derivative term, must not change when Symmetric drops it.
    let lsda_cases = [
        (
            0.1,
            1e-4,
            -4.606_290_657_292_283_5e-1,
            [-6.080_573_398_482_577e-1, -2.507_861_129_400_185e-1],
        ),
        (
            1e-4,
            0.1,
            -4.599_614_873_732_759e-1,
            [-2.642_921_083_593_698_4e-1, -6.079_124_838_804_344e-1],
        ),
    ];
    for &(nu, nd, eps_ref, v_ref) in &lsda_cases {
        let pt = eval_lsda_pw92(nu, nd, ZetaClampRule::Reference);
        assert!((pt.eps_xc - eps_ref).abs() < 1e-12);
        assert!(
            (pt.v_xc[0] - v_ref[0]).abs() < 1e-12,
            "LSDA-PW Reference v_up at ({nu},{nd}): {} vs {}",
            pt.v_xc[0],
            v_ref[0]
        );
        assert!(
            (pt.v_xc[1] - v_ref[1]).abs() < 1e-12,
            "LSDA-PW Reference v_dn at ({nu},{nd}): {} vs {}",
            pt.v_xc[1],
            v_ref[1]
        );
    }

    let gu_edge = [0.04, -0.02, 0.03];
    let gd_edge = [-0.01, 0.02, -0.01];
    let gga_cases = [
        (
            0.1,
            1e-4,
            gu_edge,
            gd_edge,
            -4.618_123_373_199_08e-1,
            [-6.065_115_527_249_638e-1, -2.951_786_669_608_461e-1],
        ),
        (
            1e-4,
            0.1,
            gd_edge,
            gu_edge,
            -4.611_607_247_578_365e-1,
            [-3.059_824_209_991_475e-1, -6.063_348_321_592_246e-1],
        ),
    ];
    for &(nu, nd, gu, gd, eps_ref, de_ref) in &gga_cases {
        let pt = eval_gga_pbe(nu + nd, nu, nd, gu, gd, ZetaClampRule::Reference);
        assert!((pt.eps_xc - eps_ref).abs() < 1e-12);
        assert!(
            (pt.de_dn[0] - de_ref[0]).abs() < 1e-12,
            "GGA-PBE Reference de/dn_up at ({nu},{nd}): {} vs {}",
            pt.de_dn[0],
            de_ref[0]
        );
        assert!(
            (pt.de_dn[1] - de_ref[1]).abs() < 1e-12,
            "GGA-PBE Reference de/dn_dn at ({nu},{nd}): {} vs {}",
            pt.de_dn[1],
            de_ref[1]
        );
    }
}

#[test]
fn default_zeta_bound_has_fixed_input_values_distinct_from_0_99_and_1() {
    assert_eq!(DEFAULT_ZETA_BOUND, 0.999999);
    let default = ZetaClampRule::default();
    assert_eq!(default.clamp(1.0), 0.999999);
    assert_eq!(default.clamp(-1.0), -0.999999);
    assert_eq!(ZetaClampRule::symmetric(0.99).clamp(1.0), 0.99);
    assert_eq!(ZetaClampRule::symmetric(1.0).clamp(1.0), 1.0);

    let close = |got: f64, want: f64| (got - want).abs() < 1e-12;

    // Fixed fully polarized input (n_up, n_dn) = (0.1, 0.0), ζ = 1. The three bounds give
    // three distinct energies and potentials.
    let pw = |rule| eval_lsda_pw92(0.1, 0.0, rule);
    let pw_default = pw(default);
    assert!(close(pw_default.eps_xc, -0.460167357823892));
    assert!(close(pw_default.v_xc[0], -0.6078754963285421));
    assert!(close(pw_default.v_xc[1], -0.03199311403157003));
    let pw_099 = pw(ZetaClampRule::symmetric(0.99));
    assert!(close(pw_099.eps_xc, -0.4610135256002802));
    let pw_one = pw(ZetaClampRule::symmetric(1.0));
    assert!(close(pw_one.eps_xc, -0.4601672626162271));

    let pbe = |rule| eval_gga_pbe(0.1, 0.1, 0.0, [0.03, -0.01, 0.02], [0.0; 3], rule);
    let pbe_default = pbe(default);
    assert!(close(pbe_default.eps_xc, -0.46019618008828517));
    assert!(close(pbe_default.de_dn[0], -0.6077732657241165));
    assert!(close(pbe_default.de_dn[1], -0.03326913161092408));
    let pbe_099 = pbe(ZetaClampRule::symmetric(0.99));
    assert!(close(pbe_099.eps_xc, -0.46101543510047743));
    let pbe_one = pbe(ZetaClampRule::symmetric(1.0));
    assert!(close(pbe_one.eps_xc, -0.46019615013678133));
}

#[test]
fn symmetric_zeta_bound_rejects_invalid_values() {
    for bound in [0.0, -0.5, 1.000_001, f64::NAN, f64::INFINITY] {
        assert!(
            std::panic::catch_unwind(|| ZetaClampRule::symmetric(bound)).is_err(),
            "symmetric({bound}) must be rejected"
        );
        let direct = ZetaClampRule::Symmetric { bound };
        assert!(
            std::panic::catch_unwind(|| direct.clamp(0.5)).is_err(),
            "clamp with directly constructed bound {bound} must be rejected"
        );
    }
}

#[test]
fn lsda_pw_default_symmetric_clamp_is_spin_flip_symmetric() {
    let rule = ZetaClampRule::default();
    assert_eq!(rule, ZetaClampRule::symmetric(DEFAULT_ZETA_BOUND));
    assert_eq!(rule.clamp(-1.0), -DEFAULT_ZETA_BOUND);
    assert_eq!(rule.clamp(0.5), 0.5);
    assert_eq!(ZetaClampRule::symmetric(0.99).clamp(-0.999), -0.99);

    for &(nu, nd) in &[(0.08, 0.02), (0.999, 0.001), (0.1, 0.0)] {
        let up = eval_lsda_pw92(nu, nd, rule);
        let dn = eval_lsda_pw92(nd, nu, rule);
        let label = format!("({nu}, {nd})");
        assert!(
            (up.eps_xc - dn.eps_xc).abs() < 1e-14,
            "LSDA-PW eps at {label} vs swap: {} vs {}",
            up.eps_xc,
            dn.eps_xc
        );
        assert!(
            (up.v_xc[0] - dn.v_xc[1]).abs() < 1e-13,
            "LSDA-PW v_up at {label} vs swapped v_dn: {} vs {}",
            up.v_xc[0],
            dn.v_xc[1]
        );
        assert!(
            (up.v_xc[1] - dn.v_xc[0]).abs() < 1e-13,
            "LSDA-PW v_dn at {label} vs swapped v_up: {} vs {}",
            up.v_xc[1],
            dn.v_xc[0]
        );
    }

    // Fully polarized case: ζ = ±1 clamps to ±bound symmetrically.
    let up = eval_lsda_pw92(0.1, 0.0, rule);
    let dn = eval_lsda_pw92(0.0, 0.1, rule);
    assert!((up.eps_xc - dn.eps_xc).abs() < 1e-14);
    assert!((up.v_xc[0] - dn.v_xc[1]).abs() < 1e-13);
    assert!((up.v_xc[1] - dn.v_xc[0]).abs() < 1e-13);

    // The reference rule is asymmetric where ζ < -0.99.
    let ref_up = eval_lsda_pw92(0.999, 0.001, ZetaClampRule::Reference);
    let ref_dn = eval_lsda_pw92(0.001, 0.999, ZetaClampRule::Reference);
    assert!((ref_up.eps_xc - ref_dn.eps_xc).abs() > 1e-12);
}

#[test]
fn gga_pbe_default_symmetric_clamp_is_spin_flip_symmetric() {
    let rule = ZetaClampRule::default();
    assert_eq!(rule, ZetaClampRule::symmetric(DEFAULT_ZETA_BOUND));
    assert_eq!(rule.clamp(-1.0), -DEFAULT_ZETA_BOUND);
    assert_eq!(rule.clamp(0.5), 0.5);
    assert_eq!(ZetaClampRule::symmetric(0.99).clamp(-0.999), -0.99);

    let cases = [
        (0.08, 0.02, [0.05, 0.01, -0.02], [-0.01, 0.03, 0.02]),
        (0.999, 0.001, [0.04, -0.02, 0.03], [0.02, 0.01, -0.01]),
        (0.1, 0.0, [0.03, -0.01, 0.02], [0.0; 3]),
    ];
    for &(nu, nd, gu, gd) in &cases {
        let n = nu + nd;
        let up = eval_gga_pbe(n, nu, nd, gu, gd, rule);
        let dn = eval_gga_pbe(n, nd, nu, gd, gu, rule);
        let label = format!("({nu}, {nd})");
        assert!(
            (up.eps_xc - dn.eps_xc).abs() < 1e-14,
            "GGA-PBE eps at {label} vs swap: {} vs {}",
            up.eps_xc,
            dn.eps_xc
        );
        assert!(
            (up.de_dn[0] - dn.de_dn[1]).abs() < 1e-13,
            "GGA-PBE de/dn_up at {label} vs swapped de/dn_dn: {} vs {}",
            up.de_dn[0],
            dn.de_dn[1]
        );
        assert!(
            (up.de_dn[1] - dn.de_dn[0]).abs() < 1e-13,
            "GGA-PBE de/dn_dn at {label} vs swapped de/dn_up: {} vs {}",
            up.de_dn[1],
            dn.de_dn[0]
        );
        for axis in 0..3 {
            assert!(
                (up.de_dgrad[0][axis] - dn.de_dgrad[1][axis]).abs() < 1e-13,
                "GGA-PBE de/dgrad_up[{axis}] at {label}"
            );
            assert!(
                (up.de_dgrad[1][axis] - dn.de_dgrad[0][axis]).abs() < 1e-13,
                "GGA-PBE de/dgrad_dn[{axis}] at {label}"
            );
        }
        assert!((up.v_sigma[0] - dn.v_sigma[2]).abs() < 1e-13);
        assert!((up.v_sigma[1] - dn.v_sigma[1]).abs() < 1e-13);
        assert!((up.v_sigma[2] - dn.v_sigma[0]).abs() < 1e-13);
    }

    // Fully polarized case explicitly, including the spin-flipped potentials.
    let up = eval_gga_pbe(0.1, 0.1, 0.0, [0.03, -0.01, 0.02], [0.0; 3], rule);
    let dn = eval_gga_pbe(0.1, 0.0, 0.1, [0.0; 3], [0.03, -0.01, 0.02], rule);
    assert!((up.eps_xc - dn.eps_xc).abs() < 1e-14);
    assert!((up.de_dn[0] - dn.de_dn[1]).abs() < 1e-13);
    assert!((up.de_dn[1] - dn.de_dn[0]).abs() < 1e-13);
    for axis in 0..3 {
        assert!((up.de_dgrad[0][axis] - dn.de_dgrad[1][axis]).abs() < 1e-13);
        assert!((up.de_dgrad[1][axis] - dn.de_dgrad[0][axis]).abs() < 1e-13);
    }
    assert!((up.v_sigma[0] - dn.v_sigma[2]).abs() < 1e-13);
    assert!((up.v_sigma[1] - dn.v_sigma[1]).abs() < 1e-13);
    assert!((up.v_sigma[2] - dn.v_sigma[0]).abs() < 1e-13);

    // The reference rule is asymmetric where ζ < -0.99.
    let ref_up = eval_gga_pbe(
        1.0,
        0.999,
        0.001,
        [0.04, -0.02, 0.03],
        [0.02, 0.01, -0.01],
        ZetaClampRule::Reference,
    );
    let ref_dn = eval_gga_pbe(
        1.0,
        0.001,
        0.999,
        [0.02, 0.01, -0.01],
        [0.04, -0.02, 0.03],
        ZetaClampRule::Reference,
    );
    assert!((ref_up.eps_xc - ref_dn.eps_xc).abs() > 1e-12);
}
