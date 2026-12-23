//! Integration tests for the local Poisson solver (`grid-poisson-xc.md` §3, §7;
//! `data-structures.md` §3, §6.2, §7.1, §7.3; issue #28).
//!
//! Public tests run in CI without private fixtures:
//! - Exact book §7 spherical Coulomb cutoff benchmark (`L = 24` bohr, `96^3`, `alpha = 1.5`,
//!   `1e-8` potential & self-energy, `0.4296` periodic self-energy).
//! - Non-concentric periodic sum of Gaussians on a distorted (skewed) cell against the exact
//!   analytic reciprocal-space Fourier series.
//! - Grid-origin translation invariance (`grid-poisson-xc.md` §7).

use std::f64::consts::{PI, TAU};
use std::sync::Arc;

use sphaira_comm::{SelfComm, SpeciesId, Spin};
use sphaira_grid::{
    CoulombCutoff, GIndexConvention, GridPartition, GridSpec, LocalPoissonSolver, PoissonConfig,
    PoissonSolver, RealField,
};
use sphaira_structure::Structure;

/// High-accuracy `erf(x)` for `x >= 0` (`< 1e-15` relative error).
fn erf_approx(x: f64) -> f64 {
    assert!(x >= 0.0 && x.is_finite());
    if x == 0.0 {
        return 0.0;
    }
    if x < 2.2 {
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
        let mut cf = x;
        for k in (1..=80).rev() {
            cf = x + (0.5 * (k as f64)) / cf;
        }
        let erfc = (-x * x).exp() / (PI.sqrt() * cf);
        1.0 - erfc
    }
}

#[test]
fn book_section_7_spherical_cutoff_96_cubed_gaussian_and_periodic_image_effect() {
    // Exact benchmark of `grid-poisson-xc.md` §7:
    // Cube of edge 24 bohr, 96^3 points, unit-charge Gaussian (alpha / pi)^{3/2} exp(-alpha r^2)
    // with alpha = 1.5:
    // - Spherical Coulomb cutoff: delta_V_H = erf(sqrt(alpha) r) / r for r < L/2 - 4 to 1e-8;
    //   self-energy = sqrt(alpha / (2 pi)) to 1e-8.
    // - Periodic (no cutoff, G = 0 zeroed): self-energy = 0.4296 (within 1e-4; exact Ewald to 1e-8).
    let edge = 24.0;
    let divs = [96, 96, 96];
    let s = Structure::new(
        [[edge, 0.0, 0.0], [0.0, edge, 0.0], [0.0, 0.0, edge]],
        vec![[0.0, 0.0, 0.0]],
        vec![SpeciesId::new(0)],
        vec![[0.5, 0.5]],
    )
    .unwrap();
    let spec = Arc::new(GridSpec::from_divisions(&s, divs, Some([-0.5 * edge; 3])).unwrap());
    let part = Arc::new(GridPartition::new(divs, 1).unwrap());

    let alpha = 1.5;
    let pref = (alpha / PI).powf(1.5);
    let mut dn_data = Vec::with_capacity(spec.n_points());
    for gidx in part.local_indices(0) {
        let p = spec.position_of(gidx);
        let r2 = p[0] * p[0] + p[1] * p[1] + p[2] * p[2];
        dn_data.push(pref * (-alpha * r2).exp());
    }
    let dn = RealField::from_data(Arc::clone(&spec), Arc::clone(&part), 0, 1, dn_data).unwrap();

    // 1. Spherical Coulomb cutoff (`R_c = L / 2 = 12` bohr).
    let mut solver_cut = LocalPoissonSolver::new(
        Arc::clone(&spec),
        PoissonConfig {
            cutoff: CoulombCutoff::SphericalAuto,
            g_convention: GIndexConvention::OpenMx,
        },
    )
    .unwrap();
    let sol_cut = solver_cut.solve(&SelfComm, &dn).unwrap();

    let r_limit = 0.5 * edge - 4.0;
    let mut max_v_err = 0.0f64;
    let vh = sol_cut.potential.spin_slice(Spin::new(0));
    for (off, gidx) in part.local_indices(0).enumerate() {
        let p = spec.position_of(gidx);
        let r = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
        if r < r_limit {
            let expected = if r < 1e-12 {
                2.0 * (alpha / PI).sqrt()
            } else {
                erf_approx(alpha.sqrt() * r) / r
            };
            let v = vh[off];
            assert!(v.is_finite());
            let err = (v - expected).abs();
            if err > max_v_err {
                max_v_err = err;
            }
        }
    }
    let expected_self = (alpha / TAU).sqrt();
    let e_cut_err = (sol_cut.energy - expected_self).abs();

    // 2. Periodic (no cutoff, G = 0 set to 0).
    let mut solver_per =
        LocalPoissonSolver::new(Arc::clone(&spec), PoissonConfig::default()).unwrap();
    let sol_per = solver_per.solve(&SelfComm, &dn).unwrap();
    let expected_ewald =
        expected_self - 2.837_297_479_485_49 / (2.0 * edge) + PI / (alpha * edge * edge * edge);
    let e_per_ewald_err = (sol_per.energy - expected_ewald).abs();

    eprintln!(
        "Book §7 96^3 Gaussian (L=24, alpha=1.5): spherical max|dV|={max_v_err:.3e}, \
         |dE_iso|={e_cut_err:.3e} (got {:.12}, ref {expected_self:.12}); \
         periodic E={:.12} (ewald {expected_ewald:.12}, |dE_ewald|={e_per_ewald_err:.3e})",
        sol_cut.energy, sol_per.energy
    );

    assert!(max_v_err < 1e-8, "max|dV| = {max_v_err:.3e} >= 1e-8");
    assert!(e_cut_err < 1e-8, "|dE_iso| = {e_cut_err:.3e} >= 1e-8");
    assert!(
        (sol_per.energy - 0.4296).abs() < 1e-4,
        "periodic self-energy {} not within 1e-4 of book 0.4296",
        sol_per.energy
    );
    assert!(
        e_per_ewald_err < 1e-8,
        "periodic Ewald residual {e_per_ewald_err:.3e} >= 1e-8"
    );
}

#[test]
fn periodic_non_concentric_gaussians_on_skewed_cell_match_analytic_fourier_sum() {
    // Periodic sum of two displaced opposite-charge Gaussians on a non-orthogonal skewed cell:
    //   delta_n(r) = sum_L [ g_{a1}(r - R1 - L) - g_{a2}(r - R2 - L) ]
    // Compare FFT Poisson potential and Hartree energy against the exact analytic reciprocal sum
    //   V_H(r) = (4 pi / Omega) sum_{G != 0} (1/G^2) [ exp(-G^2/(4 a1)) cos(G.(r - R1))
    //                                                - exp(-G^2/(4 a2)) cos(G.(r - R2)) ].
    let lattice = [[9.0, 1.5, -0.5], [0.8, 8.5, 1.2], [-0.4, 0.9, 9.5]];
    let r1 = [1.2, -0.7, 0.9];
    let r2 = [-1.5, 1.1, -0.6];
    let s = Structure::new(
        lattice,
        vec![r1, r2],
        vec![SpeciesId::new(0), SpeciesId::new(0)],
        vec![[0.5, 0.5], [0.5, 0.5]],
    )
    .unwrap();
    let divs = [24, 24, 24];
    let spec = Arc::new(GridSpec::from_divisions(&s, divs, None).unwrap());
    let part = Arc::new(GridPartition::new(divs, 1).unwrap());

    let a1 = 0.65;
    let a2 = 0.55;
    let pref1 = (a1 / PI).powf(1.5);
    let pref2 = (a2 / PI).powf(1.5);

    // Sum periodic images L = l0 a0 + l1 a1 + l2 a2 for l_d in -2..=2.
    let mut dn_data = vec![0.0f64; spec.n_points()];
    for (off, gidx) in part.local_indices(0).enumerate() {
        let r = spec.position_of(gidx);
        let mut val = 0.0;
        for l0 in -2isize..=2 {
            for l1 in -2isize..=2 {
                for l2 in -2isize..=2 {
                    let shift = [
                        l0 as f64 * lattice[0][0]
                            + l1 as f64 * lattice[1][0]
                            + l2 as f64 * lattice[2][0],
                        l0 as f64 * lattice[0][1]
                            + l1 as f64 * lattice[1][1]
                            + l2 as f64 * lattice[2][1],
                        l0 as f64 * lattice[0][2]
                            + l1 as f64 * lattice[1][2]
                            + l2 as f64 * lattice[2][2],
                    ];
                    let d1 = [
                        r[0] - r1[0] - shift[0],
                        r[1] - r1[1] - shift[1],
                        r[2] - r1[2] - shift[2],
                    ];
                    let d2 = [
                        r[0] - r2[0] - shift[0],
                        r[1] - r2[1] - shift[1],
                        r[2] - r2[2] - shift[2],
                    ];
                    let d1_sq = d1[0] * d1[0] + d1[1] * d1[1] + d1[2] * d1[2];
                    let d2_sq = d2[0] * d2[0] + d2[1] * d2[1] + d2[2] * d2[2];
                    val += pref1 * (-a1 * d1_sq).exp() - pref2 * (-a2 * d2_sq).exp();
                }
            }
        }
        dn_data[off] = val;
    }

    let dn = RealField::from_data(Arc::clone(&spec), Arc::clone(&part), 0, 1, dn_data).unwrap();
    let mut solver = LocalPoissonSolver::new(Arc::clone(&spec), PoissonConfig::default()).unwrap();
    let sol = solver.solve(&SelfComm, &dn).unwrap();

    // Analytic Fourier sum on a shell of integer k in -10..=10 (exp(-G^2/(4*a)) < 1e-13 outside).
    let b = *spec.reciprocal_lattice();
    let vol = spec.volume();
    let mut g_terms = Vec::new();
    let mut analytic_energy = 0.0f64;
    for k0 in -10isize..=10 {
        for k1 in -10isize..=10 {
            for k2 in -10isize..=10 {
                if k0 == 0 && k1 == 0 && k2 == 0 {
                    continue;
                }
                let g = [
                    k0 as f64 * b[0][0] + k1 as f64 * b[1][0] + k2 as f64 * b[2][0],
                    k0 as f64 * b[0][1] + k1 as f64 * b[1][1] + k2 as f64 * b[2][1],
                    k0 as f64 * b[0][2] + k1 as f64 * b[1][2] + k2 as f64 * b[2][2],
                ];
                let g2 = g[0] * g[0] + g[1] * g[1] + g[2] * g[2];
                let e1 = (-g2 / (4.0 * a1)).exp();
                let e2 = (-g2 / (4.0 * a2)).exp();
                if e1 < 1e-16 && e2 < 1e-16 {
                    continue;
                }
                let gr1 = g[0] * r1[0] + g[1] * r1[1] + g[2] * r1[2];
                let gr2 = g[0] * r2[0] + g[1] * r2[1] + g[2] * r2[2];
                // |rho~(G)|^2 = (1/Omega^2) * (e1^2 + e2^2 - 2 e1 e2 cos(G.(r1 - r2)))
                let rho2 = (e1 * e1 + e2 * e2 - 2.0 * e1 * e2 * (gr1 - gr2).cos()) / (vol * vol);
                analytic_energy += 0.5 * vol * (4.0 * PI / g2) * rho2;
                g_terms.push((g, 4.0 * PI / (vol * g2), e1, e2, gr1, gr2));
            }
        }
    }

    // Spot-check 20 deterministic grid points spread across the cell.
    let vh = sol.potential.spin_slice(Spin::new(0));
    let step = spec.n_points() / 20;
    let mut max_v_err = 0.0f64;
    for sample in 0..20 {
        let off = sample * step;
        let gidx = part.global_index_of_local(0, off);
        let r = spec.position_of(gidx);
        let mut expected = 0.0;
        for &(g, coeff, e1, e2, gr1, gr2) in &g_terms {
            let gr = g[0] * r[0] + g[1] * r[1] + g[2] * r[2];
            expected += coeff * (e1 * (gr - gr1).cos() - e2 * (gr - gr2).cos());
        }
        let err = (vh[off] - expected).abs();
        assert!(err.is_finite());
        if err > max_v_err {
            max_v_err = err;
        }
    }

    let e_err = (sol.energy - analytic_energy).abs();
    eprintln!(
        "Skewed periodic Gaussian pair: max|dV|={max_v_err:.3e}, |dE|={e_err:.3e} \
         (got {:.12}, analytic {analytic_energy:.12})",
        sol.energy
    );
    assert!(max_v_err < 1e-8, "max|dV| = {max_v_err:.3e}");
    assert!(e_err < 1e-8, "|dE| = {e_err:.3e}");
}

#[test]
fn grid_origin_translation_invariance_of_hartree_energy() {
    // grid-poisson-xc.md §7: shifting all atoms and grid origin by the same vector leaves E_{dH}
    // invariant to rounding error.
    let lattice = [[10.0, 0.5, 0.0], [0.0, 9.5, 0.3], [0.2, 0.0, 10.5]];
    let shift = [1.37, -2.41, 0.89];
    let pos0 = vec![[0.2, 0.3, -0.4], [-0.5, 0.7, 0.6]];
    let pos1: Vec<[f64; 3]> = pos0
        .iter()
        .map(|p| [p[0] + shift[0], p[1] + shift[1], p[2] + shift[2]])
        .collect();
    let divs = [16, 15, 18];

    let build_and_solve = |positions: Vec<[f64; 3]>, fixed_origin: Option<[f64; 3]>| -> f64 {
        let s = Structure::new(
            lattice,
            positions.clone(),
            vec![SpeciesId::new(0), SpeciesId::new(0)],
            vec![[0.5, 0.5], [0.5, 0.5]],
        )
        .unwrap();
        let spec = Arc::new(GridSpec::from_divisions(&s, divs, fixed_origin).unwrap());
        let part = Arc::new(GridPartition::new(divs, 1).unwrap());
        let mut dn_data = Vec::with_capacity(spec.n_points());
        for gidx in part.local_indices(0) {
            let r = spec.position_of(gidx);
            let d0 = [
                r[0] - positions[0][0],
                r[1] - positions[0][1],
                r[2] - positions[0][2],
            ];
            let d1 = [
                r[0] - positions[1][0],
                r[1] - positions[1][1],
                r[2] - positions[1][2],
            ];
            let r0_sq = d0[0] * d0[0] + d0[1] * d0[1] + d0[2] * d0[2];
            let r1_sq = d1[0] * d1[0] + d1[1] * d1[1] + d1[2] * d1[2];
            dn_data.push((-1.2 * r0_sq).exp() - (-0.9 * r1_sq).exp());
        }
        let dn = RealField::from_data(Arc::clone(&spec), part, 0, 1, dn_data).unwrap();
        let mut solver = LocalPoissonSolver::new(spec, PoissonConfig::default()).unwrap();
        solver.solve(&SelfComm, &dn).unwrap().energy
    };

    // Default origin shifts automatically with atom centroid.
    let e_def_0 = build_and_solve(pos0.clone(), None);
    let e_def_1 = build_and_solve(pos1.clone(), None);
    assert!(
        (e_def_0 - e_def_1).abs() < 1e-13,
        "default origin translation diff = {:.3e}",
        (e_def_0 - e_def_1).abs()
    );

    // Explicit fixed origin shifted by the same vector.
    let o0 = [-4.0, -3.5, -5.0];
    let o1 = [o0[0] + shift[0], o0[1] + shift[1], o0[2] + shift[2]];
    let e_fix_0 = build_and_solve(pos0, Some(o0));
    let e_fix_1 = build_and_solve(pos1, Some(o1));
    assert!(
        (e_fix_0 - e_fix_1).abs() < 1e-13,
        "fixed origin translation diff = {:.3e}",
        (e_fix_0 - e_fix_1).abs()
    );
}
