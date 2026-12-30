use std::f64::consts::PI;
use std::path::PathBuf;
use std::sync::Arc;

use sphaira_atomdata::{InnerBehavior, LogGrid, RadialTable, SpeciesData, real_ylm};
use sphaira_comm::{Comm, SelfComm, SimComm, SpeciesId, Spin};
use sphaira_structure::{AtomPartition, OrbitalLayout, PairGraph, Structure};

use crate::constants::{ConstantFields, PccOpenCore, SpeciesGridTables};
use crate::error::GridError;
use crate::field::RealField;
use crate::partition::GridPartition;
use crate::plans::SpherePlan;
use crate::spec::GridSpec;
use crate::spheres::AtomSpheres;
use crate::test_util::max_finite_residual;
use crate::xc::{
    AtomicXcQuadrature, DEFAULT_LEBEDEV_POINTS, LebedevRule, SUPPORTED_LEBEDEV_ORDERS,
    XcFunctional, ZetaClampRule, compute_atomic_xc_correction, compute_atomic_xc_grid_term,
    compute_atomic_xc_quadrature_term, compute_u_h1, compute_u_xc, compute_xc_grid, eval_lda_ca_pz,
};

fn double_factorial_odd(k: usize) -> f64 {
    let mut acc = 1.0f64;
    let mut m = 1usize;
    while m <= k {
        acc *= m as f64;
        m += 2;
    }
    acc
}

/// Exact integral `∫_{S^2} x^{2a} y^{2b} z^{2c} dΩ = 4π (2a-1)!! (2b-1)!! (2c-1)!! / (2a+2b+2c+1)!!`.
fn exact_sphere_even_monomial(a: usize, b: usize, c: usize) -> f64 {
    let den = double_factorial_odd(2 * (a + b + c) + 1);
    let num_a = if a == 0 {
        1.0
    } else {
        double_factorial_odd(2 * a - 1)
    };
    let num_b = if b == 0 {
        1.0
    } else {
        double_factorial_odd(2 * b - 1)
    };
    let num_c = if c == 0 {
        1.0
    } else {
        double_factorial_odd(2 * c - 1)
    };
    4.0 * PI * num_a * num_b * num_c / den
}

/// Compensated (Neumaier) sum: the larger Lebedev rules have enough positive weights that a naive
/// `f64` sum drifts by more than the `1e-13` weight-sum tolerance.
fn accurate_sum(values: impl IntoIterator<Item = f64>) -> f64 {
    let mut sum = 0.0;
    let mut compensation = 0.0;
    for value in values {
        let next = sum + value;
        if sum.abs() >= value.abs() {
            compensation += (sum - next) + value;
        } else {
            compensation += (value - next) + sum;
        }
        sum = next;
    }
    sum + compensation
}

#[test]
fn lebedev_rules_are_exact_up_to_declared_algebraic_degree() {
    for &n_pts in SUPPORTED_LEBEDEV_ORDERS {
        let rule = LebedevRule::new(n_pts).unwrap();
        assert_eq!(rule.len(), n_pts);
        assert!(!rule.is_empty());

        // Unit norm and positive weights summing to 4π.
        let w_sum = accurate_sum(rule.weights().iter().copied());
        assert!(
            (w_sum - 4.0 * PI).abs() < 1e-13,
            "N={n_pts}: weight sum residual {:.3e}",
            w_sum - 4.0 * PI
        );
        for (&u, &w) in rule.points().iter().zip(rule.weights()) {
            let norm2 = u[0] * u[0] + u[1] * u[1] + u[2] * u[2];
            assert!(
                (norm2 - 1.0).abs() < 1e-14,
                "N={n_pts}: non-unit vector norm2={norm2}"
            );
            assert!(w > 0.0, "N={n_pts}: non-positive weight {w}");
        }

        // Exact integration of even monomials x^{2a} y^{2b} z^{2c} up to degree L.
        // Check all triples at maximum degree (2(a+b+c) == 2*half_deg) plus lower-degree axes/mixes.
        let deg = rule.algebraic_degree();
        let half_deg = deg / 2;
        let residual = |a: usize, b: usize, c: usize| {
            let exact = exact_sphere_even_monomial(a, b, c);
            let got: f64 = rule
                .points()
                .iter()
                .zip(rule.weights())
                .map(|(u, &w)| {
                    w * u[0].powi((2 * a) as i32)
                        * u[1].powi((2 * b) as i32)
                        * u[2].powi((2 * c) as i32)
                })
                .sum();
            (got - exact).abs()
        };
        let worst = max_finite_residual((0..=half_deg).flat_map(|a| {
            (0..=(half_deg - a)).flat_map(move |b| {
                let c = half_deg - a - b;
                // Maximal-degree boundary 2(a+b+c) = L - 1 (even) and interior sample.
                [Some(c), (c > 0).then_some(c / 2)]
                    .into_iter()
                    .flatten()
                    .map(move |c| residual(a, b, c))
            })
        }));
        assert!(
            worst < 1e-13,
            "Lebedev N={n_pts} (deg={deg}) max monomial error {worst:.3e}"
        );

        // The monomial check above is ill-conditioned at high degree (many exact monomial
        // values are below its absolute tolerance), so it cannot detect an overstated degree.
        // The Legendre projection `Σ_a w_a P_l(u·u_a) / 4π` is zero for `1 <= l <= L` and
        // non-zero at `l = L + 1`; the recurrence keeps it well-conditioned.
        for raw_u in [
            [0.31f64, 0.52, 0.79],
            [-0.62, 0.17, 0.765],
            [0.13, -0.87, 0.474],
            [-0.41, -0.28, 0.868],
        ] {
            let norm = (raw_u[0] * raw_u[0] + raw_u[1] * raw_u[1] + raw_u[2] * raw_u[2]).sqrt();
            let u = [raw_u[0] / norm, raw_u[1] / norm, raw_u[2] / norm];
            let t: Vec<f64> = rule
                .points()
                .iter()
                .map(|p| u[0] * p[0] + u[1] * p[1] + u[2] * p[2])
                .collect();
            let mut p_prev = vec![1.0; t.len()];
            let mut p_curr = t.clone();
            let max_l = deg + 1;
            let mut projection = vec![0.0; max_l + 1];
            for (l, slot) in projection.iter_mut().enumerate().skip(1) {
                *slot = accurate_sum(rule.weights().iter().zip(&p_curr).map(|(&w, &p)| w * p))
                    / (4.0 * PI);
                let next: Vec<f64> = t
                    .iter()
                    .enumerate()
                    .map(|(i, &ti)| {
                        (((2 * l + 1) as f64) * ti * p_curr[i] - (l as f64) * p_prev[i])
                            / ((l + 1) as f64)
                    })
                    .collect();
                p_prev = p_curr;
                p_curr = next;
            }
            for (offset, &value) in projection[1..=deg].iter().enumerate() {
                let l = offset + 1;
                assert!(
                    value.abs() < 1e-12,
                    "Lebedev N={n_pts} (deg={deg}) Legendre l={l} residual {value:.3e}"
                );
            }
            assert!(
                projection[deg + 1].abs() > 1e-4,
                "Lebedev N={n_pts} (deg={deg}) Legendre l={} is unexpectedly exact ({:.3e})",
                deg + 1,
                projection[deg + 1]
            );
        }
    }

    // Verify spherical harmonic orthonormality on the default 590-point rule up to l = 6.
    let leb590 = LebedevRule::new(DEFAULT_LEBEDEV_POINTS).unwrap();
    let lmax = 6usize;
    let ylms: Vec<Vec<f64>> = leb590
        .points()
        .iter()
        .map(|&u| (0..=lmax).flat_map(|l| real_ylm(l, u)).collect())
        .collect();
    let n_ylm = (lmax + 1) * (lmax + 1);
    let ortho_residual = |a: usize, b: usize| {
        let s: f64 = leb590
            .weights()
            .iter()
            .zip(&ylms)
            .map(|(&w, v)| w * v[a] * v[b])
            .sum();
        let expect = if a == b { 1.0 } else { 0.0 };
        (s - expect).abs()
    };
    let worst_ortho =
        max_finite_residual((0..n_ylm).flat_map(|a| (0..=a).map(move |b| ortho_residual(a, b))));
    assert!(
        worst_ortho < 1e-13,
        "Lebedev-590 Y_lm orthonormality error {worst_ortho:.3e}"
    );
    assert!(LebedevRule::new(42).is_err());
}

fn gaussian_species_table(
    rc: f64,
    alpha_val: f64,
    z_val: f64,
    pcc_spec: Option<(f64, f64)>,
) -> SpeciesGridTables {
    let n_grid = 4000usize;
    let x_min = -12.0;
    let dx = (rc.ln() - x_min) / ((n_grid - 1) as f64);
    let grid = LogGrid::new(x_min, dx, n_grid).unwrap();
    let norm_val = z_val * (alpha_val / PI).powf(1.5);
    let val_vals: Vec<f64> = (0..grid.len())
        .map(|i| {
            let r = grid.r(i);
            norm_val * (-alpha_val * r * r).exp()
        })
        .collect();
    let na_tab = RadialTable::new(grid, val_vals, InnerBehavior::Constant)
        .unwrap()
        .with_cutoff(rc);

    let pcc_tab = pcc_spec.map(|(alpha_pcc, q_pcc)| {
        let norm_pcc = q_pcc * (alpha_pcc / PI).powf(1.5);
        let pcc_vals: Vec<f64> = (0..grid.len())
            .map(|i| {
                let r = grid.r(i);
                norm_pcc * (-alpha_pcc * r * r).exp()
            })
            .collect();
        RadialTable::new(grid, pcc_vals, InnerBehavior::Constant)
            .unwrap()
            .with_cutoff(rc)
    });

    SpeciesGridTables::from_tables(z_val, rc, Some(na_tab), pcc_tab, None).unwrap()
}

#[test]
fn atomic_xc_quadrature_uses_table_cutoffs_for_neighbor_coverage() {
    let lattice = [[8.0, 0.0, 0.0], [0.0, 8.0, 0.0], [0.0, 0.0, 8.0]];
    let structure = Structure::new(
        lattice,
        vec![[0.0; 3], [1.5, 0.0, 0.0]],
        vec![SpeciesId::new(0); 2],
        vec![[1.0, 1.0]; 2],
    )
    .unwrap();
    let undersized = PairGraph::from_atom_cutoffs(&structure, &[0.5; 2]).unwrap();
    let full = PairGraph::from_atom_cutoffs(&structure, &[1.0; 2]).unwrap();
    assert_eq!(undersized.n_pairs(), 2);
    assert_eq!(full.n_pairs(), 4);
    let layout = OrbitalLayout::from_counts(vec![1; 2]);
    let partition = AtomPartition::new(&structure, &layout, &undersized, 1).unwrap();
    let tables = [gaussian_species_table(1.0, 1.0, 1.0, None)];
    let evaluate = |graph| {
        compute_atomic_xc_quadrature_term(
            &SelfComm,
            &structure,
            graph,
            &partition,
            &tables,
            AtomicXcQuadrature::default(),
        )
        .unwrap()
    };
    let expected = evaluate(&full);
    assert!(expected.is_finite() && expected < 0.0);
    assert_eq!(evaluate(&undersized), expected);
}

/// Verifies that for a single isolated atom with PCC, `compute_atomic_xc_quadrature_term`
/// reproduces the exact 1D radial integral `4π ∫_0^{r_c} r^2 (n^a + n^pcc) ε^CA(n^a + n^pcc) dr`
/// (confirming PCC enters BOTH as weight and inside `ε^CA`, `energy-force.md`).
#[test]
fn atomic_xc_quadrature_single_atom_matches_radial_integral_and_includes_pcc() {
    let rc = 4.0;
    let alpha_v = 1.2;
    let z_v = 2.0;
    let alpha_pcc = 2.5;
    let q_pcc = 0.6;
    let table = gaussian_species_table(rc, alpha_v, z_v, Some((alpha_pcc, q_pcc)));

    let lattice = [[20.0, 0.0, 0.0], [0.0, 20.0, 0.0], [0.0, 0.0, 20.0]];
    let s = Structure::new(
        lattice,
        vec![[10.0, 10.0, 10.0]],
        vec![SpeciesId::new(0)],
        vec![[1.0, 1.0]],
    )
    .unwrap();
    let graph = PairGraph::from_atom_cutoffs(&s, &[rc]).unwrap();
    let layout = OrbitalLayout::from_counts(vec![1]);
    let apart = AtomPartition::new(&s, &layout, &graph, 1).unwrap();

    let got = compute_atomic_xc_quadrature_term(
        &SelfComm,
        &s,
        &graph,
        &apart,
        std::slice::from_ref(&table),
        AtomicXcQuadrature::default(),
    )
    .unwrap();

    // 1. Exact agreement (< 1e-14) with direct 150-point GL radial quadrature of table values.
    let rule150 = tsci_specials::roots_legendre(150).unwrap();
    let half = 0.5 * rc;
    let mut ref_150 = 0.0f64;
    for (&t, &w) in rule150.nodes().iter().zip(rule150.weights()) {
        let r = half * (1.0 + t);
        let n_hat = table.eval_atomic_density(r) + table.eval_pcc_density(r);
        let eps = eval_lda_ca_pz(n_hat).eps_xc;
        ref_150 += 4.0 * PI * half * w * r * r * n_hat * eps;
    }
    assert!(
        (got - ref_150).abs() < 1e-13,
        "single-atom E_xc^(0) vs 150-pt radial GL: got={got:.12} ref150={ref_150:.12}"
    );

    // 2. Agreement against independent 300-point analytic GL radial integral (PZ81 has a C^1
    // branch transition at r_s = 1 inside this Gaussian peak, so O(N^-3) ~ 3e-7).
    let rule300 = tsci_specials::roots_legendre(300).unwrap();
    let norm_v = z_v * (alpha_v / PI).powf(1.5);
    let norm_p = q_pcc * (alpha_pcc / PI).powf(1.5);
    let mut ref_both = 0.0f64;
    let mut ref_without_pcc_weight = 0.0f64;
    for (&t, &w) in rule300.nodes().iter().zip(rule300.weights()) {
        let r = half * (1.0 + t);
        let na = norm_v * (-alpha_v * r * r).exp();
        let npcc = norm_p * (-alpha_pcc * r * r).exp();
        let n_hat = na + npcc;
        let eps = eval_lda_ca_pz(n_hat).eps_xc;
        let jac = 4.0 * PI * half * w * r * r;
        ref_both += jac * n_hat * eps;
        ref_without_pcc_weight += jac * na * eps;
    }

    let err = (got - ref_both).abs();
    assert!(
        err < 1e-6,
        "single-atom E_xc^(0) mismatch: got={got:.12} ref={ref_both:.12} err={err:.3e}"
    );
    // Sanity: confirms n^pcc is unmistakably included as weight (not just inside eps_xc).
    assert!((got - ref_without_pcc_weight).abs() > 0.1);

    // 3. Smooth single-branch Gaussian (peak n < 0.2387 => r_s > 1 everywhere): agrees with
    // 300-point analytic GL to < 1e-10.
    let smooth_table = gaussian_species_table(rc, 0.5, 0.4, Some((0.8, 0.1)));
    let got_smooth = compute_atomic_xc_quadrature_term(
        &SelfComm,
        &s,
        &graph,
        &apart,
        std::slice::from_ref(&smooth_table),
        AtomicXcQuadrature::default(),
    )
    .unwrap();
    let nv_s = 0.4 * (0.5 / PI).powf(1.5);
    let np_s = 0.1 * (0.8 / PI).powf(1.5);
    let mut ref_smooth = 0.0f64;
    for (&t, &w) in rule300.nodes().iter().zip(rule300.weights()) {
        let r = half * (1.0 + t);
        let n_hat = nv_s * (-0.5 * r * r).exp() + np_s * (-0.8 * r * r).exp();
        ref_smooth += 4.0 * PI * half * w * r * r * n_hat * eval_lda_ca_pz(n_hat).eps_xc;
    }
    assert!(
        (got_smooth - ref_smooth).abs() < 1e-10,
        "smooth single-branch E_xc^(0) mismatch: got={got_smooth:.12} ref={ref_smooth:.12} err={:.3e}",
        (got_smooth - ref_smooth).abs()
    );
}

/// Tests overlapping two-atom `ΔE_xc^(0)` with PCC:
/// 1. When `n = n^a`, adding `ΔE_xc^(0)` cancels the grid egg-box error completely under a
///    fractional grid shift!
/// 2. Collinear open-core PCC (`n_spin == 2`, `PccOpenCore::Up`) produces the exact same
///    `grid_energy` as balanced unpolarized PCC (`n_spin == 1`).
/// 3. Bitwise repeatability and rank-count independence across `P = 1, 2, 3, 5` (with empty ranks).
#[test]
fn atomic_xc_correction_two_atoms_cancels_egg_box_and_is_rank_independent() {
    let rc = 3.2;
    let table = gaussian_species_table(rc, 1.1, 2.0, Some((2.2, 0.5)));
    let tables = vec![table];
    let lattice = [[12.0, 0.0, 0.0], [0.0, 12.0, 0.0], [0.0, 0.0, 12.0]];
    let divs = [16, 16, 16];

    let build_and_eval = |shift: [f64; 3], n_spin: usize, oc: PccOpenCore| {
        let s = Structure::new(
            lattice,
            vec![
                [4.8 + shift[0], 6.0 + shift[1], 6.0 + shift[2]],
                [7.2 + shift[0], 6.0 + shift[1], 6.0 + shift[2]],
            ],
            vec![SpeciesId::new(0), SpeciesId::new(0)],
            vec![[1.0, 1.0], [1.0, 1.0]],
        )
        .unwrap();
        let spec = Arc::new(GridSpec::from_divisions(&s, divs, Some([0.0; 3])).unwrap());
        let gpart = Arc::new(GridPartition::new(divs, 1).unwrap());
        let graph = PairGraph::from_atom_cutoffs(&s, &[rc, rc]).unwrap();
        let layout = OrbitalLayout::from_counts(vec![1, 1]);
        let apart = Arc::new(AtomPartition::new(&s, &layout, &graph, 1).unwrap());
        let spheres =
            AtomSpheres::from_cutoffs(Arc::clone(&spec), &s, &[rc, rc], Arc::clone(&apart), 0)
                .unwrap();
        let plan = SpherePlan::build(&SelfComm, Arc::clone(&gpart), &spheres).unwrap();
        let consts = ConstantFields::build(
            &SelfComm,
            &s,
            &tables,
            &[oc],
            &spheres,
            &plan,
            n_spin,
            false,
        )
        .unwrap();
        let corr = compute_atomic_xc_correction(
            &SelfComm,
            &s,
            &graph,
            &apart,
            &tables,
            &consts.atomic_density,
            &consts.pcc_density,
            AtomicXcQuadrature {
                n_radial: 64,
                n_lebedev: 194,
            },
        )
        .unwrap();
        // Evaluate LDA XC on n = n^init (= n^a since N_up + N_dn = Z_v).
        let xc = compute_xc_grid(
            &SelfComm,
            if n_spin == 1 {
                XcFunctional::LdaCaPz
            } else {
                XcFunctional::LsdaCaPz
            },
            &consts.initial_density,
            &consts.pcc_density,
            None,
            ZetaClampRule::default(),
        )
        .unwrap();
        (
            corr,
            xc.grid_energy.total,
            xc.grid_energy.with_correction(Some(&corr)).total,
        )
    };

    let (corr_0, raw_0, fixed_0) = build_and_eval([0.0, 0.0, 0.0], 1, PccOpenCore::Balanced);
    let (corr_s, raw_s, fixed_s) = build_and_eval([0.28, 0.17, 0.33], 1, PccOpenCore::Balanced);

    // Coarse 16^3 grid exhibits visible egg-box shift in raw grid energy, while corrected energy
    // equals E_xc^(0) identically (translation-invariant to machine precision).
    let raw_egg_box = (raw_s - raw_0).abs();
    let fixed_egg_box = (fixed_s - fixed_0).abs();
    assert!(
        raw_egg_box > 1e-5,
        "expected measurable coarse-grid egg-box, got {raw_egg_box:.3e}"
    );
    assert!(
        fixed_egg_box < 1e-12,
        "corrected egg-box should vanish for n = n^a, got {fixed_egg_box:.3e}"
    );
    assert!((corr_0.atomic_energy - corr_s.atomic_energy).abs() < 1e-13);

    // Collinear open-core PCC (n_spin = 2, PccOpenCore::Up) gives identical grid_energy.
    let (corr_oc, _, _) = build_and_eval([0.0, 0.0, 0.0], 2, PccOpenCore::Up);
    assert!(
        (corr_oc.grid_energy - corr_0.grid_energy).abs() < 1e-13,
        "open-core PCC grid_energy mismatch: {} vs {}",
        corr_oc.grid_energy,
        corr_0.grid_energy
    );

    // Rank-count independence and bitwise repeatability for P = 1, 2, 3, 5 (empty atom ranks for P >= 3!).
    let s = Structure::new(
        lattice,
        vec![[4.8, 6.0, 6.0], [7.2, 6.0, 6.0]],
        vec![SpeciesId::new(0), SpeciesId::new(0)],
        vec![[1.0, 1.0], [1.0, 1.0]],
    )
    .unwrap();
    let spec = Arc::new(GridSpec::from_divisions(&s, divs, Some([0.0; 3])).unwrap());
    let graph = Arc::new(PairGraph::from_atom_cutoffs(&s, &[rc, rc]).unwrap());
    let quad = AtomicXcQuadrature {
        n_radial: 64,
        n_lebedev: 194,
    };

    for &p in &[1usize, 2, 3, 5] {
        let run = || {
            let s_c = s.clone();
            let spec_c = Arc::clone(&spec);
            let graph_c = Arc::clone(&graph);
            let tables_c = tables.clone();
            SimComm::run(p, move |comm| {
                let r = comm.rank();
                let gpart = Arc::new(GridPartition::new(divs, p).unwrap());
                let layout = OrbitalLayout::from_counts(vec![1, 1]);
                let apart = Arc::new(AtomPartition::new(&s_c, &layout, &graph_c, p).unwrap());
                let spheres = AtomSpheres::from_cutoffs(
                    Arc::clone(&spec_c),
                    &s_c,
                    &[rc, rc],
                    Arc::clone(&apart),
                    r,
                )
                .unwrap();
                let plan = SpherePlan::build(comm, Arc::clone(&gpart), &spheres).unwrap();
                let consts = ConstantFields::build(
                    comm,
                    &s_c,
                    &tables_c,
                    &[PccOpenCore::Balanced],
                    &spheres,
                    &plan,
                    1,
                    false,
                )
                .unwrap();
                compute_atomic_xc_correction(
                    comm,
                    &s_c,
                    &graph_c,
                    &apart,
                    &tables_c,
                    &consts.atomic_density,
                    &consts.pcc_density,
                    quad,
                )
                .unwrap()
            })
        };
        let a = run();
        let b = run();
        for r in 0..p {
            assert_eq!(a[r].atomic_energy.to_bits(), b[r].atomic_energy.to_bits());
            assert_eq!(a[r].grid_energy.to_bits(), b[r].grid_energy.to_bits());
            assert_eq!(a[r].delta_e_xc0.to_bits(), b[r].delta_e_xc0.to_bits());
            assert!((a[r].atomic_energy - corr_0.atomic_energy).abs() < 1e-13);
            assert!((a[r].grid_energy - corr_0.grid_energy).abs() < 1e-13);
            assert!((a[r].delta_e_xc0 - corr_0.delta_e_xc0).abs() < 1e-13);
        }
    }
}

#[test]
fn same_partition_different_origin_returns_grid_mismatch() {
    assert_xc_grid_mismatch(4.0, [0.5, 0.0, 0.0]);
}

#[test]
fn same_partition_different_step_vector_returns_grid_mismatch() {
    assert_xc_grid_mismatch(5.0, [0.0; 3]);
}

fn assert_xc_grid_mismatch(other_x: f64, other_origin: [f64; 3]) {
    let divisions = [4, 4, 4];
    let partition = Arc::new(GridPartition::new(divisions, 1).unwrap());
    let field = |x, origin| {
        let structure = Structure::new(
            [[x, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
            vec![[0.0; 3]],
            vec![SpeciesId::new(0)],
            vec![[0.5, 0.5]],
        )
        .unwrap();
        let spec = Arc::new(GridSpec::from_divisions(&structure, divisions, Some(origin)).unwrap());
        RealField::zeros(spec, Arc::clone(&partition), 0, 1).unwrap()
    };
    let density = field(4.0, [0.0; 3]);
    let pcc = field(other_x, other_origin);
    assert!(matches!(
        compute_u_xc(&SelfComm, &density, &pcc, &density, None),
        Err(GridError::GridMismatch { .. })
    ));
    assert!(matches!(
        compute_atomic_xc_grid_term(&SelfComm, &density, &pcc),
        Err(GridError::GridMismatch { .. })
    ));
}

#[test]
fn grid_energies_uh1_and_uxc_match_analytic_values_across_ranks() {
    let lattice = [[4.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 6.0]];
    let s = Structure::new(
        lattice,
        vec![[0.0, 0.0, 0.0]],
        vec![SpeciesId::new(0)],
        vec![[0.5, 0.5]],
    )
    .unwrap();
    let spec = Arc::new(GridSpec::from_divisions(&s, [4, 5, 6], Some([0.0; 3])).unwrap());
    let vol = spec.volume(); // 120 bohr^3

    // Constant fields: n_up = 0.3, n_dn = 0.2 (n = 0.5), n^a = 0.35, δV_H = 1.6,
    // pcc_up = 0.04, pcc_dn = 0.01, eps_xc = -0.5.
    let expected_uh1 = 0.5 * vol * (0.5 - 0.35) * 1.6;
    let expected_uxc0 = vol * (0.3 + 0.04) * (-0.5);
    let expected_uxc1 = vol * (0.2 + 0.01) * (-0.5);
    let corr = crate::xc::AtomicXcCorrection {
        atomic_energy: -1.25,
        grid_energy: -1.10,
        delta_e_xc0: -0.15,
    };

    for &p in &[1usize, 2, 3, 5] {
        let spec_c = Arc::clone(&spec);
        let res = SimComm::run(p, move |comm| {
            let r = comm.rank();
            let part = Arc::new(GridPartition::new(spec_c.divisions(), p).unwrap());

            let mut dens2 = RealField::zeros(Arc::clone(&spec_c), Arc::clone(&part), r, 2).unwrap();
            dens2.spin_slice_mut(Spin::new(0)).fill(0.3);
            dens2.spin_slice_mut(Spin::new(1)).fill(0.2);

            let mut na = RealField::zeros(Arc::clone(&spec_c), Arc::clone(&part), r, 1).unwrap();
            na.spin_slice_mut(Spin::new(0)).fill(0.35);

            let mut dvh = RealField::zeros(Arc::clone(&spec_c), Arc::clone(&part), r, 1).unwrap();
            dvh.spin_slice_mut(Spin::new(0)).fill(1.6);

            let mut pcc2 = RealField::zeros(Arc::clone(&spec_c), Arc::clone(&part), r, 2).unwrap();
            pcc2.spin_slice_mut(Spin::new(0)).fill(0.04);
            pcc2.spin_slice_mut(Spin::new(1)).fill(0.01);

            let mut eps = RealField::zeros(Arc::clone(&spec_c), Arc::clone(&part), r, 1).unwrap();
            eps.spin_slice_mut(Spin::new(0)).fill(-0.5);

            let uh1 = compute_u_h1(comm, &dens2, &na, &dvh).unwrap();
            let uxc_off = compute_u_xc(comm, &dens2, &pcc2, &eps, None).unwrap();
            let uxc_on = compute_u_xc(comm, &dens2, &pcc2, &eps, Some(&corr)).unwrap();

            // Also verify unpolarized (n_spin = 1): n_half = 0.25 => n = 0.5, pcc_half = 0.025.
            let mut dens1 = RealField::zeros(Arc::clone(&spec_c), Arc::clone(&part), r, 1).unwrap();
            dens1.spin_slice_mut(Spin::new(0)).fill(0.25);
            let mut pcc1 = RealField::zeros(Arc::clone(&spec_c), Arc::clone(&part), r, 1).unwrap();
            pcc1.spin_slice_mut(Spin::new(0)).fill(0.025);
            let uh1_unpol = compute_u_h1(comm, &dens1, &na, &dvh).unwrap();
            let uxc_unpol = compute_u_xc(comm, &dens1, &pcc1, &eps, Some(&corr)).unwrap();
            let grid_e0 = compute_atomic_xc_grid_term(comm, &na, &pcc1).unwrap();

            (uh1, uxc_off, uxc_on, uh1_unpol, uxc_unpol, grid_e0)
        });

        let expected_grid_e0 = vol * (0.35 + 0.05) * eval_lda_ca_pz(0.40).eps_xc;
        for (uh1, uxc_off, uxc_on, uh1_u, uxc_u, g0) in res {
            assert!((uh1 - expected_uh1).abs() < 1e-12);
            assert!((uh1_u - expected_uh1).abs() < 1e-12);
            assert!((uxc_off.u_xc0 - expected_uxc0).abs() < 1e-12);
            assert!((uxc_off.u_xc1 - expected_uxc1).abs() < 1e-12);
            assert!((uxc_off.total - (expected_uxc0 + expected_uxc1)).abs() < 1e-12);
            assert!((uxc_on.u_xc0 - (expected_uxc0 + 0.5 * corr.delta_e_xc0)).abs() < 1e-12);
            assert!((uxc_on.u_xc1 - (expected_uxc1 + 0.5 * corr.delta_e_xc0)).abs() < 1e-12);
            assert!(
                (uxc_u.total - (expected_uxc0 + expected_uxc1 + corr.delta_e_xc0)).abs() < 1e-12
            );
            assert!((g0 - expected_grid_e0).abs() < 1e-12);
        }
    }
}

/// Exercises the default 150-point GL × 590-point Lebedev atomic-density XC correction on real
/// `DFT_DATA19` H2 PAO/VPS tables, verifying convergence of `grid_energy -> atomic_energy` as the
/// grid energy cutoff increases.
#[test]
fn real_dft_data_h2_atomic_xc_correction_converges_with_cutoff() {
    let data_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join("data/DFT_DATA19");
    let species = SpeciesData::from_files(
        "H5.0-s2p1",
        false,
        &data_dir.join("PAO"),
        &data_dir.join("VPS/H_PBE19.vps"),
    )
    .unwrap();
    let sp_tab = SpeciesGridTables::from_species(&species).unwrap();
    let rc = sp_tab.cutoff_radius();

    let (structure, _) = GridSpec::for_cluster(
        vec![[-0.7, 0.0, 0.0], [0.7, 0.0, 0.0]],
        vec![SpeciesId::new(0), SpeciesId::new(0)],
        vec![[0.5, 0.5], [0.5, 0.5]],
        &[rc, rc],
        100.0,
        None,
    )
    .unwrap();
    let graph = PairGraph::from_atom_cutoffs(&structure, &[rc, rc]).unwrap();
    let layout = OrbitalLayout::from_counts(vec![1, 1]);
    let apart = Arc::new(AtomPartition::new(&structure, &layout, &graph, 1).unwrap());

    // Coarse vs finer cutoff on the same box: |ΔE_xc^(0)| shrinks as grid is refined.
    let eval_cutoff = |e_cut: f64| {
        let spec = Arc::new(GridSpec::from_energy_cutoff(&structure, e_cut, None).unwrap());
        let gpart = Arc::new(GridPartition::new(spec.divisions(), 1).unwrap());
        let spheres = AtomSpheres::from_cutoffs(
            Arc::clone(&spec),
            &structure,
            &[rc, rc],
            Arc::clone(&apart),
            0,
        )
        .unwrap();
        let plan = SpherePlan::build(&SelfComm, Arc::clone(&gpart), &spheres).unwrap();
        let consts = ConstantFields::build(
            &SelfComm,
            &structure,
            std::slice::from_ref(&sp_tab),
            &[PccOpenCore::Balanced],
            &spheres,
            &plan,
            1,
            false,
        )
        .unwrap();
        compute_atomic_xc_correction(
            &SelfComm,
            &structure,
            &graph,
            &apart,
            std::slice::from_ref(&sp_tab),
            &consts.atomic_density,
            &consts.pcc_density,
            AtomicXcQuadrature::default(),
        )
        .unwrap()
    };

    let c_coarse = eval_cutoff(40.0);
    let c_fine = eval_cutoff(100.0);
    // Atomic quadrature term depends only on structure/tables, so identical across cutoffs.
    assert!((c_coarse.atomic_energy - c_fine.atomic_energy).abs() < 1e-14);
    assert!(c_fine.atomic_energy < -0.4 && c_fine.atomic_energy > -1.0);
    assert!(
        c_fine.delta_e_xc0.abs() < c_coarse.delta_e_xc0.abs(),
        "grid energy should approach E_xc^(0) with higher cutoff: coarse={:.3e} fine={:.3e}",
        c_coarse.delta_e_xc0,
        c_fine.delta_e_xc0
    );
}
