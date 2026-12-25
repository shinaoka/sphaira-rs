use crate::{InnerBehavior, Interpolation, LogGrid, RadialTable};

fn gaussian_table(inner: InnerBehavior) -> RadialTable {
    let g = LogGrid::new(-7.5, 0.0186, 500).unwrap();
    let vals = (0..g.len()).map(|i| (-g.r(i).powi(2)).exp()).collect();
    RadialTable::new(g, vals, inner).unwrap()
}

#[test]
fn spline_reproduces_gaussian_and_derivative() {
    let t = gaussian_table(InnerBehavior::Constant);
    // Local 3-point piecewise cubic Hermite in `r` has O(h^3) value error and O(h^2) slope error
    // on non-uniform log grids (`dx = 0.0186`), avoiding global spline ringing at PAO/VPS cutoff
    // walls (`pao-basis.md`, "Values outside the grid"). The maxima are measured over
    // `r_min < r <= 3` (20k uniform radii); beyond `r = 3` the residuals have already dropped an
    // order of magnitude and keep decaying, so these are the domain maxima: `6.28e-7` value
    // (refined peak at `r = 1.9531`, nearest 20k lattice node `r = 1.9530`) and `1.83e-4` slope
    // at `r = 1.8397`. The thresholds are those maxima rounded up (1.6x), and the convergence
    // order itself is pinned by the refinement check below.
    let r_min = t.grid().r_min();
    let n_scan = 20_000;
    let (mut max_v, mut max_d, mut r_v, mut r_d) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for k in 1..=n_scan {
        let r = r_min + (3.0 - r_min) * k as f64 / n_scan as f64;
        let (v, d) = t.eval_with_derivative(r);
        let ev = (-r * r).exp();
        let ed = -2.0 * r * ev;
        if (v - ev).abs() > max_v {
            max_v = (v - ev).abs();
            r_v = r;
        }
        if (d - ed).abs() > max_d {
            max_d = (d - ed).abs();
            r_d = r;
        }
    }
    assert!(max_v < 1e-6, "value err {max_v:e} at r={r_v}");
    assert!(max_d < 3e-4, "slope err {max_d:e} at r={r_d}");
    // Halving `dx` reduces max value error by ~8x (O(h^3)) and max derivative error by ~4x (O(h^2)).
    let g_fine = LogGrid::new(-7.5, 0.0093, 1000).unwrap();
    let vals_fine = (0..g_fine.len())
        .map(|i| (-g_fine.r(i).powi(2)).exp())
        .collect();
    let t_fine = RadialTable::new(g_fine, vals_fine, InnerBehavior::Constant).unwrap();
    let (mut max_vc, mut max_vf, mut max_dc, mut max_df) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for m in 1..=200 {
        let r = 0.0125 * m as f64;
        let ev = (-r * r).exp();
        let ed = -2.0 * r * ev;
        let (vc, dc) = t.eval_with_derivative(r);
        let (vf, df) = t_fine.eval_with_derivative(r);
        max_vc = max_vc.max((vc - ev).abs());
        max_vf = max_vf.max((vf - ev).abs());
        max_dc = max_dc.max((dc - ed).abs());
        max_df = max_df.max((df - ed).abs());
    }
    assert!(
        max_vf < 0.2 * max_vc,
        "max_vf={max_vf:e} vs max_vc={max_vc:e}"
    );
    assert!(
        max_df < 0.3 * max_dc,
        "max_df={max_df:e} vs max_dc={max_dc:e}"
    );
}

#[test]
fn out_of_grid_rules() {
    let r_min = LogGrid::new(-7.5, 0.0186, 500).unwrap().r_min();
    let c = gaussian_table(InnerBehavior::Constant);
    assert_eq!(c.eval(0.5 * r_min), c.values()[0]);
    assert_eq!(c.eval(0.0), c.values()[0]);
    let z = gaussian_table(InnerBehavior::Zero);
    assert_eq!(z.eval(0.5 * r_min), 0.0);
    let l = gaussian_table(InnerBehavior::LinearFromFirstInterval);
    let v = l.eval(0.5 * r_min);
    assert!(v > 0.0 && (v - l.values()[0]).abs() < 1e-3);
    let last = c.grid().r_last();
    assert_eq!(c.eval(last * 1.000001), 0.0);
    assert!(c.eval(last) != 0.0 || c.values()[499] == 0.0);
    assert_eq!(c.clone().with_cutoff(1.0).eval(1.0), 0.0);
}

#[test]
fn grid_validation() {
    assert!(LogGrid::new(0.0, 0.0, 10).is_err());
    assert!(LogGrid::new(0.0, 0.1, 3).is_err());
    let xs = [0.0, 0.1, 0.2, 0.31];
    assert!(LogGrid::from_x_values(&xs).is_err());
    let xs = [0.0, 0.1, 0.2, 0.3];
    let rs: Vec<f64> = xs.iter().map(|x: &f64| x.exp()).collect();
    assert!(RadialTable::from_columns(&xs, &rs, vec![1.0; 4], InnerBehavior::Zero).is_ok());
    let mut bad = rs.clone();
    bad[2] *= 1.001;
    assert!(RadialTable::from_columns(&xs, &bad, vec![1.0; 4], InnerBehavior::Zero).is_err());
}

#[test]
fn trapezoid_integrals_and_combine() {
    let t = gaussian_table(InnerBehavior::Constant);
    // int 4 pi r^2 e^{-r^2} dr = pi^{3/2}
    let n = t.trapezoid_4pi_r2();
    // the trapezoid rule on the log grid has relative error ~6e-5 (the book quotes ~1e-4)
    let exact_n = std::f64::consts::PI.powf(1.5);
    assert!((n - exact_n).abs() < 2e-4 * exact_n);
    let sq = t.trapezoid_r2_product(&t).unwrap();
    // int r^2 e^{-2r^2} dr = sqrt(pi)/(4 * 2^{3/2})
    let exact = std::f64::consts::PI.sqrt() / (4.0 * 2f64.powf(1.5));
    assert!((sq - exact).abs() < 2e-4 * exact);
    let c = RadialTable::combine(2.0, &t, -1.0, &t).unwrap();
    assert!((c.eval(0.9) - t.eval(0.9)).abs() < 1e-14);
    let other = RadialTable::new(
        LogGrid::new(-7.0, 0.0186, 500).unwrap(),
        vec![0.0; 500],
        InnerBehavior::Zero,
    )
    .unwrap();
    assert!(t.trapezoid_r2_product(&other).is_err());
}

#[test]
fn cubic_in_r_reproduces_a_quadratic_including_the_first_interval() {
    // `neutral-atom.md` §1.5 (iii): parabola slopes are exact for a quadratic, and so is the
    // extrapolated second-interval cubic.
    let g = LogGrid::new(-2.0, 0.2, 12).unwrap();
    let f = |r: f64| 1.0 - 3.0 * r + 2.0 * r * r;
    let vals = (0..g.len()).map(|i| f(g.r(i))).collect();
    let t = RadialTable::new(g, vals, InnerBehavior::Constant).unwrap();
    for i in 0..g.len() - 1 {
        for frac in [0.0, 0.3, 0.7] {
            let r = g.r(i) + frac * (g.r(i + 1) - g.r(i));
            let (v, d) = t.eval_with_derivative(r);
            assert!((v - f(r)).abs() < 1e-12, "r={r}: {v}");
            assert!((d - (4.0 * r - 3.0)).abs() < 1e-11, "r={r}: {d}");
        }
    }
}

#[test]
fn even_quadratic_join_is_c1_at_r_min() {
    // First-interval extrapolation of the spline need not pass through `values[0]`
    // (`neutral-atom.md` §1.5 (iii)); the even quadratic must join it in value and slope.
    let grid = LogGrid::new(0.0, 2.0f64.ln(), 4).unwrap();
    let table =
        RadialTable::new(grid, vec![1.0, 0.0, 0.0, 0.0], InnerBehavior::EvenQuadratic).unwrap();
    let r_min = grid.r_min();
    let (v_min, d_min) = table.eval_with_derivative(r_min);
    let r_left = r_min * (1.0 - 1e-13);
    let (v_left, d_left) = table.eval_with_derivative(r_left);
    assert!(
        (v_min - v_left).abs() < 1e-12,
        "value jump at r_min: eval={v_min}, left={v_left}"
    );
    assert!(
        (d_min - d_left).abs() < 1e-12,
        "slope jump at r_min: eval={d_min}, left={d_left}"
    );
    assert!(
        (v_min - table.values()[0]).abs() > 1e-6,
        "case must not pass through values[0]"
    );
}

#[test]
fn cubic_in_ln_r_uses_central_differences_in_x() {
    // `neutral-atom.md` §1.5 (i): linear in `x = ln r` is exact everywhere (the one-sided end
    // slopes included); a quadratic in `x` has exact central slopes, so it is exact inside.
    let g = LogGrid::new(-2.0, 0.2, 12).unwrap();
    let table = |f: fn(f64) -> f64| {
        let vals = (0..g.len()).map(|i| f(g.x(i))).collect();
        RadialTable::new(g, vals, InnerBehavior::Constant)
            .unwrap()
            .with_interpolation(Interpolation::CubicInLnR)
    };
    let linear = table(|x| 1.0 + 2.0 * x);
    let quadratic = table(|x| x * x);
    for i in 0..g.len() - 1 {
        let x = g.x(i) + 0.3 * g.dx();
        let (v, d) = linear.eval_with_derivative(x.exp());
        assert!((v - (1.0 + 2.0 * x)).abs() < 1e-12);
        assert!((d - 2.0 / x.exp()).abs() < 1e-11);
        if i > 0 && i < g.len() - 2 {
            assert!((quadratic.eval(x.exp()) - x * x).abs() < 1e-12);
        }
    }
}
