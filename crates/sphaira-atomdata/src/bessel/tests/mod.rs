use std::f64::consts::PI;

use crate::{
    BesselParams, InnerBehavior, LogGrid, RadialTable, WaveNumberTable, radial_to_wavenumber,
    spherical_bessel_j,
};

/// Table of `r^l exp(-a r^2)` on a log grid.
fn gaussian(l: usize, a: f64) -> RadialTable {
    let g = LogGrid::new(-7.5, 0.0186, 500).unwrap();
    let v = (0..g.len())
        .map(|i| g.r(i).powi(l as i32) * (-a * g.r(i).powi(2)).exp())
        .collect();
    RadialTable::new(g, v, InnerBehavior::pao(l)).unwrap()
}

/// int r^{l+2} j_l(kr) e^{-a r^2} dr = sqrt(pi) k^l / (2^{l+2} a^{l+3/2}) e^{-k^2/(4a)}.
fn analytic(l: usize, a: f64, k: f64) -> f64 {
    PI.sqrt() * k.powi(l as i32) / (2f64.powi(l as i32 + 2) * a.powf(l as f64 + 1.5))
        * (-k * k / (4.0 * a)).exp()
}

fn params() -> BesselParams {
    BesselParams {
        energy_cutoff_ry: 400.0,
        num_grid_k: 200,
        num_grid_r: 400,
    }
}

#[test]
fn bessel_functions_match_closed_forms() {
    for &x in &[0.5_f64, 0.7, 1.5, 4.0, 9.0, 25.0] {
        let (s, c) = x.sin_cos();
        let j0 = s / x;
        let j1 = s / (x * x) - c / x;
        let j2 = (3.0 / (x * x) - 1.0) * s / x - 3.0 * c / (x * x);
        let j3 = (15.0 / x.powi(3) - 6.0 / x) * s / x - (15.0 / (x * x) - 1.0) * c / x;
        for (l, exact) in [j0, j1, j2, j3].into_iter().enumerate() {
            let got = spherical_bessel_j(l, x);
            // closed forms lose accuracy at small x; compare with the series there
            let tol = if x < 0.5 {
                1e-9 * exact.abs().max(1e-30) + 1e-12 * x.powi(l as i32)
            } else {
                1e-13
            };
            assert!((got - exact).abs() <= tol, "l={l} x={x}: {got} vs {exact}");
        }
    }
    // small x: x^l/(2l+1)!! (1 - x^2/(2(2l+3)))
    for l in 0..4usize {
        let df: f64 = (1..=l).map(|k| (2 * k + 1) as f64).product();
        for &x in &[1e-6_f64, 0.01, 0.3] {
            let approx = x.powi(l as i32) / df * (1.0 - x * x / (2.0 * (2 * l + 3) as f64));
            let tol = (2.0 * x.powi(l as i32 + 4) + 1e-15 * x.powi(l as i32)) / df;
            assert!(
                (spherical_bessel_j(l, x) - approx).abs() <= tol,
                "l={l} x={x}"
            );
        }
    }
    assert!((spherical_bessel_j(3, 1e-3) / (1e-9 / 105.0) - 1.0).abs() < 1e-6);
}

#[test]
fn forward_transform_of_gaussians() {
    let p = params();
    for (l, a) in [(0, 1.0), (1, 1.3), (2, 0.8), (3, 2.0)] {
        let t = gaussian(l, a);
        let w = radial_to_wavenumber(&t, l, 9.0, &p);
        let mut worst: f64 = 0.0;
        for j in 0..p.num_grid_k {
            let k = j as f64 * p.k_step();
            let err = (w.values()[j] - analytic(l, a, k)).abs();
            worst = worst.max(err);
        }
        // Local 3-point piecewise cubic Hermite in `r` has O(h^3) interpolation error on the
        // `dx = 0.0186` log grid (chosen to match PAO/VPS cutoff walls without spline ringing);
        // `worst` is the maximum over the full `k` grid and measures `2.2e-7` at `l = 0`.
        assert!(worst < 3e-7, "l={l}: max abs error {worst:e}");
    }
}

#[test]
fn interpolation_in_k() {
    let p = params();
    let t = gaussian(0, 1.0);
    let w = radial_to_wavenumber(&t, 0, 9.0, &p);
    for &k in &[0.0, 0.123, 1.7, 3.3333, 9.9] {
        let err = (w.eval(k) - analytic(0, 1.0, k)).abs();
        // Parabola slopes (`neutral-atom.md` §1.5 (iii)) give an O(dk^3) error: at most 7.6e-7
        // here. `k = 0` lies in the first interval, where the second interval's cubic is
        // extrapolated (4.9e-5); such points carry the weight `k^2` in every wavenumber integral.
        let tol = if k < w.dk() { 1e-4 } else { 2e-6 };
        assert!(err < tol, "k={k}: {err:e}");
    }
    assert_eq!(w.eval(p.k_max() * 1.5), 0.0);
    assert!(w.eval(-1.0).is_nan());
}

#[test]
fn back_transform_recovers_gaussians() {
    // Back transform amplifies the noise of the forward table by k^2, so use a modest k_max.
    let p = BesselParams {
        energy_cutoff_ry: 100.0,
        num_grid_k: 100,
        num_grid_r: 400,
    };
    let radii = [0.0, 0.2, 0.9, 1.7, 2.5];
    for (l, a, tol) in [(0usize, 1.0, 1e-5), (1, 1.3, 2e-5), (2, 0.8, 2e-5)] {
        let t = gaussian(l, a);
        let w = radial_to_wavenumber(&t, l, 9.0, &p);
        let back = w.to_real_space(&radii);
        for (r, b) in radii.iter().zip(back) {
            let exact = r.powi(l as i32) * (-a * r * r).exp();
            assert!(
                (b - exact).abs() < tol,
                "l={l} r={r}: {b} vs {exact} err {:e}",
                (b - exact).abs()
            );
        }
    }
}

#[test]
fn default_parameters_follow_the_book() {
    let p = BesselParams::default();
    assert_eq!(
        (p.energy_cutoff_ry, p.num_grid_k, p.num_grid_r),
        (3600.0, 900, 900)
    );
    assert_eq!(p.k_max(), 60.0);
}

#[test]
fn wave_number_interpolation_is_exact_for_a_quadratic() {
    // `neutral-atom.md` §1.5 (iii) applied in k: first interval, interior and last interval.
    let f = |k: f64| 1.0 - k + 0.5 * k * k;
    let dk = 0.5;
    let t = WaveNumberTable {
        l: 0,
        dk,
        values: (0..6).map(|j| f(dk * j as f64)).collect(),
    };
    for k in [0.0, 1e-6, 0.3, 0.75, 1.6, 2.2, 2.5] {
        assert!((t.eval(k) - f(k)).abs() < 1e-13, "k={k}");
    }
    assert_eq!(t.eval(2.5001), 0.0);
}

#[test]
fn eval_returns_the_exact_last_knot_when_it_rounds_up() {
    // n = 4, dk = 0.1: the accumulated final knot is 0.30000000000000004, and dividing it by
    // dk gives 3.0000000000000004 > n - 1, which the old check treated as outside the grid.
    let dk = 0.1;
    let last = 0.1 + 0.1 + 0.1;
    let t = WaveNumberTable {
        l: 0,
        dk,
        values: vec![1.0, 2.0, 3.0, 4.0],
    };
    assert_eq!(t.eval(last), 4.0);
}
