use std::f64::consts::PI;

use super::*;

#[test]
fn atomic_hartree_matches_analytic_gaussian_density() {
    // n^a(r) = Z (alpha / pi)^{3/2} exp(-alpha r^2) -> V^a_H(r) = Z erf(sqrt(alpha) r) / r.
    let z = 4.0;
    let alpha = 0.8;
    let grid = LogGrid::new(-10.0, 0.001, 12_500).unwrap();
    let pref = z * (alpha / PI).powf(1.5);
    let vals: Vec<f64> = (0..grid.len())
        .map(|i| {
            let r = grid.r(i);
            pref * (-alpha * r * r).exp()
        })
        .collect();
    let density = RadialTable::new(grid, vals, InnerBehavior::Constant)
        .unwrap()
        .with_interpolation(Interpolation::CubicInLnR);
    let radii = [0.05, 0.2, 0.7, 1.5, 3.0, 5.0];
    let vh = atomic_hartree_at(&density, &radii).unwrap();

    for (r, got) in radii.into_iter().zip(vh) {
        let expected = z * tsci_specials::erf(alpha.sqrt() * r) / r;
        let rel = (got - expected).abs() / expected.abs();
        assert!(
            rel < 1e-10,
            "r={r}: got={got}, expected={expected}, rel={rel:.3e}"
        );
    }
}
