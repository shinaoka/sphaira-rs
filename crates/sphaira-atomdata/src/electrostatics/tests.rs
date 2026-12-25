use std::f64::consts::PI;

use super::*;

// Unit-density spherical shell on [1, 2], with a constant table extension
// that the Hartree integral must ignore.
fn hartree_shell() -> RadialTable {
    let grid = LogGrid::new(0.0, std::f64::consts::LN_2 / 3.0, 4).unwrap();
    RadialTable::new(grid, vec![1.0; 4], InnerBehavior::Constant)
        .unwrap()
        .with_outer(OuterBehavior::Constant)
}

#[test]
fn atomic_hartree_at_origin() {
    let vh = atomic_hartree_at(&hartree_shell(), &[0.0, 0.5]).unwrap();
    assert!(vh[0].is_finite());
    assert!((vh[0] - 6.0 * PI).abs() < 1e-12, "V(0)={}", vh[0]);
    assert_eq!(vh[0], vh[1]);
}

#[test]
fn atomic_hartree_at_first_knot() {
    let vh = atomic_hartree_at(&hartree_shell(), &[1.0]).unwrap()[0];
    assert!((vh - 6.0 * PI).abs() < 1e-12, "V(1)={vh}");
}

#[test]
fn atomic_hartree_at_last_knot() {
    let vh = atomic_hartree_at(&hartree_shell(), &[2.0]).unwrap()[0];
    assert!((vh - 14.0 * PI / 3.0).abs() < 1e-12, "V(2)={vh}");
}

#[test]
fn atomic_hartree_beyond_last_knot() {
    let vh = atomic_hartree_at(&hartree_shell(), &[2.0, 4.0]).unwrap();
    assert_eq!(vh[1], vh[0] / 2.0);
}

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
