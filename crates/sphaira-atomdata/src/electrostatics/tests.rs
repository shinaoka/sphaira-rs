use std::f64::consts::PI;

use super::*;

// Unit-density spherical shell on [1, 2], with the constant outer extension of
// `neutral-atom.md` §1.5 (i).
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

/// §1.5 (i)-(ii) taken literally: the density keeps its last value beyond the table and both
/// integrals split at `ln R`, so `V(4) = 4π [(4^3 - 1) / (3 * 4) - (4^2 - 2^2) / 2] = -3π`.
#[test]
fn atomic_hartree_beyond_last_knot_keeps_the_last_density() {
    let vh = atomic_hartree_at(&hartree_shell(), &[4.0]).unwrap()[0];
    // Round-off relative to the terms that cancel, 21π and -24π.
    assert!((vh + 3.0 * PI).abs() < 1e-12 * 24.0 * PI, "V(4)={vh}");
}

/// Mismatched density/radius grids: the VPS grid can extend below or above the density table
/// (`neutral-atom.md` §1.5 (i)-(ii)). Below the first density knot the missing inner part is
/// dropped; above the last knot the density keeps its last value and both integrals split at
/// `ln R`, so the same analytic expression holds for every `R >= 1`.
#[test]
fn atomic_hartree_mismatched_grid_spans_both_ends() {
    let radii = [0.5, 1.0, 1.5, 2.0, 3.0, 4.0];
    let vh = atomic_hartree_at(&hartree_shell(), &radii).unwrap();
    for (r, got) in radii.into_iter().zip(vh) {
        let expected = if r < 1.0 {
            6.0 * PI
        } else {
            4.0 * PI * ((r.powi(3) - 1.0) / (3.0 * r) + (4.0 - r * r) / 2.0)
        };
        assert!(
            (got - expected).abs() < 1e-12 * expected.abs().max(1.0),
            "r={r}: got={got}, expected={expected}"
        );
    }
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
