use std::f64::consts::TAU;

use super::*;

fn expected_trim_count(divs: [usize; 3], method: KGridMethod) -> usize {
    match method {
        KGridMethod::GCenter => divs
            .iter()
            .map(|&n| if n % 2 == 0 { 2 } else { 1 })
            .product(),
        KGridMethod::Regular => usize::from(divs.iter().all(|&n| n % 2 == 1)),
    }
}

#[test]
fn weight_sums_trim_counts_and_time_reversal_equivalence() {
    let grids = [[2, 3, 4], [3, 3, 3], [4, 4, 1], [2, 2, 2], [1, 1, 1]];
    let methods = [KGridMethod::GCenter, KGridMethod::Regular];

    for divs in grids {
        let total = divs[0] * divs[1] * divs[2];
        for method in methods {
            let full = KMesh::generate(divs, method, false).unwrap();
            let red = KMesh::generate(divs, method, true).unwrap();

            assert_eq!(full.n_k(), total);
            assert_eq!(full.total_integer_weight(), total);
            assert_eq!(red.total_integer_weight(), total);

            let w_sum: f64 = red.points().iter().map(|p| p.weight).sum();
            assert!((w_sum - 1.0).abs() < 1e-14);

            let trim_count = red
                .points()
                .iter()
                .filter(|p| p.integer_weight == 1)
                .count();
            assert_eq!(trim_count, expected_trim_count(divs, method));

            // Any even periodic function f(q) = f(-q) must have the same weighted average
            // on the reduced mesh as on the full mesh.
            let eval = |q: [f64; 3]| {
                (TAU * (q[0] + 2.0 * q[1] - q[2])).cos()
                    + 0.3 * (TAU * (2.0 * q[0] - 3.0 * q[2])).cos()
            };
            let full_avg: f64 = full
                .points()
                .iter()
                .map(|p| p.weight * eval(p.fractional))
                .sum();
            let red_avg: f64 = red
                .points()
                .iter()
                .map(|p| p.weight * eval(p.fractional))
                .sum();
            assert!(
                (full_avg - red_avg).abs() < 1e-13,
                "divs={divs:?} method={method:?}: full={full_avg}, red={red_avg}"
            );
        }
    }
}

#[test]
fn invalid_kgrid_returns_error() {
    assert!(matches!(
        KMesh::generate([2, 0, 2], KGridMethod::GCenter, true),
        Err(StructureError::InvalidKGrid {
            divisions: [2, 0, 2]
        })
    ));
}
