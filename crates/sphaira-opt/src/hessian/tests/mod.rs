use super::*;

fn max_abs(values: &[f64]) -> f64 {
    values.iter().map(|v| v.abs()).fold(0.0, f64::max)
}

fn cluster_pairs(n_atoms: usize) -> Vec<SchlegelPair> {
    let mut pairs = Vec::new();
    for i in 0..n_atoms {
        for j in 0..n_atoms {
            if i != j {
                pairs.push(SchlegelPair {
                    atom_i: i,
                    atom_j: j,
                    shift: [0.0; 3],
                });
            }
        }
    }
    pairs
}

#[test]
fn schlegel_is_symmetric_and_pair_part_vanishes_on_translations() {
    let x = vec![
        0.0, 0.0, 0.0, // O
        1.8, 0.0, 0.0, // H
        -0.3, 1.7, 0.0, // H
    ];
    let model = SchlegelHessian::new(vec![8, 1, 1], cluster_pairs(3)).unwrap();
    let fixed = vec![false; 9];
    let h = model.build(&x, &fixed).unwrap();
    let dim = 9;

    let mut symmetry_error = 0.0f64;
    for i in 0..dim {
        for j in 0..dim {
            symmetry_error = symmetry_error.max((h[i + j * dim] - h[j + i * dim]).abs());
        }
    }
    assert!(symmetry_error < 1e-12, "asymmetry {symmetry_error:e}");

    let mut pair = h.clone();
    for i in 0..dim {
        pair[i + i * dim] -= 0.1;
    }
    for t in [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 2.0, -3.0],
    ] {
        let mut translation = vec![0.0; dim];
        for atom in 0..3 {
            for alpha in 0..3 {
                translation[3 * atom + alpha] = t[alpha];
            }
        }
        let mut product = vec![0.0; dim];
        for j in 0..dim {
            for i in 0..dim {
                product[i] += pair[i + j * dim] * translation[j];
            }
        }
        let residual = max_abs(&product);
        assert!(
            residual < 1e-12,
            "pair part translation residual {residual:e}"
        );
    }
}

#[test]
fn schlegel_sets_fixed_rows_and_columns() {
    let x = vec![0.0, 0.0, 0.0, 2.0, 0.0, 0.0];
    let model = SchlegelHessian::new(vec![1, 1], cluster_pairs(2)).unwrap();
    let fixed = vec![true, false, false, false, false, false];
    let h = model.build(&x, &fixed).unwrap();
    let dim = 6;
    for j in 0..dim {
        assert_eq!(h[j * dim], if j == 0 { 1.0 } else { 0.0 });
        assert_eq!(h[j], if j == 0 { 1.0 } else { 0.0 });
    }
    for i in 1..dim {
        for j in 1..dim {
            assert!(h[i + j * dim].is_finite());
        }
    }
}

#[test]
fn schlegel_lower_bounds_r_minus_b() {
    let x = vec![0.0, 0.0, 0.0, 0.1, 0.0, 0.0];
    let model = SchlegelHessian::new(vec![1, 1], cluster_pairs(2)).unwrap();
    let h = model.build(&x, &[false; 6]).unwrap();
    let k = 1.734 / 0.5_f64.powi(3);
    assert!((h[0] - (0.1 + k)).abs() < 1e-12);
    assert!((h[3 + 3 * 6] - (0.1 + k)).abs() < 1e-12);
    assert!((h[3 * 6] + k).abs() < 1e-12);
    assert!((h[3] + k).abs() < 1e-12);
}

#[test]
fn schlegel_rejects_non_finite_shift() {
    let err = SchlegelHessian::new(
        vec![1, 1],
        vec![SchlegelPair {
            atom_i: 0,
            atom_j: 1,
            shift: [0.0, f64::NAN, 0.0],
        }],
    )
    .unwrap_err();
    assert!(matches!(
        err,
        OptError::NonFiniteInput {
            name: "pair shift",
            index: 1
        }
    ));
}

#[test]
fn schlegel_self_periodic_image_cancels_in_diagonal_block() {
    let model = SchlegelHessian::new(
        vec![1],
        vec![SchlegelPair {
            atom_i: 0,
            atom_j: 0,
            shift: [3.0, 0.0, 0.0],
        }],
    )
    .unwrap();
    let h = model.build(&[0.0, 0.0, 0.0], &[false; 3]).unwrap();
    let expected = vec![0.1, 0.0, 0.0, 0.0, 0.1, 0.0, 0.0, 0.0, 0.1];
    let error = max_abs(
        &h.iter()
            .zip(expected.iter())
            .map(|(a, b)| a - b)
            .collect::<Vec<_>>(),
    );
    assert!(error < 1e-12, "self-image residual {error:e}");
}
