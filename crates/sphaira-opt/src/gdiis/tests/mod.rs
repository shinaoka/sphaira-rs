use super::*;
use crate::linalg::solve_linear;

fn max_abs(values: &[f64]) -> f64 {
    values.iter().map(|v| v.abs()).fold(0.0, f64::max)
}

#[test]
fn coefficients_match_closed_form() {
    let gradients = vec![
        vec![1.0, 0.0, 0.0],
        vec![0.5, 1.0, 0.0],
        vec![0.2, 0.3, 1.0],
    ];
    let p = gradients.len();
    let mut gram = vec![0.0; p * p];
    for i in 0..p {
        for j in 0..p {
            gram[i + j * p] = gradients[i]
                .iter()
                .zip(gradients[j].iter())
                .map(|(a, b)| a * b)
                .sum();
        }
    }
    let ones = vec![1.0; p];
    let y = solve_linear(&gram, &ones, p).unwrap().unwrap();
    let sum: f64 = y.iter().sum();
    let closed: Vec<f64> = y.iter().map(|v| v / sum).collect();

    let bordered = gdiis_coefficients(&gradients).unwrap().unwrap();
    let residual = bordered
        .iter()
        .zip(closed.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max);
    assert!(residual < 1e-10, "GDIIS closed-form residual {residual:e}");
    let sum_bordered: f64 = bordered.iter().sum();
    assert!((sum_bordered - 1.0).abs() < 1e-12);
}

#[test]
fn two_orthogonal_gradients_match_analytic_values() {
    let gradients = vec![vec![1.0, 0.0], vec![0.0, 3.0_f64.sqrt()]];
    let c = gdiis_coefficients(&gradients).unwrap().unwrap();
    assert!((c[0] - 0.75).abs() < 1e-12);
    assert!((c[1] - 0.25).abs() < 1e-12);
}

#[test]
fn singular_same_gradient_twice_is_reported() {
    let g = vec![1.0, 2.0, -0.5];
    let gradients = vec![g.clone(), g];
    assert!(gdiis_coefficients(&gradients).unwrap().is_none());
    let points = vec![
        HistoryPoint {
            x: vec![0.0, 0.0, 0.0],
            g: gradients[0].clone(),
        },
        HistoryPoint {
            x: vec![0.1, 0.0, 0.0],
            g: gradients[1].clone(),
        },
    ];
    assert!(gdiis(&points).unwrap().is_none());
}

#[test]
fn average_is_linear_combination_of_history() {
    let points = vec![
        HistoryPoint {
            x: vec![0.0, 0.0],
            g: vec![1.0, 0.0],
        },
        HistoryPoint {
            x: vec![2.0, 0.0],
            g: vec![-1.0, 0.0],
        },
    ];
    let out = gdiis(&points).unwrap().unwrap();
    assert!(max_abs(&out.g_tilde) < 1e-12);
    assert!((out.x_tilde[0] - 1.0).abs() < 1e-12);
    assert!(out.x_tilde[1].abs() < 1e-12);
}

#[test]
fn single_point_has_unit_coefficient() {
    let gradients = vec![vec![-1.0, 0.0, 0.0]];
    let c = gdiis_coefficients(&gradients).unwrap().unwrap();
    assert_eq!(c, vec![1.0]);
}
