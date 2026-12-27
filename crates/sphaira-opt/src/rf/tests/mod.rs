use super::*;
use crate::linalg::{eigh_symmetric, mat_vec, solve_linear};

fn max_abs(values: &[f64]) -> f64 {
    values.iter().map(|v| v.abs()).fold(0.0, f64::max)
}

#[test]
fn rf_step_satisfies_augmented_eigenproblem_and_closed_form() {
    let dim = 3;
    let h = vec![
        4.0, 1.0, 0.5, // column 0
        1.0, 3.0, 0.25, // column 1
        0.5, 0.25, 2.0, // column 2
    ];
    let g = vec![0.3, -0.4, 0.2];
    let out = rf_step(&h, &g, dim).unwrap();

    let h_dx = mat_vec(&h, &out.step, dim);
    let mut eigen_residual = 0.0f64;
    for i in 0..dim {
        eigen_residual = eigen_residual.max((h_dx[i] + g[i] - out.lambda * out.step[i]).abs());
    }
    assert!(eigen_residual < 1e-10, "eigen residual {eigen_residual:e}");

    let g_dot_dx: f64 = g.iter().zip(out.step.iter()).map(|(a, b)| a * b).sum();
    assert!(
        (g_dot_dx - out.lambda).abs() < 1e-10,
        "lambda = g.dx residual {}",
        (g_dot_dx - out.lambda).abs()
    );

    let (values, _) = eigh_symmetric(&h, dim).unwrap();
    let lambda_min = values[0];
    assert!(
        out.lambda < lambda_min,
        "lambda {} !< {}",
        out.lambda,
        lambda_min
    );

    let mut shifted = h.clone();
    for i in 0..dim {
        shifted[i + i * dim] -= out.lambda;
    }
    let rhs: Vec<f64> = g.iter().map(|v| -v).collect();
    let closed = solve_linear(&shifted, &rhs, dim).unwrap().unwrap();
    let closed_residual = max_abs(
        &closed
            .iter()
            .zip(out.step.iter())
            .map(|(a, b)| a - b)
            .collect::<Vec<_>>(),
    );
    assert!(
        closed_residual < 1e-10,
        "closed-form residual {closed_residual:e}"
    );
}
