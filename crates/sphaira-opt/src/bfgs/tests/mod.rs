use super::*;
use crate::linalg::mat_vec;

fn max_abs(values: &[f64]) -> f64 {
    values.iter().map(|v| v.abs()).fold(0.0, f64::max)
}

fn mat_mul(a: &[f64], b: &[f64], dim: usize) -> Vec<f64> {
    let mut out = vec![0.0; dim * dim];
    for j in 0..dim {
        let col = mat_vec(a, &b[j * dim..(j + 1) * dim], dim);
        for i in 0..dim {
            out[i + j * dim] = col[i];
        }
    }
    out
}

#[test]
fn secant_conditions_and_mutual_inverse() {
    let dim = 5;
    let h_diag = [2.0, 3.0, 5.0, 7.0, 11.0];
    let mut h = vec![0.0; dim * dim];
    let mut h_inv = vec![0.0; dim * dim];
    for i in 0..dim {
        h[i + i * dim] = h_diag[i];
        h_inv[i + i * dim] = 1.0 / h_diag[i];
    }
    let dx = vec![0.3, -0.2, 0.5, 0.1, -0.4];
    let dg = vec![1.0, 0.5, 0.2, -0.3, 0.4];
    let h_new = bfgs_update_hessian(&h, &dx, &dg, dim).unwrap();
    let h_inv_new = bfgs_update_inverse_hessian(&h_inv, &dx, &dg, dim).unwrap();

    let h_dx = mat_vec(&h_new, &dx, dim);
    let secant_h = max_abs(
        &h_dx
            .iter()
            .zip(dg.iter())
            .map(|(a, b)| a - b)
            .collect::<Vec<_>>(),
    );
    assert!(secant_h < 1e-9, "H_new dx = dg residual {secant_h:e}");

    let h_inv_dg = mat_vec(&h_inv_new, &dg, dim);
    let secant_h_inv = max_abs(
        &h_inv_dg
            .iter()
            .zip(dx.iter())
            .map(|(a, b)| a - b)
            .collect::<Vec<_>>(),
    );
    assert!(
        secant_h_inv < 1e-9,
        "H_inv_new dg = dx residual {secant_h_inv:e}"
    );

    let product = mat_mul(&h_new, &h_inv_new, dim);
    let mut identity = vec![0.0; dim * dim];
    for i in 0..dim {
        identity[i + i * dim] = 1.0;
    }
    let inverse_error = max_abs(
        &product
            .iter()
            .zip(identity.iter())
            .map(|(a, b)| a - b)
            .collect::<Vec<_>>(),
    );
    assert!(
        inverse_error < 1e-9,
        "H_new H_inv_new = I residual {inverse_error:e}"
    );
}

#[test]
fn direct_hessian_update_accepts_negative_curvature() {
    let h = vec![2.0, 0.0, 0.0, 3.0];
    let dx = vec![0.5, 0.0];
    let dg = vec![-1.0, 0.0];
    let updated = bfgs_update_hessian(&h, &dx, &dg, 2).unwrap();
    assert_eq!(updated, vec![-2.0, 0.0, 0.0, 3.0]);
}

#[test]
fn updates_reject_zero_denominators() {
    let h = vec![1.0, 0.0, 0.0, 1.0];
    let dx = vec![0.5, 0.0];
    let dg = vec![0.0, 1.0];
    let err = bfgs_update_inverse_hessian(&h, &dx, &dg, 2).unwrap_err();
    assert!(matches!(
        err,
        OptError::ZeroUpdateDenominator { name: "dx·dg" }
    ));
    let err = bfgs_update_hessian(&h, &dx, &dg, 2).unwrap_err();
    assert!(matches!(
        err,
        OptError::ZeroUpdateDenominator { name: "dx·dg" }
    ));
    let indefinite = vec![1.0, 0.0, 0.0, -1.0];
    let err = bfgs_update_hessian(&indefinite, &[1.0, 1.0], &[1.0, 0.0], 2).unwrap_err();
    assert!(matches!(
        err,
        OptError::ZeroUpdateDenominator { name: "dx·H·dx" }
    ));
}
