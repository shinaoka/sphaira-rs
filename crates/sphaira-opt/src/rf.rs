//! Rational-function (RF) step from the augmented Hessian (`geometry-md.md` §4.6).

use serde::{Deserialize, Serialize};

use crate::error::OptError;
use crate::linalg::eigh_symmetric;

#[cfg(test)]
mod tests;

/// Result of the RF eigenproblem.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RfStep {
    /// Update `Delta x` with the eigenvector normalized by its last component.
    pub step: Vec<f64>,
    /// Lowest eigenvalue `lambda` of the augmented Hessian.
    pub lambda: f64,
}

/// Solves the RF augmented eigenproblem (`geometry-md.md` §4.6).
///
/// `hessian` is column-major `dim × dim` and `gradient` has length `dim`. The eigenvector of the
/// augmented matrix `[[H, g], [g^T, 0]]` belonging to its lowest eigenvalue is normalized by its
/// last component to give `step`; the returned `lambda` satisfies
/// `lambda = g · step < lambda_min(H)`.
///
/// # Errors
///
/// * [`OptError::DimensionMismatch`] if the input lengths disagree with `dim`.
/// * [`OptError::NonFiniteInput`] if an input contains a non-finite value.
/// * [`OptError::RfStepFailure`] if the eigenvector's last component is zero or the eigensolver
///   returns non-finite values.
/// * [`OptError::Backend`] if tenferro-rs fails.
///
/// # Examples
///
/// ```
/// use sphaira_opt::rf_step;
///
/// let h = vec![2.0, 0.0, 0.0, 4.0];
/// let g = vec![0.3, -0.4];
/// let out = rf_step(&h, &g, 2)?;
/// assert!(out.lambda < 2.0);
/// let mut residual = 0.0_f64;
/// for i in 0..2 {
///     let row = if i == 0 { 2.0 } else { 4.0 };
///     residual = residual.max((row * out.step[i] + g[i] - out.lambda * out.step[i]).abs());
/// }
/// assert!(residual < 1e-12);
/// # Ok::<(), sphaira_opt::OptError>(())
/// ```
pub fn rf_step(hessian: &[f64], gradient: &[f64], dim: usize) -> Result<RfStep, OptError> {
    if hessian.len() != dim * dim {
        return Err(OptError::DimensionMismatch {
            name: "hessian",
            expected: dim * dim,
            found: hessian.len(),
        });
    }
    if gradient.len() != dim {
        return Err(OptError::DimensionMismatch {
            name: "gradient",
            expected: dim,
            found: gradient.len(),
        });
    }
    for (name, values) in [("hessian", hessian), ("gradient", gradient)] {
        if let Some(index) = values.iter().position(|v| !v.is_finite()) {
            return Err(OptError::NonFiniteInput { name, index });
        }
    }
    let size = dim + 1;
    let mut augmented = vec![0.0; size * size];
    for j in 0..dim {
        for i in 0..dim {
            augmented[i + j * size] = hessian[i + j * dim];
        }
        augmented[dim + j * size] = gradient[j];
        augmented[j + dim * size] = gradient[j];
    }
    let (values, vectors) = eigh_symmetric(&augmented, size)?;
    let lambda = values[0];
    let last = vectors[dim];
    if last == 0.0 || !last.is_finite() {
        return Err(OptError::RfStepFailure {
            detail: "last component of the lowest augmented eigenvector is zero".into(),
        });
    }
    let step = (0..dim).map(|i| vectors[i] / last).collect();
    Ok(RfStep { step, lambda })
}
