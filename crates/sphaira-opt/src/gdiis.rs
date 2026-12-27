//! GDIIS common part (`geometry-md.md` §4.3).

use serde::{Deserialize, Serialize};

use crate::error::OptError;
use crate::linalg::{dot, solve_linear};

#[cfg(test)]
mod tests;

/// One coordinate/gradient pair kept in the GDIIS history.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HistoryPoint {
    /// Coordinate vector `x^(m)`.
    pub x: Vec<f64>,
    /// Gradient vector `g^(m)` (fixed components already zeroed).
    pub g: Vec<f64>,
}

/// Result of the GDIIS linear combination (`geometry-md.md` §4.3).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GdiisResult {
    /// Coefficients `c_m` satisfying `sum c_m = 1`.
    pub coefficients: Vec<f64>,
    /// Combined coordinates `x_tilde = sum c_m x^(m)`.
    pub x_tilde: Vec<f64>,
    /// Combined gradient `g_tilde = sum c_m g^(m)`.
    pub g_tilde: Vec<f64>,
}

/// Solves the bordered GDIIS system (`geometry-md.md` §4.3) for the coefficients `c`.
///
/// `B` is divided by its largest absolute element before the solve, which leaves `c`
/// unchanged. A singular coefficient matrix is reported as `Ok(None)`.
///
/// # Errors
///
/// * [`OptError::EmptyHistory`] if `gradients` is empty.
/// * [`OptError::DimensionMismatch`] if the gradient vectors have different lengths.
/// * [`OptError::NonFiniteInput`] if a gradient entry is not finite.
/// * [`OptError::Backend`] if tenferro-rs fails for a reason other than a singular system.
///
/// # Examples
///
/// ```
/// use sphaira_opt::gdiis_coefficients;
///
/// // Orthogonal gradients of squared norms 1 and 3: c is proportional to B^{-1} 1.
/// let gradients = vec![vec![1.0, 0.0], vec![0.0, 3.0_f64.sqrt()]];
/// let c = gdiis_coefficients(&gradients)?.unwrap();
/// assert!((c[0] - 0.75).abs() < 1e-12);
/// assert!((c[1] - 0.25).abs() < 1e-12);
/// # Ok::<(), sphaira_opt::OptError>(())
/// ```
pub fn gdiis_coefficients(gradients: &[Vec<f64>]) -> Result<Option<Vec<f64>>, OptError> {
    let p = gradients.len();
    if p == 0 {
        return Err(OptError::EmptyHistory);
    }
    let dim = gradients[0].len();
    for g in gradients {
        if g.len() != dim {
            return Err(OptError::DimensionMismatch {
                name: "gradient",
                expected: dim,
                found: g.len(),
            });
        }
        if let Some(index) = g.iter().position(|v| !v.is_finite()) {
            return Err(OptError::NonFiniteInput {
                name: "gradient",
                index,
            });
        }
    }

    let mut b = vec![0.0; p * p];
    let mut max_abs = 0.0f64;
    for m in 0..p {
        for n in 0..p {
            let value = dot(&gradients[m], &gradients[n]);
            b[m + n * p] = value;
            max_abs = max_abs.max(value.abs());
        }
    }
    let scale = if max_abs > 0.0 && max_abs.is_finite() {
        max_abs
    } else {
        1.0
    };
    let size = p + 1;
    let mut matrix = vec![0.0; size * size];
    for m in 0..p {
        for n in 0..p {
            matrix[m + n * size] = b[m + n * p] / scale;
        }
    }
    for m in 0..p {
        matrix[m + p * size] = 1.0;
        matrix[p + m * size] = 1.0;
    }
    let mut rhs = vec![0.0; size];
    rhs[p] = 1.0;
    let Some(solution) = solve_linear(&matrix, &rhs, size)? else {
        return Ok(None);
    };
    let coefficients = solution[..p].to_vec();
    if coefficients.iter().any(|v| !v.is_finite()) {
        return Ok(None);
    }
    Ok(Some(coefficients))
}

/// Computes the GDIIS combination `(x_tilde, g_tilde)` of `points` (`geometry-md.md` §4.3).
///
/// Returns `Ok(None)` if the bordered coefficient matrix is singular.
///
/// # Errors
///
/// * [`OptError::EmptyHistory`] if `points` is empty.
/// * [`OptError::DimensionMismatch`] if coordinate or gradient vectors disagree in length.
/// * [`OptError::NonFiniteInput`] if an entry is not finite.
/// * [`OptError::Backend`] if tenferro-rs fails.
///
/// # Examples
///
/// ```
/// use sphaira_opt::{HistoryPoint, gdiis};
///
/// let points = vec![
///     HistoryPoint { x: vec![0.0, 0.0], g: vec![1.0, 0.0] },
///     HistoryPoint { x: vec![2.0, 0.0], g: vec![-1.0, 0.0] },
/// ];
/// let out = gdiis(&points)?.unwrap();
/// assert!((out.x_tilde[0] - 1.0).abs() < 1e-12);
/// assert!(out.g_tilde.iter().all(|v| v.abs() < 1e-12));
/// # Ok::<(), sphaira_opt::OptError>(())
/// ```
pub fn gdiis(points: &[HistoryPoint]) -> Result<Option<GdiisResult>, OptError> {
    if points.is_empty() {
        return Err(OptError::EmptyHistory);
    }
    let dim = points[0].x.len();
    for point in points {
        if point.x.len() != dim {
            return Err(OptError::DimensionMismatch {
                name: "coordinate",
                expected: dim,
                found: point.x.len(),
            });
        }
        if point.g.len() != dim {
            return Err(OptError::DimensionMismatch {
                name: "gradient",
                expected: dim,
                found: point.g.len(),
            });
        }
        if let Some(index) = point.x.iter().position(|v| !v.is_finite()) {
            return Err(OptError::NonFiniteInput {
                name: "coordinate",
                index,
            });
        }
        if let Some(index) = point.g.iter().position(|v| !v.is_finite()) {
            return Err(OptError::NonFiniteInput {
                name: "gradient",
                index,
            });
        }
    }
    let gradients: Vec<Vec<f64>> = points.iter().map(|p| p.g.clone()).collect();
    let Some(coefficients) = gdiis_coefficients(&gradients)? else {
        return Ok(None);
    };
    let mut x_tilde = vec![0.0; dim];
    let mut g_tilde = vec![0.0; dim];
    // contraction-kernel-ok: linear combination of the last p history vectors (p <= 19).
    for (m, c) in coefficients.iter().enumerate() {
        for i in 0..dim {
            x_tilde[i] += c * points[m].x[i];
            g_tilde[i] += c * points[m].g[i];
        }
    }
    Ok(Some(GdiisResult {
        coefficients,
        x_tilde,
        g_tilde,
    }))
}
