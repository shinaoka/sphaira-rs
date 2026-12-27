//! BFGS updates of the inverse Hessian (`geometry-md.md` §4.5) and of the Hessian
//! (`geometry-md.md` §4.6, §4.7).

use crate::error::OptError;
use crate::linalg::{dot, mat_vec};

#[cfg(test)]
mod tests;

fn validate_update_inputs(
    matrix: &[f64],
    dx: &[f64],
    dg: &[f64],
    dim: usize,
) -> Result<(), OptError> {
    if matrix.len() != dim * dim {
        return Err(OptError::DimensionMismatch {
            name: "hessian",
            expected: dim * dim,
            found: matrix.len(),
        });
    }
    if dx.len() != dim {
        return Err(OptError::DimensionMismatch {
            name: "dx",
            expected: dim,
            found: dx.len(),
        });
    }
    if dg.len() != dim {
        return Err(OptError::DimensionMismatch {
            name: "dg",
            expected: dim,
            found: dg.len(),
        });
    }
    for (name, values) in [("hessian", matrix), ("dx", dx), ("dg", dg)] {
        if let Some(index) = values.iter().position(|v| !v.is_finite()) {
            return Err(OptError::NonFiniteInput { name, index });
        }
    }
    Ok(())
}

/// Updates an inverse Hessian by the BFGS formula (`geometry-md.md` §4.5).
///
/// `h_inv` is column-major `dim × dim`. The update is applied unconditionally, including
/// negative `dx·dg`, as required by §4.5.
///
/// # Errors
///
/// * [`OptError::DimensionMismatch`] if an argument length disagrees with `dim`.
/// * [`OptError::NonFiniteInput`] if an input contains a non-finite value.
/// * [`OptError::ZeroUpdateDenominator`] if `dx·dg == 0`.
///
/// # Examples
///
/// ```
/// use sphaira_opt::bfgs_update_inverse_hessian;
///
/// let h_inv = vec![1.0, 0.0, 0.0, 1.0];
/// let dx = vec![0.5, 0.0];
/// let dg = vec![2.0, 0.0];
/// let updated = bfgs_update_inverse_hessian(&h_inv, &dx, &dg, 2)?;
/// // The secant condition H_inv_new dg = dx holds on the updated direction.
/// assert!((updated[0] * dg[0] - dx[0]).abs() < 1e-12);
/// # Ok::<(), sphaira_opt::OptError>(())
/// ```
pub fn bfgs_update_inverse_hessian(
    h_inv: &[f64],
    dx: &[f64],
    dg: &[f64],
    dim: usize,
) -> Result<Vec<f64>, OptError> {
    validate_update_inputs(h_inv, dx, dg, dim)?;
    let dx_dg = dot(dx, dg);
    if dx_dg == 0.0 {
        return Err(OptError::ZeroUpdateDenominator { name: "dx·dg" });
    }
    let h_dg = mat_vec(h_inv, dg, dim);
    let dg_h_dg = dot(dg, &h_dg);
    let coeff = (dx_dg + dg_h_dg) / (dx_dg * dx_dg);
    let mut out = h_inv.to_vec();
    // contraction-kernel-ok: rank-2 BFGS update of the small optimizer matrix (3N × 3N).
    for i in 0..dim {
        for j in 0..dim {
            let idx = i + j * dim;
            out[idx] += coeff * dx[i] * dx[j] - (h_dg[i] * dx[j] + dx[i] * h_dg[j]) / dx_dg;
        }
    }
    Ok(out)
}

/// Updates a Hessian directly by the BFGS formula (`geometry-md.md` §4.6, §4.7).
///
/// `h` is column-major `dim × dim`. The denominators are used as given; the RF-specific
/// denominator clamp and curvature skip live in the optimizer.
///
/// # Errors
///
/// * [`OptError::DimensionMismatch`] if an argument length disagrees with `dim`.
/// * [`OptError::NonFiniteInput`] if an input contains a non-finite value.
/// * [`OptError::ZeroUpdateDenominator`] if `dx·dg == 0` or `dx·H·dx == 0`.
///
/// # Examples
///
/// ```
/// use sphaira_opt::bfgs_update_hessian;
///
/// let h = vec![2.0, 0.0, 0.0, 3.0];
/// let dx = vec![0.5, 0.0];
/// let dg = vec![1.0, 0.0];
/// let updated = bfgs_update_hessian(&h, &dx, &dg, 2)?;
/// assert!((updated[0] * dx[0] - dg[0]).abs() < 1e-12);
/// # Ok::<(), sphaira_opt::OptError>(())
/// ```
pub fn bfgs_update_hessian(
    h: &[f64],
    dx: &[f64],
    dg: &[f64],
    dim: usize,
) -> Result<Vec<f64>, OptError> {
    validate_update_inputs(h, dx, dg, dim)?;
    let dx_dg = dot(dx, dg);
    if dx_dg == 0.0 {
        return Err(OptError::ZeroUpdateDenominator { name: "dx·dg" });
    }
    let h_dx = mat_vec(h, dx, dim);
    let dx_h_dx = dot(dx, &h_dx);
    if dx_h_dx == 0.0 {
        return Err(OptError::ZeroUpdateDenominator { name: "dx·H·dx" });
    }
    let mut out = h.to_vec();
    // contraction-kernel-ok: rank-2 BFGS update of the small optimizer matrix (3N × 3N).
    for i in 0..dim {
        for j in 0..dim {
            let idx = i + j * dim;
            out[idx] += dg[i] * dg[j] / dx_dg - h_dx[i] * h_dx[j] / dx_h_dx;
        }
    }
    Ok(out)
}

/// Direct Hessian update used by RF, with both denominators clamped to `1e-10`
/// (`geometry-md.md` §4.6, `Compatible` mode).
pub(crate) fn bfgs_update_hessian_rf_compatible(
    h: &[f64],
    dx: &[f64],
    dg: &[f64],
    dim: usize,
) -> Vec<f64> {
    const MIN_DENOM: f64 = 1e-10;
    let raw_dx_dg = dot(dx, dg);
    let dx_dg = if raw_dx_dg < MIN_DENOM {
        MIN_DENOM
    } else {
        raw_dx_dg
    };
    let h_dx = mat_vec(h, dx, dim);
    let raw_dx_hdx = dot(dx, &h_dx);
    let dx_hdx = if raw_dx_hdx < MIN_DENOM {
        MIN_DENOM
    } else {
        raw_dx_hdx
    };
    let mut out = h.to_vec();
    // contraction-kernel-ok: rank-2 BFGS update of the small optimizer matrix (3N × 3N).
    for i in 0..dim {
        for j in 0..dim {
            let idx = i + j * dim;
            out[idx] += dg[i] * dg[j] / dx_dg - h_dx[i] * h_dx[j] / dx_hdx;
        }
    }
    out
}
