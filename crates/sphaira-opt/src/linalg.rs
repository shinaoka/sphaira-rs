//! Small dense linear algebra helpers routed through tenferro-rs.

use tenferro_cpu::CpuEngine;
use tenferro_linalg::LinalgOps;
use tenferro_tensor::{ErrorKind, Tensor};

use crate::error::{OptError, backend};

/// Solves `matrix * x = rhs` with `matrix` column-major `dim × dim`.
///
/// Returns `Ok(None)` for a singular matrix or a non-finite solution.
pub(crate) fn solve_linear(
    matrix: &[f64],
    rhs: &[f64],
    dim: usize,
) -> Result<Option<Vec<f64>>, OptError> {
    if dim == 0 {
        return Ok(Some(Vec::new()));
    }
    let lhs = Tensor::from_vec_col_major(vec![dim, dim], matrix.to_vec()).map_err(backend)?;
    let rhs_tensor =
        Tensor::from_vec_col_major(vec![rhs.len(), 1], rhs.to_vec()).map_err(backend)?;
    let mut engine = CpuEngine::serial();
    match lhs.solve(&rhs_tensor, &mut engine) {
        Ok(x) => {
            let data = x.as_slice::<f64>().map_err(backend)?.to_vec();
            if data.iter().any(|v| !v.is_finite()) {
                Ok(None)
            } else {
                Ok(Some(data))
            }
        }
        Err(e) if e.kind() == ErrorKind::NumericalFailure => Ok(None),
        Err(e) => Err(OptError::Backend {
            source: Box::new(e),
        }),
    }
}

/// Eigenvalues (ascending) and column-major eigenvectors of a symmetric `dim × dim` matrix.
pub(crate) fn eigh_symmetric(matrix: &[f64], dim: usize) -> Result<(Vec<f64>, Vec<f64>), OptError> {
    if dim == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    let tensor = Tensor::from_vec_col_major(vec![dim, dim], matrix.to_vec()).map_err(backend)?;
    let mut engine = CpuEngine::serial();
    let out = tensor.eigh(&mut engine).map_err(backend)?;
    let values = out.values.as_slice::<f64>().map_err(backend)?.to_vec();
    let vectors = out.vectors.as_slice::<f64>().map_err(backend)?.to_vec();
    if values.iter().any(|v| !v.is_finite()) || vectors.iter().any(|v| !v.is_finite()) {
        return Err(OptError::RfStepFailure {
            detail: "symmetric eigensolver returned a non-finite eigenvalue or eigenvector".into(),
        });
    }
    Ok((values, vectors))
}

/// Euclidean inner product.
pub(crate) fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

/// Matrix-vector product for a column-major `dim × dim` matrix.
pub(crate) fn mat_vec(matrix: &[f64], vector: &[f64], dim: usize) -> Vec<f64> {
    let mut out = vec![0.0; dim];
    // contraction-kernel-ok: small dense optimizer matrix-vector product (dimension 3N);
    // eigensolvers and linear solves go through tenferro-rs.
    for (j, &v) in vector.iter().enumerate() {
        if v == 0.0 {
            continue;
        }
        let col = &matrix[j * dim..(j + 1) * dim];
        for i in 0..dim {
            out[i] += col[i] * v;
        }
    }
    out
}

/// `dim × dim` identity matrix in column-major order.
pub(crate) fn identity(dim: usize) -> Vec<f64> {
    let mut out = vec![0.0; dim * dim];
    for i in 0..dim {
        out[i + i * dim] = 1.0;
    }
    out
}
