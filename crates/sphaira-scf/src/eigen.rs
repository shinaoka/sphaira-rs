//! Generalized eigenvalue problem and regularization of `S` (`generalized-eigen.md`).

use sphaira_blocks::{CpuEngine, DenseMatrix, KScalar};

use crate::error::ScfError;

/// Rule building `Λ̃` from the eigenvalues `Λ` of `S` (`generalized-eigen.md`,
/// "Regularization rules" and "Requirements for implementations").
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Regularization {
    /// No regularization; `X = L^{-†}`. Fails if `S` is not positive definite.
    Cholesky,
    /// Rules A and A′: replace eigenvalues `λ < 0` by `value`. An eigenvalue exactly `0` is an
    /// error (the reference diverges there).
    ClampNegative {
        /// Replacement value (`1e-10` for rule A).
        value: f64,
    },
    /// Rule B: replace eigenvalues `λ < threshold` by `threshold`.
    Floor {
        /// Lower bound of `Λ̃`.
        threshold: f64,
    },
    /// Rule C: remove eigenvalues `λ < threshold` and their eigenvectors.
    Drop {
        /// Smallest eigenvalue kept.
        threshold: f64,
    },
    /// Rule D: `λ̃ = |λ|`.
    Abs,
}

impl Regularization {
    /// Rule A, the rule of the reference for collinear Cluster (CPU) and Band.
    pub const RULE_A: Self = Self::ClampNegative { value: 1e-10 };
}

/// `Floor { threshold: 1e-10 }` (`generalized-eigen.md`, "Requirements for implementations").
impl Default for Regularization {
    fn default() -> Self {
        Self::Floor { threshold: 1e-10 }
    }
}

/// What the regularization did (`generalized-eigen.md`, "Reporting").
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OverlapReport {
    /// Smallest eigenvalue of `S`.
    pub lambda_min: f64,
    /// Largest eigenvalue of `S`.
    pub lambda_max: f64,
    /// Number of eigenvalues replaced or removed.
    pub n_modified: usize,
    /// Spectral norm of the change of `S` (largest `|λ̃ - λ|`, or largest removed `|λ|`).
    pub s_change_norm: f64,
    /// Dimension of the reduced problem.
    pub dimension: usize,
}

/// The transformation `X` with `X† S_eff X = I`, determined by `S` alone and reused while `S`
/// does not change (`generalized-eigen.md`, "Solution flow").
#[derive(Clone, Debug)]
pub struct OverlapTransform<T> {
    x: DenseMatrix<T>,
    report: OverlapReport,
}

impl<T: KScalar> OverlapTransform<T> {
    /// Diagonalizes `s` (only the lower triangle is read) and builds `X = U Λ̃^{-1/2}`.
    ///
    /// # Errors
    ///
    /// * [`ScfError::SingularOverlap`] if a rule would have to divide by `√0` or by the square
    ///   root of a negative number.
    /// * [`ScfError::Blocks`] if the backend fails (including a non positive definite `s` with
    ///   [`Regularization::Cholesky`]).
    pub fn new(
        engine: &mut CpuEngine,
        s: &DenseMatrix<T>,
        regularization: Regularization,
    ) -> Result<Self, ScfError> {
        let n = s.n_rows();
        let (lambda, u) = T::eigh(engine, s)?;
        let lambda_min = lambda.first().copied().unwrap_or(0.0);
        let lambda_max = lambda.last().copied().unwrap_or(0.0);
        let mut n_modified = 0;
        let mut change = 0.0f64;
        let mut kept: Vec<(usize, f64)> = Vec::with_capacity(n);
        for (j, &l) in lambda.iter().enumerate() {
            let new = match regularization {
                Regularization::Cholesky => Some(l),
                Regularization::ClampNegative { value } => Some(if l < 0.0 { value } else { l }),
                Regularization::Floor { threshold } => {
                    Some(if l < threshold { threshold } else { l })
                }
                Regularization::Drop { threshold } => (l >= threshold).then_some(l),
                Regularization::Abs => Some(l.abs()),
            };
            match new {
                Some(v) => {
                    if v != l {
                        n_modified += 1;
                        change = change.max((v - l).abs());
                    }
                    if v.is_nan() || v <= 0.0 {
                        return Err(ScfError::SingularOverlap { eigenvalue: l });
                    }
                    kept.push((j, v));
                }
                None => {
                    n_modified += 1;
                    change = change.max(l.abs());
                }
            }
        }
        let x = if regularization == Regularization::Cholesky {
            T::cholesky_inverse_adjoint(engine, s)?
        } else {
            let mut data = Vec::with_capacity(n * kept.len());
            for &(j, v) in &kept {
                let scale = 1.0 / v.sqrt();
                data.extend(u.column(j).iter().map(|&c| c.scale_real(scale)));
            }
            DenseMatrix::from_vec(n, kept.len(), data)
        };
        let report = OverlapReport {
            lambda_min,
            lambda_max,
            n_modified,
            s_change_norm: change,
            dimension: kept.len(),
        };
        Ok(Self { x, report })
    }

    /// The matrix `X` (`n × dimension`).
    pub fn x(&self) -> &DenseMatrix<T> {
        &self.x
    }

    /// Report of the regularization.
    pub fn report(&self) -> OverlapReport {
        self.report
    }

    /// The lowest `n_ev` (at most [`OverlapReport::dimension`]) eigenpairs of `H c = ε S_eff c`:
    /// eigenvalues in ascending order and `n × n_ev` coefficients with `C† S_eff C = I`.
    ///
    /// # Errors
    ///
    /// [`ScfError::BadEigenpairs`] for non-finite or unordered results, [`ScfError::Blocks`] if
    /// the backend fails.
    pub fn solve(
        &self,
        engine: &mut CpuEngine,
        h: &DenseMatrix<T>,
        n_ev: usize,
    ) -> Result<(Vec<f64>, DenseMatrix<T>), ScfError> {
        let n = self.x.n_rows();
        let m = self.x.n_cols();
        // H' = X† (H X)
        let hx = T::contract(engine, h, 1, &self.x, 0)?;
        let reduced = T::contract(engine, &self.x.conj(), 0, &hx, 0)?;
        let (mut values, d) = T::eigh(engine, &reduced)?;
        let n_ev = n_ev.min(m);
        values.truncate(n_ev);
        let d = DenseMatrix::from_vec(m, n_ev, d.data()[..m * n_ev].to_vec());
        let c = if n_ev == 0 {
            DenseMatrix::zeros(n, 0)
        } else {
            T::contract(engine, &self.x, 1, &d, 0)?
        };
        if values.iter().any(|v| !v.is_finite())
            || values.windows(2).any(|w| w[0] > w[1])
            || c.data().iter().any(|v| !v.is_finite())
        {
            return Err(ScfError::BadEigenpairs);
        }
        Ok((values, c))
    }
}
