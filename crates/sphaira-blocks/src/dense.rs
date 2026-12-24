//! Column-major dense matrices and the dense operations of the eigenvalue stage, all executed by
//! tenferro-rs (`REPOSITORY_RULES.md`, "Parallel and numerical conventions").

use std::f64::consts::TAU;

use num_complex::Complex;
use sphaira_comm::Cell;
use tenferro_cpu::CpuEngine;
use tenferro_linalg::{LinalgOps, TriangularSolveOptions};
use tenferro_tensor::{DotGeneralConfig, ErrorKind, Tensor, TensorDot, TensorRead};

use crate::error::BlocksError;
use crate::scalar::BlockScalar;

/// A dense column-major matrix (`data-structures.md` §6.4).
#[derive(Clone, Debug, PartialEq)]
pub struct DenseMatrix<T> {
    n_rows: usize,
    n_cols: usize,
    data: Vec<T>,
}

impl<T: BlockScalar> DenseMatrix<T> {
    /// Wraps column-major `data` of length `n_rows * n_cols`.
    ///
    /// # Panics
    ///
    /// If `data.len() != n_rows * n_cols`.
    pub fn from_vec(n_rows: usize, n_cols: usize, data: Vec<T>) -> Self {
        assert_eq!(data.len(), n_rows * n_cols, "dense matrix length mismatch");
        Self {
            n_rows,
            n_cols,
            data,
        }
    }

    /// The `n_rows × n_cols` zero matrix.
    pub fn zeros(n_rows: usize, n_cols: usize) -> Self {
        Self::from_vec(n_rows, n_cols, vec![T::zero(); n_rows * n_cols])
    }

    /// Number of rows.
    pub fn n_rows(&self) -> usize {
        self.n_rows
    }

    /// Number of columns.
    pub fn n_cols(&self) -> usize {
        self.n_cols
    }

    /// Column-major entries.
    pub fn data(&self) -> &[T] {
        &self.data
    }

    /// Mutable column-major entries.
    pub fn data_mut(&mut self) -> &mut [T] {
        &mut self.data
    }

    /// Entry `(row, col)`.
    ///
    /// # Panics
    ///
    /// If the indices are out of range.
    pub fn get(&self, row: usize, col: usize) -> T {
        assert!(row < self.n_rows && col < self.n_cols);
        self.data[row + col * self.n_rows]
    }

    /// Column `col`.
    ///
    /// # Panics
    ///
    /// If `col >= self.n_cols()`.
    pub fn column(&self, col: usize) -> &[T] {
        &self.data[col * self.n_rows..(col + 1) * self.n_rows]
    }

    /// Entrywise complex conjugate.
    pub fn conj(&self) -> Self {
        Self::from_vec(
            self.n_rows,
            self.n_cols,
            self.data.iter().map(|v| v.conj()).collect(),
        )
    }
}

/// Scalar of a k-space matrix: `f64` for the Cluster path, `Complex<f64>` for Band
/// (`data-structures.md` §6.4; `kpoints-bloch.md`, "Calculation types and matrix types").
///
/// The methods are the dense operations of the eigenvalue stage. `engine` should be
/// [`CpuEngine::serial`] when bitwise repeatability matters (`data-structures.md` §7.3).
pub trait KScalar: BlockScalar + Copy {
    /// Bloch phase `e^{+2πi q·n}` (`kpoints-bloch.md`, "Bloch sum").
    ///
    /// # Panics
    ///
    /// The real implementation panics unless `q` is the Γ point.
    fn bloch_phase(q: [f64; 3], cell: Cell) -> Self;

    /// `acc + phase * value`.
    fn add_scaled(acc: Self, phase: Self, value: f64) -> Self;

    /// `self * factor` for a real factor.
    fn scale_real(self, factor: f64) -> Self;

    /// `Re[phase * self]`.
    fn re_phase_mul(self, phase: Self) -> f64;

    /// `true` if every component is finite.
    fn is_finite(self) -> bool;

    /// `C = op(A) op(B)^T`-style contraction of one axis of `a` with one axis of `b`; the result is
    /// `(free axis of a) × (free axis of b)`. No conjugation is applied.
    ///
    /// # Errors
    ///
    /// [`BlocksError::Backend`] if the backend fails.
    fn contract(
        engine: &mut CpuEngine,
        a: &DenseMatrix<Self>,
        a_axis: usize,
        b: &DenseMatrix<Self>,
        b_axis: usize,
    ) -> Result<DenseMatrix<Self>, BlocksError>;

    /// Eigenvalues (ascending) and eigenvectors of the Hermitian matrix whose lower triangle is
    /// that of `a`.
    ///
    /// # Errors
    ///
    /// [`BlocksError::Backend`] if the backend fails.
    fn eigh(
        engine: &mut CpuEngine,
        a: &DenseMatrix<Self>,
    ) -> Result<(Vec<f64>, DenseMatrix<Self>), BlocksError>;

    /// Solution `x` of `a x = b` for a square `a`, by LU factorization with partial pivoting.
    /// `None` if the factorization reports a numerical failure (a singular `a`).
    ///
    /// # Errors
    ///
    /// [`BlocksError::Backend`] for any other backend failure, including mismatched shapes.
    fn solve(
        engine: &mut CpuEngine,
        a: &DenseMatrix<Self>,
        b: &[Self],
    ) -> Result<Option<Vec<Self>>, BlocksError>;

    /// `L^{-†}` of the Cholesky factorization `a = L L^†`; fails if `a` is not positive definite.
    ///
    /// # Errors
    ///
    /// [`BlocksError::Backend`] if `a` is not positive definite or the backend fails.
    fn cholesky_inverse_adjoint(
        engine: &mut CpuEngine,
        a: &DenseMatrix<Self>,
    ) -> Result<DenseMatrix<Self>, BlocksError>;
}

fn backend<E: std::error::Error + Send + Sync + 'static>(source: E) -> BlocksError {
    BlocksError::Backend {
        source: Box::new(source),
    }
}

macro_rules! dense_ops {
    () => {
        fn contract(
            engine: &mut CpuEngine,
            a: &DenseMatrix<Self>,
            a_axis: usize,
            b: &DenseMatrix<Self>,
            b_axis: usize,
        ) -> Result<DenseMatrix<Self>, BlocksError> {
            let free = |m: &DenseMatrix<Self>, axis: usize| [m.n_rows(), m.n_cols()][1 - axis];
            let (n_rows, n_cols) = (free(a, a_axis), free(b, b_axis));
            if a.data().is_empty() || b.data().is_empty() {
                return Ok(DenseMatrix::zeros(n_rows, n_cols));
            }
            let lhs = Tensor::from_vec_col_major(vec![a.n_rows(), a.n_cols()], a.data().to_vec())
                .map_err(backend)?;
            let rhs = Tensor::from_vec_col_major(vec![b.n_rows(), b.n_cols()], b.data().to_vec())
                .map_err(backend)?;
            let config = DotGeneralConfig {
                lhs_contracting_dims: [a_axis].as_slice().into(),
                rhs_contracting_dims: [b_axis].as_slice().into(),
                lhs_batch_dims: Default::default(),
                rhs_batch_dims: Default::default(),
            };
            let out = engine
                .dot_general_read(
                    TensorRead::from_tensor(&lhs),
                    TensorRead::from_tensor(&rhs),
                    &config,
                )
                .map_err(backend)?;
            let data = out.as_slice::<Self>().map_err(backend)?.to_vec();
            Ok(DenseMatrix::from_vec(n_rows, n_cols, data))
        }

        fn eigh(
            engine: &mut CpuEngine,
            a: &DenseMatrix<Self>,
        ) -> Result<(Vec<f64>, DenseMatrix<Self>), BlocksError> {
            let n = a.n_rows();
            if n == 0 {
                return Ok((Vec::new(), DenseMatrix::zeros(0, 0)));
            }
            let t = Tensor::from_vec_col_major(vec![n, n], a.data().to_vec()).map_err(backend)?;
            let out = t.eigh(engine).map_err(backend)?;
            let values = out.values.as_slice::<f64>().map_err(backend)?.to_vec();
            let vectors = out.vectors.as_slice::<Self>().map_err(backend)?.to_vec();
            Ok((values, DenseMatrix::from_vec(n, n, vectors)))
        }

        fn solve(
            engine: &mut CpuEngine,
            a: &DenseMatrix<Self>,
            b: &[Self],
        ) -> Result<Option<Vec<Self>>, BlocksError> {
            if a.n_rows() == 0 && b.is_empty() {
                return Ok(Some(Vec::new()));
            }
            let lhs = Tensor::from_vec_col_major(vec![a.n_rows(), a.n_cols()], a.data().to_vec())
                .map_err(backend)?;
            let rhs = Tensor::from_vec_col_major(vec![b.len(), 1], b.to_vec()).map_err(backend)?;
            match lhs.solve(&rhs, engine) {
                Ok(x) => Ok(Some(x.as_slice::<Self>().map_err(backend)?.to_vec())),
                Err(e) if e.kind() == ErrorKind::NumericalFailure => Ok(None),
                Err(e) => Err(backend(e)),
            }
        }

        fn cholesky_inverse_adjoint(
            engine: &mut CpuEngine,
            a: &DenseMatrix<Self>,
        ) -> Result<DenseMatrix<Self>, BlocksError> {
            let n = a.n_rows();
            if n == 0 {
                return Ok(DenseMatrix::zeros(0, 0));
            }
            let t = Tensor::from_vec_col_major(vec![n, n], a.data().to_vec()).map_err(backend)?;
            let l = t.cholesky(engine).map_err(backend)?;
            let mut identity = vec![Self::zero(); n * n];
            for i in 0..n {
                identity[i + i * n] = Self::from(1.0);
            }
            let identity = Tensor::from_vec_col_major(vec![n, n], identity).map_err(backend)?;
            let options = TriangularSolveOptions::default().op(tenferro_linalg::MatOp::Adjoint);
            let x = l
                .triangular_solve_with(&identity, &options, engine)
                .map_err(backend)?;
            let data = x.as_slice::<Self>().map_err(backend)?.to_vec();
            Ok(DenseMatrix::from_vec(n, n, data))
        }
    };
}

impl KScalar for f64 {
    fn bloch_phase(q: [f64; 3], _cell: Cell) -> Self {
        assert_eq!(q, [0.0; 3], "the real Bloch sum exists only at Γ");
        1.0
    }

    fn add_scaled(acc: Self, phase: Self, value: f64) -> Self {
        acc + phase * value
    }

    fn scale_real(self, factor: f64) -> Self {
        self * factor
    }

    fn re_phase_mul(self, phase: Self) -> f64 {
        phase * self
    }

    fn is_finite(self) -> bool {
        f64::is_finite(self)
    }

    dense_ops!();
}

impl KScalar for Complex<f64> {
    fn bloch_phase(q: [f64; 3], cell: Cell) -> Self {
        let n = cell.get();
        let turns: f64 = (0..3).map(|i| q[i] * f64::from(n[i])).sum();
        let (sin, cos) = (TAU * turns).sin_cos();
        Complex::new(cos, sin)
    }

    fn add_scaled(acc: Self, phase: Self, value: f64) -> Self {
        acc + phase * value
    }

    fn scale_real(self, factor: f64) -> Self {
        self * factor
    }

    fn re_phase_mul(self, phase: Self) -> f64 {
        phase.re * self.re - phase.im * self.im
    }

    fn is_finite(self) -> bool {
        self.re.is_finite() && self.im.is_finite()
    }

    dense_ops!();
}
