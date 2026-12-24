//! Charge mixing: the vector space of the mixed quantity, the weight rules, the Pulay
//! coefficients and the stages of `Simple` and `RMM-DIIS` (`density-mixing.md` §4;
//! `data-structures.md` §6.5).
//!
//! The scalar control state (weight, previous squared norm, history) is replicated: it is updated
//! identically on every rank from reduced scalars, and the Pulay system is solved on rank 0 and
//! broadcast.

use std::collections::VecDeque;

use sphaira_blocks::{BlockMatrix, CpuEngine, DenseMatrix, KScalar};
use sphaira_comm::Comm;

use crate::error::ScfError;

#[cfg(test)]
mod tests;

/// A mixed quantity (`data-structures.md` §6.5): inner product with its metric, residual norm
/// with its own normalization, preconditioner and linear combinations.
pub trait MixVector: Clone {
    /// Inner product with the method's diagonal metric, over all ranks. Collective.
    ///
    /// # Errors
    ///
    /// If the vectors are incompatible with each other or with `comm`.
    fn inner<C: Comm>(&self, other: &Self, comm: &C) -> Result<f64, ScfError>;

    /// Squared norm `N` of `self` taken as a residual, with the method's normalization
    /// (`density-mixing.md` §4, "Residual norm"). Collective.
    ///
    /// # Errors
    ///
    /// Same as [`Self::inner`].
    fn residual_norm<C: Comm>(&self, comm: &C) -> Result<f64, ScfError> {
        self.inner(self, comm)
    }

    /// Elementwise preconditioner of the correction term (identity for block matrices).
    fn precondition_mut(&mut self) {}

    /// `self += alpha * x`.
    ///
    /// # Errors
    ///
    /// If the vectors are incompatible.
    fn axpy_mut(&mut self, alpha: f64, x: &Self) -> Result<(), ScfError>;

    /// `self *= alpha`.
    fn scale_mut(&mut self, alpha: f64);
}

/// The density matrix `ρ(L)` as mixed quantity: `N = Σ R²`, no normalization.
#[derive(Clone, Debug)]
pub struct DensityVector(pub BlockMatrix<f64>);

/// The Hamiltonian `H(L)` as mixed quantity: `N = Σ R² / N_atom`.
#[derive(Clone, Debug)]
pub struct HamiltonianVector(pub BlockMatrix<f64>);

impl MixVector for DensityVector {
    fn inner<C: Comm>(&self, other: &Self, comm: &C) -> Result<f64, ScfError> {
        Ok(self.0.inner_product(&other.0, comm)?)
    }

    fn axpy_mut(&mut self, alpha: f64, x: &Self) -> Result<(), ScfError> {
        Ok(self.0.axpy_mut(alpha, &x.0)?)
    }

    fn scale_mut(&mut self, alpha: f64) {
        self.0.scale_mut(alpha);
    }
}

impl MixVector for HamiltonianVector {
    fn inner<C: Comm>(&self, other: &Self, comm: &C) -> Result<f64, ScfError> {
        Ok(self.0.inner_product(&other.0, comm)?)
    }

    fn residual_norm<C: Comm>(&self, comm: &C) -> Result<f64, ScfError> {
        Ok(self.inner(self, comm)? / self.0.graph().n_atoms() as f64)
    }

    fn axpy_mut(&mut self, alpha: f64, x: &Self) -> Result<(), ScfError> {
        Ok(self.0.axpy_mut(alpha, &x.0)?)
    }

    fn scale_mut(&mut self, alpha: f64) {
        self.0.scale_mut(alpha);
    }
}

/// Automatic adjustment of the simple-mixing weight from the current squared norm `n0` and the
/// previous one `n1`, clipped to `[w_min, w_max]` (`density-mixing.md` §4, "Automatic weight
/// adjustment").
///
/// # Examples
///
/// ```
/// use sphaira_scf::adjust_weight;
///
/// // Residual halved: w * n1 / (n1 - n0) = 2 w, clipped to w_max.
/// assert_eq!(adjust_weight(0.3, 0.5, 1.0, 0.001, 0.4), 0.4);
/// // Residual tripled: w * n1 / (n1 + n0) = w / 4.
/// assert_eq!(adjust_weight(0.3, 3.0, 1.0, 0.001, 0.4), 0.075);
/// ```
pub fn adjust_weight(w: f64, n0: f64, n1: f64, w_min: f64, w_max: f64) -> f64 {
    let new = if n0 < n1 {
        w * n1 / (n1 - n0).max(1e-9)
    } else if n0 > n1 {
        w * n1 / (n1 + n0)
    } else {
        w
    };
    new.max(w_min).min(w_max)
}

/// Fraction `β` of the residual correction in the Pulay stage of `RMM-DIIS`
/// (`density-mixing.md` §4, table of `β`).
pub fn pulay_beta(n: f64) -> f64 {
    if n >= 1e-1 {
        0.5
    } else if n >= 1e-2 {
        0.6
    } else if n >= 1e-3 {
        0.7
    } else if n >= 1e-4 {
        0.8
    } else {
        1.0
    }
}

/// Pulay coefficients for the Gram matrix `a` (`m × m`, ordered newest first): the minimum of
/// `‖Σ α_m R_m‖` with `Σ α_m = 1`, from the bordered linear system (`density-mixing.md` §4,
/// "Pulay-type coefficients"). `A` is divided by its largest diagonal element, which does not
/// change `α`. A non-finite solution is replaced by `(0.1, 0.9)` for the newest two entries.
///
/// # Errors
///
/// If the dense backend fails.
///
/// # Examples
///
/// ```
/// use sphaira_blocks::CpuEngine;
/// use sphaira_scf::pulay_coefficients;
///
/// // Orthogonal residuals of squared norms 1 and 3: alpha is proportional to 1/norm.
/// let a = vec![vec![1.0, 0.0], vec![0.0, 3.0]];
/// let alpha = pulay_coefficients(&mut CpuEngine::serial(), &a)?;
/// assert!((alpha[0] - 0.75).abs() < 1e-12 && (alpha[1] - 0.25).abs() < 1e-12);
/// # Ok::<(), sphaira_scf::ScfError>(())
/// ```
pub fn pulay_coefficients(engine: &mut CpuEngine, a: &[Vec<f64>]) -> Result<Vec<f64>, ScfError> {
    let m = a.len();
    let fallback = || {
        let mut alpha = vec![0.0; m];
        if m == 1 {
            alpha[0] = 1.0;
        } else if m >= 2 {
            alpha[0] = 0.1;
            alpha[1] = 0.9;
        }
        alpha
    };
    let scale = (0..m).map(|i| a[i][i]).fold(0.0f64, f64::max);
    if m == 0 || !(scale.is_finite() && scale > 0.0) {
        return Ok(fallback());
    }
    let n = m + 1;
    let mut data = vec![0.0; n * n];
    for (i, row) in a.iter().enumerate() {
        for (j, &v) in row.iter().enumerate() {
            data[j * n + i] = v / scale;
        }
        data[m * n + i] = 1.0;
        data[i * n + m] = 1.0;
    }
    // The bordered matrix is symmetric: solve M y = e_m through its eigendecomposition.
    let (lambda, u) = f64::eigh(engine, &DenseMatrix::from_vec(n, n, data))?;
    let mut y = vec![0.0; m];
    for (k, &l) in lambda.iter().enumerate() {
        let column = u.column(k);
        let c = column[m] / l;
        for (yi, &ui) in y.iter_mut().zip(column) {
            *yi += c * ui;
        }
    }
    if y.iter().any(|v| !v.is_finite()) {
        return Ok(fallback());
    }
    Ok(y)
}

/// Mixing method (`scf.Mixing.Type`, the two methods of this scope).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MixingMethod {
    /// Simple mixing of the density matrix.
    Simple,
    /// Hamiltonian mixing for `n <= P/2`, then simple and Pulay mixing of the density matrix.
    RmmDiis,
}

/// `scf.Mixing.*` parameters (`density-mixing.md` §4, "Parameters and defaults").
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MixingParams {
    /// Method.
    pub method: MixingMethod,
    /// `scf.Init.Mixing.Weight`.
    pub init_weight: f64,
    /// `scf.Min.Mixing.Weight`.
    pub min_weight: f64,
    /// `scf.Max.Mixing.Weight`.
    pub max_weight: f64,
    /// `scf.Mixing.History`.
    pub history: usize,
    /// `scf.Mixing.StartPulay` (`P`).
    pub start_pulay: usize,
}

impl Default for MixingParams {
    fn default() -> Self {
        Self {
            method: MixingMethod::Simple,
            init_weight: 0.3,
            min_weight: 0.001,
            max_weight: 0.4,
            history: 5,
            start_pulay: 6,
        }
    }
}

/// The mixing state of one SCF run (`data-structures.md` §6.5).
///
/// Every iteration `n = 1, 2, ...` calls [`Self::mix_hamiltonian`] before the eigenproblem and,
/// unless converged, [`Self::mix_density`] after it.
#[derive(Debug)]
pub struct Mixer {
    params: MixingParams,
    weight: f64,
    /// Most recent squared residual norm `N`; 100 before the first iteration.
    norm: f64,
    h_previous: Option<HamiltonianVector>,
    rho_input: Option<DensityVector>,
    /// `(x_in, R)` of the density-matrix mixing iterations, newest first.
    history: VecDeque<(DensityVector, DensityVector)>,
    engine: CpuEngine,
}

impl Mixer {
    /// A fresh state.
    ///
    /// # Errors
    ///
    /// [`ScfError::Input`] for weights outside `0 < min <= max`, `history < 2`, or `RMM-DIIS`
    /// with `StartPulay < 4`.
    pub fn new(params: MixingParams) -> Result<Self, ScfError> {
        let bad = |detail: &str| {
            Err(ScfError::Input {
                detail: detail.to_string(),
            })
        };
        if !(params.min_weight > 0.0 && params.min_weight <= params.max_weight) {
            return bad("mixing weights need 0 < scf.Min.Mixing.Weight <= scf.Max.Mixing.Weight");
        }
        if !(params.init_weight > 0.0 && params.init_weight <= 1.0) {
            return bad("scf.Init.Mixing.Weight must lie in (0, 1]");
        }
        if params.history < 2 {
            return bad("scf.Mixing.History must be at least 2");
        }
        if params.method == MixingMethod::RmmDiis && params.start_pulay < 4 {
            return bad("RMM-DIIS needs scf.Mixing.StartPulay >= 4");
        }
        Ok(Self {
            params,
            weight: params.init_weight,
            norm: 100.0,
            h_previous: None,
            rho_input: None,
            history: VecDeque::new(),
            engine: CpuEngine::serial(),
        })
    }

    /// Most recent squared residual norm `N` (NormRD is its square root).
    pub fn norm(&self) -> f64 {
        self.norm
    }

    /// Current simple-mixing weight.
    pub fn weight(&self) -> f64 {
        self.weight
    }

    /// Whether iteration `n` mixes the Hamiltonian (`RMM-DIIS`, `n <= floor(P/2)`).
    pub fn mixes_hamiltonian(&self, n: usize) -> bool {
        self.params.method == MixingMethod::RmmDiis && n <= self.params.start_pulay / 2
    }

    fn adjust(&mut self, new_norm: f64) {
        self.weight = adjust_weight(
            self.weight,
            new_norm,
            self.norm,
            self.params.min_weight,
            self.params.max_weight,
        );
    }

    /// Stage before the eigenproblem of iteration `n`: replaces `h` by the mixed Hamiltonian in
    /// the Hamiltonian stage of `RMM-DIIS`, otherwise leaves it unchanged. Collective.
    ///
    /// # Errors
    ///
    /// Errors of the block operations.
    pub fn mix_hamiltonian<C: Comm>(
        &mut self,
        n: usize,
        h: &mut BlockMatrix<f64>,
        comm: &C,
    ) -> Result<(), ScfError> {
        if !self.mixes_hamiltonian(n) {
            return Ok(());
        }
        let current = HamiltonianVector(h.clone());
        match self.h_previous.take() {
            // First iteration: the new Hamiltonian as is, `N = 1`.
            None => self.norm = 1.0,
            Some(previous) => {
                let mut residual = current.clone();
                residual.axpy_mut(-1.0, &previous)?;
                let norm = residual.residual_norm(comm)?;
                self.adjust(norm);
                self.norm = norm;
                let mut mixed = previous;
                mixed.axpy_mut(self.weight, &residual)?;
                *h = mixed.0;
            }
        }
        self.h_previous = Some(HamiltonianVector(h.clone()));
        Ok(())
    }

    /// Stage after the convergence check of iteration `n`: the input density matrix of the next
    /// iteration from the output `rho_out`. Collective.
    ///
    /// # Errors
    ///
    /// Errors of the block operations and of the dense backend.
    pub fn mix_density<C: Comm>(
        &mut self,
        n: usize,
        rho_out: &BlockMatrix<f64>,
        comm: &C,
    ) -> Result<BlockMatrix<f64>, ScfError> {
        let output = DensityVector(rho_out.clone());
        // There is no input density matrix at iteration 1, and none is formed in the
        // Hamiltonian stage: the output of iteration 1 stays the stored input until the first
        // density-matrix mixing, while the next input density is the current output. The book
        // says only that the matrix is "not mixed"; this reading is the one that reproduces the
        // NormRD history of the Methane reference output.
        if n == 1 {
            self.norm = 1.0;
            self.rho_input = Some(output);
            return Ok(rho_out.clone());
        }
        if self.mixes_hamiltonian(n) {
            return Ok(rho_out.clone());
        }
        let input = self.rho_input.take().ok_or_else(|| ScfError::Input {
            detail: "mix_density must be called for every iteration from 1".to_string(),
        })?;
        let mut residual = output;
        residual.axpy_mut(-1.0, &input)?;
        let norm = residual.residual_norm(comm)?;
        let p = self.params.start_pulay;
        let simple = self.params.method == MixingMethod::Simple || n <= p;
        if self.params.method == MixingMethod::RmmDiis {
            self.history.push_front((input.clone(), residual.clone()));
            self.history.truncate(self.params.history);
        }
        let next = if simple {
            // At `n = P` the weight is fixed (not adjusted).
            if self.params.method == MixingMethod::Simple || n < p {
                self.adjust(norm);
            }
            let mut next = input;
            next.axpy_mut(self.weight, &residual)?;
            next
        } else {
            // Two entries at the first Pulay iteration, one more per iteration.
            let used = (n - p + 1).min(self.history.len());
            self.pulay_step(used, norm, comm)?
        };
        self.norm = norm;
        let out = next.0.clone();
        self.rho_input = Some(next);
        Ok(out)
    }

    fn pulay_step<C: Comm>(
        &mut self,
        used: usize,
        norm: f64,
        comm: &C,
    ) -> Result<DensityVector, ScfError> {
        let mut gram = vec![vec![0.0; used]; used];
        let residuals: Vec<_> = self.history.iter().take(used).map(|h| &h.1).collect();
        for (i, a) in residuals.iter().enumerate() {
            for (j, b) in residuals.iter().enumerate().take(i + 1) {
                let v = a.inner(b, comm)?;
                gram[i][j] = v;
                gram[j][i] = v;
            }
        }
        // Solved on rank 0 and broadcast: all ranks use bitwise the same coefficients.
        let mut alpha = vec![0.0; used];
        let mut failed = [0u64];
        if comm.rank() == 0 {
            match pulay_coefficients(&mut self.engine, &gram) {
                Ok(a) => alpha = a,
                Err(e) => {
                    failed = [1];
                    comm.bcast(0, &mut failed);
                    return Err(e);
                }
            }
        }
        comm.bcast(0, &mut failed);
        if failed[0] != 0 {
            return Err(ScfError::RemoteFailure);
        }
        comm.bcast(0, &mut alpha);

        let mut next = self.history[0].0.clone();
        next.scale_mut(alpha[0]);
        let mut correction = self.history[0].1.clone();
        correction.scale_mut(alpha[0]);
        for (a, (x, r)) in alpha.iter().zip(&self.history).skip(1) {
            next.axpy_mut(*a, x)?;
            correction.axpy_mut(*a, r)?;
        }
        correction.precondition_mut();
        next.axpy_mut(pulay_beta(norm), &correction)?;
        Ok(next)
    }
}
