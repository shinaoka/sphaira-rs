//! Charge mixing: the vector space of the mixed quantity, the weight rules, the Kerker metric,
//! the Pulay coefficients and the stages of `Simple`, `RMM-DIIS`, `Kerker` and `RMM-DIISK`
//! (`density-mixing.md` §4; `data-structures.md` §6.2, §6.5).
//!
//! The scalar control state (weight, previous squared norm, history) is replicated: it is updated
//! identically on every rank from reduced scalars, and the Pulay system is solved on rank 0 and
//! broadcast.

use std::collections::VecDeque;

use sphaira_blocks::{BlockMatrix, CpuEngine, DenseMatrix, KScalar};
use sphaira_comm::Comm;
use sphaira_grid::{MixingRecipField, RecipField};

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

    /// Elementwise preconditioner of the correction term (identity for block matrices;
    /// `1 / √K(G)` for reciprocal-space density).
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

/// Automatic determination of `scf.Kerker.factor` (`γ`) from the reciprocal lattice vectors
/// `b_1, b_2, b_3` (`b_i · a_j = 2π δ_{ij}`) (`density-mixing.md` §4, "Automatic determination of
/// the Kerker factor").
///
/// ```
/// use std::f64::consts::TAU;
/// use sphaira_scf::{auto_kerker_factor, kerker_q0};
///
/// // Cubic cell of side 10 bohr: b_i = 2π/10 -> q_0 = 0.5 bohr^-1.
/// let b = TAU / 10.0;
/// let recip = [[b, 0.0, 0.0], [0.0, b, 0.0], [0.0, 0.0, b]];
/// assert!((kerker_q0(&recip, None) - 0.5).abs() < 1e-14);
/// assert!((auto_kerker_factor(&recip) * b - 0.5).abs() < 1e-14);
/// ```
pub fn auto_kerker_factor(reciprocal_lattice: &[[f64; 3]; 3]) -> f64 {
    let norm = |v: [f64; 3]| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    let b1 = norm(reciprocal_lattice[0]);
    let b2 = norm(reciprocal_lattice[1]);
    let b3 = norm(reciprocal_lattice[2]);
    let b_min = b1.min(b2).min(b3);
    let b_bar = (b1 + b2 + b3) / 3.0;
    let delta_b = ((b2 - b1).abs() + (b3 - b2).abs() + (b1 - b3).abs()) / 3.0;
    (0.5 / b_min) * (2.0 * delta_b / b_bar + 1.0)
}

/// Screening wavevector `q_0 = γ b_min` in bohr⁻¹ (`density-mixing.md` §4, "Kerker mixing" and
/// "Automatic determination of the Kerker factor").
///
/// Uses `factor` if `Some(γ)`, otherwise [`auto_kerker_factor`].
pub fn kerker_q0(reciprocal_lattice: &[[f64; 3]; 3], factor: Option<f64>) -> f64 {
    let norm = |v: [f64; 3]| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    let b_min = norm(reciprocal_lattice[0])
        .min(norm(reciprocal_lattice[1]))
        .min(norm(reciprocal_lattice[2]));
    let gamma = factor.unwrap_or_else(|| auto_kerker_factor(reciprocal_lattice));
    gamma * b_min
}

/// Kerker diagonal metric `K_η(G) = (G² + q_0²) / (G² + (η q_0)²)` for `G ≠ 0`, and `g0_weight`
/// at `G = 0` (`density-mixing.md` §4, "Kerker mixing" and "RMM-DIISK").
pub fn kerker_metric(g_sq: f64, is_zero_g: bool, q0: f64, eta: f64, g0_weight: f64) -> f64 {
    if is_zero_g {
        g0_weight
    } else {
        let q0_sq = q0 * q0;
        let eta_q0 = eta * q0;
        (g_sq + q0_sq) / (g_sq + eta_q0 * eta_q0)
    }
}

/// Diagonal metric and norm normalization for reciprocal-space density mixing
/// (`density-mixing.md` §4; `data-structures.md` §6.5).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RecipMetric {
    /// Screening wavevector `q_0` in bohr⁻¹.
    pub q0: f64,
    /// Long-wavelength regularization `η` (`0.2` for `Kerker`, `0.1` for `RMM-DIISK` Pulay).
    pub eta: f64,
    /// Metric weight at `G = 0` (`1.0` for `Kerker`, `0.5` for `RMM-DIISK` Pulay).
    pub g0_weight: f64,
    /// Whether `residual_norm` divides by `N_s` in addition to `N_g`
    /// (`false`: `1 / N_g` for `Kerker`; `true`: `1 / (N_g N_s)` for `RMM-DIISK` Pulay).
    pub divide_by_n_spin: bool,
}

impl RecipMetric {
    /// Metric of `Kerker` and of `RMM-DIISK` before Pulay starts: `K_{0.2}(G)` with
    /// `K_{0.2}(0) = 1` and norm normalization `1 / N_g`.
    pub fn kerker(q0: f64) -> Self {
        Self {
            q0,
            eta: 0.2,
            g0_weight: 1.0,
            divide_by_n_spin: false,
        }
    }

    /// Metric of the Pulay stage of `RMM-DIISK`: `K_{0.1}(G)` with `K_{0.1}(0) = 0.5` and norm
    /// normalization `1 / (N_g N_s)`.
    pub fn rmm_diisk(q0: f64) -> Self {
        Self {
            q0,
            eta: 0.1,
            g0_weight: 0.5,
            divide_by_n_spin: true,
        }
    }

    /// Per-`G` weight `K_η(G)` for integer wavenumbers `k` and Cartesian reciprocal vector `g`.
    pub fn weight(self, k: [isize; 3], g: [f64; 3]) -> f64 {
        let is_zero_g = k == [0, 0, 0];
        let g_sq = g[0] * g[0] + g[1] * g[1] + g[2] * g[2];
        kerker_metric(g_sq, is_zero_g, self.q0, self.eta, self.g0_weight)
    }
}

/// Reciprocal-space density `ñ(G)` (in the unnormalized forward-DFT convention of
/// `density-mixing.md` §4) paired with its Kerker metric, implementing [`MixVector`]
/// (`data-structures.md` §6.2, §6.5).
#[derive(Clone, Debug)]
pub struct RecipDensityVector {
    field: MixingRecipField,
    metric: RecipMetric,
}

impl RecipDensityVector {
    /// Wraps an unnormalized reciprocal-space density field with `metric`.
    pub fn new(field: MixingRecipField, metric: RecipMetric) -> Self {
        Self { field, metric }
    }

    /// Converts a canonical normalized [`RecipField`] (`1 / N_g`) into the mixing convention and
    /// pairs it with `metric` (`data-structures.md` §6.2).
    pub fn from_recip_field(field: &RecipField, metric: RecipMetric) -> Self {
        Self {
            field: field.to_mixing_unnormalized(),
            metric,
        }
    }

    /// Converts back to the canonical normalized [`RecipField`] (`1 / N_g`).
    pub fn into_recip_field(self) -> RecipField {
        self.field.into_normalized()
    }

    /// Underlying unnormalized reciprocal field.
    pub fn field(&self) -> &MixingRecipField {
        &self.field
    }

    /// Metric used by inner products, norm normalization and preconditioning.
    pub fn metric(&self) -> RecipMetric {
        self.metric
    }

    /// Divides every mode by the metric `K(G)` (used for Kerker-type steps between Pulay steps
    /// when `scf.Mixing.EveryPulay > 1`, where `G = 0` gets `1 / 0.5 = 2`, and for the `N > 1`
    /// Pulay correction of `RMM-DIISK`).
    pub fn divide_by_metric_mut(&mut self) {
        let metric = self.metric;
        self.field
            .apply_real_multiplier_mut(|k, g| 1.0 / metric.weight(k, g));
    }
}

impl MixVector for RecipDensityVector {
    fn inner<C: Comm>(&self, other: &Self, comm: &C) -> Result<f64, ScfError> {
        if self.metric != other.metric {
            return Err(ScfError::Input {
                detail: "RecipDensityVector operands have different Kerker metrics".to_string(),
            });
        }
        let metric = self.metric;
        Ok(self
            .field
            .weighted_inner_product(comm, &other.field, |k, g| metric.weight(k, g))?)
    }

    fn residual_norm<C: Comm>(&self, comm: &C) -> Result<f64, ScfError> {
        let raw = self.inner(self, comm)?;
        let n_g = self.field.spec().n_points() as f64;
        let denom = if self.metric.divide_by_n_spin {
            n_g * self.field.n_spin() as f64
        } else {
            n_g
        };
        Ok(raw / denom)
    }

    fn precondition_mut(&mut self) {
        let metric = self.metric;
        self.field
            .apply_real_multiplier_mut(|k, g| 1.0 / metric.weight(k, g).sqrt());
    }

    fn axpy_mut(&mut self, alpha: f64, x: &Self) -> Result<(), ScfError> {
        if self.metric != x.metric {
            return Err(ScfError::Input {
                detail: "RecipDensityVector operands have different Kerker metrics".to_string(),
            });
        }
        Ok(self.field.axpy_mut(alpha, &x.field)?)
    }

    fn scale_mut(&mut self, alpha: f64) {
        self.field.scale_mut(alpha);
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

/// Fraction `β` of the residual correction in the Pulay stage of `RMM-DIISK` and `RMM-DIISV`
/// (`density-mixing.md` §4, table of `β`).
pub fn pulay_beta_recip(n: f64) -> f64 {
    if n >= 1e-2 {
        0.5
    } else if n >= 1e-4 {
        0.6
    } else if n >= 1e-6 {
        0.7
    } else if n >= 1e-8 {
        0.8
    } else if n >= 1e-10 {
        0.9
    } else {
        1.0
    }
}

/// Pulay coefficients for the Gram matrix `a` (`m × m`, ordered newest first): the minimum of
/// `‖Σ α_m R_m‖` with `Σ α_m = 1`, from the bordered linear system (`density-mixing.md` §4,
/// "Pulay-type coefficients"). `A` is divided by its largest diagonal element, which does not
/// change `α`. The system is solved by LU with partial pivoting; a singular system or a non-finite
/// solution is replaced by `(0.1, 0.9)` for the newest two entries.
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
    // The system is small: solve M y = e_m directly.
    let mut rhs = vec![0.0; n];
    rhs[m] = 1.0;
    let Some(mut y) = f64::solve(engine, &DenseMatrix::from_vec(n, n, data), &rhs)? else {
        return Ok(fallback());
    };
    // The last unknown is the Lagrange multiplier.
    y.truncate(m);
    if y.iter().any(|v| !v.is_finite()) {
        return Ok(fallback());
    }
    Ok(y)
}

/// Pulay coefficient solver for `used` history entries: builds the Gram matrix from the collective
/// inner products `inner(i, j)`, solves on rank 0 and broadcasts `α` so all ranks use bitwise
/// identical coefficients (`data-structures.md` §6.5).
fn pulay_solve<C: Comm>(
    engine: &mut CpuEngine,
    used: usize,
    mut inner: impl FnMut(usize, usize) -> Result<f64, ScfError>,
    comm: &C,
) -> Result<Vec<f64>, ScfError> {
    let mut gram = vec![vec![0.0; used]; used];
    for (i, j) in (0..used).flat_map(|i| (0..=i).map(move |j| (i, j))) {
        let v = inner(i, j)?;
        gram[i][j] = v;
        gram[j][i] = v;
    }
    // Solved on rank 0 and broadcast: all ranks use bitwise the same coefficients.
    let mut alpha = vec![0.0; used];
    let mut failed = [0u64];
    if comm.rank() == 0 {
        match pulay_coefficients(engine, &gram) {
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
    Ok(alpha)
}

/// Linear combination `Σ α_m v_m` of non-empty slice `vs` with weights `alpha`.
fn linear_combine<V: MixVector>(alpha: &[f64], vs: &[V]) -> Result<V, ScfError> {
    let mut acc = vs[0].clone();
    acc.scale_mut(alpha[0]);
    for (&a, v) in alpha.iter().zip(vs).skip(1) {
        acc.axpy_mut(a, v)?;
    }
    Ok(acc)
}

/// Mixing method (`scf.Mixing.Type`, `density-mixing.md` §4).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MixingMethod {
    /// Simple mixing of the density matrix.
    Simple,
    /// Hamiltonian mixing for `n <= P/2`, then simple and Pulay mixing of the density matrix.
    RmmDiis,
    /// Kerker mixing of the reciprocal-space density `ñ(G)`.
    Kerker,
    /// Kerker mixing for `n < P`, then Pulay mixing of `ñ(G)` with the `K_{0.1}` metric.
    RmmDiisk,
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
    /// `scf.Mixing.EveryPulay` (`E`, interval of Pulay steps in `RMM-DIISK`).
    pub every_pulay: usize,
    /// `scf.Kerker.factor` (`γ`); `None` selects automatic determination from the reciprocal
    /// lattice.
    pub kerker_factor: Option<f64>,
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
            every_pulay: 1,
            kerker_factor: None,
        }
    }
}

/// One iteration of the reciprocal-space history.
///
/// The book stores `√K(G) R~(G)` (`density-mixing.md` §4, "RMM-DIISK"). Here `R~` and the metric
/// that gives `K` are kept apart and every product with `√K` is formed as a single multiplier: a
/// half spectrum can only average a multiplier over a conjugate pair, which have different `K` on a
/// Nyquist plane of a skew cell, and two averaged factors do not equal the averaged product.
#[derive(Debug)]
struct RecipEntry {
    /// Input density `ñ_in`.
    input: MixingRecipField,
    /// Unweighted residual `R~`.
    residual: MixingRecipField,
    /// Metric of the stage that produced the entry.
    metric: RecipMetric,
}

/// The mixing state of one SCF run (`data-structures.md` §6.5).
///
/// For density-matrix methods (`Simple`, `RMM-DIIS`), every iteration `n = 1, 2, ...` calls
/// [`Self::mix_hamiltonian`] before the eigenproblem and, unless converged, [`Self::mix_density`]
/// after it. For reciprocal-space methods (`Kerker`, `RMM-DIISK`), it calls
/// [`Self::mix_recip_density`] after the output grid density is Fourier-transformed.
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
    /// Reciprocal-space density mixing iterations, newest first.
    recip_history: VecDeque<RecipEntry>,
    /// Pulay coefficients of the most recent Pulay step (if any).
    last_pulay_alpha: Option<Vec<f64>>,
    engine: CpuEngine,
}

impl Mixer {
    /// A fresh state.
    ///
    /// # Errors
    ///
    /// [`ScfError::Input`] for weights outside `0 < min <= max`, `init_weight` outside `(0, 1]`,
    /// `history < 2`, `every_pulay == 0`, non-positive `kerker_factor`, `RMM-DIIS` with
    /// `StartPulay < 4`, or `RMM-DIISK` with `StartPulay < 3`.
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
        if params.every_pulay == 0 {
            return bad("scf.Mixing.EveryPulay must be at least 1");
        }
        if let Some(gamma) = params.kerker_factor
            && !(gamma.is_finite() && gamma > 0.0)
        {
            return bad("scf.Kerker.factor must be finite and positive");
        }
        if params.method == MixingMethod::RmmDiis && params.start_pulay < 4 {
            return bad("RMM-DIIS needs scf.Mixing.StartPulay >= 4");
        }
        if params.method == MixingMethod::RmmDiisk && params.start_pulay < 3 {
            return bad("RMM-DIISK needs scf.Mixing.StartPulay >= 3");
        }
        Ok(Self {
            params,
            weight: params.init_weight,
            norm: 100.0,
            h_previous: None,
            rho_input: None,
            history: VecDeque::new(),
            recip_history: VecDeque::new(),
            last_pulay_alpha: None,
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

    /// Pulay coefficients of the most recent Pulay step, or `None` if the last step was not a
    /// Pulay step.
    pub fn last_pulay_coefficients(&self) -> Option<&[f64]> {
        self.last_pulay_alpha.as_deref()
    }

    /// Whether this method mixes the reciprocal-space grid density (`Kerker` or `RMM-DIISK`).
    pub fn mixes_recip_density(&self) -> bool {
        matches!(
            self.params.method,
            MixingMethod::Kerker | MixingMethod::RmmDiisk
        )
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
        self.last_pulay_alpha = None;
        Ok(())
    }

    /// Stage after the convergence check of iteration `n` for density-matrix methods (`Simple`,
    /// `RMM-DIIS`): the input density matrix of the next iteration from the output `rho_out`.
    /// Collective.
    ///
    /// # Errors
    ///
    /// [`ScfError::Input`] if called on a reciprocal-space method or out of order; errors of the
    /// block operations and of the dense backend.
    pub fn mix_density<C: Comm>(
        &mut self,
        n: usize,
        rho_out: &BlockMatrix<f64>,
        comm: &C,
    ) -> Result<BlockMatrix<f64>, ScfError> {
        if self.mixes_recip_density() {
            return Err(ScfError::Input {
                detail: "mix_density applies to Simple/RMM-DIIS; use mix_recip_density for Kerker/RMM-DIISK"
                    .to_string(),
            });
        }
        let output = DensityVector(rho_out.clone());
        // There is no input density matrix at iteration 1, and none is formed in the
        // Hamiltonian stage: the output of iteration 1 stays the stored input until the first
        // density-matrix mixing, while the next input density is the current output. The book
        // says only that the matrix is "not mixed"; this reading is the one that reproduces the
        // NormRD history of the Methane reference output.
        if n == 1 {
            self.norm = 1.0;
            self.rho_input = Some(output);
            self.last_pulay_alpha = None;
            return Ok(rho_out.clone());
        }
        if self.mixes_hamiltonian(n) {
            self.last_pulay_alpha = None;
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
            self.last_pulay_alpha = None;
            let mut next = input;
            next.axpy_mut(self.weight, &residual)?;
            next
        } else {
            // Two entries at the first Pulay iteration, one more per iteration.
            let used = (n - p + 1).min(self.history.len());
            let xs: Vec<_> = self
                .history
                .iter()
                .take(used)
                .map(|h| h.0.clone())
                .collect();
            let rs: Vec<_> = self
                .history
                .iter()
                .take(used)
                .map(|h| h.1.clone())
                .collect();
            let alpha = pulay_solve(
                &mut self.engine,
                rs.len(),
                |i, j| rs[i].inner(&rs[j], comm),
                comm,
            )?;
            let mut next = linear_combine(&alpha, &xs)?;
            let mut correction = linear_combine(&alpha, &rs)?;
            correction.precondition_mut();
            next.axpy_mut(pulay_beta(norm), &correction)?;
            self.last_pulay_alpha = Some(alpha);
            next
        };
        self.norm = norm;
        let out = next.0.clone();
        self.rho_input = Some(next);
        Ok(out)
    }

    /// Stage after the convergence check of iteration `n` for reciprocal-space methods (`Kerker`,
    /// `RMM-DIISK`): returns the next input density `ñ_in(G)` in the canonical normalized
    /// [`RecipField`] convention (`density-mixing.md` §4, "Kerker mixing" and "RMM-DIISK").
    /// Collective.
    ///
    /// At `n = 1` the input is kept as is with `N = 1` (`density-mixing.md` §4 `[Convention]`).
    ///
    /// # Errors
    ///
    /// [`ScfError::Input`] if called on a density-matrix method or if `n == 0`; errors of the
    /// reciprocal field operations and of the dense backend.
    pub fn mix_recip_density<C: Comm>(
        &mut self,
        n: usize,
        n_in: &RecipField,
        n_out: &RecipField,
        comm: &C,
    ) -> Result<RecipField, ScfError> {
        if !self.mixes_recip_density() {
            return Err(ScfError::Input {
                detail: "mix_recip_density applies to Kerker/RMM-DIISK; use mix_density for Simple/RMM-DIIS"
                    .to_string(),
            });
        }
        if n == 0 {
            return Err(ScfError::Input {
                detail: "SCF iteration number n must be >= 1".to_string(),
            });
        }
        // First iteration keeps the input density as is, `N = 1` (`density-mixing.md` §4).
        if n == 1 {
            self.norm = 1.0;
            self.last_pulay_alpha = None;
            return Ok(n_in.clone());
        }

        let q0 = kerker_q0(n_in.spec().reciprocal_lattice(), self.params.kerker_factor);
        let in_mix = n_in.to_mixing_unnormalized();
        let mut res_mix = n_out.to_mixing_unnormalized();
        res_mix.axpy_mut(-1.0, &in_mix)?;

        let p = self.params.start_pulay;
        let in_pulay = self.params.method == MixingMethod::RmmDiisk && n >= p;

        if !in_pulay {
            let metric = RecipMetric::kerker(q0);
            let mut residual = RecipDensityVector::new(res_mix, metric);
            let norm = residual.residual_norm(comm)?;
            if self.params.method == MixingMethod::RmmDiisk {
                self.recip_history.push_front(RecipEntry {
                    input: in_mix.clone(),
                    residual: residual.field.clone(),
                    metric,
                });
                self.recip_history.truncate(self.params.history);
            }
            self.adjust(norm);
            self.norm = norm;
            self.last_pulay_alpha = None;
            residual.precondition_mut();
            let mut next = RecipDensityVector::new(in_mix, metric);
            next.axpy_mut(self.weight, &residual)?;
            return Ok(next.into_recip_field());
        }

        let metric = RecipMetric::rmm_diisk(q0);
        let mut residual = RecipDensityVector::new(res_mix, metric);
        let norm = residual.residual_norm(comm)?;
        self.recip_history.push_front(RecipEntry {
            input: in_mix.clone(),
            residual: residual.field.clone(),
            metric,
        });
        self.recip_history.truncate(self.params.history);

        let do_pulay = (n - p).is_multiple_of(self.params.every_pulay);
        let next = if do_pulay {
            // Each Pulay step resets `w` to `max(0.1 w_max, w_min)` for any subsequent Kerker
            // step (`density-mixing.md` §4, "RMM-DIISK").
            self.weight = (0.1 * self.params.max_weight).max(self.params.min_weight);
            // History count (`density-mixing.md` §4, "RMM-DIISK"): use all accumulated entries
            // when `P <= 6` (starting at `min(P - 1, h)`), or start at 2 and grow by 1 per
            // iteration when `P > 6`.
            let used = if p <= 6 {
                self.recip_history.len()
            } else {
                (n - p + 2).min(self.recip_history.len())
            };
            let entries: Vec<_> = self.recip_history.iter().take(used).collect();
            // `(√K_i R~_i, √K_j R~_j)`: one weight `√(K_i K_j)` per mode, which is `K` when both
            // entries have the same metric.
            let alpha = pulay_solve(
                &mut self.engine,
                entries.len(),
                |i, j| {
                    let (a, b) = (entries[i], entries[j]);
                    Ok(a.residual
                        .weighted_inner_product(comm, &b.residual, |k, g| {
                            (a.metric.weight(k, g) * b.metric.weight(k, g)).sqrt()
                        })?)
                },
                comm,
            )?;
            // The `√K`-weighted residuals are combined and divided back by `√K_{0.1}` (`N <= 1`)
            // or by `K_{0.1}` (`N > 1`, giving an extra `1 / √K_{0.1}` suppression of long
            // wavelengths).
            let corrections: Vec<_> = entries
                .iter()
                .map(|entry| {
                    let mut r = RecipDensityVector::new(entry.residual.clone(), metric);
                    r.field.apply_real_multiplier_mut(|k, g| {
                        let stored = entry.metric.weight(k, g);
                        let current = metric.weight(k, g);
                        if norm > 1.0 {
                            stored.sqrt() / current
                        } else {
                            (stored / current).sqrt()
                        }
                    });
                    r
                })
                .collect();
            let xs: Vec<_> = entries
                .iter()
                .map(|entry| RecipDensityVector::new(entry.input.clone(), metric))
                .collect();
            let mut next = linear_combine(&alpha, &xs)?;
            let correction = linear_combine(&alpha, &corrections)?;
            next.axpy_mut(pulay_beta_recip(norm), &correction)?;
            self.last_pulay_alpha = Some(alpha);
            next
        } else {
            self.adjust(norm);
            self.last_pulay_alpha = None;
            residual.divide_by_metric_mut();
            let mut next = RecipDensityVector::new(in_mix, metric);
            next.axpy_mut(self.weight, &residual)?;
            next
        };
        self.norm = norm;
        Ok(next.into_recip_field())
    }
}
