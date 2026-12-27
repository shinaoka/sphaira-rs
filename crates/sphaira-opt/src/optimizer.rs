//! Pure-function geometry optimizer (`geometry-md.md` §4.1–§4.11, §11).

use serde::{Deserialize, Serialize};

use crate::bfgs::{
    bfgs_update_hessian, bfgs_update_hessian_rf_compatible, bfgs_update_inverse_hessian,
};
use crate::error::OptError;
use crate::gdiis::{GdiisResult, HistoryPoint, gdiis};
use crate::hessian::InitialHessian;
use crate::linalg::{dot, eigh_symmetric, identity, mat_vec};
use crate::rf::rf_step;
use crate::rule::{
    CartesianConvergence, CartesianConvergenceKind, ConvergenceRule, DisplacementRule,
    MaxComponentDisplacement,
};

const MAX_DISPLACEMENT: f64 = 0.5;
const SD_S0: f64 = 82.6822 * 82.6822 / 1822.888;
const SD_INITIAL: f64 = 1.0 / (1.5 * 0.529177249);
const SD_MIN_FACTOR: f64 = 0.04;
const SD_MAX_FACTOR: f64 = 15.0;
const EF_PREFACTOR_INITIAL: f64 = 2.0;
const EF_PREFACTOR_DECAY: f64 = 0.95;
const RF_REBUILD_PERIOD: usize = 30;
const EF_BOUND_SMALL_ATOMS: f64 = 0.10;
const EF_BOUND_LARGE_ATOMS: f64 = 0.005;
const EF_SMALL_ATOM_LIMIT: usize = 4;

/// Geometry optimization method (`geometry-md.md` §3, §4.2–§4.8).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum OptimizationMethod {
    /// Steepest descent with the adaptive prefactor (`Opt`, §4.2).
    Opt,
    /// GDIIS with an identity Hessian (`DIIS`, §4.4).
    Diis,
    /// GDIIS with a BFGS inverse Hessian (`BFGS`, §4.5).
    Bfgs,
    /// GDIIS with a BFGS Hessian and rational-function step (`RF`, §4.6).
    Rf,
    /// GDIIS with a BFGS Hessian and eigenvalue-following step (`EF`, §4.7).
    Ef,
}

/// Behavior on the compatibility-table rows that concern optimization
/// (`geometry-md.md` §11, "Requirements for implementations").
///
/// The energy compared between steps is supplied by the caller as the `energy` argument of
/// [`Optimizer::step`]. In [`Self::Recommended`] the caller passes the electronic free energy
/// (the quantity whose derivatives are the forces); in [`Self::Compatible`] it passes `Utot`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CompatibilityMode {
    /// Recommended (default): skip RF's BFGS update on violated curvature, discard the history
    /// and fall back to steepest descent on singular GDIIS, and compare the caller-supplied free
    /// energy.
    Recommended,
    /// Compatible with the existing implementation: clamp RF's denominators to `1e-10` and
    /// continue, end as converged on singular GDIIS, and compare `Utot`.
    Compatible,
}

/// Configuration of the optimizer.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OptimizerConfig {
    /// Optimization method.
    pub method: OptimizationMethod,
    /// Compatibility-mode behavior (§11).
    pub mode: CompatibilityMode,
    /// Convergence threshold `MD.Opt.criterion` in Hartree/bohr (default `0.0003`).
    pub criterion: f64,
    /// GDIIS history length `MD.Opt.DIIS.History` (default `2`, at most `19`).
    pub history_length: usize,
    /// First quasi-Newton step `MD.Opt.StartDIIS` (default `1`).
    pub start_diis: usize,
    /// Steps before switching stages `MD.Opt.EveryDIIS` (default `200000`).
    pub every_diis: usize,
    /// Number of atoms `N` in the problem (used by DIIS's `r` and EF's eigenvalue bound).
    pub n_atoms: usize,
}

impl OptimizerConfig {
    /// Creates a configuration with the default values of §4.8 and §4.1.
    ///
    /// # Examples
    ///
    /// ```
    /// use sphaira_opt::{OptimizationMethod, OptimizerConfig};
    ///
    /// let config = OptimizerConfig::new(OptimizationMethod::Bfgs, 3);
    /// assert_eq!(config.criterion, 0.0003);
    /// assert_eq!(config.history_length, 2);
    /// assert_eq!(config.start_diis, 1);
    /// ```
    pub fn new(method: OptimizationMethod, n_atoms: usize) -> Self {
        Self {
            method,
            mode: CompatibilityMode::Recommended,
            criterion: 0.0003,
            history_length: 2,
            start_diis: 1,
            every_diis: 200000,
            n_atoms,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) enum Stage {
    SteepestDescent,
    QuasiNewton,
}

/// Mutable optimizer state, serialized as a whole for restarts (`geometry-md.md` §4.11).
#[derive(Clone, PartialEq, Serialize, Deserialize)]
pub struct OptimizerState {
    step: usize,
    stage: Stage,
    stage_step: usize,
    sd_prefactor: f64,
    energy_history: Vec<f64>,
    prev_step_energy: Option<f64>,
    ef_prefactor: f64,
    history: Vec<HistoryPoint>,
    inverse_hessian: Option<Vec<f64>>,
    hessian: Option<Vec<f64>>,
    last_max_force: f64,
    last_max_displacement: f64,
}

impl std::fmt::Debug for OptimizerState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OptimizerState")
            .field("step", &self.step)
            .field("stage", &self.stage)
            .field("stage_step", &self.stage_step)
            .field("sd_prefactor", &self.sd_prefactor)
            .field("energy_history_len", &self.energy_history.len())
            .field("prev_step_energy", &self.prev_step_energy)
            .field("ef_prefactor", &self.ef_prefactor)
            .field("history_len", &self.history.len())
            .field(
                "inverse_hessian_len",
                &self.inverse_hessian.as_ref().map(Vec::len),
            )
            .field("hessian_len", &self.hessian.as_ref().map(Vec::len))
            .field("last_max_force", &self.last_max_force)
            .field("last_max_displacement", &self.last_max_displacement)
            .finish()
    }
}

impl OptimizerState {
    /// Cumulative number of completed steps `n` (`geometry-md.md` §4.11).
    pub fn step_count(&self) -> usize {
        self.step
    }

    /// Step number `k` within the current stage (`geometry-md.md` §4.8).
    pub fn stage_step(&self) -> usize {
        self.stage_step
    }

    /// Current steepest-descent prefactor `s` (bohr²/Hartree).
    pub fn steepest_descent_prefactor(&self) -> f64 {
        self.sd_prefactor
    }

    /// Current EF prefactor `f` (`geometry-md.md` §4.7).
    pub fn ef_prefactor(&self) -> f64 {
        self.ef_prefactor
    }

    /// Maximum force measured on the last non-converged step.
    pub fn last_max_force(&self) -> f64 {
        self.last_max_force
    }

    /// Maximum displacement of the last step.
    pub fn last_max_displacement(&self) -> f64 {
        self.last_max_displacement
    }

    /// Current RF/EF Hessian `H`, column-major, if one has been built.
    pub fn hessian(&self) -> Option<&[f64]> {
        self.hessian.as_deref()
    }

    /// Current BFGS inverse Hessian `H^{-1}`, column-major, if one has been built.
    pub fn inverse_hessian(&self) -> Option<&[f64]> {
        self.inverse_hessian.as_deref()
    }
}

/// Result of one optimizer step.
#[derive(Clone, Debug, PartialEq)]
pub enum StepOutcome {
    /// The convergence criterion is satisfied; the coordinates are not updated.
    Converged,
    /// The next coordinate vector `x_{n+1}`.
    Next(Vec<f64>),
}

/// Pure-function optimizer over a general vector of variables.
///
/// `C` is the convergence rule and `D` the displacement rule; `H` builds the initial Hessian.
/// For Cartesian atomic coordinates use [`CartesianOptimizer`] and [`Self::new_cartesian`].
///
/// # Examples
///
/// ```
/// use sphaira_opt::{
///     IdentityHessian, OptimizationMethod, OptimizerConfig, StepOutcome,
///     CartesianOptimizer,
/// };
///
/// let config = OptimizerConfig::new(OptimizationMethod::Bfgs, 1);
/// let mut opt = CartesianOptimizer::new_cartesian(
///     config,
///     vec![false; 3],
///     IdentityHessian,
/// )?;
/// // A quadratic U = 0.5 |x - x*|^2 with x* = [0.4, 0, 0] and gradient x - x*.
/// let x = vec![0.0, 0.0, 0.0];
/// let g = vec![-0.4, 0.0, 0.0];
/// let StepOutcome::Next(next) = opt.step(&x, &g, 0.08)? else {
///     panic!("the gradient is not converged");
/// };
/// assert!((next[0] - 0.4).abs() < 1e-12);
/// # Ok::<(), sphaira_opt::OptError>(())
/// ```
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Optimizer<C, D, H> {
    config: OptimizerConfig,
    fixed: Vec<bool>,
    convergence: C,
    displacement: D,
    initial_hessian: H,
    state: OptimizerState,
}

/// Cartesian `3N`-dimensional optimizer using the rules of §4.1.
pub type CartesianOptimizer<H> = Optimizer<CartesianConvergence, MaxComponentDisplacement, H>;

impl<H: InitialHessian> CartesianOptimizer<H> {
    /// Creates a Cartesian optimizer with the §4.1 convergence rule selected by the method and
    /// the per-component maximum-displacement rule.
    ///
    /// # Errors
    ///
    /// * [`OptError::DimensionMismatch`] if `fixed.len() != 3 * config.n_atoms`.
    /// * Any error of [`Optimizer::new`].
    ///
    /// # Examples
    ///
    /// ```
    /// use sphaira_opt::{CartesianOptimizer, IdentityHessian, OptimizationMethod, OptimizerConfig};
    ///
    /// let config = OptimizerConfig::new(OptimizationMethod::Opt, 1);
    /// let opt = CartesianOptimizer::new_cartesian(config, vec![false; 3], IdentityHessian)?;
    /// assert_eq!(opt.dimension(), 3);
    /// # Ok::<(), sphaira_opt::OptError>(())
    /// ```
    pub fn new_cartesian(
        config: OptimizerConfig,
        fixed: Vec<bool>,
        initial_hessian: H,
    ) -> Result<Self, OptError> {
        let expected = 3 * config.n_atoms;
        if fixed.len() != expected {
            return Err(OptError::DimensionMismatch {
                name: "fixed",
                expected,
                found: fixed.len(),
            });
        }
        let kind = match config.method {
            OptimizationMethod::Opt => CartesianConvergenceKind::MaxAtomNorm,
            OptimizationMethod::Diis
            | OptimizationMethod::Bfgs
            | OptimizationMethod::Rf
            | OptimizationMethod::Ef => CartesianConvergenceKind::MaxComponent,
        };
        Self::new(
            config,
            fixed,
            CartesianConvergence::new(kind),
            MaxComponentDisplacement,
            initial_hessian,
        )
    }
}

impl<C: ConvergenceRule, D: DisplacementRule, H: InitialHessian> Optimizer<C, D, H> {
    /// Creates an optimizer from its configuration, fixed-component mask, rules and Hessian
    /// model.
    ///
    /// # Errors
    ///
    /// * [`OptError::InvalidConfig`] if `n_atoms == 0`, the criterion is not a positive finite
    ///   number, the history length is outside `1..=19`, or a stage length is zero.
    /// * [`OptError::InvalidConfig`] if the variable dimension is zero.
    ///
    /// # Examples
    ///
    /// ```
    /// use sphaira_opt::{
    ///     CartesianConvergence, CartesianConvergenceKind, IdentityHessian, MaxComponentDisplacement,
    ///     OptimizationMethod, Optimizer, OptimizerConfig,
    /// };
    ///
    /// let config = OptimizerConfig::new(OptimizationMethod::Diis, 1);
    /// let opt = Optimizer::new(
    ///     config,
    ///     vec![false; 3],
    ///     CartesianConvergence::new(CartesianConvergenceKind::MaxComponent),
    ///     MaxComponentDisplacement,
    ///     IdentityHessian,
    /// )?;
    /// assert_eq!(opt.dimension(), 3);
    /// # Ok::<(), sphaira_opt::OptError>(())
    /// ```
    pub fn new(
        config: OptimizerConfig,
        fixed: Vec<bool>,
        convergence: C,
        displacement: D,
        initial_hessian: H,
    ) -> Result<Self, OptError> {
        if config.n_atoms == 0 {
            return Err(OptError::InvalidConfig {
                detail: "n_atoms must be positive".into(),
            });
        }
        if !config.criterion.is_finite() || config.criterion <= 0.0 {
            return Err(OptError::InvalidConfig {
                detail: format!(
                    "criterion {} must be a positive finite number",
                    config.criterion
                ),
            });
        }
        if config.history_length == 0 || config.history_length > 19 {
            return Err(OptError::InvalidConfig {
                detail: format!("history_length {} must be in 1..=19", config.history_length),
            });
        }
        if config.start_diis == 0 {
            return Err(OptError::InvalidConfig {
                detail: "start_diis must be at least 1".into(),
            });
        }
        if config.every_diis == 0 {
            return Err(OptError::InvalidConfig {
                detail: "every_diis must be at least 1".into(),
            });
        }
        if fixed.is_empty() {
            return Err(OptError::InvalidConfig {
                detail: "the variable vector must not be empty".into(),
            });
        }
        let stage = if config.method == OptimizationMethod::Opt || config.start_diis > 1 {
            Stage::SteepestDescent
        } else {
            Stage::QuasiNewton
        };
        let state = OptimizerState {
            step: 0,
            stage,
            stage_step: 0,
            sd_prefactor: SD_INITIAL,
            energy_history: Vec::new(),
            prev_step_energy: None,
            ef_prefactor: EF_PREFACTOR_INITIAL,
            history: Vec::new(),
            inverse_hessian: None,
            hessian: None,
            last_max_force: 0.0,
            last_max_displacement: 0.0,
        };
        Ok(Self {
            config,
            fixed,
            convergence,
            displacement,
            initial_hessian,
            state,
        })
    }

    /// Configuration of this optimizer.
    pub fn config(&self) -> &OptimizerConfig {
        &self.config
    }

    /// Current optimizer state.
    pub fn state(&self) -> &OptimizerState {
        &self.state
    }

    /// Fixed-component mask of the variable vector.
    pub fn fixed(&self) -> &[bool] {
        &self.fixed
    }

    /// Dimension of the variable vector.
    pub fn dimension(&self) -> usize {
        self.fixed.len()
    }

    /// Advances the optimizer by one SCF step.
    ///
    /// The optimizer receives the current coordinates `x`, gradient `gradient` and `energy`
    /// (the free energy in [`CompatibilityMode::Recommended`], `Utot` in
    /// [`CompatibilityMode::Compatible`]), and returns either [`StepOutcome::Converged`] or the
    /// next coordinates. Fixed components are never modified.
    ///
    /// # Errors
    ///
    /// * [`OptError::DimensionMismatch`] if `x` or `gradient` does not match the optimizer
    ///   dimension.
    /// * [`OptError::NonFiniteInput`] if `x`, `gradient` or `energy` is not finite.
    /// * [`OptError::InternalState`] if the serialized state is missing a Hessian required by
    ///   the method.
    /// * [`OptError::Backend`] or [`OptError::RfStepFailure`] from the dense linear algebra.
    ///
    /// # Examples
    ///
    /// ```
    /// use sphaira_opt::{
    ///     CartesianOptimizer, IdentityHessian, OptimizationMethod, OptimizerConfig, StepOutcome,
    /// };
    ///
    /// let config = OptimizerConfig::new(OptimizationMethod::Diis, 1);
    /// let mut opt = CartesianOptimizer::new_cartesian(
    ///     config,
    ///     vec![false; 3],
    ///     IdentityHessian,
    /// )?;
    /// let outcome = opt.step(&[0.0, 0.0, 0.0], &[1e-5, 0.0, 0.0], 0.0)?;
    /// assert_eq!(outcome, StepOutcome::Converged);
    /// # Ok::<(), sphaira_opt::OptError>(())
    /// ```
    pub fn step(
        &mut self,
        x: &[f64],
        gradient: &[f64],
        energy: f64,
    ) -> Result<StepOutcome, OptError> {
        let dim = self.fixed.len();
        if x.len() != dim {
            return Err(OptError::DimensionMismatch {
                name: "coordinates",
                expected: dim,
                found: x.len(),
            });
        }
        if gradient.len() != dim {
            return Err(OptError::DimensionMismatch {
                name: "gradient",
                expected: dim,
                found: gradient.len(),
            });
        }
        if let Some(index) = x.iter().position(|v| !v.is_finite()) {
            return Err(OptError::NonFiniteInput {
                name: "coordinates",
                index,
            });
        }
        if let Some(index) = gradient.iter().position(|v| !v.is_finite()) {
            return Err(OptError::NonFiniteInput {
                name: "gradient",
                index,
            });
        }
        if !energy.is_finite() {
            return Err(OptError::NonFiniteInput {
                name: "energy",
                index: 0,
            });
        }

        let mut g = gradient.to_vec();
        for (i, &is_fixed) in self.fixed.iter().enumerate() {
            if is_fixed {
                g[i] = 0.0;
            }
        }

        let n = self.state.step + 1;
        let max_force = self.convergence.max_force(x, &g);
        if max_force < self.config.criterion {
            self.state.last_max_force = max_force;
            return Ok(StepOutcome::Converged);
        }

        self.advance_stage(n);
        let current = HistoryPoint {
            x: x.to_vec(),
            g: g.clone(),
        };
        self.push_history(current.clone());
        let k = self.state.stage_step + 1;

        if self.state.stage == Stage::SteepestDescent {
            let next = self.steepest_descent_step(x, &g, energy, n, k, max_force);
            self.commit_step(n, k, energy, max_force, &next, x);
            return Ok(StepOutcome::Next(next));
        }

        let p = k.min(self.config.history_length);
        let start = self.state.history.len().saturating_sub(p);
        let gdiis_result = gdiis(&self.state.history[start..])?;
        let Some(result) = gdiis_result else {
            if self.config.mode == CompatibilityMode::Compatible {
                self.state.history.pop();
                self.state.last_max_force = max_force;
                return Ok(StepOutcome::Converged);
            }
            self.state.history.clear();
            let next = self.steepest_descent_step(x, &g, energy, n, 1, max_force);
            self.commit_step(n, 1, energy, max_force, &next, x);
            self.state.history.clear();
            self.enter_qn();
            return Ok(StepOutcome::Next(next));
        };

        let next = self.quasi_newton_next(&result, x, &g, energy, k)?;
        self.commit_step(n, k, energy, max_force, &next, x);
        Ok(StepOutcome::Next(next))
    }

    fn advance_stage(&mut self, n: usize) {
        if self.config.method == OptimizationMethod::Opt {
            return;
        }
        if n < self.config.start_diis {
            return;
        }
        if n == self.config.start_diis && self.state.stage == Stage::SteepestDescent {
            self.enter_qn();
        } else if self.state.stage_step >= self.config.every_diis {
            match self.state.stage {
                Stage::SteepestDescent => self.enter_qn(),
                Stage::QuasiNewton => self.enter_sd(),
            }
        }
    }

    fn enter_sd(&mut self) {
        self.state.stage = Stage::SteepestDescent;
        self.state.stage_step = 0;
        self.state.sd_prefactor = SD_INITIAL;
    }

    fn enter_qn(&mut self) {
        self.state.stage = Stage::QuasiNewton;
        self.state.stage_step = 0;
        self.state.ef_prefactor = EF_PREFACTOR_INITIAL;
        self.state.inverse_hessian = None;
        self.state.hessian = None;
    }

    fn push_history(&mut self, point: HistoryPoint) {
        let cap = self.config.history_length.max(2);
        self.state.history.push(point);
        if self.state.history.len() > cap {
            let excess = self.state.history.len() - cap;
            self.state.history.drain(0..excess);
        }
    }

    fn steepest_descent_step(
        &mut self,
        x: &[f64],
        g: &[f64],
        energy: f64,
        n: usize,
        k: usize,
        max_force: f64,
    ) -> Vec<f64> {
        if k == 1 {
            self.state.sd_prefactor = SD_INITIAL;
        } else {
            let mut s = self.state.sd_prefactor;
            if let Some(&last) = self.state.energy_history.last() {
                if energy > last {
                    s /= 2.0;
                } else if self.state.energy_history.len() >= 2 {
                    let previous = self.state.energy_history[self.state.energy_history.len() - 2];
                    if last < previous && energy < last && n % 4 == 1 {
                        s *= 2.5;
                    }
                }
            }
            let min = SD_MIN_FACTOR * SD_S0;
            let max = SD_MAX_FACTOR * SD_S0;
            self.state.sd_prefactor = s.clamp(min, max);
        }
        let s = self.state.sd_prefactor;
        let scale = if s * max_force > MAX_DISPLACEMENT {
            MAX_DISPLACEMENT / (s * max_force)
        } else {
            1.0
        };
        let dim = x.len();
        let mut dx = vec![0.0; dim];
        for i in 0..dim {
            if !self.fixed[i] {
                dx[i] = -scale * s * g[i];
            }
        }
        self.assemble_next(x, &dx, x)
    }

    fn quasi_newton_next(
        &mut self,
        result: &GdiisResult,
        x: &[f64],
        g: &[f64],
        energy: f64,
        k: usize,
    ) -> Result<Vec<f64>, OptError> {
        let dim = x.len();
        let update =
            match self.config.method {
                OptimizationMethod::Opt => {
                    return Err(OptError::InternalState {
                        detail: "method Opt has no quasi-Newton stage".into(),
                    });
                }
                OptimizationMethod::Diis => {
                    let norm = result.g_tilde.iter().map(|v| v * v).sum::<f64>().sqrt();
                    let r = norm / self.config.n_atoms as f64;
                    let alpha = if r > 1e-2 {
                        0.2
                    } else if r > 1e-3 {
                        0.3
                    } else if r > 1e-4 {
                        0.4
                    } else if r > 1e-5 {
                        0.5
                    } else if r > 1e-6 {
                        0.6
                    } else {
                        0.7
                    };
                    result.g_tilde.iter().map(|v| -alpha * v).collect()
                }
                OptimizationMethod::Bfgs => {
                    if k == 1 {
                        self.state.inverse_hessian = Some(identity(dim));
                    } else {
                        let (dx_step, dg_step) = self.raw_difference(x, g);
                        let previous = self.state.inverse_hessian.as_ref().ok_or_else(|| {
                            OptError::InternalState {
                                detail: "BFGS inverse Hessian is missing at step k > 1".into(),
                            }
                        })?;
                        let updated =
                            bfgs_update_inverse_hessian(previous, &dx_step, &dg_step, dim)?;
                        self.state.inverse_hessian = Some(updated);
                    }
                    let h_inv = self.state.inverse_hessian.as_ref().ok_or_else(|| {
                        OptError::InternalState {
                            detail: "BFGS inverse Hessian is missing".into(),
                        }
                    })?;
                    let h_g = mat_vec(h_inv, &result.g_tilde, dim);
                    h_g.into_iter().map(|v| -v).collect()
                }
                OptimizationMethod::Rf => {
                    let h =
                        if k % RF_REBUILD_PERIOD == 1 {
                            self.initial_hessian.build(x, &self.fixed)?
                        } else {
                            let (dx_step, dg_step) = self.raw_difference(x, g);
                            let previous = self.state.hessian.as_ref().ok_or_else(|| {
                                OptError::InternalState {
                                    detail: "RF Hessian is missing at step k > 1".into(),
                                }
                            })?;
                            match self.config.mode {
                                CompatibilityMode::Recommended => {
                                    let dx_dg = dot(&dx_step, &dg_step);
                                    let h_dx = mat_vec(previous, &dx_step, dim);
                                    let dx_h_dx = dot(&dx_step, &h_dx);
                                    if dx_dg <= 0.0 || dx_h_dx <= 0.0 {
                                        previous.clone()
                                    } else {
                                        bfgs_update_hessian(previous, &dx_step, &dg_step, dim)?
                                    }
                                }
                                CompatibilityMode::Compatible => bfgs_update_hessian_rf_compatible(
                                    previous, &dx_step, &dg_step, dim,
                                ),
                            }
                        };
                    let step = rf_step(&h, &result.g_tilde, dim)?;
                    self.state.hessian = Some(h);
                    step.step
                }
                OptimizationMethod::Ef => {
                    if k == 1 {
                        let h = self.initial_hessian.build(x, &self.fixed)?;
                        self.state.hessian = Some(h);
                        self.state.ef_prefactor = EF_PREFACTOR_INITIAL;
                    } else {
                        let (dx_step, dg_step) = self.raw_difference(x, g);
                        if dot(&dx_step, &dg_step) > 0.0 {
                            let previous = self.state.hessian.as_ref().ok_or_else(|| {
                                OptError::InternalState {
                                    detail: "EF Hessian is missing at step k > 1".into(),
                                }
                            })?;
                            let updated = bfgs_update_hessian(previous, &dx_step, &dg_step, dim)?;
                            self.state.hessian = Some(updated);
                        }
                        if let Some(previous_energy) = self.state.prev_step_energy
                            && energy > previous_energy
                        {
                            self.state.ef_prefactor *= EF_PREFACTOR_DECAY;
                        }
                    }
                    let h = self
                        .state
                        .hessian
                        .as_ref()
                        .ok_or_else(|| OptError::InternalState {
                            detail: "EF Hessian is missing".into(),
                        })?;
                    let (values, vectors) = eigh_symmetric(h, dim)?;
                    let bound = if self.config.n_atoms <= EF_SMALL_ATOM_LIMIT {
                        EF_BOUND_SMALL_ATOMS
                    } else {
                        EF_BOUND_LARGE_ATOMS
                    };
                    let mut step = vec![0.0; dim];
                    // contraction-kernel-ok: apply the clamped inverse Hessian in the eigenbasis of
                    // the small optimizer Hessian (dimension 3N).
                    for mode in 0..dim {
                        let mut coeff = 0.0;
                        for i in 0..dim {
                            coeff += vectors[i + mode * dim] * result.g_tilde[i];
                        }
                        let lambda = values[mode].max(bound);
                        let scaled = coeff / lambda;
                        for i in 0..dim {
                            step[i] += vectors[i + mode * dim] * scaled;
                        }
                    }
                    let f = self.state.ef_prefactor;
                    for v in step.iter_mut() {
                        *v *= -f;
                    }
                    step
                }
            };
        // Cap the total displacement from the current x, not only the update around x_tilde:
        // GDIIS can place x_tilde far from x even when the gradient-derived update is small.
        let mut total_dx = vec![0.0; dim];
        for i in 0..dim {
            if !self.fixed[i] {
                total_dx[i] = (result.x_tilde[i] + update[i]) - x[i];
            }
        }
        let max_disp = self.displacement.max_displacement(x, &total_dx);
        if max_disp > MAX_DISPLACEMENT {
            let scale = MAX_DISPLACEMENT / max_disp;
            for value in &mut total_dx {
                *value *= scale;
            }
        }
        Ok(self.assemble_next(x, &total_dx, x))
    }

    fn raw_difference(&self, x: &[f64], g: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let len = self.state.history.len();
        let previous = &self.state.history[len - 2];
        let dx: Vec<f64> = x
            .iter()
            .zip(previous.x.iter())
            .map(|(a, b)| a - b)
            .collect();
        let dg: Vec<f64> = g
            .iter()
            .zip(previous.g.iter())
            .map(|(a, b)| a - b)
            .collect();
        (dx, dg)
    }

    fn assemble_next(&self, base: &[f64], delta: &[f64], original_x: &[f64]) -> Vec<f64> {
        let mut next = original_x.to_vec();
        for i in 0..next.len() {
            if !self.fixed[i] {
                next[i] = base[i] + delta[i];
            }
        }
        next
    }

    fn commit_step(
        &mut self,
        n: usize,
        k: usize,
        energy: f64,
        max_force: f64,
        next: &[f64],
        original_x: &[f64],
    ) {
        let mut diff = vec![0.0; original_x.len()];
        for i in 0..original_x.len() {
            if !self.fixed[i] {
                diff[i] = next[i] - original_x[i];
            }
        }
        let max_displacement = self.displacement.max_displacement(original_x, &diff);
        self.state.stage_step = k;
        self.state.step = n;
        self.state.last_max_force = max_force;
        self.state.last_max_displacement = max_displacement;
        if n >= 2 {
            self.state.energy_history.push(energy);
            if self.state.energy_history.len() > 2 {
                let excess = self.state.energy_history.len() - 2;
                self.state.energy_history.drain(0..excess);
            }
        }
        self.state.prev_step_energy = Some(energy);
    }
}
