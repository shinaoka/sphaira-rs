//! Variable-space rules for convergence and maximum displacement (`geometry-md.md` §4.1, §4.10).
//!
//! The optimizer works on a general vector of variables. A [`ConvergenceRule`] maps the
//! gradient to the maximum-force quantity of §4.1, and a [`DisplacementRule`] maps a step vector
//! to the maximum displacement of §4.1. Both receive the current variable vector so that a
//! caller can implement lattice-plus-fractional coordinates (the reuse intended by #105).

use serde::{Deserialize, Serialize};

/// Maps a gradient vector to the maximum-force quantity compared with `MD.Opt.criterion`
/// (`geometry-md.md` §4.1).
///
/// Fixed components are already zeroed by the optimizer before this is called.
pub trait ConvergenceRule {
    /// Maximum-force measure for the current variables `x` and sanitized gradient `gradient`.
    fn max_force(&self, x: &[f64], gradient: &[f64]) -> f64;
}

/// Maps a step vector to the maximum displacement compared with `0.5` bohr
/// (`geometry-md.md` §4.1).
///
/// Fixed components are already zeroed by the optimizer before this is called.
pub trait DisplacementRule {
    /// Maximum-displacement measure for the update `dx` at the base point `x`.
    fn max_displacement(&self, x: &[f64], dx: &[f64]) -> f64;
}

/// Convergence quantity used by the Cartesian optimizers (`geometry-md.md` §4.1).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CartesianConvergenceKind {
    /// `max_I ||g_I||`: per-atom vector magnitude, used by `Opt`.
    MaxAtomNorm,
    /// `max_{I,alpha} |g_{I,alpha}|`: per-component magnitude, used by `DIIS`, `BFGS`, `RF`, `EF`.
    MaxComponent,
}

/// Convergence rule for a `3N`-dimensional Cartesian coordinate vector (`geometry-md.md` §4.1).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CartesianConvergence {
    kind: CartesianConvergenceKind,
}

impl CartesianConvergence {
    /// Creates a Cartesian convergence rule of the given kind.
    pub fn new(kind: CartesianConvergenceKind) -> Self {
        Self { kind }
    }

    /// The configured kind.
    pub fn kind(&self) -> CartesianConvergenceKind {
        self.kind
    }
}

impl ConvergenceRule for CartesianConvergence {
    fn max_force(&self, _x: &[f64], gradient: &[f64]) -> f64 {
        match self.kind {
            CartesianConvergenceKind::MaxAtomNorm => gradient
                .as_chunks::<3>()
                .0
                .iter()
                .map(|g| (g[0] * g[0] + g[1] * g[1] + g[2] * g[2]).sqrt())
                .fold(0.0f64, f64::max),
            CartesianConvergenceKind::MaxComponent => {
                gradient.iter().map(|g| g.abs()).fold(0.0f64, f64::max)
            }
        }
    }
}

/// Maximum per-component displacement `max_i |dx_i|` in bohr (`geometry-md.md` §4.1).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MaxComponentDisplacement;

impl DisplacementRule for MaxComponentDisplacement {
    fn max_displacement(&self, _x: &[f64], dx: &[f64]) -> f64 {
        dx.iter().map(|d| d.abs()).fold(0.0f64, f64::max)
    }
}
