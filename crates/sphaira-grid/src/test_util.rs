//! Helpers shared by the unit tests and (through `#[path]`) the integration tests.

/// Largest of the absolute residuals `residuals`, or `0.0` if there are none.
///
/// `f64::max` ignores a `NaN` operand, so a plain fold would let a `NaN` residual pass a gate.
///
/// # Panics
///
/// If any residual is `NaN` or infinite.
pub(crate) fn max_finite_residual(residuals: impl IntoIterator<Item = f64>) -> f64 {
    residuals.into_iter().fold(0.0f64, |max, r| {
        assert!(r.is_finite(), "non-finite residual: {r}");
        max.max(r)
    })
}
