//! Cartesian derivative helpers shared by the two-center force and stress kernels.
//!
//! The radial derivative of the two-center integrals uses `j_L'(x)`
//! (`two-center-overlap-kinetic.md`, "Derivatives with respect to the interatomic vector";
//! `neutral-atom.md` §7.2).

use sphaira_atomdata::spherical_bessel_j;

/// Derivative `j_l'(x) = d j_l / dx` for `x >= 0`.
///
/// Uses the same power-series threshold as [`spherical_bessel_j`] so that the small-`x`
/// derivative stays finite and accurate, and the recurrence identity
/// `j_l'(x) = (l / x) j_l(x) - j_{l+1}(x)` away from zero.
pub(crate) fn spherical_bessel_j_derivative(l: usize, x: f64) -> f64 {
    if x == 0.0 {
        return if l == 1 { 1.0 / 3.0 } else { 0.0 };
    }
    if x < (l as f64).max(0.5) {
        let mut pref = 1.0;
        for k in 1..=l {
            pref *= x / (2 * k + 1) as f64;
        }
        let mut term = pref;
        let mut deriv = if l == 0 { 0.0 } else { (l as f64) * term / x };
        let h = -0.5 * x * x;
        for k in 1..200 {
            term *= h / (k as f64 * (2 * l + 2 * k + 1) as f64);
            deriv += ((l + 2 * k) as f64) * term / x;
            if term.abs() < 1e-17 * deriv.abs().max(1e-300) {
                break;
            }
        }
        return deriv;
    }
    let jl = spherical_bessel_j(l, x);
    let jlp1 = spherical_bessel_j(l + 1, x);
    (l as f64) * jl / x - jlp1
}

/// Adds the strain derivative `(∂U/∂τ_γ) τ_η` of a function of one interatomic vector `τ` to
/// `stress[γ][η]` (`energy-force.md`, "Stress": "Definition").
pub(crate) fn strain_derivative_add_into(
    stress: &mut [[f64; 3]; 3],
    du_dtau: [f64; 3],
    tau: [f64; 3],
) {
    for (row, &g) in stress.iter_mut().zip(&du_dtau) {
        for (x, &t) in row.iter_mut().zip(&tau) {
            *x += g * t;
        }
    }
}
