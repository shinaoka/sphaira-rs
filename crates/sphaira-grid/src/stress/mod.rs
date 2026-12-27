//! Stress of the real-space grid terms (`energy-force.md`, "Stress"; `grid-poisson-xc.md` §4.5,
//! "Strain derivative of the fit").
//!
//! The stress is `Σ_γη = ∂U/∂ε_γη` (Hartree) under `r → (1 + ε) r`, applied to the lattice, the
//! atoms and the grid origin together with fixed division numbers, so the grid points move with
//! the cell. At a fixed density matrix, `UH1 + Uxc` (and `Una` with `scf.ProExpn.VNA off`) has
//! these parts:
//!
//! | Part | Function |
//! |---|---|
//! | volume: `δ_γη (UH1 + Uxc)`, plus `δ_γη Una` with `V_NA` on the grid | [`volume_stress`] |
//! | functions that move with the atoms | [`GridForces::stress`](crate::GridForces::stress) of the four grid force kernels |
//! | Hartree kernel: `4πΩ Σ_{G≠0} \|δñ(G)\|² G_γ G_η / G⁴` | [`PoissonSolver::hartree_stress`](crate::PoissonSolver::hartree_stress) |
//! | GGA: change of the discrete gradient at fixed grid values | [`compute_gga_gradient_stress`] |
//!
//! `Uxc` is the grid XC energy without the atomic-density correction, which has its own stress.
//! No part is symmetrized: for a symmetric strain, take `(Σ_γη + Σ_ηγ) / 2` of the sum of all
//! terms of the total energy.

use sphaira_comm::{Comm, Spin};

use crate::error::GridError;
use crate::field::RealField;
use crate::forces::agree_on_inputs;
use crate::plans::{HaloBuffer, HaloPlan};
use crate::xc::driver::{validate_functional_spin, validate_matching_fields};
use crate::xc::{GradFit27, XcFunctional, ZetaClampRule, eval_gga_pbe};

#[cfg(test)]
mod tests;

/// Volume term `δ_γη E` of a grid energy `E` (Hartree) (`energy-force.md`, "Stress"): a grid sum
/// is proportional to `det(1 + ε)`.
///
/// # Examples
///
/// ```
/// let stress = sphaira_grid::volume_stress(-1.5);
/// assert_eq!(stress, [[-1.5, 0.0, 0.0], [0.0, -1.5, 0.0], [0.0, 0.0, -1.5]]);
/// ```
pub fn volume_stress(energy: f64) -> [[f64; 3]; 3] {
    let mut stress = [[0.0; 3]; 3];
    for (axis, row) in stress.iter_mut().enumerate() {
        row[axis] = energy;
    }
    stress
}

/// Form of the GGA gradient stress (`energy-force.md`, "Contributions of each term", GGA).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum GgaStressForm {
    /// Strain derivative of the 27-point fit weights
    /// ([`GradFit27::strain_weights`]): the exact derivative of the discretized energy.
    #[default]
    Exact,
    /// `-ΔV Σ_p Σ_σ ∂_γ ñ_σ ∂e_xc/∂(∂_η ñ_σ)` with the 27-point gradients (TN23, Appendix A), for
    /// comparison with the reference only. It assumes that the discrete gradient transforms like a
    /// vector, which holds for a diagonal strain but not for a shear: the off-diagonal components
    /// have an error of `O(h²)`.
    Covariant,
}

/// GGA part of the XC stress (Hartree, indexed `[γ][η]`, not symmetrized) that remains at fixed
/// grid values (`energy-force.md`, "Contributions of each term", GGA; `grid-poisson-xc.md` §4.5,
/// "Strain derivative of the fit"):
///
/// ```text
/// Σ_γη = ΔV Σ_p Σ_σ Σ_a [∂e_xc/∂(∂_a ñ_σ)]_p (D^{γη}_a ñ_σ)_p
/// ```
///
/// Zero for the LDA functionals, for which `gga_ctx` is ignored. The arguments are those of
/// [`compute_xc_grid`](crate::compute_xc_grid) and must be the ones of the energy. Collective.
///
/// # Errors
///
/// * [`GridError::InvalidParameter`] if `functional` does not support the spin count of
///   `density` (`LdaCaPz` with `n_spin == 2`), or if `functional.is_gga()` and `gga_ctx` is
///   `None`.
/// * [`GridError::GridMismatch`] if `density`, `pcc_density`, the halo plan or the step vectors of
///   the fit disagree, or if the ranks passed different spin counts.
/// * [`GridError::CommMismatch`] if `comm` disagrees with the fields.
/// * [`GridError::PeerRankFailed`] if one of the above happened on another rank only.
pub fn compute_gga_gradient_stress<C: Comm>(
    comm: &C,
    functional: XcFunctional,
    density: &RealField,
    pcc_density: &RealField,
    gga_ctx: Option<(&HaloPlan, &GradFit27)>,
    zeta_clamp: ZetaClampRule,
    form: GgaStressForm,
) -> Result<[[f64; 3]; 3], GridError> {
    let valid = validate_functional_spin(functional, density.n_spin())
        .and_then(|()| validate_matching_fields(comm, density, pcc_density, true))
        .and_then(|()| validate_gga_context(functional, density, gga_ctx))
        .map(|()| density.n_spin());
    let n_spin = agree_on_inputs(comm, valid)?;
    let (true, Some((halo_plan, fit))) = (functional.is_gga(), gga_ctx) else {
        return Ok([[0.0; 3]; 3]);
    };

    let mut n_tilde = density.clone();
    n_tilde.axpy_mut(1.0, pcc_density)?;
    let mut halos = Vec::with_capacity(n_spin);
    for s in 0..n_spin {
        let mut halo = HaloBuffer::zeros(halo_plan);
        halo_plan.exchange_into(comm, &n_tilde, Spin::new(s), &mut halo)?;
        halos.push(halo);
    }

    // n_spin == 1 stores one of two equal channels.
    let g_s = if n_spin == 1 { 2.0 } else { 1.0 };
    let dv = density.spec().voxel_volume();
    match form {
        GgaStressForm::Exact => {
            // moments[a][d] = Σ_p Σ_σ ∂e/∂(∂_a ñ_σ)(r_p) ñ_σ(r_p + d); the strain weights do not
            // depend on the point, so they are applied after the sum.
            let mut local = [[0.0f64; 27]; 3];
            for_each_gga_point(density, &halos, fit, zeta_clamp, |stencil, _, de_dgrad| {
                for (row, f) in local.iter_mut().zip(de_dgrad) {
                    for (dst, v) in row.iter_mut().zip(stencil) {
                        *dst += f * v;
                    }
                }
            });
            let mut moments = [[0.0f64; 27]; 3];
            comm.allreduce_ordered(local.as_flattened(), moments.as_flattened_mut());
            // contraction-kernel-ok: nine sums of 81 products, once per call.
            Ok(fit.strain_weights().map(|row| {
                row.map(|weights| {
                    let sum: f64 = weights
                        .as_flattened()
                        .iter()
                        .zip(moments.as_flattened())
                        .map(|(w, m)| w * m)
                        .sum();
                    g_s * dv * sum
                })
            }))
        }
        GgaStressForm::Covariant => {
            let mut local = [[0.0f64; 3]; 3];
            for_each_gga_point(density, &halos, fit, zeta_clamp, |_, grad, de_dgrad| {
                for (row, g) in local.iter_mut().zip(grad) {
                    for (dst, f) in row.iter_mut().zip(de_dgrad) {
                        *dst -= g * f;
                    }
                }
            });
            let mut sum = [[0.0f64; 3]; 3];
            comm.allreduce_ordered(local.as_flattened(), sum.as_flattened_mut());
            Ok(sum.map(|row| row.map(|x| g_s * dv * x)))
        }
    }
}

fn validate_gga_context(
    functional: XcFunctional,
    density: &RealField,
    gga_ctx: Option<(&HaloPlan, &GradFit27)>,
) -> Result<(), GridError> {
    if !functional.is_gga() {
        return Ok(());
    }
    let Some((halo_plan, fit)) = gga_ctx else {
        return Err(GridError::InvalidParameter {
            detail: "the GGA stress requires Some((halo_plan, grad_fit))".to_string(),
        });
    };
    if halo_plan.rank() != density.rank() || halo_plan.grid_partition() != density.partition() {
        return Err(GridError::GridMismatch {
            detail: "HaloPlan partition or rank does not match density RealField".to_string(),
        });
    }
    if fit.step_vectors() != density.spec().step_vectors() {
        return Err(GridError::GridMismatch {
            detail: "GradFit27 step vectors do not match density RealField".to_string(),
        });
    }
    Ok(())
}

/// Calls `visit(stencil of ñ_σ, ∇ñ_σ, ∂e_xc/∂∇ñ_σ)` for every local grid point and stored spin
/// channel, in a fixed order. `halos` holds `ñ_σ` per stored channel.
fn for_each_gga_point(
    density: &RealField,
    halos: &[HaloBuffer],
    fit: &GradFit27,
    zeta_clamp: ZetaClampRule,
    mut visit: impl FnMut(&[f64; 27], [f64; 3], [f64; 3]),
) {
    // Entry (0, 0, 0) of the stencil.
    const CENTER: usize = 13;
    let n_spin = halos.len();
    let down = n_spin - 1;
    let valence = [Spin::new(0), Spin::new(down)].map(|s| density.spin_slice(s));
    let [l0, l1, l2] = density.local_shape();
    let mut point = 0usize;
    for i0 in 0..l0 {
        for i1 in 0..l1 {
            for i2 in 0..l2 {
                // INVARIANT: n_spin is 1 or 2 (`RealField`), so both channels are set; for
                // n_spin == 1 they are equal.
                let mut stencils = [[0.0f64; 27]; 2];
                for (stencil, halo) in stencils.iter_mut().zip(halos) {
                    *stencil = halo.stencil_27([i0, i1, i2]);
                }
                let (up, dn) = (&stencils[0], &stencils[down]);
                let grads = [fit.eval_stencil(up), fit.eval_stencil(dn)];
                let gga = eval_gga_pbe(
                    valence[0][point] + valence[1][point],
                    up[CENTER],
                    dn[CENTER],
                    grads[0],
                    grads[1],
                    zeta_clamp,
                );
                for s in 0..n_spin {
                    visit(&stencils[s], grads[s], gga.de_dgrad[s]);
                }
                point += 1;
            }
        }
    }
}
