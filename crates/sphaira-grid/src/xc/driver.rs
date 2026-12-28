//! Distributed grid XC driver and grid energy evaluators `UH1` and `Uxc`
//! (`grid-poisson-xc.md` §4.1–§4.5, §4.7; `energy-force.md`, "Terms evaluated on the grid" and
//! "Atomic-density correction to exchange-correlation", book commit `d84ae9d`).
//!
//! - Physics kernels in [`crate::xc::functionals`] and [`crate::xc::gradient`] never communicate.
//! - [`compute_xc_grid`] is a thin driver that communicates only through [`HaloPlan`] (for GGA
//!   two-pass gradients/divergences) and [`Comm::allreduce_ordered`] (for deterministic energy
//!   reductions).

use std::sync::Arc;

use sphaira_comm::{Comm, Spin};

use crate::error::GridError;
use crate::field::RealField;
use crate::plans::{HaloBuffer, HaloPlan};
use crate::xc::correction::AtomicXcCorrection;
use crate::xc::functionals::{
    PW_PBE_DENSITY_THRESHOLD, XcFunctional, ZetaClampRule, eval_gga_pbe, eval_lda_ca_pz,
    eval_lsda_ca_pz, eval_lsda_pw92,
};
use crate::xc::gradient::GgaGradient;

/// Per-spin and total exchange-correlation energy (Hartree) (`energy-force.md`, "Terms evaluated
/// on the grid" and "Atomic-density correction to exchange-correlation").
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct XcEnergy {
    /// Spin-up XC energy `Uxc0` (Ha). For unpolarized calculations `u_xc0 == u_xc1 == 0.5 * total`.
    pub u_xc0: f64,
    /// Spin-down XC energy `Uxc1` (Ha).
    pub u_xc1: f64,
    /// Total XC energy `Uxc = Uxc0 + Uxc1` (Ha).
    pub total: f64,
}

impl XcEnergy {
    /// Applies an optional constant atomic-density correction `ΔE_xc^(0)` (half to each spin
    /// channel, `energy-force.md`).
    pub fn with_correction(self, correction: Option<&AtomicXcCorrection>) -> Self {
        match correction {
            Some(c) => {
                let half = 0.5 * c.delta_e_xc0;
                let u_xc0 = self.u_xc0 + half;
                let u_xc1 = self.u_xc1 + half;
                Self {
                    u_xc0,
                    u_xc1,
                    total: u_xc0 + u_xc1,
                }
            }
            None => self,
        }
    }
}

/// Output of [`compute_xc_grid`] on a distributed real-space grid (`grid-poisson-xc.md` §4.4–§4.5).
#[derive(Clone, Debug)]
pub struct XcGridOutput {
    /// Per-spin XC potential `v_{xc,σ}(r)` (Ha) with the same spin count as the input density.
    pub v_xc: RealField,
    /// Per-particle XC energy density `ε_xc(r)` (Ha, `n_spin = 1`).
    pub eps_xc: RealField,
    /// Grid XC energy `E_xc^{grid}` without the constant atomic-density correction `ΔE_xc^(0)`.
    /// Apply [`XcEnergy::with_correction`] (or [`compute_u_xc`]) to add `ΔE_xc^(0)`.
    pub grid_energy: XcEnergy,
}

/// Evaluates `v_{xc,σ}(r)`, `ε_xc(r)`, and the grid XC energy `E_xc^{grid}` on a distributed
/// real-space grid (`grid-poisson-xc.md` §4.1–§4.5).
///
/// Density storage convention (`constants/mod.rs`, `grid-poisson-xc.md` §2.1, §2.3):
/// - `density` (`n_spin = 1` or `2`): for `n_spin == 1`, the single channel stores per-spin
///   valence density `n_↑ = n_↓ = n / 2`; for `n_spin == 2`, channels store `[n_↑, n_↓]`.
/// - `pcc_density` (same `n_spin` as `density`): for `n_spin == 1`, stores `0.5 * n^pcc`; for
///   `n_spin == 2`, stores `[n^pcc_↑, n^pcc_↓]` (honoring `scf.pcc.opencore`).
/// - For [`XcFunctional::GgaPbe`], `gga_ctx` must be `Some((halo_plan, gradient))`; the selected
///   gradient rule is applied twice through `halo_plan` (once for `∇ñ_σ`, once for
///   `∇ · (∂e_xc / ∂∇ñ_σ)`). For LDA/LSDA functionals, `gga_ctx` is ignored.
/// - `zeta_clamp`: `ζ` clamp rule for `LSDA-PW` and `GGA-PBE` correlation
///   (`grid-poisson-xc.md` §4.3). Ignored for `LDA` and `LSDA-CA`. Use
///   [`ZetaClampRule::Reference`] for comparisons with the reference fixtures.
///
/// # Errors
///
/// * [`GridError::InvalidParameter`] if `functional == XcFunctional::LdaCaPz` with `n_spin == 2`
///   (`grid-poisson-xc.md` §4.1 `[Convention]`), or if `functional.is_gga()` and `gga_ctx` is
///   `None`.
/// * [`GridError::GridMismatch`] if `density`, `pcc_density`, or `halo_plan` disagree in grid
///   layout, partition, rank, or spin count, or if the GGA gradient's step vectors differ from
///   the density grid's step vectors.
/// * [`GridError::CommMismatch`] if `comm` disagrees with the fields' partition or rank.
///
/// # Examples
///
/// ```
/// use std::sync::Arc;
/// use sphaira_comm::{SelfComm, SpeciesId, Spin};
/// use sphaira_grid::{compute_xc_grid, GgaGradient, GgaGradientRule, GridPartition, GridSpec, HaloPlan, RealField, XcFunctional, ZetaClampRule};
/// use sphaira_structure::Structure;
///
/// let cell = [[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]];
/// let structure = Structure::new(cell, vec![[0.0; 3]], vec![SpeciesId::new(0)], vec![[0.5; 2]])?;
/// let spec = Arc::new(GridSpec::from_divisions(&structure, [4; 3], None)?);
/// let partition = Arc::new(GridPartition::new(spec.divisions(), 1)?);
/// let halo = HaloPlan::build(&SelfComm, partition.clone())?;
/// let fit = GgaGradient::from_grid_spec(&spec, GgaGradientRule::Voronoi)?;
/// let pcc = RealField::zeros(spec, partition, 0, 1)?;
/// let mut density = pcc.clone();
/// density.spin_slice_mut(Spin::new(0)).fill(0.1);
/// let xc = compute_xc_grid(
///     &SelfComm,
///     XcFunctional::GgaPbe,
///     &density,
///     &pcc,
///     Some((&halo, &fit)),
///     ZetaClampRule::default(),
/// )?;
/// assert!(xc.grid_energy.total < 0.0);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn compute_xc_grid<C: Comm>(
    comm: &C,
    functional: XcFunctional,
    density: &RealField,
    pcc_density: &RealField,
    gga_ctx: Option<(&HaloPlan, &GgaGradient)>,
    zeta_clamp: ZetaClampRule,
) -> Result<XcGridOutput, GridError> {
    let n_spin = density.n_spin();
    validate_functional_spin(functional, n_spin)?;
    validate_matching_fields(comm, density, pcc_density, true)?;

    let spec = Arc::clone(density.spec());
    let partition = Arc::clone(density.partition());
    let rank = density.rank();
    let local_len = density.local_len();

    let mut v_xc = RealField::zeros(Arc::clone(&spec), Arc::clone(&partition), rank, n_spin)?;
    let mut eps_xc = RealField::zeros(Arc::clone(&spec), Arc::clone(&partition), rank, 1)?;

    let local_u_xc: [f64; 2] = if !functional.is_gga() {
        eval_lda_local(
            functional,
            density,
            pcc_density,
            zeta_clamp,
            &mut v_xc,
            &mut eps_xc,
        )
    } else {
        let (halo_plan, grad_fit) = gga_ctx.ok_or_else(|| GridError::InvalidParameter {
            detail: "GGA-PBE grid evaluation requires Some((halo_plan, grad_fit))".to_string(),
        })?;
        if halo_plan.rank() != rank || halo_plan.grid_partition() != &partition {
            return Err(GridError::GridMismatch {
                detail: "HaloPlan partition or rank does not match density RealField".to_string(),
            });
        }
        if grad_fit.step_vectors() != spec.step_vectors() {
            return Err(GridError::GridMismatch {
                detail: "GGA gradient step vectors do not match density RealField".to_string(),
            });
        }
        eval_gga_pbe_distributed(
            comm,
            density,
            pcc_density,
            halo_plan,
            grad_fit,
            local_len,
            zeta_clamp,
            &mut v_xc,
            &mut eps_xc,
        )?
    };

    let mut global_sum = [0.0f64; 2];
    comm.allreduce_ordered(&local_u_xc, &mut global_sum);
    let dv = spec.voxel_volume();
    let u_xc0 = dv * global_sum[0];
    let u_xc1 = dv * global_sum[1];
    Ok(XcGridOutput {
        v_xc,
        eps_xc,
        grid_energy: XcEnergy {
            u_xc0,
            u_xc1,
            total: u_xc0 + u_xc1,
        },
    })
}

fn eval_lda_local(
    functional: XcFunctional,
    density: &RealField,
    pcc_density: &RealField,
    zeta_clamp: ZetaClampRule,
    v_xc: &mut RealField,
    eps_xc: &mut RealField,
) -> [f64; 2] {
    let n_spin = density.n_spin();
    let eps_out = eps_xc.spin_slice_mut(Spin::new(0));
    if n_spin == 1 {
        let n0 = density.spin_slice(Spin::new(0));
        let p0 = pcc_density.spin_slice(Spin::new(0));
        let v0 = v_xc.spin_slice_mut(Spin::new(0));
        let mut sum_spin = 0.0f64;
        for i in 0..n0.len() {
            let n_spin_eff = n0[i] + p0[i];
            let pt = match functional {
                XcFunctional::LdaCaPz => eval_lda_ca_pz(2.0 * n_spin_eff),
                XcFunctional::LsdaCaPz => eval_lsda_ca_pz(n_spin_eff, n_spin_eff),
                XcFunctional::LsdaPw92 => eval_lsda_pw92(n_spin_eff, n_spin_eff, zeta_clamp),
                XcFunctional::GgaPbe => unreachable!("GGA handled in eval_gga_pbe_distributed"),
            };
            eps_out[i] = pt.eps_xc;
            v0[i] = pt.v_xc[0];
            sum_spin += n_spin_eff * pt.eps_xc;
        }
        [sum_spin, sum_spin]
    } else {
        let nu = density.spin_slice(Spin::new(0));
        let nd = density.spin_slice(Spin::new(1));
        let pu = pcc_density.spin_slice(Spin::new(0));
        let pd = pcc_density.spin_slice(Spin::new(1));
        let local_len = nu.len();
        let (vu, vd) = v_xc.raw_data_mut().split_at_mut(local_len);
        let mut sum_u = 0.0f64;
        let mut sum_d = 0.0f64;
        for i in 0..local_len {
            let tu = nu[i] + pu[i];
            let td = nd[i] + pd[i];
            let pt = match functional {
                XcFunctional::LsdaCaPz => eval_lsda_ca_pz(tu, td),
                XcFunctional::LsdaPw92 => eval_lsda_pw92(tu, td, zeta_clamp),
                XcFunctional::LdaCaPz | XcFunctional::GgaPbe => {
                    unreachable!("validated before calling eval_lda_local")
                }
            };
            eps_out[i] = pt.eps_xc;
            vu[i] = pt.v_xc[0];
            vd[i] = pt.v_xc[1];
            sum_u += tu * pt.eps_xc;
            sum_d += td * pt.eps_xc;
        }
        [sum_u, sum_d]
    }
}

#[allow(clippy::too_many_arguments)]
// INVARIANT: internal two-pass GGA driver avoiding extra wrapper types.
fn eval_gga_pbe_distributed<C: Comm>(
    comm: &C,
    density: &RealField,
    pcc_density: &RealField,
    halo_plan: &HaloPlan,
    grad_fit: &GgaGradient,
    local_len: usize,
    zeta_clamp: ZetaClampRule,
    v_xc: &mut RealField,
    eps_xc: &mut RealField,
) -> Result<[f64; 2], GridError> {
    let n_spin = density.n_spin();
    let spec = Arc::clone(density.spec());
    let partition = Arc::clone(density.partition());
    let rank = density.rank();

    // Form ñ_σ = n_σ + n^pcc_σ.
    let mut n_tilde = density.clone();
    n_tilde.axpy_mut(1.0, pcc_density)?;

    // Pass 1: exchange halo and evaluate ∇ñ_σ with the selected gradient rule for each spin channel.
    let mut halo_buf = HaloBuffer::zeros(halo_plan);
    let mut grads: Vec<Vec<[f64; 3]>> = (0..n_spin).map(|_| vec![[0.0; 3]; local_len]).collect();
    for (s, grad_s) in grads.iter_mut().enumerate() {
        halo_plan.exchange_into(comm, &n_tilde, Spin::new(s), &mut halo_buf)?;
        grad_fit.grad_from_halo_into(&halo_buf, grad_s)?;
    }

    // Point-wise GGA-PBE kernel evaluation.
    // Store ∂e/∂(∇ñ_σ) component-wise for Pass 2 divergence.
    let mut de_dgrad: Vec<[Vec<f64>; 3]> = (0..n_spin)
        .map(|_| {
            [
                vec![0.0; local_len],
                vec![0.0; local_len],
                vec![0.0; local_len],
            ]
        })
        .collect();
    let eps_out = eps_xc.spin_slice_mut(Spin::new(0));
    let local_u_xc = if n_spin == 1 {
        let val0 = density.spin_slice(Spin::new(0));
        let til0 = n_tilde.spin_slice(Spin::new(0));
        let v0 = v_xc.spin_slice_mut(Spin::new(0));
        let g0 = &grads[0];
        let [fx, fy, fz] = &mut de_dgrad[0];
        let mut sum_spin = 0.0f64;
        for i in 0..local_len {
            let n_val_tot = 2.0 * val0[i];
            let t0 = til0[i];
            let pt = eval_gga_pbe(n_val_tot, t0, t0, g0[i], g0[i], zeta_clamp);
            eps_out[i] = pt.eps_xc;
            v0[i] = pt.de_dn[0];
            fx[i] = pt.de_dgrad[0][0];
            fy[i] = pt.de_dgrad[0][1];
            fz[i] = pt.de_dgrad[0][2];
            sum_spin += t0 * pt.eps_xc;
        }
        [sum_spin, sum_spin]
    } else {
        let val_u = density.spin_slice(Spin::new(0));
        let val_d = density.spin_slice(Spin::new(1));
        let til_u = n_tilde.spin_slice(Spin::new(0));
        let til_d = n_tilde.spin_slice(Spin::new(1));
        let (vu, vd) = v_xc.raw_data_mut().split_at_mut(local_len);
        let gu = &grads[0];
        let gd = &grads[1];
        let (dg_u, dg_d) = de_dgrad.split_at_mut(1);
        let [fx_u, fy_u, fz_u] = &mut dg_u[0];
        let [fx_d, fy_d, fz_d] = &mut dg_d[0];
        let mut sum_u = 0.0f64;
        let mut sum_d = 0.0f64;
        for i in 0..local_len {
            let n_val_tot = val_u[i] + val_d[i];
            let tu = til_u[i];
            let td = til_d[i];
            let pt = eval_gga_pbe(n_val_tot, tu, td, gu[i], gd[i], zeta_clamp);
            eps_out[i] = pt.eps_xc;
            vu[i] = pt.de_dn[0];
            vd[i] = pt.de_dn[1];
            fx_u[i] = pt.de_dgrad[0][0];
            fy_u[i] = pt.de_dgrad[0][1];
            fz_u[i] = pt.de_dgrad[0][2];
            fx_d[i] = pt.de_dgrad[1][0];
            fy_d[i] = pt.de_dgrad[1][1];
            fz_d[i] = pt.de_dgrad[1][2];
            sum_u += tu * pt.eps_xc;
            sum_d += td * pt.eps_xc;
        }
        [sum_u, sum_d]
    };

    // Pass 2: compute ∇ · (∂e/∂∇ñ_σ) via the same gradient rule + HaloPlan.
    let mut comp_field = RealField::zeros(spec, partition, rank, 1)?;
    let mut div_buf = vec![0.0f64; local_len];
    for (s, comps) in de_dgrad.iter().enumerate() {
        div_buf.fill(0.0);
        for (axis, comp_slice) in comps.iter().enumerate() {
            comp_field
                .spin_slice_mut(Spin::new(0))
                .copy_from_slice(comp_slice);
            halo_plan.exchange_into(comm, &comp_field, Spin::new(0), &mut halo_buf)?;
            grad_fit.add_partial_from_halo_into(axis, &halo_buf, &mut div_buf)?;
        }
        let v_s = v_xc.spin_slice_mut(Spin::new(s));
        if n_spin == 1 {
            let val0 = density.spin_slice(Spin::new(0));
            for i in 0..local_len {
                if 2.0 * val0[i] < PW_PBE_DENSITY_THRESHOLD {
                    v_s[i] = 0.0;
                } else {
                    v_s[i] -= div_buf[i];
                }
            }
        } else {
            let val_u = density.spin_slice(Spin::new(0));
            let val_d = density.spin_slice(Spin::new(1));
            for i in 0..local_len {
                if val_u[i] + val_d[i] < PW_PBE_DENSITY_THRESHOLD {
                    v_s[i] = 0.0;
                } else {
                    v_s[i] -= div_buf[i];
                }
            }
        }
    }

    Ok(local_u_xc)
}

/// Computes the difference-Hartree grid energy `UH1 = (1/2) ΔV Σ_p (n(r_p) - n^a(r_p)) δV_H(r_p)`
/// (`grid-poisson-xc.md` §3.2; `energy-force.md`, "Terms evaluated on the grid").
///
/// Handles both `density.n_spin() == 1` (`n = 2 * density[0]`) and `density.n_spin() == 2`
/// (`n = density[0] + density[1]`). `atomic_density` and `delta_v_h` must have `n_spin == 1`.
/// Uses [`Comm::allreduce_ordered`] for bitwise repeatability at fixed rank count.
///
/// # Errors
///
/// * [`GridError::InvalidParameter`] if `atomic_density.n_spin() != 1` or `delta_v_h.n_spin() != 1`.
/// * [`GridError::GridMismatch`] if operands disagree on grid spec, partition, or rank.
/// * [`GridError::CommMismatch`] if `comm` disagrees with the fields' partition or rank.
///
/// # Examples
///
/// ```
/// # use std::sync::Arc;
/// # use sphaira_comm::SpeciesId;
/// # use sphaira_grid::{GridPartition, GridSpec, RealField};
/// # use sphaira_structure::Structure;
/// # let cell = [[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]];
/// # let structure = Structure::new(cell, vec![[0.0; 3]], vec![SpeciesId::new(0)], vec![[0.5; 2]])?;
/// # let spec = Arc::new(GridSpec::from_divisions(&structure, [4; 3], None)?);
/// # let partition = Arc::new(GridPartition::new(spec.divisions(), 1)?);
/// use sphaira_comm::{SelfComm, Spin};
/// use sphaira_grid::compute_u_h1;
///
/// let atomic_density = RealField::zeros(spec, partition, 0, 1)?;
/// let mut density = atomic_density.clone();
/// density.spin_slice_mut(Spin::new(0)).fill(0.125);
/// let mut delta_v_h = atomic_density.clone();
/// delta_v_h.spin_slice_mut(Spin::new(0)).fill(0.5);
/// assert_eq!(compute_u_h1(&SelfComm, &density, &atomic_density, &delta_v_h)?, 4.0);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn compute_u_h1<C: Comm>(
    comm: &C,
    density: &RealField,
    atomic_density: &RealField,
    delta_v_h: &RealField,
) -> Result<f64, GridError> {
    if atomic_density.n_spin() != 1 {
        return Err(GridError::InvalidParameter {
            detail: format!(
                "atomic_density must have n_spin == 1, got {}",
                atomic_density.n_spin()
            ),
        });
    }
    if delta_v_h.n_spin() != 1 {
        return Err(GridError::InvalidParameter {
            detail: format!(
                "delta_v_h must have n_spin == 1, got {}",
                delta_v_h.n_spin()
            ),
        });
    }
    validate_matching_fields(comm, density, atomic_density, false)?;
    validate_matching_fields(comm, density, delta_v_h, false)?;

    let na = atomic_density.spin_slice(Spin::new(0));
    let vh = delta_v_h.spin_slice(Spin::new(0));
    let local_sum = if density.n_spin() == 1 {
        let n0 = density.spin_slice(Spin::new(0));
        let mut acc = 0.0f64;
        for ((&n_half, &na_p), &vh_p) in n0.iter().zip(na).zip(vh) {
            acc += (2.0 * n_half - na_p) * vh_p;
        }
        acc
    } else {
        let nu = density.spin_slice(Spin::new(0));
        let nd = density.spin_slice(Spin::new(1));
        let mut acc = 0.0f64;
        for (((&u, &d), &na_p), &vh_p) in nu.iter().zip(nd).zip(na).zip(vh) {
            acc += (u + d - na_p) * vh_p;
        }
        acc
    };

    let mut total = [0.0f64];
    comm.allreduce_ordered(&[local_sum], &mut total);
    Ok(0.5 * density.spec().voxel_volume() * total[0])
}

/// Computes the grid exchange-correlation energy `Uxc` (`Uxc0`, `Uxc1`, `total`), optionally
/// adding the constant atomic-density correction `ΔE_xc^(0)` (half to each spin channel)
/// (`energy-force.md`, "Terms evaluated on the grid" and "Atomic-density correction to
/// exchange-correlation").
///
/// # Errors
///
/// * [`GridError::InvalidParameter`] if `eps_xc.n_spin() != 1`.
/// * [`GridError::GridMismatch`] if `density`, `pcc_density`, and `eps_xc` disagree on grid
///   layout, partition, rank, or (for `density` and `pcc_density`) spin count.
/// * [`GridError::CommMismatch`] if `comm` disagrees with the fields' partition or rank.
///
/// # Examples
///
/// ```
/// # use std::sync::Arc;
/// # use sphaira_comm::SpeciesId;
/// # use sphaira_grid::{GridPartition, GridSpec, RealField};
/// # use sphaira_structure::Structure;
/// # let cell = [[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]];
/// # let structure = Structure::new(cell, vec![[0.0; 3]], vec![SpeciesId::new(0)], vec![[0.5; 2]])?;
/// # let spec = Arc::new(GridSpec::from_divisions(&structure, [4; 3], None)?);
/// # let pcc = RealField::zeros(spec.clone(), Arc::new(GridPartition::new(spec.divisions(), 1)?), 0, 1)?;
/// use sphaira_comm::{SelfComm, Spin};
/// use sphaira_grid::{compute_u_xc, compute_xc_grid, XcFunctional, ZetaClampRule};
///
/// let mut density = pcc.clone();
/// density.spin_slice_mut(Spin::new(0)).fill(0.125);
/// let xc = compute_xc_grid(
///     &SelfComm,
///     XcFunctional::LdaCaPz,
///     &density,
///     &pcc,
///     None,
///     ZetaClampRule::default(),
/// )?;
/// let energy = compute_u_xc(&SelfComm, &density, &pcc, &xc.eps_xc, None)?;
/// assert_eq!(energy, xc.grid_energy);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn compute_u_xc<C: Comm>(
    comm: &C,
    density: &RealField,
    pcc_density: &RealField,
    eps_xc: &RealField,
    correction: Option<&AtomicXcCorrection>,
) -> Result<XcEnergy, GridError> {
    if eps_xc.n_spin() != 1 {
        return Err(GridError::InvalidParameter {
            detail: format!("eps_xc must have n_spin == 1, got {}", eps_xc.n_spin()),
        });
    }
    validate_matching_fields(comm, density, pcc_density, true)?;
    validate_matching_fields(comm, density, eps_xc, false)?;

    let eps = eps_xc.spin_slice(Spin::new(0));
    let local_sum = if density.n_spin() == 1 {
        let n0 = density.spin_slice(Spin::new(0));
        let p0 = pcc_density.spin_slice(Spin::new(0));
        let mut acc = 0.0f64;
        for ((&ni, &pi), &ei) in n0.iter().zip(p0).zip(eps) {
            acc += (ni + pi) * ei;
        }
        [acc, acc]
    } else {
        let nu = density.spin_slice(Spin::new(0));
        let nd = density.spin_slice(Spin::new(1));
        let pu = pcc_density.spin_slice(Spin::new(0));
        let pd = pcc_density.spin_slice(Spin::new(1));
        let mut acc_u = 0.0f64;
        let mut acc_d = 0.0f64;
        for i in 0..eps.len() {
            let e = eps[i];
            acc_u += (nu[i] + pu[i]) * e;
            acc_d += (nd[i] + pd[i]) * e;
        }
        [acc_u, acc_d]
    };

    let mut global_sum = [0.0f64; 2];
    comm.allreduce_ordered(&local_sum, &mut global_sum);
    let dv = density.spec().voxel_volume();
    let u_xc0 = dv * global_sum[0];
    let u_xc1 = dv * global_sum[1];
    Ok(XcEnergy {
        u_xc0,
        u_xc1,
        total: u_xc0 + u_xc1,
    }
    .with_correction(correction))
}

/// Validates that `functional` accepts the spin count (`scf.XcType LDA` is unpolarized only).
pub(crate) fn validate_functional_spin(
    functional: XcFunctional,
    n_spin: usize,
) -> Result<(), GridError> {
    if !functional.supports_spin_polarized() && n_spin == 2 {
        return Err(GridError::InvalidParameter {
            detail: "scf.XcType LDA is only valid for spin-unpolarized calculations (n_spin = 1); use LSDA-CA for collinear spin"
                .to_string(),
        });
    }
    Ok(())
}

pub(crate) fn validate_matching_fields<C: Comm>(
    comm: &C,
    lhs: &RealField,
    rhs: &RealField,
    require_same_spin: bool,
) -> Result<(), GridError> {
    if comm.size() != lhs.partition().n_ranks() || comm.rank() != lhs.rank() {
        return Err(GridError::CommMismatch {
            detail: format!(
                "comm (rank {}, size {}) does not match field (rank {}, n_ranks {})",
                comm.rank(),
                comm.size(),
                lhs.rank(),
                lhs.partition().n_ranks()
            ),
        });
    }
    if lhs.spec() != rhs.spec() || lhs.partition() != rhs.partition() || lhs.rank() != rhs.rank() {
        return Err(GridError::GridMismatch {
            detail: "RealField operands have incompatible grid specs, partitions, or ranks"
                .to_string(),
        });
    }
    if require_same_spin && lhs.n_spin() != rhs.n_spin() {
        return Err(GridError::GridMismatch {
            detail: format!(
                "RealField n_spin mismatch: {} != {}",
                lhs.n_spin(),
                rhs.n_spin()
            ),
        });
    }
    Ok(())
}
