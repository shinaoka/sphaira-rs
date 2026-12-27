//! Pure point-wise exchange-correlation (XC) functional kernels (`grid-poisson-xc.md` §4.1–§4.3).
//!
//! Implements:
//! - `LDA` (unpolarized Slater exchange + Perdew–Zunger 1981 correlation, PRB **23**, 5048),
//! - `LSDA-CA` (spin-polarized Slater exchange + PZ81 correlation),
//! - `LSDA-PW` (spin-polarized Slater exchange + Perdew–Wang 1992 correlation, PRB **45**, 13244),
//! - `GGA-PBE` (spin-polarized Perdew–Burke–Ernzerhof, PRL **77**, 3865).
//!
//! All energies and potentials are in Hartree atomic units (Ha, bohr⁻³). Small-density thresholds
//! follow `grid-poisson-xc.md` §4.3 `[Convention]`. `ζ` clamping for `LSDA-PW` and `GGA-PBE` is
//! selected by [`ZetaClampRule`]: the symmetric rule with bound [`DEFAULT_ZETA_BOUND`] is the
//! default, and [`ZetaClampRule::Reference`] selects the book's §4.3 rule for comparison with the
//! reference.

use std::f64::consts::PI;

/// Exchange-correlation functional selection (`scf.XcType`, `grid-poisson-xc.md` §4.1).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum XcFunctional {
    /// Unpolarized Ceperley–Alder LDA with Perdew–Zunger 1981 parametrization (`scf.XcType LDA`).
    /// Valid for `n_spin == 1` only (§4.1 `[Convention]`).
    LdaCaPz,
    /// Spin-polarized Ceperley–Alder LSDA with PZ81 parametrization (`scf.XcType LSDA-CA`).
    LsdaCaPz,
    /// Spin-polarized Perdew–Wang 1992 LSDA (`scf.XcType LSDA-PW`).
    LsdaPw92,
    /// Perdew–Burke–Ernzerhof GGA (`scf.XcType GGA-PBE`).
    GgaPbe,
}

impl XcFunctional {
    /// Returns `true` if this functional depends on density gradients (GGA).
    pub const fn is_gga(self) -> bool {
        matches!(self, Self::GgaPbe)
    }

    /// Returns `true` if this functional accepts collinear spin polarization (`n_spin == 2`).
    pub const fn supports_spin_polarized(self) -> bool {
        !matches!(self, Self::LdaCaPz)
    }
}

/// Output of a point-wise LDA/LSDA evaluation at a single grid point.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LdaPoint {
    /// Exchange-correlation energy per particle `ε_xc` (Ha).
    pub eps_xc: f64,
    /// Per-spin XC potential `[v_xc,↑, v_xc,↓]` (Ha). For unpolarized evaluation both entries are
    /// equal.
    pub v_xc: [f64; 2],
}

/// Output of a point-wise GGA evaluation at a single grid point (`grid-poisson-xc.md` §4.2, §4.4).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GgaPoint {
    /// Exchange-correlation energy per particle `ε_xc` (Ha).
    pub eps_xc: f64,
    /// Local density derivative `[∂e_xc/∂ñ_↑, ∂e_xc/∂ñ_↓]` (Ha), where `e_xc = (n + n_pcc) ε_xc`.
    pub de_dn: [f64; 2],
    /// Gradient derivatives `[∂e_xc/∂(∇ñ_↑), ∂e_xc/∂(∇ñ_↓)]` (Ha·bohr), used in the second
    /// divergence pass `v_xc,σ = ∂e_xc/∂ñ_σ - ∇ · (∂e_xc/∂(∇ñ_σ))`.
    pub de_dgrad: [[f64; 3]; 2],
    /// Libxc-style gradient-invariant derivatives `[∂e_xc/∂σ_↑↑, ∂e_xc/∂σ_↑↓, ∂e_xc/∂σ_↓↓]` where
    /// `σ_ab = ∇ñ_a · ∇ñ_b` (Ha·bohr²). For unpolarized evaluation (`∇ñ_↑ = ∇ñ_↓ = (1/2) ∇ñ`),
    /// `∂e_xc/∂(|∇ñ|²) = 0.25 * (v_sigma[0] + v_sigma[1] + v_sigma[2])`.
    pub v_sigma: [f64; 3],
}

/// Small-density cutoff for `LDA` and `LSDA-CA` (`grid-poisson-xc.md` §4.3).
pub const LDA_CA_DENSITY_THRESHOLD: f64 = 1e-15;

/// Small-density cutoff for `LSDA-PW` and `GGA-PBE` (`grid-poisson-xc.md` §4.3).
pub const PW_PBE_DENSITY_THRESHOLD: f64 = 1e-14;

/// Minimum per-spin density floor for `GGA-PBE` active points (`grid-poisson-xc.md` §4.3).
const PBE_SPIN_FLOOR: f64 = 0.5e-14;

/// Minimum gradient-norm floor for `GGA-PBE` active points (`grid-poisson-xc.md` §4.3).
const PBE_GRAD_FLOOR: f64 = 1e-14;

/// Default bound of the symmetric `ζ` clamp for `LSDA-PW` and `GGA-PBE` correlation
/// (`shinaoka/sphaira-rs#114`).
pub const DEFAULT_ZETA_BOUND: f64 = 0.999999;

// Exact geometric/universal constants.
const ONE_THIRD: f64 = 1.0 / 3.0;
const FOUR_THIRDS: f64 = 4.0 / 3.0;

/// `(3 / (4 π))^(1/3)` for Wigner–Seitz radius `r_s = C_RS * n^(-1/3)`.
#[inline]
fn c_rs() -> f64 {
    (3.0 / (4.0 * PI)).cbrt()
}

/// Slater exchange prefactor `-(3/4) (3/π)^(1/3)`.
#[inline]
fn c_x_slater() -> f64 {
    -0.75 * (3.0 / PI).cbrt()
}

/// `2^(4/3) - 2`, denominator of the spin-interpolation function `f(ζ)`.
#[inline]
fn fz_denom() -> f64 {
    2.0_f64.powf(FOUR_THIRDS) - 2.0
}

/// Exact `f''(0) = 8 / (9 * (2^(4/3) - 2)) = 1.70992093416137` (`grid-poisson-xc.md` §4.2
/// `[Convention]`).
#[inline]
fn fpp0_exact() -> f64 {
    8.0 / (9.0 * fz_denom())
}

/// Spin interpolation `f(ζ)` and its derivative `f'(ζ)` (`grid-poisson-xc.md` §4.2).
#[inline]
fn f_zeta_and_deriv(zeta: f64) -> (f64, f64) {
    let opz = (1.0 + zeta).max(0.0);
    let omz = (1.0 - zeta).max(0.0);
    let opz_13 = opz.cbrt();
    let omz_13 = omz.cbrt();
    let inv_d = 1.0 / fz_denom();
    let f = (opz * opz_13 + omz * omz_13 - 2.0) * inv_d;
    let df = FOUR_THIRDS * (opz_13 - omz_13) * inv_d;
    (f, df)
}

/// Unpolarized (`pol == false`) or fully polarized (`pol == true`) PZ81 correlation energy per
/// particle `ε_c(r_s)` and derivative `dε_c/dr_s` (`grid-poisson-xc.md` §4.2).
#[inline]
fn pz81_branch(rs: f64, polarized: bool) -> (f64, f64) {
    let (gamma, b1, b2, a, b, c, d) = if !polarized {
        (-0.1423, 1.0529, 0.3334, 0.0311, -0.048, 0.0020, -0.0116)
    } else {
        (-0.0843, 1.3981, 0.2611, 0.01555, -0.0269, 0.0007, -0.0048)
    };
    if rs >= 1.0 {
        let sqrt_rs = rs.sqrt();
        let denom = 1.0 + b1 * sqrt_rs + b2 * rs;
        let eps = gamma / denom;
        let deps = -gamma * (0.5 * b1 / sqrt_rs + b2) / (denom * denom);
        (eps, deps)
    } else {
        let ln_rs = rs.ln();
        let eps = a * ln_rs + b + c * rs * ln_rs + d * rs;
        let deps = a / rs + c * (ln_rs + 1.0) + d;
        (eps, deps)
    }
}

/// Perdew–Wang 1992 auxiliary function `G(r_s)` and `dG/dr_s` (Table I of PRB 45, 13244;
/// `grid-poisson-xc.md` §4.2).
#[inline]
fn pw92_g(rs: f64, a: f64, a1: f64, b1: f64, b2: f64, b3: f64, b4: f64) -> (f64, f64) {
    let s = rs.sqrt();
    let q0 = -2.0 * a * (1.0 + a1 * rs);
    let q1 = 2.0 * a * (b1 * s + b2 * rs + b3 * rs * s + b4 * rs * rs);
    let q1_prime = 2.0 * a * (0.5 * b1 / s + b2 + 1.5 * b3 * s + 2.0 * b4 * rs);
    let log_term = (1.0 / q1).ln_1p();
    let g = q0 * log_term;
    let dg = -2.0 * a * a1 * log_term - q0 * q1_prime / (q1 * (q1 + 1.0));
    (g, dg)
}

/// Evaluates PW92 correlation `(ε_c, ∂ε_c/∂r_s, ∂ε_c/∂ζ)` at `(r_s, ζ)` using Table I coefficients
/// and exact `f''(0) = 1.70992093416137` (`grid-poisson-xc.md` §4.2).
#[inline]
fn pw92_corr_rs_zeta(rs: f64, zeta: f64) -> (f64, f64, f64) {
    let (ec0, dec0) = pw92_g(rs, 0.031091, 0.21370, 7.5957, 3.5876, 1.6382, 0.49294);
    let (ec1, dec1) = pw92_g(rs, 0.015545, 0.20548, 14.1189, 6.1977, 3.3662, 0.62517);
    let (neg_ac, d_neg_ac) = pw92_g(rs, 0.016887, 0.11125, 10.357, 3.6231, 0.88026, 0.49671);
    let ac = -neg_ac;
    let dac = -d_neg_ac;

    let (f, df) = f_zeta_and_deriv(zeta);
    let inv_fpp0 = 1.0 / fpp0_exact();
    let z2 = zeta * zeta;
    let z3 = z2 * zeta;
    let z4 = z2 * z2;
    let omz4 = 1.0 - z4;

    let eps = ec0 + ac * f * inv_fpp0 * omz4 + (ec1 - ec0) * f * z4;
    let deps_drs = dec0 + dac * f * inv_fpp0 * omz4 + (dec1 - dec0) * f * z4;
    let deps_dz =
        ac * inv_fpp0 * (df * omz4 - 4.0 * z3 * f) + (ec1 - ec0) * (df * z4 + 4.0 * z3 * f);
    (eps, deps_drs, deps_dz)
}

/// Clamp rule for `ζ` in the `LSDA-PW` and `GGA-PBE` correlation
/// (`grid-poisson-xc.md` §4.3, `shinaoka/sphaira-rs#71`, `shinaoka/sphaira-rs#114`).
///
/// [`Self::Symmetric`] is the default, with `bound = DEFAULT_ZETA_BOUND` (0.999999): it clamps
/// `ζ > bound` to `bound` and `ζ < -bound` to `-bound`, so exchanging up and down leaves the
/// energy unchanged and swaps the spin channels of the potentials. The bound is a parameter of
/// the rule; [`Self::symmetric`] builds one with a chosen bound, for example 0.99.
/// [`Self::Reference`] selects the book's §4.3 rule for comparison with the reference fixtures:
/// `ζ > 0.99` becomes `0.99`, and only `ζ < -1` becomes `-0.99`. The correlation energy is
/// evaluated at the clamped `ζ`. For [`Self::Symmetric`], where the clamp is active, the
/// `ζ`-derivative contribution to the correlation potential is dropped so that the potential is
/// the derivative of the energy actually evaluated; [`Self::Reference`] keeps the book's
/// potential (including the `ζ`-derivative term) in the clamp region. The symmetric bound must
/// be finite and in `(0, 1]`; [`Self::symmetric`] rejects other values, and [`Self::clamp`]
/// rejects a directly constructed [`Self::Symmetric`] with an invalid bound.
///
/// # Examples
///
/// ```
/// use sphaira_grid::{DEFAULT_ZETA_BOUND, ZetaClampRule};
///
/// let default = ZetaClampRule::default();
/// assert_eq!(default, ZetaClampRule::symmetric(DEFAULT_ZETA_BOUND));
/// assert_eq!(default.clamp(-1.0), -DEFAULT_ZETA_BOUND);
/// let old = ZetaClampRule::symmetric(0.99);
/// assert_eq!(old.clamp(-0.999), -0.99);
/// assert_eq!(ZetaClampRule::Reference.clamp(-0.999), -0.999);
/// assert_eq!(ZetaClampRule::Reference.clamp(-1.0), -1.0);
/// assert_eq!(ZetaClampRule::Reference.clamp(-1.001), -0.99);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ZetaClampRule {
    /// Symmetric clamp at `±bound` (default bound [`DEFAULT_ZETA_BOUND`]).
    Symmetric {
        /// Bound on `|ζ|`, finite and in `(0, 1]`; the clamp acts where `|ζ| > bound`.
        bound: f64,
    },
    /// Book §4.3 clamp: `ζ > 0.99` to `0.99`, and only `ζ < -1` to `-0.99`; for comparison
    /// with the reference fixtures.
    Reference,
}

impl Default for ZetaClampRule {
    fn default() -> Self {
        Self::symmetric(DEFAULT_ZETA_BOUND)
    }
}

impl ZetaClampRule {
    /// Symmetric clamp with the given `bound` on `|ζ|`.
    ///
    /// # Panics
    ///
    /// Panics if `bound` is not finite or not in `(0, 1]`.
    #[inline]
    pub fn symmetric(bound: f64) -> Self {
        assert_valid_zeta_bound(bound);
        Self::Symmetric { bound }
    }

    /// Applies the selected clamp rule to `ζ`.
    ///
    /// # Panics
    ///
    /// For a directly constructed [`Self::Symmetric`], panics if `bound` is not finite or not in
    /// `(0, 1]`; [`Self::symmetric`] rejects such values when the rule is built.
    #[inline]
    pub fn clamp(self, zeta: f64) -> f64 {
        match self {
            Self::Symmetric { bound } => {
                assert_valid_zeta_bound(bound);
                zeta.clamp(-bound, bound)
            }
            Self::Reference => {
                if zeta > 0.99 {
                    0.99
                } else if zeta < -1.0 {
                    -0.99
                } else {
                    zeta
                }
            }
        }
    }
}

fn assert_valid_zeta_bound(bound: f64) {
    assert!(
        bound.is_finite() && 0.0 < bound && bound <= 1.0,
        "ζ bound must be finite and in (0, 1], got {bound}"
    );
}

impl std::fmt::Display for ZetaClampRule {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Symmetric { bound } => write!(f, "symmetric {bound}"),
            Self::Reference => f.write_str("reference"),
        }
    }
}

/// Evaluates unpolarized Ceperley–Alder LDA (Slater exchange + PZ81 correlation) at total density
/// `n` (`n = n_↑ + n_↓ + n_pcc`) (`grid-poisson-xc.md` §4.2–§4.3, §4.7).
///
/// Returns `0` for `n <= 1e-15` bohr⁻³ (`grid-poisson-xc.md` §4.3).
///
/// # Examples
///
/// ```
/// use sphaira_grid::eval_lda_ca_pz;
///
/// let pt = eval_lda_ca_pz(1.0);
/// assert!((pt.eps_xc - (-0.8091965677)).abs() < 1e-9);
/// assert!((pt.v_xc[0] - (-1.0635669021)).abs() < 1e-9);
/// ```
pub fn eval_lda_ca_pz(n: f64) -> LdaPoint {
    if !n.is_finite() || n <= LDA_CA_DENSITY_THRESHOLD {
        return LdaPoint {
            eps_xc: 0.0,
            v_xc: [0.0, 0.0],
        };
    }
    let n_cbrt = n.cbrt();
    let rs = c_rs() / n_cbrt;

    let eps_x = c_x_slater() * n_cbrt;
    let v_x = FOUR_THIRDS * eps_x;

    let (eps_c, deps_c_drs) = pz81_branch(rs, false);
    let v_c = eps_c - ONE_THIRD * rs * deps_c_drs;

    let eps_xc = eps_x + eps_c;
    let v_xc = v_x + v_c;
    LdaPoint {
        eps_xc,
        v_xc: [v_xc, v_xc],
    }
}

/// Evaluates spin-polarized Ceperley–Alder LSDA (Slater exchange + PZ81 correlation) at per-spin
/// densities `(n_up, n_dn)` (after adding PCC) (`grid-poisson-xc.md` §4.2–§4.3).
///
/// Returns `0` for `n = n_up + n_dn < 1e-15` bohr⁻³. If `|ζ| > 1`, clamps `ζ` to `±(1 - 1e-15)`
/// (`grid-poisson-xc.md` §4.3).
pub fn eval_lsda_ca_pz(n_up: f64, n_dn: f64) -> LdaPoint {
    let n = n_up + n_dn;
    if !n.is_finite() || n < LDA_CA_DENSITY_THRESHOLD {
        return LdaPoint {
            eps_xc: 0.0,
            v_xc: [0.0, 0.0],
        };
    }
    let mut zeta = (n_up - n_dn) / n;
    if zeta > 1.0 {
        zeta = 1.0 - 1e-15;
    } else if zeta < -1.0 {
        zeta = -(1.0 - 1e-15);
    }

    let n_cbrt = n.cbrt();
    let rs = c_rs() / n_cbrt;
    let (f, df) = f_zeta_and_deriv(zeta);

    // Exchange via equivalent f(ζ) form (grid-poisson-xc.md §4.2), matching spin scaling
    // identically and staying smooth under the |ζ| > 1 clamp.
    let ex_p = c_x_slater() * n_cbrt;
    let ex_f = 2.0_f64.cbrt() * ex_p;
    let eps_x = ex_p + f * (ex_f - ex_p);
    let deps_x_dz = df * (ex_f - ex_p);
    let vx_base = FOUR_THIRDS * eps_x;
    let vx_up = vx_base + (1.0 - zeta) * deps_x_dz;
    let vx_dn = vx_base - (1.0 + zeta) * deps_x_dz;

    // PZ81 correlation.
    let (ec_p, dec_p) = pz81_branch(rs, false);
    let (ec_f, dec_f) = pz81_branch(rs, true);
    let eps_c = ec_p + f * (ec_f - ec_p);
    let deps_c_drs = dec_p + f * (dec_f - dec_p);
    let deps_c_dz = df * (ec_f - ec_p);
    let vc_base = eps_c - ONE_THIRD * rs * deps_c_drs;
    let vc_up = vc_base + (1.0 - zeta) * deps_c_dz;
    let vc_dn = vc_base - (1.0 + zeta) * deps_c_dz;

    LdaPoint {
        eps_xc: eps_x + eps_c,
        v_xc: [vx_up + vc_up, vx_dn + vc_dn],
    }
}

/// Evaluates spin-polarized Perdew–Wang 1992 LSDA (Slater exchange + PW92 correlation) at
/// per-spin densities `(n_up, n_dn)` (after adding PCC) (`grid-poisson-xc.md` §4.2–§4.3).
///
/// Returns `0` for `n = n_up + n_dn < 1e-14` bohr⁻³. In correlation, clamps `ζ` with
/// `zeta_clamp` (`grid-poisson-xc.md` §4.3; [`ZetaClampRule::default`] uses the symmetric rule
/// with bound [`DEFAULT_ZETA_BOUND`]).
pub fn eval_lsda_pw92(n_up: f64, n_dn: f64, zeta_clamp: ZetaClampRule) -> LdaPoint {
    let n = n_up + n_dn;
    if !n.is_finite() || n < PW_PBE_DENSITY_THRESHOLD {
        return LdaPoint {
            eps_xc: 0.0,
            v_xc: [0.0, 0.0],
        };
    }

    // Exchange by spin scaling: E_x[n_up, n_dn] = 0.5 (E_x[2 n_up] + E_x[2 n_dn]).
    let cx = c_x_slater();
    let nu_pos = n_up.max(0.0);
    let nd_pos = n_dn.max(0.0);
    let ex_u = cx * (2.0 * nu_pos).cbrt();
    let ex_d = cx * (2.0 * nd_pos).cbrt();
    let eps_x = (nu_pos * ex_u + nd_pos * ex_d) / n;
    let vx_up = FOUR_THIRDS * ex_u;
    let vx_dn = FOUR_THIRDS * ex_d;

    // PW92 correlation with §4.3 ζ clamping.
    let rs = c_rs() / n.cbrt();
    let zeta_raw = (n_up - n_dn) / n;
    let zeta_c = zeta_clamp.clamp(zeta_raw);
    let (eps_c, deps_c_drs, deps_c_dz) = pw92_corr_rs_zeta(rs, zeta_c);
    let vc_base = eps_c - ONE_THIRD * rs * deps_c_drs;
    // Under the Symmetric rule the energy is flat in the raw ζ inside the clamp region, so drop
    // its ζ-derivative; Reference keeps the book's potential there.
    let drop_dz = matches!(zeta_clamp, ZetaClampRule::Symmetric { .. }) && zeta_c != zeta_raw;
    let (vc_up, vc_dn) = if drop_dz {
        (vc_base, vc_base)
    } else {
        (
            vc_base + (1.0 - zeta_c) * deps_c_dz,
            vc_base - (1.0 + zeta_c) * deps_c_dz,
        )
    };

    LdaPoint {
        eps_xc: eps_x + eps_c,
        v_xc: [vx_up + vc_up, vx_dn + vc_dn],
    }
}

/// Evaluates spin-polarized GGA-PBE (Perdew–Burke–Ernzerhof, PRL 77, 3865) at a single point
/// (`grid-poisson-xc.md` §4.2–§4.4).
///
/// Arguments:
/// - `valence_total`: total valence density `n_↑ + n_↓` **before** adding PCC. Per §4.3, if
///   `valence_total < 1e-14`, returns all zeros.
/// - `n_up`, `n_dn`: per-spin densities **after** adding PCC (`ñ_σ = n_σ + n^pcc_σ`).
/// - `grad_up`, `grad_dn`: Cartesian gradients `[∂_x ñ_σ, ∂_y ñ_σ, ∂_z ñ_σ]`.
/// - `zeta_clamp`: correlation `ζ` clamp rule (`grid-poisson-xc.md` §4.3; [`ZetaClampRule`]).
pub fn eval_gga_pbe(
    valence_total: f64,
    n_up: f64,
    n_dn: f64,
    grad_up: [f64; 3],
    grad_dn: [f64; 3],
    zeta_clamp: ZetaClampRule,
) -> GgaPoint {
    if !valence_total.is_finite() || valence_total < PW_PBE_DENSITY_THRESHOLD {
        return GgaPoint {
            eps_xc: 0.0,
            de_dn: [0.0, 0.0],
            de_dgrad: [[0.0; 3]; 2],
            v_sigma: [0.0; 3],
        };
    }

    const KAPPA: f64 = 0.804;
    const BETA: f64 = 0.066_724_550_603_149_22;
    let mu = BETA * PI * PI / 3.0;
    let gamma = (1.0 - 2.0_f64.ln()) / (PI * PI);

    // §4.3 floors for active points.
    let nu = n_up.max(PBE_SPIN_FLOOR);
    let nd = n_dn.max(PBE_SPIN_FLOOR);
    let n = nu + nd;

    // 1. PBE exchange by spin scaling: E_x[n_up, n_dn] = 0.5 (E_x[2 n_up] + E_x[2 n_dn]).
    let (ex_u, de_x_dnu, v_sig_x_uu) = pbe_exchange_spin(2.0 * nu, grad_up, KAPPA, mu);
    let (ex_d, de_x_dnd, v_sig_x_dd) = pbe_exchange_spin(2.0 * nd, grad_dn, KAPPA, mu);
    let eps_x = (nu * ex_u + nd * ex_d) / n;

    // 2. PBE correlation: PW92 + H(r_s, ζ, t).
    let rs = c_rs() / n.cbrt();
    let zeta_raw = (nu - nd) / n;
    let zeta = zeta_clamp.clamp(zeta_raw);
    // Under the Symmetric rule the energy is flat in the raw ζ inside the clamp region, so drop
    // its ζ-derivative; Reference keeps the book's potential there.
    let drop_dz = matches!(zeta_clamp, ZetaClampRule::Symmetric { .. }) && zeta != zeta_raw;
    let (ecu, decu_drs, decu_dz) = pw92_corr_rs_zeta(rs, zeta);
    let vc_pw_base = ecu - ONE_THIRD * rs * decu_drs;
    let (vc_pw_up, vc_pw_dn) = if drop_dz {
        (vc_pw_base, vc_pw_base)
    } else {
        (
            vc_pw_base + (1.0 - zeta) * decu_dz,
            vc_pw_base - (1.0 + zeta) * decu_dz,
        )
    };

    let grad_tot = [
        grad_up[0] + grad_dn[0],
        grad_up[1] + grad_dn[1],
        grad_up[2] + grad_dn[2],
    ];
    let g_tot_raw =
        (grad_tot[0] * grad_tot[0] + grad_tot[1] * grad_tot[1] + grad_tot[2] * grad_tot[2]).sqrt();
    let g_tot = g_tot_raw.max(PBE_GRAD_FLOOR);

    let opz = (1.0 + zeta).max(1e-30);
    let omz = (1.0 - zeta).max(1e-30);
    let opz_13 = opz.cbrt();
    let omz_13 = omz.cbrt();
    let phi = 0.5 * (opz_13 * opz_13 + omz_13 * omz_13);
    let dphi_dz = ONE_THIRD * (1.0 / opz_13 - 1.0 / omz_13);
    let phi2 = phi * phi;
    let phi3 = phi2 * phi;

    let kf = (3.0 * PI * PI * n).cbrt();
    let ks2 = 4.0 * kf / PI;
    let ks = ks2.sqrt();
    let t = g_tot / (2.0 * phi * ks * n);
    let t2 = t * t;

    let gam_phi3 = gamma * phi3;
    let xc = -ecu / gam_phi3;
    let w = xc.exp_m1();
    let a_pbe = BETA / (gamma * w);
    let y = a_pbe * t2;
    let q = 1.0 + y + y * y;
    let b_pbe = (BETA / gamma) * t2 * (1.0 + y) / q;
    let one_plus_b = 1.0 + b_pbe;
    let h = gam_phi3 * b_pbe.ln_1p();

    // Derivatives of H(ε_c^unif, φ, t).
    let q2 = q * q;
    let dh_dt = 2.0 * BETA * phi3 * t * (1.0 + 2.0 * y) / (one_plus_b * q2);
    // d_a = (∂H/∂A) * (dA/dx_c)
    let d_a = BETA * phi3 * (t2 * t2) * y * (2.0 + y) / (one_plus_b * q2) * a_pbe * ((w + 1.0) / w);
    let dh_decu = -d_a / gam_phi3;
    let dh_dphi_fixed = 3.0 * h / phi + (3.0 * ecu / (gam_phi3 * phi)) * d_a;

    // Chain rule to (n, ζ) at fixed g_tot.
    let n_dh_dn = dh_decu * (-ONE_THIRD * rs * decu_drs) + dh_dt * (-7.0 / 6.0 * t);
    let dh_dz = dh_decu * decu_dz + dh_dphi_fixed * dphi_dz + dh_dt * (-dphi_dz / phi * t);

    let (vh_up, vh_dn) = if drop_dz {
        (h + n_dh_dn, h + n_dh_dn)
    } else {
        (
            h + n_dh_dn + (1.0 - zeta) * dh_dz,
            h + n_dh_dn - (1.0 + zeta) * dh_dz,
        )
    };

    // Gradient derivative of correlation: ∂(n H)/∂σ_tot, where σ_tot = |∇n_↑ + ∇n_↓|² = σ_↑↑ + 2σ_↑↓ + σ_↓↓.
    let v_sig_c_tot = BETA * phi * (1.0 + 2.0 * y) / (4.0 * ks2 * n * one_plus_b * q2);

    // Combine exchange and correlation.
    let eps_xc = eps_x + ecu + h;
    let de_dn = [de_x_dnu + vc_pw_up + vh_up, de_x_dnd + vc_pw_dn + vh_dn];

    // ∂e/∂σ_ab: σ_tot = σ_↑↑ + 2 σ_↑↓ + σ_↓↓ => ∂e_c/∂σ_↑↑ = v_sig_c_tot,
    // ∂e_c/∂σ_↑↓ = 2 * v_sig_c_tot, ∂e_c/∂σ_↓↓ = v_sig_c_tot.
    let v_sigma = [
        v_sig_x_uu + v_sig_c_tot,
        2.0 * v_sig_c_tot,
        v_sig_x_dd + v_sig_c_tot,
    ];

    // ∂e/∂(∇ñ_↑) = 2 v_sig_x_uu ∇ñ_↑ + 2 v_sig_c_tot ∇ñ
    // ∂e/∂(∇ñ_↓) = 2 v_sig_x_dd ∇ñ_↓ + 2 v_sig_c_tot ∇ñ
    let c_x_u = 2.0 * v_sig_x_uu;
    let c_x_d = 2.0 * v_sig_x_dd;
    let c_c = 2.0 * v_sig_c_tot;
    let de_dgrad = [
        [
            c_x_u * grad_up[0] + c_c * grad_tot[0],
            c_x_u * grad_up[1] + c_c * grad_tot[1],
            c_x_u * grad_up[2] + c_c * grad_tot[2],
        ],
        [
            c_x_d * grad_dn[0] + c_c * grad_tot[0],
            c_x_d * grad_dn[1] + c_c * grad_tot[1],
            c_x_d * grad_dn[2] + c_c * grad_tot[2],
        ],
    ];

    GgaPoint {
        eps_xc,
        de_dn,
        de_dgrad,
        v_sigma,
    }
}

/// Evaluates one spin channel of PBE exchange using doubled density `rho = 2 n_σ` and gradient
/// `grad_spin = ∇ñ_σ`. Returns `(ε_x(2 n_σ), ∂e_{x,σ}/∂n_σ, ∂e_{x,σ}/∂σ_{σσ})`.
#[inline]
fn pbe_exchange_spin(rho: f64, grad_spin: [f64; 3], kappa: f64, mu: f64) -> (f64, f64, f64) {
    let g_raw = 2.0
        * (grad_spin[0] * grad_spin[0] + grad_spin[1] * grad_spin[1] + grad_spin[2] * grad_spin[2])
            .sqrt();
    let g = g_raw.max(PBE_GRAD_FLOOR);
    let kf = (3.0 * PI * PI * rho).cbrt();
    let s = g / (2.0 * kf * rho);
    let s2 = s * s;
    let u = 1.0 + (mu / kappa) * s2;
    let fx = 1.0 + kappa - kappa / u;
    let dfx_ds = 2.0 * mu * s / (u * u);

    let ex_unif = c_x_slater() * rho.cbrt();
    let ex = ex_unif * fx;
    let de_dn = FOUR_THIRDS * ex_unif * (fx - s * dfx_ds);
    // Exact cancellation of g: ∂e_{x,σ}/∂(|∇ñ_σ|²) = ε_x^unif(2 n_σ) * μ / (2 k_F² (2 n_σ) u²).
    let v_sigma_ss = ex_unif * mu / (2.0 * kf * kf * rho * u * u);
    (ex, de_dn, v_sigma_ss)
}

/// Convenience wrapper for evaluating unpolarized GGA-PBE at total density `n` and total gradient
/// magnitude `|∇n|` (with `valence_total = n`, `n_↑ = n_↓ = n/2`, `∇n_↑ = ∇n_↓ = (|∇n|/2, 0, 0)`).
///
/// Returns `(ε_xc, ∂e_xc/∂n, ∂e_xc/∂(|∇n|²))` matching the libxc unpolarized convention
/// (`grid-poisson-xc.md` §7).
pub fn eval_gga_pbe_unpolarized(n: f64, grad_norm: f64) -> (f64, f64, f64) {
    let half_n = 0.5 * n;
    let half_g = [0.5 * grad_norm, 0.0, 0.0];
    let pt = eval_gga_pbe(n, half_n, half_n, half_g, half_g, ZetaClampRule::default());
    let v_sigma_total = 0.25 * (pt.v_sigma[0] + pt.v_sigma[1] + pt.v_sigma[2]);
    (pt.eps_xc, pt.de_dn[0], v_sigma_total)
}
