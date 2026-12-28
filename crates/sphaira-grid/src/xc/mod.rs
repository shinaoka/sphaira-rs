//! Exchange-correlation functionals, GGA gradient rules, atomic-density XC correction,
//! and grid energies (`grid-poisson-xc.md` §4.1–§4.5, §4.7, §7; `energy-force.md`,
//! "Terms evaluated on the grid" and "Atomic-density correction to exchange-correlation",
//! book commit `34c1c3c`).

pub mod correction;
pub mod driver;
pub mod functionals;
pub mod gradient;
pub mod lebedev;

#[cfg(test)]
mod tests;

pub use correction::{
    AtomicXcCorrection, AtomicXcQuadrature, DEFAULT_RADIAL_GL_POINTS, compute_atomic_xc_correction,
    compute_atomic_xc_grid_term, compute_atomic_xc_quadrature_term,
};
pub use driver::{XcEnergy, XcGridOutput, compute_u_h1, compute_u_xc, compute_xc_grid};
pub use functionals::{
    DEFAULT_ZETA_BOUND, GgaPoint, LDA_CA_DENSITY_THRESHOLD, LdaPoint, PW_PBE_DENSITY_THRESHOLD,
    XcFunctional, ZetaClampRule, eval_gga_pbe, eval_gga_pbe_unpolarized, eval_lda_ca_pz,
    eval_lsda_ca_pz, eval_lsda_pw92,
};
pub use gradient::{GgaGradient, GgaGradientRule};
pub use lebedev::{DEFAULT_LEBEDEV_POINTS, LebedevRule, SUPPORTED_LEBEDEV_ORDERS};
