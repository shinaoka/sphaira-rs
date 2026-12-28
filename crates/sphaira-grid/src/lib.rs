//! Real-space grid specification, pencil partition, distributed fields, atom spheres,
//! communication plans, constant fields, a local Poisson solver, exchange-correlation (LDA CA-PZ,
//! LSDA-CA, LSDA-PW, GGA-PBE), atomic-density XC correction, grid energies, grid forces and
//! stress (`data-structures.md` §3–§8, `grid-poisson-xc.md` §1, §2.2–§2.3, §3.1–§3.3, §4.1–§4.5,
//! §4.7, §5.1–§5.2, §6, §7, `neutral-atom.md` §1, §5, `density-mixing.md` §4, §6, `energy-force.md`
//! "Terms evaluated on the grid", "Derivatives of grid terms", "Atomic-density correction to
//! exchange-correlation" and "Stress", book commit `0849d24`).
//!
//! Layout contract (`SPEC_VERSION = 0849d24`, `REPOSITORY_RULES.md`):
//! - Grid fields are stored in row-major `(i_1, i_2, i_3)` order with spin as the leading axis;
//!   at the `pencil-fft` boundary they are passed in reversed column-major order
//!   `(N_3, N_2, N_1, n_spin)` without reordering the field axes (`data-structures.md` §3).
//! - [`GridPartition`] is a local rank-count-only pencil decomposition stand-in using the floor
//!   rule `floor(N * c / P)..floor(N * (c + 1) / P)` so `SelfComm` and `SimComm`
//!   work without MPI.
//!
//! Units are Hartree atomic units (bohr for lengths, Hartree for potentials, Rydberg where
//! explicitly noted for `scf.energycutoff`).

pub mod constants;
pub mod density;
pub mod error;
pub mod field;
pub mod forces;
pub mod matrix_elements;
pub mod partition;
pub mod plans;
pub mod poisson;
pub mod spec;
pub mod spheres;
pub mod stress;
pub mod xc;

#[cfg(test)]
mod test_util;

pub use constants::{
    ConstantFields, PccOpenCore, SpeciesGridTables, build_atomic_density, build_initial_density,
    build_pcc_density, build_v_na_grid,
};
pub use density::{
    build_electron_density, build_electron_density_into, density_pair_add_into,
    eval_density_on_spheres_into,
};
pub use error::GridError;
pub use field::{GIndexConvention, MixingRecipField, RealField, RecipField, SpectrumKind};
pub use forces::{
    GridForces, compute_atomic_density_grid_forces, compute_atomic_xc_grid_term_forces,
    compute_atomic_xc_grid_term_forces_and_stress, compute_atomic_xc_quadrature_term_forces,
    compute_atomic_xc_quadrature_term_forces_and_stress, compute_basis_grid_forces,
    compute_partial_core_grid_forces, compute_v_na_grid_forces,
};
pub use matrix_elements::{
    build_grid_matrix_elements, build_grid_matrix_elements_add_into,
    build_grid_matrix_elements_into, eval_grid_matrix_elements_add_into,
    eval_grid_matrix_elements_into, matrix_element_pair_into,
};
pub use partition::{GridPartition, balanced_process_grid, floor_partition_range};
pub use plans::{HaloBuffer, HaloPlan, SpherePlan};
#[cfg(feature = "mpi")]
pub use poisson::MpiPoissonSolver;
pub use poisson::{
    CoulombCutoff, LocalPoissonSolver, PoissonConfig, PoissonSolution, PoissonSolver,
    coulomb_kernel, hartree_energy_recip, hartree_stress_recip,
};
pub use spec::{
    DEFAULT_ENERGY_CUTOFF_RY, GridSpec, is_smooth_2357, nearest_smooth_2357,
    smallest_smooth_2357_at_least,
};
pub use spheres::{
    AtomSpheres, OrbitalPrecision, eval_species_orbitals_at, eval_species_orbitals_batch,
    eval_species_orbitals_gradient_at, eval_species_orbitals_gradient_batch,
};
pub use stress::{compute_gga_gradient_stress, volume_stress};
pub use xc::{
    AtomicXcCorrection, AtomicXcQuadrature, DEFAULT_LEBEDEV_POINTS, DEFAULT_RADIAL_GL_POINTS,
    DEFAULT_ZETA_BOUND, GgaGradient, GgaGradientRule, GgaPoint, LDA_CA_DENSITY_THRESHOLD, LdaPoint, LebedevRule,
    PW_PBE_DENSITY_THRESHOLD, SUPPORTED_LEBEDEV_ORDERS, XcEnergy, XcFunctional, XcGridOutput,
    ZetaClampRule, compute_atomic_xc_correction, compute_atomic_xc_grid_term,
    compute_atomic_xc_quadrature_term, compute_u_h1, compute_u_xc, compute_xc_grid, eval_gga_pbe,
    eval_gga_pbe_unpolarized, eval_lda_ca_pz, eval_lsda_ca_pz, eval_lsda_pw92,
};
