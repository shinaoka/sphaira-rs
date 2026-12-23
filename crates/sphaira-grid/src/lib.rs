//! Real-space grid specification, pencil partition, distributed fields, atom spheres,
//! communication plans, constant fields, and local Poisson solver (`data-structures.md` §3–§8,
//! `grid-poisson-xc.md` §1, §2.2–§2.3, §3.1–§3.3, §4.5, §5.1–§5.2, `neutral-atom.md` §1, §5,
//! `density-mixing.md` §4, §6).
//!
//! Layout contract (`SPEC_VERSION = 34c1c3c`, `REPOSITORY_RULES.md`):
//! - Grid fields are stored in row-major `(i_1, i_2, i_3)` order with spin as the leading axis;
//!   at the `pencil-fft` boundary they are passed in reversed column-major order
//!   `(N_3, N_2, N_1, n_spin)` with zero buffer conversion (`data-structures.md` §3).
//! - [`GridPartition`] is a local rank-count-only pencil decomposition stand-in using the floor
//!   rule `floor(N * c / P)..floor(N * (c + 1) / P)` (waiting on `tensor4all/pencil-rs#238`) so
//!   `SelfComm` and `SimComm` work without MPI.
//!
//! Units are Hartree atomic units (bohr for lengths, Hartree for potentials, Rydberg where
//! explicitly noted for `scf.energycutoff`).

pub mod constants;
pub mod density;
pub mod error;
pub mod field;
pub mod matrix_elements;
pub mod partition;
pub mod plans;
pub mod poisson;
pub mod spec;
pub mod spheres;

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
pub use matrix_elements::{
    build_grid_matrix_elements, build_grid_matrix_elements_add_into,
    build_grid_matrix_elements_into, eval_grid_matrix_elements_add_into,
    eval_grid_matrix_elements_into, matrix_element_pair_into,
};
pub use partition::{GridPartition, balanced_process_grid, floor_partition_range};
pub use plans::{HaloBuffer, HaloPlan, SpherePlan};
pub use poisson::{
    CoulombCutoff, LocalPoissonSolver, PoissonConfig, PoissonSolution, PoissonSolver,
    coulomb_kernel, hartree_energy_recip,
};
pub use spec::{
    DEFAULT_ENERGY_CUTOFF_RY, GridSpec, is_smooth_2357, nearest_smooth_2357,
    smallest_smooth_2357_at_least,
};
pub use spheres::{
    AtomSpheres, OrbitalPrecision, eval_species_orbitals_at, eval_species_orbitals_batch,
};
