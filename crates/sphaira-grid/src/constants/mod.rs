//! Constant grid fields built once per structure by scatter-add through [`AtomSpheres`]
//! (`data-structures.md` §6.2, `grid-poisson-xc.md` §2.2–§2.3, §5.1, `neutral-atom.md` §1, §5,
//! `density-mixing.md` §6).
//!
//! Covers:
//! - `n^a`: superposition of renormalized atomic valence densities (`n_spin = 1`, total density,
//!   integrates to `Σ_I Z_I`),
//! - `n^pcc`: partial core correction density (`n_spin = 1` stores half per spin `0.5 * n^pcc`;
//!   `n_spin = 2` honors `scf.pcc.opencore` per species via [`PccOpenCore`]),
//! - `n^init`: initial electron density scaled by each atom's input `[N_I^↑, N_I^↓]` electrons
//!   (`n_spin = 1` stores per-spin `0.5 * (N_I^↑ + N_I^↓) / Z_I * n^a_I`; `n_spin = 2` stores
//!   `(N_I^↑ / Z_I) * n^a_I` in spin 0 and `(N_I^↓ / Z_I) * n^a_I` in spin 1),
//! - `V_NA`: neutral-atom potential on the grid (`n_spin = 1`, built only when
//!   `scf.ProExpn.VNA off`).

use std::sync::Arc;

use sphaira_atomdata::{
    AtomicElectrostatics, InnerBehavior, Interpolation, LogGrid, OuterBehavior, RadialTable,
    SpeciesData,
};
use sphaira_comm::{Comm, Spin};
use sphaira_structure::Structure;

use crate::error::GridError;
use crate::field::{RealField, validate_spin_count};
use crate::plans::SpherePlan;
use crate::spec::vec_norm;
use crate::spheres::AtomSpheres;

#[cfg(test)]
mod tests;

/// Per-species `scf.pcc.opencore` assignment of partial-core-correction density to spin channels
/// (`grid-poisson-xc.md` §2.3).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum PccOpenCore {
    /// `0` (default): half of `n^pcc_I` added to spin up and half to spin down.
    #[default]
    Balanced,
    /// `+1`: all of `n^pcc_I` added to spin up (collinear spin-polarized only).
    Up,
    /// `-1`: all of `n^pcc_I` added to spin down (collinear spin-polarized only).
    Down,
}

impl PccOpenCore {
    /// Parses the integer keyword value `0`, `+1`, or `-1` from `<scf.pcc.opencore`.
    ///
    /// # Errors
    ///
    /// [`GridError::InvalidParameter`] if `code` is not `-1`, `0`, or `1`.
    pub fn from_code(code: i32) -> Result<Self, GridError> {
        match code {
            0 => Ok(Self::Balanced),
            1 => Ok(Self::Up),
            -1 => Ok(Self::Down),
            other => Err(GridError::InvalidParameter {
                detail: format!(
                    "invalid scf.pcc.opencore value {other}; expected -1 (down), 0 (balanced), or +1 (up)"
                ),
            }),
        }
    }

    /// Spin weights `[w_up, w_down]` (always summing to `1.0`).
    pub const fn spin_weights(self) -> [f64; 2] {
        match self {
            Self::Balanced => [0.5, 0.5],
            Self::Up => [1.0, 0.0],
            Self::Down => [0.0, 1.0],
        }
    }
}

/// Precomputed per-species radial tables used to evaluate the constant grid fields `n^a`,
/// `n^pcc`, `n^init`, and `V_NA` (`neutral-atom.md` §1.1–§1.3, `grid-poisson-xc.md` §2.2–§2.3).
///
/// Replicated on every rank.
#[derive(Clone, Debug)]
pub struct SpeciesGridTables {
    valence_charge: f64,
    cutoff_radius: f64,
    asymptotic_scale: f64,
    renorm_atomic_density: Option<RadialTable>,
    pcc_density: Option<RadialTable>,
    /// `n^pcc` resampled onto the PAO radial grid, for the atom-centred XC integral only.
    atom_centered_pcc_density: Option<RadialTable>,
    v_na: Option<RadialTable>,
}

impl SpeciesGridTables {
    /// Builds per-species constant-field radial tables from [`SpeciesData`]
    /// (`neutral-atom.md` §1.1–§1.3, §1.5 (i)–(iii), `grid-poisson-xc.md` §2.2–§2.3).
    ///
    /// Delegates the neutral-atom electrostatics (`n^a` renormalization, `V^a_H` on the VPS grid
    /// via 1500-point Gauss–Legendre in `ln r`, asymptotic correction `s_I`, and smooth Fermi
    /// truncation of `V^{na}`) to [`AtomicElectrostatics::build`], cutting `n^a` at `r_c` for the
    /// real-space grid (`grid-poisson-xc.md` §2.2).
    ///
    /// - Interpolates the VPS `n^pcc(r)` in `ln r` for the grid terms, and tabulates that
    ///   interpolant on the PAO radial grid for the atom-centred XC integral
    ///   (`grid-poisson-xc.md` §4.7, "Interpolation of the partial core density"). Both are `0`
    ///   for `r >= r_c`.
    /// - Empty atoms (`AtomSpecies == 0` or `Z_v == 0`) get `n^a = 0`, `V_NA = 0`.
    ///
    /// # Errors
    ///
    /// [`GridError::AtomData`] or [`GridError::InvalidParameter`] if radial tables are malformed
    /// or `n^a` integrates to a non-positive value.
    pub fn from_species(species: &SpeciesData) -> Result<Self, GridError> {
        let electro = AtomicElectrostatics::build(species)?;
        Self::from_electrostatics(species, &electro)
    }

    /// Builds per-species constant-field radial tables reusing a precomputed
    /// [`AtomicElectrostatics`] for `species` (`neutral-atom.md` §1.1–§1.3, §1.5 (i)–(iii),
    /// `grid-poisson-xc.md` §2.2–§2.3, §4.7).
    ///
    /// This avoids repeating the 1500-point Gauss–Legendre atomic Hartree quadrature when a driver
    /// has already built [`AtomicElectrostatics`] for the two-center tables, while guaranteeing
    /// that the projector-expansion and grid `V^{na}` paths share the exact same radial potential.
    ///
    /// # Errors
    ///
    /// * [`GridError::InvalidParameter`] if `electro` disagrees with `species` on valence charge or
    ///   cutoff radius.
    /// * [`GridError::AtomData`] if the partial core density cannot be tabulated on the PAO grid.
    pub fn from_electrostatics(
        species: &SpeciesData,
        electro: &AtomicElectrostatics,
    ) -> Result<Self, GridError> {
        let r_c = species.cutoff_radius();
        let z_v = species.valence_charge();
        let is_empty_atom = species.pao().atom_species == 0.0
            || z_v == 0.0
            || species.pao().valence_density.is_none();
        let expected_z = if is_empty_atom { 0.0 } else { z_v };
        if (electro.cutoff_radius - r_c).abs() > 1e-12
            || (electro.valence_charge - expected_z).abs() > 1e-12
        {
            return Err(GridError::InvalidParameter {
                detail: format!(
                    "AtomicElectrostatics (Z={}, r_c={}) does not match species (Z={expected_z}, r_c={r_c}); build both from the same SpeciesData",
                    electro.valence_charge, electro.cutoff_radius
                ),
            });
        }

        let pcc_uncut = species
            .vps()
            .pcc_density
            .as_ref()
            .map(|t| t.clone().with_interpolation(Interpolation::CubicInLnR));
        let atom_centered_pcc_density = pcc_uncut
            .as_ref()
            .map(|pcc| {
                let pao_grid = species.pao().valence_density.as_ref().map(|d| *d.grid());
                let grid = pao_grid.unwrap_or(*pcc.grid());
                tabulate_pcc_on(pcc, grid, Interpolation::CubicInLnR, r_c)
            })
            .transpose()?;
        let pcc_density = pcc_uncut.map(|t| t.with_cutoff(r_c));

        let renorm_atomic_density = electro
            .renorm_density
            .as_ref()
            .map(|t| t.clone().with_cutoff(r_c));

        Ok(Self {
            valence_charge: electro.valence_charge,
            cutoff_radius: r_c,
            asymptotic_scale: electro.asymptotic_scale,
            renorm_atomic_density,
            pcc_density,
            atom_centered_pcc_density,
            v_na: electro.v_na.clone(),
        })
    }

    /// Constructs [`SpeciesGridTables`] directly from caller-supplied radial tables (for example
    /// analytic Gaussians in tests).
    ///
    /// The tables are used as given, except that the atom-centred partial core density is
    /// `pcc_density` tabulated on the grid of `renorm_atomic_density` with that table's
    /// interpolation (its own if that is `None`) and cut at `cutoff_radius`. If the two grids
    /// differ, give `pcc_density` no cutoff below the last point of the other grid.
    ///
    /// # Errors
    ///
    /// [`GridError::InvalidParameter`] if `valence_charge` or `cutoff_radius` is negative or
    /// non-finite, or [`GridError::AtomData`] if the partial core density cannot be tabulated.
    pub fn from_tables(
        valence_charge: f64,
        cutoff_radius: f64,
        renorm_atomic_density: Option<RadialTable>,
        pcc_density: Option<RadialTable>,
        v_na: Option<RadialTable>,
    ) -> Result<Self, GridError> {
        if !valence_charge.is_finite() || valence_charge < 0.0 {
            return Err(GridError::InvalidParameter {
                detail: format!("valence_charge {valence_charge} must be finite and non-negative"),
            });
        }
        if !cutoff_radius.is_finite() || cutoff_radius < 0.0 {
            return Err(GridError::InvalidParameter {
                detail: format!("cutoff_radius {cutoff_radius} must be finite and non-negative"),
            });
        }
        let atom_centered_pcc_density = pcc_density
            .as_ref()
            .map(|pcc| {
                let like = renorm_atomic_density.as_ref().unwrap_or(pcc);
                tabulate_pcc_on(pcc, *like.grid(), like.interpolation(), cutoff_radius)
            })
            .transpose()?;
        Ok(Self {
            valence_charge,
            cutoff_radius,
            asymptotic_scale: 1.0,
            atom_centered_pcc_density,
            renorm_atomic_density,
            pcc_density,
            v_na,
        })
    }

    /// Valence charge `Z_v` (0 for empty atoms).
    pub fn valence_charge(&self) -> f64 {
        self.valence_charge
    }

    /// Cutoff radius `r_c` in bohr.
    pub fn cutoff_radius(&self) -> f64 {
        self.cutoff_radius
    }

    /// Asymptotic correction factor `s_I = -V_loc(r_*) / V^a_H(r_*)`.
    pub fn asymptotic_scale(&self) -> f64 {
        self.asymptotic_scale
    }

    /// Evaluates the renormalized atomic density `n^a(r)` (`0` outside `r_c`).
    #[inline]
    pub fn eval_atomic_density(&self, r: f64) -> f64 {
        self.eval_atomic_density_with_derivative(r).0
    }

    /// Evaluates the renormalized atomic density `n^a(r)` and its radial derivative
    /// `d n^a / dr` from the same radial interpolant used by [`Self::eval_atomic_density`]
    /// (`energy-force.md`, "Derivatives of grid terms", item 2).
    #[inline]
    pub fn eval_atomic_density_with_derivative(&self, r: f64) -> (f64, f64) {
        match &self.renorm_atomic_density {
            Some(t) => t.eval_with_derivative(r),
            None => (0.0, 0.0),
        }
    }

    /// Evaluates the partial core density `n^pcc(r)` used on the real-space grid (`0` outside
    /// `r_c` or if absent).
    #[inline]
    pub fn eval_pcc_density(&self, r: f64) -> f64 {
        self.eval_pcc_density_with_derivative(r).0
    }

    /// Evaluates the grid partial core density `n^pcc(r)` and its radial derivative
    /// `d n^pcc / dr` from the same radial interpolant used by [`Self::eval_pcc_density`]
    /// (`grid-poisson-xc.md` §4.7; `energy-force.md`, "Derivatives of grid terms", item 3).
    #[inline]
    pub fn eval_pcc_density_with_derivative(&self, r: f64) -> (f64, f64) {
        match &self.pcc_density {
            Some(t) => t.eval_with_derivative(r),
            None => (0.0, 0.0),
        }
    }

    /// Evaluates the partial core density of the atom-centred XC integral `E_xc^(0)`: `n^pcc`
    /// tabulated on the PAO radial grid (`0` outside `r_c` or if absent; `grid-poisson-xc.md`
    /// §4.7). It differs from [`Self::eval_pcc_density`] between the grid points.
    #[inline]
    pub fn eval_atom_centered_pcc_density(&self, r: f64) -> f64 {
        self.eval_atom_centered_pcc_density_with_derivative(r).0
    }

    /// Evaluates the atom-centred partial core density of `E_xc^(0)` and its radial derivative
    /// `d n^pcc / dr` from the same PAO-grid interpolant used by
    /// [`Self::eval_atom_centered_pcc_density`] (`grid-poisson-xc.md` §4.7; `energy-force.md`,
    /// "Derivatives of grid terms", item 5).
    #[inline]
    pub fn eval_atom_centered_pcc_density_with_derivative(&self, r: f64) -> (f64, f64) {
        match &self.atom_centered_pcc_density {
            Some(t) => t.eval_with_derivative(r),
            None => (0.0, 0.0),
        }
    }

    /// Evaluates the neutral-atom potential `V^{na}(r)` (`0` outside `r_c` or for empty atoms).
    #[inline]
    pub fn eval_v_na(&self, r: f64) -> f64 {
        self.eval_v_na_with_derivative(r).0
    }

    /// Evaluates the grid neutral-atom potential `V^{na}(r)` and its radial derivative
    /// `d V^{na} / dr` from the same radial interpolant used by [`Self::eval_v_na`]
    /// (`energy-force.md`, "Derivatives of grid terms", item 4).
    #[inline]
    pub fn eval_v_na_with_derivative(&self, r: f64) -> (f64, f64) {
        match &self.v_na {
            Some(t) => t.eval_with_derivative(r),
            None => (0.0, 0.0),
        }
    }
}

/// The partial core density `pcc` tabulated on `grid`, to be interpolated by `interpolation`
/// (`grid-poisson-xc.md` §4.7). The cutoff is applied to the result only, so the knots beyond
/// `r_c` hold the values of `pcc` there, as the atomic-density table does.
fn tabulate_pcc_on(
    pcc: &RadialTable,
    grid: LogGrid,
    interpolation: Interpolation,
    r_c: f64,
) -> Result<RadialTable, GridError> {
    // On the same grid the stored values are the knot values, whatever cutoff `pcc` has.
    let values = if pcc.grid().same_as(&grid) {
        pcc.values().to_vec()
    } else {
        (0..grid.len()).map(|i| pcc.eval(grid.r(i))).collect()
    };
    Ok(
        RadialTable::new(grid, values, InnerBehavior::EvenQuadratic)?
            .with_outer(OuterBehavior::Constant)
            .with_interpolation(interpolation)
            .with_cutoff(r_c),
    )
}

/// Bundle of constant real-space grid fields built once per structure (`data-structures.md` §6.2).
#[derive(Clone, Debug)]
pub struct ConstantFields {
    /// Total superposition of renormalized atomic densities `n^a(r)` (`n_spin = 1`).
    pub atomic_density: RealField,
    /// Per-spin partial-core-correction density `n^pcc_σ(r)` (`n_spin = 1` or `2`).
    pub pcc_density: RealField,
    /// Per-spin initial density `n^init_σ(r)` scaled by input up/down electrons (`n_spin = 1` or `2`).
    pub initial_density: RealField,
    /// Grid neutral-atom potential `V_NA(r)` (`n_spin = 1`), present only when
    /// `scf.ProExpn.VNA off` (`include_v_na == true`).
    pub v_na: Option<RealField>,
}

impl ConstantFields {
    /// Builds all constant fields (`n^a`, `n^pcc`, `n^init`, and optionally `V_NA`) collectively
    /// via `plan` (`data-structures.md` §6.2, `grid-poisson-xc.md` §2.2–§2.3, §5.1,
    /// `neutral-atom.md` §5, `density-mixing.md` §6).
    ///
    /// # Errors
    ///
    /// * [`GridError::InvalidSpinCount`] if `n_spin` is not `1` or `2`.
    /// * [`GridError::InvalidParameter`] if `open_core.len() != tables.len()`, if any non-balanced
    ///   `PccOpenCore` is passed with `n_spin == 1`, or on species/structure mismatches.
    /// * [`GridError::CommMismatch`] / [`GridError::GridMismatch`] if `comm`, `spheres`, and `plan`
    ///   disagree.
    #[allow(clippy::too_many_arguments)]
    // INVARIANT: thin driver taking explicit replicated inputs and plans per `data-structures.md` §9.
    pub fn build<C: Comm>(
        comm: &C,
        structure: &Structure,
        tables: &[SpeciesGridTables],
        open_core: &[PccOpenCore],
        spheres: &AtomSpheres,
        plan: &SpherePlan,
        n_spin: usize,
        include_v_na: bool,
    ) -> Result<Self, GridError> {
        let atomic_density = build_atomic_density(comm, structure, tables, spheres, plan)?;
        let pcc_density =
            build_pcc_density(comm, structure, tables, open_core, spheres, plan, n_spin)?;
        let initial_density =
            build_initial_density(comm, structure, tables, spheres, plan, n_spin)?;
        let v_na = if include_v_na {
            Some(build_v_na_grid(comm, structure, tables, spheres, plan)?)
        } else {
            None
        };
        Ok(Self {
            atomic_density,
            pcc_density,
            initial_density,
            v_na,
        })
    }
}

/// Builds the total renormalized atomic density superposition `n^a(r) = Σ_{I, L} n^a_I(||r - R_I - L||)`
/// (`n_spin = 1`) by scatter-add through `plan` (`grid-poisson-xc.md` §2.2, `data-structures.md` §6.2).
///
/// # Errors
///
/// Any validation or communicator error from structure/table checking or [`SpherePlan::scatter_add_into`].
pub fn build_atomic_density<C: Comm>(
    comm: &C,
    structure: &Structure,
    tables: &[SpeciesGridTables],
    spheres: &AtomSpheres,
    plan: &SpherePlan,
) -> Result<RealField, GridError> {
    validate_constant_inputs(structure, tables, spheres, plan)?;
    let mut sphere_vals = vec![0.0f64; spheres.n_points()];
    for (li, &atom) in spheres.local_atoms().iter().enumerate() {
        let sp = &tables[structure.species(atom).index()];
        let range = spheres.atom_range(li);
        let disps = spheres.atom_point_disps(li);
        for (dst, &disp) in sphere_vals[range].iter_mut().zip(disps) {
            *dst = sp.eval_atomic_density(vec_norm(disp));
        }
    }
    plan.scatter_add(comm, Arc::clone(spheres.spec()), &sphere_vals)
}

/// Builds the partial-core-correction density `n^pcc_σ(r)` (`n_spin = 1` or `2`) by scatter-add
/// through `plan` (`grid-poisson-xc.md` §2.3, `data-structures.md` §6.2).
///
/// - When `n_spin == 1` (unpolarized): the single spin channel stores `0.5 * n^pcc(r)` (half per
///   spin). Every entry in `open_core` must be [`PccOpenCore::Balanced`].
/// - When `n_spin == 2` (collinear spin-polarized): each species contributes `w_up * n^pcc_I` to
///   `Spin(0)` and `w_down * n^pcc_I` to `Spin(1)` according to `open_core[species]`.
///
/// # Errors
///
/// * [`GridError::InvalidSpinCount`] if `n_spin` is not `1` or `2`.
/// * [`GridError::InvalidParameter`] if `open_core.len() != tables.len()` or if any species has
///   `Up`/`Down` when `n_spin == 1`.
/// * Any validation or communicator error from [`SpherePlan::scatter_add_into`].
pub fn build_pcc_density<C: Comm>(
    comm: &C,
    structure: &Structure,
    tables: &[SpeciesGridTables],
    open_core: &[PccOpenCore],
    spheres: &AtomSpheres,
    plan: &SpherePlan,
    n_spin: usize,
) -> Result<RealField, GridError> {
    validate_spin_count(n_spin)?;
    validate_constant_inputs(structure, tables, spheres, plan)?;
    if open_core.len() != tables.len() {
        return Err(GridError::InvalidParameter {
            detail: format!(
                "open_core length ({}) does not match species tables length ({})",
                open_core.len(),
                tables.len()
            ),
        });
    }
    if n_spin == 1 && open_core.iter().any(|&oc| oc != PccOpenCore::Balanced) {
        return Err(GridError::InvalidParameter {
            detail: "scf.pcc.opencore (+1/-1) is only valid for spin-polarized calculations (n_spin = 2)"
                .to_string(),
        });
    }

    let mut field = RealField::zeros(
        Arc::clone(spheres.spec()),
        Arc::clone(plan.grid_partition()),
        plan.rank(),
        n_spin,
    )?;

    let mut sphere_vals = vec![0.0f64; spheres.n_points()];
    for spin_idx in 0..n_spin {
        for (li, &atom) in spheres.local_atoms().iter().enumerate() {
            let sp_id = structure.species(atom).index();
            let sp = &tables[sp_id];
            let weight = open_core[sp_id].spin_weights()[spin_idx];
            let range = spheres.atom_range(li);
            let disps = spheres.atom_point_disps(li);
            if weight == 0.0 {
                sphere_vals[range].fill(0.0);
            } else {
                for (dst, &disp) in sphere_vals[range].iter_mut().zip(disps) {
                    *dst = weight * sp.eval_pcc_density(vec_norm(disp));
                }
            }
        }
        plan.scatter_add_into(comm, &sphere_vals, &mut field, Spin::new(spin_idx))?;
    }
    Ok(field)
}

/// Builds the initial density `n^init_σ(r)` (`n_spin = 1` or `2`) by scaling each atom's
/// renormalized atomic density by its input up/down electron numbers (`density-mixing.md` §6,
/// `data-structures.md` §6.2).
///
/// - When `n_spin == 2`: atom `I` scales `n^a_I` by `N_I^↑ / Z_I` for `Spin(0)` and `N_I^↓ / Z_I`
///   for `Spin(1)` (0 if `Z_I == 0`).
/// - When `n_spin == 1`: the single per-spin channel stores `0.5 * (N_I^↑ + N_I^↓) / Z_I * n^a_I`
///   (half each in the unpolarized case), so the total density `2 * n^init[0]` integrates to
///   `Σ_I (N_I^↑ + N_I^↓)`.
///
/// # Errors
///
/// * [`GridError::InvalidSpinCount`] if `n_spin` is not `1` or `2`.
/// * Any validation or communicator error from [`SpherePlan::scatter_add_into`].
pub fn build_initial_density<C: Comm>(
    comm: &C,
    structure: &Structure,
    tables: &[SpeciesGridTables],
    spheres: &AtomSpheres,
    plan: &SpherePlan,
    n_spin: usize,
) -> Result<RealField, GridError> {
    validate_spin_count(n_spin)?;
    validate_constant_inputs(structure, tables, spheres, plan)?;

    let mut field = RealField::zeros(
        Arc::clone(spheres.spec()),
        Arc::clone(plan.grid_partition()),
        plan.rank(),
        n_spin,
    )?;

    let mut sphere_vals = vec![0.0f64; spheres.n_points()];
    for spin_idx in 0..n_spin {
        for (li, &atom) in spheres.local_atoms().iter().enumerate() {
            let sp = &tables[structure.species(atom).index()];
            let z_v = sp.valence_charge();
            let [n_up, n_dn] = structure.init_electrons(atom);
            let scale = if z_v == 0.0 {
                0.0
            } else if n_spin == 1 {
                0.5 * (n_up + n_dn) / z_v
            } else if spin_idx == 0 {
                n_up / z_v
            } else {
                n_dn / z_v
            };
            let range = spheres.atom_range(li);
            let disps = spheres.atom_point_disps(li);
            if scale == 0.0 {
                sphere_vals[range].fill(0.0);
            } else {
                for (dst, &disp) in sphere_vals[range].iter_mut().zip(disps) {
                    *dst = scale * sp.eval_atomic_density(vec_norm(disp));
                }
            }
        }
        plan.scatter_add_into(comm, &sphere_vals, &mut field, Spin::new(spin_idx))?;
    }
    Ok(field)
}

/// Builds the neutral-atom potential `V_NA(r) = Σ_{K, L} V^{na}_K(||r - R_K - L||)` on the grid
/// (`n_spin = 1`), used when `scf.ProExpn.VNA off` (`neutral-atom.md` §5, `grid-poisson-xc.md`
/// §5.1, `data-structures.md` §6.2).
///
/// # Errors
///
/// Any validation or communicator error from structure/table checking or [`SpherePlan::scatter_add_into`].
pub fn build_v_na_grid<C: Comm>(
    comm: &C,
    structure: &Structure,
    tables: &[SpeciesGridTables],
    spheres: &AtomSpheres,
    plan: &SpherePlan,
) -> Result<RealField, GridError> {
    validate_constant_inputs(structure, tables, spheres, plan)?;
    let mut sphere_vals = vec![0.0f64; spheres.n_points()];
    for (li, &atom) in spheres.local_atoms().iter().enumerate() {
        let sp = &tables[structure.species(atom).index()];
        let range = spheres.atom_range(li);
        let disps = spheres.atom_point_disps(li);
        for (dst, &disp) in sphere_vals[range].iter_mut().zip(disps) {
            *dst = sp.eval_v_na(vec_norm(disp));
        }
    }
    plan.scatter_add(comm, Arc::clone(spheres.spec()), &sphere_vals)
}

pub(crate) fn validate_constant_inputs(
    structure: &Structure,
    tables: &[SpeciesGridTables],
    spheres: &AtomSpheres,
    plan: &SpherePlan,
) -> Result<(), GridError> {
    structure.validate_species_count(tables.len())?;
    if spheres.atom_partition().n_atoms() != structure.n_atoms() {
        return Err(GridError::GridMismatch {
            detail: format!(
                "AtomSpheres n_atoms ({}) != Structure n_atoms ({})",
                spheres.atom_partition().n_atoms(),
                structure.n_atoms()
            ),
        });
    }
    if spheres.n_points() != plan.n_sphere_points() {
        return Err(GridError::GridMismatch {
            detail: format!(
                "AtomSpheres n_points ({}) != SpherePlan n_sphere_points ({})",
                spheres.n_points(),
                plan.n_sphere_points()
            ),
        });
    }
    Ok(())
}
