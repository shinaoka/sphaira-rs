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

use std::f64::consts::PI;
use std::sync::Arc;

use sphaira_atomdata::{
    InnerBehavior, Interpolation, LogGrid, OuterBehavior, RadialTable, SpeciesData,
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
    /// (`neutral-atom.md` §1.1–§1.3, `grid-poisson-xc.md` §2.2–§2.3).
    ///
    /// - Renormalizes `n^a(r)` so the plain sum `4π Δ Σ_i r_i^3 n^a(r_i)` over all table points
    ///   equals `Z_v` (`neutral-atom.md` §1.2), interpolates it in `ln r` (§1.5 (i)), and
    ///   evaluates to `0` for `r >= r_c` (`grid-poisson-xc.md` §2.2).
    /// - Computes `V^a_H(r)`, applies the asymptotic correction `s_I = -V_loc(r_*) / V^a_H(r_*)`
    ///   at the VPS point closest to `r_c`, and applies the smooth Fermi truncation
    ///   `(V_loc + s_I V^a_H) / (1 + exp(20 (r - r_c)))` with `0` outside `r_c`.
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
        let r_c = species.cutoff_radius();
        let z_v = species.valence_charge();
        let is_empty_atom = species.pao().atom_species == 0.0 || z_v == 0.0;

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

        let raw_density = match species.pao().valence_density.as_ref() {
            Some(d) if !is_empty_atom => d,
            _ => {
                return Ok(Self {
                    valence_charge: 0.0,
                    cutoff_radius: r_c,
                    asymptotic_scale: 1.0,
                    renorm_atomic_density: None,
                    pcc_density,
                    atom_centered_pcc_density,
                    v_na: None,
                });
            }
        };

        // 1. Renormalize n^a so that the plain sum 4π Δ Σ r_i^3 n(r_i) over all table points
        // equals Z_v (`neutral-atom.md` §1.2). On the grid it is interpolated in ln r (§1.5 (i))
        // and placed only inside r_c (`grid-poisson-xc.md` §2.2).
        let grid = *raw_density.grid();
        let plain_sum: f64 = raw_density
            .values()
            .iter()
            .enumerate()
            .map(|(i, &v)| grid.r(i).powi(3) * v)
            .sum();
        let q_raw = 4.0 * PI * grid.dx() * plain_sum;
        if !q_raw.is_finite() || q_raw <= 0.0 {
            return Err(GridError::InvalidParameter {
                detail: format!("atomic valence density integral is non-positive ({q_raw})"),
            });
        }
        let scale_n = z_v / q_raw;
        let renorm_vals: Vec<f64> = raw_density.values().iter().map(|&v| v * scale_n).collect();
        let renorm_atomic_density =
            RadialTable::new(grid, renorm_vals, InnerBehavior::EvenQuadratic)?
                .with_outer(OuterBehavior::Constant)
                .with_interpolation(Interpolation::CubicInLnR)
                .with_cutoff(r_c);

        // 2. Compute V^a_H(r) on the PAO log grid and map onto the VPS grid (`neutral-atom.md` §1.1).
        let vh_on_pao = atomic_hartree_on_log_grid(&renorm_atomic_density, z_v)?;
        let vps_loc = &species.vps().local_potential;
        let vps_grid = *vps_loc.grid();
        let n_vps = vps_grid.len();
        let mut vh_vps_vals = Vec::with_capacity(n_vps);
        for i in 0..n_vps {
            let r = vps_grid.r(i);
            let vh = if r >= r_c || r > vh_on_pao.grid().r_last() {
                z_v / r
            } else {
                vh_on_pao.eval(r)
            };
            vh_vps_vals.push(vh);
        }

        // 3. Asymptotic correction s_I = -V_loc(r_*) / V^a_H(r_*) at VPS point closest to r_c (§1.3).
        let mut best_idx = 0usize;
        let mut best_diff = f64::INFINITY;
        for i in 0..n_vps {
            let diff = (vps_grid.r(i) - r_c).abs();
            if diff < best_diff {
                best_diff = diff;
                best_idx = i;
            }
        }
        let vloc_rc = vps_loc.values()[best_idx];
        let vh_rc = vh_vps_vals[best_idx];
        let s_i = if vh_rc.abs() > 1e-30 {
            -vloc_rc / vh_rc
        } else {
            1.0
        };
        for v in &mut vh_vps_vals {
            *v *= s_i;
        }

        // 4. Smooth Fermi truncation (`neutral-atom.md` §1.3 step 3).
        let mut vna_vals = Vec::with_capacity(n_vps);
        for (i, &vh_val) in vh_vps_vals.iter().enumerate() {
            let r = vps_grid.r(i);
            if r <= r_c {
                let raw = vps_loc.values()[i] + vh_val;
                let fermi = 1.0 / (1.0 + (20.0 * (r - r_c)).exp());
                vna_vals.push(raw * fermi);
            } else {
                vna_vals.push(0.0);
            }
        }
        let v_na =
            RadialTable::new(vps_grid, vna_vals, InnerBehavior::EvenQuadratic)?.with_cutoff(r_c);

        Ok(Self {
            valence_charge: z_v,
            cutoff_radius: r_c,
            asymptotic_scale: s_i,
            renorm_atomic_density: Some(renorm_atomic_density),
            pcc_density,
            atom_centered_pcc_density,
            v_na: Some(v_na),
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
        match &self.renorm_atomic_density {
            Some(t) => t.eval(r),
            None => 0.0,
        }
    }

    /// Evaluates the partial core density `n^pcc(r)` used on the real-space grid (`0` outside
    /// `r_c` or if absent).
    #[inline]
    pub fn eval_pcc_density(&self, r: f64) -> f64 {
        match &self.pcc_density {
            Some(t) => t.eval(r),
            None => 0.0,
        }
    }

    /// Evaluates the partial core density of the atom-centred XC integral `E_xc^(0)`: `n^pcc`
    /// tabulated on the PAO radial grid (`0` outside `r_c` or if absent; `grid-poisson-xc.md`
    /// §4.7). It differs from [`Self::eval_pcc_density`] between the grid points.
    #[inline]
    pub fn eval_atom_centered_pcc_density(&self, r: f64) -> f64 {
        match &self.atom_centered_pcc_density {
            Some(t) => t.eval(r),
            None => 0.0,
        }
    }

    /// Evaluates the neutral-atom potential `V^{na}(r)` (`0` outside `r_c` or for empty atoms).
    #[inline]
    pub fn eval_v_na(&self, r: f64) -> f64 {
        match &self.v_na {
            Some(t) => t.eval(r),
            None => 0.0,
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

fn validate_constant_inputs(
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

/// Computes `V^a_H(r) = (4π / r) ∫_0^r r'^2 n(r') dr' + 4π ∫_r^∞ r' n(r') dr'` on the log grid
/// of `density` (`neutral-atom.md` §1.1) via 3-point Gauss–Legendre quadrature in `x = ln r`.
fn atomic_hartree_on_log_grid(density: &RadialTable, z_v: f64) -> Result<RadialTable, GridError> {
    const GL3_X: [f64; 3] = [-0.774_596_669_241_483_4, 0.0, 0.774_596_669_241_483_4];
    const GL3_W: [f64; 3] = [
        0.555_555_555_555_555_6,
        0.888_888_888_888_888_8,
        0.555_555_555_555_555_6,
    ];

    let grid = *density.grid();
    let n = grid.len();
    let half_dx = 0.5 * grid.dx();

    let mut seg_inner = vec![0.0; n - 1];
    let mut seg_outer = vec![0.0; n - 1];
    for i in 0..(n - 1) {
        let mid_x = grid.x(i) + half_dx;
        let mut s_in = 0.0;
        let mut s_out = 0.0;
        for q in 0..3 {
            let r = (mid_x + half_dx * GL3_X[q]).exp();
            let nr = density.eval(r);
            let w = half_dx * GL3_W[q];
            let r2 = r * r;
            s_in += w * r2 * r * nr;
            s_out += w * r2 * nr;
        }
        seg_inner[i] = s_in;
        seg_outer[i] = s_out;
    }

    let r0 = grid.r(0);
    let mut inner = vec![0.0; n];
    inner[0] = r0.powi(3) * density.eval(r0) / 3.0;
    for i in 0..(n - 1) {
        inner[i + 1] = inner[i] + seg_inner[i];
    }

    let mut outer = vec![0.0; n];
    for i in (0..(n - 1)).rev() {
        outer[i] = outer[i + 1] + seg_outer[i];
    }

    let mut vh = Vec::with_capacity(n);
    for i in 0..n {
        let r = grid.r(i);
        if let Some(rc) = density.cutoff()
            && r >= rc
        {
            vh.push(z_v / r);
            continue;
        }
        vh.push(4.0 * PI * (inner[i] / r + outer[i]));
    }
    Ok(RadialTable::new(grid, vh, InnerBehavior::EvenQuadratic)?)
}
