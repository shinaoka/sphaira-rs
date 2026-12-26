//! Per-species neutral-atom electrostatics: renormalized valence density `n^a_I`, atomic Hartree
//! potential `V^a_{H,I}` with asymptotic correction `s_I`, and smoothly truncated neutral-atom
//! potential `V^{na}_I` (`neutral-atom.md` §1.1–§1.3, §1.5 (i)–(iii)).
//!
//! Shared by both the two-center projector-expansion path (`sphaira-twocenter`) and the real-space
//! grid path (`sphaira-grid`, `scf.ProExpn.VNA off`), so both paths evaluate the same radial
//! neutral-atom potential.

use std::f64::consts::PI;

use crate::error::AtomDataError;
use crate::radial::{InnerBehavior, Interpolation, LogGrid, OuterBehavior, RadialTable};
use crate::species::SpeciesData;

#[cfg(test)]
mod tests;

/// Gauss–Legendre points of each of the two integrals of the atomic Hartree potential
/// (`neutral-atom.md` §1.5 (ii)).
pub const HARTREE_GL_POINTS: usize = 1500;

/// Renormalized atomic valence density `n^a_I`, atomic Hartree potential `V^a_{H,I}` (after
/// asymptotic correction), and neutral-atom potential `V^{na}_I` for one species
/// (`neutral-atom.md` §1.1–§1.3, §1.5 (i)–(iii)).
#[derive(Clone, Debug)]
pub struct AtomicElectrostatics {
    /// Valence charge `Z_v` (0 for empty atoms).
    pub valence_charge: f64,
    /// PAO cutoff radius `r_c` (bohr).
    pub cutoff_radius: f64,
    /// Asymptotic correction factor `s_I = -V_loc(r_*) / V_H^a(r_*)` (`1.0` for empty atoms).
    pub asymptotic_scale: f64,
    /// Renormalized atomic valence density `n^a_I(r)` (bohr^-3), not cut at `r_c`, `None` for
    /// empty atoms.
    pub renorm_density: Option<RadialTable>,
    /// Atomic Hartree potential `s_I V^a_{H,I}(r)` on the VPS grid, `None` for empty atoms.
    pub atomic_hartree: Option<RadialTable>,
    /// Smoothly truncated neutral-atom potential `V^{na}_I(r)` on the VPS grid, `None` for empty
    /// atoms.
    pub v_na: Option<RadialTable>,
}

impl AtomicElectrostatics {
    /// Builds `n^a`, `V^a_H` (with asymptotic correction), and `V^{na}` for `species`
    /// (`neutral-atom.md` §1.1–§1.3, with the quadrature and interpolation of §1.5 (i)–(iii)).
    ///
    /// # Errors
    ///
    /// * [`AtomDataError::Inconsistent`] if `n^a` integrates to a non-positive or non-finite value.
    /// * [`AtomDataError::Quadrature`] if Gauss–Legendre quadrature generation fails.
    /// * [`AtomDataError::Grid`] if a radial table cannot be constructed.
    pub fn build(species: &SpeciesData) -> Result<Self, AtomDataError> {
        let r_c = species.cutoff_radius();
        let z_v = species.valence_charge();
        let is_empty_atom = species.pao().atom_species == 0.0 || z_v == 0.0;
        let raw_density = match species.pao().valence_density.as_ref() {
            Some(d) if !is_empty_atom => d,
            _ => {
                return Ok(Self {
                    valence_charge: 0.0,
                    cutoff_radius: r_c,
                    asymptotic_scale: 1.0,
                    renorm_density: None,
                    atomic_hartree: None,
                    v_na: None,
                });
            }
        };

        // 1. Renormalize n^a so that the plain sum 4π Δ Σ r_i^3 n(r_i) over all table points
        // equals Z_v (`neutral-atom.md` §1.2).
        let q_raw = plain_sum_4pi_r2(raw_density);
        if !q_raw.is_finite() || q_raw <= 0.0 {
            return Err(AtomDataError::Inconsistent {
                file_kind: "PAO",
                detail: format!("atomic valence density integral is non-positive ({q_raw})"),
            });
        }
        let scale_n = z_v / q_raw;
        let renorm_vals: Vec<f64> = raw_density.values().iter().map(|&v| v * scale_n).collect();
        let renorm_density = RadialTable::new(
            *raw_density.grid(),
            renorm_vals,
            InnerBehavior::EvenQuadratic,
        )?
        .with_outer(OuterBehavior::Constant)
        .with_interpolation(Interpolation::CubicInLnR);

        // 2. V^a_H at every point of the VPS grid (`neutral-atom.md` §1.3 step 1, §1.5 (ii)).
        let vps_loc = &species.vps().local_potential;
        let vps_grid = *vps_loc.grid();
        let n_vps = vps_grid.len();
        let radii: Vec<f64> = (0..n_vps).map(|i| vps_grid.r(i)).collect();
        let mut vh_vps_vals = atomic_hartree_at(&renorm_density, &radii)?;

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
        let atomic_hartree =
            RadialTable::new(vps_grid, vh_vps_vals.clone(), InnerBehavior::EvenQuadratic)?
                .with_interpolation(Interpolation::CubicInLnR);

        // 4. Smooth Fermi-type truncation V^{na}_I(r) (`neutral-atom.md` §1.3 step 3).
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
            renorm_density: Some(renorm_density),
            atomic_hartree: Some(atomic_hartree),
            v_na: Some(v_na),
        })
    }

    /// Evaluates the atomic Hartree potential `V^a_H(r)` and its radial derivative `dV^a_H/dr`
    /// (`Z_v / r` and `-Z_v / r^2` outside the VPS grid; `energy-force.md`, "Screened
    /// interatomic terms" and "Derivatives of screened interatomic terms").
    pub fn eval_atomic_hartree_with_derivative(&self, r: f64) -> (f64, f64) {
        match self.atomic_hartree.as_ref() {
            None => (0.0, 0.0),
            Some(table) => {
                if r <= table.grid().r_last() {
                    table.eval_with_derivative(r)
                } else {
                    (self.valence_charge / r, -self.valence_charge / (r * r))
                }
            }
        }
    }

    /// Evaluates the atomic Hartree potential `V^a_H(r)` (`Z_v / r` outside the VPS grid;
    /// `energy-force.md`, "Screened interatomic terms").
    pub fn eval_atomic_hartree(&self, r: f64) -> f64 {
        self.eval_atomic_hartree_with_derivative(r).0
    }

    /// Evaluates the renormalized atomic density `n^a(r)` (not cut at `r_c`; beyond the table
    /// it keeps the last value, `neutral-atom.md` §1.5 (i)).
    pub fn eval_density(&self, r: f64) -> f64 {
        match self.renorm_density.as_ref() {
            None => 0.0,
            Some(table) => table.eval(r),
        }
    }
}

/// `4π Δ Σ_i r_i^3 f(r_i)` over all points of the log grid, with no reduced end weights and no
/// cut (`neutral-atom.md` §1.2).
pub(crate) fn plain_sum_4pi_r2(table: &RadialTable) -> f64 {
    let grid = table.grid();
    let sum: f64 = table
        .values()
        .iter()
        .enumerate()
        .map(|(i, &v)| grid.r(i).powi(3) * v)
        .sum();
    4.0 * PI * grid.dx() * sum
}

/// Atomic Hartree potential at each radius `R` of `radii` (`neutral-atom.md` §1.5 (ii)):
/// `V(R) = (4π/R) ∫_{x_1}^{ln R} e^{3x} n dx + 4π ∫_{ln R}^{x_N} e^{2x} n dx`, where `x_1`, `x_N`
/// are the ends of the density table in `ln r`. Each integral has its own
/// [`HARTREE_GL_POINTS`]-point Gauss–Legendre rule in `x`; the part inside the first grid point is
/// dropped, so for `R <= e^{x_1}`, including `R = 0`, the potential is the constant
/// `4π ∫_{x_1}^{x_N} e^{2x} n dx`.
///
/// Beyond the last knot the split stays at `ln R`: the density keeps its last value there (§1.5 (i),
/// set by the outer behavior of `density`) and the second integral changes sign. The integrated
/// charge over `R` is not a substitute: it moves the converged `Utot` by `-2e-6` Ha for diamond and
/// `+1e-5` Ha for GaAs, away from the reference.
///
/// # Errors
///
/// [`AtomDataError::Quadrature`] if the Gauss–Legendre rule cannot be built.
///
/// # Examples
///
/// ```
/// use std::f64::consts::PI;
/// use sphaira_atomdata::{InnerBehavior, Interpolation, LogGrid, RadialTable, atomic_hartree_at};
///
/// // Unit Gaussian density n(r) = (1 / pi)^(3/2) exp(-r^2) has V_H(r) = erf(r) / r -> 1 / r.
/// let grid = LogGrid::new(-8.0, 0.01, 1050).unwrap();
/// let pref = (1.0 / PI).powf(1.5);
/// let vals: Vec<f64> = (0..grid.len()).map(|i| pref * (-grid.r(i).powi(2)).exp()).collect();
/// let density = RadialTable::new(grid, vals, InnerBehavior::Constant)
///     .unwrap()
///     .with_interpolation(Interpolation::CubicInLnR);
/// let vh = atomic_hartree_at(&density, &[5.0]).unwrap();
/// assert!((vh[0] - 0.2).abs() < 1e-8);
/// ```
pub fn atomic_hartree_at(density: &RadialTable, radii: &[f64]) -> Result<Vec<f64>, AtomDataError> {
    let rule = tsci_specials::roots_legendre(HARTREE_GL_POINTS).map_err(|e| {
        AtomDataError::Quadrature {
            detail: format!("roots_legendre({HARTREE_GL_POINTS}) failed: {e}"),
        }
    })?;
    let grid: LogGrid = *density.grid();
    let x_first = grid.x(0);
    let x_last = grid.x(grid.len() - 1);
    let integral = |a: f64, b: f64, power: f64| -> f64 {
        let half = 0.5 * (b - a);
        let mid = 0.5 * (a + b);
        let sum: f64 = rule
            .nodes()
            .iter()
            .zip(rule.weights())
            .map(|(&t, &w)| {
                let x = mid + half * t;
                w * (power * x).exp() * density.eval(x.exp())
            })
            .sum();
        half * sum
    };
    Ok(radii
        .iter()
        .map(|&r| {
            // INVARIANT: no upper clamp; `x > x_last` follows §1.5 (i)-(ii) (see the rustdoc).
            let x = r.ln().max(x_first);
            if x == x_first {
                return 4.0 * PI * integral(x_first, x_last, 2.0);
            }
            4.0 * PI * (integral(x_first, x, 3.0) / r + integral(x, x_last, 2.0))
        })
        .collect())
}
