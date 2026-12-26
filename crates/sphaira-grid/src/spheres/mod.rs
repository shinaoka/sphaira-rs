//! Atom cutoff spheres and orbital evaluation on the real-space grid
//! (`data-structures.md` §6.3, `grid-poisson-xc.md` §2.1, §5.2).
//!
//! Each rank stores, for every atom `I` it owns in [`AtomPartition`], the list of unfolded
//! periodic-image grid points `r_n + L` satisfying `||r_n + L - R_I|| <= r_{c,I}`, together with
//! their folded [`GridIndex`], unfolded Cartesian displacement `r_q - R_I`, and cached row-atom
//! orbital values `φ_{Iα}(r_q - R_I)`. Column-atom orbital values on sphere `I` are evaluated on
//! the fly through the same pure kernel ([`eval_species_orbitals_at`]) and the same
//! [`OrbitalPrecision`].

use std::f64::consts::TAU;
use std::fmt;
use std::ops::Range;
use std::sync::Arc;

use sphaira_atomdata::{RadialIndex, SpeciesData, real_ylm_into, real_ylm_with_gradient};
use sphaira_comm::{AtomId, GridIndex};
use sphaira_structure::{AtomPartition, Structure};

use crate::error::GridError;
use crate::spec::{GridSpec, vec_norm};

#[cfg(test)]
mod tests;

/// Floating-point precision mode for basis-function values on sphere grid points
/// (`grid-poisson-xc.md` §5.2, issue #4).
///
/// The reference implementation stores basis-function values on the grid in single precision
/// (relative matrix-element difference about `1e-7`). [`Self::F64`] is the default; [`Self::F32`]
/// rounds every evaluated orbital value to `f32` and converts back to `f64` before use, for
/// comparison with fixtures. Both cached row-atom values and on-the-fly column-atom values use
/// the same mode.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum OrbitalPrecision {
    /// Full IEEE 754 `f64` precision (default).
    #[default]
    F64,
    /// Round each orbital value on a sphere point to `f32` before use (`grid-poisson-xc.md` §5.2).
    F32,
}

impl OrbitalPrecision {
    /// Applies the precision mode to a single evaluated orbital value.
    #[inline]
    pub fn apply(self, val: f64) -> f64 {
        match self {
            Self::F64 => val,
            Self::F32 => (val as f32) as f64,
        }
    }
}

/// Pure kernel: evaluates all selected basis orbitals `φ_{α}(disp) = R_{lζ}(|disp|) S_{lm}(disp_hat)`
/// of `species` at one Cartesian displacement `disp` (bohr), writing into `out` in
/// [`SpeciesData::orbitals`] order (`data-structures.md` §6.3, `pao-basis.md`).
///
/// For `|disp| >= species.cutoff_radius()`, `out` is zero-filled. Every written value passes
/// through `precision`.
///
/// # Panics
///
/// If `out.len() != species.num_basis_functions()`.
pub fn eval_species_orbitals_at(
    species: &SpeciesData,
    disp: [f64; 3],
    precision: OrbitalPrecision,
    out: &mut [f64],
) {
    let n_orb = species.num_basis_functions();
    assert_eq!(
        out.len(),
        n_orb,
        "output slice length ({}) must equal species.num_basis_functions() ({n_orb})",
        out.len()
    );
    let r = vec_norm(disp);
    if r >= species.cutoff_radius() {
        out.fill(0.0);
        return;
    }

    // `SpeciesData::selected_radial()` is grouped by ascending `l`, then ascending `zeta`,
    // matching `BasisSpec::orbitals()`. Compute `real_ylm_into` once per distinct `l`.
    // Stack buffer of 9 covers all standard shells `s..=g` (`l <= 4`, `2l+1 <= 9`).
    let mut ylm_stack = [0.0f64; 9];
    let mut ylm_heap: Vec<f64> = Vec::new();
    let mut cached_l: Option<usize> = None;

    let mut pos = 0usize;
    for (rad_idx, &RadialIndex { l, .. }) in species.selected_radial().iter().enumerate() {
        let m_count = 2 * l + 1;
        if cached_l != Some(l) {
            if m_count <= ylm_stack.len() {
                real_ylm_into(l, disp, &mut ylm_stack[..m_count]);
            } else {
                ylm_heap.resize(m_count, 0.0);
                real_ylm_into(l, disp, &mut ylm_heap);
            }
            cached_l = Some(l);
        }
        let ylm = if m_count <= ylm_stack.len() {
            &ylm_stack[..m_count]
        } else {
            &ylm_heap[..m_count]
        };
        let rv = species.basis_radial(rad_idx).eval(r);
        for &y in ylm {
            out[pos] = precision.apply(rv * y);
            pos += 1;
        }
    }
    debug_assert_eq!(pos, n_orb);
}

/// Pure kernel: evaluates `species` orbitals at a slice of Cartesian displacements `disps`,
/// writing point-major output `[pt * n_orb + alpha]` into `out` (`data-structures.md` §6.3).
///
/// # Panics
///
/// If `out.len() != disps.len() * species.num_basis_functions()`.
pub fn eval_species_orbitals_batch(
    species: &SpeciesData,
    disps: &[[f64; 3]],
    precision: OrbitalPrecision,
    out: &mut [f64],
) {
    let n_orb = species.num_basis_functions();
    assert_eq!(
        out.len(),
        disps.len() * n_orb,
        "batch output length ({}) must equal disps.len() * n_orb ({})",
        out.len(),
        disps.len() * n_orb
    );
    for (pt, &disp) in disps.iter().enumerate() {
        let start = pt * n_orb;
        eval_species_orbitals_at(species, disp, precision, &mut out[start..start + n_orb]);
    }
}

/// Pure kernel: evaluates the Cartesian gradients `∇φ_{α}(disp)` of all selected basis orbitals
/// of `species` at one displacement `disp` (bohr), writing into `out` in
/// [`SpeciesData::orbitals`] order (`energy-force.md`, "Derivatives of grid terms", item 1).
///
/// Each gradient is built from the derivative of the same radial interpolant used by
/// [`eval_species_orbitals_at`] (`RadialTable::eval_with_derivative`) and
/// `real_ylm_with_gradient`. For `|disp| >= species.cutoff_radius()`, `out` is zero-filled.
/// Gradients are evaluated in `f64` regardless of [`OrbitalPrecision`].
///
/// # Panics
///
/// If `out.len() != species.num_basis_functions()`.
pub fn eval_species_orbitals_gradient_at(
    species: &SpeciesData,
    disp: [f64; 3],
    out: &mut [[f64; 3]],
) {
    let n_orb = species.num_basis_functions();
    assert_eq!(
        out.len(),
        n_orb,
        "output slice length ({}) must equal species.num_basis_functions() ({n_orb})",
        out.len()
    );
    let r = vec_norm(disp);
    if r >= species.cutoff_radius() {
        out.fill([0.0; 3]);
        return;
    }
    let unit = if r > 0.0 {
        [disp[0] / r, disp[1] / r, disp[2] / r]
    } else {
        [0.0; 3]
    };

    let mut ylm_values: Vec<f64> = Vec::new();
    let mut ylm_gradients: Vec<[f64; 3]> = Vec::new();
    let mut cached_l: Option<usize> = None;
    let mut pos = 0usize;
    for (rad_idx, &RadialIndex { l, .. }) in species.selected_radial().iter().enumerate() {
        if cached_l != Some(l) {
            let (values, gradients) = real_ylm_with_gradient(l, disp);
            ylm_values = values;
            ylm_gradients = gradients;
            cached_l = Some(l);
        }
        let (rv, drv) = species.basis_radial(rad_idx).eval_with_derivative(r);
        for (mu, &y) in ylm_values.iter().enumerate() {
            let gy = ylm_gradients[mu];
            out[pos] = [
                drv * y * unit[0] + rv * gy[0],
                drv * y * unit[1] + rv * gy[1],
                drv * y * unit[2] + rv * gy[2],
            ];
            pos += 1;
        }
    }
    debug_assert_eq!(pos, n_orb);
}

/// Pure kernel: evaluates the Cartesian gradients `∇φ_{α}(disp)` of `species` orbitals at a
/// slice of Cartesian displacements `disps`, writing point-major output
/// `[pt * n_orb + alpha]` into `out` (`energy-force.md`, "Derivatives of grid terms", item 1).
///
/// # Panics
///
/// If `out.len() != disps.len() * species.num_basis_functions()`.
pub fn eval_species_orbitals_gradient_batch(
    species: &SpeciesData,
    disps: &[[f64; 3]],
    out: &mut [[f64; 3]],
) {
    let n_orb = species.num_basis_functions();
    assert_eq!(
        out.len(),
        disps.len() * n_orb,
        "batch output length ({}) must equal disps.len() * n_orb ({})",
        out.len(),
        disps.len() * n_orb
    );
    for (pt, &disp) in disps.iter().enumerate() {
        let start = pt * n_orb;
        eval_species_orbitals_gradient_at(species, disp, &mut out[start..start + n_orb]);
    }
}

/// Cutoff-sphere grid points and cached row-atom orbital values for atoms owned by one rank
/// (`data-structures.md` §6.3).
///
/// Owned atoms appear in strictly increasing [`AtomId`] order matching
/// `atom_partition.local_atoms(rank)`. Within each atom, sphere points are sorted deterministically
/// by `(folded_grid_index, unfolded_n0, unfolded_n1, unfolded_n2)`. Notice that when a cutoff
/// sphere is larger than half a lattice vector (small crystal unit cells), multiple periodic
/// images of the same folded [`GridIndex`] can appear in one atom's sphere, each with its own
/// unfolded displacement `point_disp`.
#[derive(Clone, PartialEq)]
pub struct AtomSpheres {
    spec: Arc<GridSpec>,
    atom_partition: Arc<AtomPartition>,
    rank: usize,
    precision: OrbitalPrecision,
    atom_ptr: Vec<usize>,
    point_grid: Vec<GridIndex>,
    point_disp: Vec<[f64; 3]>,
    atom_n_orbitals: Vec<usize>,
    orb_atom_ptr: Vec<usize>,
    orb_values: Option<Vec<f64>>,
}

impl fmt::Debug for AtomSpheres {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AtomSpheres")
            .field("rank", &self.rank)
            .field("n_ranks", &self.atom_partition.n_ranks())
            .field("n_local_atoms", &self.n_local_atoms())
            .field("n_points", &self.n_points())
            .field("precision", &self.precision)
            .field("has_orbital_cache", &self.orb_values.is_some())
            .finish()
    }
}

impl AtomSpheres {
    /// Builds [`AtomSpheres`] for `rank` including cached row-atom orbital values evaluated with
    /// `precision` (`data-structures.md` §6.3, `grid-poisson-xc.md` §2.1, §5.2).
    ///
    /// # Errors
    ///
    /// * [`GridError::RankOutOfRange`] if `rank >= atom_partition.n_ranks()`.
    /// * [`GridError::GridMismatch`] if `structure` disagrees with `spec` or `atom_partition`.
    /// * [`GridError::Structure`] if any atom's [`sphaira_comm::SpeciesId`] is out of range for
    ///   `species`.
    /// * [`GridError::InvalidCutoffRadius`] if any species has a negative or non-finite cutoff.
    pub fn new(
        spec: Arc<GridSpec>,
        structure: &Structure,
        species: &[SpeciesData],
        atom_partition: Arc<AtomPartition>,
        rank: usize,
        precision: OrbitalPrecision,
    ) -> Result<Self, GridError> {
        structure.validate_species_count(species.len())?;
        let cutoffs: Vec<f64> = structure
            .species_ids()
            .iter()
            .map(|sp| species[sp.index()].cutoff_radius())
            .collect();
        let mut spheres = Self::from_cutoffs(spec, structure, &cutoffs, atom_partition, rank)?;
        spheres.precision = precision;

        let local_atoms = spheres.atom_partition.local_atoms(rank);
        let mut atom_n_orbitals = Vec::with_capacity(local_atoms.len());
        let mut orb_atom_ptr = Vec::with_capacity(local_atoms.len() + 1);
        orb_atom_ptr.push(0);
        let mut total_orb_entries = 0usize;
        for (i, &atom) in local_atoms.iter().enumerate() {
            let sp = &species[structure.species(atom).index()];
            let n_orb = sp.num_basis_functions();
            let n_pts = spheres.atom_ptr[i + 1] - spheres.atom_ptr[i];
            atom_n_orbitals.push(n_orb);
            total_orb_entries = total_orb_entries
                .checked_add(n_pts.checked_mul(n_orb).ok_or_else(|| {
                    GridError::InvalidParameter {
                        detail: "orbital cache size overflowed usize".to_string(),
                    }
                })?)
                .ok_or_else(|| GridError::InvalidParameter {
                    detail: "orbital cache size overflowed usize".to_string(),
                })?;
            orb_atom_ptr.push(total_orb_entries);
        }

        let mut orb_values = vec![0.0f64; total_orb_entries];
        for (i, &atom) in local_atoms.iter().enumerate() {
            let sp = &species[structure.species(atom).index()];
            let disps = &spheres.point_disp[spheres.atom_ptr[i]..spheres.atom_ptr[i + 1]];
            let dst = &mut orb_values[orb_atom_ptr[i]..orb_atom_ptr[i + 1]];
            eval_species_orbitals_batch(sp, disps, precision, dst);
        }

        spheres.atom_n_orbitals = atom_n_orbitals;
        spheres.orb_atom_ptr = orb_atom_ptr;
        spheres.orb_values = Some(orb_values);
        Ok(spheres)
    }

    /// Builds geometry-only [`AtomSpheres`] from per-atom cutoff radii (no cached orbital values).
    ///
    /// Useful for plan and constant-field tests that do not need basis orbital tables.
    ///
    /// # Errors
    ///
    /// * [`GridError::RankOutOfRange`] if `rank >= atom_partition.n_ranks()`.
    /// * [`GridError::GridMismatch`] if `structure` disagrees with `spec` or `atom_partition`.
    /// * [`GridError::InvalidParameter`] if `cutoffs.len() != structure.n_atoms()`.
    /// * [`GridError::InvalidCutoffRadius`] if any cutoff is negative or non-finite.
    pub fn from_cutoffs(
        spec: Arc<GridSpec>,
        structure: &Structure,
        cutoffs: &[f64],
        atom_partition: Arc<AtomPartition>,
        rank: usize,
    ) -> Result<Self, GridError> {
        if rank >= atom_partition.n_ranks() {
            return Err(GridError::RankOutOfRange {
                rank,
                n_ranks: atom_partition.n_ranks(),
            });
        }
        if atom_partition.n_atoms() != structure.n_atoms() {
            return Err(GridError::GridMismatch {
                detail: format!(
                    "AtomPartition n_atoms ({}) != Structure n_atoms ({})",
                    atom_partition.n_atoms(),
                    structure.n_atoms()
                ),
            });
        }
        if cutoffs.len() != structure.n_atoms() {
            return Err(GridError::InvalidParameter {
                detail: format!(
                    "cutoffs length ({}) != Structure n_atoms ({})",
                    cutoffs.len(),
                    structure.n_atoms()
                ),
            });
        }
        check_lattice_match(spec.lattice(), structure.lattice())?;
        for (i, &rc) in cutoffs.iter().enumerate() {
            if !rc.is_finite() || rc < 0.0 {
                return Err(GridError::InvalidCutoffRadius {
                    atom: AtomId::new(i),
                    radius: rc,
                });
            }
        }

        let local_atoms = atom_partition.local_atoms(rank);
        let mut atom_ptr = Vec::with_capacity(local_atoms.len() + 1);
        atom_ptr.push(0);
        let mut point_grid = Vec::new();
        let mut point_disp = Vec::new();

        let divs = spec.divisions();
        let g_recip = spec.grid_reciprocal_vectors();
        let g_norms = [
            vec_norm(g_recip[0]),
            vec_norm(g_recip[1]),
            vec_norm(g_recip[2]),
        ];
        let origin = spec.origin();
        let [a0, a1, a2] = *spec.lattice();

        let mut atom_entries: Vec<(GridIndex, [isize; 3], [f64; 3])> = Vec::new();
        for &atom in local_atoms {
            let ri = structure.position(atom);
            let rc = cutoffs[atom.index()];
            let rc2 = rc * rc;
            atom_entries.clear();

            // Exact tight bounding box in unfolded grid coordinates (n0, n1, n2) in Z^3:
            // g_j · (r_n - R_I) = 2π (n_j - u_j)  =>  |n_j - u_j| <= ||g_j|| r_c / (2π).
            let rel = [ri[0] - origin[0], ri[1] - origin[1], ri[2] - origin[2]];
            let center = spec.cartesian_to_grid_coords(rel);
            let mut n_lo = [0isize; 3];
            let mut n_hi = [0isize; 3];
            for d in 0..3 {
                let half = (g_norms[d] * rc) / TAU + 1e-9;
                n_lo[d] = (center[d] - half).floor() as isize;
                n_hi[d] = (center[d] + half).ceil() as isize;
            }

            for n0 in n_lo[0]..=n_hi[0] {
                let m0 = n0.rem_euclid(divs[0] as isize) as usize;
                let q0 = n0.div_euclid(divs[0] as isize) as f64;
                for n1 in n_lo[1]..=n_hi[1] {
                    let m1 = n1.rem_euclid(divs[1] as isize) as usize;
                    let q1 = n1.div_euclid(divs[1] as isize) as f64;
                    for n2 in n_lo[2]..=n_hi[2] {
                        let m2 = n2.rem_euclid(divs[2] as isize) as usize;
                        let q2 = n2.div_euclid(divs[2] as isize) as f64;
                        let r_folded = spec.position([m0, m1, m2]);
                        let l_vec = [
                            (q0 * a0[0] + q1 * a1[0]) + q2 * a2[0],
                            (q0 * a0[1] + q1 * a1[1]) + q2 * a2[1],
                            (q0 * a0[2] + q1 * a1[2]) + q2 * a2[2],
                        ];
                        let disp = [
                            (r_folded[0] + l_vec[0]) - ri[0],
                            (r_folded[1] + l_vec[1]) - ri[1],
                            (r_folded[2] + l_vec[2]) - ri[2],
                        ];
                        let dist2 = disp[0] * disp[0] + disp[1] * disp[1] + disp[2] * disp[2];
                        if dist2 <= rc2 {
                            let g = spec.linear_index([m0, m1, m2]);
                            atom_entries.push((g, [n0, n1, n2], disp));
                        }
                    }
                }
            }

            // Deterministic order: folded GridIndex ascending, ties by unfolded (n0, n1, n2).
            atom_entries.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
            for &(g, _, disp) in &atom_entries {
                point_grid.push(g);
                point_disp.push(disp);
            }
            atom_ptr.push(point_grid.len());
        }

        let n_local = local_atoms.len();
        Ok(Self {
            spec,
            atom_partition,
            rank,
            precision: OrbitalPrecision::F64,
            atom_ptr,
            point_grid,
            point_disp,
            atom_n_orbitals: vec![0; n_local],
            orb_atom_ptr: vec![0; n_local + 1],
            orb_values: None,
        })
    }

    /// Shared grid specification.
    pub fn spec(&self) -> &Arc<GridSpec> {
        &self.spec
    }

    /// Shared atom partition.
    pub fn atom_partition(&self) -> &Arc<AtomPartition> {
        &self.atom_partition
    }

    /// Owning rank.
    pub fn rank(&self) -> usize {
        self.rank
    }

    /// Orbital-value precision mode used for cached row atoms and on-the-fly column atoms.
    pub fn precision(&self) -> OrbitalPrecision {
        self.precision
    }

    /// Atoms owned by this rank, in strictly increasing [`AtomId`] order.
    pub fn local_atoms(&self) -> &[AtomId] {
        self.atom_partition.local_atoms(self.rank)
    }

    /// Number of atoms owned by this rank.
    pub fn n_local_atoms(&self) -> usize {
        self.local_atoms().len()
    }

    /// Total number of sphere points across all owned atoms on this rank.
    pub fn n_points(&self) -> usize {
        self.point_grid.len()
    }

    /// CSR range `atom_ptr[local_atom]..atom_ptr[local_atom + 1]` of sphere points for the
    /// `local_atom`-th owned atom.
    ///
    /// # Panics
    ///
    /// If `local_atom >= self.n_local_atoms()`.
    pub fn atom_range(&self, local_atom: usize) -> Range<usize> {
        self.atom_ptr[local_atom]..self.atom_ptr[local_atom + 1]
    }

    /// CSR pointer array of length `n_local_atoms() + 1`.
    pub fn atom_ptr(&self) -> &[usize] {
        &self.atom_ptr
    }

    /// Folded [`GridIndex`] of every sphere point on this rank (`len == n_points()`).
    pub fn point_grids(&self) -> &[GridIndex] {
        &self.point_grid
    }

    /// Unfolded Cartesian displacement `r_q - R_I` (bohr) of every sphere point on this rank
    /// (`len == n_points()`).
    pub fn point_disps(&self) -> &[[f64; 3]] {
        &self.point_disp
    }

    /// Folded [`GridIndex`] slice for owned atom `local_atom`.
    ///
    /// # Panics
    ///
    /// If `local_atom >= self.n_local_atoms()`.
    pub fn atom_point_grids(&self, local_atom: usize) -> &[GridIndex] {
        &self.point_grid[self.atom_range(local_atom)]
    }

    /// Unfolded displacements `r_q - R_I` (bohr) for owned atom `local_atom`.
    ///
    /// # Panics
    ///
    /// If `local_atom >= self.n_local_atoms()`.
    pub fn atom_point_disps(&self, local_atom: usize) -> &[[f64; 3]] {
        &self.point_disp[self.atom_range(local_atom)]
    }

    /// Number of basis orbitals cached for owned atom `local_atom` (0 if built geometry-only).
    ///
    /// # Panics
    ///
    /// If `local_atom >= self.n_local_atoms()`.
    pub fn atom_n_orbitals(&self, local_atom: usize) -> usize {
        self.atom_n_orbitals[local_atom]
    }

    /// Returns `true` if cached row-atom orbital values are present (built via [`Self::new`]).
    pub fn has_orbital_cache(&self) -> bool {
        self.orb_values.is_some()
    }

    /// Cached row-atom orbital values for owned atom `local_atom` in point-major layout
    /// `[local_pt * n_orb + alpha]`, or `None` if built with [`Self::from_cutoffs`].
    ///
    /// # Panics
    ///
    /// If `local_atom >= self.n_local_atoms()`.
    pub fn atom_orbital_values(&self, local_atom: usize) -> Option<&[f64]> {
        let vals = self.orb_values.as_ref()?;
        Some(&vals[self.orb_atom_ptr[local_atom]..self.orb_atom_ptr[local_atom + 1]])
    }

    /// On-the-fly evaluation of column-atom orbitals `φ_{Jβ}(r_q - R_J - L)` on the sphere points
    /// of owned row atom `local_atom`, using the same kernel and [`OrbitalPrecision`] as the
    /// cached row-atom values (`data-structures.md` §6.3, `grid-poisson-xc.md` §5.2).
    ///
    /// `tau_ij` is the interatomic displacement `R_J + L - R_I` (bohr) from row atom `I` to column
    /// atom `J + L`, so `r_q - (R_J + L) = point_disp[q] - tau_ij`. Output `out` has length
    /// `atom_range(local_atom).len() * col_species.num_basis_functions()` in point-major layout.
    ///
    /// # Panics
    ///
    /// If `local_atom >= self.n_local_atoms()` or `out.len()` does not match
    /// `n_atom_points * col_species.num_basis_functions()`.
    pub fn eval_column_orbitals_into(
        &self,
        local_atom: usize,
        col_species: &SpeciesData,
        tau_ij: [f64; 3],
        out: &mut [f64],
    ) {
        let disps = self.atom_point_disps(local_atom);
        let n_orb = col_species.num_basis_functions();
        assert_eq!(
            out.len(),
            disps.len() * n_orb,
            "column orbital output length ({}) != n_atom_points * n_orb ({})",
            out.len(),
            disps.len() * n_orb
        );
        for (pt, &d_i) in disps.iter().enumerate() {
            let d_j = [d_i[0] - tau_ij[0], d_i[1] - tau_ij[1], d_i[2] - tau_ij[2]];
            let start = pt * n_orb;
            eval_species_orbitals_at(
                col_species,
                d_j,
                self.precision,
                &mut out[start..start + n_orb],
            );
        }
    }
}

fn check_lattice_match(a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]) -> Result<(), GridError> {
    for i in 0..3 {
        for d in 0..3 {
            if (a[i][d] - b[i][d]).abs() > 1e-12 {
                return Err(GridError::GridMismatch {
                    detail: format!(
                        "GridSpec lattice {:?} does not match Structure lattice {:?}",
                        a, b
                    ),
                });
            }
        }
    }
    Ok(())
}
