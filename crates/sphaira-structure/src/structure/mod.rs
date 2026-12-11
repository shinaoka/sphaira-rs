//! Replicated atomic structure, orbital layout and frozen settings (`data-structures.md` §4).

use std::f64::consts::TAU;
use std::ops::Range;

use sphaira_atomdata::SpeciesData;
use sphaira_comm::{AtomId, Cell, OrbId, SpeciesId};

use crate::error::StructureError;

#[cfg(test)]
mod tests;

const MIN_VOLUME: f64 = 1e-15;

/// Atomic configuration replicated on every rank (`data-structures.md` §4).
///
/// Stores the three unit-cell lattice vectors `a_1, a_2, a_3` (bohr), Cartesian atomic positions
/// (bohr), species assignments `AtomId -> SpeciesId`, and initial spin-up / spin-down electron
/// counts per atom.
///
/// Immutable once constructed: a new geometry produces a new `Structure`.
///
/// # Examples
///
/// ```
/// use sphaira_comm::{AtomId, Cell, SpeciesId};
/// use sphaira_structure::Structure;
///
/// let lattice = [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]];
/// let s = Structure::new(
///     lattice,
///     vec![[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
///     vec![SpeciesId::new(0), SpeciesId::new(0)],
///     vec![[0.5, 0.5], [0.5, 0.5]],
/// )
/// .unwrap();
/// assert_eq!(s.n_atoms(), 2);
/// assert!((s.volume() - 1000.0).abs() < 1e-12);
/// assert_eq!(
///     s.displacement(AtomId::new(0), AtomId::new(1), Cell::new([1, 0, 0])),
///     [12.0, 0.0, 0.0]
/// );
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct Structure {
    lattice: [[f64; 3]; 3],
    reciprocal: [[f64; 3]; 3],
    volume: f64,
    positions: Vec<[f64; 3]>,
    species: Vec<SpeciesId>,
    init_electrons: Vec<[f64; 2]>,
}

impl Structure {
    /// Builds and validates a [`Structure`] (`data-structures.md` §4).
    ///
    /// `lattice[i]` is the `i`-th lattice vector `a_{i+1}` in bohr. `init_electrons[I]` is
    /// `[n_up, n_down]` for atom `I`.
    ///
    /// # Errors
    ///
    /// * [`StructureError::NonFiniteLattice`] if any lattice component is NaN or infinite.
    /// * [`StructureError::SingularLattice`] if `|a_1 · (a_2 × a_3)| <= 1e-15`.
    /// * [`StructureError::AtomCountMismatch`] if `positions`, `species` and `init_electrons`
    ///   differ in length.
    /// * [`StructureError::NonFinitePosition`] if any position component is non-finite.
    /// * [`StructureError::InvalidInitialElectrons`] if any initial electron count is negative or
    ///   non-finite.
    pub fn new(
        lattice: [[f64; 3]; 3],
        positions: Vec<[f64; 3]>,
        species: Vec<SpeciesId>,
        init_electrons: Vec<[f64; 2]>,
    ) -> Result<Self, StructureError> {
        for (axis, vector) in lattice.iter().enumerate() {
            if !vector.iter().all(|x| x.is_finite()) {
                return Err(StructureError::NonFiniteLattice {
                    axis,
                    vector: *vector,
                });
            }
        }
        let cross12 = cross(lattice[1], lattice[2]);
        let det = dot(lattice[0], cross12);
        let volume = det.abs();
        if !volume.is_finite() || volume <= MIN_VOLUME {
            return Err(StructureError::SingularLattice { volume });
        }
        let scale = TAU / det;
        let reciprocal = [
            scale_vec(cross12, scale),
            scale_vec(cross(lattice[2], lattice[0]), scale),
            scale_vec(cross(lattice[0], lattice[1]), scale),
        ];

        if positions.len() != species.len() || positions.len() != init_electrons.len() {
            return Err(StructureError::AtomCountMismatch {
                positions: positions.len(),
                species: species.len(),
                init_electrons: init_electrons.len(),
            });
        }
        for (i, &pos) in positions.iter().enumerate() {
            if !pos.iter().all(|x| x.is_finite()) {
                return Err(StructureError::NonFinitePosition {
                    atom: AtomId::new(i),
                    position: pos,
                });
            }
        }
        for (i, &[up, down]) in init_electrons.iter().enumerate() {
            if !up.is_finite() || !down.is_finite() || up < 0.0 || down < 0.0 {
                return Err(StructureError::InvalidInitialElectrons {
                    atom: AtomId::new(i),
                    up,
                    down,
                });
            }
        }

        Ok(Self {
            lattice,
            reciprocal,
            volume,
            positions,
            species,
            init_electrons,
        })
    }

    /// Lattice vectors `[a_1, a_2, a_3]` in bohr.
    pub fn lattice(&self) -> &[[f64; 3]; 3] {
        &self.lattice
    }

    /// Reciprocal lattice vectors `[b_1, b_2, b_3]` satisfying `b_i · a_j = 2π δ_{ij}`
    /// (`kpoints-bloch.md`, "Lattice and reciprocal lattice").
    pub fn reciprocal_lattice(&self) -> &[[f64; 3]; 3] {
        &self.reciprocal
    }

    /// Unit-cell volume `Ω = |a_1 · (a_2 × a_3)|` in bohr³.
    pub fn volume(&self) -> f64 {
        self.volume
    }

    /// Number of atoms in the unit cell.
    pub fn n_atoms(&self) -> usize {
        self.positions.len()
    }

    /// Cartesian position `R_I` of atom `I` in bohr.
    ///
    /// # Panics
    ///
    /// If `atom.index() >= self.n_atoms()`.
    pub fn position(&self, atom: AtomId) -> [f64; 3] {
        self.positions[atom.index()]
    }

    /// All atomic Cartesian positions in input order.
    pub fn positions(&self) -> &[[f64; 3]] {
        &self.positions
    }

    /// Species ID of atom `I`.
    ///
    /// # Panics
    ///
    /// If `atom.index() >= self.n_atoms()`.
    pub fn species(&self, atom: AtomId) -> SpeciesId {
        self.species[atom.index()]
    }

    /// All species assignments in input order.
    pub fn species_ids(&self) -> &[SpeciesId] {
        &self.species
    }

    /// Initial `[up, down]` electron numbers of atom `I`.
    ///
    /// # Panics
    ///
    /// If `atom.index() >= self.n_atoms()`.
    pub fn init_electrons(&self, atom: AtomId) -> [f64; 2] {
        self.init_electrons[atom.index()]
    }

    /// Initial `[up, down]` electron numbers of all atoms.
    pub fn init_electrons_all(&self) -> &[[f64; 2]] {
        &self.init_electrons
    }

    /// Lattice translation vector `L(n) = n_1 a_1 + n_2 a_2 + n_3 a_3` in bohr.
    ///
    /// Evaluated so that `lattice_vector(-n) == -lattice_vector(n)` bit-for-bit in IEEE 754.
    pub fn lattice_vector(&self, cell: Cell) -> [f64; 3] {
        let [n0, n1, n2] = cell.get();
        let (f0, f1, f2) = (f64::from(n0), f64::from(n1), f64::from(n2));
        let [a0, a1, a2] = self.lattice;
        [
            (f0 * a0[0] + f1 * a1[0]) + f2 * a2[0],
            (f0 * a0[1] + f1 * a1[1]) + f2 * a2[1],
            (f0 * a0[2] + f1 * a1[2]) + f2 * a2[2],
        ]
    }

    /// Interatomic displacement `τ = (R_J - R_I) + L(n)` in bohr (`two-center-overlap-kinetic.md`).
    ///
    /// Grouping as `(R_J - R_I) + L(n)` guarantees `displacement(J, I, -n) == -displacement(I, J, n)`
    /// bit-for-bit in IEEE 754 round-to-nearest-even arithmetic, so pair-inclusion distance checks
    /// are strictly symmetric under transpose even right on the cutoff boundary.
    ///
    /// # Panics
    ///
    /// If `row` or `col` is out of range.
    pub fn displacement(&self, row: AtomId, col: AtomId, cell: Cell) -> [f64; 3] {
        let ri = self.positions[row.index()];
        let rj = self.positions[col.index()];
        let l = self.lattice_vector(cell);
        [
            (rj[0] - ri[0]) + l[0],
            (rj[1] - ri[1]) + l[1],
            (rj[2] - ri[2]) + l[2],
        ]
    }

    /// Converts a Cartesian vector `r` (bohr) to fractional coordinates `s` with `r = Σ s_i a_i`.
    pub fn cartesian_to_fractional(&self, r: [f64; 3]) -> [f64; 3] {
        let inv_tau = 1.0 / TAU;
        [
            dot(self.reciprocal[0], r) * inv_tau,
            dot(self.reciprocal[1], r) * inv_tau,
            dot(self.reciprocal[2], r) * inv_tau,
        ]
    }

    /// Converts fractional coordinates `s` to a Cartesian vector `r = Σ s_i a_i` (bohr).
    pub fn fractional_to_cartesian(&self, s: [f64; 3]) -> [f64; 3] {
        let [a0, a1, a2] = self.lattice;
        [
            (s[0] * a0[0] + s[1] * a1[0]) + s[2] * a2[0],
            (s[0] * a0[1] + s[1] * a1[1]) + s[2] * a2[1],
            (s[0] * a0[2] + s[1] * a1[2]) + s[2] * a2[2],
        ]
    }

    /// Arithmetic mean `(1 / N_at) Σ_I R_I` of the atomic positions, or `None` if there are no
    /// atoms.
    pub fn mean_position(&self) -> Option<[f64; 3]> {
        if self.positions.is_empty() {
            return None;
        }
        let mut sum = [0.0f64; 3];
        for p in &self.positions {
            sum[0] += p[0];
            sum[1] += p[1];
            sum[2] += p[2];
        }
        let inv = 1.0 / (self.positions.len() as f64);
        Some([sum[0] * inv, sum[1] * inv, sum[2] * inv])
    }

    /// Checks that every atom's [`SpeciesId`] indexes `0..n_species`.
    ///
    /// # Errors
    ///
    /// [`StructureError::SpeciesOutOfRange`] on the first out-of-range species ID.
    pub fn validate_species_count(&self, n_species: usize) -> Result<(), StructureError> {
        for (i, &sp) in self.species.iter().enumerate() {
            if sp.index() >= n_species {
                return Err(StructureError::SpeciesOutOfRange {
                    atom: AtomId::new(i),
                    species: sp,
                    n_species,
                });
            }
        }
        Ok(())
    }
}

/// Global orbital counts and offsets per atom (`data-structures.md` §3, §4).
///
/// Global orbital indices [`OrbId`] are atom-major: atom `I` owns the contiguous range
/// `atom_offset(I)..atom_offset(I) + atom_n_orbitals(I)`, ordered inside each atom according to
/// `pao-basis.md`.
///
/// # Examples
///
/// ```
/// use sphaira_comm::{AtomId, OrbId};
/// use sphaira_structure::OrbitalLayout;
///
/// let layout = OrbitalLayout::from_counts(vec![4, 1, 1]);
/// assert_eq!(layout.n_atoms(), 3);
/// assert_eq!(layout.n_orbitals(), 6);
/// assert_eq!(layout.atom_offset(AtomId::new(1)), OrbId::new(4));
/// assert_eq!(layout.atom_range(AtomId::new(0)), 0..4);
/// assert_eq!(layout.atom_of(OrbId::new(5)), Some((AtomId::new(2), 0)));
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OrbitalLayout {
    counts: Vec<usize>,
    offsets: Vec<usize>,
}

impl OrbitalLayout {
    /// Builds the orbital layout from a [`Structure`] and the per-species [`SpeciesData`] table
    /// (`data-structures.md` §4).
    ///
    /// # Errors
    ///
    /// [`StructureError::SpeciesOutOfRange`] if any atom references a species index `>= species.len()`.
    pub fn new(structure: &Structure, species: &[SpeciesData]) -> Result<Self, StructureError> {
        structure.validate_species_count(species.len())?;
        let counts = structure
            .species_ids()
            .iter()
            .map(|sp| species[sp.index()].num_basis_functions())
            .collect();
        Ok(Self::from_counts(counts))
    }

    /// Builds an orbital layout directly from per-atom orbital counts.
    pub fn from_counts(counts: Vec<usize>) -> Self {
        let mut offsets = Vec::with_capacity(counts.len() + 1);
        let mut total = 0usize;
        offsets.push(0);
        for &c in &counts {
            total = total
                .checked_add(c)
                .expect("total orbital count overflowed usize");
            offsets.push(total);
        }
        Self { counts, offsets }
    }

    /// Number of atoms.
    pub fn n_atoms(&self) -> usize {
        self.counts.len()
    }

    /// Total number of orbitals `n_orb`.
    pub fn n_orbitals(&self) -> usize {
        // INVARIANT: `offsets` always has length `counts.len() + 1 >= 1`.
        *self.offsets.last().expect("offsets is never empty")
    }

    /// Number of orbitals `n_I` on atom `I`.
    ///
    /// # Panics
    ///
    /// If `atom.index() >= self.n_atoms()`.
    pub fn atom_n_orbitals(&self, atom: AtomId) -> usize {
        self.counts[atom.index()]
    }

    /// Starting global orbital index [`OrbId`] of atom `I`.
    ///
    /// # Panics
    ///
    /// If `atom.index() >= self.n_atoms()`.
    pub fn atom_offset(&self, atom: AtomId) -> OrbId {
        OrbId::new(self.offsets[atom.index()])
    }

    /// Half-open global orbital index range of atom `I`.
    ///
    /// # Panics
    ///
    /// If `atom.index() >= self.n_atoms()`.
    pub fn atom_range(&self, atom: AtomId) -> Range<usize> {
        let i = atom.index();
        self.offsets[i]..self.offsets[i + 1]
    }

    /// Per-atom orbital counts (length `n_atoms`).
    pub fn counts(&self) -> &[usize] {
        &self.counts
    }

    /// Exclusive prefix-sum offsets (length `n_atoms + 1`, last entry is `n_orbitals()`).
    pub fn offsets(&self) -> &[usize] {
        &self.offsets
    }

    /// Maps a global [`OrbId`] back to `(atom, local_orbital_index)`, or `None` if out of range.
    pub fn atom_of(&self, orb: OrbId) -> Option<(AtomId, usize)> {
        let idx = orb.index();
        if idx >= self.n_orbitals() {
            return None;
        }
        // `partition_point(|&o| o <= idx)` finds the first offset strictly greater than `idx`,
        // so `atom = pos - 1` skips any zero-orbital atoms cleanly.
        let pos = self.offsets.partition_point(|&o| o <= idx);
        let atom = pos - 1;
        Some((AtomId::new(atom), idx - self.offsets[atom]))
    }
}

/// Settings determined at the first geometry and kept frozen across geometry steps
/// (`data-structures.md` §4, `grid-poisson-xc.md` §1.3–1.4, `energy-force.md` "Screened
/// interatomic terms: Ucore and UH0").
///
/// Holds:
/// * grid division numbers `(N_1, N_2, N_3)` and grid origin `O` (bohr),
/// * core-core screening parameters `s_{IJ}` indexed by species pair `(SpeciesId, SpeciesId)` in
///   row-major order.
///
/// # Examples
///
/// ```
/// use sphaira_comm::SpeciesId;
/// use sphaira_structure::{FrozenSettings, Structure};
///
/// let lattice = [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]];
/// let s = Structure::new(
///     lattice,
///     vec![[1.0, 2.0, 3.0], [3.0, 4.0, 5.0]],
///     vec![SpeciesId::new(0), SpeciesId::new(0)],
///     vec![[1.0, 1.0], [1.0, 1.0]],
/// )
/// .unwrap();
/// let divs = [10, 10, 10];
/// let origin = FrozenSettings::default_grid_origin(&s, divs).unwrap();
/// // Mean position is [2, 3, 4]; (N-1)/2 * h = 4.5 * 1.0 = 4.5.
/// assert!((origin[0] - (-2.5)).abs() < 1e-12);
/// let frozen = FrozenSettings::new(Some(divs), Some(origin), 1, Some(vec![1.0])).unwrap();
/// assert_eq!(frozen.grid_divisions(), Some(divs));
/// assert_eq!(frozen.screening_factor(SpeciesId::new(0), SpeciesId::new(0)), Some(1.0));
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct FrozenSettings {
    grid_divisions: Option<[usize; 3]>,
    grid_origin: Option<[f64; 3]>,
    n_species: usize,
    screening_s_ij: Option<Vec<f64>>,
}

impl FrozenSettings {
    /// Constructs a [`FrozenSettings`] record with optional grid and screening data.
    ///
    /// # Errors
    ///
    /// * [`StructureError::InvalidGridDivisions`] if `grid_divisions` contains `0`.
    /// * [`StructureError::NonFiniteGridOrigin`] if `grid_origin` contains a non-finite value.
    /// * [`StructureError::InvalidScreeningTable`] if `screening_s_ij` does not have length
    ///   `n_species * n_species` or contains non-finite values.
    pub fn new(
        grid_divisions: Option<[usize; 3]>,
        grid_origin: Option<[f64; 3]>,
        n_species: usize,
        screening_s_ij: Option<Vec<f64>>,
    ) -> Result<Self, StructureError> {
        if let Some(divs) = grid_divisions
            && divs.contains(&0)
        {
            return Err(StructureError::InvalidGridDivisions { divisions: divs });
        }
        if let Some(origin) = grid_origin
            && !origin.iter().all(|x| x.is_finite())
        {
            return Err(StructureError::NonFiniteGridOrigin { origin });
        }
        if let Some(ref table) = screening_s_ij {
            let expected = n_species.checked_mul(n_species).ok_or_else(|| {
                StructureError::InvalidScreeningTable {
                    detail: format!("n_species^2 overflow for n_species = {n_species}"),
                }
            })?;
            if table.len() != expected {
                return Err(StructureError::InvalidScreeningTable {
                    detail: format!(
                        "expected {expected} entries ({n_species}x{n_species}), found {}; supply one screening factor per species pair",
                        table.len()
                    ),
                });
            }
            if !table.iter().all(|x| x.is_finite()) {
                return Err(StructureError::InvalidScreeningTable {
                    detail: "table contains non-finite values; all screening factors s_IJ must be finite".to_string(),
                });
            }
        }
        Ok(Self {
            grid_divisions,
            grid_origin,
            n_species,
            screening_s_ij,
        })
    }

    /// Computes the default grid origin for the first geometry (`grid-poisson-xc.md` §1.4):
    ///
    /// `O = (1 / N_at) Σ_I R_I - Σ_i ((N_i - 1) / 2) h_i`, where `h_i = a_i / N_i`.
    ///
    /// # Errors
    ///
    /// * [`StructureError::InvalidGridDivisions`] if any division count is `0`.
    /// * [`StructureError::EmptyStructure`] if `structure` has zero atoms.
    pub fn default_grid_origin(
        structure: &Structure,
        divisions: [usize; 3],
    ) -> Result<[f64; 3], StructureError> {
        if divisions.contains(&0) {
            return Err(StructureError::InvalidGridDivisions { divisions });
        }
        let mean = structure
            .mean_position()
            .ok_or(StructureError::EmptyStructure)?;
        let lattice = structure.lattice();
        let mut origin = mean;
        for i in 0..3 {
            let factor = 0.5 * ((divisions[i] - 1) as f64) / (divisions[i] as f64);
            for d in 0..3 {
                origin[d] -= factor * lattice[i][d];
            }
        }
        Ok(origin)
    }

    /// Returns a new [`FrozenSettings`] with the grid divisions and origin set.
    ///
    /// # Errors
    ///
    /// [`StructureError::InvalidGridDivisions`] or [`StructureError::NonFiniteGridOrigin`].
    pub fn with_grid(
        &self,
        divisions: [usize; 3],
        origin: [f64; 3],
    ) -> Result<Self, StructureError> {
        Self::new(
            Some(divisions),
            Some(origin),
            self.n_species,
            self.screening_s_ij.clone(),
        )
    }

    /// Returns a new [`FrozenSettings`] with the species-pair screening table `s_IJ` set.
    ///
    /// # Errors
    ///
    /// [`StructureError::InvalidScreeningTable`] on size mismatch or non-finite entries.
    pub fn with_screening(
        &self,
        n_species: usize,
        screening_s_ij: Vec<f64>,
    ) -> Result<Self, StructureError> {
        Self::new(
            self.grid_divisions,
            self.grid_origin,
            n_species,
            Some(screening_s_ij),
        )
    }

    /// Frozen grid division numbers `(N_1, N_2, N_3)`, if set.
    pub fn grid_divisions(&self) -> Option<[usize; 3]> {
        self.grid_divisions
    }

    /// Frozen grid origin `O` in bohr, if set.
    pub fn grid_origin(&self) -> Option<[f64; 3]> {
        self.grid_origin
    }

    /// Number of species the screening table covers (0 if unset).
    pub fn n_species(&self) -> usize {
        self.n_species
    }

    /// Row-major `n_species × n_species` screening table `s_IJ`, if set.
    pub fn screening_table(&self) -> Option<&[f64]> {
        self.screening_s_ij.as_deref()
    }

    /// Screening factor `s_{IJ}` for species pair `(i, j)`, or `None` if unset or out of range.
    pub fn screening_factor(&self, i: SpeciesId, j: SpeciesId) -> Option<f64> {
        let table = self.screening_s_ij.as_ref()?;
        if i.index() >= self.n_species || j.index() >= self.n_species {
            return None;
        }
        Some(table[i.index() * self.n_species + j.index()])
    }
}

pub(crate) fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

pub(crate) fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn scale_vec(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}
