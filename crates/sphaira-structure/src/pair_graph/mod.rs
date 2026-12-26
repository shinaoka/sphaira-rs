//! Real-space atom-pair graph in CSR form (`data-structures.md` §4.1).

use std::cmp::Ordering;
use std::f64::consts::TAU;
use std::fmt;
use std::ops::Range;

use sphaira_atomdata::SpeciesData;
use sphaira_comm::{AtomId, Cell, PairId};

use crate::error::StructureError;
use crate::structure::{Structure, dot};

#[cfg(test)]
mod tests;

/// Maximum number of cell-list subdivisions along a single axis.
const MAX_CELL_BINS_PER_AXIS: usize = 128;

/// Replicated list of interacting atom pairs `(I, J, n)` in CSR form by row atom `I`
/// (`data-structures.md` §4.1; `two-center-overlap-kinetic.md`, "Range of atom pairs";
/// `sparse-block-format.md`).
///
/// Inclusion rule: every `(I, J, n)` with `‖R_J + L(n) - R_I‖ <= r_{c,I} + r_{c,J}` is stored,
/// **including** the boundary (`==`) and the self-pair `(I, I, [0, 0, 0])`. Both `(I, J, n)` and
/// its transpose `(J, I, -n)` are stored.
///
/// Within each row `I`, pairs are sorted strictly by `(J, n)`. Neighbor discovery uses a
/// periodic 3D cell-list search whose output is sorted, so [`PairId`] is a pure function of the
/// structure and cutoff radii and is independent of the search order and rank count.
///
/// # Examples
///
/// ```
/// use sphaira_comm::{AtomId, Cell, SpeciesId};
/// use sphaira_structure::{PairGraph, Structure};
///
/// let lattice = [[20.0, 0.0, 0.0], [0.0, 20.0, 0.0], [0.0, 0.0, 20.0]];
/// let s = Structure::new(
///     lattice,
///     vec![[0.0, 0.0, 0.0], [4.0, 0.0, 0.0]],
///     vec![SpeciesId::new(0), SpeciesId::new(0)],
///     vec![[0.5, 0.5], [0.5, 0.5]],
/// )
/// .unwrap();
/// // Boundary case: distance 4.0 == r_c,0 + r_c,1 = 2.0 + 2.0 is included.
/// let g = PairGraph::from_atom_cutoffs(&s, &[2.0, 2.0]).unwrap();
/// assert_eq!(g.n_pairs(), 4);
/// let p = g.find_pair(AtomId::new(0), AtomId::new(1), Cell::new([0, 0, 0])).unwrap();
/// let t = g.pair_transpose(p);
/// assert_eq!(g.pair_row(t), AtomId::new(1));
/// assert_eq!(g.pair_col(t), AtomId::new(0));
/// assert_eq!(g.pair_cell(t), Cell::new([0, 0, 0]));
/// assert_eq!(g.pair_transpose(t), p);
/// ```
#[derive(Clone, PartialEq, Eq)]
pub struct PairGraph {
    row_ptr: Vec<usize>,
    pair_row: Vec<AtomId>,
    pair_col: Vec<AtomId>,
    pair_cell: Vec<Cell>,
    pair_transpose: Vec<PairId>,
}

impl fmt::Debug for PairGraph {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PairGraph")
            .field("n_atoms", &self.n_atoms())
            .field("n_pairs", &self.n_pairs())
            .finish()
    }
}

impl PairGraph {
    /// Builds the pair graph using the PAO cutoff radius `r_c` of each atom's species
    /// (`data-structures.md` §4.1; `two-center-overlap-kinetic.md`, "Range of atom pairs").
    ///
    /// # Errors
    ///
    /// * [`StructureError::SpeciesOutOfRange`] if any atom references a species index `>= species.len()`.
    /// * [`StructureError::InvalidCutoffRadius`] if any species cutoff radius is negative or non-finite.
    /// * [`StructureError::CellOverflow`] if periodic image indices overflow `i32`.
    pub fn from_species(
        structure: &Structure,
        species: &[SpeciesData],
    ) -> Result<Self, StructureError> {
        structure.validate_species_count(species.len())?;
        let cutoffs: Vec<f64> = structure
            .species_ids()
            .iter()
            .map(|sp| species[sp.index()].cutoff_radius())
            .collect();
        Self::from_atom_cutoffs(structure, &cutoffs)
    }

    /// Builds the pair graph from explicit per-atom cutoff radii (bohr).
    ///
    /// # Errors
    ///
    /// * [`StructureError::PerAtomLengthMismatch`] if `cutoffs.len() != structure.n_atoms()`.
    /// * [`StructureError::InvalidCutoffRadius`] if any cutoff radius is negative or non-finite.
    /// * [`StructureError::CellOverflow`] if periodic image indices overflow `i32`.
    pub fn from_atom_cutoffs(
        structure: &Structure,
        cutoffs: &[f64],
    ) -> Result<Self, StructureError> {
        let order: Vec<usize> = (0..structure.n_atoms()).collect();
        Self::build_with_insertion_order(structure, cutoffs, &order)
    }

    /// Internal builder parameterized by the order in which atoms are inserted into the cell list.
    ///
    /// Exposed to unit tests so we can assert that shuffling the search input order leaves the
    /// resulting [`PairGraph`] and every [`PairId`] unchanged (`data-structures.md` §4.1, §9).
    pub(crate) fn build_with_insertion_order(
        structure: &Structure,
        cutoffs: &[f64],
        insertion_order: &[usize],
    ) -> Result<Self, StructureError> {
        let n_atoms = structure.n_atoms();
        if cutoffs.len() != n_atoms {
            return Err(StructureError::PerAtomLengthMismatch {
                expected: n_atoms,
                found: cutoffs.len(),
            });
        }
        debug_assert_eq!(insertion_order.len(), n_atoms);

        let mut r_max = 0.0f64;
        for (i, &rc) in cutoffs.iter().enumerate() {
            if !rc.is_finite() || rc < 0.0 {
                return Err(StructureError::InvalidCutoffRadius {
                    atom: AtomId::new(i),
                    radius: rc,
                });
            }
            if rc > r_max {
                r_max = rc;
            }
        }

        if n_atoms == 0 {
            return Ok(Self {
                row_ptr: vec![0],
                pair_row: Vec::new(),
                pair_col: Vec::new(),
                pair_cell: Vec::new(),
                pair_transpose: Vec::new(),
            });
        }

        let d_max = 2.0 * r_max;

        // Perpendicular cell thicknesses h_alpha = 2π / ‖b_alpha‖.
        // Any vector τ with ‖τ‖ <= d_max has fractional extent |Δs_alpha| <= d_max / h_alpha.
        let recip = structure.reciprocal_lattice();
        let mut bins = [1usize; 3];
        let mut spans = [1i32; 3];
        for axis in 0..3 {
            let b_norm = dot(recip[axis], recip[axis]).sqrt();
            let height = TAU / b_norm;
            let m = if d_max > 0.0 {
                let ratio = (height / d_max).floor();
                if ratio >= (MAX_CELL_BINS_PER_AXIS as f64) {
                    MAX_CELL_BINS_PER_AXIS
                } else {
                    (ratio as usize).max(1)
                }
            } else {
                1
            };
            bins[axis] = m;
            // For fractional coordinates in sub-cells of width 1/m, |u_J - c_I| < 1 + m * (d_max / height).
            // Adding a small 1e-9 cushion before floor + 1 prevents boundary pairs from being clipped
            // by floating-point rounding in fractional projection.
            let span_f = ((m as f64) * (d_max / height) + 1e-9).floor() + 1.0;
            if !span_f.is_finite() || span_f > (i32::MAX as f64) * 0.25 {
                return Err(StructureError::CellOverflow {
                    detail: format!("search span {span_f} along axis {axis} exceeds i32 range"),
                });
            }
            spans[axis] = span_f as i32;
        }

        // Fold each atom into fractional [0, 1)^3: s_I = k_I + f_I.
        let mut atom_k = vec![[0i32; 3]; n_atoms];
        let mut atom_bin = vec![[0usize; 3]; n_atoms];
        let total_bins = bins[0] * bins[1] * bins[2];
        let mut cell_lists: Vec<Vec<usize>> = vec![Vec::new(); total_bins];

        for &i in insertion_order {
            let s = structure.cartesian_to_fractional(structure.position(AtomId::new(i)));
            let mut k = [0i32; 3];
            let mut b = [0usize; 3];
            for axis in 0..3 {
                let fl = s[axis].floor();
                if !fl.is_finite() || fl < (i32::MIN as f64) * 0.25 || fl > (i32::MAX as f64) * 0.25
                {
                    return Err(StructureError::CellOverflow {
                        detail: format!(
                            "atom {i} fractional coordinate {} along axis {axis} exceeds i32 cell range",
                            s[axis]
                        ),
                    });
                }
                k[axis] = fl as i32;
                let frac = (s[axis] - fl).clamp(0.0, 1.0 - f64::EPSILON);
                let idx = ((frac * (bins[axis] as f64)).floor() as usize).min(bins[axis] - 1);
                b[axis] = idx;
            }
            atom_k[i] = k;
            atom_bin[i] = b;
            let flat = (b[0] * bins[1] + b[1]) * bins[2] + b[2];
            cell_lists[flat].push(i);
        }

        let mut row_ptr = Vec::with_capacity(n_atoms + 1);
        let mut pair_row = Vec::new();
        let mut pair_col = Vec::new();
        let mut pair_cell = Vec::new();
        let mut row_buf: Vec<(AtomId, Cell)> = Vec::new();

        row_ptr.push(0);
        let m0 = bins[0] as i32;
        let m1 = bins[1] as i32;
        let m2 = bins[2] as i32;

        for i in 0..n_atoms {
            row_buf.clear();
            let row_atom = AtomId::new(i);
            let bi = atom_bin[i];
            let ki = atom_k[i];
            let rci = cutoffs[i];

            for d0 in -spans[0]..=spans[0] {
                let u0 = (bi[0] as i32) + d0;
                let c0 = u0.rem_euclid(m0) as usize;
                let shift0 = u0.div_euclid(m0);

                for d1 in -spans[1]..=spans[1] {
                    let u1 = (bi[1] as i32) + d1;
                    let c1 = u1.rem_euclid(m1) as usize;
                    let shift1 = u1.div_euclid(m1);

                    for d2 in -spans[2]..=spans[2] {
                        let u2 = (bi[2] as i32) + d2;
                        let c2 = u2.rem_euclid(m2) as usize;
                        let shift2 = u2.div_euclid(m2);

                        let flat = (c0 * bins[1] + c1) * bins[2] + c2;
                        for &j in &cell_lists[flat] {
                            let kj = atom_k[j];
                            let n0 = checked_cell_index(shift0, ki[0], kj[0])?;
                            let n1 = checked_cell_index(shift1, ki[1], kj[1])?;
                            let n2 = checked_cell_index(shift2, ki[2], kj[2])?;
                            let cell = Cell::new([n0, n1, n2]);
                            let col_atom = AtomId::new(j);

                            let tau = structure.displacement(row_atom, col_atom, cell);
                            let dist = dot(tau, tau).sqrt();
                            let r_sum = rci + cutoffs[j];
                            if dist <= r_sum {
                                row_buf.push((col_atom, cell));
                            }
                        }
                    }
                }
            }

            // Sort strictly by `(J, n)` so `PairId` never depends on cell-list traversal order.
            row_buf.sort_unstable();
            row_buf.dedup();

            for &(col, cell) in &row_buf {
                pair_row.push(row_atom);
                pair_col.push(col);
                pair_cell.push(cell);
            }
            row_ptr.push(pair_col.len());
        }

        let n_pairs = pair_col.len();
        let mut pair_transpose = vec![PairId::new(0); n_pairs];
        for p in 0..n_pairs {
            let row = pair_row[p];
            let col = pair_col[p];
            let [n0, n1, n2] = pair_cell[p].get();
            let neg_cell = Cell::new([-n0, -n1, -n2]);

            let start = row_ptr[col.index()];
            let end = row_ptr[col.index() + 1];
            let rel = binary_search_row(&pair_col[start..end], &pair_cell[start..end], row, neg_cell)
                .expect(
                    "pair transpose must exist: displacement(J, I, -n) == -displacement(I, J, n) bit-for-bit",
                );
            pair_transpose[p] = PairId::new(start + rel);
        }

        Ok(Self {
            row_ptr,
            pair_row,
            pair_col,
            pair_cell,
            pair_transpose,
        })
    }

    /// Number of atoms (rows of the CSR graph).
    pub fn n_atoms(&self) -> usize {
        self.row_ptr.len() - 1
    }

    /// Total number of stored directed pairs `(I, J, n)`.
    pub fn n_pairs(&self) -> usize {
        self.pair_col.len()
    }

    /// CSR row pointer array of length `n_atoms() + 1`.
    pub fn row_ptr(&self) -> &[usize] {
        &self.row_ptr
    }

    /// Half-open range of raw pair indices belonging to row atom `I`.
    ///
    /// # Panics
    ///
    /// If `atom.index() >= self.n_atoms()`.
    pub fn row_pair_range(&self, atom: AtomId) -> Range<usize> {
        let i = atom.index();
        self.row_ptr[i]..self.row_ptr[i + 1]
    }

    /// Iterator over the [`PairId`]s of row atom `I`, in sorted `(J, n)` order.
    ///
    /// # Panics
    ///
    /// If `atom.index() >= self.n_atoms()`.
    pub fn row_pairs(
        &self,
        atom: AtomId,
    ) -> impl ExactSizeIterator<Item = PairId> + DoubleEndedIterator {
        self.row_pair_range(atom).map(PairId::new)
    }

    /// Row atom `I` of pair `p`.
    ///
    /// # Panics
    ///
    /// If `pair.index() >= self.n_pairs()`.
    pub fn pair_row(&self, pair: PairId) -> AtomId {
        self.pair_row[pair.index()]
    }

    /// Column atom `J` of pair `p`.
    ///
    /// # Panics
    ///
    /// If `pair.index() >= self.n_pairs()`.
    pub fn pair_col(&self, pair: PairId) -> AtomId {
        self.pair_col[pair.index()]
    }

    /// Lattice translation `n` of column atom `J` in pair `p`.
    ///
    /// # Panics
    ///
    /// If `pair.index() >= self.n_pairs()`.
    pub fn pair_cell(&self, pair: PairId) -> Cell {
        self.pair_cell[pair.index()]
    }

    /// Transpose pair `(J, I, -n)` of `pair = (I, J, n)` (`data-structures.md` §4.1).
    ///
    /// This mapping is an involution: `pair_transpose(pair_transpose(p)) == p`.
    ///
    /// # Panics
    ///
    /// If `pair.index() >= self.n_pairs()`.
    pub fn pair_transpose(&self, pair: PairId) -> PairId {
        self.pair_transpose[pair.index()]
    }

    /// Looks up `(row, col, cell)` in `O(log deg(row))` time.
    ///
    /// Returns `None` if `row` is out of range or the pair is not in the graph.
    pub fn find_pair(&self, row: AtomId, col: AtomId, cell: Cell) -> Option<PairId> {
        if row.index() >= self.n_atoms() {
            return None;
        }
        let start = self.row_ptr[row.index()];
        let end = self.row_ptr[row.index() + 1];
        binary_search_row(
            &self.pair_col[start..end],
            &self.pair_cell[start..end],
            col,
            cell,
        )
        .map(|rel| PairId::new(start + rel))
    }

    /// Returns the on-site self-pair `(atom, atom, [0, 0, 0])`.
    ///
    /// # Panics
    ///
    /// If `atom.index() >= self.n_atoms()`.
    pub fn self_pair(&self, atom: AtomId) -> PairId {
        // INVARIANT: every cutoff radius is >= 0, so distance 0 <= 2 * r_c always holds and
        // `(atom, atom, [0, 0, 0])` is always present in row `atom`.
        self.find_pair(atom, atom, Cell::new([0, 0, 0]))
            .expect("self pair (I, I, [0, 0, 0]) is always present in PairGraph")
    }

    /// Third atoms `K` that are neighbours of both `I` and `J + L` in this graph
    /// (`data-structures.md` §4.1; `nonlocal-pseudopotential.md` §3.3; `neutral-atom.md` §3.6).
    ///
    /// For `pair = (I, J, L_J)`, returns every `(pair_ik, pair_jk)` where:
    /// * `pair_ik = (I, K, L_K)` is in row `I`, and
    /// * `pair_jk = (J, K, L_K - L_J)` is in row `J`.
    ///
    /// Computed by a linear-time merge of the two sorted rows in increasing `(K, L_K)` order.
    ///
    /// # Panics
    ///
    /// If `pair.index() >= self.n_pairs()`.
    pub fn common_neighbors(&self, pair: PairId) -> Vec<(PairId, PairId)> {
        let mut out = Vec::new();
        self.common_neighbors_into(pair, &mut out);
        out
    }

    /// Same as [`Self::common_neighbors`], writing the result into `out` (cleared first) so a
    /// caller iterating over many pairs can reuse one buffer.
    ///
    /// # Panics
    ///
    /// If `pair.index() >= self.n_pairs()`.
    pub fn common_neighbors_into(&self, pair: PairId, out: &mut Vec<(PairId, PairId)>) {
        let row_i = self.pair_row(pair);
        let row_j = self.pair_col(pair);
        let lj = self.pair_cell(pair).get();

        let range_i = self.row_pair_range(row_i);
        let range_j = self.row_pair_range(row_j);

        out.clear();
        let mut a = range_i.start;
        let mut b = range_j.start;

        while a < range_i.end && b < range_j.end {
            let ka = self.pair_col[a];
            let kb = self.pair_col[b];
            match ka.cmp(&kb) {
                Ordering::Less => a += 1,
                Ordering::Greater => b += 1,
                Ordering::Equal => {
                    let ca = self.pair_cell[a].get();
                    let cb = self.pair_cell[b].get();
                    let ka_cell = [i64::from(ca[0]), i64::from(ca[1]), i64::from(ca[2])];
                    let shifted_b = [
                        i64::from(cb[0]) + i64::from(lj[0]),
                        i64::from(cb[1]) + i64::from(lj[1]),
                        i64::from(cb[2]) + i64::from(lj[2]),
                    ];
                    match ka_cell.cmp(&shifted_b) {
                        Ordering::Less => a += 1,
                        Ordering::Greater => b += 1,
                        Ordering::Equal => {
                            out.push((PairId::new(a), PairId::new(b)));
                            a += 1;
                            b += 1;
                        }
                    }
                }
            }
        }
    }
}

fn checked_cell_index(shift: i32, ki: i32, kj: i32) -> Result<i32, StructureError> {
    let v = i64::from(shift) + i64::from(ki) - i64::from(kj);
    // Reject `i32::MIN` too so `-n` in `pair_transpose` can never overflow.
    if v <= i64::from(i32::MIN) || v > i64::from(i32::MAX) {
        return Err(StructureError::CellOverflow {
            detail: format!("cell index {v} out of symmetric i32 range"),
        });
    }
    Ok(v as i32)
}

fn binary_search_row(
    cols: &[AtomId],
    cells: &[Cell],
    target_col: AtomId,
    target_cell: Cell,
) -> Option<usize> {
    let mut lo = 0usize;
    let mut hi = cols.len();
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        match (cols[mid], cells[mid]).cmp(&(target_col, target_cell)) {
            Ordering::Less => lo = mid + 1,
            Ordering::Greater => hi = mid,
            Ordering::Equal => return Some(mid),
        }
    }
    None
}
