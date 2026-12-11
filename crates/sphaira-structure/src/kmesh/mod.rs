//! Irreducible k-point mesh (`data-structures.md` §4; `kpoints-bloch.md`, "k-point mesh").

use sphaira_comm::KIndex;

use crate::error::StructureError;

#[cfg(test)]
mod tests;

/// k-point grid generation method (`kpoints-bloch.md`, "k-point mesh").
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum KGridMethod {
    /// Gamma-centered grid: `q_{i,l} = l / N_i` in `[0, 1)` (OpenMX `GCenter`, default).
    GCenter,
    /// Monkhorst–Pack grid: `q_{i,l} = -1/2 + (2l + 1) / (2 N_i)` (OpenMX `Regular`).
    Regular,
}

/// One point of a [`KMesh`]: fractional coordinates `q` and integer/normalized weights.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KPoint {
    /// Fractional coordinates `(q_1, q_2, q_3)` in reciprocal lattice units.
    pub fractional: [f64; 3],
    /// Integer multiplicity weight (`1` for TRIM or unreduced points, `2` for time-reversal pairs).
    pub integer_weight: usize,
    /// Normalized weight `integer_weight / (N_1 N_2 N_3)`, summing to `1.0` across the mesh.
    pub weight: f64,
}

/// Replicated k-point list with integer and normalized weights (`data-structures.md` §4;
/// `kpoints-bloch.md`, "k-point mesh").
///
/// # Examples
///
/// ```
/// use sphaira_structure::{KGridMethod, KMesh};
///
/// let mesh = KMesh::generate([2, 2, 2], KGridMethod::GCenter, true).unwrap();
/// // All 8 points of a 2x2x2 GCenter grid are TRIM (q_i in {0, 1/2}), so none merge.
/// assert_eq!(mesh.n_k(), 8);
/// assert_eq!(mesh.total_integer_weight(), 8);
///
/// let regular = KMesh::generate([2, 2, 2], KGridMethod::Regular, true).unwrap();
/// // Regular 2x2x2 has 0 TRIM and 4 time-reversal pairs of weight 2.
/// assert_eq!(regular.n_k(), 4);
/// assert_eq!(regular.total_integer_weight(), 8);
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct KMesh {
    divisions: [usize; 3],
    method: KGridMethod,
    time_reversal_reduced: bool,
    points: Vec<KPoint>,
}

impl KMesh {
    /// Generates a k-point mesh for divisions `[N_1, N_2, N_3]` (`kpoints-bloch.md`, "Coordinates"
    /// and "Reduction of k points and weights").
    ///
    /// When `time_reversal` is `true`, pairs `q` and `-q (mod G)` are merged into the member that
    /// appears first in lexicographic `(l_1, l_2, l_3)` order with integer weight `2`, while
    /// time-reversal-invariant momenta (TRIM) keep integer weight `1`.
    ///
    /// # Errors
    ///
    /// [`StructureError::InvalidKGrid`] if any division count is `0`.
    pub fn generate(
        divisions: [usize; 3],
        method: KGridMethod,
        time_reversal: bool,
    ) -> Result<Self, StructureError> {
        if divisions.contains(&0) {
            return Err(StructureError::InvalidKGrid { divisions });
        }
        let [n0, n1, n2] = divisions;
        let total = n0 * n1 * n2;
        let inv_total = 1.0 / (total as f64);

        let mut points = Vec::new();
        for l0 in 0..n0 {
            for l1 in 0..n1 {
                for l2 in 0..n2 {
                    let integer_weight = if time_reversal {
                        let p0 = partner_index(l0, n0, method);
                        let p1 = partner_index(l1, n1, method);
                        let p2 = partner_index(l2, n2, method);
                        match (l0, l1, l2).cmp(&(p0, p1, p2)) {
                            std::cmp::Ordering::Greater => continue,
                            std::cmp::Ordering::Equal => 1,
                            std::cmp::Ordering::Less => 2,
                        }
                    } else {
                        1
                    };
                    let fractional = [
                        coord_1d(l0, n0, method),
                        coord_1d(l1, n1, method),
                        coord_1d(l2, n2, method),
                    ];
                    points.push(KPoint {
                        fractional,
                        integer_weight,
                        weight: (integer_weight as f64) * inv_total,
                    });
                }
            }
        }

        Ok(Self {
            divisions,
            method,
            time_reversal_reduced: time_reversal,
            points,
        })
    }

    /// Single Gamma-point mesh (`[1, 1, 1]`, `q = [0, 0, 0]`, weight `1.0`).
    pub fn gamma() -> Self {
        Self {
            divisions: [1, 1, 1],
            method: KGridMethod::GCenter,
            time_reversal_reduced: false,
            points: vec![KPoint {
                fractional: [0.0, 0.0, 0.0],
                integer_weight: 1,
                weight: 1.0,
            }],
        }
    }

    /// Grid divisions `[N_1, N_2, N_3]`.
    pub fn divisions(&self) -> [usize; 3] {
        self.divisions
    }

    /// Generation method.
    pub fn method(&self) -> KGridMethod {
        self.method
    }

    /// Whether time-reversal reduction was applied.
    pub fn is_time_reversal_reduced(&self) -> bool {
        self.time_reversal_reduced
    }

    /// Number of irreducible k points.
    pub fn n_k(&self) -> usize {
        self.points.len()
    }

    /// All k points in mesh order.
    pub fn points(&self) -> &[KPoint] {
        &self.points
    }

    /// Returns the k point at `index`.
    ///
    /// # Panics
    ///
    /// If `index.index() >= self.n_k()`.
    pub fn point(&self, index: KIndex) -> KPoint {
        self.points[index.index()]
    }

    /// Sum of integer weights (equals `N_1 * N_2 * N_3`).
    pub fn total_integer_weight(&self) -> usize {
        self.points.iter().map(|p| p.integer_weight).sum()
    }
}

fn coord_1d(l: usize, n: usize, method: KGridMethod) -> f64 {
    if n == 1 {
        return 0.0;
    }
    match method {
        KGridMethod::GCenter => (l as f64) / (n as f64),
        KGridMethod::Regular => -0.5 + ((2 * l + 1) as f64) / ((2 * n) as f64),
    }
}

fn partner_index(l: usize, n: usize, method: KGridMethod) -> usize {
    match method {
        KGridMethod::GCenter => (n - l) % n,
        KGridMethod::Regular => n - 1 - l,
    }
}
