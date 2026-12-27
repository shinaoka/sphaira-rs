//! Initial Hessian models (`geometry-md.md` §4.9).

use serde::{Deserialize, Serialize};

use crate::error::OptError;

#[cfg(test)]
mod tests;

/// Builds the initial Hessian matrix for the optimizer.
///
/// The returned matrix is column-major `n × n` for `n = x.len()`. Fixed rows and columns must
/// be zero with the diagonal value required by the model (`1` for §4.9, `200` for fractional
/// coordinates in §5.3).
pub trait InitialHessian {
    /// Builds the initial Hessian at coordinates `x` with the fixed-component mask `fixed`.
    ///
    /// # Errors
    ///
    /// Returns a typed [`OptError`] if the model data or the coordinate vector is invalid.
    fn build(&self, x: &[f64], fixed: &[bool]) -> Result<Vec<f64>, OptError>;
}

/// Identity initial Hessian `H = I` (`geometry-md.md` §4.9, `iden`).
///
/// # Examples
///
/// ```
/// use sphaira_opt::{IdentityHessian, InitialHessian};
///
/// let h = IdentityHessian.build(&[0.0; 3], &[false; 3])?;
/// assert_eq!(h, vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]);
/// # Ok::<(), sphaira_opt::OptError>(())
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct IdentityHessian;

impl InitialHessian for IdentityHessian {
    fn build(&self, x: &[f64], fixed: &[bool]) -> Result<Vec<f64>, OptError> {
        if fixed.len() != x.len() {
            return Err(OptError::DimensionMismatch {
                name: "fixed",
                expected: x.len(),
                found: fixed.len(),
            });
        }
        let n = x.len();
        let mut h = vec![0.0; n * n];
        for i in 0..n {
            h[i + i * n] = 1.0;
        }
        Ok(h)
    }
}

/// Ordered neighbor pair `(I, J, L)` of the Schlegel bond-stretch model (`geometry-md.md` §4.9).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SchlegelPair {
    /// Row atom `I`.
    pub atom_i: usize,
    /// Neighbor atom `J`.
    pub atom_j: usize,
    /// Cartesian lattice translation `L` in bohr, so that
    /// `R_I - R_J - L` is the bond vector.
    pub shift: [f64; 3],
}

/// Schlegel bond-stretch initial Hessian (`geometry-md.md` §4.9).
///
/// Pair contributions are added for every ordered pair listed in [`Self::pairs`]. The pair list
/// must therefore contain both `(I, J, L)` and `(J, I, -L)`, as in the sparse block format.
/// `r - B` is lower-bounded by `0.5` bohr as required by the issue and §4.9.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SchlegelHessian {
    atomic_numbers: Vec<u8>,
    pairs: Vec<SchlegelPair>,
}

const B_TABLE: [[f64; 8]; 8] = [
    [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5],
    [0.5, -0.2573, 0.3401, 0.6937, 0.7126, 0.8335, 0.9491, 1.0],
    [0.5, 0.3401, 0.9652, 1.2843, 1.4625, 1.6549, 1.7190, 2.0],
    [0.5, 0.6937, 1.2843, 1.6925, 1.8238, 2.1164, 2.3185, 2.5],
    [0.5, 0.7126, 1.4625, 1.8238, 2.0203, 2.2137, 2.5206, 2.7],
    [0.5, 0.8335, 1.6549, 2.1164, 2.2137, 2.3718, 2.5110, 2.7],
    [0.5, 0.9491, 1.7190, 2.3185, 2.5206, 2.5110, 2.5200, 2.7],
    [0.5, 1.0, 2.0, 2.5, 2.7, 2.7, 2.7, 2.9],
];

fn element_period(atomic_number: u8) -> Option<usize> {
    match atomic_number {
        2 | 10 | 18 | 36 | 54 | 86 => Some(0),
        1 => Some(1),
        3..=10 => Some(2),
        11..=18 => Some(3),
        19..=36 => Some(4),
        37..=54 => Some(5),
        55..=86 => Some(6),
        87..=103 => Some(7),
        _ => None,
    }
}

impl SchlegelHessian {
    /// Creates a Schlegel model from atomic numbers `Z` and ordered neighbor pairs.
    ///
    /// # Errors
    ///
    /// * [`OptError::InvalidAtomicNumber`] if an atomic number is outside `1..=103`.
    /// * [`OptError::PairAtomOutOfRange`] if a pair references a non-existent atom.
    /// * [`OptError::NonFiniteInput`] if a pair shift contains a non-finite value.
    ///
    /// # Examples
    ///
    /// ```
    /// use sphaira_opt::{SchlegelHessian, SchlegelPair};
    ///
    /// let model = SchlegelHessian::new(
    ///     vec![1, 1],
    ///     vec![
    ///         SchlegelPair { atom_i: 0, atom_j: 1, shift: [0.0; 3] },
    ///         SchlegelPair { atom_i: 1, atom_j: 0, shift: [0.0; 3] },
    ///     ],
    /// )?;
    /// assert_eq!(model.pairs().len(), 2);
    /// # Ok::<(), sphaira_opt::OptError>(())
    /// ```
    pub fn new(atomic_numbers: Vec<u8>, pairs: Vec<SchlegelPair>) -> Result<Self, OptError> {
        for (atom, &z) in atomic_numbers.iter().enumerate() {
            if element_period(z).is_none() {
                return Err(OptError::InvalidAtomicNumber {
                    atom,
                    atomic_number: z,
                });
            }
        }
        for (pair_index, pair) in pairs.iter().enumerate() {
            for atom in [pair.atom_i, pair.atom_j] {
                if atom >= atomic_numbers.len() {
                    return Err(OptError::PairAtomOutOfRange {
                        atom,
                        n_atoms: atomic_numbers.len(),
                    });
                }
            }
            if let Some(component) = pair.shift.iter().position(|v| !v.is_finite()) {
                return Err(OptError::NonFiniteInput {
                    name: "pair shift",
                    index: 3 * pair_index + component,
                });
            }
        }
        Ok(Self {
            atomic_numbers,
            pairs,
        })
    }

    /// Atomic numbers of the atoms in the model.
    pub fn atomic_numbers(&self) -> &[u8] {
        &self.atomic_numbers
    }

    /// Ordered neighbor pairs of the model.
    pub fn pairs(&self) -> &[SchlegelPair] {
        &self.pairs
    }
}

impl InitialHessian for SchlegelHessian {
    fn build(&self, x: &[f64], fixed: &[bool]) -> Result<Vec<f64>, OptError> {
        let n_atoms = self.atomic_numbers.len();
        let dim = 3 * n_atoms;
        if x.len() != dim {
            return Err(OptError::DimensionMismatch {
                name: "coordinates",
                expected: dim,
                found: x.len(),
            });
        }
        if fixed.len() != dim {
            return Err(OptError::DimensionMismatch {
                name: "fixed",
                expected: dim,
                found: fixed.len(),
            });
        }
        if let Some(index) = x.iter().position(|v| !v.is_finite()) {
            return Err(OptError::NonFiniteInput {
                name: "coordinates",
                index,
            });
        }
        let mut h = vec![0.0; dim * dim];
        for i in 0..dim {
            h[i + i * dim] = 0.1;
        }
        for pair in &self.pairs {
            let i = pair.atom_i;
            let j = pair.atom_j;
            if i == j && pair.shift == [0.0; 3] {
                continue;
            }
            let ri = [x[3 * i], x[3 * i + 1], x[3 * i + 2]];
            let rj = [x[3 * j], x[3 * j + 1], x[3 * j + 2]];
            let diff = [
                ri[0] - rj[0] - pair.shift[0],
                ri[1] - rj[1] - pair.shift[1],
                ri[2] - rj[2] - pair.shift[2],
            ];
            let r = (diff[0] * diff[0] + diff[1] * diff[1] + diff[2] * diff[2]).sqrt();
            if r == 0.0 {
                return Err(OptError::ZeroPairDistance {
                    atom_i: i,
                    atom_j: j,
                });
            }
            let u = [diff[0] / r, diff[1] / r, diff[2] / r];
            let pi =
                element_period(self.atomic_numbers[i]).ok_or(OptError::InvalidAtomicNumber {
                    atom: i,
                    atomic_number: self.atomic_numbers[i],
                })?;
            let pj =
                element_period(self.atomic_numbers[j]).ok_or(OptError::InvalidAtomicNumber {
                    atom: j,
                    atomic_number: self.atomic_numbers[j],
                })?;
            let b = B_TABLE[pi][pj];
            let d = (r - b).max(0.5);
            let k = 1.734 / (d * d * d);
            // contraction-kernel-ok: outer product of the bond unit vector added to the
            // Schlegel diagonal block (dimension 3N).
            for alpha in 0..3 {
                for beta in 0..3 {
                    let value = k * u[alpha] * u[beta];
                    let row_i = 3 * i + alpha;
                    let col_i = 3 * i + beta;
                    let col_j = 3 * j + beta;
                    h[row_i + col_i * dim] += value;
                    h[row_i + col_j * dim] -= value;
                }
            }
        }
        for i in 0..dim {
            if fixed[i] {
                for j in 0..dim {
                    h[i + j * dim] = 0.0;
                    h[j + i * dim] = 0.0;
                }
                h[i + i * dim] = 1.0;
            }
        }
        Ok(h)
    }
}
