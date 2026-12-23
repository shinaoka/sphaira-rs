//! `BlockAllgather` and the Bloch sum (`data-structures.md` §7.2; `kpoints-bloch.md`,
//! "Bloch sum"; `sparse-block-format.md`, "k-space conventions of the existing implementation").

use std::sync::Arc;

use sphaira_comm::{Comm, PairId, Spin};
use sphaira_structure::{OrbitalLayout, PairGraph};

use crate::dense::{DenseMatrix, KScalar};
use crate::error::BlocksError;
use crate::matrix::{BlockMatrix, build_local_block_layout};

/// Offsets of every block in a value array that holds all pairs in increasing `PairId` order
/// (length `n_pairs + 1`).
pub(crate) fn global_block_offsets(graph: &PairGraph, layout: &OrbitalLayout) -> Vec<usize> {
    let mut offsets = Vec::with_capacity(graph.n_pairs() + 1);
    let mut total = 0;
    offsets.push(0);
    for p in 0..graph.n_pairs() {
        let pair = PairId::new(p);
        total += layout.atom_n_orbitals(graph.pair_row(pair))
            * layout.atom_n_orbitals(graph.pair_col(pair));
        offsets.push(total);
    }
    offsets
}

/// All blocks of a real-space matrix, replicated on a rank (`data-structures.md` §7.2,
/// `BlockAllgather`). Blocks are column-major and ordered by `PairId`.
#[derive(Clone, Debug)]
pub struct GatheredBlocks {
    graph: Arc<PairGraph>,
    layout: Arc<OrbitalLayout>,
    offsets: Vec<usize>,
    /// `values[spin]` holds all blocks.
    values: Vec<Vec<f64>>,
}

impl GatheredBlocks {
    /// The `BlockAllgather` plan applied to `matrix`: every rank receives all blocks
    /// (collective over `comm`).
    ///
    /// # Errors
    ///
    /// [`BlocksError::CommMismatch`] if `comm` does not match the matrix partition and rank.
    pub fn allgather<C: Comm>(matrix: &BlockMatrix<f64>, comm: &C) -> Result<Self, BlocksError> {
        matrix.check_comm(comm)?;
        let graph = Arc::clone(matrix.graph());
        let layout = Arc::clone(matrix.layout());
        let offsets = global_block_offsets(&graph, &layout);
        let total = *offsets.last().expect("offsets are non-empty");

        let ranks: Vec<(Vec<PairId>, Vec<usize>)> = (0..comm.size())
            .map(|r| build_local_block_layout(&graph, &layout, matrix.partition(), r))
            .collect();
        let counts: Vec<usize> = ranks
            .iter()
            .map(|(_, o)| *o.last().expect("offsets are non-empty"))
            .collect();

        let mut values = Vec::with_capacity(matrix.n_spin());
        for s in 0..matrix.n_spin() {
            let mut packed = vec![0.0; total];
            comm.allgatherv(matrix.spin_values(Spin::new(s)), &counts, &mut packed);
            let mut full = vec![0.0; total];
            let mut start = 0;
            for (pairs, local) in &ranks {
                for (i, p) in pairs.iter().enumerate() {
                    let len = local[i + 1] - local[i];
                    let dst = offsets[p.index()];
                    full[dst..dst + len]
                        .copy_from_slice(&packed[start + local[i]..start + local[i] + len]);
                }
                start += local[pairs.len()];
            }
            values.push(full);
        }
        Ok(Self {
            graph,
            layout,
            offsets,
            values,
        })
    }

    /// Number of spin channels.
    pub fn n_spin(&self) -> usize {
        self.values.len()
    }

    /// Number of orbitals in the unit cell.
    pub fn n_orbitals(&self) -> usize {
        self.layout.n_orbitals()
    }

    /// The Bloch sum `O(k) = Σ_L e^{+i k·L} O(L)` of spin `spin` at fractional coordinates `q`,
    /// with the phase on the lattice vector of the column atom only (`kpoints-bloch.md`,
    /// "Bloch sum"). With `T = f64` this is the real Γ-point sum of the Cluster path.
    ///
    /// # Panics
    ///
    /// If `spin` is out of range, or `T = f64` and `q` is not the Γ point.
    pub fn bloch_sum<T: KScalar>(&self, spin: Spin, q: [f64; 3]) -> DenseMatrix<T> {
        let n = self.n_orbitals();
        let mut out = DenseMatrix::<T>::zeros(n, n);
        let values = &self.values[spin.index()];
        let data = out.data_mut();
        for p in 0..self.graph.n_pairs() {
            let pair = PairId::new(p);
            let row = self.graph.pair_row(pair);
            let col = self.graph.pair_col(pair);
            let (ni, nj) = (
                self.layout.atom_n_orbitals(row),
                self.layout.atom_n_orbitals(col),
            );
            let (row0, col0) = (
                self.layout.atom_offset(row).index(),
                self.layout.atom_offset(col).index(),
            );
            let phase = T::bloch_phase(q, self.graph.pair_cell(pair));
            let block = &values[self.offsets[p]..self.offsets[p + 1]];
            for b in 0..nj {
                let dst = &mut data[row0 + (col0 + b) * n..][..ni];
                for (d, &v) in dst.iter_mut().zip(&block[b * ni..(b + 1) * ni]) {
                    *d = T::add_scaled(*d, phase, v);
                }
            }
        }
        out
    }
}
