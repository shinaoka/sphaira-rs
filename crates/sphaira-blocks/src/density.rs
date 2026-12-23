//! Real-space density matrices on the pair graph and `BlockReduceScatter`
//! (`density-mixing.md` §2; `data-structures.md` §7.2, §7.3).

use std::sync::Arc;

use sphaira_comm::{Comm, KIndex, PairId, Spin};
use sphaira_structure::{AtomPartition, KTaskPartition, OrbitalLayout, PairGraph};

use crate::bloch::global_block_offsets;
use crate::dense::{DenseMatrix, KScalar};
use crate::error::BlocksError;
use crate::matrix::{BlockMatrix, build_local_block_layout};

/// Contributions of one k point and spin to a real-space matrix, for all pairs
/// (in increasing `PairId` order).
///
/// Adds `weight · Re[e^{+ik·L} P_{ab}]` for every entry of every pair block, where
/// `P_{ab} = Σ_ν g_ν conj(c_{aν}) c_{bν}` is the `n_orb × n_orb` matrix `p` (see
/// [`weighted_projector`]; `density-mixing.md` §2, "Definition and phase"). `out` is
/// accumulated into.
///
/// # Panics
///
/// If `p` is not `n_orb × n_orb`, `out` does not have the length of all blocks, or `T = f64` and
/// `q` is not the Γ point.
pub fn accumulate_pair_blocks_add_into<T: KScalar>(
    graph: &PairGraph,
    layout: &OrbitalLayout,
    q: [f64; 3],
    weight: f64,
    p: &DenseMatrix<T>,
    out: &mut [f64],
) {
    let n = layout.n_orbitals();
    assert_eq!((p.n_rows(), p.n_cols()), (n, n), "projector shape");
    let mut pos = 0;
    for i in 0..graph.n_pairs() {
        let pair = PairId::new(i);
        let row = graph.pair_row(pair);
        let col = graph.pair_col(pair);
        let (ni, nj) = (layout.atom_n_orbitals(row), layout.atom_n_orbitals(col));
        let (row0, col0) = (
            layout.atom_offset(row).index(),
            layout.atom_offset(col).index(),
        );
        let phase = T::bloch_phase(q, graph.pair_cell(pair));
        for b in 0..nj {
            let src = &p.data()[row0 + (col0 + b) * n..][..ni];
            for (o, &v) in out[pos..pos + ni].iter_mut().zip(src) {
                *o += weight * v.re_phase_mul(phase);
            }
            pos += ni;
        }
    }
    assert_eq!(pos, out.len(), "block buffer length");
}

/// `P = conj(C) diag(g) C^T` for eigenvectors `c` (`n_orb × n_st`) and per-state factors `g`
/// (the occupations `f`, or `f ε` for the energy-weighted matrix).
///
/// # Errors
///
/// [`BlocksError::Backend`] if the backend fails.
///
/// # Panics
///
/// If `factors.len() != c.n_cols()`.
pub fn weighted_projector<T: KScalar>(
    engine: &mut tenferro_cpu::CpuEngine,
    c: &DenseMatrix<T>,
    factors: &[f64],
) -> Result<DenseMatrix<T>, BlocksError> {
    assert_eq!(factors.len(), c.n_cols(), "one factor per state");
    let mut left = c.conj();
    let n = c.n_rows();
    for (j, &g) in factors.iter().enumerate() {
        for v in &mut left.data_mut()[j * n..(j + 1) * n] {
            *v = v.scale_real(g);
        }
    }
    T::contract(engine, &left, 1, c, 1)
}

/// `BlockReduceScatter`: adds the contributions of all k points in increasing `KIndex` order and
/// delivers each row's blocks to its owner (`data-structures.md` §7.2, §7.3).
///
/// `local[i]` holds, for the `i`-th k point owned by this rank (increasing `KIndex`), the values
/// `[spin][all blocks in PairId order]`. The result is bitwise identical for every rank count,
/// because every row owner performs the same additions in the same order.
///
/// # Errors
///
/// * [`BlocksError::CommMismatch`] if `comm`, `atoms` and `tasks` disagree on the rank count.
/// * [`BlocksError::ObjectMismatch`] if `local` does not have the shape described above.
/// * Errors of [`BlockMatrix::zeros`].
#[allow(clippy::too_many_arguments)]
// INVARIANT: the arguments are the shared replicated objects of the plan plus its input.
pub fn reduce_scatter<C: Comm>(
    graph: Arc<PairGraph>,
    layout: Arc<OrbitalLayout>,
    atoms: Arc<AtomPartition>,
    tasks: &KTaskPartition,
    n_spin: usize,
    local: &[Vec<Vec<f64>>],
    comm: &C,
) -> Result<BlockMatrix<f64>, BlocksError> {
    let size = comm.size();
    if atoms.n_ranks() != size || tasks.n_ranks() != size {
        return Err(BlocksError::CommMismatch {
            detail: format!(
                "comm.size() = {size}, AtomPartition has {} ranks, KTaskPartition {}",
                atoms.n_ranks(),
                tasks.n_ranks()
            ),
        });
    }
    let offsets = global_block_offsets(&graph, &layout);
    let total = *offsets.last().expect("offsets are non-empty");
    let n_local_k = tasks.local_k_points(comm.rank()).len();
    if local.len() != n_local_k
        || local
            .iter()
            .any(|k| k.len() != n_spin || k.iter().any(|s| s.len() != total))
    {
        return Err(BlocksError::ObjectMismatch {
            detail: format!(
                "expected {n_local_k} k points of {n_spin} spins with {total} values each"
            ),
        });
    }
    let mut out = BlockMatrix::<f64>::zeros(
        Arc::clone(&graph),
        Arc::clone(&layout),
        Arc::clone(&atoms),
        comm.rank(),
        n_spin,
    )?;

    // Send to rank `d`: for each local k, each spin, the blocks of `d`'s pairs.
    let mut send = Vec::new();
    let mut send_counts = vec![0; size];
    for (d, count) in send_counts.iter_mut().enumerate() {
        let (pairs, _) = build_local_block_layout(&graph, &layout, &atoms, d);
        let before = send.len();
        for k in local {
            for spin_values in k {
                for p in &pairs {
                    send.extend_from_slice(
                        &spin_values[offsets[p.index()]..offsets[p.index() + 1]],
                    );
                }
            }
        }
        *count = send.len() - before;
    }
    let len = out.local_len();
    let recv_counts: Vec<usize> = (0..size)
        .map(|r| tasks.local_k_points(r).len() * n_spin * len)
        .collect();
    let mut recv = vec![0.0; recv_counts.iter().sum()];
    comm.alltoallv(&send, &send_counts, &mut recv, &recv_counts);

    // Start of each source's segment, and the position of each k inside its owner's segment.
    let mut starts = vec![0; size];
    for r in 1..size {
        starts[r] = starts[r - 1] + recv_counts[r - 1];
    }
    let mut seen = vec![0; size];
    for k in 0..tasks.n_k() {
        let owner = tasks.k_owner(KIndex::new(k));
        let base = starts[owner] + seen[owner] * n_spin * len;
        seen[owner] += 1;
        for s in 0..n_spin {
            let src = &recv[base + s * len..base + (s + 1) * len];
            for (o, &v) in out.spin_values_mut(Spin::new(s)).iter_mut().zip(src) {
                *o += v;
            }
        }
    }
    Ok(out)
}
