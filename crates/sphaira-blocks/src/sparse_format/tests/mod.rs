use std::sync::Arc;

use num_complex::Complex;
use sphaira_comm::{AtomId, Cell, Comm, PairId, SelfComm, SimComm, SpeciesId, Spin};
use sphaira_structure::{AtomPartition, OrbitalLayout, PairGraph, Structure};

use super::*;

fn det_val(seed: u64, spin: usize, pair: usize, idx: usize) -> f64 {
    let mut x = seed
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add((spin as u64).wrapping_mul(1_442_695_040_888_963_407))
        .wrapping_add((pair as u64).wrapping_mul(2_685_821_657_736_338_717))
        .wrapping_add(idx as u64 + 1);
    x ^= x >> 33;
    x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
    x ^= x >> 33;
    let u = ((x >> 11) as f64) / ((1u64 << 53) as f64);
    2.0 * u - 1.0
}

fn synthetic_system() -> (Structure, Arc<OrbitalLayout>, Arc<PairGraph>) {
    let lattice = [[5.4, 0.6, 0.1], [0.3, 5.7, -0.4], [-0.2, 0.5, 5.9]];
    let s = Structure::new(
        lattice,
        vec![[0.2, 0.1, 0.3], [2.1, 1.8, 0.9], [4.2, 3.6, 2.7]],
        vec![SpeciesId::new(0); 3],
        vec![[1.0, 1.0]; 3],
    )
    .unwrap();
    let layout = Arc::new(OrbitalLayout::from_counts(vec![4, 2, 3]));
    let graph = Arc::new(PairGraph::from_atom_cutoffs(&s, &[3.1, 2.8, 3.0]).unwrap());
    (s, layout, graph)
}

fn fill_f64(mat: &mut BlockMatrix<f64>, seed: u64) {
    let n_spin = mat.n_spin();
    for local_idx in 0..mat.n_local_pairs() {
        let p = mat.local_pairs()[local_idx];
        for s in 0..n_spin {
            let blk = mat.local_block_mut(Spin::new(s), local_idx);
            for (k, slot) in blk.iter_mut().enumerate() {
                *slot = det_val(seed, s, p.index(), k);
            }
        }
    }
}

fn fill_c64(mat: &mut BlockMatrix<Complex<f64>>, seed: u64) {
    let n_spin = mat.n_spin();
    for local_idx in 0..mat.n_local_pairs() {
        let p = mat.local_pairs()[local_idx];
        for s in 0..n_spin {
            let blk = mat.local_block_mut(Spin::new(s), local_idx);
            for (k, slot) in blk.iter_mut().enumerate() {
                *slot = Complex::new(
                    det_val(seed, s, p.index(), 2 * k),
                    det_val(seed, s, p.index(), 2 * k + 1),
                );
            }
        }
    }
}

#[test]
fn sparse_export_binary_import_roundtrip_across_p1_to_5() {
    let (s, layout, graph) = synthetic_system();

    for n_spin in [1usize, 2usize] {
        // Baseline serialized bytes from P = 1.
        let part1 = Arc::new(AtomPartition::new(&s, &layout, &graph, 1).unwrap());
        let mut m1 =
            BlockMatrix::<f64>::zeros(Arc::clone(&graph), Arc::clone(&layout), part1, 0, n_spin)
                .unwrap();
        fill_f64(&mut m1, 42);
        let ref_export = m1.export_sparse(&SelfComm).unwrap();
        let mut ref_bytes = Vec::new();
        ref_export.write_binary(&mut ref_bytes).unwrap();

        for p in 1..=5 {
            let part = Arc::new(AtomPartition::new(&s, &layout, &graph, p).unwrap());
            let exported_per_rank = SimComm::run(p, |comm| {
                let mut m = BlockMatrix::<f64>::zeros(
                    Arc::clone(&graph),
                    Arc::clone(&layout),
                    Arc::clone(&part),
                    comm.rank(),
                    n_spin,
                )
                .unwrap();
                fill_f64(&mut m, 42);

                let exported = m.export_sparse(comm).unwrap();
                let mut buf = Vec::new();
                exported.write_binary(&mut buf).unwrap();
                let decoded = SparseBlockData::<f64>::read_binary(&mut buf.as_slice()).unwrap();
                let restored = BlockMatrix::import_sparse(
                    &decoded,
                    Arc::clone(&graph),
                    Arc::clone(&layout),
                    Arc::clone(&part),
                    comm.rank(),
                )
                .unwrap();
                assert_eq!(restored, m);
                (exported, buf)
            });

            for (exported, buf) in exported_per_rank {
                assert_eq!(exported, ref_export);
                assert_eq!(buf, ref_bytes);
            }
        }
    }
}

#[test]
fn sparse_complex_roundtrip_and_permuted_pair_import() {
    let (s, layout, graph) = synthetic_system();
    let part1 = Arc::new(AtomPartition::new(&s, &layout, &graph, 1).unwrap());
    let mut m1 = BlockMatrix::<Complex<f64>>::zeros(
        Arc::clone(&graph),
        Arc::clone(&layout),
        Arc::clone(&part1),
        0,
        1,
    )
    .unwrap();
    fill_c64(&mut m1, 1337);

    let exported = m1.export_sparse(&SelfComm).unwrap();
    let mut bytes = Vec::new();
    exported.write_binary(&mut bytes).unwrap();
    let decoded = SparseBlockData::<Complex<f64>>::read_binary(&mut bytes.as_slice()).unwrap();
    assert_eq!(decoded, exported);

    // Build a reversed-pair-order payload and verify import on P = 4 restores exact blocks.
    let n_pairs = graph.n_pairs();
    let rev_pairs: Vec<(AtomId, AtomId, Cell)> = (0..n_pairs)
        .rev()
        .map(|i| {
            let pid = PairId::new(i);
            (
                graph.pair_row(pid),
                graph.pair_col(pid),
                graph.pair_cell(pid),
            )
        })
        .collect();
    let rev_structure = SparseBlockStructure::new(layout.counts().to_vec(), rev_pairs).unwrap();
    let mut rev_vals = Vec::with_capacity(rev_structure.total_len());
    for i in (0..n_pairs).rev() {
        rev_vals.extend_from_slice(exported.block(Spin::new(0), i));
    }
    let rev_data = SparseBlockData::new(rev_structure, vec![rev_vals]).unwrap();

    let part4 = Arc::new(AtomPartition::new(&s, &layout, &graph, 4).unwrap());
    let re_exported = SimComm::run(4, |comm| {
        let imported = BlockMatrix::import_sparse(
            &rev_data,
            Arc::clone(&graph),
            Arc::clone(&layout),
            Arc::clone(&part4),
            comm.rank(),
        )
        .unwrap();
        imported.export_sparse(comm).unwrap()
    });
    for exp in re_exported {
        assert_eq!(exp, exported);
    }
}

#[test]
fn sparse_format_validation_and_corrupt_binary_errors() {
    let (s, layout, graph) = synthetic_system();
    let part1 = Arc::new(AtomPartition::new(&s, &layout, &graph, 1).unwrap());
    let m1 = BlockMatrix::<f64>::zeros(
        Arc::clone(&graph),
        Arc::clone(&layout),
        Arc::clone(&part1),
        0,
        1,
    )
    .unwrap();
    let exported = m1.export_sparse(&SelfComm).unwrap();
    let mut bytes = Vec::new();
    exported.write_binary(&mut bytes).unwrap();

    // Wrong scalar kind (reading f64 payload as Complex<f64>).
    assert!(matches!(
        SparseBlockData::<Complex<f64>>::read_binary(&mut bytes.as_slice()),
        Err(BlocksError::Format { .. })
    ));

    // Bad magic.
    let mut bad_magic = bytes.clone();
    bad_magic[0] = b'X';
    assert!(matches!(
        SparseBlockData::<f64>::read_binary(&mut bad_magic.as_slice()),
        Err(BlocksError::Format { .. })
    ));

    // Unsupported format version (the field exists precisely to reject it).
    let mut bad_version = bytes.clone();
    let bumped = FORMAT_VERSION + 1;
    bad_version[8..12].copy_from_slice(&bumped.to_le_bytes());
    match SparseBlockData::<f64>::read_binary(&mut bad_version.as_slice()) {
        Err(BlocksError::Format { detail }) => {
            assert!(detail.contains("unsupported format version"), "{detail}")
        }
        other => panic!("expected version error, got {other:?}"),
    }

    // Header with `n_spin = 3` (bytes 32..40) is rejected before any allocation.
    let mut bad_spin_count = bytes.clone();
    bad_spin_count[32..40].copy_from_slice(&3u64.to_le_bytes());
    assert!(matches!(
        SparseBlockData::<f64>::read_binary(&mut bad_spin_count.as_slice()),
        Err(BlocksError::InvalidSpinCount { n_spin: 3 })
    ));

    // Truncated payload.
    let truncated = &bytes[..bytes.len() - 4];
    assert!(matches!(
        SparseBlockData::<f64>::read_binary(&mut &truncated[..]),
        Err(BlocksError::Format { .. })
    ));

    // Trailing garbage.
    let mut trailing = bytes.clone();
    trailing.push(0);
    assert!(matches!(
        SparseBlockData::<f64>::read_binary(&mut trailing.as_slice()),
        Err(BlocksError::Format { .. })
    ));

    // Duplicate pair rejected by `SparseBlockStructure::new`.
    let dup = SparseBlockStructure::new(
        vec![2],
        vec![
            (AtomId::new(0), AtomId::new(0), Cell::new([0, 0, 0])),
            (AtomId::new(0), AtomId::new(0), Cell::new([0, 0, 0])),
        ],
    );
    assert!(matches!(dup, Err(BlocksError::Format { .. })));

    // Mismatched orbital count rejected by `import_sparse`.
    let wrong_layout = Arc::new(OrbitalLayout::from_counts(vec![4, 2, 4]));
    assert!(matches!(
        BlockMatrix::import_sparse(
            &exported,
            Arc::clone(&graph),
            wrong_layout,
            Arc::clone(&part1),
            0
        ),
        Err(BlocksError::Format { .. })
    ));

    let n_pairs = graph.n_pairs();
    let graph_pairs: Vec<(AtomId, AtomId, Cell)> = (0..n_pairs)
        .map(|i| {
            let pid = PairId::new(i);
            (
                graph.pair_row(pid),
                graph.pair_col(pid),
                graph.pair_cell(pid),
            )
        })
        .collect();

    // Pair-count mismatch: a transpose-closed pair set with two extra (out-of-cutoff) pairs.
    let mut extra_pairs = graph_pairs.clone();
    extra_pairs.push((AtomId::new(0), AtomId::new(1), Cell::new([9, 9, 9])));
    extra_pairs.push((AtomId::new(1), AtomId::new(0), Cell::new([-9, -9, -9])));
    let extra_structure = SparseBlockStructure::new(layout.counts().to_vec(), extra_pairs).unwrap();
    let extra_len = extra_structure.total_len();
    let extra_data = SparseBlockData::new(extra_structure, vec![vec![0.0f64; extra_len]]).unwrap();
    match BlockMatrix::import_sparse(
        &extra_data,
        Arc::clone(&graph),
        Arc::clone(&layout),
        Arc::clone(&part1),
        0,
    ) {
        Err(BlocksError::Format { detail }) => assert!(detail.contains("pairs"), "{detail}"),
        other => panic!("expected a pair-count error, got {other:?}"),
    }

    // Pair-membership mismatch: same pair count, but one pair (and its transpose) points at a cell
    // translation the `PairGraph` does not contain.
    let cross = graph
        .row_pairs(AtomId::new(0))
        .find(|&pid| graph.pair_col(pid) == AtomId::new(1))
        .expect("atoms 0 and 1 interact in synthetic_system");
    let cross_t = graph.pair_transpose(cross);
    assert_ne!(cross, cross_t, "expected a cross-atom pair");
    let moved_pairs: Vec<(AtomId, AtomId, Cell)> = graph_pairs
        .iter()
        .enumerate()
        .map(|(i, &(row, col, cell))| {
            let pid = PairId::new(i);
            if pid == cross {
                (row, col, Cell::new([7, 7, 7]))
            } else if pid == cross_t {
                (row, col, Cell::new([-7, -7, -7]))
            } else {
                (row, col, cell)
            }
        })
        .collect();
    assert_ne!(moved_pairs, graph_pairs);
    let moved_structure = SparseBlockStructure::new(layout.counts().to_vec(), moved_pairs).unwrap();
    let moved_len = moved_structure.total_len();
    let moved_data = SparseBlockData::new(moved_structure, vec![vec![0.0f64; moved_len]]).unwrap();
    match BlockMatrix::import_sparse(
        &moved_data,
        Arc::clone(&graph),
        Arc::clone(&layout),
        Arc::clone(&part1),
        0,
    ) {
        Err(BlocksError::Format { detail }) => {
            assert!(detail.contains("not present in PairGraph"), "{detail}")
        }
        other => panic!("expected a pair-membership error, got {other:?}"),
    }

    // A structure missing the transpose member of one pair is rejected by
    // `SparseBlockStructure::new` itself, so a standalone (graph-less) payload is still consistent.
    match SparseBlockStructure::new(
        vec![2, 2],
        vec![(AtomId::new(0), AtomId::new(1), Cell::new([0, 0, 0]))],
    ) {
        Err(BlocksError::Format { detail }) => assert!(detail.contains("transpose"), "{detail}"),
        other => panic!("expected a transpose-closure error, got {other:?}"),
    }
}
