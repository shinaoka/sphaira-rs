use std::sync::Arc;

use num_complex::Complex;
use sphaira_comm::{AtomId, Cell, Comm, SelfComm, SimComm, SpeciesId, Spin};
use sphaira_structure::{AtomPartition, OrbitalLayout, PairGraph, Structure};

use super::*;

/// Deterministic LCG (no external dependency) for reproducible synthetic block fixtures.
fn det_val(seed: u64, spin: usize, pair: usize, idx: usize) -> f64 {
    let mut x = seed
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add((spin as u64).wrapping_mul(1_442_695_040_888_963_407))
        .wrapping_add((pair as u64).wrapping_mul(2_685_821_657_736_338_717))
        .wrapping_add(idx as u64 + 1);
    x ^= x >> 33;
    x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
    x ^= x >> 33;
    // Map to [-1.0, 1.0].
    let u = ((x >> 11) as f64) / ((1u64 << 53) as f64);
    2.0 * u - 1.0
}

fn periodic_test_system() -> (Structure, Arc<OrbitalLayout>, Arc<PairGraph>) {
    // Skewed cell with 3 atoms and uneven orbital counts so P = 4, 5 exercise empty ranks,
    // and multi-cell periodic images are present.
    let lattice = [[5.5, 0.7, 0.0], [0.4, 5.8, -0.3], [-0.2, 0.5, 6.0]];
    let s = Structure::new(
        lattice,
        vec![[0.1, 0.2, 0.3], [2.4, 1.5, 0.8], [4.0, 3.7, 2.9]],
        vec![SpeciesId::new(0); 3],
        vec![[1.0, 1.0]; 3],
    )
    .unwrap();
    let layout = Arc::new(OrbitalLayout::from_counts(vec![4, 1, 3]));
    let graph = Arc::new(PairGraph::from_atom_cutoffs(&s, &[3.2, 2.9, 3.1]).unwrap());
    (s, layout, graph)
}

/// Fills a `BlockMatrix<f64>` deterministically from a global seed (general non-Hermitian).
fn fill_general_f64(mat: &mut BlockMatrix<f64>, seed: u64) {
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

/// Bit-level view of a complex scalar (this `num_complex` version has no `to_bits`).
fn c_bits(z: Complex<f64>) -> (u64, u64) {
    (z.re.to_bits(), z.im.to_bits())
}

/// Fills a `BlockMatrix<Complex<f64>>` deterministically (general, non-Hermitian).
fn fill_general_c64(mat: &mut BlockMatrix<Complex<f64>>, seed: u64) {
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

/// Fills a `BlockMatrix<f64>` deterministically so it is exactly Hermitian (`O(p) == O(p^T)^T`).
fn fill_hermitian_f64(mat: &mut BlockMatrix<f64>, seed: u64) {
    let n_spin = mat.n_spin();
    let graph = Arc::clone(mat.graph());
    for local_idx in 0..mat.n_local_pairs() {
        let p = mat.local_pairs()[local_idx];
        let pt = graph.pair_transpose(p);
        let (n_i, n_j) = mat.block_shape(p);
        for s in 0..n_spin {
            let blk = mat.local_block_mut(Spin::new(s), local_idx);
            for col in 0..n_j {
                for row in 0..n_i {
                    let val = if p < pt {
                        det_val(seed, s, p.index(), col_major_index(row, col, n_i))
                    } else if p > pt {
                        det_val(seed, s, pt.index(), col_major_index(col, row, n_j))
                    } else {
                        // Self-transpose pair (I, I, [0, 0, 0]): symmetric square block.
                        let (a, b) = if row <= col { (row, col) } else { (col, row) };
                        det_val(seed, s, p.index(), col_major_index(a, b, n_i))
                    };
                    blk[col_major_index(row, col, n_i)] = val;
                }
            }
        }
    }
}

/// Fills a `BlockMatrix<Complex<f64>>` deterministically so `O(p) == O(p^T)†`.
fn fill_hermitian_c64(mat: &mut BlockMatrix<Complex<f64>>, seed: u64) {
    let n_spin = mat.n_spin();
    let graph = Arc::clone(mat.graph());
    for local_idx in 0..mat.n_local_pairs() {
        let p = mat.local_pairs()[local_idx];
        let pt = graph.pair_transpose(p);
        let (n_i, n_j) = mat.block_shape(p);
        for s in 0..n_spin {
            let blk = mat.local_block_mut(Spin::new(s), local_idx);
            for col in 0..n_j {
                for row in 0..n_i {
                    let val = if p < pt {
                        let re = det_val(seed, s, p.index(), 2 * col_major_index(row, col, n_i));
                        let im =
                            det_val(seed, s, p.index(), 2 * col_major_index(row, col, n_i) + 1);
                        Complex::new(re, im)
                    } else if p > pt {
                        let re = det_val(seed, s, pt.index(), 2 * col_major_index(col, row, n_j));
                        let im =
                            det_val(seed, s, pt.index(), 2 * col_major_index(col, row, n_j) + 1);
                        Complex::new(re, -im)
                    } else if row == col {
                        let re = det_val(seed, s, p.index(), 2 * col_major_index(row, col, n_i));
                        Complex::new(re, 0.0)
                    } else if row < col {
                        let re = det_val(seed, s, p.index(), 2 * col_major_index(row, col, n_i));
                        let im =
                            det_val(seed, s, p.index(), 2 * col_major_index(row, col, n_i) + 1);
                        Complex::new(re, im)
                    } else {
                        let re = det_val(seed, s, p.index(), 2 * col_major_index(col, row, n_i));
                        let im =
                            det_val(seed, s, p.index(), 2 * col_major_index(col, row, n_i) + 1);
                        Complex::new(re, -im)
                    };
                    blk[col_major_index(row, col, n_i)] = val;
                }
            }
        }
    }
}

#[test]
fn axpy_scale_and_add_into_algebraic_identities() {
    let (s, layout, graph) = periodic_test_system();
    let part = Arc::new(AtomPartition::new(&s, &layout, &graph, 1).unwrap());

    let mut a = BlockMatrix::<f64>::zeros(
        Arc::clone(&graph),
        Arc::clone(&layout),
        Arc::clone(&part),
        0,
        2,
    )
    .unwrap();
    let mut b = a.zeros_like();
    fill_general_f64(&mut a, 101);
    fill_general_f64(&mut b, 202);

    // 2.5 * (a + b) == 2.5 * a + 2.5 * b
    let mut sum = a.zeros_like();
    a.add_into(&b, &mut sum).unwrap();
    let lhs = sum.scale(2.5);
    let rhs = a.scale(2.5).axpy(2.5, &b).unwrap();
    for spin in [Spin::new(0), Spin::new(1)] {
        for (&x, &y) in lhs.spin_values(spin).iter().zip(rhs.spin_values(spin)) {
            assert!((x - y).abs() < 1e-14);
        }
    }

    // a + (-1) * a == 0
    let mut diff = a.clone();
    diff.axpy_mut(-1.0, &a).unwrap();
    for spin in [Spin::new(0), Spin::new(1)] {
        assert!(diff.spin_values(spin).iter().all(|&v| v == 0.0));
    }

    // Incompatible n_spin rejected.
    let single_spin = BlockMatrix::<f64>::zeros(graph, layout, part, 0, 1).unwrap();
    assert!(matches!(
        a.axpy(1.0, &single_spin),
        Err(BlocksError::IncompatibleMatrix { .. })
    ));
}

#[test]
fn ordered_inner_product_consistent_across_ranks_and_bitwise_repeatable() {
    let (s, layout, graph) = periodic_test_system();

    // Serial reference (P = 1, SelfComm).
    let part1 = Arc::new(AtomPartition::new(&s, &layout, &graph, 1).unwrap());
    let mut a1 = BlockMatrix::<f64>::zeros(
        Arc::clone(&graph),
        Arc::clone(&layout),
        Arc::clone(&part1),
        0,
        2,
    )
    .unwrap();
    let mut b1 = a1.zeros_like();
    fill_general_f64(&mut a1, 17);
    fill_general_f64(&mut b1, 29);

    let ref_s0 = a1.inner_product_spin(&b1, Spin::new(0), &SelfComm).unwrap();
    let ref_s1 = a1.inner_product_spin(&b1, Spin::new(1), &SelfComm).unwrap();
    let ref_total = a1.inner_product(&b1, &SelfComm).unwrap();
    assert_eq!(ref_total.to_bits(), (ref_s0 + ref_s1).to_bits());

    for p in 1..=5 {
        let part = Arc::new(AtomPartition::new(&s, &layout, &graph, p).unwrap());

        let run_once = || {
            SimComm::run(p, |comm| {
                let mut a = BlockMatrix::<f64>::zeros(
                    Arc::clone(&graph),
                    Arc::clone(&layout),
                    Arc::clone(&part),
                    comm.rank(),
                    2,
                )
                .unwrap();
                let mut b = a.zeros_like();
                fill_general_f64(&mut a, 17);
                fill_general_f64(&mut b, 29);

                let ip0 = a.inner_product_spin(&b, Spin::new(0), comm).unwrap();
                let ip1 = a.inner_product_spin(&b, Spin::new(1), comm).unwrap();
                let ip_all = a.inner_product(&b, comm).unwrap();
                assert_eq!(ip_all.to_bits(), (ip0 + ip1).to_bits());
                (ip0, ip1, ip_all)
            })
        };

        let first = run_once();
        let second = run_once();
        // Bitwise identical across repeated runs AND across all ranks of the same run.
        for r in 0..p {
            assert_eq!(first[r].0.to_bits(), first[0].0.to_bits());
            assert_eq!(first[r].1.to_bits(), first[0].1.to_bits());
            assert_eq!(first[r].2.to_bits(), first[0].2.to_bits());
            assert_eq!(first[r].0.to_bits(), second[r].0.to_bits());
            assert_eq!(first[r].1.to_bits(), second[r].1.to_bits());
            assert_eq!(first[r].2.to_bits(), second[r].2.to_bits());
        }
        // Agrees with serial reference within floating-point rounding.
        assert!(
            (first[0].0 - ref_s0).abs() < 1e-12,
            "P={p} spin0 diff = {}",
            (first[0].0 - ref_s0).abs()
        );
        assert!(
            (first[0].1 - ref_s1).abs() < 1e-12,
            "P={p} spin1 diff = {}",
            (first[0].1 - ref_s1).abs()
        );
        assert!(
            (first[0].2 - ref_total).abs() < 1e-12,
            "P={p} total diff = {}",
            (first[0].2 - ref_total).abs()
        );
    }
}

#[test]
fn hermiticity_check_real_and_complex_across_p1_to_5() {
    let (s, layout, graph) = periodic_test_system();

    for p in 1..=5 {
        let part = Arc::new(AtomPartition::new(&s, &layout, &graph, p).unwrap());

        // Real Hermitian passes with 0.0 residual on all ranks.
        let reports = SimComm::run(p, |comm| {
            let mut m = BlockMatrix::<f64>::zeros(
                Arc::clone(&graph),
                Arc::clone(&layout),
                Arc::clone(&part),
                comm.rank(),
                2,
            )
            .unwrap();
            fill_hermitian_f64(&mut m, 77);
            m.check_hermitian(comm, 0.0).unwrap()
        });
        let worst = reports[0].worst;
        for rep in &reports {
            assert_eq!(rep.max_abs_error, 0.0);
            // Every residual ties at exactly 0.0, so this asserts rank agreement of the reported
            // location within one run; which tie the location belongs to is pinned separately by
            // `hermiticity_tie_break_location_is_pinned_at_p1_to_5`.
            assert_eq!(
                rep.worst, worst,
                "P={p}: worst location differs across ranks"
            );
        }

        // Complex Hermitian passes with 0.0 residual on all ranks.
        let c_reports = SimComm::run(p, |comm| {
            let mut m = BlockMatrix::<Complex<f64>>::zeros(
                Arc::clone(&graph),
                Arc::clone(&layout),
                Arc::clone(&part),
                comm.rank(),
                1,
            )
            .unwrap();
            fill_hermitian_c64(&mut m, 99);
            m.check_hermitian(comm, 0.0).unwrap()
        });
        let c_worst = c_reports[0].worst;
        for rep in &c_reports {
            assert_eq!(rep.max_abs_error, 0.0);
            assert_eq!(
                rep.worst, c_worst,
                "P={p}: worst location differs across ranks"
            );
        }
    }
}

/// The location [`BlockMatrix::hermiticity_report`] documents for a total tie, derived here from the
/// visiting order written on that method and not from its implementation: `Some` when `rank`
/// measures anything, and then the first measurement in that order, at the block's first element
/// (`spin 0`, `row_orb 0`, `col_orb 0`).
fn first_tied_measurement(
    m: &BlockMatrix<f64>,
    graph: &PairGraph,
    part: &AtomPartition,
    rank: usize,
    p_size: usize,
) -> Option<HermiticityViolation> {
    let located = |p: PairId| HermiticityViolation {
        spin: Spin::new(0),
        pair: p,
        row_orb: 0,
        col_orb: 0,
    };
    // Same-rank transpose pairs first, in increasing `PairId` (= increasing local index).
    for &p in m.local_pairs() {
        if part.owner(graph.pair_col(p)) == rank && p <= graph.pair_transpose(p) {
            return Some(located(p));
        }
    }
    // Then the received pairs: increasing source rank, and per source increasing `PairId` of the
    // received partner block `p^T` (the sort key, not the measured `q`).
    for src in 0..p_size {
        if src == rank {
            continue;
        }
        let mut received: Vec<(PairId, PairId)> = m
            .local_pairs()
            .iter()
            .filter(|&&q| part.owner(graph.pair_col(q)) == src)
            .map(|&q| (graph.pair_transpose(q), q))
            .filter(|&(p, q)| q <= p)
            .collect();
        received.sort_unstable();
        if let Some(&(_, q)) = received.first() {
            return Some(located(q));
        }
    }
    None
}

#[test]
fn hermiticity_tie_break_location_is_pinned_at_p1_to_5() {
    let (s, layout, graph) = periodic_test_system();

    for p in 1..=5 {
        let part = Arc::new(AtomPartition::new(&s, &layout, &graph, p).unwrap());
        // A zero matrix ties every residual at exactly 0.0, so the reported location is the first
        // measurement in the documented visiting order: same-rank pairs in increasing `PairId`,
        // then per source rank the smallest received partner `p^T`, folded across ranks with a
        // strict `>`, which keeps the lowest rank that measured anything.
        let results = SimComm::run(p, |comm| {
            let m = BlockMatrix::<f64>::zeros(
                Arc::clone(&graph),
                Arc::clone(&layout),
                Arc::clone(&part),
                comm.rank(),
                1,
            )
            .unwrap();
            let report = m.hermiticity_report(comm).unwrap();
            let predicted = first_tied_measurement(&m, &graph, &part, comm.rank(), p);
            (report, predicted)
        });
        let expected = results
            .iter()
            .filter_map(|(_, predicted)| *predicted)
            .next()
            .expect("the fixture has pairs to measure");
        for (rep, _) in &results {
            assert_eq!(rep.max_abs_error, 0.0);
            assert_eq!(rep.worst, Some(expected), "P={p}: tie-break location");
        }
    }

    // A tie is decided by the visiting order, not by the smaller `PairId`: within one source the
    // cross-rank pairs are measured in increasing `PairId` of the *received partner block* `p^T`,
    // which for this fixture runs against the reported `q`. Tie the first measurement of that order
    // with a later one whose `q` is smaller and check that the first visited one still wins.
    let part = Arc::new(AtomPartition::new(&s, &layout, &graph, 2).unwrap());
    let rank0 = BlockMatrix::<f64>::zeros(
        Arc::clone(&graph),
        Arc::clone(&layout),
        Arc::clone(&part),
        0,
        1,
    )
    .unwrap();
    let mut order: Vec<(usize, PairId, PairId)> = rank0
        .local_pairs()
        .iter()
        .copied()
        .filter(|&q| part.owner(graph.pair_col(q)) != 0)
        .map(|q| (part.owner(graph.pair_col(q)), graph.pair_transpose(q), q))
        .filter(|&(_, p, q)| q <= p)
        .collect();
    order.sort_unstable();
    let expected_pair = order
        .first()
        .map(|&(_, _, pair)| pair)
        .expect("rank 0 measures cross-rank pairs at P = 2");
    let other_pair = order
        .iter()
        .skip(1)
        .map(|&(_, _, pair)| pair)
        .filter(|&pair| pair < expected_pair)
        .min()
        .expect("the per-source order runs against the reported `PairId`");

    let delta = 1.25e-5;
    let results = SimComm::run(2, |comm| {
        let mut m = BlockMatrix::<f64>::zeros(
            Arc::clone(&graph),
            Arc::clone(&layout),
            Arc::clone(&part),
            comm.rank(),
            1,
        )
        .unwrap();
        for pair in [expected_pair, other_pair] {
            // Only rank 0 measures these two pairs; the other rank holds their transposes.
            if let Some(blk) = m.block_mut(Spin::new(0), pair) {
                blk[0] = delta;
            }
        }
        m.hermiticity_report(comm).unwrap()
    });
    for rep in &results {
        assert_eq!(rep.max_abs_error, delta);
        assert_eq!(
            rep.worst,
            Some(HermiticityViolation {
                spin: Spin::new(0),
                pair: expected_pair,
                row_orb: 0,
                col_orb: 0,
            }),
            "the tie is broken by the received partner `PairId`, not by the reported pair"
        );
    }
}

#[test]
fn hermiticity_check_detects_cross_rank_and_same_rank_perturbations_and_nan() {
    let (s, layout, graph) = periodic_test_system();
    // Pick a cross-atom pair (0, 2, n) that lives on different ranks for P = 3..5.
    let target_pair = graph
        .row_pairs(AtomId::new(0))
        .find(|&pid| graph.pair_col(pid) == AtomId::new(2))
        .expect("atom 0 and atom 2 interact in periodic_test_system");
    let delta = 1.25e-5;

    // The check compares each transpose pair once, in the canonical orientation `pair <= pair^T`:
    // if `target_pair` is canonical the perturbed entry (row 2, col 1) is reported as-is, otherwise
    // the transpose orientation reports the mirrored entry (row 1, col 2).
    let target_transpose = graph.pair_transpose(target_pair);
    let (canonical_pair, expected_row, expected_col) = if target_pair < target_transpose {
        (target_pair, 2, 1)
    } else {
        (target_transpose, 1, 2)
    };

    for p in 1..=5 {
        let part = Arc::new(AtomPartition::new(&s, &layout, &graph, p).unwrap());

        let results = SimComm::run(p, |comm| {
            let mut m = BlockMatrix::<f64>::zeros(
                Arc::clone(&graph),
                Arc::clone(&layout),
                Arc::clone(&part),
                comm.rank(),
                2,
            )
            .unwrap();
            fill_hermitian_f64(&mut m, 55);
            if let Some(blk) = m.block_mut(Spin::new(1), target_pair) {
                blk[col_major_index(2, 1, 4)] += delta;
            }
            m.check_hermitian(comm, 1e-12)
        });

        for res in results {
            match res {
                Err(BlocksError::NonHermitian {
                    max_abs_error,
                    spin,
                    pair,
                    row_orb,
                    col_orb,
                    ..
                }) => {
                    assert!((max_abs_error - delta).abs() < 1e-14);
                    assert_eq!(spin, Spin::new(1));
                    assert_eq!(pair, canonical_pair, "P={p}");
                    assert_eq!((row_orb, col_orb), (expected_row, expected_col), "P={p}");
                }
                other => panic!("expected NonHermitian for P={p}, got {other:?}"),
            }
        }
    }

    // NaN must always fail `check_hermitian`, and reports itself as NaN rather than as a
    // comparison against `tol`.
    let part = Arc::new(AtomPartition::new(&s, &layout, &graph, 3).unwrap());
    let nan_results = SimComm::run(3, |comm| {
        let mut m = BlockMatrix::<f64>::zeros(
            Arc::clone(&graph),
            Arc::clone(&layout),
            Arc::clone(&part),
            comm.rank(),
            1,
        )
        .unwrap();
        fill_hermitian_f64(&mut m, 55);
        let self0 = graph.self_pair(AtomId::new(0));
        if let Some(blk) = m.block_mut(Spin::new(0), self0) {
            blk[0] = f64::NAN;
        }
        m.check_hermitian(comm, 1.0)
    });
    for res in nan_results {
        match res {
            Err(BlocksError::NonHermitianNaN { tol, pair, .. }) => {
                assert_eq!(tol, 1.0);
                assert_eq!(pair, graph.self_pair(AtomId::new(0)));
            }
            other => panic!("expected NonHermitianNaN, got {other:?}"),
        }
    }
}

#[test]
fn empty_structure_handles_all_operations_cleanly() {
    let lattice = [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]];
    let s = Structure::new(lattice, vec![], vec![], vec![]).unwrap();
    let layout = Arc::new(OrbitalLayout::from_counts(vec![]));
    let graph = Arc::new(PairGraph::from_atom_cutoffs(&s, &[]).unwrap());
    let part = Arc::new(AtomPartition::new(&s, &layout, &graph, 3).unwrap());

    let out = SimComm::run(3, |comm| {
        let m = BlockMatrix::<f64>::zeros(
            Arc::clone(&graph),
            Arc::clone(&layout),
            Arc::clone(&part),
            comm.rank(),
            1,
        )
        .unwrap();
        let ip = m.inner_product(&m, comm).unwrap();
        let rep = m.check_hermitian(comm, 0.0).unwrap();
        (ip, rep)
    });
    for (ip, rep) in out {
        assert_eq!(ip, 0.0);
        assert_eq!(rep.max_abs_error, 0.0);
        assert!(rep.worst.is_none());
    }
}

#[test]
fn block_offset_and_shape_match_packed_layout() {
    let lattice = [[20.0, 0.0, 0.0], [0.0, 20.0, 0.0], [0.0, 0.0, 20.0]];
    let s = Structure::new(
        lattice,
        vec![[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
        vec![SpeciesId::new(0); 2],
        vec![[1.0, 1.0]; 2],
    )
    .unwrap();
    let layout = Arc::new(OrbitalLayout::from_counts(vec![3, 2]));
    let graph = Arc::new(PairGraph::from_atom_cutoffs(&s, &[2.0, 2.0]).unwrap());
    let part = Arc::new(AtomPartition::new(&s, &layout, &graph, 1).unwrap());
    let mat = BlockMatrix::<f64>::zeros(Arc::clone(&graph), layout, part, 0, 1).unwrap();

    // Row 0: (0,0) = 3x3 (9), (0,1) = 3x2 (6); Row 1: (1,0) = 2x3 (6), (1,1) = 2x2 (4) -> 25 total.
    assert_eq!(mat.local_len(), 25);
    let p00 = graph
        .find_pair(AtomId::new(0), AtomId::new(0), Cell::new([0, 0, 0]))
        .unwrap();
    let p01 = graph
        .find_pair(AtomId::new(0), AtomId::new(1), Cell::new([0, 0, 0]))
        .unwrap();
    let p10 = graph
        .find_pair(AtomId::new(1), AtomId::new(0), Cell::new([0, 0, 0]))
        .unwrap();
    let p11 = graph
        .find_pair(AtomId::new(1), AtomId::new(1), Cell::new([0, 0, 0]))
        .unwrap();
    assert_eq!(mat.block_offset(p00), Some(0));
    assert_eq!(mat.block_offset(p01), Some(9));
    assert_eq!(mat.block_offset(p10), Some(15));
    assert_eq!(mat.block_offset(p11), Some(21));
    assert_eq!(mat.block_shape(p01), (3, 2));
    assert_eq!(mat.block_shape(p10), (2, 3));
}

#[test]
fn local_pair_layout_is_strictly_increasing_and_offsets_are_prefix_sums() {
    let (s, layout, graph) = periodic_test_system();
    for p in 1..=5 {
        let part = Arc::new(AtomPartition::new(&s, &layout, &graph, p).unwrap());
        for rank in 0..p {
            let m = BlockMatrix::<f64>::zeros(
                Arc::clone(&graph),
                Arc::clone(&layout),
                Arc::clone(&part),
                rank,
                1,
            )
            .unwrap();

            // The packed order must be strictly increasing in `PairId`: `local_pair_index` uses a
            // binary search over it.
            assert!(
                m.local_pairs().windows(2).all(|w| w[0] < w[1]),
                "local_pairs not strictly increasing on rank {rank} of P={p}"
            );
            for (idx, &pid) in m.local_pairs().iter().enumerate() {
                assert_eq!(m.local_pair_index(pid), Some(idx));
                assert_eq!(m.block_offset(pid), Some(m.local_block_offset(idx)));
            }

            // Offsets are the exclusive prefix sum of the block lengths, so the last offset is the
            // buffer length and `local_idx == n_local_pairs()` is the exclusive end offset.
            let mut prefix = 0usize;
            assert_eq!(m.local_block_offset(0), 0);
            for idx in 0..m.n_local_pairs() {
                let (n_i, n_j) = m.block_shape(m.local_pairs()[idx]);
                assert_eq!(m.local_block(Spin::new(0), idx).len(), n_i * n_j);
                prefix += n_i * n_j;
                assert_eq!(m.local_block_offset(idx + 1), prefix);
            }
            assert_eq!(prefix, m.local_len());
            assert_eq!(m.local_block_offset(m.n_local_pairs()), m.local_len());
            assert_eq!(m.spin_values(Spin::new(0)).len(), m.local_len());
        }
    }
}

#[test]
fn intra_rank_accumulation_order_is_pinned_bitwise() {
    // At P = 1 the whole sum is the rank-local accumulator, so the documented order (increasing
    // `PairId`, then column-major within the block) can be pinned bit for bit against an
    // independently reconstructed term sequence.
    let (s, layout, graph) = periodic_test_system();
    let part = Arc::new(AtomPartition::new(&s, &layout, &graph, 1).unwrap());
    let mut a = BlockMatrix::<f64>::zeros(
        Arc::clone(&graph),
        Arc::clone(&layout),
        Arc::clone(&part),
        0,
        2,
    )
    .unwrap();
    let mut b = a.zeros_like();
    fill_general_f64(&mut a, 7);
    fill_general_f64(&mut b, 11);

    for spin in [Spin::new(0), Spin::new(1)] {
        let mut terms: Vec<(usize, usize, f64)> = Vec::new();
        for local_idx in 0..a.n_local_pairs() {
            let pid = a.local_pairs()[local_idx];
            let (n_i, n_j) = a.block_shape(pid);
            let lhs = a.local_block(spin, local_idx);
            let rhs = b.local_block(spin, local_idx);
            for col in 0..n_j {
                for row in 0..n_i {
                    let k = col_major_index(row, col, n_i);
                    terms.push((pid.index(), k, lhs[k].conj().mul(rhs[k])));
                }
            }
        }
        terms.sort_by_key(|&(pid, k, _)| (pid, k));
        let mut expected = 0.0f64;
        for &(_, _, term) in &terms {
            expected += term;
        }
        assert_eq!(
            a.inner_product_spin(&b, spin, &SelfComm).unwrap().to_bits(),
            expected.to_bits(),
            "spin {} accumulation order drifted from the documented order",
            spin.index()
        );
    }
}

#[test]
fn complex_inner_product_matches_ordered_definition_across_ranks() {
    let (s, layout, graph) = periodic_test_system();

    // Serial reference and documented-order pin at P = 1.
    let part1 = Arc::new(AtomPartition::new(&s, &layout, &graph, 1).unwrap());
    let mut a1 = BlockMatrix::<Complex<f64>>::zeros(
        Arc::clone(&graph),
        Arc::clone(&layout),
        Arc::clone(&part1),
        0,
        2,
    )
    .unwrap();
    let mut b1 = a1.zeros_like();
    fill_general_c64(&mut a1, 19);
    fill_general_c64(&mut b1, 23);

    for spin in [Spin::new(0), Spin::new(1)] {
        let mut expected = Complex::new(0.0, 0.0);
        for local_idx in 0..a1.n_local_pairs() {
            let lhs = a1.local_block(spin, local_idx);
            let rhs = b1.local_block(spin, local_idx);
            for (&x, &y) in lhs.iter().zip(rhs) {
                expected += x.conj() * y;
            }
        }
        assert_eq!(
            c_bits(a1.inner_product_spin(&b1, spin, &SelfComm).unwrap()),
            c_bits(expected)
        );
    }
    let ref_ip0 = a1.inner_product_spin(&b1, Spin::new(0), &SelfComm).unwrap();
    let ref_ip1 = a1.inner_product_spin(&b1, Spin::new(1), &SelfComm).unwrap();
    let ref_total = a1.inner_product(&b1, &SelfComm).unwrap();
    assert_eq!(c_bits(ref_total), c_bits(ref_ip0 + ref_ip1));

    for p in 2..=4 {
        let part = Arc::new(AtomPartition::new(&s, &layout, &graph, p).unwrap());
        let out = SimComm::run(p, |comm| {
            let mut a = BlockMatrix::<Complex<f64>>::zeros(
                Arc::clone(&graph),
                Arc::clone(&layout),
                Arc::clone(&part),
                comm.rank(),
                2,
            )
            .unwrap();
            let mut b = a.zeros_like();
            fill_general_c64(&mut a, 19);
            fill_general_c64(&mut b, 23);
            let ip0 = a.inner_product_spin(&b, Spin::new(0), comm).unwrap();
            let ip1 = a.inner_product_spin(&b, Spin::new(1), comm).unwrap();
            let total = a.inner_product(&b, comm).unwrap();
            assert_eq!(c_bits(total), c_bits(ip0 + ip1));
            (ip0, ip1, total)
        });
        for (ip0, ip1, total) in &out {
            assert_eq!(c_bits(*ip0), c_bits(out[0].0));
            assert_eq!(c_bits(*ip1), c_bits(out[0].1));
            assert_eq!(c_bits(*total), c_bits(out[0].2));
            assert!((*ip0 - ref_ip0).norm() < 1e-12);
            assert!((*ip1 - ref_ip1).norm() < 1e-12);
            assert!((*total - ref_total).norm() < 1e-12);
        }
    }
}

#[test]
fn zero_mut_scale_mut_and_compatibility_classes() {
    let (s, layout, graph) = periodic_test_system();
    let part1 = Arc::new(AtomPartition::new(&s, &layout, &graph, 1).unwrap());
    let mut a = BlockMatrix::<f64>::zeros(
        Arc::clone(&graph),
        Arc::clone(&layout),
        Arc::clone(&part1),
        0,
        2,
    )
    .unwrap();
    fill_general_f64(&mut a, 31);

    // `scale_mut` multiplies in place; `scale` returns the same values without touching `a`.
    let mut scaled = a.clone();
    scaled.scale_mut(-3.0);
    for spin in [Spin::new(0), Spin::new(1)] {
        for (&x, &y) in a.spin_values(spin).iter().zip(scaled.spin_values(spin)) {
            assert_eq!((-3.0 * x).to_bits(), y.to_bits());
        }
    }
    assert_eq!(a.scale(-3.0), scaled);

    // `zero_mut` clears every spin channel.
    let mut zeroed = scaled.clone();
    zeroed.zero_mut();
    assert_eq!(zeroed, a.zeros_like());
    assert!((0..2).all(|s| zeroed.spin_values(Spin::new(s)).iter().all(|&v| v == 0.0)));

    // Compatibility: identical objects are compatible; each differing class is not, and reports
    // its own diagnostic.
    assert!(a.is_compatible(&a.clone()));

    let other_rank = BlockMatrix::<f64>::zeros(
        Arc::clone(&graph),
        Arc::clone(&layout),
        Arc::new(AtomPartition::new(&s, &layout, &graph, 2).unwrap()),
        1,
        2,
    )
    .unwrap();
    assert!(!a.is_compatible(&other_rank));
    assert!(matches!(
        a.axpy(1.0, &other_rank),
        Err(BlocksError::IncompatibleMatrix { detail }) if detail.contains("rank")
    ));

    let other_partition = BlockMatrix::<f64>::zeros(
        Arc::clone(&graph),
        Arc::clone(&layout),
        Arc::new(AtomPartition::new(&s, &layout, &graph, 2).unwrap()),
        0,
        2,
    )
    .unwrap();
    assert!(!a.is_compatible(&other_partition));
    assert!(matches!(
        a.axpy(1.0, &other_partition),
        Err(BlocksError::IncompatibleMatrix { detail }) if detail.contains("AtomPartition")
    ));

    let other_layout = Arc::new(OrbitalLayout::from_counts(vec![4, 2, 3]));
    let other_layout_mat =
        BlockMatrix::<f64>::zeros(Arc::clone(&graph), other_layout, Arc::clone(&part1), 0, 2)
            .unwrap();
    assert!(!a.is_compatible(&other_layout_mat));
    assert!(matches!(
        a.axpy(1.0, &other_layout_mat),
        Err(BlocksError::IncompatibleMatrix { detail }) if detail.contains("OrbitalLayout")
    ));

    let other_graph = Arc::new(PairGraph::from_atom_cutoffs(&s, &[2.5, 2.5, 2.5]).unwrap());
    let other_graph_mat =
        BlockMatrix::<f64>::zeros(other_graph, Arc::clone(&layout), Arc::clone(&part1), 0, 2)
            .unwrap();
    assert!(!a.is_compatible(&other_graph_mat));
    assert!(matches!(
        a.add_into(&other_graph_mat, &mut a.clone()),
        Err(BlocksError::IncompatibleMatrix { detail }) if detail.contains("PairGraph")
    ));

    // `n_spin` mismatch, for both `axpy` and `add_into`.
    let single_spin = BlockMatrix::<f64>::zeros(
        Arc::clone(&graph),
        Arc::clone(&layout),
        Arc::clone(&part1),
        0,
        1,
    )
    .unwrap();
    assert!(matches!(
        a.axpy_mut(1.0, &single_spin),
        Err(BlocksError::IncompatibleMatrix { detail }) if detail.contains("n_spin")
    ));
    assert!(matches!(
        a.add_into(&single_spin, &mut a.clone()),
        Err(BlocksError::IncompatibleMatrix { detail }) if detail.contains("n_spin")
    ));
}

#[test]
fn constructor_and_check_error_paths() {
    let (s, layout, graph) = periodic_test_system();
    let part1 = Arc::new(AtomPartition::new(&s, &layout, &graph, 1).unwrap());

    // Invalid spin count.
    assert!(matches!(
        BlockMatrix::<f64>::zeros(
            Arc::clone(&graph),
            Arc::clone(&layout),
            Arc::clone(&part1),
            0,
            3
        ),
        Err(BlocksError::InvalidSpinCount { n_spin: 3 })
    ));
    assert!(matches!(
        BlockMatrix::<f64>::zeros(
            Arc::clone(&graph),
            Arc::clone(&layout),
            Arc::clone(&part1),
            0,
            0
        ),
        Err(BlocksError::InvalidSpinCount { n_spin: 0 })
    ));

    // Rank out of range for the partition.
    assert!(matches!(
        BlockMatrix::<f64>::zeros(
            Arc::clone(&graph),
            Arc::clone(&layout),
            Arc::clone(&part1),
            1,
            1
        ),
        Err(BlocksError::RankOutOfRange {
            rank: 1,
            n_ranks: 1
        })
    ));

    // Structure objects that disagree on the atom count.
    let mismatched_layout = Arc::new(OrbitalLayout::from_counts(vec![4, 1, 3, 2]));
    assert!(matches!(
        BlockMatrix::<f64>::zeros(
            Arc::clone(&graph),
            mismatched_layout,
            Arc::clone(&part1),
            0,
            1
        ),
        Err(BlocksError::ObjectMismatch { .. })
    ));

    let m = BlockMatrix::<f64>::zeros(
        Arc::clone(&graph),
        Arc::clone(&layout),
        Arc::clone(&part1),
        0,
        1,
    )
    .unwrap();

    // Invalid tolerances.
    for tol in [-1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(matches!(
            m.check_hermitian(&SelfComm, tol),
            Err(BlocksError::InvalidTolerance { .. })
        ));
    }

    // Spin index out of range on the ordering API.
    assert!(matches!(
        m.inner_product_spin(&m, Spin::new(1), &SelfComm),
        Err(BlocksError::SpinOutOfRange { n_spin: 1, .. })
    ));

    // Communicator mismatches: a P = 1 matrix used with a two-rank communicator, and a matrix
    // built for rank 1 driven by comm rank 0.
    let part2 = Arc::new(AtomPartition::new(&s, &layout, &graph, 2).unwrap());
    let out = SimComm::run(2, |comm| {
        let serial = BlockMatrix::<f64>::zeros(
            Arc::clone(&graph),
            Arc::clone(&layout),
            Arc::clone(&part1),
            0,
            1,
        )
        .unwrap();
        let size_err = serial.inner_product(&serial, comm).unwrap_err();

        let rank1 = BlockMatrix::<f64>::zeros(
            Arc::clone(&graph),
            Arc::clone(&layout),
            Arc::clone(&part2),
            1,
            1,
        )
        .unwrap();
        let rank_err = if comm.rank() == 1 {
            None
        } else {
            Some(rank1.export_sparse(comm).unwrap_err())
        };
        (size_err, rank_err)
    });
    for (size_err, rank_err) in out {
        assert!(matches!(size_err, BlocksError::CommMismatch { .. }));
        if let Some(err) = rank_err {
            assert!(matches!(err, BlocksError::CommMismatch { .. }));
        }
    }
}
