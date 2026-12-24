use sphaira_comm::{AtomId, Comm, KIndex, SimComm, SpeciesId, Spin};

use super::*;

fn sample_structure(n: usize) -> Structure {
    let lattice = [[20.0, 0.0, 0.0], [0.0, 20.0, 0.0], [0.0, 0.0, 20.0]];
    let positions: Vec<[f64; 3]> = (0..n)
        .map(|i| {
            let f = i as f64;
            [(f * 3.1) % 19.0, (f * 5.7) % 19.0, (f * 2.3) % 19.0]
        })
        .collect();
    Structure::new(
        lattice,
        positions,
        vec![SpeciesId::new(0); n],
        vec![[1.0, 1.0]; n],
    )
    .unwrap()
}

fn assert_atom_partition_invariants(part: &AtomPartition) {
    let n_atoms = part.n_atoms();
    let n_ranks = part.n_ranks();

    let mut seen = vec![false; n_atoms];
    let mut sfc_cursor = 0usize;

    for r in 0..n_ranks {
        let local = part.local_atoms(r);
        // Strictly increasing AtomId order inside each rank.
        for w in local.windows(2) {
            assert!(w[0] < w[1]);
        }
        for &a in local {
            assert_eq!(part.owner(a), r);
            assert!(!seen[a.index()], "atom {:?} assigned twice", a);
            seen[a.index()] = true;
        }

        // Contiguous range along the SFC order matching the owned set.
        let range = part.sfc_range(r);
        assert_eq!(range.start, sfc_cursor);
        sfc_cursor = range.end;
        let mut from_sfc = part.sfc_order()[range].to_vec();
        from_sfc.sort_unstable();
        assert_eq!(from_sfc, local);
    }

    assert_eq!(sfc_cursor, n_atoms);
    assert!(seen.into_iter().all(|v| v));
}

#[test]
fn atom_partition_invariants_across_ranks_including_empty_ranks() {
    let s = sample_structure(3);
    let layout = OrbitalLayout::from_counts(vec![4, 9, 1]);
    let graph = PairGraph::from_atom_cutoffs(&s, &[4.0, 5.0, 3.0]).unwrap();

    for p in [1, 2, 3, 4, 5] {
        let parts = SimComm::run(p, |comm| {
            let part = AtomPartition::new(&s, &layout, &graph, comm.size()).unwrap();
            let my_count = part.local_atoms(comm.rank()).len();
            let mut sum = [0usize];
            comm.allreduce_ordered(&[my_count], &mut sum);
            assert_eq!(sum[0], s.n_atoms());
            part
        });
        for part in &parts {
            assert_atom_partition_invariants(part);
            assert_eq!(part, &parts[0]);
        }
        if p > s.n_atoms() {
            let empty_ranks = (0..p)
                .filter(|&r| parts[0].local_atoms(r).is_empty())
                .count();
            assert_eq!(empty_ranks, p - s.n_atoms());
        }
    }
}

#[test]
fn atom_partition_balances_by_orbital_pair_cost() {
    // 6 atoms along x; atom 0 has a heavy orbital count so naive 2-atoms-per-rank would
    // badly overload rank 0.
    let lattice = [[60.0, 0.0, 0.0], [0.0, 20.0, 0.0], [0.0, 0.0, 20.0]];
    let positions: Vec<[f64; 3]> = (0..6).map(|i| [1.0 + (i as f64) * 5.0, 1.0, 1.0]).collect();
    let s = Structure::new(
        lattice,
        positions,
        vec![SpeciesId::new(0); 6],
        vec![[1.0, 1.0]; 6],
    )
    .unwrap();
    let layout = OrbitalLayout::from_counts(vec![12, 4, 4, 4, 4, 4]);
    let graph = PairGraph::from_atom_cutoffs(&s, &[1.0; 6]).unwrap(); // self-pairs only: costs [144, 16, 16, 16, 16, 16]

    let part = AtomPartition::new(&s, &layout, &graph, 3).unwrap();
    assert_atom_partition_invariants(&part);
    // Optimal minimax cap is 144 (rank 0 gets only atom 0 with cost 144; ranks 1..2 share the rest).
    let max_cost = (0..3).map(|r| part.rank_cost(r)).max().unwrap();
    assert_eq!(max_cost, 144);
    assert_eq!(
        part.local_atoms(part.owner(AtomId::new(0))),
        &[AtomId::new(0)]
    );
}

#[test]
fn atom_partition_handles_empty_structure_and_zero_orbitals() {
    let lattice = [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]];
    let empty = Structure::new(lattice, vec![], vec![], vec![]).unwrap();
    let layout = OrbitalLayout::from_counts(vec![]);
    let graph = PairGraph::from_atom_cutoffs(&empty, &[]).unwrap();
    let part = AtomPartition::new(&empty, &layout, &graph, 3).unwrap();
    assert_atom_partition_invariants(&part);

    let s = sample_structure(3);
    let zero_layout = OrbitalLayout::from_counts(vec![0, 0, 0]);
    let g = PairGraph::from_atom_cutoffs(&s, &[2.0; 3]).unwrap();
    let part_zero = AtomPartition::new(&s, &zero_layout, &g, 2).unwrap();
    assert_atom_partition_invariants(&part_zero);
    assert_eq!(part_zero.rank_cost(0), 0);
    assert_eq!(part_zero.rank_cost(1), 0);
}

#[test]
fn ktask_partition_round_robin_keeps_spins_together() {
    for n_spin in [1usize, 2usize] {
        for p in [1usize, 2, 3, 5] {
            let n_k = 4usize;
            let parts = SimComm::run(p, |comm| {
                let part = KTaskPartition::new(n_k, n_spin, comm.size()).unwrap();
                let my_tasks = part.local_tasks(comm.rank()).len();
                let mut total = [0usize];
                comm.allreduce_ordered(&[my_tasks], &mut total);
                assert_eq!(total[0], n_k * n_spin);
                part
            });
            let part = &parts[0];
            assert_eq!(part.n_tasks(), n_k * n_spin);

            let mut seen_tasks = vec![false; n_k * n_spin];
            for r in 0..p {
                for &t in part.local_tasks(r) {
                    assert_eq!(part.owner(t), r);
                    assert!(!seen_tasks[t.index()]);
                    seen_tasks[t.index()] = true;
                }
            }
            assert!(seen_tasks.into_iter().all(|v| v));

            for ik in 0..n_k {
                let k = KIndex::new(ik);
                let owner = part.k_owner(k);
                assert_eq!(owner, ik % p);
                for s in 0..n_spin {
                    let spin = Spin::new(s);
                    let task = part.task_of(k, spin);
                    assert_eq!(part.decode_task(task), (k, spin));
                    assert_eq!(part.owner(task), owner);
                }
            }
        }
    }

    assert!(matches!(
        KTaskPartition::new(4, 0, 2),
        Err(StructureError::InvalidSpinCount { n_spin: 0 })
    ));
    assert!(matches!(
        KTaskPartition::new(4, 3, 2),
        Err(StructureError::InvalidSpinCount { n_spin: 3 })
    ));
    assert!(matches!(
        KTaskPartition::new(4, 1, 0),
        Err(StructureError::ZeroRanks)
    ));
}

#[test]
fn ktask_partition_from_k_owners_supports_arbitrary_assignments_and_empty_ranks() {
    // Contiguous and skewed assignments over 5 ranks with 6 k points (rank 3 empty).
    let owners = vec![0, 0, 2, 4, 1, 2];
    let part = KTaskPartition::from_k_owners(owners.clone(), 2, 5).unwrap();
    assert_eq!(part.n_k(), 6);
    assert_eq!(part.n_spin(), 2);
    assert_eq!(part.n_ranks(), 5);
    assert_eq!(part.n_tasks(), 12);
    assert_eq!(part.local_k_points(0), &[KIndex::new(0), KIndex::new(1)]);
    assert_eq!(part.local_k_points(1), &[KIndex::new(4)]);
    assert_eq!(part.local_k_points(2), &[KIndex::new(2), KIndex::new(5)]);
    assert!(part.local_k_points(3).is_empty());
    assert!(part.local_tasks(3).is_empty());
    assert_eq!(part.local_k_points(4), &[KIndex::new(3)]);
    for (ik, &expected) in owners.iter().enumerate() {
        let k = KIndex::new(ik);
        assert_eq!(part.k_owner(k), expected);
        assert_eq!(part.owner(part.task_of(k, Spin::new(0))), expected);
        assert_eq!(part.owner(part.task_of(k, Spin::new(1))), expected);
    }

    assert!(matches!(
        KTaskPartition::from_k_owners(vec![0, 3], 1, 3),
        Err(StructureError::RankOutOfRange {
            rank: 3,
            n_ranks: 3
        })
    ));
}

#[test]
fn morton_key_preserves_octant_ordering() {
    // Points in octant (0,0,0) have smaller Morton keys than points in octant (1,1,1).
    let k0 = morton_key_3d([0.1, 0.1, 0.1]);
    let k1 = morton_key_3d([0.9, 0.9, 0.9]);
    assert!(k0 < k1);
    // Wrapping negative fractional coordinates folds cleanly into [0, 1).
    assert_eq!(
        morton_key_3d([-0.25, 0.5, 1.25]),
        morton_key_3d([0.75, 0.5, 0.25])
    );
}
