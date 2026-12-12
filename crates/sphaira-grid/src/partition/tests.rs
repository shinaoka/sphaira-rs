use super::*;

#[test]
fn every_grid_point_has_exactly_one_owner_for_many_rank_counts_and_grids() {
    let grids = [[1, 1, 1], [2, 3, 4], [3, 2, 5], [7, 5, 3], [8, 6, 4]];
    let rank_counts = [1, 2, 3, 4, 5, 6, 9, 12];
    for divisions in grids {
        for p in rank_counts {
            let part = GridPartition::new(divisions, p).unwrap();
            assert_eq!(part.n_ranks(), p);
            let mut counts = vec![0usize; part.n_points()];
            let mut sum_local = 0usize;
            for r in 0..p {
                sum_local += part.local_len(r);
                for (local_idx, g) in part.local_indices(r).enumerate() {
                    assert_eq!(part.owner(g), r);
                    assert_eq!(part.local_offset_of(r, g), Some(local_idx));
                    assert_eq!(part.global_index_of_local(r, local_idx), g);
                    counts[g.index()] += 1;
                }
            }
            assert_eq!(sum_local, part.n_points());
            assert!(
                counts.iter().all(|&c| c == 1),
                "divisions={divisions:?}, P={p}: counts={counts:?}"
            );
        }
    }
}

#[test]
fn empty_ranks_handled_for_small_grids_and_2d_process_grids() {
    // Grid [2, 2, 3] with P = 5 (process grid [5, 1]): 3 ranks are empty.
    let p5 = GridPartition::new([2, 2, 3], 5).unwrap();
    assert_eq!(p5.process_grid(), [5, 1]);
    let empty_count = (0..5).filter(|&r| p5.local_len(r) == 0).count();
    assert_eq!(empty_count, 3);
    for r in 0..5 {
        if p5.local_len(r) == 0 {
            assert_eq!(p5.local_indices(r).count(), 0);
            assert_eq!(p5.local_offset(r, [0, 0, 0]), None);
        }
    }

    // Explicit 2D process grid [3, 4] on a [2, 2, 2] grid: both axes have empty slices.
    let p2d = GridPartition::with_process_grid([2, 2, 2], [3, 4]).unwrap();
    assert_eq!(p2d.n_ranks(), 12);
    let non_empty: usize = (0..12).filter(|&r| p2d.local_len(r) > 0).count();
    assert_eq!(non_empty, 4);
    let total: usize = (0..12).map(|r| p2d.local_len(r)).sum();
    assert_eq!(total, 8);
}

#[test]
fn floor_partition_owner_matches_range_exhaustively() {
    for length in 1..=17 {
        for parts in 1..=11 {
            let mut covered = 0usize;
            for c in 0..parts {
                let range = floor_partition_range(length, parts, c);
                for idx in range {
                    assert_eq!(
                        floor_partition_owner(idx, length, parts),
                        c,
                        "length={length}, parts={parts}, idx={idx}"
                    );
                    covered += 1;
                }
            }
            assert_eq!(covered, length);
        }
    }
}

#[test]
fn rejects_invalid_partition_arguments() {
    assert!(matches!(
        GridPartition::new([4, 4, 4], 0),
        Err(GridError::ZeroRanks)
    ));
    assert!(matches!(
        GridPartition::new([0, 4, 4], 2),
        Err(GridError::InvalidDivisions { .. })
    ));
    assert!(matches!(
        GridPartition::with_process_grid([4, 4, 4], [2, 0]),
        Err(GridError::InvalidProcessGrid { .. })
    ));
}
