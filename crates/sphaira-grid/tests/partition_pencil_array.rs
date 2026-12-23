//! The MPI-free stand-in `floor_partition_range` must agree with the pinned
//! `pencil_array::partition_range` (`data-structures.md` §5). `pencil-array` needs MPI, so this test
//! only builds with `--features mpi-partition-test`; it does not start MPI.

use sphaira_grid::floor_partition_range;

fn assert_same_range(length: usize, parts: usize, coord: usize) {
    let expected = pencil_array::partition_range(length, parts, coord).unwrap();
    assert_eq!(
        floor_partition_range(length, parts, coord),
        expected,
        "length={length}, parts={parts}, coord={coord}"
    );
}

#[test]
fn floor_partition_range_matches_pencil_array() {
    // Includes empty axes and more parts than items.
    for length in 0..=97 {
        for parts in 1..=40 {
            for coord in 0..parts {
                assert_same_range(length, parts, coord);
            }
        }
    }
    // Products that only fit in the widened (u128) arithmetic.
    for length in [usize::MAX - 1, usize::MAX] {
        for parts in [1, 7, 1024, usize::MAX] {
            for coord in [0, parts / 2, parts - 1] {
                assert_same_range(length, parts, coord);
            }
        }
    }
}
