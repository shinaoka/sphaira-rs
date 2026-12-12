use sphaira_comm::{GridIndex, SpeciesId};
use sphaira_structure::{FrozenSettings, Structure};

use super::*;

fn single_atom_structure(lattice: [[f64; 3]; 3]) -> Structure {
    Structure::new(
        lattice,
        vec![[0.0, 0.0, 0.0]],
        vec![SpeciesId::new(0)],
        vec![[0.5, 0.5]],
    )
    .unwrap()
}

#[test]
fn division_rule_matches_book_table_examples() {
    // grid-poisson-xc.md §1.2 and §7 analytic test table (4 examples).
    let cubic10 = single_atom_structure([[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]]);
    let g1 = GridSpec::from_energy_cutoff(&cubic10, 150.0, None).unwrap();
    assert_eq!(g1.divisions(), [40, 40, 40]);
    for e in g1.actual_cutoffs_ry() {
        assert!((e - 157.91).abs() < 0.01, "got {e}");
    }

    let g2 = GridSpec::from_energy_cutoff(&cubic10, 220.0, None).unwrap();
    assert_eq!(g2.divisions(), [48, 48, 48]);
    for e in g2.actual_cutoffs_ry() {
        assert!((e - 227.40).abs() < 0.01, "got {e}");
    }

    let rect = single_atom_structure([[5.0, 0.0, 0.0], [0.0, 7.3, 0.0], [0.0, 0.0, 21.0]]);
    let g3 = GridSpec::from_energy_cutoff(&rect, 200.0, None).unwrap();
    assert_eq!(g3.divisions(), [24, 32, 96]);
    let expected_e = [227.40, 189.65, 206.25];
    for (got, exp) in g3.actual_cutoffs_ry().iter().zip(expected_e) {
        assert!((got - exp).abs() < 0.01, "got {got}, expected {exp}");
    }

    // fcc primitive cell with a = 5.4 bohr.
    let half = 2.7;
    let fcc = single_atom_structure([[0.0, half, half], [half, 0.0, half], [half, half, 0.0]]);
    let g4 = GridSpec::from_energy_cutoff(&fcc, 220.0, None).unwrap();
    assert_eq!(g4.divisions(), [15, 15, 15]);
    for e in g4.actual_cutoffs_ry() {
        assert!((e - 228.46).abs() < 0.01, "got {e}");
    }
}

#[test]
fn cluster_box_matches_book_example_and_reproduces_divisions() {
    // grid-poisson-xc.md §1.5 and §7: extent 12, 12, 14.3 bohr, 150 Ry
    // -> edges 13.8515, 13.8515, 16.1601 bohr, N = 54, 54, 63.
    let positions = vec![[0.0, 0.0, 0.0], [0.0, 0.0, 2.3]];
    let cutoffs = [6.0, 6.0];
    let (lattice, divs) = GridSpec::cluster_box(&positions, &cutoffs, 150.0).unwrap();
    assert_eq!(divs, [54, 54, 63]);
    assert!(
        (lattice[0][0] - 13.8515).abs() < 1e-4,
        "got {}",
        lattice[0][0]
    );
    assert!(
        (lattice[1][1] - 13.8515).abs() < 1e-4,
        "got {}",
        lattice[1][1]
    );
    assert!(
        (lattice[2][2] - 16.1601).abs() < 1e-4,
        "got {}",
        lattice[2][2]
    );

    // Spec §1.5 guarantee: applying §1.2 to the generated box yields N_i = j identically.
    let (structure, grid) = GridSpec::for_cluster(
        positions,
        vec![SpeciesId::new(0); 2],
        vec![[0.5, 0.5]; 2],
        &cutoffs,
        150.0,
        None,
    )
    .unwrap();
    assert_eq!(grid.divisions(), [54, 54, 63]);
    let from_cutoff = GridSpec::from_energy_cutoff(&structure, 150.0, None).unwrap();
    assert_eq!(from_cutoff.divisions(), divs);
}

#[test]
fn frozen_settings_and_origin_rules() {
    let lattice = [[8.0, 0.5, 0.0], [0.2, 9.0, -0.3], [0.0, 0.4, 7.5]];
    let s1 = Structure::new(
        lattice,
        vec![[1.0, 2.0, 3.0], [3.0, 4.0, 5.0]],
        vec![SpeciesId::new(0); 2],
        vec![[1.0, 1.0]; 2],
    )
    .unwrap();
    let g1 = GridSpec::from_divisions(&s1, [12, 15, 10], None).unwrap();

    // Centroid of grid points equals mean atomic position (§1.4).
    let mut centroid = [0.0; 3];
    for idx in 0..g1.n_points() {
        let r = g1.position_of(GridIndex::new(idx));
        for d in 0..3 {
            centroid[d] += r[d];
        }
    }
    for c in &mut centroid {
        *c /= g1.n_points() as f64;
    }
    let mean = s1.mean_position().unwrap();
    for d in 0..3 {
        assert!((centroid[d] - mean[d]).abs() < 1e-12);
    }

    // Frozen divisions and origin survive geometry displacement.
    let frozen = FrozenSettings::new(Some(g1.divisions()), Some(g1.origin()), 1, None).unwrap();
    let s2 = Structure::new(
        lattice,
        vec![[1.5, 2.5, 3.5], [3.5, 4.5, 5.5]],
        vec![SpeciesId::new(0); 2],
        vec![[1.0, 1.0]; 2],
    )
    .unwrap();
    let g2 = GridSpec::from_frozen(&s2, &frozen, 500.0).unwrap();
    assert_eq!(g2.divisions(), [12, 15, 10]);
    assert_eq!(g2.origin(), g1.origin());
}

#[test]
fn rejects_non_smooth_divisions_and_bad_inputs() {
    let s = single_atom_structure([[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]]);
    assert!(matches!(
        GridSpec::from_divisions(&s, [10, 11, 10], None),
        Err(GridError::InvalidDivisions { .. })
    ));
    assert!(matches!(
        GridSpec::from_divisions(&s, [0, 8, 8], None),
        Err(GridError::InvalidDivisions { .. })
    ));
    assert!(matches!(
        GridSpec::from_energy_cutoff(&s, -10.0, None),
        Err(GridError::InvalidEnergyCutoff { .. })
    ));
    assert!(matches!(
        GridSpec::from_divisions(&s, [8, 8, 8], Some([f64::NAN, 0.0, 0.0])),
        Err(GridError::NonFiniteOrigin { .. })
    ));
}

#[test]
fn row_major_index_and_wrap_roundtrip() {
    let s = single_atom_structure([[6.0, 1.0, 0.0], [0.0, 7.0, 0.5], [0.3, 0.0, 8.0]]);
    let g = GridSpec::from_divisions(&s, [4, 5, 6], Some([0.1, -0.2, 0.3])).unwrap();
    for i0 in 0..4 {
        for i1 in 0..5 {
            for i2 in 0..6 {
                let idx = g.linear_index([i0, i1, i2]);
                assert_eq!(idx.index(), (i0 * 5 + i1) * 6 + i2);
                assert_eq!(g.coords_of(idx), [i0, i1, i2]);
                let pos = g.position([i0, i1, i2]);
                let disp = [
                    pos[0] - g.origin()[0],
                    pos[1] - g.origin()[1],
                    pos[2] - g.origin()[2],
                ];
                let u = g.cartesian_to_grid_coords(disp);
                assert!((u[0] - i0 as f64).abs() < 1e-12);
                assert!((u[1] - i1 as f64).abs() < 1e-12);
                assert!((u[2] - i2 as f64).abs() < 1e-12);
            }
        }
    }
    assert_eq!(g.wrap_coords([-1, 5, -7]), [3, 0, 5]);
}
