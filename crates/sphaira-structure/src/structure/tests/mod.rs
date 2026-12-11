use std::f64::consts::TAU;
use std::path::Path;

use sphaira_atomdata::SpeciesData;
use sphaira_comm::{AtomId, Cell, OrbId, SpeciesId};

use super::*;

#[test]
fn reciprocal_and_fractional_roundtrip_triclinic_and_left_handed() {
    // Non-orthogonal triclinic lattice.
    let lattice = [[6.0, 1.2, 0.3], [0.5, 7.1, -0.4], [-0.8, 0.9, 8.2]];
    let s = Structure::new(
        lattice,
        vec![[1.0, 2.0, 3.0], [-2.5, 4.1, 0.7]],
        vec![SpeciesId::new(0), SpeciesId::new(1)],
        vec![[2.0, 2.0], [0.5, 0.5]],
    )
    .unwrap();

    let recip = s.reciprocal_lattice();
    for (i, &bi) in recip.iter().enumerate() {
        for (j, &aj) in lattice.iter().enumerate() {
            let expected = if i == j { TAU } else { 0.0 };
            let got = dot(bi, aj);
            assert!(
                (got - expected).abs() < 1e-12,
                "b_{i}·a_{j} = {got}, expected {expected}"
            );
        }
    }

    let r = [3.7, -1.9, 5.2];
    let frac = s.cartesian_to_fractional(r);
    let back = s.fractional_to_cartesian(frac);
    for d in 0..3 {
        assert!((back[d] - r[d]).abs() < 1e-12);
    }

    // Left-handed lattice (swapping a_0 and a_1 flips determinant sign, volume stays positive).
    let left_lattice = [lattice[1], lattice[0], lattice[2]];
    let sl = Structure::new(
        left_lattice,
        vec![[1.0, 2.0, 3.0]],
        vec![SpeciesId::new(0)],
        vec![[1.0, 1.0]],
    )
    .unwrap();
    assert!((sl.volume() - s.volume()).abs() < 1e-12);
    for (i, &bi) in sl.reciprocal_lattice().iter().enumerate() {
        for (j, &aj) in left_lattice.iter().enumerate() {
            let expected = if i == j { TAU } else { 0.0 };
            assert!((dot(bi, aj) - expected).abs() < 1e-12);
        }
    }
}

#[test]
fn displacement_is_bitwise_antisymmetric() {
    let lattice = [[5.3, 0.7, -0.2], [0.4, 6.1, 0.9], [-0.3, 0.5, 7.7]];
    let s = Structure::new(
        lattice,
        vec![[1.234_567, -2.345_678, 3.456_789], [4.1, 5.2, -6.3]],
        vec![SpeciesId::new(0), SpeciesId::new(0)],
        vec![[1.0, 1.0], [1.0, 1.0]],
    )
    .unwrap();

    for n0 in -2..=2 {
        for n1 in -2..=2 {
            for n2 in -2..=2 {
                let fwd = s.displacement(AtomId::new(0), AtomId::new(1), Cell::new([n0, n1, n2]));
                let rev =
                    s.displacement(AtomId::new(1), AtomId::new(0), Cell::new([-n0, -n1, -n2]));
                for d in 0..3 {
                    assert_eq!(fwd[d].to_bits(), (-rev[d]).to_bits());
                }
            }
        }
    }
}

#[test]
fn structure_validation_errors() {
    let good_lat = [[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]];

    assert!(matches!(
        Structure::new(
            [[f64::NAN, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
            vec![],
            vec![],
            vec![],
        ),
        Err(StructureError::NonFiniteLattice { axis: 0, .. })
    ));
    assert!(matches!(
        Structure::new(
            [[1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 0.0, 5.0]],
            vec![],
            vec![],
            vec![],
        ),
        Err(StructureError::SingularLattice { .. })
    ));
    assert!(matches!(
        Structure::new(good_lat, vec![[0.0; 3]], vec![], vec![]),
        Err(StructureError::AtomCountMismatch { .. })
    ));
    assert!(matches!(
        Structure::new(
            good_lat,
            vec![[0.0, f64::INFINITY, 0.0]],
            vec![SpeciesId::new(0)],
            vec![[1.0, 1.0]],
        ),
        Err(StructureError::NonFinitePosition { .. })
    ));
    assert!(matches!(
        Structure::new(
            good_lat,
            vec![[0.0; 3]],
            vec![SpeciesId::new(0)],
            vec![[-0.1, 1.0]],
        ),
        Err(StructureError::InvalidInitialElectrons { .. })
    ));
}

#[test]
fn orbital_layout_from_species_data_and_reverse_lookup() {
    let data = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/DFT_DATA19");
    let c = SpeciesData::from_files(
        "C5.0-s1p1",
        false,
        &data.join("PAO"),
        &data.join("VPS/C_PBE19.vps"),
    )
    .unwrap();
    let h = SpeciesData::from_files(
        "H5.0-s1",
        false,
        &data.join("PAO"),
        &data.join("VPS/H_PBE19.vps"),
    )
    .unwrap();
    let species = [c, h];

    let lattice = [[15.0, 0.0, 0.0], [0.0, 15.0, 0.0], [0.0, 0.0, 15.0]];
    let s = Structure::new(
        lattice,
        vec![[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0]],
        vec![SpeciesId::new(0), SpeciesId::new(1), SpeciesId::new(1)],
        vec![[2.0, 2.0], [0.5, 0.5], [0.5, 0.5]],
    )
    .unwrap();

    let layout = OrbitalLayout::new(&s, &species).unwrap();
    assert_eq!(layout.n_atoms(), 3);
    assert_eq!(layout.n_orbitals(), 6);
    assert_eq!(layout.counts(), &[4, 1, 1]);
    assert_eq!(layout.offsets(), &[0, 4, 5, 6]);
    assert_eq!(layout.atom_range(AtomId::new(0)), 0..4);
    assert_eq!(layout.atom_range(AtomId::new(1)), 4..5);
    assert_eq!(layout.atom_range(AtomId::new(2)), 5..6);

    for i in 0..layout.n_orbitals() {
        let (atom, local) = layout.atom_of(OrbId::new(i)).unwrap();
        assert_eq!(layout.atom_offset(atom).index() + local, i);
    }
    assert_eq!(layout.atom_of(OrbId::new(6)), None);

    // Zero-orbital atom in the middle must be skipped cleanly by `atom_of`.
    let with_empty = OrbitalLayout::from_counts(vec![2, 0, 3]);
    assert_eq!(with_empty.atom_of(OrbId::new(1)), Some((AtomId::new(0), 1)));
    assert_eq!(with_empty.atom_of(OrbId::new(2)), Some((AtomId::new(2), 0)));
}

#[test]
fn frozen_settings_default_grid_origin_matches_centroid_rule() {
    // Triclinic cell: centroid of grid points `O + sum_i n_i h_i` must equal mean atomic position.
    let lattice = [[8.0, 1.0, 0.0], [0.5, 9.0, 0.4], [0.0, -0.3, 10.0]];
    let s = Structure::new(
        lattice,
        vec![[1.0, 2.0, 3.0], [4.0, -1.0, 2.5], [2.5, 3.5, -0.5]],
        vec![SpeciesId::new(0); 3],
        vec![[1.0, 1.0]; 3],
    )
    .unwrap();
    let divs = [4, 5, 6];
    let origin = FrozenSettings::default_grid_origin(&s, divs).unwrap();

    let mut grid_sum = [0.0f64; 3];
    let count = divs[0] * divs[1] * divs[2];
    for n0 in 0..divs[0] {
        for n1 in 0..divs[1] {
            for n2 in 0..divs[2] {
                for d in 0..3 {
                    let pt = origin[d]
                        + (n0 as f64) * lattice[0][d] / (divs[0] as f64)
                        + (n1 as f64) * lattice[1][d] / (divs[1] as f64)
                        + (n2 as f64) * lattice[2][d] / (divs[2] as f64);
                    grid_sum[d] += pt;
                }
            }
        }
    }
    let grid_centroid = [
        grid_sum[0] / (count as f64),
        grid_sum[1] / (count as f64),
        grid_sum[2] / (count as f64),
    ];
    let mean = s.mean_position().unwrap();
    for d in 0..3 {
        assert!((grid_centroid[d] - mean[d]).abs() < 1e-12);
    }

    let frozen = FrozenSettings::new(None, None, 0, None)
        .unwrap()
        .with_grid(divs, origin)
        .unwrap()
        .with_screening(2, vec![1.0, 1.01, 1.01, 1.0])
        .unwrap();
    assert_eq!(frozen.grid_divisions(), Some(divs));
    assert_eq!(frozen.grid_origin(), Some(origin));
    assert_eq!(
        frozen.screening_factor(SpeciesId::new(0), SpeciesId::new(1)),
        Some(1.01)
    );
    assert_eq!(
        frozen.screening_factor(SpeciesId::new(2), SpeciesId::new(0)),
        None
    );

    assert!(matches!(
        FrozenSettings::new(Some([4, 0, 4]), None, 0, None),
        Err(StructureError::InvalidGridDivisions { .. })
    ));
    assert!(matches!(
        FrozenSettings::new(None, None, 2, Some(vec![1.0, 2.0, 3.0])),
        Err(StructureError::InvalidScreeningTable { .. })
    ));
}
