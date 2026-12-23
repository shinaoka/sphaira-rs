use std::path::Path;
use std::sync::Arc;

use sphaira_atomdata::SpeciesData;
use sphaira_comm::{Cell, SpeciesId};
use sphaira_structure::{AtomPartition, OrbitalLayout, PairGraph, Structure};

use super::*;
use crate::test_util::max_finite_residual;

fn dft_data_dir() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/DFT_DATA19")
}

#[test]
fn atom_spheres_enumerates_exact_sphere_points_on_skewed_and_small_cells() {
    // Small skewed cell where cutoff r_c = 3.6 exceeds half a lattice vector (multi-image points!).
    let lattice = [[5.0, 0.6, 0.0], [0.3, 5.2, -0.4], [-0.2, 0.5, 4.8]];
    let s = Structure::new(
        lattice,
        vec![[0.2, 0.3, 0.4], [2.6, 2.7, 2.1]],
        vec![SpeciesId::new(0); 2],
        vec![[0.5, 0.5]; 2],
    )
    .unwrap();
    let spec = Arc::new(GridSpec::from_divisions(&s, [6, 6, 6], None).unwrap());
    let cutoffs = [3.6, 3.6];
    let layout = OrbitalLayout::from_counts(vec![1, 1]);
    let graph = PairGraph::from_atom_cutoffs(&s, &cutoffs).unwrap();
    let part = Arc::new(AtomPartition::new(&s, &layout, &graph, 1).unwrap());
    let spheres = AtomSpheres::from_cutoffs(Arc::clone(&spec), &s, &cutoffs, part, 0).unwrap();

    // Brute-force reference over L in [-2..=2]^3 for atom 0.
    let r0 = s.position(AtomId::new(0));
    let mut brute_count = 0usize;
    let mut has_duplicate_folded = false;
    let mut seen_folded = vec![0usize; spec.n_points()];
    for l0 in -2i32..=2 {
        for l1 in -2i32..=2 {
            for l2 in -2i32..=2 {
                let lvec = s.lattice_vector(Cell::new([l0, l1, l2]));
                for (idx, seen) in seen_folded.iter_mut().enumerate() {
                    let g = GridIndex::new(idx);
                    let r_grid = spec.position_of(g);
                    let d = [
                        (r_grid[0] + lvec[0]) - r0[0],
                        (r_grid[1] + lvec[1]) - r0[1],
                        (r_grid[2] + lvec[2]) - r0[2],
                    ];
                    if vec_norm(d) <= cutoffs[0] {
                        brute_count += 1;
                        *seen += 1;
                        if *seen > 1 {
                            has_duplicate_folded = true;
                        }
                    }
                }
            }
        }
    }

    assert!(
        has_duplicate_folded,
        "test must exercise multi-image folded grid points"
    );
    assert_eq!(spheres.atom_point_grids(0).len(), brute_count);
    for &disp in spheres.atom_point_disps(0) {
        assert!(vec_norm(disp) <= cutoffs[0] + 1e-12);
    }
}

#[test]
fn cached_row_and_on_the_fly_column_orbitals_match_in_f64_and_f32_modes() {
    let data = dft_data_dir();
    let sp_c = SpeciesData::from_files(
        "C5.0-s1p1",
        false,
        &data.join("PAO"),
        &data.join("VPS/C_PBE19.vps"),
    )
    .unwrap();
    let sp_h = SpeciesData::from_files(
        "H5.0-s1",
        false,
        &data.join("PAO"),
        &data.join("VPS/H_PBE19.vps"),
    )
    .unwrap();
    let species = vec![sp_c, sp_h];

    let lattice = [[12.0, 0.0, 0.0], [0.0, 12.0, 0.0], [0.0, 0.0, 12.0]];
    let s = Structure::new(
        lattice,
        vec![[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
        vec![SpeciesId::new(0), SpeciesId::new(1)],
        vec![[2.0, 2.0], [0.5, 0.5]],
    )
    .unwrap();
    let spec = Arc::new(GridSpec::from_divisions(&s, [12, 12, 12], None).unwrap());
    let layout = OrbitalLayout::new(&s, &species).unwrap();
    let graph = PairGraph::from_species(&s, &species).unwrap();
    let part = Arc::new(AtomPartition::new(&s, &layout, &graph, 1).unwrap());

    for mode in [OrbitalPrecision::F64, OrbitalPrecision::F32] {
        let spheres =
            AtomSpheres::new(Arc::clone(&spec), &s, &species, Arc::clone(&part), 0, mode).unwrap();
        let cached = spheres.atom_orbital_values(0).unwrap();
        // Same-atom on-the-fly evaluation with tau = [0, 0, 0] must match the cached row values bit-for-bit!
        let mut on_the_fly = vec![0.0; cached.len()];
        spheres.eval_column_orbitals_into(0, &species[0], [0.0, 0.0, 0.0], &mut on_the_fly);
        assert_eq!(cached, on_the_fly.as_slice());

        if mode == OrbitalPrecision::F32 {
            for &v in cached {
                assert_eq!(v, (v as f32) as f64);
            }
        }
    }

    // Verify F32 differs from F64 at ~1e-7 relative precision (not identical).
    let s64 = AtomSpheres::new(
        Arc::clone(&spec),
        &s,
        &species,
        Arc::clone(&part),
        0,
        OrbitalPrecision::F64,
    )
    .unwrap();
    let s32 = AtomSpheres::new(
        Arc::clone(&spec),
        &s,
        &species,
        Arc::clone(&part),
        0,
        OrbitalPrecision::F32,
    )
    .unwrap();
    let max_diff = max_finite_residual(
        s64.atom_orbital_values(0)
            .unwrap()
            .iter()
            .zip(s32.atom_orbital_values(0).unwrap())
            .map(|(a, b)| (a - b).abs()),
    );
    assert!(max_diff > 1e-10 && max_diff < 1e-5, "max_diff={max_diff}");
}
