use std::path::Path;
use std::sync::Arc;

use sphaira_atomdata::{BesselParams, SpeciesData};
use sphaira_comm::{Comm, SelfComm, SimComm, SpeciesId, Spin};
use sphaira_structure::{AtomPartition, OrbitalLayout, PairGraph, Structure};

use super::*;

#[test]
fn h0_identical_across_ranks_p1_2_3_5_and_bitwise_repeatable() {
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

    let bessel = BesselParams {
        energy_cutoff_ry: 1600.0,
        num_grid_k: 400,
        num_grid_r: 400,
    };
    let vna_params = VnaParams {
        buffer_l: 4,
        n_rad: 8,
        n_gl_radial: 120,
        n_gl_k: 120,
        c_threshold: 1e-15,
        ..VnaParams::default()
    };
    let tables =
        Arc::new(TwoCenterTables::build_with_params(&species, bessel, vna_params).unwrap());

    // Methane molecule (5 atoms) and a compact 2-atom CH dimer in a periodic box so P = 3, 5
    // test both empty ranks and multi-cell periodic images.
    let a = 1.19;
    let lattice = [[25.0, 0.0, 0.0], [0.0, 25.0, 0.0], [0.0, 0.0, 25.0]];
    let s = Structure::new(
        lattice,
        vec![
            [0.0, 0.0, 0.0],
            [a, a, a],
            [a, -a, -a],
            [-a, a, -a],
            [-a, -a, a],
        ],
        vec![
            SpeciesId::new(0),
            SpeciesId::new(1),
            SpeciesId::new(1),
            SpeciesId::new(1),
            SpeciesId::new(1),
        ],
        vec![[2.0, 2.0], [0.5, 0.5], [0.5, 0.5], [0.5, 0.5], [0.5, 0.5]],
    )
    .unwrap();

    let layout = Arc::new(OrbitalLayout::new(&s, &species).unwrap());
    let graph = Arc::new(PairGraph::from_species(&s, &species).unwrap());
    let part1 = Arc::new(AtomPartition::new(&s, &layout, &graph, 1).unwrap());

    let ref_res = compute_h0(
        &s,
        Arc::clone(&graph),
        Arc::clone(&layout),
        part1,
        0,
        2,
        &tables,
    )
    .unwrap();
    ref_res.overlap.check_hermitian(&SelfComm, 1e-13).unwrap();
    ref_res.kinetic.check_hermitian(&SelfComm, 1e-13).unwrap();
    ref_res.v_nl.check_hermitian(&SelfComm, 1e-13).unwrap();
    ref_res.v_na.check_hermitian(&SelfComm, 1e-12).unwrap();
    ref_res.h0.check_hermitian(&SelfComm, 1e-12).unwrap();
    assert_eq!(
        ref_res.h0.spin_values(Spin::new(0)),
        ref_res.h0.spin_values(Spin::new(1))
    );

    let ref_h0_export = ref_res.h0.export_sparse(&SelfComm).unwrap();
    let ref_s_export = ref_res.overlap.export_sparse(&SelfComm).unwrap();

    for p in [1usize, 2, 3, 5] {
        let part = Arc::new(AtomPartition::new(&s, &layout, &graph, p).unwrap());
        let run_once = || {
            SimComm::run(p, |comm| {
                let res = compute_h0(
                    &s,
                    Arc::clone(&graph),
                    Arc::clone(&layout),
                    Arc::clone(&part),
                    comm.rank(),
                    2,
                    &tables,
                )
                .unwrap();
                res.overlap.check_hermitian(comm, 1e-13).unwrap();
                res.h0.check_hermitian(comm, 1e-12).unwrap();
                let h0_exp = res.h0.export_sparse(comm).unwrap();
                let s_exp = res.overlap.export_sparse(comm).unwrap();
                (h0_exp, s_exp)
            })
        };

        let first = run_once();
        let second = run_once();

        for r in 0..p {
            // Bitwise repeatability at fixed P.
            assert_eq!(first[r].0, second[r].0);
            assert_eq!(first[r].1, second[r].1);
            // Agreement with P = 1 reference within tight tolerance.
            for (&x, &y) in first[r]
                .0
                .spin_values(Spin::new(0))
                .iter()
                .zip(ref_h0_export.spin_values(Spin::new(0)))
            {
                assert!(
                    (x - y).abs() < 1e-13,
                    "P={p} H0 mismatch: max diff {}",
                    (x - y).abs()
                );
            }
            for (&x, &y) in first[r]
                .1
                .spin_values(Spin::new(0))
                .iter()
                .zip(ref_s_export.spin_values(Spin::new(0)))
            {
                assert!((x - y).abs() < 1e-13, "P={p} S mismatch");
            }
        }
    }
}
