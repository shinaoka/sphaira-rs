use std::f64::consts::PI;
use std::path::Path;
use std::sync::Arc;

use sphaira_atomdata::{BesselParams, SpeciesData};
use sphaira_blocks::col_major_index;
use sphaira_comm::{AtomId, Cell, Comm, SelfComm, SimComm, SpeciesId, Spin};
use sphaira_structure::{AtomPartition, OrbitalLayout, PairGraph, Structure};

use super::*;
use crate::overlap_kinetic::K_MIN_DEFAULT;
use crate::overlap_kinetic::tests::{apply_rot, rotation_matrix_xyz};

fn gaussian_shell_wave(l: usize, alpha: f64, grid: &QuadratureGrid) -> ShellWaveTable {
    let double_fact = if l == 0 { 1.0 } else { 3.0 };
    let radial_norm_sq = double_fact / 2.0f64.powi((l + 2) as i32)
        * (PI / (2.0 * alpha).powi((2 * l + 3) as i32)).sqrt();
    let c_norm = 1.0 / radial_norm_sq.sqrt();
    let pref = c_norm * PI.sqrt() / (2.0f64.powi((l + 2) as i32) * alpha.powf((l as f64) + 1.5));
    let values = grid
        .nodes
        .iter()
        .map(|&k| pref * k.powi(l as i32) * (-k * k / (4.0 * alpha)).exp())
        .collect();
    ShellWaveTable { l, values }
}

#[test]
fn analytic_gaussian_projector_vnl_matches_closed_form() {
    let grid = QuadratureGrid::uniform_trapezoid(0.0, 40.0, 600).unwrap();
    let gaunt = RealGauntTable::new(1, 1);

    let alpha = 0.6;
    let beta = 0.8;
    let gamma = 1.3;
    let eps = -2.5;

    let tau_ik = [0.6, -0.3, 0.4];
    let tau_jk = [-0.5, 0.7, 0.2];
    let dist2 = |v: [f64; 3]| v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
    let s_ss = |a: f64, b: f64, v: [f64; 3]| {
        let mu = a * b / (a + b);
        (2.0 * (a * b).sqrt() / (a + b)).powf(1.5) * (-mu * dist2(v)).exp()
    };

    let basis_i = [gaussian_shell_wave(0, alpha, &grid)];
    let basis_j = [gaussian_shell_wave(0, beta, &grid)];
    let proj_k = [gaussian_shell_wave(0, gamma, &grid)];

    let c_ik = projector_overlap_block(&basis_i, &proj_k, 50.0, tau_ik, &grid, &gaunt);
    let c_jk = projector_overlap_block(&basis_j, &proj_k, 50.0, tau_jk, &grid, &gaunt);

    let v_got = eps * c_ik[0] * c_jk[0];
    let v_expected = eps * s_ss(alpha, gamma, tau_ik) * s_ss(beta, gamma, tau_jk);
    assert!(
        (v_got - v_expected).abs() < 1e-10,
        "Gaussian V_NL error: got={v_got}, expected={v_expected}"
    );
}

#[test]
fn vnl_hermitian_rotation_invariant_and_damping_cutoff() {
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
    let k_grid =
        QuadratureGrid::uniform_trapezoid(K_MIN_DEFAULT, bessel.k_max(), bessel.num_grid_r)
            .unwrap();
    let basis_tables: Vec<SpeciesBasisWaveTables> = species
        .iter()
        .map(|s| SpeciesBasisWaveTables::build(s, &bessel, &k_grid))
        .collect();
    let nl_tables: Vec<NonlocalSpeciesTable> = species
        .iter()
        .map(|s| NonlocalSpeciesTable::build(s, &bessel, &k_grid))
        .collect();
    let l2_max = nl_tables.iter().map(|t| t.l_max).max().unwrap_or(0).max(1);
    let gaunt = RealGauntTable::new(1, l2_max);

    let a = 1.19;
    let base_pos = vec![
        [0.0, 0.0, 0.0],
        [a, a, a],
        [a, -a, -a],
        [-a, a, -a],
        [-a, -a, a],
    ];
    let sp_ids = vec![
        SpeciesId::new(0),
        SpeciesId::new(1),
        SpeciesId::new(1),
        SpeciesId::new(1),
        SpeciesId::new(1),
    ];
    let init_e = vec![[2.0, 2.0], [0.5, 0.5], [0.5, 0.5], [0.5, 0.5], [0.5, 0.5]];
    let lattice = [[30.0, 0.0, 0.0], [0.0, 30.0, 0.0], [0.0, 0.0, 30.0]];

    let s = Structure::new(lattice, base_pos.clone(), sp_ids.clone(), init_e.clone()).unwrap();
    let layout = Arc::new(OrbitalLayout::new(&s, &species).unwrap());
    let graph = Arc::new(PairGraph::from_species(&s, &species).unwrap());

    // Hermiticity and distributed consistency across P = 1, 2, 3, 5.
    let part1 = Arc::new(AtomPartition::new(&s, &layout, &graph, 1).unwrap());
    let vnl_ref = compute_vnl(
        &s,
        Arc::clone(&graph),
        Arc::clone(&layout),
        part1,
        0,
        1,
        &basis_tables,
        &nl_tables,
        &k_grid,
        &gaunt,
    )
    .unwrap();
    vnl_ref.check_hermitian(&SelfComm, 1e-13).unwrap();
    let ref_export = vnl_ref.export_sparse(&SelfComm).unwrap();

    for p in [2usize, 3, 5] {
        let part = Arc::new(AtomPartition::new(&s, &layout, &graph, p).unwrap());
        let exports = SimComm::run(p, |comm| {
            let vnl = compute_vnl(
                &s,
                Arc::clone(&graph),
                Arc::clone(&layout),
                Arc::clone(&part),
                comm.rank(),
                1,
                &basis_tables,
                &nl_tables,
                &k_grid,
                &gaunt,
            )
            .unwrap();
            vnl.check_hermitian(comm, 1e-13).unwrap();
            vnl.export_sparse(comm).unwrap()
        });
        for exp in exports {
            for (&x, &y) in exp
                .spin_values(Spin::new(0))
                .iter()
                .zip(ref_export.spin_values(Spin::new(0)))
            {
                assert!((x - y).abs() < 1e-13, "P={p} V_NL diff: {}", (x - y).abs());
            }
        }
    }

    // Rotation invariance on C-H block (0, 1).
    let rot = rotation_matrix_xyz(0.5, -0.3, 0.9);
    let rot_pos: Vec<[f64; 3]> = base_pos.iter().map(|&p| apply_rot(&rot, p)).collect();
    let s_rot = Structure::new(lattice, rot_pos, sp_ids, init_e).unwrap();
    let g_rot = Arc::new(PairGraph::from_species(&s_rot, &species).unwrap());
    let p_rot = Arc::new(AtomPartition::new(&s_rot, &layout, &g_rot, 1).unwrap());
    let vnl_rot = compute_vnl(
        &s_rot,
        Arc::clone(&g_rot),
        Arc::clone(&layout),
        p_rot,
        0,
        1,
        &basis_tables,
        &nl_tables,
        &k_grid,
        &gaunt,
    )
    .unwrap();
    let p01 = graph
        .find_pair(AtomId::new(0), AtomId::new(1), Cell::new([0, 0, 0]))
        .unwrap();
    let p01_r = g_rot
        .find_pair(AtomId::new(0), AtomId::new(1), Cell::new([0, 0, 0]))
        .unwrap();
    let orig = vnl_ref.block(Spin::new(0), p01).unwrap();
    let rotated = vnl_rot.block(Spin::new(0), p01_r).unwrap();
    assert!((orig[col_major_index(0, 0, 4)] - rotated[col_major_index(0, 0, 4)]).abs() < 1e-10);
    let expected_p = apply_rot(&rot, [orig[1], orig[2], orig[3]]);
    for d in 0..3 {
        assert!((rotated[1 + d] - expected_p[d]).abs() < 1e-10);
    }

    // Damping at exact cutoff r_cut = r_c,C + r_c,H = 10.0 yields exact 0.0 on the (0, 1) pair.
    let s_edge = Structure::new(
        lattice,
        vec![[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]],
        vec![SpeciesId::new(0), SpeciesId::new(1)],
        vec![[2.0, 2.0], [0.5, 0.5]],
    )
    .unwrap();
    let lay_e = Arc::new(OrbitalLayout::new(&s_edge, &species).unwrap());
    let g_e = Arc::new(PairGraph::from_species(&s_edge, &species).unwrap());
    let p_e = Arc::new(AtomPartition::new(&s_edge, &lay_e, &g_e, 1).unwrap());
    let vnl_edge = compute_vnl(
        &s_edge,
        Arc::clone(&g_e),
        lay_e,
        p_e,
        0,
        1,
        &basis_tables,
        &nl_tables,
        &k_grid,
        &gaunt,
    )
    .unwrap();
    let pair_edge = g_e
        .find_pair(AtomId::new(0), AtomId::new(1), Cell::new([0, 0, 0]))
        .unwrap();
    assert!(
        vnl_edge
            .block(Spin::new(0), pair_edge)
            .unwrap()
            .iter()
            .all(|&v| v == 0.0)
    );
}
