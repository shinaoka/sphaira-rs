use std::f64::consts::PI;
use std::path::Path;
use std::sync::Arc;

use sphaira_atomdata::{BesselParams, SpeciesData};
use sphaira_blocks::col_major_index;
use sphaira_comm::{AtomId, Cell, SelfComm, SpeciesId, Spin};
use sphaira_structure::{AtomPartition, OrbitalLayout, PairGraph, Structure};

use super::*;

/// Analytic spherical Bessel transform `R~_l(k)` of a normalized Cartesian-polynomial Gaussian
/// shell `R_l(r) = C_l r^l exp(-alpha r^2)` (`l = 0, 1, 2`).
fn gaussian_shell_wave(l: usize, alpha: f64, grid: &QuadratureGrid) -> ShellWaveTable {
    // Radial normalization: ∫_0^∞ r^{2l+2} e^{-2 α r^2} dr = (2l+1)!! / 2^{l+2} * sqrt(π / (2 α)^{2l+3}).
    // Exact Bessel transform: ∫_0^∞ r^{l+2} j_l(k r) e^{-α r^2} dr = sqrt(π) k^l / (2^{l+2} α^{l+3/2}) e^{-k^2/(4α)}.
    let double_fact: f64 = match l {
        0 => 1.0,
        1 => 3.0,
        2 => 15.0,
        _ => panic!("l <= 2 only"),
    };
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
fn analytic_gaussian_s_and_p_overlap_and_kinetic() {
    // High-accuracy k-grid starting at k = 0 for analytic Gaussian comparison.
    let grid = QuadratureGrid::uniform_trapezoid(0.0, 40.0, 600).unwrap();
    let gaunt = RealGauntTable::new(2, 2);

    let alpha = 0.75f64;
    let beta = 1.15f64;
    let mu = alpha * beta / (alpha + beta);
    let tau = [0.7, -0.45, 0.85];
    let tau2 = tau[0] * tau[0] + tau[1] * tau[1] + tau[2] * tau[2];
    let s00 = (2.0 * (alpha * beta).sqrt() / (alpha + beta)).powf(1.5) * (-mu * tau2).exp();
    let t00 = mu * (3.0 - 2.0 * mu * tau2) * s00;

    let shells_a = [
        gaussian_shell_wave(0, alpha, &grid),
        gaussian_shell_wave(1, alpha, &grid),
        gaussian_shell_wave(2, alpha, &grid),
    ];
    let shells_b = [
        gaussian_shell_wave(0, beta, &grid),
        gaussian_shell_wave(1, beta, &grid),
        gaussian_shell_wave(2, beta, &grid),
    ];
    let n = 1 + 3 + 5;
    let mut s_blk = vec![0.0; n * n];
    let mut t_blk = vec![0.0; n * n];
    overlap_and_kinetic_block_on_kgrid(
        &shells_a,
        &shells_b,
        100.0,
        tau,
        &grid,
        &gaunt,
        &mut s_blk,
        Some(&mut t_blk),
    );

    // s-s overlap & kinetic
    assert!(
        (s_blk[col_major_index(0, 0, n)] - s00).abs() < 1e-11,
        "s-s S error: {}",
        (s_blk[col_major_index(0, 0, n)] - s00).abs()
    );
    assert!(
        (t_blk[col_major_index(0, 0, n)] - t00).abs() < 1e-11,
        "s-s T error: {}",
        (t_blk[col_major_index(0, 0, n)] - t00).abs()
    );

    // s-p and p-s overlaps (ordering is x, y, z at indices 1, 2, 3)
    for i in 0..3 {
        let sp_expected = -2.0 * mu / beta.sqrt() * tau[i] * s00;
        let ps_expected = 2.0 * mu / alpha.sqrt() * tau[i] * s00;
        let sp_got = s_blk[col_major_index(0, 1 + i, n)];
        let ps_got = s_blk[col_major_index(1 + i, 0, n)];
        assert!(
            (sp_got - sp_expected).abs() < 1e-10,
            "s-p[{i}] got={sp_got}, expected={sp_expected}"
        );
        assert!(
            (ps_got - ps_expected).abs() < 1e-10,
            "p[{i}]-s got={ps_got}, expected={ps_expected}"
        );
    }

    // p-p overlaps: (2 sqrt(αβ) / (α+β)) * (δ_{ij} - 2 μ τ_i τ_j) * s00
    let pp_pref = 2.0 * (alpha * beta).sqrt() / (alpha + beta);
    for i in 0..3 {
        for j in 0..3 {
            let delta = if i == j { 1.0 } else { 0.0 };
            let expected = pp_pref * (delta - 2.0 * mu * tau[i] * tau[j]) * s00;
            let got = s_blk[col_major_index(1 + i, 1 + j, n)];
            assert!(
                (got - expected).abs() < 1e-10,
                "p[{i}]-p[{j}] got={got}, expected={expected}"
            );
        }
    }

    // Same-center (tau = 0 and tau < 1e-10) check for s, p, d:
    // For identical alpha, S = I and T = diag((2l + 3)/2 * alpha).
    for test_tau in [[0.0, 0.0, 0.0], [3e-11, -2e-11, 1e-11]] {
        let mut s0 = vec![0.0; n * n];
        let mut t0 = vec![0.0; n * n];
        overlap_and_kinetic_block_on_kgrid(
            &shells_a,
            &shells_a,
            100.0,
            test_tau,
            &grid,
            &gaunt,
            &mut s0,
            Some(&mut t0),
        );
        let expected_t_diag = [
            1.5 * alpha,
            2.5 * alpha,
            2.5 * alpha,
            2.5 * alpha,
            3.5 * alpha,
            3.5 * alpha,
            3.5 * alpha,
            3.5 * alpha,
            3.5 * alpha,
        ];
        for col in 0..n {
            for row in 0..n {
                let expected_s = if row == col { 1.0 } else { 0.0 };
                let expected_t = if row == col {
                    expected_t_diag[row]
                } else {
                    0.0
                };
                assert!(
                    (s0[col_major_index(row, col, n)] - expected_s).abs() < 1e-11,
                    "tau=0 S({row},{col}) diff"
                );
                assert!(
                    (t0[col_major_index(row, col, n)] - expected_t).abs() < 1e-11,
                    "tau=0 T({row},{col}) diff"
                );
            }
        }
    }
}

#[test]
fn pao_overlap_and_kinetic_invariants_hermitian_spd_translation_rotation() {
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

    let bessel = BesselParams::default();
    let k_grid =
        QuadratureGrid::uniform_trapezoid(K_MIN_DEFAULT, bessel.k_max(), bessel.num_grid_r)
            .unwrap();
    let basis_tables: Vec<SpeciesBasisWaveTables> = species
        .iter()
        .map(|s| SpeciesBasisWaveTables::build(s, &bessel, &k_grid))
        .collect();
    let gaunt = RealGauntTable::new(1, 1);

    let a = 1.19;
    let base_positions = vec![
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

    let s_mol = Structure::new(
        lattice,
        base_positions.clone(),
        sp_ids.clone(),
        init_e.clone(),
    )
    .unwrap();
    let layout = Arc::new(OrbitalLayout::new(&s_mol, &species).unwrap());
    let graph = Arc::new(PairGraph::from_species(&s_mol, &species).unwrap());
    let part = Arc::new(AtomPartition::new(&s_mol, &layout, &graph, 1).unwrap());

    let (s_mat, t_mat) = compute_overlap_and_kinetic(
        &s_mol,
        Arc::clone(&graph),
        Arc::clone(&layout),
        Arc::clone(&part),
        0,
        1,
        &basis_tables,
        &k_grid,
        &gaunt,
    )
    .unwrap();

    // 1. Hermiticity
    s_mat.check_hermitian(&SelfComm, 1e-13).unwrap();
    t_mat.check_hermitian(&SelfComm, 1e-13).unwrap();

    // 2. Unit diagonal (to PAO radial normalization accuracy ~1e-3) and positive definiteness via
    // Cholesky factorization of dense Gamma-point S (8x8).
    let n_orb = layout.n_orbitals();
    let mut dense_s = vec![0.0; n_orb * n_orb];
    for atom_i in 0..s_mol.n_atoms() {
        let ai = AtomId::new(atom_i);
        let oi = layout.atom_offset(ai).index();
        let ni = layout.atom_n_orbitals(ai);
        for p in graph.row_pairs(ai) {
            let aj = graph.pair_col(p);
            let oj = layout.atom_offset(aj).index();
            let nj = layout.atom_n_orbitals(aj);
            let blk = s_mat.block(Spin::new(0), p).unwrap();
            for col in 0..nj {
                for row in 0..ni {
                    dense_s[(oi + row) + (oj + col) * n_orb] += blk[col_major_index(row, col, ni)];
                }
            }
        }
    }
    for i in 0..n_orb {
        assert!(
            (dense_s[i + i * n_orb] - 1.0).abs() < 2e-3,
            "S diagonal[{i}] = {}",
            dense_s[i + i * n_orb]
        );
    }
    assert!(
        is_spd_cholesky(&dense_s, n_orb),
        "assembled Methane overlap matrix S is not positive definite"
    );

    // 3. Translation invariance
    let shift = [2.3, -1.7, 4.1];
    let shifted_pos: Vec<[f64; 3]> = base_positions
        .iter()
        .map(|p| [p[0] + shift[0], p[1] + shift[1], p[2] + shift[2]])
        .collect();
    let s_shifted = Structure::new(lattice, shifted_pos, sp_ids.clone(), init_e.clone()).unwrap();
    let g_shifted = Arc::new(PairGraph::from_species(&s_shifted, &species).unwrap());
    let p_shifted = Arc::new(AtomPartition::new(&s_shifted, &layout, &g_shifted, 1).unwrap());
    let (s_mat_sh, t_mat_sh) = compute_overlap_and_kinetic(
        &s_shifted,
        g_shifted,
        Arc::clone(&layout),
        p_shifted,
        0,
        1,
        &basis_tables,
        &k_grid,
        &gaunt,
    )
    .unwrap();
    for (&a, &b) in s_mat
        .spin_values(Spin::new(0))
        .iter()
        .zip(s_mat_sh.spin_values(Spin::new(0)))
    {
        assert!((a - b).abs() < 1e-13);
    }
    for (&a, &b) in t_mat
        .spin_values(Spin::new(0))
        .iter()
        .zip(t_mat_sh.spin_values(Spin::new(0)))
    {
        assert!((a - b).abs() < 1e-13);
    }

    // 4. Rotation invariance: rotate all positions by a 3D orthogonal matrix R.
    // On C5.0-s1p1 (s, px, py, pz), the orbital rotation matrix is block_diag(1, R).
    let rot = rotation_matrix_xyz(0.4, -0.7, 1.1);
    let rot_pos: Vec<[f64; 3]> = base_positions.iter().map(|&p| apply_rot(&rot, p)).collect();
    let s_rot = Structure::new(lattice, rot_pos, sp_ids, init_e).unwrap();
    let g_rot = Arc::new(PairGraph::from_species(&s_rot, &species).unwrap());
    let p_rot = Arc::new(AtomPartition::new(&s_rot, &layout, &g_rot, 1).unwrap());
    let (s_mat_rot, t_mat_rot) = compute_overlap_and_kinetic(
        &s_rot,
        Arc::clone(&g_rot),
        Arc::clone(&layout),
        p_rot,
        0,
        1,
        &basis_tables,
        &k_grid,
        &gaunt,
    )
    .unwrap();

    // Check C-H block (0, 1): S'(0,1) == D_C(R) * S(0,1) * D_H(R)^T where D_H = [1].
    let p01 = graph
        .find_pair(AtomId::new(0), AtomId::new(1), Cell::new([0, 0, 0]))
        .unwrap();
    let p01_r = g_rot
        .find_pair(AtomId::new(0), AtomId::new(1), Cell::new([0, 0, 0]))
        .unwrap();
    for (orig, rotated, label) in [
        (
            s_mat.block(Spin::new(0), p01).unwrap(),
            s_mat_rot.block(Spin::new(0), p01_r).unwrap(),
            "S",
        ),
        (
            t_mat.block(Spin::new(0), p01).unwrap(),
            t_mat_rot.block(Spin::new(0), p01_r).unwrap(),
            "T",
        ),
    ] {
        // s component invariant
        assert!(
            (orig[0] - rotated[0]).abs() < 1e-11,
            "{label} s rotation mismatch"
        );
        // p vector rotates as R * v
        let expected_p = apply_rot(&rot, [orig[1], orig[2], orig[3]]);
        for d in 0..3 {
            assert!(
                (rotated[1 + d] - expected_p[d]).abs() < 1e-11,
                "{label} p[{d}] rotation mismatch: got={}, expected={}",
                rotated[1 + d],
                expected_p[d]
            );
        }
    }
}

fn is_spd_cholesky(a_col_major: &[f64], n: usize) -> bool {
    let mut l = vec![0.0; n * n];
    for j in 0..n {
        let mut diag = a_col_major[j + j * n];
        for k in 0..j {
            diag -= l[j + k * n] * l[j + k * n];
        }
        if diag <= 0.0 || !diag.is_finite() {
            return false;
        }
        l[j + j * n] = diag.sqrt();
        for i in (j + 1)..n {
            let mut sum = a_col_major[i + j * n];
            for k in 0..j {
                sum -= l[i + k * n] * l[j + k * n];
            }
            l[i + j * n] = sum / l[j + j * n];
        }
    }
    true
}

pub(crate) fn rotation_matrix_xyz(ax: f64, ay: f64, az: f64) -> [[f64; 3]; 3] {
    let (sx, cx) = ax.sin_cos();
    let (sy, cy) = ay.sin_cos();
    let (sz, cz) = az.sin_cos();
    let rx = [[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]];
    let ry = [[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]];
    let rz = [[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]];
    mat3_mul(&rz, &mat3_mul(&ry, &rx))
}

fn mat3_mul(a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut out = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            out[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
        }
    }
    out
}

pub(crate) fn apply_rot(r: &[[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        r[0][0] * v[0] + r[0][1] * v[1] + r[0][2] * v[2],
        r[1][0] * v[0] + r[1][1] * v[1] + r[1][2] * v[2],
        r[2][0] * v[0] + r[2][1] * v[1] + r[2][2] * v[2],
    ]
}
