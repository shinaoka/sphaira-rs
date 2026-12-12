use std::f64::consts::PI;
use std::path::Path;
use std::sync::Arc;

use sphaira_atomdata::{BesselParams, InnerBehavior, LogGrid, RadialTable, SpeciesData};
use sphaira_comm::{AtomId, Cell, SelfComm, SpeciesId, Spin};
use sphaira_structure::{AtomPartition, OrbitalLayout, PairGraph, Structure};

use super::*;
use crate::overlap_kinetic::K_MIN_DEFAULT;
use crate::overlap_kinetic::tests::{apply_rot, rotation_matrix_xyz};

#[test]
fn atomic_hartree_matches_analytic_gaussian_density() {
    // n^a(r) = Z (alpha / pi)^{3/2} exp(-alpha r^2) -> V^a_H(r) = Z erf(sqrt(alpha) r) / r.
    let z = 4.0;
    let alpha = 0.8;
    let grid = LogGrid::new(-10.0, 0.001, 12_500).unwrap();
    let pref = z * (alpha / PI).powf(1.5);
    let vals: Vec<f64> = (0..grid.len())
        .map(|i| {
            let r = grid.r(i);
            pref * (-alpha * r * r).exp()
        })
        .collect();
    let density = RadialTable::new(grid, vals, InnerBehavior::Constant).unwrap();
    let vh = atomic_hartree_on_log_grid(&density, z).unwrap();

    for r in [0.05, 0.2, 0.7, 1.5, 3.0, 5.0] {
        let got = vh.eval(r);
        let expected = z * tsci_specials::erf(alpha.sqrt() * r) / r;
        let rel = (got - expected).abs() / expected.abs();
        assert!(
            rel < 1e-10,
            "r={r}: got={got}, expected={expected}, rel={rel}"
        );
    }
}

#[test]
fn vna_electrostatics_hermiticity_rotation_and_no_onsite_damping() {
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
    };

    let k_grid_u =
        QuadratureGrid::uniform_trapezoid(K_MIN_DEFAULT, bessel.k_max(), bessel.num_grid_r)
            .unwrap();
    let k_grid_gl =
        QuadratureGrid::gauss_legendre(K_MIN_DEFAULT, bessel.k_max(), vna_params.n_gl_k).unwrap();

    let basis_tables: Vec<SpeciesBasisWaveTables> = species
        .iter()
        .map(|s| SpeciesBasisWaveTables::build(s, &bessel, &k_grid_u))
        .collect();
    let electro: Vec<AtomicElectrostatics> = species
        .iter()
        .map(|s| AtomicElectrostatics::build(s).unwrap())
        .collect();

    // Check density renormalization and asymptotic correction s_I close to 1.
    for (s, e) in species.iter().zip(&electro) {
        let q = integrate_4pi_r2_on_log_grid(e.renorm_density.as_ref().unwrap());
        assert!(
            (q - s.valence_charge()).abs() < 1e-12,
            "renormalized density integral {q} != Z {}",
            s.valence_charge()
        );
        assert!(
            (e.asymptotic_scale - 1.0).abs() < 1e-3,
            "asymptotic scale s_I = {} far from 1",
            e.asymptotic_scale
        );
    }

    let l_max_vna = 1 + vna_params.buffer_l;
    let vna_tables: Vec<VnaSpeciesTable> = species
        .iter()
        .zip(&electro)
        .zip(&basis_tables)
        .map(|((s, e), b)| {
            VnaSpeciesTable::build(s, e, b, l_max_vna, &vna_params, &k_grid_gl).unwrap()
        })
        .collect();
    let gaunt = RealGauntTable::new(1, l_max_vna);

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
    let part = Arc::new(AtomPartition::new(&s, &layout, &graph, 1).unwrap());

    let vna = compute_vna(
        &s,
        Arc::clone(&graph),
        Arc::clone(&layout),
        part,
        0,
        1,
        &basis_tables,
        &vna_tables,
        &k_grid_gl,
        &gaunt,
    )
    .unwrap();

    // 1. Hermiticity
    vna.check_hermitian(&SelfComm, 1e-12).unwrap();

    // 2. Rotation invariance on both off-site C-H block (0, 1) and same-atom C block (0, 0).
    let rot = rotation_matrix_xyz(-0.6, 0.8, 0.35);
    let rot_pos: Vec<[f64; 3]> = base_pos.iter().map(|&p| apply_rot(&rot, p)).collect();
    let s_rot = Structure::new(lattice, rot_pos, sp_ids, init_e).unwrap();
    let g_rot = Arc::new(PairGraph::from_species(&s_rot, &species).unwrap());
    let p_rot = Arc::new(AtomPartition::new(&s_rot, &layout, &g_rot, 1).unwrap());
    let vna_rot = compute_vna(
        &s_rot,
        Arc::clone(&g_rot),
        Arc::clone(&layout),
        p_rot,
        0,
        1,
        &basis_tables,
        &vna_tables,
        &k_grid_gl,
        &gaunt,
    )
    .unwrap();

    let p01 = graph
        .find_pair(AtomId::new(0), AtomId::new(1), Cell::new([0, 0, 0]))
        .unwrap();
    let p01_r = g_rot
        .find_pair(AtomId::new(0), AtomId::new(1), Cell::new([0, 0, 0]))
        .unwrap();
    let orig = vna.block(Spin::new(0), p01).unwrap();
    let rotated = vna_rot.block(Spin::new(0), p01_r).unwrap();
    assert!((orig[0] - rotated[0]).abs() < 1e-9);
    let exp_p = apply_rot(&rot, [orig[1], orig[2], orig[3]]);
    for d in 0..3 {
        assert!(
            (rotated[1 + d] - exp_p[d]).abs() < 1e-9,
            "V_NA rotation mismatch on p[{d}]: got={}, expected={}",
            rotated[1 + d],
            exp_p[d]
        );
    }

    // Same-atom C block (0, 0) in tetrahedral CH4 is negative and nonzero (not damped out).
    let self0 = graph.self_pair(AtomId::new(0));
    let blk00 = vna.block(Spin::new(0), self0).unwrap();
    assert!(
        blk00[0] < -0.1,
        "expected negative attractive same-atom V_NA, got {}",
        blk00[0]
    );

    // Off-site block at exact cutoff d = r_c,C + r_c,H = 10.0 vanishes by C² damping.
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
    let vna_edge = compute_vna(
        &s_edge,
        Arc::clone(&g_e),
        lay_e,
        p_e,
        0,
        1,
        &basis_tables,
        &vna_tables,
        &k_grid_gl,
        &gaunt,
    )
    .unwrap();
    let pair_edge = g_e
        .find_pair(AtomId::new(0), AtomId::new(1), Cell::new([0, 0, 0]))
        .unwrap();
    assert!(
        vna_edge
            .block(Spin::new(0), pair_edge)
            .unwrap()
            .iter()
            .all(|&v| v == 0.0)
    );
}

/// Offset (first orbital column) of each shell in the column-major orbital layout.
fn shell_offsets(shells: &[ShellWaveTable]) -> Vec<usize> {
    let mut offs = Vec::with_capacity(shells.len());
    let mut off = 0usize;
    for s in shells {
        offs.push(off);
        off += 2 * s.l + 1;
    }
    offs
}

#[test]
fn parseval_consistency_of_projector_overlaps_on_two_radial_grids() {
    // `neutral-atom.md` §3.1 (TN15 Eq. 16): a basis radial function inside the expansion space
    // satisfies `Σ_ζ ⟨φ_a|β_ζ⟩ ⟨β_ζ|φ_b⟩ / c_ζ = ∫ r^2 R_a R_b V^{na} dr`.
    // The left side is evaluated in wavenumber space from `R~_a` (built on `r_grid_pao`) and
    // `b~_ζ = V^{na} R̄_ζ` (built on the VPS grid), the right side directly on `r_grid_pao`.
    // The residual therefore measures the quadrature/Parseval consistency of the two radial rules
    // that the `basis_shells_k` comment claims; it is zero only up to quadrature error. Both sides
    // are Gauss-Legendre quadratures of the same smooth integrand on different radial grids
    // (`120` points each) plus the GL wavenumber quadrature, and the measured residual below is
    // `2.1e-10` relative; `1e-8` pins the invariant with ~50x quadrature slack (a 1DFFT/trapezoid
    // or wrong-grid pairing would miss it by orders of magnitude).
    let data = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/DFT_DATA19");
    let species = SpeciesData::from_files(
        "C5.0-s1p1",
        false,
        &data.join("PAO"),
        &data.join("VPS/C_PBE19.vps"),
    )
    .unwrap();
    let bessel = BesselParams {
        energy_cutoff_ry: 1600.0,
        num_grid_k: 400,
        num_grid_r: 400,
    };
    let vna_params = VnaParams {
        buffer_l: 1,
        n_rad: 8,
        n_gl_radial: 120,
        n_gl_k: 120,
        c_threshold: 1e-15,
    };
    let k_grid_u =
        QuadratureGrid::uniform_trapezoid(K_MIN_DEFAULT, bessel.k_max(), bessel.num_grid_r)
            .unwrap();
    let k_grid_gl =
        QuadratureGrid::gauss_legendre(K_MIN_DEFAULT, bessel.k_max(), vna_params.n_gl_k).unwrap();
    let basis_wave = SpeciesBasisWaveTables::build(&species, &bessel, &k_grid_u);
    let l_max_vna = 1 + vna_params.buffer_l;
    let electro = AtomicElectrostatics::build(&species).unwrap();
    let table = VnaSpeciesTable::build(
        &species,
        &electro,
        &basis_wave,
        l_max_vna,
        &vna_params,
        &k_grid_gl,
    )
    .unwrap();
    let gaunt = RealGauntTable::new(1, l_max_vna);

    let r_c = table.cutoff_radius;
    let a_k = vna_projector_overlap_block(
        &table.basis_shells_k,
        &table.projector_shells_k,
        r_c + r_c,
        [0.0; 3],
        &k_grid_gl,
        &gaunt,
    );
    let n_basis: usize = table.basis_shells_k.iter().map(|s| 2 * s.l + 1).sum();
    assert_eq!(a_k.len(), n_basis * table.channel_inv_c.len());
    let basis_off = shell_offsets(&table.basis_shells_k);
    let proj_off = shell_offsets(&table.projector_shells_k);
    let n = table.basis_shells_k.len();

    // Per magnetic component `m`: `Σ_ζ ⟨φ_a|β_ζm⟩ ⟨β_ζm|φ_b⟩ / c_ζ = ∫ r^2 R_a R_b V^{na} dr`.
    // Summing over `m` instead would multiply the `(2l+1)`-degenerate channel by its degeneracy.
    let (mut worst_abs, mut worst_rel) = (0.0f64, 0.0f64);
    for ia in 0..n {
        let la = table.basis_shells_k[ia].l;
        for ib in 0..n {
            if table.basis_shells_k[ib].l != la {
                continue;
            }
            let direct = table.same_atom_onsite[ia * n + ib];
            for mu in 0..(2 * la + 1) {
                let mut sum = 0.0;
                for (j, proj) in table.projector_shells_k.iter().enumerate() {
                    if proj.l != la {
                        continue;
                    }
                    let col = proj_off[j] + mu;
                    let pa = a_k[(basis_off[ia] + mu) + n_basis * col];
                    let pb = a_k[(basis_off[ib] + mu) + n_basis * col];
                    sum += pa * pb * table.channel_inv_c[col];
                }
                let abs = (sum - direct).abs();
                let rel = abs / direct.abs();
                worst_abs = worst_abs.max(abs);
                worst_rel = worst_rel.max(rel);
            }
        }
    }
    assert!(
        worst_rel < 1e-8,
        "worst |Σ A A / c - ∫r^2 R_a R_b V| = {worst_abs:e} (rel {worst_rel:e})"
    );

    // Direct Parseval check `⟨φ_a|β_a⟩ = c_a` (the claim of the `basis_shells_k` comment): the
    // `a`-th projector of a given `l` is the Gram–Schmidt image of the `a`-th basis radial
    // function, so the k-space overlap of the two tables must reproduce `c_a = 1 / channel_inv_c`.
    // The `zip` below assumes the first `|basis_of_l|` projectors of each `l` are the
    // `ζ = 0..mul-1` basis seeds in order, with none dropped by the seed-norm guard or by
    // `c_threshold`. Unlike the closure above, this does not cancel between the two radial grids:
    // `R~_a` is built on the 120-point GL rule of `[r_min_pao, r_c]` and `b~_a` on the VPS rule,
    // so the residual is their quadrature mismatch, measured at `2.4e-7` relative and independent
    // of the k grid (a uniform-trapezoid `k` grid gives the same `2.4e-7`, so it is not an
    // FFT-grid artifact). `1e-6` pins the claim with ~4x slack; a wrong-grid pairing or a missing
    // `V^{na}` factor moves it far outside that.
    let (mut worst_diag_abs, mut worst_diag_rel) = (0.0f64, 0.0f64);
    for l in 0..=l_max_vna {
        let basis_of_l: Vec<usize> = (0..n).filter(|&i| table.basis_shells_k[i].l == l).collect();
        let proj_of_l: Vec<usize> = table
            .projector_shells_k
            .iter()
            .enumerate()
            .filter(|(_, s)| s.l == l)
            .map(|(j, _)| j)
            .collect();
        assert!(
            basis_of_l.len() <= proj_of_l.len(),
            "l={l}: expected at least {} projectors for the ζ = 0..mul-1 basis seeds (assuming none dropped by seed-norm guard or c_threshold), got {}",
            basis_of_l.len(),
            proj_of_l.len(),
        );
        for (&ia, &j) in basis_of_l.iter().zip(&proj_of_l) {
            for mu in 0..(2 * l + 1) {
                let col = proj_off[j] + mu;
                let c_a = 1.0 / table.channel_inv_c[col];
                let got = a_k[(basis_off[ia] + mu) + n_basis * col];
                let abs = (got - c_a).abs();
                worst_diag_abs = worst_diag_abs.max(abs);
                worst_diag_rel = worst_diag_rel.max(abs / c_a.abs());
            }
        }
    }
    assert!(
        worst_diag_rel < 1e-6,
        "worst |⟨φ_a|β_a⟩ - c_a| = {worst_diag_abs:e} (rel {worst_diag_rel:e})"
    );
}
