use std::f64::consts::PI;
use std::path::Path;
use std::sync::Arc;

use sphaira_atomdata::{InnerBehavior, LogGrid, RadialTable, SpeciesData};
use sphaira_comm::{Comm, SelfComm, SimComm, SpeciesId, Spin};
use sphaira_structure::{AtomPartition, OrbitalLayout, PairGraph, Structure};

use super::*;
use crate::partition::GridPartition;
use crate::spec::GridSpec;
use crate::test_util::max_finite_residual;

fn dft_data_dir() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/DFT_DATA19")
}

fn gaussian_table(z: f64, alpha: f64, r_c: f64) -> RadialTable {
    // n(r) = Z * (alpha / pi)^(3/2) * exp(-alpha r^2) integrates to Z.
    let grid = LogGrid::new(-8.0, 0.01, 1050).unwrap();
    let pref = z * (alpha / PI).powf(1.5);
    let vals: Vec<f64> = (0..grid.len())
        .map(|i| {
            let r = grid.r(i);
            pref * (-alpha * r * r).exp()
        })
        .collect();
    RadialTable::new(grid, vals, InnerBehavior::Constant)
        .unwrap()
        .with_cutoff(r_c)
}

#[test]
fn analytic_gaussian_constant_fields_integrate_and_match_across_ranks() {
    // Two species with distinct Gaussian n^a, n^pcc, and V_NA on a skewed cell.
    // Atom 0 (species 0): Z = 4.0, init = [2.6, 1.4] (polarized, total 4.0), opencore = Up (+1)
    // Atom 1 (species 1): Z = 2.0, init = [0.7, 0.8] (total 1.5 != Z!), opencore = Balanced (0)
    // Atom 2 (species 1): Z = 2.0, init = [1.2, 1.3] (total 2.5 != Z!), opencore = Balanced (0)
    let r_c = 4.5;
    let sp0 = SpeciesGridTables::from_tables(
        4.0,
        r_c,
        Some(gaussian_table(4.0, 1.2, r_c)),
        Some(gaussian_table(0.8, 1.5, r_c)),
        Some(gaussian_table(3.0, 1.1, r_c)),
    )
    .unwrap();
    let sp1 = SpeciesGridTables::from_tables(
        2.0,
        r_c,
        Some(gaussian_table(2.0, 1.4, r_c)),
        Some(gaussian_table(0.4, 1.6, r_c)),
        Some(gaussian_table(1.5, 1.3, r_c)),
    )
    .unwrap();
    let tables = vec![sp0, sp1];
    let open_core = vec![PccOpenCore::Up, PccOpenCore::Balanced];

    let lattice = [[12.0, 0.4, 0.0], [0.2, 12.0, -0.3], [0.0, 0.3, 12.0]];
    let s = Structure::new(
        lattice,
        vec![[2.0, 2.0, 2.0], [6.5, 5.5, 6.0], [9.0, 8.5, 3.5]],
        vec![SpeciesId::new(0), SpeciesId::new(1), SpeciesId::new(1)],
        vec![[2.6, 1.4], [0.7, 0.8], [1.2, 1.3]],
    )
    .unwrap();
    let spec = Arc::new(GridSpec::from_divisions(&s, [24, 24, 24], None).unwrap());
    let cutoffs = [r_c; 3];
    let layout = OrbitalLayout::from_counts(vec![4, 1, 1]);
    let graph = PairGraph::from_atom_cutoffs(&s, &cutoffs).unwrap();

    // Expected exact continuous integrals (Gaussians with alpha >= 1.1 decay to < 1e-9 at r_c = 4.5):
    // n^a: 4 + 2 + 2 = 8.0
    // n^pcc (spin 0 = up): 1.0 * 0.8 + 0.5 * 0.4 + 0.5 * 0.4 = 1.2
    // n^pcc (spin 1 = dn): 0.0 * 0.8 + 0.5 * 0.4 + 0.5 * 0.4 = 0.4
    // n^init (spin 0 = up): 2.6 + 0.7 + 1.2 = 4.5
    // n^init (spin 1 = dn): 1.4 + 0.8 + 1.3 = 3.5
    // V_NA: 3.0 + 1.5 + 1.5 = 6.0
    let mut ref_na_full = Vec::new();
    let mut ref_vna_full = Vec::new();

    for p in [1, 2, 3, 5] {
        let results = SimComm::run(p, |comm| {
            let r = comm.rank();
            let atom_part = Arc::new(AtomPartition::new(&s, &layout, &graph, p).unwrap());
            let grid_part = Arc::new(GridPartition::new(spec.divisions(), p).unwrap());
            let spheres =
                AtomSpheres::from_cutoffs(Arc::clone(&spec), &s, &cutoffs, atom_part, r).unwrap();
            let plan = SpherePlan::build(comm, Arc::clone(&grid_part), &spheres).unwrap();

            let cf = ConstantFields::build(comm, &s, &tables, &open_core, &spheres, &plan, 2, true)
                .unwrap();

            let int_na = cf.atomic_density.integral(comm, Spin::new(0)).unwrap();
            let int_pcc_up = cf.pcc_density.integral(comm, Spin::new(0)).unwrap();
            let int_pcc_dn = cf.pcc_density.integral(comm, Spin::new(1)).unwrap();
            let int_init_up = cf.initial_density.integral(comm, Spin::new(0)).unwrap();
            let int_init_dn = cf.initial_density.integral(comm, Spin::new(1)).unwrap();
            let v_na = cf.v_na.as_ref().unwrap();
            let int_vna = v_na.integral(comm, Spin::new(0)).unwrap();

            let na_full = cf.atomic_density.gather_full(comm, Spin::new(0)).unwrap();
            let vna_full = v_na.gather_full(comm, Spin::new(0)).unwrap();
            (
                int_na,
                int_pcc_up,
                int_pcc_dn,
                int_init_up,
                int_init_dn,
                int_vna,
                na_full,
                vna_full,
            )
        });

        if p == 1 {
            ref_na_full = results[0].6.clone();
            ref_vna_full = results[0].7.clone();
        }

        for (
            int_na,
            int_pcc_up,
            int_pcc_dn,
            int_init_up,
            int_init_dn,
            int_vna,
            na_full,
            vna_full,
        ) in results
        {
            assert!((int_na - 8.0).abs() < 1e-6, "P={p} int_na={int_na}");
            assert!(
                (int_pcc_up - 1.2).abs() < 1e-6,
                "P={p} int_pcc_up={int_pcc_up}"
            );
            assert!(
                (int_pcc_dn - 0.4).abs() < 1e-6,
                "P={p} int_pcc_dn={int_pcc_dn}"
            );
            assert!(
                (int_init_up - 4.5).abs() < 1e-6,
                "P={p} int_init_up={int_init_up}"
            );
            assert!(
                (int_init_dn - 3.5).abs() < 1e-6,
                "P={p} int_init_dn={int_init_dn}"
            );
            assert!((int_vna - 6.0).abs() < 1e-6, "P={p} int_vna={int_vna}");

            let max_na_diff =
                max_finite_residual(na_full.iter().zip(&ref_na_full).map(|(a, b)| (a - b).abs()));
            assert!(max_na_diff < 1e-13, "P={p} max_na_diff={max_na_diff}");

            let max_vna_diff = max_finite_residual(
                vna_full
                    .iter()
                    .zip(&ref_vna_full)
                    .map(|(a, b)| (a - b).abs()),
            );
            assert!(max_vna_diff < 1e-13, "P={p} max_vna_diff={max_vna_diff}");
        }
    }

    // Unpolarized (n_spin = 1): rejects non-Balanced opencore, and Balanced puts half per spin.
    let atom_part_1 = Arc::new(AtomPartition::new(&s, &layout, &graph, 1).unwrap());
    let grid_part_1 = Arc::new(GridPartition::new(spec.divisions(), 1).unwrap());
    let spheres_1 =
        AtomSpheres::from_cutoffs(Arc::clone(&spec), &s, &cutoffs, atom_part_1, 0).unwrap();
    let plan_1 = SpherePlan::build(&SelfComm, grid_part_1, &spheres_1).unwrap();
    assert!(matches!(
        build_pcc_density(&SelfComm, &s, &tables, &open_core, &spheres_1, &plan_1, 1),
        Err(GridError::InvalidParameter { .. })
    ));

    let balanced = vec![PccOpenCore::Balanced; 2];
    let cf_unpol = ConstantFields::build(
        &SelfComm, &s, &tables, &balanced, &spheres_1, &plan_1, 1, false,
    )
    .unwrap();
    assert!(cf_unpol.v_na.is_none());
    // Unpolarized PCC per-spin channel integrates to half of total (0.8 + 0.4 + 0.4) / 2 = 0.8.
    let pcc_half = cf_unpol
        .pcc_density
        .integral(&SelfComm, Spin::new(0))
        .unwrap();
    assert!((pcc_half - 0.8).abs() < 1e-6, "pcc_half={pcc_half}");
    // Unpolarized n^init per-spin channel integrates to half of total (4.0 + 1.5 + 2.5) / 2 = 4.0.
    let init_half = cf_unpol
        .initial_density
        .integral(&SelfComm, Spin::new(0))
        .unwrap();
    assert!((init_half - 4.0).abs() < 1e-6, "init_half={init_half}");
}

#[test]
fn real_dft_data_h2_na_integrates_to_valence_charge_and_v_na_is_short_range() {
    let data = dft_data_dir();
    let sp_h = SpeciesData::from_files(
        "H5.0-s1",
        false,
        &data.join("PAO"),
        &data.join("VPS/H_PBE19.vps"),
    )
    .unwrap();
    let tbl_h = SpeciesGridTables::from_species(&sp_h).unwrap();
    assert!((tbl_h.asymptotic_scale() - 1.0).abs() < 1e-3);
    assert_eq!(tbl_h.eval_v_na(sp_h.cutoff_radius() + 0.01), 0.0);
    assert!(
        tbl_h.eval_v_na(0.5) < 0.0,
        "neutral-atom potential inside core should be attractive"
    );

    // H2 molecule in a cluster box at 150 Ry (grid-poisson-xc.md §1.5).
    let positions = vec![[0.0, 0.0, 0.0], [0.0, 0.0, 1.4]];
    let cutoffs = [sp_h.cutoff_radius(); 2];
    let (s, grid) = GridSpec::for_cluster(
        positions,
        vec![SpeciesId::new(0); 2],
        vec![[0.5, 0.5]; 2],
        &cutoffs,
        150.0,
        None,
    )
    .unwrap();
    let spec = Arc::new(grid);
    let species = vec![sp_h];
    let tables = vec![tbl_h];
    let layout = OrbitalLayout::new(&s, &species).unwrap();
    let graph = PairGraph::from_species(&s, &species).unwrap();

    let atom_part = Arc::new(AtomPartition::new(&s, &layout, &graph, 1).unwrap());
    let grid_part = Arc::new(GridPartition::new(spec.divisions(), 1).unwrap());
    let spheres = AtomSpheres::from_cutoffs(Arc::clone(&spec), &s, &cutoffs, atom_part, 0).unwrap();
    let plan = SpherePlan::build(&SelfComm, grid_part, &spheres).unwrap();

    let n_a = build_atomic_density(&SelfComm, &s, &tables, &spheres, &plan).unwrap();
    let charge = n_a.integral(&SelfComm, Spin::new(0)).unwrap();
    // Two H atoms => valence charge = 2.0 (grid discretization error at 150 Ry is small).
    assert!(
        (charge - 2.0).abs() < 1e-3,
        "H2 n^a integral = {charge}, expected 2.0"
    );

    let v_na = build_v_na_grid(&SelfComm, &s, &tables, &spheres, &plan).unwrap();
    let v_na_int = v_na.integral(&SelfComm, Spin::new(0)).unwrap();
    assert!(v_na_int.is_finite() && v_na_int < 0.0);
}

#[test]
fn opencore_down_empty_atom_and_origin_translation_invariance() {
    let r_c = 4.0;
    let sp_down = SpeciesGridTables::from_tables(
        3.0,
        r_c,
        Some(gaussian_table(3.0, 1.2, r_c)),
        Some(gaussian_table(0.6, 1.5, r_c)),
        None,
    )
    .unwrap();
    let sp_empty = SpeciesGridTables::from_tables(0.0, r_c, None, None, None).unwrap();
    let tables = vec![sp_down, sp_empty];
    let open_core = vec![PccOpenCore::from_code(-1).unwrap(), PccOpenCore::Balanced];

    let lattice = [[11.0, 0.0, 0.0], [0.0, 11.0, 0.0], [0.0, 0.0, 11.0]];
    let pos0 = vec![[2.5, 3.0, 4.0], [7.0, 6.5, 5.5]];
    let shift = [1.37, -2.19, 0.83];
    let pos1: Vec<[f64; 3]> = pos0
        .iter()
        .map(|p| [p[0] + shift[0], p[1] + shift[1], p[2] + shift[2]])
        .collect();

    let build_na_and_pcc = |positions: Vec<[f64; 3]>| {
        let s = Structure::new(
            lattice,
            positions,
            vec![SpeciesId::new(0), SpeciesId::new(1)],
            vec![[1.5, 1.5], [0.0, 0.0]],
        )
        .unwrap();
        let spec = Arc::new(GridSpec::from_divisions(&s, [20, 20, 20], None).unwrap());
        let cutoffs = [r_c, r_c];
        let layout = OrbitalLayout::from_counts(vec![1, 1]);
        let graph = PairGraph::from_atom_cutoffs(&s, &cutoffs).unwrap();
        let atom_part = Arc::new(AtomPartition::new(&s, &layout, &graph, 1).unwrap());
        let grid_part = Arc::new(GridPartition::new(spec.divisions(), 1).unwrap());
        let spheres =
            AtomSpheres::from_cutoffs(Arc::clone(&spec), &s, &cutoffs, atom_part, 0).unwrap();
        let plan = SpherePlan::build(&SelfComm, grid_part, &spheres).unwrap();
        let na = build_atomic_density(&SelfComm, &s, &tables, &spheres, &plan).unwrap();
        let pcc =
            build_pcc_density(&SelfComm, &s, &tables, &open_core, &spheres, &plan, 2).unwrap();
        let init = build_initial_density(&SelfComm, &s, &tables, &spheres, &plan, 2).unwrap();
        (na, pcc, init)
    };

    let (na0, pcc0, init0) = build_na_and_pcc(pos0);
    let (na1, pcc1, _init1) = build_na_and_pcc(pos1);

    // PccOpenCore::Down puts all 0.6 into Spin(1) and 0.0 into Spin(0).
    assert!(pcc0.integral(&SelfComm, Spin::new(0)).unwrap().abs() < 1e-14);
    assert!((pcc0.integral(&SelfComm, Spin::new(1)).unwrap() - 0.6).abs() < 1e-5);
    // Empty atom contributes zero; total n^init matches [1.5, 1.5].
    assert!((init0.integral(&SelfComm, Spin::new(0)).unwrap() - 1.5).abs() < 1e-5);
    assert!((init0.integral(&SelfComm, Spin::new(1)).unwrap() - 1.5).abs() < 1e-5);

    // Translation invariance of default centroid origin (`grid-poisson-xc.md` §1.4, §7):
    // shifting all atoms shifts the grid origin by the same vector, leaving grid values identical.
    let max_shift_diff = max_finite_residual(
        na0.spin_slice(Spin::new(0))
            .iter()
            .zip(na1.spin_slice(Spin::new(0)))
            .map(|(a, b)| (a - b).abs()),
    );
    assert!(
        max_shift_diff < 1e-13,
        "origin translation residual = {max_shift_diff}"
    );
    let max_pcc_shift_diff = max_finite_residual(
        pcc0.spin_slice(Spin::new(1))
            .iter()
            .zip(pcc1.spin_slice(Spin::new(1)))
            .map(|(a, b)| (a - b).abs()),
    );
    assert!(
        max_pcc_shift_diff < 1e-13,
        "pcc origin translation residual = {max_pcc_shift_diff}"
    );
}

#[test]
fn atomic_density_is_normalized_by_the_plain_sum_over_all_table_points() {
    // `neutral-atom.md` §1.2: the constant is fixed by 4π Δ Σ r_i^3 n(r_i) with no cut at r_c,
    // so at a table point inside r_c the density is exactly the raw value times that constant.
    let data = dft_data_dir();
    let c = SpeciesData::from_files(
        "C5.0-s1p1",
        false,
        &data.join("PAO"),
        &data.join("VPS/C_PBE19.vps"),
    )
    .unwrap();
    let tables = SpeciesGridTables::from_species(&c).unwrap();
    let raw = c.pao().valence_density.as_ref().unwrap();
    let grid = *raw.grid();
    let plain_sum: f64 = (0..grid.len())
        .map(|i| grid.r(i).powi(3) * raw.values()[i])
        .sum();
    let scale = c.valence_charge() / (4.0 * PI * grid.dx() * plain_sum);

    let max_err = max_finite_residual(
        (0..grid.len())
            .filter(|&i| grid.r(i) < c.cutoff_radius())
            .map(|i| (tables.eval_atomic_density(grid.r(i)) - scale * raw.values()[i]).abs()),
    );
    assert!(max_err < 1e-14, "max|n^a - scale * raw| = {max_err:.3e}");
    assert_eq!(tables.eval_atomic_density(c.cutoff_radius()), 0.0);
}

#[test]
fn partial_core_of_the_atom_centered_term_is_tabulated_on_the_pao_grid() {
    // `grid-poisson-xc.md` §4.7: the grid terms interpolate the VPS table in ln r; E_xc^(0)
    // interpolates that function's values at the PAO grid points by the same rule.
    let data = dft_data_dir();
    let c = SpeciesData::from_files(
        "C5.0-s1p1",
        false,
        &data.join("PAO"),
        &data.join("VPS/C_PBE19.vps"),
    )
    .unwrap();
    let tables = SpeciesGridTables::from_species(&c).unwrap();
    let r_c = c.cutoff_radius();
    let vps = c
        .vps()
        .pcc_density
        .clone()
        .unwrap()
        .with_interpolation(Interpolation::CubicInLnR);
    let pao_grid = *c.pao().valence_density.as_ref().unwrap().grid();
    let values = (0..pao_grid.len())
        .map(|i| vps.eval(pao_grid.r(i)))
        .collect();
    let on_pao = RadialTable::new(pao_grid, values, InnerBehavior::EvenQuadratic)
        .unwrap()
        .with_interpolation(Interpolation::CubicInLnR);

    let mut largest_gap = 0.0f64;
    for i in 0..pao_grid.len() - 1 {
        let r = (pao_grid.r(i) * pao_grid.r(i + 1)).sqrt();
        if r >= r_c {
            break;
        }
        assert_eq!(tables.eval_pcc_density(r), vps.eval(r));
        assert_eq!(tables.eval_atom_centered_pcc_density(r), on_pao.eval(r));
        largest_gap = largest_gap.max((tables.eval_pcc_density(r) - on_pao.eval(r)).abs());
    }
    // The two tables are not the same function.
    assert!(largest_gap > 1e-8, "largest gap {largest_gap:.3e}");
    assert_eq!(tables.eval_atom_centered_pcc_density(r_c), 0.0);
}

#[test]
fn grid_v_na_matches_book_electrostatics_for_c_and_h() {
    // Regression test for shinaoka/sphaira-rs#46: `SpeciesGridTables::from_species` must build the
    // exact same radial `V^{na}_I(r)` (`neutral-atom.md` §1.3, §1.5 (i)-(iii)) as
    // `AtomicElectrostatics::build`.
    let data = dft_data_dir();
    for (basis, vps) in [
        ("C5.0-s1p1", "VPS/C_PBE19.vps"),
        ("H5.0-s1", "VPS/H_PBE19.vps"),
    ] {
        let sp = SpeciesData::from_files(basis, false, &data.join("PAO"), &data.join(vps)).unwrap();
        let grid_tbl = SpeciesGridTables::from_species(&sp).unwrap();
        let electro = sphaira_twocenter::AtomicElectrostatics::build(&sp).unwrap();
        let ds = grid_tbl.asymptotic_scale() - electro.asymptotic_scale;
        assert!(
            ds.abs() < 1e-14,
            "{basis}: asymptotic_scale diff {ds:+.3e} (grid vs AtomicElectrostatics)"
        );
        let electro_vna = electro.v_na.as_ref().unwrap();
        let rc = sp.cutoff_radius();
        let max_diff = max_finite_residual((1..500).map(|k| {
            let r = rc * (k as f64) / 500.0;
            (grid_tbl.eval_v_na(r) - electro_vna.eval(r)).abs()
        }));
        assert!(
            max_diff < 1e-14,
            "{basis}: max|V_na(grid) - V_na(electro)| = {max_diff:.3e}"
        );
        assert_eq!(grid_tbl.eval_v_na(rc), 0.0);
    }
}
