//! H2 SCF on public data: identical for every rank count and bitwise for repeated runs
//! (`data-structures.md` §7.3, §9). A small box and a coarse grid; the comparison with the
//! reference output is in `sphaira-cli`.

use std::path::Path;

use sphaira_atomdata::SpeciesData;
use sphaira_comm::{Comm, SelfComm, SimComm, SpeciesId};
use sphaira_grid::{
    DEFAULT_LEBEDEV_POINTS, GgaGradientRule, OrbitalPrecision, XcFunctional, ZetaClampRule,
};
use sphaira_scf::{EnergyTerms, MixingMethod, MixingParams, Scf, ScfParams, SolverPath};
use sphaira_structure::{KGridMethod, Structure};
use sphaira_twocenter::VnaOverlapPrecision;

fn run<C: Comm>(comm: &C) -> (bool, Vec<EnergyTerms>, Vec<Vec<f64>>) {
    let data = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/DFT_DATA19");
    let species = [SpeciesData::from_files(
        "H5.0-s1",
        false,
        &data.join("PAO"),
        &data.join("VPS/H_PBE19.vps"),
    )
    .unwrap()];
    let structure = Structure::new(
        [[12.0, 0.0, 0.0], [0.0, 12.0, 0.0], [0.0, 0.0, 12.0]],
        vec![[0.0; 3], [1.4, 0.0, 0.0]],
        vec![SpeciesId::new(0); 2],
        vec![[0.5, 0.5]; 2],
    )
    .unwrap();
    let params = ScfParams {
        xc: XcFunctional::GgaPbe,
        spin_polarized: false,
        pcc_open_core: Vec::new(),
        solver: SolverPath::Cluster,
        kgrid: [1, 1, 1],
        kgrid_method: KGridMethod::GCenter,
        energy_cutoff_ry: 40.0,
        ngrid: None,
        grid_origin: None,
        temperature: 300.0,
        charge: 0.0,
        max_iterations: 20,
        criterion: 1e-9,
        vna_projector: true,
        n_lebedev: DEFAULT_LEBEDEV_POINTS,
        vna_overlap_precision: VnaOverlapPrecision::F32,
        orbital_precision: OrbitalPrecision::F64,
        zeta_clamp: ZetaClampRule::default(),
        gga_gradient: GgaGradientRule::Voronoi,
        gga_voronoi_coefficients: None,
        mixing: MixingParams {
            method: MixingMethod::RmmDiis,
            start_pulay: 5,
            ..MixingParams::default()
        },
    };
    let mut scf = Scf::new(&structure, &species, params, comm).unwrap();
    let result = scf.run(comm, |_| {}).unwrap();
    (
        result.converged,
        result.history.iter().map(|r| r.energy).collect(),
        result
            .history
            .iter()
            .map(|r| r.populations.clone())
            .collect(),
    )
}

#[test]
fn h2_scf_converges_and_agrees_for_every_rank_count() {
    let (converged, reference, populations) = run(&SelfComm);
    assert!(converged);
    let last = reference.last().unwrap();
    assert!((last.total() - last.harris_total()).abs() < 1e-8);
    assert_eq!(
        run(&SelfComm).1,
        reference,
        "repeated runs are bitwise equal"
    );
    // Two equivalent atoms share the two electrons.
    for atoms in &populations {
        assert!(
            atoms.iter().all(|&q| (q - 1.0).abs() < 1e-8),
            "{populations:?}"
        );
    }

    for p in [2, 3, 5] {
        for (converged, history, atoms) in SimComm::run(p, run) {
            assert!(converged, "P = {p}");
            assert_eq!(history.len(), reference.len(), "P = {p}");
            for (a, b) in atoms.concat().iter().zip(populations.concat()) {
                assert!((a - b).abs() < 1e-11, "P = {p}");
            }
            for (a, b) in history.iter().zip(&reference) {
                assert!((a.total() - b.total()).abs() < 1e-11, "P = {p}");
                assert!((a.u_ele - b.u_ele).abs() < 1e-11, "P = {p}");
            }
        }
    }
}

#[test]
fn lebedev_order_setting_reaches_scf_energy_forces_and_stress() {
    let data = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/DFT_DATA19");
    let species = [SpeciesData::from_files(
        "H5.0-s1",
        false,
        &data.join("PAO"),
        &data.join("VPS/H_PBE19.vps"),
    )
    .unwrap()];
    let structure = Structure::new(
        [[12.0, 0.0, 0.0], [0.0, 12.0, 0.0], [0.0, 0.0, 12.0]],
        vec![[0.0; 3], [1.4, 0.0, 0.0]],
        vec![SpeciesId::new(0); 2],
        vec![[0.5, 0.5]; 2],
    )
    .unwrap();
    let run = |n_lebedev: usize| {
        let params = ScfParams {
            xc: XcFunctional::GgaPbe,
            spin_polarized: false,
            pcc_open_core: Vec::new(),
            solver: SolverPath::Cluster,
            kgrid: [1, 1, 1],
            kgrid_method: KGridMethod::GCenter,
            energy_cutoff_ry: 40.0,
            ngrid: None,
            grid_origin: None,
            temperature: 300.0,
            charge: 0.0,
            max_iterations: 20,
            criterion: 1e-9,
            vna_projector: true,
            n_lebedev,
            vna_overlap_precision: VnaOverlapPrecision::F32,
            orbital_precision: OrbitalPrecision::F64,
            zeta_clamp: ZetaClampRule::default(),
            gga_gradient: GgaGradientRule::Voronoi,
            gga_voronoi_coefficients: None,
            mixing: MixingParams {
                method: MixingMethod::RmmDiis,
                start_pulay: 5,
                ..MixingParams::default()
            },
        };
        let mut scf = Scf::new(&structure, &species, params, &SelfComm).unwrap();
        let result = scf.run(&SelfComm, |_| {}).unwrap();
        assert!(result.converged);
        let energy = result.history.last().unwrap().energy;
        let (forces, stress) = scf.forces_and_stress(&result, &SelfComm).unwrap();
        (energy, forces, stress)
    };
    let (e590, f590, s590) = run(DEFAULT_LEBEDEV_POINTS);
    let (e50, f50, s50) = run(50);

    // The angular order changes only the atom-centered XC correction and its force/stress terms.
    assert!((e50.u_xc0 - e590.u_xc0).abs() > 1e-8);
    assert!((e50.u_xc1 - e590.u_xc1).abs() > 1e-8);
    for (name, (a, b)) in [
        ("Uele", (e50.u_ele, e590.u_ele)),
        ("Ukin", (e50.u_kin, e590.u_kin)),
        ("UH0", (e50.u_h0, e590.u_h0)),
        ("UH1", (e50.u_h1, e590.u_h1)),
        ("Una", (e50.u_na, e590.u_na)),
        ("Unl", (e50.u_nl, e590.u_nl)),
        ("Ucore", (e50.u_core, e590.u_core)),
    ] {
        assert!((a - b).abs() < 1e-9, "{name}: N=50 {a} vs 590 {b}");
    }
    let max_force_diff = f50
        .atomic_xc
        .iter()
        .zip(&f590.atomic_xc)
        .flat_map(|(a, b)| (0..3).map(move |i| (a[i] - b[i]).abs()))
        .fold(0.0f64, f64::max);
    assert!(
        max_force_diff > 1e-9,
        "AtomicXc force unchanged: {max_force_diff:.3e}"
    );
    let max_stress_diff = s50
        .atomic_xc_quadrature
        .as_flattened()
        .iter()
        .zip(s590.atomic_xc_quadrature.as_flattened())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f64, f64::max);
    assert!(
        max_stress_diff > 1e-9,
        "AtomicXcQuadrature stress unchanged: {max_stress_diff:.3e}"
    );
}

#[test]
fn cluster_scf_alias_matches_scf() {
    fn check<'a>(
        structure: &'a Structure,
        species: &'a [SpeciesData],
        params: ScfParams,
        comm: &SelfComm,
    ) -> Result<Scf<'a>, sphaira_scf::ScfError> {
        let scf: sphaira_scf::ClusterScf<'a> =
            sphaira_scf::ClusterScf::new(structure, species, params, comm)?;
        Ok(scf)
    }
    let _ = check;
    let _: fn(sphaira_scf::driver::ClusterScf<'_>) -> Scf<'_> = |s| s;
}

#[test]
fn lda_accepts_a_non_reduced_grid_basis_that_gga_rejects() {
    let data = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/DFT_DATA19");
    let species = [SpeciesData::from_files(
        "H5.0-s1",
        false,
        &data.join("PAO"),
        &data.join("VPS/H_PBE19.vps"),
    )
    .unwrap()];
    let structure = Structure::new(
        [[8.0, 0.0, 0.0], [0.0, 8.0, 0.0], [20.0, 0.5, 8.0]],
        vec![[1.0, 1.0, 1.0], [2.4, 1.0, 1.0]],
        vec![SpeciesId::new(0); 2],
        vec![[0.5, 0.5]; 2],
    )
    .unwrap();
    let params = ScfParams {
        xc: XcFunctional::LdaCaPz,
        spin_polarized: false,
        pcc_open_core: Vec::new(),
        solver: SolverPath::Cluster,
        kgrid: [1, 1, 1],
        kgrid_method: KGridMethod::GCenter,
        energy_cutoff_ry: 0.0,
        ngrid: Some([4, 4, 4]),
        grid_origin: None,
        temperature: 300.0,
        charge: 0.0,
        max_iterations: 1,
        criterion: 1e-9,
        vna_projector: true,
        n_lebedev: DEFAULT_LEBEDEV_POINTS,
        vna_overlap_precision: VnaOverlapPrecision::F32,
        orbital_precision: OrbitalPrecision::F64,
        zeta_clamp: ZetaClampRule::default(),
        gga_gradient: GgaGradientRule::Voronoi,
        gga_voronoi_coefficients: None,
        mixing: MixingParams::default(),
    };
    let mut scf = Scf::new(&structure, &species, params.clone(), &SelfComm).unwrap();
    assert!(scf.gga_gradient().is_none());
    let result = scf.run(&SelfComm, |_| {}).unwrap();
    assert_eq!(result.history.len(), 1);

    let mut gga = params;
    gga.xc = XcFunctional::GgaPbe;
    assert!(Scf::new(&structure, &species, gga, &SelfComm).is_err());
}
