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
