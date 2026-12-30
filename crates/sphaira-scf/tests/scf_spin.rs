//! Collinear spin-polarized SCF invariants on public data (`shinaoka/sphaira-rs#8`):
//!
//! 1. Non-magnetic equivalence: a closed-shell system (`H2`) run with `spin_polarized = true`
//!    reproduces the `spin_polarized = false` solution for `LSDA-CA`, `LSDA-PW` and `GGA-PBE`,
//!    with both `RMM-DIIS` and `RMM-DIISK`.
//! 2. Spin-flip symmetry: swapping the initial `[up, down]` electron counts gives the mirrored
//!    solution with identical total energy, swapped `Uxc0`/`Uxc1`, swapped per-atom spin
//!    populations and negated total spin moment, identical across rank counts (`SimComm`).
//! 3. `scf.pcc.opencore`: on an atom with partial core density (`C_PBE19`), `Up` and `Down`
//!    satisfy spin-flip symmetry and differ from `Balanced`.
//! 4. Spin-polarized `Band` SCF uses the spin-resolved Hamiltonian per k point and spin, reports
//!    per-channel band energies whose sum is `Uele`, and reproduces the non-magnetic solution.

use std::path::Path;

use sphaira_atomdata::SpeciesData;
use sphaira_comm::{Comm, SelfComm, SimComm, SpeciesId};
use sphaira_grid::{
    DEFAULT_LEBEDEV_POINTS, GgaGradientRule, OrbitalPrecision, PccOpenCore, XcFunctional,
    ZetaClampRule,
};
use sphaira_scf::{ClusterScf, IterationRecord, MixingMethod, MixingParams, ScfParams, SolverPath};
use sphaira_structure::{KGridMethod, Structure};
use sphaira_twocenter::VnaOverlapPrecision;

fn data_dir() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/DFT_DATA19")
}

fn h_species() -> SpeciesData {
    let data = data_dir();
    SpeciesData::from_files(
        "H5.0-s1",
        false,
        &data.join("PAO"),
        &data.join("VPS/H_PBE19.vps"),
    )
    .unwrap()
}

fn c_species() -> SpeciesData {
    let data = data_dir();
    SpeciesData::from_files(
        "C5.0-s1p1",
        false,
        &data.join("PAO"),
        &data.join("VPS/C_PBE19.vps"),
    )
    .unwrap()
}

fn run_one<C: Comm>(
    structure: &Structure,
    species: &[SpeciesData],
    params: ScfParams,
    comm: &C,
) -> (bool, IterationRecord) {
    let mut scf = ClusterScf::new(structure, species, params, comm).unwrap();
    let result = scf.run(comm, |_| {}).unwrap();
    (result.converged, result.history.last().unwrap().clone())
}

#[test]
fn non_magnetic_h2_spin_on_reproduces_spin_off() {
    let species = [h_species()];
    let structure = Structure::new(
        [[12.0, 0.0, 0.0], [0.0, 12.0, 0.0], [0.0, 0.0, 12.0]],
        vec![[0.0; 3], [1.4, 0.0, 0.0]],
        vec![SpeciesId::new(0); 2],
        vec![[0.5, 0.5]; 2],
    )
    .unwrap();

    for &(xc, method) in &[
        (XcFunctional::GgaPbe, MixingMethod::RmmDiis),
        (XcFunctional::GgaPbe, MixingMethod::RmmDiisk),
        (XcFunctional::LsdaCaPz, MixingMethod::RmmDiis),
        (XcFunctional::LsdaPw92, MixingMethod::RmmDiis),
    ] {
        let base = ScfParams {
            solver: SolverPath::Cluster,
            kgrid: [1, 1, 1],
            kgrid_method: KGridMethod::GCenter,
            xc,
            spin_polarized: false,
            pcc_open_core: Vec::new(),
            energy_cutoff_ry: 40.0,
            ngrid: None,
            grid_origin: None,
            temperature: 300.0,
            charge: 0.0,
            max_iterations: 40,
            criterion: 1e-10,
            vna_projector: true,
            n_lebedev: DEFAULT_LEBEDEV_POINTS,
            vna_overlap_precision: VnaOverlapPrecision::F32,
            orbital_precision: OrbitalPrecision::F64,
            zeta_clamp: ZetaClampRule::default(),
            gga_gradient: GgaGradientRule::Voronoi,
            gga_voronoi_coefficients: None,
            mixing: MixingParams {
                method,
                start_pulay: 5,
                history: 10,
                ..MixingParams::default()
            },
        };
        let mut spin_on = base.clone();
        spin_on.spin_polarized = true;

        let (conv_off, rec_off) = run_one(&structure, &species, base, &SelfComm);
        let (conv_on, rec_on) = run_one(&structure, &species, spin_on, &SelfComm);
        assert!(conv_off, "{xc:?}/{method:?} spin off did not converge");
        assert!(conv_on, "{xc:?}/{method:?} spin on did not converge");

        for ((label, off), (_, on)) in rec_off
            .energy
            .labeled()
            .iter()
            .zip(rec_on.energy.labeled().iter())
        {
            assert!(
                (off - on).abs() < 1e-10,
                "{xc:?}/{method:?} {label}: spin_off={off:.12} spin_on={on:.12} diff={:+.3e}",
                on - off
            );
        }
        assert!(
            (rec_on.energy.total() - rec_on.energy.harris_total()).abs() < 1e-9,
            "{xc:?}/{method:?}: Harris-Utot mismatch"
        );
        assert!(
            rec_on.total_spin_moment.abs() < 1e-12,
            "{xc:?}/{method:?}: M = {}",
            rec_on.total_spin_moment
        );
        for &[up, dn] in &rec_on.spin_populations {
            assert!((up - 0.5).abs() < 1e-9 && (dn - 0.5).abs() < 1e-9);
        }
    }
}

#[test]
fn spin_flip_symmetry_hydrogen_atom_and_distributed_consistency() {
    let species = [h_species()];
    let make_structure = |init: [f64; 2]| {
        Structure::new(
            [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]],
            vec![[0.0; 3]],
            vec![SpeciesId::new(0)],
            vec![init],
        )
        .unwrap()
    };
    let s_up = make_structure([1.0, 0.0]);
    let s_dn = make_structure([0.0, 1.0]);

    // LSDA-CA clamps `|ζ| > 1 -> ±(1 - 1e-15)`, which is spin-flip symmetric even at full
    // polarization (`|ζ| = 1` on a 1-electron H atom). LSDA-PW and GGA-PBE use the default
    // symmetric clamp at ±0.999999 (`ZetaClampRule::default()`), covered separately below.
    let params = ScfParams {
        solver: SolverPath::Cluster,
        kgrid: [1, 1, 1],
        kgrid_method: KGridMethod::GCenter,
        xc: XcFunctional::LsdaCaPz,
        spin_polarized: true,
        pcc_open_core: Vec::new(),
        energy_cutoff_ry: 40.0,
        ngrid: None,
        grid_origin: None,
        temperature: 300.0,
        charge: 0.0,
        max_iterations: 40,
        criterion: 1e-10,
        vna_projector: true,
        n_lebedev: DEFAULT_LEBEDEV_POINTS,
        vna_overlap_precision: VnaOverlapPrecision::F32,
        orbital_precision: OrbitalPrecision::F64,
        zeta_clamp: ZetaClampRule::default(),
        gga_gradient: GgaGradientRule::Voronoi,
        gga_voronoi_coefficients: None,
        mixing: MixingParams {
            method: MixingMethod::RmmDiisk,
            start_pulay: 4,
            history: 10,
            ..MixingParams::default()
        },
    };

    let (conv_u, rec_u) = run_one(&s_up, &species, params.clone(), &SelfComm);
    let (conv_d, rec_d) = run_one(&s_dn, &species, params.clone(), &SelfComm);
    assert!(conv_u && conv_d);

    // One electron in one s orbital => |M| = 1 muB.
    assert!(
        (rec_u.total_spin_moment - 1.0).abs() < 1e-6,
        "M_up = {}",
        rec_u.total_spin_moment
    );
    assert!(
        (rec_u.total_spin_moment + rec_d.total_spin_moment).abs() < 1e-12,
        "spin-flip M: {} vs {}",
        rec_u.total_spin_moment,
        rec_d.total_spin_moment
    );
    assert!(
        (rec_u.energy.total() - rec_d.energy.total()).abs() < 1e-12,
        "Utot diff = {:+.3e} (u={:.15} d={:.15}), iter u={} d={}, Uxc u=({:.12},{:.12}) d=({:.12},{:.12}), Uele diff={:+.3e}",
        rec_u.energy.total() - rec_d.energy.total(),
        rec_u.energy.total(),
        rec_d.energy.total(),
        rec_u.iteration,
        rec_d.iteration,
        rec_u.energy.u_xc0,
        rec_u.energy.u_xc1,
        rec_d.energy.u_xc0,
        rec_d.energy.u_xc1,
        rec_u.energy.u_ele - rec_d.energy.u_ele,
    );
    assert!((rec_u.energy.u_ele - rec_d.energy.u_ele).abs() < 1e-12);
    assert!((rec_u.energy.u_xc0 - rec_d.energy.u_xc1).abs() < 1e-12);
    assert!((rec_u.energy.u_xc1 - rec_d.energy.u_xc0).abs() < 1e-12);
    assert!(
        (rec_u.energy.u_xc0 - rec_u.energy.u_xc1).abs() > 1e-2,
        "spin-polarized H atom must have distinct Uxc0 and Uxc1"
    );
    assert!((rec_u.spin_populations[0][0] - rec_d.spin_populations[0][1]).abs() < 1e-12);
    assert!((rec_u.spin_populations[0][1] - rec_d.spin_populations[0][0]).abs() < 1e-12);
    assert!((rec_u.energy.total() - rec_u.energy.harris_total()).abs() < 1e-9);

    // Bitwise repeatability on 1 rank and agreement across rank counts (including empty ranks).
    let (_, rec_u_repeat) = run_one(&s_up, &species, params.clone(), &SelfComm);
    assert_eq!(rec_u.energy, rec_u_repeat.energy);
    for p in [2, 3] {
        for (conv, rec) in SimComm::run(p, |comm| run_one(&s_up, &species, params.clone(), comm)) {
            assert!(conv, "P = {p}");
            assert!(
                (rec.energy.total() - rec_u.energy.total()).abs() < 1e-11,
                "P = {p}"
            );
            assert!(
                (rec.total_spin_moment - rec_u.total_spin_moment).abs() < 1e-11,
                "P = {p}"
            );
        }
    }
}

#[test]
fn default_symmetric_clamp_keeps_hydrogen_spin_flip_symmetry_for_lsda_pw_and_gga_pbe() {
    let species = [h_species()];
    let make_structure = |init: [f64; 2]| {
        Structure::new(
            [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]],
            vec![[0.0; 3]],
            vec![SpeciesId::new(0)],
            vec![init],
        )
        .unwrap()
    };
    let s_up = make_structure([1.0, 0.0]);
    let s_dn = make_structure([0.0, 1.0]);

    for xc in [XcFunctional::LsdaPw92, XcFunctional::GgaPbe] {
        let params = ScfParams {
            solver: SolverPath::Cluster,
            kgrid: [1, 1, 1],
            kgrid_method: KGridMethod::GCenter,
            xc,
            spin_polarized: true,
            pcc_open_core: Vec::new(),
            energy_cutoff_ry: 40.0,
            ngrid: None,
            grid_origin: None,
            temperature: 300.0,
            charge: 0.0,
            max_iterations: 40,
            criterion: 1e-10,
            vna_projector: true,
            n_lebedev: DEFAULT_LEBEDEV_POINTS,
            vna_overlap_precision: VnaOverlapPrecision::F32,
            orbital_precision: OrbitalPrecision::F64,
            zeta_clamp: ZetaClampRule::default(),
            gga_gradient: GgaGradientRule::Voronoi,
            gga_voronoi_coefficients: None,
            mixing: MixingParams {
                method: MixingMethod::RmmDiisk,
                start_pulay: 4,
                history: 10,
                ..MixingParams::default()
            },
        };
        let (conv_u, rec_u) = run_one(&s_up, &species, params.clone(), &SelfComm);
        let (conv_d, rec_d) = run_one(&s_dn, &species, params.clone(), &SelfComm);
        assert!(conv_u && conv_d, "{xc:?}: H spin-flip did not converge");
        let d_utot = rec_u.energy.total() - rec_d.energy.total();
        let d_uele = rec_u.energy.u_ele - rec_d.energy.u_ele;
        eprintln!("{xc:?}: H [1,0] vs [0,1] Utot diff={d_utot:+.3e} Uele diff={d_uele:+.3e}");
        assert!(
            d_utot.abs() < 1e-10,
            "{xc:?}: Utot diff {d_utot:+.3e} (u={:.15}, d={:.15})",
            rec_u.energy.total(),
            rec_d.energy.total()
        );
        assert!(
            d_uele.abs() < 1e-10,
            "{xc:?}: Uele diff {d_uele:+.3e} (u={:.15}, d={:.15})",
            rec_u.energy.u_ele,
            rec_d.energy.u_ele
        );
        assert!((rec_u.energy.u_xc0 - rec_d.energy.u_xc1).abs() < 1e-10);
        assert!((rec_u.energy.u_xc1 - rec_d.energy.u_xc0).abs() < 1e-10);
        assert!((rec_u.total_spin_moment + rec_d.total_spin_moment).abs() < 1e-10);
    }
}

#[test]
fn hydrogen_utot_with_default_bound_is_close_to_unbounded() {
    let species = [h_species()];
    let structure = Structure::new(
        [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]],
        vec![[0.0; 3]],
        vec![SpeciesId::new(0)],
        vec![[1.0, 0.0]],
    )
    .unwrap();
    for xc in [XcFunctional::LsdaPw92, XcFunctional::GgaPbe] {
        let mut params = ScfParams {
            solver: SolverPath::Cluster,
            kgrid: [1, 1, 1],
            kgrid_method: KGridMethod::GCenter,
            xc,
            spin_polarized: true,
            pcc_open_core: Vec::new(),
            energy_cutoff_ry: 40.0,
            ngrid: None,
            grid_origin: None,
            temperature: 300.0,
            charge: 0.0,
            max_iterations: 40,
            criterion: 1e-10,
            vna_projector: true,
            n_lebedev: DEFAULT_LEBEDEV_POINTS,
            vna_overlap_precision: VnaOverlapPrecision::F32,
            orbital_precision: OrbitalPrecision::F64,
            zeta_clamp: ZetaClampRule::default(),
            gga_gradient: GgaGradientRule::Voronoi,
            gga_voronoi_coefficients: None,
            mixing: MixingParams {
                method: MixingMethod::RmmDiisk,
                start_pulay: 4,
                history: 10,
                ..MixingParams::default()
            },
        };
        let (conv_default, rec_default) = run_one(&structure, &species, params.clone(), &SelfComm);
        params.zeta_clamp = ZetaClampRule::symmetric(1.0);
        let (conv_one, rec_one) = run_one(&structure, &species, params, &SelfComm);
        assert!(
            conv_default && conv_one,
            "{xc:?}: H default={conv_default} bound1={conv_one}"
        );
        let diff = rec_default.energy.total() - rec_one.energy.total();
        eprintln!(
            "{xc:?}: H Utot default={:.12} bound1={:.12} diff={diff:+.3e}",
            rec_default.energy.total(),
            rec_one.energy.total()
        );
        assert!(
            diff.abs() < 2e-6,
            "{xc:?}: H Utot default - bound1 = {diff:+.3e}"
        );
    }
}

#[test]
fn pcc_open_core_spin_flip_symmetry_and_distinct_from_balanced() {
    let species = [c_species()];
    assert!(
        species[0].vps().pcc_density.is_some(),
        "C_PBE19 must carry a partial core density"
    );
    let make_structure = |init: [f64; 2]| {
        Structure::new(
            [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]],
            vec![[0.0; 3]],
            vec![SpeciesId::new(0)],
            vec![init],
        )
        .unwrap()
    };
    let make_params = |oc: PccOpenCore| ScfParams {
        solver: SolverPath::Cluster,
        kgrid: [1, 1, 1],
        kgrid_method: KGridMethod::GCenter,
        xc: XcFunctional::LsdaCaPz,
        spin_polarized: true,
        pcc_open_core: vec![oc],
        energy_cutoff_ry: 40.0,
        ngrid: None,
        grid_origin: None,
        temperature: 1000.0,
        charge: 0.0,
        max_iterations: 40,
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
            history: 10,
            ..MixingParams::default()
        },
    };

    let (conv_up, rec_up) = run_one(
        &make_structure([3.0, 1.0]),
        &species,
        make_params(PccOpenCore::Up),
        &SelfComm,
    );
    let (conv_dn, rec_dn) = run_one(
        &make_structure([1.0, 3.0]),
        &species,
        make_params(PccOpenCore::Down),
        &SelfComm,
    );
    let (conv_bal, rec_bal) = run_one(
        &make_structure([3.0, 1.0]),
        &species,
        make_params(PccOpenCore::Balanced),
        &SelfComm,
    );
    assert!(conv_up && conv_dn && conv_bal);

    // Swapping both initial spins and open-core sign yields the mirrored solution.
    assert!((rec_up.energy.total() - rec_dn.energy.total()).abs() < 1e-10);
    assert!((rec_up.energy.u_xc0 - rec_dn.energy.u_xc1).abs() < 1e-10);
    assert!((rec_up.energy.u_xc1 - rec_dn.energy.u_xc0).abs() < 1e-10);
    assert!((rec_up.total_spin_moment + rec_dn.total_spin_moment).abs() < 1e-10);
    // Open-core PCC genuinely changes the spin-polarized XC energy relative to balanced PCC.
    assert!(
        (rec_up.energy.total() - rec_bal.energy.total()).abs() > 1e-4,
        "opencore Up ({:.8}) should differ from Balanced ({:.8})",
        rec_up.energy.total(),
        rec_bal.energy.total()
    );
}

#[test]
fn non_magnetic_h2_spin_on_reproduces_spin_off_on_band_path() {
    let species = [h_species()];
    let structure = Structure::new(
        [[7.0, 0.8, 0.0], [0.0, 7.0, 0.0], [0.0, 0.0, 7.0]],
        vec![[0.0, 0.0, 0.0], [1.4, 0.2, 0.0]],
        vec![SpeciesId::new(0); 2],
        vec![[0.5, 0.5]; 2],
    )
    .unwrap();
    let base = ScfParams {
        solver: SolverPath::Band,
        kgrid: [2, 2, 2],
        kgrid_method: KGridMethod::Regular,
        xc: XcFunctional::GgaPbe,
        spin_polarized: false,
        pcc_open_core: Vec::new(),
        energy_cutoff_ry: 40.0,
        ngrid: Some([8, 8, 8]),
        grid_origin: None,
        temperature: 300.0,
        charge: 0.0,
        max_iterations: 60,
        criterion: 1e-7,
        vna_projector: true,
        n_lebedev: DEFAULT_LEBEDEV_POINTS,
        vna_overlap_precision: VnaOverlapPrecision::F32,
        orbital_precision: OrbitalPrecision::F64,
        zeta_clamp: ZetaClampRule::default(),
        gga_gradient: GgaGradientRule::Voronoi,
        gga_voronoi_coefficients: None,
        mixing: MixingParams {
            method: MixingMethod::RmmDiisk,
            init_weight: 0.3,
            min_weight: 0.001,
            max_weight: 0.7,
            history: 5,
            start_pulay: 5,
            every_pulay: 1,
            kerker_factor: None,
        },
    };
    let mut spin_on = base.clone();
    spin_on.spin_polarized = true;

    let (conv_off, rec_off) = run_one(&structure, &species, base, &SelfComm);
    let (conv_on, rec_on) = run_one(&structure, &species, spin_on, &SelfComm);
    assert!(
        conv_off && conv_on,
        "spin off {conv_off}, spin on {conv_on}"
    );

    for ((label, off), (_, on)) in rec_off
        .energy
        .labeled()
        .iter()
        .zip(rec_on.energy.labeled().iter())
    {
        assert!(
            (off - on).abs() < 1e-8,
            "{label}: spin_off={off:.12} spin_on={on:.12} diff={:+.3e}",
            on - off
        );
    }
    assert!(
        (rec_on.band_energy_spin[0] - rec_on.band_energy_spin[1]).abs() < 1e-12,
        "non-magnetic Band channels differ: {:?}",
        rec_on.band_energy_spin
    );
    assert_eq!(
        rec_on.band_energy_spin[0] + rec_on.band_energy_spin[1],
        rec_on.energy.u_ele
    );
    assert!(
        (rec_on.energy.total() - rec_on.energy.harris_total()).abs() < 1e-8,
        "Harris-Utot mismatch: {:+.3e}",
        rec_on.energy.harris_total() - rec_on.energy.total()
    );
    assert!(rec_on.total_spin_moment.abs() < 1e-12);
    for &[up, dn] in &rec_on.spin_populations {
        assert!((up - 0.5).abs() < 1e-9 && (dn - 0.5).abs() < 1e-9);
    }
}

#[test]
fn spin_polarized_band_path_reports_per_channel_band_energies() {
    let species = [h_species()];
    let make_structure = |init: [f64; 2]| {
        Structure::new(
            [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]],
            vec![[0.0; 3]],
            vec![SpeciesId::new(0)],
            vec![init],
        )
        .unwrap()
    };
    let params = ScfParams {
        solver: SolverPath::Band,
        kgrid: [2, 1, 1],
        kgrid_method: KGridMethod::Regular,
        xc: XcFunctional::LsdaCaPz,
        spin_polarized: true,
        pcc_open_core: Vec::new(),
        energy_cutoff_ry: 40.0,
        ngrid: None,
        grid_origin: None,
        temperature: 300.0,
        charge: 0.0,
        max_iterations: 40,
        criterion: 1e-10,
        vna_projector: true,
        n_lebedev: DEFAULT_LEBEDEV_POINTS,
        vna_overlap_precision: VnaOverlapPrecision::F32,
        orbital_precision: OrbitalPrecision::F64,
        zeta_clamp: ZetaClampRule::default(),
        gga_gradient: GgaGradientRule::Voronoi,
        gga_voronoi_coefficients: None,
        mixing: MixingParams {
            method: MixingMethod::RmmDiisk,
            start_pulay: 4,
            history: 10,
            ..MixingParams::default()
        },
    };

    let (conv_u, rec_u) = run_one(
        &make_structure([1.0, 0.0]),
        &species,
        params.clone(),
        &SelfComm,
    );
    let (conv_d, rec_d) = run_one(&make_structure([0.0, 1.0]), &species, params, &SelfComm);
    assert!(conv_u && conv_d, "converged: up={conv_u} down={conv_d}");

    let [up, down] = rec_u.band_energy_spin;
    assert!(
        (up - down).abs() > 1e-2,
        "fully polarized H must have distinct channel band energies: up={up:.12} down={down:.12}"
    );
    assert_eq!(up + down, rec_u.energy.u_ele);
    assert!((rec_u.energy.u_ele - rec_d.energy.u_ele).abs() < 1e-10);
    assert!((up - rec_d.band_energy_spin[1]).abs() < 1e-10);
    assert!((down - rec_d.band_energy_spin[0]).abs() < 1e-10);
    assert!((rec_u.energy.total() - rec_d.energy.total()).abs() < 1e-10);
    assert!(
        (rec_u.energy.total() - rec_u.energy.harris_total()).abs() < 1e-9,
        "Harris-Utot mismatch: {:+.3e}",
        rec_u.energy.harris_total() - rec_u.energy.total()
    );
    assert!((rec_u.total_spin_moment - 1.0).abs() < 1e-6);
    assert!((rec_d.total_spin_moment + 1.0).abs() < 1e-6);
}
