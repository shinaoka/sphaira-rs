//! Band SCF on public data (`H5.0-s1`, `H_PBE19.vps`) with `Kerker` and `RMM-DIISK`:
//! - results independent of the k-task partition and of `P` (including empty ranks),
//! - bitwise repeatability for repeated runs,
//! - `Band` with `1 1 1` k-grid switching to the real `Cluster` path,
//! - `Kerker`, `RMM-DIISK` and `RMM-DIIS` converging to the same total energy (`data-structures.md`
//!   §6.4, §6.5, §7.3, §9; `kpoints-bloch.md`).

use std::path::Path;

use sphaira_atomdata::SpeciesData;
use sphaira_comm::{Comm, SelfComm, SimComm, SpeciesId};
use sphaira_grid::{
    DEFAULT_LEBEDEV_POINTS, GgaGradientRule, OrbitalPrecision, XcFunctional, ZetaClampRule,
};
use sphaira_scf::{EnergyTerms, MixingMethod, MixingParams, Scf, ScfParams, SolverPath};
use sphaira_structure::{KGridMethod, KTaskPartition, Structure};
use sphaira_twocenter::VnaOverlapPrecision;

fn periodic_system() -> (Vec<SpeciesData>, Structure) {
    let data = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/DFT_DATA19");
    let species = vec![
        SpeciesData::from_files(
            "H5.0-s1",
            false,
            &data.join("PAO"),
            &data.join("VPS/H_PBE19.vps"),
        )
        .unwrap(),
    ];
    // Skewed periodic cell with two H atoms (4 reduced k points on a 2x2x2 Regular mesh).
    let structure = Structure::new(
        [[7.0, 0.8, 0.0], [0.0, 7.0, 0.0], [0.0, 0.0, 7.0]],
        vec![[0.0, 0.0, 0.0], [1.4, 0.2, 0.0]],
        vec![SpeciesId::new(0); 2],
        vec![[0.5, 0.5]; 2],
    )
    .unwrap();
    (species, structure)
}

fn band_params(method: MixingMethod, kgrid: [usize; 3], kgrid_method: KGridMethod) -> ScfParams {
    ScfParams {
        spin_polarized: false,
        pcc_open_core: Vec::new(),
        xc: XcFunctional::GgaPbe,
        solver: SolverPath::Band,
        kgrid,
        kgrid_method,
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
            method,
            init_weight: 0.3,
            min_weight: 0.001,
            max_weight: 0.7,
            history: 5,
            start_pulay: 5,
            every_pulay: 1,
            kerker_factor: None,
        },
    }
}

fn run_with<C: Comm>(
    species: &[SpeciesData],
    structure: &Structure,
    params: ScfParams,
    k_owners: Option<Vec<usize>>,
    comm: &C,
) -> (bool, Vec<EnergyTerms>, Vec<f64>) {
    let mut scf = Scf::new(structure, species, params, comm).unwrap();
    let result = match k_owners {
        Some(owners) => {
            let tasks = KTaskPartition::from_k_owners(owners, 1, comm.size()).unwrap();
            scf.run_with_k_partition(tasks, comm, |_| {}).unwrap()
        }
        None => scf.run(comm, |_| {}).unwrap(),
    };
    (
        result.converged,
        result.history.iter().map(|r| r.energy).collect(),
        result.history.iter().map(|r| r.norm_rd).collect(),
    )
}

#[test]
fn band_scf_independent_of_k_partition_and_rank_count() {
    let (species, structure) = periodic_system();
    // 2x2x2 Regular mesh has 4 reduced k points (0 TRIM, 4 pairs of weight 2).
    let params = band_params(MixingMethod::RmmDiisk, [2, 2, 2], KGridMethod::Regular);
    let (converged, reference, ref_norms) =
        run_with(&species, &structure, params.clone(), None, &SelfComm);
    assert!(converged);
    let last = reference.last().unwrap();
    assert!(
        (last.total() - last.harris_total()).abs() < 1e-8,
        "Utot vs Harris: {:e}",
        (last.total() - last.harris_total()).abs()
    );

    // Repeated run on the same rank count is bitwise identical.
    assert_eq!(
        run_with(&species, &structure, params.clone(), None, &SelfComm).1,
        reference,
        "repeated runs must be bitwise identical"
    );

    // Same results across rank counts P = 2, 3, 5 (P = 3 > n_atoms = 2; P = 5 > n_k = 4).
    for p in [2, 3, 5] {
        for (conv, hist, norms) in SimComm::run(p, |comm| {
            run_with(&species, &structure, params.clone(), None, comm)
        }) {
            assert!(conv, "P = {p}");
            assert_eq!(hist.len(), reference.len(), "P = {p}");
            for (idx, (a, b)) in hist.iter().zip(&reference).enumerate() {
                let iter_num = idx + 1;
                // Before Pulay starts, every step is well-conditioned and matches to 1e-12;
                // once the small Pulay Gram matrix becomes nearly rank-deficient near convergence,
                // 1e-16 reduction-order differences amplify in Uele while variational Utot stays tight.
                let utot_tol = if iter_num <= params.mixing.start_pulay {
                    1e-12
                } else {
                    1e-10
                };
                let uele_tol = if iter_num <= params.mixing.start_pulay {
                    1e-12
                } else {
                    1e-9
                };
                assert!(
                    (a.total() - b.total()).abs() < utot_tol,
                    "P = {p} iter {iter_num}: Utot diff {:+.3e} (Uele diff {:+.3e})",
                    a.total() - b.total(),
                    a.u_ele - b.u_ele,
                );
                assert!(
                    (a.u_ele - b.u_ele).abs() < uele_tol,
                    "P = {p} iter {iter_num}: Uele diff {:+.3e}",
                    a.u_ele - b.u_ele,
                );
            }
            for (idx, (a, b)) in norms.iter().zip(&ref_norms).enumerate() {
                let tol = if idx < params.mixing.start_pulay {
                    1e-12
                } else {
                    1e-9
                };
                assert!(
                    (a - b).abs() < tol,
                    "P = {p} iter {}: NormRD {a} vs {b}",
                    idx + 1
                );
            }
        }
    }

    // Independence from KTaskPartition at fixed P = 3 (contiguous, reversed, all-on-one-rank).
    let partitions = [
        vec![0, 0, 1, 2], // contiguous
        vec![2, 1, 0, 0], // reversed
        vec![2, 2, 2, 2], // all k points on rank 2 (ranks 0 and 1 empty)
    ];
    for owners in partitions {
        for (conv, hist, norms) in SimComm::run(3, |comm| {
            run_with(
                &species,
                &structure,
                params.clone(),
                Some(owners.clone()),
                comm,
            )
        }) {
            assert!(conv, "owners = {owners:?}");
            assert_eq!(hist.len(), reference.len(), "owners = {owners:?}");
            for (idx, (a, b)) in hist.iter().zip(&reference).enumerate() {
                let iter_num = idx + 1;
                let utot_tol = if iter_num <= params.mixing.start_pulay {
                    1e-12
                } else {
                    1e-10
                };
                let uele_tol = if iter_num <= params.mixing.start_pulay {
                    1e-12
                } else {
                    1e-9
                };
                assert!(
                    (a.total() - b.total()).abs() < utot_tol,
                    "owners = {owners:?} iter {iter_num}: Utot diff {:+.3e}",
                    a.total() - b.total(),
                );
                assert!(
                    (a.u_ele - b.u_ele).abs() < uele_tol,
                    "owners = {owners:?} iter {iter_num}: Uele diff {:+.3e}",
                    a.u_ele - b.u_ele,
                );
            }
            for (idx, (a, b)) in norms.iter().zip(&ref_norms).enumerate() {
                let tol = if idx < params.mixing.start_pulay {
                    1e-12
                } else {
                    1e-9
                };
                assert!(
                    (a - b).abs() < tol,
                    "owners = {owners:?} iter {}: NormRD {a} vs {b}",
                    idx + 1
                );
            }
        }
    }
}

#[test]
fn kerker_rmm_diisk_and_rmm_diis_converge_to_the_same_band_total_energy() {
    let (species, structure) = periodic_system();
    let kgrid = [2, 2, 2];
    let diisk = run_with(
        &species,
        &structure,
        band_params(MixingMethod::RmmDiisk, kgrid, KGridMethod::Regular),
        None,
        &SelfComm,
    );
    let kerker = run_with(
        &species,
        &structure,
        band_params(MixingMethod::Kerker, kgrid, KGridMethod::Regular),
        None,
        &SelfComm,
    );
    let diis = run_with(
        &species,
        &structure,
        band_params(MixingMethod::RmmDiis, kgrid, KGridMethod::Regular),
        None,
        &SelfComm,
    );
    assert!(
        diisk.0 && kerker.0 && diis.0,
        "converged: diisk={} ({} iters, norm={:e}), kerker={} ({} iters, norm={:e}), diis={} ({} iters, norm={:e})",
        diisk.0,
        diisk.1.len(),
        diisk.2.last().unwrap(),
        kerker.0,
        kerker.1.len(),
        kerker.2.last().unwrap(),
        diis.0,
        diis.1.len(),
        diis.2.last().unwrap(),
    );
    let u_diisk = diisk.1.last().unwrap().total();
    let u_kerker = kerker.1.last().unwrap().total();
    let u_diis = diis.1.last().unwrap().total();
    assert!(
        (u_kerker - u_diisk).abs() < 1e-8,
        "Kerker {u_kerker:.12} vs RMM-DIISK {u_diisk:.12}"
    );
    assert!(
        (u_diis - u_diisk).abs() < 1e-8,
        "RMM-DIIS {u_diis:.12} vs RMM-DIISK {u_diisk:.12}"
    );
}

#[test]
fn band_with_1_1_1_kgrid_switches_to_cluster_real_path() {
    let (species, structure) = periodic_system();
    let band_gamma = band_params(MixingMethod::RmmDiisk, [1, 1, 1], KGridMethod::GCenter);
    let mut cluster_params = band_gamma.clone();
    cluster_params.solver = SolverPath::Cluster;

    let mut scf_band = Scf::new(&structure, &species, band_gamma, &SelfComm).unwrap();
    assert_eq!(scf_band.solver_path(), SolverPath::Cluster);
    let res_band = scf_band.run(&SelfComm, |_| {}).unwrap();

    let mut scf_cluster = Scf::new(&structure, &species, cluster_params, &SelfComm).unwrap();
    let res_cluster = scf_cluster.run(&SelfComm, |_| {}).unwrap();

    assert!(res_band.converged && res_cluster.converged);
    assert_eq!(res_band.history, res_cluster.history);
}
