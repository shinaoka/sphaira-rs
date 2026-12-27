//! Forces when one rank gets invalid input: every rank must return an error, and no rank may wait
//! in a collective call for a rank that returned early. Generic over [`Comm`], so that the same
//! checks run with `SimComm` (`tests/rank_failures.rs`) and over MPI
//! (`examples/mpi_force_check.rs`). All of these faults are found by the input validation; a failure
//! after the first collective calls is covered in `src/forces/tests/late_failure.rs`.

use std::path::Path;
use std::sync::Arc;

use sphaira_atomdata::{BesselParams, SpeciesData};
use sphaira_blocks::BlockMatrix;
use sphaira_comm::{AtomId, Comm, SelfComm, SpeciesId, Spin};
use sphaira_grid::{
    AtomSpheres, AtomicXcQuadrature, ConstantFields, ForcesAndStress, GridError, GridForces,
    GridPartition, GridSpec, OrbitalPrecision, PccOpenCore, RealField, SpeciesGridTables,
    SpherePlan, compute_atomic_density_grid_forces, compute_atomic_xc_grid_term_forces,
    compute_atomic_xc_grid_term_forces_and_stress, compute_atomic_xc_quadrature_term_forces,
    compute_atomic_xc_quadrature_term_forces_and_stress, compute_basis_grid_forces,
    compute_partial_core_grid_forces, compute_v_na_grid_forces,
};
use sphaira_structure::{AtomPartition, FrozenSettings, OrbitalLayout, PairGraph, Structure};
use sphaira_twocenter::{
    TwoCenterError, TwoCenterTables, VnaOverlapPrecision, VnaParams, compute_kinetic_forces,
    compute_pair_energy_forces, compute_pulay_forces, compute_screening_factors,
    compute_vna_forces, compute_vnl_forces,
};

/// What is wrong on one rank.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Fault {
    None,
    /// Empty species tables, or a zero quadrature order.
    Tables,
    /// Fields and matrices that belong to another rank.
    ForeignData,
    /// Two spin channels where the other ranks have one: valid on every rank alone.
    SpinCount,
    /// Spheres without cached orbitals.
    OrbitalCache,
}

/// Result of one force term on one rank.
#[derive(Debug)]
enum Outcome {
    Forces(Vec<[f64; 3]>),
    /// This rank's own error.
    Own(String),
    /// Another rank failed.
    Peer,
}

impl From<Result<Vec<[f64; 3]>, GridError>> for Outcome {
    fn from(result: Result<Vec<[f64; 3]>, GridError>) -> Self {
        match result {
            Ok(forces) => Self::Forces(forces),
            Err(GridError::PeerRankFailed) => Self::Peer,
            Err(error) => Self::Own(error.to_string()),
        }
    }
}

impl From<Result<GridForces, GridError>> for Outcome {
    fn from(result: Result<GridForces, GridError>) -> Self {
        // The stress rows are compared like three more atoms.
        result
            .map(|mut out| {
                out.forces.extend(out.stress);
                out.forces
            })
            .into()
    }
}

/// The rows of the stress follow the forces.
impl From<Result<ForcesAndStress, GridError>> for Outcome {
    fn from(result: Result<ForcesAndStress, GridError>) -> Self {
        result
            .map(|r| [r.forces.as_slice(), &r.stress].concat())
            .into()
    }
}

impl From<Result<Vec<[f64; 3]>, TwoCenterError>> for Outcome {
    fn from(result: Result<Vec<[f64; 3]>, TwoCenterError>) -> Self {
        match result {
            Ok(forces) => Self::Forces(forces),
            Err(TwoCenterError::PeerRankFailed) => Self::Peer,
            Err(error) => Self::Own(error.to_string()),
        }
    }
}

struct System {
    species: Vec<SpeciesData>,
    structure: Structure,
    layout: Arc<OrbitalLayout>,
    graph: Arc<PairGraph>,
    spec: Arc<GridSpec>,
    tables: TwoCenterTables,
    grid_tables: Vec<SpeciesGridTables>,
    frozen: FrozenSettings,
}

fn system() -> System {
    let data = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/DFT_DATA19");
    let load = |basis: &str, vps: &str| {
        SpeciesData::from_files(basis, false, &data.join("PAO"), &data.join("VPS").join(vps))
            .unwrap()
    };
    let species = vec![
        load("C5.0-s1p1", "C_PBE19.vps"),
        load("H5.0-s1", "H_PBE19.vps"),
    ];
    let structure = Structure::new(
        [[11.0, 0.0, 0.0], [0.0, 11.0, 0.0], [0.0, 0.0, 11.0]],
        vec![[2.6, 2.8, 2.7], [4.3, 2.9, 2.8]],
        vec![SpeciesId::new(0), SpeciesId::new(1)],
        vec![[2.0, 2.0], [0.5, 0.5]],
    )
    .unwrap();
    let layout = Arc::new(OrbitalLayout::new(&structure, &species).unwrap());
    let graph = Arc::new(PairGraph::from_species(&structure, &species).unwrap());
    let spec = Arc::new(GridSpec::from_divisions(&structure, [8, 8, 8], Some([0.0; 3])).unwrap());
    let bessel = BesselParams {
        energy_cutoff_ry: 400.0,
        num_grid_k: 120,
        num_grid_r: 160,
    };
    let vna = VnaParams {
        buffer_l: 2,
        n_rad: 4,
        n_gl_radial: 80,
        n_gl_k: 80,
        c_threshold: 1e-15,
        overlap_precision: VnaOverlapPrecision::F64,
    };
    let tables = TwoCenterTables::build_with_params(&species, bessel, vna).unwrap();
    let grid_tables = species
        .iter()
        .zip(&tables.electrostatics)
        .map(|(s, e)| SpeciesGridTables::from_electrostatics(s, e).unwrap())
        .collect();
    let screening = compute_screening_factors(&tables.electrostatics).unwrap();
    let frozen = FrozenSettings::new(None, None, species.len(), Some(screening)).unwrap();
    System {
        species,
        structure,
        layout,
        graph,
        spec,
        tables,
        grid_tables,
        frozen,
    }
}

const GRID_TERMS: usize = 8;

/// All force terms (the grid terms first), with `fault` on rank `bad_rank` only.
fn all_forces<C: Comm>(
    comm: &C,
    system: &System,
    fault: Fault,
    bad_rank: usize,
) -> Vec<(&'static str, Outcome)> {
    let (size, rank) = (comm.size(), comm.rank());
    let fault = if rank == bad_rank { fault } else { Fault::None };
    let structure = &system.structure;
    let atoms =
        Arc::new(AtomPartition::new(structure, &system.layout, &system.graph, size).unwrap());
    let grid = Arc::new(GridPartition::new(system.spec.divisions(), size).unwrap());
    let spheres = AtomSpheres::new(
        Arc::clone(&system.spec),
        structure,
        &system.species,
        Arc::clone(&atoms),
        rank,
        OrbitalPrecision::F64,
    )
    .unwrap();
    let plan = SpherePlan::build(comm, Arc::clone(&grid), &spheres).unwrap();
    let open_core = [PccOpenCore::Balanced; 2];
    let fields = ConstantFields::build(
        comm,
        structure,
        &system.grid_tables,
        &open_core,
        &spheres,
        &plan,
        1,
        true,
    )
    .unwrap();

    let data_rank = if fault == Fault::ForeignData {
        (rank + 1) % size
    } else {
        rank
    };
    let n_spin = if fault == Fault::SpinCount { 2 } else { 1 };
    // Any smooth field serves as potential or density.
    let field = |source: &RealField, n_spin: usize| {
        if fault == Fault::None {
            return source.clone();
        }
        let (spec, grid) = (Arc::clone(&system.spec), Arc::clone(&grid));
        RealField::zeros(spec, grid, data_rank, n_spin).unwrap()
    };
    let total = field(&fields.atomic_density, 1);
    let spin_resolved = field(&fields.atomic_density, n_spin);
    let pcc = field(&fields.pcc_density, n_spin);
    let mut rho = BlockMatrix::<f64>::zeros(
        Arc::clone(&system.graph),
        Arc::clone(&system.layout),
        Arc::clone(&atoms),
        data_rank,
        n_spin,
    )
    .unwrap();
    for (i, &pair) in rho.local_pairs().to_vec().iter().enumerate() {
        for s in 0..n_spin {
            for (k, x) in rho.local_block_mut(Spin::new(s), i).iter_mut().enumerate() {
                *x = 0.05 * ((pair.index() * 11 + k * 5 + 1) as f64).cos();
            }
        }
    }
    let bare_spheres = AtomSpheres::from_cutoffs(
        Arc::clone(&system.spec),
        structure,
        &[5.0; 2],
        Arc::clone(&atoms),
        rank,
    )
    .unwrap();
    let basis_spheres = if fault == Fault::OrbitalCache {
        &bare_spheres
    } else {
        &spheres
    };
    let n_tables = if fault == Fault::Tables { 0 } else { 2 };
    let species = &system.species[..n_tables];
    let grid_tables = &system.grid_tables[..n_tables];
    let quadrature = AtomicXcQuadrature {
        n_radial: 16 * n_tables,
        n_lebedev: 110,
    };

    let mut out: Vec<(&'static str, Outcome)> = vec![
        (
            "basis",
            compute_basis_grid_forces(
                comm,
                structure,
                species,
                basis_spheres,
                &plan,
                &rho,
                &spin_resolved,
            )
            .into(),
        ),
        (
            "atomic density",
            compute_atomic_density_grid_forces(
                comm,
                structure,
                grid_tables,
                &spheres,
                &plan,
                &total,
            )
            .into(),
        ),
        (
            "partial core",
            compute_partial_core_grid_forces(
                comm,
                structure,
                grid_tables,
                &open_core[..n_tables],
                &spheres,
                &plan,
                &spin_resolved,
            )
            .into(),
        ),
        (
            "V_NA grid",
            compute_v_na_grid_forces(
                comm,
                structure,
                grid_tables,
                &spheres,
                &plan,
                &spin_resolved,
            )
            .into(),
        ),
        (
            "atomic XC grid",
            compute_atomic_xc_grid_term_forces(
                comm,
                structure,
                grid_tables,
                &spheres,
                &plan,
                &total,
                &pcc,
            )
            .into(),
        ),
        (
            "atomic XC quadrature",
            compute_atomic_xc_quadrature_term_forces(
                comm,
                structure,
                &system.graph,
                &atoms,
                grid_tables,
                quadrature,
            )
            .into(),
        ),
        (
            "atomic XC grid with stress",
            compute_atomic_xc_grid_term_forces_and_stress(
                comm,
                structure,
                grid_tables,
                &spheres,
                &plan,
                &total,
                &pcc,
            )
            .into(),
        ),
        (
            "atomic XC quadrature with stress",
            compute_atomic_xc_quadrature_term_forces_and_stress(
                comm,
                structure,
                &system.graph,
                &atoms,
                grid_tables,
                quadrature,
            )
            .into(),
        ),
    ];
    assert_eq!(out.len(), GRID_TERMS);

    let t = &system.tables;
    let graph = || Arc::clone(&system.graph);
    let layout = || Arc::clone(&system.layout);
    let part = || Arc::clone(&atoms);
    let basis = &t.species_basis[..n_tables];
    out.push((
        "Pulay",
        compute_pulay_forces(
            comm,
            structure,
            graph(),
            layout(),
            part(),
            1,
            basis,
            &t.k_grid_uniform,
            &t.gaunt,
            &rho,
        )
        .into(),
    ));
    out.push((
        "kinetic",
        compute_kinetic_forces(
            comm,
            structure,
            graph(),
            layout(),
            part(),
            1,
            basis,
            &t.k_grid_uniform,
            &t.gaunt,
            &rho,
        )
        .into(),
    ));
    out.push((
        "V_NL",
        compute_vnl_forces(
            comm,
            structure,
            graph(),
            layout(),
            part(),
            1,
            &t.species_basis,
            &t.species_nl[..n_tables],
            &t.k_grid_uniform,
            &t.gaunt,
            &rho,
        )
        .into(),
    ));
    out.push((
        "V_NA",
        compute_vna_forces(
            comm,
            structure,
            graph(),
            layout(),
            part(),
            1,
            &t.species_basis,
            &t.species_vna[..n_tables],
            &t.k_grid_gl,
            &t.gaunt,
            &rho,
        )
        .into(),
    ));
    out.push((
        "pair",
        compute_pair_energy_forces(
            structure,
            &system.graph,
            &atoms,
            &t.electrostatics[..n_tables],
            &system.frozen,
            comm,
        )
        .into(),
    ));
    out
}

/// Runs every check. Collective; panics on a wrong result.
pub fn check<C: Comm>(comm: &C) {
    let system = system();

    // Valid input: the same forces as on one rank.
    let serial = all_forces(&SelfComm, &system, Fault::None, 0);
    let parallel = all_forces(comm, &system, Fault::None, 0);
    for ((name, a), (_, b)) in parallel.iter().zip(&serial) {
        let (Outcome::Forces(a), Outcome::Forces(b)) = (a, b) else {
            panic!("{name}: {a:?} {b:?}");
        };
        for (x, y) in a.as_flattened().iter().zip(b.as_flattened()) {
            assert!((x - y).abs() < 1e-12, "{name}: {a:?} differs from {b:?}");
        }
    }
    if comm.size() == 1 {
        return;
    }

    // The failing rank owns an atom.
    let atoms = AtomPartition::new(
        &system.structure,
        &system.layout,
        &system.graph,
        comm.size(),
    )
    .unwrap();
    let bad_rank = atoms.owner(AtomId::new(0));
    for fault in [
        Fault::Tables,
        Fault::ForeignData,
        Fault::SpinCount,
        Fault::OrbitalCache,
    ] {
        for (i, (name, outcome)) in all_forces(comm, &system, fault, bad_rank)
            .iter()
            .enumerate()
        {
            let takes_rho = !matches!(
                *name,
                "atomic density"
                    | "atomic XC quadrature"
                    | "atomic XC quadrature with stress"
                    | "pair"
            );
            let affected = match fault {
                Fault::None => false,
                Fault::Tables => true,
                Fault::ForeignData => takes_rho || *name == "atomic density",
                Fault::SpinCount => takes_rho,
                Fault::OrbitalCache => *name == "basis",
            };
            // A spin count that differs between ranks is reported as such on every grid rank.
            let own = comm.rank() == bad_rank || (fault == Fault::SpinCount && i < GRID_TERMS);
            let ok = match outcome {
                Outcome::Forces(_) => !affected,
                Outcome::Own(message) => {
                    let expected = match fault {
                        Fault::SpinCount if i < GRID_TERMS => "spin counts",
                        Fault::OrbitalCache => "no cached orbital values",
                        _ => "",
                    };
                    affected && own && message.contains(expected)
                }
                Outcome::Peer => affected && !own,
            };
            assert!(
                ok,
                "{fault:?} on rank {bad_rank}, {name}, rank {}: {outcome:?}",
                comm.rank()
            );
        }
    }
}
