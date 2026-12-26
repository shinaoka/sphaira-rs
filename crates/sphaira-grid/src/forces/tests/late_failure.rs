//! A contraction of [`compute_basis_grid_forces`] that fails on one rank after the potential was
//! gathered. The input validation excludes every input for which a contraction fails, so the
//! failure is injected in `eval_pair_weight`, which runs only after the last gather.

use std::cell::Cell;

use super::*;

const INJECTED: &str = "injected after the gathers";

thread_local! {
    /// Makes the contractions of this rank fail (each `SimComm` rank is a thread).
    static FAIL_CONTRACTION: Cell<bool> = const { Cell::new(false) };
}

/// Called by `eval_pair_weight` in test builds.
pub(in crate::forces) fn injected_failure() -> Result<(), GridError> {
    if FAIL_CONTRACTION.get() {
        return Err(GridError::Contraction {
            detail: INJECTED.to_string(),
        });
    }
    Ok(())
}

/// Valid input on every rank, then a failing contraction on the owner of atom 0. Collective.
fn check_late_failure<C: Comm>(comm: &C) {
    let (size, rank) = (comm.size(), comm.rank());
    let species = vec![load_c_species(), load_h_species()];
    let structure = ch_system(vec![[2.6, 2.8, 2.7], [4.3, 2.9, 2.8]]);
    let layout = Arc::new(OrbitalLayout::new(&structure, &species).unwrap());
    let graph = Arc::new(PairGraph::from_species(&structure, &species).unwrap());
    let spec = Arc::new(GridSpec::from_divisions(&structure, [8; 3], Some([0.0; 3])).unwrap());
    let atoms = Arc::new(AtomPartition::new(&structure, &layout, &graph, size).unwrap());
    let grid = Arc::new(GridPartition::new(spec.divisions(), size).unwrap());
    let bad_rank = atoms.owner(AtomId::new(0));

    for n_spin in [1, 2] {
        let rho = make_symmetric_rho(
            Arc::clone(&graph),
            Arc::clone(&layout),
            Arc::clone(&atoms),
            rank,
            n_spin,
            [1.0, 1.0],
        );
        let spheres = AtomSpheres::new(
            Arc::clone(&spec),
            &structure,
            &species,
            Arc::clone(&atoms),
            rank,
            OrbitalPrecision::F64,
        )
        .unwrap();
        let plan = SpherePlan::build(comm, Arc::clone(&grid), &spheres).unwrap();
        let potential =
            RealField::zeros(Arc::clone(&spec), Arc::clone(&grid), rank, n_spin).unwrap();
        let run = || {
            compute_basis_grid_forces(
                comm, &structure, &species, &spheres, &plan, &rho, &potential,
            )
        };

        // The same input passes the validation of every rank.
        run().unwrap();

        FAIL_CONTRACTION.set(rank == bad_rank);
        let result = run();
        FAIL_CONTRACTION.set(false);
        match result {
            Err(GridError::Contraction { detail }) if rank == bad_rank => {
                assert_eq!(detail, INJECTED);
            }
            Err(GridError::PeerRankFailed) if rank != bad_rank => {}
            other => panic!("n_spin={n_spin}, bad rank {bad_rank}, rank {rank}: {other:?}"),
        }
    }
}

#[test]
fn contraction_failure_after_the_gathers_is_reported_on_every_rank() {
    // Four ranks for two atoms: some ranks own no atoms.
    for p in [1, 2, 3, 4] {
        SimComm::run(p, check_late_failure);
    }
}

/// The same check over MPI. A missing agreement is a hang here, so run it with a time limit:
/// `mpirun --timeout 60 -n 3 <unit test binary> --ignored --exact <name of this test>`, with the
/// binary of `cargo test -p sphaira-grid --features mpi --lib --no-run`.
#[cfg(feature = "mpi")]
#[test]
#[ignore = "needs mpirun"]
fn contraction_failure_after_the_gathers_is_reported_on_every_mpi_rank() {
    let universe = mpi::initialize().expect("MPI initialization failed");
    let comm = sphaira_comm::MpiComm::from_communicator(universe.world());
    assert!(comm.size() > 1, "run with mpirun on two or more ranks");
    check_late_failure(&comm);
    comm.barrier();
    println!("rank {} of {}: passed", comm.rank(), comm.size());
}
