//! A PAO or VPS file that only one rank cannot read: the ranks agree on the result of
//! [`sphaira_cli::System::load`] before the first collective call (`data-structures.md` §2), so
//! the failing rank returns its own error and the other ranks [`CliError::PeerRankFailed`]
//! instead of waiting in the SCF.
//!
//! Run with `cargo test -p sphaira-cli --features mpi --test load_failure --no-run` and then
//! `mpirun --timeout 60 -n 2 <test binary> --ignored --exact
//! unreadable_data_file_on_one_rank_is_reported_on_every_rank`.

#![cfg(feature = "mpi")]

use std::path::{Path, PathBuf};

use sphaira_cli::{CliError, Input, RunOptions, run_scf};
use sphaira_comm::{Comm, MpiComm};

const DECK: &str = "
<Definition.of.Atomic.Species
  H H5.0-s1 H_PBE19
Definition.of.Atomic.Species>
Atoms.SpeciesAndCoordinates.Unit AU
<Atoms.SpeciesAndCoordinates
 1 H 0.0 0.0 0.0 0.5 0.5
 2 H 1.4 0.0 0.0 0.5 0.5
Atoms.SpeciesAndCoordinates>
Atoms.UnitVectors.Unit AU
<Atoms.UnitVectors
 10 0 0
 0 10 0
 0 0 10
Atoms.UnitVectors>
scf.XcType LDA
scf.Ngrid 12 12 12
scf.maxIter 1
scf.EigenvalueSolver cluster
";

/// A data directory whose `PAO/H5.0.pao` is a directory, so reading it fails on this rank only.
fn unreadable_pao_data() -> PathBuf {
    let root =
        std::env::temp_dir().join(format!("sphaira-cli-load-failure-{}", std::process::id()));
    std::fs::create_dir_all(root.join("PAO/H5.0.pao")).unwrap();
    root
}

#[test]
#[ignore = "needs mpirun"]
fn unreadable_data_file_on_one_rank_is_reported_on_every_rank() {
    let universe = mpi::initialize().expect("MPI initialization failed");
    let comm = MpiComm::from_communicator(universe.world());
    assert_eq!(comm.size(), 2, "run with mpirun on two ranks");

    let good = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/DFT_DATA19");
    let bad = (comm.rank() == 1).then(unreadable_pao_data);
    let data = bad.as_deref().unwrap_or(&good);
    let input = Input::parse(DECK).unwrap();
    let result = run_scf(
        &input,
        data,
        RunOptions::default(),
        &comm,
        &mut std::io::sink(),
    );
    if let Some(path) = &bad {
        let _ = std::fs::remove_dir_all(path);
    }

    match (comm.rank(), result) {
        (1, Err(CliError::AtomData(error))) => {
            assert!(error.to_string().contains("H5.0.pao"), "{error}");
        }
        (0, Err(CliError::PeerRankFailed)) => {}
        (rank, other) => panic!("rank {rank}: {other:?}"),
    }
    comm.barrier();
}
