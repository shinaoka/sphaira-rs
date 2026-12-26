//! Force terms over MPI: the same forces as on one rank, and no hang when the input of one rank is
//! invalid. Run with a time limit, because the failure this looks for is a hang:
//! `mpirun --timeout 60 -n 3 target/debug/examples/mpi_force_check` after
//! `cargo build -p sphaira-grid --features mpi --example mpi_force_check`.

use sphaira_comm::{Comm, MpiComm};

#[path = "../tests/common/rank_failures.rs"]
mod rank_failures;

fn main() {
    let universe = mpi::initialize().expect("MPI initialization failed");
    let comm = MpiComm::from_communicator(universe.world());
    rank_failures::check(&comm);
    comm.barrier();
    if comm.rank() == 0 {
        println!("mpi_force_check: passed on {} ranks", comm.size());
    }
}
