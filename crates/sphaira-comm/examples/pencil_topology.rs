//! Builds a pencil-rs process topology on the communicator of an [`MpiComm`]
//! (data-structures §3, §7.1): the starting point of the distributed FFT.
//!
//! Run with any number of ranks, for example
//! `mpirun -n 3 target/debug/examples/pencil_topology` after
//! `cargo build -p sphaira-comm --features mpi --example pencil_topology`.

use pencil_array::{MpiTopology, Pencil};
use sphaira_comm::{Comm, MpiComm};

fn main() {
    let universe = mpi::initialize().expect("MPI initialization failed");
    let comm = MpiComm::from_communicator(universe.world());
    let p = comm.size();

    // A two-dimensional process grid with all ranks along the first distributed axis.
    let topology = MpiTopology::<2>::new(comm.communicator(), [p, 1])
        .expect("the process grid has as many ranks as the communicator");
    // data-structures §3: axes are handed to pencil-rs as (N3, N2, N1); i3 stays local.
    let global = [7, 5, 6];
    let pencil = Pencil::<3, 2>::new(topology, global, [1, 2])
        .expect("two distinct distributed axes of a three-dimensional grid");

    let local: usize = pencil.local_shape_memory().iter().product();
    let mut total = [0usize];
    comm.allreduce_ordered(&[local], &mut total);
    assert_eq!(total[0], global.iter().product::<usize>());

    if comm.rank() == 0 {
        println!("pencil_topology: {global:?} grid points covered by {p} ranks");
    }
}
