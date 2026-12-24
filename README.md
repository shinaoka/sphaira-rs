# sphaira-rs

A Rust implementation of an electronic-structure method in the style of OpenMX: numerical pseudo-atomic orbitals,
norm-conserving pseudopotentials and real-space grids, designed for distributed memory from the start.

sphaira-rs is **not** OpenMX and not an official successor of OpenMX. It is implemented from the specifications in
[ab-initio-common-rust-substrate](https://github.com/shinaoka/ab-initio-common-rust-substrate) under a
[clean-room procedure](https://github.com/shinaoka/ab-initio-common-rust-substrate/blob/main/src/process/clean-room.md).

## Status

Early development. A non-spin-polarized and collinear spin-polarized Cluster SCF runs from an input file; its total
energies do not yet all agree with the reference at the target accuracy. The plan is tracked in the issues (`#1`). What
exists:

- `sphaira-comm`: the `Comm` trait with `SelfComm`, `SimComm` (ranks as threads) and `MpiComm` (feature `mpi`).
- `sphaira-atomdata`: PAO and VPS readers, radial tables, spherical Bessel transforms, real spherical harmonics.
- `sphaira-structure`, `sphaira-blocks`: structure, pair graph, k-point mesh, partitions, distributed block matrices.
- `sphaira-twocenter`: `S`, `T`, `V_NL`, `V_NA` (projector expansion), `H0` and the screened pair energies
  `Ucore`, `UH0`.
- `sphaira-grid`: grid specification, partition, fields, atom spheres, communication plans and constant fields.
- `sphaira-scf`: Bloch sums, eigenproblem, occupations, density matrix, `Simple`, `RMM-DIIS`, `Kerker` and `RMM-DIISK`
  mixing, total energy and the collinear Cluster SCF driver.
- `sphaira-cli`: reads an input file and runs one single-point Cluster SCF (reporting energies and spin moments).

```
cargo run --release -p sphaira-cli -- input.dat --data data/DFT_DATA19
```

The acceptance of [sphaira-rs#6](https://github.com/shinaoka/sphaira-rs/issues/6) is the total energy `Utot` within
`1e-7` Ha with the reference's storage convention, grid orbital values in single precision
(`--orbital-precision f32`). H2, methane, water and benzene meet it on one rank. The single terms are compared in
double precision: H2 and methane agree at `1e-7` Ha; water differs in `Una` and `Unl`, benzene in `Uele`, `Una` and
`Utot` (`+1.1e-7` Ha), so those two tests fail
([ab-initio-common-rust-substrate#6](https://github.com/shinaoka/ab-initio-common-rust-substrate/issues/6)). The SCF
iteration counts match the reference. The comparisons need the private fixtures:
`cargo test -p sphaira-cli --test fixtures --profile ci`.

The fixture tests of `sphaira-twocenter` compare H2, methane and diamond (Ndia2) with the reference output at `1e-7`
Ha. The fixtures repository is private, so public CI skips them; run them with

```
SPHAIRA_REQUIRE_FIXTURES=1 cargo test -p sphaira-twocenter --test m0_fixtures -- --nocapture
```

with `sphaira-fixtures` checked out next to this repository (or `SPHAIRA_FIXTURES_DIR` set).

The grid energies of H2, methane, diamond (Ndia2), Cr2, Mol_MnO and HMn are compared by
`cargo test -p sphaira-grid --test grid_energies -- --nocapture`. `UH1`, `Uxc0` and `Uxc1` of all six agree at `1e-7`
Ha. For the collinear spin-polarized Cluster SCF fixtures of [sphaira-rs#8](https://github.com/shinaoka/sphaira-rs/issues/8),
the spin moments agree (`Cr2`: `0.000`, `Mol_MnO`: `5.000`, `HMn`: `4.000` μB), while `Utot` differs from the reference
by `-8.70e-7` Ha (`Cr2`), `-1.94e-7` Ha (`Mol_MnO`) and `-4.77e-7` Ha (`HMn`) in `--orbital-precision f32`, originating
from the two-center `S`/`Ukin` terms of `Cr8.0` and `Mn8.0`.

First goal: a self-consistent field (SCF) calculation (Cluster and Band, non-spin-polarized and collinear spin,
LDA and GGA-PBE) whose total energy agrees with the reference implementation on small systems.

## Specification version

The specification version this repository is built against is recorded in [`SPEC_VERSION`](SPEC_VERSION)
(a commit of the specification book).

Key design chapters:

- [Data structures for a parallel SCF](https://github.com/shinaoka/ab-initio-common-rust-substrate/blob/main/src/methods/lcao-openmx/design/data-structures.md)
- [A visual guide to the data structures](https://github.com/shinaoka/ab-initio-common-rust-substrate/blob/main/src/methods/lcao-openmx/design/data-structures-guide.md)

## Upstream

Generic numerical routines come from [tenferro-rs](https://github.com/tensor4all/tenferro-rs) and
[tenferro-sci-rs](https://github.com/tensor4all/tenferro-sci-rs) (tracked in
[shinaoka/sphaira-rs#13](https://github.com/shinaoka/sphaira-rs/issues/13); `tenferro-cpu`,
`tenferro-einsum`, and `tenferro-tensor` are declared in `[workspace.dependencies]`). Local
stand-ins carried until the upstream routine is available:

- `sphaira_atomdata::spherical_bessel_j` (`crates/sphaira-atomdata/src/bessel/mod.rs`) — waiting on
  [tensor4all/tenferro-sci-rs#13](https://github.com/tensor4all/tenferro-sci-rs/issues/13) (`spherical_jn`).
- `sphaira_grid::LebedevRule` (`crates/sphaira-grid/src/xc/lebedev.rs`) — octahedral-orbit Lebedev angular quadrature
  rules (`N = 50, 110, 194, 302, 434, 590`) for the atomic-density XC correction, waiting on upstream `lebedev_rule`
  in `tenferro-sci-rs` ([tensor4all/tenferro-sci-rs#101](https://github.com/tensor4all/tenferro-sci-rs/issues/101)).

## Grid partition and pencil-rs

`sphaira_grid::GridPartition` and `sphaira_grid::floor_partition_range` are a local rank-count-only pencil
decomposition using `floor(N*c/P)..floor(N*(c+1)/P)`, so `SelfComm` and `SimComm` work without MPI. `pencil-fft` and
`pencil-array` are pinned git dependencies ([sphaira-rs#27](https://github.com/shinaoka/sphaira-rs/issues/27)), but
`pencil-array`, which holds the pencil geometry, compiles only with a system MPI. Grid fields are row-major
`(i1, i2, i3)` with spin leading. `LocalPoissonSolver` interprets that layout as column-major
`(N_3, N_2, N_1, n_spin)` without reordering the field axes (`data-structures.md` §3).

With feature `mpi` (system MPI and libclang), `sphaira_grid::MpiPoissonSolver` is the distributed solver over
`MpiComm`: a local transform along `i3`, pencil-fft across `i2` and `i1`, and the same kernel as the local solver.
Its comparison with the local solver is run with
`cargo build -p sphaira-grid --features mpi --example mpi_poisson_check` and
`mpirun -n 3 target/debug/examples/mpi_poisson_check`.

## License

Licensed under either of [Apache License 2.0](LICENSE-APACHE) or [MIT license](LICENSE-MIT), at your option.
