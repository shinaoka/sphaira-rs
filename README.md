# sphaira-rs

A Rust implementation of an electronic-structure method in the style of OpenMX: numerical pseudo-atomic orbitals,
norm-conserving pseudopotentials and real-space grids, designed for distributed memory from the start.

sphaira-rs is **not** OpenMX and not an official successor of OpenMX. It is implemented from the specifications in
[ab-initio-common-rust-substrate](https://github.com/shinaoka/ab-initio-common-rust-substrate) under a
[clean-room procedure](https://github.com/shinaoka/ab-initio-common-rust-substrate/blob/main/src/process/clean-room.md).

## Status

Early development; no self-consistent calculation runs yet. The plan is tracked in the issues (`#1`). What exists:

- `sphaira-comm`: the `Comm` trait with `SelfComm`, `SimComm` (ranks as threads) and `MpiComm` (feature `mpi`).
- `sphaira-atomdata`: PAO and VPS readers, radial tables, spherical Bessel transforms, real spherical harmonics.
- `sphaira-structure`, `sphaira-blocks`: structure, pair graph, k-point mesh, partitions, distributed block matrices.
- `sphaira-twocenter`: `S`, `T`, `V_NL`, `V_NA` (projector expansion), `H0` and the screened pair energies
  `Ucore`, `UH0`.
- `sphaira-grid`: grid specification, partition, fields, atom spheres, communication plans, constant fields, and
  local Poisson solver (`pencil-fft` without MPI).
- `sphaira-scf`, `sphaira-cli`: placeholders.

The fixture tests of `sphaira-twocenter` compare H2, methane and diamond (Ndia2) with the reference output at `1e-7`
Ha (`UH0` of diamond at `5e-7` Ha). The fixtures repository is private, so public CI skips them; run them with

```
SPHAIRA_REQUIRE_FIXTURES=1 cargo test -p sphaira-twocenter --test m0_fixtures -- --nocapture
```

with `sphaira-fixtures` checked out next to this repository (or `SPHAIRA_FIXTURES_DIR` set).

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
- `sphaira_grid::GridPartition` and `sphaira_grid::floor_partition_range` (`crates/sphaira-grid/src/partition/mod.rs`) —
  rank-count-only pencil decomposition using `floor(N*c/P)..floor(N*(c+1)/P)` so `SelfComm` and `SimComm` work without
  MPI, waiting on [tensor4all/pencil-rs#238](https://github.com/tensor4all/pencil-rs/issues/238) (`pencil-array` still
  requires MPI at `pencil-rs` rev `26c11b0`; its `partition_range` uses the identical floor formula, compared by
  `crates/sphaira-grid/tests/partition_pencil_array.rs` with `--features mpi-partition-test`, which needs system MPI and
  runs in the CI `mpi` job). The layout
  question is settled: `LocalPoissonSolver` reads the row-major `(n_spin, N_1, N_2, N_3)` field buffer as the reversed
  column-major order `(N_3, N_2, N_1, n_spin)` of `pencil-fft` (`data-structures.md` §3), with no transpose or
  reordering. This is not zero-copy end to end: the forward transform writes real values into separate complex storage,
  and `inverse_fft` clones the reciprocal data as scratch.

## License

Licensed under either of [Apache License 2.0](LICENSE-APACHE) or [MIT license](LICENSE-MIT), at your option.
