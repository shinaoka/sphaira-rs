# sphaira-rs

A Rust implementation of an electronic-structure method in the style of OpenMX: numerical pseudo-atomic orbitals,
norm-conserving pseudopotentials and real-space grids, designed for distributed memory from the start.

sphaira-rs is **not** OpenMX and not an official successor of OpenMX. It is implemented from the specifications in
[ab-initio-common-rust-substrate](https://github.com/shinaoka/ab-initio-common-rust-substrate) under a
[clean-room procedure](https://github.com/shinaoka/ab-initio-common-rust-substrate/blob/main/src/process/clean-room.md).

## Status

Planning. No code yet. The plan is tracked in the issues.

First goal: a self-consistent field (SCF) calculation (Cluster and Band, non-spin-polarized and collinear spin,
LDA and GGA-PBE) whose total energy agrees with the reference implementation on small systems.

## Specification version

The specification version this repository is built against is recorded in [`SPEC_VERSION`](SPEC_VERSION)
(a commit of the specification book).

Key design chapters:

- [Data structures for a parallel SCF](https://github.com/shinaoka/ab-initio-common-rust-substrate/blob/main/src/methods/lcao-openmx/design/data-structures.md)
- [A visual guide to the data structures](https://github.com/shinaoka/ab-initio-common-rust-substrate/blob/main/src/methods/lcao-openmx/design/data-structures-guide.md)

## Upstream

Generic numerical routines will come from [tenferro-rs](https://github.com/tensor4all/tenferro-rs) and
[tenferro-sci-rs](https://github.com/tensor4all/tenferro-sci-rs) (tracked in
[shinaoka/sphaira-rs#13](https://github.com/shinaoka/sphaira-rs/issues/13); neither is in `[workspace.dependencies]`
yet). Local stand-ins carried until the upstream routine is available:

- `sphaira_atomdata::spherical_bessel_j` (`crates/sphaira-atomdata/src/bessel/mod.rs`) — waiting on
  [tensor4all/tenferro-sci-rs#13](https://github.com/tensor4all/tenferro-sci-rs/issues/13) (`spherical_jn`).
- `sphaira_grid::GridPartition` and `sphaira_grid::floor_partition_range` (`crates/sphaira-grid/src/partition/mod.rs`) —
  rank-count-only pencil decomposition using `floor(N*c/P)..floor(N*(c+1)/P)` so `SelfComm` and `SimComm` work without
  MPI, waiting on [tensor4all/pencil-rs#238](https://github.com/tensor4all/pencil-rs/issues/238) (0.1.0 release and an
  MPI-free geometry/pencil API). Note: `SPEC_VERSION` (`9a63152`) specifies row-major `(i1, i2, i3)` grid fields with
  spin as the leading axis, whereas `pencil-rs` currently enforces a column-major contract with trailing extra axes;
  this layout divergence is escalated as a book item, and any conversion for `pencil-fft` will be an explicit named
  buffer conversion when Poisson arrives.
- `sphaira_grid::LebedevRule` (`crates/sphaira-grid/src/xc/lebedev.rs`) — octahedral-orbit Lebedev angular quadrature
  rules (`N = 50, 110, 194, 302, 434, 590`) for the atomic-density XC correction, waiting on upstream `lebedev_rule`
  in `tenferro-sci-rs` ([tensor4all/tenferro-sci-rs#101](https://github.com/tensor4all/tenferro-sci-rs/issues/101)).

## License

Licensed under either of [Apache License 2.0](LICENSE-APACHE) or [MIT license](LICENSE-MIT), at your option.
