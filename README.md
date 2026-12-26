# sphaira-rs

A Rust implementation of an electronic-structure method in the style of OpenMX: numerical pseudo-atomic orbitals,
norm-conserving pseudopotentials and real-space grids, designed for distributed memory from the start.

sphaira-rs is **not** OpenMX and not an official successor of OpenMX. It is implemented from the specifications in
[ab-initio-common-rust-substrate](https://github.com/shinaoka/ab-initio-common-rust-substrate) under a
[clean-room procedure](https://github.com/shinaoka/ab-initio-common-rust-substrate/blob/main/src/process/clean-room.md).

## Status

Early development. Collinear `Cluster` and `Band` SCF run from an input file; the `Band` path uses the spin-resolved
`H` of each spin channel and reports per-channel band energies whose sum is `Uele`. The remaining disagreement at the
target accuracy is the `Uele` term of the collinear-spin HMn fixture (sphaira-rs#8). The plan is tracked in the issues
(`#1`). What exists:

- `sphaira-comm`: the `Comm` trait with `SelfComm`, `SimComm` (ranks as threads) and `MpiComm` (feature `mpi`).
- `sphaira-atomdata`: PAO and VPS readers, radial tables, spherical Bessel transforms, real spherical harmonics.
- `sphaira-structure`, `sphaira-blocks`: structure, pair graph, k-point mesh, partitions, distributed block matrices.
- `sphaira-twocenter`: `S`, `T`, `V_NL`, `V_NA` (projector expansion), `H0` and the screened pair energies
  `Ucore`, `UH0`.
- `sphaira-grid`: grid specification, partition, fields, atom spheres, communication plans and constant fields.
- `sphaira-scf`: Bloch sums, eigenproblem (real `Cluster` and complex `Band`), occupations, density matrix,
  `Simple`, `RMM-DIIS`, `Kerker` and `RMM-DIISK` mixing, total energy, the `Scf` driver and the total forces.
- `sphaira-cli`: reads an input file and runs one single-point `Cluster` or `Band` SCF and reports spin moments for spin-polarized runs and the forces.

```
cargo run --release -p sphaira-cli -- input.dat --data data/DFT_DATA19
```

The acceptance of [sphaira-rs#6](https://github.com/shinaoka/sphaira-rs/issues/6) (`Cluster`) and
[sphaira-rs#7](https://github.com/shinaoka/sphaira-rs/issues/7) (`Band`) is the total energy `Utot` within `1e-7` Ha
with the reference's storage convention, grid orbital values in single precision (`--orbital-precision f32`).
H2, methane, water, benzene, diamond (Ndia2), Graphite4 and GaAs meet it on one rank, and every energy term agrees
within `1e-7` Ha as well. In double precision the same holds except for GaAs (`Utot` `-3.5e-7` Ha), because the
reference stores the orbital values in single precision. Methane converges in 13 iterations instead of 14.
The comparisons need the private fixtures:

```
SPHAIRA_FIXTURES_DIR=/path/to/fixtures SPHAIRA_REQUIRE_FIXTURES=1 cargo test -p sphaira-cli --test fixtures --profile ci -- --ignored
```

The fixture tests of `sphaira-twocenter` compare H2, methane and diamond (Ndia2) with the reference output at `1e-7`
Ha:

```
SPHAIRA_FIXTURES_DIR=/path/to/fixtures SPHAIRA_REQUIRE_FIXTURES=1 cargo test -p sphaira-twocenter --test m0_fixtures -- --nocapture
```

The grid energies `UH1`, `Uxc0` and `Uxc1`, and the full fixed-density `Utot` with each of its terms, are compared for
the reference's own density matrix, including the two spin channels of Cr2, Mol_MnO and HMn (all agree within `1e-7`
Ha):

```
SPHAIRA_FIXTURES_DIR=/path/to/fixtures SPHAIRA_REQUIRE_FIXTURES=1 cargo test -p sphaira-grid --test grid_energies -- --nocapture
```

The fixtures repository is private. For all fixture tests, `SPHAIRA_FIXTURES_DIR` names the local fixture directory:
when it is unset, the tests print a skip message and pass without comparing anything (so public CI skips them); when it
is set to a path that is not a directory, the tests panic. Setting `SPHAIRA_REQUIRE_FIXTURES=1` makes them panic
instead of skipping when `SPHAIRA_FIXTURES_DIR` is unset.

The collinear spin-polarized Cluster SCF fixtures of
[sphaira-rs#8](https://github.com/shinaoka/sphaira-rs/issues/8) meet the `1e-7` Ha gate on `Utot` with
`--orbital-precision f32 --zeta-clamp reference`: `+1.7e-8` Ha (Cr2), `-2.1e-9` Ha (Mol_MnO) and `-1.6e-9` Ha (HMn), with the reference's
iteration counts and spin moments (`0`, `5` and `4` μB). Every other energy term agrees within the gate as well, except
the band energy `Uele` of HMn (`+1.09e-7` Ha), which is not part of `Utot`. In double precision `Utot` also meets the
gate, but `Uele` differs by up to `1.0e-6` Ha (Cr2).

The criterion of sphaira-rs#8 is these three total energies, in single-precision grid orbitals, within the unchanged
`1e-7` Ha gate. The band energy `Uele` of HMn remains a follow-up issue
([substrate#10](https://github.com/shinaoka/ab-initio-common-rust-substrate/issues/10)).

The correlation of `LSDA-PW` and `GGA-PBE` clamps `ζ` at `±0.99` by default: `ζ > 0.99` becomes `0.99` and
`ζ < -0.99` becomes `-0.99`, so exchanging up and down leaves the energy unchanged and swaps the spin channels of the
potentials. The book §4.3 asymmetric rule (`ζ > 0.99` becomes `0.99`, and only `ζ < -1` becomes `-0.99`) is selected
explicitly with `--zeta-clamp reference` (`ZetaClampRule::Reference` in the library) for comparison with the reference;
the fixture tests select it. `LSDA-CA` is unchanged.

### Forces

After the SCF loop the CLI prints the total force on every atom in Hartree/bohr; `--forces terms` adds every term and
`--forces off` skips them. Supported: `Cluster` and `Band`, non-spin-polarized and collinear spin, LDA and GGA-PBE,
`scf.ProExpn.VNA` on and off.

- The force is `-dA/dR` with the free energy `A = Utot - T*S`, which is printed next to `Utot`; it is not the
  derivative of `Utot`.
- The net force is **not** removed. It is not zero, because the grid does not move with the atoms.
- The Pulay term does not hold when the regularization of the overlap matrix replaces negative eigenvalues; the CLI
  prints a warning then, and also when the SCF did not converge.
- `scf.fixed.grid x y z` (bohr) fixes the grid origin, which otherwise follows the centroid of the atoms. Use it, with
  explicit `Atoms.UnitVectors`, to compare energies of displaced atoms. The CLI prints the origin of every run.

Measured against central differences of `A` after a full SCF (public data, `f64` orbital values and projector
overlaps, `scf.criterion 1e-13`, GGA-PBE, step `1e-5` bohr, largest of three components): H2 `2.4e-10`,
spin-polarized O2 `2.1e-9`, displaced diamond with 2x2x2 k points `3.5e-8`, H2O `9.8e-6` with `scf.ProExpn.VNA` on and
off (Ha/bohr). The H2O number is one quadrature point on the discontinuity of the Perdew-Zunger correlation energy at
`r_s = 1`, not an error of the force. With the reference's `f32` projector overlaps (`ScfParams::vna_overlap_precision`,
the setting of the CLI) the energy is rough at the `1e-8` Ha level, which limits such comparisons to about `1e-5`
Ha/bohr. The tests are heavy:

```
cargo test --release -p sphaira-scf --test forces -- --ignored --nocapture --test-threads=1
```

The comparison with the reference forces (`fixture_*_forces` in `sphaira-cli`, gate `1e-7` Ha/bohr) needs the private
fixtures; see [Known deviations](#known-deviations).

### Known deviations

The reference-force gate is `1e-7` Ha/bohr. Ten of the eleven reference systems pass it; Ndia2 (band) is the single
known deviation, tracked as
[ab-initio-common-rust-substrate#13](https://github.com/shinaoka/ab-initio-common-rust-substrate/issues/13). The table
gives the maximum absolute difference `|F_sphaira - F_reference|` per system where it was recorded; for the other ten
systems only the gate status was recorded, and the largest difference among them is `4.6e-8` Ha/bohr.

| System | Max \|F_sphaira - F_reference\| (Ha/bohr) | Gate (`1e-7` Ha/bohr) |
| --- | --- | --- |
| H2 | not recorded | pass |
| H2O | not recorded | pass |
| Methane | not recorded | pass |
| Methane_VNA_off | not recorded | pass |
| Benzene | not recorded | pass |
| Ndia2 | `3.3e-6` | fail (known deviation) |
| Graphite4 | not recorded | pass |
| GaAs | not recorded | pass |
| Cr2 | not recorded | pass |
| Mol_MnO | not recorded | pass |
| HMn | not recorded | pass |

`fixture_ndia2_forces` therefore does not pass: that is an accepted known deviation, not a passing test, and the gate
is unchanged. Sphaira's analytic Ndia2 forces agree with its own finite-difference check to `4.9e-8` Ha/bohr, so
internal consistency holds and the open question is on the reference side.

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

`sphaira-rs` is licensed under either of [Apache License 2.0](LICENSE-APACHE) or [MIT license](LICENSE-MIT), at your
option.

### PAO and VPS data (`data/DFT_DATA19/`)

The six `.pao` and `.vps` files bundled in [`data/DFT_DATA19/`](data/DFT_DATA19/README.md) (`PAO/H5.0.pao`,
`PAO/C5.0.pao`, `PAO/O6.0.pao`, `VPS/H_PBE19.vps`, `VPS/C_PBE19.vps`, `VPS/O_PBE19.vps`) are **input data distributed
with OpenMX (not OpenMX source code)**. They are unmodified `.pao` and `.vps` data tables from the OpenMX `DFT_DATA19`
database (T. Ozaki and co-workers, <https://www.openmx-square.org/>), as distributed in OpenMX 4.0
([`dc1394/openmx4.0_gpu`](https://github.com/dc1394/openmx4.0_gpu) at commit
`3871b1f0fb880aa1ee3b3201e7f51d6bdf6c6e96`). No OpenMX source code, headers, manuals, or binaries are included or
inspected.

**Redistribution terms:** As documented in
[`shinaoka/ab-initio-common-rust-substrate`](https://github.com/shinaoka/ab-initio-common-rust-substrate/blob/34c1c3c/src/process/license.md)
at commit `34c1c3c` (`src/process/license.md`, confirmed with OpenMX principal author T. Ozaki in November 2026), the
OpenMX PAO and VPS databases may be incorporated and redistributed provided their origin (OpenMX, T. Ozaki and
co-workers, <https://www.openmx-square.org/>) is stated and related OpenMX papers are cited when results are
published.

`sphaira-rs` does not fetch `DFT_DATA19` automatically: tests that need additional elements or cutoffs read them from a
local fixture directory (`DFT_DATA19/`), and users running `sphaira-cli` for other species pass a
local `DFT_DATA19` directory via `--data`.
