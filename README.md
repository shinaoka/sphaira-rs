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
  `Ucore`, `UH0`, with the forces and the strain derivative (stress) of these terms.
- `sphaira-grid`: grid specification, partition, fields, atom spheres, communication plans and constant fields.
- `sphaira-scf`: Bloch sums, eigenproblem (real `Cluster` and complex `Band`), occupations, density matrix,
  `Simple`, `RMM-DIIS`, `Kerker` and `RMM-DIISK` mixing, total energy, the `Scf` driver, the total forces and the stress.
- `sphaira-cli`: reads an input file and runs one single-point `Cluster` or `Band` SCF and reports spin moments for spin-polarized runs, the forces and the stress.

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

The correlation of `LSDA-PW` and `GGA-PBE` uses a symmetric bound on `ζ` by default: `ζ > bound` becomes `bound` and
`ζ < -bound` becomes `-bound`, so exchanging up and down leaves the energy unchanged and swaps the spin channels of
the potentials. The bound is a parameter of the rule, defaulting to `0.999999` (`DEFAULT_ZETA_BOUND`,
`ZetaClampRule::default()`, printed as `Zeta clamp: symmetric 0.999999`). Where the bound acts, the `ζ`-derivative
term of the correlation potential is dropped, so the potential is the derivative of the energy actually evaluated.
The formulas are finite at `ζ = ±1`, and a bound close to 1 keeps fully polarized regions close to the unclamped
energy: relative to a bound of 1, the H atom `Utot` changes by less than `2e-6` Ha with the default, whereas the old
`0.99` bound shifted it by about `-0.6 mHa` for `LSDA-PW` and `-0.1 mHa` for `GGA-PBE` (issue #114). Select another
bound with `--zeta-clamp symmetric:<bound>` on the CLI or `ZetaClampRule::symmetric(bound)` in the library, for
example `--zeta-clamp symmetric:0.99` for the former bound. The book §4.3 asymmetric rule (`ζ > 0.99` becomes `0.99`,
and only `ζ < -1` becomes `-0.99`) is selected explicitly with `--zeta-clamp reference`
(`ZetaClampRule::Reference` in the library) for comparison with the reference; the fixture tests select it.
`LSDA-CA` is unchanged.

The angular Lebedev grid of the atom-centered atomic-density XC correction (`scf.Num.Leb.Grid`,
`grid-poisson-xc.md` §4.7) defaults to 590 points. The input accepts the reference orders 50, 110,
194, 302, 434, 590 and the extended standard orders 770, 974, 1202, 1454, 1730 and 2030; any other
value is an input error. The default stays at 590 for now.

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

### Stress

With `scf.stress.tensor on` (default `off`) the CLI prints the symmetrized stress `Σ/Ω` in Hartree/bohr³ and the
pressure in GPa; `--stress terms` adds every term as `Σ` in Hartree, not symmetrized. Supported: the same as for the
forces (`Cluster` and `Band`, non-spin-polarized and collinear spin, LDA and GGA-PBE, `scf.ProExpn.VNA` on and off).

- `Σ_γη = dA/dε_γη` with the free energy `A = Utot - T*S`, where the lattice, the atoms and the grid origin are strained
  together and the grid divisions and the k mesh are fixed. Diagonal components are positive when the cell wants to
  shrink; the pressure is `P = -tr Σ / (3Ω)`.
- In the library, `Scf::forces_and_stress` returns `Forces` and `Stress` of the same final state. `Stress` has the
  pressure and the gradient with respect to the lattice vectors (`Stress::lattice_gradient`) as methods.
- The warnings of the forces (SCF not converged, eigenvalues of the overlap matrix replaced) apply to the stress too.
- GGA density gradients use the orientation-independent Voronoi-neighbour rule by default (`grid-poisson-xc.md`
  §4.5.1). `--gga-gradient fit27` selects the 27-point polynomial fit for comparison with the reference fixtures
  (§4.5.2); the fixture tests of the skewed GGA systems select it and keep their gates. For the default rule the GGA
  stress term is the exact derivative of the discretized energy with the Voronoi coefficients `c_d` held fixed under
  strain (§4.5.3); the 27-point option uses the same TN23 covariant form as the reference, which is exact for a
  diagonal strain but not for a shear.

Measured against central differences of `A` after a full SCF (public data, `f64` orbital values and projector
overlaps, `scf.criterion 1e-13`), the largest of the six components in Ha per cell, for each strain step. "Without" is
the same comparison without the atomic-density XC correction in both the stress and the energy:

| System | `1e-2` | `1e-3` | `1e-4` | `1e-5` | `1e-5`, without |
| --- | --- | --- | --- | --- | --- |
| Diamond, skewed, displaced, 3x2x2 k points, LDA | `5.2e-4` | `1.4e-4` | `1.0e-5` | `8.4e-6` | `1.1e-5` |
| The same, GGA-PBE | `3.5e-4` | `1.8e-4` | `1.0e-5` | `8.4e-6` | `1.1e-5` |
| O2, spin-polarized, GGA-PBE | `3.0e-4` | `4.0e-5` | `1.0e-7` | `5.2e-9` | `3.7e-9` |
| H2O (`Cluster`), GGA-PBE | `1.5e-4` | `3.2e-4` | `4.7e-5` | `9.8e-6` | `5.3e-9` |
| H2O, `scf.ProExpn.VNA off` | `1.3e-3` | `3.6e-4` | `4.7e-5` | `9.8e-6` | `5.0e-9` |

Every component is within `1e-5` Ha at one of these steps, and so is `3ΩP` against `-dA/dV` under uniform scaling
(best step: diamond `3.0e-6` and `2.9e-6`, O2 `2.4e-9`, H2O `3.0e-6` for both). Small steps are limited by jumps of the energy, not by
the stress: the Perdew-Zunger correlation energy is discontinuous at `r_s = 1`, and the partial-core density of carbon
does not vanish (`8.8e-10`) at the radius where it is truncated.

A finite-difference step is safe only when no quadrature point crosses the `r_s = 1` jump of the Perdew-Zunger
correlation energy inside the interval; no general limit is known
([book](https://github.com/shinaoka/ab-initio-common-rust-substrate/blob/d84ae9d/src/methods/lcao-openmx/modules/energy-force.md#finite-differences-and-the-jump-of-the-correlation-energy)).
Measured in the book: a strain step of `1e-5` is safe in the five periodic stress systems (agreement within `7.2e-7` Ha
with `f64` orbitals and projector overlaps, `scf.criterion 1e-13`); at `1e-4` the largest deviation is `5.1e-5` Ha
(Ndia2), and at `5e-4` with `f32` grid orbitals it is still `6.5e-5` Ha. In Ndia2 a `Uxc` step lies between `1e-4` and
`2e-4` bohr displacement, so a finite-difference force at `2e-4` or `5e-4` bohr differs from the analytic force by
`7.8e-4` or `3.5e-4` Ha/bohr. Equal finite differences of two programs at the same step only show that their energies
agree, not that a stress is right.

The tests are heavy (1 to 4 minutes each with four
threads):

```
cargo test --release -p sphaira-scf --test stress -- --ignored --nocapture --test-threads=1
```

The comparison with the reference (`fixture_*_stress` in `sphaira-cli`, gate `1e-6` Ha per term) needs the private
fixtures; see [Known deviations](#known-deviations).

### Known deviations

#### Forces

The reference-force gate is `1e-7` Ha/bohr. Ten of the eleven reference systems pass it; Ndia2 (band) is the single
known deviation, tracked as
[ab-initio-common-rust-substrate#13](https://github.com/shinaoka/ab-initio-common-rust-substrate/issues/13). The table
gives the maximum absolute difference `|F_sphaira - F_reference|` per system, the largest over both orbital precisions
(`f32` and `f64`) in `fixture_*_forces`.

| System | Max \|F_sphaira - F_reference\| (Ha/bohr) | Gate (`1e-7` Ha/bohr) |
| --- | --- | --- |
| H2 | `1.2e-8` | pass |
| H2O | `2.3e-8` | pass |
| Methane | `8.9e-9` | pass |
| Methane_VNA_off | `9.1e-9` | pass |
| Benzene | `3.4e-8` | pass |
| Ndia2 | `3.3e-6` | fail (known deviation) |
| Graphite4 | `4.6e-8` | pass |
| GaAs | `5.8e-12` | pass |
| Cr2 | `1.5e-8` | pass |
| Mol_MnO | `7.5e-9` | pass |
| HMn | `1.7e-8` | pass |

`fixture_ndia2_forces` therefore does not pass: that is an accepted known deviation, not a passing test, and the gate
is unchanged. Sphaira's analytic Ndia2 forces agree with its own finite-difference check to `4.9e-8` Ha/bohr, so
internal consistency holds and the open question is on the reference side.

The term-by-term output of the reference shows that the nonlocal term is responsible.

#### Stress

The gate is `1e-6` Ha on every component of every symmetrized term that the reference prints, and on the total (plus
the rounding of the printed `Σ/Ω`, `5e-9 Ω`). The table gives the largest differences over both orbital precisions, with
the textbook GGA form. "Other terms" are the Pulay, kinetic, grid, Hartree, GGA, atomic-density XC and pair terms.

| System | Nonlocal (Ha) | Neutral atom (Ha) | Other terms (Ha) | Total (Ha) | Rounding of the total (Ha) | Gate |
| --- | --- | --- | --- | --- | --- | --- |
| Methane_VNA_off | `5.9e-9` | not printed | `1.1e-7` | `2.4e-5` | `3.4e-5` | pass |
| HMn | `4.0e-9` | `3.3e-8` | `1.6e-7` | `3.0e-5` | `3.2e-5` | pass |
| Ndia2 | `7.2e-4` | `1.1e-5` | `7.7e-5` (kinetic), `4.6e-5` (Pulay), rest `5.4e-7` | `7.3e-4` | `3.8e-7` | fail (known deviation) |
| Diamond_Skew_LSDA | `9.1e-4` | `1.7e-5` | `5.6e-7` | `9.1e-4` | `3.6e-7` | fail (known deviation) |
| Diamond_Skew_PBE | `1.2e-3` | `1.7e-5` | `5.4e-7` | `1.2e-3` | `3.6e-7` | fail (known deviation) |
| Graphite4 | `1.5e-4` | `1.0e-5` | `6.1e-7` | `1.4e-4` | `3.5e-6` | fail (known deviation) |
| GaAs | `4.0e-6` | `2.1e-6` | `1.03e-6` (XC quadrature), rest `7.7e-7` | `6.0e-6` | `1.5e-6` | fail (known deviation) |

The two molecules have large boxes, so their totals are tested only to about `3e-5` Ha; the separate terms are the
sharper test there.

The deviations are tracked in
[ab-initio-common-rust-substrate#15](https://github.com/shinaoka/ab-initio-common-rust-substrate/issues/15). On all five
inputs the total stress of sphaira-rs agrees with central differences of its free energy, and the reference's does not.
Largest of the six components in Ha (`fixture_*_fd_check`, `f64` orbitals and projector overlaps, `scf.criterion 1e-13`):

| Input | sphaira - FD, step `1e-4` | sphaira - FD, step `1e-5` | reference - FD, step `1e-5` |
| --- | --- | --- | --- |
| Ndia2 | `5.1e-5` | `5.7e-8` | `7.3e-4` |
| Diamond_Skew_LSDA | `4.0e-5` | `7.2e-7` | `9.1e-4` |
| Diamond_Skew_PBE | `1.0e-5` | `7.0e-7` | `1.2e-3` |
| Graphite4 | `6.3e-7` | `5.1e-7` | `1.4e-4` |
| GaAs | `3.0e-6` | `3.0e-7` | `5.5e-6` |

This tests the total, not each term. The code and the gate are unchanged.
`fixture_*_stress` gates all terms except those that deviate, and the total without them; it passes for the seven systems.
`fixture_*_stress_known_gap` gates everything and fails for the last five.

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
  rules (`N = 50, 110, 194, 302, 434, 590, 770, 974, 1202, 1454, 1730, 2030`) for the atomic-density XC
  correction, waiting on upstream `lebedev_rule` in `tenferro-sci-rs`
  ([tensor4all/tenferro-sci-rs#101](https://github.com/tensor4all/tenferro-sci-rs/issues/101)).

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
option. Third-party notices, including the BSD-2-Clause and BSD-3-Clause licenses for the SciPy-derived Lebedev
tables, are in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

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
