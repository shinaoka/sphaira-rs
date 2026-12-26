//! The command-line driver against the reference outputs (`sphaira-rs#6`): converged energy terms
//! and iteration counts (`.out`), the energy terms of iteration 1 and the mixing history
//! (`.stdout`). Every test here is `#[ignore]`d. Set `SPHAIRA_FIXTURES_DIR` and run
//! `cargo test --release -p sphaira-cli --test fixtures -- --ignored`; if the variable is unset,
//! the tests skip unless `SPHAIRA_REQUIRE_FIXTURES=1` is set. Tests named `*_known_gap`
//! currently fail the gate.
//!
//! The acceptance of `#6` is `Utot` with the grid orbital values stored in single precision, as
//! the reference stores them (`grid-poisson-xc.md` §5.2). The other tests run in double precision
//! and compare every term.

use std::path::{Path, PathBuf};

use sphaira_cli::{ForceOutput, Input, RunOptions, RunResult, run_scf};
use sphaira_comm::SelfComm;
use sphaira_grid::{OrbitalPrecision, ZetaClampRule};
use sphaira_scf::ScfResult;

/// Gate on every compared energy (Ha).
const GATE: f64 = 1e-7;

#[path = "../../../tests/support/fixtures.rs"]
mod fixture_support;

fn fixtures() -> Option<PathBuf> {
    fixture_support::fixtures_root("CLI fixture comparison")
}

fn read(path: &Path) -> String {
    std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

/// Runs the deck of `name`, stopped after `max_iterations` if given.
fn run(
    root: &Path,
    name: &str,
    max_iterations: Option<usize>,
    precision: OrbitalPrecision,
) -> ScfResult {
    run_with_forces(root, name, max_iterations, precision, ForceOutput::Off).scf
}

fn run_with_forces(
    root: &Path,
    name: &str,
    max_iterations: Option<usize>,
    precision: OrbitalPrecision,
    forces: ForceOutput,
) -> RunResult {
    let deck = read(&root.join(format!("#2/{name}/{name}.dat")));
    let mut input = Input::parse(&deck).unwrap();
    if let Some(n) = max_iterations {
        input.max_iterations = n;
    }
    // These decks require basis or pseudopotential data from the fixtures.
    let data = if matches!(
        name,
        "H2O" | "Benzene" | "Cr2" | "Mol_MnO" | "HMn" | "Ndia2" | "Graphite4" | "GaAs"
    ) {
        root.join("DFT_DATA19")
    } else {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/DFT_DATA19")
    };
    // Fixture comparisons select the book §4.3 asymmetric ζ clamp rule.
    run_scf(
        &input,
        &data,
        RunOptions {
            precision,
            zeta_clamp: ZetaClampRule::Reference,
            forces,
        },
        &SelfComm,
        &mut std::io::sink(),
    )
    .unwrap()
}

/// The `Name.  value` line of the converged energy decomposition in a `.out` file.
fn converged_value(out: &str, name: &str) -> f64 {
    out.lines()
        .find_map(|l| {
            let rest = l.trim().strip_prefix(name)?.strip_prefix('.')?;
            rest.trim().parse().ok()
        })
        .unwrap_or_else(|| panic!("{name} is not in the reference output"))
}

/// What the reference prints for one SCF iteration on standard output.
struct Printed {
    weight: f64,
    u_ele: f64,
    norm_rd: f64,
    /// Mulliken population of each atom, both spins (4 decimals).
    populations: Vec<f64>,
}

fn printed_history(stdout: &str) -> Vec<Printed> {
    let number = |line: &str, key: &str| -> f64 {
        let rest = line.split_once(key).unwrap().1;
        rest.split_whitespace().next().unwrap().parse().unwrap()
    };
    let mut history: Vec<Printed> = Vec::new();
    for line in stdout.lines() {
        if line.contains("SCF=") && line.contains("MD=") {
            history.push(Printed {
                weight: f64::NAN,
                u_ele: f64::NAN,
                norm_rd: f64::NAN,
                populations: Vec::new(),
            });
        }
        let Some(current) = history.last_mut() else {
            continue;
        };
        if line.contains("MulP") && line.contains(" sum ") {
            current.populations.push(number(line, " sum "));
        } else if line.contains("Mixing_weight=") {
            current.weight = number(line, "Mixing_weight=");
        } else if line.contains("<DFT>  Uele") {
            current.u_ele = number(line, "=");
        } else if line.contains("<DFT>  NormRD") {
            current.norm_rd = number(line, "=");
        }
    }
    history
}

fn assert_terms(name: &str, terms: &[(&str, f64, f64)]) {
    let wrong: Vec<String> = terms
        .iter()
        .filter(|(_, got, expected)| got.is_nan() || (got - expected).abs() >= GATE)
        .map(|(term, got, expected)| {
            format!(
                "{term} {got:.12} ref {expected:.12} diff {:+.3e}",
                got - expected
            )
        })
        .collect();
    assert!(wrong.is_empty(), "{name}: {wrong:#?}");
}

/// The converged energy terms and, if `count_iterations`, the number of iterations.
fn check_with_precision(name: &str, count_iterations: bool, precision: OrbitalPrecision) {
    let Some(root) = fixtures() else { return };
    let reference = read(&root.join(format!("#2/{name}/{name}.out")));
    let result = run(&root, name, None, precision);
    assert!(result.converged);
    if count_iterations {
        let iterations = reference.lines().filter(|l| l.contains("SCF= ")).count();
        assert_eq!(result.history.len(), iterations, "{name}: iteration count");
    }
    // `Utot` first: the other terms only break its difference down.
    let mut terms: Vec<_> = result
        .history
        .last()
        .unwrap()
        .energy
        .labeled()
        .iter()
        .map(|&(term, got)| (term, got, converged_value(&reference, term)))
        .collect();
    terms.reverse();
    assert_terms(name, &terms);
}

/// The converged energy terms in double precision and, if `count_iterations`, the iteration count.
fn check(name: &str, count_iterations: bool) {
    check_with_precision(name, count_iterations, OrbitalPrecision::F64);
}

/// Energy terms of iteration 1.
///
/// The reference prints only `Uele` for a single iteration. The other references come from the
/// converged block of `.out` where they hold at iteration 1 too:
///
/// - `UH0` and `Ucore` do not depend on the density.
/// - H2 has one `s` orbital on each of two equivalent atoms, so symmetry and the electron number
///   fix the output density matrix: it is the converged one from iteration 1 on, and so is every
///   term evaluated with it.
///
/// For Methane no reference exists for the remaining terms at iteration 1.
fn check_first_iteration(name: &str, from_converged: &[&str]) {
    let Some(root) = fixtures() else { return };
    let out = read(&root.join(format!("#2/{name}/{name}.out")));
    let printed = printed_history(&read(&root.join(format!("#2/dump/{name}/{name}.stdout"))));
    let result = run(&root, name, Some(1), OrbitalPrecision::F64);
    let energy = result.history[0].energy;
    let mut terms = vec![("Uele", energy.u_ele, printed[0].u_ele)];
    terms.extend(
        energy
            .labeled()
            .iter()
            .filter(|(term, _)| from_converged.contains(term))
            .map(|&(term, got)| (term, got, converged_value(&out, term))),
    );
    assert_eq!(terms.len(), 1 + from_converged.len());
    assert_terms(name, &terms);
}

/// The mixing history of iterations `1..=last`.
///
/// Neither output prints the Pulay coefficients or the stored residuals. What the reference does
/// print per iteration fixes them indirectly and is compared here: NormRD (norm of the newest
/// residual), the mixing weight, and `Uele` and the atomic Mulliken populations of the output
/// density matrix, which follows from the input that the previous mixing step built. A wrong
/// Pulay coefficient at step `n` therefore shows at iteration `n + 1`. This is the strongest
/// check the fixtures allow without a patched reference (`sphaira-rs#2`).
///
/// The fixtures hold two reference runs of each deck (`.out` and `dump/.stdout`). Where their
/// NormRD differ by more than the gate, the reference does not reproduce itself and NormRD is not
/// compared; `unreproducible` lists those iterations. For Methane they differ at iteration 10
/// (relative 8e-6) and by 15 % at iteration 11, where `Uele` differs too, so the comparison ends at
/// iteration 10. For Graphite4 they differ at iteration 10 (relative 9e-5).
///
/// `with_final` is false when `last` is the converged iteration: the reference prints the weight
/// and NormRD of one more mixing step there, while the book leaves the loop before mixing
/// (`density-mixing.md`, "Overview of the SCF loop", step 4).
fn check_history(name: &str, last: usize, with_final: bool, unreproducible: &[usize]) {
    let Some(root) = fixtures() else { return };
    let printed = printed_history(&read(&root.join(format!("#2/dump/{name}/{name}.stdout"))));
    let second: Vec<f64> = read(&root.join(format!("#2/{name}/{name}.out")))
        .lines()
        .filter(|l| l.contains("SCF= "))
        .map(|l| {
            let rest = l.split_once("NormRD=").unwrap().1;
            rest.split_whitespace().next().unwrap().parse().unwrap()
        })
        .collect();
    // `zip` below stops at the shortest: a short reference would drop iterations silently.
    assert!(
        printed.len() >= last && second.len() >= last,
        "{name}: references hold {} (.stdout) and {} (.out) iterations, need {last}",
        printed.len(),
        second.len()
    );
    let mut skipped = Vec::new();
    let result = run(&root, name, Some(last), OrbitalPrecision::F64);
    assert_eq!(result.history.len(), last, "{name}: iteration count");
    let mut wrong = Vec::new();
    // Weight and NormRD are not energies and have no gate in the fixtures' tolerance table:
    // relative 1e-6, with an absolute floor for residuals that print as zero.
    let close = |got: f64, expected: f64| (got - expected).abs() <= (1e-6 * expected).max(1e-9);
    for ((ours, reference), &other) in result.history.iter().zip(&printed).zip(&second) {
        let n = ours.iteration;
        let mut compare = |what: &str, ok: bool, got: f64, expected: f64| {
            if !ok {
                wrong.push(format!("SCF={n} {what} {got:.12} ref {expected:.12}"));
            }
        };
        let u_ele = ours.energy.u_ele;
        compare(
            "Uele",
            (u_ele - reference.u_ele).abs() < GATE,
            u_ele,
            reference.u_ele,
        );
        if with_final || n < last {
            let (w, r) = (ours.mixing_weight, ours.norm_rd);
            compare("weight", close(w, reference.weight), w, reference.weight);
            if close(other, reference.norm_rd) {
                compare("NormRD", close(r, reference.norm_rd), r, reference.norm_rd);
            } else {
                skipped.push(n);
            }
        }
        assert_eq!(ours.populations.len(), reference.populations.len());
        for (&got, &expected) in ours.populations.iter().zip(&reference.populations) {
            // Half a unit of the last printed digit.
            compare("MulP", (got - expected).abs() <= 5e-5, got, expected);
        }
    }
    assert!(wrong.is_empty(), "{name}: {wrong:#?}");
    assert_eq!(
        skipped, unreproducible,
        "{name}: reference runs that differ"
    );
}

#[test]
#[ignore = "requires private fixtures"]
fn fixture_h2_first_iteration_energy() {
    check_first_iteration(
        "H2",
        &[
            "Ukin", "UH0", "UH1", "Una", "Unl", "Uxc0", "Uxc1", "Ucore", "Utot",
        ],
    );
}

#[test]
#[ignore = "requires private fixtures"]
fn fixture_methane_first_iteration_energy() {
    check_first_iteration("Methane", &["UH0", "Ucore"]);
}

/// H2 converges before the Pulay stage (4 iterations, `StartPulay` 5).
#[test]
#[ignore = "requires private fixtures"]
fn fixture_h2_mixing_history() {
    check_history("H2", 4, false, &[]);
}

/// Covers Hamiltonian mixing, simple mixing and the Pulay steps 6 to 9 (in iterations 7 to 10).
#[test]
#[ignore = "requires private fixtures"]
fn fixture_methane_mixing_history() {
    check_history("Methane", 10, true, &[10]);
}

#[test]
#[ignore = "requires private fixtures"]
fn fixture_h2_total_energy() {
    check("H2", true);
}

#[test]
#[ignore = "requires private fixtures"]
fn fixture_methane_total_energy() {
    check("Methane", false);
}

/// The two reference runs already differ by 15 % in NormRD at iteration 11 (see `check_history`),
/// and the Pulay steps after it decide whether 13 or 14 iterations reach the criterion.
#[test]
#[ignore = "known gap: 13 iterations, reference 14; energies agree; needs private fixtures"]
fn fixture_methane_iteration_count_known_gap() {
    check("Methane", true);
}

#[test]
#[ignore = "requires private fixtures"]
fn fixture_methane_vna_off_total_energy() {
    check("Methane_VNA_off", true);
}

#[test]
#[ignore = "requires private fixtures"]
fn fixture_methane_vna_off_total_energy_f32() {
    check_with_precision("Methane_VNA_off", true, OrbitalPrecision::F32);
}

#[test]
#[ignore = "requires private fixtures"]
fn fixture_h2o_total_energy() {
    check("H2O", true);
}

#[test]
#[ignore = "requires private fixtures"]
fn fixture_benzene_total_energy() {
    check("Benzene", true);
}

/// The acceptance of `#6`: converged `Utot` in the reference's storage convention.
fn check_acceptance(name: &str) {
    let Some(root) = fixtures() else { return };
    let reference = read(&root.join(format!("#2/{name}/{name}.out")));
    let result = run(&root, name, None, OrbitalPrecision::F32);
    assert!(result.converged);
    let got = result.history.last().unwrap().energy.total();
    assert_terms(name, &[("Utot", got, converged_value(&reference, "Utot"))]);
}

// "ours - reference" of `Utot` in double precision (Ha): H2 -2.0e-9, methane +3.2e-8,
// H2O +1.2e-8, benzene +2.3e-8.

#[test]
#[ignore = "requires private fixtures"]
fn fixture_h2_acceptance_utot_f32() {
    check_acceptance("H2");
}

#[test]
#[ignore = "requires private fixtures"]
fn fixture_methane_acceptance_utot_f32() {
    check_acceptance("Methane");
}

#[test]
#[ignore = "requires private fixtures"]
fn fixture_methane_vna_off_acceptance_utot_f32() {
    check_acceptance("Methane_VNA_off");
}

#[test]
#[ignore = "requires private fixtures"]
fn fixture_h2o_acceptance_utot_f32() {
    check_acceptance("H2O");
}

#[test]
#[ignore = "requires private fixtures"]
fn fixture_benzene_acceptance_utot_f32() {
    check_acceptance("Benzene");
}

/// Collinear spin-polarized run (`sphaira-rs#8`) with the grid orbital values in single precision:
/// iteration count, total spin moment and the energies `terms` (all of them if empty) against the
/// reference `.out`.
fn check_spin_acceptance(name: &str, expected_spin_moment: f64, terms: &[&str]) {
    let Some(root) = fixtures() else { return };
    let reference = read(&root.join(format!("#2/{name}/{name}.out")));
    let result = run(&root, name, None, OrbitalPrecision::F32);
    assert!(result.converged, "{name} did not converge");
    let iterations = reference.lines().filter(|l| l.contains("SCF= ")).count();
    assert_eq!(result.history.len(), iterations, "{name}: iteration count");
    let last = result.history.last().unwrap();
    assert!(
        (last.total_spin_moment - expected_spin_moment).abs() < 1e-5,
        "{name}: spin moment {} ref {expected_spin_moment}",
        last.total_spin_moment
    );
    let mut compared: Vec<_> = last
        .energy
        .labeled()
        .iter()
        .filter(|(term, _)| terms.is_empty() || terms.contains(term))
        .map(|&(term, got)| (term, got, converged_value(&reference, term)))
        .collect();
    assert!(!compared.is_empty() && compared.len() >= terms.len());
    compared.reverse();
    assert_terms(name, &compared);
}

// "ours - reference" of `Utot` (Ha): Cr2 +1.7e-8, Mol_MnO -2.1e-9, HMn -1.6e-9.

#[test]
#[ignore = "requires private fixtures"]
fn fixture_cr2_spin_moment_and_acceptance_f32() {
    check_spin_acceptance("Cr2", 0.0, &[]);
}

#[test]
#[ignore = "requires private fixtures"]
fn fixture_mol_mno_spin_moment_and_acceptance_f32() {
    check_spin_acceptance("Mol_MnO", 5.0, &[]);
}

/// The acceptance of `sphaira-rs#8`; every term is compared by the `_known_gap` test below.
#[test]
#[ignore = "requires private fixtures"]
fn fixture_hmn_spin_moment_and_acceptance_utot_f32() {
    check_spin_acceptance("HMn", 4.0, &["Utot"]);
}

/// Only the band energy `Uele`, which is not part of `Utot`, misses the gate. With the reference
/// density matrix every term of `Utot` agrees within 2e-9 Ha
/// (`sphaira-grid`, `fixture_hmn_fixed_dm_u_tot`).
#[test]
#[ignore = "known gap: Uele +1.09e-7 Ha, gate 1e-7 Ha; Utot agrees; needs private fixtures"]
fn fixture_hmn_spin_moment_and_acceptance_f32_known_gap() {
    check_spin_acceptance("HMn", 4.0, &[]);
}

// --- M6 Band SCF fixtures (`sphaira-rs#7`): Ndia2, Graphite4, GaAs ---
// "ours - reference" of `Utot` in double precision (Ha): Ndia2 -1.1e-9, Graphite4 +1.5e-8,
// GaAs -3.5e-7. The reference stores the grid orbital values in single precision, where GaAs
// differs by -1.6e-8.

/// Covers Kerker iterations 1..4 and the first two RMM-DIISK Pulay steps (5 -> 6 and 6 -> 7).
#[test]
#[ignore = "requires private fixtures"]
fn fixture_ndia2_mixing_history() {
    check_history("Ndia2", 7, true, &[]);
}

/// Covers Band solver with RMM-DIIS (Hamiltonian, simple and Pulay stages).
#[test]
#[ignore = "requires private fixtures"]
fn fixture_graphite4_mixing_history() {
    check_history("Graphite4", 10, true, &[10]);
}

#[test]
#[ignore = "requires private fixtures"]
fn fixture_ndia2_total_energy() {
    check("Ndia2", false);
}

#[test]
#[ignore = "requires private fixtures"]
fn fixture_ndia2_acceptance_utot_f32() {
    check_acceptance("Ndia2");
}

#[test]
#[ignore = "requires private fixtures"]
fn fixture_graphite4_total_energy() {
    check("Graphite4", true);
}

#[test]
#[ignore = "requires private fixtures"]
fn fixture_graphite4_acceptance_utot_f32() {
    check_acceptance("Graphite4");
}

#[test]
#[ignore = "requires private fixtures"]
fn fixture_gaas_acceptance_utot_f32() {
    check_acceptance("GaAs");
}

// --- Forces (`sphaira-rs#77`) ---

/// The three force components (Ha/bohr) per atom of the `<coordinates.forces` block of a `.out`
/// file: index, element, coordinates (Å), force (`energy-force.md`, "Sign and units").
fn reference_forces(out: &str) -> Vec<[f64; 3]> {
    out.lines()
        .skip_while(|l| !l.trim_start().starts_with("<coordinates.forces"))
        .skip(1)
        .take_while(|l| !l.trim_start().starts_with("coordinates.forces>"))
        .filter_map(|l| {
            let words: Vec<&str> = l.split_whitespace().collect();
            (words.len() == 8).then(|| [5, 6, 7].map(|i| words[i].parse().unwrap()))
        })
        .collect()
}

/// Every component of the total forces against the reference, for both orbital precisions. The
/// largest differences are printed before the gate is applied.
fn check_forces(name: &str) {
    let Some(root) = fixtures() else { return };
    let reference = reference_forces(&read(&root.join(format!("#2/{name}/{name}.out"))));
    let largest = [OrbitalPrecision::F32, OrbitalPrecision::F64].map(|precision| {
        let result = run_with_forces(&root, name, None, precision, ForceOutput::Total);
        assert!(result.scf.converged, "{name} did not converge");
        assert_eq!(result.scf.overlap_modified, 0, "{name}: S was regularized");
        let forces = result.forces.unwrap();
        assert_eq!(forces.total.len(), reference.len(), "{name}: atoms");
        let ours = forces.total.as_flattened().iter();
        let largest = ours
            .zip(reference.as_flattened())
            .enumerate()
            .map(|(i, (a, b))| {
                let difference = (a - b).abs();
                // `f64::max` drops a NaN.
                assert!(
                    difference.is_finite(),
                    "{name} {precision:?}: atom={} axis={}: non-finite difference {difference}",
                    i / 3,
                    i % 3
                );
                difference
            })
            .fold(0.0, f64::max);
        println!("{name} {precision:?}: largest force difference {largest:.3e} Ha/bohr");
        largest
    });
    assert!(largest.iter().all(|&d| d < GATE), "{name}: {largest:?}");
}

#[test]
#[ignore = "requires private fixtures"]
fn fixture_h2_forces() {
    check_forces("H2");
}

#[test]
#[ignore = "requires private fixtures"]
fn fixture_h2o_forces() {
    check_forces("H2O");
}

#[test]
#[ignore = "requires private fixtures"]
fn fixture_methane_forces() {
    check_forces("Methane");
}

#[test]
#[ignore = "requires private fixtures"]
fn fixture_methane_vna_off_forces() {
    check_forces("Methane_VNA_off");
}

#[test]
#[ignore = "requires private fixtures"]
fn fixture_benzene_forces() {
    check_forces("Benzene");
}

#[test]
#[ignore = "requires private fixtures"]
fn fixture_ndia2_forces() {
    check_forces("Ndia2");
}

#[test]
#[ignore = "requires private fixtures"]
fn fixture_graphite4_forces() {
    check_forces("Graphite4");
}

#[test]
#[ignore = "requires private fixtures"]
fn fixture_gaas_forces() {
    check_forces("GaAs");
}

#[test]
#[ignore = "requires private fixtures"]
fn fixture_cr2_forces() {
    check_forces("Cr2");
}

#[test]
#[ignore = "requires private fixtures"]
fn fixture_mol_mno_forces() {
    check_forces("Mol_MnO");
}

#[test]
#[ignore = "requires private fixtures"]
fn fixture_hmn_forces() {
    check_forces("HMn");
}
