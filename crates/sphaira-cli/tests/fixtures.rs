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
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use sphaira_cli::{ForceOutput, Input, RunOptions, RunResult, System, run_scf};
use sphaira_comm::{SelfComm, SpeciesId};
use sphaira_grid::{GgaGradientRule, OrbitalPrecision, ZetaClampRule};
use sphaira_scf::{Scf, ScfParams, ScfResult, Stress};
use sphaira_structure::Structure;
use sphaira_twocenter::VnaOverlapPrecision;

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

fn run_with_forces_and_rule(
    root: &Path,
    name: &str,
    max_iterations: Option<usize>,
    precision: OrbitalPrecision,
    forces: ForceOutput,
    gga_gradient: GgaGradientRule,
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
    // Fixture comparisons select the book §4.3 asymmetric ζ clamp rule and, for skewed GGA
    // fixtures, the 27-point comparison gradient rule (§4.5.4).
    run_scf(
        &input,
        &data,
        RunOptions {
            precision,
            zeta_clamp: ZetaClampRule::Reference,
            forces,
            gga_gradient,
            ..RunOptions::default()
        },
        &SelfComm,
        &mut std::io::sink(),
    )
    .unwrap()
}

fn run_with_forces(
    root: &Path,
    name: &str,
    max_iterations: Option<usize>,
    precision: OrbitalPrecision,
    forces: ForceOutput,
) -> RunResult {
    run_with_forces_and_rule(
        root,
        name,
        max_iterations,
        precision,
        forces,
        GgaGradientRule::Voronoi,
    )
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
    let gga_gradient = if name == "GaAs" {
        GgaGradientRule::Fit27
    } else {
        GgaGradientRule::Voronoi
    };
    let result = run_with_forces_and_rule(
        &root,
        name,
        None,
        OrbitalPrecision::F32,
        ForceOutput::Off,
        gga_gradient,
    )
    .scf;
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

// --- Stress (`sphaira-rs#101`, reference outputs of `sphaira-rs#102`) ---

/// Gate on every component of every stress term (Ha).
const STRESS_GATE: f64 = 1e-6;

type Matrix = [[f64; 3]; 3];

/// The 3x3 matrix after the only line `title` (without the surrounding blanks and the colon), or
/// `None` if the reference did not print it.
fn printed_matrix(stdout: &str, title: &str) -> Option<Matrix> {
    let is_title = |l: &str| l.trim().trim_end_matches(':').trim_end() == title;
    let titles = stdout.lines().filter(|l| is_title(l)).count();
    assert!(titles <= 1, "`{title}` is printed {titles} times");
    let mut rows = stdout.lines().skip_while(|l| !is_title(l)).skip(1);
    if title == "Stress tensor (Hartree/bohr^3)" {
        // An underline and an empty line.
        rows.nth(1);
    }
    (titles == 1).then(|| {
        std::array::from_fn(|_| {
            let row: Vec<f64> = rows
                .next()
                .unwrap()
                .split_whitespace()
                .map(|w| w.parse().unwrap())
                .collect();
            row.try_into().unwrap()
        })
    })
}

/// Symmetric part of the sum of `terms`.
fn symmetric_sum(terms: &[&Matrix]) -> Matrix {
    std::array::from_fn(|g| {
        std::array::from_fn(|e| terms.iter().map(|t| 0.5 * (t[g][e] + t[e][g])).sum())
    })
}

/// `(label, titles in the reference output, our terms)`.
///
/// The reference prints some terms transposed, so the symmetric parts are compared. It adds the
/// volume terms of the grid energies only to the total, and `Ucore` and `UH0` separately depend on
/// the truncation of the pair sum (`energy-force.md`, "Screened interatomic terms").
fn stress_groups(s: &Stress) -> [(&'static str, Vec<&'static str>, Matrix); 10] {
    let group = |label, titles: &[&'static str], terms: &[&Matrix]| {
        (label, titles.to_vec(), symmetric_sum(terms))
    };
    [
        group("Pulay", &["Overlap components of stress"], &[&s.pulay]),
        group("Kinetic", &["Kinetic components of stress"], &[&s.kinetic]),
        group("Nonlocal", &["Components of stress HNL"], &[&s.nonlocal]),
        group(
            "NeutralAtom",
            &["Stress: projector expansion of VNA"],
            &[&s.neutral_atom],
        ),
        group("BasisGrid", &["Stress #3"], &[&s.basis_grid]),
        group(
            "AtomicDensities",
            &["Components of stress #1"],
            &[&s.atomic_density, &s.partial_core, &s.atomic_xc_grid],
        ),
        group(
            "HartreeKernel",
            &["Components of stress (H1_G)"],
            &[&s.hartree_kernel],
        ),
        group("GgaGradient", &["Stress #3 (GGA term)"], &[&s.gga_gradient]),
        group(
            "AtomicXcQuadrature",
            &["Components of stress (Lebedev)"],
            &[&s.atomic_xc_quadrature],
        ),
        group(
            "Ucore+UH0",
            &[
                "Components of stress (Core-core)",
                "Components of stress (H0)",
            ],
            &[&s.pair],
        ),
    ]
}

/// Every stress term and the total against the reference, for both orbital precisions, with the
/// textbook form of the GGA term. The largest difference of every term is printed.
///
/// `known` names the terms that deviate although the total stress passes the finite-difference
/// check on the same input (`fixture_*_fd_check`; ab-initio-common-rust-substrate#15). They are
/// printed, not gated, and are taken out of both totals. The `_known_gap` tests gate everything.
fn check_stress(name: &str, known: &[&str]) {
    let Some(root) = fixtures() else { return };
    let directory = root.join(format!("#102/stress/{name}"));
    let input = Input::parse(&read(&directory.join(format!("{name}.dat")))).unwrap();
    assert!(input.stress_tensor);
    let stdout = read(&directory.join(format!("{name}.stdout")));
    let data = root.join("DFT_DATA19");
    let volume = System::load(&input, &data).unwrap().structure.volume();
    let printed_total = printed_matrix(&stdout, "Stress tensor (Hartree/bohr^3)").unwrap();

    let mut wrong = Vec::new();
    for precision in [OrbitalPrecision::F32, OrbitalPrecision::F64] {
        let gga_gradient = match name {
            "GaAs" | "Diamond_Skew_PBE" => GgaGradientRule::Fit27,
            _ => GgaGradientRule::Voronoi,
        };
        let options = RunOptions {
            precision,
            zeta_clamp: ZetaClampRule::Reference,
            forces: ForceOutput::Off,
            gga_gradient,
            ..RunOptions::default()
        };
        let result = run_scf(&input, &data, options, &SelfComm, &mut std::io::sink()).unwrap();
        assert!(result.scf.converged, "{name} did not converge");
        assert_eq!(result.scf.overlap_modified, 0, "{name}: S was regularized");
        let stress = result.stress.unwrap();
        let mut compare = |label: &str, ours: &Matrix, reference: &Matrix, gate: f64| {
            let differences: Matrix =
                std::array::from_fn(|g| std::array::from_fn(|e| ours[g][e] - reference[g][e]));
            // Not `f64::max` alone, which drops a NaN.
            let finite = differences.as_flattened().iter().all(|d| d.is_finite());
            let largest = differences
                .as_flattened()
                .iter()
                .fold(0.0, |m: f64, d| m.max(d.abs()));
            let is_known = known.contains(&label);
            let note = if is_known { " (known deviation)" } else { "" };
            println!("{name} {precision:?}: {label:<19} {largest:.2e} Ha{note}");
            if !is_known && !(finite && largest < gate) {
                wrong.push(format!("{precision:?} {label}: {differences:?}"));
            }
        };

        let mut known_ours = Vec::new();
        let mut known_reference = Vec::new();
        for (label, titles, ours) in stress_groups(&stress) {
            let printed: Vec<Matrix> = titles
                .iter()
                .filter_map(|title| printed_matrix(&stdout, title))
                .collect();
            if printed.is_empty() {
                // The GGA term of an LDA run, and `V_NA` on the grid: only in the total.
                assert!(
                    (label == "GgaGradient" && ours == [[0.0; 3]; 3])
                        || (label == "NeutralAtom" && !input.vna_projector),
                    "{name}: {label} is not in the reference output"
                );
                continue;
            }
            assert_eq!(printed.len(), titles.len(), "{name}: {label}");
            let reference = symmetric_sum(&printed.iter().collect::<Vec<_>>());
            compare(label, &ours, &reference, STRESS_GATE);
            if known.contains(&label) {
                known_ours.push(ours);
                known_reference.push(reference);
            }
        }
        // `Σ/Ω` is printed with 8 decimals.
        let rounding = 0.5e-8 * volume;
        let known_ours = symmetric_sum(&known_ours.iter().collect::<Vec<_>>());
        let known_reference = symmetric_sum(&known_reference.iter().collect::<Vec<_>>());
        let ours =
            std::array::from_fn(|g| std::array::from_fn(|e| stress.total[g][e] - known_ours[g][e]));
        let reference = std::array::from_fn(|g| {
            std::array::from_fn(|e| volume * printed_total[g][e] - known_reference[g][e])
        });
        println!("{name}: the reference total is rounded to {rounding:.1e} Ha");
        compare("Total", &ours, &reference, STRESS_GATE + rounding);
    }
    assert!(wrong.is_empty(), "{name}: {wrong:#?}");
}

#[test]
#[ignore = "requires private fixtures"]
fn fixture_ndia2_stress() {
    check_stress("Ndia2", &["Nonlocal", "NeutralAtom", "Kinetic", "Pulay"]);
}

#[test]
#[ignore = "known gap: the reference deviates from its energy gradient; needs private fixtures"]
fn fixture_ndia2_stress_known_gap() {
    check_stress("Ndia2", &[]);
}

#[test]
#[ignore = "requires private fixtures"]
fn fixture_graphite4_stress() {
    check_stress("Graphite4", &["Nonlocal", "NeutralAtom"]);
}

#[test]
#[ignore = "known gap: the reference deviates from its energy gradient; needs private fixtures"]
fn fixture_graphite4_stress_known_gap() {
    check_stress("Graphite4", &[]);
}

#[test]
#[ignore = "requires private fixtures"]
fn fixture_gaas_stress() {
    check_stress("GaAs", &["Nonlocal", "NeutralAtom", "AtomicXcQuadrature"]);
}

#[test]
#[ignore = "known gap: the reference deviates from its energy gradient; needs private fixtures"]
fn fixture_gaas_stress_known_gap() {
    check_stress("GaAs", &[]);
}

#[test]
#[ignore = "requires private fixtures"]
fn fixture_methane_vna_off_stress() {
    check_stress("Methane_VNA_off", &[]);
}

#[test]
#[ignore = "requires private fixtures"]
fn fixture_hmn_stress() {
    check_stress("HMn", &[]);
}

#[test]
#[ignore = "requires private fixtures"]
fn fixture_diamond_skew_lsda_stress() {
    check_stress("Diamond_Skew_LSDA", &["Nonlocal", "NeutralAtom"]);
}

#[test]
#[ignore = "known gap: the reference deviates from its energy gradient; needs private fixtures"]
fn fixture_diamond_skew_lsda_stress_known_gap() {
    check_stress("Diamond_Skew_LSDA", &[]);
}

#[test]
#[ignore = "requires private fixtures"]
fn fixture_diamond_skew_pbe_stress() {
    check_stress("Diamond_Skew_PBE", &["Nonlocal", "NeutralAtom"]);
}

#[test]
#[ignore = "known gap: the reference deviates from its energy gradient; needs private fixtures"]
fn fixture_diamond_skew_pbe_stress_known_gap() {
    check_stress("Diamond_Skew_PBE", &[]);
}

/// Total stress on the input of `name` against central differences of the free energy, with the
/// tolerance of the reference comparison: this is what allows a term to be named as `known` in
/// [`check_stress`]. The difference between the reference and the same quotients is printed.
///
/// `f64` orbitals and projector overlaps and a stricter criterion than the input; the divisions and
/// the k mesh are fixed, and the grid origin is strained with the cell. As in `stress.rs` of
/// `sphaira-scf`, every component must pass at one of the steps, because the energy has small jumps.
fn check_stress_finite_difference(name: &str) {
    const STEPS: [f64; 2] = [1e-4, 1e-5];
    const COMPONENTS: [[usize; 2]; 6] = [[0, 0], [1, 1], [2, 2], [0, 1], [0, 2], [1, 2]];
    const THREADS: usize = 4;

    let Some(root) = fixtures() else { return };
    let directory = root.join(format!("#102/stress/{name}"));
    let input = Input::parse(&read(&directory.join(format!("{name}.dat")))).unwrap();
    let stdout = read(&directory.join(format!("{name}.stdout")));
    let System { species, structure } = System::load(&input, &root.join("DFT_DATA19")).unwrap();
    let printed = printed_matrix(&stdout, "Stress tensor (Hartree/bohr^3)").unwrap();
    let reference = printed.map(|row| row.map(|x| x * structure.volume()));

    let mut params = ScfParams {
        xc: input.xc,
        spin_polarized: input.spin_polarized,
        pcc_open_core: input.pcc_open_core.clone(),
        solver: input.solver,
        kgrid: input.kgrid,
        kgrid_method: input.kgrid_method,
        energy_cutoff_ry: input.energy_cutoff_ry,
        ngrid: input.ngrid,
        grid_origin: input.grid_origin,
        temperature: input.temperature,
        charge: input.charge,
        max_iterations: 1000,
        criterion: 1e-13,
        vna_projector: input.vna_projector,
        n_lebedev: input.n_lebedev,
        vna_overlap_precision: VnaOverlapPrecision::F64,
        orbital_precision: OrbitalPrecision::F64,
        zeta_clamp: ZetaClampRule::Reference,
        gga_gradient: GgaGradientRule::Voronoi,
        gga_voronoi_coefficients: None,
        mixing: input.mixing,
    };
    let check = |result: &ScfResult| {
        assert!(result.converged, "{name} did not converge");
        assert_eq!(result.overlap_modified, 0, "{name}: S was regularized");
    };
    let mut scf = Scf::new(&structure, &species, params.clone(), &SelfComm).unwrap();
    let result = scf.run(&SelfComm, |_| {}).unwrap();
    check(&result);
    let stress = scf.forces_and_stress(&result, &SelfComm).unwrap().1.total;
    params.ngrid = Some(scf.grid_divisions());
    if input.xc.is_gga() {
        params.gga_voronoi_coefficients = Some(
            *scf.gga_gradient()
                .expect("GGA operator")
                .voronoi_coefficients()
                .unwrap(),
        );
    }
    let origin = scf.grid_origin();

    let energy = |[gamma, eta]: [usize; 2], h: f64| -> f64 {
        let apply = |v: [f64; 3]| {
            let mut strained = v;
            strained[gamma] += 0.5 * h * v[eta];
            strained[eta] += 0.5 * h * v[gamma];
            strained
        };
        let strained = Structure::new(
            structure.lattice().map(apply),
            input.atoms.iter().map(|a| apply(a.position)).collect(),
            input
                .atoms
                .iter()
                .map(|a| SpeciesId::new(a.species))
                .collect(),
            input.atoms.iter().map(|a| a.electrons).collect(),
        )
        .unwrap();
        let mut params = params.clone();
        params.grid_origin = Some(apply(origin));
        let mut scf = Scf::new(&strained, &species, params, &SelfComm).unwrap();
        let result = scf.run(&SelfComm, |_| {}).unwrap();
        check(&result);
        result.history.last().unwrap().energy.free_energy()
    };
    let points: Vec<([usize; 2], f64)> = STEPS
        .iter()
        .flat_map(|&h| COMPONENTS.iter().flat_map(move |&c| [(c, h), (c, -h)]))
        .collect();
    let next = AtomicUsize::new(0);
    let energies = Mutex::new(vec![f64::NAN; points.len()]);
    std::thread::scope(|scope| {
        for _ in 0..THREADS {
            scope.spawn(|| {
                loop {
                    let index = next.fetch_add(1, Ordering::Relaxed);
                    let Some(&(component, h)) = points.get(index) else {
                        break;
                    };
                    let value = energy(component, h);
                    energies.lock().unwrap()[index] = value;
                }
            });
        }
    });
    let energies = energies.into_inner().unwrap();

    let mut best = [f64::INFINITY; 6];
    for (&h, of_step) in STEPS.iter().zip(energies.chunks(2 * COMPONENTS.len())) {
        let mut largest = [0.0_f64; 2];
        for (i, (&[g, e], pair)) in COMPONENTS.iter().zip(of_step.chunks(2)).enumerate() {
            let quotient = (pair[0] - pair[1]) / (2.0 * h);
            let differences = [stress[g][e] - quotient, reference[g][e] - quotient];
            assert!(differences.iter().all(|d| d.is_finite()), "{name} {g}{e}");
            println!(
                "{name}: h={h:e} {g}{e} sphaira-fd={:+.3e} reference-fd={:+.3e} Ha",
                differences[0], differences[1]
            );
            best[i] = best[i].min(differences[0].abs());
            for (l, d) in largest.iter_mut().zip(differences) {
                *l = l.max(d.abs());
            }
        }
        println!(
            "{name}: h={h:e} largest: sphaira {:.2e}, reference {:.2e} Ha",
            largest[0], largest[1]
        );
    }
    println!("{name}: best step of every component {best:?}");
    assert!(best.iter().all(|&d| d < STRESS_GATE), "{name}: {best:?}");
}

#[test]
#[ignore = "heavy; requires private fixtures"]
fn fixture_ndia2_fd_check() {
    check_stress_finite_difference("Ndia2");
}

#[test]
#[ignore = "heavy; requires private fixtures"]
fn fixture_diamond_skew_lsda_fd_check() {
    check_stress_finite_difference("Diamond_Skew_LSDA");
}

#[test]
#[ignore = "heavy; requires private fixtures"]
fn fixture_diamond_skew_pbe_fd_check() {
    check_stress_finite_difference("Diamond_Skew_PBE");
}

#[test]
#[ignore = "heavy; requires private fixtures"]
fn fixture_graphite4_fd_check() {
    check_stress_finite_difference("Graphite4");
}

#[test]
#[ignore = "heavy; requires private fixtures"]
fn fixture_gaas_fd_check() {
    check_stress_finite_difference("GaAs");
}
