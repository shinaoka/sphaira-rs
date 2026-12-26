//! The `sphaira-cli` executable on a fixed input and the public data files: argument handling,
//! exit status and the reported energies.

use std::path::Path;
use std::process::{Command, Output};

/// H2 in a small box on a coarse grid; `MAXITER` is substituted per test.
const DECK: &str = "
System.Name H2
Species.Number 1
<Definition.of.Atomic.Species
  H H5.0-s1 H_PBE19
Definition.of.Atomic.Species>
Atoms.Number 2
Atoms.SpeciesAndCoordinates.Unit AU
<Atoms.SpeciesAndCoordinates
 1 H 0.0 0.0 0.0 0.5 0.5
 2 H 1.4 0.0 0.0 0.5 0.5
Atoms.SpeciesAndCoordinates>
Atoms.UnitVectors.Unit AU
<Atoms.UnitVectors
 12 0 0
 0 12 0
 0 0 12
Atoms.UnitVectors>
scf.XcType GGA-PBE
scf.energycutoff 40.0
scf.maxIter MAXITER
scf.EigenvalueSolver cluster
scf.Mixing.Type rmm-diis
scf.Mixing.StartPulay 5
scf.criterion 1.0e-9
";

/// `Utot` of [`DECK`] in Hartree as computed by this implementation (a regression value, not a
/// reference output).
const UTOT: f64 = -1.122089201465;

fn run(name: &str, max_iterations: usize) -> Output {
    let deck = Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
    std::fs::write(&deck, DECK.replace("MAXITER", &max_iterations.to_string())).unwrap();
    Command::new(env!("CARGO_BIN_EXE_sphaira-cli"))
        .arg(&deck)
        .arg("--data")
        .arg(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/DFT_DATA19"))
        .output()
        .unwrap()
}

/// The number after `label` on the only output line that starts with it.
fn value(stdout: &str, label: &str) -> f64 {
    let found: Vec<f64> = stdout
        .lines()
        .filter_map(|line| {
            let mut words = line.split_whitespace();
            (words.next() == Some(label)).then(|| words.next().unwrap().parse().unwrap())
        })
        .collect();
    assert_eq!(found.len(), 1, "one `{label}` line in:\n{stdout}");
    found[0]
}

#[test]
fn reports_total_energy_of_the_system_and_per_atom() {
    let output = run("h2_converged.dat", 20);
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(
        output.status.success(),
        "{stdout}{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(stdout.contains("\nConverged after "), "{stdout}");
    let total = value(&stdout, "Utot");
    let per_atom = value(&stdout, "Utot/atom");
    assert!((total - UTOT).abs() < 1e-8, "Utot {total:.12}");
    // Two atoms; both numbers are printed with 12 decimals.
    assert!(
        (per_atom - UTOT / 2.0).abs() < 1e-8,
        "Utot/atom {per_atom:.12}"
    );
    assert!((per_atom - total / 2.0).abs() < 2e-12, "{stdout}");
}

#[test]
fn exits_with_2_when_the_scf_does_not_converge() {
    let output = run("h2_one_iteration.dat", 1);
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert_eq!(output.status.code(), Some(2), "{stdout}");
    assert!(
        stdout.contains("NOT converged after 1 iterations"),
        "{stdout}"
    );
}

#[test]
fn reports_spin_moment_for_collinear_spin_polarized_run() {
    let deck = Path::new(env!("CARGO_TARGET_TMPDIR")).join("h_spin.dat");
    std::fs::write(
        &deck,
        "
System.Name H_atom
Species.Number 1
<Definition.of.Atomic.Species
  H H5.0-s1 H_PBE19
Definition.of.Atomic.Species>
Atoms.Number 1
Atoms.SpeciesAndCoordinates.Unit AU
<Atoms.SpeciesAndCoordinates
 1 H 0.0 0.0 0.0 1.0 0.0
Atoms.SpeciesAndCoordinates>
Atoms.UnitVectors.Unit AU
<Atoms.UnitVectors
 10 0 0
 0 10 0
 0 0 10
Atoms.UnitVectors>
scf.XcType GGA-PBE
scf.SpinPolarization on
scf.energycutoff 40.0
scf.maxIter 30
scf.EigenvalueSolver cluster
scf.Mixing.Type rmm-diisk
scf.Mixing.StartPulay 4
scf.criterion 1.0e-9
",
    )
    .unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_sphaira-cli"))
        .arg(&deck)
        .arg("--data")
        .arg(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/DFT_DATA19"))
        .output()
        .unwrap();
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(
        output.status.success(),
        "{stdout}{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(stdout.contains("Total spin moment (muB)"), "{stdout}");
    let moment: f64 = stdout
        .lines()
        .find_map(|line| {
            line.trim()
                .strip_prefix("Total spin moment (muB)")?
                .trim()
                .parse()
                .ok()
        })
        .expect("Total spin moment line");
    assert!((moment - 1.0).abs() < 1e-6, "moment = {moment}");
}

#[test]
fn prints_zeta_clamp_rule_and_accepts_reference_option() {
    let deck = Path::new(env!("CARGO_TARGET_TMPDIR")).join("h2_zeta_clamp.dat");
    std::fs::write(&deck, DECK.replace("MAXITER", "20")).unwrap();
    let data = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/DFT_DATA19");

    let default_output = Command::new(env!("CARGO_BIN_EXE_sphaira-cli"))
        .arg(&deck)
        .arg("--data")
        .arg(&data)
        .output()
        .unwrap();
    let default_stdout = String::from_utf8(default_output.stdout).unwrap();
    assert!(default_output.status.success(), "{default_stdout}");
    assert!(
        default_stdout.contains("Zeta clamp: symmetric\n"),
        "{default_stdout}"
    );

    let reference_output = Command::new(env!("CARGO_BIN_EXE_sphaira-cli"))
        .arg(&deck)
        .arg("--data")
        .arg(&data)
        .arg("--zeta-clamp")
        .arg("reference")
        .output()
        .unwrap();
    let reference_stdout = String::from_utf8(reference_output.stdout).unwrap();
    assert!(reference_output.status.success(), "{reference_stdout}");
    assert!(
        reference_stdout.contains("Zeta clamp: reference\n"),
        "{reference_stdout}"
    );
}
