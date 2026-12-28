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
    assert!(
        stdout.contains("Zeta clamp: symmetric 0.999999\n"),
        "{stdout}"
    );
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
fn reports_per_channel_band_energies_for_spin_polarized_band_run() {
    let deck = Path::new(env!("CARGO_TARGET_TMPDIR")).join("h_spin_band.dat");
    std::fs::write(
        &deck,
        "
System.Name H_atom_band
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
scf.XcType LSDA-CA
scf.SpinPolarization on
scf.energycutoff 40.0
scf.maxIter 30
scf.EigenvalueSolver Band
scf.Kgrid 2 1 1
scf.Generation.Kpoint Regular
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
    let channel = |label: &str| -> f64 {
        stdout
            .lines()
            .find_map(|line| line.trim().strip_prefix(label)?.trim().parse::<f64>().ok())
            .unwrap_or_else(|| panic!("missing `{label}` in:\n{stdout}"))
    };
    let up = channel("Band energy up (Hartree)");
    let down = channel("Band energy down (Hartree)");
    let sum = channel("Band energy sum (Hartree)");
    let uele = value(&stdout, "Uele");
    assert!((up - down).abs() > 1e-2, "up={up} down={down}");
    assert!((up + down - sum).abs() < 1e-9, "{up} + {down} != {sum}");
    assert!((sum - uele).abs() < 1e-9, "sum={sum} Uele={uele}");
}

#[test]
fn accepts_zeta_clamp_reference_option() {
    let deck = Path::new(env!("CARGO_TARGET_TMPDIR")).join("h2_zeta_clamp.dat");
    std::fs::write(&deck, DECK.replace("MAXITER", "20")).unwrap();
    let data = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/DFT_DATA19");
    let output = Command::new(env!("CARGO_BIN_EXE_sphaira-cli"))
        .arg(&deck)
        .arg("--data")
        .arg(&data)
        .arg("--zeta-clamp")
        .arg("reference")
        .output()
        .unwrap();
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(output.status.success(), "{stdout}");
    assert!(stdout.contains("Zeta clamp: reference\n"), "{stdout}");
}

#[test]
fn accepts_gga_gradient_fit27_option() {
    let deck = Path::new(env!("CARGO_TARGET_TMPDIR")).join("h2_gga_gradient.dat");
    std::fs::write(&deck, DECK.replace("MAXITER", "20")).unwrap();
    let data = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/DFT_DATA19");
    let output = Command::new(env!("CARGO_BIN_EXE_sphaira-cli"))
        .arg(&deck)
        .arg("--data")
        .arg(&data)
        .arg("--gga-gradient")
        .arg("fit27")
        .output()
        .unwrap();
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(output.status.success(), "{stdout}");
    assert!(stdout.contains("GGA gradient: fit27\n"), "{stdout}");
    let total = value(&stdout, "Utot");
    // On the orthogonal H2 grid the Voronoi and 27-point rules agree.
    assert!((total - UTOT).abs() < 1e-8, "Utot {total:.12}");
}

#[test]
fn accepts_zeta_clamp_symmetric_bound_option() {
    let deck = Path::new(env!("CARGO_TARGET_TMPDIR")).join("h2_zeta_bound.dat");
    std::fs::write(&deck, DECK.replace("MAXITER", "20")).unwrap();
    let data = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/DFT_DATA19");
    let run = |clamp: &str| {
        Command::new(env!("CARGO_BIN_EXE_sphaira-cli"))
            .arg(&deck)
            .arg("--data")
            .arg(&data)
            .arg("--zeta-clamp")
            .arg(clamp)
            .output()
            .unwrap()
    };
    for (clamp, printed) in [("symmetric:0.99", "0.99"), ("symmetric:1", "1")] {
        let output = run(clamp);
        let stdout = String::from_utf8(output.stdout).unwrap();
        assert!(output.status.success(), "{clamp}: {stdout}");
        assert!(
            stdout.contains(&format!("Zeta clamp: symmetric {printed}\n")),
            "{clamp}: {stdout}"
        );
    }
    for bad in [
        "symmetric:0",
        "symmetric:-0.5",
        "symmetric:1.01",
        "symmetric:NaN",
        "symmetric:inf",
        "symmetric:abc",
        "0.99",
        "symmetric=0.99",
    ] {
        let rejected = run(bad);
        let stderr = String::from_utf8(rejected.stderr).unwrap();
        assert_eq!(rejected.status.code(), Some(1), "{bad}: {stderr}");
        assert!(stderr.contains("usage:"), "{bad}: {stderr}");
    }
}

/// The three numbers of every atom line in the table `title`.
fn force_table(stdout: &str, title: &str) -> Vec<[f64; 3]> {
    stdout
        .lines()
        .skip_while(|line| line.trim() != title)
        .skip(1)
        .take(2)
        .map(|line| {
            let words: Vec<&str> = line.split_whitespace().collect();
            assert_eq!(words.len(), 5, "{line}");
            [2, 3, 4].map(|i| words[i].parse().unwrap())
        })
        .collect()
}

#[test]
fn prints_forces_and_their_terms_with_a_fixed_grid_origin() {
    let deck = Path::new(env!("CARGO_TARGET_TMPDIR")).join("h2_forces.dat");
    let text = DECK.replace("MAXITER", "20") + "scf.fixed.grid -5.5 -5.25 -5.0\n";
    std::fs::write(&deck, text).unwrap();
    let run = |forces: &str| {
        let output = Command::new(env!("CARGO_BIN_EXE_sphaira-cli"))
            .arg(&deck)
            .arg("--data")
            .arg(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/DFT_DATA19"))
            .args(["--forces", forces])
            .output()
            .unwrap();
        assert!(output.status.success());
        String::from_utf8(output.stdout).unwrap()
    };
    let stdout = run("terms");
    assert!(
        stdout.contains("Grid origin (bohr): -5.5 -5.25 -5\n"),
        "{stdout}"
    );
    assert!(stdout.contains("the net force is not removed"), "{stdout}");
    assert!(!stdout.contains("WARNING"), "{stdout}");
    let total = force_table(&stdout, "Total force");
    let mut sum = [[0.0; 3]; 2];
    let titles: Vec<&str> = stdout
        .lines()
        .map(str::trim)
        .filter(|line| line.starts_with("Force term "))
        .collect();
    assert_eq!(titles.len(), 9, "{stdout}");
    for title in titles {
        for (s, f) in sum.iter_mut().zip(force_table(&stdout, title)) {
            for (x, v) in s.iter_mut().zip(f) {
                *x += v;
            }
        }
    }
    for (a, b) in total.as_flattened().iter().zip(sum.as_flattened()) {
        // Nine terms printed with 12 decimals.
        assert!((a - b).abs() < 1e-11, "{total:?} {sum:?}");
    }
    assert!(!run("off").contains("Forces"));
}

/// The three rows of the tensor `title`.
fn tensor(stdout: &str, title: &str) -> [[f64; 3]; 3] {
    let rows: Vec<[f64; 3]> = stdout
        .lines()
        .skip_while(|line| line.trim() != title)
        .skip(1)
        .take(3)
        .map(|line| {
            let row: Vec<f64> = line
                .split_whitespace()
                .map(|w| w.parse().unwrap())
                .collect();
            row.try_into().unwrap()
        })
        .collect();
    rows.try_into()
        .unwrap_or_else(|_| panic!("no tensor `{title}` in:\n{stdout}"))
}

#[test]
fn prints_the_stress_only_with_the_keyword_and_its_terms_on_request() {
    let run = |name: &str, extra: &str, options: &[&str]| {
        let deck = Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
        std::fs::write(&deck, DECK.replace("MAXITER", "20") + extra).unwrap();
        let output = Command::new(env!("CARGO_BIN_EXE_sphaira-cli"))
            .arg(&deck)
            .arg("--data")
            .arg(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/DFT_DATA19"))
            .args(options)
            .output()
            .unwrap();
        assert!(output.status.success());
        String::from_utf8(output.stdout).unwrap()
    };
    let title = "Stress tensor Sigma/Omega (Hartree/bohr^3)";
    let on = "scf.stress.tensor on\n";
    let off = run("h2_stress_off.dat", "", &["--stress", "terms"]);
    assert!(!off.contains("Stress"), "{off}");
    let total = run("h2_stress.dat", on, &["--forces", "off"]);
    assert!(!total.contains("Stress term"), "{total}");
    assert!(!total.contains("Forces"), "{total}");

    let stdout = run("h2_stress_terms.dat", on, &["--stress", "terms"]);
    assert!(!stdout.contains("WARNING"), "{stdout}");
    assert!(stdout.contains("Total force"), "{stdout}");
    let per_volume = tensor(&stdout, title);
    assert_eq!(per_volume, tensor(&total, title));
    let titles: Vec<&str> = stdout
        .lines()
        .map(str::trim)
        .filter(|line| line.starts_with("Stress term "))
        .collect();
    assert_eq!(titles.len(), 14, "{stdout}");
    let mut sum = [[0.0; 3]; 3];
    for title in titles {
        let term = tensor(&stdout, title);
        for (x, v) in sum.as_flattened_mut().iter_mut().zip(term.as_flattened()) {
            *x += v;
        }
    }
    let volume = 12.0f64.powi(3);
    for g in 0..3 {
        for e in 0..3 {
            let expected = 0.5 * (sum[g][e] + sum[e][g]) / volume;
            assert!((per_volume[g][e] - expected).abs() < 1e-13, "{stdout}");
        }
    }
    let pressure = stdout
        .lines()
        .find_map(|line| {
            line.trim()
                .strip_prefix("Pressure (GPa)")?
                .trim()
                .parse::<f64>()
                .ok()
        })
        .unwrap();
    // 1 GPa = 3.398827e-5 Ha/bohr^3 (`geometry-md.md` §2).
    let expected = -(per_volume[0][0] + per_volume[1][1] + per_volume[2][2]) / 3.0 / 3.398827e-5;
    assert!((pressure - expected).abs() < 1e-8, "{pressure} {expected}");
}

#[test]
fn warns_that_the_stress_of_an_unconverged_scf_is_not_reliable() {
    let deck = Path::new(env!("CARGO_TARGET_TMPDIR")).join("h2_stress_unconverged.dat");
    std::fs::write(
        &deck,
        DECK.replace("MAXITER", "1") + "scf.stress.tensor on\n",
    )
    .unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_sphaira-cli"))
        .arg(&deck)
        .arg("--data")
        .arg(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/DFT_DATA19"))
        .output()
        .unwrap();
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert_eq!(output.status.code(), Some(2), "{stdout}");
    for what in ["the forces are", "the stress is"] {
        let warning = format!("WARNING: the SCF did not converge; {what} not reliable");
        assert!(stdout.contains(&warning), "{stdout}");
    }
}
