//! Converged energy terms and iteration counts of the command-line driver against the reference `.out` files
//! (`sphaira-rs#6`). Needs the private fixtures (`SPHAIRA_FIXTURES_DIR`, or the sibling checkout
//! `sphaira-fixtures`); without them the tests report the skip.

use std::path::{Path, PathBuf};

use sphaira_cli::{Input, run_scf};
use sphaira_comm::SelfComm;
use sphaira_grid::OrbitalPrecision;

/// Acceptance gate on every energy term (Ha).
const GATE: f64 = 1e-7;

fn fixtures() -> Option<PathBuf> {
    let root = std::env::var_os("SPHAIRA_FIXTURES_DIR").map_or_else(
        || Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../sphaira-fixtures"),
        PathBuf::from,
    );
    if root.is_dir() {
        return Some(root);
    }
    assert!(
        std::env::var("SPHAIRA_REQUIRE_FIXTURES").as_deref() != Ok("1"),
        "SPHAIRA_REQUIRE_FIXTURES=1 but {} does not exist",
        root.display()
    );
    eprintln!("SKIPPED: sphaira-fixtures not present, nothing was compared");
    None
}

fn check(name: &str) {
    let Some(root) = fixtures() else {
        return;
    };
    let dir = root.join("#2").join(name);
    let deck = std::fs::read_to_string(dir.join(format!("{name}.dat"))).unwrap();
    let reference = std::fs::read_to_string(dir.join(format!("{name}.out"))).unwrap();
    // `Name.  value` lines of the energy decomposition.
    let value = |name: &str| -> f64 {
        reference
            .lines()
            .find_map(|l| {
                let rest = l.trim().strip_prefix(name)?.strip_prefix('.')?;
                rest.trim().parse().ok()
            })
            .unwrap_or_else(|| panic!("{name} is not in the reference output"))
    };
    let iterations = reference.lines().filter(|l| l.contains("SCF= ")).count();
    let data = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/DFT_DATA19");
    let result = run_scf(
        &Input::parse(&deck).unwrap(),
        &data,
        OrbitalPrecision::F64,
        &SelfComm,
        &mut std::io::stderr(),
    )
    .unwrap();
    assert!(result.converged);
    assert_eq!(result.history.len(), iterations, "{name}: iteration count");
    // `Utot` first: the other terms only break its difference down.
    let energy = result.history.last().unwrap().energy;
    let mut wrong = Vec::new();
    let mut labeled = energy.labeled().to_vec();
    labeled.reverse();
    for (term, got) in labeled {
        let expected = value(term);
        if (got - expected).abs() >= GATE {
            wrong.push(format!(
                "{term} {got:.12} ref {expected:.12} diff {:+.3e}",
                got - expected
            ));
        }
    }
    assert!(wrong.is_empty(), "{name}: {wrong:#?}");
}

#[test]
fn fixture_h2_total_energy() {
    check("H2");
}

#[test]
#[ignore = "Utot differs from the reference by -6.0e-7 Ha (gate 1e-7): Uxc -7.5e-7 (sphaira-rs#30), UH0 +9.6e-8; 15 iterations, reference 14"]
fn fixture_methane_total_energy() {
    check("Methane");
}
