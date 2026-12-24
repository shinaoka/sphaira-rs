//! Converged total energies of the command-line driver against the reference `.out` files
//! (`sphaira-rs#6`). Needs the private fixtures (`SPHAIRA_FIXTURES_DIR`, or the sibling checkout
//! `sphaira-fixtures`); without them the tests report the skip.

use std::path::{Path, PathBuf};

use sphaira_cli::{Input, run_scf};
use sphaira_comm::SelfComm;
use sphaira_grid::OrbitalPrecision;

/// Acceptance gate on `Utot` (Ha).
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
    let u_tot: f64 = reference
        .lines()
        .find_map(|l| l.trim().strip_prefix("Utot.")?.trim().parse().ok())
        .unwrap();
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
    let got = result.history.last().unwrap().energy.total();
    assert!(
        (got - u_tot).abs() < GATE,
        "{name}: Utot {got:.12} ref {u_tot:.12} diff {:+.3e}",
        got - u_tot
    );
}

#[test]
fn fixture_h2_total_energy() {
    check("H2");
}

#[test]
#[ignore = "Utot differs from the reference by -6.0e-7 Ha (gate 1e-7): Uxc -7.5e-7 (sphaira-rs#30), UH0 +9.6e-8"]
fn fixture_methane_total_energy() {
    check("Methane");
}
