//! The input reader on fixed texts.

use sphaira_cli::{BOHR_IN_ANGSTROM, Input, InputError};
use sphaira_grid::XcFunctional;
use sphaira_scf::MixingMethod;

const DECK: &str = "
System.Name H2
level.of.stdout 1   # ignored
Species.Number 1
<Definition.of.Atomic.Species
  H H5.0-s1 H_PBE19
Definition.of.Atomic.Species>
Atoms.Number 2
Atoms.SpeciesAndCoordinates.Unit Ang
<Atoms.SpeciesAndCoordinates
 1 H 0.0 0.0 0.0 0.5 0.5
 2 H 0.4 0.3 -0.5 0.5 0.5
Atoms.SpeciesAndCoordinates>
Atoms.UnitVectors.Unit AU
<Atoms.UnitVectors
 10 0 0
 0 10 0
 0 0 10
Atoms.UnitVectors>
scf.XcType GGA-PBE
scf.EigenvalueSolver cluster
scf.Mixing.Type rmm-diis
scf.Mixing.StartPulay 5
scf.criterion 1.0e-10
MD.Type nomd
";

#[test]
fn reads_keywords_units_and_defaults() {
    let input = Input::parse(DECK).unwrap();
    assert_eq!(input.name.as_deref(), Some("H2"));
    assert_eq!(input.species[0].basis, "H5.0-s1");
    assert_eq!(input.atoms[1].position[2], -0.5 / BOHR_IN_ANGSTROM);
    assert_eq!(input.lattice.unwrap()[2], [0.0, 0.0, 10.0]);
    assert_eq!(input.xc, XcFunctional::GgaPbe);
    assert_eq!(input.mixing.method, MixingMethod::RmmDiis);
    assert_eq!(input.mixing.start_pulay, 5);
    assert_eq!(input.criterion, 1e-10);
    assert_eq!(input.temperature, 300.0);
    assert_eq!(input.energy_cutoff_ry, 220.0);
    assert_eq!(input.max_iterations, 40);
    assert!(input.vna_projector);
}

#[test]
fn keywords_outside_the_scope_are_errors() {
    let with = |line: &str| Input::parse(&format!("{DECK}{line}\n"));
    let line = DECK.lines().count() + 1;
    assert_eq!(
        with("scf.restarts on"),
        Err(InputError::UnknownKeyword {
            line,
            keyword: "scf.restarts".to_string()
        })
    );
    assert_eq!(
        with("SCF.CRITERION 1e-8"),
        Err(InputError::Duplicate {
            line,
            keyword: "SCF.CRITERION".to_string()
        })
    );
    for bad in [
        "scf.SpinPolarization nc",
        "scf.Hubbard.U on",
        "scf.SpinOrbit.Coupling on",
        "scf.partialCoreCorrection off",
        "scf.restart on",
        "scf.Kgrid 2 2 2",
        "scf.Mixing.EveryPulay 0",
        "scf.Kerker.factor -1.0",
    ] {
        assert!(matches!(with(bad), Err(InputError::Value { .. })), "{bad}");
    }
}
