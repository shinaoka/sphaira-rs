//! The input reader on fixed texts.

use sphaira_cli::{BOHR_IN_ANGSTROM, Input, InputError};
use sphaira_grid::XcFunctional;
use sphaira_scf::{MixingMethod, SolverPath};
use sphaira_structure::KGridMethod;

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
    assert_eq!(input.solver, SolverPath::Cluster);
    assert_eq!(input.kgrid, [1, 1, 1]);
    assert_eq!(input.kgrid_method, KGridMethod::GCenter);
    assert_eq!(input.mixing.method, MixingMethod::RmmDiis);
    assert_eq!(input.mixing.start_pulay, 5);
    assert_eq!(input.mixing.every_pulay, 1);
    assert_eq!(input.mixing.kerker_factor, None);
    assert_eq!(input.criterion, 1e-10);
    assert_eq!(input.temperature, 300.0);
    assert_eq!(input.energy_cutoff_ry, 220.0);
    assert_eq!(input.max_iterations, 40);
    assert!(input.vna_projector);
}

#[test]
fn reads_band_kgrid_kerker_and_rmm_diisk_keywords() {
    let band_deck = "
Species.Number 1
<Definition.of.Atomic.Species
  C C5.0-s1p1 C_PBE19
Definition.of.Atomic.Species>
Atoms.Number 1
Atoms.SpeciesAndCoordinates.Unit AU
<Atoms.SpeciesAndCoordinates
 1 C 0.0 0.0 0.0 2.0 2.0
Atoms.SpeciesAndCoordinates>
Atoms.UnitVectors.Unit AU
<Atoms.UnitVectors
 6 0 0
 0 6 0
 0 0 6
Atoms.UnitVectors>
scf.XcType LDA
scf.Hubbard.U off
scf.SpinOrbit.Coupling off
scf.partialCoreCorrection on
scf.EigenvalueSolver Band
scf.Generation.Kpoint Regular
scf.Mixing.Type RMM-DIISK
scf.Mixing.EveryPulay 2
scf.Kerker.factor 0.45
";
    let input = Input::parse(band_deck).unwrap();
    assert_eq!(input.solver, SolverPath::Band);
    assert_eq!(input.kgrid, [4, 4, 4]); // default when scf.Kgrid is omitted
    assert_eq!(input.kgrid_method, KGridMethod::Regular);
    assert_eq!(input.mixing.method, MixingMethod::RmmDiisk);
    assert_eq!(input.mixing.every_pulay, 2);
    assert_eq!(input.mixing.kerker_factor, Some(0.45));

    let kerker = Input::parse(&format!(
        "{}scf.Kgrid 5 5 1\n",
        band_deck
            .replace("RMM-DIISK", "Kerker")
            .replace("scf.Mixing.EveryPulay 2\n", "")
    ))
    .unwrap();
    assert_eq!(kerker.mixing.method, MixingMethod::Kerker);
    assert_eq!(kerker.kgrid, [5, 5, 1]);

    // EveryPulay == 0 is rejected for RMM-DIISK.
    let bad_every = band_deck.replace("scf.Mixing.EveryPulay 2", "scf.Mixing.EveryPulay 0");
    assert!(matches!(
        Input::parse(&bad_every),
        Err(InputError::Value { .. })
    ));
}

#[test]
fn accepts_every_pulay_for_all_mixing_methods() {
    for (name, expected) in [
        ("Simple", MixingMethod::Simple),
        ("RMM-DIIS", MixingMethod::RmmDiis),
        ("Kerker", MixingMethod::Kerker),
        ("RMM-DIISK", MixingMethod::RmmDiisk),
    ] {
        let deck = format!(
            "{}scf.Mixing.EveryPulay 3\n",
            DECK.replace(
                "scf.Mixing.Type rmm-diis",
                &format!("scf.Mixing.Type {name}"),
            )
        );
        let input = Input::parse(&deck).unwrap();
        assert_eq!(input.mixing.method, expected);
        assert_eq!(input.mixing.every_pulay, 3);
    }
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
        "scf.SpinPolarization on",
        "scf.Hubbard.U on",
        "scf.SpinOrbit.Coupling on",
        "scf.partialCoreCorrection off",
        "scf.restart on",
        "scf.Kgrid 2 2 2",
        "scf.Mixing.EveryPulay 0",
        "scf.Kerker.factor 0.0",
        "scf.Generation.Kpoint MP",
    ] {
        assert!(matches!(with(bad), Err(InputError::Value { .. })), "{bad}");
    }
}
