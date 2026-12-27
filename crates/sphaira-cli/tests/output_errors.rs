//! An output error on one rank must not keep that rank out of a later collective call
//! (`data-structures.md` §2): the other ranks finish the run and the failing rank reports it.

use std::io::{Error, Write};
use std::path::Path;

use sphaira_cli::{CliError, ForceOutput, Input, RunOptions, run_scf};
use sphaira_comm::{Comm, SimComm};

const DECK: &str = "
<Definition.of.Atomic.Species
  H H5.0-s1 H_PBE19
Definition.of.Atomic.Species>
Atoms.SpeciesAndCoordinates.Unit AU
<Atoms.SpeciesAndCoordinates
 1 H 0.0 0.0 0.0 0.5 0.5
 2 H 1.4 0.0 0.0 0.5 0.5
Atoms.SpeciesAndCoordinates>
Atoms.UnitVectors.Unit AU
<Atoms.UnitVectors
 10 0 0
 0 10 0
 0 0 10
Atoms.UnitVectors>
scf.XcType LDA
scf.Ngrid 12 12 12
scf.maxIter 2
scf.EigenvalueSolver cluster
scf.stress.tensor on
";

/// Fails once `marker` appears in the output.
struct FailingWriter {
    text: String,
    marker: Option<&'static str>,
}

impl Write for FailingWriter {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.text.push_str(std::str::from_utf8(buf).unwrap());
        match self.marker {
            Some(marker) if self.text.contains(marker) => Err(Error::other("disk full")),
            _ => Ok(buf.len()),
        }
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

#[test]
fn output_error_on_one_rank_does_not_stop_the_collectives() {
    let data = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/DFT_DATA19");
    let input = Input::parse(DECK).unwrap();
    // Before the SCF, during it, between the SCF and the forces, and after the forces.
    for marker in ["Grid:", "SCF=", "Total energy", "Total force"] {
        let results = SimComm::run(2, |comm| {
            let mut out = FailingWriter {
                text: String::new(),
                marker: (comm.rank() == 1).then_some(marker),
            };
            let options = RunOptions {
                forces: ForceOutput::Total,
                ..RunOptions::default()
            };
            run_scf(&input, &data, options, comm, &mut out)
        });
        let good = results[0].as_ref().unwrap();
        assert_eq!(good.forces.as_ref().unwrap().total.len(), 2, "{marker}");
        assert!(good.stress.is_some(), "{marker}");
        match &results[1] {
            Err(CliError::Io(error)) => assert_eq!(error.to_string(), "disk full", "{marker}"),
            other => panic!("{marker}: expected the I/O error, got {other:?}"),
        }
    }
}
