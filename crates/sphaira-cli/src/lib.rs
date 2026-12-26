//! Command-line driver of sphaira-rs: input reader, system setup and text output
//! (`data-structures.md` §10).

pub mod input;
pub mod run;

pub use input::{AtomInput, BOHR_IN_ANGSTROM, Input, InputError, SpeciesInput};
pub use run::{CliError, ForceOutput, RunOptions, RunResult, System, run_scf};
