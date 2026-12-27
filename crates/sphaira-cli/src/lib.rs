//! Command-line driver of sphaira-rs: input reader, system setup and text output
//! (`data-structures.md` §10).

pub mod input;
pub mod run;

pub use input::{AtomInput, Input, InputError, SpeciesInput};
pub use run::{CliError, ForceOutput, RunOptions, RunResult, StressOutput, System, run_scf};
