//! `sphaira-cli <input.dat> [--data <DFT_DATA19>] [--orbital-precision f64|f32]
//! [--zeta-clamp symmetric|reference]`.
//!
//! The data directory holds `PAO/` and `VPS/`; without `--data` it is `DATA.PATH` of the input,
//! else `../DFT_DATA19`. `f32` rounds grid orbital values to single precision, as the reference
//! stores them (`grid-poisson-xc.md` §5.2). `--zeta-clamp` selects the `LSDA-PW`/`GGA-PBE`
//! correlation `ζ` clamp (`grid-poisson-xc.md` §4.3): `symmetric` (default) or `reference` (the
//! book's asymmetric rule, for comparison with the reference). Exit code 2 means the SCF did not
//! converge.

use std::path::PathBuf;
use std::process::ExitCode;

use sphaira_cli::{CliError, Input, run_scf};
use sphaira_comm::SelfComm;
use sphaira_grid::{OrbitalPrecision, ZetaClampRule};

const USAGE: &str = "usage: sphaira-cli <input.dat> [--data <DFT_DATA19>] [--orbital-precision f64|f32] [--zeta-clamp symmetric|reference]";

struct Args {
    input: PathBuf,
    data: Option<PathBuf>,
    precision: OrbitalPrecision,
    zeta_clamp: ZetaClampRule,
}

fn args() -> Option<Args> {
    let mut words = std::env::args_os().skip(1);
    let mut input = None;
    let mut data = None;
    let mut precision = OrbitalPrecision::F64;
    let mut zeta_clamp = ZetaClampRule::Symmetric;
    while let Some(word) = words.next() {
        match word.to_str() {
            Some("--data") => data = Some(PathBuf::from(words.next()?)),
            Some("--orbital-precision") => {
                precision = match words.next()?.to_str()? {
                    "f64" => OrbitalPrecision::F64,
                    "f32" => OrbitalPrecision::F32,
                    _ => return None,
                }
            }
            Some("--zeta-clamp") => {
                zeta_clamp = match words.next()?.to_str()? {
                    "symmetric" => ZetaClampRule::Symmetric,
                    "reference" => ZetaClampRule::Reference,
                    _ => return None,
                }
            }
            _ if input.is_none() => input = Some(PathBuf::from(word)),
            _ => return None,
        }
    }
    Some(Args {
        input: input?,
        data,
        precision,
        zeta_clamp,
    })
}

fn run(args: &Args) -> Result<bool, CliError> {
    let input = Input::parse(&std::fs::read_to_string(&args.input)?)?;
    let data = args
        .data
        .clone()
        .or_else(|| input.data_path.as_ref().map(PathBuf::from))
        .unwrap_or_else(|| PathBuf::from("../DFT_DATA19"));
    let result = run_scf(
        &input,
        &data,
        args.precision,
        args.zeta_clamp,
        &SelfComm,
        &mut std::io::stdout().lock(),
    )?;
    Ok(result.converged)
}

fn main() -> ExitCode {
    let Some(args) = args() else {
        eprintln!("{USAGE}");
        return ExitCode::FAILURE;
    };
    match run(&args) {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::from(2),
        Err(error) => {
            eprintln!("sphaira-cli: {error}");
            ExitCode::FAILURE
        }
    }
}
