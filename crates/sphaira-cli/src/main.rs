//! `sphaira-cli <input.dat> [--data <DFT_DATA19>] [--orbital-precision f64|f32]
//! [--zeta-clamp symmetric|symmetric:<bound>|reference] [--forces total|terms|off]
//! [--stress total|terms] [--gga-stress exact|covariant]`.
//!
//! The data directory holds `PAO/` and `VPS/`; without `--data` it is `DATA.PATH` of the input,
//! else `../DFT_DATA19`. `f32` rounds grid orbital values to single precision, as the reference
//! stores them (`grid-poisson-xc.md` §5.2). `--zeta-clamp` selects the `LSDA-PW`/`GGA-PBE`
//! correlation `ζ` clamp (`grid-poisson-xc.md` §4.3): `symmetric` (default bound 0.999999),
//! `symmetric:<bound>` (symmetric rule at a chosen bound, e.g. `symmetric:0.99`), or `reference`
//! (the book's asymmetric rule, for comparison with the reference). `--forces` prints the total
//! force on every atom (`total`, default), also every term (`terms`), or nothing (`off`).
//!
//! The stress is computed with `scf.stress.tensor on` in the input; the two stress options only
//! change how. `--stress` prints the total and the pressure (`total`, default), also every term
//! (`terms`). `--gga-stress` selects the exact derivative of the energy (`exact`, default) or the
//! textbook form of the GGA term (`covariant`, for comparison with the reference; `energy-force.md`,
//! "Contributions of each term").
//!
//! Exit code 2 means the SCF did not converge.

use std::path::PathBuf;
use std::process::ExitCode;

use sphaira_cli::{CliError, ForceOutput, Input, RunOptions, StressOutput, run_scf};
use sphaira_comm::SelfComm;
use sphaira_grid::{GgaStressForm, OrbitalPrecision, ZetaClampRule};

const USAGE: &str = "usage: sphaira-cli <input.dat> [--data <DFT_DATA19>] [--orbital-precision f64|f32] [--zeta-clamp symmetric|symmetric:<bound>|reference] [--forces total|terms|off] [--stress total|terms] [--gga-stress exact|covariant]";

struct Args {
    input: PathBuf,
    data: Option<PathBuf>,
    options: RunOptions,
}

fn args() -> Option<Args> {
    let mut words = std::env::args_os().skip(1);
    let mut input = None;
    let mut data = None;
    let mut options = RunOptions::default();
    while let Some(word) = words.next() {
        match word.to_str() {
            Some("--data") => data = Some(PathBuf::from(words.next()?)),
            Some("--orbital-precision") => {
                options.precision = match words.next()?.to_str()? {
                    "f64" => OrbitalPrecision::F64,
                    "f32" => OrbitalPrecision::F32,
                    _ => return None,
                }
            }
            Some("--zeta-clamp") => {
                options.zeta_clamp = parse_zeta_clamp(words.next()?.to_str()?)?;
            }
            Some("--forces") => {
                options.forces = match words.next()?.to_str()? {
                    "total" => ForceOutput::Total,
                    "terms" => ForceOutput::Terms,
                    "off" => ForceOutput::Off,
                    _ => return None,
                }
            }
            Some("--stress") => {
                options.stress = match words.next()?.to_str()? {
                    "total" => StressOutput::Total,
                    "terms" => StressOutput::Terms,
                    _ => return None,
                }
            }
            Some("--gga-stress") => {
                options.gga_stress = match words.next()?.to_str()? {
                    "exact" => GgaStressForm::Exact,
                    "covariant" => GgaStressForm::Covariant,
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
        options,
    })
}

fn parse_zeta_clamp(word: &str) -> Option<ZetaClampRule> {
    match word {
        "symmetric" => Some(ZetaClampRule::default()),
        "reference" => Some(ZetaClampRule::Reference),
        _ => {
            let bound: f64 = word.strip_prefix("symmetric:")?.parse().ok()?;
            (bound.is_finite() && 0.0 < bound && bound <= 1.0)
                .then(|| ZetaClampRule::symmetric(bound))
        }
    }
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
        args.options,
        &SelfComm,
        &mut std::io::stdout().lock(),
    )?;
    Ok(result.scf.converged)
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
