//! Builds the calculation from an [`Input`] and writes the text output.

use std::io::Write;
use std::path::Path;

use sphaira_atomdata::{AtomDataError, SpeciesData};
use sphaira_comm::{Comm, SpeciesId};
use sphaira_grid::{GgaGradientRule, GridError, GridSpec, OrbitalPrecision, ZetaClampRule};
use sphaira_scf::{Forces, IterationRecord, Scf, ScfError, ScfParams, ScfResult, Stress};
use sphaira_structure::units::GPA_IN_HARTREE_PER_BOHR3;
use sphaira_structure::{Structure, StructureError};
use sphaira_twocenter::VnaOverlapPrecision;
use thiserror::Error;

use crate::input::{Input, InputError};

/// Errors of a command-line run.
#[derive(Debug, Error)]
pub enum CliError {
    /// The input file is not valid.
    #[error(transparent)]
    Input(#[from] InputError),
    /// A PAO or VPS file could not be read.
    #[error("atomic data: {0}; check DATA.PATH or --data")]
    AtomData(#[from] AtomDataError),
    /// The structure is invalid.
    #[error(transparent)]
    Structure(#[from] StructureError),
    /// The cluster box could not be built.
    #[error(transparent)]
    Grid(#[from] GridError),
    /// The SCF failed.
    #[error(transparent)]
    Scf(#[from] ScfError),
    /// Another rank failed while loading the atomic data.
    #[error("another rank failed while loading the atomic data; inspect the failing rank's error")]
    PeerRankFailed,
    /// A file operation failed.
    #[error(transparent)]
    Io(#[from] std::io::Error),
}

/// Species tables and structure of one input.
#[derive(Debug)]
pub struct System {
    /// Species data in input order.
    pub species: Vec<SpeciesData>,
    /// Atoms in input order.
    pub structure: Structure,
}

impl System {
    /// Reads `PAO/` and `VPS/` under `data` and builds the structure.
    ///
    /// # Errors
    ///
    /// [`CliError::AtomData`], [`CliError::Structure`] or, without unit vectors,
    /// [`CliError::Grid`].
    pub fn load(input: &Input, data: &Path) -> Result<Self, CliError> {
        let species = input
            .species
            .iter()
            .map(|s| {
                SpeciesData::from_files(
                    &s.basis,
                    false,
                    &data.join("PAO"),
                    &data.join("VPS").join(format!("{}.vps", s.vps)),
                )
            })
            .collect::<Result<Vec<_>, _>>()?;
        let positions = input.atoms.iter().map(|a| a.position).collect::<Vec<_>>();
        let ids = input
            .atoms
            .iter()
            .map(|a| SpeciesId::new(a.species))
            .collect::<Vec<_>>();
        let electrons = input.atoms.iter().map(|a| a.electrons).collect::<Vec<_>>();
        let lattice = match input.lattice {
            Some(l) => l,
            None => {
                let cutoffs: Vec<f64> = input
                    .atoms
                    .iter()
                    .map(|a| species[a.species].cutoff_radius())
                    .collect();
                GridSpec::cluster_box(&positions, &cutoffs, input.energy_cutoff_ry)?.0
            }
        };
        let structure = Structure::new(lattice, positions, ids, electrons)?;
        Ok(Self { species, structure })
    }
}

fn params(
    input: &Input,
    precision: OrbitalPrecision,
    zeta_clamp: ZetaClampRule,
    gga_gradient: GgaGradientRule,
) -> ScfParams {
    ScfParams {
        xc: input.xc,
        spin_polarized: input.spin_polarized,
        pcc_open_core: input.pcc_open_core.clone(),
        solver: input.solver,
        kgrid: input.kgrid,
        kgrid_method: input.kgrid_method,
        energy_cutoff_ry: input.energy_cutoff_ry,
        ngrid: input.ngrid,
        grid_origin: input.grid_origin,
        temperature: input.temperature,
        charge: input.charge,
        max_iterations: input.max_iterations,
        criterion: input.criterion,
        vna_projector: input.vna_projector,
        n_lebedev: input.n_lebedev,
        vna_overlap_precision: VnaOverlapPrecision::F32,
        orbital_precision: precision,
        zeta_clamp,
        gga_gradient,
        gga_voronoi_coefficients: None,
        mixing: input.mixing,
    }
}

fn write_record(
    out: &mut impl Write,
    r: &IterationRecord,
    spin_polarized: bool,
) -> std::io::Result<()> {
    if spin_polarized {
        writeln!(
            out,
            "SCF={:4}  NormRD={:16.12}  Uele={:18.12}  mu={:18.12}  Utot={:18.12}  M={:13.9}",
            r.iteration,
            r.norm_rd,
            r.energy.u_ele,
            r.mu,
            r.energy.total(),
            r.total_spin_moment
        )
    } else {
        writeln!(
            out,
            "SCF={:4}  NormRD={:16.12}  Uele={:18.12}  mu={:18.12}  Utot={:18.12}",
            r.iteration,
            r.norm_rd,
            r.energy.u_ele,
            r.mu,
            r.energy.total()
        )
    }
}

/// Which forces [`run_scf`] evaluates and writes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ForceOutput {
    /// None; the forces are not computed.
    Off,
    /// The total force on every atom.
    #[default]
    Total,
    /// The total force and every term.
    Terms,
}

/// What [`run_scf`] writes about the stress, which is computed only with `scf.stress.tensor on`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum StressOutput {
    /// The total stress and the pressure.
    #[default]
    Total,
    /// The total stress, the pressure and every term.
    Terms,
}

/// Options of [`run_scf`] that are not part of the input file.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RunOptions {
    /// Precision of the grid orbital values.
    pub precision: OrbitalPrecision,
    /// `ζ` clamp rule of the correlation functional.
    pub zeta_clamp: ZetaClampRule,
    /// Force output.
    pub forces: ForceOutput,
    /// Stress output.
    pub stress: StressOutput,
    /// GGA density-gradient rule (`grid-poisson-xc.md` §4.5).
    pub gga_gradient: GgaGradientRule,
}

/// Result of [`run_scf`].
#[derive(Clone, Debug)]
pub struct RunResult {
    /// The SCF.
    pub scf: ScfResult,
    /// Forces; `None` with [`ForceOutput::Off`].
    pub forces: Option<Forces>,
    /// Stress; `None` with `scf.stress.tensor off`.
    pub stress: Option<Stress>,
}

/// Warns when `what` (the forces or the stress) is not the derivative of the free energy.
fn write_derivative_warnings(
    out: &mut impl Write,
    result: &ScfResult,
    what: &str,
) -> std::io::Result<()> {
    if !result.converged {
        writeln!(
            out,
            "WARNING: the SCF did not converge; {what} not reliable"
        )?;
    }
    if result.overlap_modified > 0 {
        writeln!(
            out,
            "WARNING: {} negative eigenvalue(s) of the overlap matrix were replaced; the Pulay term does not hold and {what} not a derivative of the energy",
            result.overlap_modified
        )?;
    }
    Ok(())
}

fn write_forces(
    out: &mut impl Write,
    input: &Input,
    result: &ScfResult,
    forces: &Forces,
    terms: bool,
) -> std::io::Result<()> {
    writeln!(
        out,
        "\nForces (Hartree/bohr): -dA/dR with A = Utot - T*S; the net force is not removed"
    )?;
    write_derivative_warnings(out, result, "the forces are")?;
    let mut table = |title: &str, values: &[[f64; 3]]| -> std::io::Result<()> {
        writeln!(out, "  {title}")?;
        for (i, [x, y, z]) in values.iter().enumerate() {
            let label = &input.species[input.atoms[i].species].label;
            writeln!(
                out,
                "  {:4}  {label:<7} {x:18.12} {y:18.12} {z:18.12}",
                i + 1
            )?;
        }
        Ok(())
    };
    table("Total force", &forces.total)?;
    if terms {
        for (label, values) in forces.terms() {
            table(&format!("Force term {label}"), values)?;
        }
    }
    let [x, y, z] = forces.net();
    writeln!(out, "  Net force     {x:18.12} {y:18.12} {z:18.12}")
}

fn write_tensor(out: &mut impl Write, title: &str, tensor: &[[f64; 3]; 3]) -> std::io::Result<()> {
    writeln!(out, "  {title}")?;
    for [x, y, z] in tensor {
        writeln!(out, "  {x:20.14} {y:20.14} {z:20.14}")?;
    }
    Ok(())
}

fn write_stress(
    out: &mut impl Write,
    structure: &Structure,
    result: &ScfResult,
    stress: &Stress,
    terms: bool,
) -> std::io::Result<()> {
    writeln!(
        out,
        "\nStress: Sigma = dA/d(strain) with A = Utot - T*S; positive when the cell wants to shrink"
    )?;
    write_derivative_warnings(out, result, "the stress is")?;
    write_tensor(
        out,
        "Stress tensor Sigma/Omega (Hartree/bohr^3)",
        &stress.per_volume(structure),
    )?;
    let pressure = stress.pressure(structure);
    writeln!(
        out,
        "  Pressure (GPa) {:18.10}",
        pressure / GPA_IN_HARTREE_PER_BOHR3
    )?;
    if terms {
        writeln!(
            out,
            "  Terms: Sigma (Hartree), not symmetrized; cell volume {:.12} bohr^3",
            structure.volume()
        )?;
        for (label, tensor) in stress.terms() {
            write_tensor(out, &format!("Stress term {label}"), tensor)?;
        }
    }
    Ok(())
}

/// A writer that never fails: it keeps the first error of `inner` and drops all later output.
///
/// An output error is local to one rank. Returning it at once would keep that rank out of the
/// collective calls that follow, and the other ranks would wait there.
struct DeferredErrors<'w, W> {
    inner: &'w mut W,
    error: Option<std::io::Error>,
}

impl<W: Write> Write for DeferredErrors<'_, W> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        if self.error.is_none() {
            self.error = self.inner.write_all(buf).err();
        }
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        if self.error.is_none() {
            self.error = self.inner.flush().err();
        }
        Ok(())
    }
}

/// Runs the SCF of `input` with the data files under `data`, writing per-iteration lines, the
/// energy decomposition, the forces and the stress to `out`. Collective; every rank writes to its own `out`.
///
/// # Errors
///
/// [`CliError`]. Not converging within `scf.maxIter` is reported in the result and the output.
/// If [`System::load`] fails on one rank, that rank returns its own error and every other rank
/// [`CliError::PeerRankFailed`]. [`CliError::Io`] is returned only on the rank whose `out` failed,
/// after the last collective call.
pub fn run_scf<C: Comm>(
    input: &Input,
    data: &Path,
    options: RunOptions,
    comm: &C,
    out: &mut impl Write,
) -> Result<RunResult, CliError> {
    let mut out = DeferredErrors {
        inner: out,
        error: None,
    };
    let result = run_and_report(input, data, options, comm, &mut out)?;
    match out.error {
        Some(error) => Err(error.into()),
        None => Ok(result),
    }
}

/// Makes a rank-local load failure visible on every rank before the first collective call, so
/// that no rank enters it while another has already returned. Collective.
fn agree_result<T, C: Comm>(comm: &C, local: Result<T, CliError>) -> Result<T, CliError> {
    let failed = [u64::from(local.is_err())];
    let mut total = [0u64];
    comm.allreduce_ordered(&failed, &mut total);
    match local {
        Ok(_) if total[0] != 0 => Err(CliError::PeerRankFailed),
        other => other,
    }
}

/// Body of [`run_scf`]. Collective calls and output alternate here, so `out` must not fail.
fn run_and_report<C: Comm, W: Write>(
    input: &Input,
    data: &Path,
    options: RunOptions,
    comm: &C,
    out: &mut DeferredErrors<'_, W>,
) -> Result<RunResult, CliError> {
    let RunOptions {
        precision,
        zeta_clamp,
        forces: force_output,
        stress: stress_output,
        gga_gradient,
    } = options;
    let system = agree_result(comm, System::load(input, data))?;
    let mut scf = Scf::new(
        &system.structure,
        &system.species,
        params(input, precision, zeta_clamp, gga_gradient),
        comm,
    )?;
    let [n1, n2, n3] = scf.grid_divisions();
    writeln!(
        out,
        "Grid: {n1} {n2} {n3}   N_electrons: {}",
        scf.n_electrons()
    )?;
    let [x, y, z] = scf.grid_origin();
    writeln!(out, "Grid origin (bohr): {x} {y} {z}")?;
    writeln!(out, "Zeta clamp: {zeta_clamp}")?;
    writeln!(out, "GGA gradient: {gga_gradient}")?;
    let mut written = Ok(());
    let spin_polarized = input.spin_polarized;
    let result = scf.run(comm, |record| {
        if written.is_ok() {
            written = write_record(out, record, spin_polarized);
        }
    })?;
    written?;
    if let Some(last) = result.history.last() {
        writeln!(
            out,
            "\n{} after {} iterations",
            if result.converged {
                "Converged"
            } else {
                "NOT converged"
            },
            last.iteration
        )?;
        writeln!(out, "Total energy (Hartree)")?;
        for (label, value) in last.energy.labeled() {
            writeln!(out, "  {label:<7}{value:20.12}")?;
        }
        writeln!(
            out,
            "  Utot/atom {:17.12}  (Utot / {} atoms)",
            last.energy.total() / system.structure.n_atoms() as f64,
            system.structure.n_atoms()
        )?;
        writeln!(
            out,
            "  Harris-type Utot {:20.12}  (difference {:+.3e})",
            last.energy.harris_total(),
            last.energy.harris_total() - last.energy.total()
        )?;
        writeln!(
            out,
            "  Entropy term T*S {:20.12}",
            last.energy.entropy_energy
        )?;
        writeln!(
            out,
            "  Free energy A = Utot - T*S {:20.12}",
            last.energy.free_energy()
        )?;
        writeln!(out, "Chemical potential (Hartree) {:18.12}", last.mu)?;
        if spin_polarized {
            writeln!(
                out,
                "Band energy up (Hartree)   {:18.12}",
                last.band_energy_spin[0]
            )?;
            writeln!(
                out,
                "Band energy down (Hartree) {:18.12}",
                last.band_energy_spin[1]
            )?;
            writeln!(
                out,
                "Band energy sum (Hartree)  {:18.12}",
                last.band_energy_spin[0] + last.band_energy_spin[1]
            )?;
            writeln!(
                out,
                "Total spin moment (muB) {:14.9}",
                last.total_spin_moment
            )?;
            writeln!(
                out,
                "  Atom  Species        Up spin      Down spin            Sum           Diff"
            )?;
            for (i, &[up, dn]) in last.spin_populations.iter().enumerate() {
                let label = &input.species[input.atoms[i].species].label;
                writeln!(
                    out,
                    "  {:4}  {:<7} {:14.9} {:14.9} {:14.9} {:14.9}",
                    i + 1,
                    label,
                    up,
                    dn,
                    up + dn,
                    up - dn
                )?;
            }
        }
    }
    let (forces, stress) = if input.stress_tensor {
        let (forces, stress) = scf.forces_and_stress(&result, comm)?;
        (Some(forces), Some(stress))
    } else if force_output == ForceOutput::Off {
        (None, None)
    } else {
        (Some(scf.forces(&result, comm)?), None)
    };
    let forces = forces.filter(|_| force_output != ForceOutput::Off);
    if let Some(forces) = &forces {
        let terms = force_output == ForceOutput::Terms;
        write_forces(out, input, &result, forces, terms)?;
    }
    if let Some(stress) = &stress {
        let terms = stress_output == StressOutput::Terms;
        write_stress(out, &system.structure, &result, stress, terms)?;
    }
    Ok(RunResult {
        scf: result,
        forces,
        stress,
    })
}
