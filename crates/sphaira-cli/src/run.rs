//! Builds the calculation from an [`Input`] and writes the text output.

use std::io::Write;
use std::path::Path;

use sphaira_atomdata::{AtomDataError, SpeciesData};
use sphaira_comm::{Comm, SpeciesId};
use sphaira_grid::{GridError, GridSpec, OrbitalPrecision, ZetaClampRule};
use sphaira_scf::{IterationRecord, Scf, ScfError, ScfParams, ScfResult};
use sphaira_structure::{Structure, StructureError};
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

fn params(input: &Input, precision: OrbitalPrecision, zeta_clamp: ZetaClampRule) -> ScfParams {
    ScfParams {
        xc: input.xc,
        spin_polarized: input.spin_polarized,
        pcc_open_core: input.pcc_open_core.clone(),
        solver: input.solver,
        kgrid: input.kgrid,
        kgrid_method: input.kgrid_method,
        energy_cutoff_ry: input.energy_cutoff_ry,
        ngrid: input.ngrid,
        temperature: input.temperature,
        charge: input.charge,
        max_iterations: input.max_iterations,
        criterion: input.criterion,
        vna_projector: input.vna_projector,
        orbital_precision: precision,
        zeta_clamp,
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

/// Runs the SCF of `input` with the data files under `data`, writing per-iteration lines and the
/// energy decomposition to `out`. Collective; every rank writes to its own `out`.
///
/// # Errors
///
/// [`CliError`]. Not converging within `scf.maxIter` is reported in the result and the output.
pub fn run_scf<C: Comm>(
    input: &Input,
    data: &Path,
    precision: OrbitalPrecision,
    zeta_clamp: ZetaClampRule,
    comm: &C,
    out: &mut impl Write,
) -> Result<ScfResult, CliError> {
    let system = System::load(input, data)?;
    let mut scf = Scf::new(
        &system.structure,
        &system.species,
        params(input, precision, zeta_clamp),
        comm,
    )?;
    let [n1, n2, n3] = scf.grid_divisions();
    writeln!(
        out,
        "Grid: {n1} {n2} {n3}   N_electrons: {}",
        scf.n_electrons()
    )?;
    writeln!(out, "Zeta clamp: {zeta_clamp}")?;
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
    Ok(result)
}
