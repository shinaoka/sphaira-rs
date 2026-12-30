//! Reader for the `.dat` keywords of the in-scope features (`sphaira-rs#6`).
//!
//! One keyword per line (`keyword value...`, `#` starts a comment) and blocks `<Name ... Name>`.
//! Keywords and keyword values are matched case-insensitively. A keyword outside the scope is an
//! error, never silently ignored. A few keywords of the reference decks that cannot change the
//! result of a single-point SCF are accepted and ignored: `System.CurrrentDirectory`,
//! `level.of.stdout`, `level.of.fileout`, `scf.lapack.dste`, `HS.fileout`, and `MD.maxIter`,
//! `MD.TimeStep`, `MD.Opt.criterion`, `MD.Opt.DIIS_Mixing` next to `MD.Type nomd`.

use std::collections::HashMap;

use sphaira_grid::{DEFAULT_LEBEDEV_POINTS, PccOpenCore, SUPPORTED_LEBEDEV_ORDERS, XcFunctional};
use sphaira_scf::{MixingMethod, MixingParams, SolverPath};
use sphaira_structure::KGridMethod;
use sphaira_structure::units::BOHR_IN_ANGSTROM;
use thiserror::Error;

/// Errors of the input reader.
#[derive(Debug, Error, PartialEq)]
pub enum InputError {
    /// A keyword or block outside the supported scope.
    #[error("line {line}: unknown or unsupported keyword `{keyword}`; remove it")]
    UnknownKeyword {
        /// Line number.
        line: usize,
        /// The keyword as written.
        keyword: String,
    },
    /// A keyword given twice.
    #[error("line {line}: keyword `{keyword}` appears twice; keep one")]
    Duplicate {
        /// Line number.
        line: usize,
        /// The keyword.
        keyword: String,
    },
    /// A value that cannot be read or is not supported.
    #[error("{keyword}: {detail}")]
    Value {
        /// The keyword.
        keyword: String,
        /// What is wrong.
        detail: String,
    },
    /// A required keyword or block is absent.
    #[error("missing `{0}`; add it to the input file")]
    Missing(&'static str),
    /// A block without its closing line.
    #[error("block `<{0}` is not closed by `{0}>`")]
    UnclosedBlock(String),
}

/// One species of `<Definition.of.Atomic.Species`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpeciesInput {
    /// Species label used by the atom list.
    pub label: String,
    /// Basis specification such as `H5.0-s1`.
    pub basis: String,
    /// VPS file stem such as `H_PBE19`.
    pub vps: String,
}

/// One atom.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AtomInput {
    /// Index into [`Input::species`].
    pub species: usize,
    /// Cartesian position in bohr.
    pub position: [f64; 3],
    /// Initial up and down electron numbers.
    pub electrons: [f64; 2],
}

/// A validated input file.
#[derive(Clone, Debug, PartialEq)]
pub struct Input {
    /// `System.Name`.
    pub name: Option<String>,
    /// `DATA.PATH`.
    pub data_path: Option<String>,
    /// Species.
    pub species: Vec<SpeciesInput>,
    /// Atoms.
    pub atoms: Vec<AtomInput>,
    /// Lattice vectors in bohr; `None` for the automatic cluster box.
    pub lattice: Option<[[f64; 3]; 3]>,
    /// `scf.XcType`.
    pub xc: XcFunctional,
    /// `scf.SpinPolarization` (`false` for `off`, `true` for collinear `on`).
    pub spin_polarized: bool,
    /// Per-species `scf.pcc.opencore` flags in [`Self::species`] order.
    pub pcc_open_core: Vec<PccOpenCore>,
    /// `scf.EigenvalueSolver`.
    pub solver: SolverPath,
    /// `scf.Kgrid` (`[1, 1, 1]` for `Cluster`; default `[4, 4, 4]` for `Band`).
    pub kgrid: [usize; 3],
    /// `scf.Generation.Kpoint` (`GCenter` default, or `Regular`).
    pub kgrid_method: KGridMethod,
    /// `scf.ElectronicTemperature` (K).
    pub temperature: f64,
    /// `scf.energycutoff` (Ry).
    pub energy_cutoff_ry: f64,
    /// `scf.Ngrid`.
    pub ngrid: Option<[usize; 3]>,
    /// `scf.fixed.grid`: grid origin in bohr; `None` for the default origin.
    pub grid_origin: Option<[f64; 3]>,
    /// `scf.maxIter`.
    pub max_iterations: usize,
    /// `scf.criterion` (Hartree).
    pub criterion: f64,
    /// `scf.system.charge`.
    pub charge: f64,
    /// `scf.ProExpn.VNA`.
    pub vna_projector: bool,
    /// `scf.Num.Leb.Grid` (default [`DEFAULT_LEBEDEV_POINTS`], `590`).
    pub n_lebedev: usize,
    /// `scf.stress.tensor` (default `false`).
    pub stress_tensor: bool,
    /// `scf.Mixing.*`.
    pub mixing: MixingParams,
}

const SCALARS: &[&str] = &[
    "system.name",
    "data.path",
    "species.number",
    "atoms.number",
    "atoms.speciesandcoordinates.unit",
    "atoms.unitvectors.unit",
    "scf.xctype",
    "scf.spinpolarization",
    "scf.hubbard.u",
    "scf.spinorbit.coupling",
    "scf.partialcorecorrection",
    "scf.restart",
    "scf.electronictemperature",
    "scf.energycutoff",
    "scf.ngrid",
    "scf.fixed.grid",
    "scf.maxiter",
    "scf.eigenvaluesolver",
    "scf.kgrid",
    "scf.generation.kpoint",
    "scf.mixing.type",
    "scf.init.mixing.weight",
    "scf.min.mixing.weight",
    "scf.max.mixing.weight",
    "scf.kerker.factor",
    "scf.mixing.history",
    "scf.mixing.startpulay",
    "scf.mixing.everypulay",
    "scf.mixing.control.temp",
    "scf.criterion",
    "scf.proexpn.vna",
    "scf.num.leb.grid",
    "scf.stress.tensor",
    "scf.system.charge",
    "md.type",
];

const IGNORED: &[&str] = &[
    "system.currrentdirectory",
    "level.of.stdout",
    "level.of.fileout",
    "scf.lapack.dste",
    "hs.fileout",
    "md.maxiter",
    "md.timestep",
    "md.opt.criterion",
    "md.opt.diis_mixing",
];

const BLOCKS: &[&str] = &[
    "definition.of.atomic.species",
    "atoms.speciesandcoordinates",
    "atoms.unitvectors",
    "scf.pcc.opencore",
];

struct Raw {
    scalars: HashMap<String, Vec<String>>,
    blocks: HashMap<String, Vec<Vec<String>>>,
}

fn value_error(keyword: &str, detail: impl Into<String>) -> InputError {
    InputError::Value {
        keyword: keyword.to_string(),
        detail: detail.into(),
    }
}

fn split(text: &str) -> Result<Raw, InputError> {
    let mut raw = Raw {
        scalars: HashMap::new(),
        blocks: HashMap::new(),
    };
    let mut lines = text.lines().enumerate();
    while let Some((i, line)) = lines.next() {
        let words: Vec<&str> = line
            .split('#')
            .next()
            .unwrap_or("")
            .split_whitespace()
            .collect();
        let Some(&first) = words.first() else {
            continue;
        };
        if let Some(name) = first.strip_prefix('<') {
            let key = name.to_ascii_lowercase();
            if !BLOCKS.contains(&key.as_str()) {
                return Err(InputError::UnknownKeyword {
                    line: i + 1,
                    keyword: first.to_string(),
                });
            }
            let end = format!("{key}>");
            let mut rows = Vec::new();
            loop {
                let Some((_, body)) = lines.next() else {
                    return Err(InputError::UnclosedBlock(name.to_string()));
                };
                let row: Vec<String> = body
                    .split('#')
                    .next()
                    .unwrap_or("")
                    .split_whitespace()
                    .map(str::to_string)
                    .collect();
                match row.first() {
                    None => {}
                    Some(w) if w.to_ascii_lowercase() == end => break,
                    Some(_) => rows.push(row),
                }
            }
            if raw.blocks.insert(key, rows).is_some() {
                return Err(InputError::Duplicate {
                    line: i + 1,
                    keyword: first.to_string(),
                });
            }
        } else {
            let key = first.to_ascii_lowercase();
            if IGNORED.contains(&key.as_str()) {
                continue;
            }
            if !SCALARS.contains(&key.as_str()) {
                return Err(InputError::UnknownKeyword {
                    line: i + 1,
                    keyword: first.to_string(),
                });
            }
            let values = words[1..].iter().map(|w| w.to_string()).collect();
            if raw.scalars.insert(key, values).is_some() {
                return Err(InputError::Duplicate {
                    line: i + 1,
                    keyword: first.to_string(),
                });
            }
        }
    }
    Ok(raw)
}

impl Raw {
    fn word(&self, key: &str) -> Result<Option<&str>, InputError> {
        match self.scalars.get(key) {
            None => Ok(None),
            Some(v) => match v.as_slice() {
                [one] => Ok(Some(one)),
                _ => Err(value_error(key, "expected exactly one value")),
            },
        }
    }

    fn parsed<T: std::str::FromStr>(&self, key: &str, default: T) -> Result<T, InputError> {
        match self.word(key)? {
            None => Ok(default),
            Some(w) => w
                .parse()
                .map_err(|_| value_error(key, format!("cannot read `{w}`"))),
        }
    }

    fn switch(&self, key: &str, default: bool) -> Result<bool, InputError> {
        match self.word(key)?.map(str::to_ascii_lowercase).as_deref() {
            None => Ok(default),
            Some("on") => Ok(true),
            Some("off") => Ok(false),
            Some(other) => Err(value_error(
                key,
                format!("expected on or off, got `{other}`"),
            )),
        }
    }

    fn triple<T: std::str::FromStr>(&self, key: &str) -> Result<Option<[T; 3]>, InputError> {
        let Some(v) = self.scalars.get(key) else {
            return Ok(None);
        };
        let parsed: Vec<T> = v.iter().filter_map(|w| w.parse().ok()).collect();
        match <[T; 3]>::try_from(parsed) {
            Ok(a) if v.len() == 3 => Ok(Some(a)),
            _ => Err(value_error(key, "expected three numbers")),
        }
    }

    /// Length factor of a `.Unit` keyword (`Ang` or `AU`).
    fn unit(&self, key: &'static str) -> Result<f64, InputError> {
        match self
            .word(key)?
            .ok_or(InputError::Missing(key))?
            .to_ascii_lowercase()
            .as_str()
        {
            "ang" => Ok(1.0 / BOHR_IN_ANGSTROM),
            "au" => Ok(1.0),
            other => Err(value_error(
                key,
                format!("expected Ang or AU, got `{other}`"),
            )),
        }
    }

    fn block(&self, key: &str, name: &'static str) -> Result<&[Vec<String>], InputError> {
        self.blocks
            .get(key)
            .map(Vec::as_slice)
            .ok_or(InputError::Missing(name))
    }
}

fn number(keyword: &str, word: &str) -> Result<f64, InputError> {
    match word.parse::<f64>() {
        Ok(v) if v.is_finite() => Ok(v),
        _ => Err(value_error(keyword, format!("cannot read `{word}`"))),
    }
}

impl Input {
    /// Parses the text of a `.dat` file.
    ///
    /// # Errors
    ///
    /// [`InputError`] for unknown, duplicate or missing keywords and unsupported values.
    pub fn parse(text: &str) -> Result<Self, InputError> {
        let raw = split(text)?;

        if let Some(t) = raw.word("md.type")?
            && !t.eq_ignore_ascii_case("nomd")
        {
            return Err(value_error("MD.Type", "only nomd is supported"));
        }
        let spin_polarized = match raw
            .word("scf.spinpolarization")?
            .map(str::to_ascii_lowercase)
            .as_deref()
        {
            None | Some("off") => false,
            Some("on") => true,
            Some(other) => {
                return Err(value_error(
                    "scf.SpinPolarization",
                    format!("only on or off is supported, got `{other}`"),
                ));
            }
        };
        if raw.switch("scf.hubbard.u", false)? {
            return Err(value_error("scf.Hubbard.U", "only off is supported"));
        }
        if raw.switch("scf.spinorbit.coupling", false)? {
            return Err(value_error(
                "scf.SpinOrbit.Coupling",
                "only off is supported",
            ));
        }
        if !raw.switch("scf.partialcorecorrection", true)? {
            return Err(value_error(
                "scf.partialCoreCorrection",
                "only on is supported",
            ));
        }
        let restart = raw.word("scf.restart")?.unwrap_or("off");
        if !restart.eq_ignore_ascii_case("off") {
            return Err(value_error("scf.restart", "only off is supported"));
        }
        let solver = match raw
            .word("scf.eigenvaluesolver")?
            .ok_or(InputError::Missing("scf.EigenvalueSolver"))?
            .to_ascii_lowercase()
            .as_str()
        {
            "cluster" => SolverPath::Cluster,
            "band" => SolverPath::Band,
            other => {
                return Err(value_error(
                    "scf.EigenvalueSolver",
                    format!("unsupported `{other}`; use Cluster or Band"),
                ));
            }
        };
        let kgrid = match solver {
            SolverPath::Cluster => {
                if let Some(k) = raw.triple::<usize>("scf.kgrid")?
                    && k != [1, 1, 1]
                {
                    return Err(value_error("scf.Kgrid", "Cluster needs 1 1 1"));
                }
                [1, 1, 1]
            }
            SolverPath::Band => {
                let k = raw.triple::<usize>("scf.kgrid")?.unwrap_or([4, 4, 4]);
                if k.contains(&0) {
                    return Err(value_error("scf.Kgrid", "divisions must be positive"));
                }
                k
            }
        };
        let kgrid_method = match raw
            .word("scf.generation.kpoint")?
            .map(str::to_ascii_lowercase)
            .as_deref()
        {
            None | Some("gcenter") => KGridMethod::GCenter,
            Some("regular") => KGridMethod::Regular,
            Some(other) => {
                return Err(value_error(
                    "scf.Generation.Kpoint",
                    format!("unsupported `{other}`; use GCenter or Regular"),
                ));
            }
        };
        if raw.switch("scf.mixing.control.temp", false)? {
            return Err(value_error(
                "scf.Mixing.Control.Temp",
                "only off is supported",
            ));
        }

        let xc = match raw
            .word("scf.xctype")?
            .ok_or(InputError::Missing("scf.XcType"))?
            .to_ascii_lowercase()
            .as_str()
        {
            "lda" => XcFunctional::LdaCaPz,
            "lsda-ca" => XcFunctional::LsdaCaPz,
            "lsda-pw" => XcFunctional::LsdaPw92,
            "gga-pbe" => XcFunctional::GgaPbe,
            other => {
                return Err(value_error("scf.XcType", format!("unsupported `{other}`")));
            }
        };
        if spin_polarized && !xc.supports_spin_polarized() {
            return Err(value_error(
                "scf.XcType",
                "LDA cannot be used with scf.SpinPolarization on; use LSDA-CA, LSDA-PW or GGA-PBE",
            ));
        }

        let defaults = MixingParams::default();
        let method = match raw
            .word("scf.mixing.type")?
            .map(str::to_ascii_lowercase)
            .as_deref()
        {
            None | Some("simple") => MixingMethod::Simple,
            Some("rmm-diis") => MixingMethod::RmmDiis,
            Some("kerker") => MixingMethod::Kerker,
            Some("rmm-diisk") => MixingMethod::RmmDiisk,
            Some(other) => {
                return Err(value_error(
                    "scf.Mixing.Type",
                    format!("unsupported `{other}`; use Simple, RMM-DIIS, Kerker or RMM-DIISK"),
                ));
            }
        };
        let every_pulay = raw.parsed("scf.mixing.everypulay", defaults.every_pulay)?;
        if every_pulay == 0 {
            return Err(value_error("scf.Mixing.EveryPulay", "must be at least 1"));
        }
        let kerker_factor = match raw.word("scf.kerker.factor")? {
            None => None,
            Some(w) => {
                let v = number("scf.Kerker.factor", w)?;
                if v <= 0.0 {
                    return Err(value_error("scf.Kerker.factor", "must be positive"));
                }
                Some(v)
            }
        };
        let mixing = MixingParams {
            method,
            init_weight: raw.parsed("scf.init.mixing.weight", defaults.init_weight)?,
            min_weight: raw.parsed("scf.min.mixing.weight", defaults.min_weight)?,
            max_weight: raw.parsed("scf.max.mixing.weight", defaults.max_weight)?,
            history: raw.parsed("scf.mixing.history", defaults.history)?,
            start_pulay: raw.parsed("scf.mixing.startpulay", defaults.start_pulay)?,
            every_pulay,
            kerker_factor,
        };

        let species: Vec<SpeciesInput> = raw
            .block(
                "definition.of.atomic.species",
                "Definition.of.Atomic.Species",
            )?
            .iter()
            .map(|row| match row.as_slice() {
                [label, basis, vps] => Ok(SpeciesInput {
                    label: label.clone(),
                    basis: basis.clone(),
                    vps: vps.clone(),
                }),
                _ => Err(value_error(
                    "Definition.of.Atomic.Species",
                    "expected `label basis vps` per line",
                )),
            })
            .collect::<Result<_, _>>()?;
        if raw.parsed("species.number", species.len())? != species.len() || species.is_empty() {
            return Err(value_error(
                "Species.Number",
                "does not match the species block",
            ));
        }

        let mut pcc_open_core = vec![PccOpenCore::Balanced; species.len()];
        if let Some(rows) = raw.blocks.get("scf.pcc.opencore") {
            let key = "scf.pcc.opencore";
            let mut seen = vec![false; species.len()];
            for row in rows {
                let [label, code_str] = row.as_slice() else {
                    return Err(value_error(key, "expected `species (-1|0|+1)` per line"));
                };
                let idx = species
                    .iter()
                    .position(|s| &s.label == label)
                    .ok_or_else(|| value_error(key, format!("unknown species `{label}`")))?;
                if seen[idx] {
                    return Err(value_error(
                        key,
                        format!("duplicate entry for species `{label}`"),
                    ));
                }
                seen[idx] = true;
                let code: i32 = code_str
                    .parse()
                    .map_err(|_| value_error(key, format!("cannot read `{code_str}`")))?;
                let oc =
                    PccOpenCore::from_code(code).map_err(|e| value_error(key, e.to_string()))?;
                if !spin_polarized && oc != PccOpenCore::Balanced {
                    return Err(value_error(
                        key,
                        "open-core values (+1/-1) require scf.SpinPolarization on",
                    ));
                }
                pcc_open_core[idx] = oc;
            }
        }

        let unit = raw.unit("atoms.speciesandcoordinates.unit")?;
        let key = "Atoms.SpeciesAndCoordinates";
        let atoms: Vec<AtomInput> = raw
            .block("atoms.speciesandcoordinates", "Atoms.SpeciesAndCoordinates")?
            .iter()
            .map(|row| {
                let [_, label, x, y, z, up, down] = row.as_slice() else {
                    return Err(value_error(key, "expected `index species x y z up down`"));
                };
                let species = species
                    .iter()
                    .position(|s| &s.label == label)
                    .ok_or_else(|| value_error(key, format!("unknown species `{label}`")))?;
                Ok(AtomInput {
                    species,
                    position: [
                        number(key, x)? * unit,
                        number(key, y)? * unit,
                        number(key, z)? * unit,
                    ],
                    electrons: [number(key, up)?, number(key, down)?],
                })
            })
            .collect::<Result<_, _>>()?;
        if raw.parsed("atoms.number", atoms.len())? != atoms.len() || atoms.is_empty() {
            return Err(value_error("Atoms.Number", "does not match the atom block"));
        }

        let lattice = if raw.blocks.contains_key("atoms.unitvectors") {
            let unit = raw.unit("atoms.unitvectors.unit")?;
            let key = "Atoms.UnitVectors";
            let rows = raw.block("atoms.unitvectors", "Atoms.UnitVectors")?;
            if rows.len() != 3 || rows.iter().any(|r| r.len() != 3) {
                return Err(value_error(key, "expected three lines of three numbers"));
            }
            let mut lattice = [[0.0; 3]; 3];
            for (vector, row) in lattice.iter_mut().zip(rows) {
                for (x, word) in vector.iter_mut().zip(row) {
                    *x = number(key, word)? * unit;
                }
            }
            Some(lattice)
        } else {
            None
        };

        if solver == SolverPath::Band && lattice.is_none() {
            return Err(InputError::Missing("Atoms.UnitVectors"));
        }

        let n_lebedev = match raw.word("scf.num.leb.grid")? {
            None => DEFAULT_LEBEDEV_POINTS,
            Some(w) => {
                let n: usize = w.parse().map_err(|_| {
                    value_error(
                        "scf.Num.Leb.Grid",
                        format!(
                            "cannot read `{w}`; supported sizes are {SUPPORTED_LEBEDEV_ORDERS:?}"
                        ),
                    )
                })?;
                if !SUPPORTED_LEBEDEV_ORDERS.contains(&n) {
                    return Err(value_error(
                        "scf.Num.Leb.Grid",
                        format!(
                            "unsupported Lebedev grid size {n}; supported sizes are {SUPPORTED_LEBEDEV_ORDERS:?}"
                        ),
                    ));
                }
                n
            }
        };
        let ngrid = raw.triple::<usize>("scf.ngrid")?.filter(|&n| n != [0; 3]);
        let grid_origin = raw.triple::<f64>("scf.fixed.grid")?;
        if grid_origin.is_some_and(|o| o.iter().any(|x| !x.is_finite())) {
            return Err(value_error("scf.fixed.grid", "expected finite numbers"));
        }
        Ok(Self {
            name: raw.word("system.name")?.map(str::to_string),
            data_path: raw.word("data.path")?.map(str::to_string),
            species,
            atoms,
            lattice,
            xc,
            spin_polarized,
            pcc_open_core,
            solver,
            kgrid,
            kgrid_method,
            temperature: raw.parsed("scf.electronictemperature", 300.0)?,
            energy_cutoff_ry: raw.parsed("scf.energycutoff", 220.0)?,
            ngrid,
            grid_origin,
            max_iterations: raw.parsed("scf.maxiter", 40)?,
            criterion: raw.parsed("scf.criterion", 1e-6)?,
            charge: raw.parsed("scf.system.charge", 0.0)?,
            vna_projector: raw.switch("scf.proexpn.vna", true)?,
            n_lebedev,
            stress_tensor: raw.switch("scf.stress.tensor", false)?,
            mixing,
        })
    }
}
