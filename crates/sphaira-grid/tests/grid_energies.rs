//! Grid energies `UH1` and `Uxc`, and fixed-input total energy `Utot`, from the converged fixture
//! density matrix against the reference `.out` files (`shinaoka/sphaira-rs#30`; `energy-force.md`,
//! "Output energy components", "Terms evaluated on the grid", "Atomic-density correction to
//! exchange-correlation", and "Screened interatomic terms: Ucore and UH0"; `grid-poisson-xc.md`
//! §3, §4).
//!
//! The private fixtures (including the collinear `Cr2`, `Mol_MnO` and `HMn`) run locally when
//! `SPHAIRA_FIXTURES_DIR` is set and skip in public CI (unless
//! `SPHAIRA_REQUIRE_FIXTURES=1` is set). `fixed_input_h2_u_tot` uses only the public `DFT_DATA19`
//! files and runs everywhere, including public CI.

use std::path::Path;
use std::sync::Arc;

use sphaira_atomdata::{BasisSpec, GlobalTables, PaoFile, SpeciesData, VpsFile};
use sphaira_blocks::BlockMatrix;
use sphaira_comm::{AtomId, Cell, SelfComm, SpeciesId, Spin};
use sphaira_grid::{
    AtomSpheres, AtomicXcQuadrature, ConstantFields, GgaGradient, GgaGradientRule, GridPartition,
    GridSpec, HaloPlan,
    LocalPoissonSolver, OrbitalPrecision, PccOpenCore, PoissonConfig, PoissonSolver, RealField,
    SpeciesGridTables, SpherePlan, XcFunctional, ZetaClampRule, build_electron_density,
    compute_atomic_xc_correction, compute_u_h1, compute_xc_grid,
};
use sphaira_structure::{AtomPartition, FrozenSettings, OrbitalLayout, PairGraph, Structure};
use sphaira_twocenter::{
    TwoCenterTables, compute_h0, compute_pair_energy, compute_screening_factors,
};

mod common;
use common::{
    block_matrix_from_scfout_map, block_matrix_from_scfout_maps, data_dir, fixtures_root,
    read_scfout,
};

/// Acceptance gate of `shinaoka/sphaira-rs#30` (Ha).
const ENERGY_GATE: f64 = 1e-7;

/// Reads the value of an energy label such as `UH1.` from a reference `.out` file.
fn out_energy(path: &Path, label: &str) -> f64 {
    let text = std::fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
    let mut values = text.lines().filter_map(|line| {
        let mut words = line.split_whitespace();
        (words.next() == Some(label)).then(|| words.next()?.parse::<f64>().ok())?
    });
    let value = values
        .next()
        .unwrap_or_else(|| panic!("{}: no `{label}` line", path.display()));
    assert!(values.next().is_none(), "{label} appears more than once");
    value
}

/// Computed and reference grid energies of one fixture system (Ha).
struct GridEnergies {
    name: &'static str,
    u_h1: f64,
    ref_u_h1: f64,
    /// `[Uxc0, Uxc1, Uxc0 + Uxc1]`.
    u_xc: [f64; 3],
    ref_u_xc: [f64; 3],
}

impl GridEnergies {
    fn assert_u_h1(&self) {
        let diff = self.u_h1 - self.ref_u_h1;
        assert!(
            diff.abs() < ENERGY_GATE,
            "{}: UH1 diff {diff:+.3e}",
            self.name
        );
    }

    fn assert_u_xc(&self) {
        for (label, (value, reference)) in ["Uxc0", "Uxc1", "Uxc"]
            .iter()
            .zip(self.u_xc.iter().zip(&self.ref_u_xc))
        {
            let diff = value - reference;
            assert!(
                diff.abs() < ENERGY_GATE,
                "{}: {label} diff {diff:+.3e}",
                self.name
            );
        }
    }
}

fn grid_energies(
    root: &Path,
    name: &'static str,
    species: &[SpeciesData],
    species_ids: &[usize],
    cutoff_ry: f64,
    functional: XcFunctional,
) -> GridEnergies {
    let dir = root.join("#2").join(name);
    let scf = read_scfout(&dir.join(format!("{name}.scfout")));
    let n_spin = match scf.spin_p {
        0 => 1,
        1 => 2,
        other => panic!("{name}: unsupported spin_p = {other}"),
    };
    assert_eq!(scf.n_atoms, species_ids.len());
    let init_electrons = species_ids
        .iter()
        .map(|&s| [0.5 * species[s].valence_charge(); 2])
        .collect();
    let structure = Structure::new(
        scf.lattice,
        scf.positions.clone(),
        species_ids.iter().map(|&s| SpeciesId::new(s)).collect(),
        init_electrons,
    )
    .unwrap();
    let layout = Arc::new(OrbitalLayout::new(&structure, species).unwrap());
    assert_eq!(layout.counts(), scf.atom_n_orbitals.as_slice());
    let graph = Arc::new(PairGraph::from_species(&structure, species).unwrap());
    let atom_part = Arc::new(AtomPartition::new(&structure, &layout, &graph, 1).unwrap());
    let spec = Arc::new(GridSpec::from_energy_cutoff(&structure, cutoff_ry, None).unwrap());
    let gpart = Arc::new(GridPartition::new(spec.divisions(), 1).unwrap());
    let dm = if n_spin == 1 {
        block_matrix_from_scfout_map(
            &scf.dm_spin0,
            Arc::clone(&graph),
            Arc::clone(&layout),
            Arc::clone(&atom_part),
            0,
        )
    } else {
        block_matrix_from_scfout_maps(
            &[&scf.dm_spin0, scf.dm_spin1.as_ref().unwrap()],
            Arc::clone(&graph),
            Arc::clone(&layout),
            Arc::clone(&atom_part),
            0,
        )
    };
    let overlap = block_matrix_from_scfout_map(
        &scf.overlap,
        Arc::clone(&graph),
        Arc::clone(&layout),
        Arc::clone(&atom_part),
        0,
    );
    let n_dm = if n_spin == 1 {
        2.0 * dm.inner_product(&overlap, &SelfComm).unwrap()
    } else {
        dm.spin_values(Spin::new(0))
            .iter()
            .zip(dm.spin_values(Spin::new(1)))
            .zip(overlap.spin_values(Spin::new(0)))
            .map(|((&u, &d), &s)| (u + d) * s)
            .sum()
    };
    assert!(
        (n_dm - scf.n_valence_electrons).abs() < 1e-10,
        "{name}: g_s Tr(DM*S) = {n_dm}"
    );
    let tables: Vec<_> = species
        .iter()
        .map(|s| SpeciesGridTables::from_species(s).unwrap())
        .collect();
    let open_core = vec![PccOpenCore::Balanced; species.len()];

    let spheres = AtomSpheres::new(
        Arc::clone(&spec),
        &structure,
        species,
        Arc::clone(&atom_part),
        0,
        OrbitalPrecision::F32,
    )
    .unwrap();
    let plan = SpherePlan::build(&SelfComm, Arc::clone(&gpart), &spheres).unwrap();
    let density =
        build_electron_density(&SelfComm, &structure, species, &spheres, &plan, &dm).unwrap();
    let fields = ConstantFields::build(
        &SelfComm, &structure, &tables, &open_core, &spheres, &plan, n_spin, false,
    )
    .unwrap();

    // δn = n - n^a.
    let mut delta_n = fields.atomic_density.clone();
    delta_n.scale_mut(-1.0);
    add_total_density(&mut delta_n, &density);
    let mut solver = LocalPoissonSolver::new(Arc::clone(&spec), PoissonConfig::default()).unwrap();
    let hartree = solver.solve(&SelfComm, &delta_n).unwrap();
    let u_h1 = compute_u_h1(
        &SelfComm,
        &density,
        &fields.atomic_density,
        &hartree.potential,
    )
    .unwrap();

    let halo = HaloPlan::build(&SelfComm, Arc::clone(&gpart)).unwrap();
    let fit = GgaGradient::from_grid_spec(&spec, GgaGradientRule::Voronoi).unwrap();
    // Fixture comparisons select the book §4.3 asymmetric rule.
    let xc = compute_xc_grid(
        &SelfComm,
        functional,
        &density,
        &fields.pcc_density,
        Some((&halo, &fit)),
        ZetaClampRule::Reference,
    )
    .unwrap();
    let correction = compute_atomic_xc_correction(
        &SelfComm,
        &structure,
        &graph,
        &atom_part,
        &tables,
        &fields.atomic_density,
        &fields.pcc_density,
        AtomicXcQuadrature::default(),
    )
    .unwrap();
    let u_xc = xc.grid_energy.with_correction(Some(&correction));

    let out = dir.join(format!("{name}.out"));
    let ref_u_h1 = out_energy(&out, "UH1.");
    let ref_u_xc0 = out_energy(&out, "Uxc0.");
    let ref_u_xc1 = out_energy(&out, "Uxc1.");
    let n_electrons = 2.0 * density.integral(&SelfComm, Spin::new(0)).unwrap();
    eprintln!(
        "{name} [F32] divs={:?}: N_e_grid - N_e = {:+.3e}",
        spec.divisions(),
        n_electrons - scf.n_valence_electrons
    );
    eprintln!(
        "{name} UH1  = {u_h1:.12} ref {ref_u_h1:.12} diff {:+.3e}",
        u_h1 - ref_u_h1
    );
    eprintln!(
        "{name} Uxc0 = {:.12} ref {ref_u_xc0:.12} diff {:+.3e}",
        u_xc.u_xc0,
        u_xc.u_xc0 - ref_u_xc0
    );
    eprintln!(
        "{name} Uxc1 = {:.12} ref {ref_u_xc1:.12} diff {:+.3e}",
        u_xc.u_xc1,
        u_xc.u_xc1 - ref_u_xc1
    );
    eprintln!(
        "{name} Uxc  = {:.12} ref {:.12} diff {:+.3e} (grid {:.12}, dE_xc0 {:+.6e})",
        u_xc.total,
        ref_u_xc0 + ref_u_xc1,
        u_xc.total - (ref_u_xc0 + ref_u_xc1),
        xc.grid_energy.total,
        correction.delta_e_xc0
    );

    GridEnergies {
        name,
        u_h1,
        ref_u_h1,
        u_xc: [u_xc.u_xc0, u_xc.u_xc1, u_xc.total],
        ref_u_xc: [ref_u_xc0, ref_u_xc1, ref_u_xc0 + ref_u_xc1],
    }
}

fn species(basis: &str, vps: &Path) -> SpeciesData {
    let data = data_dir();
    let pao = format!("PAO/{}.pao", basis.split('-').next().unwrap());
    SpeciesData::new(
        BasisSpec::parse(basis, false).unwrap(),
        PaoFile::read(data.join(pao)).unwrap(),
        VpsFile::read(vps).unwrap(),
    )
    .unwrap()
}

fn h2() -> Option<GridEnergies> {
    let root = fixtures_root()?;
    let h = species("H5.0-s1", &data_dir().join("VPS/H_PBE19.vps"));
    Some(grid_energies(
        &root,
        "H2",
        &[h],
        &[0, 0],
        100.0,
        XcFunctional::GgaPbe,
    ))
}

fn methane() -> Option<GridEnergies> {
    let root = fixtures_root()?;
    let c = species("C5.0-s1p1", &data_dir().join("VPS/C_PBE19.vps"));
    let h = species("H5.0-s1", &data_dir().join("VPS/H_PBE19.vps"));
    Some(grid_energies(
        &root,
        "Methane",
        &[c, h],
        &[0, 1, 1, 1, 1],
        120.0,
        XcFunctional::GgaPbe,
    ))
}

fn ndia2() -> Option<GridEnergies> {
    let root = fixtures_root()?;
    // `C_CA19` is not among the files of this repository; the fixtures ship it.
    let c = species("C5.0-s1p1", &root.join("DFT_DATA19/VPS/C_CA19.vps"));
    Some(grid_energies(
        &root,
        "Ndia2",
        &[c],
        &[0, 0],
        100.0,
        XcFunctional::LdaCaPz,
    ))
}

/// Runs `check` on the system, or reports the skip when the fixtures are absent.
fn with_fixture(system: fn() -> Option<GridEnergies>, check: impl FnOnce(&GridEnergies)) {
    match system() {
        Some(energies) => check(&energies),
        None => eprintln!("skipping (fixture directory not present)"),
    }
}

#[test]
fn fixture_h2_u_h1_and_u_xc() {
    with_fixture(h2, |e| {
        e.assert_u_h1();
        e.assert_u_xc();
    });
}

#[test]
fn fixture_methane_u_h1() {
    with_fixture(methane, GridEnergies::assert_u_h1);
}

#[test]
fn fixture_methane_u_xc() {
    with_fixture(methane, GridEnergies::assert_u_xc);
}

#[test]
fn fixture_ndia2_u_h1() {
    with_fixture(ndia2, GridEnergies::assert_u_h1);
}

#[test]
fn fixture_ndia2_u_xc() {
    with_fixture(ndia2, GridEnergies::assert_u_xc);
}

fn cr2() -> Option<GridEnergies> {
    let root = fixtures_root()?;
    let cr = fixture_species(&root, "Cr8.0-s2p1d1", "Cr_CA19");
    Some(grid_energies(
        &root,
        "Cr2",
        &[cr],
        &[0, 0],
        180.0,
        XcFunctional::LsdaCaPz,
    ))
}

fn mol_mno() -> Option<GridEnergies> {
    let root = fixtures_root()?;
    let mn = fixture_species(&root, "Mn8.0-s2p2d2", "Mn_PBE19");
    let o = fixture_species(&root, "O5.0-s2p2d1", "O_PBE19");
    Some(grid_energies(
        &root,
        "Mol_MnO",
        &[mn, o],
        &[0, 1],
        150.0,
        XcFunctional::GgaPbe,
    ))
}

fn hmn() -> Option<GridEnergies> {
    let root = fixtures_root()?;
    let mn = fixture_species(&root, "Mn8.0-s2p1d1f1", "Mn_PBE19");
    let h = fixture_species(&root, "H5.0-s1", "H_PBE19");
    Some(grid_energies(
        &root,
        "HMn",
        &[mn, h],
        &[0, 1],
        230.0,
        XcFunctional::GgaPbe,
    ))
}

#[test]
fn fixture_cr2_u_h1_and_u_xc() {
    with_fixture(cr2, |e| {
        e.assert_u_h1();
        e.assert_u_xc();
    });
}

#[test]
fn fixture_mol_mno_u_h1_and_u_xc() {
    with_fixture(mol_mno, |e| {
        e.assert_u_h1();
        e.assert_u_xc();
    });
}

#[test]
fn fixture_hmn_u_h1_and_u_xc() {
    with_fixture(hmn, |e| {
        e.assert_u_h1();
        e.assert_u_xc();
    });
}

/// All non-zero energy components entering `Utot` for unpolarized or collinear, zero-field systems
/// (`energy-force.md`, "Output energy components"):
/// `Utot = Ukin + UH0 + UH1 + Una + Unl + Uxc0 + Uxc1 + Ucore`.
#[derive(Clone, Copy, Debug)]
struct EnergyComponents {
    u_kin: f64,
    u_h0: f64,
    u_h1: f64,
    u_na: f64,
    u_nl: f64,
    u_xc0: f64,
    u_xc1: f64,
    u_core: f64,
    u_tot: f64,
}

impl EnergyComponents {
    fn from_out(path: &Path) -> Self {
        Self {
            u_kin: out_energy(path, "Ukin."),
            u_h0: out_energy(path, "UH0."),
            u_h1: out_energy(path, "UH1."),
            u_na: out_energy(path, "Una."),
            u_nl: out_energy(path, "Unl."),
            u_xc0: out_energy(path, "Uxc0."),
            u_xc1: out_energy(path, "Uxc1."),
            u_core: out_energy(path, "Ucore."),
            u_tot: out_energy(path, "Utot."),
        }
    }

    fn format_breakdown(&self, reference: &Self) -> String {
        let rows = [
            ("Ukin ", self.u_kin, reference.u_kin),
            ("UH0  ", self.u_h0, reference.u_h0),
            ("UH1  ", self.u_h1, reference.u_h1),
            ("Una  ", self.u_na, reference.u_na),
            ("Unl  ", self.u_nl, reference.u_nl),
            ("Uxc0 ", self.u_xc0, reference.u_xc0),
            ("Uxc1 ", self.u_xc1, reference.u_xc1),
            (
                "Uxc  ",
                self.u_xc0 + self.u_xc1,
                reference.u_xc0 + reference.u_xc1,
            ),
            ("Ucore", self.u_core, reference.u_core),
            ("Utot ", self.u_tot, reference.u_tot),
        ];
        let mut out = String::new();
        for (label, got, expected) in rows {
            out.push_str(&format!(
                "  {label}: got={got:+.12} ref={expected:+.12} diff={:+.3e}\n",
                got - expected
            ));
        }
        out
    }

    fn assert_within_gate(&self, name: &str, reference: &Self) {
        let breakdown = self.format_breakdown(reference);
        eprintln!("{name} total-energy breakdown (Ha):\n{breakdown}");
        let terms = [
            ("Ukin", self.u_kin, reference.u_kin),
            ("UH0", self.u_h0, reference.u_h0),
            ("UH1", self.u_h1, reference.u_h1),
            ("Una", self.u_na, reference.u_na),
            ("Unl", self.u_nl, reference.u_nl),
            ("Uxc0", self.u_xc0, reference.u_xc0),
            ("Uxc1", self.u_xc1, reference.u_xc1),
            (
                "Uxc",
                self.u_xc0 + self.u_xc1,
                reference.u_xc0 + reference.u_xc1,
            ),
            ("Ucore", self.u_core, reference.u_core),
            ("Utot", self.u_tot, reference.u_tot),
        ];
        for (label, got, expected) in terms {
            let diff = got - expected;
            assert!(
                diff.abs() < ENERGY_GATE,
                "{name}: {label} diff {diff:+.3e} exceeds {ENERGY_GATE:.1e} Ha\n{breakdown}"
            );
        }
    }
}

/// `g_s Σ_σ Tr(ρ^σ X)` for a spin-independent `x` (`energy-force.md`, "Terms evaluated as matrix
/// traces").
fn spin_trace(dm: &BlockMatrix<f64>, x: &BlockMatrix<f64>) -> f64 {
    let g_s = if dm.n_spin() == 1 { 2.0 } else { 1.0 };
    let x = x.spin_values(Spin::new(0));
    (0..dm.n_spin())
        .map(|s| {
            let rho = dm.spin_values(Spin::new(s));
            assert_eq!(rho.len(), x.len());
            g_s * rho.iter().zip(x).map(|(&a, &b)| a * b).sum::<f64>()
        })
        .sum()
}

/// Adds the total density (`2 n_0` for one spin channel, `n_↑ + n_↓` for two) to `total`.
fn add_total_density(total: &mut RealField, density: &RealField) {
    let g_s = if density.n_spin() == 1 { 2.0 } else { 1.0 };
    let total = total.spin_slice_mut(Spin::new(0));
    for s in 0..density.n_spin() {
        for (t, &n) in total.iter_mut().zip(density.spin_slice(Spin::new(s))) {
            *t += g_s * n;
        }
    }
}

struct FixedEnergyInput<'a> {
    structure: &'a Structure,
    species: &'a [SpeciesData],
    graph: Arc<PairGraph>,
    layout: Arc<OrbitalLayout>,
    atom_part: Arc<AtomPartition>,
    dm: &'a BlockMatrix<f64>,
}

/// Evaluates all terms of `Utot` from a fixed structure, species tables, and density matrix with one
/// (unpolarized, `g_s = 2`) or two (collinear, `g_s = 1`) spin channels (`energy-force.md`,
/// "Output energy components").
fn compute_total_energy(
    input: &FixedEnergyInput<'_>,
    cutoff_ry: f64,
    functional: XcFunctional,
    precision: OrbitalPrecision,
    gga_gradient: GgaGradientRule,
) -> EnergyComponents {
    let global = GlobalTables::new(input.species);
    let tc_tables = TwoCenterTables::build(input.species, &global).unwrap();
    let h0 = compute_h0(
        input.structure,
        Arc::clone(&input.graph),
        Arc::clone(&input.layout),
        Arc::clone(&input.atom_part),
        0,
        1,
        &tc_tables,
    )
    .unwrap();
    let n_spin = input.dm.n_spin();
    let trace = |x: &BlockMatrix<f64>| spin_trace(input.dm, x);
    let u_kin = trace(&h0.kinetic);
    let u_nl = trace(&h0.v_nl);
    let u_na = trace(&h0.v_na);

    let s_ij = compute_screening_factors(&tc_tables.electrostatics).unwrap();
    let frozen = FrozenSettings::new(None, None, input.species.len(), Some(s_ij)).unwrap();
    let pe = compute_pair_energy(
        input.structure,
        &input.graph,
        &input.atom_part,
        &tc_tables.electrostatics,
        &frozen,
        &SelfComm,
    )
    .unwrap();

    let spec = Arc::new(GridSpec::from_energy_cutoff(input.structure, cutoff_ry, None).unwrap());
    let gpart = Arc::new(GridPartition::new(spec.divisions(), 1).unwrap());
    let grid_tables: Vec<_> = input
        .species
        .iter()
        .map(|s| SpeciesGridTables::from_species(s).unwrap())
        .collect();
    let open_core = vec![PccOpenCore::Balanced; input.species.len()];
    let spheres = AtomSpheres::new(
        Arc::clone(&spec),
        input.structure,
        input.species,
        Arc::clone(&input.atom_part),
        0,
        precision,
    )
    .unwrap();
    let plan = SpherePlan::build(&SelfComm, Arc::clone(&gpart), &spheres).unwrap();
    let density = build_electron_density(
        &SelfComm,
        input.structure,
        input.species,
        &spheres,
        &plan,
        input.dm,
    )
    .unwrap();
    let fields = ConstantFields::build(
        &SelfComm,
        input.structure,
        &grid_tables,
        &open_core,
        &spheres,
        &plan,
        n_spin,
        false,
    )
    .unwrap();

    let mut delta_n = fields.atomic_density.clone();
    delta_n.scale_mut(-1.0);
    add_total_density(&mut delta_n, &density);
    let mut solver = LocalPoissonSolver::new(Arc::clone(&spec), PoissonConfig::default()).unwrap();
    let hartree = solver.solve(&SelfComm, &delta_n).unwrap();
    let u_h1 = compute_u_h1(
        &SelfComm,
        &density,
        &fields.atomic_density,
        &hartree.potential,
    )
    .unwrap();

    let halo = HaloPlan::build(&SelfComm, Arc::clone(&gpart)).unwrap();
    let fit = GgaGradient::from_grid_spec(&spec, gga_gradient).unwrap();
    // Fixture comparisons select the book §4.3 asymmetric rule.
    let xc = compute_xc_grid(
        &SelfComm,
        functional,
        &density,
        &fields.pcc_density,
        Some((&halo, &fit)),
        ZetaClampRule::Reference,
    )
    .unwrap();
    let correction = compute_atomic_xc_correction(
        &SelfComm,
        input.structure,
        &input.graph,
        &input.atom_part,
        &grid_tables,
        &fields.atomic_density,
        &fields.pcc_density,
        AtomicXcQuadrature::default(),
    )
    .unwrap();
    let u_xc = xc.grid_energy.with_correction(Some(&correction));

    EnergyComponents {
        u_kin,
        u_h0: pe.u_h0,
        u_h1,
        u_na,
        u_nl,
        u_xc0: u_xc.u_xc0,
        u_xc1: u_xc.u_xc1,
        u_core: pe.u_core,
        u_tot: u_kin + pe.u_h0 + u_h1 + u_na + u_nl + u_xc.u_xc0 + u_xc.u_xc1 + pe.u_core,
    }
}

fn assert_fixture_u_tot(
    name: &'static str,
    species: &[SpeciesData],
    species_ids: &[usize],
    cutoff_ry: f64,
    functional: XcFunctional,
    gga_gradient: GgaGradientRule,
    pinned_ref_u_tot: f64,
) {
    let Some(root) = fixtures_root() else {
        eprintln!("skipping {name} Utot (fixture directory not present)");
        return;
    };
    let dir = root.join("#2").join(name);
    let scf = read_scfout(&dir.join(format!("{name}.scfout")));
    assert_eq!(scf.n_atoms, species_ids.len());
    let init_electrons = species_ids
        .iter()
        .map(|&s| [0.5 * species[s].valence_charge(); 2])
        .collect();
    let structure = Structure::new(
        scf.lattice,
        scf.positions.clone(),
        species_ids.iter().map(|&s| SpeciesId::new(s)).collect(),
        init_electrons,
    )
    .unwrap();
    let layout = Arc::new(OrbitalLayout::new(&structure, species).unwrap());
    assert_eq!(layout.counts(), scf.atom_n_orbitals.as_slice());
    let graph = Arc::new(PairGraph::from_species(&structure, species).unwrap());
    let atom_part = Arc::new(AtomPartition::new(&structure, &layout, &graph, 1).unwrap());
    let maps: Vec<_> = match scf.spin_p {
        0 => vec![&scf.dm_spin0],
        1 => vec![&scf.dm_spin0, scf.dm_spin1.as_ref().unwrap()],
        other => panic!("{name}: unsupported spin_p = {other}"),
    };
    let dm = block_matrix_from_scfout_maps(
        &maps,
        Arc::clone(&graph),
        Arc::clone(&layout),
        Arc::clone(&atom_part),
        0,
    );

    let input = FixedEnergyInput {
        structure: &structure,
        species,
        graph,
        layout,
        atom_part,
        dm: &dm,
    };
    let computed = compute_total_energy(
        &input,
        cutoff_ry,
        functional,
        OrbitalPrecision::F32,
        gga_gradient,
    );
    let reference = EnergyComponents::from_out(&dir.join(format!("{name}.out")));
    assert_eq!(
        reference.u_tot, pinned_ref_u_tot,
        "{name}: .out Utot changed from pinned fixture value"
    );
    computed.assert_within_gate(name, &reference);
}

#[test]
fn fixture_h2_u_tot() {
    let h = species("H5.0-s1", &data_dir().join("VPS/H_PBE19.vps"));
    assert_fixture_u_tot(
        "H2",
        &[h],
        &[0, 0],
        100.0,
        XcFunctional::GgaPbe,
        GgaGradientRule::Voronoi,
        -1.115_639_676_461,
    );
}

#[test]
fn fixture_methane_u_tot() {
    let c = species("C5.0-s1p1", &data_dir().join("VPS/C_PBE19.vps"));
    let h = species("H5.0-s1", &data_dir().join("VPS/H_PBE19.vps"));
    assert_fixture_u_tot(
        "Methane",
        &[c, h],
        &[0, 1, 1, 1, 1],
        120.0,
        XcFunctional::GgaPbe,
        GgaGradientRule::Voronoi,
        -8.033_540_953_067,
    );
}

#[test]
fn fixture_ndia2_u_tot() {
    let Some(root) = fixtures_root() else {
        eprintln!("skipping Ndia2 Utot (fixture directory not present)");
        return;
    };
    let c = species("C5.0-s1p1", &root.join("DFT_DATA19/VPS/C_CA19.vps"));
    assert_fixture_u_tot(
        "Ndia2",
        &[c],
        &[0, 0],
        100.0,
        XcFunctional::LdaCaPz,
        GgaGradientRule::Voronoi,
        -11.571_668_609_584,
    );
}

fn fixture_species(root: &Path, basis: &str, vps_name: &str) -> SpeciesData {
    let data = root.join("DFT_DATA19");
    let pao = format!("PAO/{}.pao", basis.split('-').next().unwrap());
    SpeciesData::new(
        BasisSpec::parse(basis, false).unwrap(),
        PaoFile::read(data.join(pao)).unwrap(),
        VpsFile::read(data.join(format!("VPS/{vps_name}.vps"))).unwrap(),
    )
    .unwrap()
}

#[test]
fn fixture_h2o_u_tot() {
    let Some(root) = fixtures_root() else {
        eprintln!("skipping H2O Utot (fixture directory not present)");
        return;
    };
    let o = fixture_species(&root, "O6.0-s1p1", "O_CA19");
    let h = fixture_species(&root, "H6.0-s1p1", "H_CA19");
    assert_fixture_u_tot(
        "H2O",
        &[o, h],
        &[0, 1, 1],
        150.0,
        XcFunctional::LdaCaPz,
        GgaGradientRule::Voronoi,
        -17.334_876_933_494,
    );
}

#[test]
fn fixture_benzene_u_tot() {
    let Some(root) = fixtures_root() else {
        eprintln!("skipping Benzene Utot (fixture directory not present)");
        return;
    };
    let c = fixture_species(&root, "C5.0-s1p1", "C_CA19");
    let h = fixture_species(&root, "H5.0-s1", "H_CA19");
    assert_fixture_u_tot(
        "Benzene",
        &[c, h],
        &[0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1],
        200.0,
        XcFunctional::LdaCaPz,
        GgaGradientRule::Voronoi,
        -37.747_156_404_157,
    );
}

#[test]
fn fixture_gaas_u_tot() {
    let Some(root) = fixtures_root() else {
        eprintln!("skipping GaAs Utot (fixture directory not present)");
        return;
    };
    let ga = fixture_species(&root, "Ga7.0-s2p2d1", "Ga_PBE19");
    let as_sp = fixture_species(&root, "As7.0-s2p2d1", "As_PBE19");
    assert_fixture_u_tot(
        "GaAs",
        &[ga, as_sp],
        &[0, 1],
        150.0,
        XcFunctional::GgaPbe,
        GgaGradientRule::Fit27,
        -182.929_103_483_038,
    );
}

// Collinear spin (`shinaoka/sphaira-rs#8`): every term from the reference's own `ρ^↑`, `ρ^↓`.

#[test]
fn fixture_cr2_fixed_dm_u_tot() {
    let Some(root) = fixtures_root() else {
        eprintln!("skipping Cr2 Utot (fixture directory not present)");
        return;
    };
    let cr = fixture_species(&root, "Cr8.0-s2p1d1", "Cr_CA19");
    assert_fixture_u_tot(
        "Cr2",
        &[cr],
        &[0, 0],
        180.0,
        XcFunctional::LsdaCaPz,
        GgaGradientRule::Voronoi,
        -174.561_130_639_915,
    );
}

#[test]
fn fixture_mol_mno_fixed_dm_u_tot() {
    let Some(root) = fixtures_root() else {
        eprintln!("skipping Mol_MnO Utot (fixture directory not present)");
        return;
    };
    let mn = fixture_species(&root, "Mn8.0-s2p2d2", "Mn_PBE19");
    let o = fixture_species(&root, "O5.0-s2p2d1", "O_PBE19");
    assert_fixture_u_tot(
        "Mol_MnO",
        &[mn, o],
        &[0, 1],
        150.0,
        XcFunctional::GgaPbe,
        GgaGradientRule::Voronoi,
        -121.101_364_665_546,
    );
}

#[test]
fn fixture_hmn_fixed_dm_u_tot() {
    let Some(root) = fixtures_root() else {
        eprintln!("skipping HMn Utot (fixture directory not present)");
        return;
    };
    let mn = fixture_species(&root, "Mn8.0-s2p1d1f1", "Mn_PBE19");
    let h = fixture_species(&root, "H5.0-s1", "H_PBE19");
    assert_fixture_u_tot(
        "HMn",
        &[mn, h],
        &[0, 1],
        230.0,
        XcFunctional::GgaPbe,
        GgaGradientRule::Voronoi,
        -105.382_856_447_558,
    );
}

/// Fixed-input `Utot` test for H2 using only the public `data/DFT_DATA19` files, so public CI
/// exercises the full total-energy assembly without requiring the private fixtures checkout.
///
/// With a minimal single-s basis (`H5.0-s1`) and inversion symmetry, the doubly-occupied bonding
/// orbital determines the spin-0 density matrix uniquely from the overlap `S_{01}`:
/// `rho_{IJ} = 1 / (2 (1 + S_{01}))`.
#[test]
fn fixed_input_h2_u_tot() {
    const BOHR_TO_ANG: f64 = 0.529_177_249;
    let ang = |x: f64| x / BOHR_TO_ANG;
    let h = species("H5.0-s1", &data_dir().join("VPS/H_PBE19.vps"));
    let species = [h];
    let cell_len = ang(10.0);
    let structure = Structure::new(
        [
            [cell_len, 0.0, 0.0],
            [0.0, cell_len, 0.0],
            [0.0, 0.0, cell_len],
        ],
        vec![[0.0, 0.0, 0.0], [ang(0.4), ang(0.3), ang(-0.5)]],
        vec![SpeciesId::new(0), SpeciesId::new(0)],
        vec![[0.5, 0.5], [0.5, 0.5]],
    )
    .unwrap();
    let layout = Arc::new(OrbitalLayout::new(&structure, &species).unwrap());
    let graph = Arc::new(PairGraph::from_species(&structure, &species).unwrap());
    let atom_part = Arc::new(AtomPartition::new(&structure, &layout, &graph, 1).unwrap());

    let global = GlobalTables::new(&species);
    let tc_tables = TwoCenterTables::build(&species, &global).unwrap();
    let h0 = compute_h0(
        &structure,
        Arc::clone(&graph),
        Arc::clone(&layout),
        Arc::clone(&atom_part),
        0,
        1,
        &tc_tables,
    )
    .unwrap();
    let p01 = graph
        .find_pair(AtomId::new(0), AtomId::new(1), Cell::new([0, 0, 0]))
        .unwrap();
    let s01 = h0.overlap.block(Spin::new(0), p01).unwrap()[0];
    let rho_val = 1.0 / (2.0 * (1.0 + s01));
    let mut dm = BlockMatrix::<f64>::zeros(
        Arc::clone(&graph),
        Arc::clone(&layout),
        Arc::clone(&atom_part),
        0,
        1,
    )
    .unwrap();
    for li in 0..dm.n_local_pairs() {
        dm.local_block_mut(Spin::new(0), li).fill(rho_val);
    }

    let input = FixedEnergyInput {
        structure: &structure,
        species: &species,
        graph,
        layout,
        atom_part,
        dm: &dm,
    };
    let computed = compute_total_energy(
        &input,
        100.0,
        XcFunctional::GgaPbe,
        OrbitalPrecision::F32,
        GgaGradientRule::Voronoi,
    );
    let reference = EnergyComponents {
        u_kin: 0.867_294_836_322,
        u_h0: -1.126_625_449_090,
        u_h1: 0.002_131_083_521,
        u_na: -1.143_874_576_146,
        u_nl: 0.153_174_653_961,
        u_xc0: -0.308_054_933_731,
        u_xc1: -0.308_054_933_731,
        u_core: 0.748_369_642_435,
        u_tot: -1.115_639_676_461,
    };
    computed.assert_within_gate("H2 (fixed-input)", &reference);
}

/// Regression test for `shinaoka/sphaira-rs#46`: fixed-density-matrix `Una` for `Methane_VNA_off`
/// evaluated on the real-space grid (`scf.ProExpn.VNA off`, `neutral-atom.md` §1.3, §1.5, §5)
/// agrees with the reference output within `1e-7` Ha in both `f64` and `f32` orbital precision.
#[test]
fn fixture_methane_vna_off_fixed_dm_u_na() {
    let Some(root) = fixtures_root() else {
        eprintln!("skipping Methane_VNA_off Una (fixture directory not present)");
        return;
    };
    let dir = root.join("#2").join("Methane_VNA_off");
    let scf = read_scfout(&dir.join("Methane_VNA_off.scfout"));
    assert_eq!(scf.spin_p, 0);
    let c = species("C5.0-s1p1", &data_dir().join("VPS/C_PBE19.vps"));
    let h = species("H5.0-s1", &data_dir().join("VPS/H_PBE19.vps"));
    let species = [c, h];
    let species_ids = [0usize, 1, 1, 1, 1];
    let init_electrons = species_ids
        .iter()
        .map(|&s| [0.5 * species[s].valence_charge(); 2])
        .collect();
    let structure = Structure::new(
        scf.lattice,
        scf.positions.clone(),
        species_ids.iter().map(|&s| SpeciesId::new(s)).collect(),
        init_electrons,
    )
    .unwrap();
    let layout = Arc::new(OrbitalLayout::new(&structure, &species).unwrap());
    let graph = Arc::new(PairGraph::from_species(&structure, &species).unwrap());
    let atom_part = Arc::new(AtomPartition::new(&structure, &layout, &graph, 1).unwrap());
    let dm = block_matrix_from_scfout_map(
        &scf.dm_spin0,
        Arc::clone(&graph),
        Arc::clone(&layout),
        Arc::clone(&atom_part),
        0,
    );
    let spec = Arc::new(GridSpec::from_energy_cutoff(&structure, 120.0, None).unwrap());
    let gpart = Arc::new(GridPartition::new(spec.divisions(), 1).unwrap());
    let grid_tables: Vec<SpeciesGridTables> = species
        .iter()
        .map(|s| SpeciesGridTables::from_species(s).unwrap())
        .collect();
    let open_core = vec![PccOpenCore::Balanced; species.len()];
    let ref_u_na = out_energy(&dir.join("Methane_VNA_off.out"), "Una.");

    for precision in [OrbitalPrecision::F64, OrbitalPrecision::F32] {
        let spheres = AtomSpheres::new(
            Arc::clone(&spec),
            &structure,
            &species,
            Arc::clone(&atom_part),
            0,
            precision,
        )
        .unwrap();
        let plan = SpherePlan::build(&SelfComm, Arc::clone(&gpart), &spheres).unwrap();
        let fields = ConstantFields::build(
            &SelfComm,
            &structure,
            &grid_tables,
            &open_core,
            &spheres,
            &plan,
            1,
            true,
        )
        .unwrap();
        let n_half =
            build_electron_density(&SelfComm, &structure, &species, &spheres, &plan, &dm).unwrap();
        let v_na = fields.v_na.as_ref().unwrap();
        let dv = spec.voxel_volume();
        let u_na: f64 = n_half
            .spin_slice(Spin::new(0))
            .iter()
            .zip(v_na.spin_slice(Spin::new(0)))
            .map(|(&n, &v)| 2.0 * n * v)
            .sum::<f64>()
            * dv;
        let diff = u_na - ref_u_na;
        eprintln!("Methane_VNA_off fixed-DM Una ({precision:?}) diff = {diff:+.3e} Ha");
        assert!(
            diff.abs() < ENERGY_GATE,
            "Methane_VNA_off ({precision:?}): Una diff {diff:+.3e} >= {ENERGY_GATE:.0e}"
        );
    }
}
