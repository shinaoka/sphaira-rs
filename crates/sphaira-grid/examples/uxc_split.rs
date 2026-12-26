//! Diagnostic for `shinaoka/sphaira-rs#69`: splits `Uxc` of H2, methane and Ndia2 into the grid
//! part and the atom-centred quadrature part (`grid-poisson-xc.md` §4.7) and varies, one at a
//! time, how the partial core density enters and how the radial points are placed.
//!
//! It only prints numbers; the `1e-7` Ha gate is in `tests/grid_energies.rs`.
//!
//! ```text
//! SPHAIRA_FIXTURES_DIR=/path/to/fixtures SPHAIRA_REQUIRE_FIXTURES=1 \
//!   cargo run --release -p sphaira-grid --example uxc_split
//! ```

use std::path::Path;
use std::sync::Arc;

use sphaira_atomdata::{
    AtomicElectrostatics, InnerBehavior, Interpolation, RadialTable, SpeciesData,
};
use sphaira_comm::{AtomId, Cell, SelfComm, SpeciesId};
use sphaira_grid::{
    AtomSpheres, AtomicXcQuadrature, ConstantFields, GradFit27, GridPartition, GridSpec, HaloPlan,
    LebedevRule, OrbitalPrecision, PccOpenCore, SpeciesGridTables, SpherePlan, XcFunctional,
    build_electron_density, compute_atomic_xc_grid_term, compute_atomic_xc_quadrature_term,
    compute_xc_grid, eval_lda_ca_pz,
};
use sphaira_structure::{AtomPartition, OrbitalLayout, PairGraph, Structure};

#[allow(dead_code)]
#[path = "../tests/common/mod.rs"]
mod common;
use common::{block_matrix_from_scfout_map, data_dir, fixtures_root, read_scfout};

/// Which table the partial core density is read from.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Pcc {
    /// VPS table evaluated on the PAO grid, then interpolated in `ln r` (book rule 2).
    OnPao,
    /// VPS table interpolated in `ln r` (book rule 1).
    VpsLnR,
    /// VPS table interpolated in `r` (the code before `e034804`).
    VpsR,
    /// No partial core.
    Absent,
}

/// Placement of the radial points on `[0, r_c]`.
#[derive(Clone, Copy, Debug)]
enum Radial {
    /// Gauss–Legendre in `r` on `[0, r_c]` (the book).
    GaussR,
    /// Gauss–Legendre in `r` on `[r_min, r_c]`, `r_min` the first PAO grid point.
    GaussRFromFirstKnot,
    /// Gauss–Legendre in `sqrt(r)`.
    GaussSqrtR,
    /// Gauss–Legendre in `ln r` on `[r_min, r_c]`.
    GaussLnR,
    /// Trapezoidal rule in `r`, both ends included.
    Trapezoid,
}

struct SpeciesTables {
    r_c: f64,
    r_min: f64,
    density: RadialTable,
    on_pao: Option<RadialTable>,
    vps_ln_r: Option<RadialTable>,
    vps_r: Option<RadialTable>,
}

impl SpeciesTables {
    fn new(species: &SpeciesData) -> Self {
        let r_c = species.cutoff_radius();
        let electro = AtomicElectrostatics::build(species).unwrap();
        let density = electro.renorm_density.unwrap().with_cutoff(r_c);
        let vps = species.vps().pcc_density.clone();
        let ln_r = vps
            .clone()
            .map(|t| t.with_interpolation(Interpolation::CubicInLnR));
        let on_pao = ln_r.as_ref().map(|t| {
            let grid = *density.grid();
            let values = (0..grid.len()).map(|i| t.eval(grid.r(i))).collect();
            RadialTable::new(grid, values, InnerBehavior::EvenQuadratic)
                .unwrap()
                .with_interpolation(Interpolation::CubicInLnR)
                .with_cutoff(r_c)
        });
        Self {
            r_c,
            r_min: density.grid().r_min(),
            density,
            on_pao,
            vps_ln_r: ln_r.map(|t| t.with_cutoff(r_c)),
            vps_r: vps.map(|t| t.with_cutoff(r_c)),
        }
    }

    fn pcc_table(&self, pcc: Pcc) -> Option<&RadialTable> {
        match pcc {
            Pcc::OnPao => self.on_pao.as_ref(),
            Pcc::VpsLnR => self.vps_ln_r.as_ref(),
            Pcc::VpsR => self.vps_r.as_ref(),
            Pcc::Absent => None,
        }
    }

    fn n_hat(&self, pcc: Pcc, r: f64) -> f64 {
        self.density.eval(r) + self.pcc_table(pcc).map_or(0.0, |t| t.eval(r))
    }

    fn radial_points(&self, rule: Radial, n: usize) -> Vec<(f64, f64)> {
        let gauss = |a: f64, b: f64| -> Vec<(f64, f64)> {
            let gl = tsci_specials::roots_legendre(n).unwrap();
            let h = 0.5 * (b - a);
            gl.nodes()
                .iter()
                .zip(gl.weights())
                .map(|(&t, &w)| (a + h * (1.0 + t), h * w))
                .collect()
        };
        match rule {
            Radial::GaussR => gauss(0.0, self.r_c),
            Radial::GaussRFromFirstKnot => gauss(self.r_min, self.r_c),
            Radial::GaussSqrtR => gauss(0.0, self.r_c.sqrt())
                .into_iter()
                .map(|(s, w)| (s * s, 2.0 * s * w))
                .collect(),
            Radial::GaussLnR => gauss(self.r_min.ln(), self.r_c.ln())
                .into_iter()
                .map(|(x, w)| (x.exp(), x.exp() * w))
                .collect(),
            Radial::Trapezoid => {
                let h = self.r_c / (n - 1) as f64;
                (0..n)
                    .map(|i| {
                        let end = i == 0 || i == n - 1;
                        (h * i as f64, if end { 0.5 * h } else { h })
                    })
                    .collect()
            }
        }
    }
}

/// One evaluation of the atom-centred term.
#[derive(Clone, Copy)]
struct Setup {
    weight: Pcc,
    inside: Pcc,
    radial: Radial,
    n_radial: usize,
    n_lebedev: usize,
}

const BOOK: Setup = Setup {
    weight: Pcc::OnPao,
    inside: Pcc::OnPao,
    radial: Radial::GaussR,
    n_radial: 150,
    n_lebedev: 590,
};

/// `E_xc^(0)` split by atom (Ha).
fn quadrature(structure: &Structure, tables: &[SpeciesTables], setup: Setup) -> Vec<f64> {
    let cutoffs: Vec<_> = structure
        .species_ids()
        .iter()
        .map(|s| tables[s.index()].r_c)
        .collect();
    let graph = PairGraph::from_atom_cutoffs(structure, &cutoffs).unwrap();
    let leb = LebedevRule::new(setup.n_lebedev).unwrap();
    let home = Cell::new([0, 0, 0]);
    (0..structure.n_atoms())
        .map(|i| {
            let atom = AtomId::new(i);
            let table = &tables[structure.species(atom).index()];
            let neighbors: Vec<_> = graph
                .row_pairs(atom)
                .filter(|&p| graph.pair_col(p) != atom || graph.pair_cell(p) != home)
                .map(|p| {
                    let other = graph.pair_col(p);
                    let tau = structure.displacement(atom, other, graph.pair_cell(p));
                    (tau, &tables[structure.species(other).index()])
                })
                .collect();
            let mut energy = 0.0;
            for (r, w_r) in table.radial_points(setup.radial, setup.n_radial) {
                let own = table.n_hat(setup.inside, r);
                let mut shell = 0.0;
                for (u, w) in leb.points().iter().zip(leb.weights()) {
                    let mut n = own;
                    for (tau, other) in &neighbors {
                        let d2: f64 = (0..3).map(|k| (r * u[k] - tau[k]).powi(2)).sum();
                        if d2 < other.r_c * other.r_c {
                            n += other.n_hat(setup.inside, d2.sqrt());
                        }
                    }
                    shell += w * eval_lda_ca_pz(n).eps_xc;
                }
                energy += w_r * r * r * table.n_hat(setup.weight, r) * shell;
            }
            energy
        })
        .collect()
}

struct System {
    name: &'static str,
    species: Vec<SpeciesData>,
    symbols: Vec<&'static str>,
    species_ids: Vec<usize>,
    cutoff_ry: f64,
    functional: XcFunctional,
}

fn out_energy(path: &Path, label: &str) -> f64 {
    let text = std::fs::read_to_string(path).unwrap();
    text.lines()
        .find_map(|line| {
            let mut words = line.split_whitespace();
            (words.next() == Some(label)).then(|| words.next()?.parse().ok())?
        })
        .unwrap()
}

fn report(root: &Path, system: &System) -> String {
    let name = system.name;
    let dir = root.join("#2").join(name);
    let scf = read_scfout(&dir.join(format!("{name}.scfout")));
    assert_eq!(scf.spin_p, 0);
    let structure = Structure::new(
        scf.lattice,
        scf.positions.clone(),
        system
            .species_ids
            .iter()
            .map(|&s| SpeciesId::new(s))
            .collect(),
        system
            .species_ids
            .iter()
            .map(|&s| [0.5 * system.species[s].valence_charge(); 2])
            .collect(),
    )
    .unwrap();
    let layout = Arc::new(OrbitalLayout::new(&structure, &system.species).unwrap());
    let graph = Arc::new(PairGraph::from_species(&structure, &system.species).unwrap());
    let atoms = Arc::new(AtomPartition::new(&structure, &layout, &graph, 1).unwrap());
    let spec = Arc::new(GridSpec::from_energy_cutoff(&structure, system.cutoff_ry, None).unwrap());
    let gpart = Arc::new(GridPartition::new(spec.divisions(), 1).unwrap());
    let dm = block_matrix_from_scfout_map(
        &scf.dm_spin0,
        Arc::clone(&graph),
        Arc::clone(&layout),
        Arc::clone(&atoms),
        0,
    );
    let spheres = AtomSpheres::new(
        Arc::clone(&spec),
        &structure,
        &system.species,
        Arc::clone(&atoms),
        0,
        OrbitalPrecision::F32,
    )
    .unwrap();
    let plan = SpherePlan::build(&SelfComm, Arc::clone(&gpart), &spheres).unwrap();
    let density =
        build_electron_density(&SelfComm, &structure, &system.species, &spheres, &plan, &dm)
            .unwrap();
    let halo = HaloPlan::build(&SelfComm, Arc::clone(&gpart)).unwrap();
    let fit = GradFit27::from_grid_spec(&spec).unwrap();
    let tables: Vec<_> = system.species.iter().map(SpeciesTables::new).collect();

    // `(E_xc^grid[n], E_xc^{grid,0})` with the partial core on the grid taken from `pcc`.
    let grid_terms = |pcc: Pcc| {
        let grid_tables: Vec<_> = tables
            .iter()
            .zip(&system.species)
            .map(|(t, s)| {
                SpeciesGridTables::from_tables(
                    s.valence_charge(),
                    t.r_c,
                    Some(t.density.clone()),
                    t.pcc_table(pcc).cloned(),
                    None,
                )
                .unwrap()
            })
            .collect();
        let fields = ConstantFields::build(
            &SelfComm,
            &structure,
            &grid_tables,
            &vec![PccOpenCore::Balanced; tables.len()],
            &spheres,
            &plan,
            1,
            false,
        )
        .unwrap();
        let xc = compute_xc_grid(
            &SelfComm,
            system.functional,
            &density,
            &fields.pcc_density,
            Some((&halo, &fit)),
        )
        .unwrap();
        let zero =
            compute_atomic_xc_grid_term(&SelfComm, &fields.atomic_density, &fields.pcc_density)
                .unwrap();
        (xc.grid_energy.total, zero)
    };

    let out = dir.join(format!("{name}.out"));
    let reference = out_energy(&out, "Uxc0.") + out_energy(&out, "Uxc1.");
    let n_atoms = structure.n_atoms() as f64;
    let total = |by_atom: &[f64]| by_atom.iter().sum::<f64>();
    let q_atoms = quadrature(&structure, &tables, BOOK);
    let q = total(&q_atoms);
    let crate_tables: Vec<_> = system
        .species
        .iter()
        .map(|s| SpeciesGridTables::from_species(s).unwrap())
        .collect();
    let q_crate = compute_atomic_xc_quadrature_term(
        &SelfComm,
        &structure,
        &graph,
        &atoms,
        &crate_tables,
        AtomicXcQuadrature::default(),
    )
    .unwrap();
    assert!(
        (q - q_crate).abs() < 1e-11,
        "{name}: {q} vs crate {q_crate}"
    );

    let (e_grid, e_grid0) = grid_terms(Pcc::VpsLnR);
    let g = e_grid - e_grid0;
    let mut s = format!(
        "\n=== {name}: {n_atoms} atoms, grid {:?}\n",
        spec.divisions()
    );
    let mut row = |label: &str, value: f64| {
        s += &format!(
            "{label:<44} {value:+.12} Ha {:+.12} Ha/atom\n",
            value / n_atoms
        );
    };
    row("E_xc^grid[n]", e_grid);
    row("E_xc^{grid,0}", e_grid0);
    row("G = grid part", g);
    row("Q = atom-centred part", q);
    for (k, symbol) in system.symbols.iter().enumerate() {
        let of_species: Vec<_> = q_atoms
            .iter()
            .zip(&system.species_ids)
            .filter_map(|(e, &sp)| (sp == k).then_some(*e))
            .collect();
        row(
            &format!("  Q of one {symbol} ({} atoms)", of_species.len()),
            of_species[0],
        );
    }
    row("G + Q", g + q);
    row(".out Uxc0 + Uxc1", reference);
    row(".out - G (implied reference Q)", reference - g);
    row(".out - Q (implied reference G)", reference - q);
    s += &format!(
        "G + Q - .out = {:+.3e} Ha = {:+.3e} Ha/atom\n",
        g + q - reference,
        (g + q - reference) / n_atoms
    );

    s += "-- partial core table used on the grid, Q fixed: total - .out, change of E_grid[n], E_grid0, G (Ha)\n";
    for pcc in [Pcc::VpsLnR, Pcc::VpsR, Pcc::OnPao] {
        let (e, e0) = grid_terms(pcc);
        s += &format!(
            "{pcc:?}: {:+.3e} {:+.3e} {:+.3e} {:+.3e}\n",
            e - e0 + q - reference,
            e - e_grid,
            e0 - e_grid0,
            e - e0 - g
        );
    }
    let (e, e0) = grid_terms(Pcc::VpsR);
    let old = Setup {
        weight: Pcc::VpsR,
        inside: Pcc::VpsR,
        ..BOOK
    };
    let old_q = total(&quadrature(&structure, &tables, old));
    s += &format!(
        "code before e034804 (VpsR everywhere): total - .out = {:+.3e}\n",
        e - e0 + old_q - reference
    );

    let mut setups: Vec<(String, Setup)> = Vec::new();
    for (weight, inside) in [
        (Pcc::OnPao, Pcc::OnPao),
        (Pcc::VpsLnR, Pcc::VpsLnR),
        (Pcc::VpsR, Pcc::VpsR),
        (Pcc::VpsLnR, Pcc::OnPao),
        (Pcc::OnPao, Pcc::VpsLnR),
        (Pcc::Absent, Pcc::OnPao),
        (Pcc::OnPao, Pcc::Absent),
    ] {
        setups.push((
            format!("weight {weight:?}, inside {inside:?}"),
            Setup {
                weight,
                inside,
                ..BOOK
            },
        ));
    }
    for n_radial in [75, 100, 149, 151, 200, 300, 600, 1200, 2400] {
        setups.push((format!("GaussR n={n_radial}"), Setup { n_radial, ..BOOK }));
    }
    for n_radial in [150, 1200] {
        let vps = Setup {
            weight: Pcc::VpsLnR,
            inside: Pcc::VpsLnR,
            n_radial,
            ..BOOK
        };
        setups.push((format!("VpsLnR both, GaussR n={n_radial}"), vps));
    }
    for radial in [
        Radial::GaussRFromFirstKnot,
        Radial::GaussSqrtR,
        Radial::GaussLnR,
        Radial::Trapezoid,
    ] {
        for n_radial in [150, 1200] {
            setups.push((
                format!("{radial:?} n={n_radial}"),
                Setup {
                    radial,
                    n_radial,
                    ..BOOK
                },
            ));
        }
    }
    for n_lebedev in [302, 434] {
        setups.push((format!("Lebedev {n_lebedev}"), Setup { n_lebedev, ..BOOK }));
    }
    let results: Vec<Vec<f64>> = std::thread::scope(|scope| {
        let handles: Vec<_> = setups
            .iter()
            .map(|(_, setup)| scope.spawn(|| quadrature(&structure, &tables, *setup)))
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    s += "-- atom-centred term, G fixed: total - .out, change of Q, change per atom of each species (Ha)\n";
    for ((label, _), by_atom) in setups.iter().zip(&results) {
        let dq = total(by_atom) - q;
        s += &format!("{label:<36} {:+.3e} {dq:+.3e}", g + q + dq - reference);
        for (k, symbol) in system.symbols.iter().enumerate() {
            let i = system.species_ids.iter().position(|&sp| sp == k).unwrap();
            s += &format!(" {symbol}:{:+.3e}", by_atom[i] - q_atoms[i]);
        }
        s += "\n";
    }
    s
}

fn main() {
    let Some(root) = fixtures_root() else {
        eprintln!("skipping (fixture directory not present)");
        return;
    };
    let load = |basis: &str, vps: &Path| {
        SpeciesData::from_files(basis, false, &data_dir().join("PAO"), vps).unwrap()
    };
    let c_pbe = data_dir().join("VPS/C_PBE19.vps");
    let h_pbe = data_dir().join("VPS/H_PBE19.vps");
    let c_ca = root.join("DFT_DATA19/VPS/C_CA19.vps");
    let systems = [
        System {
            name: "H2",
            species: vec![load("H5.0-s1", &h_pbe)],
            symbols: vec!["H"],
            species_ids: vec![0, 0],
            cutoff_ry: 100.0,
            functional: XcFunctional::GgaPbe,
        },
        System {
            name: "Methane",
            species: vec![load("C5.0-s1p1", &c_pbe), load("H5.0-s1", &h_pbe)],
            symbols: vec!["C", "H"],
            species_ids: vec![0, 1, 1, 1, 1],
            cutoff_ry: 120.0,
            functional: XcFunctional::GgaPbe,
        },
        System {
            name: "Ndia2",
            species: vec![load("C5.0-s1p1", &c_ca)],
            symbols: vec!["C"],
            species_ids: vec![0, 0],
            cutoff_ry: 100.0,
            functional: XcFunctional::LdaCaPz,
        },
    ];
    for system in &systems {
        println!("{}", report(&root, system));
    }
}
