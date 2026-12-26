//! Analytic forces against central differences of the free energy `A = Utot - T S` after a full
//! SCF (`energy-force.md`, "Tests"), on public data with a fixed cell, fixed grid divisions and a
//! fixed grid origin. One small case runs by default; the others are heavy:
//! `cargo test --release -p sphaira-scf --test forces -- --ignored --nocapture`.

use std::path::Path;

use sphaira_atomdata::SpeciesData;
use sphaira_comm::{Comm, SelfComm, SimComm, SpeciesId};
use sphaira_grid::{OrbitalPrecision, XcFunctional, ZetaClampRule};
use sphaira_scf::{Forces, MixingMethod, MixingParams, Scf, ScfError, ScfParams, SolverPath};
use sphaira_structure::{KGridMethod, Structure};

/// Target of sphaira-rs#77 in Ha/bohr (the book's guideline is `1e-4`).
const TARGET: f64 = 1e-5;

struct Case {
    species: Vec<SpeciesData>,
    lattice: [[f64; 3]; 3],
    positions: Vec<[f64; 3]>,
    ids: Vec<usize>,
    electrons: Vec<[f64; 2]>,
    params: ScfParams,
}

fn species(basis: &str, vps: &str) -> SpeciesData {
    let data = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/DFT_DATA19");
    SpeciesData::from_files(basis, false, &data.join("PAO"), &data.join("VPS").join(vps)).unwrap()
}

fn params(ngrid: [usize; 3]) -> ScfParams {
    ScfParams {
        xc: XcFunctional::GgaPbe,
        spin_polarized: false,
        pcc_open_core: Vec::new(),
        solver: SolverPath::Cluster,
        kgrid: [1, 1, 1],
        kgrid_method: KGridMethod::GCenter,
        energy_cutoff_ry: 0.0,
        ngrid: Some(ngrid),
        grid_origin: Some([-6.05, -5.93, -6.11]),
        temperature: 300.0,
        charge: 0.0,
        max_iterations: 100,
        criterion: 1e-13,
        vna_projector: true,
        orbital_precision: OrbitalPrecision::F64,
        zeta_clamp: ZetaClampRule::Symmetric,
        mixing: MixingParams {
            method: MixingMethod::RmmDiis,
            start_pulay: 4,
            history: 10,
            ..MixingParams::default()
        },
    }
}

fn cube(a: f64) -> [[f64; 3]; 3] {
    [[a, 0.0, 0.0], [0.0, a, 0.0], [0.0, 0.0, a]]
}

fn h2() -> Case {
    Case {
        species: vec![species("H5.0-s1", "H_PBE19.vps")],
        lattice: cube(12.0),
        positions: vec![[0.0; 3], [1.3, 0.4, 0.2]],
        ids: vec![0, 0],
        electrons: vec![[0.5, 0.5]; 2],
        params: params([24, 24, 24]),
    }
}

fn h2o() -> Case {
    Case {
        species: vec![
            species("O6.0-s2p2d1", "O_PBE19.vps"),
            species("H5.0-s2p1", "H_PBE19.vps"),
        ],
        lattice: cube(14.0),
        positions: vec![[0.05, 0.02, -0.03], [1.5, 1.1, 0.1], [-1.4, 1.2, -0.2]],
        ids: vec![0, 1, 1],
        electrons: vec![[3.0, 3.0], [0.5, 0.5], [0.5, 0.5]],
        params: params([48, 48, 48]),
    }
}

/// Triplet O2.
fn o2() -> Case {
    let mut params = params([48, 48, 48]);
    params.spin_polarized = true;
    Case {
        species: vec![species("O6.0-s2p2d1", "O_PBE19.vps")],
        lattice: cube(14.0),
        positions: vec![[0.05, 0.02, -0.03], [1.9, 1.1, 0.7]],
        ids: vec![0, 0],
        electrons: vec![[4.0, 2.0]; 2],
        params,
    }
}

/// Primitive diamond cell with the second atom displaced from its symmetric position.
fn diamond() -> Case {
    let a = 3.37;
    let mut params = params([20, 20, 20]);
    params.solver = SolverPath::Band;
    params.kgrid = [3, 3, 3];
    params.kgrid_method = KGridMethod::Regular;
    params.grid_origin = Some([0.03, 0.05, 0.02]);
    Case {
        species: vec![species("C5.0-s2p1", "C_PBE19.vps")],
        lattice: [[0.0, a, a], [a, 0.0, a], [a, a, 0.0]],
        positions: vec![[0.0; 3], [a / 2.0 + 0.12, a / 2.0 - 0.07, a / 2.0 + 0.05]],
        ids: vec![0, 0],
        electrons: vec![[2.0, 2.0]; 2],
        params,
    }
}

impl Case {
    /// Free energy and, if asked, forces with atom `atom` moved by `shift`.
    fn run<C: Comm>(
        &self,
        atom: usize,
        shift: [f64; 3],
        with_forces: bool,
        comm: &C,
    ) -> (f64, Option<Forces>) {
        let mut positions = self.positions.clone();
        for (x, d) in positions[atom].iter_mut().zip(shift) {
            *x += d;
        }
        let structure = Structure::new(
            self.lattice,
            positions,
            self.ids.iter().map(|&i| SpeciesId::new(i)).collect(),
            self.electrons.clone(),
        )
        .unwrap();
        let mut scf = Scf::new(&structure, &self.species, self.params.clone(), comm).unwrap();
        let result = scf.run(comm, |_| {}).unwrap();
        let last = result.history.last().unwrap();
        assert!(result.converged, "not converged: NormRD {:e}", last.norm_rd);
        assert_eq!(result.overlap_modified, 0, "S was regularized");
        let forces = with_forces.then(|| scf.forces(&result, comm).unwrap());
        (last.energy.free_energy(), forces)
    }

    /// Largest `|F_analytic - F_fd|` over `axes` of `atom` for each step, printed.
    fn compare(&self, name: &str, atom: usize, axes: &[usize], steps: &[f64]) -> Vec<f64> {
        let forces = self.run(atom, [0.0; 3], true, &SelfComm).1.unwrap();
        println!("{name}: analytic F[{atom}] = {:?}", forces.total[atom]);
        println!("{name}: net force = {:?}", forces.net());
        for (label, term) in forces.terms() {
            println!("{name}:   {label:<14} {:?}", term[atom]);
        }
        steps
            .iter()
            .map(|&h| {
                let mut worst = 0.0f64;
                for &axis in axes {
                    let energy = |sign: f64| {
                        let mut shift = [0.0; 3];
                        shift[axis] = sign * h;
                        self.run(atom, shift, false, &SelfComm).0
                    };
                    let fd = -(energy(1.0) - energy(-1.0)) / (2.0 * h);
                    let difference = forces.total[atom][axis] - fd;
                    println!(
                        "{name}: h={h:e} axis={axis} fd={fd:+.10} analytic-fd={difference:+.3e}"
                    );
                    worst = worst.max(difference.abs());
                }
                worst
            })
            .collect()
    }
}

const STEPS: [f64; 4] = [1e-2, 3e-3, 1e-3, 3e-4];

fn check_all_steps(name: &str, case: &Case, atom: usize) {
    let worst = case.compare(name, atom, &[0, 1, 2], &STEPS);
    println!("{name}: steps {STEPS:?} largest difference {worst:?}");
    let best = worst.iter().copied().fold(f64::INFINITY, f64::min);
    assert!(best < TARGET, "{name}: {worst:?}");
}

#[test]
#[ignore = "heavy"]
fn h2_force_matches_finite_difference() {
    check_all_steps("H2", &h2(), 1);
}

#[test]
#[ignore = "heavy"]
fn h2o_force_matches_finite_difference() {
    check_all_steps("H2O", &h2o(), 0);
}

#[test]
#[ignore = "heavy"]
fn h2o_vna_grid_force_matches_finite_difference() {
    let mut case = h2o();
    case.params.vna_projector = false;
    check_all_steps("H2O_VNA_off", &case, 0);
}

#[test]
#[ignore = "heavy"]
fn spin_polarized_o2_force_matches_finite_difference() {
    check_all_steps("O2", &o2(), 1);
}

#[test]
#[ignore = "heavy"]
fn displaced_diamond_band_force_matches_finite_difference() {
    check_all_steps("Diamond", &diamond(), 1);
}
