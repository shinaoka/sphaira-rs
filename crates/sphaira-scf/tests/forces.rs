//! Analytic forces against central differences of the free energy `A = Utot - T S` after a full
//! SCF (`energy-force.md`, "Tests"), on public data with a fixed cell, fixed grid divisions and a
//! fixed grid origin. One small case runs by default; the others are heavy:
//! `cargo test --release -p sphaira-scf --test forces -- --ignored --nocapture`.

use std::path::Path;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use sphaira_atomdata::SpeciesData;
use sphaira_comm::{Comm, SelfComm, SimComm, SpeciesId};
use sphaira_grid::{OrbitalPrecision, XcFunctional, ZetaClampRule};
use sphaira_scf::{Forces, MixingMethod, MixingParams, Scf, ScfParams, SolverPath};
use sphaira_structure::{KGridMethod, Structure};
use sphaira_twocenter::VnaOverlapPrecision;

/// Target of sphaira-rs#77 in Ha/bohr (the book's guideline is `1e-4`).
/// The Perdew-Zunger jump at `r_s = 1` can exceed it at a single step; see [`check_all_steps`].
const TARGET: f64 = 1e-5;

/// Displaced runs computed at the same time.
const THREADS: usize = 4;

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
        vna_overlap_precision: VnaOverlapPrecision::F64,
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
        params: params([32, 32, 32]),
    }
}

/// Triplet O2.
fn o2() -> Case {
    let mut params = params([32, 32, 32]);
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
    let mut params = params([12, 12, 12]);
    params.solver = SolverPath::Band;
    params.kgrid = [2, 2, 2];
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

    /// Forces at the undisplaced positions.
    fn forces<C: Comm>(&self, comm: &C) -> Forces {
        self.run(0, [0.0; 3], true, comm).1.unwrap()
    }

    /// `|F_analytic - F_fd|` of `atom` for each step and each of `axes`, printed.
    fn compare(
        &self,
        name: &str,
        forces: &Forces,
        atom: usize,
        axes: &[usize],
        steps: &[f64],
    ) -> Vec<Vec<f64>> {
        println!("{name}: analytic F[{atom}] = {:?}", forces.total[atom]);
        println!("{name}: net force = {:?}", forces.net());
        for (label, term) in forces.terms() {
            println!("{name}:   {label:<14} {:?}", term[atom]);
        }
        // The displaced runs are independent: a few threads take them in turn.
        let tasks: Vec<(f64, usize)> = steps
            .iter()
            .flat_map(|&h| axes.iter().flat_map(move |&axis| [(h, axis), (-h, axis)]))
            .collect();
        let next = AtomicUsize::new(0);
        let energies = Mutex::new(vec![0.0; tasks.len()]);
        std::thread::scope(|scope| {
            for _ in 0..THREADS.min(tasks.len()) {
                scope.spawn(|| {
                    while let Some(&(h, axis)) = tasks.get(next.fetch_add(1, Ordering::Relaxed)) {
                        let index = tasks.iter().position(|&t| t == (h, axis)).unwrap();
                        let mut shift = [0.0; 3];
                        shift[axis] = h;
                        let energy = self.run(atom, shift, false, &SelfComm).0;
                        energies.lock().unwrap()[index] = energy;
                    }
                });
            }
        });
        let energies = energies.into_inner().unwrap();
        let mut differences = vec![Vec::new(); steps.len()];
        for (i, pair) in energies.chunks(2).enumerate() {
            let (h, axis) = tasks[2 * i];
            let fd = -(pair[0] - pair[1]) / (2.0 * h);
            let difference = forces.total[atom][axis] - fd;
            println!("{name}: h={h:e} axis={axis} fd={fd:+.10} analytic-fd={difference:+.3e}");
            // `f64::max` and `f64::min` drop a NaN, so it must not reach the callers' folds.
            assert!(
                difference.is_finite(),
                "{name}: h={h:e} axis={axis}: non-finite difference {difference}"
            );
            differences[i / axes.len()].push(difference.abs());
        }
        differences
    }
}

const STEPS: [f64; 4] = [1e-2, 1e-3, 1e-4, 1e-5];

/// Every component must reach [`TARGET`] at one of [`STEPS`].
///
/// No single step suits every component. Large steps have the `O(h²)` error. In addition the
/// Perdew-Zunger correlation energy, always present through the atomic-density correction, jumps
/// by `3.2e-5` Ha at `r_s = 1`: a grid or quadrature point that crosses this density within `±h`
/// makes the energy jump by a fixed amount `J`, and the difference quotient is off by `J / 2h`.
/// The analytic force is the derivative between the jumps.
fn check_all_steps(name: &str, case: &Case, atom: usize) {
    let differences = case.compare(name, &case.forces(&SelfComm), atom, &[0, 1, 2], &STEPS);
    for (h, row) in STEPS.iter().zip(&differences) {
        let worst = row.iter().copied().fold(0.0, f64::max);
        println!("{name}: step {h:e} largest difference {worst:.2e}");
    }
    for axis in 0..3 {
        let best = differences
            .iter()
            .map(|row| row[axis])
            .fold(f64::INFINITY, f64::min);
        assert!(best < TARGET, "{name} axis {axis}: {differences:?}");
    }
}

/// The small default case: H2 at a high electronic temperature, where `A` and `Utot` have clearly
/// different derivatives, and the same forces for every rank count.
#[test]
fn h2_force_is_the_derivative_of_the_free_energy_for_every_rank_count() {
    let mut case = h2();
    case.lattice = cube(10.0);
    case.params.ngrid = Some([12; 3]);
    case.params.grid_origin = Some([-5.05, -4.93, -5.11]);
    case.params.temperature = 20_000.0;
    let reference = case.forces(&SelfComm);
    let differences = case.compare("H2 small", &reference, 1, &[0], &[1e-4]);
    // The Perdew-Zunger jump at r_s = 1 would add J / 2h if a point crossed it within this step (see
    // `check_all_steps`); none does here.
    assert!(differences[0][0] < 1e-7, "{differences:?}");

    // Three ranks for two atoms: one rank owns no rows, also in the mixing stages.
    let results = SimComm::run(3, |comm| case.forces(comm));
    for forces in results {
        for (a, b) in forces.total.iter().zip(&reference.total) {
            for (x, y) in a.iter().zip(b) {
                assert!((x - y).abs() < 1e-11, "{a:?} {b:?}");
            }
        }
    }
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
