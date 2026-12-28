//! Analytic forces against central differences of the free energy `A = Utot - T S` after a full
//! SCF (`energy-force.md`, "Tests"), on public data with a fixed cell, fixed grid divisions and a
//! fixed grid origin. One small case runs by default; the others are heavy:
//! `cargo test --release -p sphaira-scf --test forces -- --ignored --nocapture`.

use sphaira_comm::{Comm, SelfComm, SimComm};
use sphaira_scf::Forces;

mod common;

use common::{Case, cube, diamond, diamond_axis_z, h2, h2o, h2o_axis_z, o2, run_all};

/// Target of sphaira-rs#77 in Ha/bohr (the book's guideline is `1e-4`).
/// The Perdew-Zunger jump at `r_s = 1` can exceed it at a single step; see [`check_all_steps`].
const TARGET: f64 = 1e-5;

/// Forces at the undisplaced positions.
fn forces<C: Comm>(case: &Case, comm: &C) -> Forces {
    case.run(comm, |scf, result| scf.forces(result, comm).unwrap())
        .1
}

/// `|F_analytic - F_fd|` of `atom` for each step and each of `axes`, printed.
fn compare(
    case: &Case,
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
    let tasks: Vec<(f64, usize)> = steps
        .iter()
        .flat_map(|&h| axes.iter().map(move |&axis| (h, axis)))
        .collect();
    let displaced: Vec<Case> = tasks
        .iter()
        .flat_map(|&(h, axis)| [(h, axis), (-h, axis)])
        .map(|(h, axis)| {
            let mut case = case.clone();
            case.positions[atom][axis] += h;
            case
        })
        .collect();
    let energies = run_all(&displaced, |_| ());
    let mut differences = vec![Vec::new(); steps.len()];
    for (i, (&(h, axis), pair)) in tasks.iter().zip(energies.chunks(2)).enumerate() {
        let fd = -(pair[0].0 - pair[1].0) / (2.0 * h);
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

const STEPS: [f64; 4] = [1e-2, 1e-3, 1e-4, 1e-5];

/// Every component must reach [`TARGET`] at one of [`STEPS`].
///
/// No single step suits every component. Large steps have the `O(h²)` error. In addition the
/// Perdew-Zunger correlation energy, always present through the atomic-density correction, jumps
/// by `3.2e-5` Ha at `r_s = 1`: a grid or quadrature point that crosses this density within `±h`
/// makes the energy jump by a fixed amount `J`, and the difference quotient is off by `J / 2h`.
/// The analytic force is the derivative between the jumps.
fn check_all_steps(name: &str, case: &Case, atom: usize) {
    let differences = compare(
        case,
        name,
        &forces(case, &SelfComm),
        atom,
        &[0, 1, 2],
        &STEPS,
    );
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
    let reference = forces(&case, &SelfComm);
    let differences = compare(&case, "H2 small", &reference, 1, &[0], &[1e-4]);
    // The Perdew-Zunger jump at r_s = 1 would add J / 2h if a point crossed it within this step (see
    // `check_all_steps`); none does here.
    assert!(differences[0][0] < 1e-7, "{differences:?}");

    // Three ranks for two atoms: one rank owns no rows, also in the mixing stages.
    let results = SimComm::run(3, |comm| forces(&case, comm));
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
fn h2o_axis_z_force_matches_finite_difference() {
    check_all_steps("H2O_axis_z", &h2o_axis_z(), 1);
}

#[test]
#[ignore = "heavy"]
fn diamond_axis_z_force_matches_finite_difference() {
    check_all_steps("Diamond_axis_z", &diamond_axis_z(), 1);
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
