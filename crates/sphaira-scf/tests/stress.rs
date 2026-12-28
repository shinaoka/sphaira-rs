//! Analytic stress against central differences of the free energy `A = Utot - T S` after a full
//! SCF under strain (`energy-force.md`, "Stress" and "Tests"), on public data. The lattice, the
//! atoms and the grid origin are strained together; the grid divisions and the k mesh are fixed.
//! One small case runs by default; the others are heavy:
//! `cargo test --release -p sphaira-scf --test stress -- --ignored --nocapture`.

use sphaira_comm::{Comm, SelfComm, SimComm};
use sphaira_grid::{GgaGradientRule, XcFunctional};
use sphaira_scf::{Forces, Scf, ScfResult, Stress};

mod common;

use common::{Case, cube, diamond_axis_z, h2, h2o, h2o_axis_z, o2, run_all, skewed_diamond};

/// Target of sphaira-rs#101 in Ha per cell (the book's guideline is `1e-4`).
const TARGET: f64 = 1e-5;

const STEPS: [f64; 4] = [1e-2, 1e-3, 1e-4, 1e-5];

/// Independent components of a symmetric strain.
const COMPONENTS: [[usize; 2]; 6] = [[0, 0], [1, 1], [2, 2], [0, 1], [0, 2], [1, 2]];

type Matrix = [[f64; 3]; 3];

/// `ε_γη = ε_ηγ = h/2`, or `ε_γγ = h`.
fn strain([gamma, eta]: [usize; 2], h: f64) -> Matrix {
    let mut strain = [[0.0; 3]; 3];
    strain[gamma][eta] += 0.5 * h;
    strain[eta][gamma] += 0.5 * h;
    strain
}

fn uniform_strain(h: f64) -> Matrix {
    cube(h)
}

/// `case` under `r → (1 + ε) r`.
fn strained(case: &Case, strain: &Matrix) -> Case {
    let apply = |v: [f64; 3]| -> [f64; 3] {
        std::array::from_fn(|g| v[g] + (0..3).map(|e| strain[g][e] * v[e]).sum::<f64>())
    };
    let mut case = case.clone();
    case.lattice = case.lattice.map(apply);
    for position in &mut case.positions {
        *position = apply(*position);
    }
    case.params.grid_origin = Some(apply(case.params.grid_origin.unwrap()));
    case
}

/// Forces and stress without strain, printed with every term.
fn forces_and_stress<C: Comm>(case: &Case, comm: &C) -> (Forces, Stress) {
    case.run(comm, |scf, result| {
        let both = scf.forces_and_stress(result, comm).unwrap();
        assert_eq!(both.0, scf.forces(result, comm).unwrap());
        both
    })
    .1
}

/// Atomic-density XC correction of the energy (Ha).
fn atomic_xc_energy(result: &ScfResult) -> f64 {
    let energy = result.history.last().unwrap().energy;
    energy.u_xc0 + energy.u_xc1 - result.final_state.as_ref().unwrap().xc_grid_energy
}

/// Stress of the atomic-density XC correction, symmetrized.
fn atomic_xc_stress(stress: &Stress, [g, e]: [usize; 2]) -> f64 {
    let terms = [
        &stress.atomic_xc_grid,
        &stress.atomic_xc_volume,
        &stress.atomic_xc_quadrature,
    ];
    terms.iter().map(|t| 0.5 * (t[g][e] + t[e][g])).sum()
}

/// The same case with the unstrained Voronoi coefficients `c_d` fixed in `ScfParams`
/// (`grid-poisson-xc.md` §4.5.3), as required by the finite-difference stress test.
fn with_fixed_voronoi_coefficients(case: &Case) -> Case {
    if !case.params.xc.is_gga() || case.params.gga_gradient != GgaGradientRule::Voronoi {
        return case.clone();
    }
    let structure = case.structure();
    let scf = Scf::new(&structure, &case.species, case.params.clone(), &SelfComm).unwrap();
    let coefficients = *scf
        .gga_gradient()
        .expect("GGA operator")
        .voronoi_coefficients()
        .unwrap();
    let mut out = case.clone();
    out.params.gga_voronoi_coefficients = Some(coefficients);
    out
}

/// `|Σ - ΔA/2h|` (Ha) for one step and component.
#[derive(Clone, Copy, Debug)]
struct Difference {
    total: f64,
    /// The same without the atomic-density XC correction in both `Σ` and `A`.
    without_atomic_xc: f64,
}

/// Differences for each step and each of `components`, printed.
fn compare(
    case: &Case,
    name: &str,
    stress: &Stress,
    components: &[[usize; 2]],
    steps: &[f64],
) -> Vec<Vec<Difference>> {
    let cases: Vec<Case> = steps
        .iter()
        .flat_map(|&h| {
            components
                .iter()
                .flat_map(move |&c| [strain(c, h), strain(c, -h)])
        })
        .map(|strain| strained(case, &strain))
        .collect();
    let energies = run_all(&cases, atomic_xc_energy);
    let mut differences = Vec::new();
    for (&h, of_step) in steps.iter().zip(energies.chunks(2 * components.len())) {
        let mut row = Vec::new();
        for (&component, pair) in components.iter().zip(of_step.chunks(2)) {
            let [g, e] = component;
            let quotient = |plus: f64, minus: f64| (plus - minus) / (2.0 * h);
            let fd = quotient(pair[0].0, pair[1].0);
            let total = stress.total[g][e] - fd;
            let atomic_xc = atomic_xc_stress(stress, component) - quotient(pair[0].1, pair[1].1);
            let without_atomic_xc = total - atomic_xc;
            println!(
                "{name}: h={h:e} {g}{e} fd={fd:+.10} analytic-fd={total:+.3e}, without the atomic XC correction {without_atomic_xc:+.3e}"
            );
            // `f64::max` and `f64::min` drop a NaN, so it must not reach the callers' folds.
            assert!(
                total.is_finite() && without_atomic_xc.is_finite(),
                "{name}: h={h:e} {g}{e}: {total} {without_atomic_xc}"
            );
            row.push(Difference {
                total: total.abs(),
                without_atomic_xc: without_atomic_xc.abs(),
            });
        }
        differences.push(row);
    }
    differences
}

/// Every component must reach [`TARGET`] at one of [`STEPS`], and so must the pressure as `3Ω P`
/// (Ha per cell) against `-dA/dV` under uniform scaling.
///
/// No single step suits every component: besides the `O(h²)` error of large steps, the energy has
/// small jumps, and one jump `J` within `±h` changes the difference quotient by `J / 2h`. The
/// analytic stress is the derivative between the jumps. A strain moves every grid and quadrature
/// point relative to the atoms, so there are more jumps than for one displaced atom:
///
/// - The Perdew-Zunger correlation energy jumps at `r_s = 1` (see `check_all_steps` in
///   `forces.rs`). It is always present through the atomic-density XC correction, so the
///   difference without that correction is printed as well. With LDA it is also in the functional.
/// - The partial-core density of carbon is still `8.8e-10` at the cutoff radius, where it is
///   truncated. A grid point that crosses this radius changes the energy by about `1e-10` Ha. This
///   limits the diamond cases to a few `1e-6` Ha.
fn check_all_steps(name: &str, case: &Case) {
    let case = &with_fixed_voronoi_coefficients(case);
    let stress = forces_and_stress(case, &SelfComm).1;
    println!("{name}: analytic stress (Ha) = {:?}", stress.total);
    for (label, term) in stress.terms() {
        println!("{name}:   {label:<18} {term:?}");
    }
    let differences = compare(case, name, &stress, &COMPONENTS, &STEPS);
    for (h, row) in STEPS.iter().zip(&differences) {
        let total = row.iter().map(|d| d.total).fold(0.0, f64::max);
        let rest = row.iter().map(|d| d.without_atomic_xc).fold(0.0, f64::max);
        println!(
            "{name}: step {h:e} largest difference {total:.2e} Ha, without the atomic XC correction {rest:.2e} Ha"
        );
    }

    let structure = case.structure();
    let pressure = stress.pressure(&structure);
    let scaled: Vec<Case> = STEPS
        .iter()
        .flat_map(|&h| [h, -h])
        .map(|h| strained(case, &uniform_strain(h)))
        .collect();
    let energies = run_all(&scaled, |_| ());
    let mut best_pressure = f64::INFINITY;
    for ((h, cells), pair) in STEPS.iter().zip(scaled.chunks(2)).zip(energies.chunks(2)) {
        let [expanded, compressed] = [0, 1].map(|i| cells[i].structure().volume());
        let fd = -(pair[0].0 - pair[1].0) / (expanded - compressed);
        let difference = 3.0 * structure.volume() * (pressure - fd);
        println!(
            "{name}: h={h:e} P={pressure:+.10e} -dA/dV={fd:+.10e} Ha/bohr^3, 3V*difference={difference:+.3e} Ha"
        );
        assert!(difference.is_finite());
        best_pressure = best_pressure.min(difference.abs());
    }

    for (i, component) in COMPONENTS.iter().enumerate() {
        let best = differences
            .iter()
            .map(|row| row[i].total)
            .fold(f64::INFINITY, f64::min);
        assert!(best < TARGET, "{name} {component:?}: {differences:?}");
    }
    assert!(best_pressure < TARGET, "{name}: pressure {best_pressure:e}");
}

/// The small default case: H2 in a skewed box at a high electronic temperature, where `A` and
/// `Utot` have clearly different derivatives, and the same stress for every rank count.
#[test]
fn h2_stress_is_the_strain_derivative_of_the_free_energy_for_every_rank_count() {
    let mut case = h2();
    case.lattice = [[10.0, 0.4, 0.0], [0.0, 10.0, 0.7], [-0.5, 0.0, 10.0]];
    case.params.ngrid = Some([12; 3]);
    case.params.grid_origin = Some([-5.05, -4.93, -5.11]);
    case.params.temperature = 20_000.0;
    let case = &with_fixed_voronoi_coefficients(&case);
    let (_, reference) = forces_and_stress(case, &SelfComm);
    let differences = compare(case, "H2 small", &reference, &[[0, 0], [0, 1]], &[1e-4]);
    assert!(
        differences[0].iter().all(|d| d.total < 1e-6),
        "{differences:?}"
    );

    // Three ranks for two atoms: one rank owns no rows.
    for (_, stress) in SimComm::run(3, |comm| forces_and_stress(case, comm)) {
        for ((label, a), (_, b)) in stress.terms().iter().zip(reference.terms()) {
            for (x, y) in a.as_flattened().iter().zip(b.as_flattened()) {
                assert!((x - y).abs() < 1e-10, "{label}: {a:?} {b:?}");
            }
        }
    }
}

#[test]
#[ignore = "heavy"]
fn skewed_diamond_lda_stress_matches_finite_difference() {
    check_all_steps(
        "Diamond LDA",
        &skewed_diamond(XcFunctional::LdaCaPz, [12; 3]),
    );
}

#[test]
#[ignore = "heavy"]
fn skewed_diamond_gga_stress_matches_finite_difference() {
    check_all_steps(
        "Diamond PBE",
        &skewed_diamond(XcFunctional::GgaPbe, [12; 3]),
    );
}

#[test]
#[ignore = "heavy"]
fn h2o_axis_z_stress_matches_finite_difference() {
    check_all_steps("H2O_axis_z", &h2o_axis_z());
}

#[test]
#[ignore = "heavy"]
fn diamond_axis_z_stress_matches_finite_difference() {
    check_all_steps("Diamond_axis_z", &diamond_axis_z());
}

#[test]
#[ignore = "heavy"]
fn spin_polarized_o2_stress_matches_finite_difference() {
    check_all_steps("O2", &o2());
}

#[test]
#[ignore = "heavy"]
fn h2o_stress_matches_finite_difference() {
    check_all_steps("H2O", &h2o());
}

#[test]
#[ignore = "heavy"]
fn h2o_vna_grid_stress_matches_finite_difference() {
    let mut case = h2o();
    case.params.vna_projector = false;
    check_all_steps("H2O_VNA_off", &case);
}
