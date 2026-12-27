use sphaira_comm::SpeciesId;

use super::*;

/// Terms with distinct values, so that a term missing from the sum shows.
fn stress() -> Stress {
    let term = |n: usize| -> [[f64; 3]; 3] {
        std::array::from_fn(|g| std::array::from_fn(|e| ((7 * n + 3 * g + e) as f64).sin()))
    };
    Stress {
        pulay: term(1),
        kinetic: term(2),
        nonlocal: term(3),
        neutral_atom: term(4),
        basis_grid: term(5),
        atomic_density: term(6),
        partial_core: term(7),
        grid_volume: term(8),
        hartree_kernel: term(9),
        gga_gradient: term(10),
        atomic_xc_grid: term(11),
        atomic_xc_volume: term(12),
        atomic_xc_quadrature: term(13),
        pair: term(14),
        total: [[f64::NAN; 3]; 3],
    }
    .with_total()
}

fn structure() -> Structure {
    Structure::new(
        [[6.1, 0.5, -0.3], [1.9, 7.1, 0.7], [-1.1, 1.4, 5.8]],
        vec![[0.0; 3]],
        vec![SpeciesId::new(0)],
        vec![[0.5, 0.5]],
    )
    .unwrap()
}

#[test]
fn total_is_the_symmetrized_sum_of_all_terms() {
    let stress = stress();
    for g in 0..3 {
        for e in 0..3 {
            let sum: f64 = (1..=14)
                .map(|n| ((7 * n + 3 * g + e) as f64).sin() + ((7 * n + 3 * e + g) as f64).sin())
                .sum();
            assert!((stress.total[g][e] - 0.5 * sum).abs() < 1e-14);
            assert_eq!(stress.total[g][e], stress.total[e][g]);
        }
    }
}

/// `dA = Σ_γη Σ_γη ε_γη` for the change `dA_ij = Σ_k A_ik ε_jk` of the lattice vectors, for any
/// symmetric `ε`; the pressure is the response to a uniform expansion.
#[test]
fn lattice_gradient_and_pressure_reproduce_the_strain_derivative() {
    let (stress, structure) = (stress(), structure());
    let gradient = stress.lattice_gradient(&structure);
    let change = |strain: [[f64; 3]; 3]| -> [f64; 2] {
        let mut by_gradient = 0.0;
        let mut by_stress = 0.0;
        for i in 0..3 {
            for j in 0..3 {
                let da: f64 = (0..3)
                    .map(|k| structure.lattice()[i][k] * strain[j][k])
                    .sum();
                by_gradient += gradient[i][j] * da;
                by_stress += stress.total[i][j] * strain[i][j];
            }
        }
        [by_gradient, by_stress]
    };
    for (g, e) in [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)] {
        let mut strain = [[0.0; 3]; 3];
        strain[g][e] += 0.5;
        strain[e][g] += 0.5;
        let [a, b] = change(strain);
        assert!((a - b).abs() < 1e-14, "{g}{e}: {a} {b}");
    }
    // Uniform expansion: dA = -P dΩ with dΩ = 3Ω ε.
    let [a, _] = change([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);
    let pressure = stress.pressure(&structure);
    assert!((a + pressure * 3.0 * structure.volume()).abs() < 1e-13);
    assert_eq!(
        stress.per_volume(&structure)[1][2],
        stress.total[1][2] / structure.volume()
    );
}
