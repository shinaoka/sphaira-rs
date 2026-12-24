use std::sync::Arc;

use sphaira_blocks::{BlockMatrix, CpuEngine};
use sphaira_comm::{SelfComm, SpeciesId, Spin};
use sphaira_structure::{AtomPartition, OrbitalLayout, PairGraph, Structure};

use super::*;

/// One atom with two orbitals: a 2x2 block matrix.
fn block(values: [f64; 4]) -> BlockMatrix<f64> {
    let cell = [[20.0, 0.0, 0.0], [0.0, 20.0, 0.0], [0.0, 0.0, 20.0]];
    let structure = Structure::new(
        cell,
        vec![[0.0; 3]],
        vec![SpeciesId::new(0)],
        vec![[0.5; 2]],
    )
    .unwrap();
    let layout = Arc::new(OrbitalLayout::from_counts(vec![2]));
    let graph = Arc::new(PairGraph::from_atom_cutoffs(&structure, &[1.0]).unwrap());
    let partition = Arc::new(AtomPartition::new(&structure, &layout, &graph, 1).unwrap());
    let mut m = BlockMatrix::zeros(graph, layout, partition, 0, 1).unwrap();
    m.spin_values_mut(Spin::new(0)).copy_from_slice(&values);
    m
}

const FIXED_POINT: [f64; 4] = [1.0, -0.5, -0.5, 2.0];

/// `x_out = x* + J (x_in - x*)` with diagonal `J`.
fn map(x: &BlockMatrix<f64>) -> BlockMatrix<f64> {
    let jacobian = [-1.5, 0.6, 0.6, -0.4];
    let mut out = x.clone();
    for ((o, &j), &f) in out
        .spin_values_mut(Spin::new(0))
        .iter_mut()
        .zip(&jacobian)
        .zip(&FIXED_POINT)
    {
        *o = f + j * (*o - f);
    }
    out
}

/// Iterates the map through the mixer and returns the iteration at which the input is within
/// `tolerance` of the fixed point.
fn iterations(params: MixingParams, tolerance: f64, limit: usize) -> Option<usize> {
    let mut mixer = Mixer::new(params).unwrap();
    let mut input = block([0.0; 4]);
    for n in 1..=limit {
        let out = map(&input);
        input = mixer.mix_density(n, &out, &SelfComm).unwrap();
        let error = input
            .spin_values(Spin::new(0))
            .iter()
            .zip(&FIXED_POINT)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        if error < tolerance {
            return Some(n);
        }
    }
    None
}

#[test]
fn rmm_diis_solves_a_linear_fixed_point_problem() {
    let params = MixingParams {
        method: MixingMethod::RmmDiis,
        history: 7,
        start_pulay: 5,
        ..MixingParams::default()
    };
    // Three distinct eigenvalues of J: Pulay is exact once the history spans them.
    let n = iterations(params, 1e-10, 30).expect("converges");
    assert!(n <= 12, "converged only at iteration {n}");
}

#[test]
fn simple_mixing_solves_a_linear_fixed_point_problem() {
    // w < 2 / (1 - lambda_min) = 0.8 keeps every mode contracting. The tolerance stays above the
    // absolute `1e-9` floor of the weight adjustment, below which `w` drops to its minimum.
    assert!(iterations(MixingParams::default(), 1e-4, 100).is_some());
}

#[test]
fn hamiltonian_stage_mixes_with_weight_one_then_the_adjusted_weight() {
    let mut mixer = Mixer::new(MixingParams {
        method: MixingMethod::RmmDiis,
        start_pulay: 5,
        ..MixingParams::default()
    })
    .unwrap();
    let mut h = block([1.0, 0.0, 0.0, 1.0]);
    mixer.mix_hamiltonian(1, &mut h, &SelfComm).unwrap();
    assert_eq!((mixer.norm(), h.spin_values(Spin::new(0))[0]), (1.0, 1.0));
    // Residual (0.5, 0, 0, 0): N = 0.25 / N_atom, w = 0.3 * 1 / (1 - 0.25) = 0.4.
    let mut h = block([1.5, 0.0, 0.0, 1.0]);
    mixer.mix_hamiltonian(2, &mut h, &SelfComm).unwrap();
    assert_eq!(mixer.norm(), 0.25);
    assert!((mixer.weight() - 0.4).abs() < 1e-15);
    assert!((h.spin_values(Spin::new(0))[0] - 1.2).abs() < 1e-15);
    // n > P/2: H is left alone.
    let mut h = block([3.0, 0.0, 0.0, 1.0]);
    mixer.mix_hamiltonian(3, &mut h, &SelfComm).unwrap();
    assert_eq!(h.spin_values(Spin::new(0))[0], 3.0);
}

#[test]
fn density_residual_is_taken_against_the_first_output_after_the_hamiltonian_stage() {
    let mut mixer = Mixer::new(MixingParams {
        method: MixingMethod::RmmDiis,
        start_pulay: 5,
        ..MixingParams::default()
    })
    .unwrap();
    for (n, x) in [(1, 1.0), (2, 2.0)] {
        let next = mixer
            .mix_density(n, &block([x, 0.0, 0.0, 0.0]), &SelfComm)
            .unwrap();
        assert_eq!(next.spin_values(Spin::new(0))[0], x);
    }
    mixer
        .mix_density(3, &block([4.0, 0.0, 0.0, 0.0]), &SelfComm)
        .unwrap();
    assert_eq!(mixer.norm(), 9.0);
}

#[test]
fn pulay_coefficients_match_the_closed_form() {
    let a = vec![
        vec![2.0, 0.5, 0.1],
        vec![0.5, 1.0, 0.2],
        vec![0.1, 0.2, 3.0],
    ];
    let alpha = pulay_coefficients(&mut CpuEngine::serial(), &a).unwrap();
    assert!((alpha.iter().sum::<f64>() - 1.0).abs() < 1e-13);
    // Stationarity: (A alpha)_i is the same for every i.
    let gradient: Vec<f64> = a
        .iter()
        .map(|row| row.iter().zip(&alpha).map(|(a, x)| a * x).sum())
        .collect();
    assert!((gradient[0] - gradient[1]).abs() < 1e-13);
    assert!((gradient[0] - gradient[2]).abs() < 1e-13);
}

#[test]
fn pulay_coefficients_fall_back_for_vanishing_residuals() {
    let a = vec![vec![0.0; 3]; 3];
    let alpha = pulay_coefficients(&mut CpuEngine::serial(), &a).unwrap();
    assert_eq!(alpha, vec![0.1, 0.9, 0.0]);
}

#[test]
fn pulay_coefficients_fall_back_for_a_singular_system() {
    // Two identical residuals: the bordered matrix has two equal rows.
    let a = vec![vec![1.0, 1.0], vec![1.0, 1.0]];
    let alpha = pulay_coefficients(&mut CpuEngine::serial(), &a).unwrap();
    assert_eq!(alpha, vec![0.1, 0.9]);
}

#[test]
fn beta_table_and_weight_bounds() {
    assert_eq!(
        [1.0, 0.05, 0.005, 5e-4, 5e-5].map(pulay_beta),
        [0.5, 0.6, 0.7, 0.8, 1.0]
    );
    assert_eq!(adjust_weight(0.01, 1.0, 1e-9, 0.001, 0.4), 0.001);
    assert_eq!(adjust_weight(0.2, 0.5, 0.5, 0.001, 0.4), 0.2);
}
