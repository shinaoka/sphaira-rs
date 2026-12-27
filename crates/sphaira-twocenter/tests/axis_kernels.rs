//! Two-center kernels near the `z` axis (sphaira-rs#117, set 1).
//!
//! Exercises the overlap, kinetic, nonlocal-projector and neutral-atom-projector overlap kernels
//! for O `s2p2d1` up to the neutral-atom expansion's largest angular momentum (`L_max = 8`).
//! The interatomic vector is tilted from `+z` toward `x` and toward `y` by `0`, `1e-10`, `1e-8`,
//! `1e-6` and `1e-4` rad; values and gradients must be smooth and approach the pole value, and the
//! pole gradients must match central finite differences.

use std::path::Path;

use sphaira_atomdata::{BesselParams, SpeciesData};
use sphaira_twocenter::{
    ShellWaveTable, TwoCenterTables, VnaOverlapPrecision, VnaParams,
    overlap_and_kinetic_block_on_kgrid, overlap_and_kinetic_block_with_gradient_on_kgrid,
    projector_overlap_block, projector_overlap_block_with_gradient, vna_projector_overlap_block,
    vna_projector_overlap_block_with_gradient,
};

const ANGLES: [f64; 5] = [0.0, 1e-10, 1e-8, 1e-6, 1e-4];
const DIST: f64 = 1.7;
/// Largest allowed change from the pole value per radian of tilt. The observed slopes are at most
/// about `4.1` (kinetic gradient).
const SLOPE: f64 = 10.0;
const FD_STEP: f64 = 1e-6;

fn fixture() -> TwoCenterTables {
    let data = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/DFT_DATA19");
    let o = SpeciesData::from_files(
        "O6.0-s2p2d1",
        false,
        &data.join("PAO"),
        &data.join("VPS/O_PBE19.vps"),
    )
    .unwrap();
    let species = vec![o];
    let bessel = BesselParams {
        energy_cutoff_ry: 400.0,
        num_grid_k: 120,
        num_grid_r: 160,
    };
    let vna_params = VnaParams {
        buffer_l: 6,
        n_rad: 4,
        n_gl_radial: 80,
        n_gl_k: 80,
        c_threshold: 1e-15,
        overlap_precision: VnaOverlapPrecision::F64,
    };
    TwoCenterTables::build_with_params(&species, bessel, vna_params).unwrap()
}

fn tau(angle: f64, tilt: usize) -> [f64; 3] {
    if tilt == 0 {
        [DIST * angle.sin(), 0.0, DIST * angle.cos()]
    } else {
        [0.0, DIST * angle.sin(), DIST * angle.cos()]
    }
}

fn max_abs_value_change(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max)
}

fn max_abs_grad_change(a: &[[f64; 3]], b: &[[f64; 3]]) -> f64 {
    a.iter()
        .zip(b)
        .flat_map(|(x, y)| x.iter().zip(y).map(|(u, v)| (u - v).abs()))
        .fold(0.0, f64::max)
}

fn check_smooth(
    place: &str,
    angles: &[f64],
    mut evaluate: impl FnMut([f64; 3]) -> (Vec<f64>, Vec<[f64; 3]>),
) {
    for tilt in 0..2 {
        let (base_value, base_grad) = evaluate(tau(0.0, tilt));
        for &angle in angles.iter().skip(1) {
            let (value, grad) = evaluate(tau(angle, tilt));
            let dv = max_abs_value_change(&value, &base_value);
            let dg = max_abs_grad_change(&grad, &base_grad);
            println!("{place}: tilt {tilt} angle {angle:e}: |dvalue|={dv:.3e} |dgrad|={dg:.3e}");
            assert!(
                dv.is_finite() && dg.is_finite(),
                "{place}: tilt {tilt} angle {angle:e}: non-finite change"
            );
            assert!(
                dv <= SLOPE * angle,
                "{place}: tilt {tilt} angle {angle:e}: value changes by {dv:.3e}, expected <= {:.3e}",
                SLOPE * angle
            );
            assert!(
                dg <= SLOPE * angle,
                "{place}: tilt {tilt} angle {angle:e}: gradient changes by {dg:.3e}, expected <= {:.3e}",
                SLOPE * angle
            );
        }
    }
}

fn check_fd(
    place: &str,
    at: [f64; 3],
    grad: &[[f64; 3]],
    mut value_at: impl FnMut([f64; 3]) -> Vec<f64>,
) {
    let mut residual = 0.0f64;
    for axis in 0..3 {
        let mut plus = at;
        let mut minus = at;
        plus[axis] += FD_STEP;
        minus[axis] -= FD_STEP;
        let vp = value_at(plus);
        let vm = value_at(minus);
        for (i, g) in grad.iter().enumerate() {
            let fd = (vp[i] - vm[i]) / (2.0 * FD_STEP);
            residual = residual.max((g[axis] - fd).abs());
        }
    }
    println!("{place}: pole gradient finite-difference residual {residual:.3e}");
    assert!(
        residual < 1e-8,
        "{place}: pole gradient finite-difference residual {residual:.3e}"
    );
}

fn max_shell_l(shells: &[ShellWaveTable]) -> usize {
    shells.iter().map(|s| s.l).max().unwrap_or(0)
}

#[test]
fn axis_kernel_values_and_gradients_are_smooth_at_the_pole() {
    let tables = fixture();
    let basis = &tables.species_basis[0];
    let nl = &tables.species_nl[0];
    let vna = &tables.species_vna[0];
    let gaunt = &tables.gaunt;
    let n = basis.n_orbitals;
    let n_nl = nl.n_channels;
    let n_vna = vna.channel_inv_c.len();

    // The largest angular momentum in use: basis d shells and neutral-atom projectors up to
    // `l_max_basis + buffer_l = 8`.
    assert_eq!(basis.l_max, 2);
    assert_eq!(max_shell_l(&vna.projector_shells_k), tables.vna_l_max);
    assert_eq!(tables.vna_l_max, 8);

    let r_cut_st = basis.cutoff_radius * 2.0;
    let r_cut_nl = basis.cutoff_radius + nl.cutoff_radius;
    let r_cut_vna = vna.cutoff_radius + vna.cutoff_radius;

    let eval_st = |t: [f64; 3]| -> (Vec<f64>, Vec<[f64; 3]>) {
        let mut s = vec![0.0; n * n];
        let mut t_kin = vec![0.0; n * n];
        let mut ds = vec![[0.0; 3]; n * n];
        let mut dt = vec![[0.0; 3]; n * n];
        overlap_and_kinetic_block_with_gradient_on_kgrid(
            &basis.shells,
            &basis.shells,
            r_cut_st,
            t,
            &tables.k_grid_uniform,
            gaunt,
            &mut s,
            &mut t_kin,
            &mut ds,
            &mut dt,
        );
        let mut values = s;
        values.extend_from_slice(&t_kin);
        let mut grads = ds;
        grads.extend_from_slice(&dt);
        (values, grads)
    };

    let eval_nl = |t: [f64; 3]| -> (Vec<f64>, Vec<[f64; 3]>) {
        let mut value = vec![0.0; n * n_nl];
        let mut grad = vec![[0.0; 3]; n * n_nl];
        projector_overlap_block_with_gradient(
            &basis.shells,
            &nl.shells,
            r_cut_nl,
            t,
            &tables.k_grid_uniform,
            gaunt,
            &mut value,
            &mut grad,
        );
        (value, grad)
    };

    let eval_vna = |t: [f64; 3]| -> (Vec<f64>, Vec<[f64; 3]>) {
        let mut value = vec![0.0; n * n_vna];
        let mut grad = vec![[0.0; 3]; n * n_vna];
        vna_projector_overlap_block_with_gradient(
            &vna.basis_shells_k,
            &vna.projector_shells_k,
            r_cut_vna,
            t,
            &tables.k_grid_gl,
            gaunt,
            &mut value,
            &mut grad,
        );
        (value, grad)
    };

    check_smooth("overlap and kinetic", &ANGLES, eval_st);
    check_smooth("nonlocal projector overlap", &ANGLES, eval_nl);
    check_smooth("neutral-atom projector overlap", &ANGLES, eval_vna);

    let pole = [0.0, 0.0, DIST];
    let split = n * n;
    let (_, grad_st) = eval_st(pole);
    let mut value_at_st = |t: [f64; 3]| -> Vec<f64> {
        let mut s = vec![0.0; split];
        let mut t_kin = vec![0.0; split];
        overlap_and_kinetic_block_on_kgrid(
            &basis.shells,
            &basis.shells,
            r_cut_st,
            t,
            &tables.k_grid_uniform,
            gaunt,
            &mut s,
            Some(&mut t_kin),
        );
        s.extend_from_slice(&t_kin);
        s
    };
    check_fd("overlap and kinetic", pole, &grad_st, &mut value_at_st);

    let (_, grad_nl) = eval_nl(pole);
    let mut value_at_nl = |t: [f64; 3]| -> Vec<f64> {
        projector_overlap_block(
            &basis.shells,
            &nl.shells,
            r_cut_nl,
            t,
            &tables.k_grid_uniform,
            gaunt,
        )
    };
    check_fd(
        "nonlocal projector overlap",
        pole,
        &grad_nl,
        &mut value_at_nl,
    );

    let (_, grad_vna) = eval_vna(pole);
    let mut value_at_vna = |t: [f64; 3]| -> Vec<f64> {
        vna_projector_overlap_block(
            &vna.basis_shells_k,
            &vna.projector_shells_k,
            r_cut_vna,
            t,
            &tables.k_grid_gl,
            gaunt,
        )
    };
    check_fd(
        "neutral-atom projector overlap",
        pole,
        &grad_vna,
        &mut value_at_vna,
    );
}
