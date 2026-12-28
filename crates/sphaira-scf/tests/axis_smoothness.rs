//! Forces and stress for atom pairs close to the `z` axis (sphaira-rs#117, set 1).
//!
//! One O-H bond of H2O and one C-C bond of diamond are put along `+z`; the whole geometry is then
//! tilted about the origin toward `x` and toward `y` by `0`, `1e-10`, `1e-8`, `1e-6` and `1e-4`
//! rad. The analytic two-center derivatives are regular in Cartesian components at the pole, so
//! every force and stress component must approach the value at exactly `0` smoothly (linearly in
//! the angle). Two small cases run by default; the full cases are heavy:
//! `cargo test --release -p sphaira-scf --test axis_smoothness -- --ignored --nocapture --test-threads=1`.

use sphaira_scf::{Forces, Stress};

mod common;

use common::{
    Case, Output, diamond_axis_z, h2_axis_z, h2o_axis_z, h2o_axis_z_small, run_forces_and_stress,
    tilted_axis,
};

const ANGLES: [f64; 5] = [0.0, 1e-10, 1e-8, 1e-6, 1e-4];

/// Largest allowed change from the angle-0 value, per radian of tilt. Measured ratios are at most
/// `0.05` (full H2O) and `0.19` (diamond) for total force/stress, and `3.5` (full H2O) and `1.2`
/// (diamond) per term. The small H2O case (`cube(12.5)`) gives at most `0.245` for total force and
/// `0.121` for total stress, and up to `1.83` per force term and `3.53` per stress term; there is
/// no jump at `1e-8`.
const FORCE_SLOPE: f64 = 10.0;
const STRESS_SLOPE: f64 = 10.0;
const TERM_SLOPE: f64 = 100.0;

fn max_force_change(a: &Forces, b: &Forces) -> f64 {
    a.total
        .iter()
        .zip(&b.total)
        .flat_map(|(x, y)| x.iter().zip(y).map(|(u, v)| (u - v).abs()))
        .fold(0.0, f64::max)
}

fn max_stress_change(a: &Stress, b: &Stress) -> f64 {
    a.total
        .as_flattened()
        .iter()
        .zip(b.total.as_flattened())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max)
}

fn max_force_term_change(a: &Forces, b: &Forces) -> f64 {
    a.terms()
        .iter()
        .zip(b.terms())
        .flat_map(|((_, x), (_, y))| {
            x.iter()
                .zip(y.iter())
                .flat_map(|(u, v)| u.iter().zip(v).map(|(p, q)| (p - q).abs()))
        })
        .fold(0.0, f64::max)
}

fn max_stress_term_change(a: &Stress, b: &Stress) -> f64 {
    a.terms()
        .iter()
        .zip(b.terms())
        .flat_map(|((_, x), (_, y))| {
            x.as_flattened()
                .iter()
                .zip(y.as_flattened())
                .map(|(p, q)| (p - q).abs())
        })
        .fold(0.0, f64::max)
}

fn check_smooth(name: &str, base: &Case, angles: &[f64]) {
    let mut cases = Vec::with_capacity(2 * angles.len());
    for tilt in 0..2 {
        for &angle in angles {
            cases.push(tilted_axis(base, tilt, angle));
        }
    }
    let outputs = run_forces_and_stress(&cases);
    for tilt in 0..2 {
        let first = tilt * angles.len();
        let reference: &Output = &outputs[first];
        println!("{name}: tilt {tilt} at angle 0");
        for (i, &angle) in angles.iter().enumerate().skip(1) {
            let output = &outputs[first + i];
            let df = max_force_change(&output.forces, &reference.forces);
            let ds = max_stress_change(&output.stress, &reference.stress);
            let dft = max_force_term_change(&output.forces, &reference.forces);
            let dst = max_stress_term_change(&output.stress, &reference.stress);
            println!(
                "{name}: tilt {tilt} angle {angle:e}: |dF|={df:.3e} |dS|={ds:.3e} |dF_term|={dft:.3e} |dS_term|={dst:.3e}"
            );
            assert!(
                df.is_finite() && ds.is_finite() && dft.is_finite() && dst.is_finite(),
                "{name}: tilt {tilt} angle {angle:e}: non-finite change"
            );
            assert!(
                df <= FORCE_SLOPE * angle,
                "{name}: tilt {tilt} angle {angle:e}: force changes by {df:.3e}, expected <= {:.3e}",
                FORCE_SLOPE * angle
            );
            assert!(
                ds <= STRESS_SLOPE * angle,
                "{name}: tilt {tilt} angle {angle:e}: stress changes by {ds:.3e}, expected <= {:.3e}",
                STRESS_SLOPE * angle
            );
            assert!(
                dft <= TERM_SLOPE * angle,
                "{name}: tilt {tilt} angle {angle:e}: force term changes by {dft:.3e}, expected <= {:.3e}",
                TERM_SLOPE * angle
            );
            assert!(
                dst <= TERM_SLOPE * angle,
                "{name}: tilt {tilt} angle {angle:e}: stress term changes by {dst:.3e}, expected <= {:.3e}",
                TERM_SLOPE * angle
            );
        }
    }
}

/// Small default case: H2 with its bond along `+z`, both tilt directions, all angles.
#[test]
fn small_axis_pair_force_and_stress_are_smooth() {
    check_smooth("H2_axis_z small", &h2_axis_z(), &ANGLES);
}

/// Small off-axis default case: H2O with one O-H bond along `+z` and the second in the `xz` plane.
#[test]
fn small_off_axis_h2o_force_and_stress_are_smooth() {
    check_smooth("H2O_axis_z small", &h2o_axis_z_small(), &ANGLES);
}

#[test]
#[ignore = "heavy"]
fn h2o_axis_z_force_and_stress_are_smooth() {
    check_smooth("H2O_axis_z", &h2o_axis_z(), &ANGLES);
}

#[test]
#[ignore = "heavy"]
fn diamond_axis_z_force_and_stress_are_smooth() {
    check_smooth("Diamond_axis_z", &diamond_axis_z(), &ANGLES);
}
