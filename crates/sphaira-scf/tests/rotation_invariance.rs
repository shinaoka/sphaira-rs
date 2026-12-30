//! Rotation of a crystal with a skewed cell (sphaira-rs#117, set 2).
//!
//! One skewed diamond cell with displaced atoms is rotated by three generic rotations that do not
//! map the axes onto each other; the grid divisions stay with the lattice vectors. LSDA-PW is the
//! control and GGA-PBE checks the default orientation-independent Voronoi density-gradient rule;
//! the 27-point comparison option is checked separately for its orientation dependence.
//! The full table is heavy:
//! `cargo test --release -p sphaira-scf --test rotation_invariance -- --ignored --nocapture --test-threads=1`.

use sphaira_grid::{GgaGradient, GgaGradientRule, XcFunctional};
use sphaira_scf::{EnergyTerms, Forces, Stress};

mod common;

use common::{
    Matrix, Output, apply_rotation, h2, rotate_case, rotation, run_forces_and_stress,
    skewed_diamond, transpose,
};

const GRIDS: [[usize; 3]; 2] = [[12, 12, 12], [18, 18, 18]];
const GATE: f64 = 1e-8;

fn rotations() -> [(&'static str, Matrix); 3] {
    [
        ("(1,2,3) 0.7", rotation([1.0, 2.0, 3.0], 0.7)),
        ("(-2,1,0.5) 1.1", rotation([-2.0, 1.0, 0.5], 1.1)),
        ("(0.3,-1,2) 2.0", rotation([0.3, -1.0, 2.0], 2.0)),
    ]
}

fn force_terms_back(r: &Matrix, forces: &Forces) -> Vec<(&'static str, Vec<[f64; 3]>)> {
    let rt = transpose(r);
    forces
        .terms()
        .iter()
        .map(|(label, term)| {
            (
                *label,
                term.iter().map(|v| apply_rotation(&rt, *v)).collect(),
            )
        })
        .collect()
}

fn stress_terms_back(r: &Matrix, stress: &Stress) -> Vec<(&'static str, Matrix)> {
    let rt = transpose(r);
    stress
        .terms()
        .iter()
        .map(|(label, term)| {
            let mut out = [[0.0; 3]; 3];
            for i in 0..3 {
                for j in 0..3 {
                    let mut sum = 0.0;
                    for k in 0..3 {
                        for l in 0..3 {
                            sum += rt[i][k] * term[k][l] * rt[j][l];
                        }
                    }
                    out[i][j] = sum;
                }
            }
            (*label, out)
        })
        .collect()
}

fn max_force_change(a: &[[f64; 3]], b: &[[f64; 3]]) -> f64 {
    a.iter()
        .zip(b)
        .flat_map(|(x, y)| x.iter().zip(y).map(|(u, v)| (u - v).abs()))
        .fold(0.0, f64::max)
}

fn max_stress_change(a: &Matrix, b: &Matrix) -> f64 {
    a.as_flattened()
        .iter()
        .zip(b.as_flattened())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max)
}

fn energy_terms(energy: &EnergyTerms) -> [(&'static str, f64); 10] {
    energy.labeled()
}

/// Prints the per-term differences of one rotated run against the unrotated run.
fn report(label: &str, base: &Output, out: &Output, r: &Matrix, print_terms: bool) -> (f64, f64) {
    let base_terms = energy_terms(&base.energy);
    let terms = energy_terms(&out.energy);
    let mut max_energy = 0.0f64;
    for ((name, value), (_, reference)) in terms.iter().zip(&base_terms) {
        let diff = value - reference;
        max_energy = max_energy.max(diff.abs());
        if print_terms {
            println!("  {label}: d{name:<5} {diff:+.3e}");
        }
    }
    let grid_xc_diff = out.xc_grid_energy - base.xc_grid_energy;
    let atomic_diff = out.atomic_xc_correction() - base.atomic_xc_correction();
    println!(
        "  {label}: max |dE term|={max_energy:.3e} dE_xc_grid={grid_xc_diff:+.3e} dE_xc^(0)={atomic_diff:+.3e}"
    );

    let base_force = base.forces.total.clone();
    let rt = transpose(r);
    let force_back: Vec<[f64; 3]> = out
        .forces
        .total
        .iter()
        .map(|v| apply_rotation(&rt, *v))
        .collect();
    let df = max_force_change(&force_back, &base_force);

    let base_stress = base.stress.total;
    let mut stress_total_back = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            let mut sum = 0.0;
            for k in 0..3 {
                for l in 0..3 {
                    sum += rt[i][k] * out.stress.total[k][l] * rt[j][l];
                }
            }
            stress_total_back[i][j] = sum;
        }
    }
    let ds = max_stress_change(&stress_total_back, &base_stress);
    println!("  {label}: max |dF|={df:.3e} max |dS|={ds:.3e}");

    if print_terms {
        let base_force_terms = base.forces.terms();
        let rotated_force_terms = force_terms_back(r, &out.forces);
        for ((name, term), (_, base_term)) in
            rotated_force_terms.iter().zip(base_force_terms.iter())
        {
            let d = max_force_change(term, base_term);
            println!("    dF {name:<14} {d:.3e}");
        }
        let base_stress_terms = base.stress.terms();
        let rotated_stress_terms = stress_terms_back(r, &out.stress);
        for ((name, term), (_, base_term)) in
            rotated_stress_terms.iter().zip(base_stress_terms.iter())
        {
            let d = max_stress_change(term, base_term);
            println!("    dS {name:<18} {d:.3e}");
        }
    }
    (df, ds)
}

fn max_non_atomic_xc_force_term_change(r: &Matrix, base: &Output, out: &Output) -> f64 {
    let base_terms = base.forces.terms();
    let rotated = force_terms_back(r, &out.forces);
    rotated
        .iter()
        .zip(base_terms.iter())
        .filter(|((name, _), _)| *name != "AtomicXc")
        .map(|((_, term), (_, base_term))| max_force_change(term, base_term))
        .fold(0.0, f64::max)
}

fn max_non_quadrature_stress_term_change(r: &Matrix, base: &Output, out: &Output) -> f64 {
    let base_terms = base.stress.terms();
    let rotated = stress_terms_back(r, &out.stress);
    rotated
        .iter()
        .zip(base_terms.iter())
        .filter(|((name, _), _)| *name != "AtomicXcQuadrature")
        .map(|((_, term), (_, base_term))| max_stress_change(term, base_term))
        .fold(0.0, f64::max)
}

fn max_energy_term_change(a: &Output, b: &Output) -> f64 {
    energy_terms(&a.energy)
        .iter()
        .zip(energy_terms(&b.energy))
        .map(|((_, x), (_, y))| (x - y).abs())
        .fold(0.0, f64::max)
}

fn max_non_quadrature_energy_term_change(a: &Output, b: &Output) -> f64 {
    energy_terms(&a.energy)
        .iter()
        .zip(energy_terms(&b.energy))
        .filter(|((name, _), _)| !matches!(*name, "Uxc0" | "Uxc1" | "Utot"))
        .map(|((_, x), (_, y))| (x - y).abs())
        .fold(0.0, f64::max)
}

/// Small default case: H2 in a skewed cell with LSDA-PW; the grid and all non-quadrature terms
/// are rotation invariant.
#[test]
fn small_skewed_cell_lsda_is_rotation_invariant() {
    let mut base = h2();
    base.lattice = [[8.0, 0.4, 0.0], [0.0, 8.0, 0.7], [-0.5, 0.0, 8.0]];
    base.params.ngrid = Some([8, 8, 8]);
    base.params.grid_origin = Some([-4.0, -4.0, -4.0]);
    base.params.xc = XcFunctional::LsdaPw92;
    let rots = rotations();
    let mut cases = vec![base.clone()];
    cases.extend(rots.iter().map(|(_, r)| rotate_case(&base, r)));
    let outputs = run_forces_and_stress(&cases);
    let reference = &outputs[0];
    for (i, (label, r)) in rots.iter().enumerate() {
        let out = &outputs[i + 1];
        let (df, ds) = report(&format!("small LSDA rot {label}"), reference, out, r, false);
        assert!(df.is_finite() && ds.is_finite());
        let de = max_non_quadrature_energy_term_change(out, reference);
        assert!(
            de < GATE,
            "small LSDA rot {label}: energy term changes by {de:.3e}"
        );
        assert!(
            (out.xc_grid_energy - reference.xc_grid_energy).abs() < GATE,
            "small LSDA rot {label}: grid XC energy changes by {:.3e}",
            out.xc_grid_energy - reference.xc_grid_energy
        );
        let non_quadrature = (out.energy.total() - out.atomic_xc_correction())
            - (reference.energy.total() - reference.atomic_xc_correction());
        assert!(
            non_quadrature.abs() < GATE,
            "small LSDA rot {label}: Utot without the atomic XC correction changes by {non_quadrature:.3e}"
        );
        let df_terms = max_non_atomic_xc_force_term_change(r, reference, out);
        assert!(
            df_terms < GATE,
            "small LSDA rot {label}: force term changes by {df_terms:.3e}"
        );
        let ds_terms = max_non_quadrature_stress_term_change(r, reference, out);
        assert!(
            ds_terms < GATE,
            "small LSDA rot {label}: stress term changes by {ds_terms:.3e}"
        );
    }
}

/// Full table for the two functionals and two grid divisions, with every rotation. The LSDA
/// non-quadrature terms are gated at [`GATE`]; the PBE deviations are printed (they are recorded
/// as known gaps below and in the book issue).
#[test]
#[ignore = "heavy"]
fn skewed_diamond_rotation_invariance_table() {
    let rots = rotations();
    for grid in GRIDS {
        for xc in [XcFunctional::LsdaPw92, XcFunctional::GgaPbe] {
            let base = skewed_diamond(xc, grid);
            let mut cases = vec![base.clone()];
            cases.extend(rots.iter().map(|(_, r)| rotate_case(&base, r)));
            let outputs = run_forces_and_stress(&cases);
            let reference = &outputs[0];
            println!("=== xc={xc:?} grid={}x{}x{} ===", grid[0], grid[1], grid[2]);
            for (name, value) in energy_terms(&reference.energy) {
                println!("  base {name:<5} {value:+.12e}");
            }
            for (i, (label, r)) in rots.iter().enumerate() {
                let out = &outputs[i + 1];
                let (df, ds) = report(
                    &format!("{xc:?} grid {} rot {label}", grid[0]),
                    reference,
                    out,
                    r,
                    true,
                );
                assert!(df.is_finite() && ds.is_finite());
                if xc == XcFunctional::LsdaPw92 {
                    let de = max_non_quadrature_energy_term_change(out, reference);
                    assert!(
                        de < GATE,
                        "LSDA grid {} rot {label}: energy term changes by {de:.3e}",
                        grid[0]
                    );
                    assert!(
                        (out.xc_grid_energy - reference.xc_grid_energy).abs() < GATE,
                        "LSDA grid {} rot {label}: grid XC energy changes by {:.3e}",
                        grid[0],
                        out.xc_grid_energy - reference.xc_grid_energy
                    );
                    let non_quadrature = (out.energy.total() - out.atomic_xc_correction())
                        - (reference.energy.total() - reference.atomic_xc_correction());
                    assert!(
                        non_quadrature.abs() < GATE,
                        "LSDA grid {} rot {label}: Utot without the atomic XC correction changes by {non_quadrature:.3e}",
                        grid[0]
                    );
                    let df_terms = max_non_atomic_xc_force_term_change(r, reference, out);
                    assert!(
                        df_terms < GATE,
                        "LSDA grid {} rot {label}: force term changes by {df_terms:.3e}",
                        grid[0]
                    );
                    let ds_terms = max_non_quadrature_stress_term_change(r, reference, out);
                    assert!(
                        ds_terms < GATE,
                        "LSDA grid {} rot {label}: stress term changes by {ds_terms:.3e}",
                        grid[0]
                    );
                }
            }
        }
    }
}

/// Known gap: atom-centered atomic-density XC quadrature orientation is not rotation invariant;
/// see <https://github.com/shinaoka/ab-initio-common-rust-substrate/issues/17>.
#[test]
#[ignore = "heavy; known gap: atom-centered XC quadrature orientation (book#17)"]
fn skewed_diamond_lsda_full_rotation_invariance_known_gap() {
    let base = skewed_diamond(XcFunctional::LsdaPw92, [12, 12, 12]);
    let rots = rotations();
    let mut cases = vec![base.clone()];
    cases.extend(rots.iter().map(|(_, r)| rotate_case(&base, r)));
    let outputs = run_forces_and_stress(&cases);
    let reference = &outputs[0];
    for (i, (label, r)) in rots.iter().enumerate() {
        let out = &outputs[i + 1];
        let (df, ds) = report(&format!("LSDA full rot {label}"), reference, out, r, false);
        assert!(
            df < GATE,
            "LSDA full rot {label}: force changes by {df:.3e}"
        );
        assert!(
            ds < GATE,
            "LSDA full rot {label}: stress changes by {ds:.3e}"
        );
        let de = max_energy_term_change(out, reference);
        assert!(
            de < GATE,
            "LSDA full rot {label}: energy term changes by {de:.3e}"
        );
    }
}

/// Measurement helper for book#17: LSDA skew-diamond rotation deviation for every Lebedev order
/// of the extended setting (grid 12x12x12, the cell of the known-gap test). Prints the per-term
/// maxima over the three rotations and the base-energy change against the default 590.
/// The three rotations understate the worst case at high order: over 32 rotations the worst
/// `max abs ΔUtot` is about 9.6e-7 Ha at 2030, 5.0e-6 Ha at 974 and 7.9e-6 Ha at 770
/// (against 1.6e-7, 3.4e-6 and 3.3e-6 Ha for the three rotations).
#[test]
#[ignore = "heavy; Lebedev-order measurement for book#17"]
fn skewed_diamond_lsda_lebedev_order_table() {
    let orders = [590usize, 770, 974, 1202, 1454, 1730, 2030];
    let rots = rotations();
    let grid = [12usize, 12, 12];
    let mut default_base = None;
    for &n in &orders {
        let mut base = skewed_diamond(XcFunctional::LsdaPw92, grid);
        base.params.n_lebedev = n;
        let mut cases = vec![base.clone()];
        cases.extend(rots.iter().map(|(_, r)| rotate_case(&base, r)));
        let outputs = run_forces_and_stress(&cases);
        let reference = &outputs[0];
        let base_terms = energy_terms(&reference.energy);
        if n == 590 {
            default_base = Some((
                reference.energy,
                reference.xc_grid_energy,
                reference.atomic_xc_correction(),
            ));
        }
        let mut max_energy_terms = [0.0f64; 10];
        let mut max_force_terms = [0.0f64; 9];
        let mut max_stress_terms = [0.0f64; 14];
        let mut max_df = 0.0f64;
        let mut max_ds = 0.0f64;
        for (i, (_, r)) in rots.iter().enumerate() {
            let out = &outputs[i + 1];
            for (j, ((_, value), (_, base_value))) in energy_terms(&out.energy)
                .iter()
                .zip(base_terms.iter())
                .enumerate()
            {
                max_energy_terms[j] = max_energy_terms[j].max((value - base_value).abs());
            }
            let rt = transpose(r);
            let force_back: Vec<[f64; 3]> = out
                .forces
                .total
                .iter()
                .map(|v| apply_rotation(&rt, *v))
                .collect();
            max_df = max_df.max(max_force_change(&force_back, &reference.forces.total));
            let rotated_force_terms = force_terms_back(r, &out.forces);
            for (k, ((_, term), (_, base_term))) in rotated_force_terms
                .iter()
                .zip(reference.forces.terms().iter())
                .enumerate()
            {
                max_force_terms[k] = max_force_terms[k].max(max_force_change(term, base_term));
            }
            let mut stress_back = [[0.0; 3]; 3];
            for a in 0..3 {
                for b in 0..3 {
                    let mut sum = 0.0;
                    for k in 0..3 {
                        for l in 0..3 {
                            sum += rt[a][k] * out.stress.total[k][l] * rt[b][l];
                        }
                    }
                    stress_back[a][b] = sum;
                }
            }
            max_ds = max_ds.max(max_stress_change(&stress_back, &reference.stress.total));
            let rotated_stress_terms = stress_terms_back(r, &out.stress);
            for (k, ((_, term), (_, base_term))) in rotated_stress_terms
                .iter()
                .zip(reference.stress.terms().iter())
                .enumerate()
            {
                max_stress_terms[k] = max_stress_terms[k].max(max_stress_change(term, base_term));
            }
        }
        println!("=== N={n} grid {}x{}x{} ===", grid[0], grid[1], grid[2]);
        for (j, (name, _)) in base_terms.iter().enumerate() {
            println!(
                "  energy {name:<5} max|rot diff| {:.6e}",
                max_energy_terms[j]
            );
        }
        println!("  max |dF| {max_df:.6e} max |dS| {max_ds:.6e}");
        for (k, (name, _)) in reference.forces.terms().iter().enumerate() {
            println!(
                "  force  {name:<14} max|rot diff| {:.6e}",
                max_force_terms[k]
            );
        }
        for (k, (name, _)) in reference.stress.terms().iter().enumerate() {
            println!(
                "  stress {name:<18} max|rot diff| {:.6e}",
                max_stress_terms[k]
            );
        }
        if let Some((default_energy, default_grid, default_correction)) = default_base {
            println!(
                "  base Utot {:.12e} dUtot_vs_590 {:+.6e}",
                reference.energy.total(),
                reference.energy.total() - default_energy.total()
            );
            println!(
                "  base Uxc0 {:.12e} dUxc0_vs_590 {:+.6e}",
                reference.energy.u_xc0,
                reference.energy.u_xc0 - default_energy.u_xc0
            );
            println!(
                "  base Uxc1 {:.12e} dUxc1_vs_590 {:+.6e}",
                reference.energy.u_xc1,
                reference.energy.u_xc1 - default_energy.u_xc1
            );
            println!(
                "  base E_xc_grid {:.12e} dE_xc_grid_vs_590 {:+.6e}",
                reference.xc_grid_energy,
                reference.xc_grid_energy - default_grid
            );
            println!(
                "  base atomic_corr {:.12e} d_corr_vs_590 {:+.6e}",
                reference.atomic_xc_correction(),
                reference.atomic_xc_correction() - default_correction
            );
        }
    }
}

/// Rotation gate for the default Voronoi-neighbour GGA gradient rule (book#18). The atom-centered
/// XC terms of book#17 are excluded, as in the LSDA control.
#[test]
#[ignore = "heavy"]
fn skewed_diamond_pbe_rotation_invariance() {
    let rots = rotations();
    for grid in GRIDS {
        let base = skewed_diamond(XcFunctional::GgaPbe, grid);
        let mut cases = vec![base.clone()];
        cases.extend(rots.iter().map(|(_, r)| rotate_case(&base, r)));
        let outputs = run_forces_and_stress(&cases);
        let reference = &outputs[0];
        for (i, (label, r)) in rots.iter().enumerate() {
            let out = &outputs[i + 1];
            let (df, ds) = report(
                &format!("PBE full grid {} rot {label}", grid[0]),
                reference,
                out,
                r,
                false,
            );
            assert!(df.is_finite() && ds.is_finite());
            let de = max_non_quadrature_energy_term_change(out, reference);
            assert!(
                de < GATE,
                "PBE full grid {} rot {label}: energy term changes by {de:.3e}",
                grid[0]
            );
            assert!(
                (out.xc_grid_energy - reference.xc_grid_energy).abs() < GATE,
                "PBE full grid {} rot {label}: grid XC energy changes by {:.3e}",
                grid[0],
                out.xc_grid_energy - reference.xc_grid_energy
            );
            let non_quadrature = (out.energy.total() - out.atomic_xc_correction())
                - (reference.energy.total() - reference.atomic_xc_correction());
            assert!(
                non_quadrature.abs() < GATE,
                "PBE full grid {} rot {label}: Utot without the atomic XC correction changes by {non_quadrature:.3e}",
                grid[0]
            );
            let df_terms = max_non_atomic_xc_force_term_change(r, reference, out);
            assert!(
                df_terms < GATE,
                "PBE full grid {} rot {label}: force term changes by {df_terms:.3e}",
                grid[0]
            );
            let ds_terms = max_non_quadrature_stress_term_change(r, reference, out);
            assert!(
                ds_terms < GATE,
                "PBE full grid {} rot {label}: stress term changes by {ds_terms:.3e}",
                grid[0]
            );
        }
    }
}

/// The 27-point comparison option is not rotation invariant: the 27 monomials are not closed under
/// rotation, and its gradient error is second order in the grid spacing. The anisotropic Gaussian
/// field turns with the grid as in the SCF rotation: the rotated-grid fit is evaluated on the
/// unrotated stencil values (the co-rotated field's values), its gradient is rotated back with
/// `transpose(r)`, and compared with the unrotated fit's gradient `g0`.
#[test]
fn fit_27_gradient_orientation_error_scales_with_grid_spacing() {
    let lattice = [[3.46, 3.33, 0.11], [3.29, 0.09, 3.42], [0.08, 3.38, 3.31]];
    let rots = rotations();
    let center = [0.37, -0.21, 0.13];
    let point = [0.13, 0.07, -0.11];
    let a = [[1.3, 0.4, -0.2], [0.4, 0.9, 0.3], [-0.2, 0.3, 1.1]];
    let field = |r: [f64; 3]| -> f64 {
        let d = [r[0] - center[0], r[1] - center[1], r[2] - center[2]];
        let q: f64 = (0..3)
            .map(|i| (0..3).map(|j| d[i] * a[i][j] * d[j]).sum::<f64>())
            .sum();
        (-q).exp()
    };
    let stencil = |h: &Matrix| -> [f64; 27] {
        let mut s = [0.0; 27];
        let mut m = 0;
        for j in -1..=1 {
            for k in -1..=1 {
                for l in -1..=1 {
                    let p = [
                        j as f64 * h[0][0] + k as f64 * h[1][0] + l as f64 * h[2][0] + point[0],
                        j as f64 * h[0][1] + k as f64 * h[1][1] + l as f64 * h[2][1] + point[1],
                        j as f64 * h[0][2] + k as f64 * h[1][2] + l as f64 * h[2][2] + point[2],
                    ];
                    s[m] = field(p);
                    m += 1;
                }
            }
        }
        s
    };
    let mut previous = f64::INFINITY;
    for n in [12usize, 18, 24] {
        let h0 = lattice.map(|v| v.map(|x| x / n as f64));
        let fit0 = GgaGradient::from_step_vectors(h0, GgaGradientRule::Fit27).unwrap();
        let g0 = fit0.eval_stencil(&stencil(&h0));
        let mut diff = 0.0f64;
        for (_, r) in &rots {
            let hr = h0.map(|v| apply_rotation(r, v));
            let fitr = GgaGradient::from_step_vectors(hr, GgaGradientRule::Fit27).unwrap();
            let gr = fitr.eval_stencil(&stencil(&h0));
            let gr_back = apply_rotation(&transpose(r), gr);
            for i in 0..3 {
                diff = diff.max((gr_back[i] - g0[i]).abs());
            }
        }
        println!("gradient fit n={n}: max rotation difference {diff:.3e}");
        assert!(diff.is_finite());
        assert!(
            diff < previous,
            "gradient fit orientation error did not decrease: {diff:.3e} after {previous:.3e}"
        );
        previous = diff;
    }
}
