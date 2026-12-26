use std::f64::consts::TAU;

use sphaira_atomdata::real_ylm;

use super::*;

#[test]
fn real_gaunt_matches_spherical_quadrature_up_to_l3() {
    let table = RealGauntTable::new(3, 3);
    // Exact Gauss–Legendre in cos(theta) (order 16 integrates degree <= 31 exactly)
    // and uniform trapezoidal rule in phi (order 32 integrates trig degree <= 31 exactly).
    let gl = tsci_specials::roots_legendre(16).unwrap();
    let n_phi = 32usize;
    let d_phi = TAU / (n_phi as f64);

    let mut dirs = Vec::new();
    let mut weights = Vec::new();
    for (&z, &wz) in gl.nodes().iter().zip(gl.weights()) {
        let sin_t = (1.0 - z * z).max(0.0).sqrt();
        for ip in 0..n_phi {
            let phi = (ip as f64) * d_phi;
            let (sp, cp) = phi.sin_cos();
            dirs.push([sin_t * cp, sin_t * sp, z]);
            weights.push(wz * d_phi);
        }
    }

    let ylms: Vec<Vec<Vec<f64>>> = (0..=6)
        .map(|l| dirs.iter().map(|&d| real_ylm(l, d)).collect())
        .collect();

    for l1 in 0usize..=3 {
        for l2 in 0usize..=3 {
            let l_min = l1.abs_diff(l2);
            let mut big_l = l_min;
            while big_l <= l1 + l2 {
                let mut dense = vec![vec![vec![0.0; 2 * big_l + 1]; 2 * l2 + 1]; 2 * l1 + 1];
                for e in table.entries(l1, l2, big_l) {
                    dense[e.mu1][e.mu2][e.lambda] = e.coeff;
                }
                for mu1 in 0..(2 * l1 + 1) {
                    for mu2 in 0..(2 * l2 + 1) {
                        for lambda in 0..(2 * big_l + 1) {
                            let quad: f64 = weights
                                .iter()
                                .enumerate()
                                .map(|(q, &w)| {
                                    w * ylms[l1][q][mu1] * ylms[l2][q][mu2] * ylms[big_l][q][lambda]
                                })
                                .sum();
                            let got = dense[mu1][mu2][lambda];
                            assert!(
                                (got - quad).abs() < 1e-13,
                                "mismatch at ({l1},{mu1}; {l2},{mu2}; {big_l},{lambda}): got={got}, quad={quad}"
                            );
                        }
                    }
                }
                big_l += 2;
            }
        }
    }
}

#[test]
fn damping_factor_derivative_matches_finite_difference() {
    let rc = 10.0;
    let h = 1e-6;
    for d in [8.5, 9.0, 9.25, 9.5, 9.75, 9.999, 10.0, 10.5] {
        let fd = (damping_factor(d + h, rc) - damping_factor(d - h, rc)) / (2.0 * h);
        let got = damping_factor_derivative(d, rc);
        assert!(
            (got - fd).abs() < 1e-8,
            "damping derivative at d={d}: got={got}, fd={fd}"
        );
    }
}

#[test]
fn damping_factor_c2_continuity_and_endpoints() {
    let rc = 10.0;
    assert_eq!(damping_factor(0.0, rc), 1.0);
    assert_eq!(damping_factor(rc - 1.0, rc), 1.0);
    assert!((damping_factor(rc - 0.5, rc) - 0.5).abs() < 1e-15);
    assert_eq!(damping_factor(rc, rc), 0.0);
    assert_eq!(damping_factor(rc + 1.0, rc), 0.0);

    // Check continuity of value, 1st derivative, and 2nd derivative at both ends via finite diff.
    // Note: f''' jumps at both ends, so centered d2 has O(h) = 10*h truncation error.
    let h = 1e-5;
    for boundary in [rc - 1.0, rc] {
        let f_m = damping_factor(boundary - h, rc);
        let f_0 = damping_factor(boundary, rc);
        let f_p = damping_factor(boundary + h, rc);
        let d1 = (f_p - f_m) / (2.0 * h);
        let d2 = (f_p - 2.0 * f_0 + f_m) / (h * h);
        assert!(d1.abs() < 1e-9, "d1 at {boundary} = {d1}");
        assert!(d2.abs() < 2e-4, "d2 at {boundary} = {d2}");
    }
}
