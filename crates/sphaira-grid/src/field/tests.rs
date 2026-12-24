use std::f64::consts::TAU;
use std::sync::Arc;

use num_complex::Complex;
use sphaira_comm::{Comm, SelfComm, SimComm, SpeciesId, Spin};
use sphaira_structure::Structure;

use super::*;
use crate::test_util::max_finite_residual;

fn test_spec(divs: [usize; 3]) -> Arc<GridSpec> {
    let s = Structure::new(
        [[6.0, 0.5, 0.0], [0.2, 5.5, -0.3], [0.0, 0.4, 7.0]],
        vec![[0.0, 0.0, 0.0]],
        vec![SpeciesId::new(0)],
        vec![[0.5, 0.5]],
    )
    .unwrap();
    Arc::new(GridSpec::from_divisions(&s, divs, None).unwrap())
}

#[test]
fn reciprocal_gather_preserves_global_order() {
    for divs in [[5, 7, 5], [2, 1, 5]] {
        let spec = test_spec(divs);
        for spectrum in [SpectrumKind::Full, SpectrumKind::HalfLastAxis] {
            let partition = Arc::new(
                GridPartition::with_process_grid(spectrum.recip_divisions(divs), [3, 2]).unwrap(),
            );
            let full = [0.0, 1000.0].map(|base| {
                (0..partition.n_points())
                    .map(|i| Complex::new(base + i as f64, -(i as f64)))
                    .collect::<Vec<_>>()
            });
            SimComm::run(6, |comm| {
                let field = RecipField::scatter_from_full(
                    Arc::clone(&spec),
                    Arc::clone(&partition),
                    comm.rank(),
                    spectrum,
                    GIndexConvention::OpenMx,
                    &[&full[0], &full[1]],
                )
                .unwrap();
                for (s, expected) in full.iter().enumerate() {
                    assert_eq!(&field.gather_full(comm, Spin::new(s)).unwrap(), expected);
                }
            });
        }
    }
}

/// Direct O(N^2) 3D forward normalized DFT for tiny test grids to check Parseval and conjugate weights.
fn naive_dft_normalized(divs: [usize; 3], real: &[f64]) -> Vec<Complex<f64>> {
    let [n0, n1, n2] = divs;
    let ng = n0 * n1 * n2;
    let inv_ng = 1.0 / (ng as f64);
    let mut out = vec![Complex::new(0.0, 0.0); ng];
    for k0 in 0..n0 {
        for k1 in 0..n1 {
            for k2 in 0..n2 {
                let mut acc = Complex::new(0.0, 0.0);
                for i0 in 0..n0 {
                    for i1 in 0..n1 {
                        for i2 in 0..n2 {
                            let phase = -TAU
                                * ((k0 * i0) as f64 / n0 as f64
                                    + (k1 * i1) as f64 / n1 as f64
                                    + (k2 * i2) as f64 / n2 as f64);
                            let idx = (i0 * n1 + i1) * n2 + i2;
                            acc += Complex::from_polar(real[idx], phase);
                        }
                    }
                }
                out[(k0 * n1 + k1) * n2 + k2] = acc * inv_ng;
            }
        }
    }
    out
}

#[test]
fn g_index_convention_even_and_odd_matches_spec() {
    // grid-poisson-xc.md §3.1 & §7:
    // N = 16 (even): OpenMx and Symmetric agree identically.
    for kappa in 0..16 {
        assert_eq!(
            GIndexConvention::OpenMx.map_index(kappa, 16),
            GIndexConvention::Symmetric.map_index(kappa, 16)
        );
    }
    assert_eq!(GIndexConvention::OpenMx.map_index(8, 16), -8);

    // N = 15 (odd): differ ONLY at kappa = (15 - 1)/2 = 7.
    for kappa in 0..15 {
        let omx = GIndexConvention::OpenMx.map_index(kappa, 15);
        let sym = GIndexConvention::Symmetric.map_index(kappa, 15);
        if kappa == 7 {
            assert_eq!(omx, -8);
            assert_eq!(sym, 7);
        } else {
            assert_eq!(omx, sym);
        }
    }
}

#[test]
fn half_spectrum_conjugate_weights_match_full_spectrum_and_parseval() {
    // Verify for both even and odd last axis, and both GIndexConventions, across P = 1, 2, 3, 5
    // on a skewed cell (exercises Nyquist planes and odd-N asymmetric boundary modes).
    for divs in [[4, 3, 4], [3, 4, 5]] {
        let spec = test_spec(divs);
        let ng = spec.n_points();
        let a_real: Vec<f64> = (0..ng).map(|i| ((i as f64) * 0.37).sin() + 0.2).collect();
        let b_real: Vec<f64> = (0..ng).map(|i| ((i as f64) * 0.53).cos() - 0.1).collect();

        // Parseval in normalized convention: (1/N_g) sum_n a_n b_n == sum_G conj(a~_G) b~_G.
        let real_avg_dot: f64 =
            a_real.iter().zip(&b_real).map(|(a, b)| a * b).sum::<f64>() / (ng as f64);

        let a_full = naive_dft_normalized(divs, &a_real);
        let b_full = naive_dft_normalized(divs, &b_real);

        let [n0, n1, n2] = divs;
        let n2_half = n2 / 2 + 1;
        let mut a_half = Vec::with_capacity(n0 * n1 * n2_half);
        let mut b_half = Vec::with_capacity(n0 * n1 * n2_half);
        for k0 in 0..n0 {
            for k1 in 0..n1 {
                for k2 in 0..n2_half {
                    let idx = (k0 * n1 + k1) * n2 + k2;
                    a_half.push(a_full[idx]);
                    b_half.push(b_full[idx]);
                }
            }
        }

        let metric = |_k: [isize; 3], g: [f64; 3]| {
            let g2 = g[0] * g[0] + g[1] * g[1] + g[2] * g[2];
            (g2 + 0.25) / (g2 + 0.01)
        };

        for conv in [GIndexConvention::OpenMx, GIndexConvention::Symmetric] {
            let full_part = Arc::new(GridPartition::new(divs, 1).unwrap());
            let fa = RecipField::from_data(
                Arc::clone(&spec),
                Arc::clone(&full_part),
                0,
                1,
                SpectrumKind::Full,
                conv,
                a_full.clone(),
            )
            .unwrap();
            let fb = RecipField::from_data(
                Arc::clone(&spec),
                Arc::clone(&full_part),
                0,
                1,
                SpectrumKind::Full,
                conv,
                b_full.clone(),
            )
            .unwrap();
            let full_ip = fa.inner_product(&SelfComm, &fb).unwrap();
            assert!((full_ip - real_avg_dot).abs() < 1e-12);
            let full_wip = fa.weighted_inner_product(&SelfComm, &fb, metric).unwrap();

            for p in [1, 2, 3, 5] {
                let results = SimComm::run(p, |comm| {
                    let r = comm.rank();
                    let hdivs = SpectrumKind::HalfLastAxis.recip_divisions(divs);
                    let hpart = Arc::new(GridPartition::new(hdivs, p).unwrap());
                    let mut la = Vec::with_capacity(hpart.local_len(r));
                    let mut lb = Vec::with_capacity(hpart.local_len(r));
                    for g in hpart.local_indices(r) {
                        la.push(a_half[g.index()]);
                        lb.push(b_half[g.index()]);
                    }
                    let ha = RecipField::from_data(
                        Arc::clone(&spec),
                        Arc::clone(&hpart),
                        r,
                        1,
                        SpectrumKind::HalfLastAxis,
                        conv,
                        la,
                    )
                    .unwrap();
                    let hb = RecipField::from_data(
                        Arc::clone(&spec),
                        Arc::clone(&hpart),
                        r,
                        1,
                        SpectrumKind::HalfLastAxis,
                        conv,
                        lb,
                    )
                    .unwrap();

                    let ip = ha.inner_product(comm, &hb).unwrap();
                    let wip = ha.weighted_inner_product(comm, &hb, metric).unwrap();

                    // Named mixing conversion roundtrip and scaling by N_g^2 in inner product.
                    let ma = ha.to_mixing_unnormalized();
                    let mb = hb.to_mixing_unnormalized();
                    let mix_wip = ma.weighted_inner_product(comm, &mb, metric).unwrap();
                    let back = RecipField::from_mixing_unnormalized(&ma);
                    let max_rt = max_finite_residual(
                        back.spin_slice(Spin::new(0))
                            .iter()
                            .zip(ha.spin_slice(Spin::new(0)))
                            .map(|(x, y)| (*x - *y).norm()),
                    );
                    (ip, wip, mix_wip, max_rt)
                });

                for (ip, wip, mix_wip, max_rt) in results {
                    assert!(
                        (ip - full_ip).abs() < 1e-12,
                        "P={p}, divs={divs:?}, conv={conv:?}: {ip} vs {full_ip}"
                    );
                    assert!(
                        (wip - full_wip).abs() < 1e-12,
                        "P={p}, divs={divs:?}, conv={conv:?}: {wip} vs {full_wip}"
                    );
                    let expected_mix_wip = full_wip * (ng as f64) * (ng as f64);
                    assert!(
                        (mix_wip - expected_mix_wip).abs() / expected_mix_wip.abs().max(1.0)
                            < 1e-12
                    );
                    assert!(max_rt < 1e-14);
                }
            }
        }
    }
}

#[test]
fn real_field_gather_and_inner_product_identical_across_rank_counts() {
    let spec = test_spec([4, 3, 5]);
    let ng = spec.n_points();
    let s0: Vec<f64> = (0..ng).map(|i| (i as f64 * 0.13).sin()).collect();
    let s1: Vec<f64> = (0..ng).map(|i| (i as f64 * 0.29).cos()).collect();
    let ref_ip: f64 = s0.iter().map(|x| x * x).sum::<f64>() + s1.iter().map(|x| x * x).sum::<f64>();
    let ref_int0: f64 = spec.voxel_volume() * s0.iter().sum::<f64>();

    for p in [1, 2, 3, 5] {
        let out = SimComm::run(p, |comm| {
            let part = Arc::new(GridPartition::new(spec.divisions(), p).unwrap());
            let f = RealField::scatter_from_full(Arc::clone(&spec), part, comm.rank(), &[&s0, &s1])
                .unwrap();
            let ip = f.inner_product(comm, &f).unwrap();
            let int0 = f.integral(comm, Spin::new(0)).unwrap();
            let full0 = f.gather_full(comm, Spin::new(0)).unwrap();
            let full1 = f.gather_full(comm, Spin::new(1)).unwrap();
            (ip, int0, full0, full1)
        });
        for (ip, int0, full0, full1) in out {
            assert!((ip - ref_ip).abs() < 1e-12);
            assert!((int0 - ref_int0).abs() < 1e-12);
            assert_eq!(full0, s0);
            assert_eq!(full1, s1);
        }
    }
}

#[test]
fn apply_real_multiplier_half_spectrum_matches_full_spectrum_after_ifft() {
    use crate::poisson::{LocalPoissonSolver, PoissonConfig, PoissonSolver};

    let multiplier = |k: [isize; 3], g: [f64; 3]| {
        if k == [0, 0, 0] {
            0.5
        } else {
            let g2 = g[0] * g[0] + g[1] * g[1] + g[2] * g[2];
            ((g2 + 0.01) / (g2 + 0.25)).sqrt()
        }
    };

    for divs in [[4, 3, 4], [3, 4, 5]] {
        let spec = test_spec(divs);
        let ng = spec.n_points();
        let s0: Vec<f64> = (0..ng).map(|i| ((i as f64) * 0.41).sin() + 0.3).collect();
        let s1: Vec<f64> = (0..ng).map(|i| ((i as f64) * 0.27).cos() - 0.2).collect();

        for conv in [GIndexConvention::OpenMx, GIndexConvention::Symmetric] {
            let cfg = PoissonConfig {
                g_convention: conv,
                ..PoissonConfig::default()
            };
            let part1 = Arc::new(GridPartition::new(divs, 1).unwrap());
            let real1 =
                RealField::scatter_from_full(Arc::clone(&spec), Arc::clone(&part1), 0, &[&s0, &s1])
                    .unwrap();
            let mut full_solver =
                LocalPoissonSolver::with_spectrum(Arc::clone(&spec), cfg, SpectrumKind::Full)
                    .unwrap();
            let mut full_recip = full_solver.forward_fft(&SelfComm, &real1).unwrap();
            full_recip.apply_real_multiplier_mut(multiplier);
            let full_back = full_solver
                .inverse_fft(&SelfComm, &full_recip, Arc::clone(&part1))
                .unwrap();

            for p in [1, 2, 3, 5] {
                let results = SimComm::run(p, |comm| {
                    let part = Arc::new(GridPartition::new(divs, p).unwrap());
                    let real = RealField::scatter_from_full(
                        Arc::clone(&spec),
                        Arc::clone(&part),
                        comm.rank(),
                        &[&s0, &s1],
                    )
                    .unwrap();
                    let mut half_solver = LocalPoissonSolver::with_spectrum(
                        Arc::clone(&spec),
                        cfg,
                        SpectrumKind::HalfLastAxis,
                    )
                    .unwrap();
                    let mut mix_recip = half_solver
                        .forward_fft(comm, &real)
                        .unwrap()
                        .into_mixing_unnormalized();
                    // Exercise two-spin MixingRecipField linear ops: (2 * x - x) == x.
                    let orig = mix_recip.clone();
                    mix_recip.scale_mut(2.0);
                    mix_recip.axpy_mut(-1.0, &orig).unwrap();
                    mix_recip.apply_real_multiplier_mut(multiplier);
                    let half_back = half_solver
                        .inverse_fft(comm, &mix_recip.into_normalized(), Arc::clone(&part))
                        .unwrap();
                    (
                        half_back.gather_full(comm, Spin::new(0)).unwrap(),
                        half_back.gather_full(comm, Spin::new(1)).unwrap(),
                    )
                });
                for (got0, got1) in results {
                    for (got, expected) in [
                        (got0.as_slice(), full_back.spin_slice(Spin::new(0))),
                        (got1.as_slice(), full_back.spin_slice(Spin::new(1))),
                    ] {
                        let max_err = max_finite_residual(
                            got.iter().zip(expected).map(|(a, b)| (a - b).abs()),
                        );
                        assert!(
                            max_err < 1e-12,
                            "divs={divs:?}, conv={conv:?}, P={p}: max_err={max_err:e}"
                        );
                    }
                }
            }
        }
    }
}
