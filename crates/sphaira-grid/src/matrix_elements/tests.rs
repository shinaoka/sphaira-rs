use std::path::Path;
use std::sync::Arc;

use sphaira_atomdata::SpeciesData;
use sphaira_blocks::{BlockMatrix, col_major_index};
use sphaira_comm::{Comm, SelfComm, SimComm, SpeciesId, Spin};
use sphaira_structure::{AtomPartition, OrbitalLayout, PairGraph, Structure};

use crate::density::build_electron_density;
use crate::error::GridError;
use crate::field::RealField;
use crate::matrix_elements::{
    build_grid_matrix_elements, build_grid_matrix_elements_add_into,
    build_grid_matrix_elements_into, eval_grid_matrix_elements_into, matrix_element_pair_into,
};
use crate::partition::GridPartition;
use crate::plans::SpherePlan;
use crate::spec::GridSpec;
use crate::spheres::{AtomSpheres, OrbitalPrecision};
use crate::test_util::max_finite_residual;

fn dft_data_dir() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/DFT_DATA19")
}

fn load_h_species() -> SpeciesData {
    let data = dft_data_dir();
    SpeciesData::from_files(
        "H5.0-s1",
        false,
        &data.join("PAO"),
        &data.join("VPS/H_PBE19.vps"),
    )
    .unwrap()
}

fn load_c_species() -> SpeciesData {
    let data = dft_data_dir();
    SpeciesData::from_files(
        "C5.0-s1p1",
        false,
        &data.join("PAO"),
        &data.join("VPS/C_PBE19.vps"),
    )
    .unwrap()
}

#[test]
fn matrix_element_pair_kernel_matches_direct_sum() {
    let n_i = 2;
    let n_j = 3;
    let n_pts = 4;
    let dv = 0.125;
    let phi_i = vec![1.0, -0.5, 0.25, 0.75, -1.2, 0.3, 0.6, -0.9];
    let phi_j = vec![
        0.4, -0.2, 0.8, -0.5, 1.1, 0.2, 0.3, 0.7, -0.6, 1.3, -0.4, 0.5,
    ];
    let pot = vec![-0.7, 1.4, 0.3, -2.1];
    let mut out = vec![99.0; n_i * n_j]; // overwritten without reading

    matrix_element_pair_into(n_i, n_j, n_pts, &phi_i, &phi_j, &pot, dv, &mut out).unwrap();

    for a in 0..n_i {
        for b in 0..n_j {
            let mut expected = 0.0;
            for q in 0..n_pts {
                expected += dv * phi_i[q * n_i + a] * pot[q] * phi_j[q * n_j + b];
            }
            let got = out[col_major_index(a, b, n_i)];
            assert!(
                (got - expected).abs() < 1e-14,
                "({a}, {b}): got {got} expected {expected}"
            );
        }
    }
}

#[test]
fn exact_adjoint_identity_for_random_potential_and_both_precisions() {
    // Issue #29 gate: Tr(ρ V) == ΔV Σ n V to < 1e-12 relative for a deterministic pseudo-random
    // potential, for both F64 and F32 orbital precisions, n_spin = 1 and n_spin = 2, and a skewed
    // periodic cell with multi-image overlaps.
    let species = vec![load_c_species(), load_h_species()];
    let lattice = [[11.0, 0.6, 0.0], [0.3, 10.8, -0.4], [-0.2, 0.5, 10.6]];
    let s = Structure::new(
        lattice,
        vec![[0.1, 0.2, 0.3], [2.3, -0.4, 0.8], [-1.5, 1.7, -0.6]],
        vec![SpeciesId::new(0), SpeciesId::new(1), SpeciesId::new(1)],
        vec![[2.0, 2.0], [0.5, 0.5], [0.5, 0.5]],
    )
    .unwrap();
    let spec = Arc::new(GridSpec::from_divisions(&s, [16, 15, 14], None).unwrap());
    let layout = Arc::new(OrbitalLayout::new(&s, &species).unwrap());
    let graph = Arc::new(PairGraph::from_species(&s, &species).unwrap());

    // Deterministic LCG pseudo-random potential on the full grid for 2 spins.
    let mut state = 0x1234_5678_9abc_def0u64;
    let mut next_f64 = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let u = ((state >> 11) as f64) / ((1u64 << 53) as f64);
        2.0 * u - 1.0
    };
    let full_v0: Vec<f64> = (0..spec.n_points()).map(|_| next_f64()).collect();
    let full_v1: Vec<f64> = (0..spec.n_points()).map(|_| next_f64()).collect();

    for n_spin in [1usize, 2] {
        for precision in [OrbitalPrecision::F64, OrbitalPrecision::F32] {
            for &p_ranks in &[1usize, 2, 3, 5] {
                SimComm::run(p_ranks, |comm| {
                    let rank = comm.rank();
                    let atom_part =
                        Arc::new(AtomPartition::new(&s, &layout, &graph, p_ranks).unwrap());
                    let gpart = Arc::new(GridPartition::new(spec.divisions(), p_ranks).unwrap());
                    let spheres = AtomSpheres::new(
                        Arc::clone(&spec),
                        &s,
                        &species,
                        Arc::clone(&atom_part),
                        rank,
                        precision,
                    )
                    .unwrap();
                    let plan = SpherePlan::build(comm, Arc::clone(&gpart), &spheres).unwrap();

                    // Build deterministic non-trivial ρ.
                    let mut rho = BlockMatrix::<f64>::zeros(
                        Arc::clone(&graph),
                        Arc::clone(&layout),
                        Arc::clone(&atom_part),
                        rank,
                        n_spin,
                    )
                    .unwrap();
                    for (li, &p) in rho.local_pairs().to_vec().iter().enumerate() {
                        let (n_i, n_j) = rho.block_shape(p);
                        for spin_idx in 0..n_spin {
                            let blk = rho.local_block_mut(Spin::new(spin_idx), li);
                            for (k, slot) in blk.iter_mut().enumerate().take(n_i * n_j) {
                                *slot = ((p.index() * 31 + k * 7 + spin_idx * 13 + 1) as f64).cos()
                                    * 0.25;
                            }
                        }
                    }

                    let full_refs: Vec<&[f64]> = if n_spin == 1 {
                        vec![full_v0.as_slice()]
                    } else {
                        vec![full_v0.as_slice(), full_v1.as_slice()]
                    };
                    let potential =
                        RealField::scatter_from_full(Arc::clone(&spec), gpart, rank, &full_refs)
                            .unwrap();

                    let density =
                        build_electron_density(comm, &s, &species, &spheres, &plan, &rho).unwrap();
                    let h_grid = build_grid_matrix_elements(
                        comm,
                        &s,
                        &species,
                        Arc::clone(&graph),
                        Arc::clone(&layout),
                        &spheres,
                        &plan,
                        &potential,
                    )
                    .unwrap();

                    // H_grid must be Hermitian for every real potential.
                    let herm = h_grid.hermiticity_report(comm).unwrap();
                    assert!(
                        herm.max_abs_error < 1e-13,
                        "H_grid Hermiticity violated: max_abs_error={:.3e}",
                        herm.max_abs_error
                    );

                    // Adjoint identity: Tr(ρ V_grid) == ΔV Σ n V (overall and per spin).
                    let lhs = rho.inner_product(&h_grid, comm).unwrap();
                    let rhs =
                        spec.voxel_volume() * density.inner_product(comm, &potential).unwrap();
                    let rel_err = (lhs - rhs).abs() / lhs.abs().max(rhs.abs()).max(1e-30);
                    assert!(
                        rel_err < 1e-12,
                        "n_spin={n_spin} prec={precision:?} P={p_ranks}: lhs={lhs:.15e} rhs={rhs:.15e} rel_err={rel_err:.3e}"
                    );
                });
            }
        }
    }
}

#[test]
fn matrix_elements_rank_independence_bitwise_repeatability_and_add_into() {
    let species = vec![load_c_species(), load_h_species()];
    let lattice = [[11.0, 0.6, 0.0], [0.3, 10.8, -0.4], [-0.2, 0.5, 10.6]];
    let s = Structure::new(
        lattice,
        vec![[0.1, 0.2, 0.3], [2.3, -0.4, 0.8]],
        vec![SpeciesId::new(0), SpeciesId::new(1)],
        vec![[2.0, 2.0], [0.5, 0.5]],
    )
    .unwrap();
    let spec = Arc::new(GridSpec::from_divisions(&s, [15, 14, 16], None).unwrap());
    let layout = Arc::new(OrbitalLayout::new(&s, &species).unwrap());
    let graph = Arc::new(PairGraph::from_species(&s, &species).unwrap());
    let full_v0: Vec<f64> = (0..spec.n_points())
        .map(|i| ((i as f64) * 0.37).sin())
        .collect();
    let full_v1: Vec<f64> = (0..spec.n_points())
        .map(|i| ((i as f64) * 0.53 + 1.1).cos())
        .collect();

    let run = |p_ranks: usize| {
        let res = SimComm::run(p_ranks, |comm| {
            let rank = comm.rank();
            let atom_part = Arc::new(AtomPartition::new(&s, &layout, &graph, p_ranks).unwrap());
            let gpart = Arc::new(GridPartition::new(spec.divisions(), p_ranks).unwrap());
            let spheres = AtomSpheres::new(
                Arc::clone(&spec),
                &s,
                &species,
                Arc::clone(&atom_part),
                rank,
                OrbitalPrecision::F64,
            )
            .unwrap();
            let plan = SpherePlan::build(comm, Arc::clone(&gpart), &spheres).unwrap();
            let potential = RealField::scatter_from_full(
                Arc::clone(&spec),
                Arc::clone(&gpart),
                rank,
                &[full_v0.as_slice(), full_v1.as_slice()],
            )
            .unwrap();

            let h1 = build_grid_matrix_elements(
                comm,
                &s,
                &species,
                Arc::clone(&graph),
                Arc::clone(&layout),
                &spheres,
                &plan,
                &potential,
            )
            .unwrap();

            // `*_into` overwrites non-zero prior contents bitwise identically.
            let mut h2 = h1.zeros_like();
            for spin_idx in 0..2 {
                h2.spin_values_mut(Spin::new(spin_idx)).fill(123.456);
            }
            build_grid_matrix_elements_into(
                comm, &s, &species, &spheres, &plan, &potential, &mut h2,
            )
            .unwrap();
            assert_eq!(h1, h2);

            // `*_add_into` accumulates onto existing values (h1 + h1 == 2 * h1).
            build_grid_matrix_elements_add_into(
                comm, &s, &species, &spheres, &plan, &potential, &mut h2,
            )
            .unwrap();
            let h1_double = h1.scale(2.0);
            for spin_idx in 0..2 {
                let s_ch = Spin::new(spin_idx);
                for (&a, &b) in h2.spin_values(s_ch).iter().zip(h1_double.spin_values(s_ch)) {
                    assert!((a - b).abs() < 1e-14);
                }
            }

            h1.export_sparse(comm).unwrap()
        });
        res.into_iter().next().unwrap()
    };

    let ref_p1 = run(1);
    assert_eq!(ref_p1, run(1), "P=1 must be bitwise repeatable");
    for &p_ranks in &[2usize, 3, 5] {
        let got = run(p_ranks);
        assert_eq!(got, run(p_ranks), "P={p_ranks} must be bitwise repeatable");
        // Since each atom row is owned by one rank and SphereGather delivers exact grid values,
        // exported blocks are identical across P.
        for spin_idx in 0..2 {
            let s_ch = Spin::new(spin_idx);
            let max_err = max_finite_residual(
                ref_p1
                    .spin_values(s_ch)
                    .iter()
                    .zip(got.spin_values(s_ch))
                    .map(|(&a, &b)| (a - b).abs()),
            );
            assert!(
                max_err < 1e-14,
                "P={p_ranks} spin={spin_idx}: max_err={max_err:.3e}"
            );
        }
    }
}

#[test]
fn matrix_elements_errors_on_missing_cache_and_spin_mismatch() {
    let species = vec![load_h_species()];
    let s = Structure::new(
        [[12.0, 0.0, 0.0], [0.0, 12.0, 0.0], [0.0, 0.0, 12.0]],
        vec![[0.0, 0.0, 0.0]],
        vec![SpeciesId::new(0)],
        vec![[0.5, 0.5]],
    )
    .unwrap();
    let spec = Arc::new(GridSpec::from_divisions(&s, [8, 8, 8], None).unwrap());
    let gpart = Arc::new(GridPartition::new(spec.divisions(), 1).unwrap());
    let layout = Arc::new(OrbitalLayout::new(&s, &species).unwrap());
    let graph = Arc::new(PairGraph::from_species(&s, &species).unwrap());
    let atom_part = Arc::new(AtomPartition::new(&s, &layout, &graph, 1).unwrap());
    let mut out1 = BlockMatrix::<f64>::zeros(
        Arc::clone(&graph),
        Arc::clone(&layout),
        Arc::clone(&atom_part),
        0,
        1,
    )
    .unwrap();

    let geom_only = AtomSpheres::from_cutoffs(
        Arc::clone(&spec),
        &s,
        &[species[0].cutoff_radius()],
        Arc::clone(&atom_part),
        0,
    )
    .unwrap();
    let buf = vec![0.0; geom_only.n_points()];
    assert!(matches!(
        eval_grid_matrix_elements_into(&s, &species, &geom_only, &buf, &mut out1),
        Err(GridError::MissingOrbitalCache)
    ));

    let cached = AtomSpheres::new(
        Arc::clone(&spec),
        &s,
        &species,
        Arc::clone(&atom_part),
        0,
        OrbitalPrecision::F64,
    )
    .unwrap();
    let plan = SpherePlan::build(&SelfComm, Arc::clone(&gpart), &cached).unwrap();
    let pot2 = RealField::zeros(Arc::clone(&spec), gpart, 0, 2).unwrap();
    assert!(matches!(
        build_grid_matrix_elements_into(&SelfComm, &s, &species, &cached, &plan, &pot2, &mut out1),
        Err(GridError::GridMismatch { .. })
    ));
}
