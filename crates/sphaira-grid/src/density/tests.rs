use std::path::Path;
use std::sync::Arc;

use sphaira_atomdata::SpeciesData;
use sphaira_blocks::{BlockMatrix, col_major_index};
use sphaira_comm::{AtomId, Comm, SelfComm, SimComm, SpeciesId, Spin};
use sphaira_structure::{AtomPartition, OrbitalLayout, PairGraph, Structure};

use crate::density::{
    build_electron_density, build_electron_density_into, density_pair_add_into,
    eval_density_on_spheres_into,
};
use crate::error::GridError;
use crate::field::RealField;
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
fn density_pair_kernel_matches_direct_sum() {
    // 2x3 block on 4 points: check exact match against manual triple sum.
    let n_i = 2;
    let n_j = 3;
    let n_pts = 4;
    let phi_i = vec![
        1.0, -0.5, // pt 0
        0.25, 0.75, // pt 1
        -1.2, 0.3, // pt 2
        0.6, -0.9, // pt 3
    ];
    let phi_j = vec![
        0.4, -0.2, 0.8, // pt 0
        -0.5, 1.1, 0.2, // pt 1
        0.3, 0.7, -0.6, // pt 2
        1.3, -0.4, 0.5, // pt 3
    ];
    // Column-major 2x3 rho_block
    let rho_block = vec![
        0.5, -0.3, // col 0
        0.2, 0.9, // col 1
        -0.7, 0.4, // col 2
    ];

    let mut out = vec![1.0, 2.0, 3.0, 4.0]; // non-zero initial values to verify add_into
    density_pair_add_into(n_i, n_j, n_pts, &phi_i, &phi_j, &rho_block, &mut out).unwrap();

    for q in 0..n_pts {
        let mut expected = (q + 1) as f64;
        for a in 0..n_i {
            for b in 0..n_j {
                expected +=
                    phi_i[q * n_i + a] * rho_block[col_major_index(a, b, n_i)] * phi_j[q * n_j + b];
            }
        }
        assert!(
            (out[q] - expected).abs() < 1e-14,
            "pt {q}: got {} expected {expected}",
            out[q]
        );
    }
}

#[test]
fn single_atom_diagonal_density_integrates_to_orbital_norm() {
    // One H atom in a cubic box with ρ = [[1.0]]: n_0(r) = |φ_0(r)|^2.
    // Since PAO orbitals are normalized (∫ |φ|^2 d³r = 1), ΔV Σ n_0 ≈ 1.0 up to grid error,
    // and the error shrinks as the grid is refined.
    let species = vec![load_h_species()];
    let s = Structure::new(
        [[14.0, 0.0, 0.0], [0.0, 14.0, 0.0], [0.0, 0.0, 14.0]],
        vec![[0.0, 0.0, 0.0]],
        vec![SpeciesId::new(0)],
        vec![[0.5, 0.5]],
    )
    .unwrap();
    let layout = Arc::new(OrbitalLayout::new(&s, &species).unwrap());
    let graph = Arc::new(PairGraph::from_species(&s, &species).unwrap());
    let atom_part = Arc::new(AtomPartition::new(&s, &layout, &graph, 1).unwrap());
    let mut rho = BlockMatrix::<f64>::zeros(
        Arc::clone(&graph),
        Arc::clone(&layout),
        Arc::clone(&atom_part),
        0,
        1,
    )
    .unwrap();
    let self_p = graph.self_pair(AtomId::new(0));
    rho.block_mut(Spin::new(0), self_p).unwrap()[0] = 1.0;

    let mut errs = Vec::new();
    for &n in &[20usize, 32] {
        let spec = Arc::new(GridSpec::from_divisions(&s, [n, n, n], None).unwrap());
        let gpart = Arc::new(GridPartition::new(spec.divisions(), 1).unwrap());
        let spheres = AtomSpheres::new(
            Arc::clone(&spec),
            &s,
            &species,
            Arc::clone(&atom_part),
            0,
            OrbitalPrecision::F64,
        )
        .unwrap();
        let plan = SpherePlan::build(&SelfComm, Arc::clone(&gpart), &spheres).unwrap();
        let density =
            build_electron_density(&SelfComm, &s, &species, &spheres, &plan, &rho).unwrap();
        let integral = density.integral(&SelfComm, Spin::new(0)).unwrap();
        let err = (integral - 1.0).abs();
        errs.push(err);
        // Density for positive-definite ρ must be non-negative everywhere.
        for &v in density.spin_slice(Spin::new(0)) {
            assert!(v >= -1e-15, "negative density {v}");
        }
    }
    assert!(
        errs[0] < 1e-2 && errs[1] < errs[0],
        "expected grid convergence of ∫|φ|^2 d³r -> 1: errs = {errs:?}"
    );
}

#[test]
fn density_rank_independence_and_bitwise_repeatability() {
    // 2-atom C-H dimer in a skewed periodic box so multi-image overlaps occur, with n_spin = 2
    // and P = 1, 2, 3, 5 (exercising empty atom ranks when P > 2).
    let species = vec![load_c_species(), load_h_species()];
    let lattice = [[11.0, 0.8, 0.0], [0.4, 10.5, -0.5], [0.0, 0.3, 11.2]];
    let s = Structure::new(
        lattice,
        vec![[0.2, 0.1, 0.3], [2.4, 0.5, -0.2]],
        vec![SpeciesId::new(0), SpeciesId::new(1)],
        vec![[2.0, 2.0], [0.5, 0.5]],
    )
    .unwrap();
    let spec = Arc::new(GridSpec::from_divisions(&s, [16, 15, 14], None).unwrap());
    let layout = Arc::new(OrbitalLayout::new(&s, &species).unwrap());
    let graph = Arc::new(PairGraph::from_species(&s, &species).unwrap());

    // Deterministic Hermitian spin-polarized ρ (different up/down channels).
    let make_rho = |part: Arc<AtomPartition>, rank: usize| -> BlockMatrix<f64> {
        let mut rho =
            BlockMatrix::<f64>::zeros(Arc::clone(&graph), Arc::clone(&layout), part, rank, 2)
                .unwrap();
        for (li, &p) in rho.local_pairs().to_vec().iter().enumerate() {
            let pt = graph.pair_transpose(p);
            let (n_i, n_j) = rho.block_shape(p);
            for spin_idx in 0..2 {
                let blk = rho.local_block_mut(Spin::new(spin_idx), li);
                for a in 0..n_i {
                    for b in 0..n_j {
                        // Symmetric formula invariant under (p, a, b) <-> (p^T, b, a).
                        let key = if p <= pt {
                            (p.index(), a, b)
                        } else {
                            (pt.index(), b, a)
                        };
                        let val = ((key.0 * 17 + key.1 * 5 + key.2 * 3 + spin_idx * 11) as f64)
                            .sin()
                            * 0.15;
                        blk[col_major_index(a, b, n_i)] = val;
                    }
                }
            }
        }
        rho
    };

    let run_with_p = |p_ranks: usize, precision: OrbitalPrecision| -> [Vec<f64>; 2] {
        let results = SimComm::run(p_ranks, |comm| {
            let rank = comm.rank();
            let atom_part = Arc::new(AtomPartition::new(&s, &layout, &graph, p_ranks).unwrap());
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
            let rho = make_rho(atom_part, rank);

            let field1 = build_electron_density(comm, &s, &species, &spheres, &plan, &rho).unwrap();
            // Bitwise repeatability for the same P, and `*_into` overwrites non-zero prior data.
            let mut field2 =
                RealField::zeros(Arc::clone(&spec), Arc::clone(&gpart), rank, 2).unwrap();
            field2.raw_data_mut().fill(999.0);
            build_electron_density_into(comm, &s, &species, &spheres, &plan, &rho, &mut field2)
                .unwrap();
            assert_eq!(field1.raw_data(), field2.raw_data());

            let g0 = field1.gather_full(comm, Spin::new(0)).unwrap();
            let g1 = field1.gather_full(comm, Spin::new(1)).unwrap();
            [g0, g1]
        });
        results.into_iter().next().unwrap()
    };

    for precision in [OrbitalPrecision::F64, OrbitalPrecision::F32] {
        let ref_p1 = run_with_p(1, precision);
        let ref_p1_repeat = run_with_p(1, precision);
        assert_eq!(ref_p1, ref_p1_repeat, "P=1 must be bitwise repeatable");

        for &p_ranks in &[2usize, 3, 5] {
            let got = run_with_p(p_ranks, precision);
            let got_repeat = run_with_p(p_ranks, precision);
            assert_eq!(got, got_repeat, "P={p_ranks} must be bitwise repeatable");
            for spin in 0..2 {
                let max_err = max_finite_residual(
                    ref_p1[spin]
                        .iter()
                        .zip(&got[spin])
                        .map(|(&a, &b)| (a - b).abs()),
                );
                assert!(
                    max_err < 1e-13,
                    "precision={precision:?} P={p_ranks} spin={spin}: max_err={max_err:.3e}"
                );
            }
        }
    }
}

#[test]
fn density_errors_on_missing_orbital_cache_and_bad_buffer() {
    let species = vec![load_h_species()];
    let s = Structure::new(
        [[12.0, 0.0, 0.0], [0.0, 12.0, 0.0], [0.0, 0.0, 12.0]],
        vec![[0.0, 0.0, 0.0]],
        vec![SpeciesId::new(0)],
        vec![[0.5, 0.5]],
    )
    .unwrap();
    let spec = Arc::new(GridSpec::from_divisions(&s, [8, 8, 8], None).unwrap());
    let layout = Arc::new(OrbitalLayout::new(&s, &species).unwrap());
    let graph = Arc::new(PairGraph::from_species(&s, &species).unwrap());
    let atom_part = Arc::new(AtomPartition::new(&s, &layout, &graph, 1).unwrap());
    let rho = BlockMatrix::<f64>::zeros(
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
    let mut buf = vec![0.0; geom_only.n_points()];
    assert!(matches!(
        eval_density_on_spheres_into(&s, &species, &geom_only, &rho, &mut buf),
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
    let mut short_buf = vec![0.0; cached.n_points().saturating_sub(1)];
    assert!(matches!(
        eval_density_on_spheres_into(&s, &species, &cached, &rho, &mut short_buf),
        Err(GridError::BufferLengthMismatch { .. })
    ));
}
