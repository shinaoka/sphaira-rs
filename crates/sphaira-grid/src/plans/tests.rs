use std::sync::Arc;

use sphaira_comm::{Comm, SelfComm, SimComm, SpeciesId, Spin};
use sphaira_structure::{AtomPartition, OrbitalLayout, PairGraph, Structure};

use super::*;
use crate::spec::GridSpec;

fn det_val(seed: u64, i: usize, j: usize) -> f64 {
    let mut x = seed
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add((i as u64).wrapping_mul(1_442_695_040_888_963_407))
        .wrapping_add((j as u64).wrapping_mul(2_685_821_657_736_338_717))
        .wrapping_add(1);
    x ^= x >> 33;
    x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
    x ^= x >> 33;
    let u = ((x >> 11) as f64) / ((1u64 << 53) as f64);
    2.0 * u - 1.0
}

fn skewed_test_system() -> (Structure, Arc<GridSpec>, Vec<f64>, OrbitalLayout, PairGraph) {
    // Skewed cell with 3 atoms (so P = 5 has empty atom ranks!) and cutoffs large enough to wrap
    // across periodic boundaries and overlap between atoms.
    let lattice = [[5.2, 0.7, 0.0], [0.4, 5.4, -0.3], [-0.2, 0.5, 5.6]];
    let s = Structure::new(
        lattice,
        vec![[0.2, 0.3, 0.4], [2.5, 1.8, 1.1], [3.9, 3.6, 3.0]],
        vec![SpeciesId::new(0); 3],
        vec![[1.0, 1.0]; 3],
    )
    .unwrap();
    let spec = Arc::new(GridSpec::from_divisions(&s, [6, 5, 4], None).unwrap());
    let cutoffs = vec![3.1, 2.8, 3.3];
    let layout = OrbitalLayout::from_counts(vec![4, 1, 3]);
    let graph = PairGraph::from_atom_cutoffs(&s, &cutoffs).unwrap();
    (s, spec, cutoffs, layout, graph)
}

#[test]
fn sphere_gather_and_scatter_add_are_exact_adjoint_pair_and_p_independent() {
    let (s, spec, cutoffs, layout, graph) = skewed_test_system();
    let ng = spec.n_points();

    // Deterministic global grid field x(g).
    let x_full: Vec<f64> = (0..ng).map(|g| det_val(11, g, 0)).collect();

    // Reference P = 1 on SelfComm.
    let atom_part_1 = Arc::new(AtomPartition::new(&s, &layout, &graph, 1).unwrap());
    let grid_part_1 = Arc::new(GridPartition::new(spec.divisions(), 1).unwrap());
    let spheres_1 =
        AtomSpheres::from_cutoffs(Arc::clone(&spec), &s, &cutoffs, atom_part_1, 0).unwrap();
    let plan_1 = SpherePlan::build(&SelfComm, Arc::clone(&grid_part_1), &spheres_1).unwrap();
    let x_field_1 =
        RealField::scatter_from_full(Arc::clone(&spec), grid_part_1, 0, &[&x_full]).unwrap();

    // Deterministic sphere vector y(atom, local_pt) independent of rank partition!
    let make_y = |spheres: &AtomSpheres| -> Vec<f64> {
        let mut y = Vec::with_capacity(spheres.n_points());
        for (li, &atom) in spheres.local_atoms().iter().enumerate() {
            for (pt_idx, _) in spheres.atom_point_grids(li).iter().enumerate() {
                y.push(det_val(29, atom.index(), pt_idx));
            }
        }
        y
    };

    let y_1 = make_y(&spheres_1);
    let gx_1 = plan_1.gather(&SelfComm, &x_field_1, Spin::new(0)).unwrap();
    let sy_1 = plan_1
        .scatter_add(&SelfComm, Arc::clone(&spec), &y_1)
        .unwrap();
    let sy_full_1 = sy_1.gather_full(&SelfComm, Spin::new(0)).unwrap();

    let lhs_1: f64 = gx_1.iter().zip(&y_1).map(|(a, b)| a * b).sum();
    let rhs_1 = x_field_1.inner_product(&SelfComm, &sy_1).unwrap();
    assert!(
        (lhs_1 - rhs_1).abs() < 1e-12,
        "SelfComm adjoint residual: lhs={lhs_1}, rhs={rhs_1}, diff={}",
        (lhs_1 - rhs_1).abs()
    );

    // Verify P = 1, 2, 3, 5 with SimComm (including empty atom ranks at P = 5!).
    for p in [1, 2, 3, 5] {
        let run_once = || {
            SimComm::run(p, |comm| {
                let r = comm.rank();
                let atom_part = Arc::new(AtomPartition::new(&s, &layout, &graph, p).unwrap());
                let grid_part = Arc::new(GridPartition::new(spec.divisions(), p).unwrap());
                let spheres =
                    AtomSpheres::from_cutoffs(Arc::clone(&spec), &s, &cutoffs, atom_part, r)
                        .unwrap();
                let plan = SpherePlan::build(comm, Arc::clone(&grid_part), &spheres).unwrap();
                let x_field =
                    RealField::scatter_from_full(Arc::clone(&spec), grid_part, r, &[&x_full])
                        .unwrap();
                let y = make_y(&spheres);

                let gx = plan.gather(comm, &x_field, Spin::new(0)).unwrap();
                let local_lhs: f64 = gx.iter().zip(&y).map(|(a, b)| a * b).sum();
                let mut lhs = [0.0f64];
                comm.allreduce_ordered(&[local_lhs], &mut lhs);

                let sy = plan.scatter_add(comm, Arc::clone(&spec), &y).unwrap();
                let rhs = x_field.inner_product(comm, &sy).unwrap();
                let sy_full = sy.gather_full(comm, Spin::new(0)).unwrap();
                (lhs[0], rhs, sy_full, spheres.n_local_atoms())
            })
        };

        let r1 = run_once();
        let r2 = run_once();
        // Bitwise identical across repeated runs at the same P.
        for (a, b) in r1.iter().zip(&r2) {
            assert_eq!(a.0.to_bits(), b.0.to_bits());
            assert_eq!(a.1.to_bits(), b.1.to_bits());
            assert_eq!(
                a.2.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                b.2.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );
        }

        if p == 5 {
            // Confirm empty atom ranks were actually exercised.
            assert!(r1.iter().any(|x| x.3 == 0));
        }

        for (lhs, rhs, sy_full, _) in r1 {
            assert!(
                (lhs - rhs).abs() < 1e-12,
                "P={p} adjoint residual: lhs={lhs}, rhs={rhs}, diff={}",
                (lhs - rhs).abs()
            );
            assert!(
                (lhs - lhs_1).abs() < 1e-12,
                "P={p} differs from P=1: {lhs} vs {lhs_1}"
            );
            let max_sy_diff = sy_full
                .iter()
                .zip(&sy_full_1)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f64, f64::max);
            assert!(
                max_sy_diff < 1e-12,
                "P={p} scattered field differs from P=1: max_diff={max_sy_diff}"
            );
        }
    }
}

#[test]
fn sphere_plan_handles_empty_grid_ranks_and_empty_atom_ranks_simultaneously() {
    // Tiny grid [2, 2, 2] with 2 atoms on P = 5: 3 ranks own 0 grid points and 3 ranks own 0 atoms!
    let lattice = [[6.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 6.0]];
    let s = Structure::new(
        lattice,
        vec![[0.5, 0.5, 0.5], [3.5, 3.5, 3.5]],
        vec![SpeciesId::new(0); 2],
        vec![[1.0, 1.0]; 2],
    )
    .unwrap();
    let spec = Arc::new(GridSpec::from_divisions(&s, [2, 2, 2], None).unwrap());
    let cutoffs = [4.0, 4.0];
    let layout = OrbitalLayout::from_counts(vec![1, 1]);
    let graph = PairGraph::from_atom_cutoffs(&s, &cutoffs).unwrap();
    let x_full: Vec<f64> = (0..8).map(|g| (g + 1) as f64).collect();

    let res = SimComm::run(5, |comm| {
        let r = comm.rank();
        let atom_part = Arc::new(AtomPartition::new(&s, &layout, &graph, 5).unwrap());
        let grid_part = Arc::new(GridPartition::new(spec.divisions(), 5).unwrap());
        let spheres =
            AtomSpheres::from_cutoffs(Arc::clone(&spec), &s, &cutoffs, atom_part, r).unwrap();
        let plan = SpherePlan::build(comm, Arc::clone(&grid_part), &spheres).unwrap();
        let x_field =
            RealField::scatter_from_full(Arc::clone(&spec), grid_part.clone(), r, &[&x_full])
                .unwrap();
        let y: Vec<f64> = spheres
            .point_grids()
            .iter()
            .enumerate()
            .map(|(k, g)| det_val(99, g.index(), k))
            .collect();
        let gx = plan.gather(comm, &x_field, Spin::new(0)).unwrap();
        let local_lhs: f64 = gx.iter().zip(&y).map(|(a, b)| a * b).sum();
        let mut lhs = [0.0];
        comm.allreduce_ordered(&[local_lhs], &mut lhs);
        let sy = plan.scatter_add(comm, Arc::clone(&spec), &y).unwrap();
        let rhs = x_field.inner_product(comm, &sy).unwrap();
        (lhs[0], rhs, grid_part.local_len(r), spheres.n_local_atoms())
    });

    assert!(
        res.iter().any(|x| x.2 == 0),
        "must exercise empty grid ranks"
    );
    assert!(
        res.iter().any(|x| x.3 == 0),
        "must exercise empty atom ranks"
    );
    for (lhs, rhs, _, _) in res {
        assert!((lhs - rhs).abs() < 1e-12);
    }
}

#[test]
fn halo_plan_exact_for_all_26_neighbors_including_edges_corners_and_empty_ranks() {
    // Test across P = 1, 2, 3, 4 (2x2 pencil!), 5, 6 (3x2 pencil!), including grids smaller than P.
    let grid_shapes = [[4, 5, 3], [2, 2, 3], [1, 3, 2]];
    let rank_counts = [1, 2, 3, 4, 5, 6];

    for divs in grid_shapes {
        let s = Structure::new(
            [[5.0, 0.3, 0.0], [0.2, 6.0, -0.4], [0.0, 0.2, 5.5]],
            vec![[0.0, 0.0, 0.0]],
            vec![SpeciesId::new(0)],
            vec![[0.5, 0.5]],
        )
        .unwrap();
        let spec = Arc::new(GridSpec::from_divisions(&s, divs, None).unwrap());
        let full: Vec<f64> = (0..spec.n_points())
            .map(|g| det_val(42, g, 7) + (g as f64) * 1e-3)
            .collect();

        for p in rank_counts {
            let checked_points: usize = SimComm::run(p, |comm| {
                let r = comm.rank();
                let part = Arc::new(GridPartition::new(divs, p).unwrap());
                let field = RealField::scatter_from_full(
                    Arc::clone(&spec),
                    Arc::clone(&part),
                    r,
                    &[&full],
                )
                .unwrap();
                let plan = HaloPlan::build(comm, Arc::clone(&part)).unwrap();
                let halo = plan.exchange(comm, &field, Spin::new(0)).unwrap();

                let ranges = part.local_ranges(r);
                let lshape = part.local_shape(r);
                if part.local_len(r) == 0 {
                    assert_eq!(halo.padded_shape(), [0, 0, 0]);
                    return 0usize;
                }
                let mut count = 0usize;
                for li0 in 0..lshape[0] {
                    let g0 = ranges[0].start + li0;
                    for li1 in 0..lshape[1] {
                        let g1 = ranges[1].start + li1;
                        for li2 in 0..lshape[2] {
                            let g2 = ranges[2].start + li2;
                            let stencil = halo.stencil_27([li0, li1, li2]);
                            let mut s_idx = 0usize;
                            for o0 in -1isize..=1 {
                                for o1 in -1isize..=1 {
                                    for o2 in -1isize..=1 {
                                        let wrapped = spec.wrap_coords([
                                            g0 as isize + o0,
                                            g1 as isize + o1,
                                            g2 as isize + o2,
                                        ]);
                                        let expected = full[spec.linear_index(wrapped).index()];
                                        let got = halo.neighbor([li0, li1, li2], [o0, o1, o2]);
                                        assert_eq!(
                                            got, expected,
                                            "divs={divs:?}, P={p}, r={r}, g=({g0},{g1},{g2}), off=({o0},{o1},{o2})"
                                        );
                                        assert_eq!(stencil[s_idx], expected);
                                        s_idx += 1;
                                    }
                                }
                            }
                            count += 1;
                        }
                    }
                }
                count
            })
            .into_iter()
            .sum();

            assert_eq!(checked_points, spec.n_points());
        }
    }
}
