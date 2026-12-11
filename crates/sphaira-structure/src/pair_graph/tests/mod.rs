use std::collections::BTreeSet;
use std::path::Path;

use sphaira_atomdata::SpeciesData;
use sphaira_comm::{AtomId, Cell, Comm, PairId, SimComm, SpeciesId};

use super::*;

fn brute_force_pairs(
    structure: &Structure,
    cutoffs: &[f64],
    cell_bound: i32,
) -> Vec<(AtomId, AtomId, Cell)> {
    let mut out = Vec::new();
    for i in 0..structure.n_atoms() {
        let row = AtomId::new(i);
        for j in 0..structure.n_atoms() {
            let col = AtomId::new(j);
            let r_sum = cutoffs[i] + cutoffs[j];
            for n0 in -cell_bound..=cell_bound {
                for n1 in -cell_bound..=cell_bound {
                    for n2 in -cell_bound..=cell_bound {
                        let cell = Cell::new([n0, n1, n2]);
                        let tau = structure.displacement(row, col, cell);
                        let dist = dot(tau, tau).sqrt();
                        if dist <= r_sum {
                            out.push((row, col, cell));
                        }
                    }
                }
            }
        }
    }
    out.sort_unstable();
    out
}

fn graph_to_triples(g: &PairGraph) -> Vec<(AtomId, AtomId, Cell)> {
    (0..g.n_pairs())
        .map(|p| {
            let pid = PairId::new(p);
            (g.pair_row(pid), g.pair_col(pid), g.pair_cell(pid))
        })
        .collect()
}

fn assert_graph_invariants(g: &PairGraph) {
    assert_eq!(g.row_ptr().len(), g.n_atoms() + 1);
    assert_eq!(g.row_ptr()[0], 0);
    assert_eq!(g.row_ptr()[g.n_atoms()], g.n_pairs());

    for i in 0..g.n_atoms() {
        let row = AtomId::new(i);
        let pairs: Vec<PairId> = g.row_pairs(row).collect();
        // Self pair must exist.
        let sp = g.self_pair(row);
        assert_eq!(g.pair_row(sp), row);
        assert_eq!(g.pair_col(sp), row);
        assert_eq!(g.pair_cell(sp), Cell::new([0, 0, 0]));
        assert_eq!(g.pair_transpose(sp), sp);

        // Strictly sorted by `(J, n)` inside each row.
        for w in pairs.windows(2) {
            let a = (g.pair_col(w[0]), g.pair_cell(w[0]));
            let b = (g.pair_col(w[1]), g.pair_cell(w[1]));
            assert!(a < b, "row {i} not strictly sorted: {a:?} >= {b:?}");
        }
        for &p in &pairs {
            assert_eq!(g.pair_row(p), row);
            assert_eq!(g.find_pair(row, g.pair_col(p), g.pair_cell(p)), Some(p));
        }
    }

    // `pair_transpose` is an involution mapping (I, J, n) -> (J, I, -n).
    for p_idx in 0..g.n_pairs() {
        let p = PairId::new(p_idx);
        let t = g.pair_transpose(p);
        assert_eq!(g.pair_transpose(t), p);
        assert_eq!(g.pair_row(t), g.pair_col(p));
        assert_eq!(g.pair_col(t), g.pair_row(p));
        let [n0, n1, n2] = g.pair_cell(p).get();
        assert_eq!(g.pair_cell(t), Cell::new([-n0, -n1, -n2]));
    }
}

#[test]
fn matches_brute_force_on_triclinic_cell_with_unfolded_atoms() {
    // Small skewed cell where cutoffs wrap across multiple periodic images, and atoms sit
    // outside [0, 1)^3.
    let lattice = [[4.2, 0.8, 0.0], [0.6, 4.5, 0.5], [-0.4, 0.7, 4.1]];
    let positions = vec![
        [0.1, 0.2, 0.3],
        [7.5, -3.2, 1.4],
        [-5.1, 6.2, -4.8],
        [2.0, 2.1, 2.2],
    ];
    let cutoffs = [2.6, 3.1, 1.9, 2.4];
    let s = Structure::new(
        lattice,
        positions,
        vec![SpeciesId::new(0); 4],
        vec![[1.0, 1.0]; 4],
    )
    .unwrap();

    let g = PairGraph::from_atom_cutoffs(&s, &cutoffs).unwrap();
    assert_graph_invariants(&g);

    let expected = brute_force_pairs(&s, &cutoffs, 6);
    assert_eq!(graph_to_triples(&g), expected);
    // Confirm multi-cell periodic images are actually exercised.
    assert!(
        g.n_pairs() > 4 * 4,
        "expected periodic images beyond unit cell"
    );
}

#[test]
fn boundary_inclusion_exact_and_exclusion_just_outside() {
    let lattice = [[30.0, 0.0, 0.0], [0.0, 30.0, 0.0], [0.0, 0.0, 30.0]];
    let s_exact = Structure::new(
        lattice,
        vec![[0.0, 0.0, 0.0], [5.0, 0.0, 0.0]],
        vec![SpeciesId::new(0); 2],
        vec![[1.0, 1.0]; 2],
    )
    .unwrap();
    let g_exact = PairGraph::from_atom_cutoffs(&s_exact, &[2.5, 2.5]).unwrap();
    assert_graph_invariants(&g_exact);
    assert!(
        g_exact
            .find_pair(AtomId::new(0), AtomId::new(1), Cell::new([0, 0, 0]))
            .is_some()
    );
    assert!(
        g_exact
            .find_pair(AtomId::new(1), AtomId::new(0), Cell::new([0, 0, 0]))
            .is_some()
    );

    let s_outside = Structure::new(
        lattice,
        vec![[0.0, 0.0, 0.0], [5.0 + 1e-12, 0.0, 0.0]],
        vec![SpeciesId::new(0); 2],
        vec![[1.0, 1.0]; 2],
    )
    .unwrap();
    let g_outside = PairGraph::from_atom_cutoffs(&s_outside, &[2.5, 2.5]).unwrap();
    assert_graph_invariants(&g_outside);
    assert!(
        g_outside
            .find_pair(AtomId::new(0), AtomId::new(1), Cell::new([0, 0, 0]))
            .is_none()
    );
    assert_eq!(g_outside.n_pairs(), 2);
}

#[test]
fn identical_for_shuffled_cell_list_input_order() {
    let lattice = [[18.0, 1.5, 0.0], [0.0, 17.0, 1.0], [0.5, 0.0, 19.0]];
    let positions = vec![
        [0.0, 0.0, 0.0],
        [2.1, 1.4, 0.5],
        [4.5, 3.0, 2.0],
        [16.5, 1.0, 0.3],
        [1.2, 16.2, 18.4],
        [9.0, 9.0, 9.0],
    ];
    let cutoffs = [3.5, 2.8, 4.0, 3.2, 2.5, 3.0];
    let s = Structure::new(
        lattice,
        positions,
        vec![SpeciesId::new(0); 6],
        vec![[1.0, 1.0]; 6],
    )
    .unwrap();

    let baseline = PairGraph::from_atom_cutoffs(&s, &cutoffs).unwrap();
    assert_graph_invariants(&baseline);

    let permutations = [
        [5, 4, 3, 2, 1, 0],
        [2, 5, 0, 3, 1, 4],
        [4, 1, 5, 2, 0, 3],
        [3, 0, 4, 1, 5, 2],
    ];
    for perm in permutations {
        let shuffled = PairGraph::build_with_insertion_order(&s, &cutoffs, &perm).unwrap();
        assert_eq!(shuffled, baseline);
    }
}

#[test]
fn identical_across_ranks_p1_to_5_under_simcomm() {
    let lattice = [[6.0, 0.4, 0.0], [0.2, 6.2, -0.3], [0.0, 0.5, 5.8]];
    let s = Structure::new(
        lattice,
        vec![[0.0, 0.0, 0.0], [2.0, 1.5, 0.5], [4.1, 3.8, 2.9]],
        vec![SpeciesId::new(0); 3],
        vec![[1.0, 1.0]; 3],
    )
    .unwrap();
    let cutoffs = [3.2, 2.9, 3.5];
    let reference = PairGraph::from_atom_cutoffs(&s, &cutoffs).unwrap();

    for p in 1..=5 {
        let graphs = SimComm::run(p, |comm| {
            let g = PairGraph::from_atom_cutoffs(&s, &cutoffs).unwrap();
            let mut n = [g.n_pairs()];
            comm.bcast(0, &mut n);
            assert_eq!(n[0], g.n_pairs());
            g
        });
        for g in graphs {
            assert_eq!(g, reference);
        }
    }
}

#[test]
fn common_neighbors_matches_row_intersection_and_transpose_symmetry() {
    let lattice = [[6.5, 0.5, 0.0], [0.0, 6.5, 0.5], [0.5, 0.0, 6.5]];
    let s = Structure::new(
        lattice,
        vec![[0.0, 0.0, 0.0], [2.1, 0.3, -0.2], [1.1, 2.2, 0.4]],
        vec![SpeciesId::new(0); 3],
        vec![[1.0, 1.0]; 3],
    )
    .unwrap();
    let cutoffs = [3.0, 2.7, 3.2];
    let g = PairGraph::from_atom_cutoffs(&s, &cutoffs).unwrap();

    for p_idx in 0..g.n_pairs() {
        let p = PairId::new(p_idx);
        let row_i = g.pair_row(p);
        let row_j = g.pair_col(p);
        let lj = g.pair_cell(p).get();

        let common = g.common_neighbors(p);

        // Brute-force set of (K, L_K) in both row I and shifted row J.
        let mut set_i: BTreeSet<(AtomId, [i32; 3])> = BTreeSet::new();
        for pik in g.row_pairs(row_i) {
            set_i.insert((g.pair_col(pik), g.pair_cell(pik).get()));
        }
        let mut set_j: BTreeSet<(AtomId, [i32; 3])> = BTreeSet::new();
        for pjk in g.row_pairs(row_j) {
            let c = g.pair_cell(pjk).get();
            set_j.insert((g.pair_col(pjk), [c[0] + lj[0], c[1] + lj[1], c[2] + lj[2]]));
        }
        let expected: Vec<(AtomId, [i32; 3])> = set_i.intersection(&set_j).copied().collect();

        let got: Vec<(AtomId, [i32; 3])> = common
            .iter()
            .map(|&(pik, pjk)| {
                assert_eq!(g.pair_row(pik), row_i);
                assert_eq!(g.pair_row(pjk), row_j);
                assert_eq!(g.pair_col(pik), g.pair_col(pjk));
                let ci = g.pair_cell(pik).get();
                let cj = g.pair_cell(pjk).get();
                assert_eq!([ci[0] - cj[0], ci[1] - cj[1], ci[2] - cj[2]], lj);
                (g.pair_col(pik), ci)
            })
            .collect();
        assert_eq!(got, expected);

        // Transpose symmetry: common_neighbors(transpose(p)) has swapped (pjk, pik).
        let pt = g.pair_transpose(p);
        let common_t = g.common_neighbors(pt);
        let swapped: BTreeSet<(PairId, PairId)> = common.iter().map(|&(a, b)| (b, a)).collect();
        let got_t: BTreeSet<(PairId, PairId)> = common_t.into_iter().collect();
        assert_eq!(got_t, swapped);
    }
}

#[test]
fn empty_structure_and_zero_cutoffs() {
    let lattice = [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]];
    let empty = Structure::new(lattice, vec![], vec![], vec![]).unwrap();
    let g_empty = PairGraph::from_atom_cutoffs(&empty, &[]).unwrap();
    assert_eq!(g_empty.n_atoms(), 0);
    assert_eq!(g_empty.n_pairs(), 0);

    let s = Structure::new(
        lattice,
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
        vec![SpeciesId::new(0); 2],
        vec![[1.0, 1.0]; 2],
    )
    .unwrap();
    let g_zero = PairGraph::from_atom_cutoffs(&s, &[0.0, 0.0]).unwrap();
    assert_graph_invariants(&g_zero);
    assert_eq!(g_zero.n_pairs(), 2);
}

#[test]
fn from_species_with_pao_data() {
    let data = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/DFT_DATA19");
    let c = SpeciesData::from_files(
        "C5.0-s1p1",
        false,
        &data.join("PAO"),
        &data.join("VPS/C_PBE19.vps"),
    )
    .unwrap();
    let h = SpeciesData::from_files(
        "H5.0-s1",
        false,
        &data.join("PAO"),
        &data.join("VPS/H_PBE19.vps"),
    )
    .unwrap();
    let species = [c, h];

    // Isolated CH4 in a 30 bohr box: all 5 atoms within 10 bohr of each other, no periodic images.
    let a = 1.19;
    let lattice = [[30.0, 0.0, 0.0], [0.0, 30.0, 0.0], [0.0, 0.0, 30.0]];
    let s = Structure::new(
        lattice,
        vec![
            [0.0, 0.0, 0.0],
            [a, a, a],
            [a, -a, -a],
            [-a, a, -a],
            [-a, -a, a],
        ],
        vec![
            SpeciesId::new(0),
            SpeciesId::new(1),
            SpeciesId::new(1),
            SpeciesId::new(1),
            SpeciesId::new(1),
        ],
        vec![[2.0, 2.0], [0.5, 0.5], [0.5, 0.5], [0.5, 0.5], [0.5, 0.5]],
    )
    .unwrap();

    let g = PairGraph::from_species(&s, &species).unwrap();
    assert_graph_invariants(&g);
    assert_eq!(g.n_pairs(), 25);
}
