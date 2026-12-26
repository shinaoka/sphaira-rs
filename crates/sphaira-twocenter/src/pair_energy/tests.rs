use std::f64::consts::PI;
use std::path::Path;

use sphaira_atomdata::SpeciesData;
use sphaira_comm::{SelfComm, SimComm, SpeciesId};
use sphaira_structure::{AtomPartition, FrozenSettings, OrbitalLayout, PairGraph, Structure};

use super::*;

#[test]
fn pair_energy_z_points_rounds_down_to_odd() {
    assert_eq!(pair_energy_z_points(5.0), 311);
    assert_eq!(pair_energy_z_points(6.0), 375);
    assert_eq!(pair_energy_z_points(0.01), 3);
    for rc in [4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0, 8.0] {
        let n = pair_energy_z_points(rc);
        assert_eq!(n % 2, 1, "rc={rc}: n={n} must be odd");
        let upper = ((2.0 * rc) / Z_SPACING_TARGET).floor() as usize + 1;
        let expected = if upper % 2 == 1 { upper } else { upper - 1 };
        assert_eq!(n, expected, "rc={rc}");
    }
}

#[test]
fn coulomb_pair_integral_matches_analytic_gaussian_charges() {
    // energy-force.md: J_IJ(d) for Gaussian densities vs Z_I Z_J erf(sqrt(mu) d) / d to rel 1e-8.
    let (z1, a1) = (4.0, 1.2);
    let (z2, a2) = (1.0, 0.9);
    let mu = a1 * a2 / (a1 + a2);
    let pref1 = z1 * (a1 / PI).powf(1.5);
    let n1 = |r: f64| pref1 * (-a1 * r * r).exp();
    let vh2 = |r: f64| {
        if r < 1e-12 {
            2.0 * z2 * (a2 / PI).sqrt()
        } else {
            z2 * tsci_specials::erf(a2.sqrt() * r) / r
        }
    };

    for d in [0.0, 0.5, 1.7, 3.2, 6.0] {
        let got = coulomb_pair_integral_j(n1, vh2, 7.0, d).unwrap();
        let expected = if d == 0.0 {
            2.0 * z1 * z2 * (mu / PI).sqrt()
        } else {
            z1 * z2 * tsci_specials::erf(mu.sqrt() * d) / d
        };
        let rel = (got - expected).abs() / expected.abs();
        assert!(
            rel < 1e-8,
            "d={d}: got={got}, expected={expected}, rel={rel}"
        );
    }
}

#[test]
fn pair_energy_isolated_cutoff_and_distributed_with_frozen_s_ij() {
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
    let electro: Vec<AtomicElectrostatics> = species
        .iter()
        .map(|s| AtomicElectrostatics::build(s).unwrap())
        .collect();

    // Freeze s_IJ once at the first structure.
    let s_table = compute_screening_factors(&electro).unwrap();
    let frozen = FrozenSettings::new(None, None, 2, Some(s_table)).unwrap();

    // 1. Isolated atom: Ucore == 0, UH0 == self term < 0.
    let lattice = [[30.0, 0.0, 0.0], [0.0, 30.0, 0.0], [0.0, 0.0, 30.0]];
    let iso_c = Structure::new(
        lattice,
        vec![[0.0, 0.0, 0.0]],
        vec![SpeciesId::new(0)],
        vec![[2.0, 2.0]],
    )
    .unwrap();
    let lay_iso = OrbitalLayout::new(&iso_c, &species).unwrap();
    let g_iso = PairGraph::from_species(&iso_c, &species).unwrap();
    let p_iso = AtomPartition::new(&iso_c, &lay_iso, &g_iso, 1).unwrap();
    let e_iso_c =
        compute_pair_energy(&iso_c, &g_iso, &p_iso, &electro, &frozen, &SelfComm).unwrap();
    assert_eq!(e_iso_c.u_core, 0.0);
    assert!(e_iso_c.u_h0 < 0.0);

    let iso_h = Structure::new(
        lattice,
        vec![[0.0, 0.0, 0.0]],
        vec![SpeciesId::new(1)],
        vec![[0.5, 0.5]],
    )
    .unwrap();
    let lay_h = OrbitalLayout::new(&iso_h, &species).unwrap();
    let g_h = PairGraph::from_species(&iso_h, &species).unwrap();
    let p_h = AtomPartition::new(&iso_h, &lay_h, &g_h, 1).unwrap();
    let e_iso_h = compute_pair_energy(&iso_h, &g_h, &p_h, &electro, &frozen, &SelfComm).unwrap();

    // 2. Pair at exact cutoff d = r_c,C + r_c,H = 10.0: screened interatomic interaction is 0,
    // so total Ucore + UH0 equals the sum of isolated self-energies.
    let s_edge = Structure::new(
        lattice,
        vec![[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]],
        vec![SpeciesId::new(0), SpeciesId::new(1)],
        vec![[2.0, 2.0], [0.5, 0.5]],
    )
    .unwrap();
    let lay_e = OrbitalLayout::new(&s_edge, &species).unwrap();
    let g_e = PairGraph::from_species(&s_edge, &species).unwrap();
    let p_e = AtomPartition::new(&s_edge, &lay_e, &g_e, 1).unwrap();
    let e_edge = compute_pair_energy(&s_edge, &g_e, &p_e, &electro, &frozen, &SelfComm).unwrap();
    let sum_iso = e_iso_c.total() + e_iso_h.total();
    assert!(
        (e_edge.total() - sum_iso).abs() < 1e-12,
        "at cutoff edge, screened pair energy should vanish: got={}, sum_iso={}",
        e_edge.total(),
        sum_iso
    );

    // 3. Distributed SimComm check on CH2 for P = 1, 2, 3, 5 (bitwise repeatable at fixed P).
    let s_mol = Structure::new(
        lattice,
        vec![[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.1, 0.3]],
        vec![SpeciesId::new(0), SpeciesId::new(1), SpeciesId::new(1)],
        vec![[2.0, 2.0], [0.5, 0.5], [0.5, 0.5]],
    )
    .unwrap();
    let lay_m = OrbitalLayout::new(&s_mol, &species).unwrap();
    let g_m = PairGraph::from_species(&s_mol, &species).unwrap();
    let p1 = AtomPartition::new(&s_mol, &lay_m, &g_m, 1).unwrap();
    let e_ref = compute_pair_energy(&s_mol, &g_m, &p1, &electro, &frozen, &SelfComm).unwrap();

    for p in [1usize, 2, 3, 5] {
        let part = AtomPartition::new(&s_mol, &lay_m, &g_m, p).unwrap();
        let run = || {
            SimComm::run(p, |comm| {
                compute_pair_energy(&s_mol, &g_m, &part, &electro, &frozen, comm).unwrap()
            })
        };
        let r1 = run();
        let r2 = run();
        for rank in 0..p {
            assert_eq!(r1[rank].u_core.to_bits(), r2[rank].u_core.to_bits());
            assert_eq!(r1[rank].u_h0.to_bits(), r2[rank].u_h0.to_bits());
            assert!((r1[rank].total() - e_ref.total()).abs() < 1e-12);
        }
    }
}

fn load_ch_species() -> Vec<SpeciesData> {
    let data = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/DFT_DATA19");
    vec![
        SpeciesData::from_files(
            "C5.0-s1p1",
            false,
            &data.join("PAO"),
            &data.join("VPS/C_PBE19.vps"),
        )
        .unwrap(),
        SpeciesData::from_files(
            "H5.0-s1",
            false,
            &data.join("PAO"),
            &data.join("VPS/H_PBE19.vps"),
        )
        .unwrap(),
    ]
}

fn pair_system(
    lattice: [[f64; 3]; 3],
    positions: Vec<[f64; 3]>,
    species_ids: Vec<SpeciesId>,
    species: &[SpeciesData],
) -> (Structure, PairGraph, AtomPartition) {
    let n_atoms = positions.len();
    let structure =
        Structure::new(lattice, positions, species_ids, vec![[1.0, 1.0]; n_atoms]).unwrap();
    let layout = OrbitalLayout::new(&structure, species).unwrap();
    let graph = PairGraph::from_species(&structure, species).unwrap();
    let partition = AtomPartition::new(&structure, &layout, &graph, 1).unwrap();
    (structure, graph, partition)
}

#[test]
fn coulomb_pair_integral_j_derivative_matches_analytic_gaussian() {
    // d/dd [Z_I Z_J erf(sqrt(mu) d) / d] for Gaussian densities.
    let (z1, a1) = (4.0, 1.2);
    let (z2, a2) = (1.0, 0.9);
    let mu: f64 = a1 * a2 / (a1 + a2);
    let a = mu.sqrt();
    let pref1 = z1 * (a1 / PI).powf(1.5);
    let n1 = |r: f64| pref1 * (-a1 * r * r).exp();
    let vh2 = |r: f64| {
        if r < 1e-12 {
            (2.0 * z2 * (a2 / PI).sqrt(), 0.0)
        } else {
            let val = z2 * tsci_specials::erf(a2.sqrt() * r) / r;
            let dv = z2
                * (2.0 * a2.sqrt() / PI.sqrt() * (-a2 * r * r).exp() / r
                    - tsci_specials::erf(a2.sqrt() * r) / (r * r));
            (val, dv)
        }
    };

    for d in [0.0, 0.5, 1.7, 3.2, 6.0] {
        let got = coulomb_pair_integral_j_derivative(n1, vh2, 7.0, d).unwrap();
        let expected = if d == 0.0 {
            0.0
        } else {
            z1 * z2
                * (2.0 * a / PI.sqrt() * (-mu * d * d).exp() / d
                    - tsci_specials::erf(a * d) / (d * d))
        };
        if expected == 0.0 {
            assert!(got.abs() < 1e-14, "d={d}: got={got}, expected=0");
        } else {
            let rel = (got - expected).abs() / expected.abs();
            assert!(
                rel < 1e-8,
                "d={d}: got={got}, expected={expected}, rel={rel}"
            );
        }
    }
}

#[test]
fn pair_energy_forces_match_finite_difference_and_sum_to_zero() {
    let species = load_ch_species();
    let electro: Vec<AtomicElectrostatics> = species
        .iter()
        .map(|s| AtomicElectrostatics::build(s).unwrap())
        .collect();
    let s_table = compute_screening_factors(&electro).unwrap();
    let frozen = FrozenSettings::new(None, None, 2, Some(s_table)).unwrap();

    // Self term (I = J, L = 0) and periodic self-images: nonzero energy, zero force.
    let isolated_lattice = [[30.0, 0.0, 0.0], [0.0, 30.0, 0.0], [0.0, 0.0, 30.0]];
    for sp in [0usize, 1usize] {
        let (s, g, part) = pair_system(
            isolated_lattice,
            vec![[1.0, 2.0, 3.0]],
            vec![SpeciesId::new(sp)],
            &species,
        );
        let e = compute_pair_energy(&s, &g, &part, &electro, &frozen, &SelfComm).unwrap();
        assert!(e.u_h0 < 0.0, "self energy should be nonzero");
        let f = compute_pair_energy_forces(&s, &g, &part, &electro, &frozen, &SelfComm).unwrap();
        assert_eq!(f, vec![[0.0, 0.0, 0.0]], "species {sp}");
    }
    // Lattice 7 < pair range 10 includes (I, I, L != 0) image pairs.
    let image_lattice = [[7.0, 0.0, 0.0], [0.0, 7.0, 0.0], [0.0, 0.0, 7.0]];
    let (s, g, part) = pair_system(
        image_lattice,
        vec![[0.5, 0.2, 0.1]],
        vec![SpeciesId::new(0)],
        &species,
    );
    assert!(
        g.n_pairs() > 1,
        "periodic self-images should be in the graph"
    );
    let e_img = compute_pair_energy(&s, &g, &part, &electro, &frozen, &SelfComm).unwrap();
    assert!(e_img.u_h0 < 0.0);
    let f_img = compute_pair_energy_forces(&s, &g, &part, &electro, &frozen, &SelfComm).unwrap();
    assert_eq!(f_img, vec![[0.0, 0.0, 0.0]]);

    let h = 1.0e-4;
    let cases = [
        (
            "isolated CH",
            [[30.0, 0.0, 0.0], [0.0, 30.0, 0.0], [0.0, 0.0, 30.0]],
            vec![[0.0, 0.0, 0.0], [2.0, 0.7, 0.4]],
        ),
        (
            "periodic CH",
            // Lattice 11 > pair range 10: no self images, but the H image at x - 11 is
            // 8.5 bohr from C and enters the pair sum.
            [[11.0, 0.0, 0.0], [0.0, 11.0, 0.0], [0.0, 0.0, 11.0]],
            vec![[0.0, 0.0, 0.0], [2.5, 0.7, 0.4]],
        ),
    ];
    let species_ids = vec![SpeciesId::new(0), SpeciesId::new(1)];

    for (name, lattice, positions) in cases {
        let (structure, graph, partition) =
            pair_system(lattice, positions.clone(), species_ids.clone(), &species);
        let forces = compute_pair_energy_forces(
            &structure, &graph, &partition, &electro, &frozen, &SelfComm,
        )
        .unwrap();
        let sum: [f64; 3] = forces.iter().fold([0.0; 3], |acc, f| {
            [acc[0] + f[0], acc[1] + f[1], acc[2] + f[2]]
        });
        let sum_max = sum[0].abs().max(sum[1].abs()).max(sum[2].abs());
        assert!(
            sum_max < 1e-10,
            "{name}: pair forces do not sum to zero: {sum:?}"
        );

        let mut residuals = Vec::new();
        for axis in 0..3 {
            let mut pp = positions.clone();
            let mut pm = positions.clone();
            pp[0][axis] += h;
            pm[0][axis] -= h;
            let energy = |p: Vec<[f64; 3]>| {
                let (s, g, part) = pair_system(lattice, p, species_ids.clone(), &species);
                compute_pair_energy(&s, &g, &part, &electro, &frozen, &SelfComm)
                    .unwrap()
                    .total()
            };
            let ep = energy(pp);
            let em = energy(pm);
            let fd = -(ep - em) / (2.0 * h);
            let diff = (forces[0][axis] - fd).abs();
            residuals.push(diff);
            assert!(
                diff < 1e-6,
                "{name} atom 0 axis {axis}: analytic={:+.12e} fd={fd:+.12e} diff={diff:.3e}",
                forces[0][axis]
            );
        }
        let max_res = residuals.into_iter().fold(0.0f64, f64::max);
        eprintln!("{name}: pair force finite-difference max residual {max_res:.3e} Ha/bohr");
    }
}

#[test]
fn pair_energy_forces_are_rank_independent_and_bitwise_repeatable() {
    let species = load_ch_species();
    let electro: Vec<AtomicElectrostatics> = species
        .iter()
        .map(|s| AtomicElectrostatics::build(s).unwrap())
        .collect();
    let s_table = compute_screening_factors(&electro).unwrap();
    let frozen = FrozenSettings::new(None, None, 2, Some(s_table)).unwrap();
    let lattice = [[30.0, 0.0, 0.0], [0.0, 30.0, 0.0], [0.0, 0.0, 30.0]];
    let positions = vec![[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.1, 0.3]];
    let species_ids = vec![SpeciesId::new(0), SpeciesId::new(1), SpeciesId::new(1)];
    let (structure, graph, _) = pair_system(lattice, positions, species_ids, &species);
    let layout = OrbitalLayout::new(&structure, &species).unwrap();
    let p1 = AtomPartition::new(&structure, &layout, &graph, 1).unwrap();
    let ref_forces =
        compute_pair_energy_forces(&structure, &graph, &p1, &electro, &frozen, &SelfComm).unwrap();

    for p in [1usize, 2, 3, 5] {
        let part = AtomPartition::new(&structure, &layout, &graph, p).unwrap();
        let run = || {
            SimComm::run(p, |comm| {
                compute_pair_energy_forces(&structure, &graph, &part, &electro, &frozen, comm)
                    .unwrap()
            })
        };
        let first = run();
        let second = run();
        for rank in 0..p {
            for atom in 0..ref_forces.len() {
                for axis in 0..3 {
                    assert_eq!(
                        first[rank][atom][axis].to_bits(),
                        second[rank][atom][axis].to_bits(),
                        "P={p} rank={rank} atom={atom} axis={axis} not bitwise repeatable"
                    );
                    let diff = (first[rank][atom][axis] - ref_forces[atom][axis]).abs();
                    assert!(
                        diff < 1e-12,
                        "P={p} rank={rank} atom={atom} axis={axis} differs from P=1 by {diff:.3e}"
                    );
                }
            }
        }
    }

    // Rank-local failure (coincident distinct atoms) must reach every rank without stranding an
    // idle rank in the collective (P = 3, 5 with 2 atoms).
    let (coincident, coincident_graph, _) = pair_system(
        lattice,
        vec![[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        vec![SpeciesId::new(0), SpeciesId::new(1)],
        &species,
    );
    let coincident_layout = OrbitalLayout::new(&coincident, &species).unwrap();
    for p in [3usize, 5] {
        let part =
            AtomPartition::new(&coincident, &coincident_layout, &coincident_graph, p).unwrap();
        let energy_err = SimComm::run(p, |comm| {
            compute_pair_energy(
                &coincident,
                &coincident_graph,
                &part,
                &electro,
                &frozen,
                comm,
            )
            .is_err()
        });
        assert!(energy_err.iter().all(|&failed| failed));
        let force_err = SimComm::run(p, |comm| {
            compute_pair_energy_forces(
                &coincident,
                &coincident_graph,
                &part,
                &electro,
                &frozen,
                comm,
            )
            .is_err()
        });
        assert!(force_err.iter().all(|&failed| failed));
    }
}
