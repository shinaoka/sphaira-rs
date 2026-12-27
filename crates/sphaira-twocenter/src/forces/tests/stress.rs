//! Strain derivatives of every pair term at fixed density matrices (`energy-force.md`, "Stress" and
//! "Tests").

use sphaira_structure::FrozenSettings;

use super::*;
use crate::error::TwoCenterError;
use crate::{
    compute_pair_energy, compute_pair_energy_forces, compute_pair_energy_forces_and_stress,
    compute_screening_factors,
};

type Tensor = [[f64; 3]; 3];

/// Tolerance of the finite-difference tests in Ha (issue #98).
const FD_TOLERANCE: f64 = 1e-6;

/// Strain step of the finite-difference tests; `strain_step_ladder` shows the dependence on it.
const FD_STEP: f64 = 1e-5;

/// The six independent strain components.
const COMPONENTS: [(usize, usize); 6] = [(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)];

#[derive(Clone, Copy, Debug, PartialEq)]
enum Term {
    Pulay,
    Kinetic,
    Vnl,
    Vna,
    Pair,
}

const TERMS: [Term; 5] = [Term::Pulay, Term::Kinetic, Term::Vnl, Term::Vna, Term::Pair];

struct ChFixture {
    species: Vec<SpeciesData>,
    tables: TwoCenterTables,
    frozen: FrozenSettings,
}

/// Carbon (`s1p1`) and hydrogen (`s1`) with `f64` projector overlaps.
fn ch_fixture() -> &'static ChFixture {
    static FIXTURE: OnceLock<ChFixture> = OnceLock::new();
    FIXTURE.get_or_init(|| {
        let data = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/DFT_DATA19");
        let load = |basis: &str, vps: &str| {
            SpeciesData::from_files(basis, false, &data.join("PAO"), &data.join("VPS").join(vps))
                .unwrap()
        };
        let species = vec![
            load("C5.0-s1p1", "C_PBE19.vps"),
            load("H5.0-s1", "H_PBE19.vps"),
        ];
        let bessel = BesselParams {
            energy_cutoff_ry: 400.0,
            num_grid_k: 80,
            num_grid_r: 120,
        };
        let vna_params = VnaParams {
            buffer_l: 1,
            n_rad: 2,
            n_gl_radial: 60,
            n_gl_k: 60,
            c_threshold: 1e-15,
            overlap_precision: VnaOverlapPrecision::F64,
        };
        let tables = TwoCenterTables::build_with_params(&species, bessel, vna_params).unwrap();
        let screening = compute_screening_factors(&tables.electrostatics).unwrap();
        let frozen = FrozenSettings::new(None, None, species.len(), Some(screening)).unwrap();
        ChFixture {
            species,
            tables,
            frozen,
        }
    })
}

struct Case {
    structure: Structure,
    graph: Arc<PairGraph>,
    layout: Arc<OrbitalLayout>,
    n_spin: usize,
}

fn ch_structure(lattice: Tensor, positions: Vec<[f64; 3]>, species: &[usize]) -> Structure {
    Structure::new(
        lattice,
        positions,
        species.iter().map(|&s| SpeciesId::new(s)).collect(),
        vec![[0.5, 0.5]; species.len()],
    )
    .unwrap()
}

/// Weights of one rank: `(rho, epsilon)`.
type Weights = (BlockMatrix<f64>, BlockMatrix<f64>);

impl Case {
    fn new(lattice: Tensor, positions: Vec<[f64; 3]>, species: &[usize], n_spin: usize) -> Self {
        let fixture = ch_fixture();
        let structure = ch_structure(lattice, positions, species);
        let layout = Arc::new(OrbitalLayout::new(&structure, &fixture.species).unwrap());
        let graph = Arc::new(PairGraph::from_species(&structure, &fixture.species).unwrap());
        let case = Self {
            structure,
            graph,
            layout,
            n_spin,
        };
        // All cutoffs are 5 bohr. The matrix elements stop at 10 bohr with a small jump, so no
        // pair may cross that distance under the largest strain used here.
        for pair in case.pairs() {
            let d = case.distance(pair);
            assert!(
                d < 9.9,
                "pair {pair:?} at {d} bohr is too close to the cutoff"
            );
        }
        case
    }

    /// Three atoms of two species in a skewed cell of low symmetry. The images along the first
    /// lattice vector are inside the pair range.
    fn skewed(n_spin: usize) -> Self {
        Self::new(
            [[5.6, 0.7, -0.5], [1.9, 12.6, 0.9], [-1.4, 1.2, 12.9]],
            vec![[0.3, 0.2, 0.1], [2.0, 1.2, 0.8], [1.1, 2.7, -1.2]],
            &[0, 1, 0],
            n_spin,
        )
    }

    /// One carbon atom per skewed cell: only image pairs. The second neighbor along the first
    /// lattice vector is inside the damping interval (9, 10), with a common neighbor halfway.
    fn one_atom() -> Self {
        Self::new(
            [[4.6, 0.9, -0.6], [1.7, 8.3, 0.8], [-1.2, 1.4, 8.6]],
            vec![[0.4, -0.3, 0.2]],
            &[0],
            1,
        )
    }

    fn pairs(&self) -> impl Iterator<Item = sphaira_comm::PairId> + '_ {
        (0..self.structure.n_atoms()).flat_map(|a| self.graph.row_pairs(AtomId::new(a)))
    }

    fn is_image(&self, pair: sphaira_comm::PairId) -> bool {
        self.graph.pair_row(pair) == self.graph.pair_col(pair)
            && self.graph.pair_cell(pair) != Cell::new([0, 0, 0])
    }

    fn distance(&self, pair: sphaira_comm::PairId) -> f64 {
        let g = &self.graph;
        let tau =
            self.structure
                .displacement(g.pair_row(pair), g.pair_col(pair), g.pair_cell(pair));
        tau.iter().map(|t| t * t).sum::<f64>().sqrt()
    }

    fn partition(&self, n_ranks: usize) -> Arc<AtomPartition> {
        Arc::new(AtomPartition::new(&self.structure, &self.layout, &self.graph, n_ranks).unwrap())
    }

    fn weights(&self, partition: &Arc<AtomPartition>, rank: usize) -> Weights {
        let matrix = |seed| {
            make_symmetric_matrix(
                Arc::clone(&self.graph),
                Arc::clone(&self.layout),
                Arc::clone(partition),
                rank,
                self.n_spin,
                seed,
                [1.0, 0.82],
            )
        };
        (matrix(401), matrix(433))
    }

    /// The structure after `r -> (1 + eps) r` of the lattice vectors and the atoms.
    fn strained(&self, eps: Tensor) -> Structure {
        let apply = |r: [f64; 3]| -> [f64; 3] {
            std::array::from_fn(|g| r[g] + (0..3).map(|e| eps[g][e] * r[e]).sum::<f64>())
        };
        Structure::new(
            self.structure.lattice().map(apply),
            self.structure
                .positions()
                .iter()
                .copied()
                .map(apply)
                .collect(),
            self.structure.species_ids().to_vec(),
            self.structure.init_electrons_all().to_vec(),
        )
        .unwrap()
    }

    /// Energy whose strain derivative is `term`, at the fixed graph and weights.
    fn energy(
        &self,
        term: Term,
        structure: &Structure,
        partition: &Arc<AtomPartition>,
        (rho, epsilon): &Weights,
    ) -> f64 {
        let ChFixture { tables, frozen, .. } = ch_fixture();
        let (g, l, a) = (
            Arc::clone(&self.graph),
            Arc::clone(&self.layout),
            Arc::clone(partition),
        );
        let n_spin = self.n_spin;
        match term {
            Term::Pulay => -energy_overlap(structure, g, l, a, n_spin, tables, epsilon),
            Term::Kinetic => energy_kinetic(structure, g, l, a, n_spin, tables, rho),
            Term::Vnl => energy_vnl(structure, g, l, a, n_spin, tables, rho),
            Term::Vna => energy_vna(structure, g, l, a, n_spin, tables, rho),
            Term::Pair => {
                compute_pair_energy(structure, &g, &a, &tables.electrostatics, frozen, &SelfComm)
                    .unwrap()
                    .total()
            }
        }
    }

    fn forces_and_stress<C: Comm>(
        &self,
        term: Term,
        comm: &C,
        partition: &Arc<AtomPartition>,
        (rho, epsilon): &Weights,
    ) -> Result<ForcesAndStress, TwoCenterError> {
        let ChFixture {
            tables: t, frozen, ..
        } = ch_fixture();
        let (s, n_spin) = (&self.structure, self.n_spin);
        let (g, l, a) = (
            Arc::clone(&self.graph),
            Arc::clone(&self.layout),
            Arc::clone(partition),
        );
        let (basis, k_grid, k_grid_gl) = (&t.species_basis, &t.k_grid_uniform, &t.k_grid_gl);
        match term {
            Term::Pulay => compute_pulay_forces_and_stress(
                comm, s, g, l, a, n_spin, basis, k_grid, &t.gaunt, epsilon,
            ),
            Term::Kinetic => compute_kinetic_forces_and_stress(
                comm, s, g, l, a, n_spin, basis, k_grid, &t.gaunt, rho,
            ),
            Term::Vnl => compute_vnl_forces_and_stress(
                comm,
                s,
                g,
                l,
                a,
                n_spin,
                basis,
                &t.species_nl,
                k_grid,
                &t.gaunt,
                rho,
            ),
            Term::Vna => compute_vna_forces_and_stress(
                comm,
                s,
                g,
                l,
                a,
                n_spin,
                basis,
                &t.species_vna,
                k_grid_gl,
                &t.gaunt,
                rho,
            ),
            Term::Pair => {
                compute_pair_energy_forces_and_stress(s, &g, &a, &t.electrostatics, frozen, comm)
            }
        }
    }

    fn forces<C: Comm>(
        &self,
        term: Term,
        comm: &C,
        partition: &Arc<AtomPartition>,
        (rho, epsilon): &Weights,
    ) -> Vec<[f64; 3]> {
        let ChFixture {
            tables: t, frozen, ..
        } = ch_fixture();
        let (s, n_spin) = (&self.structure, self.n_spin);
        let (g, l, a) = (
            Arc::clone(&self.graph),
            Arc::clone(&self.layout),
            Arc::clone(partition),
        );
        let (basis, k_grid, k_grid_gl) = (&t.species_basis, &t.k_grid_uniform, &t.k_grid_gl);
        match term {
            Term::Pulay => {
                compute_pulay_forces(comm, s, g, l, a, n_spin, basis, k_grid, &t.gaunt, epsilon)
            }
            Term::Kinetic => {
                compute_kinetic_forces(comm, s, g, l, a, n_spin, basis, k_grid, &t.gaunt, rho)
            }
            Term::Vnl => compute_vnl_forces(
                comm,
                s,
                g,
                l,
                a,
                n_spin,
                basis,
                &t.species_nl,
                k_grid,
                &t.gaunt,
                rho,
            ),
            Term::Vna => compute_vna_forces(
                comm,
                s,
                g,
                l,
                a,
                n_spin,
                basis,
                &t.species_vna,
                k_grid_gl,
                &t.gaunt,
                rho,
            ),
            Term::Pair => compute_pair_energy_forces(s, &g, &a, &t.electrostatics, frozen, comm),
        }
        .unwrap()
    }

    /// Central difference of the energy of `term` for the strain `±h · direction`.
    fn finite_difference(
        &self,
        term: Term,
        direction: Tensor,
        h: f64,
        partition: &Arc<AtomPartition>,
        weights: &Weights,
    ) -> f64 {
        let energy = |sign: f64| {
            let strained = self.strained(direction.map(|row| row.map(|x| sign * h * x)));
            self.energy(term, &strained, partition, weights)
        };
        (energy(1.0) - energy(-1.0)) / (2.0 * h)
    }

    /// Largest difference between the symmetrized stress of `term` and central differences with
    /// the symmetric strains of the six components (`ε_γη = ε_ηγ = h/2` off the diagonal).
    fn max_fd_residual(&self, term: Term, h: f64) -> f64 {
        let partition = self.partition(1);
        let weights = self.weights(&partition, 0);
        let ForcesAndStress { stress, .. } = self
            .forces_and_stress(term, &SelfComm, &partition, &weights)
            .unwrap();
        let residual = &|(g, e): (usize, usize)| {
            let mut direction = [[0.0; 3]; 3];
            direction[g][e] += 0.5;
            direction[e][g] += 0.5;
            let fd = self.finite_difference(term, direction, h, &partition, &weights);
            let analytic = 0.5 * (stress[g][e] + stress[e][g]);
            // A component that vanishes would not test anything.
            assert!(
                analytic.abs() > 10.0 * FD_TOLERANCE,
                "{term:?} component ({g}, {e}) is only {analytic:.3e} Ha"
            );
            analytic - fd
        };
        // The components are independent; `Ucore + UH0` is slow enough to run them side by side.
        let residuals = std::thread::scope(|scope| {
            COMPONENTS
                .map(|component| scope.spawn(move || residual(component)))
                .map(|thread| thread.join().unwrap())
        });
        max_abs_residual(&residuals)
    }

    fn assert_stress_matches_finite_difference(&self, name: &str, term: Term) {
        let max = self.max_fd_residual(term, FD_STEP);
        eprintln!("{name} {term:?}: stress max residual {max:.3e} Ha at step {FD_STEP:.0e}");
        assert!(
            max < FD_TOLERANCE,
            "{name} {term:?}: stress residual {max:.3e} Ha"
        );
    }
}

fn assert_skewed(term: Term) {
    let case = Case::skewed(1);
    assert!(case.pairs().any(|p| case.is_image(p)), "no image pair");
    case.assert_stress_matches_finite_difference("three atoms", term);
}

#[test]
fn pulay_stress_matches_finite_difference() {
    assert_skewed(Term::Pulay);
}

#[test]
fn kinetic_stress_matches_finite_difference() {
    assert_skewed(Term::Kinetic);
}

#[test]
fn vnl_stress_matches_finite_difference() {
    assert_skewed(Term::Vnl);
}

#[test]
fn vna_stress_matches_finite_difference() {
    assert_skewed(Term::Vna);
}

#[test]
fn pair_energy_stress_matches_finite_difference() {
    assert_skewed(Term::Pair);
}

/// With one atom per cell there is no force, and the whole stress comes from image pairs.
#[test]
fn image_pairs_alone_give_the_stress() {
    let case = Case::one_atom();
    let zero = Cell::new([0, 0, 0]);
    assert!(
        case.pairs()
            .all(|p| case.is_image(p) || case.graph.pair_cell(p) == zero)
    );
    assert!(
        case.pairs()
            .any(|p| case.is_image(p) && (9.0..10.0).contains(&case.distance(p))),
        "no image pair inside the damping interval"
    );
    let partition = case.partition(1);
    let weights = case.weights(&partition, 0);
    for term in TERMS {
        let ForcesAndStress { forces, .. } = case
            .forces_and_stress(term, &SelfComm, &partition, &weights)
            .unwrap();
        assert!(max_abs_residual(&forces[0]) < 1e-14, "{term:?}: {forces:?}");
        case.assert_stress_matches_finite_difference("one atom", term);
    }
}

/// The first index is the direction of the derivative, the second the component of the vector:
/// one strain component at a time, which a symmetric strain cannot tell apart.
#[test]
fn unsymmetrized_stress_index_order_matches_finite_difference() {
    let case = Case::skewed(1);
    let partition = case.partition(1);
    let weights = case.weights(&partition, 0);
    for term in [Term::Pulay, Term::Kinetic, Term::Vnl, Term::Vna] {
        let ForcesAndStress { stress, .. } = case
            .forces_and_stress(term, &SelfComm, &partition, &weights)
            .unwrap();
        let mut residuals = Vec::new();
        let mut asymmetry = 0.0f64;
        for g in 0..3 {
            for e in 0..3 {
                let mut direction = [[0.0; 3]; 3];
                direction[g][e] = 1.0;
                let fd = case.finite_difference(term, direction, FD_STEP, &partition, &weights);
                residuals.push(stress[g][e] - fd);
                asymmetry = asymmetry.max((stress[g][e] - stress[e][g]).abs());
            }
        }
        let max = max_abs_residual(&residuals);
        eprintln!(
            "{term:?}: nine components, max residual {max:.3e} Ha, asymmetry {asymmetry:.3e}"
        );
        assert!(max < FD_TOLERANCE, "{term:?}: residual {max:.3e} Ha");
        assert!(
            asymmetry > 100.0 * FD_TOLERANCE,
            "{term:?}: too symmetric to test the index order"
        );
    }
}

#[test]
fn forces_are_bitwise_unchanged_by_the_stress() {
    for case in [Case::skewed(2), Case::one_atom()] {
        let partition = case.partition(1);
        let weights = case.weights(&partition, 0);
        for term in TERMS {
            let forces = case.forces(term, &SelfComm, &partition, &weights);
            let ForcesAndStress {
                forces: with_stress,
                ..
            } = case
                .forces_and_stress(term, &SelfComm, &partition, &weights)
                .unwrap();
            let bits = |f: &[[f64; 3]]| f.as_flattened().iter().map(|x| x.to_bits()).collect();
            let (a, b): (Vec<u64>, Vec<u64>) = (bits(&forces), bits(&with_stress));
            assert_eq!(a, b, "{term:?}: {forces:?} != {with_stress:?}");
        }
    }
}

#[test]
fn stress_is_rank_independent_and_bitwise_repeatable() {
    let case = Case::skewed(2);
    let run = |p: usize| -> Vec<[Tensor; 5]> {
        let partition = case.partition(p);
        if p > case.structure.n_atoms() {
            assert!(
                (0..p).any(|rank| partition.local_atoms(rank).is_empty()),
                "P={p}: no rank without atoms"
            );
        }
        SimComm::run(p, |comm| {
            let weights = case.weights(&partition, comm.rank());
            TERMS.map(|term| {
                case.forces_and_stress(term, comm, &partition, &weights)
                    .unwrap()
                    .stress
            })
        })
    };
    let bits = |s: &Tensor| -> Vec<u64> { s.as_flattened().iter().map(|x| x.to_bits()).collect() };
    let mut reference: Option<[Tensor; 5]> = None;
    for p in [1usize, 2, 3, 5] {
        let (first, second) = std::thread::scope(|scope| {
            let second = scope.spawn(|| run(p));
            (run(p), second.join().unwrap())
        });
        let reference = reference.get_or_insert(first[0]);
        for (t, term) in TERMS.into_iter().enumerate() {
            for rank in 0..p {
                let expected = bits(&first[0][t]);
                assert_eq!(
                    bits(&first[rank][t]),
                    expected,
                    "P={p} rank={rank} {term:?}"
                );
                assert_eq!(
                    bits(&second[rank][t]),
                    expected,
                    "P={p} rank={rank} {term:?} repeat"
                );
            }
            let difference: Vec<f64> = (first[0][t].as_flattened().iter())
                .zip(reference[t].as_flattened())
                .map(|(a, b)| a - b)
                .collect();
            let relative =
                max_abs_residual(&difference) / max_abs_residual(reference[t].as_flattened());
            eprintln!("P={p} {term:?}: relative stress difference from P=1 {relative:.3e}");
            assert!(relative < 1e-12, "P={p} {term:?}: relative {relative:.3e}");
        }
    }
}

/// A rank with invalid input must not leave the others waiting in the reduction.
#[test]
fn one_rank_validation_failure_reaches_every_rank_with_stress() {
    let case = Case::skewed(1);
    for p in [2usize, 5] {
        let partition = case.partition(p);
        let results = SimComm::run(p, |comm| {
            // Rank 1 passes the matrices of rank 0.
            let matrix_rank = if comm.rank() == 1 { 0 } else { comm.rank() };
            let weights = case.weights(&partition, matrix_rank);
            [Term::Pulay, Term::Kinetic, Term::Vnl, Term::Vna].map(|term| {
                case.forces_and_stress(term, comm, &partition, &weights)
                    .unwrap_err()
            })
        });
        for (rank, errors) in results.iter().enumerate() {
            for error in errors {
                assert_eq!(
                    matches!(error, TwoCenterError::PeerRankFailed),
                    rank != 1,
                    "P={p} rank={rank}: {error}"
                );
            }
        }
    }
}

/// Prints the finite-difference residual of every term against the strain step: `O(h²)` truncation
/// at large steps, rounding of the energies at small ones.
#[test]
#[ignore = "heavy"]
fn strain_step_ladder() {
    for (name, case) in [
        ("three atoms", Case::skewed(1)),
        ("one atom", Case::one_atom()),
    ] {
        for term in TERMS {
            let residuals = [1e-2, 1e-3, 1e-4, 1e-5, 1e-6].map(|h| case.max_fd_residual(term, h));
            eprintln!(
                "{name} {term:?}: residual at steps 1e-2..1e-6 {}",
                residuals.map(|r| format!("{r:.1e}")).join(" ")
            );
            let ratio = residuals[0] / residuals[1];
            assert!(
                (50.0..200.0).contains(&ratio),
                "{name} {term:?}: residual is not O(h^2): ratio {ratio:.1}"
            );
            assert!(residuals[2] < FD_TOLERANCE && residuals[3] < FD_TOLERANCE);
        }
    }
}
