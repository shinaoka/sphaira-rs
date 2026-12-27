//! Stress of the atomic-density XC correction (`energy-force.md`, "Stress", row "Atomic-density
//! correction") against central differences of the energies under strain.

use sphaira_atomdata::{Interpolation, RadialTable};

use super::*;

/// `(γ, η)` of the six independent components.
const COMPONENTS: [(usize, usize); 6] = [(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)];

/// Even and odd divisions.
const DIVISIONS: [usize; 3] = [10, 9, 12];

type Matrix = [[f64; 3]; 3];

/// Symmetric strain whose derivative is component `(γ, η)`: `ε_γη = ε_ηγ = h/2` off the diagonal.
fn symmetric_strain((g, e): (usize, usize), h: f64) -> Matrix {
    let mut eps = [[0.0; 3]; 3];
    eps[g][e] += 0.5 * h;
    eps[e][g] += 0.5 * h;
    eps
}

/// `(1 + ε) v`.
fn strained(eps: &Matrix, v: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|g| v[g] + eps[g][0] * v[0] + eps[g][1] * v[1] + eps[g][2] * v[2])
}

/// C (with a partial core) and H in a skewed cell without symmetry. The cell is shorter than twice
/// the PAO cutoff (10 bohr), so each atom overlaps its own periodic images.
fn skewed_structure(eps: &Matrix) -> Structure {
    let lattice = [[8.2, 0.3, -0.5], [1.9, 8.9, 0.7], [-1.1, 2.3, 9.4]];
    let positions = [[2.6, 2.8, 2.7], [4.1, 3.5, 3.6]];
    Structure::new(
        lattice.map(|a| strained(eps, a)),
        positions.map(|r| strained(eps, r)).to_vec(),
        vec![SpeciesId::new(0), SpeciesId::new(1)],
        vec![[2.0, 2.0], [0.5, 0.5]],
    )
    .unwrap()
}

/// Everything that depends on the strain, on one rank of `comm`.
struct Case {
    structure: Structure,
    graph: PairGraph,
    atoms: Arc<AtomPartition>,
    spheres: AtomSpheres,
    plan: SpherePlan,
    atomic_density: RealField,
    pcc_density: RealField,
}

impl Case {
    fn new<C: Comm>(
        comm: &C,
        tables: &[SpeciesGridTables],
        open_core: &[PccOpenCore],
        n_spin: usize,
        eps: &Matrix,
    ) -> Self {
        let (size, rank) = (comm.size(), comm.rank());
        let structure = skewed_structure(eps);
        let cutoffs: Vec<_> = tables.iter().map(|t| t.cutoff_radius()).collect();
        let graph = PairGraph::from_atom_cutoffs(&structure, &cutoffs).unwrap();
        let layout = OrbitalLayout::from_counts(vec![4, 1]);
        let atoms = Arc::new(AtomPartition::new(&structure, &layout, &graph, size).unwrap());
        // The grid is strained with the cell: fixed divisions, strained origin.
        let origin = strained(eps, [0.13, -0.21, 0.34]);
        let spec = Arc::new(GridSpec::from_divisions(&structure, DIVISIONS, Some(origin)).unwrap());
        let grid = Arc::new(GridPartition::new(spec.divisions(), size).unwrap());
        let spheres =
            AtomSpheres::from_cutoffs(spec, &structure, &cutoffs, Arc::clone(&atoms), rank)
                .unwrap();
        let plan = SpherePlan::build(comm, grid, &spheres).unwrap();
        let atomic_density =
            build_atomic_density(comm, &structure, tables, &spheres, &plan).unwrap();
        let pcc_density =
            build_pcc_density(comm, &structure, tables, open_core, &spheres, &plan, n_spin)
                .unwrap();
        Self {
            structure,
            graph,
            atoms,
            spheres,
            plan,
            atomic_density,
            pcc_density,
        }
    }

    /// Contributions to `ΔE_xc^(0)`: `-E_xc^{grid,0}` and `E_xc^(0)`.
    fn energies(&self, tables: &[SpeciesGridTables], quadrature: AtomicXcQuadrature) -> [f64; 2] {
        let grid = compute_atomic_xc_grid_term(&SelfComm, &self.atomic_density, &self.pcc_density)
            .unwrap();
        let atomic = compute_atomic_xc_quadrature_term(
            &SelfComm,
            &self.structure,
            &self.graph,
            &self.atoms,
            tables,
            quadrature,
        )
        .unwrap();
        [-grid, atomic]
    }

    /// Forces and stress of the grid part and of the atom-centred part.
    fn forces_and_stress<C: Comm>(
        &self,
        comm: &C,
        tables: &[SpeciesGridTables],
        quadrature: AtomicXcQuadrature,
    ) -> [ForcesAndStress; 2] {
        [
            compute_atomic_xc_grid_term_forces_and_stress(
                comm,
                &self.structure,
                tables,
                &self.spheres,
                &self.plan,
                &self.atomic_density,
                &self.pcc_density,
            )
            .unwrap(),
            compute_atomic_xc_quadrature_term_forces_and_stress(
                comm,
                &self.structure,
                &self.graph,
                &self.atoms,
                tables,
                quadrature,
            )
            .unwrap(),
        ]
    }

    /// The same forces from the functions without stress.
    fn forces<C: Comm>(
        &self,
        comm: &C,
        tables: &[SpeciesGridTables],
        quadrature: AtomicXcQuadrature,
    ) -> [Vec<[f64; 3]>; 2] {
        [
            compute_atomic_xc_grid_term_forces(
                comm,
                &self.structure,
                tables,
                &self.spheres,
                &self.plan,
                &self.atomic_density,
                &self.pcc_density,
            )
            .unwrap(),
            compute_atomic_xc_quadrature_term_forces(
                comm,
                &self.structure,
                &self.graph,
                &self.atoms,
                tables,
                quadrature,
            )
            .unwrap(),
        ]
    }
}

/// Density tables of C and H from the data files, with the interpolation and the cutoff of
/// [`SpeciesGridTables::from_species`], but without the neutral-atom potential, which takes seconds
/// to build and does not enter here.
fn ch_tables() -> Vec<SpeciesGridTables> {
    [load_c_species(), load_h_species()]
        .iter()
        .map(|s| {
            let table = |t: &Option<RadialTable>| {
                t.clone()
                    .map(|t| t.with_interpolation(Interpolation::CubicInLnR))
            };
            let r_c = s.cutoff_radius();
            let density = table(&s.pao().valence_density).map(|t| t.with_cutoff(r_c));
            let pcc = table(&s.vps().pcc_density);
            SpeciesGridTables::from_tables(s.valence_charge(), r_c, density, pcc, None).unwrap()
        })
        .collect()
}

const QUADRATURE: AtomicXcQuadrature = AtomicXcQuadrature {
    n_radial: 24,
    n_lebedev: 50,
};

/// Labels of the two parts, in the order of [`Case::energies`].
const PARTS: [&str; 2] = ["grid", "atom-centred"];

/// Residuals `[grid, atom-centred, sum]` of `derivative` against the central difference of the
/// energies under `±strain`, where `strain` has the amplitude `h`.
fn strain_residuals(
    tables: &[SpeciesGridTables],
    strain: &Matrix,
    h: f64,
    derivative: [f64; 2],
) -> [f64; 3] {
    let energies = |sign: f64| {
        let eps = strain.map(|row| row.map(|x| sign * x));
        Case::new(&SelfComm, tables, &[PccOpenCore::Balanced; 2], 1, &eps)
            .energies(tables, QUADRATURE)
    };
    let (plus, minus) = (energies(1.0), energies(-1.0));
    let sum_fd = ((plus[0] + plus[1]) - (minus[0] + minus[1])) / (2.0 * h);
    let part = |t: usize| derivative[t] - (plus[t] - minus[t]) / (2.0 * h);
    [part(0), part(1), derivative[0] + derivative[1] - sum_fd].map(f64::abs)
}

#[test]
fn stress_matches_finite_differences_under_strain_with_partial_core() {
    let tables = ch_tables();
    // The two parts use different partial-core interpolants (`grid-poisson-xc.md` §4.7).
    let r = 0.777;
    assert!(tables[0].eval_pcc_density(r) > 1e-3);
    assert_ne!(
        tables[0].eval_pcc_density(r),
        tables[0].eval_atom_centered_pcc_density(r)
    );
    let case = Case::new(
        &SelfComm,
        &tables,
        &[PccOpenCore::Balanced; 2],
        1,
        &[[0.0; 3]; 3],
    );
    // Atom 0 has periodic images of itself among its neighbours.
    let atom = AtomId::new(0);
    assert!(
        case.graph
            .row_pairs(atom)
            .filter(|&pair| case.graph.pair_col(pair) == atom)
            .count()
            > 1
    );
    let [grid, atomic] = case
        .forces_and_stress(&SelfComm, &tables, QUADRATURE)
        .map(|r| r.stress);

    // The PZ81 correlation energy jumps at r_s = 1 by 3.2e-5 Ha per electron: a grid or quadrature
    // point crossing that density within ±h would add J / 2h to a residual. None does here.
    let h = 1.0e-4;
    let mut residuals = [const { Vec::new() }; 3];
    for (g, e) in COMPONENTS {
        let derivative = [&grid, &atomic].map(|s| 0.5 * (s[g][e] + s[e][g]));
        let res = strain_residuals(&tables, &symmetric_strain((g, e), h), h, derivative);
        eprintln!(
            "symmetric strain {g}{e}: grid={:+.12e} atom-centred={:+.12e}; residuals {:.3e} {:.3e} sum {:.3e}",
            derivative[0], derivative[1], res[0], res[1], res[2]
        );
        for (all, r) in residuals.iter_mut().zip(res) {
            all.push(r);
        }
        if g == e {
            continue;
        }
        // A one-sided shear fixes which index of the returned tensor belongs to the gradient.
        for (g, e) in [(g, e), (e, g)] {
            let mut eps = [[0.0; 3]; 3];
            eps[g][e] = h;
            let res = strain_residuals(&tables, &eps, h, [grid[g][e], atomic[g][e]]);
            for (all, r) in residuals.iter_mut().zip(res) {
                all.push(r);
            }
        }
    }
    let [grid_res, atomic_res, sum_res] = residuals.map(max_finite_residual);
    eprintln!(
        "atomic XC correction stress FD max residuals: grid={grid_res:.3e} \
         atom-centred={atomic_res:.3e} sum={sum_res:.3e} Ha"
    );
    // Tighter than the required 1e-6 Ha: with the partial-core table of the grid part, the
    // atom-centred stress would be wrong by only 9.9e-7 Ha here.
    assert!(grid_res < 1e-7, "grid part: {grid_res:.3e} Ha");
    assert!(atomic_res < 1e-8, "atom-centred part: {atomic_res:.3e} Ha");
    assert!(sum_res < 1e-7, "sum: {sum_res:.3e} Ha");
}

#[test]
fn stress_is_rank_independent_and_forces_are_bitwise_unchanged_with_simcomm() {
    let tables = ch_tables();
    let bits =
        |v: &[[f64; 3]]| -> Vec<u64> { v.as_flattened().iter().map(|x| x.to_bits()).collect() };
    for (n_spin, open_core) in [
        (1, [PccOpenCore::Balanced; 2]),
        (2, [PccOpenCore::Up, PccOpenCore::Balanced]),
    ] {
        let run = |p: usize| {
            let tables = tables.clone();
            SimComm::run(p, move |comm| {
                let case = Case::new(comm, &tables, &open_core, n_spin, &[[0.0; 3]; 3]);
                (
                    case.forces_and_stress(comm, &tables, QUADRATURE),
                    case.forces(comm, &tables, QUADRATURE),
                )
            })
        };
        let serial = run(1);
        // More ranks than atoms: some ranks own none.
        for p in [1usize, 2, 3, 5] {
            let (first, second) = (run(p), run(p));
            for (rank, ((with_stress, forces), (again, _))) in first.iter().zip(&second).enumerate()
            {
                for (t, part) in PARTS.iter().enumerate() {
                    let context = format!("n_spin={n_spin} P={p} rank={rank} {part}");
                    let ForcesAndStress { forces: f, stress } = &with_stress[t];
                    assert_eq!(bits(f), bits(&forces[t]), "{context}: forces");
                    assert_eq!(
                        bits(f),
                        bits(&again[t].forces),
                        "{context}: forces repeated"
                    );
                    assert_eq!(bits(stress), bits(&again[t].stress), "{context}: repeated");
                    assert_eq!(
                        bits(stress),
                        bits(&first[0].0[t].stress),
                        "{context}: rank 0"
                    );
                    let expected = &serial[0].0[t].stress;
                    for (x, y) in stress.as_flattened().iter().zip(expected.as_flattened()) {
                        let diff = (x - y).abs();
                        assert!(diff < 1e-13, "{context}: differs from P=1 by {diff:.3e}");
                    }
                }
            }
        }
    }
}
