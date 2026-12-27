use std::sync::{Arc, LazyLock};

use sphaira_atomdata::SpeciesData;
use sphaira_blocks::BlockMatrix;
use sphaira_comm::{Comm, SelfComm, SimComm, SpeciesId, Spin};
use sphaira_structure::{AtomPartition, OrbitalLayout, PairGraph, Structure};

use super::*;
use crate::constants::{
    PccOpenCore, SpeciesGridTables, build_atomic_density, build_pcc_density, build_v_na_grid,
};
use crate::density::build_electron_density;
use crate::field::{GIndexConvention, SpectrumKind};
use crate::forces::tests::{add_total_density, load_c_species, load_h_species, make_symmetric_rho};
use crate::forces::{
    compute_atomic_density_grid_forces, compute_basis_grid_forces,
    compute_partial_core_grid_forces, compute_v_na_grid_forces,
};
use crate::partition::GridPartition;
use crate::plans::SpherePlan;
use crate::poisson::{CoulombCutoff, LocalPoissonSolver, PoissonConfig, PoissonSolver};
use crate::spec::GridSpec;
use crate::spheres::{AtomSpheres, OrbitalPrecision};
use crate::test_util::max_finite_residual;
use crate::xc::{XcGridOutput, compute_u_h1, compute_xc_grid};

type Matrix = [[f64; 3]; 3];

/// Independent components of a symmetric strain.
const COMPONENTS: [[usize; 2]; 6] = [[0, 0], [1, 1], [2, 2], [0, 1], [0, 2], [1, 2]];

const LATTICE: Matrix = [[10.4, 0.5, -0.3], [1.9, 11.1, 0.7], [-1.1, 1.4, 10.8]];
const ORIGIN: [f64; 3] = [0.13, -0.21, 0.07];
const POSITIONS: [[f64; 3]; 2] = [[2.6, 2.8, 2.7], [4.2, 3.4, 1.9]];

/// `(1 + ε) v` with `ε_γη = ε_ηγ = h/2` (`h` for a diagonal component).
fn strained(v: [f64; 3], [gamma, eta]: [usize; 2], h: f64) -> [f64; 3] {
    let mut out = v;
    out[gamma] += 0.5 * h * v[eta];
    out[eta] += 0.5 * h * v[gamma];
    out
}

fn symmetrized(stress: &Matrix, [gamma, eta]: [usize; 2]) -> f64 {
    0.5 * (stress[gamma][eta] + stress[eta][gamma])
}

fn add(total: &mut Matrix, term: &Matrix) {
    for (dst, x) in total.as_flattened_mut().iter_mut().zip(term.as_flattened()) {
        *dst += x;
    }
}

fn structure_and_spec(
    divisions: [usize; 3],
    component: [usize; 2],
    h: f64,
) -> (Structure, Arc<GridSpec>) {
    let structure = Structure::new(
        LATTICE.map(|v| strained(v, component, h)),
        POSITIONS.map(|v| strained(v, component, h)).to_vec(),
        vec![SpeciesId::new(0), SpeciesId::new(1)],
        vec![[2.0, 2.0], [0.5, 0.5]],
    )
    .unwrap();
    let origin = strained(ORIGIN, component, h);
    let spec = Arc::new(GridSpec::from_divisions(&structure, divisions, Some(origin)).unwrap());
    (structure, spec)
}

/// Deterministic values in `(0, 1)`.
fn random_values(n: usize, mut state: u64) -> Vec<f64> {
    (0..n)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((state >> 11) as f64) / ((1u64 << 53) as f64)
        })
        .collect()
}

/// Central difference of `energy(component, h)` against `stress`, all six components. Returns the
/// largest absolute difference of the diagonal and of the off-diagonal components.
fn residuals(
    name: &str,
    stress: &Matrix,
    h: f64,
    energy: impl Fn([usize; 2], f64) -> f64,
) -> [f64; 2] {
    let difference = |component: &[usize; 2]| {
        let fd = (energy(*component, h) - energy(*component, -h)) / (2.0 * h);
        let analytic = symmetrized(stress, *component);
        eprintln!(
            "{name} {component:?} h={h:.0e}: analytic={analytic:+.12e} fd={fd:+.12e} diff={:.2e}",
            (analytic - fd).abs()
        );
        (analytic - fd).abs()
    };
    [
        max_finite_residual(COMPONENTS[..3].iter().map(difference)),
        max_finite_residual(COMPONENTS[3..].iter().map(difference)),
    ]
}

/// C (with a partial core) and H. Building the tables dominates the time of a case, so all cases
/// share them.
static SPECIES: LazyLock<(Vec<SpeciesData>, Vec<SpeciesGridTables>)> = LazyLock::new(|| {
    let species = vec![load_c_species(), load_h_species()];
    let tables = species
        .iter()
        .map(|s| SpeciesGridTables::from_species(s).unwrap())
        .collect();
    (species, tables)
});

/// Grid terms at a fixed density matrix.
struct FixedRhoCase {
    functional: XcFunctional,
    n_spin: usize,
    v_na_on_grid: bool,
    open_core: [PccOpenCore; 2],
    divisions: [usize; 3],
    species: &'static [SpeciesData],
    tables: &'static [SpeciesGridTables],
    rho: BlockMatrix<f64>,
}

/// Fields and energies of a [`FixedRhoCase`] at one strain.
struct GridState {
    structure: Structure,
    spec: Arc<GridSpec>,
    partition: Arc<GridPartition>,
    spheres: AtomSpheres,
    plan: SpherePlan,
    density: RealField,
    pcc: RealField,
    v_na: Option<RealField>,
    delta_n: RealField,
    v_hartree: RealField,
    xc: XcGridOutput,
    solver: LocalPoissonSolver,
    halo: HaloPlan,
    fit: GradFit27,
    /// `UH1 + Uxc`, plus `Una` with `V_NA` on the grid.
    energy: f64,
}

impl FixedRhoCase {
    fn new(
        functional: XcFunctional,
        n_spin: usize,
        v_na_on_grid: bool,
        open_core: [PccOpenCore; 2],
        divisions: [usize; 3],
    ) -> Self {
        let (species, tables) = &*SPECIES;
        let (structure, _) = structure_and_spec(divisions, [0, 0], 0.0);
        let layout = Arc::new(OrbitalLayout::new(&structure, species).unwrap());
        let graph = Arc::new(PairGraph::from_species(&structure, species).unwrap());
        let atoms = Arc::new(AtomPartition::new(&structure, &layout, &graph, 1).unwrap());
        let mut rho = make_symmetric_rho(Arc::clone(&graph), layout, atoms, 0, n_spin, [1.0; 2]);
        if n_spin == 2 {
            // C mostly up and H mostly down, so that ζ varies over the grid.
            for (i, &pair) in rho.local_pairs().to_vec().iter().enumerate() {
                let transpose = graph.pair_transpose(pair);
                let sites = graph.pair_col(pair).index() + graph.pair_col(transpose).index();
                for (s, sign) in [1.0, -1.0].into_iter().enumerate() {
                    for x in rho.local_block_mut(Spin::new(s), i) {
                        *x *= 1.0 + sign * [0.4, 0.1, -0.3][sites];
                    }
                }
            }
        }
        Self {
            functional,
            n_spin,
            v_na_on_grid,
            open_core,
            divisions,
            species,
            tables,
            rho,
        }
    }

    fn state(&self, component: [usize; 2], h: f64) -> GridState {
        let comm = &SelfComm;
        let (structure, spec) = structure_and_spec(self.divisions, component, h);
        let partition = Arc::new(GridPartition::new(self.divisions, 1).unwrap());
        let (species, tables) = (self.species, self.tables);
        let spheres = AtomSpheres::new(
            Arc::clone(&spec),
            &structure,
            species,
            Arc::clone(self.rho.partition()),
            0,
            OrbitalPrecision::F64,
        )
        .unwrap();
        let plan = SpherePlan::build(comm, Arc::clone(&partition), &spheres).unwrap();
        let density =
            build_electron_density(comm, &structure, species, &spheres, &plan, &self.rho).unwrap();
        let na = build_atomic_density(comm, &structure, tables, &spheres, &plan).unwrap();
        let pcc = build_pcc_density(
            comm,
            &structure,
            tables,
            &self.open_core,
            &spheres,
            &plan,
            self.n_spin,
        )
        .unwrap();
        let mut delta_n = na.clone();
        delta_n.scale_mut(-1.0);
        add_total_density(&mut delta_n, &density).unwrap();
        let mut solver =
            LocalPoissonSolver::new(Arc::clone(&spec), PoissonConfig::default()).unwrap();
        let v_hartree = solver.solve(comm, &delta_n).unwrap().potential;
        let halo = HaloPlan::build(comm, Arc::clone(&partition)).unwrap();
        let fit = GradFit27::from_grid_spec(&spec).unwrap();
        let xc = compute_xc_grid(
            comm,
            self.functional,
            &density,
            &pcc,
            Some((&halo, &fit)),
            ZetaClampRule::default(),
        )
        .unwrap();
        let mut energy =
            compute_u_h1(comm, &density, &na, &v_hartree).unwrap() + xc.grid_energy.total;
        let v_na = self.v_na_on_grid.then(|| {
            let v_na = build_v_na_grid(comm, &structure, tables, &spheres, &plan).unwrap();
            let mut n = v_na.clone();
            n.fill_zero_mut();
            add_total_density(&mut n, &density).unwrap();
            energy += spec.voxel_volume() * n.inner_product(comm, &v_na).unwrap();
            v_na
        });
        GridState {
            structure,
            spec,
            partition,
            spheres,
            plan,
            density,
            pcc,
            v_na,
            delta_n,
            v_hartree,
            xc,
            solver,
            halo,
            fit,
            energy,
        }
    }

    /// All grid terms of the stress at zero strain, not symmetrized.
    fn stress(&self, form: GgaStressForm) -> Matrix {
        let comm = &SelfComm;
        let mut state = self.state([0, 0], 0.0);
        let mut v_eff = state.xc.v_xc.clone();
        for v in std::iter::once(&state.v_hartree).chain(&state.v_na) {
            for s in 0..self.n_spin {
                for (dst, x) in v_eff
                    .spin_slice_mut(Spin::new(s))
                    .iter_mut()
                    .zip(v.spin_slice(Spin::new(0)))
                {
                    *dst += x;
                }
            }
        }
        let (structure, tables) = (&state.structure, self.tables);
        let (spheres, plan) = (&state.spheres, &state.plan);
        let mut total = volume_stress(state.energy);
        let basis = compute_basis_grid_forces(
            comm,
            structure,
            self.species,
            spheres,
            plan,
            &self.rho,
            &v_eff,
        );
        add(&mut total, &basis.unwrap().stress);
        let atomic = compute_atomic_density_grid_forces(
            comm,
            structure,
            tables,
            spheres,
            plan,
            &state.v_hartree,
        );
        add(&mut total, &atomic.unwrap().stress);
        let core = compute_partial_core_grid_forces(
            comm,
            structure,
            tables,
            &self.open_core,
            spheres,
            plan,
            &state.xc.v_xc,
        );
        add(&mut total, &core.unwrap().stress);
        if self.v_na_on_grid {
            let v_na =
                compute_v_na_grid_forces(comm, structure, tables, spheres, plan, &state.density);
            add(&mut total, &v_na.unwrap().stress);
        }
        let hartree = state.solver.hartree_stress(comm, &state.delta_n);
        add(&mut total, &hartree.unwrap());
        let gga = compute_gga_gradient_stress(
            comm,
            self.functional,
            &state.density,
            &state.pcc,
            Some((&state.halo, &state.fit)),
            ZetaClampRule::default(),
            form,
        );
        add(&mut total, &gga.unwrap());
        total
    }

    /// Largest `|ζ|` of `ñ_σ` over the points where the functional is not switched off.
    fn max_zeta(&self) -> f64 {
        let state = self.state([0, 0], 0.0);
        let channel = |field: &RealField, s: usize| field.spin_slice(Spin::new(s)).to_vec();
        let [nu, nd] = [0, 1].map(|s| channel(&state.density, s));
        let [pu, pd] = [0, 1].map(|s| channel(&state.pcc, s));
        max_finite_residual((0..nu.len()).map(|i| {
            let (up, down) = (nu[i] + pu[i], nd[i] + pd[i]);
            if up + down < crate::xc::PW_PBE_DENSITY_THRESHOLD {
                0.0
            } else {
                ((up - down) / (up + down)).abs()
            }
        }))
    }

    fn assert_matches_strained_energy(&self, name: &str) {
        let stress = self.stress(GgaStressForm::default());
        let [diagonal, shear] = residuals(name, &stress, 1e-4, |component, h| {
            self.state(component, h).energy
        });
        assert!(
            diagonal.max(shear) < 1e-6,
            "{name}: fixed-rho stress residual {diagonal:.3e} Ha (diagonal), {shear:.3e} Ha (shear)"
        );
    }
}

const BALANCED: [PccOpenCore; 2] = [PccOpenCore::Balanced; 2];
const EVEN: [usize; 3] = [12, 10, 14];
const ODD: [usize; 3] = [9, 15, 7];

/// C has a partial core, so every case with it covers the partial-core term.
#[test]
fn fixed_rho_stress_lda_matches_strained_energy() {
    for (name, divisions) in [("LDA even", EVEN), ("LDA odd", ODD)] {
        FixedRhoCase::new(XcFunctional::LdaCaPz, 1, false, BALANCED, divisions)
            .assert_matches_strained_energy(name);
    }
}

#[test]
fn fixed_rho_stress_gga_pbe_matches_strained_energy() {
    for (name, divisions) in [("GGA even", EVEN), ("GGA odd", ODD)] {
        FixedRhoCase::new(XcFunctional::GgaPbe, 1, false, BALANCED, divisions)
            .assert_matches_strained_energy(name);
    }
}

#[test]
fn fixed_rho_stress_collinear_gga_matches_strained_energy() {
    for (name, divisions) in [("spin GGA even", EVEN), ("spin GGA odd", ODD)] {
        let case = FixedRhoCase::new(XcFunctional::GgaPbe, 2, false, BALANCED, divisions);
        // The ζ clamp of the functional starts near |ζ| = 1.
        let zeta = case.max_zeta();
        assert!((0.1..0.99).contains(&zeta), "{name}: max |zeta| = {zeta}");
        case.assert_matches_strained_energy(name);
    }
}

#[test]
fn fixed_rho_stress_open_core_lsda_matches_strained_energy() {
    let open = [PccOpenCore::Up, PccOpenCore::Down];
    for (name, divisions) in [("open core even", EVEN), ("open core odd", ODD)] {
        FixedRhoCase::new(XcFunctional::LsdaPw92, 2, false, open, divisions)
            .assert_matches_strained_energy(name);
    }
}

#[test]
fn fixed_rho_stress_with_v_na_on_grid_matches_strained_energy() {
    for (name, divisions) in [("V_NA even", EVEN), ("V_NA odd", ODD)] {
        FixedRhoCase::new(XcFunctional::GgaPbe, 1, true, BALANCED, divisions)
            .assert_matches_strained_energy(name);
    }
}

/// Volume plus kernel term against the energy of fixed grid values, at a relative tolerance.
#[test]
fn hartree_stress_matches_strained_energy_of_fixed_grid_values() {
    for divisions in [[6, 4, 8], [5, 7, 9], [6, 5, 8], [1, 6, 5]] {
        let partition = Arc::new(GridPartition::new(divisions, 1).unwrap());
        let values = random_values(divisions.iter().product(), 0x55aa_1234);
        for g_convention in [GIndexConvention::OpenMx, GIndexConvention::Symmetric] {
            let mut by_spectrum = Vec::new();
            for spectrum in [SpectrumKind::HalfLastAxis, SpectrumKind::Full] {
                let setup = |component, h| {
                    let (_, spec) = structure_and_spec(divisions, component, h);
                    let config = PoissonConfig {
                        cutoff: CoulombCutoff::None,
                        g_convention,
                    };
                    let field = RealField::from_data(
                        Arc::clone(&spec),
                        Arc::clone(&partition),
                        0,
                        1,
                        values.clone(),
                    )
                    .unwrap();
                    let solver = LocalPoissonSolver::with_spectrum(spec, config, spectrum).unwrap();
                    (solver, field)
                };
                let energy = |component, h| {
                    let (mut solver, field) = setup(component, h);
                    solver.solve(&SelfComm, &field).unwrap().energy
                };
                let (mut solver, field) = setup([0, 0], 0.0);
                let mut stress = solver.hartree_stress(&SelfComm, &field).unwrap();
                let u = energy([0, 0], 0.0);
                // tr(G G / G⁴) = 1 / G².
                let trace = stress[0][0] + stress[1][1] + stress[2][2];
                assert!(
                    (trace - 2.0 * u).abs() < 1e-12 * u,
                    "trace {trace}, UH1 {u}"
                );
                add(&mut stress, &volume_stress(u));
                let name = format!("Hartree {divisions:?} {g_convention:?} {spectrum:?}");
                let [diagonal, shear] = residuals(&name, &stress, 1e-4, energy);
                assert!(
                    diagonal.max(shear) < 1e-7 * u,
                    "{name}: {diagonal:.3e} {shear:.3e} Ha, UH1 {u}"
                );
                by_spectrum.push(stress);
            }
            let scale = by_spectrum[0][0][0].abs();
            let difference = max_finite_residual(
                by_spectrum[0]
                    .as_flattened()
                    .iter()
                    .zip(by_spectrum[1].as_flattened())
                    .map(|(a, b)| (a - b).abs()),
            );
            assert!(difference < 1e-12 * scale, "half/full {difference:.3e}");
        }
    }
}

/// GGA energy of fixed grid values: the exact form holds for every component, the covariant one
/// only for the diagonal.
#[test]
fn gga_gradient_stress_matches_strained_energy_of_fixed_grid_values() {
    for divisions in [[8, 6, 8], [7, 9, 7]] {
        let n: usize = divisions.iter().product();
        let partition = Arc::new(GridPartition::new(divisions, 1).unwrap());
        let halo = HaloPlan::build(&SelfComm, Arc::clone(&partition)).unwrap();
        for n_spin in [1, 2] {
            let values: Vec<f64> = random_values(n_spin * n, 0x1357_9bdf)
                .iter()
                .map(|x| 0.05 + 0.1 * x)
                .collect();
            let setup = |component, h| {
                let (_, spec) = structure_and_spec(divisions, component, h);
                let fit = GradFit27::from_grid_spec(&spec).unwrap();
                let field =
                    RealField::from_data(spec, Arc::clone(&partition), 0, n_spin, values.clone())
                        .unwrap();
                let mut pcc = field.clone();
                pcc.scale_mut(0.2);
                (field, pcc, fit)
            };
            let energy = |component, h| {
                let (field, pcc, fit) = setup(component, h);
                compute_xc_grid(
                    &SelfComm,
                    XcFunctional::GgaPbe,
                    &field,
                    &pcc,
                    Some((&halo, &fit)),
                    ZetaClampRule::default(),
                )
                .unwrap()
                .grid_energy
                .total
            };
            let (field, pcc, fit) = setup([0, 0], 0.0);
            let check = |form| {
                let mut stress = compute_gga_gradient_stress(
                    &SelfComm,
                    XcFunctional::GgaPbe,
                    &field,
                    &pcc,
                    Some((&halo, &fit)),
                    ZetaClampRule::default(),
                    form,
                )
                .unwrap();
                add(&mut stress, &volume_stress(energy([0, 0], 0.0)));
                let name = format!("GGA {divisions:?} n_spin={n_spin} {form:?}");
                residuals(&name, &stress, 1e-4, energy)
            };
            let [diagonal, shear] = check(GgaStressForm::Exact);
            assert!(
                diagonal.max(shear) < 1e-6,
                "exact form: {diagonal:.3e} Ha (diagonal), {shear:.3e} Ha (shear)"
            );
            let [diagonal, shear] = check(GgaStressForm::Covariant);
            assert!(
                diagonal < 1e-6,
                "covariant form, diagonal: {diagonal:.3e} Ha"
            );
            assert!(shear > 1e-4, "covariant form, shear: {shear:.3e} Ha");
        }
    }
}

#[test]
fn gga_gradient_stress_rejects_spin_polarized_lda_like_xc_driver() {
    let divisions = [4, 5, 6];
    let (_, spec) = structure_and_spec(divisions, [0, 0], 0.0);
    let partition = Arc::new(GridPartition::new(divisions, 1).unwrap());
    let field = RealField::zeros(spec, partition, 0, 2).unwrap();
    let stress = compute_gga_gradient_stress(
        &SelfComm,
        XcFunctional::LdaCaPz,
        &field,
        &field,
        None,
        ZetaClampRule::default(),
        GgaStressForm::default(),
    );
    assert!(matches!(stress, Err(GridError::InvalidParameter { .. })));
    let xc = compute_xc_grid(
        &SelfComm,
        XcFunctional::LdaCaPz,
        &field,
        &field,
        None,
        ZetaClampRule::default(),
    );
    assert!(matches!(xc, Err(GridError::InvalidParameter { .. })));
}

#[test]
fn gga_covariant_stress_uses_shear_index_on_skewed_cell() {
    let divisions = [8, 6, 8];
    let n: usize = divisions.iter().product();
    let (_, spec) = structure_and_spec(divisions, [0, 0], 0.0);
    let partition = Arc::new(GridPartition::new(divisions, 1).unwrap());
    let halo = HaloPlan::build(&SelfComm, Arc::clone(&partition)).unwrap();
    let fit = GradFit27::from_grid_spec(&spec).unwrap();
    let values: Vec<f64> = random_values(n, 0x2468_ace0)
        .iter()
        .map(|x| 0.05 + 0.1 * x)
        .collect();
    let field = RealField::from_data(spec, partition, 0, 1, values).unwrap();
    let mut pcc = field.clone();
    pcc.scale_mut(0.2);
    let stress = compute_gga_gradient_stress(
        &SelfComm,
        XcFunctional::GgaPbe,
        &field,
        &pcc,
        Some((&halo, &fit)),
        ZetaClampRule::default(),
        GgaStressForm::Covariant,
    )
    .unwrap();

    let mut n_tilde = field.clone();
    n_tilde.axpy_mut(1.0, &pcc).unwrap();
    let mut halo_buf = HaloBuffer::zeros(&halo);
    halo.exchange_into(&SelfComm, &n_tilde, Spin::new(0), &mut halo_buf)
        .unwrap();
    let halos = [halo_buf];
    // Σ_γη = -g_s ΔV Σ_p ∂_γ ñ ∂e/∂(∂_η ñ), with the indices written out explicitly.
    let mut expected = [[0.0f64; 3]; 3];
    for_each_gga_point(
        &field,
        &halos,
        &fit,
        ZetaClampRule::default(),
        |_, grad, de_dgrad| {
            for gamma in 0..3 {
                for eta in 0..3 {
                    expected[gamma][eta] -= grad[gamma] * de_dgrad[eta];
                }
            }
        },
    );
    let scale = 2.0 * field.spec().voxel_volume();
    for row in &mut expected {
        for x in row {
            *x *= scale;
        }
    }
    let magnitude = max_finite_residual(expected.as_flattened().iter().map(|x| x.abs()));
    let difference = max_finite_residual(
        expected
            .as_flattened()
            .iter()
            .zip(stress.as_flattened())
            .map(|(a, b)| (a - b).abs()),
    );
    assert!(
        difference < 1e-12 * magnitude,
        "covariant stress differs from the explicit shear index: {difference:.3e}"
    );
    assert!(
        (stress[0][1] - stress[1][0]).abs() > 1e-8,
        "skewed-cell shear components must differ: {:.3e} vs {:.3e}",
        stress[0][1],
        stress[1][0]
    );
}

#[test]
fn gga_gradient_stress_is_zero_for_lda() {
    let (_, spec) = structure_and_spec([4, 5, 6], [0, 0], 0.0);
    let partition = Arc::new(GridPartition::new([4, 5, 6], 1).unwrap());
    let field =
        RealField::from_data(spec, partition, 0, 1, random_values(120, 0x1234_5678)).unwrap();
    let stress = compute_gga_gradient_stress(
        &SelfComm,
        XcFunctional::LdaCaPz,
        &field,
        &field,
        None,
        ZetaClampRule::default(),
        GgaStressForm::default(),
    )
    .unwrap();
    assert_eq!(stress, [[0.0; 3]; 3]);
}

/// Stress of every grid term on `comm`, from the same global fields for every rank count. The
/// first four terms are sums over atoms, the others over grid points or modes.
fn all_terms<C: Comm>(comm: &C, case: &FixedRhoCase, serial: &GridState) -> Vec<Matrix> {
    let (size, rank) = (comm.size(), comm.rank());
    let (structure, spec) = (&serial.structure, &serial.spec);
    let graph = case.rho.graph();
    let layout = case.rho.layout();
    let atoms = Arc::new(AtomPartition::new(structure, layout, graph, size).unwrap());
    let grid = Arc::new(GridPartition::new(case.divisions, size).unwrap());
    let rho = make_symmetric_rho(
        Arc::clone(graph),
        Arc::clone(layout),
        Arc::clone(&atoms),
        rank,
        1,
        [1.0; 2],
    );
    let spheres = AtomSpheres::new(
        Arc::clone(spec),
        structure,
        case.species,
        atoms,
        rank,
        OrbitalPrecision::F64,
    )
    .unwrap();
    let plan = SpherePlan::build(comm, Arc::clone(&grid), &spheres).unwrap();
    let local = |field: &RealField| {
        let full = field.spin_slice(Spin::new(0));
        RealField::scatter_from_full(Arc::clone(spec), Arc::clone(&grid), rank, &[full]).unwrap()
    };
    let (v_hartree, v_xc) = (local(&serial.v_hartree), local(&serial.xc.v_xc));
    let (density, pcc) = (local(&serial.density), local(&serial.pcc));
    let tables = case.tables;
    let halo = HaloPlan::build(comm, Arc::clone(&grid)).unwrap();
    let mut out = vec![
        compute_basis_grid_forces(comm, structure, case.species, &spheres, &plan, &rho, &v_xc)
            .unwrap()
            .stress,
        compute_atomic_density_grid_forces(comm, structure, tables, &spheres, &plan, &v_hartree)
            .unwrap()
            .stress,
        compute_partial_core_grid_forces(
            comm,
            structure,
            tables,
            &case.open_core,
            &spheres,
            &plan,
            &v_xc,
        )
        .unwrap()
        .stress,
        compute_v_na_grid_forces(comm, structure, tables, &spheres, &plan, &density)
            .unwrap()
            .stress,
        LocalPoissonSolver::new(Arc::clone(spec), PoissonConfig::default())
            .unwrap()
            .hartree_stress(comm, &local(&serial.delta_n))
            .unwrap(),
    ];
    for form in [GgaStressForm::Exact, GgaStressForm::Covariant] {
        out.push(
            compute_gga_gradient_stress(
                comm,
                XcFunctional::GgaPbe,
                &density,
                &pcc,
                Some((&halo, &serial.fit)),
                ZetaClampRule::default(),
                form,
            )
            .unwrap(),
        );
    }
    out
}

#[test]
fn stress_is_rank_independent_and_repeatable_with_simcomm() {
    const ATOM_TERMS: usize = 4;
    let case = FixedRhoCase::new(XcFunctional::GgaPbe, 1, false, BALANCED, [8, 9, 6]);
    let serial = case.state([0, 0], 0.0);
    assert_eq!(serial.partition.n_ranks(), 1);
    let reference = all_terms(&SelfComm, &case, &serial);
    let bits = |m: &Matrix| {
        m.as_flattened()
            .iter()
            .map(|x| x.to_bits())
            .collect::<Vec<_>>()
    };
    // Two atoms: from three ranks on, some own none.
    for p in [1, 2, 3, 5] {
        let run = || SimComm::run(p, |comm| all_terms(comm, &case, &serial));
        let (first, second) = (run(), run());
        for (rank, (a, b)) in first.iter().zip(&second).enumerate() {
            for (term, (x, y)) in a.iter().zip(b).enumerate() {
                assert_eq!(bits(x), bits(y), "P={p} rank={rank} term={term}: repeat");
                assert_eq!(
                    bits(x),
                    bits(&first[0][term]),
                    "P={p} rank={rank} term={term}"
                );
                let want = &reference[term];
                if term < ATOM_TERMS {
                    assert_eq!(bits(x), bits(want), "P={p} term={term}: depends on P");
                }
                let scale = max_finite_residual(want.as_flattened().iter().map(|v| v.abs()));
                let difference = max_finite_residual(
                    x.as_flattened()
                        .iter()
                        .zip(want.as_flattened())
                        .map(|(v, w)| (v - w).abs()),
                );
                assert!(
                    difference < 1e-12 * scale,
                    "P={p} rank={rank} term={term}: differs from P=1 by {difference:.3e}"
                );
            }
        }
    }
}

/// Invalid input on one rank only: every rank gets an error and none waits in a collective call.
#[test]
fn invalid_input_on_one_rank_fails_on_every_rank() {
    let divisions = [4, 5, 6];
    let (_, spec) = structure_and_spec(divisions, [0, 0], 0.0);
    let (_, other_spec) = structure_and_spec(divisions, [0, 1], 1e-3);
    SimComm::run(3, |comm| {
        let rank = comm.rank();
        let bad = rank == 1;
        let grid = Arc::new(GridPartition::new(divisions, 3).unwrap());
        let halo = HaloPlan::build(comm, Arc::clone(&grid)).unwrap();
        let field =
            |n_spin| RealField::zeros(Arc::clone(&spec), Arc::clone(&grid), rank, n_spin).unwrap();
        let gga = |field: &RealField, ctx: Option<(&HaloPlan, &GradFit27)>| {
            compute_gga_gradient_stress(
                comm,
                XcFunctional::GgaPbe,
                field,
                field,
                ctx,
                ZetaClampRule::default(),
                GgaStressForm::default(),
            )
        };
        let expect_agreed = |result: Result<Matrix, GridError>| match result {
            Err(GridError::PeerRankFailed) if !bad => {}
            Err(GridError::InvalidParameter { .. } | GridError::GridMismatch { .. }) if bad => {}
            other => panic!("rank {rank}: {other:?}"),
        };
        let fit = GradFit27::from_grid_spec(if bad { &other_spec } else { &spec }).unwrap();
        expect_agreed(gga(&field(1), Some((&halo, &fit))));
        let fit = GradFit27::from_grid_spec(&spec).unwrap();
        expect_agreed(gga(&field(1), (!bad).then_some((&halo, &fit))));
        // Different spin counts are valid on every rank alone.
        let result = gga(&field(if bad { 2 } else { 1 }), Some((&halo, &fit)));
        assert!(
            matches!(result, Err(GridError::GridMismatch { .. })),
            "{result:?}"
        );
    });
}

/// The book does not specify the stress of the truncated Coulomb kernel.
#[test]
fn hartree_stress_rejects_spin_and_coulomb_cutoff() {
    let divisions = [4, 5, 6];
    let (_, spec) = structure_and_spec(divisions, [0, 0], 0.0);
    let grid = Arc::new(GridPartition::new(divisions, 1).unwrap());
    let stress = |cutoff, n_spin| {
        let config = PoissonConfig {
            cutoff,
            ..PoissonConfig::default()
        };
        let field = RealField::zeros(Arc::clone(&spec), Arc::clone(&grid), 0, n_spin).unwrap();
        LocalPoissonSolver::new(Arc::clone(&spec), config)
            .unwrap()
            .hartree_stress(&SelfComm, &field)
    };
    assert_eq!(stress(CoulombCutoff::None, 1).unwrap(), [[0.0; 3]; 3]);
    assert!(matches!(
        stress(CoulombCutoff::None, 2),
        Err(GridError::InvalidSpinCount { n_spin: 2 })
    ));
    for cutoff in [
        CoulombCutoff::SphericalAuto,
        CoulombCutoff::SphericalRadius(3.0),
    ] {
        assert!(matches!(
            stress(cutoff, 1),
            Err(GridError::InvalidParameter { .. })
        ));
    }
}
