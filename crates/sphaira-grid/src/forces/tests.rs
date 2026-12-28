use std::path::Path;
use std::sync::Arc;

use sphaira_atomdata::{AtomicElectrostatics, SpeciesData};
use sphaira_blocks::{BlockMatrix, col_major_index};
use sphaira_comm::{AtomId, Comm, SelfComm, SimComm, SpeciesId, Spin};
use sphaira_structure::{AtomPartition, FrozenSettings, OrbitalLayout, PairGraph, Structure};

use super::*;
use crate::constants::{
    ConstantFields, PccOpenCore, SpeciesGridTables, build_atomic_density, build_pcc_density,
    build_v_na_grid,
};
use crate::density::build_electron_density;
use crate::field::RealField;
use crate::partition::GridPartition;
use crate::plans::HaloPlan;
use crate::poisson::{LocalPoissonSolver, PoissonConfig, PoissonSolver};
use crate::spec::GridSpec;
use crate::spheres::{
    AtomSpheres, OrbitalPrecision, eval_species_orbitals_at, eval_species_orbitals_gradient_at,
};
use crate::test_util::max_finite_residual;
use crate::xc::{
    AtomicXcQuadrature, GgaGradient, GgaGradientRule, XcFunctional, ZetaClampRule,
    compute_atomic_xc_grid_term,
    compute_atomic_xc_quadrature_term, compute_u_h1, compute_xc_grid,
};
use sphaira_twocenter::{
    compute_pair_energy, compute_pair_energy_forces, compute_screening_factors,
};

mod atomic_xc_stress;
pub(super) mod late_failure;

fn dft_data_dir() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/DFT_DATA19")
}

pub(crate) fn load_c_species() -> SpeciesData {
    let data = dft_data_dir();
    SpeciesData::from_files(
        "C5.0-s1p1",
        false,
        &data.join("PAO"),
        &data.join("VPS/C_PBE19.vps"),
    )
    .unwrap()
}

pub(crate) fn load_h_species() -> SpeciesData {
    let data = dft_data_dir();
    SpeciesData::from_files(
        "H5.0-s1",
        false,
        &data.join("PAO"),
        &data.join("VPS/H_PBE19.vps"),
    )
    .unwrap()
}

fn ch_system(positions: Vec<[f64; 3]>) -> Structure {
    Structure::new(
        [[11.0, 0.0, 0.0], [0.0, 11.0, 0.0], [0.0, 0.0, 11.0]],
        positions,
        vec![SpeciesId::new(0), SpeciesId::new(1)],
        vec![[2.0, 2.0], [0.5, 0.5]],
    )
    .unwrap()
}

fn ch_positions() -> Vec<[f64; 3]> {
    vec![[2.6, 2.8, 2.7], [4.3, 2.9, 2.8]]
}

/// Deterministic symmetric density matrix (including spin-dependent diagonal scaling).
pub(crate) fn make_symmetric_rho(
    graph: Arc<PairGraph>,
    layout: Arc<OrbitalLayout>,
    atom_part: Arc<AtomPartition>,
    rank: usize,
    n_spin: usize,
    spin_scale: [f64; 2],
) -> BlockMatrix<f64> {
    let mut rho =
        BlockMatrix::<f64>::zeros(graph.clone(), layout, atom_part, rank, n_spin).unwrap();
    for (li, &p) in rho.local_pairs().to_vec().iter().enumerate() {
        let pt = graph.pair_transpose(p);
        let (ni, nj) = rho.block_shape(p);
        for (s, &scale) in spin_scale.iter().enumerate().take(n_spin) {
            let blk = rho.local_block_mut(Spin::new(s), li);
            for a in 0..ni {
                for b in 0..nj {
                    let val = if p == pt {
                        let (ka, kb) = if a <= b { (a, b) } else { (b, a) };
                        if ka == kb {
                            scale * 0.18
                        } else {
                            scale * 0.004 * ((ka * 7 + kb * 3 + 1) as f64).sin()
                        }
                    } else {
                        let (kp, ka, kb) = if p <= pt {
                            (p.index(), a, b)
                        } else {
                            (pt.index(), b, a)
                        };
                        scale * 0.006 * ((kp * 11 + ka * 5 + kb * 3 + 1) as f64).cos()
                    };
                    blk[col_major_index(a, b, ni)] = val;
                }
            }
        }
    }
    rho
}

pub(crate) fn add_total_density(dst: &mut RealField, density: &RealField) -> Result<(), GridError> {
    if dst.n_spin() != 1 {
        return Err(GridError::InvalidParameter {
            detail: "dst must have n_spin == 1".to_string(),
        });
    }
    let out = dst.spin_slice_mut(Spin::new(0));
    if density.n_spin() == 1 {
        for (d, &n) in out.iter_mut().zip(density.spin_slice(Spin::new(0))) {
            *d += 2.0 * n;
        }
    } else {
        for s in 0..2 {
            for (d, &n) in out.iter_mut().zip(density.spin_slice(Spin::new(s))) {
                *d += n;
            }
        }
    }
    Ok(())
}

struct FixedRhoCase {
    species: Vec<SpeciesData>,
    tables: Vec<SpeciesGridTables>,
    open_core: Vec<PccOpenCore>,
    n_spin: usize,
    functional: XcFunctional,
    include_v_na: bool,
    positions: Vec<[f64; 3]>,
    rho: BlockMatrix<f64>,
}

type FixedRhoSetup = (
    FixedRhoCase,
    Arc<GridSpec>,
    Arc<GridPartition>,
    Arc<AtomPartition>,
);

type SingleCase = (
    Structure,
    Vec<SpeciesData>,
    Vec<SpeciesGridTables>,
    Arc<GridSpec>,
    Arc<GridPartition>,
    Arc<AtomPartition>,
    BlockMatrix<f64>,
);

fn setup_fixed_rho_case(
    functional: XcFunctional,
    n_spin: usize,
    include_v_na: bool,
    open_core: Vec<PccOpenCore>,
) -> FixedRhoSetup {
    let spin_scale = if n_spin == 1 { [1.0, 1.0] } else { [1.0, 0.82] };
    setup_fixed_rho_case_scaled(functional, n_spin, include_v_na, open_core, spin_scale)
}

fn setup_fixed_rho_case_scaled(
    functional: XcFunctional,
    n_spin: usize,
    include_v_na: bool,
    open_core: Vec<PccOpenCore>,
    spin_scale: [f64; 2],
) -> FixedRhoSetup {
    let species = vec![load_c_species(), load_h_species()];
    let positions = ch_positions();
    let structure = ch_system(positions.clone());
    let layout = Arc::new(OrbitalLayout::new(&structure, &species).unwrap());
    let graph = Arc::new(PairGraph::from_species(&structure, &species).unwrap());
    let atom_part = Arc::new(AtomPartition::new(&structure, &layout, &graph, 1).unwrap());
    let spec = Arc::new(
        GridSpec::from_divisions(&structure, [12, 12, 12], Some([0.0, 0.0, 0.0])).unwrap(),
    );
    let gpart = Arc::new(GridPartition::new(spec.divisions(), 1).unwrap());
    let rho = make_symmetric_rho(
        Arc::clone(&graph),
        Arc::clone(&layout),
        Arc::clone(&atom_part),
        0,
        n_spin,
        spin_scale,
    );
    let tables: Vec<_> = species
        .iter()
        .map(|s| SpeciesGridTables::from_species(s).unwrap())
        .collect();
    let case = FixedRhoCase {
        species,
        tables,
        open_core,
        n_spin,
        functional,
        include_v_na,
        positions,
        rho,
    };
    (case, spec, gpart, atom_part)
}

fn grid_energy_fixed_rho(
    case: &FixedRhoCase,
    spec: &Arc<GridSpec>,
    gpart: &Arc<GridPartition>,
    atom_part: &Arc<AtomPartition>,
    positions: Vec<[f64; 3]>,
) -> f64 {
    let structure = ch_system(positions);
    let spheres = AtomSpheres::new(
        Arc::clone(spec),
        &structure,
        &case.species,
        Arc::clone(atom_part),
        0,
        OrbitalPrecision::F64,
    )
    .unwrap();
    let plan = SpherePlan::build(&SelfComm, Arc::clone(gpart), &spheres).unwrap();
    let density = build_electron_density(
        &SelfComm,
        &structure,
        &case.species,
        &spheres,
        &plan,
        &case.rho,
    )
    .unwrap();
    let na = build_atomic_density(&SelfComm, &structure, &case.tables, &spheres, &plan).unwrap();
    let pcc = build_pcc_density(
        &SelfComm,
        &structure,
        &case.tables,
        &case.open_core,
        &spheres,
        &plan,
        case.n_spin,
    )
    .unwrap();
    let v_na = if case.include_v_na {
        Some(build_v_na_grid(&SelfComm, &structure, &case.tables, &spheres, &plan).unwrap())
    } else {
        None
    };

    let mut delta_n = na.clone();
    delta_n.scale_mut(-1.0);
    add_total_density(&mut delta_n, &density).unwrap();
    let mut solver = LocalPoissonSolver::new(Arc::clone(spec), PoissonConfig::default()).unwrap();
    let hartree = solver.solve(&SelfComm, &delta_n).unwrap();
    let u_h1 = compute_u_h1(&SelfComm, &density, &na, &hartree.potential).unwrap();

    let halo = HaloPlan::build(&SelfComm, Arc::clone(gpart)).unwrap();
    let fit = GgaGradient::from_grid_spec(spec, GgaGradientRule::Voronoi).unwrap();
    let xc = compute_xc_grid(
        &SelfComm,
        case.functional,
        &density,
        &pcc,
        Some((&halo, &fit)),
        ZetaClampRule::default(),
    )
    .unwrap();
    let mut energy = u_h1 + xc.grid_energy.total;
    if let Some(v_na) = &v_na {
        let dv = spec.voxel_volume();
        let mut acc = 0.0f64;
        if case.n_spin == 1 {
            for (&n, &v) in density
                .spin_slice(Spin::new(0))
                .iter()
                .zip(v_na.spin_slice(Spin::new(0)))
            {
                acc += 2.0 * n * v;
            }
        } else {
            for s in 0..2 {
                for (&n, &v) in density
                    .spin_slice(Spin::new(s))
                    .iter()
                    .zip(v_na.spin_slice(Spin::new(0)))
                {
                    acc += n * v;
                }
            }
        }
        energy += dv * acc;
    }
    energy
}

fn analytic_forces_fixed_rho(
    case: &FixedRhoCase,
    spec: &Arc<GridSpec>,
    gpart: &Arc<GridPartition>,
    atom_part: &Arc<AtomPartition>,
) -> Vec<[f64; 3]> {
    let structure = ch_system(case.positions.clone());
    let spheres = AtomSpheres::new(
        Arc::clone(spec),
        &structure,
        &case.species,
        Arc::clone(atom_part),
        0,
        OrbitalPrecision::F64,
    )
    .unwrap();
    let plan = SpherePlan::build(&SelfComm, Arc::clone(gpart), &spheres).unwrap();
    let density = build_electron_density(
        &SelfComm,
        &structure,
        &case.species,
        &spheres,
        &plan,
        &case.rho,
    )
    .unwrap();
    let na = build_atomic_density(&SelfComm, &structure, &case.tables, &spheres, &plan).unwrap();
    let pcc = build_pcc_density(
        &SelfComm,
        &structure,
        &case.tables,
        &case.open_core,
        &spheres,
        &plan,
        case.n_spin,
    )
    .unwrap();
    let v_na = if case.include_v_na {
        Some(build_v_na_grid(&SelfComm, &structure, &case.tables, &spheres, &plan).unwrap())
    } else {
        None
    };
    let mut delta_n = na.clone();
    delta_n.scale_mut(-1.0);
    add_total_density(&mut delta_n, &density).unwrap();
    let mut solver = LocalPoissonSolver::new(Arc::clone(spec), PoissonConfig::default()).unwrap();
    let hartree = solver.solve(&SelfComm, &delta_n).unwrap();
    let halo = HaloPlan::build(&SelfComm, Arc::clone(gpart)).unwrap();
    let fit = GgaGradient::from_grid_spec(spec, GgaGradientRule::Voronoi).unwrap();
    let xc = compute_xc_grid(
        &SelfComm,
        case.functional,
        &density,
        &pcc,
        Some((&halo, &fit)),
        ZetaClampRule::default(),
    )
    .unwrap();

    let mut v_eff = RealField::zeros(Arc::clone(spec), Arc::clone(gpart), 0, case.n_spin).unwrap();
    for s in 0..case.n_spin {
        let vh = hartree.potential.spin_slice(Spin::new(0));
        let vxc = xc.v_xc.spin_slice(Spin::new(s));
        let dst = v_eff.spin_slice_mut(Spin::new(s));
        for i in 0..dst.len() {
            let mut val = vh[i] + vxc[i];
            if let Some(vna) = &v_na {
                val += vna.spin_slice(Spin::new(0))[i];
            }
            dst[i] = val;
        }
    }

    let f1 = compute_basis_grid_forces(
        &SelfComm,
        &structure,
        &case.species,
        &spheres,
        &plan,
        &case.rho,
        &v_eff,
    )
    .unwrap()
    .forces;
    let f2 = compute_atomic_density_grid_forces(
        &SelfComm,
        &structure,
        &case.tables,
        &spheres,
        &plan,
        &hartree.potential,
    )
    .unwrap()
    .forces;
    let f3 = compute_partial_core_grid_forces(
        &SelfComm,
        &structure,
        &case.tables,
        &case.open_core,
        &spheres,
        &plan,
        &xc.v_xc,
    )
    .unwrap()
    .forces;
    let f4 = if case.include_v_na {
        compute_v_na_grid_forces(
            &SelfComm,
            &structure,
            &case.tables,
            &spheres,
            &plan,
            &density,
        )
        .unwrap()
        .forces
    } else {
        vec![[0.0; 3]; case.species.len() + 1]
    };
    let n_atoms = structure.n_atoms();
    (0..n_atoms)
        .map(|i| {
            [
                f1[i][0] + f2[i][0] + f3[i][0] + f4[i][0],
                f1[i][1] + f2[i][1] + f3[i][1] + f4[i][1],
                f1[i][2] + f2[i][2] + f3[i][2] + f4[i][2],
            ]
        })
        .collect()
}

fn assert_fixed_rho_case(
    name: &str,
    case: &FixedRhoCase,
    spec: &Arc<GridSpec>,
    gpart: &Arc<GridPartition>,
    atom_part: &Arc<AtomPartition>,
) {
    let analytic = analytic_forces_fixed_rho(case, spec, gpart, atom_part);
    let h = 1.0e-4;
    let mut residuals = Vec::new();
    for k in 0..2 {
        for axis in 0..3 {
            let mut pp = case.positions.clone();
            let mut pm = case.positions.clone();
            pp[k][axis] += h;
            pm[k][axis] -= h;
            let ep = grid_energy_fixed_rho(case, spec, gpart, atom_part, pp);
            let em = grid_energy_fixed_rho(case, spec, gpart, atom_part, pm);
            let fd = -(ep - em) / (2.0 * h);
            let diff = (analytic[k][axis] - fd).abs();
            eprintln!(
                "{name}: atom {k} axis {axis}: analytic={:+.12e} fd={fd:+.12e} diff={diff:.3e}",
                analytic[k][axis]
            );
            residuals.push(diff);
        }
    }
    let max_res = max_finite_residual(residuals);
    // The LDA and LSDA-CA cases use the Perdew-Zunger (PZ81) correlation, which jumps at r_s = 1
    // by 3.2e-5 Ha per electron: a grid point crossing that density within ±h would add J / 2h to
    // this residual. None does here.
    assert!(
        max_res < 1e-6,
        "{name}: fixed-rho grid force finite-difference residual {max_res:.3e} Ha/bohr"
    );
}

#[test]
fn fixed_rho_lda_with_partial_core_matches_finite_differences() {
    let (case, spec, gpart, atom_part) = setup_fixed_rho_case(
        XcFunctional::LdaCaPz,
        1,
        false,
        vec![PccOpenCore::Balanced, PccOpenCore::Balanced],
    );
    assert_fixed_rho_case("LDA with PCC", &case, &spec, &gpart, &atom_part);
}

#[test]
fn fixed_rho_gga_pbe_matches_finite_differences() {
    let (case, spec, gpart, atom_part) = setup_fixed_rho_case(
        XcFunctional::GgaPbe,
        1,
        false,
        vec![PccOpenCore::Balanced, PccOpenCore::Balanced],
    );
    assert_fixed_rho_case("GGA-PBE", &case, &spec, &gpart, &atom_part);
}

#[test]
fn fixed_rho_gga_pbe_with_vna_on_grid_matches_finite_differences() {
    let (case, spec, gpart, atom_part) = setup_fixed_rho_case(
        XcFunctional::GgaPbe,
        1,
        true,
        vec![PccOpenCore::Balanced, PccOpenCore::Balanced],
    );
    assert_fixed_rho_case(
        "GGA-PBE with V_NA on grid",
        &case,
        &spec,
        &gpart,
        &atom_part,
    );
}

#[test]
fn fixed_rho_collinear_spin_matches_finite_differences() {
    let (case, spec, gpart, atom_part) = setup_fixed_rho_case(
        XcFunctional::GgaPbe,
        2,
        false,
        vec![PccOpenCore::Balanced, PccOpenCore::Balanced],
    );
    assert_fixed_rho_case("collinear GGA-PBE", &case, &spec, &gpart, &atom_part);
}

#[test]
fn fixed_rho_collinear_spin_near_default_zeta_bound_matches_finite_differences() {
    // The symmetric ratio puts the far-tail ζ near 0.999999 on both sides of the default bound;
    // the partial core of C mixes in lower ζ. Forces must be the derivative of the clamped energy.
    for (label, down_scale) in [("just outside", 5.0e-6), ("just inside", 2.5e-7)] {
        let (case, spec, gpart, atom_part) = setup_fixed_rho_case_scaled(
            XcFunctional::GgaPbe,
            2,
            false,
            vec![PccOpenCore::Balanced, PccOpenCore::Balanced],
            [1.0, down_scale],
        );
        assert_fixed_rho_case(
            &format!("collinear GGA-PBE near bound ({label})"),
            &case,
            &spec,
            &gpart,
            &atom_part,
        );
    }
}

#[test]
fn fixed_rho_open_core_partial_core_matches_finite_differences() {
    let (case, spec, gpart, atom_part) = setup_fixed_rho_case(
        XcFunctional::LsdaCaPz,
        2,
        false,
        vec![PccOpenCore::Up, PccOpenCore::Down],
    );
    assert_fixed_rho_case(
        "collinear LSDA-CA open-core PCC",
        &case,
        &spec,
        &gpart,
        &atom_part,
    );
}

#[test]
fn fixed_rho_vna_on_grid_includes_una_in_finite_differences() {
    let (case, spec, gpart, atom_part) = setup_fixed_rho_case(
        XcFunctional::LdaCaPz,
        1,
        true,
        vec![PccOpenCore::Balanced, PccOpenCore::Balanced],
    );
    assert_fixed_rho_case("LDA with V_NA on grid", &case, &spec, &gpart, &atom_part);
}

#[test]
fn orbital_and_radial_gradients_match_finite_differences() {
    let species = load_c_species();
    let disps = [[0.7, -0.3, 0.5], [-1.2, 0.8, 0.4], [2.5, 1.1, -0.6]];
    let h = 1.0e-5;
    let mut max_orb_err = 0.0f64;
    for disp in disps {
        let n_orb = species.num_basis_functions();
        let mut grads = vec![[0.0; 3]; n_orb];
        eval_species_orbitals_gradient_at(&species, disp, &mut grads);
        for axis in 0..3 {
            let mut dp = disp;
            let mut dm = disp;
            dp[axis] += h;
            dm[axis] -= h;
            let mut vp = vec![0.0; n_orb];
            let mut vm = vec![0.0; n_orb];
            eval_species_orbitals_at(&species, dp, OrbitalPrecision::F64, &mut vp);
            eval_species_orbitals_at(&species, dm, OrbitalPrecision::F64, &mut vm);
            for a in 0..n_orb {
                let fd = (vp[a] - vm[a]) / (2.0 * h);
                let difference = grads[a][axis] - fd;
                // `f64::max` drops a NaN, so it must not reach the fold below.
                assert!(
                    difference.is_finite(),
                    "orbital gradient difference disp={disp:?} axis={axis} orbital={a} is not finite: {difference}"
                );
                max_orb_err = max_orb_err.max(difference.abs());
            }
        }
    }
    assert!(
        max_orb_err < 1e-7,
        "orbital gradient finite-difference residual {max_orb_err:.3e}"
    );

    let tables = SpeciesGridTables::from_species(&species).unwrap();
    let r = 1.37;
    let dr = 1.0e-5;
    let (_, dna) = tables.eval_atomic_density_with_derivative(r);
    let fd_na =
        (tables.eval_atomic_density(r + dr) - tables.eval_atomic_density(r - dr)) / (2.0 * dr);
    assert!(
        (dna - fd_na).abs() < 1e-7,
        "d n^a/dr mismatch: analytic={dna:.12e} fd={fd_na:.12e}"
    );
    let (_, dpcc) = tables.eval_pcc_density_with_derivative(r);
    let fd_pcc = (tables.eval_pcc_density(r + dr) - tables.eval_pcc_density(r - dr)) / (2.0 * dr);
    assert!(
        (dpcc - fd_pcc).abs() < 1e-7,
        "d n^pcc/dr mismatch: analytic={dpcc:.12e} fd={fd_pcc:.12e}"
    );
    let (_, dvna) = tables.eval_v_na_with_derivative(r);
    let fd_vna = (tables.eval_v_na(r + dr) - tables.eval_v_na(r - dr)) / (2.0 * dr);
    assert!(
        (dvna - fd_vna).abs() < 1e-7,
        "d V_NA/dr mismatch: analytic={dvna:.12e} fd={fd_vna:.12e}"
    );
    let (_, datom_pcc) = tables.eval_atom_centered_pcc_density_with_derivative(r);
    let fd_atom_pcc = (tables.eval_atom_centered_pcc_density(r + dr)
        - tables.eval_atom_centered_pcc_density(r - dr))
        / (2.0 * dr);
    assert!(
        (datom_pcc - fd_atom_pcc).abs() < 1e-7,
        "d n^pcc(PAO)/dr mismatch: analytic={datom_pcc:.12e} fd={fd_atom_pcc:.12e}"
    );
}

fn build_single_case(n_spin: usize) -> SingleCase {
    let species = vec![load_c_species(), load_h_species()];
    let structure = ch_system(ch_positions());
    let layout = Arc::new(OrbitalLayout::new(&structure, &species).unwrap());
    let graph = Arc::new(PairGraph::from_species(&structure, &species).unwrap());
    let atom_part = Arc::new(AtomPartition::new(&structure, &layout, &graph, 1).unwrap());
    let spec =
        Arc::new(GridSpec::from_divisions(&structure, [10, 10, 10], Some([0.0; 3])).unwrap());
    let gpart = Arc::new(GridPartition::new(spec.divisions(), 1).unwrap());
    let spin_scale = if n_spin == 1 { [1.0, 1.0] } else { [1.0, 0.8] };
    let rho = make_symmetric_rho(
        Arc::clone(&graph),
        Arc::clone(&layout),
        Arc::clone(&atom_part),
        0,
        n_spin,
        spin_scale,
    );
    let tables = species
        .iter()
        .map(|s| SpeciesGridTables::from_species(s).unwrap())
        .collect();
    (structure, species, tables, spec, gpart, atom_part, rho)
}

fn displaced_structure(positions: Vec<[f64; 3]>) -> Structure {
    ch_system(positions)
}

#[allow(clippy::too_many_arguments)]
// INVARIANT: test helper taking explicit fixed inputs and plans per `data-structures.md` §9.
fn density_energy_term1(
    structure: &Structure,
    species: &[SpeciesData],
    spec: &Arc<GridSpec>,
    gpart: &Arc<GridPartition>,
    atom_part: &Arc<AtomPartition>,
    rho: &BlockMatrix<f64>,
    potential: &RealField,
    n_spin: usize,
) -> f64 {
    let spheres = AtomSpheres::new(
        Arc::clone(spec),
        structure,
        species,
        Arc::clone(atom_part),
        0,
        OrbitalPrecision::F64,
    )
    .unwrap();
    let plan = SpherePlan::build(&SelfComm, Arc::clone(gpart), &spheres).unwrap();
    let density =
        build_electron_density(&SelfComm, structure, species, &spheres, &plan, rho).unwrap();
    let g_s = if n_spin == 1 { 2.0 } else { 1.0 };
    g_s * spec.voxel_volume() * density.inner_product(&SelfComm, potential).unwrap()
}

#[test]
fn basis_force_matches_finite_difference_of_fixed_potential_energy() {
    let (structure, species, _tables, spec, gpart, atom_part, rho) = build_single_case(1);
    let spheres = AtomSpheres::new(
        Arc::clone(&spec),
        &structure,
        &species,
        Arc::clone(&atom_part),
        0,
        OrbitalPrecision::F64,
    )
    .unwrap();
    let plan = SpherePlan::build(&SelfComm, Arc::clone(&gpart), &spheres).unwrap();
    let mut state = 0x1234_5678u64;
    let vals: Vec<f64> = (0..spec.n_points())
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (((state >> 11) as f64) / ((1u64 << 53) as f64)) - 0.5
        })
        .collect();
    let potential =
        RealField::from_data(Arc::clone(&spec), Arc::clone(&gpart), 0, 1, vals).unwrap();
    let force = compute_basis_grid_forces(
        &SelfComm, &structure, &species, &spheres, &plan, &rho, &potential,
    )
    .unwrap()
    .forces;
    let h = 1.0e-4;
    let mut residuals = Vec::new();
    for k in 0..2 {
        for axis in 0..3 {
            let mut pp = ch_positions();
            let mut pm = ch_positions();
            pp[k][axis] += h;
            pm[k][axis] -= h;
            let sp = displaced_structure(pp);
            let sm = displaced_structure(pm);
            let ep = density_energy_term1(
                &sp, &species, &spec, &gpart, &atom_part, &rho, &potential, 1,
            );
            let em = density_energy_term1(
                &sm, &species, &spec, &gpart, &atom_part, &rho, &potential, 1,
            );
            let fd = -(ep - em) / (2.0 * h);
            eprintln!(
                "basis atom {k} axis {axis}: analytic={:+.12e} fd={fd:+.12e} diff={:.3e}",
                force[k][axis],
                (force[k][axis] - fd).abs()
            );
            residuals.push((force[k][axis] - fd).abs());
        }
    }
    let max_res = max_finite_residual(residuals);
    assert!(
        max_res < 1e-6,
        "basis force finite-difference residual {max_res:.3e}"
    );
}

#[test]
fn atomic_density_force_matches_finite_difference() {
    let (structure, _species, tables, spec, gpart, atom_part, _rho) = build_single_case(1);
    let cutoffs = [5.0; 2];
    let spheres = AtomSpheres::from_cutoffs(
        Arc::clone(&spec),
        &structure,
        &cutoffs,
        Arc::clone(&atom_part),
        0,
    )
    .unwrap();
    let plan = SpherePlan::build(&SelfComm, Arc::clone(&gpart), &spheres).unwrap();
    let mut state = 0x55aa_1234u64;
    let vals: Vec<f64> = (0..spec.n_points())
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (((state >> 11) as f64) / ((1u64 << 53) as f64)) - 0.5
        })
        .collect();
    let delta_v_h =
        RealField::from_data(Arc::clone(&spec), Arc::clone(&gpart), 0, 1, vals).unwrap();
    let force = compute_atomic_density_grid_forces(
        &SelfComm, &structure, &tables, &spheres, &plan, &delta_v_h,
    )
    .unwrap()
    .forces;
    let energy = |positions: Vec<[f64; 3]>| -> f64 {
        let s = displaced_structure(positions);
        let sph =
            AtomSpheres::from_cutoffs(Arc::clone(&spec), &s, &cutoffs, Arc::clone(&atom_part), 0)
                .unwrap();
        let pl = SpherePlan::build(&SelfComm, Arc::clone(&gpart), &sph).unwrap();
        let na = build_atomic_density(&SelfComm, &s, &tables, &sph, &pl).unwrap();
        // E2 = ΔV Σ δV_H n^a; F2 = +dE2/dR.
        spec.voxel_volume() * na.inner_product(&SelfComm, &delta_v_h).unwrap()
    };
    let h = 1.0e-4;
    let mut residuals = Vec::new();
    for k in 0..2 {
        for axis in 0..3 {
            let mut pp = ch_positions();
            let mut pm = ch_positions();
            pp[k][axis] += h;
            pm[k][axis] -= h;
            let fd = (energy(pp) - energy(pm)) / (2.0 * h);
            residuals.push((force[k][axis] - fd).abs());
        }
    }
    let max_res = max_finite_residual(residuals);
    assert!(
        max_res < 1e-6,
        "atomic-density force finite-difference residual {max_res:.3e}"
    );
}

#[test]
fn partial_core_force_matches_finite_difference_for_balanced_and_open_core() {
    for (n_spin, open_core) in [
        (1usize, vec![PccOpenCore::Balanced; 2]),
        (2usize, vec![PccOpenCore::Up, PccOpenCore::Down]),
    ] {
        let (structure, _species, tables, spec, gpart, atom_part, _rho) = build_single_case(n_spin);
        let cutoffs = [5.0; 2];
        let spheres = AtomSpheres::from_cutoffs(
            Arc::clone(&spec),
            &structure,
            &cutoffs,
            Arc::clone(&atom_part),
            0,
        )
        .unwrap();
        let plan = SpherePlan::build(&SelfComm, Arc::clone(&gpart), &spheres).unwrap();
        let mut state = 0x9988_7766u64;
        let n_vals = spec.n_points() * n_spin;
        let vals: Vec<f64> = (0..n_vals)
            .map(|_| {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                (((state >> 11) as f64) / ((1u64 << 53) as f64)) - 0.5
            })
            .collect();
        let v_xc =
            RealField::from_data(Arc::clone(&spec), Arc::clone(&gpart), 0, n_spin, vals).unwrap();
        let force = compute_partial_core_grid_forces(
            &SelfComm, &structure, &tables, &open_core, &spheres, &plan, &v_xc,
        )
        .unwrap()
        .forces;
        let energy = |positions: Vec<[f64; 3]>| -> f64 {
            let s = displaced_structure(positions);
            let sph = AtomSpheres::from_cutoffs(
                Arc::clone(&spec),
                &s,
                &cutoffs,
                Arc::clone(&atom_part),
                0,
            )
            .unwrap();
            let pl = SpherePlan::build(&SelfComm, Arc::clone(&gpart), &sph).unwrap();
            let pcc =
                build_pcc_density(&SelfComm, &s, &tables, &open_core, &sph, &pl, n_spin).unwrap();
            let g_s = if n_spin == 1 { 2.0 } else { 1.0 };
            // E3 = g_s ΔV Σ v_xc pcc; F3 = -dE3/dR.
            g_s * spec.voxel_volume() * pcc.inner_product(&SelfComm, &v_xc).unwrap()
        };
        let h = 1.0e-4;
        let mut residuals = Vec::new();
        for k in 0..2 {
            for axis in 0..3 {
                let mut pp = ch_positions();
                let mut pm = ch_positions();
                pp[k][axis] += h;
                pm[k][axis] -= h;
                let fd = -(energy(pp) - energy(pm)) / (2.0 * h);
                residuals.push((force[k][axis] - fd).abs());
            }
        }
        let max_res = max_finite_residual(residuals);
        assert!(
            max_res < 1e-6,
            "partial-core force (n_spin={n_spin}) finite-difference residual {max_res:.3e}"
        );
    }
}

#[test]
fn v_na_force_matches_finite_difference() {
    let (structure, _species, tables, spec, gpart, atom_part, _rho) = build_single_case(1);
    let cutoffs = [5.0; 2];
    let spheres = AtomSpheres::from_cutoffs(
        Arc::clone(&spec),
        &structure,
        &cutoffs,
        Arc::clone(&atom_part),
        0,
    )
    .unwrap();
    let plan = SpherePlan::build(&SelfComm, Arc::clone(&gpart), &spheres).unwrap();
    let mut state = 0xabcd_ef01u64;
    let vals: Vec<f64> = (0..spec.n_points())
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (((state >> 11) as f64) / ((1u64 << 53) as f64)) - 0.5
        })
        .collect();
    let density = RealField::from_data(Arc::clone(&spec), Arc::clone(&gpart), 0, 1, vals).unwrap();
    let force = compute_v_na_grid_forces(&SelfComm, &structure, &tables, &spheres, &plan, &density)
        .unwrap()
        .forces;
    let energy = |positions: Vec<[f64; 3]>| -> f64 {
        let s = displaced_structure(positions);
        let sph =
            AtomSpheres::from_cutoffs(Arc::clone(&spec), &s, &cutoffs, Arc::clone(&atom_part), 0)
                .unwrap();
        let pl = SpherePlan::build(&SelfComm, Arc::clone(&gpart), &sph).unwrap();
        let vna = build_v_na_grid(&SelfComm, &s, &tables, &sph, &pl).unwrap();
        // E4 = ΔV Σ n V_NA with fixed total n (n_spin == 1 stores n/2); F4 = -dE4/dR.
        2.0 * spec.voxel_volume() * density.inner_product(&SelfComm, &vna).unwrap()
    };
    let h = 1.0e-4;
    let mut residuals = Vec::new();
    for k in 0..2 {
        for axis in 0..3 {
            let mut pp = ch_positions();
            let mut pm = ch_positions();
            pp[k][axis] += h;
            pm[k][axis] -= h;
            let fd = -(energy(pp) - energy(pm)) / (2.0 * h);
            residuals.push((force[k][axis] - fd).abs());
        }
    }
    let max_res = max_finite_residual(residuals);
    assert!(
        max_res < 1e-6,
        "V_NA force finite-difference residual {max_res:.3e}"
    );
}

#[allow(clippy::too_many_arguments)]
// INVARIANT: test helper taking explicit fixed inputs and plans per `data-structures.md` §9.
fn compute_all_forces<C: Comm>(
    comm: &C,
    structure: &Structure,
    species: &[SpeciesData],
    tables: &[SpeciesGridTables],
    open_core: &[PccOpenCore],
    spheres: &AtomSpheres,
    plan: &SpherePlan,
    rho: &BlockMatrix<f64>,
    v_eff: &RealField,
    dvh: &RealField,
    vxc: &RealField,
    dens: &RealField,
) -> [Vec<[f64; 3]>; 4] {
    [
        compute_basis_grid_forces(comm, structure, species, spheres, plan, rho, v_eff)
            .unwrap()
            .forces,
        compute_atomic_density_grid_forces(comm, structure, tables, spheres, plan, dvh)
            .unwrap()
            .forces,
        compute_partial_core_grid_forces(comm, structure, tables, open_core, spheres, plan, vxc)
            .unwrap()
            .forces,
        compute_v_na_grid_forces(comm, structure, tables, spheres, plan, dens)
            .unwrap()
            .forces,
    ]
}

#[test]
fn forces_are_translation_invariant_and_rank_independent_with_simcomm() {
    let species = vec![load_c_species(), load_h_species()];
    let tables: Vec<_> = species
        .iter()
        .map(|s| SpeciesGridTables::from_species(s).unwrap())
        .collect();
    let positions = ch_positions();
    let structure = ch_system(positions.clone());
    let layout = Arc::new(OrbitalLayout::new(&structure, &species).unwrap());
    let graph = Arc::new(PairGraph::from_species(&structure, &species).unwrap());
    let spec =
        Arc::new(GridSpec::from_divisions(&structure, [10, 10, 10], Some([0.0; 3])).unwrap());
    let n_atoms = structure.n_atoms();
    let atom_part_1 = Arc::new(AtomPartition::new(&structure, &layout, &graph, 1).unwrap());
    let gpart_1 = Arc::new(GridPartition::new(spec.divisions(), 1).unwrap());
    let rho_1 = make_symmetric_rho(
        Arc::clone(&graph),
        Arc::clone(&layout),
        Arc::clone(&atom_part_1),
        0,
        1,
        [1.0, 1.0],
    );
    let spheres_1 = AtomSpheres::new(
        Arc::clone(&spec),
        &structure,
        &species,
        Arc::clone(&atom_part_1),
        0,
        OrbitalPrecision::F64,
    )
    .unwrap();
    let plan_1 = SpherePlan::build(&SelfComm, Arc::clone(&gpart_1), &spheres_1).unwrap();

    let mut state = 0x1357_9bdfu64;
    let make_field = |n_spin: usize, seed: &mut u64| -> Vec<f64> {
        (0..spec.n_points() * n_spin)
            .map(|_| {
                *seed = seed
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                (((*seed >> 11) as f64) / ((1u64 << 53) as f64)) - 0.5
            })
            .collect()
    };
    let v_eff_vals = make_field(1, &mut state);
    let dvh_vals = make_field(1, &mut state);
    let vxc_vals = make_field(1, &mut state);
    let dens_vals = make_field(1, &mut state);
    let v_eff_1 = RealField::from_data(
        Arc::clone(&spec),
        Arc::clone(&gpart_1),
        0,
        1,
        v_eff_vals.clone(),
    )
    .unwrap();
    let dvh_1 = RealField::from_data(
        Arc::clone(&spec),
        Arc::clone(&gpart_1),
        0,
        1,
        dvh_vals.clone(),
    )
    .unwrap();
    let vxc_1 = RealField::from_data(
        Arc::clone(&spec),
        Arc::clone(&gpart_1),
        0,
        1,
        vxc_vals.clone(),
    )
    .unwrap();
    let dens_1 = RealField::from_data(
        Arc::clone(&spec),
        Arc::clone(&gpart_1),
        0,
        1,
        dens_vals.clone(),
    )
    .unwrap();
    let open_core = vec![PccOpenCore::Balanced; 2];

    let ref_forces = compute_all_forces(
        &SelfComm, &structure, &species, &tables, &open_core, &spheres_1, &plan_1, &rho_1,
        &v_eff_1, &dvh_1, &vxc_1, &dens_1,
    );

    for p_ranks in [1usize, 2, 3, 5] {
        let run = || {
            SimComm::run(p_ranks, |comm| {
                let rank = comm.rank();
                let ap =
                    Arc::new(AtomPartition::new(&structure, &layout, &graph, p_ranks).unwrap());
                let gp = Arc::new(GridPartition::new(spec.divisions(), p_ranks).unwrap());
                let rho = make_symmetric_rho(
                    Arc::clone(&graph),
                    Arc::clone(&layout),
                    Arc::clone(&ap),
                    rank,
                    1,
                    [1.0, 1.0],
                );
                let spheres = AtomSpheres::new(
                    Arc::clone(&spec),
                    &structure,
                    &species,
                    Arc::clone(&ap),
                    rank,
                    OrbitalPrecision::F64,
                )
                .unwrap();
                let plan = SpherePlan::build(comm, Arc::clone(&gp), &spheres).unwrap();
                let v_eff = RealField::scatter_from_full(
                    Arc::clone(&spec),
                    Arc::clone(&gp),
                    rank,
                    &[v_eff_vals.as_slice()],
                )
                .unwrap();
                let dvh = RealField::scatter_from_full(
                    Arc::clone(&spec),
                    Arc::clone(&gp),
                    rank,
                    &[dvh_vals.as_slice()],
                )
                .unwrap();
                let vxc = RealField::scatter_from_full(
                    Arc::clone(&spec),
                    Arc::clone(&gp),
                    rank,
                    &[vxc_vals.as_slice()],
                )
                .unwrap();
                let dens = RealField::scatter_from_full(
                    Arc::clone(&spec),
                    Arc::clone(&gp),
                    rank,
                    &[dens_vals.as_slice()],
                )
                .unwrap();
                compute_all_forces(
                    comm, &structure, &species, &tables, &open_core, &spheres, &plan, &rho, &v_eff,
                    &dvh, &vxc, &dens,
                )
            })
        };
        let first = run();
        let second = run();
        for term in 0..4 {
            for rank in 0..p_ranks {
                for atom in 0..first[rank][term].len() {
                    for axis in 0..3 {
                        assert_eq!(
                            first[rank][term][atom][axis].to_bits(),
                            second[rank][term][atom][axis].to_bits(),
                            "P={p_ranks} term={term} rank={rank} atom={atom} axis={axis} not bitwise repeatable"
                        );
                    }
                }
                let max_err = max_finite_residual(
                    first[rank][term]
                        .iter()
                        .zip(&ref_forces[term])
                        .enumerate()
                        .map(|(atom, (a, b))| {
                            let mut max = 0.0f64;
                            for (axis, (&x, &y)) in a.iter().zip(b).enumerate() {
                                let difference = x - y;
                                // `f64::max` drops a NaN component, so assert each before folding.
                                assert!(
                                    difference.is_finite(),
                                    "P={p_ranks} term={term} rank={rank} atom={atom} axis={axis}: non-finite difference {difference}"
                                );
                                max = max.max(difference.abs());
                            }
                            max
                        }),
                );
                assert!(
                    max_err < 1e-13,
                    "P={p_ranks} term={term} rank={rank} differs from P=1 by {max_err:.3e}"
                );
            }
        }
    }

    // Translation invariance: shift all atoms and the grid origin together.
    let shift = [1.37, -2.19, 0.83];
    let shifted_positions: Vec<[f64; 3]> = positions
        .iter()
        .map(|p| [p[0] + shift[0], p[1] + shift[1], p[2] + shift[2]])
        .collect();
    let shifted_structure = ch_system(shifted_positions);
    let shifted_spec = Arc::new(
        GridSpec::from_divisions(
            &shifted_structure,
            [10, 10, 10],
            Some([shift[0], shift[1], shift[2]]),
        )
        .unwrap(),
    );
    let shifted_spheres = AtomSpheres::new(
        Arc::clone(&shifted_spec),
        &shifted_structure,
        &species,
        Arc::clone(&atom_part_1),
        0,
        OrbitalPrecision::F64,
    )
    .unwrap();
    let shifted_plan =
        SpherePlan::build(&SelfComm, Arc::clone(&gpart_1), &shifted_spheres).unwrap();
    let shifted_veff = RealField::from_data(
        Arc::clone(&shifted_spec),
        Arc::clone(&gpart_1),
        0,
        1,
        v_eff_vals.clone(),
    )
    .unwrap();
    let shifted_dvh = RealField::from_data(
        Arc::clone(&shifted_spec),
        Arc::clone(&gpart_1),
        0,
        1,
        dvh_vals.clone(),
    )
    .unwrap();
    let shifted_vxc = RealField::from_data(
        Arc::clone(&shifted_spec),
        Arc::clone(&gpart_1),
        0,
        1,
        vxc_vals.clone(),
    )
    .unwrap();
    let shifted_dens = RealField::from_data(
        Arc::clone(&shifted_spec),
        Arc::clone(&gpart_1),
        0,
        1,
        dens_vals.clone(),
    )
    .unwrap();
    let shifted_forces = compute_all_forces(
        &SelfComm,
        &shifted_structure,
        &species,
        &tables,
        &open_core,
        &shifted_spheres,
        &shifted_plan,
        &rho_1,
        &shifted_veff,
        &shifted_dvh,
        &shifted_vxc,
        &shifted_dens,
    );
    for (name, got, exp) in [
        ("basis", &shifted_forces[0], &ref_forces[0]),
        ("atomic_density", &shifted_forces[1], &ref_forces[1]),
        ("partial_core", &shifted_forces[2], &ref_forces[2]),
        ("v_na", &shifted_forces[3], &ref_forces[3]),
    ] {
        let max_diff = max_finite_residual(
            (0..n_atoms).flat_map(|i| (0..3).map(move |d| (got[i][d] - exp[i][d]).abs())),
        );
        assert!(
            max_diff < 1e-12,
            "translation invariance failed for {name}: max diff {max_diff:.3e}"
        );
    }
}

#[test]
fn pair_energy_force_combines_with_grid_forces_matches_finite_differences() {
    let (case, spec, gpart, atom_part) = setup_fixed_rho_case(
        XcFunctional::LdaCaPz,
        1,
        false,
        vec![PccOpenCore::Balanced; 2],
    );
    let electro: Vec<AtomicElectrostatics> = case
        .species
        .iter()
        .map(|s| AtomicElectrostatics::build(s).unwrap())
        .collect();
    let s_table = compute_screening_factors(&electro).unwrap();
    let frozen = FrozenSettings::new(None, None, case.species.len(), Some(s_table)).unwrap();
    let structure = ch_system(case.positions.clone());
    let graph = PairGraph::from_species(&structure, &case.species).unwrap();
    let grid_forces = analytic_forces_fixed_rho(&case, &spec, &gpart, &atom_part);
    let pair_forces =
        compute_pair_energy_forces(&structure, &graph, &atom_part, &electro, &frozen, &SelfComm)
            .unwrap();
    let combined: Vec<[f64; 3]> = grid_forces
        .iter()
        .zip(&pair_forces)
        .map(|(g, p)| [g[0] + p[0], g[1] + p[1], g[2] + p[2]])
        .collect();

    let energy = |positions: Vec<[f64; 3]>| {
        let s = ch_system(positions.clone());
        let g = PairGraph::from_species(&s, &case.species).unwrap();
        let pe = compute_pair_energy(&s, &g, &atom_part, &electro, &frozen, &SelfComm)
            .unwrap()
            .total();
        grid_energy_fixed_rho(&case, &spec, &gpart, &atom_part, positions) + pe
    };

    let h = 1.0e-4;
    let mut residuals = Vec::new();
    for k in 0..2 {
        for axis in 0..3 {
            let mut pp = case.positions.clone();
            let mut pm = case.positions.clone();
            pp[k][axis] += h;
            pm[k][axis] -= h;
            let fd = -(energy(pp) - energy(pm)) / (2.0 * h);
            let diff = (combined[k][axis] - fd).abs();
            residuals.push(diff);
            // Any energy with the PZ81 correlation jumps at r_s = 1 by 3.2e-5 Ha per electron: a grid
            // or quadrature point crossing that density within ±h would add J / 2h to this residual.
            // None does here.
            assert!(
                diff < 1e-6,
                "combined pair+grid atom {k} axis {axis}: analytic={:+.12e} fd={fd:+.12e} diff={diff:.3e}",
                combined[k][axis]
            );
        }
    }
    let max_res = max_finite_residual(residuals);
    eprintln!("combined pair+grid force finite-difference max residual {max_res:.3e} Ha/bohr");
}

#[test]
fn atomic_xc_correction_forces_match_finite_differences_with_partial_core() {
    let species = vec![load_c_species(), load_h_species()];
    let tables: Vec<_> = species
        .iter()
        .map(|s| SpeciesGridTables::from_species(s).unwrap())
        .collect();
    let positions = ch_positions();
    let structure = ch_system(positions.clone());
    let layout = Arc::new(OrbitalLayout::new(&structure, &species).unwrap());
    let graph = Arc::new(PairGraph::from_species(&structure, &species).unwrap());
    let atom_part = Arc::new(AtomPartition::new(&structure, &layout, &graph, 1).unwrap());
    let spec =
        Arc::new(GridSpec::from_divisions(&structure, [10, 10, 10], Some([0.0; 3])).unwrap());
    let gpart = Arc::new(GridPartition::new(spec.divisions(), 1).unwrap());
    let quad = AtomicXcQuadrature {
        n_radial: 64,
        n_lebedev: 194,
    };
    let open_core = [PccOpenCore::Balanced; 2];

    let energies = |positions: Vec<[f64; 3]>| -> (f64, f64) {
        let s = ch_system(positions);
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
        let consts = ConstantFields::build(
            &SelfComm, &s, &tables, &open_core, &spheres, &plan, 1, false,
        )
        .unwrap();
        let grid =
            compute_atomic_xc_grid_term(&SelfComm, &consts.atomic_density, &consts.pcc_density)
                .unwrap();
        let atomic =
            compute_atomic_xc_quadrature_term(&SelfComm, &s, &graph, &atom_part, &tables, quad)
                .unwrap();
        (grid, atomic)
    };

    let spheres = AtomSpheres::new(
        Arc::clone(&spec),
        &structure,
        &species,
        Arc::clone(&atom_part),
        0,
        OrbitalPrecision::F64,
    )
    .unwrap();
    let plan = SpherePlan::build(&SelfComm, Arc::clone(&gpart), &spheres).unwrap();
    let consts = ConstantFields::build(
        &SelfComm, &structure, &tables, &open_core, &spheres, &plan, 1, false,
    )
    .unwrap();
    let grid_force = compute_atomic_xc_grid_term_forces(
        &SelfComm,
        &structure,
        &tables,
        &spheres,
        &plan,
        &consts.atomic_density,
        &consts.pcc_density,
    )
    .unwrap();
    let atomic_force = compute_atomic_xc_quadrature_term_forces(
        &SelfComm, &structure, &graph, &atom_part, &tables, quad,
    )
    .unwrap();

    // Atom-centred pair forces sum to zero by construction.
    let sum: [f64; 3] = atomic_force.iter().fold([0.0; 3], |mut acc, f| {
        acc[0] += f[0];
        acc[1] += f[1];
        acc[2] += f[2];
        acc
    });
    for (axis, value) in sum.iter().enumerate() {
        assert!(
            value.abs() < 1e-10,
            "atom-centred correction force sum axis {axis} = {value:.3e}"
        );
    }

    let h = 1.0e-4;
    let mut grid_residuals = Vec::new();
    let mut atomic_residuals = Vec::new();
    let mut sum_residuals = Vec::new();
    for k in 0..structure.n_atoms() {
        for axis in 0..3 {
            let mut pp = positions.clone();
            let mut pm = positions.clone();
            pp[k][axis] += h;
            pm[k][axis] -= h;
            let (gp, ap) = energies(pp);
            let (gm, am) = energies(pm);
            // The grid term enters ΔE = E_atomic - E_grid with a minus sign, so its force
            // contribution is +∂E_grid/∂R_K. The quadrature term contributes -∂E_atomic/∂R_K.
            let fd_grid = (gp - gm) / (2.0 * h);
            let fd_atomic = -(ap - am) / (2.0 * h);
            let fd_sum = -((ap - gp) - (am - gm)) / (2.0 * h);
            let analytic_sum = grid_force[k][axis] + atomic_force[k][axis];
            let d_grid = (grid_force[k][axis] - fd_grid).abs();
            let d_atomic = (atomic_force[k][axis] - fd_atomic).abs();
            let d_sum = (analytic_sum - fd_sum).abs();
            eprintln!(
                "atomic XC correction force atom {k} axis {axis}: grid analytic={:+.12e} fd={fd_grid:+.12e} diff={d_grid:.3e}; quadrature analytic={:+.12e} fd={fd_atomic:+.12e} diff={d_atomic:.3e}; sum diff={d_sum:.3e}",
                grid_force[k][axis], atomic_force[k][axis]
            );
            grid_residuals.push(d_grid);
            atomic_residuals.push(d_atomic);
            sum_residuals.push(d_sum);
        }
    }
    let grid_res = max_finite_residual(grid_residuals);
    let atomic_res = max_finite_residual(atomic_residuals);
    let sum_res = max_finite_residual(sum_residuals);
    eprintln!(
        "atomic XC correction FD max residuals: grid={grid_res:.3e} quadrature={atomic_res:.3e} sum={sum_res:.3e} Ha/bohr"
    );
    // Any energy with the PZ81 correlation jumps at r_s = 1 by 3.2e-5 Ha per electron: a grid
    // or quadrature point crossing that density within ±h would add J / 2h to this residual.
    // The 64 x 194 quadrature is chosen so that none does here (n ~ 0.2387 bohr^-3 at r_s = 1, book
    // §4.2). The hard r_c cut does not limit the agreement: the largest density at r_c is the C
    // partial core at 8.8e-10 bohr^-3 (n^a ~ -6e-15 for C and -5e-12 for H).
    assert!(
        grid_res < 1e-6,
        "grid correction force finite-difference residual {grid_res:.3e} Ha/bohr"
    );
    assert!(
        atomic_res < 1e-8,
        "quadrature correction force finite-difference residual {atomic_res:.3e} Ha/bohr"
    );
    assert!(
        sum_res < 1e-6,
        "total correction force finite-difference residual {sum_res:.3e} Ha/bohr"
    );
}

#[test]
fn atomic_xc_correction_forces_are_rank_independent_and_repeatable_with_simcomm() {
    let species = vec![load_c_species(), load_h_species()];
    let tables: Vec<_> = species
        .iter()
        .map(|s| SpeciesGridTables::from_species(s).unwrap())
        .collect();
    let positions = ch_positions();
    let structure = ch_system(positions);
    let layout = Arc::new(OrbitalLayout::new(&structure, &species).unwrap());
    let graph = Arc::new(PairGraph::from_species(&structure, &species).unwrap());
    let spec =
        Arc::new(GridSpec::from_divisions(&structure, [10, 10, 10], Some([0.0; 3])).unwrap());
    let quad = AtomicXcQuadrature {
        n_radial: 32,
        n_lebedev: 110,
    };

    let run_at = |p_ranks: usize, n_spin: usize, open_core: [PccOpenCore; 2]| {
        let structure_c = structure.clone();
        let layout_c = Arc::clone(&layout);
        let graph_c = Arc::clone(&graph);
        let spec_c = Arc::clone(&spec);
        let tables_c = tables.clone();
        let species_c = species.clone();
        let open_core_c = open_core;
        SimComm::run(p_ranks, move |comm| {
            let rank = comm.rank();
            let ap =
                Arc::new(AtomPartition::new(&structure_c, &layout_c, &graph_c, p_ranks).unwrap());
            let gp = Arc::new(GridPartition::new(spec_c.divisions(), p_ranks).unwrap());
            let spheres = AtomSpheres::new(
                Arc::clone(&spec_c),
                &structure_c,
                &species_c,
                Arc::clone(&ap),
                rank,
                OrbitalPrecision::F64,
            )
            .unwrap();
            let plan = SpherePlan::build(comm, Arc::clone(&gp), &spheres).unwrap();
            let consts = ConstantFields::build(
                comm,
                &structure_c,
                &tables_c,
                &open_core_c,
                &spheres,
                &plan,
                n_spin,
                false,
            )
            .unwrap();
            let grid_force = compute_atomic_xc_grid_term_forces(
                comm,
                &structure_c,
                &tables_c,
                &spheres,
                &plan,
                &consts.atomic_density,
                &consts.pcc_density,
            )
            .unwrap();
            let atomic_force = compute_atomic_xc_quadrature_term_forces(
                comm,
                &structure_c,
                &graph_c,
                &ap,
                &tables_c,
                quad,
            )
            .unwrap();
            (grid_force, atomic_force)
        })
    };

    for (n_spin, open_core) in [
        (1, [PccOpenCore::Balanced; 2]),
        (2, [PccOpenCore::Balanced; 2]),
        (2, [PccOpenCore::Up, PccOpenCore::Balanced]),
    ] {
        let reference = run_at(1, n_spin, open_core);
        for p_ranks in [1usize, 2, 3, 5] {
            let first = run_at(p_ranks, n_spin, open_core);
            let second = run_at(p_ranks, n_spin, open_core);
            for rank in 0..p_ranks {
                for term in 0..2 {
                    for atom in 0..structure.n_atoms() {
                        for axis in 0..3 {
                            let a = first[rank].0[atom][axis];
                            let b = first[rank].1[atom][axis];
                            let a2 = second[rank].0[atom][axis];
                            let b2 = second[rank].1[atom][axis];
                            let (got, got2, exp) = if term == 0 {
                                (a, a2, reference[0].0[atom][axis])
                            } else {
                                (b, b2, reference[0].1[atom][axis])
                            };
                            assert_eq!(
                                got.to_bits(),
                                got2.to_bits(),
                                "n_spin={n_spin} {open_core:?} P={p_ranks} term={term} rank={rank} atom={atom} axis={axis} not bitwise repeatable"
                            );
                            assert!(
                                (got - exp).abs() < 1e-13,
                                "n_spin={n_spin} {open_core:?} P={p_ranks} term={term} rank={rank} atom={atom} axis={axis} differs from P=1 by {:.3e}",
                                (got - exp).abs()
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn combined_grid_and_twocenter_forces_match_finite_difference() {
    use sphaira_atomdata::BesselParams;
    use sphaira_twocenter::{
        TwoCenterTables, VnaOverlapPrecision, VnaParams, compute_kinetic_forces,
        compute_pulay_forces, compute_vna, compute_vna_forces, compute_vnl, compute_vnl_forces,
    };

    let (case, spec, gpart, atom_part) = setup_fixed_rho_case(
        XcFunctional::LdaCaPz,
        1,
        false,
        vec![PccOpenCore::Balanced, PccOpenCore::Balanced],
    );
    let graph = Arc::clone(case.rho.graph());
    let layout = Arc::clone(case.rho.layout());
    let partition = Arc::clone(case.rho.partition());
    let epsilon = make_symmetric_rho(
        Arc::clone(&graph),
        Arc::clone(&layout),
        Arc::clone(&partition),
        0,
        1,
        [0.37, 0.29],
    );
    let bessel = BesselParams {
        energy_cutoff_ry: 400.0,
        num_grid_k: 120,
        num_grid_r: 160,
    };
    let vna_params = VnaParams {
        buffer_l: 2,
        n_rad: 4,
        n_gl_radial: 80,
        n_gl_k: 80,
        c_threshold: 1e-15,
        overlap_precision: VnaOverlapPrecision::F64,
    };
    let tc_tables = TwoCenterTables::build_with_params(&case.species, bessel, vna_params).unwrap();
    let quad = AtomicXcQuadrature {
        n_radial: 64,
        n_lebedev: 194,
    };

    let atomic_xc_correction_energy = |positions: Vec<[f64; 3]>| -> f64 {
        let structure = ch_system(positions);
        let spheres = AtomSpheres::new(
            Arc::clone(&spec),
            &structure,
            &case.species,
            Arc::clone(&atom_part),
            0,
            OrbitalPrecision::F64,
        )
        .unwrap();
        let plan = SpherePlan::build(&SelfComm, Arc::clone(&gpart), &spheres).unwrap();
        let na =
            build_atomic_density(&SelfComm, &structure, &case.tables, &spheres, &plan).unwrap();
        let pcc = build_pcc_density(
            &SelfComm,
            &structure,
            &case.tables,
            &case.open_core,
            &spheres,
            &plan,
            1,
        )
        .unwrap();
        let grid = compute_atomic_xc_grid_term(&SelfComm, &na, &pcc).unwrap();
        let atomic = compute_atomic_xc_quadrature_term(
            &SelfComm,
            &structure,
            &graph,
            &atom_part,
            &case.tables,
            quad,
        )
        .unwrap();
        atomic - grid
    };

    let twocenter_energy = |positions: Vec<[f64; 3]>| -> f64 {
        let structure = ch_system(positions);
        let (s, t) = sphaira_twocenter::compute_overlap_and_kinetic(
            &structure,
            Arc::clone(&graph),
            Arc::clone(&layout),
            Arc::clone(&partition),
            0,
            1,
            &tc_tables.species_basis,
            &tc_tables.k_grid_uniform,
            &tc_tables.gaunt,
        )
        .unwrap();
        let vnl = compute_vnl(
            &structure,
            Arc::clone(&graph),
            Arc::clone(&layout),
            Arc::clone(&partition),
            0,
            1,
            &tc_tables.species_basis,
            &tc_tables.species_nl,
            &tc_tables.k_grid_uniform,
            &tc_tables.gaunt,
        )
        .unwrap();
        let vna = compute_vna(
            &structure,
            Arc::clone(&graph),
            Arc::clone(&layout),
            Arc::clone(&partition),
            0,
            1,
            &tc_tables.species_basis,
            &tc_tables.species_vna,
            &tc_tables.k_grid_gl,
            &tc_tables.gaunt,
        )
        .unwrap();
        let tr = |m: &BlockMatrix<f64>, w: &BlockMatrix<f64>| -> f64 {
            m.spin_values(Spin::new(0))
                .iter()
                .zip(w.spin_values(Spin::new(0)))
                .map(|(&a, &b)| a * b)
                .sum()
        };
        2.0 * (tr(&t, &case.rho) + tr(&vnl, &case.rho) + tr(&vna, &case.rho) - tr(&s, &epsilon))
    };

    let structure = ch_system(case.positions.clone());
    let grid_forces = analytic_forces_fixed_rho(&case, &spec, &gpart, &atom_part);
    let pulay = compute_pulay_forces(
        &SelfComm,
        &structure,
        Arc::clone(&graph),
        Arc::clone(&layout),
        Arc::clone(&partition),
        1,
        &tc_tables.species_basis,
        &tc_tables.k_grid_uniform,
        &tc_tables.gaunt,
        &epsilon,
    )
    .unwrap();
    let kinetic = compute_kinetic_forces(
        &SelfComm,
        &structure,
        Arc::clone(&graph),
        Arc::clone(&layout),
        Arc::clone(&partition),
        1,
        &tc_tables.species_basis,
        &tc_tables.k_grid_uniform,
        &tc_tables.gaunt,
        &case.rho,
    )
    .unwrap();
    let vnl = compute_vnl_forces(
        &SelfComm,
        &structure,
        Arc::clone(&graph),
        Arc::clone(&layout),
        Arc::clone(&partition),
        1,
        &tc_tables.species_basis,
        &tc_tables.species_nl,
        &tc_tables.k_grid_uniform,
        &tc_tables.gaunt,
        &case.rho,
    )
    .unwrap();
    let vna = compute_vna_forces(
        &SelfComm,
        &structure,
        Arc::clone(&graph),
        Arc::clone(&layout),
        Arc::clone(&partition),
        1,
        &tc_tables.species_basis,
        &tc_tables.species_vna,
        &tc_tables.k_grid_gl,
        &tc_tables.gaunt,
        &case.rho,
    )
    .unwrap();
    let spheres = AtomSpheres::new(
        Arc::clone(&spec),
        &structure,
        &case.species,
        Arc::clone(&atom_part),
        0,
        OrbitalPrecision::F64,
    )
    .unwrap();
    let plan = SpherePlan::build(&SelfComm, Arc::clone(&gpart), &spheres).unwrap();
    let na = build_atomic_density(&SelfComm, &structure, &case.tables, &spheres, &plan).unwrap();
    let pcc = build_pcc_density(
        &SelfComm,
        &structure,
        &case.tables,
        &case.open_core,
        &spheres,
        &plan,
        1,
    )
    .unwrap();
    let corr_grid = compute_atomic_xc_grid_term_forces(
        &SelfComm,
        &structure,
        &case.tables,
        &spheres,
        &plan,
        &na,
        &pcc,
    )
    .unwrap();
    let corr_atomic = compute_atomic_xc_quadrature_term_forces(
        &SelfComm,
        &structure,
        &graph,
        &atom_part,
        &case.tables,
        quad,
    )
    .unwrap();
    let combined: Vec<[f64; 3]> = (0..structure.n_atoms())
        .map(|i| {
            [
                grid_forces[i][0]
                    + corr_grid[i][0]
                    + corr_atomic[i][0]
                    + pulay[i][0]
                    + kinetic[i][0]
                    + vnl[i][0]
                    + vna[i][0],
                grid_forces[i][1]
                    + corr_grid[i][1]
                    + corr_atomic[i][1]
                    + pulay[i][1]
                    + kinetic[i][1]
                    + vnl[i][1]
                    + vna[i][1],
                grid_forces[i][2]
                    + corr_grid[i][2]
                    + corr_atomic[i][2]
                    + pulay[i][2]
                    + kinetic[i][2]
                    + vnl[i][2]
                    + vna[i][2],
            ]
        })
        .collect();

    let total_energy = |positions: Vec<[f64; 3]>| -> f64 {
        grid_energy_fixed_rho(&case, &spec, &gpart, &atom_part, positions.clone())
            + atomic_xc_correction_energy(positions.clone())
            + twocenter_energy(positions)
    };
    let h = 1.0e-5;
    let mut residuals = Vec::new();
    for k in 0..2 {
        for axis in 0..3 {
            let mut pp = case.positions.clone();
            let mut pm = case.positions.clone();
            pp[k][axis] += h;
            pm[k][axis] -= h;
            let fd = -(total_energy(pp) - total_energy(pm)) / (2.0 * h);
            residuals.push((combined[k][axis] - fd).abs());
        }
    }
    let max_res = max_finite_residual(residuals);
    eprintln!("combined grid + twocenter force max residual {max_res:.3e} Ha/bohr");
    // Any energy with the PZ81 correlation jumps at r_s = 1 by 3.2e-5 Ha per electron: a grid
    // or quadrature point crossing that density within ±h would add J / 2h to this residual.
    // None does here.
    // The 1e-7 tolerance holds only because of this.
    assert!(
        max_res < 1e-7,
        "combined grid + twocenter force residual {max_res:.3e} Ha/bohr"
    );
}
