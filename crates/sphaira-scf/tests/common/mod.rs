//! Systems on public data for the finite-difference tests of the forces and the stress, with a full
//! SCF for every displaced or strained geometry.

// INVARIANT: shared integration-test helpers; each test binary uses a subset of them.
#![allow(dead_code)]

use std::path::Path;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use sphaira_atomdata::SpeciesData;
use sphaira_comm::{Comm, SelfComm, SpeciesId};
use sphaira_grid::{
    DEFAULT_LEBEDEV_POINTS, GgaGradientRule, OrbitalPrecision, XcFunctional, ZetaClampRule,
};
use sphaira_scf::{
    EnergyTerms, Forces, MixingMethod, MixingParams, Scf, ScfParams, ScfResult, SolverPath, Stress,
};
use sphaira_structure::{KGridMethod, Structure};
use sphaira_twocenter::VnaOverlapPrecision;

/// SCF runs computed at the same time.
const THREADS: usize = 4;

#[derive(Clone)]
pub struct Case {
    pub species: Vec<SpeciesData>,
    pub lattice: [[f64; 3]; 3],
    pub positions: Vec<[f64; 3]>,
    pub ids: Vec<usize>,
    pub electrons: Vec<[f64; 2]>,
    pub params: ScfParams,
}

fn species(basis: &str, vps: &str) -> SpeciesData {
    let data = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/DFT_DATA19");
    SpeciesData::from_files(basis, false, &data.join("PAO"), &data.join("VPS").join(vps)).unwrap()
}

fn params(ngrid: [usize; 3]) -> ScfParams {
    ScfParams {
        xc: XcFunctional::GgaPbe,
        spin_polarized: false,
        pcc_open_core: Vec::new(),
        solver: SolverPath::Cluster,
        kgrid: [1, 1, 1],
        kgrid_method: KGridMethod::GCenter,
        energy_cutoff_ry: 0.0,
        ngrid: Some(ngrid),
        grid_origin: Some([-6.05, -5.93, -6.11]),
        temperature: 300.0,
        charge: 0.0,
        max_iterations: 100,
        criterion: 1e-13,
        vna_projector: true,
        n_lebedev: DEFAULT_LEBEDEV_POINTS,
        vna_overlap_precision: VnaOverlapPrecision::F64,
        orbital_precision: OrbitalPrecision::F64,
        zeta_clamp: ZetaClampRule::default(),
        gga_gradient: GgaGradientRule::Voronoi,
        gga_voronoi_coefficients: None,
        mixing: MixingParams {
            method: MixingMethod::RmmDiis,
            start_pulay: 4,
            history: 10,
            ..MixingParams::default()
        },
    }
}

pub fn cube(a: f64) -> [[f64; 3]; 3] {
    [[a, 0.0, 0.0], [0.0, a, 0.0], [0.0, 0.0, a]]
}

pub fn h2() -> Case {
    Case {
        species: vec![species("H5.0-s1", "H_PBE19.vps")],
        lattice: cube(12.0),
        positions: vec![[0.0; 3], [1.3, 0.4, 0.2]],
        ids: vec![0, 0],
        electrons: vec![[0.5, 0.5]; 2],
        params: params([24, 24, 24]),
    }
}

/// H2 with the bond along `+z`.
pub fn h2_axis_z() -> Case {
    let mut case = h2();
    case.positions = vec![[0.0, 0.0, 0.0], [0.0, 0.0, 1.3]];
    case.params.ngrid = Some([16, 16, 16]);
    case.params.grid_origin = Some([-6.0, -6.0, -6.0]);
    case
}

/// H2O with the first O-H bond along `+z` and the second in the `xz` plane.
pub fn h2o_axis_z() -> Case {
    let mut case = h2o();
    let o = case.positions[0];
    case.positions = vec![
        o,
        [o[0], o[1], o[2] + 1.81],
        [o[0] + 1.75, o[1], o[2] - 0.45],
    ];
    case
}

/// Small off-axis H2O case: one O-H bond along `+z`, the second in the `xz` plane, coarse grid.
pub fn h2o_axis_z_small() -> Case {
    let mut case = h2o_axis_z();
    case.lattice = cube(12.5);
    case.params.ngrid = Some([16, 16, 16]);
    case.params.grid_origin = Some([-6.0, -6.0, -6.0]);
    case
}

pub fn h2o() -> Case {
    Case {
        species: vec![
            species("O6.0-s2p2d1", "O_PBE19.vps"),
            species("H5.0-s2p1", "H_PBE19.vps"),
        ],
        lattice: cube(14.0),
        positions: vec![[0.05, 0.02, -0.03], [1.5, 1.1, 0.1], [-1.4, 1.2, -0.2]],
        ids: vec![0, 1, 1],
        electrons: vec![[3.0, 3.0], [0.5, 0.5], [0.5, 0.5]],
        params: params([32, 32, 32]),
    }
}

/// Triplet O2.
pub fn o2() -> Case {
    let mut params = params([32, 32, 32]);
    params.spin_polarized = true;
    Case {
        species: vec![species("O6.0-s2p2d1", "O_PBE19.vps")],
        lattice: cube(14.0),
        positions: vec![[0.05, 0.02, -0.03], [1.9, 1.1, 0.7]],
        ids: vec![0, 0],
        electrons: vec![[4.0, 2.0]; 2],
        params,
    }
}

/// Primitive diamond cell with the second atom displaced from its symmetric position.
pub fn diamond() -> Case {
    let a = 3.37;
    let mut params = params([12, 12, 12]);
    params.solver = SolverPath::Band;
    params.kgrid = [2, 2, 2];
    params.kgrid_method = KGridMethod::Regular;
    params.grid_origin = Some([0.03, 0.05, 0.02]);
    Case {
        species: vec![species("C5.0-s2p1", "C_PBE19.vps")],
        lattice: [[0.0, a, a], [a, 0.0, a], [a, a, 0.0]],
        positions: vec![[0.0; 3], [a / 2.0 + 0.12, a / 2.0 - 0.07, a / 2.0 + 0.05]],
        ids: vec![0, 0],
        electrons: vec![[2.0, 2.0]; 2],
        params,
    }
}

/// Primitive diamond cell with one C-C bond along `+z`.
pub fn diamond_axis_z() -> Case {
    let mut case = diamond();
    let b = sub(case.positions[1], case.positions[0]);
    let length = (b[0] * b[0] + b[1] * b[1] + b[2] * b[2]).sqrt();
    let r = rotation_between(unit(b), [0.0, 0.0, 1.0]);
    case.lattice = case.lattice.map(|v| apply_rotation(&r, v));
    for p in &mut case.positions {
        *p = apply_rotation(&r, *p);
    }
    // Remove the rounding of the rotation: the bond lies exactly along `+z`.
    case.positions[1] = [0.0, 0.0, length];
    case
}

/// Skewed diamond cell with displaced atoms and an anisotropic k mesh.
pub fn skewed_diamond(xc: XcFunctional, ngrid: [usize; 3]) -> Case {
    let mut case = diamond();
    case.lattice = [[3.46, 3.33, 0.11], [3.29, 0.09, 3.42], [0.08, 3.38, 3.31]];
    case.params.kgrid = [3, 2, 2];
    case.params.xc = xc;
    case.params.ngrid = Some(ngrid);
    assert_eq!(case.params.solver, SolverPath::Band);
    case
}

pub type Matrix = [[f64; 3]; 3];

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn unit(v: [f64; 3]) -> [f64; 3] {
    let n = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    [v[0] / n, v[1] / n, v[2] / n]
}

/// Rodrigues rotation matrix about `axis` by `angle` (radians).
pub fn rotation(axis: [f64; 3], angle: f64) -> Matrix {
    let [x, y, z] = unit(axis);
    let (c, s) = (angle.cos(), angle.sin());
    let t = 1.0 - c;
    [
        [t * x * x + c, t * x * y - s * z, t * x * z + s * y],
        [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
        [t * x * z - s * y, t * y * z + s * x, t * z * z + c],
    ]
}

pub fn apply_rotation(r: &Matrix, v: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|i| r[i][0] * v[0] + r[i][1] * v[1] + r[i][2] * v[2])
}

pub fn transpose(r: &Matrix) -> Matrix {
    std::array::from_fn(|i| std::array::from_fn(|j| r[j][i]))
}

/// Rotation matrix taking the unit vector `from` to the unit vector `to`.
pub fn rotation_between(from: [f64; 3], to: [f64; 3]) -> Matrix {
    let cross = [
        from[1] * to[2] - from[2] * to[1],
        from[2] * to[0] - from[0] * to[2],
        from[0] * to[1] - from[1] * to[0],
    ];
    let dot = from[0] * to[0] + from[1] * to[1] + from[2] * to[2];
    let s = (cross[0] * cross[0] + cross[1] * cross[1] + cross[2] * cross[2]).sqrt();
    if s < 1e-15 {
        return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    }
    rotation(cross, s.atan2(dot))
}

/// Rotates lattice vectors, positions and a fixed grid origin together.
pub fn rotate_case(case: &Case, r: &Matrix) -> Case {
    let mut out = case.clone();
    out.lattice = out.lattice.map(|v| apply_rotation(r, v));
    for p in &mut out.positions {
        *p = apply_rotation(r, *p);
    }
    if let Some(origin) = out.params.grid_origin {
        out.params.grid_origin = Some(apply_rotation(r, origin));
    }
    out
}

/// Rigidly tilts the whole geometry about the origin: `tilt == 0` toward `x`, `tilt == 1`
/// toward `y`.
pub fn tilted_axis(case: &Case, tilt: usize, angle: f64) -> Case {
    let (axis, sign) = if tilt == 0 {
        ([0.0, 1.0, 0.0], 1.0)
    } else {
        ([1.0, 0.0, 0.0], -1.0)
    };
    rotate_case(case, &rotation(axis, sign * angle))
}

/// Converged SCF, energy decomposition, forces and stress of one geometry.
pub struct Output {
    pub free_energy: f64,
    pub energy: EnergyTerms,
    pub xc_grid_energy: f64,
    pub forces: Forces,
    pub stress: Stress,
}

impl Output {
    /// Atomic-density XC correction `ΔE_xc^(0) = Uxc0 + Uxc1 - E_xc^{grid}`.
    pub fn atomic_xc_correction(&self) -> f64 {
        self.energy.u_xc0 + self.energy.u_xc1 - self.xc_grid_energy
    }
}

/// Runs [`Case::run`] and evaluates forces and stress for every case in parallel.
pub fn run_forces_and_stress(cases: &[Case]) -> Vec<Output> {
    let next = AtomicUsize::new(0);
    let results = Mutex::new(Vec::new());
    results.lock().unwrap().resize_with(cases.len(), || None);
    std::thread::scope(|scope| {
        for _ in 0..THREADS.min(cases.len()) {
            scope.spawn(|| {
                loop {
                    let index = next.fetch_add(1, Ordering::Relaxed);
                    let Some(case) = cases.get(index) else { break };
                    let structure = case.structure();
                    let mut scf =
                        Scf::new(&structure, &case.species, case.params.clone(), &SelfComm)
                            .unwrap();
                    let result = scf.run(&SelfComm, |_| {}).unwrap();
                    let last = result.history.last().unwrap();
                    assert!(result.converged, "not converged: NormRD {:e}", last.norm_rd);
                    assert_eq!(result.overlap_modified, 0, "S was regularized");
                    let (forces, stress) = scf.forces_and_stress(&result, &SelfComm).unwrap();
                    let xc_grid_energy = result.final_state.as_ref().unwrap().xc_grid_energy;
                    results.lock().unwrap()[index] = Some(Output {
                        free_energy: last.energy.free_energy(),
                        energy: last.energy,
                        xc_grid_energy,
                        forces,
                        stress,
                    });
                }
            });
        }
    });
    let results = results.into_inner().unwrap();
    results.into_iter().map(Option::unwrap).collect()
}

impl Case {
    pub fn structure(&self) -> Structure {
        Structure::new(
            self.lattice,
            self.positions.clone(),
            self.ids.iter().map(|&i| SpeciesId::new(i)).collect(),
            self.electrons.clone(),
        )
        .unwrap()
    }

    /// Free energy of the converged SCF and what `evaluate` makes of it.
    pub fn run<C: Comm, T>(
        &self,
        comm: &C,
        evaluate: impl FnOnce(&mut Scf<'_>, &ScfResult) -> T,
    ) -> (f64, T) {
        let structure = self.structure();
        let mut scf = Scf::new(&structure, &self.species, self.params.clone(), comm).unwrap();
        let result = scf.run(comm, |_| {}).unwrap();
        let last = result.history.last().unwrap();
        assert!(result.converged, "not converged: NormRD {:e}", last.norm_rd);
        assert_eq!(result.overlap_modified, 0, "S was regularized");
        (last.energy.free_energy(), evaluate(&mut scf, &result))
    }
}

/// [`Case::run`] of independent `cases`: a few threads take them in turn.
pub fn run_all<T: Send>(
    cases: &[Case],
    evaluate: impl Fn(&ScfResult) -> T + Sync,
) -> Vec<(f64, T)> {
    let next = AtomicUsize::new(0);
    let results = Mutex::new(Vec::new());
    results.lock().unwrap().resize_with(cases.len(), || None);
    std::thread::scope(|scope| {
        for _ in 0..THREADS.min(cases.len()) {
            scope.spawn(|| {
                loop {
                    let index = next.fetch_add(1, Ordering::Relaxed);
                    let Some(case) = cases.get(index) else { break };
                    let run = case.run(&SelfComm, |_, result| evaluate(result));
                    results.lock().unwrap()[index] = Some(run);
                }
            });
        }
    });
    let results = results.into_inner().unwrap();
    results.into_iter().map(Option::unwrap).collect()
}
