//! Systems on public data for the finite-difference tests of the forces and the stress, with a full
//! SCF for every displaced or strained geometry.

use std::path::Path;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use sphaira_atomdata::SpeciesData;
use sphaira_comm::{Comm, SelfComm, SpeciesId};
use sphaira_grid::{OrbitalPrecision, XcFunctional, ZetaClampRule};
use sphaira_scf::{MixingMethod, MixingParams, Scf, ScfParams, ScfResult, SolverPath};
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
        vna_overlap_precision: VnaOverlapPrecision::F64,
        orbital_precision: OrbitalPrecision::F64,
        zeta_clamp: ZetaClampRule::default(),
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
