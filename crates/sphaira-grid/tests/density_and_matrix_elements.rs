//! Integration and fixture verification tests for electron density from the density matrix and
//! grid potential matrix elements (`shinaoka/sphaira-rs#29`, `grid-poisson-xc.md` §2, §5, §7,
//! `density-mixing.md` §3, `data-structures.md` §6.3, §7.2, §8).
//!
//! Public CI runs all fixed-input tests (constant potential `c * S`, grid convergence, adjoint
//! identity `Tr(ρ V) = ΔV Σ n V`, origin-translation invariance, `OrbitalPrecision::F64/F32`,
//! `SimComm` with `P = 1, 2, 3, 5`, bitwise repeatability).
//!
//! Private M0 `.scfout` fixture tests (`H2`, `Methane`, `Ndia2`) run locally when
//! `SPHAIRA_FIXTURES_DIR` is set (or `../../../sphaira-fixtures` exists) and skip in public CI.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use sphaira_atomdata::{BasisSpec, BesselParams, PaoFile, SpeciesData, VpsFile};
use sphaira_blocks::{BlockMatrix, col_major_index};
use sphaira_comm::{AtomId, Cell, Comm, SelfComm, SimComm, SpeciesId, Spin};
use sphaira_grid::{
    AtomSpheres, GridPartition, GridSpec, OrbitalPrecision, RealField, SpherePlan,
    build_electron_density, build_grid_matrix_elements,
};
use sphaira_structure::{AtomPartition, OrbitalLayout, PairGraph, Structure};
use sphaira_twocenter::gaunt::RealGauntTable;
use sphaira_twocenter::overlap_kinetic::{
    K_MIN_DEFAULT, QuadratureGrid, SpeciesBasisWaveTables, compute_overlap_and_kinetic,
};

fn data_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/DFT_DATA19")
}

fn fixtures_root() -> Option<PathBuf> {
    if let Ok(env_dir) = std::env::var("SPHAIRA_FIXTURES_DIR") {
        let p = PathBuf::from(env_dir);
        assert!(
            p.exists(),
            "SPHAIRA_FIXTURES_DIR={} does not exist",
            p.display()
        );
        return Some(p);
    }
    let sibling = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../sphaira-fixtures");
    if sibling.exists() {
        Some(sibling)
    } else {
        None
    }
}

fn deterministic_random_field(n_points: usize, seed: u64) -> Vec<f64> {
    let mut state = seed;
    (0..n_points)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let u = ((state >> 11) as f64) / ((1u64 << 53) as f64);
            2.0 * u - 1.0
        })
        .collect()
}

fn compute_exact_overlap(
    structure: &Structure,
    species: &[SpeciesData],
    graph: Arc<PairGraph>,
    layout: Arc<OrbitalLayout>,
    part: Arc<AtomPartition>,
) -> BlockMatrix<f64> {
    let bessel = BesselParams::default();
    let k_grid =
        QuadratureGrid::uniform_trapezoid(K_MIN_DEFAULT, bessel.k_max(), bessel.num_grid_r)
            .unwrap();
    let species_basis: Vec<_> = species
        .iter()
        .map(|sp| SpeciesBasisWaveTables::build(sp, &bessel, &k_grid))
        .collect();
    let l_max = species_basis.iter().map(|s| s.l_max).max().unwrap_or(0);
    let gaunt = RealGauntTable::new(l_max, l_max);
    let (overlap, _kinetic) = compute_overlap_and_kinetic(
        structure,
        graph,
        layout,
        part,
        0,
        1,
        &species_basis,
        &k_grid,
        &gaunt,
    )
    .unwrap();
    overlap
}

// ================================================================================================
// Public CI fixed-input tests (always run)
// ================================================================================================

#[test]
fn constant_potential_matches_scaled_overlap_and_converges() {
    // Book (`grid-poisson-xc.md` §5.2, #29): V(r) = c gives H_grid = c * S up to the grid error,
    // and the error decreases as `scf.energycutoff` is raised. Also verifies `F32` differs from
    // `F64` at ~1e-7 relative.
    let data = data_dir();
    let h = SpeciesData::from_files(
        "H5.0-s1",
        false,
        &data.join("PAO"),
        &data.join("VPS/H_PBE19.vps"),
    )
    .unwrap();
    let c_sp = SpeciesData::from_files(
        "C5.0-s1p1",
        false,
        &data.join("PAO"),
        &data.join("VPS/C_PBE19.vps"),
    )
    .unwrap();
    let species = vec![c_sp, h];

    let s = Structure::new(
        [[14.0, 0.0, 0.0], [0.0, 14.0, 0.0], [0.0, 0.0, 14.0]],
        vec![[0.0, 0.0, 0.0], [2.05, 0.15, -0.1]],
        vec![SpeciesId::new(0), SpeciesId::new(1)],
        vec![[2.0, 2.0], [0.5, 0.5]],
    )
    .unwrap();
    let layout = Arc::new(OrbitalLayout::new(&s, &species).unwrap());
    let graph = Arc::new(PairGraph::from_species(&s, &species).unwrap());
    let atom_part = Arc::new(AtomPartition::new(&s, &layout, &graph, 1).unwrap());
    let overlap = compute_exact_overlap(
        &s,
        &species,
        Arc::clone(&graph),
        Arc::clone(&layout),
        Arc::clone(&atom_part),
    );

    let c_val = -2.35f64;
    let c_overlap = overlap.scale(c_val);

    let mut max_errs_f64 = Vec::new();
    for &cutoff_ry in &[40.0f64, 100.0] {
        let spec = Arc::new(GridSpec::from_energy_cutoff(&s, cutoff_ry, None).unwrap());
        let gpart = Arc::new(GridPartition::new(spec.divisions(), 1).unwrap());

        let mut pot = RealField::zeros(Arc::clone(&spec), Arc::clone(&gpart), 0, 1).unwrap();
        pot.spin_slice_mut(Spin::new(0)).fill(c_val);

        let spheres_64 = AtomSpheres::new(
            Arc::clone(&spec),
            &s,
            &species,
            Arc::clone(&atom_part),
            0,
            OrbitalPrecision::F64,
        )
        .unwrap();
        let plan_64 = SpherePlan::build(&SelfComm, Arc::clone(&gpart), &spheres_64).unwrap();
        let h_64 = build_grid_matrix_elements(
            &SelfComm,
            &s,
            &species,
            Arc::clone(&graph),
            Arc::clone(&layout),
            &spheres_64,
            &plan_64,
            &pot,
        )
        .unwrap();

        let spheres_32 = AtomSpheres::new(
            Arc::clone(&spec),
            &s,
            &species,
            Arc::clone(&atom_part),
            0,
            OrbitalPrecision::F32,
        )
        .unwrap();
        let plan_32 = SpherePlan::build(&SelfComm, Arc::clone(&gpart), &spheres_32).unwrap();
        let h_32 = build_grid_matrix_elements(
            &SelfComm,
            &s,
            &species,
            Arc::clone(&graph),
            Arc::clone(&layout),
            &spheres_32,
            &plan_32,
            &pot,
        )
        .unwrap();

        let spin0 = Spin::new(0);
        let max_err_64 = h_64
            .spin_values(spin0)
            .iter()
            .zip(c_overlap.spin_values(spin0))
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        let max_f32_diff = h_64
            .spin_values(spin0)
            .iter()
            .zip(h_32.spin_values(spin0))
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);

        eprintln!(
            "C-H constant potential c={c_val} at {cutoff_ry} Ry ({:?}): max|H_grid - c*S|={max_err_64:.3e}, max|F32-F64|={max_f32_diff:.3e}",
            spec.divisions()
        );
        max_errs_f64.push(max_err_64);
        assert!(
            max_f32_diff > 1e-10 && max_f32_diff < 1e-5,
            "expected F32 vs F64 matrix-element difference around 1e-7, got {max_f32_diff:.3e}"
        );
    }

    assert!(
        max_errs_f64[0] < 5e-3 && max_errs_f64[1] < max_errs_f64[0] && max_errs_f64[1] < 5e-4,
        "constant potential error did not converge to c*S: {max_errs_f64:?}"
    );
}

#[test]
fn grid_origin_translation_invariance() {
    // `grid-poisson-xc.md` §7: shifting all atoms and `scf.fixed.grid` by the same vector leaves
    // density values on the grid and grid matrix elements invariant up to rounding error.
    let data = data_dir();
    let h = SpeciesData::from_files(
        "H5.0-s1",
        false,
        &data.join("PAO"),
        &data.join("VPS/H_PBE19.vps"),
    )
    .unwrap();
    let species = vec![h];
    let lattice = [[12.0, 0.5, 0.0], [0.2, 12.0, -0.3], [0.0, 0.4, 12.0]];
    let pos0 = vec![[0.1, 0.2, -0.3], [1.5, 0.9, 0.4]];
    let shift = [0.73, -1.19, 0.41];
    let pos1: Vec<[f64; 3]> = pos0
        .iter()
        .map(|p| [p[0] + shift[0], p[1] + shift[1], p[2] + shift[2]])
        .collect();
    let orig0 = [-5.1, -5.2, -5.3];
    let orig1 = [
        orig0[0] + shift[0],
        orig0[1] + shift[1],
        orig0[2] + shift[2],
    ];

    let s0 = Structure::new(
        lattice,
        pos0,
        vec![SpeciesId::new(0); 2],
        vec![[0.5, 0.5]; 2],
    )
    .unwrap();
    let s1 = Structure::new(
        lattice,
        pos1,
        vec![SpeciesId::new(0); 2],
        vec![[0.5, 0.5]; 2],
    )
    .unwrap();

    let divs = [16, 16, 16];
    let spec0 = Arc::new(GridSpec::from_divisions(&s0, divs, Some(orig0)).unwrap());
    let spec1 = Arc::new(GridSpec::from_divisions(&s1, divs, Some(orig1)).unwrap());
    let gpart = Arc::new(GridPartition::new(divs, 1).unwrap());

    let layout = Arc::new(OrbitalLayout::new(&s0, &species).unwrap());
    let graph0 = Arc::new(PairGraph::from_species(&s0, &species).unwrap());
    let graph1 = Arc::new(PairGraph::from_species(&s1, &species).unwrap());
    assert_eq!(graph0, graph1);
    let atom_part = Arc::new(AtomPartition::new(&s0, &layout, &graph0, 1).unwrap());

    let spheres0 = AtomSpheres::new(
        Arc::clone(&spec0),
        &s0,
        &species,
        Arc::clone(&atom_part),
        0,
        OrbitalPrecision::F64,
    )
    .unwrap();
    let spheres1 = AtomSpheres::new(
        Arc::clone(&spec1),
        &s1,
        &species,
        Arc::clone(&atom_part),
        0,
        OrbitalPrecision::F64,
    )
    .unwrap();
    let plan0 = SpherePlan::build(&SelfComm, Arc::clone(&gpart), &spheres0).unwrap();
    let plan1 = SpherePlan::build(&SelfComm, Arc::clone(&gpart), &spheres1).unwrap();

    let mut rho = BlockMatrix::<f64>::zeros(
        Arc::clone(&graph0),
        Arc::clone(&layout),
        Arc::clone(&atom_part),
        0,
        1,
    )
    .unwrap();
    for li in 0..rho.n_local_pairs() {
        let p = rho.local_pairs()[li];
        let val = if graph0.pair_row(p) == graph0.pair_col(p)
            && graph0.pair_cell(p) == Cell::new([0, 0, 0])
        {
            0.6
        } else {
            0.25
        };
        rho.local_block_mut(Spin::new(0), li)[0] = val;
    }

    let n0 = build_electron_density(&SelfComm, &s0, &species, &spheres0, &plan0, &rho).unwrap();
    let n1 = build_electron_density(&SelfComm, &s1, &species, &spheres1, &plan1, &rho).unwrap();
    let max_dn = n0
        .spin_slice(Spin::new(0))
        .iter()
        .zip(n1.spin_slice(Spin::new(0)))
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f64, f64::max);
    assert!(
        max_dn < 1e-13,
        "translation invariance failed for density: max|dn|={max_dn:.3e}"
    );

    let v_vals = deterministic_random_field(spec0.n_points(), 0xfeed_face_cafe_babe);
    let v0 =
        RealField::from_data(Arc::clone(&spec0), Arc::clone(&gpart), 0, 1, v_vals.clone()).unwrap();
    let v1 = RealField::from_data(Arc::clone(&spec1), gpart, 0, 1, v_vals).unwrap();
    let h0 = build_grid_matrix_elements(
        &SelfComm,
        &s0,
        &species,
        Arc::clone(&graph0),
        Arc::clone(&layout),
        &spheres0,
        &plan0,
        &v0,
    )
    .unwrap();
    let h1 = build_grid_matrix_elements(
        &SelfComm,
        &s1,
        &species,
        Arc::clone(&graph1),
        Arc::clone(&layout),
        &spheres1,
        &plan1,
        &v1,
    )
    .unwrap();
    let max_dh = h0
        .spin_values(Spin::new(0))
        .iter()
        .zip(h1.spin_values(Spin::new(0)))
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f64, f64::max);
    assert!(
        max_dh < 1e-13,
        "translation invariance failed for H_grid: max|dH|={max_dh:.3e}"
    );
}

#[test]
fn fixed_input_methane_charge_convergence_and_adjoint() {
    // Fixed Methane geometry matching `sphaira-twocenter/tests/m0_fixtures.rs` so it runs in
    // public CI without private fixtures.
    const BOHR_TO_ANG: f64 = 0.529_177_249;
    let ang = |x: f64| x / BOHR_TO_ANG;
    let data = data_dir();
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
    let species = vec![c, h];

    let cell_len = ang(10.0);
    let s = Structure::new(
        [
            [cell_len, 0.0, 0.0],
            [0.0, cell_len, 0.0],
            [0.0, 0.0, cell_len],
        ],
        vec![
            [0.0, 0.0, 0.0],
            [ang(-0.889_981), ang(-0.629_312), 0.0],
            [0.0, ang(0.629_312), ang(-0.889_981)],
            [0.0, ang(0.629_312), ang(0.889_981)],
            [ang(0.889_981), ang(-0.629_312), 0.0],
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
    let layout = Arc::new(OrbitalLayout::new(&s, &species).unwrap());
    let graph = Arc::new(PairGraph::from_species(&s, &species).unwrap());
    let part1 = Arc::new(AtomPartition::new(&s, &layout, &graph, 1).unwrap());
    let overlap = compute_exact_overlap(
        &s,
        &species,
        Arc::clone(&graph),
        Arc::clone(&layout),
        Arc::clone(&part1),
    );

    // Construct a Hermitian density matrix normalized so 2 * Tr(ρ S) == 8.0.
    let mut rho = BlockMatrix::<f64>::zeros(
        Arc::clone(&graph),
        Arc::clone(&layout),
        Arc::clone(&part1),
        0,
        1,
    )
    .unwrap();
    for (li, &p) in rho.local_pairs().to_vec().iter().enumerate() {
        let row = graph.pair_row(p);
        let col = graph.pair_col(p);
        let cell = graph.pair_cell(p);
        let (n_i, n_j) = rho.block_shape(p);
        let blk = rho.local_block_mut(Spin::new(0), li);
        if row == col && cell == Cell::new([0, 0, 0]) {
            for a in 0..n_i {
                blk[col_major_index(a, a, n_i)] = 0.5;
            }
        } else {
            for a in 0..n_i {
                for b in 0..n_j {
                    blk[col_major_index(a, b, n_i)] = 0.05;
                }
            }
        }
    }
    let raw_ne = 2.0 * rho.inner_product(&overlap, &SelfComm).unwrap();
    rho.scale_mut(8.0 / raw_ne);
    let exact_ne = 2.0 * rho.inner_product(&overlap, &SelfComm).unwrap();
    assert!((exact_ne - 8.0).abs() < 1e-13);

    let mut charge_errs = Vec::new();
    for &cutoff_ry in &[15.0f64, 80.0] {
        let spec = Arc::new(GridSpec::from_energy_cutoff(&s, cutoff_ry, None).unwrap());
        let gpart = Arc::new(GridPartition::new(spec.divisions(), 1).unwrap());
        let spheres = AtomSpheres::new(
            Arc::clone(&spec),
            &s,
            &species,
            Arc::clone(&part1),
            0,
            OrbitalPrecision::F64,
        )
        .unwrap();
        let plan = SpherePlan::build(&SelfComm, Arc::clone(&gpart), &spheres).unwrap();
        let density =
            build_electron_density(&SelfComm, &s, &species, &spheres, &plan, &rho).unwrap();
        let ne_grid = 2.0 * density.integral(&SelfComm, Spin::new(0)).unwrap();
        let err = (ne_grid - 8.0).abs();
        eprintln!(
            "Fixed Methane at {cutoff_ry} Ry ({:?}): N_e_grid={ne_grid:.12}, |err|={err:.3e}",
            spec.divisions()
        );
        charge_errs.push(err);

        let v_vals = deterministic_random_field(spec.n_points(), 0xdead_beef_0000_0001);
        let pot = RealField::from_data(Arc::clone(&spec), gpart, 0, 1, v_vals).unwrap();
        let h_grid = build_grid_matrix_elements(
            &SelfComm,
            &s,
            &species,
            Arc::clone(&graph),
            Arc::clone(&layout),
            &spheres,
            &plan,
            &pot,
        )
        .unwrap();
        let lhs = rho.inner_product(&h_grid, &SelfComm).unwrap();
        let rhs = spec.voxel_volume() * density.inner_product(&SelfComm, &pot).unwrap();
        let rel_err = (lhs - rhs).abs() / lhs.abs().max(rhs.abs()).max(1e-30);
        assert!(
            rel_err < 1e-12,
            "Methane fixed-input adjoint failed at {cutoff_ry} Ry: rel_err={rel_err:.3e}"
        );
    }
    assert!(
        charge_errs[1] < charge_errs[0] && charge_errs[1] < 1e-3,
        "Methane fixed-input charge did not converge: {charge_errs:?}"
    );
}

// ================================================================================================
// Private M0 `.scfout` fixture tests (skipped in public CI when `SPHAIRA_FIXTURES_DIR` is unset)
// ================================================================================================

struct ScfOut {
    n_atoms: usize,
    spin_p: usize,
    atom_n_orbitals: Vec<usize>,
    lattice: [[f64; 3]; 3],
    positions: Vec<[f64; 3]>,
    overlap: HashMap<(AtomId, AtomId, Cell), Vec<f64>>,
    dm_spin0: HashMap<(AtomId, AtomId, Cell), Vec<f64>>,
    n_valence_electrons: f64,
}

struct Cursor<'a> {
    bytes: &'a [u8],
    pos: usize,
    swap: bool,
}

impl<'a> Cursor<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self {
            bytes,
            pos: 0,
            swap: false,
        }
    }

    fn read_i32(&mut self) -> i32 {
        let b: [u8; 4] = self.bytes[self.pos..self.pos + 4]
            .try_into()
            .expect("unexpected EOF reading i32");
        self.pos += 4;
        if self.swap {
            i32::from_be_bytes(b)
        } else {
            i32::from_le_bytes(b)
        }
    }

    fn read_f64(&mut self) -> f64 {
        let b: [u8; 8] = self.bytes[self.pos..self.pos + 8]
            .try_into()
            .expect("unexpected EOF reading f64");
        self.pos += 8;
        if self.swap {
            f64::from_be_bytes(b)
        } else {
            f64::from_le_bytes(b)
        }
    }

    fn skip_f64(&mut self, count: usize) {
        self.pos += 8 * count;
        assert!(self.pos <= self.bytes.len(), "unexpected EOF skipping f64");
    }
}

fn read_scfout(path: &Path) -> ScfOut {
    let bytes = std::fs::read(path)
        .unwrap_or_else(|e| panic!("failed to read scfout {}: {e}", path.display()));
    let mut cur = Cursor::new(&bytes);

    let raw_n_atom = cur.read_i32();
    let raw_sv = cur.read_i32();
    if !(0..=15).contains(&raw_sv) {
        cur.swap = true;
        cur.pos = 0;
        let _ = cur.read_i32();
        let sv2 = cur.read_i32();
        assert!((0..=15).contains(&sv2));
    }
    let n_atoms = if cur.swap {
        raw_n_atom.swap_bytes() as usize
    } else {
        raw_n_atom as usize
    };
    let sv = if cur.swap {
        raw_sv.swap_bytes()
    } else {
        raw_sv
    };
    let spin_p = (sv % 4) as usize;
    let version = sv / 4;
    assert_eq!(version, 3, "expected scfout version 3, got {version}");
    let _ = (cur.read_i32(), cur.read_i32(), cur.read_i32());
    let n_cell = cur.read_i32() as usize;
    let p_max = cur.read_i32() as usize;
    cur.skip_f64(4 * (n_cell + 1));

    let mut cell_coords = Vec::with_capacity(n_cell + 1);
    for _ in 0..=n_cell {
        let _pad = cur.read_i32();
        let n1 = cur.read_i32();
        let n2 = cur.read_i32();
        let n3 = cur.read_i32();
        cell_coords.push(Cell::new([n1, n2, n3]));
    }
    let atom_n_orbitals: Vec<usize> = (0..n_atoms).map(|_| cur.read_i32() as usize).collect();
    let fnan: Vec<usize> = (0..n_atoms).map(|_| cur.read_i32() as usize).collect();
    let mut natn: Vec<Vec<AtomId>> = Vec::with_capacity(n_atoms);
    for &n_nb in &fnan {
        let mut row = Vec::with_capacity(n_nb + 1);
        for _ in 0..=n_nb {
            let j_1based = cur.read_i32();
            row.push(AtomId::new((j_1based - 1) as usize));
        }
        natn.push(row);
    }
    let mut ncn: Vec<Vec<Cell>> = Vec::with_capacity(n_atoms);
    for &n_nb in &fnan {
        let mut row = Vec::with_capacity(n_nb + 1);
        for _ in 0..=n_nb {
            let r_idx = cur.read_i32() as usize;
            row.push(cell_coords[r_idx]);
        }
        ncn.push(row);
    }

    let mut lattice = [[0.0f64; 3]; 3];
    for vec in &mut lattice {
        let _pad = cur.read_f64();
        vec[0] = cur.read_f64();
        vec[1] = cur.read_f64();
        vec[2] = cur.read_f64();
    }
    cur.skip_f64(12);
    let mut positions = Vec::with_capacity(n_atoms);
    for _ in 0..n_atoms {
        let _pad = cur.read_f64();
        positions.push([cur.read_f64(), cur.read_f64(), cur.read_f64()]);
    }

    let total_block_elems: usize = (0..n_atoms)
        .map(|i| {
            let ni = atom_n_orbitals[i];
            natn[i]
                .iter()
                .map(|j| ni * atom_n_orbitals[j.index()])
                .sum::<usize>()
        })
        .sum();

    let read_block_matrix = |cur: &mut Cursor<'_>| -> HashMap<(AtomId, AtomId, Cell), Vec<f64>> {
        let mut map = HashMap::new();
        for i in 0..n_atoms {
            let ni = atom_n_orbitals[i];
            for (&j, &cell) in natn[i].iter().zip(&ncn[i]) {
                let nj = atom_n_orbitals[j.index()];
                let mut col_major = vec![0.0; ni * nj];
                for a in 0..ni {
                    for b in 0..nj {
                        col_major[col_major_index(a, b, ni)] = cur.read_f64();
                    }
                }
                let prev = map.insert((AtomId::new(i), j, cell), col_major);
                assert!(prev.is_none());
            }
        }
        map
    };

    cur.skip_f64((spin_p + 1) * total_block_elems);
    if spin_p == 3 {
        cur.skip_f64(3 * total_block_elems);
    }
    let overlap = read_block_matrix(&mut cur);
    cur.skip_f64(3 * p_max * total_block_elems);
    cur.skip_f64(3 * total_block_elems);
    let mut dm_spin0 = HashMap::new();
    for s in 0..=spin_p {
        let m = read_block_matrix(&mut cur);
        if s == 0 {
            dm_spin0 = m;
        }
    }
    cur.skip_f64(2 * total_block_elems);
    let _solver = cur.read_i32();
    let mut item20 = [0.0f64; 10];
    for v in &mut item20 {
        *v = cur.read_f64();
    }

    ScfOut {
        n_atoms,
        spin_p,
        atom_n_orbitals,
        lattice,
        positions,
        overlap,
        dm_spin0,
        n_valence_electrons: item20[8],
    }
}

fn block_matrix_from_scfout_map(
    map: &HashMap<(AtomId, AtomId, Cell), Vec<f64>>,
    graph: Arc<PairGraph>,
    layout: Arc<OrbitalLayout>,
    part: Arc<AtomPartition>,
    rank: usize,
) -> BlockMatrix<f64> {
    assert_eq!(graph.n_pairs(), map.len());
    let mut mat = BlockMatrix::<f64>::zeros(Arc::clone(&graph), layout, part, rank, 1).unwrap();
    for li in 0..mat.n_local_pairs() {
        let p = mat.local_pairs()[li];
        let key = (graph.pair_row(p), graph.pair_col(p), graph.pair_cell(p));
        let src = &map[&key];
        mat.local_block_mut(Spin::new(0), li).copy_from_slice(src);
    }
    mat
}

/// Fixture gate for `S(R)` (`shinaoka/sphaira-fixtures` `#2/README.md`, tolerance table).
const OVERLAP_GATE: f64 = 1e-7;

/// Largest of the absolute residuals `residuals`, or `0.0` if there are none.
///
/// `f64::max` ignores a `NaN` operand, so a plain fold would let a `NaN` residual pass a gate.
///
/// # Panics
///
/// If any residual is `NaN` or infinite.
fn max_finite_residual(residuals: impl IntoIterator<Item = f64>) -> f64 {
    residuals.into_iter().fold(0.0f64, |max, r| {
        assert!(r.is_finite(), "non-finite residual: {r}");
        max.max(r)
    })
}

#[test]
fn max_finite_residual_returns_the_largest_residual() {
    assert_eq!(max_finite_residual([1e-9, 3e-8, 2e-8]), 3e-8);
}

#[test]
#[should_panic(expected = "non-finite residual")]
fn max_finite_residual_rejects_nan_among_finite_residuals() {
    max_finite_residual([1e-9, f64::NAN, 2e-8]);
}

#[test]
#[should_panic(expected = "non-finite residual")]
fn max_finite_residual_rejects_all_nan_residuals() {
    max_finite_residual([f64::NAN; 3]);
}

#[test]
#[should_panic(expected = "non-finite residual")]
fn max_finite_residual_rejects_infinity() {
    max_finite_residual([f64::INFINITY]);
}

/// Refinement of the fixture grid, per axis, on which `H_grid[V=1]` is compared with `S`.
///
/// On the fixture grid the quadrature error alone exceeds [`OVERLAP_GATE`] (1.5e-6 to 2.8e-5).
/// Measured `max|H_grid[1] - S_ref|` at refinement 1, 2, 3, 4, 5:
///
/// * H2: 1.5e-6, 2.7e-8, 2.2e-8, 2.1e-8, 1.9e-8
/// * Methane: 9.5e-6, 4.3e-7, 1.3e-7, 5.7e-8, 5.7e-8
/// * Ndia2: 2.8e-5, 1.8e-6, 3.7e-7, 4.6e-8, 1.9e-8
///
/// 4 is the smallest of these factors at which all three systems meet the gate.
const OVERLAP_REFINEMENT: usize = 4;

#[allow(clippy::too_many_arguments)]
fn verify_fixture_system(
    name: &str,
    scf: &ScfOut,
    species: &[SpeciesData],
    species_ids: Vec<SpeciesId>,
    init_electrons: Vec<[f64; 2]>,
    cutoff_ry: f64,
    expected_divs: [usize; 3],
    expected_origin: [f64; 3],
    expected_sphere_counts: &[usize],
    run_simcomm: bool,
) {
    assert_eq!(scf.spin_p, 0);
    let structure = Structure::new(
        scf.lattice,
        scf.positions.clone(),
        species_ids,
        init_electrons,
    )
    .unwrap();
    let layout = Arc::new(OrbitalLayout::new(&structure, species).unwrap());
    assert_eq!(layout.counts(), scf.atom_n_orbitals.as_slice());
    let graph = Arc::new(PairGraph::from_species(&structure, species).unwrap());
    let atom_part = Arc::new(AtomPartition::new(&structure, &layout, &graph, 1).unwrap());

    let spec = Arc::new(GridSpec::from_energy_cutoff(&structure, cutoff_ry, None).unwrap());
    assert_eq!(
        spec.divisions(),
        expected_divs,
        "{name}: divisions mismatch"
    );
    for (d, &exp_o) in expected_origin.iter().enumerate() {
        assert!(
            (spec.origin()[d] - exp_o).abs() < 1e-10,
            "{name}: origin[{d}]={} expected {exp_o}",
            spec.origin()[d],
        );
    }

    let dm = block_matrix_from_scfout_map(
        &scf.dm_spin0,
        Arc::clone(&graph),
        Arc::clone(&layout),
        Arc::clone(&atom_part),
        0,
    );
    let s_ref = block_matrix_from_scfout_map(
        &scf.overlap,
        Arc::clone(&graph),
        Arc::clone(&layout),
        Arc::clone(&atom_part),
        0,
    );
    let ne_dm_s = 2.0 * dm.inner_product(&s_ref, &SelfComm).unwrap();
    assert!(
        (ne_dm_s - scf.n_valence_electrons).abs() < 1e-10,
        "{name}: 2 Tr(DM*S)={ne_dm_s} vs N_e={}",
        scf.n_valence_electrons
    );

    let gpart = Arc::new(GridPartition::new(spec.divisions(), 1).unwrap());
    let v_rand_vec = deterministic_random_field(spec.n_points(), 0x51a9_0000_2929_0001);
    let v_rand = RealField::from_data(
        Arc::clone(&spec),
        Arc::clone(&gpart),
        0,
        1,
        v_rand_vec.clone(),
    )
    .unwrap();
    let c_val = 1.0f64;
    let mut v_const = RealField::zeros(Arc::clone(&spec), Arc::clone(&gpart), 0, 1).unwrap();
    v_const.spin_slice_mut(Spin::new(0)).fill(c_val);

    // Same origin and lattice as the fixture grid, `OVERLAP_REFINEMENT` times the divisions.
    let fine_spec = Arc::new(
        GridSpec::from_divisions(
            &structure,
            expected_divs.map(|n| n * OVERLAP_REFINEMENT),
            Some(expected_origin),
        )
        .unwrap(),
    );
    let fine_gpart = Arc::new(GridPartition::new(fine_spec.divisions(), 1).unwrap());
    let mut fine_one =
        RealField::zeros(Arc::clone(&fine_spec), Arc::clone(&fine_gpart), 0, 1).unwrap();
    fine_one.spin_slice_mut(Spin::new(0)).fill(c_val);

    let mut ne_by_prec = [0.0f64; 2];
    let mut h_const_by_prec = Vec::new();
    for (p_idx, precision) in [OrbitalPrecision::F64, OrbitalPrecision::F32]
        .into_iter()
        .enumerate()
    {
        let spheres = AtomSpheres::new(
            Arc::clone(&spec),
            &structure,
            species,
            Arc::clone(&atom_part),
            0,
            precision,
        )
        .unwrap();
        let actual_counts: Vec<usize> = (0..spheres.n_local_atoms())
            .map(|li| spheres.atom_range(li).len())
            .collect();
        assert_eq!(
            actual_counts.as_slice(),
            expected_sphere_counts,
            "{name}: AtomSpheres point counts differ from reference stdout"
        );
        let plan = SpherePlan::build(&SelfComm, Arc::clone(&gpart), &spheres).unwrap();

        let density =
            build_electron_density(&SelfComm, &structure, species, &spheres, &plan, &dm).unwrap();
        let ne_grid = 2.0 * density.integral(&SelfComm, Spin::new(0)).unwrap();
        let ne_err = ne_grid - scf.n_valence_electrons;
        let min_n = density
            .spin_slice(Spin::new(0))
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min);
        ne_by_prec[p_idx] = ne_grid;

        let h_const = build_grid_matrix_elements(
            &SelfComm,
            &structure,
            species,
            Arc::clone(&graph),
            Arc::clone(&layout),
            &spheres,
            &plan,
            &v_const,
        )
        .unwrap();
        let max_s_grid_err = max_finite_residual(
            h_const
                .spin_values(Spin::new(0))
                .iter()
                .zip(s_ref.spin_values(Spin::new(0)))
                .map(|(a, b)| (a - c_val * b).abs()),
        );
        let trace_c_s = 2.0 * dm.inner_product(&h_const, &SelfComm).unwrap();

        let fine_spheres = AtomSpheres::new(
            Arc::clone(&fine_spec),
            &structure,
            species,
            Arc::clone(&atom_part),
            0,
            precision,
        )
        .unwrap();
        let fine_plan =
            SpherePlan::build(&SelfComm, Arc::clone(&fine_gpart), &fine_spheres).unwrap();
        let h_fine = build_grid_matrix_elements(
            &SelfComm,
            &structure,
            species,
            Arc::clone(&graph),
            Arc::clone(&layout),
            &fine_spheres,
            &fine_plan,
            &fine_one,
        )
        .unwrap();
        let fine_s_err = max_finite_residual(
            h_fine
                .spin_values(Spin::new(0))
                .iter()
                .zip(s_ref.spin_values(Spin::new(0)))
                .map(|(a, b)| (a - c_val * b).abs()),
        );
        eprintln!(
            "{name} [{precision:?}] const V=1, divs={:?}: max|H_grid - S_ref|={fine_s_err:.3e} (gate {OVERLAP_GATE:.0e})",
            fine_spec.divisions()
        );

        let h_rand = build_grid_matrix_elements(
            &SelfComm,
            &structure,
            species,
            Arc::clone(&graph),
            Arc::clone(&layout),
            &spheres,
            &plan,
            &v_rand,
        )
        .unwrap();
        let herm = h_rand.hermiticity_report(&SelfComm).unwrap();
        let lhs = dm.inner_product(&h_rand, &SelfComm).unwrap();
        let rhs = spec.voxel_volume() * density.inner_product(&SelfComm, &v_rand).unwrap();
        let adjoint_rel = (lhs - rhs).abs() / lhs.abs().max(rhs.abs()).max(1e-30);

        eprintln!(
            "{name} [{precision:?}] divs={:?} ({cutoff_ry} Ry): N_e_grid={ne_grid:.12} (ref {:.12}, diff={ne_err:+.3e}, rel={:+.3e}), min_n={min_n:+.3e}",
            spec.divisions(),
            scf.n_valence_electrons,
            ne_err / scf.n_valence_electrons
        );
        eprintln!(
            "{name} [{precision:?}] const V=1: max|H_grid - S_ref|={max_s_grid_err:.3e}, 2*Tr(DM*H_const)-N_e={:+.3e}; rand V: herm={:.3e}, adjoint_rel={adjoint_rel:.3e}",
            trace_c_s - scf.n_valence_electrons,
            herm.max_abs_error
        );

        assert!(
            ne_err.abs() < 5e-3,
            "{name} [{precision:?}]: |N_e_grid - N_e| = {:.3e}",
            ne_err.abs()
        );
        assert!(
            fine_s_err < OVERLAP_GATE,
            "{name} [{precision:?}]: max|H_grid(1) - S_ref| = {fine_s_err:.3e} on the refined grid"
        );
        assert!(
            herm.max_abs_error < 1e-13,
            "{name} [{precision:?}]: H_grid Hermiticity error = {:.3e}",
            herm.max_abs_error
        );
        assert!(
            adjoint_rel < 1e-12,
            "{name} [{precision:?}]: adjoint rel_err = {adjoint_rel:.3e}"
        );
        h_const_by_prec.push(h_const);
    }

    let f32_vs_f64_ne = (ne_by_prec[1] - ne_by_prec[0]).abs();
    let f32_vs_f64_h = h_const_by_prec[0]
        .spin_values(Spin::new(0))
        .iter()
        .zip(h_const_by_prec[1].spin_values(Spin::new(0)))
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f64, f64::max);
    eprintln!("{name} F32 vs F64: |dN_e|={f32_vs_f64_ne:.3e}, max|dH_const|={f32_vs_f64_h:.3e}");

    if run_simcomm {
        let run_p = |p_ranks: usize| -> (Vec<f64>, Vec<f64>) {
            let res = SimComm::run(p_ranks, |comm| {
                let rank = comm.rank();
                let ap =
                    Arc::new(AtomPartition::new(&structure, &layout, &graph, p_ranks).unwrap());
                let gp = Arc::new(GridPartition::new(spec.divisions(), p_ranks).unwrap());
                let spheres = AtomSpheres::new(
                    Arc::clone(&spec),
                    &structure,
                    species,
                    Arc::clone(&ap),
                    rank,
                    OrbitalPrecision::F64,
                )
                .unwrap();
                let plan = SpherePlan::build(comm, Arc::clone(&gp), &spheres).unwrap();
                let dm_p = block_matrix_from_scfout_map(
                    &scf.dm_spin0,
                    Arc::clone(&graph),
                    Arc::clone(&layout),
                    Arc::clone(&ap),
                    rank,
                );
                let v_p = RealField::scatter_from_full(
                    Arc::clone(&spec),
                    gp,
                    rank,
                    &[v_rand_vec.as_slice()],
                )
                .unwrap();
                let n_p = build_electron_density(comm, &structure, species, &spheres, &plan, &dm_p)
                    .unwrap();
                let h_p = build_grid_matrix_elements(
                    comm,
                    &structure,
                    species,
                    Arc::clone(&graph),
                    Arc::clone(&layout),
                    &spheres,
                    &plan,
                    &v_p,
                )
                .unwrap();
                let n_full = n_p.gather_full(comm, Spin::new(0)).unwrap();
                let h_sparse = h_p.export_sparse(comm).unwrap();
                (n_full, h_sparse.spin_values(Spin::new(0)).to_vec())
            });
            res.into_iter().next().unwrap()
        };

        let (n_p1, h_p1) = run_p(1);
        for &p_ranks in &[2usize, 3, 5] {
            let (n_p, h_p) = run_p(p_ranks);
            let (n_p_rep, h_p_rep) = run_p(p_ranks);
            assert_eq!(
                n_p, n_p_rep,
                "{name} P={p_ranks}: density not bitwise repeatable"
            );
            assert_eq!(
                h_p, h_p_rep,
                "{name} P={p_ranks}: H_grid not bitwise repeatable"
            );
            let max_dn = n_p1
                .iter()
                .zip(&n_p)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f64, f64::max);
            let max_dh = h_p1
                .iter()
                .zip(&h_p)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f64, f64::max);
            eprintln!(
                "{name} SimComm P={p_ranks} vs P=1: max|dn|={max_dn:.3e}, max|dH|={max_dh:.3e}"
            );
            assert!(max_dn < 1e-13, "{name} P={p_ranks}: max|dn|={max_dn:.3e}");
            assert!(max_dh < 1e-13, "{name} P={p_ranks}: max|dH|={max_dh:.3e}");
        }
    }
}

#[test]
fn fixture_h2_density_and_matrix_elements() {
    let Some(root) = fixtures_root() else {
        eprintln!("skipping fixture_h2_density_and_matrix_elements (sphaira-fixtures not present)");
        return;
    };
    let scf = read_scfout(&root.join("#2/H2/H2.scfout"));
    assert_eq!(scf.n_atoms, 2);
    let data = data_dir();
    let h = SpeciesData::from_files(
        "H5.0-s1",
        false,
        &data.join("PAO"),
        &data.join("VPS/H_PBE19.vps"),
    )
    .unwrap();
    verify_fixture_system(
        "H2",
        &scf,
        &[h],
        vec![SpeciesId::new(0), SpeciesId::new(0)],
        vec![[0.5, 0.5], [0.5, 0.5]],
        100.0,
        [60, 60, 60],
        [-8.913_207_579_464, -9.007_693_878_893, -9.763_584_274_324],
        &[16_748, 16_748],
        false,
    );
}

#[test]
fn fixture_methane_density_and_matrix_elements() {
    let Some(root) = fixtures_root() else {
        eprintln!(
            "skipping fixture_methane_density_and_matrix_elements (sphaira-fixtures not present)"
        );
        return;
    };
    let scf = read_scfout(&root.join("#2/Methane/Methane.scfout"));
    assert_eq!(scf.n_atoms, 5);
    let data = data_dir();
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
    verify_fixture_system(
        "Methane",
        &scf,
        &[c, h],
        vec![
            SpeciesId::new(0),
            SpeciesId::new(1),
            SpeciesId::new(1),
            SpeciesId::new(1),
            SpeciesId::new(1),
        ],
        vec![[2.0, 2.0], [0.5, 0.5], [0.5, 0.5], [0.5, 0.5], [0.5, 0.5]],
        120.0,
        [64, 64, 64],
        [-9.300_995_100_037, -9.300_995_100_037, -9.300_995_100_037],
        &[20_336, 20_346, 20_346, 20_346, 20_346],
        false,
    );
}

#[test]
fn fixture_ndia2_density_and_matrix_elements() {
    let Some(root) = fixtures_root() else {
        eprintln!(
            "skipping fixture_ndia2_density_and_matrix_elements (sphaira-fixtures not present)"
        );
        return;
    };
    let scf = read_scfout(&root.join("#2/Ndia2/Ndia2.scfout"));
    assert_eq!(scf.n_atoms, 2);
    let data = data_dir();
    let basis = BasisSpec::parse("C5.0-s1p1", false).unwrap();
    let pao = PaoFile::read(data.join("PAO/C5.0.pao")).unwrap();
    // Only PAO basis functions are touched by density and grid matrix elements; C_PBE19.vps
    // satisfies SpeciesData construction (matching `sphaira-twocenter/tests/m0_fixtures.rs`).
    let vps_placeholder = VpsFile::read(data.join("VPS/C_PBE19.vps")).unwrap();
    let c = SpeciesData::new(basis, pao, vps_placeholder).unwrap();
    verify_fixture_system(
        "Ndia2",
        &scf,
        &[c],
        vec![SpeciesId::new(0), SpeciesId::new(0)],
        vec![[2.0, 2.0], [2.0, 2.0]],
        100.0,
        [12, 12, 12],
        [-2.147_988_540_351, -2.261_372_099_666, -2.233_026_209_837],
        &[11_914, 11_914],
        true,
    );
}
