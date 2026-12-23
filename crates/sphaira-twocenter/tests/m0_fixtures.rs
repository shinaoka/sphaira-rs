//! M0 fixture comparison tests against `shinaoka/sphaira-fixtures` (`#2`, commit `0907bd2`).
//!
//! Reads OpenMX `.scfout` v3 files (`analysis.md` §1.2) and compares:
//! * Overlap matrix `S(R)` element-by-element against `.scfout` for `H2`, `Methane`, and `Ndia2`.
//! * Energy traces `Ukin = 2 Tr[DM * T]`, `Unl = 2 Tr[DM * V_NL]`, `Una = 2 Tr[DM * V_NA]`,
//!   their sum `2 Tr[DM * H0]`, `Ucore` and `UH0` against `.out` for `H2`, `Methane` and `Ndia2`.
//!
//! Tolerances are `1e-7` Ha, except `UH0` of `Ndia2` (`5e-7` Ha, `neutral-atom.md` §1.5).
//!
//! Locates fixtures via `SPHAIRA_FIXTURES_DIR` if set, otherwise the sibling checkout
//! `../../../sphaira-fixtures` relative to `CARGO_MANIFEST_DIR`. The fixtures repository is
//! private: without it the fixture tests print that they are skipped, and with
//! `SPHAIRA_REQUIRE_FIXTURES=1` missing data is a failure.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use sphaira_atomdata::{GlobalTables, SpeciesData};
use sphaira_blocks::{BlockMatrix, col_major_index};
use sphaira_comm::{AtomId, Cell, SelfComm, SpeciesId, Spin};
use sphaira_structure::{AtomPartition, FrozenSettings, OrbitalLayout, PairGraph, Structure};
use sphaira_twocenter::{
    TwoCenterTables, compute_h0, compute_pair_energy, compute_screening_factors,
};

/// Parsed subset of an OpenMX `.scfout` v3 binary file (`analysis.md` §1.2).
struct ScfOut {
    n_atoms: usize,
    spin_p: usize,
    atom_n_orbitals: Vec<usize>,
    lattice: [[f64; 3]; 3],
    positions: Vec<[f64; 3]>,
    /// Map `(row_atom, col_atom, cell)` -> column-major `n_I x n_J` block.
    overlap: HashMap<(AtomId, AtomId, Cell), Vec<f64>>,
    /// Map `(row_atom, col_atom, cell)` -> column-major `n_I x n_J` block (spin 0).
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

    // Item 1: N_atom, s + 4*v, three NEGF counts, N_cell.
    let raw_n_atom = cur.read_i32();
    let raw_sv = cur.read_i32();
    if !(0..=15).contains(&raw_sv) {
        cur.swap = true;
        cur.pos = 0;
        let _ = cur.read_i32();
        let sv2 = cur.read_i32();
        assert!(
            (0..=15).contains(&sv2),
            "invalid scfout header spin/version {sv2}"
        );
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
    let _negf1 = cur.read_i32();
    let _negf2 = cur.read_i32();
    let _negf3 = cur.read_i32();
    let n_cell = cur.read_i32() as usize;

    // Item 2: p_max (maximum order of position operator).
    let p_max = cur.read_i32() as usize;

    // Item 3: Cartesian translation vectors of periodic images: 4 * (N_cell + 1) doubles.
    cur.skip_f64(4 * (n_cell + 1));

    // Item 4: Integer coordinates of periodic images: 4 * (N_cell + 1) ints, (_, n1, n2, n3).
    let mut cell_coords = Vec::with_capacity(n_cell + 1);
    for _ in 0..=n_cell {
        let _pad = cur.read_i32();
        let n1 = cur.read_i32();
        let n2 = cur.read_i32();
        let n3 = cur.read_i32();
        cell_coords.push(Cell::new([n1, n2, n3]));
    }

    // Item 5: n_orb(I).
    let atom_n_orbitals: Vec<usize> = (0..n_atoms).map(|_| cur.read_i32() as usize).collect();

    // Item 6: n_I (number of neighbors excluding self).
    let fnan: Vec<usize> = (0..n_atoms).map(|_| cur.read_i32() as usize).collect();

    // Item 7: neighbor atom indices (1-based), n_I + 1 per atom.
    let mut natn: Vec<Vec<AtomId>> = Vec::with_capacity(n_atoms);
    for &n_nb in &fnan {
        let mut row = Vec::with_capacity(n_nb + 1);
        for _ in 0..=n_nb {
            let j_1based = cur.read_i32();
            assert!(j_1based >= 1 && (j_1based as usize) <= n_atoms);
            row.push(AtomId::new((j_1based - 1) as usize));
        }
        natn.push(row);
    }

    // Item 8: periodic image index r of neighbor atoms.
    let mut ncn: Vec<Vec<Cell>> = Vec::with_capacity(n_atoms);
    for &n_nb in &fnan {
        let mut row = Vec::with_capacity(n_nb + 1);
        for _ in 0..=n_nb {
            let r_idx = cur.read_i32() as usize;
            row.push(cell_coords[r_idx]);
        }
        ncn.push(row);
    }

    // Item 9: lattice vectors a1, a2, a3 (bohr), each (_, x, y, z).
    let mut lattice = [[0.0f64; 3]; 3];
    for vec in &mut lattice {
        let _pad = cur.read_f64();
        vec[0] = cur.read_f64();
        vec[1] = cur.read_f64();
        vec[2] = cur.read_f64();
    }

    // Item 10: reciprocal lattice vectors (12 doubles).
    cur.skip_f64(12);

    // Item 11: atomic positions (Cartesian, bohr), (_, x, y, z) per atom.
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
            for (h, (&j, &cell)) in natn[i].iter().zip(&ncn[i]).enumerate() {
                let _ = h;
                let nj = atom_n_orbitals[j.index()];
                // scfout stores row-major (row = orbital of I, col = orbital of J).
                // Convert to column-major to match BlockMatrix.
                let mut col_major = vec![0.0; ni * nj];
                for a in 0..ni {
                    for b in 0..nj {
                        col_major[col_major_index(a, b, ni)] = cur.read_f64();
                    }
                }
                let prev = map.insert((AtomId::new(i), j, cell), col_major);
                assert!(
                    prev.is_none(),
                    "duplicate pair ({i}, {}, {:?}) in scfout",
                    j.index(),
                    cell
                );
            }
        }
        map
    };

    // Item 12: H for spin = 0..=spin_p (converged total SCF H; skip since M2 computes H0 only).
    cur.skip_f64((spin_p + 1) * total_block_elems);

    // Item 13: imaginary H (only when spin_p == 3).
    if spin_p == 3 {
        cur.skip_f64(3 * total_block_elems);
    }

    // Item 14: Overlap matrix S.
    let overlap = read_block_matrix(&mut cur);

    // Item 15: Position operator D^d, 3 * p_max block matrices.
    cur.skip_f64(3 * p_max * total_block_elems);

    // Item 16: Derivative operator \nabla^d, 3 block matrices.
    cur.skip_f64(3 * total_block_elems);

    // Item 17: Density matrix DM for spin = 0..=spin_p.
    let mut dm_spin0 = HashMap::new();
    for s in 0..=spin_p {
        let m = read_block_matrix(&mut cur);
        if s == 0 {
            dm_spin0 = m;
        }
    }

    // Item 18: 2 imaginary DM block matrices (always written).
    cur.skip_f64(2 * total_block_elems);

    // Item 19: solver index.
    let _solver = cur.read_i32();

    // Item 20: 10 doubles (mu, T, 3 core dipole, 3 bg dipole, N_e, total spin).
    let mut item20 = [0.0f64; 10];
    for v in &mut item20 {
        *v = cur.read_f64();
    }
    let n_valence_electrons = item20[8];

    ScfOut {
        n_atoms,
        spin_p,
        atom_n_orbitals,
        lattice,
        positions,
        overlap,
        dm_spin0,
        n_valence_electrons,
    }
}

/// The fixtures checkout, or `None` (after saying so) if it is absent and not required.
///
/// # Panics
///
/// If it is absent and `SPHAIRA_REQUIRE_FIXTURES=1`, or `SPHAIRA_FIXTURES_DIR` does not exist.
fn fixtures_root(test: &str) -> Option<PathBuf> {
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
        return Some(sibling);
    }
    assert!(
        std::env::var("SPHAIRA_REQUIRE_FIXTURES").as_deref() != Ok("1"),
        "SPHAIRA_REQUIRE_FIXTURES=1 but {} does not exist; clone shinaoka/sphaira-fixtures there \
         or set SPHAIRA_FIXTURES_DIR",
        sibling.display()
    );
    eprintln!("SKIPPED {test}: sphaira-fixtures not present, nothing was compared");
    None
}

fn data_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/DFT_DATA19")
}

/// Computes `max |A - B|` over all pairs and elements, verifying identical pair set.
fn compare_block_matrix_to_scfout(
    mat: &BlockMatrix<f64>,
    ref_map: &HashMap<(AtomId, AtomId, Cell), Vec<f64>>,
    label: &str,
) -> (f64, usize) {
    let graph = mat.graph();
    assert_eq!(
        graph.n_pairs(),
        ref_map.len(),
        "{label}: pair count mismatch (sphaira={}, scfout={})",
        graph.n_pairs(),
        ref_map.len()
    );
    let mut max_diff = 0.0f64;
    let mut worst_info = String::new();
    let mut count = 0usize;
    let spin0 = Spin::new(0);
    for local_idx in 0..mat.n_local_pairs() {
        let p = mat.local_pairs()[local_idx];
        let key = (graph.pair_row(p), graph.pair_col(p), graph.pair_cell(p));
        let ref_blk = ref_map
            .get(&key)
            .unwrap_or_else(|| panic!("{label}: pair {key:?} missing from scfout"));
        let blk = mat.local_block(spin0, local_idx);
        assert_eq!(
            blk.len(),
            ref_blk.len(),
            "{label}: block length mismatch for {key:?}"
        );
        for (idx, (&a, &b)) in blk.iter().zip(ref_blk).enumerate() {
            let d = (a - b).abs();
            if d > max_diff {
                max_diff = d;
                worst_info = format!(
                    "pair={key:?} idx={idx} got={a:.12} ref={b:.12} diff={:+.3e}",
                    a - b
                );
            }
            count += 1;
        }
    }
    eprintln!("  {label} worst: {worst_info}");
    (max_diff, count)
}

/// Computes `g_s * Tr[DM * X]` using DM blocks from `.scfout`.
fn trace_with_scfout_dm(
    mat: &BlockMatrix<f64>,
    dm_map: &HashMap<(AtomId, AtomId, Cell), Vec<f64>>,
    g_s: f64,
) -> f64 {
    let graph = mat.graph();
    let spin0 = Spin::new(0);
    let mut sum = 0.0;
    for local_idx in 0..mat.n_local_pairs() {
        let p = mat.local_pairs()[local_idx];
        let key = (graph.pair_row(p), graph.pair_col(p), graph.pair_cell(p));
        let dm_blk = &dm_map[&key];
        let x_blk = mat.local_block(spin0, local_idx);
        for (&d, &x) in dm_blk.iter().zip(x_blk) {
            sum += d * x;
        }
    }
    g_s * sum
}

#[test]
fn m0_fixture_h2_overlap_h0_traces_and_core_energy() {
    let Some(root) = fixtures_root("m0_fixture_h2") else {
        return;
    };
    let scf = read_scfout(&root.join("#2/H2/H2.scfout"));
    assert_eq!(scf.n_atoms, 2);
    assert_eq!(scf.spin_p, 0);
    assert_eq!(scf.atom_n_orbitals, vec![1, 1]);

    let data = data_dir();
    let h = SpeciesData::from_files(
        "H5.0-s1",
        false,
        &data.join("PAO"),
        &data.join("VPS/H_PBE19.vps"),
    )
    .unwrap();
    let species = [h];
    let global = GlobalTables::new(&species);
    let tables = TwoCenterTables::build(&species, &global).unwrap();

    let structure = Structure::new(
        scf.lattice,
        scf.positions.clone(),
        vec![SpeciesId::new(0), SpeciesId::new(0)],
        vec![[0.5, 0.5], [0.5, 0.5]],
    )
    .unwrap();
    let layout = Arc::new(OrbitalLayout::new(&structure, &species).unwrap());
    let graph = Arc::new(PairGraph::from_species(&structure, &species).unwrap());
    let part = Arc::new(AtomPartition::new(&structure, &layout, &graph, 1).unwrap());

    let res = compute_h0(
        &structure,
        Arc::clone(&graph),
        layout,
        Arc::clone(&part),
        0,
        1,
        &tables,
    )
    .unwrap();

    let (max_s_diff, n_elems) = compare_block_matrix_to_scfout(&res.overlap, &scf.overlap, "H2 S");
    let ne_check = trace_with_scfout_dm(&res.overlap, &scf.dm_spin0, 2.0);
    let ukin = trace_with_scfout_dm(&res.kinetic, &scf.dm_spin0, 2.0);
    let unl = trace_with_scfout_dm(&res.v_nl, &scf.dm_spin0, 2.0);
    let una = trace_with_scfout_dm(&res.v_na, &scf.dm_spin0, 2.0);
    let u_h0_tr = trace_with_scfout_dm(&res.h0, &scf.dm_spin0, 2.0);

    let s_ij = compute_screening_factors(&tables.electrostatics).unwrap();
    let frozen = FrozenSettings::new(None, None, species.len(), Some(s_ij)).unwrap();
    let pe = compute_pair_energy(
        &structure,
        &graph,
        &part,
        &tables.electrostatics,
        &frozen,
        &SelfComm,
    )
    .unwrap();

    // Reference values from `#2/H2/H2.out`:
    let ref_ukin = 0.867_294_836_322;
    let ref_unl = 0.153_174_653_961;
    let ref_una = -1.143_874_576_146;
    let ref_ucore = 0.748_369_642_435;
    let ref_uh0 = -1.126_625_449_090;
    let ref_h0_tr = ref_ukin + ref_unl + ref_una;

    eprintln!(
        "H2 ({n_elems} S elems): max|dS|={max_s_diff:.3e}, Ne={ne_check:.12} (ref {:.12})",
        scf.n_valence_electrons
    );
    eprintln!(
        "H2 traces: Ukin={ukin:.12} (ref {ref_ukin:.12}, d={:+.3e})",
        ukin - ref_ukin
    );
    eprintln!(
        "H2 traces: Unl ={unl:.12} (ref {ref_unl:.12}, d={:+.3e})",
        unl - ref_unl
    );
    eprintln!(
        "H2 traces: Una ={una:.12} (ref {ref_una:.12}, d={:+.3e})",
        una - ref_una
    );
    eprintln!(
        "H2 traces: H0  ={u_h0_tr:.12} (ref {ref_h0_tr:.12}, d={:+.3e})",
        u_h0_tr - ref_h0_tr
    );
    eprintln!(
        "H2 pair E: Ucore={:.12} (d={:+.3e}), UH0={:.12} (ref {ref_uh0:.12}, d={:+.3e})",
        pe.u_core,
        pe.u_core - ref_ucore,
        pe.u_h0,
        pe.u_h0 - ref_uh0
    );

    assert!(max_s_diff <= 1e-7, "H2 max|dS| = {max_s_diff:.3e} > 1e-7");
    assert!(
        (ukin - ref_ukin).abs() <= 1e-7,
        "H2 |dUkin| = {:.3e}",
        (ukin - ref_ukin).abs()
    );
    assert!(
        (unl - ref_unl).abs() <= 1e-7,
        "H2 |dUnl| = {:.3e}",
        (unl - ref_unl).abs()
    );
    assert!(
        (pe.u_core - ref_ucore).abs() <= 1e-7,
        "H2 |dUcore| = {:.3e}",
        (pe.u_core - ref_ucore).abs()
    );
    assert!(
        (pe.u_h0 - ref_uh0).abs() <= 1e-7,
        "H2 |dUH0| = {:.3e}",
        (pe.u_h0 - ref_uh0).abs()
    );
    assert!(
        (una - ref_una).abs() <= 1e-7,
        "H2 |dUna| = {:.3e}",
        (una - ref_una).abs()
    );
    assert!(
        (u_h0_tr - ref_h0_tr).abs() <= 1e-7,
        "H2 |dTr(DM*H0)| = {:.3e}",
        (u_h0_tr - ref_h0_tr).abs()
    );
}

#[test]
fn m0_fixture_methane_overlap_h0_traces_and_core_energy() {
    let Some(root) = fixtures_root("m0_fixture_methane") else {
        return;
    };
    let scf = read_scfout(&root.join("#2/Methane/Methane.scfout"));
    assert_eq!(scf.n_atoms, 5);
    assert_eq!(scf.spin_p, 0);
    assert_eq!(scf.atom_n_orbitals, vec![4, 1, 1, 1, 1]);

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
    let species = [c, h];
    let global = GlobalTables::new(&species);
    let tables = TwoCenterTables::build(&species, &global).unwrap();

    let structure = Structure::new(
        scf.lattice,
        scf.positions.clone(),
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
    let layout = Arc::new(OrbitalLayout::new(&structure, &species).unwrap());
    let graph = Arc::new(PairGraph::from_species(&structure, &species).unwrap());
    let part = Arc::new(AtomPartition::new(&structure, &layout, &graph, 1).unwrap());

    let res = compute_h0(
        &structure,
        Arc::clone(&graph),
        layout,
        Arc::clone(&part),
        0,
        1,
        &tables,
    )
    .unwrap();

    let (max_s_diff, n_elems) =
        compare_block_matrix_to_scfout(&res.overlap, &scf.overlap, "Methane S");
    let ne_check = trace_with_scfout_dm(&res.overlap, &scf.dm_spin0, 2.0);
    let ukin = trace_with_scfout_dm(&res.kinetic, &scf.dm_spin0, 2.0);
    let unl = trace_with_scfout_dm(&res.v_nl, &scf.dm_spin0, 2.0);
    let una = trace_with_scfout_dm(&res.v_na, &scf.dm_spin0, 2.0);
    let u_h0_tr = trace_with_scfout_dm(&res.h0, &scf.dm_spin0, 2.0);

    let s_ij = compute_screening_factors(&tables.electrostatics).unwrap();
    let frozen = FrozenSettings::new(None, None, species.len(), Some(s_ij)).unwrap();
    let pe = compute_pair_energy(
        &structure,
        &graph,
        &part,
        &tables.electrostatics,
        &frozen,
        &SelfComm,
    )
    .unwrap();

    // Reference values from `#2/Methane/Methane.out`:
    let ref_ukin = 5.533_759_381_320;
    let ref_unl = -0.134_650_846_423;
    let ref_una = -5.040_606_545_165;
    let ref_ucore = 9.551_521_413_583;
    let ref_uh0 = -14.855_519_969_177;
    let ref_h0_tr = ref_ukin + ref_unl + ref_una;

    eprintln!(
        "Methane ({n_elems} S elems): max|dS|={max_s_diff:.3e}, Ne={ne_check:.12} (ref {:.12})",
        scf.n_valence_electrons
    );
    eprintln!(
        "Methane traces: Ukin={ukin:.12} (ref {ref_ukin:.12}, d={:+.3e})",
        ukin - ref_ukin
    );
    eprintln!(
        "Methane traces: Unl ={unl:.12} (ref {ref_unl:.12}, d={:+.3e})",
        unl - ref_unl
    );
    eprintln!(
        "Methane traces: Una ={una:.12} (ref {ref_una:.12}, d={:+.3e})",
        una - ref_una
    );
    eprintln!(
        "Methane traces: H0  ={u_h0_tr:.12} (ref {ref_h0_tr:.12}, d={:+.3e})",
        u_h0_tr - ref_h0_tr
    );
    eprintln!(
        "Methane pair E: Ucore={:.12} (d={:+.3e}), UH0={:.12} (ref {ref_uh0:.12}, d={:+.3e})",
        pe.u_core,
        pe.u_core - ref_ucore,
        pe.u_h0,
        pe.u_h0 - ref_uh0
    );

    assert!(
        max_s_diff <= 1e-7,
        "Methane max|dS| = {max_s_diff:.3e} > 1e-7"
    );
    assert!(
        (ukin - ref_ukin).abs() <= 1e-7,
        "Methane |dUkin| = {:.3e}",
        (ukin - ref_ukin).abs()
    );
    assert!(
        (unl - ref_unl).abs() <= 1e-7,
        "Methane |dUnl| = {:.3e}",
        (unl - ref_unl).abs()
    );
    assert!(
        (pe.u_core - ref_ucore).abs() <= 1e-7,
        "Methane |dUcore| = {:.3e}",
        (pe.u_core - ref_ucore).abs()
    );
    assert!(
        (pe.u_h0 - ref_uh0).abs() <= 1e-7,
        "Methane |dUH0| = {:.3e}",
        (pe.u_h0 - ref_uh0).abs()
    );
    assert!(
        (una - ref_una).abs() <= 1e-7,
        "Methane |dUna| = {:.3e}",
        (una - ref_una).abs()
    );
    assert!(
        (u_h0_tr - ref_h0_tr).abs() <= 1e-7,
        "Methane |dTr(DM*H0)| = {:.3e}",
        (u_h0_tr - ref_h0_tr).abs()
    );
}

#[test]
fn m0_fixture_ndia2_overlap_h0_traces_and_core_energy() {
    let Some(root) = fixtures_root("m0_fixture_ndia2") else {
        return;
    };
    let scf = read_scfout(&root.join("#2/Ndia2/Ndia2.scfout"));
    assert_eq!(scf.n_atoms, 2);
    assert_eq!(scf.spin_p, 0);
    assert_eq!(scf.atom_n_orbitals, vec![4, 4]);

    // `C_CA19.vps` is part of the fixtures repository, not of `data/DFT_DATA19/`.
    let c = SpeciesData::from_files(
        "C5.0-s1p1",
        false,
        &data_dir().join("PAO"),
        &root.join("DFT_DATA19/VPS/C_CA19.vps"),
    )
    .unwrap();
    let species = [c];
    let global = GlobalTables::new(&species);
    let tables = TwoCenterTables::build(&species, &global).unwrap();

    let structure = Structure::new(
        scf.lattice,
        scf.positions.clone(),
        vec![SpeciesId::new(0), SpeciesId::new(0)],
        vec![[2.0, 2.0], [2.0, 2.0]],
    )
    .unwrap();
    let layout = Arc::new(OrbitalLayout::new(&structure, &species).unwrap());
    let graph = Arc::new(PairGraph::from_species(&structure, &species).unwrap());
    let part = Arc::new(AtomPartition::new(&structure, &layout, &graph, 1).unwrap());

    let res = compute_h0(
        &structure,
        Arc::clone(&graph),
        layout,
        Arc::clone(&part),
        0,
        1,
        &tables,
    )
    .unwrap();

    let (max_s_diff, n_elems) =
        compare_block_matrix_to_scfout(&res.overlap, &scf.overlap, "Ndia2 S");
    let ne_check = trace_with_scfout_dm(&res.overlap, &scf.dm_spin0, 2.0);
    let ukin = trace_with_scfout_dm(&res.kinetic, &scf.dm_spin0, 2.0);
    let unl = trace_with_scfout_dm(&res.v_nl, &scf.dm_spin0, 2.0);
    let una = trace_with_scfout_dm(&res.v_na, &scf.dm_spin0, 2.0);
    let u_h0_tr = trace_with_scfout_dm(&res.h0, &scf.dm_spin0, 2.0);

    let s_ij = compute_screening_factors(&tables.electrostatics).unwrap();
    let frozen = FrozenSettings::new(None, None, species.len(), Some(s_ij)).unwrap();
    let pe = compute_pair_energy(
        &structure,
        &graph,
        &part,
        &tables.electrostatics,
        &frozen,
        &SelfComm,
    )
    .unwrap();

    // Reference values from `#2/Ndia2/Ndia2.out`:
    let ref_ukin = 7.708_091_045_018;
    let ref_unl = -0.788_715_778_916;
    let ref_una = -5.252_376_331_911;
    let ref_ucore = 257.584_823_537_260;
    let ref_uh0 = -267.084_357_403_856;
    let ref_h0_tr = ref_ukin + ref_unl + ref_una;

    eprintln!(
        "Ndia2 ({n_elems} S elems): max|dS|={max_s_diff:.3e}, Ne={ne_check:.12} (ref {:.12})",
        scf.n_valence_electrons
    );
    for (name, got, reference) in [
        ("Ukin ", ukin, ref_ukin),
        ("Unl  ", unl, ref_unl),
        ("Una  ", una, ref_una),
        ("H0   ", u_h0_tr, ref_h0_tr),
        ("Ucore", pe.u_core, ref_ucore),
        ("UH0  ", pe.u_h0, ref_uh0),
    ] {
        eprintln!(
            "Ndia2 {name}={got:.12} (ref {reference:.12}, d={:+.3e})",
            got - reference
        );
    }

    assert!(
        max_s_diff <= 1e-7,
        "Ndia2 max|dS| = {max_s_diff:.3e} > 1e-7"
    );
    for (name, got, reference, tol) in [
        ("Ukin", ukin, ref_ukin, 1e-7),
        ("Unl", unl, ref_unl, 1e-7),
        ("Una", una, ref_una, 1e-7),
        ("Tr(DM*H0)", u_h0_tr, ref_h0_tr, 1e-7),
        ("Ucore", pe.u_core, ref_ucore, 1e-7),
        // `neutral-atom.md` §1.5: 1e-9 of the value, origin not identified.
        ("UH0", pe.u_h0, ref_uh0, 5e-7),
    ] {
        assert!(
            (got - reference).abs() <= tol,
            "Ndia2 |d{name}| = {:.3e} > {tol:e}",
            (got - reference).abs()
        );
    }
}

/// Fixed-input Methane smoke & pair-energy test that always runs even when the private
/// `sphaira-fixtures` checkout is absent (e.g. in public CI).
#[test]
fn fixed_input_methane_h0_and_pair_energy_invariants() {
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
    let species = [c, h];
    let global = GlobalTables::new(&species);
    let tables = TwoCenterTables::build(&species, &global).unwrap();

    let cell_len = ang(10.0);
    let structure = Structure::new(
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
    let layout = Arc::new(OrbitalLayout::new(&structure, &species).unwrap());
    let graph = Arc::new(PairGraph::from_species(&structure, &species).unwrap());
    assert_eq!(graph.n_pairs(), 25);
    let part = Arc::new(AtomPartition::new(&structure, &layout, &graph, 1).unwrap());

    let res = compute_h0(
        &structure,
        Arc::clone(&graph),
        layout,
        Arc::clone(&part),
        0,
        1,
        &tables,
    )
    .unwrap();

    for (name, mat) in [
        ("S", &res.overlap),
        ("T", &res.kinetic),
        ("V_NL", &res.v_nl),
        ("V_NA", &res.v_na),
        ("H0", &res.h0),
    ] {
        mat.check_hermitian(&SelfComm, 1e-12)
            .unwrap_or_else(|e| panic!("Methane {name} Hermiticity check failed: {e}"));
    }

    let spin0 = Spin::new(0);
    for li in 0..res.h0.n_local_pairs() {
        let t = res.kinetic.local_block(spin0, li);
        let nl = res.v_nl.local_block(spin0, li);
        let na = res.v_na.local_block(spin0, li);
        let h0 = res.h0.local_block(spin0, li);
        for k in 0..h0.len() {
            assert!((h0[k] - (t[k] + nl[k] + na[k])).abs() < 1e-14);
        }
    }

    let s_ij = compute_screening_factors(&tables.electrostatics).unwrap();
    let frozen = FrozenSettings::new(None, None, species.len(), Some(s_ij)).unwrap();
    let pe = compute_pair_energy(
        &structure,
        &graph,
        &part,
        &tables.electrostatics,
        &frozen,
        &SelfComm,
    )
    .unwrap();
    assert!((pe.u_core - 9.551_521_413_583).abs() <= 1e-7);
    assert!((pe.u_h0 - (-14.855_519_969_177)).abs() <= 1e-7);
}
