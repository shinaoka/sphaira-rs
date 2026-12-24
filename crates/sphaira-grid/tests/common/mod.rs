//! Helpers shared by the private-fixture integration tests: fixture discovery and the
//! reference `.scfout` reader.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use sphaira_blocks::{BlockMatrix, col_major_index};
use sphaira_comm::{AtomId, Cell, Spin};
use sphaira_structure::{AtomPartition, OrbitalLayout, PairGraph};

pub fn data_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/DFT_DATA19")
}

pub fn fixtures_root() -> Option<PathBuf> {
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
    None
}

pub type BlockMap = HashMap<(AtomId, AtomId, Cell), Vec<f64>>;

pub struct ScfOut {
    pub n_atoms: usize,
    pub spin_p: usize,
    pub atom_n_orbitals: Vec<usize>,
    pub lattice: [[f64; 3]; 3],
    pub positions: Vec<[f64; 3]>,
    pub overlap: BlockMap,
    pub dm_spin0: BlockMap,
    // INVARIANT: shared helper module; `density_and_matrix_elements` only reads `dm_spin0`.
    #[allow(dead_code)]
    pub dm_spin1: Option<BlockMap>,
    pub n_valence_electrons: f64,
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

pub fn read_scfout(path: &Path) -> ScfOut {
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
    let mut dm_spin1 = None;
    for s in 0..=spin_p {
        let m = read_block_matrix(&mut cur);
        if s == 0 {
            dm_spin0 = m;
        } else if s == 1 {
            dm_spin1 = Some(m);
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
        dm_spin1,
        n_valence_electrons: item20[8],
    }
}

// INVARIANT: shared helper module; `density_and_matrix_elements` only calls the single-spin wrapper.
#[allow(dead_code)]
pub fn block_matrix_from_scfout_maps(
    maps: &[&BlockMap],
    graph: Arc<PairGraph>,
    layout: Arc<OrbitalLayout>,
    part: Arc<AtomPartition>,
    rank: usize,
) -> BlockMatrix<f64> {
    let mut mat =
        BlockMatrix::<f64>::zeros(Arc::clone(&graph), layout, part, rank, maps.len()).unwrap();
    for (s, map) in maps.iter().enumerate() {
        assert_eq!(graph.n_pairs(), map.len());
        for li in 0..mat.n_local_pairs() {
            let p = mat.local_pairs()[li];
            let key = (graph.pair_row(p), graph.pair_col(p), graph.pair_cell(p));
            let src = &map[&key];
            mat.local_block_mut(Spin::new(s), li).copy_from_slice(src);
        }
    }
    mat
}

pub fn block_matrix_from_scfout_map(
    map: &BlockMap,
    graph: Arc<PairGraph>,
    layout: Arc<OrbitalLayout>,
    part: Arc<AtomPartition>,
    rank: usize,
) -> BlockMatrix<f64> {
    block_matrix_from_scfout_maps(&[map], graph, layout, part, rank)
}
