//! M4 fixture comparison (`#5`): one non-self-consistent step from the converged `H(R)`, `S(R)`
//! from the local fixtures reproduces the reference eigenvalues, chemical potential, band
//! energy and density matrix, including the collinear spin channels and per-channel band
//! energies (`#58`).
//!
//! The `.scfout` files hold the **converged** matrices, so the step is compared with the converged
//! output. The energy-weighted density matrix is not in the fixtures and is only checked by its
//! sum rule. These tests are ignored by default. Set `SPHAIRA_FIXTURES_DIR` and run
//! `cargo test -p sphaira-scf --test m4_fixtures -- --ignored --nocapture`.
//! The tests skip if the variable is unset, unless `SPHAIRA_REQUIRE_FIXTURES=1` is set.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use num_complex::Complex;
use sphaira_atomdata::{BasisSpec, PaoFile, SpeciesData, VpsFile};
use sphaira_blocks::{BlockMatrix, GatheredBlocks, col_major_index};
use sphaira_comm::{AtomId, Cell, Comm, PairId, SelfComm, SpeciesId, Spin};
use sphaira_scf::{EigenStage, Regularization, SolverPath, StageScalar, StepOutput, StepParams};
use sphaira_structure::{AtomPartition, KGridMethod, KMesh, OrbitalLayout, PairGraph, Structure};

/// Gate on eigenvalues, `μ`, band energy and density matrix elements (`#2` tolerance table and
/// fixture README: `1e-7`).
const TOLERANCE: f64 = 1e-7;

type Blocks = HashMap<(usize, usize, [i32; 3]), Vec<f64>>;

struct ScfOut {
    lattice: [[f64; 3]; 3],
    positions: Vec<[f64; 3]>,
    n_orbitals: Vec<usize>,
    spin_p: usize,
    hamiltonian: Vec<Blocks>,
    overlap: Blocks,
    density: Vec<Blocks>,
    n_electrons: f64,
}

/// Little-endian reader of the `.scfout` version 3 layout (`analysis.md` §1.2).
struct Cursor {
    bytes: Vec<u8>,
    pos: usize,
}

impl Cursor {
    fn i32(&mut self) -> i32 {
        let v = i32::from_le_bytes(self.bytes[self.pos..self.pos + 4].try_into().unwrap());
        self.pos += 4;
        v
    }

    fn f64(&mut self) -> f64 {
        let v = f64::from_le_bytes(self.bytes[self.pos..self.pos + 8].try_into().unwrap());
        self.pos += 8;
        v
    }

    fn skip_f64(&mut self, n: usize) {
        self.pos += 8 * n;
    }
}

fn read_scfout(path: &Path) -> ScfOut {
    let mut c = Cursor {
        bytes: std::fs::read(path).unwrap(),
        pos: 0,
    };
    let n_atoms = c.i32() as usize;
    let spin_and_version = c.i32();
    let spin_p = (spin_and_version % 4) as usize;
    assert_eq!(spin_and_version / 4, 3, "scfout version 3");
    assert!(
        spin_p == 0 || spin_p == 1,
        "collinear scfout spin_p = {spin_p}"
    );
    for _ in 0..3 {
        c.i32();
    }
    let n_cell = c.i32() as usize;
    let p_max = c.i32() as usize;
    c.skip_f64(4 * (n_cell + 1));
    let cells: Vec<[i32; 3]> = (0..=n_cell)
        .map(|_| {
            c.i32();
            [c.i32(), c.i32(), c.i32()]
        })
        .collect();
    let n_orbitals: Vec<usize> = (0..n_atoms).map(|_| c.i32() as usize).collect();
    let n_neighbors: Vec<usize> = (0..n_atoms).map(|_| c.i32() as usize + 1).collect();
    let cols: Vec<Vec<usize>> = n_neighbors
        .iter()
        .map(|&n| (0..n).map(|_| c.i32() as usize - 1).collect())
        .collect();
    let images: Vec<Vec<[i32; 3]>> = n_neighbors
        .iter()
        .map(|&n| (0..n).map(|_| cells[c.i32() as usize]).collect())
        .collect();
    let mut lattice = [[0.0; 3]; 3];
    for v in &mut lattice {
        c.f64();
        *v = [c.f64(), c.f64(), c.f64()];
    }
    c.skip_f64(12);
    let positions = (0..n_atoms)
        .map(|_| {
            c.f64();
            [c.f64(), c.f64(), c.f64()]
        })
        .collect();

    // Blocks are stored row-major; convert to the column-major layout of `BlockMatrix`.
    let read_blocks = |c: &mut Cursor| -> Blocks {
        let mut map = Blocks::new();
        for i in 0..n_atoms {
            for (&j, &cell) in cols[i].iter().zip(&images[i]) {
                let (ni, nj) = (n_orbitals[i], n_orbitals[j]);
                let mut block = vec![0.0; ni * nj];
                for a in 0..ni {
                    for b in 0..nj {
                        block[col_major_index(a, b, ni)] = c.f64();
                    }
                }
                assert!(map.insert((i, j, cell), block).is_none());
            }
        }
        map
    };
    let total: usize = (0..n_atoms)
        .map(|i| {
            cols[i]
                .iter()
                .map(|&j| n_orbitals[i] * n_orbitals[j])
                .sum::<usize>()
        })
        .sum();
    let hamiltonian: Vec<Blocks> = (0..=spin_p).map(|_| read_blocks(&mut c)).collect();
    let overlap = read_blocks(&mut c);
    c.skip_f64((3 * p_max + 3) * total);
    let density: Vec<Blocks> = (0..=spin_p).map(|_| read_blocks(&mut c)).collect();
    c.skip_f64(2 * total);
    c.i32();
    let tail: Vec<f64> = (0..10).map(|_| c.f64()).collect();
    ScfOut {
        lattice,
        positions,
        n_orbitals,
        spin_p,
        hamiltonian,
        overlap,
        density,
        n_electrons: tail[8],
    }
}

/// Reference values parsed from the `.out` file.
struct Reference {
    mu: f64,
    band_energy: f64,
    /// `(fractional k, eigenvalues[spin][state])`; a single Γ entry for Cluster.
    eigenvalues: Vec<([f64; 3], [Vec<f64>; 2])>,
    /// `Sum of MulP: up, down` printed with five decimals.
    electrons_spin: [f64; 2],
    /// `Total spin moment (muB)`.
    total_spin_moment: f64,
}

fn read_out(path: &Path) -> Reference {
    let text = std::fs::read_to_string(path).unwrap();
    let after = |key: &str| -> f64 {
        let line = text
            .lines()
            .find(|l| l.trim_start().starts_with(key))
            .unwrap();
        line.split_whitespace().last().unwrap().parse().unwrap()
    };
    let mu = after("Chemical Potential (Hartree)");
    let band_energy = after("Uele.");
    let electrons_spin = {
        let line = text
            .lines()
            .find(|l| l.trim_start().starts_with("Sum of MulP:"))
            .unwrap();
        let parts: Vec<&str> = line.split('=').collect();
        [
            parts[1].split_whitespace().next().unwrap().parse().unwrap(),
            parts[2].split_whitespace().next().unwrap().parse().unwrap(),
        ]
    };
    let total_spin_moment = text
        .lines()
        .find(|l| l.contains("Total spin moment (muB)"))
        .unwrap()
        .split_whitespace()
        .last()
        .unwrap()
        .parse()
        .unwrap();
    let block = &text[text.find("Chemical Potential (Hartree) =").unwrap()..];
    let block = &block[..block.find("Mulliken populations").unwrap()];
    let mut eigenvalues: Vec<([f64; 3], [Vec<f64>; 2])> = Vec::new();
    for line in block.lines() {
        let words: Vec<&str> = line.split_whitespace().collect();
        if line.trim_start().starts_with("k1=") {
            let q = line
                .replace("k1=", " ")
                .replace("k2=", " ")
                .replace("k3=", " ");
            let q: Vec<f64> = q.split_whitespace().map(|w| w.parse().unwrap()).collect();
            eigenvalues.push(([q[0], q[1], q[2]], [Vec::new(), Vec::new()]));
        } else if words.len() >= 3 && words[0].parse::<usize>().is_ok() {
            if eigenvalues.is_empty() {
                eigenvalues.push(([0.0; 3], [Vec::new(), Vec::new()]));
            }
            let last = eigenvalues.last_mut().unwrap();
            let up: f64 = words[1].parse().unwrap();
            let down: f64 = words[2].parse().unwrap();
            last.1[0].push(up);
            last.1[1].push(down);
        }
    }
    Reference {
        mu,
        band_energy,
        eigenvalues,
        electrons_spin,
        total_spin_moment,
    }
}

#[path = "../../../tests/support/fixtures.rs"]
mod fixture_support;

fn fixtures_root() -> Option<PathBuf> {
    fixture_support::fixtures_root("M4 fixture comparison")
}

fn fixture_dir(root: &Path, name: &str) -> PathBuf {
    let dir = root.join("#2").join(name);
    assert!(
        dir.join(format!("{name}.scfout")).is_file() && dir.join(format!("{name}.out")).is_file(),
        "private fixtures for {name} not found under {}; nothing can be compared",
        dir.display()
    );
    dir
}

/// Species with the PAO basis of the calculation, loaded from `data` (`DFT_DATA19`).
fn species_from(data: &Path, basis: &str, pao: &str, vps: &str) -> SpeciesData {
    SpeciesData::new(
        BasisSpec::parse(basis, false).unwrap(),
        PaoFile::read(data.join("PAO").join(pao)).unwrap(),
        VpsFile::read(data.join("VPS").join(vps)).unwrap(),
    )
    .unwrap()
}

fn species(basis: &str, pao: &str, vps: &str) -> SpeciesData {
    let data = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/DFT_DATA19");
    species_from(&data, basis, pao, vps)
}

fn fixture_species(root: &Path, basis: &str, vps_name: &str) -> SpeciesData {
    let data = root.join("DFT_DATA19");
    let pao = format!("{}.pao", basis.split('-').next().unwrap());
    species_from(&data, basis, &pao, &format!("{vps_name}.vps"))
}

struct System {
    scf: ScfOut,
    reference: Reference,
    h: BlockMatrix<f64>,
    s: BlockMatrix<f64>,
}

fn load(dir: &Path, name: &str, species: &[SpeciesData], kinds: &[usize]) -> System {
    let scf = read_scfout(&dir.join(format!("{name}.scfout")));
    let reference = read_out(&dir.join(format!("{name}.out")));
    let n = kinds.len();
    let structure = Structure::new(
        scf.lattice,
        scf.positions.clone(),
        kinds.iter().map(|&k| SpeciesId::new(k)).collect(),
        vec![[0.0, 0.0]; n],
    )
    .unwrap();
    let layout = Arc::new(OrbitalLayout::new(&structure, species).unwrap());
    for (i, &count) in scf.n_orbitals.iter().enumerate() {
        assert_eq!(layout.atom_n_orbitals(AtomId::new(i)), count);
    }
    let graph = Arc::new(PairGraph::from_species(&structure, species).unwrap());
    assert_eq!(graph.n_pairs(), scf.overlap.len(), "{name}: pair count");
    let part = Arc::new(AtomPartition::new(&structure, &layout, &graph, 1).unwrap());
    let fill = |blocks: &[Blocks]| {
        let mut m = BlockMatrix::<f64>::zeros(
            Arc::clone(&graph),
            Arc::clone(&layout),
            Arc::clone(&part),
            0,
            blocks.len(),
        )
        .unwrap();
        for (spin, blocks) in blocks.iter().enumerate() {
            for p in 0..graph.n_pairs() {
                let p = PairId::new(p);
                let key = key(&graph, p);
                m.block_mut(Spin::new(spin), p)
                    .unwrap()
                    .copy_from_slice(&blocks[&key]);
            }
        }
        m
    };
    let h = fill(&scf.hamiltonian);
    let s = fill(std::slice::from_ref(&scf.overlap));
    System {
        h,
        s,
        scf,
        reference,
    }
}

fn key(graph: &PairGraph, p: PairId) -> (usize, usize, [i32; 3]) {
    let cell: Cell = graph.pair_cell(p);
    (
        graph.pair_row(p).index(),
        graph.pair_col(p).index(),
        cell.get(),
    )
}

fn run<T: StageScalar>(
    system: &System,
    mesh: KMesh,
    temperature: f64,
) -> (EigenStage<T>, StepOutput<T>) {
    let n_orbitals: usize = system.scf.n_orbitals.iter().sum();
    let n_electrons = system.scf.n_electrons;
    let n_spin = system.scf.spin_p + 1;
    let mut stage =
        EigenStage::<T>::new(&system.s, mesh, n_spin, Regularization::RULE_A, &SelfComm).unwrap();
    let params = StepParams {
        n_electrons,
        temperature,
        n_states: T::PATH.number_of_states(n_electrons, n_orbitals, false),
    };
    let out = stage.step(&system.h, &params, &SelfComm).unwrap();
    (stage, out)
}

/// Whether two fractional k points are equal or opposite modulo a reciprocal lattice vector.
fn same_k(a: [f64; 3], b: [f64; 3]) -> bool {
    [1.0, -1.0].iter().any(|&sign| {
        (0..3).all(|i| {
            let d = a[i] - sign * b[i];
            // The `.out` file prints five decimals.
            (d - d.round()).abs() < 1e-4
        })
    })
}

fn spin_trace(a: &BlockMatrix<f64>, b: &BlockMatrix<f64>, spin: usize) -> f64 {
    let av = a.spin_values(Spin::new(spin));
    let bv = b.spin_values(Spin::new(spin.min(b.n_spin() - 1)));
    let local: f64 = av.iter().zip(bv).map(|(x, y)| x * y).sum();
    let mut total = [0.0];
    SelfComm.allreduce_ordered(&[local], &mut total);
    total[0]
}

fn compare<T: StageScalar>(name: &str, system: &System, mesh: KMesh, temperature: f64) {
    if system.scf.spin_p == 0 {
        check_bloch_sums(name, system);
    }
    let (stage, out) = run::<T>(system, mesh, temperature);
    let reference = &system.reference;
    let n_spin = system.scf.spin_p + 1;
    let g_s = if n_spin == 1 { 2.0 } else { 1.0 };

    let eigenvalues = out.eigen.eigenvalues();
    assert_eq!(
        eigenvalues.len(),
        reference.eigenvalues.len(),
        "{name}: n_k"
    );
    let mut d_eps = 0.0f64;
    for (k, point) in stage.mesh().points().iter().enumerate() {
        let (_, values) = reference
            .eigenvalues
            .iter()
            .find(|(q, _)| same_k(*q, point.fractional))
            .unwrap_or_else(|| panic!("{name}: no reference k point {:?}", point.fractional));
        for spin in 0..n_spin {
            assert_eq!(
                eigenvalues[k][spin].len(),
                values[spin].len(),
                "{name}: n_st (spin {spin})"
            );
            for (a, b) in eigenvalues[k][spin].iter().zip(&values[spin]) {
                let d = (a - b).abs();
                assert!(
                    d.is_finite(),
                    "{name}: eigenvalue difference {d} ({a} vs {b})"
                );
                d_eps = d_eps.max(d);
            }
        }
    }

    let mut d_rho = 0.0f64;
    let graph = out.density.graph();
    for (spin, reference_density) in system.scf.density.iter().enumerate() {
        for p in 0..graph.n_pairs() {
            let p = PairId::new(p);
            let block = out.density.block(Spin::new(spin), p).unwrap();
            for (a, b) in block.iter().zip(&reference_density[&key(graph, p)]) {
                let d = (a - b).abs();
                assert!(d.is_finite(), "{name}: density difference {d} ({a} vs {b})");
                d_rho = d_rho.max(d);
            }
        }
    }

    let d_mu = (out.occupations.mu - reference.mu).abs();
    let d_uele = (out.occupations.band_energy - reference.band_energy).abs();
    let n_e = system.scf.n_electrons;
    let trace_s_spin: Vec<f64> = (0..n_spin)
        .map(|s| spin_trace(&out.density, &system.s, s))
        .collect();
    let trace_h_spin: Vec<f64> = (0..n_spin)
        .map(|s| spin_trace(&out.density, &system.h, s))
        .collect();
    let trace_es_spin: Vec<f64> = (0..n_spin)
        .map(|s| spin_trace(&out.energy_density, &system.s, s))
        .collect();
    let trace_s = g_s * trace_s_spin.iter().sum::<f64>();
    let trace_h = g_s * trace_h_spin.iter().sum::<f64>();
    let trace_es = g_s * trace_es_spin.iter().sum::<f64>();

    let kt = sphaira_scf::thermal_energy(temperature);
    let mut ref_band_spin = [0.0f64; 2];
    for point in stage.mesh().points() {
        let (_, values) = reference
            .eigenvalues
            .iter()
            .find(|(q, _)| same_k(*q, point.fractional))
            .unwrap();
        for (spin, target) in ref_band_spin.iter_mut().enumerate().take(n_spin) {
            let at_k: f64 = values[spin]
                .iter()
                .map(|&e| sphaira_scf::fermi(e, reference.mu, kt) * e)
                .sum();
            *target += point.weight * at_k;
        }
    }
    let mut d_band_spin = 0.0f64;
    for (&got, &expected) in out
        .occupations
        .band_energy_spin
        .iter()
        .zip(&ref_band_spin)
        .take(n_spin)
    {
        let d = (got - expected).abs();
        assert!(
            d.is_finite(),
            "{name}: per-channel band energy difference {d}"
        );
        d_band_spin = d_band_spin.max(d);
    }
    let d_mulliken = (0..n_spin)
        .map(|s| (trace_s_spin[s] - reference.electrons_spin[s]).abs())
        .fold(0.0f64, f64::max);
    let moment = if n_spin == 2 {
        trace_s_spin[0] - trace_s_spin[1]
    } else {
        0.0
    };
    let d_moment = (moment - reference.total_spin_moment).abs();

    let identity_residual = (0..n_spin)
        .flat_map(|s| {
            [
                (out.occupations.band_energy_spin[s] - trace_h_spin[s]).abs(),
                (out.occupations.band_energy_spin[s] - trace_es_spin[s]).abs(),
            ]
        })
        .fold(0.0f64, f64::max);
    // The non-spin fixtures meet the tight 1e-12 sum-rule check. The spin fixtures carry a
    // reference H asymmetry of ~2e-10 (like Graphite4), so their per-channel identities are
    // checked at the 1e-7 Ha acceptance gate.
    let identity_tol = if n_spin == 1 { 1e-12 } else { TOLERANCE };

    out.density.check_hermitian(&SelfComm, 1e-10).unwrap();
    eprintln!(
        "{name}: max|d eps|={d_eps:.3e} |d mu|={d_mu:.3e} (mu={:.14}) |d Uele|={d_uele:.3e} \
         |d Uele_spin|={d_band_spin:.3e} |d rho|={d_rho:.3e} \
         |Tr rho S - Ne|={:.3e} |d MulP|={d_mulliken:.3e} |d M|={d_moment:.3e} \
         |Tr rho H - Uele|={:.3e} |Tr E S - Uele|={:.3e} |spin identity|={identity_residual:.3e}",
        out.occupations.mu,
        (trace_s - n_e).abs(),
        (trace_h - out.occupations.band_energy).abs(),
        (trace_es - out.occupations.band_energy).abs(),
    );

    assert!((out.occupations.n_electrons - n_e).abs() < 1e-12);
    assert!(
        (trace_s - n_e).abs() < identity_tol,
        "{name}: Tr rho S {:.3e}",
        (trace_s - n_e).abs()
    );
    assert!(
        (trace_h - out.occupations.band_energy).abs() < identity_tol,
        "{name}: Tr rho H {:.3e}",
        (trace_h - out.occupations.band_energy).abs()
    );
    assert!(
        (trace_es - out.occupations.band_energy).abs() < identity_tol,
        "{name}: Tr E S {:.3e}",
        (trace_es - out.occupations.band_energy).abs()
    );
    assert_eq!(
        out.occupations.band_energy_spin[0] + out.occupations.band_energy_spin[1],
        out.occupations.band_energy
    );
    for (spin, ((&band, &trace_h_s), &trace_es_s)) in out
        .occupations
        .band_energy_spin
        .iter()
        .zip(&trace_h_spin)
        .zip(&trace_es_spin)
        .enumerate()
        .take(n_spin)
    {
        assert!(
            (band - trace_h_s).abs() < identity_tol,
            "{name}: spin {spin} Tr rho H {:.3e}",
            (band - trace_h_s).abs()
        );
        assert!(
            (band - trace_es_s).abs() < identity_tol,
            "{name}: spin {spin} Tr E S {:.3e}",
            (band - trace_es_s).abs()
        );
    }
    assert!(d_eps <= TOLERANCE, "{name}: eigenvalues {d_eps:e}");
    assert!(d_mu <= TOLERANCE, "{name}: chemical potential {d_mu:e}");
    assert!(d_uele <= TOLERANCE, "{name}: band energy {d_uele:e}");
    assert!(
        d_band_spin <= TOLERANCE,
        "{name}: per-channel band energy {d_band_spin:e}"
    );
    assert!(d_rho <= TOLERANCE, "{name}: density matrix {d_rho:e}");
    // `Sum of MulP` is printed with five decimals; allow one unit in that last digit.
    assert!(
        d_mulliken <= 1e-5,
        "{name}: Mulliken charge/spin {d_mulliken:e}"
    );
    assert!(
        d_moment <= TOLERANCE,
        "{name}: total spin moment {d_moment:e}"
    );
}

/// Bloch sums of the fixture `H(R)`: Hermitian at a general k point, and the complex sum at Γ is
/// the real Cluster sum.
fn check_bloch_sums(name: &str, system: &System) {
    let gathered = GatheredBlocks::allgather(&system.h, &SelfComm).unwrap();
    let hk = gathered.bloch_sum::<Complex<f64>>(Spin::new(0), [1.0 / 7.0, 2.0 / 7.0, -3.0 / 7.0]);
    let n = hk.n_rows();
    for i in 0..n {
        for j in 0..n {
            let d = (hk.get(i, j) - hk.get(j, i).conj()).norm();
            assert!(d < 1e-10, "{name}: H(k) not Hermitian by {d:e}");
        }
    }
    let real = gathered.bloch_sum::<f64>(Spin::new(0), [0.0; 3]);
    let complex = gathered.bloch_sum::<Complex<f64>>(Spin::new(0), [0.0; 3]);
    for (c, &r) in complex.data().iter().zip(real.data()) {
        assert_eq!((c.re, c.im), (r, 0.0), "{name}: Γ sums differ");
    }
}

#[test]
#[ignore = "requires private fixtures"]
fn m4_fixture_h2() {
    let Some(root) = fixtures_root() else { return };
    let dir = fixture_dir(&root, "H2");
    let species = [species("H5.0-s1", "H5.0.pao", "H_PBE19.vps")];
    let system = load(&dir, "H2", &species, &[0, 0]);
    compare::<f64>("H2", &system, KMesh::gamma(), 300.0);
}

#[test]
#[ignore = "requires private fixtures"]
fn m4_fixture_methane() {
    let Some(root) = fixtures_root() else { return };
    let dir = fixture_dir(&root, "Methane");
    let species = [
        species("C5.0-s1p1", "C5.0.pao", "C_PBE19.vps"),
        species("H5.0-s1", "H5.0.pao", "H_PBE19.vps"),
    ];
    let system = load(&dir, "Methane", &species, &[0, 1, 1, 1, 1]);
    compare::<f64>("Methane", &system, KMesh::gamma(), 300.0);
}

#[test]
#[ignore = "requires private fixtures"]
fn m4_fixture_ndia2() {
    let Some(root) = fixtures_root() else { return };
    let dir = fixture_dir(&root, "Ndia2");
    let species = [species("C5.0-s1p1", "C5.0.pao", "C_PBE19.vps")];
    let system = load(&dir, "Ndia2", &species, &[0, 0]);
    let mesh = KMesh::generate([7, 7, 7], KGridMethod::GCenter, true).unwrap();
    assert_eq!(
        SolverPath::select(SolverPath::Band, &mesh),
        SolverPath::Band
    );
    compare::<Complex<f64>>("Ndia2", &system, mesh, 300.0);
}

#[test]
#[ignore = "known gap: reference H is asymmetric by 1.316e-10 against a 1e-10 gate; needs private fixtures"]
fn m4_fixture_graphite4_known_gap() {
    let Some(root) = fixtures_root() else { return };
    let dir = fixture_dir(&root, "Graphite4");
    let species = [species("C5.0-s2p2", "C5.0.pao", "C_PBE19.vps")];
    let system = load(&dir, "Graphite4", &species, &[0, 0, 0, 0]);
    let mesh = KMesh::generate([5, 5, 1], KGridMethod::GCenter, true).unwrap();
    compare::<Complex<f64>>("Graphite4", &system, mesh, 300.0);
}

#[test]
#[ignore = "requires private fixtures"]
fn m4_fixture_gaas() {
    let Some(root) = fixtures_root() else { return };
    let dir = fixture_dir(&root, "GaAs");
    let data = root.join("DFT_DATA19");
    let species = [
        species_from(&data, "Ga7.0-s2p2d1", "Ga7.0.pao", "Ga_PBE19.vps"),
        species_from(&data, "As7.0-s2p2d1", "As7.0.pao", "As_PBE19.vps"),
    ];
    let system = load(&dir, "GaAs", &species, &[0, 1]);
    let mesh = KMesh::generate([7, 7, 7], KGridMethod::GCenter, true).unwrap();
    compare::<Complex<f64>>("GaAs", &system, mesh, 300.0);
}

fn load_spin_fixture(root: &Path, name: &str) -> (System, f64) {
    let dir = fixture_dir(root, name);
    let (species, ids, temperature): (Vec<SpeciesData>, Vec<usize>, f64) = match name {
        "Cr2" => (
            vec![fixture_species(root, "Cr8.0-s2p1d1", "Cr_CA19")],
            vec![0, 0],
            800.0,
        ),
        "Mol_MnO" => (
            vec![
                fixture_species(root, "Mn8.0-s2p2d2", "Mn_PBE19"),
                fixture_species(root, "O5.0-s2p2d1", "O_PBE19"),
            ],
            vec![0, 1],
            300.0,
        ),
        "HMn" => (
            vec![
                fixture_species(root, "Mn8.0-s2p1d1f1", "Mn_PBE19"),
                fixture_species(root, "H5.0-s1", "H_PBE19"),
            ],
            vec![0, 1],
            1000.0,
        ),
        other => panic!("unknown spin fixture {other}"),
    };
    (load(&dir, name, &species, &ids), temperature)
}

#[test]
#[ignore = "requires private fixtures"]
fn m4_fixture_cr2_spin_band_energy() {
    let Some(root) = fixtures_root() else { return };
    let (system, temperature) = load_spin_fixture(&root, "Cr2");
    assert_eq!(system.scf.spin_p, 1);
    compare::<f64>("Cr2", &system, KMesh::gamma(), temperature);
}

#[test]
#[ignore = "requires private fixtures"]
fn m4_fixture_mol_mno_spin_band_energy() {
    let Some(root) = fixtures_root() else { return };
    let (system, temperature) = load_spin_fixture(&root, "Mol_MnO");
    assert_eq!(system.scf.spin_p, 1);
    compare::<f64>("Mol_MnO", &system, KMesh::gamma(), temperature);
}

#[test]
#[ignore = "requires private fixtures"]
fn m4_fixture_hmn_spin_band_energy() {
    let Some(root) = fixtures_root() else { return };
    let (system, temperature) = load_spin_fixture(&root, "HMn");
    assert_eq!(system.scf.spin_p, 1);
    compare::<f64>("HMn", &system, KMesh::gamma(), temperature);
}
