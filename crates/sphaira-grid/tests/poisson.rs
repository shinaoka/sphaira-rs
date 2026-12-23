//! Integration and M0 fixture tests for the local Poisson solver (`grid-poisson-xc.md` §3, §7;
//! `data-structures.md` §3, §6.2, §7.1, §7.3; issue #28).
//!
//! Public tests run in CI without private fixtures:
//! - Exact book §7 spherical Coulomb cutoff benchmark (`L = 24` bohr, `96^3`, `alpha = 1.5`,
//!   `1e-8` potential & self-energy, `0.4296` periodic self-energy).
//! - Non-concentric periodic sum of Gaussians on a distorted (skewed) cell against the exact
//!   analytic reciprocal-space Fourier series.
//! - Grid-origin translation invariance (`grid-poisson-xc.md` §7).
//!
//! Private M0 fixture tests (`#[ignore = "requires private sphaira-fixtures"]`) reconstruct
//! `delta_n = n - n^a` from converged `.scfout` density matrices of `H2`, `Methane`, and `Ndia2`
//! (`shinaoka/sphaira-fixtures` `#2`) and compare `E_{dH}` against reference `UH1` in `.out`.
//! Run locally with:
//! `SPHAIRA_FIXTURES_DIR=/path/to/sphaira-fixtures cargo test -p sphaira-grid --test poisson -- --ignored --nocapture`

use std::collections::HashMap;
use std::f64::consts::{PI, TAU};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use sphaira_atomdata::SpeciesData;
use sphaira_comm::{AtomId, Cell, SelfComm, SpeciesId, Spin};
use sphaira_grid::{
    AtomSpheres, CoulombCutoff, GIndexConvention, GridPartition, GridSpec, LocalPoissonSolver,
    OrbitalPrecision, PoissonConfig, PoissonSolver, RealField, SpeciesGridTables, SpherePlan,
    build_atomic_density, eval_species_orbitals_at, hartree_energy_recip,
};
use sphaira_structure::{AtomPartition, OrbitalLayout, PairGraph, Structure};

/// High-accuracy `erf(x)` for `x >= 0` (`< 1e-15` relative error).
fn erf_approx(x: f64) -> f64 {
    assert!(x >= 0.0 && x.is_finite());
    if x == 0.0 {
        return 0.0;
    }
    if x < 2.2 {
        let x2 = x * x;
        let mut term = x;
        let mut sum = term;
        for k in 1..60 {
            term *= 2.0 * x2 / ((2 * k + 1) as f64);
            sum += term;
            if term.abs() <= 1e-17 * sum.abs() {
                break;
            }
        }
        (2.0 / PI.sqrt()) * (-x2).exp() * sum
    } else if x > 6.5 {
        1.0
    } else {
        let mut cf = x;
        for k in (1..=80).rev() {
            cf = x + (0.5 * (k as f64)) / cf;
        }
        let erfc = (-x * x).exp() / (PI.sqrt() * cf);
        1.0 - erfc
    }
}

#[test]
fn book_section_7_spherical_cutoff_96_cubed_gaussian_and_periodic_image_effect() {
    // Exact benchmark of `grid-poisson-xc.md` §7:
    // Cube of edge 24 bohr, 96^3 points, unit-charge Gaussian (alpha / pi)^{3/2} exp(-alpha r^2)
    // with alpha = 1.5:
    // - Spherical Coulomb cutoff: delta_V_H = erf(sqrt(alpha) r) / r for r < L/2 - 4 to 1e-8;
    //   self-energy = sqrt(alpha / (2 pi)) to 1e-8.
    // - Periodic (no cutoff, G = 0 zeroed): self-energy = 0.4296 (within 1e-4; exact Ewald to 1e-8).
    let edge = 24.0;
    let divs = [96, 96, 96];
    let s = Structure::new(
        [[edge, 0.0, 0.0], [0.0, edge, 0.0], [0.0, 0.0, edge]],
        vec![[0.0, 0.0, 0.0]],
        vec![SpeciesId::new(0)],
        vec![[0.5, 0.5]],
    )
    .unwrap();
    let spec = Arc::new(GridSpec::from_divisions(&s, divs, Some([-0.5 * edge; 3])).unwrap());
    let part = Arc::new(GridPartition::new(divs, 1).unwrap());

    let alpha = 1.5;
    let pref = (alpha / PI).powf(1.5);
    let mut dn_data = Vec::with_capacity(spec.n_points());
    for gidx in part.local_indices(0) {
        let p = spec.position_of(gidx);
        let r2 = p[0] * p[0] + p[1] * p[1] + p[2] * p[2];
        dn_data.push(pref * (-alpha * r2).exp());
    }
    let dn = RealField::from_data(Arc::clone(&spec), Arc::clone(&part), 0, 1, dn_data).unwrap();

    // 1. Spherical Coulomb cutoff (`R_c = L / 2 = 12` bohr).
    let mut solver_cut = LocalPoissonSolver::new(
        Arc::clone(&spec),
        PoissonConfig {
            cutoff: CoulombCutoff::SphericalAuto,
            g_convention: GIndexConvention::OpenMx,
        },
    )
    .unwrap();
    let sol_cut = solver_cut.solve(&SelfComm, &dn).unwrap();

    let r_limit = 0.5 * edge - 4.0;
    let mut max_v_err = 0.0f64;
    let vh = sol_cut.potential.spin_slice(Spin::new(0));
    for (off, gidx) in part.local_indices(0).enumerate() {
        let p = spec.position_of(gidx);
        let r = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
        if r < r_limit {
            let expected = if r < 1e-12 {
                2.0 * (alpha / PI).sqrt()
            } else {
                erf_approx(alpha.sqrt() * r) / r
            };
            let v = vh[off];
            assert!(v.is_finite());
            let err = (v - expected).abs();
            if err > max_v_err {
                max_v_err = err;
            }
        }
    }
    let expected_self = (alpha / TAU).sqrt();
    let e_cut_err = (sol_cut.energy - expected_self).abs();

    // 2. Periodic (no cutoff, G = 0 set to 0).
    let mut solver_per =
        LocalPoissonSolver::new(Arc::clone(&spec), PoissonConfig::default()).unwrap();
    let sol_per = solver_per.solve(&SelfComm, &dn).unwrap();
    let expected_ewald =
        expected_self - 2.837_297_479_485_49 / (2.0 * edge) + PI / (alpha * edge * edge * edge);
    let e_per_ewald_err = (sol_per.energy - expected_ewald).abs();

    eprintln!(
        "Book §7 96^3 Gaussian (L=24, alpha=1.5): spherical max|dV|={max_v_err:.3e}, \
         |dE_iso|={e_cut_err:.3e} (got {:.12}, ref {expected_self:.12}); \
         periodic E={:.12} (ewald {expected_ewald:.12}, |dE_ewald|={e_per_ewald_err:.3e})",
        sol_cut.energy, sol_per.energy
    );

    assert!(max_v_err < 1e-8, "max|dV| = {max_v_err:.3e} >= 1e-8");
    assert!(e_cut_err < 1e-8, "|dE_iso| = {e_cut_err:.3e} >= 1e-8");
    assert!(
        (sol_per.energy - 0.4296).abs() < 1e-4,
        "periodic self-energy {} not within 1e-4 of book 0.4296",
        sol_per.energy
    );
    assert!(
        e_per_ewald_err < 1e-8,
        "periodic Ewald residual {e_per_ewald_err:.3e} >= 1e-8"
    );
}

#[test]
fn periodic_non_concentric_gaussians_on_skewed_cell_match_analytic_fourier_sum() {
    // Periodic sum of two displaced opposite-charge Gaussians on a non-orthogonal skewed cell:
    //   delta_n(r) = sum_L [ g_{a1}(r - R1 - L) - g_{a2}(r - R2 - L) ]
    // Compare FFT Poisson potential and Hartree energy against the exact analytic reciprocal sum
    //   V_H(r) = (4 pi / Omega) sum_{G != 0} (1/G^2) [ exp(-G^2/(4 a1)) cos(G.(r - R1))
    //                                                - exp(-G^2/(4 a2)) cos(G.(r - R2)) ].
    let lattice = [[9.0, 1.5, -0.5], [0.8, 8.5, 1.2], [-0.4, 0.9, 9.5]];
    let r1 = [1.2, -0.7, 0.9];
    let r2 = [-1.5, 1.1, -0.6];
    let s = Structure::new(
        lattice,
        vec![r1, r2],
        vec![SpeciesId::new(0), SpeciesId::new(0)],
        vec![[0.5, 0.5], [0.5, 0.5]],
    )
    .unwrap();
    let divs = [24, 24, 24];
    let spec = Arc::new(GridSpec::from_divisions(&s, divs, None).unwrap());
    let part = Arc::new(GridPartition::new(divs, 1).unwrap());

    let a1 = 0.65;
    let a2 = 0.55;
    let pref1 = (a1 / PI).powf(1.5);
    let pref2 = (a2 / PI).powf(1.5);

    // Sum periodic images L = l0 a0 + l1 a1 + l2 a2 for l_d in -2..=2.
    let mut dn_data = vec![0.0f64; spec.n_points()];
    for (off, gidx) in part.local_indices(0).enumerate() {
        let r = spec.position_of(gidx);
        let mut val = 0.0;
        for l0 in -2isize..=2 {
            for l1 in -2isize..=2 {
                for l2 in -2isize..=2 {
                    let shift = [
                        l0 as f64 * lattice[0][0]
                            + l1 as f64 * lattice[1][0]
                            + l2 as f64 * lattice[2][0],
                        l0 as f64 * lattice[0][1]
                            + l1 as f64 * lattice[1][1]
                            + l2 as f64 * lattice[2][1],
                        l0 as f64 * lattice[0][2]
                            + l1 as f64 * lattice[1][2]
                            + l2 as f64 * lattice[2][2],
                    ];
                    let d1 = [
                        r[0] - r1[0] - shift[0],
                        r[1] - r1[1] - shift[1],
                        r[2] - r1[2] - shift[2],
                    ];
                    let d2 = [
                        r[0] - r2[0] - shift[0],
                        r[1] - r2[1] - shift[1],
                        r[2] - r2[2] - shift[2],
                    ];
                    let d1_sq = d1[0] * d1[0] + d1[1] * d1[1] + d1[2] * d1[2];
                    let d2_sq = d2[0] * d2[0] + d2[1] * d2[1] + d2[2] * d2[2];
                    val += pref1 * (-a1 * d1_sq).exp() - pref2 * (-a2 * d2_sq).exp();
                }
            }
        }
        dn_data[off] = val;
    }

    let dn = RealField::from_data(Arc::clone(&spec), Arc::clone(&part), 0, 1, dn_data).unwrap();
    let mut solver = LocalPoissonSolver::new(Arc::clone(&spec), PoissonConfig::default()).unwrap();
    let sol = solver.solve(&SelfComm, &dn).unwrap();

    // Analytic Fourier sum on a shell of integer k in -10..=10 (exp(-G^2/(4*a)) < 1e-13 outside).
    let b = *spec.reciprocal_lattice();
    let vol = spec.volume();
    let mut g_terms = Vec::new();
    let mut analytic_energy = 0.0f64;
    for k0 in -10isize..=10 {
        for k1 in -10isize..=10 {
            for k2 in -10isize..=10 {
                if k0 == 0 && k1 == 0 && k2 == 0 {
                    continue;
                }
                let g = [
                    k0 as f64 * b[0][0] + k1 as f64 * b[1][0] + k2 as f64 * b[2][0],
                    k0 as f64 * b[0][1] + k1 as f64 * b[1][1] + k2 as f64 * b[2][1],
                    k0 as f64 * b[0][2] + k1 as f64 * b[1][2] + k2 as f64 * b[2][2],
                ];
                let g2 = g[0] * g[0] + g[1] * g[1] + g[2] * g[2];
                let e1 = (-g2 / (4.0 * a1)).exp();
                let e2 = (-g2 / (4.0 * a2)).exp();
                if e1 < 1e-16 && e2 < 1e-16 {
                    continue;
                }
                let gr1 = g[0] * r1[0] + g[1] * r1[1] + g[2] * r1[2];
                let gr2 = g[0] * r2[0] + g[1] * r2[1] + g[2] * r2[2];
                // |rho~(G)|^2 = (1/Omega^2) * (e1^2 + e2^2 - 2 e1 e2 cos(G.(r1 - r2)))
                let rho2 = (e1 * e1 + e2 * e2 - 2.0 * e1 * e2 * (gr1 - gr2).cos()) / (vol * vol);
                analytic_energy += 0.5 * vol * (4.0 * PI / g2) * rho2;
                g_terms.push((g, 4.0 * PI / (vol * g2), e1, e2, gr1, gr2));
            }
        }
    }

    // Spot-check 20 deterministic grid points spread across the cell.
    let vh = sol.potential.spin_slice(Spin::new(0));
    let step = spec.n_points() / 20;
    let mut max_v_err = 0.0f64;
    for sample in 0..20 {
        let off = sample * step;
        let gidx = part.global_index_of_local(0, off);
        let r = spec.position_of(gidx);
        let mut expected = 0.0;
        for &(g, coeff, e1, e2, gr1, gr2) in &g_terms {
            let gr = g[0] * r[0] + g[1] * r[1] + g[2] * r[2];
            expected += coeff * (e1 * (gr - gr1).cos() - e2 * (gr - gr2).cos());
        }
        let err = (vh[off] - expected).abs();
        assert!(err.is_finite());
        if err > max_v_err {
            max_v_err = err;
        }
    }

    let e_err = (sol.energy - analytic_energy).abs();
    eprintln!(
        "Skewed periodic Gaussian pair: max|dV|={max_v_err:.3e}, |dE|={e_err:.3e} \
         (got {:.12}, analytic {analytic_energy:.12})",
        sol.energy
    );
    assert!(max_v_err < 1e-8, "max|dV| = {max_v_err:.3e}");
    assert!(e_err < 1e-8, "|dE| = {e_err:.3e}");
}

#[test]
fn grid_origin_translation_invariance_of_hartree_energy() {
    // grid-poisson-xc.md §7: shifting all atoms and grid origin by the same vector leaves E_{dH}
    // invariant to rounding error.
    let lattice = [[10.0, 0.5, 0.0], [0.0, 9.5, 0.3], [0.2, 0.0, 10.5]];
    let shift = [1.37, -2.41, 0.89];
    let pos0 = vec![[0.2, 0.3, -0.4], [-0.5, 0.7, 0.6]];
    let pos1: Vec<[f64; 3]> = pos0
        .iter()
        .map(|p| [p[0] + shift[0], p[1] + shift[1], p[2] + shift[2]])
        .collect();
    let divs = [16, 15, 18];

    let build_and_solve = |positions: Vec<[f64; 3]>, fixed_origin: Option<[f64; 3]>| -> f64 {
        let s = Structure::new(
            lattice,
            positions.clone(),
            vec![SpeciesId::new(0), SpeciesId::new(0)],
            vec![[0.5, 0.5], [0.5, 0.5]],
        )
        .unwrap();
        let spec = Arc::new(GridSpec::from_divisions(&s, divs, fixed_origin).unwrap());
        let part = Arc::new(GridPartition::new(divs, 1).unwrap());
        let mut dn_data = Vec::with_capacity(spec.n_points());
        for gidx in part.local_indices(0) {
            let r = spec.position_of(gidx);
            let d0 = [
                r[0] - positions[0][0],
                r[1] - positions[0][1],
                r[2] - positions[0][2],
            ];
            let d1 = [
                r[0] - positions[1][0],
                r[1] - positions[1][1],
                r[2] - positions[1][2],
            ];
            let r0_sq = d0[0] * d0[0] + d0[1] * d0[1] + d0[2] * d0[2];
            let r1_sq = d1[0] * d1[0] + d1[1] * d1[1] + d1[2] * d1[2];
            dn_data.push((-1.2 * r0_sq).exp() - (-0.9 * r1_sq).exp());
        }
        let dn = RealField::from_data(Arc::clone(&spec), part, 0, 1, dn_data).unwrap();
        let mut solver = LocalPoissonSolver::new(spec, PoissonConfig::default()).unwrap();
        solver.solve(&SelfComm, &dn).unwrap().energy
    };

    // Default origin shifts automatically with atom centroid.
    let e_def_0 = build_and_solve(pos0.clone(), None);
    let e_def_1 = build_and_solve(pos1.clone(), None);
    assert!(
        (e_def_0 - e_def_1).abs() < 1e-13,
        "default origin translation diff = {:.3e}",
        (e_def_0 - e_def_1).abs()
    );

    // Explicit fixed origin shifted by the same vector.
    let o0 = [-4.0, -3.5, -5.0];
    let o1 = [o0[0] + shift[0], o0[1] + shift[1], o0[2] + shift[2]];
    let e_fix_0 = build_and_solve(pos0, Some(o0));
    let e_fix_1 = build_and_solve(pos1, Some(o1));
    assert!(
        (e_fix_0 - e_fix_1).abs() < 1e-13,
        "fixed origin translation diff = {:.3e}",
        (e_fix_0 - e_fix_1).abs()
    );
}

// ---------------------------------------------------------------------------
// Private M0 fixture verification (shinaoka/sphaira-fixtures #2: H2, Methane, Ndia2)
// ---------------------------------------------------------------------------

struct ScfOut {
    n_atoms: usize,
    atom_n_orbitals: Vec<usize>,
    lattice: [[f64; 3]; 3],
    positions: Vec<[f64; 3]>,
    /// Row-major `n_I x n_J` spin-0 density matrix blocks keyed by `(row_atom, col_atom, cell)`.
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
    assert_eq!(sv / 4, 3, "expected scfout v3");
    let _ = (cur.read_i32(), cur.read_i32(), cur.read_i32());
    let n_cell = cur.read_i32() as usize;
    let p_max = cur.read_i32() as usize;
    cur.skip_f64(4 * (n_cell + 1));

    let mut cell_coords = Vec::with_capacity(n_cell + 1);
    for _ in 0..=n_cell {
        let _pad = cur.read_i32();
        cell_coords.push(Cell::new([cur.read_i32(), cur.read_i32(), cur.read_i32()]));
    }
    let atom_n_orbitals: Vec<usize> = (0..n_atoms).map(|_| cur.read_i32() as usize).collect();
    let fnan: Vec<usize> = (0..n_atoms).map(|_| cur.read_i32() as usize).collect();

    let mut natn = Vec::with_capacity(n_atoms);
    for &n_nb in &fnan {
        let mut row = Vec::with_capacity(n_nb + 1);
        for _ in 0..=n_nb {
            let j_1based = cur.read_i32();
            row.push(AtomId::new((j_1based - 1) as usize));
        }
        natn.push(row);
    }
    let mut ncn = Vec::with_capacity(n_atoms);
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

    // Skip H, imaginary H (if NC), S, D^d, nabla^d.
    cur.skip_f64((spin_p + 1) * total_block_elems);
    if spin_p == 3 {
        cur.skip_f64(3 * total_block_elems);
    }
    cur.skip_f64(total_block_elems);
    cur.skip_f64(3 * p_max * total_block_elems);
    cur.skip_f64(3 * total_block_elems);

    // Read spin-0 density matrix blocks in row-major (a in 0..ni, b in 0..nj).
    let mut dm_spin0 = HashMap::new();
    for s in 0..=spin_p {
        for i in 0..n_atoms {
            let ni = atom_n_orbitals[i];
            for (&j, &cell) in natn[i].iter().zip(&ncn[i]) {
                let nj = atom_n_orbitals[j.index()];
                let mut block = Vec::with_capacity(ni * nj);
                for _ in 0..(ni * nj) {
                    block.push(cur.read_f64());
                }
                if s == 0 {
                    dm_spin0.insert((AtomId::new(i), j, cell), block);
                }
            }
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
        atom_n_orbitals,
        lattice,
        positions,
        dm_spin0,
        n_valence_electrons: item20[8],
    }
}

fn require_fixtures_root() -> PathBuf {
    if let Ok(env_dir) = std::env::var("SPHAIRA_FIXTURES_DIR") {
        let p = PathBuf::from(env_dir);
        assert!(
            p.exists(),
            "SPHAIRA_FIXTURES_DIR={} does not exist",
            p.display()
        );
        return p;
    }
    let sibling = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../sphaira-fixtures");
    assert!(
        sibling.exists(),
        "private sphaira-fixtures not found at {}; set SPHAIRA_FIXTURES_DIR",
        sibling.display()
    );
    sibling
}

fn data_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/DFT_DATA19")
}

/// Evaluates unpolarized total electron density `n(r) = 2 sum_{I,J,L,a,b} DM_{Ia,Jb}(L) phi_{Ia}(r - R_I) phi_{Jb}(r - R_J - L)`
/// on the full real-space grid from `.scfout` `dm_spin0` (`grid-poisson-xc.md` §2.1).
fn build_density_from_scfout_dm(
    structure: &Structure,
    species: &[SpeciesData],
    spheres: &AtomSpheres,
    dm_spin0: &HashMap<(AtomId, AtomId, Cell), Vec<f64>>,
    precision: OrbitalPrecision,
) -> Vec<f64> {
    let spec = spheres.spec();
    let lattice = *structure.lattice();
    let mut density = vec![0.0f64; spec.n_points()];

    // Group pairs by row atom I for sequential traversal.
    let n_atoms = structure.n_atoms();
    let mut row_pairs: Vec<Vec<(AtomId, Cell, &[f64])>> = vec![Vec::new(); n_atoms];
    for (&(row, col, cell), blk) in dm_spin0 {
        row_pairs[row.index()].push((col, cell, blk.as_slice()));
    }
    for pairs in &mut row_pairs {
        pairs.sort_by_key(|&(col, cell, _)| (col, cell));
    }

    let max_orb = species
        .iter()
        .map(SpeciesData::num_basis_functions)
        .max()
        .unwrap_or(0);
    let mut phi_j = vec![0.0f64; max_orb];

    for local_i in 0..spheres.n_local_atoms() {
        let atom_i = spheres.atom_partition().local_atoms(spheres.rank())[local_i];
        let ni = species[structure.species(atom_i).index()].num_basis_functions();
        let ri = structure.position(atom_i);
        let grids_i = spheres.atom_point_grids(local_i);
        let disps_i = spheres.atom_point_disps(local_i);
        let orbs_i = spheres
            .atom_orbital_values(local_i)
            .expect("cached row orbitals");

        for &(atom_j, cell, dm_blk) in &row_pairs[atom_i.index()] {
            let sp_j = &species[structure.species(atom_j).index()];
            let nj = sp_j.num_basis_functions();
            let rc_j = sp_j.cutoff_radius();
            let rc_j_sq = rc_j * rc_j;
            let rj = structure.position(atom_j);
            let c = cell.get();
            let shift = [
                c[0] as f64 * lattice[0][0]
                    + c[1] as f64 * lattice[1][0]
                    + c[2] as f64 * lattice[2][0],
                c[0] as f64 * lattice[0][1]
                    + c[1] as f64 * lattice[1][1]
                    + c[2] as f64 * lattice[2][1],
                c[0] as f64 * lattice[0][2]
                    + c[1] as f64 * lattice[1][2]
                    + c[2] as f64 * lattice[2][2],
            ];
            let delta_r = [
                ri[0] - rj[0] - shift[0],
                ri[1] - rj[1] - shift[1],
                ri[2] - rj[2] - shift[2],
            ];

            for (q, (&gidx, &disp_i)) in grids_i.iter().zip(disps_i).enumerate() {
                let disp_j = [
                    disp_i[0] + delta_r[0],
                    disp_i[1] + delta_r[1],
                    disp_i[2] + delta_r[2],
                ];
                let r2 = disp_j[0] * disp_j[0] + disp_j[1] * disp_j[1] + disp_j[2] * disp_j[2];
                if r2 >= rc_j_sq {
                    continue;
                }
                eval_species_orbitals_at(sp_j, disp_j, precision, &mut phi_j[..nj]);
                let phi_i = &orbs_i[q * ni..(q + 1) * ni];
                let mut contrib = 0.0;
                for (a, &pi_a) in phi_i.iter().enumerate() {
                    let row_dm = &dm_blk[a * nj..(a + 1) * nj];
                    for (b, &pj_b) in phi_j[..nj].iter().enumerate() {
                        contrib += row_dm[b] * pi_a * pj_b;
                    }
                }
                density[gidx.index()] += 2.0 * contrib;
            }
        }
    }
    density
}

struct FixtureCase<'a> {
    name: &'a str,
    scf: &'a ScfOut,
    species: &'a [SpeciesData],
    atom_species: Vec<SpeciesId>,
    init_electrons: Vec<[f64; 2]>,
    energy_cutoff_ry: f64,
    expected_divs: [usize; 3],
    ref_uh1: f64,
}

fn run_fixture_poisson_uh1(case: FixtureCase<'_>) {
    let FixtureCase {
        name,
        scf,
        species,
        atom_species,
        init_electrons,
        energy_cutoff_ry,
        expected_divs,
        ref_uh1,
    } = case;
    let structure = Structure::new(
        scf.lattice,
        scf.positions.clone(),
        atom_species,
        init_electrons,
    )
    .unwrap();
    let spec = Arc::new(GridSpec::from_energy_cutoff(&structure, energy_cutoff_ry, None).unwrap());
    assert_eq!(
        spec.divisions(),
        expected_divs,
        "{name}: GridSpec divisions mismatch"
    );
    let grid_part = Arc::new(GridPartition::new(spec.divisions(), 1).unwrap());
    let layout = Arc::new(OrbitalLayout::new(&structure, species).unwrap());
    let graph = Arc::new(PairGraph::from_species(&structure, species).unwrap());
    let atom_part = Arc::new(AtomPartition::new(&structure, &layout, &graph, 1).unwrap());

    let tables: Vec<SpeciesGridTables> = species
        .iter()
        .map(|sp| SpeciesGridTables::from_species(sp).unwrap())
        .collect();

    for precision in [OrbitalPrecision::F64, OrbitalPrecision::F32] {
        let spheres = AtomSpheres::new(
            Arc::clone(&spec),
            &structure,
            species,
            Arc::clone(&atom_part),
            0,
            precision,
        )
        .unwrap();
        let sphere_plan = SpherePlan::build(&SelfComm, Arc::clone(&grid_part), &spheres).unwrap();
        let n_atomic =
            build_atomic_density(&SelfComm, &structure, &tables, &spheres, &sphere_plan).unwrap();

        let n_elec_raw =
            build_density_from_scfout_dm(&structure, species, &spheres, &scf.dm_spin0, precision);
        let n_elec =
            RealField::from_data(Arc::clone(&spec), Arc::clone(&grid_part), 0, 1, n_elec_raw)
                .unwrap();

        let int_n = n_elec.integral(&SelfComm, Spin::new(0)).unwrap();
        let int_na = n_atomic.integral(&SelfComm, Spin::new(0)).unwrap();

        let mut delta_n = n_elec.clone();
        delta_n.axpy_mut(-1.0, &n_atomic).unwrap();

        let mut solver =
            LocalPoissonSolver::new(Arc::clone(&spec), PoissonConfig::default()).unwrap();
        let sol = solver.solve(&SelfComm, &delta_n).unwrap();
        let recip_dn = solver.forward_fft(&SelfComm, &delta_n).unwrap();
        let e_parseval = hartree_energy_recip(&SelfComm, &recip_dn, CoulombCutoff::None).unwrap();
        let parseval_diff = (sol.energy - e_parseval).abs();
        let diff_uh1 = sol.energy - ref_uh1;

        eprintln!(
            "{name} [{precision:?}] divs={:?}: int(n)={int_n:.10} (ref Ne={:.10}), \
             int(n^a)={int_na:.10}, UH1={:.12} (ref {ref_uh1:.12}, diff={diff_uh1:+.3e}), \
             |real-Parseval|={parseval_diff:.3e}",
            spec.divisions(),
            scf.n_valence_electrons,
            sol.energy
        );

        assert!(
            parseval_diff < 1e-13,
            "{name} [{precision:?}]: Parseval residual {parseval_diff:.3e}"
        );
        // Book §7 comparison gate: 1e-6 Ha (M0 baseline gate: 1e-7 Ha; check strict 1e-7 Ha).
        assert!(
            diff_uh1.abs() <= 1e-7,
            "{name} [{precision:?}]: |dUH1| = {:.3e} > 1e-7 Ha (got {:.12}, ref {ref_uh1:.12})",
            diff_uh1.abs(),
            sol.energy
        );
    }
}

#[test]
#[ignore = "requires private sphaira-fixtures"]
fn m0_fixture_h2_poisson_uh1() {
    let root = require_fixtures_root();
    let scf = read_scfout(&root.join("#2/H2/H2.scfout"));
    assert_eq!(scf.n_atoms, 2);
    assert_eq!(scf.atom_n_orbitals, vec![1, 1]);
    let data = data_dir();
    let h = SpeciesData::from_files(
        "H5.0-s1",
        false,
        &data.join("PAO"),
        &data.join("VPS/H_PBE19.vps"),
    )
    .unwrap();
    run_fixture_poisson_uh1(FixtureCase {
        name: "H2",
        scf: &scf,
        species: &[h],
        atom_species: vec![SpeciesId::new(0), SpeciesId::new(0)],
        init_electrons: vec![[0.5, 0.5], [0.5, 0.5]],
        energy_cutoff_ry: 100.0,
        expected_divs: [60, 60, 60],
        ref_uh1: 0.002_131_083_521,
    });
}

#[test]
#[ignore = "requires private sphaira-fixtures"]
fn m0_fixture_methane_poisson_uh1() {
    let root = require_fixtures_root();
    let scf = read_scfout(&root.join("#2/Methane/Methane.scfout"));
    assert_eq!(scf.n_atoms, 5);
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
    run_fixture_poisson_uh1(FixtureCase {
        name: "Methane",
        scf: &scf,
        species: &[c, h],
        atom_species: vec![
            SpeciesId::new(0),
            SpeciesId::new(1),
            SpeciesId::new(1),
            SpeciesId::new(1),
            SpeciesId::new(1),
        ],
        init_electrons: vec![[2.0, 2.0], [0.5, 0.5], [0.5, 0.5], [0.5, 0.5], [0.5, 0.5]],
        energy_cutoff_ry: 120.0,
        expected_divs: [64, 64, 64],
        ref_uh1: 0.041_396_138_421,
    });
}

#[test]
#[ignore = "requires private sphaira-fixtures"]
fn m0_fixture_ndia2_poisson_uh1() {
    let root = require_fixtures_root();
    let scf = read_scfout(&root.join("#2/Ndia2/Ndia2.scfout"));
    assert_eq!(scf.n_atoms, 2);
    assert_eq!(scf.atom_n_orbitals, vec![4, 4]);
    let c = SpeciesData::from_files(
        "C5.0-s1p1",
        false,
        &data_dir().join("PAO"),
        &root.join("DFT_DATA19/VPS/C_CA19.vps"),
    )
    .unwrap();
    run_fixture_poisson_uh1(FixtureCase {
        name: "Ndia2",
        scf: &scf,
        species: &[c],
        atom_species: vec![SpeciesId::new(0), SpeciesId::new(0)],
        init_electrons: vec![[2.0, 2.0], [2.0, 2.0]],
        energy_cutoff_ry: 100.0,
        expected_divs: [12, 12, 12],
        ref_uh1: 0.071_892_331_123,
    });
}
