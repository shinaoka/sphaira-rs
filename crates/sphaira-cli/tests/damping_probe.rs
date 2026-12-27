//! Diagnostic for sphaira-rs#113: every single contribution to the nonlocal and the neutral-atom
//! term of the forces and the stress, printed separately. It has no gate against the reference; it
//! only checks that the contributions add up to the terms of the library.
//!
//! The contributions are evaluated here from the public block kernels, not by the drivers of
//! `sphaira-twocenter`. `tests/damping_probe.py` compares the output with the reference and prints
//! differences only.
//!
//! Output lines, in Hartree and Hartree/bohr, with `F = -dU/dR` and `Σ_γη = (dU/dτ_γ) τ_η`:
//!
//! ```text
//! PROBE <system> stress <label> <9 numbers, row-major>
//! PROBE <system> force <label> <atom> <3 numbers>
//! ```
//!
//! Labels are `<NL|NA>.<pair class>.<two|three centers>.<row|col overlap>`, or `<NL|NA>.D.<class>`
//! for the derivative of the damping function. Labels with `.CUT` or a prefix ending in `:` are
//! alternatives for the comparison and not part of the term.

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

use sphaira_atomdata::GlobalTables;
use sphaira_cli::{ForceOutput, Input, RunOptions, System, run_scf};
use sphaira_comm::{Cell, PairId, SelfComm, Spin};
use sphaira_grid::{GgaStressForm, OrbitalPrecision, ZetaClampRule};
use sphaira_twocenter::{
    TwoCenterTables, damping_factor, damping_factor_derivative,
    projector_overlap_block_with_gradient, vna_projector_overlap_block_with_gradient,
    vna_same_atom_neighbor_with_gradient_add_into,
};

#[path = "../../../tests/support/fixtures.rs"]
mod fixture_support;

type Vec3 = [f64; 3];
type Block = (Vec<f64>, Vec<Vec3>);

fn norm(v: Vec3) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

/// Named contributions. `add` takes `dU/dτ` for the vector `τ` from `from` to `to`.
struct Ledger {
    n_atoms: usize,
    stress: BTreeMap<String, [[f64; 3]; 3]>,
    force: BTreeMap<String, Vec<Vec3>>,
}

impl Ledger {
    /// `to_label`: the force on `to` is booked under its own label, the force on `from` under
    /// `label`.
    ///
    /// For `τ` parallel to `z` the transverse part is also booked as `POLE:<label>`, which is not
    /// part of the term (`two-center-overlap-kinetic.md` §6: the reference drops `1/sinθ` there).
    fn add(&mut self, label: &str, to_label: &str, from: usize, to: usize, du: Vec3, tau: Vec3) {
        let transverse = [du[0], du[1], 0.0];
        if tau[0].hypot(tau[1]) < 1e-8 && norm(tau) > 0.0 && !label.contains(':') {
            let label = format!("POLE:{label}");
            self.add(&label, &label, from, to, transverse, tau);
        }
        let stress = self.stress.entry(label.to_string()).or_default();
        for g in 0..3 {
            for e in 0..3 {
                stress[g][e] += du[g] * tau[e];
            }
        }
        for (name, atom, sign) in [(label, from, 1.0), (to_label, to, -1.0)] {
            let force = self
                .force
                .entry(name.to_string())
                .or_insert_with(|| vec![[0.0; 3]; self.n_atoms]);
            for g in 0..3 {
                force[atom][g] += sign * du[g];
            }
        }
    }

    fn sums(&self, prefix: &str, skip: &str) -> ([[f64; 3]; 3], Vec<Vec3>) {
        let wanted = |l: &str| l.starts_with(prefix) && !l.contains(skip);
        let mut stress = [[0.0; 3]; 3];
        for (_, s) in self.stress.iter().filter(|(l, _)| wanted(l)) {
            for (x, v) in stress.as_flattened_mut().iter_mut().zip(s.as_flattened()) {
                *x += v;
            }
        }
        let mut force = vec![[0.0; 3]; self.n_atoms];
        for (_, f) in self.force.iter().filter(|(l, _)| wanted(l)) {
            for (x, v) in force.as_flattened_mut().iter_mut().zip(f.as_flattened()) {
                *x += v;
            }
        }
        (stress, force)
    }
}

/// `(Σ ρ_ab ∇A_ap w_p B_bp, Σ ρ_ab A_ap w_p ∇B_bp, Σ ρ_ab A_ap w_p B_bp)`; `single` rounds the
/// overlaps and their gradients to `f32` first.
fn contract(rho: &[f64], a: &Block, b: &Block, w: &[f64], single: bool) -> (Vec3, Vec3, f64) {
    let r = |x: f64| if single { f64::from(x as f32) } else { x };
    let (n_i, n_j) = (a.0.len() / w.len(), b.0.len() / w.len());
    let (mut da, mut db, mut h) = ([0.0; 3], [0.0; 3], 0.0);
    let mut u = vec![0.0; n_i];
    let mut v = vec![0.0; n_j];
    for (p, &weight) in w.iter().enumerate() {
        let (ap, bp) = (p * n_i, p * n_j);
        u.fill(0.0);
        v.fill(0.0);
        for j in 0..n_j {
            for i in 0..n_i {
                let x = rho[i + j * n_i];
                u[i] += x * r(b.0[bp + j]);
                v[j] += x * r(a.0[ap + i]);
            }
        }
        for (i, x) in u.iter().enumerate() {
            h += weight * r(a.0[ap + i]) * x;
            for (d, g) in da.iter_mut().zip(a.1[ap + i]) {
                *d += weight * r(g) * x;
            }
        }
        for (j, x) in v.iter().enumerate() {
            for (d, g) in db.iter_mut().zip(b.1[bp + j]) {
                *d += weight * r(g) * x;
            }
        }
    }
    (da, db, h)
}

fn deck(root: &Path, name: &str) -> PathBuf {
    let with_terms = root.join(format!("#102/stress/{name}/{name}.dat"));
    if with_terms.is_file() {
        with_terms
    } else {
        root.join(format!("#2/{name}/{name}.dat"))
    }
}

fn probe(name: &str) {
    let Some(root) = fixture_support::fixtures_root("damping probe") else {
        return;
    };
    let text = std::fs::read_to_string(deck(&root, name)).unwrap();
    let mut input = Input::parse(&text).unwrap();
    input.stress_tensor = true;
    let data = root.join("DFT_DATA19");
    let options = RunOptions {
        precision: OrbitalPrecision::F32,
        zeta_clamp: ZetaClampRule::Reference,
        forces: ForceOutput::Terms,
        gga_stress: GgaStressForm::Covariant,
        ..RunOptions::default()
    };
    let run = run_scf(&input, &data, options, &SelfComm, &mut std::io::sink()).unwrap();
    assert!(run.scf.converged && run.scf.overlap_modified == 0);
    let System { species, structure } = System::load(&input, &data).unwrap();
    let tables = TwoCenterTables::build(&species, &GlobalTables::new(&species)).unwrap();
    let rho = &run.scf.density;
    let graph = rho.graph();
    let n_spin = if input.spin_polarized { 2 } else { 1 };
    let g_s = if n_spin == 1 { 2.0 } else { 1.0 };
    let index = |a: sphaira_comm::AtomId| structure.species(a).index();
    let tau_of = |p: PairId| {
        structure.displacement(graph.pair_row(p), graph.pair_col(p), graph.pair_cell(p))
    };
    let mut ledger = Ledger {
        n_atoms: structure.n_atoms(),
        stress: BTreeMap::new(),
        force: BTreeMap::new(),
    };
    let mut nl_cache: HashMap<PairId, Block> = HashMap::new();
    let mut na_cache: HashMap<PairId, Block> = HashMap::new();
    let zero = Cell::new([0, 0, 0]);
    let mut windows: BTreeMap<String, usize> = BTreeMap::new();

    for local in 0..rho.n_local_pairs() {
        let pair = rho.local_pairs()[local];
        let (i, j) = (graph.pair_row(pair), graph.pair_col(pair));
        let tau = tau_of(pair);
        let dist = norm(tau);
        let cut = tables.species_basis[index(i)].cutoff_radius
            + tables.species_basis[index(j)].cutoff_radius;
        let (f, df) = (
            damping_factor(dist, cut),
            damping_factor_derivative(dist, cut),
        );
        let class = match (i == j, graph.pair_cell(pair) == zero) {
            (true, true) => "same",
            (true, false) => "image",
            _ => "inter",
        };
        if df != 0.0 {
            *windows.entry(format!("{class} d={dist:.6}")).or_default() += 1;
        }
        // Both spins together: the matrix elements do not depend on the spin.
        let mut density = vec![0.0; rho.local_block(Spin::new(0), local).len()];
        for s in 0..n_spin {
            for (x, v) in density.iter_mut().zip(rho.local_block(Spin::new(s), local)) {
                *x += g_s * v;
            }
        }

        // Same-atom block of V_NA: no projector expansion and no damping.
        if class == "same" && input.vna_projector {
            for ik in graph.row_pairs(i) {
                let k = graph.pair_col(ik);
                let t = tau_of(ik);
                if norm(t) == 0.0 {
                    continue;
                }
                let mut value = vec![0.0; density.len()];
                let mut grad = vec![[0.0; 3]; density.len()];
                vna_same_atom_neighbor_with_gradient_add_into(
                    &tables.species_vna[index(i)],
                    &tables.species_vna[index(k)],
                    t,
                    &tables.k_grid_gl,
                    &tables.gaunt,
                    &mut value,
                    &mut grad,
                );
                let mut du = [0.0; 3];
                for (x, g) in density.iter().zip(&grad) {
                    for (d, v) in du.iter_mut().zip(g) {
                        *d += x * v;
                    }
                }
                let label = if k == i {
                    "NA.same.image"
                } else {
                    "NA.same.inter"
                };
                ledger.add(label, &format!("{label}.K"), i.index(), k.index(), du, t);
                // Not part of the term either: the same block as if it were damped like a pair.
                let d_ik = norm(t);
                let cut = tables.species_basis[index(i)].cutoff_radius
                    + tables.species_basis[index(k)].cutoff_radius;
                let trace: f64 = density.iter().zip(&value).map(|(x, v)| x * v).sum();
                let slope = damping_factor_derivative(d_ik, cut);
                if slope != 0.0 {
                    let class = if k == i { "image" } else { "inter" };
                    let label = format!("SAMED:NA.D.{class}");
                    let du_damp = t.map(|x| x / d_ik * slope * trace);
                    ledger.add(&label, &label, i.index(), k.index(), du_damp, t);
                    let label = format!("SAMED:NA.CUT.{class}");
                    let du_cut = du.map(|x| (1.0 - damping_factor(d_ik, cut)) * x);
                    ledger.add(&label, &label, i.index(), k.index(), du_cut, t);
                }
            }
        }

        let mut traces = [0.0; 2];
        for (ik, jk) in graph.common_neighbors(pair) {
            let k = graph.pair_col(ik);
            let (t_ik, t_jk) = (tau_of(ik), tau_of(jk));
            let place = match (norm(t_ik) == 0.0, norm(t_jk) == 0.0) {
                (false, false) => "three",
                _ => "two",
            };
            for (term, trace) in ["NL", "NA"].into_iter().zip(&mut traces) {
                let nonlocal = term == "NL";
                if !nonlocal && !input.vna_projector {
                    continue;
                }
                let weights = if nonlocal {
                    &tables.species_nl[index(k)].channel_energies
                } else {
                    &tables.species_vna[index(k)].channel_inv_c
                };
                if weights.is_empty() {
                    continue;
                }
                let cache = if nonlocal {
                    &mut nl_cache
                } else {
                    &mut na_cache
                };
                for p in [ik, jk] {
                    cache.entry(p).or_insert_with(|| {
                        let a = index(graph.pair_row(p));
                        let n = rho.layout().atom_n_orbitals(graph.pair_row(p)) * weights.len();
                        let mut block = (vec![0.0; n], vec![[0.0; 3]; n]);
                        let r_cut = tables.species_basis[a].cutoff_radius
                            + tables.species_basis[index(k)].cutoff_radius;
                        if nonlocal {
                            projector_overlap_block_with_gradient(
                                &tables.species_basis[a].shells,
                                &tables.species_nl[index(k)].shells,
                                r_cut,
                                tau_of(p),
                                &tables.k_grid_uniform,
                                &tables.gaunt,
                                &mut block.0,
                                &mut block.1,
                            );
                        } else {
                            vna_projector_overlap_block_with_gradient(
                                &tables.species_vna[a].basis_shells_k,
                                &tables.species_vna[index(k)].projector_shells_k,
                                r_cut,
                                tau_of(p),
                                &tables.k_grid_gl,
                                &tables.gaunt,
                                &mut block.0,
                                &mut block.1,
                            );
                        }
                        block
                    });
                }
                let (da, db, h) = contract(&density, &cache[&ik], &cache[&jk], weights, !nonlocal);
                *trace += h;
                for (side, from, du, t) in [("row", i, da, t_ik), ("col", j, db, t_jk)] {
                    // Same-atom V_NA blocks use the direct formula; their projector expansion is
                    // an alternative and not part of the term.
                    let alternative = if !nonlocal && class == "same" {
                        "EXP:"
                    } else {
                        ""
                    };
                    let label = format!("{alternative}{term}.{class}.{place}.{side}");
                    let to = format!("{label}.K");
                    ledger.add(&label, &to, from.index(), k.index(), du.map(|x| f * x), t);
                    if f != 1.0 {
                        // As if the block were damped twice, `(f² - f) ∂H`; not part of the term.
                        let twice = format!("TWICE:{label}");
                        let du_twice = du.map(|x| (f * f - f) * x);
                        ledger.add(&twice, &twice, from.index(), k.index(), du_twice, t);
                        // What the damping takes away; not part of the term.
                        let label = format!("{label}.CUT");
                        let to = format!("{label}.K");
                        let du = du.map(|x| (1.0 - f) * x);
                        ledger.add(&label, &to, from.index(), k.index(), du, t);
                    }
                }
            }
        }
        if df != 0.0 {
            for (term, trace) in ["NL", "NA"].into_iter().zip(traces) {
                let du = tau.map(|x| x / dist * df * trace);
                let label = format!("{term}.D.{class}");
                ledger.add(&label, &label, i.index(), j.index(), du, tau);
                let label = format!("WEIGHTED:{label}");
                ledger.add(&label, &label, i.index(), j.index(), du.map(|x| f * x), tau);
            }
        }
    }

    println!("PROBE {name} windows {windows:?}");
    for (label, s) in &ledger.stress {
        let numbers: Vec<String> = s
            .as_flattened()
            .iter()
            .map(|x| format!("{x:.15e}"))
            .collect();
        println!("PROBE {name} stress {label} {}", numbers.join(" "));
    }
    for (label, forces) in &ledger.force {
        for (atom, [x, y, z]) in forces.iter().enumerate() {
            println!("PROBE {name} force {label} {atom} {x:.15e} {y:.15e} {z:.15e}");
        }
    }
    let (forces, stress) = (run.forces.unwrap(), run.stress.unwrap());
    for (atom, [x, y, z]) in forces.total.iter().enumerate() {
        println!("PROBE {name} force TOTAL {atom} {x:.15e} {y:.15e} {z:.15e}");
    }
    let mut checks = vec![("NL", &stress.nonlocal, &forces.nonlocal)];
    if input.vna_projector {
        checks.push(("NA", &stress.neutral_atom, &forces.neutral_atom));
    }
    for (term, library_stress, library_force) in checks {
        let (s, f) = ledger.sums(term, ".CUT");
        let largest = |a: &[f64], b: &[f64]| {
            a.iter()
                .zip(b)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0, f64::max)
        };
        let ds = largest(s.as_flattened(), library_stress.as_flattened());
        let df = largest(f.as_flattened(), library_force.as_flattened());
        println!("PROBE {name} check {term} stress {ds:.2e} force {df:.2e}");
        // The library also rounds every product of two V_NA overlaps to `f32`; this file does not.
        let bound = if term == "NA" { 1e-7 } else { 1e-12 };
        assert!(ds < bound && df < bound, "{name} {term}: {ds:e} {df:e}");
    }
}

macro_rules! probes {
    ($($test:ident $system:literal),* $(,)?) => {$(
        #[test]
        #[ignore = "diagnostic; requires private fixtures"]
        fn $test() {
            probe($system);
        }
    )*};
}

probes! {
    probe_ndia2 "Ndia2",
    probe_diamond_skew_lsda "Diamond_Skew_LSDA",
    probe_diamond_skew_pbe "Diamond_Skew_PBE",
    probe_graphite4 "Graphite4",
    probe_gaas "GaAs",
    probe_hmn "HMn",
    probe_methane_vna_off "Methane_VNA_off",
    probe_methane "Methane",
    probe_h2 "H2",
    probe_h2o "H2O",
    probe_benzene "Benzene",
    probe_cr2 "Cr2",
    probe_mol_mno "Mol_MnO",
}
