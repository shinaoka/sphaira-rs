use std::path::Path;
use std::sync::{Arc, OnceLock};

use sphaira_atomdata::{BesselParams, SpeciesData};
use sphaira_blocks::{BlockMatrix, col_major_index};
use sphaira_comm::{AtomId, Cell, Comm, SelfComm, SimComm, SpeciesId, Spin};
use sphaira_structure::{AtomPartition, OrbitalLayout, PairGraph, Structure};

use super::*;
use crate::h0::TwoCenterTables;
use crate::neutral_atom::{
    VnaParams, vna_projector_overlap_block, vna_projector_overlap_block_with_gradient,
    vna_same_atom_neighbor_add_into, vna_same_atom_neighbor_with_gradient_add_into,
};
use crate::nonlocal::{projector_overlap_block, projector_overlap_block_with_gradient};
use crate::overlap_kinetic::{
    overlap_and_kinetic_block_on_kgrid, overlap_and_kinetic_block_with_gradient_on_kgrid,
    overlap_block_with_gradient_on_kgrid,
};

mod stress;

fn fixture() -> &'static (Vec<SpeciesData>, TwoCenterTables) {
    static FIXTURE: OnceLock<(Vec<SpeciesData>, TwoCenterTables)> = OnceLock::new();
    FIXTURE.get_or_init(|| {
        let data = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/DFT_DATA19");
        let c = SpeciesData::from_files(
            "C5.0-s1p1",
            false,
            &data.join("PAO"),
            &data.join("VPS/C_PBE19.vps"),
        )
        .unwrap();
        let species = vec![c];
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
        let tables = TwoCenterTables::build_with_params(&species, bessel, vna_params).unwrap();
        (species, tables)
    })
}

fn make_structure_with_lattice(lattice: [[f64; 3]; 3], positions: Vec<[f64; 3]>) -> Structure {
    let n_atoms = positions.len();
    Structure::new(
        lattice,
        positions,
        vec![SpeciesId::new(0); n_atoms],
        vec![[2.0, 2.0]; n_atoms],
    )
    .unwrap()
}

fn make_structure(positions: Vec<[f64; 3]>) -> Structure {
    make_structure_with_lattice(
        [[30.0, 0.0, 0.0], [0.0, 30.0, 0.0], [0.0, 0.0, 30.0]],
        positions,
    )
}

fn pseudo(seed: u64, pair: usize, a: usize, b: usize) -> f64 {
    let mut x = seed
        ^ (pair as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
        ^ (a as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9)
        ^ (b as u64).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^= x >> 31;
    let u = (x >> 11) as f64 / ((1u64 << 53) as f64);
    let base = 0.02 * (2.0 * u - 1.0);
    if a == b { 0.25 + base } else { base }
}

/// Deterministic symmetric real-space matrix: `M_IJ(L) = M_JI(-L)^T`.
fn make_symmetric_matrix(
    graph: Arc<PairGraph>,
    layout: Arc<OrbitalLayout>,
    partition: Arc<AtomPartition>,
    rank: usize,
    n_spin: usize,
    seed: u64,
    spin_scale: [f64; 2],
) -> BlockMatrix<f64> {
    let mut mat =
        BlockMatrix::<f64>::zeros(graph.clone(), layout, partition, rank, n_spin).unwrap();
    let pairs = mat.local_pairs().to_vec();
    for (local_idx, pair) in pairs.into_iter().enumerate() {
        let pt = graph.pair_transpose(pair);
        let (n_i, n_j) = mat.block_shape(pair);
        let (canonical, transposed) = if pair <= pt {
            (pair, false)
        } else {
            (pt, true)
        };
        for (s, &scale) in spin_scale.iter().enumerate().take(n_spin) {
            let blk = mat.local_block_mut(Spin::new(s), local_idx);
            for b in 0..n_j {
                for a in 0..n_i {
                    let val = if pair == pt {
                        let (ka, kb) = if a <= b { (a, b) } else { (b, a) };
                        pseudo(seed, canonical.index(), ka, kb)
                    } else if transposed {
                        pseudo(seed, canonical.index(), b, a)
                    } else {
                        pseudo(seed, canonical.index(), a, b)
                    };
                    blk[col_major_index(a, b, n_i)] = scale * val;
                }
            }
        }
    }
    mat
}

fn contract_energy(mat: &BlockMatrix<f64>, weights: &BlockMatrix<f64>, n_spin: usize) -> f64 {
    let g_s = if n_spin == 1 { 2.0 } else { 1.0 };
    let mut acc = 0.0;
    for s in 0..n_spin {
        let ms = if mat.n_spin() == 1 { 0 } else { s };
        for (&m, &w) in mat
            .spin_values(Spin::new(ms))
            .iter()
            .zip(weights.spin_values(Spin::new(s)))
        {
            acc += m * w;
        }
    }
    g_s * acc
}

fn energy_overlap(
    structure: &Structure,
    graph: Arc<PairGraph>,
    layout: Arc<OrbitalLayout>,
    partition: Arc<AtomPartition>,
    n_spin: usize,
    tables: &TwoCenterTables,
    weights: &BlockMatrix<f64>,
) -> f64 {
    let (s, _) = crate::compute_overlap_and_kinetic(
        structure,
        graph,
        layout,
        partition,
        0,
        n_spin,
        &tables.species_basis,
        &tables.k_grid_uniform,
        &tables.gaunt,
    )
    .unwrap();
    contract_energy(&s, weights, n_spin)
}

fn energy_kinetic(
    structure: &Structure,
    graph: Arc<PairGraph>,
    layout: Arc<OrbitalLayout>,
    partition: Arc<AtomPartition>,
    n_spin: usize,
    tables: &TwoCenterTables,
    weights: &BlockMatrix<f64>,
) -> f64 {
    let (_, t) = crate::compute_overlap_and_kinetic(
        structure,
        graph,
        layout,
        partition,
        0,
        n_spin,
        &tables.species_basis,
        &tables.k_grid_uniform,
        &tables.gaunt,
    )
    .unwrap();
    contract_energy(&t, weights, n_spin)
}

fn energy_vnl(
    structure: &Structure,
    graph: Arc<PairGraph>,
    layout: Arc<OrbitalLayout>,
    partition: Arc<AtomPartition>,
    n_spin: usize,
    tables: &TwoCenterTables,
    weights: &BlockMatrix<f64>,
) -> f64 {
    let vnl = crate::compute_vnl(
        structure,
        graph,
        layout,
        partition,
        0,
        n_spin,
        &tables.species_basis,
        &tables.species_nl,
        &tables.k_grid_uniform,
        &tables.gaunt,
    )
    .unwrap();
    contract_energy(&vnl, weights, n_spin)
}

fn energy_vna(
    structure: &Structure,
    graph: Arc<PairGraph>,
    layout: Arc<OrbitalLayout>,
    partition: Arc<AtomPartition>,
    n_spin: usize,
    tables: &TwoCenterTables,
    weights: &BlockMatrix<f64>,
) -> f64 {
    let vna = crate::compute_vna(
        structure,
        graph,
        layout,
        partition,
        0,
        n_spin,
        &tables.species_basis,
        &tables.species_vna,
        &tables.k_grid_gl,
        &tables.gaunt,
    )
    .unwrap();
    contract_energy(&vna, weights, n_spin)
}

fn first_l1_offset(shells: &[crate::overlap_kinetic::ShellWaveTable]) -> Option<usize> {
    let mut off = 0usize;
    for shell in shells {
        if shell.l == 1 {
            return Some(off);
        }
        off += 2 * shell.l + 1;
    }
    None
}

fn max_abs_residual(residuals: &[f64]) -> f64 {
    assert!(!residuals.is_empty(), "no residuals to check");
    let mut max = 0.0f64;
    for &x in residuals {
        assert!(x.is_finite(), "non-finite residual {x}");
        max = max.max(x.abs());
    }
    max
}

#[test]
fn f32_projector_force_contraction_matches_mixed_precision_oracle() {
    let n_i = 2usize;
    let n_j = 2usize;
    let n_p = 2usize;
    let rho = [0.3, -0.2, 0.15, 0.4];
    let a = [1.2, -0.7, 0.35, 0.9];
    let b = [0.5, 0.8, -0.4, 1.1];
    let da = [
        [0.1, -0.2, 0.3],
        [-0.4, 0.5, 0.6],
        [0.7, -0.8, 0.9],
        [-1.0, 1.1, -1.2],
    ];
    let db = [
        [0.2, 0.3, -0.1],
        [0.4, -0.5, 0.6],
        [-0.7, 0.8, 0.9],
        [1.0, -1.1, 0.2],
    ];
    let weights = [-0.75, 1.25];
    let mut u_buf = Vec::new();
    let mut v_buf = Vec::new();
    let (cik, cjk, tr_h) = contract_projector_derivatives(
        n_i,
        n_j,
        n_p,
        &rho,
        &a,
        &da,
        &b,
        &db,
        &weights,
        VnaOverlapPrecision::F32,
        &mut u_buf,
        &mut v_buf,
    );
    let mut o_cik = [0.0f64; 3];
    let mut o_cjk = [0.0f64; 3];
    let mut o_tr = 0.0f64;
    for bi in 0..n_j {
        for ai in 0..n_i {
            let r = rho[ai + bi * n_i];
            for q in 0..n_p {
                let w = weights[q];
                let av = a[ai + q * n_i] as f32;
                let bv = b[bi + q * n_j] as f32;
                o_tr += r * ((av * bv) as f64) * w;
                for d in 0..3 {
                    let dav = da[ai + q * n_i][d] as f32;
                    let dbv = db[bi + q * n_j][d] as f32;
                    o_cik[d] += r * ((dav * bv) as f64) * w;
                    o_cjk[d] += r * ((av * dbv) as f64) * w;
                }
            }
        }
    }
    for d in 0..3 {
        assert!((cik[d] - o_cik[d]).abs() < 1e-15);
        assert!((cjk[d] - o_cjk[d]).abs() < 1e-15);
    }
    assert!((tr_h - o_tr).abs() < 1e-15);
}

#[test]
fn overlap_kinetic_and_projector_block_gradients_match_finite_differences() {
    let (_, tables) = fixture();
    let c = &tables.species_basis[0];
    let gaunt = &tables.gaunt;
    let n = c.n_orbitals;
    let mut s = vec![0.0; n * n];
    let mut t = vec![0.0; n * n];
    let mut ds = vec![[0.0; 3]; n * n];
    let mut dt = vec![[0.0; 3]; n * n];

    let taus = [
        [0.7, -0.45, 0.85],
        [0.0, 0.0, 1.7],
        [0.0, 0.0, -2.1],
        [0.0, 0.0, 0.0],
    ];
    let h = 1e-6;
    let mut residuals = Vec::new();
    for tau in taus {
        overlap_and_kinetic_block_with_gradient_on_kgrid(
            &c.shells,
            &c.shells,
            c.cutoff_radius * 2.0,
            tau,
            &tables.k_grid_uniform,
            gaunt,
            &mut s,
            &mut t,
            &mut ds,
            &mut dt,
        );
        // s-p_y along z must have a nonzero dS/dtau_y (correct pole limit).
        if tau[0] == 0.0 && tau[1] == 0.0 {
            let idx = col_major_index(0, 2, n);
            assert!(
                ds[idx][1].abs() > 1e-8,
                "s-p_y derivative along z vanished: {:?}",
                ds[idx]
            );
        }
        for axis in 0..3 {
            let mut tp = tau;
            let mut tm = tau;
            tp[axis] += h;
            tm[axis] -= h;
            let mut sp = vec![0.0; n * n];
            let mut tp_t = vec![0.0; n * n];
            let mut sm = vec![0.0; n * n];
            let mut tm_t = vec![0.0; n * n];
            overlap_and_kinetic_block_on_kgrid(
                &c.shells,
                &c.shells,
                c.cutoff_radius * 2.0,
                tp,
                &tables.k_grid_uniform,
                gaunt,
                &mut sp,
                Some(&mut tp_t),
            );
            overlap_and_kinetic_block_on_kgrid(
                &c.shells,
                &c.shells,
                c.cutoff_radius * 2.0,
                tm,
                &tables.k_grid_uniform,
                gaunt,
                &mut sm,
                Some(&mut tm_t),
            );
            for idx in 0..(n * n) {
                residuals.push(ds[idx][axis] - (sp[idx] - sm[idx]) / (2.0 * h));
                residuals.push(dt[idx][axis] - (tp_t[idx] - tm_t[idx]) / (2.0 * h));
            }
        }
    }
    let max_res = max_abs_residual(&residuals);
    eprintln!("S/T block gradient max residual {max_res:.3e}");
    assert!(max_res < 1e-8, "S/T block gradient residual {max_res:.3e}");
}

#[test]
fn nonlocal_and_vna_projector_gradients_match_finite_differences() {
    let (_, tables) = fixture();
    let c_basis = &tables.species_basis[0];
    let nl = &tables.species_nl[0];
    let vna = &tables.species_vna[0];
    let gaunt = &tables.gaunt;
    let n_basis = c_basis.n_orbitals;
    let n_nl = nl.n_channels;
    let n_proj = vna.channel_inv_c.len();
    let h = 1e-6;
    let taus = [[0.6, -0.3, 0.4], [0.0, 0.0, 1.3], [0.0, 0.0, 0.0]];
    let mut residuals = Vec::new();

    for tau in taus {
        let mut val = vec![0.0; n_basis * n_nl];
        let mut grad = vec![[0.0; 3]; n_basis * n_nl];
        projector_overlap_block_with_gradient(
            &c_basis.shells,
            &nl.shells,
            c_basis.cutoff_radius + nl.cutoff_radius,
            tau,
            &tables.k_grid_uniform,
            gaunt,
            &mut val,
            &mut grad,
        );
        if tau[0] == 0.0
            && tau[1] == 0.0
            && let Some(off) = first_l1_offset(&nl.shells)
        {
            let idx = col_major_index(0, off + 1, n_basis);
            assert!(
                grad[idx][1].abs() > 1e-8,
                "nonlocal projector pole derivative vanished: {:?}",
                grad[idx]
            );
        }
        for axis in 0..3 {
            let mut tp = tau;
            let mut tm = tau;
            tp[axis] += h;
            tm[axis] -= h;
            let vp = projector_overlap_block(
                &c_basis.shells,
                &nl.shells,
                c_basis.cutoff_radius + nl.cutoff_radius,
                tp,
                &tables.k_grid_uniform,
                gaunt,
            );
            let vm = projector_overlap_block(
                &c_basis.shells,
                &nl.shells,
                c_basis.cutoff_radius + nl.cutoff_radius,
                tm,
                &tables.k_grid_uniform,
                gaunt,
            );
            for idx in 0..(n_basis * n_nl) {
                residuals.push(grad[idx][axis] - (vp[idx] - vm[idx]) / (2.0 * h));
            }
        }

        let mut vval = vec![0.0; n_basis * n_proj];
        let mut vgrad = vec![[0.0; 3]; n_basis * n_proj];
        vna_projector_overlap_block_with_gradient(
            &vna.basis_shells_k,
            &vna.projector_shells_k,
            vna.cutoff_radius + vna.cutoff_radius,
            tau,
            &tables.k_grid_gl,
            gaunt,
            &mut vval,
            &mut vgrad,
        );
        if tau[0] == 0.0
            && tau[1] == 0.0
            && let Some(off) = first_l1_offset(&vna.projector_shells_k)
        {
            let idx = col_major_index(0, off + 1, n_basis);
            assert!(
                vgrad[idx][1].abs() > 1e-8,
                "V_NA projector pole derivative vanished: {:?}",
                vgrad[idx]
            );
        }
        for axis in 0..3 {
            let mut tp = tau;
            let mut tm = tau;
            tp[axis] += h;
            tm[axis] -= h;
            let vp = vna_projector_overlap_block(
                &vna.basis_shells_k,
                &vna.projector_shells_k,
                vna.cutoff_radius + vna.cutoff_radius,
                tp,
                &tables.k_grid_gl,
                gaunt,
            );
            let vm = vna_projector_overlap_block(
                &vna.basis_shells_k,
                &vna.projector_shells_k,
                vna.cutoff_radius + vna.cutoff_radius,
                tm,
                &tables.k_grid_gl,
                gaunt,
            );
            for idx in 0..(n_basis * n_proj) {
                residuals.push(vgrad[idx][axis] - (vp[idx] - vm[idx]) / (2.0 * h));
            }
        }
    }

    // Same-atom V_NA block gradient (including the pole limit).
    let n_i = n_basis;
    for tau in taus {
        let mut val = vec![0.0; n_i * n_i];
        let mut grad = vec![[0.0; 3]; n_i * n_i];
        vna_same_atom_neighbor_with_gradient_add_into(
            vna,
            vna,
            tau,
            &tables.k_grid_gl,
            gaunt,
            &mut val,
            &mut grad,
        );
        if tau[0] == 0.0 && tau[1] == 0.0 {
            let idx = col_major_index(0, 2, n_i);
            assert!(
                grad[idx][1].abs() > 1e-8,
                "same-atom V_NA pole derivative vanished"
            );
        }
        for axis in 0..3 {
            let mut tp = tau;
            let mut tm = tau;
            tp[axis] += h;
            tm[axis] -= h;
            let mut vp = vec![0.0; n_i * n_i];
            let mut vm = vec![0.0; n_i * n_i];
            vna_same_atom_neighbor_add_into(vna, vna, tp, &tables.k_grid_gl, gaunt, &mut vp);
            vna_same_atom_neighbor_add_into(vna, vna, tm, &tables.k_grid_gl, gaunt, &mut vm);
            for idx in 0..(n_i * n_i) {
                residuals.push(grad[idx][axis] - (vp[idx] - vm[idx]) / (2.0 * h));
            }
        }
    }

    let max_res = max_abs_residual(&residuals);
    eprintln!("projector and same-atom V_NA block gradient max residual {max_res:.3e}");
    assert!(
        max_res < 1e-8,
        "projector block gradient residual {max_res:.3e}"
    );
}

#[test]
fn overlap_block_with_gradient_wrapper_matches() {
    // Exercise the S-only public wrapper used by the projector kernels.
    let (_, tables) = fixture();
    let c = &tables.species_basis[0];
    let n = c.n_orbitals;
    let tau = [0.4, 0.2, -0.7];
    let mut val = vec![0.0; n * n];
    let mut grad = vec![[0.0; 3]; n * n];
    overlap_block_with_gradient_on_kgrid(
        &c.shells,
        &c.shells,
        c.cutoff_radius * 2.0,
        tau,
        &tables.k_grid_uniform,
        &tables.gaunt,
        &mut val,
        &mut grad,
    );
    let mut s_ref = vec![0.0; n * n];
    overlap_and_kinetic_block_on_kgrid(
        &c.shells,
        &c.shells,
        c.cutoff_radius * 2.0,
        tau,
        &tables.k_grid_uniform,
        &tables.gaunt,
        &mut s_ref,
        None,
    );
    for idx in 0..(n * n) {
        assert!((val[idx] - s_ref[idx]).abs() < 1e-14);
    }
}

struct ForceCase {
    structure: Structure,
    lattice: [[f64; 3]; 3],
    positions: Vec<[f64; 3]>,
    graph: Arc<PairGraph>,
    layout: Arc<OrbitalLayout>,
    partition: Arc<AtomPartition>,
    rho: BlockMatrix<f64>,
    epsilon: BlockMatrix<f64>,
}

fn make_force_case(
    positions: Vec<[f64; 3]>,
    n_spin: usize,
    seed_rho: u64,
    seed_eps: u64,
) -> ForceCase {
    make_force_case_with_lattice(
        [[30.0, 0.0, 0.0], [0.0, 30.0, 0.0], [0.0, 0.0, 30.0]],
        positions,
        n_spin,
        seed_rho,
        seed_eps,
    )
}

fn make_force_case_with_lattice(
    lattice: [[f64; 3]; 3],
    positions: Vec<[f64; 3]>,
    n_spin: usize,
    seed_rho: u64,
    seed_eps: u64,
) -> ForceCase {
    let (species, _) = fixture();
    let structure = make_structure_with_lattice(lattice, positions.clone());
    let layout = Arc::new(OrbitalLayout::new(&structure, species).unwrap());
    let graph = Arc::new(PairGraph::from_species(&structure, species).unwrap());
    let partition = Arc::new(AtomPartition::new(&structure, &layout, &graph, 1).unwrap());
    let spin_scale = if n_spin == 1 { [1.0, 1.0] } else { [1.0, 0.82] };
    let rho = make_symmetric_matrix(
        Arc::clone(&graph),
        Arc::clone(&layout),
        Arc::clone(&partition),
        0,
        n_spin,
        seed_rho,
        spin_scale,
    );
    let epsilon = make_symmetric_matrix(
        Arc::clone(&graph),
        Arc::clone(&layout),
        Arc::clone(&partition),
        0,
        n_spin,
        seed_eps,
        spin_scale,
    );
    ForceCase {
        structure,
        lattice,
        positions,
        graph,
        layout,
        partition,
        rho,
        epsilon,
    }
}

fn displaced_case(case: &ForceCase, atom: usize, axis: usize, delta: f64) -> Structure {
    let mut pos = case.positions.clone();
    pos[atom][axis] += delta;
    make_structure_with_lattice(case.lattice, pos)
}

fn sum_forces(forces: &[[f64; 3]]) -> [f64; 3] {
    let mut s = [0.0; 3];
    for f in forces {
        for d in 0..3 {
            s[d] += f[d];
        }
    }
    s
}

fn assert_sum_zero(name: &str, forces: &[[f64; 3]]) {
    let s = sum_forces(forces);
    let max = max_abs_residual(&s);
    assert!(max < 1e-10, "{name}: force sum residual {max:.3e}");
}

#[test]
fn fixed_rho_pulay_and_kinetic_forces_match_finite_differences() {
    let (_, tables) = fixture();
    let case = make_force_case(
        vec![[0.0, 0.0, 0.0], [1.9, 0.2, 0.1], [0.4, 2.1, 0.3]],
        1,
        11,
        23,
    );
    let n_spin = 1;
    let h = 1e-5;
    let pulay = compute_pulay_forces(
        &SelfComm,
        &case.structure,
        Arc::clone(&case.graph),
        Arc::clone(&case.layout),
        Arc::clone(&case.partition),
        n_spin,
        &tables.species_basis,
        &tables.k_grid_uniform,
        &tables.gaunt,
        &case.epsilon,
    )
    .unwrap();
    let kinetic = compute_kinetic_forces(
        &SelfComm,
        &case.structure,
        Arc::clone(&case.graph),
        Arc::clone(&case.layout),
        Arc::clone(&case.partition),
        n_spin,
        &tables.species_basis,
        &tables.k_grid_uniform,
        &tables.gaunt,
        &case.rho,
    )
    .unwrap();
    assert_sum_zero("pulay", &pulay);
    assert_sum_zero("kinetic", &kinetic);

    let mut residuals = Vec::new();
    for atom in [0usize, 2] {
        for axis in 0..3 {
            let sp = displaced_case(&case, atom, axis, h);
            let sm = displaced_case(&case, atom, axis, -h);
            let es_p = energy_overlap(
                &sp,
                Arc::clone(&case.graph),
                Arc::clone(&case.layout),
                Arc::clone(&case.partition),
                n_spin,
                tables,
                &case.epsilon,
            );
            let es_m = energy_overlap(
                &sm,
                Arc::clone(&case.graph),
                Arc::clone(&case.layout),
                Arc::clone(&case.partition),
                n_spin,
                tables,
                &case.epsilon,
            );
            // Pulay force = +d/dR [g_s Tr(epsilon S)].
            let fd_pulay = (es_p - es_m) / (2.0 * h);
            residuals.push(pulay[atom][axis] - fd_pulay);

            let et_p = energy_kinetic(
                &sp,
                Arc::clone(&case.graph),
                Arc::clone(&case.layout),
                Arc::clone(&case.partition),
                n_spin,
                tables,
                &case.rho,
            );
            let et_m = energy_kinetic(
                &sm,
                Arc::clone(&case.graph),
                Arc::clone(&case.layout),
                Arc::clone(&case.partition),
                n_spin,
                tables,
                &case.rho,
            );
            let fd_kinetic = -(et_p - et_m) / (2.0 * h);
            residuals.push(kinetic[atom][axis] - fd_kinetic);
        }
    }
    let max_res = max_abs_residual(&residuals);
    eprintln!("fixed-rho Pulay/kinetic force max residual {max_res:.3e} Ha/bohr");
    assert!(
        max_res < 1e-7,
        "fixed-rho Pulay/kinetic force residual {max_res:.3e} Ha/bohr"
    );
}

#[test]
fn fixed_rho_vnl_and_vna_forces_match_finite_differences() {
    let (_, tables) = fixture();
    let case = make_force_case(
        vec![[0.0, 0.0, 0.0], [1.9, 0.2, 0.1], [0.4, 2.1, 0.3]],
        1,
        37,
        51,
    );
    let n_spin = 1;
    let h = 1e-5;
    let vnl = compute_vnl_forces(
        &SelfComm,
        &case.structure,
        Arc::clone(&case.graph),
        Arc::clone(&case.layout),
        Arc::clone(&case.partition),
        n_spin,
        &tables.species_basis,
        &tables.species_nl,
        &tables.k_grid_uniform,
        &tables.gaunt,
        &case.rho,
    )
    .unwrap();
    let vna = compute_vna_forces(
        &SelfComm,
        &case.structure,
        Arc::clone(&case.graph),
        Arc::clone(&case.layout),
        Arc::clone(&case.partition),
        n_spin,
        &tables.species_basis,
        &tables.species_vna,
        &tables.k_grid_gl,
        &tables.gaunt,
        &case.rho,
    )
    .unwrap();
    assert_sum_zero("V_NL", &vnl);
    assert_sum_zero("V_NA", &vna);

    let mut residuals = Vec::new();
    for atom in 0..3 {
        for axis in 0..3 {
            let sp = displaced_case(&case, atom, axis, h);
            let sm = displaced_case(&case, atom, axis, -h);
            let evnl_p = energy_vnl(
                &sp,
                Arc::clone(&case.graph),
                Arc::clone(&case.layout),
                Arc::clone(&case.partition),
                n_spin,
                tables,
                &case.rho,
            );
            let evnl_m = energy_vnl(
                &sm,
                Arc::clone(&case.graph),
                Arc::clone(&case.layout),
                Arc::clone(&case.partition),
                n_spin,
                tables,
                &case.rho,
            );
            residuals.push(vnl[atom][axis] + (evnl_p - evnl_m) / (2.0 * h));

            let evna_p = energy_vna(
                &sp,
                Arc::clone(&case.graph),
                Arc::clone(&case.layout),
                Arc::clone(&case.partition),
                n_spin,
                tables,
                &case.rho,
            );
            let evna_m = energy_vna(
                &sm,
                Arc::clone(&case.graph),
                Arc::clone(&case.layout),
                Arc::clone(&case.partition),
                n_spin,
                tables,
                &case.rho,
            );
            residuals.push(vna[atom][axis] + (evna_p - evna_m) / (2.0 * h));
        }
    }
    let max_res = max_abs_residual(&residuals);
    eprintln!("fixed-rho V_NL/V_NA force max residual {max_res:.3e} Ha/bohr");
    assert!(
        max_res < 1e-7,
        "fixed-rho V_NL/V_NA force residual {max_res:.3e} Ha/bohr"
    );
}

#[test]
fn vnl_and_vna_forces_include_damping_derivative_inside_transition() {
    let (_, tables) = fixture();
    // Pair (0, 1) is at d = 9.5 bohr, inside the C-C damping interval (9, 10); atom 2 sits near
    // the midpoint as a common neighbor so both projector factors are nonzero.
    let case = make_force_case(
        vec![[0.0, 0.0, 0.0], [9.5, 0.0, 0.0], [4.75, 1.5, 0.0]],
        1,
        61,
        73,
    );
    let n_spin = 1;
    let h = 1e-5;
    let vnl = compute_vnl_forces(
        &SelfComm,
        &case.structure,
        Arc::clone(&case.graph),
        Arc::clone(&case.layout),
        Arc::clone(&case.partition),
        n_spin,
        &tables.species_basis,
        &tables.species_nl,
        &tables.k_grid_uniform,
        &tables.gaunt,
        &case.rho,
    )
    .unwrap();
    let vna = compute_vna_forces(
        &SelfComm,
        &case.structure,
        Arc::clone(&case.graph),
        Arc::clone(&case.layout),
        Arc::clone(&case.partition),
        n_spin,
        &tables.species_basis,
        &tables.species_vna,
        &tables.k_grid_gl,
        &tables.gaunt,
        &case.rho,
    )
    .unwrap();
    assert_sum_zero("V_NL damping", &vnl);
    assert_sum_zero("V_NA damping", &vna);

    let mut residuals = Vec::new();
    for atom in 0..3 {
        for axis in 0..3 {
            let sp = displaced_case(&case, atom, axis, h);
            let sm = displaced_case(&case, atom, axis, -h);
            let evnl_p = energy_vnl(
                &sp,
                Arc::clone(&case.graph),
                Arc::clone(&case.layout),
                Arc::clone(&case.partition),
                n_spin,
                tables,
                &case.rho,
            );
            let evnl_m = energy_vnl(
                &sm,
                Arc::clone(&case.graph),
                Arc::clone(&case.layout),
                Arc::clone(&case.partition),
                n_spin,
                tables,
                &case.rho,
            );
            residuals.push(vnl[atom][axis] + (evnl_p - evnl_m) / (2.0 * h));

            let evna_p = energy_vna(
                &sp,
                Arc::clone(&case.graph),
                Arc::clone(&case.layout),
                Arc::clone(&case.partition),
                n_spin,
                tables,
                &case.rho,
            );
            let evna_m = energy_vna(
                &sm,
                Arc::clone(&case.graph),
                Arc::clone(&case.layout),
                Arc::clone(&case.partition),
                n_spin,
                tables,
                &case.rho,
            );
            residuals.push(vna[atom][axis] + (evna_p - evna_m) / (2.0 * h));
        }
    }
    let max_res = max_abs_residual(&residuals);
    eprintln!("damping-interval V_NL/V_NA force max residual {max_res:.3e} Ha/bohr");
    assert!(
        max_res < 1e-7,
        "damping-interval force residual {max_res:.3e} Ha/bohr"
    );
}

#[test]
fn combined_twocenter_forces_match_finite_difference_of_total_fixed_rho_energy() {
    let (_, tables) = fixture();
    let n_spin = 2;
    let case = make_force_case(
        vec![[0.0, 0.0, 0.0], [1.9, 0.2, 0.1], [0.4, 2.1, 0.3]],
        n_spin,
        91,
        107,
    );
    let h = 1e-5;
    let pulay = compute_pulay_forces(
        &SelfComm,
        &case.structure,
        Arc::clone(&case.graph),
        Arc::clone(&case.layout),
        Arc::clone(&case.partition),
        n_spin,
        &tables.species_basis,
        &tables.k_grid_uniform,
        &tables.gaunt,
        &case.epsilon,
    )
    .unwrap();
    let kinetic = compute_kinetic_forces(
        &SelfComm,
        &case.structure,
        Arc::clone(&case.graph),
        Arc::clone(&case.layout),
        Arc::clone(&case.partition),
        n_spin,
        &tables.species_basis,
        &tables.k_grid_uniform,
        &tables.gaunt,
        &case.rho,
    )
    .unwrap();
    let vnl = compute_vnl_forces(
        &SelfComm,
        &case.structure,
        Arc::clone(&case.graph),
        Arc::clone(&case.layout),
        Arc::clone(&case.partition),
        n_spin,
        &tables.species_basis,
        &tables.species_nl,
        &tables.k_grid_uniform,
        &tables.gaunt,
        &case.rho,
    )
    .unwrap();
    let vna = compute_vna_forces(
        &SelfComm,
        &case.structure,
        Arc::clone(&case.graph),
        Arc::clone(&case.layout),
        Arc::clone(&case.partition),
        n_spin,
        &tables.species_basis,
        &tables.species_vna,
        &tables.k_grid_gl,
        &tables.gaunt,
        &case.rho,
    )
    .unwrap();
    let combined: Vec<[f64; 3]> = (0..3)
        .map(|i| {
            [
                pulay[i][0] + kinetic[i][0] + vnl[i][0] + vna[i][0],
                pulay[i][1] + kinetic[i][1] + vnl[i][1] + vna[i][1],
                pulay[i][2] + kinetic[i][2] + vnl[i][2] + vna[i][2],
            ]
        })
        .collect();
    assert_sum_zero("combined twocenter", &combined);

    let total_energy = |structure: &Structure| -> f64 {
        let et = energy_kinetic(
            structure,
            Arc::clone(&case.graph),
            Arc::clone(&case.layout),
            Arc::clone(&case.partition),
            n_spin,
            tables,
            &case.rho,
        );
        let enl = energy_vnl(
            structure,
            Arc::clone(&case.graph),
            Arc::clone(&case.layout),
            Arc::clone(&case.partition),
            n_spin,
            tables,
            &case.rho,
        );
        let ena = energy_vna(
            structure,
            Arc::clone(&case.graph),
            Arc::clone(&case.layout),
            Arc::clone(&case.partition),
            n_spin,
            tables,
            &case.rho,
        );
        let es = energy_overlap(
            structure,
            Arc::clone(&case.graph),
            Arc::clone(&case.layout),
            Arc::clone(&case.partition),
            n_spin,
            tables,
            &case.epsilon,
        );
        et + enl + ena - es
    };

    let mut residuals = Vec::new();
    for (atom, force) in combined.iter().enumerate().take(3) {
        for (axis, &value) in force.iter().enumerate() {
            let sp = displaced_case(&case, atom, axis, h);
            let sm = displaced_case(&case, atom, axis, -h);
            let fd = -(total_energy(&sp) - total_energy(&sm)) / (2.0 * h);
            residuals.push(value - fd);
        }
    }
    let max_res = max_abs_residual(&residuals);
    eprintln!("combined fixed-rho force max residual {max_res:.3e} Ha/bohr");
    assert!(
        max_res < 1e-7,
        "combined fixed-rho force residual {max_res:.3e} Ha/bohr"
    );
}

#[test]
fn twocenter_forces_are_rank_independent_and_bitwise_repeatable() {
    let (species, tables) = fixture();
    let positions = vec![[0.0, 0.0, 0.0], [1.9, 0.2, 0.1], [0.4, 2.1, 0.3]];
    let structure = make_structure(positions.clone());
    let layout = Arc::new(OrbitalLayout::new(&structure, species).unwrap());
    let graph = Arc::new(PairGraph::from_species(&structure, species).unwrap());
    let n_spin = 1;

    let compute = |comm: &SimComm, part: &Arc<AtomPartition>| -> Vec<Vec<[f64; 3]>> {
        let rank = comm.rank();
        let rho = make_symmetric_matrix(
            Arc::clone(&graph),
            Arc::clone(&layout),
            Arc::clone(part),
            rank,
            n_spin,
            131,
            [1.0, 1.0],
        );
        let epsilon = make_symmetric_matrix(
            Arc::clone(&graph),
            Arc::clone(&layout),
            Arc::clone(part),
            rank,
            n_spin,
            149,
            [1.0, 1.0],
        );
        let pulay = compute_pulay_forces(
            comm,
            &structure,
            Arc::clone(&graph),
            Arc::clone(&layout),
            Arc::clone(part),
            n_spin,
            &tables.species_basis,
            &tables.k_grid_uniform,
            &tables.gaunt,
            &epsilon,
        )
        .unwrap();
        let kinetic = compute_kinetic_forces(
            comm,
            &structure,
            Arc::clone(&graph),
            Arc::clone(&layout),
            Arc::clone(part),
            n_spin,
            &tables.species_basis,
            &tables.k_grid_uniform,
            &tables.gaunt,
            &rho,
        )
        .unwrap();
        let vnl = compute_vnl_forces(
            comm,
            &structure,
            Arc::clone(&graph),
            Arc::clone(&layout),
            Arc::clone(part),
            n_spin,
            &tables.species_basis,
            &tables.species_nl,
            &tables.k_grid_uniform,
            &tables.gaunt,
            &rho,
        )
        .unwrap();
        let vna = compute_vna_forces(
            comm,
            &structure,
            Arc::clone(&graph),
            Arc::clone(&layout),
            Arc::clone(part),
            n_spin,
            &tables.species_basis,
            &tables.species_vna,
            &tables.k_grid_gl,
            &tables.gaunt,
            &rho,
        )
        .unwrap();
        vec![pulay, kinetic, vnl, vna]
    };

    let part1 = Arc::new(AtomPartition::new(&structure, &layout, &graph, 1).unwrap());
    let ref_run = SimComm::run(1, |comm| compute(comm, &part1));
    let ref_forces = &ref_run[0];
    for (term, forces) in ref_forces.iter().enumerate() {
        assert_sum_zero(&format!("rank-1 term {term}"), forces);
    }

    for p in [1usize, 2, 3, 4, 5] {
        let part = if p == 1 {
            Arc::clone(&part1)
        } else {
            Arc::new(AtomPartition::new(&structure, &layout, &graph, p).unwrap())
        };
        let runs = SimComm::run(p, |comm| compute(comm, &part));
        let repeat = SimComm::run(p, |comm| compute(comm, &part));
        // Every rank count is bitwise repeatable across runs, and all ranks agree bitwise.
        for (rank, rank_forces) in runs.iter().enumerate() {
            for (term, forces) in rank_forces.iter().enumerate() {
                for (atom, force) in forces.iter().enumerate() {
                    for (axis, &value) in force.iter().enumerate() {
                        assert!(value.is_finite(), "P={p} non-finite force");
                        assert_eq!(
                            value.to_bits(),
                            repeat[rank][term][atom][axis].to_bits(),
                            "P={p} term {term} atom {atom} axis {axis} changed between identical runs"
                        );
                        assert_eq!(
                            runs[0][term][atom][axis].to_bits(),
                            value.to_bits(),
                            "P={p} rank={rank} term {term} atom {atom} axis {axis} differs across ranks"
                        );
                    }
                }
            }
        }
        // One and several ranks agree to rounding.
        let mut max_diff = 0.0f64;
        for (term, forces) in runs[0].iter().enumerate() {
            for (atom, force) in forces.iter().enumerate() {
                for (axis, &value) in force.iter().enumerate() {
                    let reference = ref_forces[term][atom][axis];
                    assert!(reference.is_finite(), "P=1 non-finite force");
                    let difference = value - reference;
                    // `f64::max` drops a NaN, so it must not reach the fold below.
                    assert!(
                        difference.is_finite(),
                        "P={p} term {term} atom {atom} axis {axis}: non-finite difference {difference}"
                    );
                    max_diff = max_diff.max(difference.abs());
                }
            }
        }
        eprintln!("P={p} max force difference from P=1: {max_diff:.3e}");
        assert!(
            max_diff < 1e-12,
            "P={p} force difference from P=1: {max_diff:.3e}"
        );
    }
}

#[test]
fn same_atom_vna_force_on_neighbor_atom_matches_finite_difference() {
    // Directly exercise the same-atom V_NA block force contribution on the neighbor atom K.
    let (species, tables) = fixture();
    let positions = vec![[0.0, 0.0, 0.0], [1.6, 0.3, -0.2], [0.2, 2.2, 0.4]];
    let structure = make_structure(positions.clone());
    let layout = Arc::new(OrbitalLayout::new(&structure, species).unwrap());
    let graph = Arc::new(PairGraph::from_species(&structure, species).unwrap());
    let partition = Arc::new(AtomPartition::new(&structure, &layout, &graph, 1).unwrap());
    let n_spin = 1;
    let rho = make_symmetric_matrix(
        Arc::clone(&graph),
        Arc::clone(&layout),
        Arc::clone(&partition),
        0,
        n_spin,
        211,
        [1.0, 1.0],
    );
    let forces = compute_vna_forces(
        &SelfComm,
        &structure,
        Arc::clone(&graph),
        Arc::clone(&layout),
        Arc::clone(&partition),
        n_spin,
        &tables.species_basis,
        &tables.species_vna,
        &tables.k_grid_gl,
        &tables.gaunt,
        &rho,
    )
    .unwrap();
    let h = 1e-5;
    let mut residuals = Vec::new();
    for atom in 1..3 {
        for axis in 0..3 {
            let mut pp = positions.clone();
            let mut pm = positions.clone();
            pp[atom][axis] += h;
            pm[atom][axis] -= h;
            let sp = make_structure(pp);
            let sm = make_structure(pm);
            let ep = energy_vna(
                &sp,
                Arc::clone(&graph),
                Arc::clone(&layout),
                Arc::clone(&partition),
                n_spin,
                tables,
                &rho,
            );
            let em = energy_vna(
                &sm,
                Arc::clone(&graph),
                Arc::clone(&layout),
                Arc::clone(&partition),
                n_spin,
                tables,
                &rho,
            );
            residuals.push(forces[atom][axis] + (ep - em) / (2.0 * h));
        }
    }
    let max_res = max_abs_residual(&residuals);
    eprintln!("same-atom V_NA neighbor force max residual {max_res:.3e} Ha/bohr");
    assert!(
        max_res < 1e-7,
        "same-atom V_NA neighbor force residual {max_res:.3e} Ha/bohr"
    );
}

#[test]
fn periodic_image_forces_match_finite_difference() {
    let (_, tables) = fixture();
    let lattice = [[4.5, 0.0, 0.0], [0.0, 4.5, 0.0], [0.0, 0.0, 4.5]];
    let case =
        make_force_case_with_lattice(lattice, vec![[0.4, 0.3, 0.2], [1.7, 1.0, 0.6]], 1, 307, 331);
    let zero = Cell::new([0, 0, 0]);
    assert!(
        case.graph
            .row_pairs(AtomId::new(0))
            .any(|p| case.graph.pair_col(p) == AtomId::new(0) && case.graph.pair_cell(p) != zero),
        "periodic test must contain a nonzero-cell self-image pair"
    );
    assert!(
        case.graph
            .row_pairs(AtomId::new(0))
            .any(|p| case.graph.pair_col(p) == AtomId::new(1)),
        "periodic test must contain distinct-atom pairs"
    );
    let n_spin = 1;
    let pulay = compute_pulay_forces(
        &SelfComm,
        &case.structure,
        Arc::clone(&case.graph),
        Arc::clone(&case.layout),
        Arc::clone(&case.partition),
        n_spin,
        &tables.species_basis,
        &tables.k_grid_uniform,
        &tables.gaunt,
        &case.epsilon,
    )
    .unwrap();
    let kinetic = compute_kinetic_forces(
        &SelfComm,
        &case.structure,
        Arc::clone(&case.graph),
        Arc::clone(&case.layout),
        Arc::clone(&case.partition),
        n_spin,
        &tables.species_basis,
        &tables.k_grid_uniform,
        &tables.gaunt,
        &case.rho,
    )
    .unwrap();
    let vnl = compute_vnl_forces(
        &SelfComm,
        &case.structure,
        Arc::clone(&case.graph),
        Arc::clone(&case.layout),
        Arc::clone(&case.partition),
        n_spin,
        &tables.species_basis,
        &tables.species_nl,
        &tables.k_grid_uniform,
        &tables.gaunt,
        &case.rho,
    )
    .unwrap();
    let vna = compute_vna_forces(
        &SelfComm,
        &case.structure,
        Arc::clone(&case.graph),
        Arc::clone(&case.layout),
        Arc::clone(&case.partition),
        n_spin,
        &tables.species_basis,
        &tables.species_vna,
        &tables.k_grid_gl,
        &tables.gaunt,
        &case.rho,
    )
    .unwrap();
    assert_sum_zero("periodic pulay", &pulay);
    assert_sum_zero("periodic kinetic", &kinetic);
    assert_sum_zero("periodic V_NL", &vnl);
    assert_sum_zero("periodic V_NA", &vna);
    let combined: Vec<[f64; 3]> = (0..2)
        .map(|i| {
            [
                pulay[i][0] + kinetic[i][0] + vnl[i][0] + vna[i][0],
                pulay[i][1] + kinetic[i][1] + vnl[i][1] + vna[i][1],
                pulay[i][2] + kinetic[i][2] + vnl[i][2] + vna[i][2],
            ]
        })
        .collect();
    let total_energy = |structure: &Structure| -> f64 {
        let et = energy_kinetic(
            structure,
            Arc::clone(&case.graph),
            Arc::clone(&case.layout),
            Arc::clone(&case.partition),
            n_spin,
            tables,
            &case.rho,
        );
        let enl = energy_vnl(
            structure,
            Arc::clone(&case.graph),
            Arc::clone(&case.layout),
            Arc::clone(&case.partition),
            n_spin,
            tables,
            &case.rho,
        );
        let ena = energy_vna(
            structure,
            Arc::clone(&case.graph),
            Arc::clone(&case.layout),
            Arc::clone(&case.partition),
            n_spin,
            tables,
            &case.rho,
        );
        let es = energy_overlap(
            structure,
            Arc::clone(&case.graph),
            Arc::clone(&case.layout),
            Arc::clone(&case.partition),
            n_spin,
            tables,
            &case.epsilon,
        );
        et + enl + ena - es
    };
    let h = 1e-5;
    let mut residuals = Vec::new();
    for (axis, &value) in combined[0].iter().enumerate() {
        let sp = displaced_case(&case, 0, axis, h);
        let sm = displaced_case(&case, 0, axis, -h);
        let fd = -(total_energy(&sp) - total_energy(&sm)) / (2.0 * h);
        residuals.push(value - fd);
    }
    let max_res = max_abs_residual(&residuals);
    eprintln!("periodic combined force max residual {max_res:.3e} Ha/bohr");
    assert!(
        max_res < 1e-7,
        "periodic combined force residual {max_res:.3e} Ha/bohr"
    );
}

/// Invalid input on one rank only must reach every rank as an error: a rank that returned before
/// the collective would leave the others waiting in it (here `SimComm` panics instead).
#[test]
fn one_rank_validation_failure_is_reported_on_every_rank() {
    use crate::error::TwoCenterError;
    use crate::{compute_pair_energy, compute_pair_energy_forces, compute_screening_factors};
    use sphaira_structure::FrozenSettings;

    let (species, tables) = fixture();
    let structure = make_structure(vec![[0.0, 0.0, 0.0], [1.6, 0.3, -0.2], [0.2, 2.2, 0.4]]);
    let layout = Arc::new(OrbitalLayout::new(&structure, species).unwrap());
    let graph = Arc::new(PairGraph::from_species(&structure, species).unwrap());
    let screening = compute_screening_factors(&tables.electrostatics).unwrap();
    let frozen = FrozenSettings::new(None, None, species.len(), Some(screening)).unwrap();
    let bad_rank = 1;
    // Four ranks for three atoms: one rank also owns no rows.
    // The bad input is either missing species tables, or a weight matrix of another rank (which the
    // pair energies do not take).
    for (p, wrong_matrix) in [(2usize, false), (4, false), (2, true), (4, true)] {
        let part = Arc::new(AtomPartition::new(&structure, &layout, &graph, p).unwrap());
        let results = SimComm::run(p, |comm| {
            let bad = comm.rank() == bad_rank && !wrong_matrix;
            let matrix_rank = if comm.rank() == bad_rank && wrong_matrix {
                0
            } else {
                comm.rank()
            };
            let n_basis = if bad { 0 } else { tables.species_basis.len() };
            let n_nl = if bad { 0 } else { tables.species_nl.len() };
            let n_vna = if bad { 0 } else { tables.species_vna.len() };
            let n_electro = if bad { 0 } else { tables.electrostatics.len() };
            let m = make_symmetric_matrix(
                Arc::clone(&graph),
                Arc::clone(&layout),
                Arc::clone(&part),
                matrix_rank,
                1,
                131,
                [1.0, 1.0],
            );
            let (g, l, a) = (
                || Arc::clone(&graph),
                || Arc::clone(&layout),
                || Arc::clone(&part),
            );
            let electro = &tables.electrostatics[..n_electro];
            [
                compute_pulay_forces(
                    comm,
                    &structure,
                    g(),
                    l(),
                    a(),
                    1,
                    &tables.species_basis[..n_basis],
                    &tables.k_grid_uniform,
                    &tables.gaunt,
                    &m,
                )
                .err(),
                compute_kinetic_forces(
                    comm,
                    &structure,
                    g(),
                    l(),
                    a(),
                    1,
                    &tables.species_basis[..n_basis],
                    &tables.k_grid_uniform,
                    &tables.gaunt,
                    &m,
                )
                .err(),
                compute_vnl_forces(
                    comm,
                    &structure,
                    g(),
                    l(),
                    a(),
                    1,
                    &tables.species_basis,
                    &tables.species_nl[..n_nl],
                    &tables.k_grid_uniform,
                    &tables.gaunt,
                    &m,
                )
                .err(),
                compute_vna_forces(
                    comm,
                    &structure,
                    g(),
                    l(),
                    a(),
                    1,
                    &tables.species_basis,
                    &tables.species_vna[..n_vna],
                    &tables.k_grid_gl,
                    &tables.gaunt,
                    &m,
                )
                .err(),
                compute_pair_energy(&structure, &graph, &part, electro, &frozen, comm).err(),
                compute_pair_energy_forces(&structure, &graph, &part, electro, &frozen, comm).err(),
            ]
        });
        for (rank, errors) in results.iter().enumerate() {
            let n_terms = if wrong_matrix { 4 } else { 6 };
            for (term, error) in errors.iter().take(n_terms).enumerate() {
                let error = error.as_ref().expect("every rank reports the failure");
                assert_eq!(
                    matches!(error, TwoCenterError::PeerRankFailed),
                    rank != bad_rank,
                    "P={p} wrong_matrix={wrong_matrix} rank={rank} term={term}: {error}"
                );
            }
        }
    }
}
