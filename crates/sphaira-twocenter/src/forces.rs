//! Analytic two- and three-center force and stress terms in the `sphaira-twocenter` crate
//! (`energy-force.md`, "Forces": "Derivatives of matrix elements", "Derivatives of screened
//! interatomic terms"; `two-center-overlap-kinetic.md`, "Derivatives with respect to the
//! interatomic vector"; `nonlocal-pseudopotential.md` §6; `neutral-atom.md` §7.1–§7.2; "Stress":
//! "Contributions of each term", "Relation to the force kernels").
//!
//! Every driver returns `F_K = -∂U/∂R_K` (Hartree/bohr), one `[f64; 3]` per atom in `Structure`
//! order, for one energy term:
//!
//! * [`compute_pulay_forces`] — overlap Pulay term `+g_s Σ_σ Σ_pairs ε^σ ∂S/∂R_K`;
//! * [`compute_kinetic_forces`] — kinetic matrix elements `-g_s Σ_σ Σ_pairs ρ^σ ∂T/∂R_K`;
//! * [`compute_vnl_forces`] — nonlocal pseudopotential `-g_s Σ_σ Σ_pairs ρ^σ ∂V_NL/∂R_K`,
//!   including the force on the third atom `K` and the damping derivative;
//! * [`compute_vna_forces`] — neutral-atom potential `-g_s Σ_σ Σ_pairs ρ^σ ∂V_NA/∂R_K`,
//!   including both projector-expansion blocks (with the force on the third atom `K` and the
//!   truncation derivative) and same-atom blocks.
//!
//! Each driver has a `*_forces_and_stress` form that also returns the strain derivative
//! `Σ_γη = ∂U/∂ε_γη` (Hartree, not symmetrized, first index the direction `γ` of the derivative)
//! from the same pass: every two-center factor adds `(∂U/∂τ_γ) τ_η` with its own interatomic vector
//! `τ`. Pairs of an atom with its own periodic image (`J = I`, `L ≠ 0`) give no force, but they do
//! contribute to the stress; the forces-only form does not evaluate the blocks only they need.
//!
//! Each rank loops over its own rows, accumulates into an array over all atoms, and combines the
//! arrays with [`Comm::allreduce_ordered`]. The only other communication is an agreement on the input
//! validation, so an error on one rank is returned on every rank. Values and gradients of the
//! block kernels come from the same evaluation (`eval_overlap_block` /
//! `eval_vna_same_atom_neighbor_add_into`); no derivative [`BlockMatrix`] is stored.

use std::sync::Arc;

use sphaira_blocks::BlockMatrix;
use sphaira_comm::{Cell, Comm, Spin};
use sphaira_structure::{AtomPartition, OrbitalLayout, PairGraph, Structure};

use crate::derivative::strain_derivative_add_into;
use crate::error::{TwoCenterError, agree_result};
use crate::gaunt::{RealGauntTable, damping_factor, damping_factor_derivative};
use crate::neutral_atom::{
    VnaOverlapPrecision, VnaSameAtomScratch, VnaSpeciesTable, eval_vna_same_atom_neighbor_add_into,
};
use crate::nonlocal::NonlocalSpeciesTable;
use crate::overlap_kinetic::{
    OverlapBlockScratch, QuadratureGrid, SpeciesBasisWaveTables, eval_overlap_block,
    validate_species_tables,
};

#[cfg(test)]
mod tests;

/// Rank-local sums of one energy term over the owned rows.
struct DerivativeSums {
    /// Force on every atom.
    forces: Vec<[f64; 3]>,
    /// Strain derivative, if requested.
    stress: Option<[[f64; 3]; 3]>,
}

impl DerivativeSums {
    fn new(n_atoms: usize, with_stress: bool) -> Self {
        Self {
            forces: vec![[0.0; 3]; n_atoms],
            stress: with_stress.then_some([[0.0; 3]; 3]),
        }
    }

    /// Adds `scale · (∂U/∂τ_γ) τ_η` to the stress, if requested.
    fn add_stress(&mut self, scale: f64, du_dtau: [f64; 3], tau: [f64; 3]) {
        if let Some(stress) = &mut self.stress {
            strain_derivative_add_into(stress, du_dtau.map(|g| scale * g), tau);
        }
    }

    /// Deterministic ordered all-reduce of the forces and, if requested, the stress (zero
    /// otherwise), in one collective.
    fn reduce<C: Comm>(self, comm: &C) -> (Vec<[f64; 3]>, [[f64; 3]; 3]) {
        let n_atoms = self.forces.len();
        let mut stress = [[0.0f64; 3]; 3];
        if n_atoms == 0 {
            return (Vec::new(), stress);
        }
        let mut flat = self.forces.into_flattened();
        if let Some(local) = &self.stress {
            flat.extend_from_slice(local.as_flattened());
        }
        let mut global = vec![0.0f64; flat.len()];
        comm.allreduce_ordered(&flat, &mut global);
        let (forces, rest) = global.split_at(3 * n_atoms);
        if self.stress.is_some() {
            stress.as_flattened_mut().copy_from_slice(rest);
        }
        (forces.as_chunks::<3>().0.to_vec(), stress)
    }
}

fn ensure_f64(buf: &mut Vec<f64>, len: usize) -> &mut [f64] {
    if buf.len() < len {
        buf.resize(len, 0.0);
    }
    &mut buf[..len]
}

fn ensure_vec3(buf: &mut Vec<[f64; 3]>, len: usize) -> &mut [[f64; 3]] {
    if buf.len() < len {
        buf.resize(len, [0.0; 3]);
    }
    &mut buf[..len]
}

#[allow(clippy::too_many_arguments)]
// INVARIANT: driver validation takes explicit immutable inputs per data-structures §9.
fn validate_force_inputs<C: Comm>(
    comm: &C,
    structure: &Structure,
    graph: &Arc<PairGraph>,
    layout: &Arc<OrbitalLayout>,
    partition: &Arc<AtomPartition>,
    n_spin: usize,
    species_basis: &[SpeciesBasisWaveTables],
    weights: &BlockMatrix<f64>,
    weights_name: &str,
) -> Result<(), TwoCenterError> {
    if n_spin != 1 && n_spin != 2 {
        return Err(TwoCenterError::InvalidParameter {
            detail: format!("n_spin must be 1 or 2, got {n_spin}"),
        });
    }
    if comm.size() != partition.n_ranks() {
        return Err(TwoCenterError::Mismatch {
            detail: format!(
                "comm.size() = {}, partition has {} ranks",
                comm.size(),
                partition.n_ranks()
            ),
        });
    }
    let n_atoms = structure.n_atoms();
    if graph.n_atoms() != n_atoms || layout.n_atoms() != n_atoms || partition.n_atoms() != n_atoms {
        return Err(TwoCenterError::Mismatch {
            detail: format!(
                "atom count mismatch: structure={n_atoms}, graph={}, layout={}, partition={}",
                graph.n_atoms(),
                layout.n_atoms(),
                partition.n_atoms()
            ),
        });
    }
    if weights.graph().as_ref() != graph.as_ref()
        || weights.layout().as_ref() != layout.as_ref()
        || weights.partition().as_ref() != partition.as_ref()
    {
        return Err(TwoCenterError::Mismatch {
            detail: format!(
                "{weights_name} was built from a different graph, orbital layout or atom partition"
            ),
        });
    }
    if weights.rank() != comm.rank() {
        return Err(TwoCenterError::Mismatch {
            detail: format!(
                "{weights_name} belongs to rank {}, but this rank is {}",
                weights.rank(),
                comm.rank()
            ),
        });
    }
    if weights.n_spin() != n_spin {
        return Err(TwoCenterError::Mismatch {
            detail: format!(
                "{weights_name} has n_spin = {}, but n_spin = {n_spin} was requested",
                weights.n_spin()
            ),
        });
    }
    validate_species_tables(structure, layout, species_basis)?;
    Ok(())
}

/// Contracts a block gradient with the per-spin weights (density or energy-weighted density
/// matrix) and multiplies by `g_s`.
fn contract_block_gradient(
    weights: &BlockMatrix<f64>,
    local_idx: usize,
    len: usize,
    deriv: &[[f64; 3]],
    n_spin: usize,
) -> [f64; 3] {
    let g_s = if n_spin == 1 { 2.0 } else { 1.0 };
    let mut c = [0.0f64; 3];
    for s in 0..n_spin {
        let w = weights.local_block(Spin::new(s), local_idx);
        // contraction-kernel-ok: contraction of one small orbital block with its analytic gradient;
        // no dense operand exists beyond the per-pair block and no derivative matrix is stored.
        for idx in 0..len {
            let wv = w[idx];
            if wv == 0.0 {
                continue;
            }
            c[0] += wv * deriv[idx][0];
            c[1] += wv * deriv[idx][1];
            c[2] += wv * deriv[idx][2];
        }
    }
    [g_s * c[0], g_s * c[1], g_s * c[2]]
}

#[derive(Clone, Copy)]
enum TwoCenterTerm {
    Overlap,
    Kinetic,
}

#[allow(clippy::too_many_arguments)]
// INVARIANT: shared two-center driver takes explicit immutable inputs per data-structures §9.
fn two_center_derivatives<C: Comm>(
    comm: &C,
    structure: &Structure,
    graph: Arc<PairGraph>,
    layout: Arc<OrbitalLayout>,
    partition: Arc<AtomPartition>,
    n_spin: usize,
    species_basis: &[SpeciesBasisWaveTables],
    k_grid: &QuadratureGrid,
    gaunt: &RealGauntTable,
    weights: &BlockMatrix<f64>,
    term: TwoCenterTerm,
    with_stress: bool,
) -> Result<(Vec<[f64; 3]>, [[f64; 3]; 3]), TwoCenterError> {
    let weights_name = match term {
        TwoCenterTerm::Overlap => "epsilon",
        TwoCenterTerm::Kinetic => "rho",
    };
    let valid = validate_force_inputs(
        comm,
        structure,
        &graph,
        &layout,
        &partition,
        n_spin,
        species_basis,
        weights,
        weights_name,
    );
    agree_result(comm, valid)?;

    let zero_cell = Cell::new([0, 0, 0]);
    let mut scratch = OverlapBlockScratch::new();
    let mut s_buf: Vec<f64> = Vec::new();
    let mut t_buf: Vec<f64> = Vec::new();
    let mut ds_buf: Vec<[f64; 3]> = Vec::new();
    let mut dt_buf: Vec<[f64; 3]> = Vec::new();
    let mut local = DerivativeSums::new(structure.n_atoms(), with_stress);

    for local_idx in 0..weights.n_local_pairs() {
        let pair = weights.local_pairs()[local_idx];
        let row_atom = graph.pair_row(pair);
        let col_atom = graph.pair_col(pair);
        let cell = graph.pair_cell(pair);
        // τ_{IIL} = L is independent of the atomic positions: a periodic image gives no force, but
        // it is strained. The on-site block has τ = 0 and contributes to neither.
        let same_atom = row_atom == col_atom;
        if same_atom && (!with_stress || cell == zero_cell) {
            continue;
        }
        let n_i = layout.atom_n_orbitals(row_atom);
        let n_j = layout.atom_n_orbitals(col_atom);
        if n_i == 0 || n_j == 0 {
            continue;
        }
        let len = n_i * n_j;
        let sp_i = &species_basis[structure.species(row_atom).index()];
        let sp_j = &species_basis[structure.species(col_atom).index()];
        let tau = structure.displacement(row_atom, col_atom, cell);
        let r_cut = sp_i.cutoff_radius + sp_j.cutoff_radius;

        match term {
            TwoCenterTerm::Overlap => {
                {
                    let s_slice = ensure_f64(&mut s_buf, len);
                    let ds_slice = ensure_vec3(&mut ds_buf, len);
                    eval_overlap_block(
                        &sp_i.shells,
                        &sp_j.shells,
                        r_cut,
                        tau,
                        k_grid,
                        gaunt,
                        s_slice,
                        None,
                        Some(ds_slice),
                        None,
                        &mut scratch,
                    );
                }
                let c = contract_block_gradient(weights, local_idx, len, &ds_buf[..len], n_spin);
                if !same_atom {
                    for d in 0..3 {
                        local.forces[row_atom.index()][d] -= c[d];
                        local.forces[col_atom.index()][d] += c[d];
                    }
                }
                local.add_stress(-1.0, c, tau);
            }
            TwoCenterTerm::Kinetic => {
                {
                    let s_slice = ensure_f64(&mut s_buf, len);
                    let t_slice = ensure_f64(&mut t_buf, len);
                    let dt_slice = ensure_vec3(&mut dt_buf, len);
                    eval_overlap_block(
                        &sp_i.shells,
                        &sp_j.shells,
                        r_cut,
                        tau,
                        k_grid,
                        gaunt,
                        s_slice,
                        Some(t_slice),
                        None,
                        Some(dt_slice),
                        &mut scratch,
                    );
                }
                let c = contract_block_gradient(weights, local_idx, len, &dt_buf[..len], n_spin);
                if !same_atom {
                    for d in 0..3 {
                        local.forces[row_atom.index()][d] += c[d];
                        local.forces[col_atom.index()][d] -= c[d];
                    }
                }
                local.add_stress(1.0, c, tau);
            }
        }
    }

    Ok(local.reduce(comm))
}

/// Force on every atom from the overlap Pulay term (`energy-force.md`, "Overall form";
/// `nonlocal-pseudopotential.md` §6; `neutral-atom.md` §7):
///
/// ```text
/// F_K = +g_s Σ_σ Σ_pairs ε^σ_{Iα,Jβ}(L) ∂S_{Iα,Jβ}(L)/∂R_K
/// ```
///
/// `epsilon` is the energy-weighted density matrix with the same spin count as `n_spin`
/// (`g_s = 2` for `n_spin == 1`, `g_s = 1` for `n_spin == 2`). Each rank contracts only its
/// owned rows and accumulates into an array over all atoms; an ordered all-reduce combines the
/// ranks. No derivative matrices are stored.
///
/// # Errors
///
/// * [`TwoCenterError::InvalidParameter`] if `n_spin` is not 1 or 2.
/// * [`TwoCenterError::Mismatch`] if `comm`, `structure`, `graph`, `layout`, `partition`, or
///   `epsilon` disagree.
/// * [`TwoCenterError::SpeciesOutOfRange`] if `structure` references an out-of-range species.
/// * [`TwoCenterError::PeerRankFailed`] if the inputs of another rank are invalid; the ranks agree
///   on this before the all-reduce.
#[allow(clippy::too_many_arguments)]
// INVARIANT: driver takes explicit immutable inputs per data-structures §9 (no global state).
pub fn compute_pulay_forces<C: Comm>(
    comm: &C,
    structure: &Structure,
    graph: Arc<PairGraph>,
    layout: Arc<OrbitalLayout>,
    partition: Arc<AtomPartition>,
    n_spin: usize,
    species_basis: &[SpeciesBasisWaveTables],
    k_grid: &QuadratureGrid,
    gaunt: &RealGauntTable,
    epsilon: &BlockMatrix<f64>,
) -> Result<Vec<[f64; 3]>, TwoCenterError> {
    two_center_derivatives(
        comm,
        structure,
        graph,
        layout,
        partition,
        n_spin,
        species_basis,
        k_grid,
        gaunt,
        epsilon,
        TwoCenterTerm::Overlap,
        false,
    )
    .map(|(forces, _)| forces)
}

/// Forces of [`compute_pulay_forces`] and the strain derivative of the same term (Hartree, not
/// symmetrized; `energy-force.md`, "Stress": "Contributions of each term"):
///
/// ```text
/// Σ_γη = -g_s Σ_σ Σ_pairs ε^σ_{Iα,Jβ}(L) ∂S_{Iα,Jβ}(L)/∂τ_γ τ_η
/// ```
///
/// Returns `(forces, stress)`; the forces are bitwise those of [`compute_pulay_forces`].
///
/// # Errors
///
/// Those of [`compute_pulay_forces`].
#[allow(clippy::too_many_arguments)]
// INVARIANT: driver takes explicit immutable inputs per data-structures §9 (no global state).
pub fn compute_pulay_forces_and_stress<C: Comm>(
    comm: &C,
    structure: &Structure,
    graph: Arc<PairGraph>,
    layout: Arc<OrbitalLayout>,
    partition: Arc<AtomPartition>,
    n_spin: usize,
    species_basis: &[SpeciesBasisWaveTables],
    k_grid: &QuadratureGrid,
    gaunt: &RealGauntTable,
    epsilon: &BlockMatrix<f64>,
) -> Result<(Vec<[f64; 3]>, [[f64; 3]; 3]), TwoCenterError> {
    two_center_derivatives(
        comm,
        structure,
        graph,
        layout,
        partition,
        n_spin,
        species_basis,
        k_grid,
        gaunt,
        epsilon,
        TwoCenterTerm::Overlap,
        true,
    )
}

/// Force on every atom from the kinetic matrix elements (`energy-force.md`, "Overall form";
/// `two-center-overlap-kinetic.md`, "Derivatives with respect to the interatomic vector"):
///
/// ```text
/// F_K = -g_s Σ_σ Σ_pairs ρ^σ_{Iα,Jβ}(L) ∂T_{Iα,Jβ}(L)/∂R_K
/// ```
///
/// `rho` is the real-space density matrix with the same spin count as `n_spin`
/// (`g_s = 2` for `n_spin == 1`, `g_s = 1` for `n_spin == 2`).
///
/// # Errors
///
/// * [`TwoCenterError::InvalidParameter`] if `n_spin` is not 1 or 2.
/// * [`TwoCenterError::Mismatch`] if `comm`, `structure`, `graph`, `layout`, `partition`, or
///   `rho` disagree.
/// * [`TwoCenterError::SpeciesOutOfRange`] if `structure` references an out-of-range species.
/// * [`TwoCenterError::PeerRankFailed`] if the inputs of another rank are invalid; the ranks agree
///   on this before the all-reduce.
#[allow(clippy::too_many_arguments)]
// INVARIANT: driver takes explicit immutable inputs per data-structures §9 (no global state).
pub fn compute_kinetic_forces<C: Comm>(
    comm: &C,
    structure: &Structure,
    graph: Arc<PairGraph>,
    layout: Arc<OrbitalLayout>,
    partition: Arc<AtomPartition>,
    n_spin: usize,
    species_basis: &[SpeciesBasisWaveTables],
    k_grid: &QuadratureGrid,
    gaunt: &RealGauntTable,
    rho: &BlockMatrix<f64>,
) -> Result<Vec<[f64; 3]>, TwoCenterError> {
    two_center_derivatives(
        comm,
        structure,
        graph,
        layout,
        partition,
        n_spin,
        species_basis,
        k_grid,
        gaunt,
        rho,
        TwoCenterTerm::Kinetic,
        false,
    )
    .map(|(forces, _)| forces)
}

/// Forces of [`compute_kinetic_forces`] and the strain derivative of the same term (Hartree, not
/// symmetrized; `energy-force.md`, "Stress": "Contributions of each term"):
///
/// ```text
/// Σ_γη = g_s Σ_σ Σ_pairs ρ^σ_{Iα,Jβ}(L) ∂T_{Iα,Jβ}(L)/∂τ_γ τ_η
/// ```
///
/// Returns `(forces, stress)`; the forces are bitwise those of [`compute_kinetic_forces`].
///
/// # Errors
///
/// Those of [`compute_kinetic_forces`].
#[allow(clippy::too_many_arguments)]
// INVARIANT: driver takes explicit immutable inputs per data-structures §9 (no global state).
pub fn compute_kinetic_forces_and_stress<C: Comm>(
    comm: &C,
    structure: &Structure,
    graph: Arc<PairGraph>,
    layout: Arc<OrbitalLayout>,
    partition: Arc<AtomPartition>,
    n_spin: usize,
    species_basis: &[SpeciesBasisWaveTables],
    k_grid: &QuadratureGrid,
    gaunt: &RealGauntTable,
    rho: &BlockMatrix<f64>,
) -> Result<(Vec<[f64; 3]>, [[f64; 3]; 3]), TwoCenterError> {
    two_center_derivatives(
        comm,
        structure,
        graph,
        layout,
        partition,
        n_spin,
        species_basis,
        k_grid,
        gaunt,
        rho,
        TwoCenterTerm::Kinetic,
        true,
    )
}

/// Contracts the value and gradient blocks of one projector channel block with `rho_blk`.
///
/// Returns `(c_ik, c_jk, tr_h)` where `c_ik` contracts `∇A_ik` with `A_jk`, `c_jk` contracts
/// `A_ik` with `∇A_jk`, and `tr_h = Tr[ρ A_ik diag(weights) A_jkᵀ]`.
#[allow(clippy::too_many_arguments)]
fn contract_projector_derivatives(
    n_i: usize,
    n_j: usize,
    n_p: usize,
    rho_blk: &[f64],
    a: &[f64],
    da: &[[f64; 3]],
    b: &[f64],
    db: &[[f64; 3]],
    weights: &[f64],
    precision: VnaOverlapPrecision,
    u_buf: &mut Vec<f64>,
    v_buf: &mut Vec<f64>,
) -> ([f64; 3], [f64; 3], f64) {
    let mut c_ik = [0.0f64; 3];
    let mut c_jk = [0.0f64; 3];
    let mut tr_h = 0.0f64;
    if n_p == 0 {
        return (c_ik, c_jk, tr_h);
    }
    match precision {
        VnaOverlapPrecision::F64 => {
            let u_len = n_i * n_p;
            let v_len = n_j * n_p;
            if u_buf.len() < u_len {
                u_buf.resize(u_len, 0.0);
            }
            if v_buf.len() < v_len {
                v_buf.resize(v_len, 0.0);
            }
            let u = &mut u_buf[..u_len];
            let v = &mut v_buf[..v_len];
            // contraction-kernel-ok: small projector-channel contractions `ρ B` and `ρᵀ A`;
            // there is no dense GEMM across pairs and the derivative blocks are not stored.
            for q in 0..n_p {
                let qa = q * n_i;
                let qb = q * n_j;
                for ai in 0..n_i {
                    let mut sum = 0.0;
                    for bi in 0..n_j {
                        sum += rho_blk[ai + bi * n_i] * b[bi + qb];
                    }
                    u[qa + ai] = sum;
                }
                for bi in 0..n_j {
                    let mut sum = 0.0;
                    for ai in 0..n_i {
                        sum += rho_blk[ai + bi * n_i] * a[qa + ai];
                    }
                    v[qb + bi] = sum;
                }
            }
            // contraction-kernel-ok: contraction of the value and gradient blocks with the
            // precomputed `u`/`v` vectors for each projector channel.
            for (q, &w) in weights.iter().enumerate().take(n_p) {
                if w == 0.0 {
                    continue;
                }
                let qa = q * n_i;
                let qb = q * n_j;
                let mut hq = 0.0;
                for ai in 0..n_i {
                    hq += a[qa + ai] * u[qa + ai];
                }
                tr_h += w * hq;
                for d in 0..3 {
                    let mut si = 0.0;
                    for ai in 0..n_i {
                        si += da[qa + ai][d] * u[qa + ai];
                    }
                    c_ik[d] += w * si;
                    let mut sj = 0.0;
                    for bi in 0..n_j {
                        sj += db[qb + bi][d] * v[qb + bi];
                    }
                    c_jk[d] += w * sj;
                }
            }
        }
        VnaOverlapPrecision::F32 => {
            // contraction-kernel-ok: mixed-precision `(f32 * f32) as f64 * f64` projector
            // contraction required by `neutral-atom.md` §1.5 (v) cannot be represented as a
            // homogeneous `f32` or `f64` `tenferro-einsum` GEMM.
            for bi in 0..n_j {
                for ai in 0..n_i {
                    let r = rho_blk[ai + bi * n_i];
                    if r == 0.0 {
                        continue;
                    }
                    for (q, &w) in weights.iter().enumerate().take(n_p) {
                        if w == 0.0 {
                            continue;
                        }
                        let av = a[ai + q * n_i] as f32;
                        let bv = b[bi + q * n_j] as f32;
                        tr_h += r * ((av * bv) as f64) * w;
                        for d in 0..3 {
                            let dav = da[ai + q * n_i][d] as f32;
                            let dbv = db[bi + q * n_j][d] as f32;
                            c_ik[d] += r * ((dav * bv) as f64) * w;
                            c_jk[d] += r * ((av * dbv) as f64) * w;
                        }
                    }
                }
            }
        }
    }
    (c_ik, c_jk, tr_h)
}

/// Force on every atom from the nonlocal pseudopotential matrix elements
/// (`energy-force.md`, "Derivatives of matrix elements"; `nonlocal-pseudopotential.md` §6):
///
/// ```text
/// F_K = -g_s Σ_σ Σ_pairs ρ^σ_{Iα,Jβ}(L) ∂V_NL_{Iα,Jβ}(L)/∂R_K
/// ```
///
/// The derivative acts on each projector-overlap factor and on the C² pair damping function; the
/// third atom `K` of each projector receives its own force. Each rank loops over its owned rows
/// and common-neighbor lists, accumulates into an array over all atoms, and performs one ordered
/// all-reduce.
///
/// # Errors
///
/// * [`TwoCenterError::InvalidParameter`] if `n_spin` is not 1 or 2.
/// * [`TwoCenterError::Mismatch`] if `comm`, `structure`, `graph`, `layout`, `partition`,
///   `species_nl`, or `rho` disagree.
/// * [`TwoCenterError::SpeciesOutOfRange`] if `structure` references an out-of-range species.
/// * [`TwoCenterError::PeerRankFailed`] if the inputs of another rank are invalid; the ranks agree
///   on this before the all-reduce.
#[allow(clippy::too_many_arguments)]
// INVARIANT: driver takes explicit immutable inputs per data-structures §9 (no global state).
pub fn compute_vnl_forces<C: Comm>(
    comm: &C,
    structure: &Structure,
    graph: Arc<PairGraph>,
    layout: Arc<OrbitalLayout>,
    partition: Arc<AtomPartition>,
    n_spin: usize,
    species_basis: &[SpeciesBasisWaveTables],
    species_nl: &[NonlocalSpeciesTable],
    k_grid: &QuadratureGrid,
    gaunt: &RealGauntTable,
    rho: &BlockMatrix<f64>,
) -> Result<Vec<[f64; 3]>, TwoCenterError> {
    vnl_derivatives(
        comm,
        structure,
        graph,
        layout,
        partition,
        n_spin,
        species_basis,
        species_nl,
        k_grid,
        gaunt,
        rho,
        false,
    )
    .map(|(forces, _)| forces)
}

/// Forces of [`compute_vnl_forces`] and the strain derivative of the same term (Hartree, not
/// symmetrized; `energy-force.md`, "Stress": "Contributions of each term"):
///
/// ```text
/// Σ_γη = g_s Σ_σ Σ_pairs ρ^σ_{Iα,Jβ}(L) Σ_factors ∂V_NL_{Iα,Jβ}(L)/∂τ_γ τ_η
/// ```
///
/// The factors are the two projector overlaps `⟨φ_I|β_K⟩` and `⟨φ_J|β_K⟩`, with the vectors `τ_IK`
/// and `τ_JK`, and the pair damping function with `τ_IJ`.
///
/// Returns `(forces, stress)`; the forces are bitwise those of [`compute_vnl_forces`].
///
/// # Errors
///
/// Those of [`compute_vnl_forces`].
#[allow(clippy::too_many_arguments)]
// INVARIANT: driver takes explicit immutable inputs per data-structures §9 (no global state).
pub fn compute_vnl_forces_and_stress<C: Comm>(
    comm: &C,
    structure: &Structure,
    graph: Arc<PairGraph>,
    layout: Arc<OrbitalLayout>,
    partition: Arc<AtomPartition>,
    n_spin: usize,
    species_basis: &[SpeciesBasisWaveTables],
    species_nl: &[NonlocalSpeciesTable],
    k_grid: &QuadratureGrid,
    gaunt: &RealGauntTable,
    rho: &BlockMatrix<f64>,
) -> Result<(Vec<[f64; 3]>, [[f64; 3]; 3]), TwoCenterError> {
    vnl_derivatives(
        comm,
        structure,
        graph,
        layout,
        partition,
        n_spin,
        species_basis,
        species_nl,
        k_grid,
        gaunt,
        rho,
        true,
    )
}

#[allow(clippy::too_many_arguments)]
// INVARIANT: shared driver takes explicit immutable inputs per data-structures §9.
fn vnl_derivatives<C: Comm>(
    comm: &C,
    structure: &Structure,
    graph: Arc<PairGraph>,
    layout: Arc<OrbitalLayout>,
    partition: Arc<AtomPartition>,
    n_spin: usize,
    species_basis: &[SpeciesBasisWaveTables],
    species_nl: &[NonlocalSpeciesTable],
    k_grid: &QuadratureGrid,
    gaunt: &RealGauntTable,
    rho: &BlockMatrix<f64>,
    with_stress: bool,
) -> Result<(Vec<[f64; 3]>, [[f64; 3]; 3]), TwoCenterError> {
    let valid = validate_force_inputs(
        comm,
        structure,
        &graph,
        &layout,
        &partition,
        n_spin,
        species_basis,
        rho,
        "rho",
    )
    .and_then(|()| {
        if species_nl.len() == species_basis.len() {
            return Ok(());
        }
        Err(TwoCenterError::Mismatch {
            detail: format!(
                "nonlocal table count {} != basis table count {}",
                species_nl.len(),
                species_basis.len()
            ),
        })
    });
    agree_result(comm, valid)?;

    let g_s = if n_spin == 1 { 2.0 } else { 1.0 };
    let mut scratch = OverlapBlockScratch::new();
    let mut a_ik_buf: Vec<f64> = Vec::new();
    let mut da_ik_buf: Vec<[f64; 3]> = Vec::new();
    let mut a_jk_buf: Vec<f64> = Vec::new();
    let mut da_jk_buf: Vec<[f64; 3]> = Vec::new();
    let mut u_buf: Vec<f64> = Vec::new();
    let mut v_buf: Vec<f64> = Vec::new();
    let mut common_buf: Vec<(sphaira_comm::PairId, sphaira_comm::PairId)> = Vec::new();
    let mut local = DerivativeSums::new(structure.n_atoms(), with_stress);

    for local_idx in 0..rho.n_local_pairs() {
        let pair = rho.local_pairs()[local_idx];
        let row_atom = graph.pair_row(pair);
        let col_atom = graph.pair_col(pair);
        let cell = graph.pair_cell(pair);
        let n_i = layout.atom_n_orbitals(row_atom);
        let n_j = layout.atom_n_orbitals(col_atom);
        if n_i == 0 || n_j == 0 {
            continue;
        }
        let tau_ij = structure.displacement(row_atom, col_atom, cell);
        let dist_ij =
            (tau_ij[0] * tau_ij[0] + tau_ij[1] * tau_ij[1] + tau_ij[2] * tau_ij[2]).sqrt();
        let sp_i_basis = &species_basis[structure.species(row_atom).index()];
        let sp_j_basis = &species_basis[structure.species(col_atom).index()];
        let r_cut_pair = sp_i_basis.cutoff_radius + sp_j_basis.cutoff_radius;
        let damp = damping_factor(dist_ij, r_cut_pair);
        let damp_d = damping_factor_derivative(dist_ij, r_cut_pair);
        let u_ij = if dist_ij > 0.0 {
            [
                tau_ij[0] / dist_ij,
                tau_ij[1] / dist_ij,
                tau_ij[2] / dist_ij,
            ]
        } else {
            [0.0; 3]
        };

        let mut tr_rho_h = 0.0f64;
        graph.common_neighbors_into(pair, &mut common_buf);
        for &(pair_ik, pair_jk) in &common_buf {
            let k_atom = graph.pair_col(pair_ik);
            let nl_k = &species_nl[structure.species(k_atom).index()];
            if nl_k.n_channels == 0 {
                continue;
            }
            let n_p = nl_k.n_channels;

            let row_ik = graph.pair_row(pair_ik);
            let basis_ik = &species_basis[structure.species(row_ik).index()];
            let tau_ik = structure.displacement(row_ik, k_atom, graph.pair_cell(pair_ik));
            let r_cut_ik = basis_ik.cutoff_radius + nl_k.cutoff_radius;
            let len_ik = n_i * n_p;
            {
                let a_slice = ensure_f64(&mut a_ik_buf, len_ik);
                let da_slice = ensure_vec3(&mut da_ik_buf, len_ik);
                eval_overlap_block(
                    &basis_ik.shells,
                    &nl_k.shells,
                    r_cut_ik,
                    tau_ik,
                    k_grid,
                    gaunt,
                    a_slice,
                    None,
                    Some(da_slice),
                    None,
                    &mut scratch,
                );
            }

            let row_jk = graph.pair_row(pair_jk);
            let basis_jk = &species_basis[structure.species(row_jk).index()];
            let tau_jk = structure.displacement(row_jk, k_atom, graph.pair_cell(pair_jk));
            let r_cut_jk = basis_jk.cutoff_radius + nl_k.cutoff_radius;
            let len_jk = n_j * n_p;
            {
                let b_slice = ensure_f64(&mut a_jk_buf, len_jk);
                let db_slice = ensure_vec3(&mut da_jk_buf, len_jk);
                eval_overlap_block(
                    &basis_jk.shells,
                    &nl_k.shells,
                    r_cut_jk,
                    tau_jk,
                    k_grid,
                    gaunt,
                    b_slice,
                    None,
                    Some(db_slice),
                    None,
                    &mut scratch,
                );
            }

            let mut c_ik = [0.0f64; 3];
            let mut c_jk = [0.0f64; 3];
            for s in 0..n_spin {
                let rho_blk = rho.local_block(Spin::new(s), local_idx);
                let (cik_s, cjk_s, h_s) = contract_projector_derivatives(
                    n_i,
                    n_j,
                    n_p,
                    rho_blk,
                    &a_ik_buf[..len_ik],
                    &da_ik_buf[..len_ik],
                    &a_jk_buf[..len_jk],
                    &da_jk_buf[..len_jk],
                    &nl_k.channel_energies,
                    VnaOverlapPrecision::F64,
                    &mut u_buf,
                    &mut v_buf,
                );
                for d in 0..3 {
                    c_ik[d] += g_s * cik_s[d];
                    c_jk[d] += g_s * cjk_s[d];
                }
                tr_rho_h += g_s * h_s;
            }

            for d in 0..3 {
                local.forces[row_atom.index()][d] += damp * c_ik[d];
                local.forces[col_atom.index()][d] += damp * c_jk[d];
                local.forces[k_atom.index()][d] -= damp * (c_ik[d] + c_jk[d]);
            }
            // Each factor ⟨φ|β_K⟩ is strained along its own vector, not along τ_IJ.
            local.add_stress(damp, c_ik, tau_ik);
            local.add_stress(damp, c_jk, tau_jk);
        }

        if damp_d != 0.0 && tr_rho_h != 0.0 {
            if row_atom != col_atom {
                for d in 0..3 {
                    let df = u_ij[d] * damp_d * tr_rho_h;
                    local.forces[row_atom.index()][d] += df;
                    local.forces[col_atom.index()][d] -= df;
                }
            }
            // The damping of a periodic-image pair gives no force, but it is strained.
            local.add_stress(damp_d * tr_rho_h, u_ij, tau_ij);
        }
    }

    Ok(local.reduce(comm))
}

/// Force on every atom from the neutral-atom potential matrix elements
/// (`energy-force.md`, "Derivatives of matrix elements"; `neutral-atom.md` §7.1–§7.2):
///
/// ```text
/// F_K = -g_s Σ_σ Σ_pairs ρ^σ_{Iα,Jβ}(L) ∂V_NA_{Iα,Jβ}(L)/∂R_K
/// ```
///
/// Off-site blocks use the projector expansion (including the force on the third atom `K` and the
/// derivative of the C² truncation factor); same-atom blocks use the direct k-space formula and
/// receive the force from every neighbor `K` of `I`. Each rank loops over its owned rows and
/// common-neighbor lists, accumulates into an array over all atoms, and performs one ordered
/// all-reduce.
///
/// # Errors
///
/// * [`TwoCenterError::InvalidParameter`] if `n_spin` is not 1 or 2.
/// * [`TwoCenterError::Mismatch`] if `comm`, `structure`, `graph`, `layout`, `partition`,
///   `species_vna`, or `rho` disagree.
/// * [`TwoCenterError::SpeciesOutOfRange`] if `structure` references an out-of-range species.
/// * [`TwoCenterError::PeerRankFailed`] if the inputs of another rank are invalid; the ranks agree
///   on this before the all-reduce.
#[allow(clippy::too_many_arguments)]
// INVARIANT: driver takes explicit immutable inputs per data-structures §9 (no global state).
pub fn compute_vna_forces<C: Comm>(
    comm: &C,
    structure: &Structure,
    graph: Arc<PairGraph>,
    layout: Arc<OrbitalLayout>,
    partition: Arc<AtomPartition>,
    n_spin: usize,
    species_basis: &[SpeciesBasisWaveTables],
    species_vna: &[VnaSpeciesTable],
    k_grid_gl: &QuadratureGrid,
    gaunt: &RealGauntTable,
    rho: &BlockMatrix<f64>,
) -> Result<Vec<[f64; 3]>, TwoCenterError> {
    vna_derivatives(
        comm,
        structure,
        graph,
        layout,
        partition,
        n_spin,
        species_basis,
        species_vna,
        k_grid_gl,
        gaunt,
        rho,
        false,
    )
    .map(|(forces, _)| forces)
}

/// Forces of [`compute_vna_forces`] and the strain derivative of the same term (Hartree, not
/// symmetrized; `energy-force.md`, "Stress": "Contributions of each term"):
///
/// ```text
/// Σ_γη = g_s Σ_σ Σ_pairs ρ^σ_{Iα,Jβ}(L) Σ_factors ∂V_NA_{Iα,Jβ}(L)/∂τ_γ τ_η
/// ```
///
/// The factors of an off-site block are the two projector overlaps, with the vectors `τ_IK` and
/// `τ_JK`, and the truncation function with `τ_IJ`; a same-atom block has one term per neighbor `K`
/// with `τ_IK`.
///
/// Returns `(forces, stress)`; the forces are bitwise those of [`compute_vna_forces`].
///
/// # Errors
///
/// Those of [`compute_vna_forces`].
#[allow(clippy::too_many_arguments)]
// INVARIANT: driver takes explicit immutable inputs per data-structures §9 (no global state).
pub fn compute_vna_forces_and_stress<C: Comm>(
    comm: &C,
    structure: &Structure,
    graph: Arc<PairGraph>,
    layout: Arc<OrbitalLayout>,
    partition: Arc<AtomPartition>,
    n_spin: usize,
    species_basis: &[SpeciesBasisWaveTables],
    species_vna: &[VnaSpeciesTable],
    k_grid_gl: &QuadratureGrid,
    gaunt: &RealGauntTable,
    rho: &BlockMatrix<f64>,
) -> Result<(Vec<[f64; 3]>, [[f64; 3]; 3]), TwoCenterError> {
    vna_derivatives(
        comm,
        structure,
        graph,
        layout,
        partition,
        n_spin,
        species_basis,
        species_vna,
        k_grid_gl,
        gaunt,
        rho,
        true,
    )
}

#[allow(clippy::too_many_arguments)]
// INVARIANT: shared driver takes explicit immutable inputs per data-structures §9.
fn vna_derivatives<C: Comm>(
    comm: &C,
    structure: &Structure,
    graph: Arc<PairGraph>,
    layout: Arc<OrbitalLayout>,
    partition: Arc<AtomPartition>,
    n_spin: usize,
    species_basis: &[SpeciesBasisWaveTables],
    species_vna: &[VnaSpeciesTable],
    k_grid_gl: &QuadratureGrid,
    gaunt: &RealGauntTable,
    rho: &BlockMatrix<f64>,
    with_stress: bool,
) -> Result<(Vec<[f64; 3]>, [[f64; 3]; 3]), TwoCenterError> {
    let valid = validate_force_inputs(
        comm,
        structure,
        &graph,
        &layout,
        &partition,
        n_spin,
        species_basis,
        rho,
        "rho",
    )
    .and_then(|()| {
        if species_vna.len() == species_basis.len() {
            return Ok(());
        }
        Err(TwoCenterError::Mismatch {
            detail: format!(
                "V_NA table count {} != basis table count {}",
                species_vna.len(),
                species_basis.len()
            ),
        })
    });
    agree_result(comm, valid)?;

    let g_s = if n_spin == 1 { 2.0 } else { 1.0 };
    let zero_cell = Cell::new([0, 0, 0]);
    let mut scratch = OverlapBlockScratch::new();
    let mut same_scratch = VnaSameAtomScratch::new();
    let mut a_ik_buf: Vec<f64> = Vec::new();
    let mut da_ik_buf: Vec<[f64; 3]> = Vec::new();
    let mut a_jk_buf: Vec<f64> = Vec::new();
    let mut da_jk_buf: Vec<[f64; 3]> = Vec::new();
    let mut same_val_buf: Vec<f64> = Vec::new();
    let mut same_grad_buf: Vec<[f64; 3]> = Vec::new();
    let mut u_buf: Vec<f64> = Vec::new();
    let mut v_buf: Vec<f64> = Vec::new();
    let mut common_buf: Vec<(sphaira_comm::PairId, sphaira_comm::PairId)> = Vec::new();
    let mut local = DerivativeSums::new(structure.n_atoms(), with_stress);

    for local_idx in 0..rho.n_local_pairs() {
        let pair = rho.local_pairs()[local_idx];
        let row_atom = graph.pair_row(pair);
        let col_atom = graph.pair_col(pair);
        let cell = graph.pair_cell(pair);
        let n_i = layout.atom_n_orbitals(row_atom);
        let n_j = layout.atom_n_orbitals(col_atom);
        if n_i == 0 || n_j == 0 {
            continue;
        }

        if row_atom == col_atom && cell == zero_cell {
            // Same-atom block: direct k-space formula summed over all neighbors K of I.
            let vna_i = &species_vna[structure.species(row_atom).index()];
            let len = n_i * n_i;
            for pair_ik in graph.row_pairs(row_atom) {
                let k_atom = graph.pair_col(pair_ik);
                let cell_ik = graph.pair_cell(pair_ik);
                // τ_{I, I+L} = L is independent of the atomic positions (no force), but it is
                // strained; the one-center term has τ = 0 and contributes to neither.
                let same_atom = k_atom == row_atom;
                if same_atom && (!with_stress || cell_ik == zero_cell) {
                    continue;
                }
                let vna_k = &species_vna[structure.species(k_atom).index()];
                let tau_ik = structure.displacement(row_atom, k_atom, cell_ik);
                {
                    let val_slice = ensure_f64(&mut same_val_buf, len);
                    let grad_slice = ensure_vec3(&mut same_grad_buf, len);
                    val_slice.fill(0.0);
                    grad_slice.fill([0.0; 3]);
                    eval_vna_same_atom_neighbor_add_into(
                        vna_i,
                        vna_k,
                        tau_ik,
                        k_grid_gl,
                        gaunt,
                        val_slice,
                        Some(grad_slice),
                        &mut same_scratch,
                    );
                }
                let c = contract_block_gradient(rho, local_idx, len, &same_grad_buf[..len], n_spin);
                if !same_atom {
                    for d in 0..3 {
                        local.forces[row_atom.index()][d] += c[d];
                        local.forces[k_atom.index()][d] -= c[d];
                    }
                }
                local.add_stress(1.0, c, tau_ik);
            }
            continue;
        }

        // Off-site (or periodic-image) block: projector expansion over common neighbors K.
        let tau_ij = structure.displacement(row_atom, col_atom, cell);
        let dist_ij =
            (tau_ij[0] * tau_ij[0] + tau_ij[1] * tau_ij[1] + tau_ij[2] * tau_ij[2]).sqrt();
        let vna_i = &species_vna[structure.species(row_atom).index()];
        let vna_j = &species_vna[structure.species(col_atom).index()];
        let r_cut_pair = vna_i.cutoff_radius + vna_j.cutoff_radius;
        let damp = damping_factor(dist_ij, r_cut_pair);
        let damp_d = damping_factor_derivative(dist_ij, r_cut_pair);
        let u_ij = if dist_ij > 0.0 {
            [
                tau_ij[0] / dist_ij,
                tau_ij[1] / dist_ij,
                tau_ij[2] / dist_ij,
            ]
        } else {
            [0.0; 3]
        };

        let mut tr_rho_h = 0.0f64;
        graph.common_neighbors_into(pair, &mut common_buf);
        for &(pair_ik, pair_jk) in &common_buf {
            let k_atom = graph.pair_col(pair_ik);
            let vna_k = &species_vna[structure.species(k_atom).index()];
            if vna_k.channel_inv_c.is_empty() {
                continue;
            }
            let n_p = vna_k.channel_inv_c.len();

            let row_ik = graph.pair_row(pair_ik);
            let vna_ik = &species_vna[structure.species(row_ik).index()];
            let tau_ik = structure.displacement(row_ik, k_atom, graph.pair_cell(pair_ik));
            let r_cut_ik = vna_ik.cutoff_radius + vna_k.cutoff_radius;
            let len_ik = n_i * n_p;
            {
                let a_slice = ensure_f64(&mut a_ik_buf, len_ik);
                let da_slice = ensure_vec3(&mut da_ik_buf, len_ik);
                eval_overlap_block(
                    &vna_ik.basis_shells_k,
                    &vna_k.projector_shells_k,
                    r_cut_ik,
                    tau_ik,
                    k_grid_gl,
                    gaunt,
                    a_slice,
                    None,
                    Some(da_slice),
                    None,
                    &mut scratch,
                );
            }

            let row_jk = graph.pair_row(pair_jk);
            let vna_jk = &species_vna[structure.species(row_jk).index()];
            let tau_jk = structure.displacement(row_jk, k_atom, graph.pair_cell(pair_jk));
            let r_cut_jk = vna_jk.cutoff_radius + vna_k.cutoff_radius;
            let len_jk = n_j * n_p;
            {
                let b_slice = ensure_f64(&mut a_jk_buf, len_jk);
                let db_slice = ensure_vec3(&mut da_jk_buf, len_jk);
                eval_overlap_block(
                    &vna_jk.basis_shells_k,
                    &vna_k.projector_shells_k,
                    r_cut_jk,
                    tau_jk,
                    k_grid_gl,
                    gaunt,
                    b_slice,
                    None,
                    Some(db_slice),
                    None,
                    &mut scratch,
                );
            }

            let mut c_ik = [0.0f64; 3];
            let mut c_jk = [0.0f64; 3];
            for s in 0..n_spin {
                let rho_blk = rho.local_block(Spin::new(s), local_idx);
                let (cik_s, cjk_s, h_s) = contract_projector_derivatives(
                    n_i,
                    n_j,
                    n_p,
                    rho_blk,
                    &a_ik_buf[..len_ik],
                    &da_ik_buf[..len_ik],
                    &a_jk_buf[..len_jk],
                    &da_jk_buf[..len_jk],
                    &vna_k.channel_inv_c,
                    vna_k.overlap_precision,
                    &mut u_buf,
                    &mut v_buf,
                );
                for d in 0..3 {
                    c_ik[d] += g_s * cik_s[d];
                    c_jk[d] += g_s * cjk_s[d];
                }
                tr_rho_h += g_s * h_s;
            }

            for d in 0..3 {
                local.forces[row_atom.index()][d] += damp * c_ik[d];
                local.forces[col_atom.index()][d] += damp * c_jk[d];
                local.forces[k_atom.index()][d] -= damp * (c_ik[d] + c_jk[d]);
            }
            // Each factor ⟨φ|β_K⟩ is strained along its own vector, not along τ_IJ.
            local.add_stress(damp, c_ik, tau_ik);
            local.add_stress(damp, c_jk, tau_jk);
        }

        if damp_d != 0.0 && tr_rho_h != 0.0 {
            if row_atom != col_atom {
                for d in 0..3 {
                    let df = u_ij[d] * damp_d * tr_rho_h;
                    local.forces[row_atom.index()][d] += df;
                    local.forces[col_atom.index()][d] -= df;
                }
            }
            // The damping of a periodic-image pair gives no force, but it is strained.
            local.add_stress(damp_d * tr_rho_h, u_ij, tau_ij);
        }
    }

    Ok(local.reduce(comm))
}
