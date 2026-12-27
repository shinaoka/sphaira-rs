//! Total force of a finished SCF and its terms (`energy-force.md`, "Forces").

use std::sync::Arc;

use sphaira_blocks::BlockMatrix;
use sphaira_comm::{Comm, Spin};
use sphaira_grid::{
    AtomicXcQuadrature, RealField, compute_atomic_density_grid_forces,
    compute_atomic_xc_grid_term_forces, compute_atomic_xc_quadrature_term_forces,
    compute_basis_grid_forces, compute_partial_core_grid_forces, compute_v_na_grid_forces,
};
use sphaira_twocenter::{
    compute_kinetic_forces, compute_pair_energy_forces, compute_pulay_forces, compute_vna_forces,
    compute_vnl_forces,
};

use crate::driver::{Scf, ScfResult};
use crate::error::ScfError;

/// What the forces need from the last iteration besides its density matrix: all of it belongs to
/// the same *output* density matrix ([`ScfResult::density`]).
#[derive(Clone, Debug)]
pub struct FinalState {
    /// Energy-weighted density matrix per spin (`density-mixing.md` §2).
    pub energy_density: BlockMatrix<f64>,
    /// Electron density per spin built from the output density matrix.
    pub electron_density: RealField,
    /// Difference Hartree potential `δV_H` of that density.
    pub delta_v_h: RealField,
    /// Exchange-correlation potential `v_xc,σ` of that density.
    pub v_xc: RealField,
    /// Exchange-correlation energy of that density on the grid (Ha), without the atomic-density
    /// correction.
    pub xc_grid_energy: f64,
}

/// Forces in Hartree/bohr, one `[f64; 3]` per atom in `Structure` order, identical on every rank.
///
/// The total is `F_K = -∂A/∂R_K` with the free energy `A = Utot - T S`
/// ([`crate::EnergyTerms::free_energy`]), at a fixed cell and fixed grid points; it is not the
/// derivative of `Utot` (`energy-force.md`, "Electronic temperature and forces"). The net force
/// is not removed: because the grid does not move with the atoms, it does not vanish exactly.
#[derive(Clone, Debug, PartialEq)]
pub struct Forces {
    /// Overlap (Pulay) term, with the energy-weighted density matrix.
    pub pulay: Vec<[f64; 3]>,
    /// Kinetic matrix elements.
    pub kinetic: Vec<[f64; 3]>,
    /// Nonlocal pseudopotential matrix elements.
    pub nonlocal: Vec<[f64; 3]>,
    /// Movement of the neutral-atom potential: the whole `V_NA` matrix-element derivative with
    /// projector expansion, or only the movement of the grid potential with
    /// `scf.ProExpn.VNA off` (the basis part is then in [`Self::basis_grid`]).
    pub neutral_atom: Vec<[f64; 3]>,
    /// Movement of the basis functions in the grid potential `δV_H + v_xc` (plus `V_NA` with
    /// `scf.ProExpn.VNA off`).
    pub basis_grid: Vec<[f64; 3]>,
    /// Movement of the atomic densities in `δn`.
    pub atomic_density: Vec<[f64; 3]>,
    /// Movement of the partial-core density.
    pub partial_core: Vec<[f64; 3]>,
    /// Atomic-density XC correction (grid and atom-centered quadrature terms).
    pub atomic_xc: Vec<[f64; 3]>,
    /// Screened pair energies `Ucore + UH0`.
    pub pair: Vec<[f64; 3]>,
    /// Sum of all terms.
    pub total: Vec<[f64; 3]>,
}

impl Forces {
    /// `(label, forces)` of every term, without the total.
    pub fn terms(&self) -> [(&'static str, &[[f64; 3]]); 9] {
        [
            ("Pulay", &self.pulay),
            ("Kinetic", &self.kinetic),
            ("Nonlocal", &self.nonlocal),
            ("NeutralAtom", &self.neutral_atom),
            ("BasisGrid", &self.basis_grid),
            ("AtomicDensity", &self.atomic_density),
            ("PartialCore", &self.partial_core),
            ("AtomicXc", &self.atomic_xc),
            ("Ucore+UH0", &self.pair),
        ]
    }

    /// Sum of the total force over the atoms (not removed from [`Self::total`]).
    pub fn net(&self) -> [f64; 3] {
        self.total.iter().fold([0.0; 3], |sum, f| {
            [sum[0] + f[0], sum[1] + f[1], sum[2] + f[2]]
        })
    }
}

/// `Σ_terms`, atom by atom.
pub(crate) fn sum_terms<const N: usize>(terms: [&[[f64; 3]]; N], n_atoms: usize) -> Vec<[f64; 3]> {
    let mut sum = vec![[0.0; 3]; n_atoms];
    for term in terms {
        for (total, f) in sum.iter_mut().zip(term) {
            for (x, v) in total.iter_mut().zip(f) {
                *x += v;
            }
        }
    }
    sum
}

impl Scf<'_> {
    /// Forces of a finished SCF, evaluated from the density matrices, density and potentials of
    /// its last iteration. Collective.
    ///
    /// `result` must come from [`Self::run`] of this object. The forces are derivatives of the
    /// free energy only as far as the SCF is converged, and only if
    /// [`ScfResult::overlap_modified`] is `0`: the Pulay term assumes `C† S C = I` with the
    /// unmodified `S`.
    ///
    /// # Errors
    ///
    /// * [`ScfError::Input`] if `result` holds no iteration.
    /// * [`ScfError::Grid`] or [`ScfError::TwoCenter`] if a term fails, including a `result` that
    ///   belongs to another geometry, grid or rank count.
    pub fn forces<C: Comm>(&self, result: &ScfResult, comm: &C) -> Result<Forces, ScfError> {
        let Some(state) = &result.final_state else {
            return Err(ScfError::Input {
                detail: "forces need at least one SCF iteration; increase scf.maxIter".to_string(),
            });
        };
        let rho = &result.density;
        let n_spin = self.params.n_spin();
        let (structure, tables) = (self.structure, &self.tables);
        let graph = || Arc::clone(rho.graph());
        let layout = || Arc::clone(rho.layout());
        let atoms = || Arc::clone(rho.partition());

        let pulay = compute_pulay_forces(
            comm,
            structure,
            graph(),
            layout(),
            atoms(),
            n_spin,
            &tables.species_basis,
            &tables.k_grid_uniform,
            &tables.gaunt,
            &state.energy_density,
        )?;
        let kinetic = compute_kinetic_forces(
            comm,
            structure,
            graph(),
            layout(),
            atoms(),
            n_spin,
            &tables.species_basis,
            &tables.k_grid_uniform,
            &tables.gaunt,
            rho,
        )?;
        let nonlocal = compute_vnl_forces(
            comm,
            structure,
            graph(),
            layout(),
            atoms(),
            n_spin,
            &tables.species_basis,
            &tables.species_nl,
            &tables.k_grid_uniform,
            &tables.gaunt,
            rho,
        )?;
        let neutral_atom = if self.params.vna_projector {
            compute_vna_forces(
                comm,
                structure,
                graph(),
                layout(),
                atoms(),
                n_spin,
                &tables.species_basis,
                &tables.species_vna,
                &tables.k_grid_gl,
                &tables.gaunt,
                rho,
            )?
        } else {
            compute_v_na_grid_forces(
                comm,
                structure,
                &self.grid_tables,
                &self.spheres,
                &self.plan,
                &state.electron_density,
            )?
            .forces
        };
        let basis_grid = compute_basis_grid_forces(
            comm,
            structure,
            self.species,
            &self.spheres,
            &self.plan,
            rho,
            &self.local_potential(&state.delta_v_h, &state.v_xc),
        )?
        .forces;
        let atomic_density = compute_atomic_density_grid_forces(
            comm,
            structure,
            &self.grid_tables,
            &self.spheres,
            &self.plan,
            &state.delta_v_h,
        )?
        .forces;
        let partial_core = compute_partial_core_grid_forces(
            comm,
            structure,
            &self.grid_tables,
            &self.open_core,
            &self.spheres,
            &self.plan,
            &state.v_xc,
        )?
        .forces;
        let xc_grid = compute_atomic_xc_grid_term_forces(
            comm,
            structure,
            &self.grid_tables,
            &self.spheres,
            &self.plan,
            &self.fields.atomic_density,
            &self.fields.pcc_density,
        )?;
        let xc_quadrature = compute_atomic_xc_quadrature_term_forces(
            comm,
            structure,
            rho.graph(),
            rho.partition(),
            &self.grid_tables,
            AtomicXcQuadrature::default(),
        )?;
        let pair = compute_pair_energy_forces(
            structure,
            rho.graph(),
            rho.partition(),
            &tables.electrostatics,
            &self.frozen,
            comm,
        )?;

        let n_atoms = structure.n_atoms();
        let mut forces = Forces {
            pulay,
            kinetic,
            nonlocal,
            neutral_atom,
            basis_grid,
            atomic_density,
            partial_core,
            atomic_xc: sum_terms([&xc_grid, &xc_quadrature], n_atoms),
            pair,
            total: Vec::new(),
        };
        forces.total = sum_terms(forces.terms().map(|(_, f)| f), n_atoms);
        Ok(forces)
    }

    /// `δV_H + v_xc,σ`, plus `V_NA` with `scf.ProExpn.VNA off`: the potential integrated on the
    /// grid.
    pub(crate) fn local_potential(&self, delta_v_h: &RealField, v_xc: &RealField) -> RealField {
        let mut local = v_xc.clone();
        let v_na = match &self.fields.v_na {
            Some(v) if !self.params.vna_projector => Some(v),
            _ => None,
        };
        for field in std::iter::once(delta_v_h).chain(v_na) {
            let values = field.spin_slice(Spin::new(0));
            for s in 0..local.n_spin() {
                for (dst, &v) in local.spin_slice_mut(Spin::new(s)).iter_mut().zip(values) {
                    *dst += v;
                }
            }
        }
        local
    }
}
