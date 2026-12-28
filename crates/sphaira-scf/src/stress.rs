//! Total stress of a finished SCF and its terms (`energy-force.md`, "Stress").

use std::f64::consts::TAU;
use std::sync::Arc;

use sphaira_comm::Comm;
use sphaira_grid::{
    AtomicXcQuadrature, PoissonSolver, compute_atomic_density_grid_forces,
    compute_atomic_xc_grid_term_forces_and_stress,
    compute_atomic_xc_quadrature_term_forces_and_stress, compute_basis_grid_forces,
    compute_gga_gradient_stress, compute_partial_core_grid_forces, compute_v_na_grid_forces,
    volume_stress,
};
use sphaira_structure::Structure;
use sphaira_twocenter::{
    compute_kinetic_forces_and_stress, compute_pair_energy_forces_and_stress,
    compute_pulay_forces_and_stress, compute_vna_forces_and_stress, compute_vnl_forces_and_stress,
};

use crate::driver::{Scf, ScfResult};
use crate::error::ScfError;
use crate::forces::{Forces, sum_terms};

#[cfg(test)]
mod tests;

/// Stress `Σ_γη = ∂A/∂ε_γη` in Hartree (not divided by the cell volume), indexed `[γ][η]`,
/// identical on every rank.
///
/// `A = Utot - T S` is the free energy ([`crate::EnergyTerms::free_energy`]) under the strain
/// `r → (1 + ε) r` of the lattice vectors, the atoms and the grid origin, with fixed grid
/// divisions and a fixed k mesh. Positive diagonal components mean that the cell wants to shrink.
///
/// Only [`Self::total`] is symmetrized. The terms are kept as they are computed: for a symmetric
/// strain only their symmetric part matters, and the antisymmetric parts cancel in the sum up to
/// the rotational error of the grid and the quadratures.
#[derive(Clone, Debug, PartialEq)]
pub struct Stress {
    /// Overlap (Pulay) term, with the energy-weighted density matrix.
    pub pulay: [[f64; 3]; 3],
    /// Kinetic matrix elements.
    pub kinetic: [[f64; 3]; 3],
    /// Nonlocal pseudopotential matrix elements.
    pub nonlocal: [[f64; 3]; 3],
    /// Movement of the neutral-atom potential, split as in [`Forces::neutral_atom`].
    pub neutral_atom: [[f64; 3]; 3],
    /// Movement of the basis functions in the grid potential, as in [`Forces::basis_grid`].
    pub basis_grid: [[f64; 3]; 3],
    /// Movement of the atomic densities in `δn`.
    pub atomic_density: [[f64; 3]; 3],
    /// Movement of the partial-core density.
    pub partial_core: [[f64; 3]; 3],
    /// Volume term `δ_γη (UH1 + Uxc)` of the energies summed on the grid, plus `δ_γη Una` with
    /// `scf.ProExpn.VNA off`. `Uxc` is without the atomic-density correction.
    pub grid_volume: [[f64; 3]; 3],
    /// Change of the Hartree kernel, `4πΩ Σ_{G≠0} |δn(G)|² G_γ G_η / G⁴`.
    pub hartree_kernel: [[f64; 3]; 3],
    /// Change of the discrete density gradient at fixed grid values (GGA only).
    pub gga_gradient: [[f64; 3]; 3],
    /// Movement of the atomic densities in the grid term of the atomic-density XC correction.
    pub atomic_xc_grid: [[f64; 3]; 3],
    /// Volume term `-δ_γη ΔV Σ_p n̂ ε^CA(n̂)` of that grid term.
    pub atomic_xc_volume: [[f64; 3]; 3],
    /// Atom-centered quadrature term of the atomic-density XC correction.
    pub atomic_xc_quadrature: [[f64; 3]; 3],
    /// Screened pair energies `Ucore + UH0`.
    pub pair: [[f64; 3]; 3],
    /// Symmetrized sum of all terms.
    pub total: [[f64; 3]; 3],
}

impl Stress {
    /// `(label, tensor)` of every term, without the total. Not symmetrized.
    pub fn terms(&self) -> [(&'static str, &[[f64; 3]; 3]); 14] {
        [
            ("Pulay", &self.pulay),
            ("Kinetic", &self.kinetic),
            ("Nonlocal", &self.nonlocal),
            ("NeutralAtom", &self.neutral_atom),
            ("BasisGrid", &self.basis_grid),
            ("AtomicDensity", &self.atomic_density),
            ("PartialCore", &self.partial_core),
            ("GridVolume", &self.grid_volume),
            ("HartreeKernel", &self.hartree_kernel),
            ("GgaGradient", &self.gga_gradient),
            ("AtomicXcGrid", &self.atomic_xc_grid),
            ("AtomicXcVolume", &self.atomic_xc_volume),
            ("AtomicXcQuadrature", &self.atomic_xc_quadrature),
            ("Ucore+UH0", &self.pair),
        ]
    }

    /// Sets [`Self::total`] to the symmetrized sum of the terms.
    fn with_total(mut self) -> Self {
        let mut sum = [[0.0; 3]; 3];
        for (_, term) in self.terms() {
            for (x, v) in sum.as_flattened_mut().iter_mut().zip(term.as_flattened()) {
                *x += v;
            }
        }
        self.total =
            std::array::from_fn(|g| std::array::from_fn(|e| 0.5 * (sum[g][e] + sum[e][g])));
        self
    }

    /// `Σ/Ω` in Ha/bohr³ of the total. `structure` is the one of the SCF.
    pub fn per_volume(&self, structure: &Structure) -> [[f64; 3]; 3] {
        self.total.map(|row| row.map(|x| x / structure.volume()))
    }

    /// Pressure `P = -tr Σ / (3Ω)` in Ha/bohr³ (`energy-force.md`, "Output and gradient with
    /// respect to lattice vectors"), positive for a compressed cell. `structure` is the one of the
    /// SCF.
    pub fn pressure(&self, structure: &Structure) -> f64 {
        let [[xx, _, _], [_, yy, _], [_, _, zz]] = self.total;
        -(xx + yy + zz) / (3.0 * structure.volume())
    }

    /// Gradient `∂A/∂A_ij = Σ_k (A⁻¹)_ki Σ_kj` (Ha/bohr) with respect to component `j` of the
    /// lattice vector `a_i`, as `[i][j]` (`energy-force.md`, "Output and gradient with respect to
    /// lattice vectors"), where `A_ij` is that component and `A` on the left is the free energy.
    /// The fractional coordinates of the atoms and of the grid origin are fixed. `structure` is the
    /// one of the SCF.
    pub fn lattice_gradient(&self, structure: &Structure) -> [[f64; 3]; 3] {
        // `b_i · a_j = 2π δ_ij`, so `(A⁻¹)_ki = b_i[k] / 2π`.
        structure.reciprocal_lattice().map(|b| {
            std::array::from_fn(|j| {
                b.iter()
                    .zip(&self.total)
                    .map(|(x, row)| x * row[j])
                    .sum::<f64>()
                    / TAU
            })
        })
    }
}

impl Scf<'_> {
    /// Forces and stress of a finished SCF, both from the density matrices, density and
    /// potentials of its last iteration. Collective.
    ///
    /// The forces are those of [`Self::forces`]. The conditions under which the stress is the
    /// derivative of the free energy are the same: a converged SCF and
    /// [`ScfResult::overlap_modified`] equal to `0`. For GGA the stress uses the rule selected by
    /// [`crate::ScfParams::gga_gradient`]; the default Voronoi-neighbour rule is exact with `c_d` held
    /// fixed (`grid-poisson-xc.md` §4.5.3).
    ///
    /// # Errors
    ///
    /// Those of [`Self::forces`].
    pub fn forces_and_stress<C: Comm>(
        &mut self,
        result: &ScfResult,
        comm: &C,
    ) -> Result<(Forces, Stress), ScfError> {
        let (Some(state), Some(last)) = (&result.final_state, result.history.last()) else {
            return Err(ScfError::Input {
                detail: "the stress needs at least one SCF iteration; increase scf.maxIter"
                    .to_string(),
            });
        };
        // Needs the solver mutably, so it comes first.
        let delta_n = self.difference_density(&state.electron_density)?;
        let hartree_kernel = self.poisson.hartree_stress(comm, &delta_n)?;

        let rho = &result.density;
        let n_spin = self.params.n_spin();
        let (structure, tables) = (self.structure, &self.tables);
        let graph = || Arc::clone(rho.graph());
        let layout = || Arc::clone(rho.layout());
        let atoms = || Arc::clone(rho.partition());

        let pulay = compute_pulay_forces_and_stress(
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
        let kinetic = compute_kinetic_forces_and_stress(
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
        let nonlocal = compute_vnl_forces_and_stress(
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
        let mut grid_energy = last.energy.u_h1 + state.xc_grid_energy;
        let (neutral_atom_forces, neutral_atom) = if self.params.vna_projector {
            let term = compute_vna_forces_and_stress(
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
            )?;
            (term.forces, term.stress)
        } else {
            grid_energy += last.energy.u_na;
            let term = compute_v_na_grid_forces(
                comm,
                structure,
                &self.grid_tables,
                &self.spheres,
                &self.plan,
                &state.electron_density,
            )?;
            (term.forces, term.stress)
        };
        let basis_grid = compute_basis_grid_forces(
            comm,
            structure,
            self.species,
            &self.spheres,
            &self.plan,
            rho,
            &self.local_potential(&state.delta_v_h, &state.v_xc),
        )?;
        let atomic_density = compute_atomic_density_grid_forces(
            comm,
            structure,
            &self.grid_tables,
            &self.spheres,
            &self.plan,
            &state.delta_v_h,
        )?;
        let partial_core = compute_partial_core_grid_forces(
            comm,
            structure,
            &self.grid_tables,
            &self.open_core,
            &self.spheres,
            &self.plan,
            &state.v_xc,
        )?;
        let xc_grid = compute_atomic_xc_grid_term_forces_and_stress(
            comm,
            structure,
            &self.grid_tables,
            &self.spheres,
            &self.plan,
            &self.fields.atomic_density,
            &self.fields.pcc_density,
        )?;
        let xc_quadrature = compute_atomic_xc_quadrature_term_forces_and_stress(
            comm,
            structure,
            rho.graph(),
            rho.partition(),
            &self.grid_tables,
            AtomicXcQuadrature::default(),
        )?;
        let pair = compute_pair_energy_forces_and_stress(
            structure,
            rho.graph(),
            rho.partition(),
            &tables.electrostatics,
            &self.frozen,
            comm,
        )?;
        let gga_ctx = self
            .gga_gradient
            .as_ref()
            .map(|gradient| (&self.halo, gradient));
        let gga_gradient = compute_gga_gradient_stress(
            comm,
            self.params.xc,
            &state.electron_density,
            &self.fields.pcc_density,
            gga_ctx,
            self.params.zeta_clamp,
        )?;

        // The kernel returns the movement and the volume term together.
        let atomic_xc_volume = volume_stress(-self.correction.grid_energy);
        let mut atomic_xc_grid = xc_grid.stress;
        for (axis, row) in atomic_xc_grid.iter_mut().enumerate() {
            row[axis] -= atomic_xc_volume[axis][axis];
        }

        let stress = Stress {
            pulay: pulay.stress,
            kinetic: kinetic.stress,
            nonlocal: nonlocal.stress,
            neutral_atom,
            basis_grid: basis_grid.stress,
            atomic_density: atomic_density.stress,
            partial_core: partial_core.stress,
            grid_volume: volume_stress(grid_energy),
            hartree_kernel,
            gga_gradient,
            atomic_xc_grid,
            atomic_xc_volume,
            atomic_xc_quadrature: xc_quadrature.stress,
            pair: pair.stress,
            total: [[0.0; 3]; 3],
        }
        .with_total();
        let n_atoms = structure.n_atoms();
        let mut forces = Forces {
            pulay: pulay.forces,
            kinetic: kinetic.forces,
            nonlocal: nonlocal.forces,
            neutral_atom: neutral_atom_forces,
            basis_grid: basis_grid.forces,
            atomic_density: atomic_density.forces,
            partial_core: partial_core.forces,
            atomic_xc: sum_terms([&xc_grid.forces, &xc_quadrature.forces], n_atoms),
            pair: pair.forces,
            total: Vec::new(),
        };
        forces.total = sum_terms(forces.terms().map(|(_, f)| f), n_atoms);
        Ok((forces, stress))
    }
}
