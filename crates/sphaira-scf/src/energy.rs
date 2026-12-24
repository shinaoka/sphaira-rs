//! Total-energy decomposition (`energy-force.md`, "Output energy components" and "Consistency
//! identities"; `data-structures.md` §8.1).

use sphaira_blocks::BlockMatrix;
use sphaira_comm::{Comm, Spin};
use sphaira_grid::RealField;

use crate::error::ScfError;

/// Energy components of a non-spin-polarized calculation in Hartree, named as in the reference
/// output.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct EnergyTerms {
    /// Band energy (not part of `Utot`).
    pub u_ele: f64,
    /// Kinetic energy.
    pub u_kin: f64,
    /// Screened atomic Hartree pair energy.
    pub u_h0: f64,
    /// Difference-density Hartree energy.
    pub u_h1: f64,
    /// Neutral-atom potential energy (projector trace or grid sum).
    pub u_na: f64,
    /// Nonlocal pseudopotential energy.
    pub u_nl: f64,
    /// Exchange-correlation energy, spin up.
    pub u_xc0: f64,
    /// Exchange-correlation energy, spin down.
    pub u_xc1: f64,
    /// Core-core point-charge energy.
    pub u_core: f64,
    /// `ΔV Σ n δV_H` with the potential of the Hamiltonian (double counting).
    pub double_counting_hartree: f64,
    /// `ΔV Σ Σ_σ n_σ v_xc,σ` with the potential of the Hamiltonian (double counting).
    pub double_counting_xc: f64,
}

impl EnergyTerms {
    /// `Utot`, the sum of the components.
    pub fn total(&self) -> f64 {
        self.u_kin
            + self.u_h0
            + self.u_h1
            + self.u_na
            + self.u_nl
            + self.u_xc0
            + self.u_xc1
            + self.u_core
    }

    /// The Harris-type (double-counting) form of `Utot`; equals [`Self::total`] only for a
    /// converged SCF.
    pub fn harris_total(&self) -> f64 {
        self.u_ele - self.double_counting_hartree + self.u_h1 - self.double_counting_xc
            + self.u_xc0
            + self.u_xc1
            + self.u_core
            + self.u_h0
    }

    /// `(label, value)` pairs of the reference output, ending with `Utot`.
    pub fn labeled(&self) -> [(&'static str, f64); 10] {
        [
            ("Uele", self.u_ele),
            ("Ukin", self.u_kin),
            ("UH0", self.u_h0),
            ("UH1", self.u_h1),
            ("Una", self.u_na),
            ("Unl", self.u_nl),
            ("Uxc0", self.u_xc0),
            ("Uxc1", self.u_xc1),
            ("Ucore", self.u_core),
            ("Utot", self.total()),
        ]
    }
}

/// `g_s Tr ρX` over the pair graph with the spin factor 2 of non-spin-polarized calculations
/// (`energy-force.md`, "Terms evaluated as matrix traces"). Collective.
pub(crate) fn trace<C: Comm>(
    rho: &BlockMatrix<f64>,
    x: &BlockMatrix<f64>,
    comm: &C,
) -> Result<f64, ScfError> {
    Ok(2.0 * rho.inner_product(x, comm)?)
}

/// Mulliken population of each atom over both spins, `2 Σ_J Σ_μν ρ_{Iμ,Jν} S_{Iμ,Jν}`, for the
/// non-spin-polarized `rho` (per spin). Collective.
pub(crate) fn atom_populations<C: Comm>(
    rho: &BlockMatrix<f64>,
    overlap: &BlockMatrix<f64>,
    comm: &C,
) -> Result<Vec<f64>, ScfError> {
    let mut local = vec![0.0; rho.graph().n_atoms()];
    for (i, &pair) in rho.local_pairs().iter().enumerate() {
        let s = overlap
            .block(Spin::new(0), pair)
            .ok_or_else(|| ScfError::Input {
                detail: "density and overlap matrices are distributed differently".to_string(),
            })?;
        let block = rho.local_block(Spin::new(0), i);
        local[rho.graph().pair_row(pair).index()] +=
            2.0 * block.iter().zip(s).map(|(&a, &b)| a * b).sum::<f64>();
    }
    let mut total = vec![0.0; local.len()];
    comm.allreduce_ordered(&local, &mut total);
    Ok(total)
}

/// `ΔV Σ_p n(r_p) f(r_p)` for the total density `n = 2 n_half` (ordered reduction). Collective.
pub(crate) fn total_density_integral<C: Comm>(
    half_density: &RealField,
    f: &RealField,
    comm: &C,
) -> f64 {
    let local: f64 = half_density
        .spin_slice(Spin::new(0))
        .iter()
        .zip(f.spin_slice(Spin::new(0)))
        .map(|(&n, &v)| 2.0 * n * v)
        .sum();
    let mut total = [0.0];
    comm.allreduce_ordered(&[local], &mut total);
    total[0] * half_density.spec().voxel_volume()
}
