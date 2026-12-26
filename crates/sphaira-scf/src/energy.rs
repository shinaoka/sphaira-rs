//! Total-energy decomposition (`energy-force.md`, "Output energy components" and "Consistency
//! identities"; `data-structures.md` §8.1).

use sphaira_blocks::BlockMatrix;
use sphaira_comm::{Comm, Spin};
use sphaira_grid::RealField;

use crate::error::ScfError;

/// Energy components of a collinear calculation in Hartree, named as in the reference output.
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
    /// Entropy term `T S = k_B T · S/k_B` of the occupations (not part of `Utot`).
    pub entropy_energy: f64,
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

    /// Free energy `A = Utot - T S`, whose derivative the analytic forces are (`energy-force.md`,
    /// "Electronic temperature and forces").
    pub fn free_energy(&self) -> f64 {
        self.total() - self.entropy_energy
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

/// `g_s Σ_σ Tr(ρ^σ X)` over the pair graph (`g_s = 2` for `n_spin == 1`, `g_s = 1` for
/// `n_spin == 2`; `energy-force.md`, "Terms evaluated as matrix traces"). Collective.
pub(crate) fn trace<C: Comm>(
    rho: &BlockMatrix<f64>,
    x: &BlockMatrix<f64>,
    comm: &C,
) -> Result<f64, ScfError> {
    let g_s = if rho.n_spin() == 1 { 2.0 } else { 1.0 };
    Ok(g_s * rho.inner_product(x, comm)?)
}

/// Per-atom Mulliken populations `[up, down]` (`Σ_J Σ_μν ρ^σ_{Iμ,Jν} S_{Iμ,Jν}`).
///
/// For `n_spin == 1`, `up == down` (each equal to the single stored per-spin density matrix
/// contracted with `S`, so `up + down` is the total atom population). Collective.
pub(crate) fn atom_spin_populations<C: Comm>(
    rho: &BlockMatrix<f64>,
    overlap: &BlockMatrix<f64>,
    comm: &C,
) -> Result<Vec<[f64; 2]>, ScfError> {
    let n_atoms = rho.graph().n_atoms();
    let n_spin = rho.n_spin();
    let mut local = vec![0.0; 2 * n_atoms];
    for (i, &pair) in rho.local_pairs().iter().enumerate() {
        let s = overlap
            .block(Spin::new(0), pair)
            .ok_or_else(|| ScfError::Input {
                detail: "density and overlap matrices are distributed differently".to_string(),
            })?;
        let atom = rho.graph().pair_row(pair).index();
        let up: f64 = rho
            .local_block(Spin::new(0), i)
            .iter()
            .zip(s)
            .map(|(&a, &b)| a * b)
            .sum();
        let dn = if n_spin == 2 {
            rho.local_block(Spin::new(1), i)
                .iter()
                .zip(s)
                .map(|(&a, &b)| a * b)
                .sum()
        } else {
            up
        };
        local[2 * atom] += up;
        local[2 * atom + 1] += dn;
    }
    let mut total = vec![0.0; 2 * n_atoms];
    comm.allreduce_ordered(&local, &mut total);
    Ok(total.as_chunks::<2>().0.to_vec())
}

/// `ΔV Σ_p n(r_p) f(r_p)` for a spin-independent field `f` (`f.n_spin() == 1`), where
/// `n = 2 n_0` when `density.n_spin() == 1` and `n = n_↑ + n_↓` when `density.n_spin() == 2`
/// (ordered reduction). Collective.
pub(crate) fn total_density_integral<C: Comm>(density: &RealField, f: &RealField, comm: &C) -> f64 {
    debug_assert_eq!(f.n_spin(), 1);
    let pot = f.spin_slice(Spin::new(0));
    let local: f64 = if density.n_spin() == 1 {
        density
            .spin_slice(Spin::new(0))
            .iter()
            .zip(pot)
            .map(|(&n, &v)| 2.0 * n * v)
            .sum()
    } else {
        density
            .spin_slice(Spin::new(0))
            .iter()
            .zip(density.spin_slice(Spin::new(1)))
            .zip(pot)
            .map(|((&u, &d), &v)| (u + d) * v)
            .sum()
    };
    let mut total = [0.0];
    comm.allreduce_ordered(&[local], &mut total);
    total[0] * density.spec().voxel_volume()
}

/// `ΔV Σ_p g_s Σ_σ n_σ(r_p) f_σ(r_p)` for a spin-resolved field `f` (`f.n_spin() == density.n_spin()`),
/// such as `v_{xc,σ}` in the Harris double-counting term (`energy-force.md`, "Band energy and
/// double counting"). Collective.
pub(crate) fn spin_density_integral<C: Comm>(density: &RealField, f: &RealField, comm: &C) -> f64 {
    debug_assert_eq!(density.n_spin(), f.n_spin());
    let local: f64 = if density.n_spin() == 1 {
        density
            .spin_slice(Spin::new(0))
            .iter()
            .zip(f.spin_slice(Spin::new(0)))
            .map(|(&n, &v)| 2.0 * n * v)
            .sum()
    } else {
        let up: f64 = density
            .spin_slice(Spin::new(0))
            .iter()
            .zip(f.spin_slice(Spin::new(0)))
            .map(|(&n, &v)| n * v)
            .sum();
        let dn: f64 = density
            .spin_slice(Spin::new(1))
            .iter()
            .zip(f.spin_slice(Spin::new(1)))
            .map(|(&n, &v)| n * v)
            .sum();
        up + dn
    };
    let mut total = [0.0];
    comm.allreduce_ordered(&[local], &mut total);
    total[0] * density.spec().voxel_volume()
}
