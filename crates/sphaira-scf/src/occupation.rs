//! Fermi–Dirac occupations and the chemical potential (`density-mixing.md` §1).

use crate::error::ScfError;

/// Boltzmann constant in eV/K used by the reference.
const BOLTZMANN_EV_PER_K: f64 = 8.617_251_324e-5;
/// Electron volts per Hartree used by the reference.
const EV_PER_HARTREE: f64 = 27.211_384_5;
/// Stopping tolerance on `|N(μ) - N_e|`.
const TOLERANCE: f64 = 1e-12;
/// Largest number of bisection steps.
const MAX_ITERATIONS: usize = 1000;
/// Temperature in Kelvin of the preliminary search that provides the first trial point.
const FIRST_STAGE_TEMPERATURE: f64 = 1200.0;
/// Occupation of the last computed state above which it is reported.
const LAST_STATE_THRESHOLD: f64 = 1e-12;

/// `k_B T` in Hartree for a temperature in Kelvin.
pub fn thermal_energy(temperature_kelvin: f64) -> f64 {
    BOLTZMANN_EV_PER_K * temperature_kelvin / EV_PER_HARTREE
}

/// `f(ε) = 1 / (1 + e^x)`, `x = (ε - μ) / k_B T` clipped to `[-60, 60]`.
pub fn fermi(energy: f64, mu: f64, kt: f64) -> f64 {
    let x = ((energy - mu) / kt).clamp(-60.0, 60.0);
    1.0 / (1.0 + x.exp())
}

/// Entropy of one state in units of `k_B`, `-(f ln f + g ln g)`, with the hole occupation
/// `g = 1 - f` evaluated as `fermi(μ, ε)`, which keeps it accurate and nonzero for `f -> 1`.
fn state_entropy(energy: f64, mu: f64, kt: f64) -> f64 {
    let (f, g) = (fermi(energy, mu, kt), fermi(mu, energy, kt));
    -(f * f.ln() + g * g.ln())
}

/// Parameters of the chemical potential search.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OccupationParams {
    /// Number of electrons `N_e`.
    pub n_electrons: f64,
    /// Electronic temperature in Kelvin (`scf.ElectronicTemperature`).
    pub temperature: f64,
    /// Initial bisection interval in Hartree.
    pub interval: [f64; 2],
}

/// Occupations of all states with a common chemical potential.
#[derive(Clone, Debug, PartialEq)]
pub struct Occupations {
    /// Chemical potential in Hartree.
    pub mu: f64,
    /// `f[k][spin][ν]`, each `≤ 1`.
    pub f: Vec<Vec<Vec<f64>>>,
    /// `N(μ)`, including the spin factor.
    pub n_electrons: f64,
    /// Band energy `U_ele` including the spin factor (`band_energy_spin[0] + band_energy_spin[1]`).
    pub band_energy: f64,
    /// Per-channel band energies `[up, down]` in Hartree (`density-mixing.md` §1, "Band energy"):
    /// `U_ele^σ = Σ_k w_k Σ_n f^σ_n e^σ_n`. With one stored spin channel (`g_s = 2`), both
    /// entries are `U_ele / 2`; with collinear spin (`g_s = 1`), they are the up and down
    /// channels. Their sum is [`Self::band_energy`].
    pub band_energy_spin: [f64; 2],
    /// Electronic entropy in units of `k_B` (`energy-force.md`, "Electronic temperature and
    /// forces"): `-g_s Σ_k w_k Σ_nσ [f ln f + (1-f) ln(1-f)]`.
    pub entropy: f64,
    /// Largest occupation of the last computed state over all k points and spins, if it exceeds
    /// `1e-12`: the number of computed states should then be increased.
    pub last_state_warning: Option<f64>,
}

/// Finds the common `μ` with `N(μ) = N_e` by bisection.
///
/// `eigenvalues[k][spin]` are the computed levels, `weights[k]` the integer k weights. There is
/// one spin channel without spin polarization (factor `g_s = 2`) and two with it (`g_s = 1`).
///
/// # Errors
///
/// * [`ScfError::Input`] for a non-positive temperature, an empty or mismatched k list, or zero total weight.
/// * [`ScfError::ElectronCount`] if the states cannot hold `N_e` electrons.
/// * [`ScfError::ChemicalPotential`] for a non-finite residual or failure to converge in 1000 steps.
pub fn chemical_potential(
    eigenvalues: &[Vec<Vec<f64>>],
    weights: &[usize],
    params: &OccupationParams,
) -> Result<Occupations, ScfError> {
    let n_spin = eigenvalues.first().map_or(0, Vec::len);
    if eigenvalues.len() != weights.len()
        || !(n_spin == 1 || n_spin == 2)
        || eigenvalues.iter().any(|k| k.len() != n_spin)
        || params.temperature.is_nan()
        || params.temperature <= 0.0
    {
        return Err(ScfError::Input {
            detail: "one weight per k point, 1 or 2 spins and a positive temperature are required"
                .to_string(),
        });
    }
    let kt = thermal_energy(params.temperature);
    let g_s = if n_spin == 1 { 2.0 } else { 1.0 };
    let total_weight: f64 = weights.iter().map(|&w| w as f64).sum();
    if total_weight == 0.0 {
        return Err(ScfError::Input {
            detail: "total k-point weight must be positive".to_string(),
        });
    }
    let n_e = params.n_electrons;

    // Weighted sum over k and spin in fixed order; the weights are normalized at the end.
    let sum = |term: &dyn Fn(f64) -> f64| -> f64 {
        let mut total = 0.0;
        for (k, &w) in eigenvalues.iter().zip(weights) {
            let mut at_k = 0.0;
            for spin in k {
                for &e in spin {
                    at_k += term(e);
                }
            }
            total += w as f64 * at_k;
        }
        g_s * total / total_weight
    };

    let capacity = sum(&|_| 1.0);
    if n_e.is_nan() || n_e < 0.0 || n_e > capacity + TOLERANCE {
        return Err(ScfError::ElectronCount {
            n_electrons: n_e,
            capacity,
        });
    }

    // Bisection at thermal energy `kt`, optionally starting from a given trial point.
    let bisect = |kt: f64, trial: Option<f64>| -> Result<(f64, f64), ScfError> {
        let [mut lo, mut hi] = params.interval;
        let mut mu = trial.unwrap_or(0.5 * (lo + hi));
        let mut iterations = 1;
        loop {
            let count = sum(&|e| fermi(e, mu, kt));
            let residual = (count - n_e).abs();
            if residual.is_finite() && residual < TOLERANCE {
                return Ok((mu, count));
            }
            if !residual.is_finite() || iterations == MAX_ITERATIONS {
                return Err(ScfError::ChemicalPotential {
                    residual,
                    iterations,
                });
            }
            if count < n_e {
                lo = mu;
            } else {
                hi = mu;
            }
            mu = 0.5 * (lo + hi);
            iterations += 1;
        }
    };
    // `density-mixing.md` §1: the reference first solves at 1200 K and takes that `μ` as the
    // first trial point. In a gap `N(μ)` is flat, so this decides which `μ` is returned.
    let (start, _) = bisect(thermal_energy(FIRST_STAGE_TEMPERATURE), None)?;
    let (mu, count) = bisect(kt, Some(start))?;

    let f: Vec<Vec<Vec<f64>>> = eigenvalues
        .iter()
        .map(|k| {
            k.iter()
                .map(|spin| spin.iter().map(|&e| fermi(e, mu, kt)).collect())
                .collect()
        })
        .collect();
    let channel = |spin: usize| -> f64 {
        let mut total = 0.0;
        for ((k, &w), fk) in eigenvalues.iter().zip(weights).zip(&f) {
            let mut at_k = 0.0;
            for (&e, &occ) in k[spin].iter().zip(&fk[spin]) {
                at_k += occ * e;
            }
            total += w as f64 * at_k;
        }
        total / total_weight
    };
    let band_energy_spin = if n_spin == 1 {
        let one = channel(0);
        [one, one]
    } else {
        [channel(0), channel(1)]
    };
    let band_energy = if n_spin == 1 {
        2.0 * band_energy_spin[0]
    } else {
        band_energy_spin[0] + band_energy_spin[1]
    };
    let last = f
        .iter()
        .flatten()
        .filter_map(|spin| spin.last().copied())
        .fold(0.0f64, f64::max);
    Ok(Occupations {
        mu,
        f,
        n_electrons: count,
        band_energy,
        band_energy_spin,
        entropy: sum(&|e| state_entropy(e, mu, kt)),
        last_state_warning: (last > LAST_STATE_THRESHOLD).then_some(last),
    })
}
