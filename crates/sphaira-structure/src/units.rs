//! Unit factors of the input and the output (`geometry-md.md` §2, "Units and constants").
//!
//! The values are those of the reference, not the newest CODATA ones, so that inputs and outputs
//! can be compared. All other code works in Hartree atomic units.

/// `1 bohr` in Å.
pub const BOHR_IN_ANGSTROM: f64 = 0.529_177_249;

/// `1 Ha` in eV.
pub const HARTREE_IN_EV: f64 = 27.211_384_5;

/// Boltzmann constant in eV/K.
pub const BOLTZMANN_IN_EV_PER_K: f64 = 8.617_251_324e-5;

/// `1 GPa` in Ha/bohr³. It differs from the CODATA value by a relative `3e-5`.
///
/// # Examples
///
/// ```
/// use sphaira_structure::units::GPA_IN_HARTREE_PER_BOHR3;
/// let pressure = 3.398827e-3; // Ha/bohr³
/// assert!((pressure / GPA_IN_HARTREE_PER_BOHR3 - 100.0).abs() < 1e-12);
/// ```
pub const GPA_IN_HARTREE_PER_BOHR3: f64 = 0.339_882_7e-4;

/// `1 fs` in atomic units of time.
pub const FEMTOSECOND_IN_AU: f64 = 41.3411;

/// `1 u` (unified atomic mass unit) in electron masses.
pub const ATOMIC_MASS_UNIT_IN_ELECTRON_MASSES: f64 = 1.660538921 / 0.000910938291;

/// `1 m/s` in atomic units of velocity.
pub const METER_PER_SECOND_IN_AU: f64 = 0.457_102_8e-6;

#[cfg(test)]
mod tests {
    use super::*;

    /// The factors are given independently of each other in the book; they must fit together.
    #[test]
    fn factors_are_mutually_consistent() {
        // 1 m/s = 1e-5 Å/fs.
        let velocity = 1e-5 / BOHR_IN_ANGSTROM / FEMTOSECOND_IN_AU;
        assert!((velocity / METER_PER_SECOND_IN_AU - 1.0).abs() < 1e-5);
        // 1 eV/Å³ = 160.2176565 GPa.
        let pressure = BOHR_IN_ANGSTROM.powi(3) / HARTREE_IN_EV / 160.217_656_5;
        assert!((pressure / GPA_IN_HARTREE_PER_BOHR3 - 1.0).abs() < 4e-5);
        assert!((ATOMIC_MASS_UNIT_IN_ELECTRON_MASSES - 1822.888).abs() < 1e-3);
    }
}
