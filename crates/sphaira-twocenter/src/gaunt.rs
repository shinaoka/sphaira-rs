//! Exact real Gaunt coefficients and the C² pair damping function.
//!
//! Implements:
//! * Real Gaunt coefficients `G^R(l1 μ1, l2 μ2, L λ) = ∫ dΩ S_{l1 μ1} S_{l2 μ2} S_{L λ}` for the
//!   book's real spherical harmonics (`pao-basis.md`, "Real spherical harmonics";
//!   `two-center-overlap-kinetic.md` §2–4; `neutral-atom.md` §4).
//! * The C² quintic pair damping function (`nonlocal-pseudopotential.md` §3.4;
//!   `neutral-atom.md` §3.6).

use std::f64::consts::{FRAC_1_SQRT_2, PI};

use sphaira_atomdata::{YlmComponent, YlmKind, component_order};

#[cfg(test)]
mod tests;

/// One nonzero entry `(mu1, mu2, lambda, coeff)` of the real Gaunt tensor for fixed `(l1, l2, L)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RealGauntEntry {
    /// Component index `0..2*l1+1` of the first real spherical harmonic.
    pub mu1: usize,
    /// Component index `0..2*l2+1` of the second real spherical harmonic.
    pub mu2: usize,
    /// Component index `0..2*L+1` of the coupled real spherical harmonic.
    pub lambda: usize,
    /// Value `∫ dΩ S_{l1, mu1}(r̂) S_{l2, mu2}(r̂) S_{L, lambda}(r̂)`.
    pub coeff: f64,
}

/// Precomputed sparse table of real Gaunt coefficients `G^R(l1 μ1, l2 μ2, L λ)` for
/// `0 <= l1 <= l1_max`, `0 <= l2 <= l2_max`, and all allowed `L` (`|l1 - l2| <= L <= l1 + l2`,
/// `l1 + l2 + L` even).
///
/// # Examples
///
/// ```
/// use sphaira_twocenter::gaunt::RealGauntTable;
///
/// let table = RealGauntTable::new(2, 2);
/// // ∫ S_{1,x} S_{1,x} S_{0,0} dΩ = 1 / sqrt(4π).
/// let entries = table.entries(1, 1, 0);
/// assert_eq!(entries.len(), 3);
/// let inv_sqrt_4pi = 1.0 / (4.0 * std::f64::consts::PI).sqrt();
/// for e in entries {
///     assert_eq!(e.mu1, e.mu2);
///     assert!((e.coeff - inv_sqrt_4pi).abs() < 1e-14);
/// }
/// ```
#[derive(Clone, Debug)]
pub struct RealGauntTable {
    l1_max: usize,
    l2_max: usize,
    /// Indexed by `(l1 * (l2_max + 1) + l2)` -> Vec of `(L, Vec<RealGauntEntry>)`.
    blocks: Vec<Vec<(usize, Vec<RealGauntEntry>)>>,
}

type RealYlmTransformRows = Vec<Vec<(i32, [f64; 2])>>;

impl RealGauntTable {
    /// Builds all nonzero real Gaunt coefficients for `0 <= l1 <= l1_max`, `0 <= l2 <= l2_max`.
    pub fn new(l1_max: usize, l2_max: usize) -> Self {
        let max_l = l1_max + l2_max;
        let max_fact = 2 * (l1_max + l2_max) + 2;
        let ln_fact = precompute_ln_factorials(max_fact);

        // Precompute the sparse unitary transform rows U^{(l)}_{mu, m} for l = 0..=max_l.
        let transforms: Vec<RealYlmTransformRows> =
            (0..=max_l).map(real_from_complex_rows).collect();

        let stride = l2_max + 1;
        let mut blocks = Vec::with_capacity((l1_max + 1) * stride);
        for l1 in 0..=l1_max {
            for l2 in 0..=l2_max {
                let mut l_list = Vec::new();
                let l_min = l1.abs_diff(l2);
                let l_hi = l1 + l2;
                let mut big_l = l_min;
                while big_l <= l_hi {
                    let entries = compute_real_gaunt_block(
                        l1,
                        l2,
                        big_l,
                        &transforms[l1],
                        &transforms[l2],
                        &transforms[big_l],
                        &ln_fact,
                    );
                    l_list.push((big_l, entries));
                    big_l += 2;
                }
                blocks.push(l_list);
            }
        }

        Self {
            l1_max,
            l2_max,
            blocks,
        }
    }

    /// Maximum `l1` covered by this table.
    pub fn l1_max(&self) -> usize {
        self.l1_max
    }

    /// Maximum `l2` covered by this table.
    pub fn l2_max(&self) -> usize {
        self.l2_max
    }

    /// All `(L, entries)` pairs for `(l1, l2)`, with `L` running from `|l1 - l2|` to `l1 + l2`
    /// in steps of 2.
    ///
    /// # Panics
    ///
    /// If `l1 > self.l1_max()` or `l2 > self.l2_max()`.
    pub fn l_blocks(&self, l1: usize, l2: usize) -> &[(usize, Vec<RealGauntEntry>)] {
        assert!(l1 <= self.l1_max, "l1 ({l1}) > l1_max ({})", self.l1_max);
        assert!(l2 <= self.l2_max, "l2 ({l2}) > l2_max ({})", self.l2_max);
        &self.blocks[l1 * (self.l2_max + 1) + l2]
    }

    /// Nonzero real Gaunt entries for a specific `(l1, l2, L)` triple (empty if forbidden by
    /// triangle or parity selection rules).
    ///
    /// # Panics
    ///
    /// If `l1 > self.l1_max()` or `l2 > self.l2_max()`.
    pub fn entries(&self, l1: usize, l2: usize, big_l: usize) -> &[RealGauntEntry] {
        let l_min = l1.abs_diff(l2);
        if big_l < l_min || big_l > l1 + l2 || !(l1 + l2 + big_l).is_multiple_of(2) {
            return &[];
        }
        let idx = (big_l - l_min) / 2;
        &self.l_blocks(l1, l2)[idx].1
    }
}

/// C² quintic pair damping function (`nonlocal-pseudopotential.md` §3.4; `neutral-atom.md` §3.6).
///
/// With transition width 1 bohr and `r_cut = r_{c,I} + r_{c,J}`:
/// * `1.0` for `d <= r_cut - 1.0`,
/// * `10 t^3 - 15 t^4 + 6 t^5` with `t = r_cut - d` for `r_cut - 1.0 < d < r_cut`,
/// * `0.0` for `d >= r_cut`.
///
/// Continuous up to the second derivative at both ends (`d = r_cut - 1` and `d = r_cut`).
///
/// # Examples
///
/// ```
/// use sphaira_twocenter::gaunt::damping_factor;
///
/// assert_eq!(damping_factor(5.0, 10.0), 1.0);
/// assert_eq!(damping_factor(9.0, 10.0), 1.0);
/// assert!((damping_factor(9.5, 10.0) - 0.5).abs() < 1e-15);
/// assert_eq!(damping_factor(10.0, 10.0), 0.0);
/// assert_eq!(damping_factor(11.0, 10.0), 0.0);
/// ```
pub fn damping_factor(d: f64, r_cut: f64) -> f64 {
    if d <= r_cut - 1.0 {
        1.0
    } else if d >= r_cut {
        0.0
    } else {
        let t = r_cut - d;
        let t2 = t * t;
        let t3 = t2 * t;
        t3 * (10.0 - 15.0 * t + 6.0 * t2)
    }
}

/// Derivative `d f / d d` of the C² quintic pair damping function [`damping_factor`]
/// (`nonlocal-pseudopotential.md` §3.4; `neutral-atom.md` §3.6, §7.1).
///
/// With `t = r_cut - d` this is `-30 t² (1 - t)²` inside `r_cut - 1 < d < r_cut`, and `0` outside
/// (the derivative is continuous at both ends).
///
/// # Examples
///
/// ```
/// use sphaira_twocenter::gaunt::damping_factor_derivative;
///
/// assert_eq!(damping_factor_derivative(5.0, 10.0), 0.0);
/// assert_eq!(damping_factor_derivative(10.0, 10.0), 0.0);
/// assert!((damping_factor_derivative(9.5, 10.0) + 30.0 * 0.25 * 0.25).abs() < 1e-15);
/// ```
pub fn damping_factor_derivative(d: f64, r_cut: f64) -> f64 {
    if d <= r_cut - 1.0 || d >= r_cut {
        0.0
    } else {
        let t = r_cut - d;
        let omt = 1.0 - t;
        -30.0 * t * t * omt * omt
    }
}

/// Sign factor `i^{l1 - l2 - L} = (-1)^{(l1 - l2 - L) / 2}` for `l1 + l2 + L` even
/// (`two-center-overlap-kinetic.md` §2).
#[inline]
pub fn two_center_phase(l1: usize, l2: usize, big_l: usize) -> f64 {
    debug_assert!((l1 + l2 + big_l).is_multiple_of(2));
    let half = (l1 as isize - l2 as isize - big_l as isize) / 2;
    if half.rem_euclid(2) == 0 { 1.0 } else { -1.0 }
}

/// Sparse rows of the unitary matrix `U^{(l)}` such that `S_{l, mu} = Σ_m U^{(l)}_{mu, m} Y_{l, m}`
/// (`pao-basis.md`, "Real spherical harmonics").
///
/// Each complex coefficient is stored as `[re, im]`.
fn real_from_complex_rows(l: usize) -> Vec<Vec<(i32, [f64; 2])>> {
    component_order(l)
        .into_iter()
        .map(|YlmComponent { m, kind }| {
            let m_i = m as i32;
            let sign = if m % 2 == 0 { 1.0 } else { -1.0 };
            match kind {
                YlmKind::Zero => vec![(0, [1.0, 0.0])],
                // S_{l, m, cos} = ((-1)^m Y_{l, m} + Y_{l, -m}) / sqrt(2)
                YlmKind::Cos => vec![
                    (m_i, [sign * FRAC_1_SQRT_2, 0.0]),
                    (-m_i, [FRAC_1_SQRT_2, 0.0]),
                ],
                // S_{l, m, sin} = -i * ((-1)^m Y_{l, m} - Y_{l, -m}) / sqrt(2)
                YlmKind::Sin => vec![
                    (m_i, [0.0, -sign * FRAC_1_SQRT_2]),
                    (-m_i, [0.0, FRAC_1_SQRT_2]),
                ],
            }
        })
        .collect()
}

fn compute_real_gaunt_block(
    l1: usize,
    l2: usize,
    big_l: usize,
    u1: &[Vec<(i32, [f64; 2])>],
    u2: &[Vec<(i32, [f64; 2])>],
    ul: &[Vec<(i32, [f64; 2])>],
    ln_fact: &[f64],
) -> Vec<RealGauntEntry> {
    let pref = (((2 * l1 + 1) * (2 * l2 + 1) * (2 * big_l + 1)) as f64 / (4.0 * PI)).sqrt();
    let w3j_zero = wigner_3j(l1, l2, big_l, 0, 0, 0, ln_fact);
    if w3j_zero == 0.0 {
        return Vec::new();
    }
    let common = pref * w3j_zero;

    let mut entries = Vec::new();
    for (mu1, row1) in u1.iter().enumerate() {
        for (mu2, row2) in u2.iter().enumerate() {
            for (lambda, rowl) in ul.iter().enumerate() {
                let mut sum_re = 0.0;
                let mut sum_im = 0.0;
                for &(m1, c1) in row1 {
                    // conj(U^{(l1)}_{mu1, m1}) pairs with Y^*_{l1, m1}.
                    let c1_conj = [c1[0], -c1[1]];
                    let sign_m1 = if m1.rem_euclid(2) == 0 { 1.0 } else { -1.0 };
                    for &(m2, c2) in row2 {
                        let p12 = cmul(c1_conj, c2);
                        for &(ml, cl) in rowl {
                            if m1 != m2 + ml {
                                continue;
                            }
                            let g_complex =
                                common * sign_m1 * wigner_3j(l1, l2, big_l, -m1, m2, ml, ln_fact);
                            let p = cmul(p12, cl);
                            sum_re += p[0] * g_complex;
                            sum_im += p[1] * g_complex;
                        }
                    }
                }
                debug_assert!(
                    sum_im.abs() < 1e-12,
                    "real Gaunt imaginary residual {sum_im} for ({l1},{mu1}; {l2},{mu2}; {big_l},{lambda})"
                );
                if sum_re.abs() > 1e-15 {
                    entries.push(RealGauntEntry {
                        mu1,
                        mu2,
                        lambda,
                        coeff: sum_re,
                    });
                }
            }
        }
    }
    entries
}

#[inline]
fn cmul(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]]
}

fn precompute_ln_factorials(n_max: usize) -> Vec<f64> {
    let mut out = vec![0.0; n_max + 1];
    for n in 1..=n_max {
        out[n] = out[n - 1] + (n as f64).ln();
    }
    out
}

/// Wigner 3j symbol `(j1 j2 j3; m1 m2 m3)` via Racah's exact finite sum.
fn wigner_3j(j1: usize, j2: usize, j3: usize, m1: i32, m2: i32, m3: i32, ln_fact: &[f64]) -> f64 {
    if m1 + m2 + m3 != 0 {
        return 0.0;
    }
    let (j1i, j2i, j3i) = (j1 as i32, j2 as i32, j3 as i32);
    if m1.abs() > j1i || m2.abs() > j2i || m3.abs() > j3i {
        return 0.0;
    }
    if j3 < j1.abs_diff(j2) || j3 > j1 + j2 {
        return 0.0;
    }

    let a = (j1 + j2 - j3) as i32;
    let b = (j1 + j3 - j2) as i32;
    let c = (j2 + j3 - j1) as i32;
    let total = j1 + j2 + j3 + 1;

    let ln_tri =
        0.5 * (ln_fact[a as usize] + ln_fact[b as usize] + ln_fact[c as usize] - ln_fact[total]);
    let ln_m = 0.5
        * (ln_fact[(j1i + m1) as usize]
            + ln_fact[(j1i - m1) as usize]
            + ln_fact[(j2i + m2) as usize]
            + ln_fact[(j2i - m2) as usize]
            + ln_fact[(j3i + m3) as usize]
            + ln_fact[(j3i - m3) as usize]);
    let ln_pref = ln_tri + ln_m;

    let t_min = 0.max(j2i - j3i - m1).max(j1i - j3i + m2);
    let t_max = a.min(j1i - m1).min(j2i + m2);
    if t_min > t_max {
        return 0.0;
    }

    let mut sum = 0.0;
    for t in t_min..=t_max {
        let ln_den = ln_fact[t as usize]
            + ln_fact[(a - t) as usize]
            + ln_fact[(j1i - m1 - t) as usize]
            + ln_fact[(j2i + m2 - t) as usize]
            + ln_fact[(j3i - j2i + m1 + t) as usize]
            + ln_fact[(j3i - j1i - m2 + t) as usize];
        let term = (ln_pref - ln_den).exp();
        if t.rem_euclid(2) == 0 {
            sum += term;
        } else {
            sum -= term;
        }
    }

    let outer_exp = j1i - j2i - m3;
    if outer_exp.rem_euclid(2) == 0 {
        sum
    } else {
        -sum
    }
}
