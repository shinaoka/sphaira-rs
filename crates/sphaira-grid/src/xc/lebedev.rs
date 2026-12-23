//! Lebedev angular quadrature rules on the unit sphere (`grid-poisson-xc.md` §4.7;
//! `energy-force.md`, "Atomic-density correction to exchange-correlation").
//!
//! Rules are generated from octahedral-symmetry orbit parameters (Lebedev 1976; Lebedev & Laikov,
//! *Doklady Mathematics* **59**(3), 477–481 (1999)), with weights normalized so `Σ_a w_a = 4π`.
//!
//! Local stand-in waiting on upstream `lebedev_rule` in `tenferro-sci-rs`
//! (`tensor4all/tenferro-sci-rs#101`, SciPy 1.15+ coverage).

use std::f64::consts::PI;

use crate::error::GridError;

/// Default number of Lebedev angular points for the atomic-density XC correction
/// (`scf.Num.Leb.Grid`, `grid-poisson-xc.md` §4.7).
pub const DEFAULT_LEBEDEV_POINTS: usize = 590;

/// Supported Lebedev angular grid sizes (`scf.Num.Leb.Grid`).
pub const SUPPORTED_LEBEDEV_ORDERS: &[usize] = &[50, 110, 194, 302, 434, 590];

/// A Lebedev quadrature rule on the unit sphere `S^2` (`Σ w_a = 4π`).
///
/// # Examples
///
/// ```
/// use std::f64::consts::PI;
/// use sphaira_grid::{DEFAULT_LEBEDEV_POINTS, LebedevRule};
///
/// let rule = LebedevRule::new(DEFAULT_LEBEDEV_POINTS).unwrap();
/// assert_eq!(rule.len(), 590);
/// let sum: f64 = rule.weights().iter().sum();
/// assert!((sum - 4.0 * PI).abs() < 1e-13);
/// ```
#[derive(Clone, Debug)]
pub struct LebedevRule {
    n_points: usize,
    algebraic_degree: usize,
    /// Unit direction vectors `û_a = [x, y, z]`.
    points: Vec<[f64; 3]>,
    /// Quadrature weights `w_a` summing to `4π`.
    weights: Vec<f64>,
}

struct OrbitSpec {
    n_points: usize,
    algebraic_degree: usize,
    a1: Option<f64>,
    a2: Option<f64>,
    a3: Option<f64>,
    /// `(a, b, w)` for 24-point orbits `(±a, ±a, ±b)` and permutations.
    b: &'static [(f64, f64, f64)],
    /// `(p, q, w)` for 24-point orbits `(0, ±p, ±q)` and permutations.
    c: &'static [(f64, f64, f64)],
    /// `(r, s, t, w)` for 48-point orbits `(±r, ±s, ±t)` and permutations.
    d: &'static [(f64, f64, f64, f64)],
}

// upstream: tensor4all/tenferro-sci-rs#101
impl LebedevRule {
    /// Builds a Lebedev quadrature rule with `n_points` angular nodes (`grid-poisson-xc.md` §4.7).
    ///
    /// Supported point counts: `50` (degree 11), `110` (degree 17), `194` (degree 23),
    /// `302` (degree 29), `434` (degree 35), and `590` (degree 41, [`DEFAULT_LEBEDEV_POINTS`]).
    ///
    /// # Errors
    ///
    /// [`GridError::InvalidParameter`] if `n_points` is not one of [`SUPPORTED_LEBEDEV_ORDERS`].
    pub fn new(n_points: usize) -> Result<Self, GridError> {
        let spec = match n_points {
            50 => &LEBEDEV_50,
            110 => &LEBEDEV_110,
            194 => &LEBEDEV_194,
            302 => &LEBEDEV_302,
            434 => &LEBEDEV_434,
            590 => &LEBEDEV_590,
            other => {
                return Err(GridError::InvalidParameter {
                    detail: format!(
                        "unsupported Lebedev grid size {other}; supported sizes are {SUPPORTED_LEBEDEV_ORDERS:?}"
                    ),
                });
            }
        };
        Ok(expand_orbits(spec))
    }

    /// Number of angular points `N_leb`.
    pub fn len(&self) -> usize {
        self.n_points
    }

    /// Always `false` for valid rules.
    pub fn is_empty(&self) -> bool {
        self.n_points == 0
    }

    /// Exact polynomial / spherical-harmonic degree `L` of this rule.
    pub fn algebraic_degree(&self) -> usize {
        self.algebraic_degree
    }

    /// Unit vectors `û_a` on `S^2`.
    pub fn points(&self) -> &[[f64; 3]] {
        &self.points
    }

    /// Angular weights `w_a` (summing to `4π`).
    pub fn weights(&self) -> &[f64] {
        &self.weights
    }
}

fn expand_orbits(spec: &OrbitSpec) -> LebedevRule {
    let mut points = Vec::with_capacity(spec.n_points);
    let mut weights = Vec::with_capacity(spec.n_points);
    let four_pi = 4.0 * PI;

    // A1: 6 axis points (±1, 0, 0) and permutations.
    if let Some(w) = spec.a1 {
        let w4 = four_pi * w;
        for &p in &[
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
        ] {
            points.push(p);
            weights.push(w4);
        }
    }

    // A2: 12 edge-midpoint points (±h, ±h, 0) and permutations, h = 1/sqrt(2).
    if let Some(w) = spec.a2 {
        let w4 = four_pi * w;
        let h = std::f64::consts::FRAC_1_SQRT_2;
        for &s1 in &[-1.0, 1.0] {
            for &s2 in &[-1.0, 1.0] {
                points.push([s1 * h, s2 * h, 0.0]);
                weights.push(w4);
                points.push([s1 * h, 0.0, s2 * h]);
                weights.push(w4);
                points.push([0.0, s1 * h, s2 * h]);
                weights.push(w4);
            }
        }
    }

    // A3: 8 vertex points (±t, ±t, ±t), t = 1/sqrt(3).
    if let Some(w) = spec.a3 {
        let w4 = four_pi * w;
        let t = 1.0 / 3.0_f64.sqrt();
        for &s1 in &[-1.0, 1.0] {
            for &s2 in &[-1.0, 1.0] {
                for &s3 in &[-1.0, 1.0] {
                    points.push([s1 * t, s2 * t, s3 * t]);
                    weights.push(w4);
                }
            }
        }
    }

    // B: 24-point orbits (±a, ±a, ±b) and 3 unique permutations of the distinct coordinate b.
    for &(a, b, w) in spec.b {
        let w4 = four_pi * w;
        for &s1 in &[-1.0, 1.0] {
            for &s2 in &[-1.0, 1.0] {
                for &s3 in &[-1.0, 1.0] {
                    points.push([s1 * a, s2 * a, s3 * b]);
                    weights.push(w4);
                    points.push([s1 * a, s2 * b, s3 * a]);
                    weights.push(w4);
                    points.push([s1 * b, s2 * a, s3 * a]);
                    weights.push(w4);
                }
            }
        }
    }

    // C: 24-point orbits (0, ±p, ±q) and all 6 coordinate permutations.
    for &(p, q, w) in spec.c {
        let w4 = four_pi * w;
        for &s1 in &[-1.0, 1.0] {
            for &s2 in &[-1.0, 1.0] {
                let sp = s1 * p;
                let sq = s2 * q;
                for &pt in &[
                    [0.0, sp, sq],
                    [0.0, sq, sp],
                    [sp, 0.0, sq],
                    [sq, 0.0, sp],
                    [sp, sq, 0.0],
                    [sq, sp, 0.0],
                ] {
                    points.push(pt);
                    weights.push(w4);
                }
            }
        }
    }

    // D: 48-point orbits (±r, ±s, ±t) and all 6 coordinate permutations.
    for &(r, s, t, w) in spec.d {
        let w4 = four_pi * w;
        for &s1 in &[-1.0, 1.0] {
            for &s2 in &[-1.0, 1.0] {
                for &s3 in &[-1.0, 1.0] {
                    let sr = s1 * r;
                    let ss = s2 * s;
                    let st = s3 * t;
                    for &pt in &[
                        [sr, ss, st],
                        [sr, st, ss],
                        [ss, sr, st],
                        [ss, st, sr],
                        [st, sr, ss],
                        [st, ss, sr],
                    ] {
                        points.push(pt);
                        weights.push(w4);
                    }
                }
            }
        }
    }

    debug_assert_eq!(points.len(), spec.n_points);
    LebedevRule {
        n_points: spec.n_points,
        algebraic_degree: spec.algebraic_degree,
        points,
        weights,
    }
}

// Octahedral orbit tables (Lebedev 1976; Lebedev & Laikov, Dokl. Math. 59(3), 477-481 (1999)).
// Weights are normalized to sum to 1 before multiplying by 4π.

const LEBEDEV_50: OrbitSpec = OrbitSpec {
    n_points: 50,
    algebraic_degree: 11,
    a1: Some(0.0126984126984127),
    a2: Some(0.02257495590828924),
    a3: Some(0.02109375),
    b: &[(0.3015113445777636, 0.9045340337332909, 0.02017333553791887)],
    c: &[],
    d: &[],
};

const LEBEDEV_110: OrbitSpec = OrbitSpec {
    n_points: 110,
    algebraic_degree: 17,
    a1: Some(0.0038282704949371615),
    a2: None,
    a3: Some(0.009793737512487513),
    b: &[
        (0.1851156353447362, 0.9651240350865941, 0.00821173728319111),
        (0.6904210483822922, 0.21595729184584844, 0.0099428148911781),
        (0.3956894730559418, 0.8287699812525923, 0.00959547133607096),
    ],
    c: &[(0.47836902881215027, 0.878158910604066, 0.00969499636166303)],
    d: &[],
};

const LEBEDEV_194: OrbitSpec = OrbitSpec {
    n_points: 194,
    algebraic_degree: 23,
    a1: Some(0.001782340447244611),
    a2: Some(0.005716905949977102),
    a3: Some(0.005573383178848737),
    b: &[
        (0.1299335447650067, 0.9829723027072533, 0.00410677702816939),
        (0.2892465627575439, 0.9125090968674737, 0.00515823771180538),
        (0.6712973442695226, 0.3141969941825863, 0.005608704082588),
        (0.44469331787174365, 0.777493219314767, 0.00551877146727361),
    ],
    c: &[(0.3457702197611283, 0.9383192181375916, 0.00505184606461481)],
    d: &[(
        0.159041710538353,
        0.525118572443642,
        0.8360360154824589,
        0.00553024891623309,
    )],
};

const LEBEDEV_302: OrbitSpec = OrbitSpec {
    n_points: 302,
    algebraic_degree: 29,
    a1: Some(0.0008545911725128148),
    a2: None,
    a3: Some(0.003599119285025571),
    b: &[
        (0.09618308522614784, 0.9907056213794082, 0.00235210141368916),
        (0.7011766416089545, 0.12923867271051442, 0.00365004580767726),
        (0.2219645236294178, 0.9494543172264432, 0.00310895312241368),
        (0.3515640345570105, 0.8676436245440834, 0.00344978842430588),
        (0.6566329410219612, 0.37103417838482095, 0.00360482260141988),
        (0.4729054132581005, 0.7434520429875556, 0.00357672966174337),
    ],
    c: &[
        (0.2644152887060663, 0.9644089148792059, 0.0029823449631718),
        (0.5718955891878961, 0.8203264198277593, 0.00360082093221646),
    ],
    d: &[
        (
            0.1233548532583327,
            0.412772408316853,
            0.9024425295330005,
            0.00339231220500617,
        ),
        (
            0.2510034751770465,
            0.5448677372580774,
            0.8000727494073951,
            0.00357154055427339,
        ),
    ],
};

const LEBEDEV_434: OrbitSpec = OrbitSpec {
    n_points: 434,
    algebraic_degree: 35,
    a1: Some(0.0005265897968224436),
    a2: Some(0.002548219972002607),
    a3: Some(0.002512317418927307),
    b: &[
        (0.07568084367178018, 0.9942559126312779, 0.00146249562159461),
        (0.1774836054609158, 0.9679871587914728, 0.00201427902091853),
        (0.6909346307509111, 0.2126468247075519, 0.00253040380118636),
        (0.2861289010307638, 0.9144728011208725, 0.00230269478222742),
        (0.3927259763368002, 0.8315844004192323, 0.00244537343731298),
        (0.6456664707424256, 0.40771266489776975, 0.00251326717459756),
        (0.49143426377847466, 0.7190165010408435, 0.00250172516840294),
    ],
    c: &[
        (0.2102725228573068, 0.977642811118265, 0.00191095128217953),
        (0.471598691151316, 0.8818132877794288, 0.00241744237563898),
    ],
    d: &[
        (
            0.09921769636429248,
            0.3344363145343455,
            0.9371809858553721,
            0.00223660776043785,
        ),
        (
            0.10680182607580488,
            0.5905157048925271,
            0.7999278543857284,
            0.0025122368545635,
        ),
        (
            0.2054823696403044,
            0.4502330382582625,
            0.8689460322872413,
            0.00241693004432478,
        ),
        (
            0.31042840351665446,
            0.5550152361076807,
            0.7717462626915901,
            0.00249664405455309,
        ),
    ],
};

const LEBEDEV_590: OrbitSpec = OrbitSpec {
    n_points: 590,
    algebraic_degree: 41,
    a1: Some(0.0003095121295306187),
    a2: None,
    a3: Some(0.001852379698597489),
    b: &[
        (0.06095034115507196, 0.9962781297540165, 0.0009764331165051),
        (0.7040954938227469, 0.09219040707689825, 0.00187179063927774),
        (0.1459036449157763, 0.9784805837626939, 0.00138473723485169),
        (0.23847367014218873, 0.9414141582204025, 0.00161721064725441),
        (0.6807744066455244, 0.2703560883591648, 0.00185881258543832),
        (0.3317920736472123, 0.8830787279341324, 0.00174956465728115),
        (0.4215761784010966, 0.8028368773352738, 0.00181847177816277),
        (0.6372546939258752, 0.4333738687771544, 0.00185202882829621),
        (0.5044419707800358, 0.700768575373573, 0.00184671595615124),
    ],
    c: &[
        (0.1724782009907724, 0.9850133350280019, 0.00130032168588605),
        (0.3964755348199858, 0.9180452877114539, 0.00170515399639586),
        (0.6116843442009876, 0.791101929626902, 0.00185716119677408),
    ],
    d: &[
        (
            0.08213021581932511,
            0.2778673190586244,
            0.9571020743100724,
            0.00155521360339681,
        ),
        (
            0.08999205842074876,
            0.5033564271075117,
            0.8593798558907211,
            0.00180223912800852,
        ),
        (
            0.1720795225656878,
            0.3791035407695563,
            0.9092134750923736,
            0.00171390450710671,
        ),
        (
            0.1816640840360209,
            0.598412649788538,
            0.7803207424799203,
            0.00184983056044366,
        ),
        (
            0.263471665593795,
            0.474239284255198,
            0.8400474883590504,
            0.00180265893437745,
        ),
        (
            0.3518280927733519,
            0.561026380862206,
            0.7493106119041159,
            0.00184286647290529,
        ),
    ],
};
