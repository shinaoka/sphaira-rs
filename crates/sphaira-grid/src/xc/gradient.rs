//! GGA density-gradient operators (`grid-poisson-xc.md` §4.5, `data-structures.md` §6.2).
//!
//! The default rule is the orientation-independent Voronoi-neighbour rule: the neighbours are
//! those whose bisector planes form the faces of the Voronoi cell of the grid lattice, with the
//! face-area weights of §4.5.1. The 27-point polynomial fit of §4.5.2 remains as a comparison
//! option for reference fixtures.
//!
//! Both rules are represented on the width-1 halo's 27-point stencil
//! `d_{jkl} = j h_1 + k h_2 + l h_3` (`j, k, l ∈ {-1, 0, 1}`), in row-major `(j, k, l)` order
//! matching [`HaloBuffer::stencil_27`]. For the Voronoi rule all neighbours must lie in this
//! stencil; a grid basis that needs a wider halo is rejected.

use std::fmt;

use tenferro_cpu::CpuEngine;
use tenferro_linalg::LinalgOps;
use tenferro_tensor::TypedTensor;

use crate::error::GridError;
use crate::plans::HaloBuffer;
use crate::spec::{GridSpec, dot, vec_norm};

/// GGA density-gradient rule (`grid-poisson-xc.md` §4.5).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum GgaGradientRule {
    /// Orientation-independent Voronoi-neighbour rule (§4.5.1, default).
    #[default]
    Voronoi,
    /// 27-point polynomial fit (§4.5.2), for comparison with the reference fixtures only.
    Fit27,
}

impl fmt::Display for GgaGradientRule {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Voronoi => "voronoi",
            Self::Fit27 => "fit27",
        })
    }
}

/// Precomputed `3 × 27` weight matrix for a GGA density-gradient rule
/// (`grid-poisson-xc.md` §4.5, `data-structures.md` §6.2).
///
/// The 27 stencil entries follow row-major `(j, k, l) ∈ {-1, 0, 1}^3` order matching
/// [`HaloBuffer::stencil_27`].
///
/// # Examples
///
/// ```
/// use sphaira_grid::{GgaGradient, GgaGradientRule};
///
/// let h = [[0.2, 0.0, 0.0], [0.05, 0.2, 0.0], [0.02, 0.04, 0.25]];
/// let fit = GgaGradient::from_step_vectors(h, GgaGradientRule::Voronoi).unwrap();
/// // Linear function f(x, y, z) = 2x - 3y + 5z has exact gradient [2, -3, 5].
/// let mut stencil = [0.0; 27];
/// let mut m = 0;
/// for j in -1..=1 {
///     for k in -1..=1 {
///         for l in -1..=1 {
///             let x = j as f64 * h[0][0] + k as f64 * h[1][0] + l as f64 * h[2][0];
///             let y = j as f64 * h[0][1] + k as f64 * h[1][1] + l as f64 * h[2][1];
///             let z = j as f64 * h[0][2] + k as f64 * h[1][2] + l as f64 * h[2][2];
///             stencil[m] = 2.0 * x - 3.0 * y + 5.0 * z;
///             m += 1;
///         }
///     }
/// }
/// let g = fit.eval_stencil(&stencil);
/// assert!((g[0] - 2.0).abs() < 1e-13);
/// assert!((g[1] + 3.0).abs() < 1e-13);
/// assert!((g[2] - 5.0).abs() < 1e-13);
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct GgaGradient {
    rule: GgaGradientRule,
    step_vectors: [[f64; 3]; 3],
    /// `weights[axis][m]` is the weight of stencil neighbor `m` for Cartesian derivative `∂_{axis}`.
    weights: [[f64; 27]; 3],
    /// Voronoi face coefficients `c_d = A_d / |d|` per stencil entry, if the Voronoi rule is used.
    voronoi_c: Option<[f64; 27]>,
}

impl GgaGradient {
    /// Builds the gradient operator of `rule` from the grid step vectors `h_1, h_2, h_3` of `spec`
    /// (`grid-poisson-xc.md` §4.5).
    ///
    /// # Errors
    ///
    /// [`GridError::InvalidParameter`] if the step vectors are non-finite or degenerate, if the
    /// 27-point linear system is singular, or if a Voronoi neighbour lies outside the width-1
    /// 27-point stencil.
    pub fn from_grid_spec(spec: &GridSpec, rule: GgaGradientRule) -> Result<Self, GridError> {
        Self::from_step_vectors(*spec.step_vectors(), rule)
    }

    /// Builds the gradient operator of `rule` directly from grid step vectors `[h_1, h_2, h_3]`
    /// (bohr) (`grid-poisson-xc.md` §4.5).
    ///
    /// # Errors
    ///
    /// [`GridError::InvalidParameter`] if the step vectors are non-finite or degenerate, if the
    /// 27-point linear system is singular, or if a Voronoi neighbour lies outside the width-1
    /// 27-point stencil.
    pub fn from_step_vectors(h: [[f64; 3]; 3], rule: GgaGradientRule) -> Result<Self, GridError> {
        let scale = validate_step_vectors(h)?;
        match rule {
            GgaGradientRule::Voronoi => {
                let coefficients = voronoi_coefficients(h, scale)?;
                Self::voronoi_with_coefficients(h, coefficients)
            }
            GgaGradientRule::Fit27 => {
                let weights = fit27_weights(h, scale)?;
                Ok(Self {
                    rule,
                    step_vectors: h,
                    weights,
                    voronoi_c: None,
                })
            }
        }
    }

    /// Builds a Voronoi-neighbour operator on `step_vectors` with the given fixed face
    /// coefficients `c_d` (`grid-poisson-xc.md` §4.5.1, §4.5.3).
    ///
    /// The coefficients use the 27-point stencil order of [`Self::weights`], with zero outside the
    /// faces. Passing the unstrained coefficients to a strained grid holds `c_d` fixed under
    /// strain, as required by the finite-difference stress test of §4.5.3.
    ///
    /// # Errors
    ///
    /// [`GridError::InvalidParameter`] if `step_vectors` are non-finite or degenerate, if any
    /// coefficient is non-finite or negative, if the central coefficient is non-zero, if opposite
    /// stencil coefficients differ, or if the moment matrix `Σ_d c_d d d^T` is singular.
    pub fn voronoi_with_fixed_coefficients(
        step_vectors: [[f64; 3]; 3],
        coefficients: [f64; 27],
    ) -> Result<Self, GridError> {
        validate_step_vectors(step_vectors)?;
        if !coefficients.iter().all(|c| c.is_finite() && *c >= 0.0) {
            return Err(GridError::InvalidParameter {
                detail: "Voronoi coefficients must be finite and non-negative".to_string(),
            });
        }
        if coefficients[13] != 0.0 {
            return Err(GridError::InvalidParameter {
                detail: "the Voronoi coefficient of the central stencil point must be zero"
                    .to_string(),
            });
        }
        let max_c = coefficients.iter().fold(0.0f64, |m, &c| m.max(c));
        for m in 0..13 {
            if (coefficients[m] - coefficients[26 - m]).abs() > 1e-12 * max_c {
                return Err(GridError::InvalidParameter {
                    detail: format!(
                        "Voronoi coefficients of opposite stencil points {m} and {} differ; they must be equal",
                        26 - m
                    ),
                });
            }
        }
        Self::voronoi_with_coefficients(step_vectors, coefficients)
    }

    fn voronoi_with_coefficients(
        h: [[f64; 3]; 3],
        coefficients: [f64; 27],
    ) -> Result<Self, GridError> {
        let mut moment = [[0.0f64; 3]; 3];
        let mut rhs = vec![0.0f64; 3 * 27];
        for m in 0..27 {
            let c = coefficients[m];
            if c == 0.0 {
                continue;
            }
            let d = stencil_displacement(h, m);
            for row in 0..3 {
                for col in 0..3 {
                    moment[row][col] += c * d[row] * d[col];
                }
                rhs[m * 3 + row] = c * d[row];
            }
        }
        let mut moment_col_major = vec![0.0f64; 9];
        for col in 0..3 {
            for row in 0..3 {
                moment_col_major[col * 3 + row] = moment[row][col];
            }
        }
        let lhs =
            TypedTensor::<f64>::from_vec_col_major(vec![3, 3], moment_col_major).map_err(|e| {
                GridError::InvalidParameter {
                    detail: format!("failed to build 3x3 Voronoi moment tensor: {e}"),
                }
            })?;
        let rhs = TypedTensor::<f64>::from_vec_col_major(vec![3, 27], rhs).map_err(|e| {
            GridError::InvalidParameter {
                detail: format!("failed to build 3x27 Voronoi RHS tensor: {e}"),
            }
        })?;
        let mut engine = CpuEngine::serial();
        let solution = lhs
            .solve(&rhs, &mut engine)
            .map_err(|e| GridError::InvalidParameter {
                detail: format!("Voronoi moment matrix solve failed (degenerate grid?): {e}"),
            })?;
        let data = solution
            .host_data()
            .map_err(|e| GridError::InvalidParameter {
                detail: format!("failed to read Voronoi weights: {e}"),
            })?;
        if data.len() != 3 * 27 || !data.iter().all(|v| v.is_finite()) {
            return Err(GridError::InvalidParameter {
                detail: "Voronoi weights are non-finite (degenerate grid)".to_string(),
            });
        }
        let mut weights = [[0.0f64; 27]; 3];
        for m in 0..27 {
            for axis in 0..3 {
                weights[axis][m] = data[m * 3 + axis];
            }
        }
        Ok(Self {
            rule: GgaGradientRule::Voronoi,
            step_vectors: h,
            weights,
            voronoi_c: Some(coefficients),
        })
    }

    /// The selected rule.
    pub fn rule(&self) -> GgaGradientRule {
        self.rule
    }

    pub(crate) fn step_vectors(&self) -> &[[f64; 3]; 3] {
        &self.step_vectors
    }

    /// Returns the `3 × 27` gradient weights `[w_x, w_y, w_z]` in row-major `(j, k, l)` stencil
    /// order.
    pub fn weights(&self) -> &[[f64; 27]; 3] {
        &self.weights
    }

    /// Returns the Voronoi face coefficients `c_d = A_d / |d|` in stencil order, or `None` for
    /// the 27-point comparison option (`grid-poisson-xc.md` §4.5.1).
    pub fn voronoi_coefficients(&self) -> Option<&[f64; 27]> {
        self.voronoi_c.as_ref()
    }

    /// Evaluates the Cartesian gradient `[∂_x f, ∂_y f, ∂_z f]` from a 27-point stencil
    /// (`grid-poisson-xc.md` §4.5).
    #[inline]
    pub fn eval_stencil(&self, stencil: &[f64; 27]) -> [f64; 3] {
        let mut gx = 0.0;
        let mut gy = 0.0;
        let mut gz = 0.0;
        let wx = &self.weights[0];
        let wy = &self.weights[1];
        let wz = &self.weights[2];
        for m in 0..27 {
            let v = stencil[m];
            gx += wx[m] * v;
            gy += wy[m] * v;
            gz += wz[m] * v;
        }
        [gx, gy, gz]
    }

    /// Evaluates a single Cartesian derivative `∂_{axis} f` (`axis ∈ 0..3`) from a 27-point
    /// stencil.
    ///
    /// # Panics
    ///
    /// If `axis >= 3`.
    #[inline]
    pub fn eval_axis_stencil(&self, axis: usize, stencil: &[f64; 27]) -> f64 {
        let w = &self.weights[axis];
        let mut acc = 0.0;
        for m in 0..27 {
            acc += w[m] * stencil[m];
        }
        acc
    }

    /// Pure local kernel: computes the 3D gradient `∇f` at every locally owned grid point from a
    /// populated [`HaloBuffer`], writing into `out` (row-major local order, length `l0 * l1 * l2`).
    ///
    /// Performs zero heap allocations and zero communication.
    ///
    /// # Errors
    ///
    /// [`GridError::BufferLengthMismatch`] if `out.len() != l0 * l1 * l2`.
    pub fn grad_from_halo_into(
        &self,
        halo: &HaloBuffer,
        out: &mut [[f64; 3]],
    ) -> Result<(), GridError> {
        let [l0, l1, l2] = halo.local_shape();
        let expected = l0 * l1 * l2;
        if out.len() != expected {
            return Err(GridError::BufferLengthMismatch {
                context: "GgaGradient::grad_from_halo_into",
                expected,
                actual: out.len(),
            });
        }
        if expected == 0 {
            return Ok(());
        }
        let [_, s1, s2] = halo.padded_shape();
        let raw = halo.raw_data();
        let wx = &self.weights[0];
        let wy = &self.weights[1];
        let wz = &self.weights[2];
        let s1s2 = s1 * s2;

        let mut dst_idx = 0usize;
        for i0 in 0..l0 {
            let p0_base = i0 * s1s2;
            for i1 in 0..l1 {
                let p01_base = p0_base + i1 * s2;
                for i2 in 0..l2 {
                    let mut gx = 0.0;
                    let mut gy = 0.0;
                    let mut gz = 0.0;
                    let mut m = 0usize;
                    for dj in 0..3 {
                        let o0 = p01_base + dj * s1s2;
                        for dk in 0..3 {
                            let o1 = o0 + dk * s2 + i2;
                            for dl in 0..3 {
                                let v = raw[o1 + dl];
                                gx += wx[m] * v;
                                gy += wy[m] * v;
                                gz += wz[m] * v;
                                m += 1;
                            }
                        }
                    }
                    out[dst_idx] = [gx, gy, gz];
                    dst_idx += 1;
                }
            }
        }
        Ok(())
    }

    /// Pure local kernel: accumulates `∂_{axis} f` from a populated [`HaloBuffer`] into `out`
    /// (`out[p] += ∂_{axis} f_p`), used for the second divergence pass of GGA
    /// (`grid-poisson-xc.md` §4.5).
    ///
    /// Performs zero heap allocations and zero communication.
    ///
    /// # Errors
    ///
    /// * [`GridError::InvalidParameter`] if `axis >= 3`.
    /// * [`GridError::BufferLengthMismatch`] if `out.len() != l0 * l1 * l2`.
    pub fn add_partial_from_halo_into(
        &self,
        axis: usize,
        halo: &HaloBuffer,
        out: &mut [f64],
    ) -> Result<(), GridError> {
        if axis >= 3 {
            return Err(GridError::InvalidParameter {
                detail: format!("Cartesian axis {axis} out of range 0..3"),
            });
        }
        let [l0, l1, l2] = halo.local_shape();
        let expected = l0 * l1 * l2;
        if out.len() != expected {
            return Err(GridError::BufferLengthMismatch {
                context: "GgaGradient::add_partial_from_halo_into",
                expected,
                actual: out.len(),
            });
        }
        if expected == 0 {
            return Ok(());
        }
        let [_, s1, s2] = halo.padded_shape();
        let raw = halo.raw_data();
        let w = &self.weights[axis];
        let s1s2 = s1 * s2;

        let mut dst_idx = 0usize;
        for i0 in 0..l0 {
            let p0_base = i0 * s1s2;
            for i1 in 0..l1 {
                let p01_base = p0_base + i1 * s2;
                for i2 in 0..l2 {
                    let mut acc = 0.0;
                    let mut m = 0usize;
                    for dj in 0..3 {
                        let o0 = p01_base + dj * s1s2;
                        for dk in 0..3 {
                            let o1 = o0 + dk * s2 + i2;
                            for dl in 0..3 {
                                acc += w[m] * raw[o1 + dl];
                                m += 1;
                            }
                        }
                    }
                    out[dst_idx] += acc;
                    dst_idx += 1;
                }
            }
        }
        Ok(())
    }
}

fn validate_step_vectors(h: [[f64; 3]; 3]) -> Result<f64, GridError> {
    let mut scale = 0.0f64;
    for v in &h {
        if !v.iter().all(|x| x.is_finite()) {
            return Err(GridError::InvalidParameter {
                detail: format!("non-finite grid step vector {v:?} in GGA gradient"),
            });
        }
        scale = scale.max(vec_norm(*v));
    }
    if scale <= 0.0 || !scale.is_finite() {
        return Err(GridError::InvalidParameter {
            detail: "degenerate zero grid step vectors in GGA gradient".to_string(),
        });
    }
    let det = triple(h[0], h[1], h[2]);
    if !det.is_finite() || det.abs() <= 1e-14 * scale * scale * scale {
        return Err(GridError::InvalidParameter {
            detail: "singular grid step vectors in GGA gradient".to_string(),
        });
    }
    Ok(scale)
}

fn stencil_displacement(h: [[f64; 3]; 3], m: usize) -> [f64; 3] {
    let j = (m / 9) as i32 - 1;
    let k = ((m / 3) % 3) as i32 - 1;
    let l = (m % 3) as i32 - 1;
    [
        j as f64 * h[0][0] + k as f64 * h[1][0] + l as f64 * h[2][0],
        j as f64 * h[0][1] + k as f64 * h[1][1] + l as f64 * h[2][1],
        j as f64 * h[0][2] + k as f64 * h[1][2] + l as f64 * h[2][2],
    ]
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn triple(a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> f64 {
    dot(a, cross(b, c))
}

/// 27-point polynomial fit weights (`grid-poisson-xc.md` §4.5.2).
///
/// Solves the scaled `27 × 27` Vandermonde system `Ã^T W̃^T = E` via `tenferro-linalg`
/// (`LinalgOps::solve`), where displacements are scaled by `s = max_i ‖h_i‖` for numerical
/// conditioning and rescaled by `1 / s` afterwards.
fn fit27_weights(h: [[f64; 3]; 3], scale: f64) -> Result<[[f64; 27]; 3], GridError> {
    let inv_scale = 1.0 / scale;

    // Build column-major A^T (27 x 27):
    // A[m, c] = x_m^p y_m^q z_m^s where m = (j+1)*9 + (k+1)*3 + (l+1) and c = p*9 + q*3 + s.
    // In column-major storage of A^T, entry (row = c, col = m) lives at col * 27 + row = m * 27 + c.
    let mut at_col_major = vec![0.0f64; 27 * 27];
    let mut m = 0usize;
    for j in -1..=1 {
        let fj = j as f64;
        for k in -1..=1 {
            let fk = k as f64;
            for l in -1..=1 {
                let fl = l as f64;
                let dx = (fj * h[0][0] + fk * h[1][0] + fl * h[2][0]) * inv_scale;
                let dy = (fj * h[0][1] + fk * h[1][1] + fl * h[2][1]) * inv_scale;
                let dz = (fj * h[0][2] + fk * h[1][2] + fl * h[2][2]) * inv_scale;
                let px = [1.0, dx, dx * dx];
                let py = [1.0, dy, dy * dy];
                let pz = [1.0, dz, dz * dz];
                let base = m * 27;
                for p in 0..3 {
                    for q in 0..3 {
                        let pxy = px[p] * py[q];
                        for s in 0..3 {
                            at_col_major[base + p * 9 + q * 3 + s] = pxy * pz[s];
                        }
                    }
                }
                m += 1;
            }
        }
    }

    // Right-hand side E (27 x 3, column-major): columns are unit vectors for linear monomials
    // x -> (1,0,0) = 9, y -> (0,1,0) = 3, z -> (0,0,1) = 1.
    let mut rhs_col_major = vec![0.0f64; 27 * 3];
    rhs_col_major[9] = inv_scale;
    rhs_col_major[27 + 3] = inv_scale;
    rhs_col_major[2 * 27 + 1] = inv_scale;

    let a_t = TypedTensor::<f64>::from_vec_col_major(vec![27, 27], at_col_major).map_err(|e| {
        GridError::InvalidParameter {
            detail: format!("failed to build 27x27 Fit27 tensor: {e}"),
        }
    })?;
    let rhs = TypedTensor::<f64>::from_vec_col_major(vec![27, 3], rhs_col_major).map_err(|e| {
        GridError::InvalidParameter {
            detail: format!("failed to build 27x3 Fit27 RHS tensor: {e}"),
        }
    })?;
    let mut engine = CpuEngine::serial();
    let sol = a_t
        .solve(&rhs, &mut engine)
        .map_err(|e| GridError::InvalidParameter {
            detail: format!("27x27 Fit27 linear solve failed (singular grid steps?): {e}"),
        })?;
    let sol_slice = sol.host_data().map_err(|e| GridError::InvalidParameter {
        detail: format!("failed to read Fit27 solution data: {e}"),
    })?;
    if sol_slice.len() != 27 * 3 || !sol_slice.iter().all(|v| v.is_finite()) {
        return Err(GridError::InvalidParameter {
            detail: "Fit27 linear solve produced non-finite weights (degenerate cell)".to_string(),
        });
    }

    let mut weights = [[0.0f64; 27]; 3];
    for axis in 0..3 {
        weights[axis].copy_from_slice(&sol_slice[axis * 27..(axis + 1) * 27]);
    }
    Ok(weights)
}

/// Builds the Voronoi face coefficients `c_d = A_d / |d|` in 27-point stencil order
/// (`grid-poisson-xc.md` §4.5.1).
fn voronoi_coefficients(h: [[f64; 3]; 3], scale: f64) -> Result<[f64; 27], GridError> {
    let (basis, transform) = reduce_basis(h)?;
    let max_len = basis.iter().map(|v| vec_norm(*v)).fold(0.0, f64::max);

    // Candidate lattice vectors in the reduced basis; [-2, 2]^3 contains every Voronoi-relevant
    // vector of a reduced three-dimensional basis.
    let mut candidates: Vec<([i64; 3], [i64; 3], [f64; 3])> = Vec::new();
    for n0 in -2i64..=2 {
        for n1 in -2i64..=2 {
            for n2 in -2i64..=2 {
                let n = [n0, n1, n2];
                if n == [0, 0, 0] {
                    continue;
                }
                let m = [
                    n[0] * transform[0][0] + n[1] * transform[1][0] + n[2] * transform[2][0],
                    n[0] * transform[0][1] + n[1] * transform[1][1] + n[2] * transform[2][1],
                    n[0] * transform[0][2] + n[1] * transform[1][2] + n[2] * transform[2][2],
                ];
                let d = combine_lattice(h, m);
                candidates.push((n, m, d));
            }
        }
    }

    let mut coefficients = [0.0f64; 27];
    let mut face_count = 0usize;
    for (n, m, d) in &candidates {
        if !canonical_sign(*n) {
            continue;
        }
        let area = voronoi_face_area(*d, &candidates, max_len);
        if area <= 1e-12 * scale * scale {
            continue;
        }
        let len = vec_norm(*d);
        let c = area / len;
        let index = stencil_index(*m).ok_or_else(|| GridError::InvalidParameter {
            detail: format!(
                "Voronoi neighbour {:?} lies outside the 27-point stencil; use a reduced grid basis or a wider halo",
                m
            ),
        })?;
        coefficients[index] += c;
        coefficients[26 - index] += c;
        face_count += 2;
    }
    if face_count < 6 {
        return Err(GridError::InvalidParameter {
            detail: format!(
                "Voronoi cell reconstruction found only {face_count} faces; grid step vectors are degenerate"
            ),
        });
    }

    // Check the divergence theorem identity M = 2 ΔV I on the reconstructed faces.
    let mut moment = [[0.0f64; 3]; 3];
    for (m, &c) in coefficients.iter().enumerate() {
        if c == 0.0 {
            continue;
        }
        let d = stencil_displacement(h, m);
        for row in 0..3 {
            for col in 0..3 {
                moment[row][col] += c * d[row] * d[col];
            }
        }
    }
    let volume = triple(h[0], h[1], h[2]).abs();
    let expected = 2.0 * volume;
    let deviation = (0..3)
        .flat_map(|row| (0..3).map(move |col| (row, col)))
        .map(|(row, col)| {
            let want = if row == col { expected } else { 0.0 };
            (moment[row][col] - want).abs()
        })
        .fold(0.0, f64::max);
    if deviation > 1e-8 * expected {
        return Err(GridError::InvalidParameter {
            detail: format!(
                "Voronoi face areas violate M = 2 ΔV I by {:.3e} relative",
                deviation / expected
            ),
        });
    }
    Ok(coefficients)
}

fn combine_lattice(h: [[f64; 3]; 3], m: [i64; 3]) -> [f64; 3] {
    let (a, b, c) = (m[0] as f64, m[1] as f64, m[2] as f64);
    [
        a * h[0][0] + b * h[1][0] + c * h[2][0],
        a * h[0][1] + b * h[1][1] + c * h[2][1],
        a * h[0][2] + b * h[1][2] + c * h[2][2],
    ]
}

fn canonical_sign(n: [i64; 3]) -> bool {
    n.iter().find(|&&x| x != 0).is_some_and(|&x| x > 0)
}

fn stencil_index(m: [i64; 3]) -> Option<usize> {
    if m.iter().any(|&x| !(-1..=1).contains(&x)) {
        return None;
    }
    Some(((m[0] + 1) * 9 + (m[1] + 1) * 3 + (m[2] + 1)) as usize)
}

/// Area of the Voronoi face on the bisector plane of `d`, clipped by all candidate halfspaces.
fn voronoi_face_area(
    d: [f64; 3],
    candidates: &[([i64; 3], [i64; 3], [f64; 3])],
    max_len: f64,
) -> f64 {
    let len = vec_norm(d);
    if len == 0.0 {
        return 0.0;
    }
    let normal = [d[0] / len, d[1] / len, d[2] / len];
    let reference = if normal[0].abs() <= normal[1].abs() && normal[0].abs() <= normal[2].abs() {
        [1.0, 0.0, 0.0]
    } else if normal[1].abs() <= normal[2].abs() {
        [0.0, 1.0, 0.0]
    } else {
        [0.0, 0.0, 1.0]
    };
    let mut e1 = cross(normal, reference);
    let e1_len = vec_norm(e1);
    if e1_len == 0.0 {
        return 0.0;
    }
    e1 = [e1[0] / e1_len, e1[1] / e1_len, e1[2] / e1_len];
    let e2 = cross(normal, e1);
    let x0 = [0.5 * d[0], 0.5 * d[1], 0.5 * d[2]];
    let bound = 4.0 * max_len;
    let mut polygon = vec![
        [-bound, -bound],
        [bound, -bound],
        [bound, bound],
        [-bound, bound],
    ];
    for (_, m2, d2) in candidates {
        if *m2 == [0, 0, 0] {
            continue;
        }
        let a = dot(*d2, e1);
        let b = dot(*d2, e2);
        let c = 0.5 * dot(*d2, *d2) - dot(*d2, x0);
        let tolerance = 1e-12 * (dot(*d2, *d2) + (a.abs() + b.abs()) * bound + c.abs());
        clip_polygon(&mut polygon, a, b, c, tolerance);
        if polygon.len() < 3 {
            return 0.0;
        }
    }
    if polygon.len() < 3 {
        return 0.0;
    }
    let mut twice_area = 0.0;
    for i in 0..polygon.len() {
        let p = polygon[i];
        let q = polygon[(i + 1) % polygon.len()];
        twice_area += p[0] * q[1] - p[1] * q[0];
    }
    0.5 * twice_area.abs()
}

fn clip_polygon(polygon: &mut Vec<[f64; 2]>, a: f64, b: f64, c: f64, tolerance: f64) {
    if polygon.is_empty() {
        return;
    }
    let mut out = Vec::with_capacity(polygon.len() + 1);
    let mut prev = *polygon.last().unwrap();
    let mut f_prev = a * prev[0] + b * prev[1] - c;
    let mut prev_in = f_prev <= tolerance;
    for &cur in polygon.iter() {
        let f_cur = a * cur[0] + b * cur[1] - c;
        let cur_in = f_cur <= tolerance;
        if cur_in != prev_in {
            let denom = f_prev - f_cur;
            if denom.abs() > 0.0 {
                let t = f_prev / denom;
                out.push([
                    prev[0] + t * (cur[0] - prev[0]),
                    prev[1] + t * (cur[1] - prev[1]),
                ]);
            }
        }
        if cur_in {
            out.push(cur);
        }
        prev = cur;
        f_prev = f_cur;
        prev_in = cur_in;
    }
    *polygon = out;
}

fn gram_schmidt(b: &[[f64; 3]; 3]) -> ([[f64; 3]; 3], [[f64; 3]; 3]) {
    let mut bstar = [[0.0f64; 3]; 3];
    let mut mu = [[0.0f64; 3]; 3];
    for i in 0..3 {
        let mut v = b[i];
        for j in 0..i {
            let denom = dot(bstar[j], bstar[j]);
            let m = if denom > 0.0 {
                dot(b[i], bstar[j]) / denom
            } else {
                0.0
            };
            mu[i][j] = m;
            for d in 0..3 {
                v[d] -= m * bstar[j][d];
            }
        }
        bstar[i] = v;
    }
    (bstar, mu)
}

type ReducedBasis = ([[f64; 3]; 3], [[i64; 3]; 3]);

/// LLL-reduces the step-vector basis, returning the reduced basis and the unimodular integer
/// transform `b_i = Σ_j transform[i][j] h_j`.
fn reduce_basis(h: [[f64; 3]; 3]) -> Result<ReducedBasis, GridError> {
    let mut b = h;
    let mut transform = [[1i64, 0, 0], [0, 1, 0], [0, 0, 1]];
    let delta = 0.99;
    let mut k = 1usize;
    let mut steps = 0usize;
    while k < 3 {
        steps += 1;
        if steps > 10_000 {
            return Err(GridError::InvalidParameter {
                detail: "grid step-vector basis reduction did not converge".to_string(),
            });
        }
        let (_, mu) = gram_schmidt(&b);
        let mut reduced = false;
        for j in (0..k).rev() {
            if mu[k][j].abs() <= 0.5 + 1e-12 {
                continue;
            }
            let q = mu[k][j].round() as i64;
            if q != 0 {
                for d in 0..3 {
                    b[k][d] -= q as f64 * b[j][d];
                    transform[k][d] -= q * transform[j][d];
                }
                reduced = true;
                break;
            }
        }
        if reduced {
            continue;
        }
        let (bstar, mu) = gram_schmidt(&b);
        let lhs = dot(bstar[k], bstar[k]);
        let rhs = (delta - mu[k][k - 1] * mu[k][k - 1]) * dot(bstar[k - 1], bstar[k - 1]);
        if lhs >= rhs {
            k += 1;
        } else {
            b.swap(k, k - 1);
            transform.swap(k, k - 1);
            k = k.saturating_sub(1).max(1);
        }
    }
    Ok((b, transform))
}
