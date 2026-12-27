//! 27-point polynomial gradient fit for GGA (`grid-poisson-xc.md` §4.5, `data-structures.md`
//! §6.2).
//!
//! Fits the 27 Cartesian monomials `x^p y^q z^s` (`p, q, s ∈ {0, 1, 2}`) to a central grid point
//! and its 26 periodic neighbors `d_{jkl} = j h_1 + k h_2 + l h_3` (`j, k, l ∈ {-1, 0, 1}`),
//! reading out the linear coefficients `(∂_x, ∂_y, ∂_z)` via a precomputed `3 × 27` weight matrix.
//!
//! Exact for all polynomials of total degree `<= 2` on arbitrary (including non-orthogonal) grids,
//! and identical to central differences `(f_+ - f_-) / (2 h)` on orthogonal grids.
//!
//! Dense `27 × 27` linear solve goes through `tenferro-linalg` (`REPOSITORY_RULES.md`).

use tenferro_cpu::CpuEngine;
use tenferro_linalg::LinalgOps;
use tenferro_tensor::TypedTensor;

use crate::error::GridError;
use crate::plans::HaloBuffer;
use crate::spec::{GridSpec, vec_norm};

/// Precomputed `3 × 27` weight matrix for the 27-point polynomial gradient fit
/// (`grid-poisson-xc.md` §4.5, `data-structures.md` §6.2).
///
/// The 27 stencil entries follow row-major `(j, k, l) ∈ {-1, 0, 1}^3` order matching
/// [`HaloBuffer::stencil_27`].
///
/// # Examples
///
/// ```
/// use sphaira_grid::GradFit27;
///
/// let h = [[0.2, 0.0, 0.0], [0.05, 0.2, 0.0], [0.02, 0.04, 0.25]];
/// let fit = GradFit27::from_step_vectors(h).unwrap();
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
pub struct GradFit27 {
    step_vectors: [[f64; 3]; 3],
    /// `weights[axis][m]` is the weight of stencil neighbor `m` for Cartesian derivative `∂_{axis}`.
    weights: [[f64; 27]; 3],
    /// `strain_weights[γ][η][axis][m] = ∂ weights[axis][m] / ∂ε_γη`.
    strain_weights: Box<StrainWeights>,
}

/// Strain derivatives of the `3 × 27` weights, indexed `[γ][η][axis][m]`.
type StrainWeights = [[[[f64; 27]; 3]; 3]; 3];

impl GradFit27 {
    /// Builds the 27-point gradient fit operator from the grid step vectors `h_1, h_2, h_3` of
    /// `spec` (`grid-poisson-xc.md` §4.5).
    ///
    /// Solves the scaled `27 × 27` Vandermonde system `Ã^T W̃^T = E` via `tenferro-linalg`
    /// (`LinalgOps::solve`), where displacements are scaled by `s = max_i ‖h_i‖` for numerical
    /// conditioning and rescaled by `1 / s` afterwards.
    ///
    /// # Errors
    ///
    /// [`GridError::InvalidParameter`] if the step vectors are degenerate or the `27 × 27` linear
    /// system cannot be solved.
    pub fn from_grid_spec(spec: &GridSpec) -> Result<Self, GridError> {
        Self::from_step_vectors(*spec.step_vectors())
    }

    /// Builds the 27-point gradient fit operator directly from grid step vectors `[h_1, h_2, h_3]`
    /// (bohr) (`grid-poisson-xc.md` §4.5).
    ///
    /// # Errors
    ///
    /// [`GridError::InvalidParameter`] if any step vector is non-finite or zero, or if the
    /// `27 × 27` monomial matrix is singular.
    pub fn from_step_vectors(h: [[f64; 3]; 3]) -> Result<Self, GridError> {
        let mut scale = 0.0f64;
        for v in &h {
            if !v.iter().all(|x| x.is_finite()) {
                return Err(GridError::InvalidParameter {
                    detail: format!("non-finite grid step vector {v:?} in GradFit27"),
                });
            }
            scale = scale.max(vec_norm(*v));
        }
        if scale <= 0.0 || !scale.is_finite() {
            return Err(GridError::InvalidParameter {
                detail: "degenerate zero grid step vectors in GradFit27".to_string(),
            });
        }
        let inv_scale = 1.0 / scale;

        // Build column-major A^T (27 x 27):
        // A[m, c] = x_m^p y_m^q z_m^s where m = (j+1)*9 + (k+1)*3 + (l+1) and c = p*9 + q*3 + s.
        // In column-major storage of A^T, entry (row = c, col = m) lives at col * 27 + row = m * 27 + c.
        let mut at_col_major = vec![0.0f64; 27 * 27];
        let mut scaled_disps = [[0.0f64; 3]; 27];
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
                    scaled_disps[m] = [dx, dy, dz];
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

        let a_t =
            TypedTensor::<f64>::from_vec_col_major(vec![27, 27], at_col_major).map_err(|e| {
                GridError::InvalidParameter {
                    detail: format!("failed to build 27x27 GradFit27 tensor: {e}"),
                }
            })?;
        let rhs =
            TypedTensor::<f64>::from_vec_col_major(vec![27, 3], rhs_col_major).map_err(|e| {
                GridError::InvalidParameter {
                    detail: format!("failed to build 27x3 GradFit27 RHS tensor: {e}"),
                }
            })?;
        let mut engine = CpuEngine::serial();
        let sol = a_t
            .solve(&rhs, &mut engine)
            .map_err(|e| GridError::InvalidParameter {
                detail: format!("27x27 GradFit27 linear solve failed (singular grid steps?): {e}"),
            })?;
        let sol_slice = sol.host_data().map_err(|e| GridError::InvalidParameter {
            detail: format!("failed to read GradFit27 solution data: {e}"),
        })?;
        if sol_slice.len() != 27 * 3 || !sol_slice.iter().all(|v| v.is_finite()) {
            return Err(GridError::InvalidParameter {
                detail: "GradFit27 linear solve produced non-finite weights (degenerate cell)"
                    .to_string(),
            });
        }

        let mut weights = [[0.0f64; 27]; 3];
        for axis in 0..3 {
            weights[axis].copy_from_slice(&sol_slice[axis * 27..(axis + 1) * 27]);
        }
        let strain_weights = solve_strain_weights(&a_t, &scaled_disps, &weights, &mut engine)?;
        Ok(Self {
            step_vectors: h,
            weights,
            strain_weights,
        })
    }

    pub(crate) fn step_vectors(&self) -> &[[f64; 3]; 3] {
        &self.step_vectors
    }

    /// Returns the `3 × 27` gradient weights `[w_x, w_y, w_z]` in row-major `(j, k, l)` stencil
    /// order.
    pub fn weights(&self) -> &[[f64; 27]; 3] {
        &self.weights
    }

    /// Strain derivatives `w^{γη}_a(d) = ∂w_a(d)/∂ε_γη` of [`Self::weights`], indexed
    /// `[γ][η][a][m]` with `m` in the same stencil order (`grid-poisson-xc.md` §4.5, "Strain
    /// derivative of the fit").
    ///
    /// The strain moves the grid, `h_i → (1 + ε) h_i`, at fixed grid values; each of the nine
    /// components of `ε` is independent. For `γ = η` this is `-δ_{aγ} w_γ`. A covariant gradient
    /// would give `-δ_{aη} w_γ` for a shear; the 27 monomials do not span a shear-invariant space,
    /// so the actual weights differ from it.
    pub fn strain_weights(&self) -> &[[[[f64; 27]; 3]; 3]; 3] {
        &self.strain_weights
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
                context: "GradFit27::grad_from_halo_into",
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
                context: "GradFit27::add_partial_from_halo_into",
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

/// Solves for the strain derivatives of the fit weights (`grid-poisson-xc.md` §4.5, "Strain
/// derivative of the fit").
///
/// Differentiating `Σ_d M_{dm} w_a(d) = δ_{ma}` gives
/// `Σ_d M_{dm} w^{γη}_a(d) = -Σ_d w_a(d) d_η ∂m/∂d_γ(d)`, the system of the weights with 27 new
/// right-hand sides. `d_η ∂m/∂d_γ` has the degree of `m`, so the scaled displacements can be used
/// on both sides with the unscaled `w_a`. `m_t` is the scaled `M^T`.
fn solve_strain_weights(
    m_t: &TypedTensor<f64>,
    scaled_disps: &[[f64; 3]; 27],
    weights: &[[f64; 27]; 3],
    engine: &mut CpuEngine,
) -> Result<Box<StrainWeights>, GridError> {
    // Column (γ, η, a) = 27 * (9 γ + 3 η + a), row m = 9 p + 3 q + s.
    let mut rhs = vec![0.0f64; 27 * 27];
    for (n, d) in scaled_disps.iter().enumerate() {
        let value = d.map(|x| [1.0, x, x * x]);
        let slope = d.map(|x| [0.0, 1.0, 2.0 * x]);
        for gamma in 0..3 {
            let factor = |axis: usize| {
                if axis == gamma {
                    slope[axis]
                } else {
                    value[axis]
                }
            };
            let (fx, fy, fz) = (factor(0), factor(1), factor(2));
            for m in 0..27 {
                let dm = fx[m / 9] * fy[m / 3 % 3] * fz[m % 3];
                for eta in 0..3 {
                    for (a, w) in weights.iter().enumerate() {
                        rhs[27 * (9 * gamma + 3 * eta + a) + m] -= w[n] * d[eta] * dm;
                    }
                }
            }
        }
    }
    let failed = |detail: String| GridError::InvalidParameter {
        detail: format!("strain derivative of the GradFit27 weights: {detail}"),
    };
    let rhs = TypedTensor::<f64>::from_vec_col_major(vec![27, 27], rhs)
        .map_err(|e| failed(e.to_string()))?;
    let solution = m_t.solve(&rhs, engine).map_err(|e| failed(e.to_string()))?;
    let solution = solution.host_data().map_err(|e| failed(e.to_string()))?;
    if solution.len() != 27 * 27 || !solution.iter().all(|v| v.is_finite()) {
        return Err(failed("non-finite solution (degenerate cell)".to_string()));
    }
    let mut out = Box::new([[[[0.0f64; 27]; 3]; 3]; 3]);
    for (column, dst) in solution
        .as_chunks::<27>()
        .0
        .iter()
        .zip(out.as_flattened_mut().as_flattened_mut())
    {
        *dst = *column;
    }
    Ok(out)
}
