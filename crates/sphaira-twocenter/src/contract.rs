//! Batched small-block contractions via `tenferro-einsum` (`shinaoka/sphaira-rs#13`).
//!
//! Accumulates separable three-center terms of the form
//! `V_{ab} += Σ_m C^{(I)}_{a, m} w_m C^{(J)}_{b, m}` by batching all contractions sharing the
//! same `(n_i, n_j, n_proj)` shape into a single rank-3 `tenferro_einsum` call (`"imb,jmb->ijb"`).

use std::collections::BTreeMap;

use tenferro_cpu::CpuEngine;
use tenferro_einsum::EinsumOps;
use tenferro_tensor::Tensor;

use crate::error::TwoCenterError;

/// Batched accumulator for rank-3 small-block contractions `A_{i, m, b} B_{j, m, b} -> Out_{i, j, b}`.
///
/// Batches are keyed deterministically by `(n_i, n_j, n_proj)` (in `BTreeMap` order) and each
/// item carries its target pair index `target_idx` so callers can accumulate results into target
/// blocks in deterministic order.
pub(crate) struct BatchedProjectorContractions {
    /// Key `(n_i, n_j, n_proj)` -> `(targets, a_weighted_col_major, b_col_major)`.
    buckets: BTreeMap<(usize, usize, usize), Bucket>,
}

struct Bucket {
    targets: Vec<usize>,
    lhs_weighted: Vec<f64>,
    rhs: Vec<f64>,
}

impl BatchedProjectorContractions {
    pub(crate) fn new() -> Self {
        Self {
            buckets: BTreeMap::new(),
        }
    }

    /// Enqueues one contraction `out[target_idx] += (lhs * diag(weights)) @ rhs^T`.
    ///
    /// * `lhs`: column-major `n_i × n_proj` matrix
    /// * `rhs`: column-major `n_j × n_proj` matrix
    /// * `weights`: length `n_proj` diagonal weights (`ε_p` for `V_NL`, `1 / c_{K,lζ}` for `V_NA`)
    #[allow(clippy::too_many_arguments)]
    // INVARIANT: internal batching helper; explicit dimensions avoid hidden slice assumptions.
    pub(crate) fn push(
        &mut self,
        target_idx: usize,
        n_i: usize,
        n_j: usize,
        n_proj: usize,
        lhs: &[f64],
        rhs: &[f64],
        weights: &[f64],
    ) {
        debug_assert_eq!(lhs.len(), n_i * n_proj);
        debug_assert_eq!(rhs.len(), n_j * n_proj);
        debug_assert_eq!(weights.len(), n_proj);
        if n_i == 0 || n_j == 0 || n_proj == 0 {
            return;
        }
        let bucket = self
            .buckets
            .entry((n_i, n_j, n_proj))
            .or_insert_with(|| Bucket {
                targets: Vec::new(),
                lhs_weighted: Vec::new(),
                rhs: Vec::new(),
            });
        bucket.targets.push(target_idx);
        // Scale column `m` of `lhs` by `weights[m]` as we pack it into the contiguous batch buffer.
        for (m, &w) in weights.iter().enumerate() {
            let col = &lhs[m * n_i..(m + 1) * n_i];
            for &v in col {
                bucket.lhs_weighted.push(v * w);
            }
        }
        bucket.rhs.extend_from_slice(rhs);
    }

    /// Executes every shape bucket via a single batched `tenferro_einsum` call `"imb,jmb->ijb"`
    /// and invokes `on_result(target_idx, block_col_major)` in deterministic `(bucket, item)` order.
    pub(crate) fn execute(
        self,
        mut on_result: impl FnMut(usize, &[f64]),
    ) -> Result<(), TwoCenterError> {
        let mut engine = CpuEngine::serial();
        for ((n_i, n_j, n_proj), bucket) in self.buckets {
            let batch = bucket.targets.len();
            let a = Tensor::from_vec_col_major(vec![n_i, n_proj, batch], bucket.lhs_weighted)
                .map_err(|e| TwoCenterError::Contraction {
                    detail: format!("failed to build lhs tensor [{n_i}, {n_proj}, {batch}]: {e}"),
                })?;
            let b =
                Tensor::from_vec_col_major(vec![n_j, n_proj, batch], bucket.rhs).map_err(|e| {
                    TwoCenterError::Contraction {
                        detail: format!(
                            "failed to build rhs tensor [{n_j}, {n_proj}, {batch}]: {e}"
                        ),
                    }
                })?;
            let out = [&a, &b]
                .einsum("imb,jmb->ijb", &mut engine)
                .map_err(|e| TwoCenterError::Contraction {
                    detail: format!(
                        "batched einsum imb,jmb->ijb failed for [{n_i}, {n_proj}, {batch}] x [{n_j}, {n_proj}, {batch}]: {e}"
                    ),
                })?;
            let slice = out
                .as_slice::<f64>()
                .map_err(|e| TwoCenterError::Contraction {
                    detail: format!("failed to read f64 output slice from tenferro tensor: {e}"),
                })?;
            let blk_len = n_i * n_j;
            for (b_idx, &target_idx) in bucket.targets.iter().enumerate() {
                let blk = &slice[b_idx * blk_len..(b_idx + 1) * blk_len];
                on_result(target_idx, blk);
            }
        }
        Ok(())
    }
}
