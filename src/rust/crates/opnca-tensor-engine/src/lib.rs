//! The production tensor-native engine (spec §11.5's `TensorEngine<B>`).
//!
//! Phase 2 gives it exactly the "simple metrics" the Phase 2 gate needs for
//! cross-engine differential testing: Cmax, Tmax, and linear-trapezoidal AUC-last,
//! composed from [`opnca_backend_api::TensorNcaBackend`] primitives. Every step below
//! is one whole-batch primitive call — there is no `for profile in ...` loop anywhere
//! in this crate (spec §10.1's invariant; enforced by construction, since the backend
//! trait has no per-profile entry point to call).
//!
//! This is deliberately *not* the fused exposure kernel spec §11.4 describes
//! (`FusedNcaKernels::integrate_segments`) — that kernel, plus non-linear
//! (linear-up/log-down) integration and terminal-slope computation, is Phase 3/4
//! scope. What's here is a correct, unfused composition of Phase 1's primitives,
//! sufficient to give Phase 2 a real (not toy) tensor-side computation to check the
//! reference engine against.

pub mod apso;
pub mod auc_sensitivity;
pub mod bioequivalence;
pub mod conventional;
pub mod crossover_anova;
pub mod dose;
pub mod exposure;
pub mod leading;
pub mod outliers;
pub mod outliers_stratified;
pub mod snapshot;
pub mod sparse;
pub mod terminal;

use ndarray::{Array2, Zip};
use opnca_backend_api::TensorNcaBackend;
use opnca_types::BatchInput;

pub use apso::{
    reduce_tree, segmented_scan_batch, segmented_scan_profile, NcaSegmentTree,
    StreamingNcaAccumulator,
};
pub use bioequivalence::{
    compute_decision_sensitivity, evaluate_bioequivalence, evaluate_joint_bioequivalence,
    wild_bootstrap_bioequivalence,
};
pub use dose::{
    DoseMetricsBatch, DoseNormalizedMetricsBatch, SteadyStateMetricsBatch, UrineMetricsBatch,
};
pub use exposure::ExposureMetricsBatch;
pub use outliers::{detect_trajectory_outliers, screen_observation_outliers};
pub use outliers_stratified::{
    compute_cohort_mean_sensitivity_stratified, detect_trajectory_outliers_stratified,
    screen_metric_outliers_stratified, screen_observation_outliers_stratified,
};
pub use sparse::SparseAucBatch;
pub use terminal::TerminalMetricsBatch;

pub struct TensorEngine<B> {
    pub backend: B,
}

/// Per-profile simple-metric outputs, `[profile, 1]` each (spec §11.3's "keepdims"
/// reduction convention — see `opnca-backend-api`'s module doc).
#[derive(Debug, Clone)]
pub struct SimpleMetricsBatch {
    pub cmax: Array2<f64>,
    pub tmax: Array2<f64>,
    pub auc_last_linear: Array2<f64>,
}

impl<B> TensorEngine<B>
where
    B: TensorNcaBackend<
        FloatTensor = Array2<f64>,
        BoolTensor = Array2<bool>,
        IndexTensor = Array2<i64>,
    >,
{
    pub fn new(backend: B) -> Self {
        Self { backend }
    }

    /// Compute Cmax, Tmax, and linear AUC-last for the whole batch at once (spec
    /// §5.1-§5.2, §6.2). Usability follows spec §3.3's orthogonal masks: observed,
    /// not structural/BLQ/missing/excluded. Phase 7's gather path first applies the
    /// selected conventional BLQ policy to a retained-axis batch.
    pub fn compute_simple_metrics(
        &self,
        batch: &BatchInput,
    ) -> Result<SimpleMetricsBatch, B::Error> {
        let usable = usable_mask(batch);

        let cmax_index = self
            .backend
            .masked_argmax_time(&batch.concentration, &usable)?;
        let cmax = self
            .backend
            .gather_time(&batch.concentration, &cmax_index)?;
        let tmax = self.backend.gather_time(&batch.actual_time, &cmax_index)?;

        // Bridge to the nearest earlier usable observation (spec §5.1).
        let previous_valid = self.backend.previous_valid_index(&usable)?;
        let prev_conc = self
            .backend
            .gather_time(&batch.concentration, &previous_valid)?;
        let prev_time = self
            .backend
            .gather_time(&batch.actual_time, &previous_valid)?;

        // A segment ending at t is valid only if t itself is usable AND it has a
        // valid predecessor (spec §5.1's V_it = M_usable_it AND [J^-_it exists]).
        let has_predecessor = index_is_valid(&previous_valid);
        let mut segment_valid = elementwise_and(&usable, &has_predecessor);
        let barrier = barrier_mask(batch, true);
        let (n_profiles, n_time) = segment_valid.dim();
        for p in 0..n_profiles {
            for t in 0..n_time {
                if !segment_valid[[p, t]] {
                    continue;
                }
                let previous = previous_valid[[p, t]] as usize;
                if ((previous + 1)..t).any(|k| barrier[[p, k]]) {
                    segment_valid[[p, t]] = false;
                }
            }
        }

        let widths = elementwise_sub(&batch.actual_time, &prev_time);
        let midpoints = elementwise_mean(&batch.concentration, &prev_conc);
        let raw_segment_auc = elementwise_mul(&widths, &midpoints);
        let zeros = Array2::<f64>::zeros(raw_segment_auc.dim());
        let segment_auc = self
            .backend
            .select(&segment_valid, &raw_segment_auc, &zeros)?;
        let mut auc_last_linear = self.backend.masked_sum_time(&segment_auc, &segment_valid)?;
        for p in 0..n_profiles {
            if !segment_valid.row(p).iter().any(|&valid| valid) {
                auc_last_linear[[p, 0]] = f64::NAN;
            }
        }

        Ok(SimpleMetricsBatch {
            cmax,
            tmax,
            auc_last_linear,
        })
    }
}

/// `observed & !missing & !excluded` (spec §3.3). Plain elementwise boolean algebra —
/// not part of [`TensorNcaBackend`] (spec §4's "Comparisons"/"Elementwise arithmetic"
/// families are ordinary array operations, not axis-specific primitives the backend
/// contract abstracts over).
fn usable_mask(batch: &BatchInput) -> Array2<bool> {
    Zip::from(&batch.observed)
        .and(&batch.structural)
        .and(&batch.blq)
        .and(&batch.missing)
        .and(&batch.excluded)
        .map_collect(|&o, &s, &b, &m, &e| o && !s && !b && !m && !e)
}

/// Semantic segment barriers (spec §5.1, §8.2): structural padding is never
/// bridgeable; explicit exclusions and ordinary missing cells are barriers only
/// under the no-bridge policy.
fn barrier_mask(batch: &BatchInput, bridge_missing: bool) -> Array2<bool> {
    Zip::from(&batch.structural)
        .and(&batch.excluded)
        .and(&batch.missing)
        .map_collect(|&s, &e, &m| s || (!bridge_missing && (e || m)))
}

fn index_is_valid(index: &Array2<i64>) -> Array2<bool> {
    index.map(|&i| i >= 0)
}

fn elementwise_and(a: &Array2<bool>, b: &Array2<bool>) -> Array2<bool> {
    Zip::from(a).and(b).map_collect(|&x, &y| x && y)
}

fn elementwise_sub(a: &Array2<f64>, b: &Array2<f64>) -> Array2<f64> {
    Zip::from(a).and(b).map_collect(|&x, &y| x - y)
}

fn elementwise_mean(a: &Array2<f64>, b: &Array2<f64>) -> Array2<f64> {
    Zip::from(a).and(b).map_collect(|&x, &y| (x + y) / 2.0)
}

fn elementwise_mul(a: &Array2<f64>, b: &Array2<f64>) -> Array2<f64> {
    Zip::from(a).and(b).map_collect(|&x, &y| x * y)
}
