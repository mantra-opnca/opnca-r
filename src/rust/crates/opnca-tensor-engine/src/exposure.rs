//! Phase 3's exposure/extrema/interval surface on top of Phase 2's `TensorEngine<B>`
//! skeleton (spec §5, §6.2-§6.3, §11.4). Everything here is composed from
//! [`opnca_backend_api::FusedNcaKernels::integrate_segments`] plus the pre-existing
//! [`opnca_backend_api::TensorNcaBackend`] primitives — still no `for profile in ...`
//! loop as the *execution unit* (spec §10.1); the only raw index loops below iterate
//! `(profile, query)` or `(profile, position)` pairs to do bounded elementwise
//! bookkeeping around a batch primitive's output, the same shape as
//! `opnca-backend-ndarray`'s own indexed loops.
//!
//! # Partial-interval scope decision
//!
//! Spec §5.6 defines `AUC_[L,U]` for arbitrary lower and upper boundaries. This phase
//! implements the `L = 0` case only (`AUC_[0,U]`, i.e. `AUC_tau`-shaped queries from the
//! profile origin) — by far the most common partial-interval use, and enough to
//! demonstrate genuine batched search-plus-gather reuse against a naive
//! reintegrate-per-query baseline (the phase gate). General `[L,U]` is deferred, along
//! with `IntervalPolicy.out_of_support` (a boundary past the last usable sample is
//! silently treated as "no additional exposure" rather than either rejected or
//! extrapolated per policy) — both are documented gaps, not silent omissions.
//!
//! The boundary fractional-remainder correction (`Γ` in spec §5.6) always uses linear
//! interpolation between the bracketing samples, even when the segment's own full-width
//! exposure used the logarithmic branch. This is a deliberate simplification (matching
//! a common practical convention for interval boundaries that don't land on a sample
//! time), not a transcription of spec §5.4/§5.6's segment-model-matched correction.

use ndarray::{Array2, Axis};
use opnca_backend_api::{ApsoExposureSummary, ExposureOutputs, FusedNcaKernels};
use opnca_policy::{ExposureSpec, IntegrationMethod, IntegrationPolicy};
use opnca_types::{BatchInput, MetricId};

use crate::TensorEngine;

/// Extrema, last-observed values, and every integration-method AUC/AUMC variant for
/// every profile in the batch (spec §6.2-§6.3). `_hybrid` is the linear-up/log-down
/// variant (spec §5.4) and `_log` the pure log-down variant (log on every positive,
/// unequal segment, rising ones included); `_linear` is always computed too so callers
/// and differential tests can compare all three without a second engine call.
#[derive(Debug, Clone)]
pub struct ExposureMetricsBatch {
    pub cmax: Array2<f64>,
    pub tmax: Array2<f64>,
    pub cmin: Array2<f64>,
    pub tmin: Array2<f64>,
    pub clast: Array2<f64>,
    pub tlast: Array2<f64>,
    pub auc_last_linear: Array2<f64>,
    pub aumc_last_linear: Array2<f64>,
    pub auc_last_hybrid: Array2<f64>,
    pub aumc_last_hybrid: Array2<f64>,
    pub auc_last_log: Array2<f64>,
    pub aumc_last_log: Array2<f64>,
}

impl ExposureMetricsBatch {
    /// The AUC-last column production consumers pick for `method` (`terminal`, `dose`,
    /// `opnca-metric-graph`, bioequivalence and outlier screening all go through this,
    /// so downstream analyses agree with `calculate` by construction).
    pub fn auc_last_for(&self, method: IntegrationMethod) -> &Array2<f64> {
        match method {
            IntegrationMethod::Linear => &self.auc_last_linear,
            IntegrationMethod::LinearUpLogDown => &self.auc_last_hybrid,
            IntegrationMethod::LogDown => &self.auc_last_log,
        }
    }

    /// The AUMC-last column for `method`; the AUMC counterpart of [`Self::auc_last_for`].
    pub fn aumc_last_for(&self, method: IntegrationMethod) -> &Array2<f64> {
        match method {
            IntegrationMethod::Linear => &self.aumc_last_linear,
            IntegrationMethod::LinearUpLogDown => &self.aumc_last_hybrid,
            IntegrationMethod::LogDown => &self.aumc_last_log,
        }
    }
}

impl<B> TensorEngine<B>
where
    B: FusedNcaKernels<
        FloatTensor = Array2<f64>,
        BoolTensor = Array2<bool>,
        IndexTensor = Array2<i64>,
    >,
{
    /// Compute every Phase 3 exposure/extrema metric for the whole batch at once.
    /// `integration`'s `method` field is ignored here — the linear, linear-up/log-down
    /// and pure log-down variants are always produced — only `bridge_missing`,
    /// `actual_time_required`, and `aumc_linear_rule` are taken from the caller's
    /// policy.
    #[inline]
    pub fn compute_exposure_metrics(
        &self,
        batch: &BatchInput,
        integration: &IntegrationPolicy,
    ) -> Result<ExposureMetricsBatch, B::Error> {
        self.compute_exposure_metrics_with_layout(batch, integration, false)
    }

    /// [`Self::compute_exposure_metrics`] with the fused kernel run on the blocked layout
    /// (`opnca_policy::ExposureStrategy::Blocked`); the results are those of the
    /// profile-major kernel to rounding, in profile order.
    #[inline]
    pub fn compute_exposure_metrics_blocked(
        &self,
        batch: &BatchInput,
        integration: &IntegrationPolicy,
    ) -> Result<ExposureMetricsBatch, B::Error> {
        self.compute_exposure_metrics_with_layout(batch, integration, true)
    }

    fn compute_exposure_metrics_with_layout(
        &self,
        batch: &BatchInput,
        integration: &IntegrationPolicy,
        blocked: bool,
    ) -> Result<ExposureMetricsBatch, B::Error> {
        let usable = crate::usable_mask(batch);
        let barrier = crate::barrier_mask(batch, integration.bridge_missing);
        let metrics = if blocked {
            self.backend.exposure_metrics_blocked(
                &batch.actual_time,
                &batch.concentration,
                &usable,
                &barrier,
                integration.aumc_linear_rule,
            )?
        } else {
            self.backend.exposure_metrics(
                &batch.actual_time,
                &batch.concentration,
                &usable,
                &barrier,
                integration.aumc_linear_rule,
            )?
        };

        let mut out = ExposureMetricsBatch {
            cmax: metrics.cmax,
            tmax: metrics.tmax,
            cmin: metrics.cmin,
            tmin: metrics.tmin,
            clast: metrics.clast,
            tlast: metrics.tlast,
            auc_last_linear: metrics.auc_last_linear,
            aumc_last_linear: metrics.aumc_last_linear,
            auc_last_hybrid: metrics.auc_last_hybrid,
            aumc_last_hybrid: metrics.aumc_last_hybrid,
            auc_last_log: metrics.auc_last_log,
            aumc_last_log: metrics.aumc_last_log,
        };
        self.add_leading_area(batch, integration, &mut out)?;
        Ok(out)
    }

    /// Per-profile scalar exposure values (`Cmax`, `Tmax`, `Clast`, `AUClast`) for the
    /// raw batch under `spec`: conventional BLQ/missingness handling first, then the
    /// production fused exposure kernel with `bridge_missing` derived from the
    /// missingness policy. Profiles with no value (e.g. no usable segment) are `NaN`.
    /// This is the single exposure path bioequivalence and outlier screening share with
    /// `calculate`, so those analyses use the same estimand as the NCA output.
    pub fn profile_metric_values(
        &self,
        raw_batch: &BatchInput,
        metric: MetricId,
        spec: &ExposureSpec,
    ) -> Result<Vec<f64>, String> {
        let prepared = self.apply_conventional_policies(raw_batch, &spec.blq, spec.missingness)?;
        let integration = spec.effective_integration();
        let metrics = self
            .compute_exposure_metrics(&prepared.batch, &integration)
            .map_err(|e| e.to_string())?;
        let column = match metric {
            MetricId::Cmax => &metrics.cmax,
            MetricId::Tmax => &metrics.tmax,
            MetricId::Clast => &metrics.clast,
            MetricId::AucLast => metrics.auc_last_for(integration.method),
            other => {
                return Err(format!(
                    "metric {other:?} is not supported for exposure-based analyses; \
                     use cmax, tmax, clast or auclast"
                ))
            }
        };
        Ok(column.column(0).to_vec())
    }

    /// Alternate exposure computation reducing each profile through the APSO
    /// associative-merge algebra ([`crate::apso::segmented_scan_batch`],
    /// issue #12) instead of [`opnca_backend_api::FusedNcaKernels::exposure_metrics`].
    /// Same inputs and the same [`ExposureMetricsBatch`] output type as
    /// [`Self::compute_exposure_metrics`], so callers and tests can swap
    /// strategies without touching downstream (Urine/DoseNormalized)
    /// consumers. Never calls `self.backend`, so this can't actually produce
    /// a `B::Error` — the `Result` return type stays symmetric with
    /// `compute_exposure_metrics` purely so `execute_tensor_plan` can
    /// dispatch on [`opnca_policy::ExposureStrategy`] without divergent
    /// error-handling code.
    ///
    /// A priori expectation, to be measured rather than assumed (see
    /// `benches/exposure_apso.rs`): APSO's segment-tree/streaming machinery
    /// amortizes construction cost against *incremental* reuse (repeated
    /// appends, repeated point corrections) that a one-shot whole-profile
    /// batch reduction doesn't have, while `exposure_metrics` is already a
    /// single flat `O(N·T)` pass — so this path is more likely to be slower
    /// or comparable than to win here.
    ///
    /// One profile has one dosing occasion in this wiring: `occasion_starts`
    /// is all-`false`, so [`crate::apso::segmented_scan_batch`] produces at
    /// most one segment per row. Whenever that segment never actually forms
    /// a usable-to-usable bridge (`ApsoExposureSummary::has_segment` is
    /// false — every gap between usable points is barrier-blocked, or there
    /// are fewer than two usable points), AUC/AUMC are reported as `NaN`
    /// rather than the monoid's raw zero accumulator, matching
    /// `exposure_metrics`'s own `has_segment`-gated `NaN` convention exactly
    /// (`Cmax`/`Cmin`/`Clast`/etc. remain well-defined from the individual
    /// usable points regardless of `has_segment`).
    pub fn compute_exposure_metrics_apso(
        &self,
        batch: &BatchInput,
        integration: &IntegrationPolicy,
    ) -> Result<ExposureMetricsBatch, B::Error> {
        let usable = crate::usable_mask(batch);
        let barrier = crate::barrier_mask(batch, integration.bridge_missing);
        let (n, t) = batch.concentration.dim();
        let occasion_starts = Array2::<bool>::from_elem((n, t), false);

        let summaries = crate::apso::segmented_scan_batch(
            &batch.actual_time,
            &batch.concentration,
            &usable,
            &barrier,
            &occasion_starts,
            integration,
        );

        let mut cmax = Array2::<f64>::from_elem((n, 1), f64::NAN);
        let mut tmax = Array2::<f64>::from_elem((n, 1), f64::NAN);
        let mut cmin = Array2::<f64>::from_elem((n, 1), f64::NAN);
        let mut tmin = Array2::<f64>::from_elem((n, 1), f64::NAN);
        let mut clast = Array2::<f64>::from_elem((n, 1), f64::NAN);
        let mut tlast = Array2::<f64>::from_elem((n, 1), f64::NAN);
        let mut auc_last_linear = Array2::<f64>::from_elem((n, 1), f64::NAN);
        let mut aumc_last_linear = Array2::<f64>::from_elem((n, 1), f64::NAN);
        let mut auc_last_hybrid = Array2::<f64>::from_elem((n, 1), f64::NAN);
        let mut aumc_last_hybrid = Array2::<f64>::from_elem((n, 1), f64::NAN);
        let mut auc_last_log = Array2::<f64>::from_elem((n, 1), f64::NAN);
        let mut aumc_last_log = Array2::<f64>::from_elem((n, 1), f64::NAN);

        for p in 0..n {
            let s = summaries[p]
                .first()
                .copied()
                .unwrap_or_else(ApsoExposureSummary::empty);
            cmax[[p, 0]] = s.cmax;
            tmax[[p, 0]] = s.tmax;
            cmin[[p, 0]] = s.cmin;
            tmin[[p, 0]] = s.tmin;
            clast[[p, 0]] = s.last_conc;
            tlast[[p, 0]] = s.last_time;
            if s.has_segment {
                auc_last_linear[[p, 0]] = s.auc_linear;
                aumc_last_linear[[p, 0]] = s.aumc_linear;
                auc_last_hybrid[[p, 0]] = s.auc_hybrid;
                aumc_last_hybrid[[p, 0]] = s.aumc_hybrid;
                auc_last_log[[p, 0]] = s.auc_log;
                aumc_last_log[[p, 0]] = s.aumc_log;
            }
        }

        let mut out = ExposureMetricsBatch {
            cmax,
            tmax,
            cmin,
            tmin,
            clast,
            tlast,
            auc_last_linear,
            aumc_last_linear,
            auc_last_hybrid,
            aumc_last_hybrid,
            auc_last_log,
            aumc_last_log,
        };
        self.add_leading_area(batch, integration, &mut out)?;
        Ok(out)
    }

    /// Eager operator-graph control retained for causal benchmarks and differential
    /// tests of the fused panel. This is the pre-fusion implementation: extrema are
    /// separate reductions/gathers and linear versus hybrid exposure are separate
    /// `integrate_segments` calls that materialize `[profile, time]` intermediates.
    /// Production callers should use [`Self::compute_exposure_metrics`].
    pub fn compute_exposure_metrics_eager(
        &self,
        batch: &BatchInput,
        integration: &IntegrationPolicy,
    ) -> Result<ExposureMetricsBatch, B::Error> {
        let usable = crate::usable_mask(batch);
        let barrier = crate::barrier_mask(batch, integration.bridge_missing);

        let cmax_index = self
            .backend
            .masked_argmax_time(&batch.concentration, &usable)?;
        let cmax = self
            .backend
            .gather_time(&batch.concentration, &cmax_index)?;
        let tmax = self.backend.gather_time(&batch.actual_time, &cmax_index)?;

        let neg_conc = batch.concentration.map(|&c| -c);
        let cmin_index = self.backend.masked_argmax_time(&neg_conc, &usable)?;
        let cmin = self
            .backend
            .gather_time(&batch.concentration, &cmin_index)?;
        let tmin = self.backend.gather_time(&batch.actual_time, &cmin_index)?;

        let (n, t) = batch.concentration.dim();
        let position_index = Array2::from_shape_fn((n, t), |(_, j)| j as f64);
        let last_index = self.backend.masked_argmax_time(&position_index, &usable)?;
        let clast = self
            .backend
            .gather_time(&batch.concentration, &last_index)?;
        let tlast = self.backend.gather_time(&batch.actual_time, &last_index)?;

        let linear_policy = IntegrationPolicy {
            method: IntegrationMethod::Linear,
            ..*integration
        };
        let hybrid_policy = IntegrationPolicy {
            method: IntegrationMethod::LinearUpLogDown,
            ..*integration
        };
        let log_policy = IntegrationPolicy {
            method: IntegrationMethod::LogDown,
            ..*integration
        };
        let requested = ExposureOutputs {
            auc: true,
            aumc: true,
            cumulative: false,
        };
        let linear = self.backend.integrate_segments(
            &batch.actual_time,
            &batch.concentration,
            &usable,
            &barrier,
            &linear_policy,
            requested,
        )?;
        let hybrid = self.backend.integrate_segments(
            &batch.actual_time,
            &batch.concentration,
            &usable,
            &barrier,
            &hybrid_policy,
            requested,
        )?;
        let log = self.backend.integrate_segments(
            &batch.actual_time,
            &batch.concentration,
            &usable,
            &barrier,
            &log_policy,
            requested,
        )?;

        let mut out = ExposureMetricsBatch {
            cmax,
            tmax,
            cmin,
            tmin,
            clast,
            tlast,
            auc_last_linear: linear.auc_last.expect("auc requested"),
            aumc_last_linear: linear.aumc_last.expect("aumc requested"),
            auc_last_hybrid: hybrid.auc_last.expect("auc requested"),
            aumc_last_hybrid: hybrid.aumc_last.expect("aumc requested"),
            auc_last_log: log.auc_last.expect("auc requested"),
            aumc_last_log: log.aumc_last.expect("aumc requested"),
        };
        self.add_leading_area(batch, integration, &mut out)?;
        Ok(out)
    }

    /// Partial AUC from the profile origin to each requested upper boundary
    /// (`upper_bounds`, `[profile, query]`), reusing one whole-batch
    /// [`FusedNcaKernels::integrate_segments`] call's cumulative-exposure tensor for
    /// every query column (spec §5.6). This is the "reuse" side of the Phase 3 gate's
    /// measurable-reuse comparison; see [`Self::partial_auc_naive`] for the contrasting
    /// baseline.
    pub fn partial_auc_reuse(
        &self,
        batch: &BatchInput,
        upper_bounds: &Array2<f64>,
        integration: &IntegrationPolicy,
    ) -> Result<Array2<f64>, B::Error> {
        let usable = crate::usable_mask(batch);
        let barrier = crate::barrier_mask(batch, integration.bridge_missing);
        let set = self.backend.integrate_segments(
            &batch.actual_time,
            &batch.concentration,
            &usable,
            &barrier,
            integration,
            ExposureOutputs {
                auc: false,
                aumc: false,
                cumulative: true,
            },
        )?;
        let cumulative = set.cumulative_auc.expect("cumulative requested");
        self.partial_auc_from_cumulative(batch, &usable, &barrier, &cumulative, upper_bounds)
    }

    /// Same result as [`Self::partial_auc_reuse`], computed by rerunning the full
    /// exposure integration once per query column instead of once for the whole batch
    /// (spec §5.6's `O(NKT)` baseline: "reintegrating every profile for every query").
    /// Exists so `benches/partial_interval.rs` can show the reuse variant's saved work
    /// is measurable, and so a proptest can confirm both variants agree (spec §14.3's
    /// "agreement between direct integration and cumulative-difference interval
    /// queries").
    pub fn partial_auc_naive(
        &self,
        batch: &BatchInput,
        upper_bounds: &Array2<f64>,
        integration: &IntegrationPolicy,
    ) -> Result<Array2<f64>, B::Error> {
        let usable = crate::usable_mask(batch);
        let barrier = crate::barrier_mask(batch, integration.bridge_missing);
        let (n, k) = upper_bounds.dim();
        let mut out = Array2::<f64>::zeros((n, k));
        for col in 0..k {
            let query_col = upper_bounds.column(col).to_owned().insert_axis(Axis(1));
            let set = self.backend.integrate_segments(
                &batch.actual_time,
                &batch.concentration,
                &usable,
                &barrier,
                integration,
                ExposureOutputs {
                    auc: false,
                    aumc: false,
                    cumulative: true,
                },
            )?;
            let cumulative = set.cumulative_auc.expect("cumulative requested");
            let partial = self.partial_auc_from_cumulative(
                batch,
                &usable,
                &barrier,
                &cumulative,
                &query_col,
            )?;
            out.column_mut(col).assign(&partial.column(0));
        }
        Ok(out)
    }

    fn partial_auc_from_cumulative(
        &self,
        batch: &BatchInput,
        usable: &Array2<bool>,
        barrier: &Array2<bool>,
        cumulative: &Array2<f64>,
        upper_bounds: &Array2<f64>,
    ) -> Result<Array2<f64>, B::Error> {
        let j_idx = self
            .backend
            .searchsorted_right_time(&batch.actual_time, upper_bounds)?;
        let previous_valid = self.backend.previous_valid_index(usable)?;
        let next_idx = next_valid_index(&self.backend, usable)?;

        let (n, k) = upper_bounds.dim();
        let mut out = Array2::<f64>::zeros((n, k));
        for p in 0..n {
            for kk in 0..k {
                let raw_j = j_idx[[p, kk]];
                if raw_j < 0 {
                    // Boundary is before the first raw time position: no exposure yet.
                    continue;
                }
                // `searchsorted_right_time` searched the raw actual-time axis, which
                // may land on a missing/excluded position (spec §5.1's bridging: a
                // padded or gapped position has no scientific interpretation). Snap
                // down to the nearest usable position at-or-before it, exactly the
                // predecessor the fused kernel itself bridged from.
                let raw_j = raw_j as usize;
                let snapped = if usable[[p, raw_j]] {
                    raw_j as i64
                } else {
                    previous_valid[[p, raw_j]]
                };
                if snapped < 0 {
                    // No usable sample at or before the boundary yet.
                    continue;
                }
                let j = snapped as usize;
                let boundary = upper_bounds[[p, kk]];
                let mut value = cumulative[[p, j]];
                if value.is_nan() {
                    value = 0.0;
                }
                let jn = next_idx[[p, j]];
                if jn >= 0 {
                    let jn = jn as usize;
                    if ((j + 1)..jn).any(|k| barrier[[p, k]]) {
                        out[[p, kk]] = value;
                        continue;
                    }
                    let t_j = batch.actual_time[[p, j]];
                    let t_next = batch.actual_time[[p, jn]];
                    let width_full = t_next - t_j;
                    if boundary > t_j && width_full > 0.0 {
                        let width_partial = (boundary - t_j).min(width_full);
                        let c_j = batch.concentration[[p, j]];
                        let c_next = batch.concentration[[p, jn]];
                        let c_boundary = c_j + (c_next - c_j) * (width_partial / width_full);
                        value += width_partial * (c_j + c_boundary) / 2.0;
                    }
                }
                // If there is no next valid position, the boundary is past the last
                // usable sample: no correction is added (documented out-of-support
                // simplification above).
                out[[p, kk]] = value;
            }
        }
        Ok(out)
    }
}

/// Forward analogue of `TensorNcaBackend::previous_valid_index`: for every position,
/// the nearest strictly-later position where `mask` is true. Composed locally from the
/// existing backend primitive via a double axis-reversal, rather than a new trait
/// method — spec §11.3 already provides the reverse building block this needs.
fn next_valid_index<B>(backend: &B, usable: &Array2<bool>) -> Result<Array2<i64>, B::Error>
where
    B: FusedNcaKernels<
        FloatTensor = Array2<f64>,
        BoolTensor = Array2<bool>,
        IndexTensor = Array2<i64>,
    >,
{
    let t = usable.ncols();
    let mut reversed = usable.clone();
    reversed.invert_axis(Axis(1));
    let mut mapped = backend.previous_valid_index(&reversed)?;
    mapped.mapv_inplace(|r| if r < 0 { -1 } else { (t as i64 - 1) - r });
    mapped.invert_axis(Axis(1));
    Ok(mapped)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;
    use opnca_backend_ndarray::NdarrayBackend;
    use opnca_types::{AxisLayout, BatchMetadata, ProfileId, Route, UnitSpecification};

    fn batch(times: &[f64], concentrations: &[f64]) -> BatchInput {
        let n = times.len();
        let mut actual_time = Array2::<f64>::zeros((1, n));
        let mut concentration = Array2::<f64>::zeros((1, n));
        for j in 0..n {
            actual_time[[0, j]] = times[j];
            concentration[[0, j]] = concentrations[j];
        }
        BatchInput {
            concentration,
            actual_time,
            nominal_time: None,
            structural: Array2::from_elem((1, n), false),
            observed: Array2::from_elem((1, n), true),
            blq: Array2::from_elem((1, n), false),
            missing: Array2::from_elem((1, n), false),
            excluded: Array2::from_elem((1, n), false),
            lloq: None,
            layout: AxisLayout::DenseRectangular,
            metadata: BatchMetadata {
                profile_ids: vec![ProfileId("P0".into())],
                dose: Array2::from_elem((1, 1), 100.0),
                route: vec![Route::Extravascular],
                infusion_duration: None,
                interval_bounds: None,
                urine: None,
                first_dose_profile_index: None,
                units: UnitSpecification {
                    concentration: "ng/mL".into(),
                    time: "h".into(),
                    dose: "mg".into(),
                },
            },
        }
    }

    fn policy() -> IntegrationPolicy {
        IntegrationPolicy {
            method: IntegrationMethod::Linear,
            bridge_missing: true,
            actual_time_required: true,
            aumc_linear_rule: opnca_policy::AumcLinearRule::default(),
            iv_bolus_c0: opnca_policy::IvBolusC0Policy::default(),
        }
    }

    #[test]
    fn exposure_metrics_recover_known_extrema_and_linear_auc() {
        let b = batch(&[0.0, 1.0, 2.0, 3.0], &[1.0, 5.0, 2.0, 4.0]);
        let engine = TensorEngine::new(NdarrayBackend);
        let out = engine.compute_exposure_metrics(&b, &policy()).unwrap();
        assert_eq!(out.cmax[[0, 0]], 5.0);
        assert_eq!(out.tmax[[0, 0]], 1.0);
        assert_eq!(out.cmin[[0, 0]], 1.0);
        assert_eq!(out.tmin[[0, 0]], 0.0);
        assert_eq!(out.clast[[0, 0]], 4.0);
        assert_eq!(out.tlast[[0, 0]], 3.0);
        // Trapezoids: (1+5)/2 + (5+2)/2 + (2+4)/2 = 3 + 3.5 + 3 = 9.5
        assert!((out.auc_last_linear[[0, 0]] - 9.5).abs() < 1e-9);
    }

    #[test]
    fn partial_auc_reuse_and_naive_agree_and_match_auc_last_at_the_end() {
        let b = batch(&[0.0, 1.0, 2.0, 3.0], &[1.0, 5.0, 2.0, 4.0]);
        let engine = TensorEngine::new(NdarrayBackend);
        let bounds = array![[0.5, 1.0, 1.5, 3.0]];
        let reuse = engine.partial_auc_reuse(&b, &bounds, &policy()).unwrap();
        let naive = engine.partial_auc_naive(&b, &bounds, &policy()).unwrap();
        for k in 0..4 {
            assert!(
                (reuse[[0, k]] - naive[[0, k]]).abs() < 1e-9,
                "column {k}: reuse={} naive={}",
                reuse[[0, k]],
                naive[[0, k]]
            );
        }
        let full = engine.compute_exposure_metrics(&b, &policy()).unwrap();
        assert!((reuse[[0, 3]] - full.auc_last_linear[[0, 0]]).abs() < 1e-9);
    }
}
