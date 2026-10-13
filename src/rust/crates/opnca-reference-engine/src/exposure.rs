//! Phase 3's exposure/extrema/interval computations, on the reference engine's own
//! ordinary per-profile Rust loop (spec §5, §6.2-§6.3). Independently written from
//! `opnca-tensor-engine::exposure` per CLAUDE.md's non-negotiable constraint: this
//! module uses direct `ln`/`exp` log-mean/log-moment formulas rather than the tensor
//! engine's `expm1`-based stable ones (`opnca-backend-ndarray::numerics`), and a
//! straightforward per-query linear scan for partial intervals rather than a
//! searchsorted-plus-gather composition. Same mathematics, deliberately different
//! means, so cross-engine agreement is actually informative.

use ndarray::Array2;
use opnca_policy::{
    AumcLinearRule, ExposureSpec, IntegrationMethod, IntegrationPolicy, IvBolusC0Policy,
};
use opnca_types::{BatchInput, LeadingAreaStatus, MetricId, Route};

use crate::ReferenceEngine;

/// Extrema, last-observed values, and every integration-method AUC/AUMC variant for
/// one profile (spec §6.2-§6.3) — the reference-engine counterpart to
/// `opnca_tensor_engine::exposure::ExposureMetricsBatch`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ExposureMetrics {
    pub cmax: Option<f64>,
    pub tmax: Option<f64>,
    pub cmin: Option<f64>,
    pub tmin: Option<f64>,
    pub clast: Option<f64>,
    pub tlast: Option<f64>,
    pub auc_last_linear: Option<f64>,
    pub aumc_last_linear: Option<f64>,
    pub auc_last_hybrid: Option<f64>,
    pub aumc_last_hybrid: Option<f64>,
    pub auc_last_log: Option<f64>,
    pub aumc_last_log: Option<f64>,
}

impl ExposureMetrics {
    /// The AUC-last value for `method` (`Linear`, `LinearUpLogDown`, or the pure
    /// `LogDown` rule).
    pub fn auc_last_for(&self, method: IntegrationMethod) -> Option<f64> {
        match method {
            IntegrationMethod::Linear => self.auc_last_linear,
            IntegrationMethod::LinearUpLogDown => self.auc_last_hybrid,
            IntegrationMethod::LogDown => self.auc_last_log,
        }
    }

    /// The AUMC-last value for `method`.
    pub fn aumc_last_for(&self, method: IntegrationMethod) -> Option<f64> {
        match method {
            IntegrationMethod::Linear => self.aumc_last_linear,
            IntegrationMethod::LinearUpLogDown => self.aumc_last_hybrid,
            IntegrationMethod::LogDown => self.aumc_last_log,
        }
    }
}

/// One segment's linear-or-log exposure and first-moment contribution (spec
/// §5.2, §5.4, §5.5). Branch-selection rule mirrors
/// `opnca-backend-ndarray`'s fused kernel exactly (same documented `LogDown`
/// scope decision: log wherever the domain supports it in either direction), but the
/// arithmetic itself (direct `ln`/`exp`, not `expm1`) is independently written.
fn segment_exposure_and_moment(
    t0: f64,
    c0: f64,
    t1: f64,
    c1: f64,
    method: IntegrationMethod,
    aumc_linear_rule: AumcLinearRule,
) -> (f64, f64) {
    let h = t1 - t0;
    let use_log = match method {
        IntegrationMethod::Linear => false,
        IntegrationMethod::LogDown => c0 > 0.0 && c1 > 0.0 && c0 != c1,
        IntegrationMethod::LinearUpLogDown => c0 > 0.0 && c1 > 0.0 && c1 < c0,
    };
    if use_log {
        let q = c0.ln() - c1.ln();
        let (phi1, phi2) = if q.abs() < 1e-3 {
            (
                1.0 - q / 2.0 + q * q / 6.0 - q * q * q / 24.0 + q * q * q * q / 120.0,
                0.5 - q / 3.0 + q * q / 8.0 - q * q * q / 30.0 + q * q * q * q / 144.0,
            )
        } else {
            (
                (1.0 - (-q).exp()) / q,
                (1.0 - (1.0 + q) * (-q).exp()) / (q * q),
            )
        };
        let e = h * c0 * phi1;
        let m = t0 * e + h * h * c0 * phi2;
        (e, m)
    } else {
        let e = h * (c0 + c1) / 2.0;
        let m = match aumc_linear_rule {
            // Ordinary trapezoid on the sampled (t, t*C) points — the Phoenix/PKNCA
            // convention.
            AumcLinearRule::TrapezoidOnMoment => h * (t0 * c0 + t1 * c1) / 2.0,
            // Exact moment of a linearly interpolated concentration (spec §5.5).
            AumcLinearRule::ExactPiecewiseLinear => {
                (h / 6.0) * ((2.0 * t0 + t1) * c0 + (t0 + 2.0 * t1) * c1)
            }
        };
        (e, m)
    }
}

impl ReferenceEngine {
    /// Compute every Phase 3 exposure/extrema metric for every profile, one profile at
    /// a time (this crate's entire reason to exist per spec §11.5).
    pub fn compute_exposure_metrics(&self, batch: &BatchInput) -> Vec<ExposureMetrics> {
        self.compute_exposure_metrics_with_policy(batch, &IntegrationPolicy::default())
    }

    /// Per-profile scalar exposure values (`Cmax`, `Tmax`, `Clast`, `AUClast`) for the raw
    /// batch under `spec`: this engine's own conventional BLQ/missingness handling, then
    /// its own exposure integration (`bridge_missing` derived from the missingness
    /// policy). Profiles with no value are `NaN`. AUC-last follows
    /// `spec.effective_integration().method`, as production consumers do.
    pub fn profile_metric_values(
        &self,
        raw_batch: &BatchInput,
        metric: MetricId,
        spec: &ExposureSpec,
    ) -> Result<Vec<f64>, String> {
        let prepared = self.apply_conventional_policies(raw_batch, &spec.blq, spec.missingness)?;
        let integration = spec.effective_integration();
        let per_profile = self.compute_exposure_metrics_with_policy(&prepared.batch, &integration);
        let pick = |m: &ExposureMetrics| -> Result<Option<f64>, String> {
            Ok(match metric {
                MetricId::Cmax => m.cmax,
                MetricId::Tmax => m.tmax,
                MetricId::Clast => m.clast,
                MetricId::AucLast => m.auc_last_for(integration.method),
                other => {
                    return Err(format!(
                        "metric {other:?} is not supported for exposure-based analyses; \
                         use cmax, tmax, clast or auclast"
                    ))
                }
            })
        };
        per_profile
            .iter()
            .map(|m| pick(m).map(|v| v.unwrap_or(f64::NAN)))
            .collect()
    }

    /// Policy-aware exposure path used by production gathering. Missing cells may
    /// bridge, but structural padding and explicit exclusions always break a segment.
    pub fn compute_exposure_metrics_with_policy(
        &self,
        batch: &BatchInput,
        policy: &IntegrationPolicy,
    ) -> Vec<ExposureMetrics> {
        self.compute_exposure_metrics_impl(batch, policy)
    }

    /// IV-bolus leading-area outcome for one profile (spec §5.8): the first two usable
    /// samples decide whether a dose-time → first-sample gap exists and whether `C0` can
    /// be back-extrapolated. Returns the status and, when back-extrapolated,
    /// `(C0, t1, C1)`.
    fn leading_segment(
        batch: &BatchInput,
        i: usize,
        policy: &IntegrationPolicy,
    ) -> (LeadingAreaStatus, Option<(f64, f64, f64)>) {
        if batch.metadata.route[i] != Route::IntravenousBolus {
            return (LeadingAreaStatus::NotApplicable, None);
        }
        let mut samples: Vec<(f64, f64)> = Vec::with_capacity(2);
        for t in 0..batch.concentration.ncols() {
            let usable = batch.observed[[i, t]]
                && !batch.structural[[i, t]]
                && !batch.blq[[i, t]]
                && !batch.missing[[i, t]]
                && !batch.excluded[[i, t]];
            if usable {
                samples.push((batch.actual_time[[i, t]], batch.concentration[[i, t]]));
                if samples.len() == 2 {
                    break;
                }
            }
        }
        let Some(&(t1, c1)) = samples.first() else {
            return (LeadingAreaStatus::NotApplicable, None);
        };
        if t1 <= 0.0 {
            return (LeadingAreaStatus::NotApplicable, None);
        }
        if policy.iv_bolus_c0 == IvBolusC0Policy::BackExtrapolate {
            if let Some(&(t2, c2)) = samples.get(1) {
                if t2 > t1 && c2 > 0.0 && c1 > c2 && c1.is_finite() {
                    let slope = (c1.ln() - c2.ln()) / (t2 - t1);
                    return (
                        LeadingAreaStatus::BackExtrapolated,
                        Some((c1 * (slope * t1).exp(), t1, c1)),
                    );
                }
            }
        }
        (LeadingAreaStatus::Missing, None)
    }

    /// Per-profile IV-bolus leading-area outcome (see [`Self::leading_segment`]).
    pub fn leading_area_status(
        &self,
        batch: &BatchInput,
        policy: &IntegrationPolicy,
    ) -> Vec<LeadingAreaStatus> {
        (0..batch.concentration.nrows())
            .map(|i| Self::leading_segment(batch, i, policy).0)
            .collect()
    }

    fn compute_exposure_metrics_impl(
        &self,
        batch: &BatchInput,
        policy: &IntegrationPolicy,
    ) -> Vec<ExposureMetrics> {
        let bridge_missing = policy.bridge_missing;
        let aumc_linear_rule = policy.aumc_linear_rule;
        let (n_profiles, n_time) = batch.concentration.dim();
        let mut results = Vec::with_capacity(n_profiles);

        for i in 0..n_profiles {
            let mut cmax: Option<f64> = None;
            let mut tmax: Option<f64> = None;
            let mut cmin: Option<f64> = None;
            let mut tmin: Option<f64> = None;
            let mut clast: Option<f64> = None;
            let mut tlast: Option<f64> = None;
            let (mut auc_lin, mut aumc_lin, mut auc_hyb, mut aumc_hyb) = (0.0, 0.0, 0.0, 0.0);
            let (mut auc_log, mut aumc_log) = (0.0, 0.0);
            let mut has_segment = false;
            let mut previous: Option<(f64, f64)> = None;

            for t in 0..n_time {
                let usable = batch.observed[[i, t]]
                    && !batch.structural[[i, t]]
                    && !batch.blq[[i, t]]
                    && !batch.missing[[i, t]]
                    && !batch.excluded[[i, t]];
                if !usable {
                    if batch.structural[[i, t]]
                        || (!bridge_missing && (batch.excluded[[i, t]] || batch.missing[[i, t]]))
                    {
                        previous = None;
                    }
                    continue;
                }
                let time = batch.actual_time[[i, t]];
                let conc = batch.concentration[[i, t]];

                if cmax.map(|c| conc > c).unwrap_or(true) {
                    cmax = Some(conc);
                    tmax = Some(time);
                }
                if cmin.map(|c| conc < c).unwrap_or(true) {
                    cmin = Some(conc);
                    tmin = Some(time);
                }
                clast = Some(conc);
                tlast = Some(time);

                if let Some((prev_time, prev_conc)) = previous {
                    let (e_lin, m_lin) = segment_exposure_and_moment(
                        prev_time,
                        prev_conc,
                        time,
                        conc,
                        IntegrationMethod::Linear,
                        aumc_linear_rule,
                    );
                    let (e_hyb, m_hyb) = segment_exposure_and_moment(
                        prev_time,
                        prev_conc,
                        time,
                        conc,
                        IntegrationMethod::LinearUpLogDown,
                        aumc_linear_rule,
                    );
                    let (e_log, m_log) = segment_exposure_and_moment(
                        prev_time,
                        prev_conc,
                        time,
                        conc,
                        IntegrationMethod::LogDown,
                        aumc_linear_rule,
                    );
                    auc_lin += e_lin;
                    aumc_lin += m_lin;
                    auc_hyb += e_hyb;
                    aumc_hyb += m_hyb;
                    auc_log += e_log;
                    aumc_log += m_log;
                    has_segment = true;
                }
                previous = Some((time, conc));
            }

            // IV-bolus leading segment (dose time -> first sample); added only where the
            // profile has an AUC at all.
            if has_segment {
                if let (_, Some((lead_c0, lead_t1, lead_c1))) =
                    Self::leading_segment(batch, i, policy)
                {
                    let add = |method, auc: &mut f64, aumc: &mut f64| {
                        let (e, m) = segment_exposure_and_moment(
                            0.0,
                            lead_c0,
                            lead_t1,
                            lead_c1,
                            method,
                            aumc_linear_rule,
                        );
                        *auc += e;
                        *aumc += m;
                    };
                    add(IntegrationMethod::Linear, &mut auc_lin, &mut aumc_lin);
                    add(
                        IntegrationMethod::LinearUpLogDown,
                        &mut auc_hyb,
                        &mut aumc_hyb,
                    );
                    add(IntegrationMethod::LogDown, &mut auc_log, &mut aumc_log);
                }
            }

            results.push(ExposureMetrics {
                cmax,
                tmax,
                cmin,
                tmin,
                clast,
                tlast,
                auc_last_linear: has_segment.then_some(auc_lin),
                aumc_last_linear: has_segment.then_some(aumc_lin),
                auc_last_hybrid: has_segment.then_some(auc_hyb),
                aumc_last_hybrid: has_segment.then_some(aumc_hyb),
                auc_last_log: has_segment.then_some(auc_log),
                aumc_last_log: has_segment.then_some(aumc_log),
            });
        }
        results
    }

    /// Partial AUC from the profile origin to each requested upper boundary
    /// (`upper_bounds`, `[profile, query]`), by a plain per-profile-per-query linear
    /// scan over usable points (spec §5.6) — the naive baseline
    /// `opnca-tensor-engine::exposure::partial_auc_naive`/`partial_auc_reuse` are
    /// checked against. Same `L=0`-only, linear-boundary-interpolation scope decision
    /// as the tensor engine (see `opnca-tensor-engine::exposure`'s module doc).
    pub fn compute_partial_auc(
        &self,
        batch: &BatchInput,
        upper_bounds: &Array2<f64>,
        method: IntegrationMethod,
    ) -> Array2<f64> {
        self.compute_partial_auc_impl(batch, upper_bounds, method, true)
    }

    pub fn compute_partial_auc_with_policy(
        &self,
        batch: &BatchInput,
        upper_bounds: &Array2<f64>,
        policy: &IntegrationPolicy,
    ) -> Array2<f64> {
        self.compute_partial_auc_impl(batch, upper_bounds, policy.method, policy.bridge_missing)
    }

    fn compute_partial_auc_impl(
        &self,
        batch: &BatchInput,
        upper_bounds: &Array2<f64>,
        method: IntegrationMethod,
        bridge_missing: bool,
    ) -> Array2<f64> {
        let (n_profiles, n_time) = batch.concentration.dim();
        let (_, k) = upper_bounds.dim();
        let mut out = Array2::<f64>::zeros((n_profiles, k));

        for i in 0..n_profiles {
            let mut runs: Vec<Vec<(f64, f64)>> = vec![Vec::new()];
            for t in 0..n_time {
                let usable = batch.observed[[i, t]]
                    && !batch.structural[[i, t]]
                    && !batch.blq[[i, t]]
                    && !batch.missing[[i, t]]
                    && !batch.excluded[[i, t]];
                if usable {
                    runs.last_mut()
                        .expect("one run")
                        .push((batch.actual_time[[i, t]], batch.concentration[[i, t]]));
                } else if (batch.structural[[i, t]]
                    || (!bridge_missing && (batch.excluded[[i, t]] || batch.missing[[i, t]])))
                    && !runs.last().expect("one run").is_empty()
                {
                    runs.push(Vec::new());
                }
            }

            for kk in 0..k {
                let boundary = upper_bounds[[i, kk]];
                let mut auc = 0.0;
                for w in runs.iter().flat_map(|run| run.windows(2)) {
                    let (t0, c0) = w[0];
                    let (t1, c1) = w[1];
                    if boundary <= t0 {
                        break;
                    }
                    if boundary >= t1 {
                        let (e, _m) = segment_exposure_and_moment(
                            t0,
                            c0,
                            t1,
                            c1,
                            method,
                            AumcLinearRule::default(),
                        );
                        auc += e;
                    } else {
                        // Boundary interpolation always uses a linear fraction,
                        // regardless of `method` — documented simplification shared
                        // with the tensor engine's `partial_auc_from_cumulative`.
                        let frac = (boundary - t0) / (t1 - t0);
                        let c_boundary = c0 + (c1 - c0) * frac;
                        auc += (boundary - t0) * (c0 + c_boundary) / 2.0;
                        break;
                    }
                }
                out[[i, kk]] = auc;
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;
    use opnca_types::{AxisLayout, BatchMetadata, ProfileId, Route, UnitSpecification};

    use crate::ReferenceTerminalMode;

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

    #[test]
    fn exposure_metrics_recover_known_extrema_and_linear_auc() {
        let b = batch(&[0.0, 1.0, 2.0, 3.0], &[1.0, 5.0, 2.0, 4.0]);
        let engine = ReferenceEngine::new(ReferenceTerminalMode::RefitEachSuffix);
        let out = engine.compute_exposure_metrics(&b);
        let m = out[0];
        assert_eq!(m.cmax, Some(5.0));
        assert_eq!(m.tmax, Some(1.0));
        assert_eq!(m.cmin, Some(1.0));
        assert_eq!(m.tmin, Some(0.0));
        assert_eq!(m.clast, Some(4.0));
        assert_eq!(m.tlast, Some(3.0));
        assert!((m.auc_last_linear.unwrap() - 9.5).abs() < 1e-9);
    }

    #[test]
    fn log_down_recovers_exact_monoexponential_auc() {
        let lambda = 0.25_f64;
        let c0 = 100.0_f64;
        let times = [0.0, 1.0, 2.0, 3.0];
        let concentrations: Vec<f64> = times.iter().map(|&t| c0 * (-lambda * t).exp()).collect();
        let b = batch(&times, &concentrations);
        let mut sum = 0.0;
        for w in [(0usize, 1usize), (1, 2), (2, 3)] {
            let (e, _m) = segment_exposure_and_moment(
                b.actual_time[[0, w.0]],
                b.concentration[[0, w.0]],
                b.actual_time[[0, w.1]],
                b.concentration[[0, w.1]],
                IntegrationMethod::LogDown,
                AumcLinearRule::default(),
            );
            sum += e;
        }
        let c_last = concentrations[3];
        let expected = (c0 - c_last) / lambda;
        assert!((sum - expected).abs() < 1e-9);
    }

    #[test]
    fn partial_auc_at_last_time_matches_full_linear_auc() {
        let b = batch(&[0.0, 1.0, 2.0, 3.0], &[1.0, 5.0, 2.0, 4.0]);
        let engine = ReferenceEngine::new(ReferenceTerminalMode::RefitEachSuffix);
        let bounds = array![[3.0]];
        let partial = engine.compute_partial_auc(&b, &bounds, IntegrationMethod::Linear);
        let full = engine.compute_exposure_metrics(&b)[0]
            .auc_last_linear
            .unwrap();
        assert!((partial[[0, 0]] - full).abs() < 1e-9);
    }
}
