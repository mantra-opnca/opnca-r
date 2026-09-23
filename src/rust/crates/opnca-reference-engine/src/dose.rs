//! The reference engine's own ordinary per-profile loop over Phase 5's dose/route,
//! steady-state, and urine surface (spec §6.4-§6.7). Independently written from
//! `opnca-tensor-engine::dose` per CLAUDE.md's non-negotiable constraint — this module
//! walks each profile with a plain `for` loop rather than composing batch primitives,
//! including for the urine-completeness check (a direct `all(...)` over that profile's
//! collection intervals, where the tensor engine instead reduces an "incomplete" count
//! to zero via `masked_sum_time`).
//!
//! Scope decisions mirror `opnca-tensor-engine::dose`'s module doc exactly (same
//! `interval_bounds`-as-tau reading, same single-dosing-interval-per-profile
//! assumption for Cmax,ss/Cmin,ss, same `first_dose_profile_index` join requirement
//! for the accumulation ratio, same AUC_last-as-`AUC_plasma,matched` renal-clearance
//! simplification, same `RoutePolicy.require_identifiable_systemic_volume` reading as
//! an opt-out switch rather than a relaxation of route identifiability) — see that
//! module for the full rationale; not repeated here.

use ndarray::Array2;
use opnca_policy::{IntegrationMethod, IntegrationPolicy, RoutePolicy, TerminalSelectionPolicy};
use opnca_types::{BatchInput, Route};

use crate::ReferenceEngine;

/// Clearance/volume/residence result for one profile (spec §6.4). `None` fields are
/// not identifiable for this profile's route (or its terminal slope was not
/// selected).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct DoseResult {
    pub mrt_inf: Option<f64>,
    pub cl: Option<f64>,
    pub vz: Option<f64>,
    pub cl_over_f: Option<f64>,
    pub vz_over_f: Option<f64>,
    pub mrt_system: Option<f64>,
    pub vss: Option<f64>,
}

/// Steady-state result for one profile (spec §6.5).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct SteadyStateResult {
    pub auc_tau: Option<f64>,
    pub cmax_ss: Option<f64>,
    pub cmin_ss: Option<f64>,
    pub cavg_ss: Option<f64>,
    pub fluctuation_pct: Option<f64>,
    pub swing_pct: Option<f64>,
    pub peak_trough_ratio: Option<f64>,
    pub racc_auc: Option<f64>,
}

/// Urine result for one profile (spec §6.6).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct UrineResult {
    pub amount_excreted: Option<f64>,
    pub fraction_excreted: Option<f64>,
    pub renal_clearance: Option<f64>,
}

/// Dose-normalized result for one profile (spec §6.7).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct DoseNormalizedResult {
    pub cmax_dose_normalized: Option<f64>,
    pub auc_last_dose_normalized: Option<f64>,
}

impl ReferenceEngine {
    /// Compute [`DoseResult`] for every profile, one profile at a time (spec §6.4).
    pub fn compute_dose_metrics(
        &self,
        batch: &BatchInput,
        integration: &IntegrationPolicy,
        terminal: &TerminalSelectionPolicy,
        route_policy: &RoutePolicy,
    ) -> Vec<DoseResult> {
        let terminal_out = self.compute_terminal(batch, integration, terminal);
        self.compute_dose_metrics_from_terminal(batch, &terminal_out, route_policy)
    }

    /// Compute clearance and distribution metrics from an already-evaluated terminal batch,
    /// avoiding redundant recomputation of terminal slopes and exposure panels (spec §6.4).
    pub fn compute_dose_metrics_from_terminal(
        &self,
        batch: &BatchInput,
        terminal_out: &[Option<crate::TerminalResult>],
        route_policy: &RoutePolicy,
    ) -> Vec<DoseResult> {
        let n = batch.concentration.dim().0;
        let mut out = Vec::with_capacity(n);

        for (i, t) in terminal_out.iter().enumerate() {
            let route = batch.metadata.route[i];
            let dose = batch.metadata.dose[[i, 0]];
            let mut result = DoseResult::default();

            let Some(t) = t else {
                out.push(result);
                continue;
            };

            let mrt_inf = if t.auc_inf_obs > 0.0 {
                Some(t.aumc_inf_obs / t.auc_inf_obs)
            } else {
                None
            };
            result.mrt_inf = mrt_inf;

            let is_iv = matches!(route, Route::IntravenousBolus | Route::IntravenousInfusion);
            let cl = if is_iv && dose > 0.0 && t.auc_inf_obs > 0.0 {
                Some(dose / t.auc_inf_obs)
            } else {
                None
            };
            result.cl = cl;
            result.vz = match (cl, t.lambda_z > 0.0) {
                (Some(c), true) => Some(c / t.lambda_z),
                _ => None,
            };

            let is_extravascular = matches!(route, Route::Extravascular);
            let cl_over_f = if is_extravascular && dose > 0.0 && t.auc_inf_obs > 0.0 {
                Some(dose / t.auc_inf_obs)
            } else {
                None
            };
            result.cl_over_f = cl_over_f;
            result.vz_over_f = match (cl_over_f, t.lambda_z > 0.0) {
                (Some(c), true) => Some(c / t.lambda_z),
                _ => None,
            };

            let (mrt_system, duration_known) = match (route, mrt_inf) {
                (Route::IntravenousBolus, Some(m)) => (Some(m), true),
                (Route::IntravenousInfusion, Some(m)) => match batch.metadata.infusion_duration {
                    Some(ref duration)
                        if duration[[i, 0]].is_finite() && duration[[i, 0]] >= 0.0 =>
                    {
                        (Some(m - duration[[i, 0]] / 2.0), true)
                    }
                    _ => (None, false),
                },
                _ => (None, false),
            };
            result.mrt_system = mrt_system;

            let vss_identifiable = route_policy.require_identifiable_systemic_volume
                && cl.is_some()
                && (matches!(route, Route::IntravenousBolus) || duration_known);
            result.vss = if vss_identifiable {
                match (cl, mrt_system) {
                    (Some(c), Some(m)) => Some(c * m),
                    _ => None,
                }
            } else {
                None
            };

            out.push(result);
        }
        out
    }

    /// Compute [`SteadyStateResult`] for every profile, one profile at a time (spec
    /// §6.5). Each profile is assumed to already hold exactly one steady-state dosing
    /// interval's worth of data (see module doc).
    pub fn compute_steady_state_metrics(
        &self,
        batch: &BatchInput,
        integration: &IntegrationPolicy,
    ) -> Vec<SteadyStateResult> {
        let (n_profiles, n_time) = batch.concentration.dim();
        let mut out = Vec::with_capacity(n_profiles);
        let mut auc_tau_by_profile = vec![None; n_profiles];

        // `compute_partial_auc` is a whole-batch call (its own per-profile loop walks
        // `batch`'s full profile axis) — build one `[n_profiles, 1]` tau column and
        // call it once, rather than once per profile with a mismatched one-row array.
        // Profiles with no valid tau get a `0.0` placeholder bound here; their result
        // is discarded below regardless (`tau` is `None` for them).
        let tau_per_profile: Vec<Option<f64>> = (0..n_profiles)
            .map(|i| {
                batch
                    .metadata
                    .interval_bounds
                    .as_ref()
                    .map(|b| b[[i, 0]])
                    .filter(|&t| t.is_finite() && t > 0.0)
            })
            .collect();
        let bounds =
            Array2::from_shape_fn((n_profiles, 1), |(i, _)| tau_per_profile[i].unwrap_or(0.0));
        let auc_tau_all = self.compute_partial_auc(batch, &bounds, integration.method);

        for i in 0..n_profiles {
            let mut result = SteadyStateResult::default();
            let Some(tau) = tau_per_profile[i] else {
                out.push(result);
                continue;
            };

            let auc_tau = auc_tau_all[[i, 0]];
            let auc_tau = if auc_tau.is_finite() {
                Some(auc_tau)
            } else {
                None
            };
            result.auc_tau = auc_tau;
            auc_tau_by_profile[i] = auc_tau;

            let mut cmax_ss: Option<f64> = None;
            let mut cmin_ss: Option<f64> = None;
            for t in 0..n_time {
                let usable = batch.observed[[i, t]]
                    && !batch.structural[[i, t]]
                    && !batch.blq[[i, t]]
                    && !batch.missing[[i, t]]
                    && !batch.excluded[[i, t]];
                if !usable || batch.actual_time[[i, t]] > tau {
                    continue;
                }
                let conc = batch.concentration[[i, t]];
                if cmax_ss.map(|c| conc > c).unwrap_or(true) {
                    cmax_ss = Some(conc);
                }
                if cmin_ss.map(|c| conc < c).unwrap_or(true) {
                    cmin_ss = Some(conc);
                }
            }
            result.cmax_ss = cmax_ss;
            result.cmin_ss = cmin_ss;

            result.cavg_ss = auc_tau.map(|a| a / tau);
            result.fluctuation_pct = match (cmax_ss, cmin_ss, result.cavg_ss) {
                (Some(mx), Some(mn), Some(avg)) if avg != 0.0 => Some(100.0 * (mx - mn) / avg),
                _ => None,
            };
            result.swing_pct = match (cmax_ss, cmin_ss) {
                (Some(mx), Some(mn)) if mn > 0.0 => Some(100.0 * (mx - mn) / mn),
                _ => None,
            };
            result.peak_trough_ratio = match (cmax_ss, cmin_ss) {
                (Some(mx), Some(mn)) if mn > 0.0 => Some(mx / mn),
                _ => None,
            };

            out.push(result);
        }

        if let Some(join) = &batch.metadata.first_dose_profile_index {
            for i in 0..n_profiles {
                let Some(Some(j)) = join.get(i) else { continue };
                let j = *j;
                if j >= n_profiles {
                    continue;
                }
                if let (Some(ss), Some(first)) = (auc_tau_by_profile[i], auc_tau_by_profile[j]) {
                    if first > 0.0 {
                        out[i].racc_auc = Some(ss / first);
                    }
                }
            }
        }

        out
    }

    /// Compute [`UrineResult`] for every profile, one profile at a time (spec §6.6).
    pub fn compute_urine_metrics(
        &self,
        batch: &BatchInput,
        integration: &IntegrationPolicy,
    ) -> Vec<UrineResult> {
        let exposure = self.compute_exposure_metrics_with_policy(batch, integration);
        self.compute_urine_metrics_from_exposure(batch, &exposure, integration)
    }

    /// Compute urine metrics from an already-evaluated exposure batch, avoiding redundant
    /// exposure recomputation (spec §6.6).
    pub fn compute_urine_metrics_from_exposure(
        &self,
        batch: &BatchInput,
        exposure: &[crate::ExposureMetrics],
        integration: &IntegrationPolicy,
    ) -> Vec<UrineResult> {
        let n_profiles = batch.concentration.dim().0;
        let mut out = vec![UrineResult::default(); n_profiles];

        let Some(urine) = &batch.metadata.urine else {
            return out;
        };
        let n_intervals = urine.concentration.dim().1;

        for i in 0..n_profiles {
            let mut complete = true;
            let mut amount = 0.0;
            for u in 0..n_intervals {
                if !urine.volume_known[[i, u]] || !urine.interval_complete[[i, u]] {
                    complete = false;
                    break;
                }
                amount += urine.concentration[[i, u]] * urine.volume[[i, u]];
            }
            if !complete {
                continue;
            }

            out[i].amount_excreted = Some(amount);
            let dose = batch.metadata.dose[[i, 0]];
            if dose > 0.0 {
                out[i].fraction_excreted = Some(amount / dose);
            }
            let auc_last = match integration.method {
                IntegrationMethod::Linear => exposure[i].auc_last_linear,
                _ => exposure[i].auc_last_hybrid,
            };
            if let Some(auc_last) = auc_last {
                if auc_last > 0.0 {
                    out[i].renal_clearance = Some(amount / auc_last);
                }
            }
        }
        out
    }

    /// Compute [`DoseNormalizedResult`] for every profile, one profile at a time (spec
    /// §6.7).
    pub fn compute_dose_normalized_metrics(
        &self,
        batch: &BatchInput,
        integration: &IntegrationPolicy,
    ) -> Vec<DoseNormalizedResult> {
        let exposure = self.compute_exposure_metrics_with_policy(batch, integration);
        self.compute_dose_normalized_metrics_from_exposure(batch, &exposure, integration)
    }

    /// Compute dose-normalized metrics from an already-evaluated exposure batch (spec §6.7).
    pub fn compute_dose_normalized_metrics_from_exposure(
        &self,
        batch: &BatchInput,
        exposure: &[crate::ExposureMetrics],
        integration: &IntegrationPolicy,
    ) -> Vec<DoseNormalizedResult> {
        let n_profiles = batch.concentration.dim().0;
        let mut out = Vec::with_capacity(n_profiles);

        for (i, e) in exposure.iter().enumerate() {
            let dose = batch.metadata.dose[[i, 0]];
            let auc_last = match integration.method {
                IntegrationMethod::Linear => e.auc_last_linear,
                _ => e.auc_last_hybrid,
            };
            let mut result = DoseNormalizedResult::default();
            if dose > 0.0 {
                result.cmax_dose_normalized = e.cmax.map(|c| c / dose);
                result.auc_last_dose_normalized = auc_last.map(|a| a / dose);
            }
            out.push(result);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use opnca_policy::{CompatibilityMode, TerminalEstimator, TerminalSelectionPolicy};
    use opnca_types::{
        AxisLayout, BatchMetadata, ProfileId, UnitSpecification, UrineCollectionData,
    };

    use crate::ReferenceTerminalMode;

    fn batch(times: &[f64], concentrations: &[f64], route: Route, dose: f64) -> BatchInput {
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
                dose: Array2::from_elem((1, 1), dose),
                route: vec![route],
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

    fn integration_policy() -> IntegrationPolicy {
        IntegrationPolicy {
            method: IntegrationMethod::LogDown,
            bridge_missing: true,
            actual_time_required: true,
            aumc_linear_rule: opnca_policy::AumcLinearRule::default(),
        }
    }

    fn terminal_policy() -> TerminalSelectionPolicy {
        TerminalSelectionPolicy {
            min_points: 3,
            adjusted_r2_tolerance: 1e-4,
            exclude_tmax: false,
            require_positive_lambda: true,
            min_adjusted_r2: None,
            min_half_life_span: None,
            max_auc_extrapolated_pct: None,
            estimator: TerminalEstimator::Ols,
            compatibility: CompatibilityMode::Pknca,
        }
    }

    fn route_policy() -> RoutePolicy {
        RoutePolicy {
            require_identifiable_systemic_volume: true,
        }
    }

    #[test]
    fn iv_bolus_recovers_exact_cl_vz_and_vss_on_a_monoexponential_decline() {
        let lambda = 0.3_f64;
        let c0 = 50.0_f64;
        let dose = 200.0_f64;
        let times: Vec<f64> = (0..8).map(|i| i as f64).collect();
        let concentrations: Vec<f64> = times.iter().map(|&t| c0 * (-lambda * t).exp()).collect();
        let b = batch(&times, &concentrations, Route::IntravenousBolus, dose);

        let engine = ReferenceEngine::new(ReferenceTerminalMode::RefitEachSuffix);
        let out = engine.compute_dose_metrics(
            &b,
            &integration_policy(),
            &terminal_policy(),
            &route_policy(),
        );
        let r = out[0];

        let expected_auc_inf = c0 / lambda;
        let expected_mrt_inf = 1.0 / lambda;
        let expected_cl = dose / expected_auc_inf;
        let expected_vz = expected_cl / lambda;
        let expected_vss = expected_cl * expected_mrt_inf;

        assert!((r.mrt_inf.unwrap() - expected_mrt_inf).abs() < 1e-6);
        assert!((r.cl.unwrap() - expected_cl).abs() < 1e-6);
        assert!((r.vz.unwrap() - expected_vz).abs() < 1e-6);
        assert!((r.vss.unwrap() - expected_vss).abs() < 1e-6);
        assert!(r.cl_over_f.is_none());
    }

    #[test]
    fn extravascular_route_leaves_cl_and_vss_not_identifiable() {
        let lambda = 0.3_f64;
        let c0 = 50.0_f64;
        let times: Vec<f64> = (0..8).map(|i| i as f64).collect();
        let concentrations: Vec<f64> = times.iter().map(|&t| c0 * (-lambda * t).exp()).collect();
        let b = batch(&times, &concentrations, Route::Extravascular, 200.0);

        let engine = ReferenceEngine::new(ReferenceTerminalMode::RefitEachSuffix);
        let out = engine.compute_dose_metrics(
            &b,
            &integration_policy(),
            &terminal_policy(),
            &route_policy(),
        );
        let r = out[0];

        assert!(r.cl.is_none());
        assert!(r.vss.is_none());
        assert!(r.cl_over_f.is_some());
    }

    #[test]
    fn steady_state_metrics_recover_known_auctau_and_ratios() {
        let tau = 4.0_f64;
        let times = [0.0, tau * 0.5, tau, tau * 1.5, tau * 2.0];
        let concentrations = [2.0, 10.0, 4.0, 8.0, 3.0];
        let mut b = batch(&times, &concentrations, Route::Extravascular, 100.0);
        b.metadata.interval_bounds = Some(Array2::from_elem((1, 1), tau));

        let engine = ReferenceEngine::new(ReferenceTerminalMode::RefitEachSuffix);
        let linear = IntegrationPolicy {
            method: IntegrationMethod::Linear,
            bridge_missing: true,
            actual_time_required: true,
            aumc_linear_rule: opnca_policy::AumcLinearRule::default(),
        };
        let out = engine.compute_steady_state_metrics(&b, &linear);
        let r = out[0];

        assert!((r.auc_tau.unwrap() - 26.0).abs() < 1e-9);
        assert_eq!(r.cmax_ss, Some(10.0));
        assert_eq!(r.cmin_ss, Some(2.0));
        assert!((r.peak_trough_ratio.unwrap() - 5.0).abs() < 1e-9);
    }

    #[test]
    fn urine_metrics_are_not_identifiable_when_any_interval_is_incomplete() {
        let mut b = batch(
            &[0.0, 1.0, 2.0],
            &[10.0, 8.0, 6.0],
            Route::Extravascular,
            100.0,
        );
        b.metadata.urine = Some(UrineCollectionData {
            concentration: Array2::from_shape_vec((1, 2), vec![50.0, 20.0]).unwrap(),
            volume: Array2::from_shape_vec((1, 2), vec![2.0, 1.0]).unwrap(),
            volume_known: Array2::from_elem((1, 2), true),
            interval_complete: Array2::from_shape_vec((1, 2), vec![true, false]).unwrap(),
        });

        let engine = ReferenceEngine::new(ReferenceTerminalMode::RefitEachSuffix);
        let out = engine.compute_urine_metrics(&b, &integration_policy());
        assert!(out[0].amount_excreted.is_none());
    }

    #[test]
    fn dose_normalized_metrics_divide_cmax_and_auc_last_by_dose() {
        let b = batch(
            &[0.0, 1.0, 2.0],
            &[10.0, 8.0, 6.0],
            Route::Extravascular,
            50.0,
        );
        let engine = ReferenceEngine::new(ReferenceTerminalMode::RefitEachSuffix);
        let exposure = engine.compute_exposure_metrics(&b);
        let out = engine.compute_dose_normalized_metrics(&b, &integration_policy());

        let expected_cmax = exposure[0].cmax.unwrap() / 50.0;
        assert!((out[0].cmax_dose_normalized.unwrap() - expected_cmax).abs() < 1e-9);
    }
}
