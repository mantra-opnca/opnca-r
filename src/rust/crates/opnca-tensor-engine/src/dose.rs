//! Phase 5's dose/route, steady-state, and urine surface (spec §6.4-§6.7, §11.4-§11.5),
//! built entirely from already-existing whole-batch primitives plus
//! [`crate::terminal`]/[`crate::exposure`]'s own batch outputs — still no
//! `for profile in ...` loop as the execution unit (spec §10.1). The handful of raw
//! `for i in 0..n_profiles` loops below only ever iterate the length-`N` *metadata*
//! side arrays (`Vec<Route>`, the first-dose join array) that spec §11.2 itself models
//! as plain Rust values rather than tensors — the same bounded-bookkeeping shape as
//! `opnca-tensor-engine::terminal`'s own index loops, never a per-profile NCA
//! computation.
//!
//! # Identifiability, not silent omission (spec §6.4, §6.6, Phase 5 gate)
//!
//! Per spec §6.4: "the engine must not present an identifiable systemic Vss unless the
//! route-specific assumptions support it." Rather than a `for profile { ... }`
//! per-profile identifiability check, every route- or completeness-gated metric here
//! carries a companion `Array2<bool>` *_identifiable mask, computed the same
//! whole-batch way as every value tensor — matching spec §11.11's "quality masks
//! should be computed in batch ... gathered or expanded into output records only at
//! the presentation boundary." A value is `NaN` wherever its identifiable mask is
//! `false`; the mask itself is what a Phase 6 presentation layer would gather into
//! `QualityFlag::RouteMetricNotIdentifiable` / `QualityFlag::UrineCollectionIncomplete`
//! (spec §11.11) — that gathering step is not implemented yet (still Phase 6 scope),
//! only the batch-computed mask that would drive it.
//!
//! # Scope decisions
//!
//! - `BatchMetadata.interval_bounds` (`[profile, 1]`) is read as each profile's own
//!   dosing-interval duration `tau`, measured from that profile's own time origin —
//!   reused directly as `AUC_tau`'s upper bound via the existing
//!   `partial_auc_reuse` machinery (spec §5.6). A profile with no finite positive
//!   `tau` has no identifiable steady-state metrics at all.
//! - `C_max,ss`/`C_min,ss` are the observed extrema within `[0, tau]` on this same
//!   profile — i.e. each profile is assumed to already be one steady-state dosing
//!   interval's worth of data, not a whole multi-dose profile the engine must itself
//!   segment into intervals. Segmenting a longer multi-dose profile into per-interval
//!   occasions is deferred (later-phase surface).
//! - `R_acc,AUC` requires `BatchMetadata.first_dose_profile_index`, an explicit
//!   per-profile join to the matching first-dose occasion (spec §6.5's ban on assuming
//!   row order carries this meaning). Without it, `R_acc,AUC` is simply not
//!   identifiable for any profile.
//! - Renal clearance uses `AUC_last` (plasma) as `AUC_plasma,matched` (spec §6.6) —
//!   matching the urine collection window to an arbitrary plasma partial-AUC interval
//!   is deferred; this only supports the common case where the urine collection spans
//!   the whole observed plasma profile.
//! - `RoutePolicy.require_identifiable_systemic_volume` gates whether `Vss` is ever
//!   computed at all (an opt-out switch), not whether route identifiability itself is
//!   enforced — spec §6.4's rule that extravascular dosing can never yield an
//!   identifiable systemic `Vss` is unconditional and always enforced regardless of
//!   this flag.
//! - Cross-analyte parent/metabolite ratios and period-to-period exposure ratios (spec
//!   §6.7) need an analyte/period join axis that the dense `[profile, time]`
//!   representation (spec §3.1) doesn't yet materialize — deferred, not attempted
//!   here. Dose-normalized Cmax/AUC (spec §6.7), needing no join at all, are
//!   implemented.

use ndarray::{Array1, Array2, Zip};
use opnca_backend_api::FusedNcaKernels;
use opnca_policy::{IntegrationPolicy, RoutePolicy, TerminalSelectionPolicy};
use opnca_types::{BatchInput, Route};

use crate::TensorEngine;

/// Clearance/volume/residence metrics for every profile (spec §6.4). Exactly one of
/// `cl`/`cl_over_f` (and correspondingly `vz`/`vz_over_f`) can be identifiable for a
/// given profile, decided by `BatchMetadata.route`; `mrt_inf` is route-independent.
#[derive(Debug, Clone)]
pub struct DoseMetricsBatch {
    pub mrt_inf: Array2<f64>,
    pub cl: Array2<f64>,
    pub cl_identifiable: Array2<bool>,
    pub vz: Array2<f64>,
    pub vz_identifiable: Array2<bool>,
    pub cl_over_f: Array2<f64>,
    pub cl_over_f_identifiable: Array2<bool>,
    pub vz_over_f: Array2<f64>,
    pub vz_over_f_identifiable: Array2<bool>,
    /// Input-duration-corrected residence time (spec §6.4): equals `mrt_inf` for an
    /// IV bolus, `mrt_inf - infusion_duration / 2` for an IV infusion with known
    /// duration, `NaN` otherwise.
    pub mrt_system: Array2<f64>,
    pub vss: Array2<f64>,
    pub vss_identifiable: Array2<bool>,
}

/// Steady-state/multiple-dose metrics for every profile (spec §6.5).
#[derive(Debug, Clone)]
pub struct SteadyStateMetricsBatch {
    pub auc_tau: Array2<f64>,
    pub auc_tau_identifiable: Array2<bool>,
    pub cmax_ss: Array2<f64>,
    pub cmin_ss: Array2<f64>,
    pub cavg_ss: Array2<f64>,
    pub fluctuation_pct: Array2<f64>,
    pub swing_pct: Array2<f64>,
    pub peak_trough_ratio: Array2<f64>,
    pub racc_auc: Array2<f64>,
    pub racc_auc_identifiable: Array2<bool>,
}

/// Urinary recovery/renal-clearance metrics for every profile (spec §6.6).
#[derive(Debug, Clone)]
pub struct UrineMetricsBatch {
    pub amount_excreted: Array2<f64>,
    pub amount_excreted_identifiable: Array2<bool>,
    pub fraction_excreted: Array2<f64>,
    pub renal_clearance: Array2<f64>,
}

/// Dose-normalized outputs (spec §6.7).
#[derive(Debug, Clone)]
pub struct DoseNormalizedMetricsBatch {
    pub cmax_dose_normalized: Array2<f64>,
    pub auc_last_dose_normalized: Array2<f64>,
}

impl<B> TensorEngine<B>
where
    B: FusedNcaKernels<
        FloatTensor = Array2<f64>,
        BoolTensor = Array2<bool>,
        IndexTensor = Array2<i64>,
    >,
{
    /// Compute CL/Vz (IV) or CL/F, Vz/F (extravascular), MRT∞, and MRT/Vss (with the
    /// infusion-duration correction) for every profile at once (spec §6.4). Builds on
    /// [`Self::compute_terminal_metrics`]'s AUC∞/AUMC∞/lambda_z.
    pub fn compute_dose_metrics(
        &self,
        batch: &BatchInput,
        integration: &IntegrationPolicy,
        terminal: &TerminalSelectionPolicy,
        route_policy: &RoutePolicy,
    ) -> Result<DoseMetricsBatch, B::Error> {
        let terminal_out = self.compute_terminal_metrics(batch, integration, terminal)?;
        self.compute_dose_metrics_from_terminal(batch, &terminal_out, route_policy)
    }

    /// Compute clearance and distribution metrics from an already-evaluated terminal batch,
    /// avoiding redundant recomputation of terminal slopes and exposure panels (spec §6.4).
    pub fn compute_dose_metrics_from_terminal(
        &self,
        batch: &BatchInput,
        terminal_out: &crate::TerminalMetricsBatch,
        route_policy: &RoutePolicy,
    ) -> Result<DoseMetricsBatch, B::Error> {
        let n = batch.concentration.dim().0;

        let (is_iv_bolus, is_iv_infusion, is_extravascular) = route_masks(batch);
        let is_iv = Zip::from(&is_iv_bolus)
            .and(&is_iv_infusion)
            .map_collect(|&b, &inf| b || inf);

        let mrt_inf = Zip::from(&terminal_out.auc_inf_obs)
            .and(&terminal_out.aumc_inf_obs)
            .and(&terminal_out.selected)
            .map_collect(|&a, &m, &s| if s && a > 0.0 { m / a } else { f64::NAN });

        let cl_identifiable = Zip::from(&terminal_out.selected)
            .and(&is_iv)
            .map_collect(|&s, &iv| s && iv);
        let cl = masked_ratio(
            &batch.metadata.dose,
            &terminal_out.auc_inf_obs,
            &cl_identifiable,
        );
        let vz_identifiable = cl_identifiable.clone();
        let vz = Zip::from(&cl)
            .and(&terminal_out.lambda_z)
            .and(&vz_identifiable)
            .map_collect(|&c, &l, &id| if id && l > 0.0 { c / l } else { f64::NAN });

        let cl_over_f_identifiable = Zip::from(&terminal_out.selected)
            .and(&is_extravascular)
            .map_collect(|&s, &ev| s && ev);
        let cl_over_f = masked_ratio(
            &batch.metadata.dose,
            &terminal_out.auc_inf_obs,
            &cl_over_f_identifiable,
        );
        let vz_over_f_identifiable = cl_over_f_identifiable.clone();
        let vz_over_f = Zip::from(&cl_over_f)
            .and(&terminal_out.lambda_z)
            .and(&vz_over_f_identifiable)
            .map_collect(|&c, &l, &id| if id && l > 0.0 { c / l } else { f64::NAN });

        let duration_known = infusion_duration_known(batch, &is_iv_infusion);
        let mrt_system = Zip::from(&mrt_inf)
            .and(&is_iv_bolus)
            .and(&is_iv_infusion)
            .and(&duration_known)
            .and(&half_infusion_duration(batch, n))
            .map_collect(|&m, &bolus, &infusion, &known, &half| {
                if bolus {
                    m
                } else if infusion && known {
                    m - half
                } else {
                    f64::NAN
                }
            });

        let vss_identifiable = Zip::from(&cl_identifiable)
            .and(&is_iv_bolus)
            .and(&is_iv_infusion)
            .and(&duration_known)
            .map_collect(|&cl_id, &bolus, &infusion, &known| {
                route_policy.require_identifiable_systemic_volume
                    && cl_id
                    && (bolus || (infusion && known))
            });
        let vss = Zip::from(&cl)
            .and(&mrt_system)
            .and(&vss_identifiable)
            .map_collect(|&c, &m, &id| if id { c * m } else { f64::NAN });

        Ok(DoseMetricsBatch {
            mrt_inf,
            cl,
            cl_identifiable,
            vz,
            vz_identifiable,
            cl_over_f,
            cl_over_f_identifiable,
            vz_over_f,
            vz_over_f_identifiable,
            mrt_system,
            vss,
            vss_identifiable,
        })
    }

    /// Compute AUCtau, steady-state extrema/average, fluctuation/swing/peak-trough
    /// ratio, and the accumulation ratio for every profile at once (spec §6.5).
    pub fn compute_steady_state_metrics(
        &self,
        batch: &BatchInput,
        integration: &IntegrationPolicy,
    ) -> Result<SteadyStateMetricsBatch, B::Error> {
        let usable = crate::usable_mask(batch);
        let (n, t) = batch.concentration.dim();

        let tau = match &batch.metadata.interval_bounds {
            Some(tau) => tau.clone(),
            None => Array2::from_elem((n, 1), f64::NAN),
        };
        let tau_identifiable = tau.map(|&x| x.is_finite() && x > 0.0);

        let auc_tau_raw = self.partial_auc_reuse(batch, &tau, integration)?;
        let auc_tau = Zip::from(&auc_tau_raw)
            .and(&tau_identifiable)
            .map_collect(|&a, &id| if id { a } else { f64::NAN });

        let tau_b = self.backend.broadcast_over_time(&tau, t)?;
        let window = Zip::from(&usable)
            .and(&batch.actual_time)
            .and(&tau_b)
            .map_collect(|&u, &time, &tb| u && tb.is_finite() && time <= tb);

        let cmax_index = self
            .backend
            .masked_argmax_time(&batch.concentration, &window)?;
        let cmax_ss = self
            .backend
            .gather_time(&batch.concentration, &cmax_index)?;
        let neg_conc = batch.concentration.map(|&c| -c);
        let cmin_index = self.backend.masked_argmax_time(&neg_conc, &window)?;
        let cmin_ss = self
            .backend
            .gather_time(&batch.concentration, &cmin_index)?;

        let cavg_ss =
            Zip::from(&auc_tau)
                .and(&tau)
                .map_collect(|&a, &tv| if tv > 0.0 { a / tv } else { f64::NAN });
        let fluctuation_pct =
            Zip::from(&cmax_ss)
                .and(&cmin_ss)
                .and(&cavg_ss)
                .map_collect(|&mx, &mn, &avg| {
                    if mx.is_finite() && mn.is_finite() && avg.is_finite() && avg != 0.0 {
                        100.0 * (mx - mn) / avg
                    } else {
                        f64::NAN
                    }
                });
        let swing_pct = Zip::from(&cmax_ss).and(&cmin_ss).map_collect(|&mx, &mn| {
            if mx.is_finite() && mn.is_finite() && mn > 0.0 {
                100.0 * (mx - mn) / mn
            } else {
                f64::NAN
            }
        });
        let peak_trough_ratio = Zip::from(&cmax_ss).and(&cmin_ss).map_collect(|&mx, &mn| {
            if mx.is_finite() && mn.is_finite() && mn > 0.0 {
                mx / mn
            } else {
                f64::NAN
            }
        });

        let (racc_auc, racc_auc_identifiable) =
            accumulation_ratio(batch, &auc_tau, &tau_identifiable);

        Ok(SteadyStateMetricsBatch {
            auc_tau,
            auc_tau_identifiable: tau_identifiable,
            cmax_ss,
            cmin_ss,
            cavg_ss,
            fluctuation_pct,
            swing_pct,
            peak_trough_ratio,
            racc_auc,
            racc_auc_identifiable,
        })
    }

    /// Compute amount excreted, fraction excreted, and renal clearance for every
    /// profile at once (spec §6.6), entirely from [`opnca_backend_api::TensorNcaBackend::masked_sum_time`]
    /// reductions over the urine-interval axis `U` — no per-profile loop, including for
    /// the "every collection interval complete" completeness check.
    pub fn compute_urine_metrics(
        &self,
        batch: &BatchInput,
        integration: &IntegrationPolicy,
    ) -> Result<UrineMetricsBatch, B::Error> {
        let exposure = self.compute_exposure_metrics(batch, integration)?;
        self.compute_urine_metrics_from_exposure(batch, &exposure, integration)
    }

    /// Compute urine metrics from an already-evaluated exposure batch, avoiding redundant
    /// exposure recomputation (spec §6.6).
    pub fn compute_urine_metrics_from_exposure(
        &self,
        batch: &BatchInput,
        exposure: &crate::ExposureMetricsBatch,
        integration: &IntegrationPolicy,
    ) -> Result<UrineMetricsBatch, B::Error> {
        let n = batch.concentration.dim().0;
        let Some(urine) = &batch.metadata.urine else {
            return Ok(UrineMetricsBatch {
                amount_excreted: Array2::from_elem((n, 1), f64::NAN),
                amount_excreted_identifiable: Array2::from_elem((n, 1), false),
                fraction_excreted: Array2::from_elem((n, 1), f64::NAN),
                renal_clearance: Array2::from_elem((n, 1), f64::NAN),
            });
        };

        let all_true = Array2::from_elem(urine.concentration.dim(), true);
        let incomplete_flag = Zip::from(&urine.volume_known)
            .and(&urine.interval_complete)
            .map_collect(|&known, &complete| if known && complete { 0.0 } else { 1.0 });
        let incomplete_count = self.backend.masked_sum_time(&incomplete_flag, &all_true)?;
        let identifiable = incomplete_count.map(|&c| c == 0.0);

        let delta = Zip::from(&urine.concentration)
            .and(&urine.volume)
            .map_collect(|&c, &v| c * v);
        let amount_raw = self.backend.masked_sum_time(&delta, &all_true)?;
        let amount_excreted = Zip::from(&amount_raw)
            .and(&identifiable)
            .map_collect(|&a, &id| if id { a } else { f64::NAN });

        let fraction_excreted = masked_ratio(&amount_excreted, &batch.metadata.dose, &identifiable);

        let auc_basis = match integration.method {
            opnca_policy::IntegrationMethod::Linear => &exposure.auc_last_linear,
            _ => &exposure.auc_last_hybrid,
        };
        let renal_clearance = Zip::from(&amount_excreted)
            .and(auc_basis)
            .and(&identifiable)
            .map_collect(|&a, &auc, &id| if id && auc > 0.0 { a / auc } else { f64::NAN });

        Ok(UrineMetricsBatch {
            amount_excreted,
            amount_excreted_identifiable: identifiable,
            fraction_excreted,
            renal_clearance,
        })
    }

    /// Dose-normalized Cmax and AUC-last for every profile (spec §6.7).
    pub fn compute_dose_normalized_metrics(
        &self,
        batch: &BatchInput,
        integration: &IntegrationPolicy,
    ) -> Result<DoseNormalizedMetricsBatch, B::Error> {
        let exposure = self.compute_exposure_metrics(batch, integration)?;
        self.compute_dose_normalized_metrics_from_exposure(batch, &exposure, integration)
    }

    /// Dose-normalized Cmax and AUC-last from an already-computed exposure batch (spec §6.7).
    pub fn compute_dose_normalized_metrics_from_exposure(
        &self,
        batch: &BatchInput,
        exposure: &crate::ExposureMetricsBatch,
        integration: &IntegrationPolicy,
    ) -> Result<DoseNormalizedMetricsBatch, B::Error> {
        let auc_basis = match integration.method {
            opnca_policy::IntegrationMethod::Linear => &exposure.auc_last_linear,
            _ => &exposure.auc_last_hybrid,
        };
        let always_true = Array2::from_elem(batch.metadata.dose.dim(), true);
        let cmax_dose_normalized = masked_ratio(&exposure.cmax, &batch.metadata.dose, &always_true);
        let auc_last_dose_normalized = masked_ratio(auc_basis, &batch.metadata.dose, &always_true);
        Ok(DoseNormalizedMetricsBatch {
            cmax_dose_normalized,
            auc_last_dose_normalized,
        })
    }
}

/// `numerator / denominator` where `identifiable` is true and `denominator > 0`,
/// `NaN` elsewhere.
fn masked_ratio(
    numerator: &Array2<f64>,
    denominator: &Array2<f64>,
    identifiable: &Array2<bool>,
) -> Array2<f64> {
    Zip::from(numerator)
        .and(denominator)
        .and(identifiable)
        .map_collect(|&num, &den, &id| if id && den > 0.0 { num / den } else { f64::NAN })
}

/// `(is_iv_bolus, is_iv_infusion, is_extravascular)`, each `[profile, 1]`. Built from
/// `BatchMetadata.route` (a length-`N` `Vec<Route>`, not a tensor — spec §11.2), so
/// this is index bookkeeping over the profile axis, not a per-profile NCA computation.
fn route_masks(batch: &BatchInput) -> (Array2<bool>, Array2<bool>, Array2<bool>) {
    let n = batch.metadata.route.len();
    let mut bolus = Array2::from_elem((n, 1), false);
    let mut infusion = Array2::from_elem((n, 1), false);
    let mut extravascular = Array2::from_elem((n, 1), false);
    for (i, route) in batch.metadata.route.iter().enumerate() {
        match route {
            Route::IntravenousBolus => bolus[[i, 0]] = true,
            Route::IntravenousInfusion => infusion[[i, 0]] = true,
            Route::Extravascular => extravascular[[i, 0]] = true,
        }
    }
    (bolus, infusion, extravascular)
}

/// `true` at an IV-infusion profile with a finite, non-negative recorded infusion
/// duration; `false` everywhere else (including at non-infusion profiles, where the
/// duration correction does not apply).
fn infusion_duration_known(batch: &BatchInput, is_iv_infusion: &Array2<bool>) -> Array2<bool> {
    let n = is_iv_infusion.dim().0;
    match &batch.metadata.infusion_duration {
        Some(duration) => Zip::from(is_iv_infusion)
            .and(duration)
            .map_collect(|&inf, &d| inf && d.is_finite() && d >= 0.0),
        None => Array2::from_elem((n, 1), false),
    }
}

fn half_infusion_duration(batch: &BatchInput, n: usize) -> Array2<f64> {
    match &batch.metadata.infusion_duration {
        Some(duration) => duration.map(|&d| d / 2.0),
        None => Array2::from_elem((n, 1), f64::NAN),
    }
}

/// `R_acc,AUC = AUCtau,ss / AUCtau,first` (spec §6.5) via the explicit
/// `BatchMetadata.first_dose_profile_index` join — a bounded loop over the length-`N`
/// join array, the same "metadata, not a tensor" bookkeeping as [`route_masks`].
fn accumulation_ratio(
    batch: &BatchInput,
    auc_tau: &Array2<f64>,
    auc_tau_identifiable: &Array2<bool>,
) -> (Array2<f64>, Array2<bool>) {
    let n = batch.concentration.dim().0;
    let mut racc = Array1::from_elem(n, f64::NAN);
    let mut identifiable = Array1::from_elem(n, false);
    if let Some(join) = &batch.metadata.first_dose_profile_index {
        for i in 0..n {
            let Some(Some(j)) = join.get(i) else { continue };
            let j = *j;
            if j >= n || !auc_tau_identifiable[[i, 0]] || !auc_tau_identifiable[[j, 0]] {
                continue;
            }
            let first = auc_tau[[j, 0]];
            if first > 0.0 {
                racc[i] = auc_tau[[i, 0]] / first;
                identifiable[i] = true;
            }
        }
    }
    (
        racc.insert_axis(ndarray::Axis(1)),
        identifiable.insert_axis(ndarray::Axis(1)),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use opnca_backend_ndarray::NdarrayBackend;
    use opnca_policy::{CompatibilityMode, IntegrationMethod, TerminalEstimator};
    use opnca_types::{
        AxisLayout, BatchMetadata, ProfileId, UnitSpecification, UrineCollectionData,
    };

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

    fn linear_integration_policy() -> IntegrationPolicy {
        IntegrationPolicy {
            method: IntegrationMethod::Linear,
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

    fn monoexponential(lambda: f64, c0: f64) -> (Vec<f64>, Vec<f64>) {
        let times: Vec<f64> = (0..8).map(|i| i as f64).collect();
        let concentrations = times.iter().map(|&t| c0 * (-lambda * t).exp()).collect();
        (times, concentrations)
    }

    #[test]
    fn iv_bolus_recovers_exact_cl_vz_and_vss_on_a_monoexponential_decline() {
        let lambda = 0.3_f64;
        let c0 = 50.0_f64;
        let dose = 200.0_f64;
        let (times, concentrations) = monoexponential(lambda, c0);
        let b = batch(&times, &concentrations, Route::IntravenousBolus, dose);

        let engine = TensorEngine::new(NdarrayBackend);
        let out = engine
            .compute_dose_metrics(
                &b,
                &integration_policy(),
                &terminal_policy(),
                &route_policy(),
            )
            .unwrap();

        let expected_auc_inf = c0 / lambda;
        let expected_mrt_inf = 1.0 / lambda; // exact for a pure one-compartment IV bolus decline
        let expected_cl = dose / expected_auc_inf;
        let expected_vz = expected_cl / lambda;
        let expected_vss = expected_cl * expected_mrt_inf;

        assert!(out.cl_identifiable[[0, 0]]);
        assert!(out.vz_identifiable[[0, 0]]);
        assert!(out.vss_identifiable[[0, 0]]);
        assert!((out.mrt_inf[[0, 0]] - expected_mrt_inf).abs() < 1e-6);
        assert!((out.cl[[0, 0]] - expected_cl).abs() < 1e-6);
        assert!((out.vz[[0, 0]] - expected_vz).abs() < 1e-6);
        assert!((out.vss[[0, 0]] - expected_vss).abs() < 1e-6);
        assert!(!out.cl_over_f_identifiable[[0, 0]]);
        assert!(out.cl_over_f[[0, 0]].is_nan());
    }

    #[test]
    fn extravascular_route_leaves_cl_and_vss_not_identifiable_but_computes_cl_over_f() {
        let lambda = 0.3_f64;
        let c0 = 50.0_f64;
        let dose = 200.0_f64;
        let (times, concentrations) = monoexponential(lambda, c0);
        let b = batch(&times, &concentrations, Route::Extravascular, dose);

        let engine = TensorEngine::new(NdarrayBackend);
        let out = engine
            .compute_dose_metrics(
                &b,
                &integration_policy(),
                &terminal_policy(),
                &route_policy(),
            )
            .unwrap();

        assert!(!out.cl_identifiable[[0, 0]]);
        assert!(out.cl[[0, 0]].is_nan());
        assert!(!out.vss_identifiable[[0, 0]]);
        assert!(out.vss[[0, 0]].is_nan());

        let expected_auc_inf = c0 / lambda;
        let expected_cl_over_f = dose / expected_auc_inf;
        assert!(out.cl_over_f_identifiable[[0, 0]]);
        assert!((out.cl_over_f[[0, 0]] - expected_cl_over_f).abs() < 1e-6);
    }

    #[test]
    fn iv_infusion_applies_the_duration_correction_to_mrt_system_and_vss() {
        let lambda = 0.3_f64;
        let c0 = 50.0_f64;
        let dose = 200.0_f64;
        let duration = 2.0_f64;
        let (times, concentrations) = monoexponential(lambda, c0);
        let mut b = batch(&times, &concentrations, Route::IntravenousInfusion, dose);
        b.metadata.infusion_duration = Some(Array2::from_elem((1, 1), duration));

        let engine = TensorEngine::new(NdarrayBackend);
        let out = engine
            .compute_dose_metrics(
                &b,
                &integration_policy(),
                &terminal_policy(),
                &route_policy(),
            )
            .unwrap();

        let expected_mrt_inf = 1.0 / lambda;
        let expected_mrt_system = expected_mrt_inf - duration / 2.0;
        assert!((out.mrt_system[[0, 0]] - expected_mrt_system).abs() < 1e-6);
        assert!(out.vss_identifiable[[0, 0]]);
        assert!((out.vss[[0, 0]] - out.cl[[0, 0]] * expected_mrt_system).abs() < 1e-6);
        assert!(out.vss[[0, 0]] < out.cl[[0, 0]] * expected_mrt_inf);
    }

    #[test]
    fn route_policy_can_disable_vss_computation_even_for_iv() {
        let lambda = 0.3_f64;
        let c0 = 50.0_f64;
        let (times, concentrations) = monoexponential(lambda, c0);
        let b = batch(&times, &concentrations, Route::IntravenousBolus, 200.0);
        let mut policy = route_policy();
        policy.require_identifiable_systemic_volume = false;

        let engine = TensorEngine::new(NdarrayBackend);
        let out = engine
            .compute_dose_metrics(&b, &integration_policy(), &terminal_policy(), &policy)
            .unwrap();

        assert!(out.cl_identifiable[[0, 0]]); // CL is unaffected by this switch
        assert!(!out.vss_identifiable[[0, 0]]);
        assert!(out.vss[[0, 0]].is_nan());
    }

    fn linear_ramp_batch(tau: f64) -> BatchInput {
        // 0..tau..2*tau at 0.5*tau steps, a simple linear rise-then-fall so Cmax,ss and
        // Cmin,ss within [0, tau] are unambiguous.
        let times = [0.0, tau * 0.5, tau, tau * 1.5, tau * 2.0];
        let concentrations = [2.0, 10.0, 4.0, 8.0, 3.0];
        let mut b = batch(&times, &concentrations, Route::Extravascular, 100.0);
        b.metadata.interval_bounds = Some(Array2::from_elem((1, 1), tau));
        b
    }

    #[test]
    fn steady_state_metrics_recover_known_auctau_extrema_and_ratios() {
        let tau = 4.0_f64;
        let b = linear_ramp_batch(tau);
        let engine = TensorEngine::new(NdarrayBackend);
        let out = engine
            .compute_steady_state_metrics(&b, &linear_integration_policy())
            .unwrap();

        assert!(out.auc_tau_identifiable[[0, 0]]);
        // Trapezoids over [0,2][2,4] at (2,10) then (10,4): (2+10)/2*2 + (10+4)/2*2 = 12+14=26
        assert!((out.auc_tau[[0, 0]] - 26.0).abs() < 1e-9);
        assert_eq!(out.cmax_ss[[0, 0]], 10.0);
        assert_eq!(out.cmin_ss[[0, 0]], 2.0);
        let expected_cavg = 26.0 / tau;
        assert!((out.cavg_ss[[0, 0]] - expected_cavg).abs() < 1e-9);
        assert!((out.fluctuation_pct[[0, 0]] - 100.0 * (10.0 - 2.0) / expected_cavg).abs() < 1e-9);
        assert!((out.swing_pct[[0, 0]] - 100.0 * (10.0 - 2.0) / 2.0).abs() < 1e-9);
        assert!((out.peak_trough_ratio[[0, 0]] - 5.0).abs() < 1e-9);
    }

    #[test]
    fn accumulation_ratio_uses_the_explicit_first_dose_join() {
        let tau = 4.0_f64;
        let first = linear_ramp_batch(tau);
        let steady = linear_ramp_batch(tau);

        // Stack the two single-profile batches into one two-profile batch: row 0 is
        // the first-dose occasion, row 1 (with a scaled-up profile) is steady state.
        let mut concentration = Array2::<f64>::zeros((2, 5));
        let mut actual_time = Array2::<f64>::zeros((2, 5));
        concentration.row_mut(0).assign(&first.concentration.row(0));
        concentration
            .row_mut(1)
            .assign(&(&steady.concentration.row(0) * 2.0));
        actual_time.row_mut(0).assign(&first.actual_time.row(0));
        actual_time.row_mut(1).assign(&steady.actual_time.row(0));

        let mut b = batch(&[0.0], &[0.0], Route::Extravascular, 100.0);
        b.concentration = concentration;
        b.actual_time = actual_time;
        b.structural = Array2::from_elem((2, 5), false);
        b.observed = Array2::from_elem((2, 5), true);
        b.blq = Array2::from_elem((2, 5), false);
        b.missing = Array2::from_elem((2, 5), false);
        b.excluded = Array2::from_elem((2, 5), false);
        b.metadata.profile_ids = vec![ProfileId("first".into()), ProfileId("ss".into())];
        b.metadata.dose = Array2::from_elem((2, 1), 100.0);
        b.metadata.route = vec![Route::Extravascular, Route::Extravascular];
        b.metadata.interval_bounds = Some(Array2::from_elem((2, 1), tau));
        b.metadata.first_dose_profile_index = Some(vec![None, Some(0)]);

        let engine = TensorEngine::new(NdarrayBackend);
        let out = engine
            .compute_steady_state_metrics(&b, &linear_integration_policy())
            .unwrap();

        assert!(!out.racc_auc_identifiable[[0, 0]]);
        assert!(out.racc_auc_identifiable[[1, 0]]);
        // The steady-state row is exactly double the first-dose row, so AUCtau doubles
        // too (linear integration is homogeneous in concentration).
        assert!((out.racc_auc[[1, 0]] - 2.0).abs() < 1e-9);
    }

    fn urine_batch(complete: bool) -> BatchInput {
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
            interval_complete: Array2::from_shape_vec((1, 2), vec![true, complete]).unwrap(),
        });
        b
    }

    #[test]
    fn urine_metrics_compute_amount_fraction_and_renal_clearance_when_complete() {
        let b = urine_batch(true);
        let engine = TensorEngine::new(NdarrayBackend);
        let out = engine
            .compute_urine_metrics(&b, &integration_policy())
            .unwrap();

        assert!(out.amount_excreted_identifiable[[0, 0]]);
        // 50*2 + 20*1 = 120
        assert!((out.amount_excreted[[0, 0]] - 120.0).abs() < 1e-9);
        assert!((out.fraction_excreted[[0, 0]] - 1.2).abs() < 1e-9);
        assert!(out.renal_clearance[[0, 0]].is_finite());
    }

    #[test]
    fn urine_metrics_are_not_identifiable_when_any_interval_is_incomplete() {
        let b = urine_batch(false);
        let engine = TensorEngine::new(NdarrayBackend);
        let out = engine
            .compute_urine_metrics(&b, &integration_policy())
            .unwrap();

        assert!(!out.amount_excreted_identifiable[[0, 0]]);
        assert!(out.amount_excreted[[0, 0]].is_nan());
        assert!(out.fraction_excreted[[0, 0]].is_nan());
        assert!(out.renal_clearance[[0, 0]].is_nan());
    }

    #[test]
    fn dose_normalized_metrics_divide_cmax_and_auc_last_by_dose() {
        let b = batch(
            &[0.0, 1.0, 2.0],
            &[10.0, 8.0, 6.0],
            Route::Extravascular,
            50.0,
        );
        let engine = TensorEngine::new(NdarrayBackend);
        let exposure = engine
            .compute_exposure_metrics(&b, &integration_policy())
            .unwrap();
        let out = engine
            .compute_dose_normalized_metrics(&b, &integration_policy())
            .unwrap();

        assert!((out.cmax_dose_normalized[[0, 0]] - exposure.cmax[[0, 0]] / 50.0).abs() < 1e-9);
        let auc = exposure.auc_last_hybrid[[0, 0]];
        assert!((out.auc_last_dose_normalized[[0, 0]] - auc / 50.0).abs() < 1e-9);
    }
}
