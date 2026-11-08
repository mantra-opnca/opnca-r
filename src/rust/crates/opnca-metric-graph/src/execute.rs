//! Planned execution of metric dependency graphs (spec §6.1, §10.1, §11.6).

use ndarray::Array2;
use opnca_backend_api::FusedNcaKernels;
use opnca_policy::{ExecutionPlan, ExposureStrategy};
use opnca_reference_engine::ReferenceEngine;
use opnca_tensor_engine::TensorEngine;
use opnca_types::{
    BatchInput, Estimand, LeadingAreaStatus, MetricId, MetricProvenance, MetricResult, QualityFlag,
    ResultStatus,
};

use crate::error::GraphError;
use crate::graph::MetricGraph;
use crate::hash::{compute_input_hash, compute_plan_hash};
use crate::nodes::OperatorNode;

fn ok_or_insufficient(value: f64) -> (Option<f64>, ResultStatus, Vec<QualityFlag>) {
    if value.is_finite() {
        (Some(value), ResultStatus::Ok, Vec::new())
    } else {
        (None, ResultStatus::InsufficientData, Vec::new())
    }
}

/// Quality flag for a metric on a profile with an IV-bolus leading-area gap (spec §5.8).
/// AUC/AUMC-from-the-dose-time metrics carry `C0BackExtrapolated` when the leading area
/// was added; steady-state `AUCtau`-family metrics integrate through the partial-interval
/// path, which does not add it, so they are flagged `LeadingAreaMissing` instead.
fn leading_area_flag(
    metric: MetricId,
    status: LeadingAreaStatus,
    value: Option<f64>,
) -> Option<QualityFlag> {
    use MetricId::*;
    value?;
    let from_origin = matches!(
        metric,
        AucLast
            | AumcLast
            | AucInfObs
            | AucInfPred
            | PctAucExtrapolated
            | AumcInfObs
            | AumcInfPred
            | Cl
            | Vz
            | ClOverF
            | VzOverF
            | MrtInf
            | Vss
            | MrtSystem
            | AucLastDoseNormalized
    );
    let partial = matches!(metric, AucTau | Cavgss | RaccAuc);
    match status {
        LeadingAreaStatus::NotApplicable => None,
        LeadingAreaStatus::BackExtrapolated if from_origin => Some(QualityFlag::C0BackExtrapolated),
        LeadingAreaStatus::BackExtrapolated if partial => Some(QualityFlag::LeadingAreaMissing),
        LeadingAreaStatus::Missing if from_origin || partial => {
            Some(QualityFlag::LeadingAreaMissing)
        }
        _ => None,
    }
}

fn ok_or_not_identifiable(
    value: f64,
    identifiable: bool,
    flag: QualityFlag,
) -> (Option<f64>, ResultStatus, Vec<QualityFlag>) {
    if !identifiable {
        (None, ResultStatus::NotIdentifiable, vec![flag])
    } else {
        ok_or_insufficient(value)
    }
}

fn terminal_gated(selected: bool, value: f64) -> (Option<f64>, ResultStatus, Vec<QualityFlag>) {
    if !selected {
        (
            None,
            ResultStatus::InsufficientData,
            vec![QualityFlag::TerminalInsufficientPoints],
        )
    } else {
        ok_or_insufficient(value)
    }
}

fn unavailable() -> (Option<f64>, ResultStatus, Vec<QualityFlag>) {
    (None, ResultStatus::InsufficientData, Vec::new())
}

/// Display unit for a metric, composed from the batch's own caller-declared unit labels
/// (`C` = concentration, `T` = time, `D` = dose; issue #71).
///
/// The labels are opaque text, never parsed or converted, so the result is a faithful
/// composition and not a claim of dimensional validity. Patterns (the default labels give
/// `ng/mL`, `h`, `mg`):
///
/// | metric family | unit |
/// |---|---|
/// | concentration (`Cmax`, `Cmin`, `Clast`, `Cavgss`, `C0`) | `C` |
/// | time (`Tmax`, `Tmin`, `Tlast`, `Tlag`, half-life, MRT, spans) | `T` |
/// | AUC (`AucLast`, `AucTau`, `AucInf*`, `AucPartial`) | `C*T` |
/// | AUMC | `C*T^2` |
/// | `LambdaZ` | `1/T` |
/// | clearance (`Cl`, `ClOverF`, `RenalClearance`) | `D/(C*T)` |
/// | volume (`Vz`, `VzOverF`, `Vss`) | `D/C` |
/// | dose-normalised `Cmax` / `AUC` | `C/D` / `C*T/D` |
/// | percentages | `%` |
/// | dimensionless ratios and counts | empty |
///
/// Urine metrics keep their existing treatment: `AmountExcreted` is labelled with the dose
/// label and `RenalClearance` uses the clearance pattern. The three-label model does not
/// validate urine concentration/volume dimensions.
pub fn unit_for(metric: MetricId, batch: &BatchInput) -> String {
    let c = &batch.metadata.units.concentration;
    let t = &batch.metadata.units.time;
    let d = &batch.metadata.units.dose;
    match metric {
        MetricId::Cmax | MetricId::Cmin | MetricId::Clast | MetricId::C0 => c.clone(),
        MetricId::CmaxDoseNormalized => format!("{c}/{d}"),
        MetricId::Tmax
        | MetricId::Tmin
        | MetricId::Tlast
        | MetricId::HalfLife
        | MetricId::TerminalSpan
        | MetricId::Tlag
        | MetricId::MrtInf
        | MetricId::MrtSystem => t.clone(),
        MetricId::AucLast
        | MetricId::AucTau
        | MetricId::AucInfObs
        | MetricId::AucInfPred
        | MetricId::AucPartial => format!("{c}*{t}"),
        MetricId::AucLastDoseNormalized => format!("{c}*{t}/{d}"),
        MetricId::AumcLast | MetricId::AumcInfObs | MetricId::AumcInfPred => {
            format!("{c}*{t}^2")
        }
        MetricId::LambdaZ => format!("1/{t}"),
        MetricId::Cl | MetricId::ClOverF | MetricId::RenalClearance => format!("{d}/({c}*{t})"),
        MetricId::Vz | MetricId::VzOverF | MetricId::Vss => format!("{d}/{c}"),
        MetricId::Cavgss => c.clone(),
        MetricId::PctAucExtrapolated | MetricId::FluctuationPct | MetricId::SwingPct => {
            "%".to_string()
        }
        MetricId::AmountExcreted => d.clone(),
        MetricId::PeakTroughRatio
        | MetricId::RaccAuc
        | MetricId::FractionExcreted
        | MetricId::NumberTerminalHalfLives => String::new(),
    }
}

/// Execute a planned graph on the [`TensorEngine`], evaluating only the required intermediate
/// operator nodes and assembling [`MetricResult`]s per profile (spec §6.1, §10.1, §11.6).
pub fn execute_tensor_plan<B>(
    engine: &TensorEngine<B>,
    batch: &BatchInput,
    plan: &ExecutionPlan,
) -> Result<Vec<Vec<MetricResult>>, GraphError>
where
    B: FusedNcaKernels<
        FloatTensor = Array2<f64>,
        BoolTensor = Array2<bool>,
        IndexTensor = Array2<i64>,
    >,
    B::Error: std::fmt::Display,
{
    let graph = MetricGraph::new();
    let required = graph.required_nodes(&plan.metrics)?;

    let input_hash_str = compute_input_hash(batch);
    let prepared = engine
        .apply_conventional_policies(batch, &plan.blq, plan.missingness)
        .map_err(|e| GraphError::Backend(e.to_string()))?;
    let batch = &prepared.batch;

    let effective_integration =
        opnca_policy::effective_integration(plan.integration, plan.missingness);
    let integration = &effective_integration;

    let n_profiles = batch.concentration.dim().0;
    let plan_hash_str = compute_plan_hash(plan);
    let leading = engine.leading_area_status(batch, integration);

    // Evaluate intermediate stages efficiently according to DAG requirements (Issue #13).
    // Fused exposure computes Cmax, Tmax, Cmin, Tmin, Clast, Tlast, and linear/hybrid AUC/AUMC in a single pass.
    let needs_exposure = required.contains(&OperatorNode::Exposure)
        || required.contains(&OperatorNode::Extrema)
        || required.contains(&OperatorNode::Terminal)
        || required.contains(&OperatorNode::Dose)
        || required.contains(&OperatorNode::SteadyState)
        || required.contains(&OperatorNode::Urine)
        || required.contains(&OperatorNode::DoseNormalized);

    let exposure = if needs_exposure {
        Some(
            match plan.exposure_strategy {
                ExposureStrategy::Fused => engine.compute_exposure_metrics(batch, integration),
                ExposureStrategy::Apso => engine.compute_exposure_metrics_apso(batch, integration),
                ExposureStrategy::Blocked => {
                    engine.compute_exposure_metrics_blocked(batch, integration)
                }
            }
            .map_err(|e| GraphError::Backend(e.to_string()))?,
        )
    } else {
        None
    };

    let term =
        if required.contains(&OperatorNode::Terminal) || required.contains(&OperatorNode::Dose) {
            // The terminal-slope selection takes its AUC/AUMC-last bases from the exposure
            // metrics already computed, unless they came from the APSO algebra (which agrees
            // with the fused kernel to rounding, not exactly), so the kernel runs once.
            let result = match (plan.exposure_strategy, exposure.as_ref()) {
                (ExposureStrategy::Fused | ExposureStrategy::Blocked, Some(e)) => engine
                    .compute_terminal_metrics_with_exposure(
                        batch,
                        integration,
                        &plan.terminal,
                        e.clone(),
                    ),
                _ => engine.compute_terminal_metrics(batch, integration, &plan.terminal),
            };
            Some(result.map_err(|e| GraphError::Backend(e.to_string()))?)
        } else {
            None
        };

    let dose = if required.contains(&OperatorNode::Dose) {
        let term_ref = term
            .as_ref()
            .expect("terminal metrics present when dose required");
        Some(
            engine
                .compute_dose_metrics_from_terminal(batch, term_ref, &plan.route)
                .map_err(|e| GraphError::Backend(e.to_string()))?,
        )
    } else {
        None
    };

    let steady = if required.contains(&OperatorNode::SteadyState)
        && batch.metadata.interval_bounds.is_some()
    {
        Some(
            engine
                .compute_steady_state_metrics(batch, integration)
                .map_err(|e| GraphError::Backend(e.to_string()))?,
        )
    } else {
        None
    };

    let urine = if required.contains(&OperatorNode::Urine) && batch.metadata.urine.is_some() {
        let exp_ref = exposure
            .as_ref()
            .expect("exposure metrics present when urine required");
        Some(
            engine
                .compute_urine_metrics_from_exposure(batch, exp_ref, integration)
                .map_err(|e| GraphError::Backend(e.to_string()))?,
        )
    } else {
        None
    };

    let dose_norm = if required.contains(&OperatorNode::DoseNormalized) {
        let exp_ref = exposure
            .as_ref()
            .expect("exposure metrics present when dose_norm required");
        Some(
            engine
                .compute_dose_normalized_metrics_from_exposure(batch, exp_ref, integration)
                .map_err(|e| GraphError::Backend(e.to_string()))?,
        )
    } else {
        None
    };

    let mut out = Vec::with_capacity(n_profiles);
    for i in 0..n_profiles {
        let mut row = Vec::with_capacity(plan.metrics.len());
        for &metric in &plan.metrics {
            let selected = term.as_ref().map(|t| t.selected[[i, 0]]).unwrap_or(false);

            let (value, status, mut flags) = match metric {
                MetricId::Cmax => exposure
                    .as_ref()
                    .map(|s| ok_or_insufficient(s.cmax[[i, 0]]))
                    .unwrap_or_else(unavailable),
                MetricId::Tmax => exposure
                    .as_ref()
                    .map(|s| ok_or_insufficient(s.tmax[[i, 0]]))
                    .unwrap_or_else(unavailable),
                MetricId::Cmin => exposure
                    .as_ref()
                    .map(|e| ok_or_insufficient(e.cmin[[i, 0]]))
                    .unwrap_or_else(unavailable),
                MetricId::Tmin => exposure
                    .as_ref()
                    .map(|e| ok_or_insufficient(e.tmin[[i, 0]]))
                    .unwrap_or_else(unavailable),
                MetricId::Clast => exposure
                    .as_ref()
                    .map(|e| ok_or_insufficient(e.clast[[i, 0]]))
                    .unwrap_or_else(unavailable),
                MetricId::Tlast => exposure
                    .as_ref()
                    .map(|e| ok_or_insufficient(e.tlast[[i, 0]]))
                    .unwrap_or_else(unavailable),
                MetricId::AucLast => exposure
                    .as_ref()
                    .map(|e| {
                        let field = e.auc_last_for(integration.method);
                        ok_or_insufficient(field[[i, 0]])
                    })
                    .unwrap_or_else(unavailable),
                MetricId::AumcLast => exposure
                    .as_ref()
                    .map(|e| {
                        let field = e.aumc_last_for(integration.method);
                        ok_or_insufficient(field[[i, 0]])
                    })
                    .unwrap_or_else(unavailable),
                MetricId::AucTau => match &steady {
                    Some(s) => ok_or_not_identifiable(
                        s.auc_tau[[i, 0]],
                        s.auc_tau_identifiable[[i, 0]],
                        QualityFlag::RouteMetricNotIdentifiable,
                    ),
                    None => unavailable(),
                },
                MetricId::LambdaZ => term
                    .as_ref()
                    .map(|t| terminal_gated(selected, t.lambda_z[[i, 0]]))
                    .unwrap_or_else(unavailable),
                MetricId::HalfLife => term
                    .as_ref()
                    .map(|t| terminal_gated(selected, t.half_life[[i, 0]]))
                    .unwrap_or_else(unavailable),
                MetricId::AucInfObs => term
                    .as_ref()
                    .map(|t| terminal_gated(selected, t.auc_inf_obs[[i, 0]]))
                    .unwrap_or_else(unavailable),
                MetricId::AucInfPred => term
                    .as_ref()
                    .map(|t| terminal_gated(selected, t.auc_inf_pred[[i, 0]]))
                    .unwrap_or_else(unavailable),
                MetricId::PctAucExtrapolated => term
                    .as_ref()
                    .map(|t| terminal_gated(selected, t.pct_auc_extrapolated_obs[[i, 0]]))
                    .unwrap_or_else(unavailable),
                MetricId::AumcInfObs => term
                    .as_ref()
                    .map(|t| terminal_gated(selected, t.aumc_inf_obs[[i, 0]]))
                    .unwrap_or_else(unavailable),
                MetricId::AumcInfPred => term
                    .as_ref()
                    .map(|t| terminal_gated(selected, t.aumc_inf_pred[[i, 0]]))
                    .unwrap_or_else(unavailable),
                MetricId::TerminalSpan => term
                    .as_ref()
                    .map(|t| terminal_gated(selected, t.terminal_span[[i, 0]]))
                    .unwrap_or_else(unavailable),
                MetricId::NumberTerminalHalfLives => term
                    .as_ref()
                    .map(|t| terminal_gated(selected, t.n_half_lives[[i, 0]]))
                    .unwrap_or_else(unavailable),
                MetricId::Cl => dose
                    .as_ref()
                    .map(|d| {
                        ok_or_not_identifiable(
                            d.cl[[i, 0]],
                            d.cl_identifiable[[i, 0]],
                            QualityFlag::RouteMetricNotIdentifiable,
                        )
                    })
                    .unwrap_or_else(unavailable),
                MetricId::Vz => dose
                    .as_ref()
                    .map(|d| {
                        ok_or_not_identifiable(
                            d.vz[[i, 0]],
                            d.vz_identifiable[[i, 0]],
                            QualityFlag::RouteMetricNotIdentifiable,
                        )
                    })
                    .unwrap_or_else(unavailable),
                MetricId::ClOverF => dose
                    .as_ref()
                    .map(|d| {
                        ok_or_not_identifiable(
                            d.cl_over_f[[i, 0]],
                            d.cl_over_f_identifiable[[i, 0]],
                            QualityFlag::RouteMetricNotIdentifiable,
                        )
                    })
                    .unwrap_or_else(unavailable),
                MetricId::VzOverF => dose
                    .as_ref()
                    .map(|d| {
                        ok_or_not_identifiable(
                            d.vz_over_f[[i, 0]],
                            d.vz_over_f_identifiable[[i, 0]],
                            QualityFlag::RouteMetricNotIdentifiable,
                        )
                    })
                    .unwrap_or_else(unavailable),
                MetricId::MrtInf => dose
                    .as_ref()
                    .map(|d| ok_or_insufficient(d.mrt_inf[[i, 0]]))
                    .unwrap_or_else(unavailable),
                MetricId::Vss => dose
                    .as_ref()
                    .map(|d| {
                        ok_or_not_identifiable(
                            d.vss[[i, 0]],
                            d.vss_identifiable[[i, 0]],
                            QualityFlag::RouteMetricNotIdentifiable,
                        )
                    })
                    .unwrap_or_else(unavailable),
                MetricId::MrtSystem => dose
                    .as_ref()
                    .map(|d| ok_or_insufficient(d.mrt_system[[i, 0]]))
                    .unwrap_or_else(unavailable),
                MetricId::Cavgss => match &steady {
                    Some(s) => ok_or_insufficient(s.cavg_ss[[i, 0]]),
                    None => unavailable(),
                },
                MetricId::FluctuationPct => match &steady {
                    Some(s) => ok_or_insufficient(s.fluctuation_pct[[i, 0]]),
                    None => unavailable(),
                },
                MetricId::SwingPct => match &steady {
                    Some(s) => ok_or_insufficient(s.swing_pct[[i, 0]]),
                    None => unavailable(),
                },
                MetricId::PeakTroughRatio => match &steady {
                    Some(s) => ok_or_insufficient(s.peak_trough_ratio[[i, 0]]),
                    None => unavailable(),
                },
                MetricId::RaccAuc => match &steady {
                    Some(s) => ok_or_not_identifiable(
                        s.racc_auc[[i, 0]],
                        s.racc_auc_identifiable[[i, 0]],
                        QualityFlag::RouteMetricNotIdentifiable,
                    ),
                    None => unavailable(),
                },
                MetricId::AmountExcreted => match &urine {
                    Some(u) => ok_or_not_identifiable(
                        u.amount_excreted[[i, 0]],
                        u.amount_excreted_identifiable[[i, 0]],
                        QualityFlag::UrineCollectionIncomplete,
                    ),
                    None => unavailable(),
                },
                MetricId::FractionExcreted => match &urine {
                    Some(u) => ok_or_not_identifiable(
                        u.fraction_excreted[[i, 0]],
                        u.amount_excreted_identifiable[[i, 0]],
                        QualityFlag::UrineCollectionIncomplete,
                    ),
                    None => unavailable(),
                },
                MetricId::RenalClearance => match &urine {
                    Some(u) => ok_or_not_identifiable(
                        u.renal_clearance[[i, 0]],
                        u.amount_excreted_identifiable[[i, 0]],
                        QualityFlag::UrineCollectionIncomplete,
                    ),
                    None => unavailable(),
                },
                MetricId::CmaxDoseNormalized => dose_norm
                    .as_ref()
                    .map(|dn| ok_or_insufficient(dn.cmax_dose_normalized[[i, 0]]))
                    .unwrap_or_else(unavailable),
                MetricId::AucLastDoseNormalized => dose_norm
                    .as_ref()
                    .map(|dn| ok_or_insufficient(dn.auc_last_dose_normalized[[i, 0]]))
                    .unwrap_or_else(unavailable),
                MetricId::C0 | MetricId::Tlag | MetricId::AucPartial => {
                    return Err(GraphError::UnsupportedMetric(metric))
                }
            };

            if prepared.provenance[i].blq_substituted_cells > 0 {
                flags.push(QualityFlag::BlqSubstituted);
            }
            if prepared.provenance[i].bridged_gaps > 0 {
                flags.push(QualityFlag::MissingSegmentBridged);
            }
            if prepared.provenance[i].unbridged_gaps > 0 {
                flags.push(QualityFlag::MissingSegmentNotBridged);
            }
            if let Some(flag) = leading_area_flag(metric, leading[i], value) {
                flags.push(flag);
            }

            row.push(MetricResult {
                metric,
                estimand: Estimand::ObservedOnly,
                value,
                unit: unit_for(metric, batch),
                status,
                flags,
                provenance: MetricProvenance {
                    engine: "tensor".into(),
                    backend: "ndarray-cpu".into(),
                    plan_hash: Some(plan_hash_str.clone()),
                    input_hash: Some(input_hash_str.clone()),
                    observations: Some(prepared.provenance[i].clone()),
                    model: None,
                    imputation: None,
                },
            });
        }
        out.push(row);
    }

    Ok(out)
}

/// Execute a planned graph on the [`ReferenceEngine`], evaluating only the required intermediate
/// operator nodes and assembling [`MetricResult`]s per profile.
pub fn execute_reference_plan(
    engine: &ReferenceEngine,
    batch: &BatchInput,
    plan: &ExecutionPlan,
    engine_label: &str,
) -> Result<Vec<Vec<MetricResult>>, GraphError> {
    let graph = MetricGraph::new();
    let required = graph.required_nodes(&plan.metrics)?;

    let input_hash_str = compute_input_hash(batch);
    let prepared = engine
        .apply_conventional_policies(batch, &plan.blq, plan.missingness)
        .map_err(|e| GraphError::Backend(e.to_string()))?;
    let batch = &prepared.batch;

    let effective_integration =
        opnca_policy::effective_integration(plan.integration, plan.missingness);
    let integration = &effective_integration;

    let n_profiles = batch.concentration.dim().0;
    let plan_hash_str = compute_plan_hash(plan);
    let leading = engine.leading_area_status(batch, integration);

    let needs_exposure = required.contains(&OperatorNode::Exposure)
        || required.contains(&OperatorNode::Extrema)
        || required.contains(&OperatorNode::Terminal)
        || required.contains(&OperatorNode::Dose)
        || required.contains(&OperatorNode::SteadyState)
        || required.contains(&OperatorNode::Urine)
        || required.contains(&OperatorNode::DoseNormalized);

    let exposure = if needs_exposure {
        Some(engine.compute_exposure_metrics_with_policy(batch, integration))
    } else {
        None
    };

    let term =
        if required.contains(&OperatorNode::Terminal) || required.contains(&OperatorNode::Dose) {
            Some(engine.compute_terminal(batch, integration, &plan.terminal))
        } else {
            None
        };

    let dose = if required.contains(&OperatorNode::Dose) {
        let term_ref = term
            .as_ref()
            .expect("terminal metrics present when dose required");
        Some(engine.compute_dose_metrics_from_terminal(batch, term_ref, &plan.route))
    } else {
        None
    };

    let steady = if required.contains(&OperatorNode::SteadyState)
        && batch.metadata.interval_bounds.is_some()
    {
        Some(engine.compute_steady_state_metrics(batch, integration))
    } else {
        None
    };

    let urine = if required.contains(&OperatorNode::Urine) && batch.metadata.urine.is_some() {
        let exp_ref = exposure
            .as_ref()
            .expect("exposure metrics present when urine required");
        Some(engine.compute_urine_metrics_from_exposure(batch, exp_ref, integration))
    } else {
        None
    };

    let dose_norm = if required.contains(&OperatorNode::DoseNormalized) {
        let exp_ref = exposure
            .as_ref()
            .expect("exposure metrics present when dose_norm required");
        Some(engine.compute_dose_normalized_metrics_from_exposure(batch, exp_ref, integration))
    } else {
        None
    };

    fn plain(value: Option<f64>) -> (Option<f64>, ResultStatus, Vec<QualityFlag>) {
        match value {
            Some(v) if v.is_finite() => (Some(v), ResultStatus::Ok, Vec::new()),
            _ => (None, ResultStatus::InsufficientData, Vec::new()),
        }
    }

    fn gated(
        value: Option<f64>,
        flag: QualityFlag,
    ) -> (Option<f64>, ResultStatus, Vec<QualityFlag>) {
        match value {
            Some(v) if v.is_finite() => (Some(v), ResultStatus::Ok, Vec::new()),
            None => (None, ResultStatus::NotIdentifiable, vec![flag]),
            Some(_) => (None, ResultStatus::InsufficientData, Vec::new()),
        }
    }

    let mut out = Vec::with_capacity(n_profiles);
    for i in 0..n_profiles {
        let e = exposure.as_ref().map(|v| &v[i]);
        let (auc_last, aumc_last) = match e {
            Some(e) => (
                e.auc_last_for(integration.method),
                e.aumc_last_for(integration.method),
            ),
            None => (None, None),
        };
        let t = term.as_ref().and_then(|v| v[i].as_ref());
        let d = dose.as_ref().map(|v| &v[i]);
        let s = steady.as_ref().map(|v| &v[i]);
        let u = urine.as_ref().map(|v| &v[i]);
        let dn = dose_norm.as_ref().map(|v| &v[i]);

        let mut row = Vec::with_capacity(plan.metrics.len());
        for &metric in &plan.metrics {
            let (value, status, mut flags) = match metric {
                MetricId::Cmax => plain(e.and_then(|e| e.cmax)),
                MetricId::Tmax => plain(e.and_then(|e| e.tmax)),
                MetricId::Cmin => plain(e.and_then(|e| e.cmin)),
                MetricId::Tmin => plain(e.and_then(|e| e.tmin)),
                MetricId::Clast => plain(e.and_then(|e| e.clast)),
                MetricId::Tlast => plain(e.and_then(|e| e.tlast)),
                MetricId::AucLast => plain(auc_last),
                MetricId::AumcLast => plain(aumc_last),
                MetricId::AucTau => match s {
                    Some(s) => gated(s.auc_tau, QualityFlag::RouteMetricNotIdentifiable),
                    None => unavailable(),
                },
                MetricId::LambdaZ => plain(t.map(|r| r.lambda_z)),
                MetricId::HalfLife => plain(t.map(|r| r.half_life)),
                MetricId::AucInfObs => plain(t.map(|r| r.auc_inf_obs)),
                MetricId::AucInfPred => plain(t.map(|r| r.auc_inf_pred)),
                MetricId::PctAucExtrapolated => plain(t.map(|r| r.pct_auc_extrapolated_obs)),
                MetricId::AumcInfObs => plain(t.map(|r| r.aumc_inf_obs)),
                MetricId::AumcInfPred => plain(t.map(|r| r.aumc_inf_pred)),
                MetricId::TerminalSpan => plain(t.map(|r| r.terminal_span)),
                MetricId::NumberTerminalHalfLives => plain(t.map(|r| r.n_half_lives)),
                MetricId::Cl => gated(
                    d.and_then(|d| d.cl),
                    QualityFlag::RouteMetricNotIdentifiable,
                ),
                MetricId::Vz => gated(
                    d.and_then(|d| d.vz),
                    QualityFlag::RouteMetricNotIdentifiable,
                ),
                MetricId::ClOverF => gated(
                    d.and_then(|d| d.cl_over_f),
                    QualityFlag::RouteMetricNotIdentifiable,
                ),
                MetricId::VzOverF => gated(
                    d.and_then(|d| d.vz_over_f),
                    QualityFlag::RouteMetricNotIdentifiable,
                ),
                MetricId::MrtInf => plain(d.and_then(|d| d.mrt_inf)),
                MetricId::Vss => gated(
                    d.and_then(|d| d.vss),
                    QualityFlag::RouteMetricNotIdentifiable,
                ),
                MetricId::MrtSystem => plain(d.and_then(|d| d.mrt_system)),
                MetricId::Cavgss => match s {
                    Some(s) => plain(s.cavg_ss),
                    None => unavailable(),
                },
                MetricId::FluctuationPct => match s {
                    Some(s) => plain(s.fluctuation_pct),
                    None => unavailable(),
                },
                MetricId::SwingPct => match s {
                    Some(s) => plain(s.swing_pct),
                    None => unavailable(),
                },
                MetricId::PeakTroughRatio => match s {
                    Some(s) => plain(s.peak_trough_ratio),
                    None => unavailable(),
                },
                MetricId::RaccAuc => match s {
                    Some(s) => gated(s.racc_auc, QualityFlag::RouteMetricNotIdentifiable),
                    None => unavailable(),
                },
                MetricId::AmountExcreted => match u {
                    Some(u) => gated(u.amount_excreted, QualityFlag::UrineCollectionIncomplete),
                    None => unavailable(),
                },
                MetricId::FractionExcreted => match u {
                    Some(u) => gated(u.fraction_excreted, QualityFlag::UrineCollectionIncomplete),
                    None => unavailable(),
                },
                MetricId::RenalClearance => match u {
                    Some(u) => gated(u.renal_clearance, QualityFlag::UrineCollectionIncomplete),
                    None => unavailable(),
                },
                MetricId::CmaxDoseNormalized => plain(dn.and_then(|d| d.cmax_dose_normalized)),
                MetricId::AucLastDoseNormalized => {
                    plain(dn.and_then(|d| d.auc_last_dose_normalized))
                }
                MetricId::C0 | MetricId::Tlag | MetricId::AucPartial => {
                    return Err(GraphError::UnsupportedMetric(metric))
                }
            };

            if prepared.provenance[i].blq_substituted_cells > 0 {
                flags.push(QualityFlag::BlqSubstituted);
            }
            if prepared.provenance[i].bridged_gaps > 0 {
                flags.push(QualityFlag::MissingSegmentBridged);
            }
            if prepared.provenance[i].unbridged_gaps > 0 {
                flags.push(QualityFlag::MissingSegmentNotBridged);
            }
            if let Some(flag) = leading_area_flag(metric, leading[i], value) {
                flags.push(flag);
            }

            row.push(MetricResult {
                metric,
                estimand: Estimand::ObservedOnly,
                value,
                unit: unit_for(metric, batch),
                status,
                flags,
                provenance: MetricProvenance {
                    engine: engine_label.to_string(),
                    backend: "reference".into(),
                    plan_hash: Some(plan_hash_str.clone()),
                    input_hash: Some(input_hash_str.clone()),
                    observations: Some(prepared.provenance[i].clone()),
                    model: None,
                    imputation: None,
                },
            });
        }
        out.push(row);
    }

    Ok(out)
}
