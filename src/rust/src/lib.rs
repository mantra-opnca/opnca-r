//! Rust glue for the `opnca` R package (spec §11.8, §13.6; Phase 6 plan section 4).
//!
//! Every `#[extendr]` function here makes exactly one batch-level call into
//! `opnca-io`'s shared `batch_from_columns`/`gather_tensor`/`gather_reference`/
//! `terminal_candidate_frontier` machinery per invocation — the same functions
//! `opnca-cli` calls — rather than looping per-subject across the R/Rust boundary
//! (the non-negotiable in `bindings/r/README.md`). Any per-profile loop below runs
//! entirely inside one Rust call, never driven from R.

use extendr_api::prelude::*;

use opnca_backend_ndarray::NdarrayBackend;
use opnca_io::input::{self, RawColumns};
use opnca_io::{gather, metric_id};
use opnca_likelihood::{CensoredTerminalConfig, LikelihoodCriterion, MultipleImputationConfig};
use opnca_ml::clean_curve::{reconstruct_clean_curves, CleanCurveConfig};
use opnca_ml::morphometry::{
    evaluate_feature_attribution, CohortMorphometryConfig, CohortMorphometryReconstructor,
    CohortShapeDictionary,
};
use opnca_ml::readout::{model_assisted_nca, ModelAssistedNcaConfig};
use opnca_ml::reconstruction::{QueryGridPolicy, ReconstructionRequest};
use opnca_policy::{
    BlqPolicy, BlqSubstitution, CompatibilityMode, IntegrationMethod, IntegrationPolicy,
    MemoryPolicy, MissingnessPolicy, RoutePolicy, TerminalEstimator, TerminalSelectionPolicy,
};
use opnca_reference_engine::{ReferenceEngine, ReferenceTerminalMode};
use opnca_tensor_engine::TensorEngine;
use opnca_types::{
    Estimand, MetricId, MetricResult, QualityFlag, ResultStatus, SnapshotTensor, TensorData,
    TensorSelection, TensorStage,
};

fn to_f64_vec(x: &Doubles) -> Vec<f64> {
    x.iter().map(|v| v.0).collect()
}

/// Like `to_f64_vec`, but preserves per-element `NA_real_` as `None` -- used for
/// columns that are optional per row (e.g. `ka`, where `NA` means IV bolus).
fn to_f64_opt_vec(x: &Doubles) -> Vec<Option<f64>> {
    x.iter()
        .map(|v| if v.is_na() { None } else { Some(v.0) })
        .collect()
}

fn to_string_vec(x: &Strings) -> Vec<String> {
    x.iter()
        .map(|v| AsRef::<str>::as_ref(v).to_string())
        .collect()
}

fn to_bool_vec(x: &Logicals, column: &str) -> extendr_api::Result<Vec<bool>> {
    x.iter()
        .enumerate()
        .map(|(row, value)| {
            if value.is_na() {
                Err(Error::from(format!(
                    "{column} contains NA at row {}; state masks require TRUE or FALSE",
                    row + 1
                )))
            } else {
                Ok(value.is_true())
            }
        })
        .collect()
}

fn nullable_f64(x: Nullable<f64>) -> Option<f64> {
    x.into()
}

fn parse_integration(raw: &str) -> extendr_api::Result<IntegrationMethod> {
    input::parse_integration_method(raw).map_err(|e| Error::from(e.to_string()))
}

fn parse_iv_bolus_c0(raw: &str) -> extendr_api::Result<opnca_policy::IvBolusC0Policy> {
    input::parse_iv_bolus_c0(raw).map_err(|e| Error::from(e.to_string()))
}

fn parse_aumc_rule(raw: &str) -> extendr_api::Result<opnca_policy::AumcLinearRule> {
    input::parse_aumc_linear_rule(raw).map_err(|e| Error::from(e.to_string()))
}

fn parse_compat(raw: &str) -> extendr_api::Result<CompatibilityMode> {
    input::parse_compatibility(raw).map_err(|e| Error::from(e.to_string()))
}

fn parse_reference_terminal(raw: &str) -> extendr_api::Result<ReferenceTerminalMode> {
    match raw {
        "refit" => Ok(ReferenceTerminalMode::RefitEachSuffix),
        "rolling" => Ok(ReferenceTerminalMode::RollingSufficientStatistics),
        other => Err(Error::from(format!(
            "unknown reference_terminal {other:?}, expected \"refit\" or \"rolling\""
        ))),
    }
}

fn parse_metrics(tokens: &[String]) -> extendr_api::Result<Vec<MetricId>> {
    tokens
        .iter()
        .map(|t| {
            metric_id::parse(t)
                .filter(|&m| metric_id::is_supported(m))
                .ok_or_else(|| {
                    Error::from(format!(
                        "unrecognized or not-yet-computed metric {t:?} \
                         (not yet computed by either engine this phase)"
                    ))
                })
        })
        .collect()
}

fn conventional_blq_policy() -> BlqPolicy {
    BlqPolicy {
        predose: BlqSubstitution::Zero,
        postdose: BlqSubstitution::Exclude,
        terminal: BlqSubstitution::Exclude,
    }
}

#[allow(clippy::too_many_arguments)]
fn build_terminal_policy(
    min_points: i32,
    adjusted_r2_tolerance: f64,
    exclude_tmax: bool,
    require_positive_lambda: bool,
    min_adjusted_r2: Option<f64>,
    min_half_life_span: Option<f64>,
    max_auc_extrapolated_pct: Option<f64>,
    compatibility: &str,
) -> extendr_api::Result<TerminalSelectionPolicy> {
    Ok(TerminalSelectionPolicy {
        min_points: min_points.max(0) as usize,
        adjusted_r2_tolerance,
        exclude_tmax,
        require_positive_lambda,
        min_adjusted_r2,
        min_half_life_span,
        max_auc_extrapolated_pct,
        estimator: TerminalEstimator::Ols,
        compatibility: parse_compat(compatibility)?,
    })
}

/// Build a `RawColumns` -> `BatchInput` from the R-side vectors handed across the FFI
/// boundary. This is the exact reuse point the Phase 6 plan calls for: the same
/// `opnca_io::input::batch_from_columns` the CLI's CSV path calls, just fed columns
/// Build a `RawColumns` struct directly from extendr wrapper arguments.
#[allow(clippy::too_many_arguments)]
fn build_raw_columns(
    ids: &Strings,
    actual_time: &Doubles,
    concentration: &Doubles,
    dose: &Doubles,
    route: &Strings,
    infusion_duration: Nullable<Doubles>,
    lloq: Nullable<Doubles>,
    nominal_time: Nullable<Doubles>,
    blq: Nullable<Logicals>,
    missing: Nullable<Logicals>,
    excluded: Nullable<Logicals>,
    interval: Nullable<Doubles>,
) -> extendr_api::Result<RawColumns> {
    Ok(RawColumns {
        ids: to_string_vec(ids),
        actual_time: to_f64_vec(actual_time),
        nominal_time: match nominal_time {
            Nullable::NotNull(v) => Some(to_f64_vec(&v)),
            Nullable::Null => None,
        },
        concentration: to_f64_vec(concentration),
        dose: to_f64_vec(dose),
        route: to_string_vec(route),
        infusion_duration: match infusion_duration {
            Nullable::NotNull(v) => Some(to_f64_vec(&v)),
            Nullable::Null => None,
        },
        lloq: match lloq {
            Nullable::NotNull(v) => Some(to_f64_vec(&v)),
            Nullable::Null => None,
        },
        blq: match blq {
            Nullable::NotNull(v) => Some(to_bool_vec(&v, "blq")?),
            Nullable::Null => None,
        },
        missing: match missing {
            Nullable::NotNull(v) => Some(to_bool_vec(&v, "missing")?),
            Nullable::Null => None,
        },
        excluded: match excluded {
            Nullable::NotNull(v) => Some(to_bool_vec(&v, "excluded")?),
            Nullable::Null => None,
        },
        interval: match interval {
            Nullable::NotNull(v) => Some(to_f64_vec(&v)),
            Nullable::Null => None,
        },
    })
}

/// Exposure policy shared by the analyses that consume per-profile exposure
/// (`opnca_bioequivalence()`, `opnca_outliers()`): integration rule plus conventional BLQ and
/// missingness handling, parsed with the same spellings `opnca()` accepts. Multiple
/// imputation is a model-assisted estimand and is rejected here.
fn parse_exposure_spec(
    integration_method: &str,
    iv_bolus_c0: &str,
    blq_predose: &str,
    blq_postdose: &str,
    blq_terminal: &str,
    missingness: &str,
) -> extendr_api::Result<opnca_policy::ExposureSpec> {
    let parse_rule =
        |rule: &str| input::parse_blq_substitution(rule).map_err(|e| Error::from(e.to_string()));
    let missingness = match missingness {
        "exclude-and-bridge" | "bridge" => MissingnessPolicy::ExcludeAndBridge,
        "exclude-no-bridge" | "no-bridge" => MissingnessPolicy::ExcludeNoBridge,
        "multiple-imputation" => {
            return Err(Error::from(
                "missingness = \"multiple-imputation\" is a model-assisted estimand and is only \
                 available in opnca()",
            ))
        }
        other => {
            return Err(Error::from(format!(
                "unknown missingness policy {other:?}, expected exclude-and-bridge or exclude-no-bridge"
            )))
        }
    };
    Ok(opnca_policy::ExposureSpec {
        integration: IntegrationPolicy {
            method: parse_integration(integration_method)?,
            iv_bolus_c0: parse_iv_bolus_c0(iv_bolus_c0)?,
            ..IntegrationPolicy::default()
        },
        blq: BlqPolicy {
            predose: parse_rule(blq_predose)?,
            postdose: parse_rule(blq_postdose)?,
            terminal: parse_rule(blq_terminal)?,
        },
        missingness,
    })
}

/// Validate the caller-declared unit labels once per call with the core's shared rule
/// (`opnca_types::UnitSpecification::new`). Labels are display/provenance metadata only; the
/// R wrapper has already validated them, so an error here means a direct call to the bridge.
fn parse_units(
    concentration_unit: &str,
    time_unit: &str,
    dose_unit: &str,
) -> extendr_api::Result<opnca_types::UnitSpecification> {
    opnca_types::UnitSpecification::new(concentration_unit, time_unit, dose_unit)
        .map_err(|e| Error::from(e.to_string()))
}

/// Convenience builder converting R column vectors into a [`BatchInput`] tensor.
#[allow(clippy::too_many_arguments)]
fn build_batch(
    ids: &Strings,
    actual_time: &Doubles,
    concentration: &Doubles,
    dose: &Doubles,
    route: &Strings,
    infusion_duration: Nullable<Doubles>,
    lloq: Nullable<Doubles>,
    nominal_time: Nullable<Doubles>,
    blq: Nullable<Logicals>,
    missing: Nullable<Logicals>,
    excluded: Nullable<Logicals>,
    units: &opnca_types::UnitSpecification,
) -> extendr_api::Result<opnca_types::BatchInput> {
    let cols = build_raw_columns(
        ids,
        actual_time,
        concentration,
        dose,
        route,
        infusion_duration,
        lloq,
        nominal_time,
        blq,
        missing,
        excluded,
        Nullable::Null,
    )?;
    input::batch_from_columns_with_units(&cols, units).map_err(|e| Error::from(e.to_string()))
}

fn results_to_list(
    profile_ids: &[String],
    results: &[Vec<MetricResult>],
) -> extendr_api::Result<List> {
    let mut profile_col = Vec::new();
    let mut metric_col = Vec::new();
    let mut estimand_col = Vec::new();
    let mut value_col = Vec::new();
    let mut unit_col = Vec::new();
    let mut status_col = Vec::new();
    let mut flags_col = Vec::new();
    let mut engine_col = Vec::new();
    let mut backend_col = Vec::new();
    let mut structural_cells_col = Vec::new();
    let mut missing_cells_col = Vec::new();
    let mut excluded_cells_col = Vec::new();
    let mut blq_cells_col = Vec::new();
    let mut blq_substituted_cells_col = Vec::new();
    let mut blq_excluded_cells_col = Vec::new();
    let mut bridged_gaps_col = Vec::new();
    let mut unbridged_gaps_col = Vec::new();
    let mut model_col = Vec::new();
    let mut censoring_assumption_col = Vec::new();
    let mut selection_criterion_col = Vec::new();
    let mut selected_start_index_col = Vec::new();
    let mut model_observed_cells_col = Vec::new();
    let mut model_censored_cells_col = Vec::new();
    let mut optimizer_converged_col = Vec::new();
    let mut optimizer_iterations_col = Vec::new();
    let mut projected_gradient_norm_col = Vec::new();
    let mut boundary_limited_col = Vec::new();
    let mut separation_col = Vec::new();
    let mut insufficient_information_col = Vec::new();
    let mut fitted_sigma_col = Vec::new();
    let mut log_likelihood_col = Vec::new();
    let mut criterion_value_col = Vec::new();
    let mut imputation_model_col = Vec::new();
    let mut missingness_assumption_col = Vec::new();
    let mut imputation_censoring_assumption_col = Vec::new();
    let mut imputation_seed_col = Vec::new();
    let mut replicates_requested_col = Vec::new();
    let mut replicates_used_col = Vec::new();
    let mut replicate_tile_size_col = Vec::new();
    let mut sensitivity_shift_log_col = Vec::new();
    let mut sensitivity_index_col = Vec::new();
    let mut imputed_missing_cells_col = Vec::new();
    let mut imputed_blq_cells_col = Vec::new();
    let mut fitted_occasions_col = Vec::new();
    let mut imputation_optimizer_converged_col = Vec::new();
    let mut imputation_optimizer_boundary_limited_col = Vec::new();
    let mut imputation_optimizer_separation_col = Vec::new();
    let mut between_imputation_variance_col = Vec::new();
    let mut between_imputation_sd_col = Vec::new();
    let mut within_imputation_variance_col = Vec::new();
    let mut total_variance_col = Vec::new();
    let mut uncertainty_kind_col = Vec::new();
    let mut plan_hash_col = Vec::new();
    let mut input_hash_col = Vec::new();

    for (pid, row) in profile_ids.iter().zip(results.iter()) {
        for r in row {
            profile_col.push(pid.clone());
            metric_col.push(metric_id::token(r.metric).to_string());
            estimand_col.push(estimand_token(r.estimand).to_string());
            value_col.push(r.value.unwrap_or(f64::NAN));
            unit_col.push(r.unit.clone());
            status_col.push(status_token(r.status).to_string());
            flags_col.push(
                r.flags
                    .iter()
                    .map(|f| flag_token(*f))
                    .collect::<Vec<_>>()
                    .join(";"),
            );
            engine_col.push(r.provenance.engine.clone());
            backend_col.push(r.provenance.backend.clone());
            plan_hash_col.push(r.provenance.plan_hash.clone().unwrap_or_default());
            input_hash_col.push(r.provenance.input_hash.clone().unwrap_or_default());
            let p = r.provenance.observations.clone().unwrap_or_default();
            structural_cells_col.push(p.structural_cells as i32);
            missing_cells_col.push(p.missing_cells as i32);
            excluded_cells_col.push(p.excluded_cells as i32);
            blq_cells_col.push(p.blq_cells as i32);
            blq_substituted_cells_col.push(p.blq_substituted_cells as i32);
            blq_excluded_cells_col.push(p.blq_excluded_cells as i32);
            bridged_gaps_col.push(p.bridged_gaps as i32);
            unbridged_gaps_col.push(p.unbridged_gaps as i32);
            if let Some(model) = &r.provenance.model {
                model_col.push(model.model.clone());
                censoring_assumption_col.push(model.censoring_assumption.clone());
                selection_criterion_col.push(model.selection_criterion.clone());
                selected_start_index_col
                    .push(model.selected_start_index.map(|x| x as i32).unwrap_or(-1));
                model_observed_cells_col.push(model.observed_cells as i32);
                model_censored_cells_col.push(model.censored_cells as i32);
                optimizer_converged_col.push(model.converged);
                optimizer_iterations_col.push(model.iterations as i32);
                projected_gradient_norm_col.push(model.projected_gradient_norm.unwrap_or(f64::NAN));
                boundary_limited_col.push(model.boundary_limited);
                separation_col.push(model.separation);
                insufficient_information_col.push(model.insufficient_quantifiable_information);
                fitted_sigma_col.push(model.sigma.unwrap_or(f64::NAN));
                log_likelihood_col.push(model.log_likelihood.unwrap_or(f64::NAN));
                criterion_value_col.push(model.criterion_value.unwrap_or(f64::NAN));
            } else {
                model_col.push(String::new());
                censoring_assumption_col.push(String::new());
                selection_criterion_col.push(String::new());
                selected_start_index_col.push(-1);
                model_observed_cells_col.push(0);
                model_censored_cells_col.push(0);
                optimizer_converged_col.push(false);
                optimizer_iterations_col.push(0);
                projected_gradient_norm_col.push(f64::NAN);
                boundary_limited_col.push(false);
                separation_col.push(false);
                insufficient_information_col.push(false);
                fitted_sigma_col.push(f64::NAN);
                log_likelihood_col.push(f64::NAN);
                criterion_value_col.push(f64::NAN);
            }
            if let Some(imputation) = &r.provenance.imputation {
                imputation_model_col.push(imputation.model.clone());
                missingness_assumption_col.push(imputation.missingness_assumption.clone());
                imputation_censoring_assumption_col.push(imputation.censoring_assumption.clone());
                imputation_seed_col.push(imputation.seed as f64);
                replicates_requested_col.push(imputation.replicates_requested as i32);
                replicates_used_col.push(imputation.replicates_used as i32);
                replicate_tile_size_col.push(imputation.replicate_tile_size as i32);
                sensitivity_shift_log_col.push(imputation.sensitivity_shift_log);
                sensitivity_index_col.push(imputation.sensitivity_index as i32);
                imputed_missing_cells_col.push(imputation.imputed_missing_cells as i32);
                imputed_blq_cells_col.push(imputation.imputed_blq_cells as i32);
                fitted_occasions_col.push(imputation.fitted_occasions as i32);
                imputation_optimizer_converged_col.push(imputation.optimizer_converged);
                imputation_optimizer_boundary_limited_col
                    .push(imputation.optimizer_boundary_limited);
                imputation_optimizer_separation_col.push(imputation.optimizer_separation);
                between_imputation_variance_col
                    .push(imputation.between_imputation_variance.unwrap_or(f64::NAN));
                between_imputation_sd_col
                    .push(imputation.between_imputation_sd.unwrap_or(f64::NAN));
                within_imputation_variance_col
                    .push(imputation.within_imputation_variance.unwrap_or(f64::NAN));
                total_variance_col.push(imputation.total_variance.unwrap_or(f64::NAN));
                uncertainty_kind_col.push(imputation.uncertainty_kind.clone());
            } else {
                imputation_model_col.push(String::new());
                missingness_assumption_col.push(String::new());
                imputation_censoring_assumption_col.push(String::new());
                imputation_seed_col.push(f64::NAN);
                replicates_requested_col.push(0);
                replicates_used_col.push(0);
                replicate_tile_size_col.push(0);
                sensitivity_shift_log_col.push(f64::NAN);
                sensitivity_index_col.push(-1);
                imputed_missing_cells_col.push(0);
                imputed_blq_cells_col.push(0);
                fitted_occasions_col.push(0);
                imputation_optimizer_converged_col.push(false);
                imputation_optimizer_boundary_limited_col.push(false);
                imputation_optimizer_separation_col.push(false);
                between_imputation_variance_col.push(f64::NAN);
                between_imputation_sd_col.push(f64::NAN);
                within_imputation_variance_col.push(f64::NAN);
                total_variance_col.push(f64::NAN);
                uncertainty_kind_col.push(String::new());
            }
        }
    }

    List::from_names_and_values(
        [
            "profile_id",
            "metric",
            "estimand",
            "value",
            "unit",
            "status",
            "flags",
            "engine",
            "backend",
            "structural_cells",
            "missing_cells",
            "excluded_cells",
            "blq_cells",
            "blq_substituted_cells",
            "blq_excluded_cells",
            "bridged_gaps",
            "unbridged_gaps",
            "model",
            "censoring_assumption",
            "selection_criterion",
            "selected_start_index",
            "model_observed_cells",
            "model_censored_cells",
            "optimizer_converged",
            "optimizer_iterations",
            "projected_gradient_norm",
            "boundary_limited",
            "separation",
            "insufficient_quantifiable_information",
            "fitted_sigma",
            "log_likelihood",
            "criterion_value",
            "imputation_model",
            "missingness_assumption",
            "imputation_censoring_assumption",
            "imputation_seed",
            "replicates_requested",
            "replicates_used",
            "replicate_tile_size",
            "sensitivity_shift_log",
            "sensitivity_index",
            "imputed_missing_cells",
            "imputed_blq_cells",
            "fitted_occasions",
            "imputation_optimizer_converged",
            "imputation_optimizer_boundary_limited",
            "imputation_optimizer_separation",
            "between_imputation_variance",
            "between_imputation_sd",
            "within_imputation_variance",
            "total_variance",
            "uncertainty_kind",
            "plan_hash",
            "input_hash",
        ],
        [
            Robj::from(profile_col),
            Robj::from(metric_col),
            Robj::from(estimand_col),
            Robj::from(value_col),
            Robj::from(unit_col),
            Robj::from(status_col),
            Robj::from(flags_col),
            Robj::from(engine_col),
            Robj::from(backend_col),
            Robj::from(structural_cells_col),
            Robj::from(missing_cells_col),
            Robj::from(excluded_cells_col),
            Robj::from(blq_cells_col),
            Robj::from(blq_substituted_cells_col),
            Robj::from(blq_excluded_cells_col),
            Robj::from(bridged_gaps_col),
            Robj::from(unbridged_gaps_col),
            Robj::from(model_col),
            Robj::from(censoring_assumption_col),
            Robj::from(selection_criterion_col),
            Robj::from(selected_start_index_col),
            Robj::from(model_observed_cells_col),
            Robj::from(model_censored_cells_col),
            Robj::from(optimizer_converged_col),
            Robj::from(optimizer_iterations_col),
            Robj::from(projected_gradient_norm_col),
            Robj::from(boundary_limited_col),
            Robj::from(separation_col),
            Robj::from(insufficient_information_col),
            Robj::from(fitted_sigma_col),
            Robj::from(log_likelihood_col),
            Robj::from(criterion_value_col),
            Robj::from(imputation_model_col),
            Robj::from(missingness_assumption_col),
            Robj::from(imputation_censoring_assumption_col),
            Robj::from(imputation_seed_col),
            Robj::from(replicates_requested_col),
            Robj::from(replicates_used_col),
            Robj::from(replicate_tile_size_col),
            Robj::from(sensitivity_shift_log_col),
            Robj::from(sensitivity_index_col),
            Robj::from(imputed_missing_cells_col),
            Robj::from(imputed_blq_cells_col),
            Robj::from(fitted_occasions_col),
            Robj::from(imputation_optimizer_converged_col),
            Robj::from(imputation_optimizer_boundary_limited_col),
            Robj::from(imputation_optimizer_separation_col),
            Robj::from(between_imputation_variance_col),
            Robj::from(between_imputation_sd_col),
            Robj::from(within_imputation_variance_col),
            Robj::from(total_variance_col),
            Robj::from(uncertainty_kind_col),
            Robj::from(plan_hash_col),
            Robj::from(input_hash_col),
        ],
    )
}

fn estimand_token(estimand: Estimand) -> &'static str {
    match estimand {
        Estimand::ObservedOnly => "observed_only",
        Estimand::ModelAssisted => "model_assisted",
        Estimand::MultipleImputation => "multiple_imputation",
    }
}

fn status_token(s: ResultStatus) -> &'static str {
    match s {
        ResultStatus::Ok => "ok",
        ResultStatus::NotIdentifiable => "not_identifiable",
        ResultStatus::InsufficientData => "insufficient_data",
        ResultStatus::Failed => "failed",
    }
}

fn flag_token(f: QualityFlag) -> &'static str {
    match f {
        QualityFlag::NonIncreasingActualTime => "non_increasing_actual_time",
        QualityFlag::DuplicateTimeResolved => "duplicate_time_resolved",
        QualityFlag::NoQuantifiableObservation => "no_quantifiable_observation",
        QualityFlag::MissingSegmentBridged => "missing_segment_bridged",
        QualityFlag::MissingSegmentNotBridged => "missing_segment_not_bridged",
        QualityFlag::BlqSubstituted => "blq_substituted",
        QualityFlag::BlqCensoredLikelihood => "blq_censored_likelihood",
        QualityFlag::TerminalInsufficientPoints => "terminal_insufficient_points",
        QualityFlag::TerminalNonDescending => "terminal_non_descending",
        QualityFlag::TerminalLowAdjustedR2 => "terminal_low_adjusted_r2",
        QualityFlag::TerminalHighExtrapolation => "terminal_high_extrapolation",
        QualityFlag::TerminalNonConverged => "terminal_non_converged",
        QualityFlag::LikelihoodSeparation => "likelihood_separation",
        QualityFlag::LikelihoodBoundaryLimited => "likelihood_boundary_limited",
        QualityFlag::InsufficientQuantifiableInformation => "insufficient_quantifiable_information",
        QualityFlag::ModelAssistedEstimate => "model_assisted_estimate",
        QualityFlag::MultipleImputationEstimate => "multiple_imputation_estimate",
        QualityFlag::PartialImputationReplicates => "partial_imputation_replicates",
        QualityFlag::RouteMetricNotIdentifiable => "route_metric_not_identifiable",
        QualityFlag::C0BackExtrapolated => "c0_back_extrapolated",
        QualityFlag::LeadingAreaMissing => "leading_area_missing",
        QualityFlag::UrineCollectionIncomplete => "urine_collection_incomplete",
        QualityFlag::PostHocOutlierExclusion => "post_hoc_outlier_exclusion",
        QualityFlag::Type1ErrorUncalibrated => "type1_error_uncalibrated",
        QualityFlag::MorphologicalPeakInterpolated => "morphological_peak_interpolated",
        QualityFlag::MorphologicalSecondaryExtremumConfirmed => {
            "morphological_secondary_extremum_confirmed"
        }
        QualityFlag::MorphologicalSpikeRejectedAsNoise => "morphological_spike_rejected_as_noise",
        QualityFlag::MorphologicalInflectionConfirmed => "morphological_inflection_confirmed",
        QualityFlag::MorphologicalVariableLagDetected => "morphological_variable_lag_detected",
        QualityFlag::MorphologicalPlateauDetected => "morphological_plateau_detected",
    }
}

/// `opnca()`'s Rust half: one batch-level call, per spec §13.6/§11.8's non-negotiable.
/// Builds the batch, builds policy from individual arguments (mirroring `opnca-cli`'s
/// own flag vocabulary — `terminal_min_points`, `terminal_adjusted_r2_tolerance`, etc.
/// — so the R and CLI interfaces read as the same product), dispatches to the tensor
/// or reference engine, and returns a flat named list of equal-length vectors the R
/// wrapper turns into a data frame.
/// @noRd
#[extendr]
#[allow(clippy::too_many_arguments)]
fn rust_calculate(
    ids: Strings,
    actual_time: Doubles,
    concentration: Doubles,
    dose: Doubles,
    route: Strings,
    infusion_duration: Nullable<Doubles>,
    lloq: Nullable<Doubles>,
    nominal_time: Nullable<Doubles>,
    blq: Nullable<Logicals>,
    missing: Nullable<Logicals>,
    excluded: Nullable<Logicals>,
    interval: Nullable<Doubles>,
    blq_predose: &str,
    blq_postdose: &str,
    blq_terminal: &str,
    missingness: &str,
    metrics: Strings,
    engine: &str,
    reference_terminal: &str,
    exposure_engine: &str,
    integration_method: &str,
    iv_bolus_c0: &str,
    aumc_linear_rule: &str,
    terminal_min_points: i32,
    terminal_adjusted_r2_tolerance: f64,
    terminal_exclude_tmax: bool,
    terminal_require_positive_lambda: bool,
    terminal_min_adjusted_r2: Nullable<f64>,
    terminal_min_half_life_span: Nullable<f64>,
    terminal_max_auc_extrapolated_pct: Nullable<f64>,
    terminal_compatibility: &str,
    route_require_identifiable_systemic_volume: bool,
    censored_likelihood: bool,
    include_observed_only: bool,
    censored_shortlist_size: i32,
    censored_tile_size: i32,
    censored_min_observed: i32,
    censored_criterion: &str,
    censored_max_iterations: i32,
    multiple_imputation: bool,
    impute_blq: bool,
    imputation_replicates: i32,
    imputation_seed: f64,
    imputation_tile_size: i32,
    imputation_sensitivity_shifts: Doubles,
    imputation_max_iterations: i32,
    max_memory_mb: Nullable<f64>,
    chunk_size: Nullable<i32>,
    concentration_unit: &str,
    time_unit: &str,
    dose_unit: &str,
) -> extendr_api::Result<List> {
    let units = parse_units(concentration_unit, time_unit, dose_unit)?;
    let cols = build_raw_columns(
        &ids,
        &actual_time,
        &concentration,
        &dose,
        &route,
        infusion_duration,
        lloq,
        nominal_time,
        blq,
        missing,
        excluded,
        interval,
    )?;
    let metric_tokens = to_string_vec(&metrics);
    let metric_ids = parse_metrics(&metric_tokens)?;

    let memory_policy = {
        let max_bytes = match max_memory_mb {
            Nullable::NotNull(mb) if mb > 0.0 && mb.is_finite() => {
                Some((mb * 1024.0 * 1024.0) as usize)
            }
            _ => None,
        };
        let explicit_chunk = match chunk_size {
            Nullable::NotNull(k) if k > 0 => Some(k as usize),
            _ => None,
        };
        MemoryPolicy {
            max_memory_bytes: max_bytes,
            profile_chunk_size: explicit_chunk,
        }
    };

    let integration = IntegrationPolicy {
        method: parse_integration(integration_method)?,
        bridge_missing: true,
        actual_time_required: true,
        aumc_linear_rule: parse_aumc_rule(aumc_linear_rule)?,
        iv_bolus_c0: parse_iv_bolus_c0(iv_bolus_c0)?,
    };
    let terminal = build_terminal_policy(
        terminal_min_points,
        terminal_adjusted_r2_tolerance,
        terminal_exclude_tmax,
        terminal_require_positive_lambda,
        nullable_f64(terminal_min_adjusted_r2),
        nullable_f64(terminal_min_half_life_span),
        nullable_f64(terminal_max_auc_extrapolated_pct),
        terminal_compatibility,
    )?;
    let route_policy = RoutePolicy {
        require_identifiable_systemic_volume: route_require_identifiable_systemic_volume,
    };
    let blq_policy = BlqPolicy {
        predose: input::parse_blq_substitution(blq_predose)
            .map_err(|e| Error::from(e.to_string()))?,
        postdose: input::parse_blq_substitution(blq_postdose)
            .map_err(|e| Error::from(e.to_string()))?,
        terminal: input::parse_blq_substitution(blq_terminal)
            .map_err(|e| Error::from(e.to_string()))?,
    };
    let missingness = match missingness {
        "exclude-and-bridge" | "bridge" => MissingnessPolicy::ExcludeAndBridge,
        "exclude-no-bridge" | "no-bridge" => MissingnessPolicy::ExcludeNoBridge,
        "multiple-imputation" => MissingnessPolicy::ExcludeAndBridge,
        other => {
            return Err(Error::from(format!(
                "unknown missingness policy {other:?}, expected exclude-and-bridge, exclude-no-bridge, or multiple-imputation"
            )))
        }
    };
    let censored = if censored_likelihood && !multiple_imputation {
        let criterion = match censored_criterion {
            "aic" => LikelihoodCriterion::Aic,
            "aicc" => LikelihoodCriterion::Aicc,
            "bic" => LikelihoodCriterion::Bic,
            other => {
                return Err(Error::from(format!(
                    "unknown censored criterion {other:?}, expected aic, aicc, or bic"
                )))
            }
        };
        let defaults = CensoredTerminalConfig::default();
        let config = CensoredTerminalConfig {
            optimizer: opnca_likelihood::BoundedOptimizerConfig {
                max_iterations: censored_max_iterations.max(0) as usize,
                ..defaults.optimizer
            },
            shortlist_size: censored_shortlist_size.max(0) as usize,
            tile_size: censored_tile_size.max(0) as usize,
            min_observed: censored_min_observed.max(0) as usize,
            exclude_tmax: terminal_exclude_tmax,
            criterion,
            ..defaults
        };
        Some(gather::CensoredOutputPolicy {
            config,
            include_observed_only,
        })
    } else {
        None
    };
    let imputation = if multiple_imputation {
        if !imputation_seed.is_finite()
            || imputation_seed < 0.0
            || imputation_seed > u64::MAX as f64
        {
            return Err(Error::from(
                "imputation_seed must be a finite nonnegative integer representable as u64",
            ));
        }
        let defaults = MultipleImputationConfig::default();
        let config = MultipleImputationConfig {
            replicates: imputation_replicates.max(0) as usize,
            seed: imputation_seed as u64,
            replicate_tile_size: imputation_tile_size.max(0) as usize,
            sensitivity_shifts: to_f64_vec(&imputation_sensitivity_shifts),
            optimizer: opnca_likelihood::BoundedOptimizerConfig {
                max_iterations: imputation_max_iterations.max(0) as usize,
                ..defaults.optimizer
            },
        };
        config
            .validate()
            .map_err(|error| Error::from(error.to_string()))?;
        Some(gather::ImputationOutputPolicy {
            config,
            include_observed_only,
            impute_blq,
        })
    } else {
        None
    };

    let exposure_strategy = match exposure_engine {
        "fused" => opnca_policy::ExposureStrategy::Fused,
        "blocked" => opnca_policy::ExposureStrategy::Blocked,
        other => {
            return Err(Error::from(format!(
                "unknown exposure_engine {other:?}, expected \"fused\" or \"blocked\""
            )))
        }
    };
    if exposure_strategy != opnca_policy::ExposureStrategy::Fused {
        if engine != "tensor" {
            return Err(Error::from(
                "exposure_engine = \"blocked\" only applies to engine = \"tensor\" (the reference engine has its own independent exposure implementation)",
            ));
        }
        if censored.is_some() || imputation.is_some() {
            return Err(Error::from(
                "exposure_engine = \"blocked\" is not wired into the censored-lognormal or multiple-imputation paths; use exposure_engine = \"fused\" (the default) with these modes",
            ));
        }
    }

    let results = match engine {
        "tensor" => {
            let eng = TensorEngine::new(NdarrayBackend);
            match (&imputation, &censored) {
                (Some(policy), _) => gather::gather_tensor_imputed_chunked(
                    &eng,
                    &cols,
                    &units,
                    &metric_ids,
                    &integration,
                    &terminal,
                    &route_policy,
                    &blq_policy,
                    missingness,
                    policy,
                    &memory_policy,
                ),
                (None, Some(policy)) => gather::gather_tensor_censored_chunked(
                    &eng,
                    &cols,
                    &units,
                    &metric_ids,
                    &integration,
                    &terminal,
                    &route_policy,
                    &blq_policy,
                    missingness,
                    policy,
                    &memory_policy,
                ),
                (None, None) => gather::gather_tensor_chunked_with_strategy(
                    &eng,
                    &cols,
                    &units,
                    &metric_ids,
                    &integration,
                    &terminal,
                    &route_policy,
                    &blq_policy,
                    missingness,
                    &memory_policy,
                    exposure_strategy,
                ),
            }
            .map_err(|e| Error::from(e.to_string()))?
        }
        "reference" => {
            if censored.is_some() || imputation.is_some() {
                return Err(Error::from(
                    "censored-lognormal and multiple-imputation outputs are tensor production modes; reference model fits are validation controls",
                ));
            }
            let mode = parse_reference_terminal(reference_terminal)?;
            let label = match mode {
                ReferenceTerminalMode::RefitEachSuffix => "reference:refit",
                ReferenceTerminalMode::RollingSufficientStatistics => "reference:rolling",
            };
            let eng = ReferenceEngine::new(mode);
            gather::gather_reference_chunked(
                &eng,
                &cols,
                &units,
                &metric_ids,
                &integration,
                &terminal,
                &route_policy,
                &blq_policy,
                missingness,
                label,
                &memory_policy,
            )
            .map_err(|e| Error::from(e.to_string()))?
        }
        other => {
            return Err(Error::from(format!(
                "unknown engine {other:?}, expected \"tensor\" or \"reference\""
            )))
        }
    };

    let profile_ids = first_seen_ids(&cols.ids);
    results_to_list(&profile_ids, &results)
}

/// Distinct ids in order of first appearance, in time linear in the number of rows.
fn first_seen_ids(ids: &[String]) -> Vec<String> {
    let mut seen = std::collections::HashSet::new();
    let mut out = Vec::new();
    for id in ids {
        if seen.insert(id.as_str()) {
            out.push(id.clone());
        }
    }
    out
}

#[cfg(test)]
mod first_seen_ids_tests {
    use super::first_seen_ids;

    #[test]
    fn keeps_first_appearance_order_with_interleaved_repeats() {
        let ids: Vec<String> = ["b", "a", "b", "c", "a", "c", "d"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        assert_eq!(first_seen_ids(&ids), ["b", "a", "c", "d"]);
    }

    #[test]
    fn handles_many_profiles() {
        let ids: Vec<String> = (0..20_000)
            .flat_map(|p| (0..11).map(move |_| format!("S{p}")))
            .collect();
        let out = first_seen_ids(&ids);
        assert_eq!(out.len(), 20_000);
        assert_eq!(out[0], "S0");
        assert_eq!(out[19_999], "S19999");
    }
}

/// `validate_engines()`'s Rust half: run both engines on the *user's own* batch (not a
/// synthetic battery) across every currently-supported metric, one batch-level call
/// per engine, and report per-profile-per-metric agreement.
/// @noRd
#[extendr]
#[allow(clippy::too_many_arguments)]
fn rust_validate_engines(
    ids: Strings,
    actual_time: Doubles,
    concentration: Doubles,
    dose: Doubles,
    route: Strings,
    lloq: Nullable<Doubles>,
    compatibility: &str,
    concentration_unit: &str,
    time_unit: &str,
    dose_unit: &str,
) -> extendr_api::Result<List> {
    let units = parse_units(concentration_unit, time_unit, dose_unit)?;
    let batch = build_batch(
        &ids,
        &actual_time,
        &concentration,
        &dose,
        &route,
        Nullable::Null,
        lloq,
        Nullable::Null,
        Nullable::Null,
        Nullable::Null,
        Nullable::Null,
        &units,
    )?;

    let all_metrics: Vec<MetricId> = [
        MetricId::Cmax,
        MetricId::Tmax,
        MetricId::Cmin,
        MetricId::Tmin,
        MetricId::Clast,
        MetricId::Tlast,
        MetricId::AucLast,
        MetricId::AumcLast,
        MetricId::LambdaZ,
        MetricId::HalfLife,
        MetricId::AucInfObs,
        MetricId::AucInfPred,
        MetricId::PctAucExtrapolated,
        MetricId::Cl,
        MetricId::Vz,
        MetricId::MrtInf,
        MetricId::Vss,
        MetricId::CmaxDoseNormalized,
        MetricId::AucLastDoseNormalized,
    ]
    .to_vec();

    let integration = IntegrationPolicy {
        method: IntegrationMethod::LinearUpLogDown,
        bridge_missing: true,
        actual_time_required: true,
        aumc_linear_rule: opnca_policy::AumcLinearRule::default(),
        iv_bolus_c0: opnca_policy::IvBolusC0Policy::default(),
    };
    let terminal = build_terminal_policy(3, 1e-4, false, true, None, None, None, compatibility)?;
    let route_policy = RoutePolicy {
        require_identifiable_systemic_volume: true,
    };
    let blq_policy = conventional_blq_policy();

    let tensor_engine = TensorEngine::new(NdarrayBackend);
    let tensor_out = gather::gather_tensor(
        &tensor_engine,
        &batch,
        &all_metrics,
        &integration,
        &terminal,
        &route_policy,
        &blq_policy,
        MissingnessPolicy::ExcludeAndBridge,
    )
    .map_err(|e| Error::from(e.to_string()))?;

    let reference_engine = ReferenceEngine::new(ReferenceTerminalMode::RollingSufficientStatistics);
    let reference_out = gather::gather_reference(
        &reference_engine,
        &batch,
        &all_metrics,
        &integration,
        &terminal,
        &route_policy,
        &blq_policy,
        MissingnessPolicy::ExcludeAndBridge,
        "reference:rolling",
    )
    .map_err(|e| Error::from(e.to_string()))?;

    let profile_ids: Vec<String> = batch
        .metadata
        .profile_ids
        .iter()
        .map(|p| p.0.clone())
        .collect();

    let mut profile_col = Vec::new();
    let mut metric_col = Vec::new();
    let mut tensor_col = Vec::new();
    let mut reference_col = Vec::new();
    let mut agree_col = Vec::new();

    for (i, pid) in profile_ids.iter().enumerate() {
        for (t, r) in tensor_out[i].iter().zip(reference_out[i].iter()) {
            profile_col.push(pid.clone());
            metric_col.push(metric_id::token(t.metric).to_string());
            let tv = t.value.unwrap_or(f64::NAN);
            let rv = r.value.unwrap_or(f64::NAN);
            tensor_col.push(tv);
            reference_col.push(rv);
            let agree = if tv.is_nan() && rv.is_nan() {
                true
            } else {
                (tv - rv).abs() <= 1e-6 * tv.abs().max(rv.abs()).max(1.0)
            };
            agree_col.push(agree);
        }
    }

    List::from_names_and_values(
        ["profile_id", "metric", "tensor", "reference", "agree"],
        [
            Robj::from(profile_col),
            Robj::from(metric_col),
            Robj::from(tensor_col),
            Robj::from(reference_col),
            Robj::from(agree_col),
        ],
    )
}

/// `terminal_candidates()`'s Rust half: the full terminal-suffix candidate frontier
/// for every profile, one batch-level call (looping over profiles happens inside this
/// single Rust call, not driven from R). Sourced from the reference engine (rolling
/// mode) for the same reason `opnca-cli explain` is — the tensor engine has no public
/// per-candidate-frontier type yet, only the final selected `TerminalMetricsBatch`.
/// @noRd
#[extendr]
#[allow(clippy::too_many_arguments)]
fn rust_terminal_candidates(
    ids: Strings,
    actual_time: Doubles,
    concentration: Doubles,
    dose: Doubles,
    route: Strings,
    lloq: Nullable<Doubles>,
    reference_terminal: &str,
    terminal_exclude_tmax: bool,
    concentration_unit: &str,
    time_unit: &str,
    dose_unit: &str,
) -> extendr_api::Result<List> {
    let units = parse_units(concentration_unit, time_unit, dose_unit)?;
    let batch = build_batch(
        &ids,
        &actual_time,
        &concentration,
        &dose,
        &route,
        Nullable::Null,
        lloq,
        Nullable::Null,
        Nullable::Null,
        Nullable::Null,
        Nullable::Null,
        &units,
    )?;
    let mode = parse_reference_terminal(reference_terminal)?;
    let engine = ReferenceEngine::new(mode);

    let profile_ids: Vec<String> = batch
        .metadata
        .profile_ids
        .iter()
        .map(|p| p.0.clone())
        .collect();

    let mut profile_col = Vec::new();
    let mut start_time_col = Vec::new();
    let mut n_col = Vec::new();
    let mut lambda_z_col = Vec::new();
    let mut r2_col = Vec::new();
    let mut adjusted_r2_col = Vec::new();

    for (i, pid) in profile_ids.iter().enumerate() {
        let (points, candidates) =
            engine.terminal_candidate_frontier(&batch, i, terminal_exclude_tmax);
        for c in &candidates {
            profile_col.push(pid.clone());
            start_time_col.push(points[c.start].time);
            n_col.push(c.n as f64);
            lambda_z_col.push(-c.slope);
            r2_col.push(c.r2);
            adjusted_r2_col.push(c.adjusted_r2);
        }
    }

    List::from_names_and_values(
        [
            "profile_id",
            "start_time",
            "n",
            "lambda_z",
            "r2",
            "adjusted_r2",
        ],
        [
            Robj::from(profile_col),
            Robj::from(start_time_col),
            Robj::from(n_col),
            Robj::from(lambda_z_col),
            Robj::from(r2_col),
            Robj::from(adjusted_r2_col),
        ],
    )
}

/// `benchmark_opnca()`'s Rust half: the same three-condition wall-clock approach as
/// `opnca-cli`'s `benchmark` command (`crates/opnca-cli/src/commands/benchmark.rs`) —
/// deliberately not a Criterion replacement, see that file's module doc — reimplemented
/// here rather than shared, since it's a thin CLI/R-specific harness, not core
/// algorithm code.
/// @noRd
#[extendr]
fn rust_benchmark_opnca(
    engines: Strings,
    reference_terminal: Strings,
    profiles: Doubles,
    samples: Doubles,
    iterations: i32,
) -> extendr_api::Result<List> {
    use std::time::Instant;

    fn time_it<F: FnMut()>(iterations: usize, mut f: F) -> f64 {
        for _ in 0..3 {
            f();
        }
        let start = Instant::now();
        for _ in 0..iterations {
            f();
        }
        start.elapsed().as_secs_f64() * 1000.0 / iterations as f64
    }

    let integration = IntegrationPolicy {
        method: IntegrationMethod::LogDown,
        bridge_missing: true,
        actual_time_required: true,
        aumc_linear_rule: opnca_policy::AumcLinearRule::default(),
        iv_bolus_c0: opnca_policy::IvBolusC0Policy::default(),
    };
    let terminal = TerminalSelectionPolicy {
        min_points: 3,
        adjusted_r2_tolerance: 1e-4,
        exclude_tmax: false,
        require_positive_lambda: true,
        min_adjusted_r2: None,
        min_half_life_span: None,
        max_auc_extrapolated_pct: None,
        estimator: TerminalEstimator::Ols,
        compatibility: CompatibilityMode::Pknca,
    };

    let engine_tokens = to_string_vec(&engines);
    let mode_tokens = to_string_vec(&reference_terminal);
    let iterations = iterations.max(1) as usize;

    let mut conditions: Vec<String> = Vec::new();
    if engine_tokens.iter().any(|e| e == "tensor") {
        conditions.push("tensor".to_string());
    }
    if engine_tokens.iter().any(|e| e == "reference") {
        for m in &mode_tokens {
            match m.as_str() {
                "refit" => conditions.push("reference:refit".to_string()),
                "rolling" => conditions.push("reference:rolling".to_string()),
                other => return Err(Error::from(format!("unknown reference_terminal {other:?}"))),
            }
        }
    }

    let mut condition_col = Vec::new();
    let mut profiles_col = Vec::new();
    let mut samples_col = Vec::new();
    let mut mean_ms_col = Vec::new();

    for &n_profiles_f in to_f64_vec(&profiles).iter() {
        let n_profiles = n_profiles_f as usize;
        for &n_time_f in to_f64_vec(&samples).iter() {
            let n_time = n_time_f as usize;
            let batch = input::synthetic_batch(n_profiles, n_time);
            for condition in &conditions {
                let mean_ms = match condition.as_str() {
                    "tensor" => {
                        let engine = TensorEngine::new(NdarrayBackend);
                        time_it(iterations, || {
                            engine
                                .compute_terminal_metrics(&batch, &integration, &terminal)
                                .unwrap();
                        })
                    }
                    "reference:refit" => {
                        let engine = ReferenceEngine::new(ReferenceTerminalMode::RefitEachSuffix);
                        time_it(iterations, || {
                            engine.compute_terminal(&batch, &integration, &terminal);
                        })
                    }
                    "reference:rolling" => {
                        let engine = ReferenceEngine::new(
                            ReferenceTerminalMode::RollingSufficientStatistics,
                        );
                        time_it(iterations, || {
                            engine.compute_terminal(&batch, &integration, &terminal);
                        })
                    }
                    other => return Err(Error::from(format!("unknown condition {other:?}"))),
                };
                condition_col.push(condition.clone());
                profiles_col.push(n_profiles_f);
                samples_col.push(n_time_f);
                mean_ms_col.push(mean_ms);
            }
        }
    }

    List::from_names_and_values(
        ["condition", "profiles", "samples", "mean_ms"],
        [
            Robj::from(condition_col),
            Robj::from(profiles_col),
            Robj::from(samples_col),
            Robj::from(mean_ms_col),
        ],
    )
}

/// `opnca_bioequivalence()`'s Rust half: single batch-level call for crossover/parallel BE.
/// @noRd
#[extendr]
#[allow(clippy::too_many_arguments)]
fn rust_bioequivalence(
    ids: Strings,
    actual_time: Doubles,
    concentration: Doubles,
    dose: Doubles,
    route: Strings,
    lloq: Nullable<Doubles>,
    blq: Nullable<Logicals>,
    missing: Nullable<Logicals>,
    excluded: Nullable<Logicals>,
    blq_predose: &str,
    blq_postdose: &str,
    blq_terminal: &str,
    missingness: &str,
    integration_method: &str,
    iv_bolus_c0: &str,
    periods: Doubles,
    treatments: Strings,
    sequences: Nullable<Strings>,
    subjects: Nullable<Strings>,
    design_type: &str,
    design_file: Nullable<&str>,
    test_treatments: Nullable<Strings>,
    metrics: Strings,
    alpha: f64,
    lower_limit: f64,
    upper_limit: f64,
    rba_alpha: f64,
    joint: bool,
    bootstrap: bool,
    bootstrap_replicates: i32,
    bootstrap_seed: f64,
    sensitivity: bool,
    engine: &str,
    concentration_unit: &str,
    time_unit: &str,
    dose_unit: &str,
) -> extendr_api::Result<List> {
    let units = parse_units(concentration_unit, time_unit, dose_unit)?;
    let exposure = parse_exposure_spec(
        integration_method,
        iv_bolus_c0,
        blq_predose,
        blq_postdose,
        blq_terminal,
        missingness,
    )?;
    let excluded_flags: Option<Vec<bool>> = match &excluded {
        Nullable::NotNull(v) => Some(to_bool_vec(v, "excluded")?),
        Nullable::Null => None,
    };
    let batch = build_batch(
        &ids,
        &actual_time,
        &concentration,
        &dose,
        &route,
        Nullable::Null,
        lloq,
        Nullable::Null,
        blq,
        missing,
        excluded,
        &units,
    )?;
    // A profile (subject x period) whose every observation is excluded has no exposure, and an
    // excluded row must not define a period's treatment or sequence. Such a profile is left out
    // of the analysis and listed in `excluded_profiles`; nothing is reassigned or imputed, and a
    // subject left without a required period is refused by the design check below.
    let all_profile_ids: Vec<String> = batch
        .metadata
        .profile_ids
        .iter()
        .map(|p| p.0.clone())
        .collect();
    let (batch, fully_excluded) = batch.without_fully_excluded_profiles();
    let excluded_profile_ids: Vec<String> = fully_excluded
        .iter()
        .map(|&i| all_profile_ids[i].clone())
        .collect();
    let tensor_engine =
        opnca_tensor_engine::TensorEngine::new(opnca_backend_ndarray::NdarrayBackend);
    let reference_engine = opnca_reference_engine::ReferenceEngine::new(
        opnca_reference_engine::ReferenceTerminalMode::RollingSufficientStatistics,
    );

    let design_file_path: Option<&str> = match design_file {
        Nullable::NotNull(p) => Some(p),
        Nullable::Null => None,
    };

    let parsed_design_type = if design_file_path.is_none() {
        Some(
            match design_type
                .to_lowercase()
                .replace(['-', '_', ' '], "")
                .as_str()
            {
                "2x2" | "twobytwo" => opnca_types::CrossoverDesignType::TwoByTwo,
                "2x4" | "replicatedtwobyfour" => {
                    opnca_types::CrossoverDesignType::ReplicatedTwoByFour
                }
                "parallel" => opnca_types::CrossoverDesignType::Parallel,
                "williams" | "williamsfourbyfour" => {
                    opnca_types::CrossoverDesignType::WilliamsFourByFour
                }
                other => {
                    return Err(Error::from(format!(
                        "unknown design_type {other:?}, expected 2x2, 2x4, parallel, or williams"
                    )))
                }
            },
        )
    } else {
        None
    };

    let raw_ids = to_string_vec(&ids);
    let raw_periods = to_f64_vec(&periods);
    let raw_treatments = to_string_vec(&treatments);
    let raw_sequences = match sequences {
        Nullable::NotNull(s) => Some(to_string_vec(&s)),
        Nullable::Null => None,
    };
    let raw_subjects = match subjects {
        Nullable::NotNull(s) => Some(to_string_vec(&s)),
        Nullable::Null => None,
    };

    let mut prof_subject_ids = Vec::with_capacity(batch.metadata.profile_ids.len());
    let mut prof_periods = Vec::with_capacity(batch.metadata.profile_ids.len());
    let mut prof_treatments = Vec::with_capacity(batch.metadata.profile_ids.len());
    let mut prof_sequences = raw_sequences
        .as_ref()
        .map(|_| Vec::with_capacity(batch.metadata.profile_ids.len()));

    for pid in &batch.metadata.profile_ids {
        // Subject, period, treatment and sequence come from the profile's first RETAINED row,
        // so an excluded row (a withdrawn record, a mislabelled predose) never defines them.
        let rows_of_profile = || {
            raw_ids
                .iter()
                .enumerate()
                .filter(|(_, id)| *id == &pid.0)
                .map(|(i, _)| i)
        };
        let first_retained =
            rows_of_profile().find(|&i| !excluded_flags.as_ref().is_some_and(|flags| flags[i]));
        if let Some(r_idx) = first_retained.or_else(|| rows_of_profile().next()) {
            let subj = if let Some(subjs) = &raw_subjects {
                subjs[r_idx].clone()
            } else {
                pid.0.clone()
            };
            prof_subject_ids.push(subj);
            prof_periods.push(raw_periods[r_idx] as usize);
            prof_treatments.push(raw_treatments[r_idx].clone());
            if let (Some(seqs), Some(raw_seqs)) = (prof_sequences.as_mut(), raw_sequences.as_ref())
            {
                seqs.push(raw_seqs[r_idx].clone());
            }
        } else {
            return Err(Error::from(format!(
                "failed to match batch profile ID {:?} in crossover mapping",
                pid.0
            )));
        }
    }

    let custom_design: Option<opnca_types::CustomCrossoverDesign> = match design_file_path {
        Some(path) => Some(
            opnca_io::design::load_custom_design(std::path::Path::new(path))
                .map_err(|e| Error::from(e.to_string()))?,
        ),
        None => None,
    };

    let design = if let Some(custom) = &custom_design {
        opnca_io::stats::build_custom_crossover_design(
            &prof_subject_ids,
            &prof_periods,
            &prof_treatments,
            custom,
            design_file_path.unwrap_or("design_file"),
        )
        .map_err(|e| Error::from(e.to_string()))?
    } else {
        let design_input = opnca_io::stats::CrossoverDesignInput {
            design_type: parsed_design_type
                .expect("parsed_design_type is Some whenever design_file_path is None"),
            profile_ids: batch.metadata.profile_ids.clone(),
            subject_ids: prof_subject_ids,
            periods: prof_periods,
            treatments: prof_treatments,
            sequences: prof_sequences,
        };
        opnca_io::stats::build_crossover_design(&design_input)
            .map_err(|e| Error::from(e.to_string()))?
    };

    if custom_design.is_some() && (joint || bootstrap || sensitivity) {
        return Err(Error::from(
            "joint, bootstrap, and sensitivity are not yet supported for custom designs \
             (design_file); rerun without them, or without design_file for a canonical design"
                .to_string(),
        ));
    }

    let parsed_metrics = parse_metrics(&to_string_vec(&metrics))?;
    let criteria = opnca_types::BioequivalenceCriteria {
        lower_limit,
        upper_limit,
        alpha,
        rba_alpha,
    };

    let mut metric_col = Vec::new();
    let mut reference_treatment_col = Vec::new();
    let mut test_treatment_col = Vec::new();
    let mut gmr_col = Vec::new();
    let mut log_diff_col = Vec::new();
    let mut se_col = Vec::new();
    let mut ci_lower_col = Vec::new();
    let mut ci_upper_col = Vec::new();
    let mut intra_cv_col = Vec::new();
    let mut variance_col = Vec::new();
    let mut df_col = Vec::new();
    let mut p_value_col = Vec::new();
    let mut is_be_col = Vec::new();
    let mut rsabe_applicable_col = Vec::new();
    let mut rsabe_passed_col = Vec::new();
    let mut rba_alpha_col = Vec::new();
    let mut rba_ci_lower_col = Vec::new();
    let mut rba_ci_upper_col = Vec::new();
    let mut p_value_difference_col = Vec::new();
    let mut is_significantly_different_col = Vec::new();

    let requested_test_treatments: Vec<String> = match test_treatments {
        Nullable::NotNull(t) => to_string_vec(&t),
        Nullable::Null => Vec::new(),
    };

    let mut evaluate_one = |reference_treatment: &str,
                            test_treatment: &str,
                            m: opnca_types::MetricId|
     -> extendr_api::Result<()> {
        let raw = if let Some(_custom) = &custom_design {
            match engine {
                "reference" => {
                    opnca_reference_engine::bioequivalence::evaluate_custom_crossover_bioequivalence_reference(
                        &reference_engine, &batch, &design, reference_treatment, test_treatment, &criteria, m, &exposure,
                    )
                    .map_err(|e| Error::from(e.to_string()))?
                }
                _ => opnca_tensor_engine::bioequivalence::evaluate_custom_crossover_bioequivalence(
                    &tensor_engine, &batch, &design, reference_treatment, test_treatment, &criteria, m, &exposure,
                )
                .map_err(|e| Error::from(e.to_string()))?,
            }
        } else {
            match engine {
                "reference" => {
                    opnca_reference_engine::bioequivalence::evaluate_bioequivalence_reference(
                        &reference_engine,
                        &batch,
                        &design,
                        &criteria,
                        m,
                        &exposure,
                    )
                    .map_err(|e| Error::from(e.to_string()))?
                }
                _ => opnca_tensor_engine::bioequivalence::evaluate_bioequivalence(
                    &tensor_engine,
                    &batch,
                    &design,
                    &criteria,
                    m,
                    &exposure,
                )
                .map_err(|e| Error::from(e.to_string()))?,
            }
        };
        let s = opnca_io::stats::augment_with_difference_test(&raw, rba_alpha);

        metric_col.push(metric_id::token(s.metric).to_string());
        reference_treatment_col.push(s.reference_treatment.clone());
        test_treatment_col.push(s.test_treatment.clone());
        gmr_col.push(s.geometric_mean_ratio);
        log_diff_col.push(s.log_difference);
        se_col.push(s.se_log_difference);
        ci_lower_col.push(s.ci_lower);
        ci_upper_col.push(s.ci_upper);
        intra_cv_col.push(s.intra_subject_cv);
        variance_col.push(s.total_error_variance);
        df_col.push(s.degrees_of_freedom as f64);
        p_value_col.push(s.p_value_tost);
        is_be_col.push(s.is_be_regulatory);
        rsabe_applicable_col.push(s.rsabe_applicable);
        rsabe_passed_col.push(s.rsabe_passed.unwrap_or(false));
        rba_alpha_col.push(s.rba_alpha);
        rba_ci_lower_col.push(s.rba_ci_lower);
        rba_ci_upper_col.push(s.rba_ci_upper);
        p_value_difference_col.push(s.p_value_difference);
        is_significantly_different_col.push(s.is_significantly_different);
        Ok(())
    };

    if let Some(custom) = &custom_design {
        let treatments_to_test: Vec<String> = if requested_test_treatments.is_empty() {
            custom
                .treatments
                .iter()
                .filter(|t| **t != custom.reference_treatment)
                .cloned()
                .collect()
        } else {
            requested_test_treatments.clone()
        };
        if treatments_to_test.is_empty() {
            return Err(Error::from(format!(
                "design {:?} declares no non-reference treatments to compare against {:?}",
                custom.name, custom.reference_treatment
            )));
        }
        for test_treatment in &treatments_to_test {
            for &m in &parsed_metrics {
                evaluate_one(&custom.reference_treatment, test_treatment, m)?;
            }
        }
    } else {
        for &m in &parsed_metrics {
            evaluate_one("R", "T", m)?;
        }
    }

    let summaries_list = List::from_names_and_values(
        [
            "metric",
            "reference_treatment",
            "test_treatment",
            "gmr",
            "log_diff",
            "se_log_diff",
            "ci_lower",
            "ci_upper",
            "intra_subject_cv",
            "total_error_variance",
            "df",
            "p_value_tost",
            "is_be_regulatory",
            "rsabe_applicable",
            "rsabe_passed",
            "rba_alpha",
            "rba_ci_lower",
            "rba_ci_upper",
            "p_value_difference",
            "is_significantly_different",
        ],
        [
            Robj::from(metric_col),
            Robj::from(reference_treatment_col),
            Robj::from(test_treatment_col),
            Robj::from(gmr_col),
            Robj::from(log_diff_col),
            Robj::from(se_col),
            Robj::from(ci_lower_col),
            Robj::from(ci_upper_col),
            Robj::from(intra_cv_col),
            Robj::from(variance_col),
            Robj::from(df_col),
            Robj::from(p_value_col),
            Robj::from(is_be_col),
            Robj::from(rsabe_applicable_col),
            Robj::from(rsabe_passed_col),
            Robj::from(rba_alpha_col),
            Robj::from(rba_ci_lower_col),
            Robj::from(rba_ci_upper_col),
            Robj::from(p_value_difference_col),
            Robj::from(is_significantly_different_col),
        ],
    )?;

    let joint_list = if joint {
        let j = opnca_tensor_engine::bioequivalence::evaluate_joint_bioequivalence(
            &tensor_engine,
            &batch,
            &design,
            &criteria,
            &exposure,
        )
        .map_err(|e| Error::from(e.to_string()))?;
        List::from_names_and_values(
            [
                "joint_passed",
                "hotelling_f_stat",
                "joint_p_value",
                "correlation_auc_cmax",
            ],
            [
                Robj::from(j.joint_passed),
                Robj::from(j.hotelling_f_stat),
                Robj::from(j.joint_p_value),
                Robj::from(j.correlation_auc_cmax),
            ],
        )?
    } else {
        List::new(0)
    };

    let bootstrap_list = if bootstrap {
        let mut b_metric = Vec::new();
        let mut b_mean = Vec::new();
        let mut b_median = Vec::new();
        let mut b_ci_l = Vec::new();
        let mut b_ci_u = Vec::new();
        let mut b_passed = Vec::new();
        let n_rep = bootstrap_replicates.max(1) as usize;
        let seed = bootstrap_seed.max(0.0) as u64;

        for &m in &parsed_metrics {
            let b = opnca_tensor_engine::bioequivalence::wild_bootstrap_bioequivalence(
                &tensor_engine,
                &batch,
                &design,
                &criteria,
                m,
                n_rep,
                seed,
                &exposure,
            )
            .map_err(|e| Error::from(e.to_string()))?;
            b_metric.push(metric_id::token(m).to_string());
            b_mean.push(b.gmr_mean);
            b_median.push(b.gmr_median);
            b_ci_l.push(b.bootstrap_ci_lower);
            b_ci_u.push(b.bootstrap_ci_upper);
            b_passed.push(b.bootstrap_passed);
        }

        List::from_names_and_values(
            [
                "metric",
                "gmr_mean",
                "gmr_median",
                "ci_lower",
                "ci_upper",
                "bootstrap_passed",
            ],
            [
                Robj::from(b_metric),
                Robj::from(b_mean),
                Robj::from(b_median),
                Robj::from(b_ci_l),
                Robj::from(b_ci_u),
                Robj::from(b_passed),
            ],
        )?
    } else {
        List::new(0)
    };

    let sensitivity_list = if sensitivity {
        let mut s_metric = Vec::new();
        let mut s_pid = Vec::new();
        let mut s_time = Vec::new();
        let mut s_conc = Vec::new();
        let mut s_d_gmr = Vec::new();
        let mut s_d_ci = Vec::new();
        let mut s_leverage = Vec::new();

        for &m in &parsed_metrics {
            let rep = opnca_tensor_engine::bioequivalence::compute_decision_sensitivity(
                &tensor_engine,
                &batch,
                &design,
                &criteria,
                m,
                &exposure,
            )
            .map_err(|e| Error::from(e.to_string()))?;
            let m_str = metric_id::token(rep.metric).to_string();
            for s in rep.top_influential_samples {
                s_metric.push(m_str.clone());
                s_pid.push(s.profile_id.0);
                s_time.push(s.actual_time);
                s_conc.push(s.concentration);
                s_d_gmr.push(s.d_gmr_d_conc);
                s_d_ci.push(s.d_ci_width_d_conc);
                s_leverage.push(s.leverage_score);
            }
        }

        List::from_names_and_values(
            [
                "metric",
                "profile_id",
                "actual_time",
                "concentration",
                "d_gmr_d_conc",
                "d_ci_width_d_conc",
                "leverage_score",
            ],
            [
                Robj::from(s_metric),
                Robj::from(s_pid),
                Robj::from(s_time),
                Robj::from(s_conc),
                Robj::from(s_d_gmr),
                Robj::from(s_d_ci),
                Robj::from(s_leverage),
            ],
        )?
    } else {
        List::new(0)
    };

    List::from_names_and_values(
        [
            "summaries",
            "joint_summary",
            "bootstrap_summary",
            "sensitivity_report",
            "excluded_profiles",
        ],
        [
            Robj::from(summaries_list),
            Robj::from(joint_list),
            Robj::from(bootstrap_list),
            Robj::from(sensitivity_list),
            Robj::from(excluded_profile_ids),
        ],
    )
}

/// R's `NA_real_` (a NaN with payload 1954), for a value that does not exist.
const R_NA_REAL: f64 = f64::from_bits(0x7FF0_0000_0000_07A2);
/// R's `NA_integer_`.
const R_NA_INT: i32 = i32::MIN;

/// One row of `screen_outliers(group_by = )`'s per-stratum status table.
#[derive(Default)]
struct StratumStatusRow {
    tier: &'static str,
    metric: String,
    stratum: String,
    n_profiles: usize,
    status: String,
    max_occasion_cohort: Option<usize>,
    cutoff: Option<f64>,
    clean_mean: Option<f64>,
    clean_sd: Option<f64>,
    cohort_mean: Option<f64>,
}

/// `screen_outliers()`'s Rust half: multi-tiered observation, trajectory, metric, LOTO, and
/// design-independent cohort bias-sensitivity screening.
/// @noRd
#[extendr]
#[allow(clippy::too_many_arguments)]
fn rust_screen_outliers(
    ids: Strings,
    actual_time: Doubles,
    concentration: Doubles,
    dose: Doubles,
    route: Strings,
    lloq: Nullable<Doubles>,
    blq: Nullable<Logicals>,
    missing: Nullable<Logicals>,
    excluded: Nullable<Logicals>,
    integration_method: &str,
    iv_bolus_c0: &str,
    blq_predose: &str,
    blq_postdose: &str,
    blq_terminal: &str,
    missingness: &str,
    scale: &str,
    zscore_threshold: Nullable<f64>,
    mad_threshold: Nullable<f64>,
    iqr_multiplier: Nullable<f64>,
    dixon_alpha: Nullable<f64>,
    grubbs_alpha: Nullable<f64>,
    max_curvature: Nullable<f64>,
    trajectory_quantile: f64,
    metrics: Strings,
    run_observation: bool,
    run_trajectory: bool,
    run_metric: bool,
    loto_sensitivity: bool,
    bias_sensitivity: bool,
    engine: &str,
    concentration_unit: &str,
    time_unit: &str,
    dose_unit: &str,
    group_columns: Strings,
    group_values: List,
) -> extendr_api::Result<List> {
    let units = parse_units(concentration_unit, time_unit, dose_unit)?;
    let exposure = parse_exposure_spec(
        integration_method,
        iv_bolus_c0,
        blq_predose,
        blq_postdose,
        blq_terminal,
        missingness,
    )?;
    let batch = build_batch(
        &ids,
        &actual_time,
        &concentration,
        &dose,
        &route,
        Nullable::Null,
        lloq,
        Nullable::Null,
        blq,
        missing,
        excluded,
        &units,
    )?;
    // A profile that is excluded entirely contributes no data and no cohort denominator: it is
    // left out of every cohort-relative screen, and reported in the notes.
    let (batch, fully_excluded) = batch.without_fully_excluded_profiles();
    let tensor_engine = TensorEngine::new(NdarrayBackend);
    let reference_engine = ReferenceEngine::new(ReferenceTerminalMode::RollingSufficientStatistics);

    // Comparison strata (opnca#72). `None` is the pooled screen, which runs the unchanged
    // pooled operators. Membership is validated once per profile by the shared grouping code
    // (constant within a profile; a missing value is its own stratum).
    let group_columns = strings_vec(&group_columns);
    let mut group_notes: Vec<String> = Vec::new();
    let skip_note = (!fully_excluded.is_empty()).then(|| {
        format!(
            "{} fully excluded profile(s) were left out of the screen (no data, no cohort denominator)",
            fully_excluded.len()
        )
    });
    let strata: Option<opnca_types::StratumMap> = if group_columns.is_empty() {
        None
    } else {
        let values = list_of_strings(&group_values, "grouping columns")?;
        let groups = opnca_io::grouping::ProfileGroups::from_rows(
            &strings_vec(&ids),
            &group_columns,
            &values,
        )
        .map_err(|e| Error::from(e.to_string()))?;
        group_notes = groups.missing_notes();
        let pids: Vec<&str> = batch
            .metadata
            .profile_ids
            .iter()
            .map(|p| p.0.as_str())
            .collect();
        Some(
            groups
                .stratum_map(&pids, Some(&group_columns))
                .map_err(|e| Error::from(e.to_string()))?,
        )
    };
    let strata_sizes: Vec<usize> = strata.as_ref().map(|sm| sm.sizes()).unwrap_or_default();
    // One row per (tier, metric, stratum): the per-stratum status table.
    let mut status_rows: Vec<StratumStatusRow> = Vec::new();

    let outlier_scale = match scale {
        "log" => opnca_types::OutlierScale::Log,
        _ => opnca_types::OutlierScale::Identity,
    };

    let rule_config = opnca_io::outliers::PointRuleConfig {
        zscore_threshold: zscore_threshold.into(),
        mad_threshold: mad_threshold.into(),
        iqr_multiplier: iqr_multiplier.into(),
        dixon_alpha: dixon_alpha.into(),
        grubbs_alpha: grubbs_alpha.into(),
        max_curvature: max_curvature.into(),
    };
    let rules = opnca_io::outliers::build_point_rules(&rule_config);

    // 1. Observation outliers - skippable via run_observation (opnca-r issue
    // #5 follow-up: a user only wanting one tier's screening shouldn't pay
    // for, or be blocked by, the others - e.g. trajectory screening's own
    // minimum-profile-count requirement below).
    let obs_list = if run_observation {
        let obs_rep = match (&strata, engine) {
            (Some(sm), "reference") => {
                let r = opnca_reference_engine::outliers_stratified::screen_observation_outliers_stratified_reference(
                    &batch,
                    &rules,
                    outlier_scale,
                    sm,
                )
                .map_err(Error::from)?;
                for st in &r.strata {
                    status_rows.push(StratumStatusRow {
                        tier: "observation",
                        metric: String::new(),
                        stratum: sm.labels[st.stratum].clone(),
                        n_profiles: st.n_profiles,
                        status: "computed".to_string(),
                        max_occasion_cohort: Some(st.max_occasion_cohort),
                        ..Default::default()
                    });
                }
                r.report
            }
            (Some(sm), _) => {
                let r = opnca_tensor_engine::outliers_stratified::screen_observation_outliers_stratified(
                    &batch,
                    &rules,
                    outlier_scale,
                    sm,
                )
                .map_err(Error::from)?;
                for st in &r.strata {
                    status_rows.push(StratumStatusRow {
                        tier: "observation",
                        metric: String::new(),
                        stratum: sm.labels[st.stratum].clone(),
                        n_profiles: st.n_profiles,
                        status: "computed".to_string(),
                        max_occasion_cohort: Some(st.max_occasion_cohort),
                        ..Default::default()
                    });
                }
                r.report
            }
            (None, "reference") => {
                opnca_reference_engine::outliers::screen_observation_outliers_reference(
                    &batch,
                    &rules,
                    outlier_scale,
                )
            }
            (None, _) => opnca_tensor_engine::outliers::screen_observation_outliers(
                &batch,
                &rules,
                outlier_scale,
            )
            .map_err(|e| Error::from(e.to_string()))?,
        };

        let mut trg_stratum: Vec<String> = Vec::new();
        let mut trg_stratum_n: Vec<i32> = Vec::new();
        let mut trg_pid = Vec::new();
        let mut trg_time = Vec::new();
        let mut trg_conc = Vec::new();
        let mut trg_rule = Vec::new();
        let mut trg_stat = Vec::new();
        let mut trg_thresh = Vec::new();

        for trg in &obs_rep.triggers {
            if let Some(sm) = &strata {
                let st = sm.profile_stratum[trg.profile_index];
                trg_stratum.push(sm.labels[st].clone());
                trg_stratum_n.push(strata_sizes[st] as i32);
            }
            trg_pid.push(trg.profile_id.0.clone());
            trg_time.push(trg.actual_time);
            trg_conc.push(trg.concentration);
            trg_rule.push(trg.rule.clone());
            trg_stat.push(trg.test_statistic);
            trg_thresh.push(trg.threshold);
        }

        let mut names = vec![
            "profile_id",
            "actual_time",
            "concentration",
            "rule",
            "test_statistic",
            "threshold",
        ];
        let mut cols = vec![
            Robj::from(trg_pid),
            Robj::from(trg_time),
            Robj::from(trg_conc),
            Robj::from(trg_rule),
            Robj::from(trg_stat),
            Robj::from(trg_thresh),
        ];
        if strata.is_some() {
            names.extend(["stratum", "stratum_n_profiles"]);
            cols.extend([Robj::from(trg_stratum), Robj::from(trg_stratum_n)]);
        }
        List::from_names_and_values(names, cols)?
    } else {
        List::new(0)
    };

    // 2. Trajectory outliers - skippable via run_trajectory.
    let traj_list = if run_trajectory {
        let mut traj_strata = None;
        let traj_rep = match (&strata, engine) {
            (Some(sm), "reference") => {
                let r = opnca_reference_engine::outliers_stratified::detect_trajectory_outliers_stratified_reference(
                    &reference_engine,
                    &batch,
                    trajectory_quantile,
                    outlier_scale,
                    &exposure,
                    sm,
                )
                .map_err(Error::from)?;
                traj_strata = Some(r.strata);
                r.report
            }
            (Some(sm), _) => {
                let r = opnca_tensor_engine::outliers_stratified::detect_trajectory_outliers_stratified(
                    &tensor_engine,
                    &batch,
                    trajectory_quantile,
                    outlier_scale,
                    &exposure,
                    sm,
                )
                .map_err(Error::from)?;
                traj_strata = Some(r.strata);
                r.report
            }
            (None, "reference") => {
                opnca_reference_engine::outliers::detect_trajectory_outliers_reference(
                    &reference_engine,
                    &batch,
                    trajectory_quantile,
                    outlier_scale,
                    &exposure,
                )
                .map_err(|e| Error::from(e.to_string()))?
            }
            (None, _) => opnca_tensor_engine::outliers::detect_trajectory_outliers(
                &tensor_engine,
                &batch,
                trajectory_quantile,
                outlier_scale,
                &exposure,
            )
            .map_err(|e| Error::from(e.to_string()))?,
        };
        let mut traj_stratum: Vec<String> = Vec::new();
        let mut traj_stratum_n: Vec<i32> = Vec::new();
        let mut traj_stratum_status: Vec<String> = Vec::new();
        if let (Some(sm), Some(ts)) = (&strata, &traj_strata) {
            for st in ts {
                status_rows.push(StratumStatusRow {
                    tier: "trajectory",
                    metric: String::new(),
                    stratum: sm.labels[st.stratum].clone(),
                    n_profiles: st.n_profiles,
                    status: st.status.name().to_string(),
                    cutoff: st.cutoff,
                    ..Default::default()
                });
            }
            for p in 0..batch.metadata.profile_ids.len() {
                let s = sm.profile_stratum[p];
                traj_stratum.push(sm.labels[s].clone());
                traj_stratum_n.push(strata_sizes[s] as i32);
                traj_stratum_status.push(ts[s].status.name().to_string());
            }
        }

        let mut traj_pid = Vec::new();
        let mut traj_dist = Vec::new();
        let mut traj_flag = Vec::new();
        let mut traj_loto = Vec::new();

        for (i, pid) in batch.metadata.profile_ids.iter().enumerate() {
            traj_pid.push(pid.0.clone());
            traj_dist.push(traj_rep.mahalanobis_distance.get(i).copied().unwrap_or(0.0));
            traj_flag.push(traj_rep.flagged_profiles.get(i).copied().unwrap_or(false));
            traj_loto.push(traj_rep.max_loto_auc_swing.get(i).copied().unwrap_or(0.0));
        }

        let mut names = vec![
            "profile_id",
            "mahalanobis_distance",
            "flagged_trajectory",
            "max_loto_auc_swing",
        ];
        let mut cols = vec![
            Robj::from(traj_pid),
            Robj::from(traj_dist),
            Robj::from(traj_flag),
            Robj::from(traj_loto),
        ];
        if strata.is_some() {
            names.extend(["stratum", "stratum_n_profiles", "stratum_status"]);
            cols.extend([
                Robj::from(traj_stratum),
                Robj::from(traj_stratum_n),
                Robj::from(traj_stratum_status),
            ]);
        }
        List::from_names_and_values(names, cols)?
    } else {
        List::new(0)
    };

    // 3. Metric outliers - skippable via run_metric. `parsed_metrics` itself
    // stays unconditional: tiers 4/5 below (loto_sensitivity/bias_sensitivity)
    // read it independently of whether this tier's own list is built.
    let parsed_metrics = parse_metrics(&to_string_vec(&metrics))?;
    if let Some(bad) = parsed_metrics.iter().find(|m| {
        !matches!(
            m,
            MetricId::AucLast | MetricId::Cmax | MetricId::Clast | MetricId::Tmax
        )
    }) {
        return Err(Error::from(format!(
            "metric {} is not supported for outlier screening; use auclast, cmax, clast or tmax",
            metric_id::token(*bad)
        )));
    }
    let metric_list = if run_metric {
        let mut m_stratum: Vec<String> = Vec::new();
        let mut m_stratum_n: Vec<i32> = Vec::new();
        let mut m_metric = Vec::new();
        let mut m_pid = Vec::new();
        let mut m_val = Vec::new();
        let mut m_rule = Vec::new();
        let mut m_stat = Vec::new();
        let mut m_thresh = Vec::new();

        for &m in &parsed_metrics {
            let vals = match engine {
                "reference" => reference_engine.profile_metric_values(&batch, m, &exposure),
                _ => tensor_engine.profile_metric_values(&batch, m, &exposure),
            }
            .map_err(Error::from)?;
            let triggers = match (&strata, engine) {
                (Some(sm), eng) => {
                    let r = if eng == "reference" {
                        opnca_reference_engine::outliers_stratified::screen_metric_outliers_stratified_reference(
                            &vals,
                            &batch.metadata.profile_ids,
                            m,
                            &rules,
                            outlier_scale,
                            sm,
                        )
                    } else {
                        opnca_tensor_engine::outliers_stratified::screen_metric_outliers_stratified(
                            &vals,
                            &batch.metadata.profile_ids,
                            m,
                            &rules,
                            outlier_scale,
                            sm,
                        )
                    }
                    .map_err(Error::from)?;
                    for st in &r.strata {
                        status_rows.push(StratumStatusRow {
                            tier: "metric",
                            metric: metric_id::token(m).to_string(),
                            stratum: sm.labels[st.stratum].clone(),
                            n_profiles: st.n_profiles,
                            status: "computed".to_string(),
                            clean_mean: st.clean_mean.is_finite().then_some(st.clean_mean),
                            clean_sd: st.clean_sd.is_finite().then_some(st.clean_sd),
                            ..Default::default()
                        });
                    }
                    r.triggers
                }
                (None, "reference") => {
                    opnca_reference_engine::outliers::screen_metric_outliers_reference(
                        &vals,
                        &batch.metadata.profile_ids,
                        m,
                        &rules,
                        outlier_scale,
                    )
                    .map_err(|e| Error::from(e.to_string()))?
                    .triggers
                }
                (None, _) => {
                    opnca_tensor_engine::outliers::screen_metric_outliers(
                        &vals,
                        &batch.metadata.profile_ids,
                        m,
                        &rules,
                        outlier_scale,
                    )
                    .map_err(|e| Error::from(e.to_string()))?
                    .triggers
                }
            };
            let m_str = metric_id::token(m).to_string();
            for trg in triggers {
                if let Some(sm) = &strata {
                    let st = sm.profile_stratum[trg.profile_index];
                    m_stratum.push(sm.labels[st].clone());
                    m_stratum_n.push(strata_sizes[st] as i32);
                }
                m_metric.push(m_str.clone());
                m_pid.push(trg.profile_id.0);
                m_val.push(trg.value);
                m_rule.push(trg.rule);
                m_stat.push(trg.test_statistic);
                m_thresh.push(trg.threshold);
            }
        }

        let mut names = vec![
            "metric",
            "profile_id",
            "value",
            "rule",
            "test_statistic",
            "threshold",
        ];
        let mut cols = vec![
            Robj::from(m_metric),
            Robj::from(m_pid),
            Robj::from(m_val),
            Robj::from(m_rule),
            Robj::from(m_stat),
            Robj::from(m_thresh),
        ];
        if strata.is_some() {
            names.extend(["stratum", "stratum_n_profiles"]);
            cols.extend([Robj::from(m_stratum), Robj::from(m_stratum_n)]);
        }
        List::from_names_and_values(names, cols)?
    } else {
        List::new(0)
    };

    // 4. Sensitivity & LOTO
    let sensitivity_list =
        if loto_sensitivity {
            let mut sens_metric = Vec::new();
            let mut sens_pid = Vec::new();
            let mut sens_time = Vec::new();
            let mut sens_conc = Vec::new();
            let mut sens_deriv = Vec::new();
            let mut sens_loto = Vec::new();
            let mut sens_is_max = Vec::new();

            let (n_profiles, n_time) = batch.concentration.dim();

            // Sensitivity/LOTO is defined for cmax, tmax and auclast; clast is skipped.
            for &m in parsed_metrics.iter().filter(|m| **m != MetricId::Clast) {
                let rep = match engine {
                "reference" => {
                    opnca_reference_engine::outliers::compute_metric_sensitivity_and_loto_reference(
                        &reference_engine, &batch, m, &exposure,
                    )
                    .map_err(|e| Error::from(e.to_string()))?
                }
                _ => opnca_tensor_engine::outliers::compute_metric_sensitivity_and_loto(
                    &tensor_engine, &batch, m, &exposure,
                )
                .map_err(|e| Error::from(e.to_string()))?,
            };
                let m_str = metric_id::token(rep.metric).to_string();

                for p in 0..n_profiles {
                    let pid_str = batch.metadata.profile_ids[p].0.clone();
                    let max_t = rep.max_leverage_time_indices.get(p).copied().unwrap_or(0);
                    for t in 0..n_time {
                        if !batch.structural[[p, t]] {
                            sens_metric.push(m_str.clone());
                            sens_pid.push(pid_str.clone());
                            sens_time.push(batch.actual_time[[p, t]]);
                            sens_conc.push(batch.concentration[[p, t]]);
                            sens_deriv.push(rep.point_derivatives[[p, t]]);
                            sens_loto.push(rep.loto_delta_impacts[[p, t]]);
                            sens_is_max.push(t == max_t);
                        }
                    }
                }
            }

            List::from_names_and_values(
                [
                    "metric",
                    "profile_id",
                    "actual_time",
                    "concentration",
                    "point_derivative",
                    "loto_delta_impact",
                    "is_max_leverage",
                ],
                [
                    Robj::from(sens_metric),
                    Robj::from(sens_pid),
                    Robj::from(sens_time),
                    Robj::from(sens_conc),
                    Robj::from(sens_deriv),
                    Robj::from(sens_loto),
                    Robj::from(sens_is_max),
                ],
            )?
        } else {
            List::new(0)
        };

    // 5. Design-independent cohort bias sensitivity (Tier 6; requires >= 2 profiles)
    let bias_list = if bias_sensitivity
        && (strata.is_some() || batch.metadata.profile_ids.len() >= 2)
    {
        let mut b_stratum: Vec<String> = Vec::new();
        let mut b_stratum_n: Vec<i32> = Vec::new();
        let mut b_stratum_status: Vec<String> = Vec::new();
        let mut b_metric = Vec::new();
        let mut b_mean_kind = Vec::new();
        let mut b_cohort_mean = Vec::new();
        let mut b_pid = Vec::new();
        let mut b_time = Vec::new();
        let mut b_conc = Vec::new();
        let mut b_deriv = Vec::new();
        let mut b_leverage = Vec::new();

        for &m in parsed_metrics.iter().filter(|m| **m != MetricId::Clast) {
            if let Some(sm) = &strata {
                let rep = if engine == "reference" {
                    opnca_reference_engine::outliers_stratified::compute_cohort_mean_sensitivity_stratified_reference(
                        &reference_engine,
                        &batch,
                        m,
                        &exposure,
                        sm,
                    )
                } else {
                    opnca_tensor_engine::outliers_stratified::compute_cohort_mean_sensitivity_stratified(
                        &tensor_engine,
                        &batch,
                        m,
                        &exposure,
                        sm,
                    )
                }
                .map_err(Error::from)?;
                let m_str = metric_id::token(m).to_string();
                let mean_kind_str = match rep.mean_kind {
                    opnca_types::MeanKind::Geometric => "geometric",
                    opnca_types::MeanKind::Arithmetic => "arithmetic",
                };
                for st in &rep.strata {
                    let label = sm.labels[st.stratum].clone();
                    status_rows.push(StratumStatusRow {
                        tier: "bias_sensitivity",
                        metric: m_str.clone(),
                        stratum: label.clone(),
                        n_profiles: st.n_profiles,
                        status: st.status.name().to_string(),
                        cohort_mean: st.cohort_mean,
                        ..Default::default()
                    });
                    let mean = st.cohort_mean.unwrap_or(R_NA_REAL);
                    let samples: Vec<_> = rep
                        .top_influential_samples
                        .iter()
                        .filter(|e| sm.profile_stratum[e.profile_index] == st.stratum)
                        .collect();
                    let mut push_common = |pid: String, t: f64, c: f64, d: f64, lev: f64| {
                        b_metric.push(m_str.clone());
                        b_mean_kind.push(mean_kind_str.to_string());
                        b_cohort_mean.push(mean);
                        b_pid.push(pid);
                        b_time.push(t);
                        b_conc.push(c);
                        b_deriv.push(d);
                        b_leverage.push(lev);
                        b_stratum.push(label.clone());
                        b_stratum_n.push(st.n_profiles as i32);
                        b_stratum_status.push(st.status.name().to_string());
                    };
                    if samples.is_empty() {
                        // A skipped stratum, or a metric with no nonzero-derivative points
                        // (Tmax): one placeholder row keeps the stratum's status and mean.
                        push_common(String::new(), f64::NAN, f64::NAN, f64::NAN, f64::NAN);
                    }
                    for e in samples {
                        push_common(
                            e.profile_id.0.clone(),
                            e.actual_time,
                            e.concentration,
                            e.d_gmr_d_conc,
                            e.leverage_score,
                        );
                    }
                }
                continue;
            }
            let rep = match engine {
                "reference" => {
                    opnca_reference_engine::outliers::compute_cohort_mean_sensitivity_reference(
                        &reference_engine,
                        &batch,
                        m,
                        &exposure,
                    )
                    .map_err(|e| Error::from(e.to_string()))?
                }
                _ => opnca_tensor_engine::outliers::compute_cohort_mean_sensitivity(
                    &tensor_engine,
                    &batch,
                    m,
                    &exposure,
                )
                .map_err(|e| Error::from(e.to_string()))?,
            };
            let m_str = metric_id::token(rep.metric).to_string();
            let mean_kind_str = match rep.mean_kind {
                opnca_types::MeanKind::Geometric => "geometric",
                opnca_types::MeanKind::Arithmetic => "arithmetic",
            };
            if rep.top_influential_samples.is_empty() {
                // A metric with no nonzero-derivative points (e.g. Tmax, a selection
                // rather than a smooth function of any single concentration) would
                // otherwise silently drop its cohort_mean/mean_kind entirely — emit one
                // placeholder row instead, mirroring `cohort_mean_sensitivity_to_csv`.
                b_metric.push(m_str.clone());
                b_mean_kind.push(mean_kind_str.to_string());
                b_cohort_mean.push(rep.cohort_mean);
                b_pid.push(String::new());
                b_time.push(f64::NAN);
                b_conc.push(f64::NAN);
                b_deriv.push(f64::NAN);
                b_leverage.push(f64::NAN);
            }
            for s in &rep.top_influential_samples {
                b_metric.push(m_str.clone());
                b_mean_kind.push(mean_kind_str.to_string());
                b_cohort_mean.push(rep.cohort_mean);
                b_pid.push(s.profile_id.0.clone());
                b_time.push(s.actual_time);
                b_conc.push(s.concentration);
                b_deriv.push(s.d_gmr_d_conc);
                b_leverage.push(s.leverage_score);
            }
        }

        let mut names = vec![
            "metric",
            "mean_kind",
            "cohort_mean",
            "profile_id",
            "actual_time",
            "concentration",
            "d_mean_d_conc",
            "leverage_score",
        ];
        let mut cols = vec![
            Robj::from(b_metric),
            Robj::from(b_mean_kind),
            Robj::from(b_cohort_mean),
            Robj::from(b_pid),
            Robj::from(b_time),
            Robj::from(b_conc),
            Robj::from(b_deriv),
            Robj::from(b_leverage),
        ];
        if strata.is_some() {
            names.extend(["stratum", "stratum_n_profiles", "stratum_status"]);
            cols.extend([
                Robj::from(b_stratum),
                Robj::from(b_stratum_n),
                Robj::from(b_stratum_status),
            ]);
        }
        List::from_names_and_values(names, cols)?
    } else {
        List::new(0)
    };

    // The comparison strata and the per-(tier, metric, stratum) status table (empty when
    // pooled).
    let (strata_list, strata_status_list) = match &strata {
        None => (List::new(0), List::new(0)),
        Some(sm) => {
            let labels: Vec<String> = sm.labels.clone();
            let sizes: Vec<i32> = strata_sizes.iter().map(|&n| n as i32).collect();
            let opt_f = |v: Option<f64>| v.unwrap_or(R_NA_REAL);
            let opt_i = |v: Option<usize>| v.map(|x| x as i32).unwrap_or(R_NA_INT);
            (
                List::from_names_and_values(
                    ["stratum", "n_profiles"],
                    [Robj::from(labels), Robj::from(sizes)],
                )?,
                List::from_names_and_values(
                    [
                        "tier",
                        "metric",
                        "stratum",
                        "n_profiles",
                        "status",
                        "max_occasion_cohort",
                        "cutoff",
                        "clean_mean",
                        "clean_sd",
                        "cohort_mean",
                    ],
                    [
                        Robj::from(
                            status_rows
                                .iter()
                                .map(|r| r.tier.to_string())
                                .collect::<Vec<_>>(),
                        ),
                        Robj::from(
                            status_rows
                                .iter()
                                .map(|r| r.metric.clone())
                                .collect::<Vec<_>>(),
                        ),
                        Robj::from(
                            status_rows
                                .iter()
                                .map(|r| r.stratum.clone())
                                .collect::<Vec<_>>(),
                        ),
                        Robj::from(
                            status_rows
                                .iter()
                                .map(|r| r.n_profiles as i32)
                                .collect::<Vec<_>>(),
                        ),
                        Robj::from(
                            status_rows
                                .iter()
                                .map(|r| r.status.clone())
                                .collect::<Vec<_>>(),
                        ),
                        Robj::from(
                            status_rows
                                .iter()
                                .map(|r| opt_i(r.max_occasion_cohort))
                                .collect::<Vec<_>>(),
                        ),
                        Robj::from(
                            status_rows
                                .iter()
                                .map(|r| opt_f(r.cutoff))
                                .collect::<Vec<_>>(),
                        ),
                        Robj::from(
                            status_rows
                                .iter()
                                .map(|r| opt_f(r.clean_mean))
                                .collect::<Vec<_>>(),
                        ),
                        Robj::from(
                            status_rows
                                .iter()
                                .map(|r| opt_f(r.clean_sd))
                                .collect::<Vec<_>>(),
                        ),
                        Robj::from(
                            status_rows
                                .iter()
                                .map(|r| opt_f(r.cohort_mean))
                                .collect::<Vec<_>>(),
                        ),
                    ],
                )?,
            )
        }
    };

    List::from_names_and_values(
        [
            "observation_outliers",
            "trajectory_outliers",
            "metric_outliers",
            "sensitivity_leverage",
            "bias_sensitivity",
            "strata",
            "strata_status",
            "notes",
        ],
        [
            Robj::from(obs_list),
            Robj::from(traj_list),
            Robj::from(metric_list),
            Robj::from(sensitivity_list),
            Robj::from(bias_list),
            Robj::from(strata_list),
            Robj::from(strata_status_list),
            Robj::from({
                let mut notes = group_notes;
                notes.extend(skip_note);
                notes
            }),
        ],
    )
}

/// @noRd
#[allow(clippy::too_many_arguments)]
#[extendr]
fn rust_morphometry(
    ids: Strings,
    actual_time: Doubles,
    nominal_time: Nullable<Doubles>,
    concentration: Doubles,
    dose: Doubles,
    route: Strings,
    infusion_duration: Nullable<Doubles>,
    lloq: Nullable<Doubles>,
    blq: Nullable<Logicals>,
    missing: Nullable<Logicals>,
    excluded: Nullable<Logicals>,
    base_smoothing_penalty: f64,
    cohort_feature_relaxation: f64,
    correlation_length_scale: f64,
    prior_smoothing_scale: f64,
    mcmc_step_size: f64,
    mcmc_draws: i32,
    assay_cv: f64,
    spike_z_threshold: f64,
    cohort_evidence_threshold: f64,
    blq_penalty_weight: f64,
    dense_points: i32,
    concentration_unit: &str,
    time_unit: &str,
    dose_unit: &str,
) -> extendr_api::Result<List> {
    let units = parse_units(concentration_unit, time_unit, dose_unit)?;
    let blq_vec = match blq {
        Nullable::NotNull(x) => Some(to_bool_vec(&x, "blq")?),
        Nullable::Null => None,
    };
    let missing_vec = match missing {
        Nullable::NotNull(x) => Some(to_bool_vec(&x, "missing")?),
        Nullable::Null => None,
    };
    let excluded_vec = match excluded {
        Nullable::NotNull(x) => Some(to_bool_vec(&x, "excluded")?),
        Nullable::Null => None,
    };

    // The reconstruction scans every cell, so a blank concentration on an excluded, BLQ or
    // missing row is stored as the same masked placeholder the CSV reader uses
    // (`opnca_io::input::read_csv`). The cell is not an observation: the state masks keep it out
    // of the analysis, and nothing is imputed.
    let mut concentration_values = to_f64_vec(&concentration);
    for (i, value) in concentration_values.iter_mut().enumerate() {
        let masked = [&excluded_vec, &blq_vec, &missing_vec]
            .iter()
            .any(|mask| mask.as_ref().is_some_and(|m| m[i]));
        if masked && value.is_nan() {
            *value = 0.0;
        }
    }
    let raw = RawColumns {
        ids: to_string_vec(&ids),
        actual_time: to_f64_vec(&actual_time),
        nominal_time: match nominal_time {
            Nullable::NotNull(x) => Some(to_f64_vec(&x)),
            Nullable::Null => None,
        },
        concentration: concentration_values,
        dose: to_f64_vec(&dose),
        route: to_string_vec(&route),
        infusion_duration: match infusion_duration {
            Nullable::NotNull(x) => Some(to_f64_vec(&x)),
            Nullable::Null => None,
        },
        lloq: match lloq {
            Nullable::NotNull(x) => Some(to_f64_vec(&x)),
            Nullable::Null => None,
        },
        blq: blq_vec,
        missing: missing_vec,
        excluded: excluded_vec,
        interval: None,
    };

    let batch = input::batch_from_columns_with_units(&raw, &units)
        .map_err(|e| Error::from(e.to_string()))?;
    // A fully excluded profile has no curve to reconstruct and is not in the cohort.
    let (batch, _fully_excluded) = batch.without_fully_excluded_profiles();
    let n_profiles = batch.metadata.profile_ids.len();
    let draws = (mcmc_draws as usize).max(5);

    let config = CohortMorphometryConfig {
        grid_size: 48,
        max_eigenmodes: 4,
        base_smoothing_penalty,
        cohort_feature_relaxation,
        correlation_length_scale,
        prior_smoothing_scale,
        mcmc_step_size,
        mcmc_draws: draws,
        assay_cv,
        spike_z_threshold,
        cohort_evidence_threshold,
        blq_penalty_weight,
    };

    let reconstructor = CohortMorphometryReconstructor::new(config);

    // 1. Run NCA readout on input grid
    let input_q_policy = QueryGridPolicy::InputGrid;
    let input_req = ReconstructionRequest::from_batch(&batch, &input_q_policy, draws, 10, 20260827);

    let nca_config = ModelAssistedNcaConfig {
        metrics: vec![
            MetricId::Cmax,
            MetricId::Tmax,
            MetricId::AucLast,
            MetricId::LambdaZ,
            MetricId::HalfLife,
            MetricId::AucInfObs,
            MetricId::ClOverF,
            MetricId::VzOverF,
            MetricId::Cl,
            MetricId::Vz,
        ],
        integration: IntegrationPolicy {
            method: IntegrationMethod::LinearUpLogDown,
            bridge_missing: true,
            actual_time_required: true,
            aumc_linear_rule: opnca_policy::AumcLinearRule::default(),
            iv_bolus_c0: opnca_policy::IvBolusC0Policy::default(),
        },
        terminal: TerminalSelectionPolicy {
            min_points: 3,
            adjusted_r2_tolerance: 1e-4,
            exclude_tmax: true,
            require_positive_lambda: true,
            min_adjusted_r2: None,
            min_half_life_span: None,
            max_auc_extrapolated_pct: None,
            estimator: TerminalEstimator::Ols,
            compatibility: CompatibilityMode::Pknca,
        },
        route: RoutePolicy {
            require_identifiable_systemic_volume: false,
        },
        blq: BlqPolicy {
            predose: BlqSubstitution::Zero,
            postdose: BlqSubstitution::Exclude,
            terminal: BlqSubstitution::Exclude,
        },
        observed_missingness: MissingnessPolicy::ExcludeAndBridge,
        include_observed_only: true,
        interval_probability: 0.95,
        retain_draw_values: false,
    };

    let nca_output = model_assisted_nca(&reconstructor, &input_req, &nca_config)
        .map_err(|e| Error::from(e.to_string()))?;

    // 2. Extract feature attributions
    let raw_profiles = CohortMorphometryReconstructor::extract_batch_profiles(&batch);
    let dict = CohortShapeDictionary::fit_from_cohort(&raw_profiles, 48, 4)
        .map_err(|e| Error::from(e.to_string()))?;

    let mut attr_subjects = Vec::with_capacity(n_profiles);
    let mut attr_tmax = Vec::with_capacity(n_profiles);
    let mut attr_cmax = Vec::with_capacity(n_profiles);
    let mut attr_interp_tmax = Vec::with_capacity(n_profiles);
    let mut attr_interp_cmax = Vec::with_capacity(n_profiles);
    let mut attr_curvature = Vec::with_capacity(n_profiles);
    let mut attr_transit_lag = Vec::with_capacity(n_profiles);
    let mut attr_plateau = Vec::with_capacity(n_profiles);
    let mut attr_inflections = Vec::with_capacity(n_profiles);
    let mut attr_spikes_rejected = Vec::with_capacity(n_profiles);
    let mut attr_second_peaks = Vec::with_capacity(n_profiles);

    for (p, (times, concs)) in raw_profiles.iter().enumerate() {
        let pid_str = batch.metadata.profile_ids[p].0.clone();
        let (proj, _) = dict.project_profile(times, concs);
        let attr = evaluate_feature_attribution(times, concs, &dict, &proj);

        attr_subjects.push(pid_str);
        attr_tmax.push(attr.observed_discrete_tmax);
        attr_cmax.push(attr.observed_discrete_cmax);
        attr_interp_tmax.push(attr.interpolated_true_tmax);
        attr_interp_cmax.push(attr.interpolated_true_cmax);
        attr_curvature.push(attr.diagnostics.primary_peak.dimensionless_curvature);
        attr_transit_lag.push(attr.diagnostics.absorption.lag_duration);
        attr_plateau.push(attr.diagnostics.has_sustained_plateau);
        attr_inflections.push(attr.diagnostics.log_inflections.len() as i32);
        attr_spikes_rejected.push(if attr.diagnostics.has_sharp_cusp {
            1
        } else {
            0
        });
        attr_second_peaks.push(attr.diagnostics.rebound_humps.len() as i32);
    }

    let attributions_list = List::from_names_and_values(
        [
            "subject",
            "detected_tmax",
            "detected_cmax",
            "interpolated_tmax",
            "interpolated_cmax",
            "peak_dimensionless_curvature",
            "transit_lag",
            "zero_order_plateau_detected",
            "inflections_count",
            "spikes_rejected_count",
            "secondary_peaks_count",
        ],
        [
            Robj::from(attr_subjects),
            Robj::from(attr_tmax),
            Robj::from(attr_cmax),
            Robj::from(attr_interp_tmax),
            Robj::from(attr_interp_cmax),
            Robj::from(attr_curvature),
            Robj::from(attr_transit_lag),
            Robj::from(attr_plateau),
            Robj::from(attr_inflections),
            Robj::from(attr_spikes_rejected),
            Robj::from(attr_second_peaks),
        ],
    )?;

    // 3. Dense continuous query grid
    let n_dense = (dense_points as usize).max(10);
    let mut dense_grids = Vec::with_capacity(n_profiles);
    for (sample_times, _) in &raw_profiles {
        let t_min = sample_times.first().copied().unwrap_or(0.0);
        let t_max = sample_times.last().copied().unwrap_or(24.0);
        let mut grid_p = Vec::with_capacity(n_dense + sample_times.len());
        for i in 0..=n_dense {
            let t = t_min + (t_max - t_min) * (i as f64) / (n_dense as f64);
            grid_p.push(t);
        }
        for &st in sample_times {
            if !grid_p.iter().any(|&gt| (gt - st).abs() < 1e-6) {
                grid_p.push(st);
            }
        }
        grid_p.sort_by(|a, b| a.partial_cmp(b).unwrap());
        grid_p.dedup_by(|a, b| (*a - *b).abs() < 1e-6);
        dense_grids.push(grid_p);
    }
    let dense_q_policy = QueryGridPolicy::ExplicitPerProfile { times: dense_grids };
    let dense_req = ReconstructionRequest::from_batch(&batch, &dense_q_policy, draws, 10, 20260827);

    let clean_config = CleanCurveConfig {
        draws,
        draw_tile_size: 10,
        seed: 20260827,
        interval_probability: 0.95,
    };
    let clean_output = reconstruct_clean_curves(&reconstructor, &dense_req, &clean_config)
        .map_err(|e| Error::from(e.to_string()))?;

    // 4. Assemble exposures list
    let mut exp_subj = Vec::new();
    let mut exp_metric = Vec::new();
    let mut exp_obs = Vec::new();
    let mut exp_mean = Vec::new();
    let mut exp_low = Vec::new();
    let mut exp_high = Vec::new();
    let mut exp_ratio = Vec::new();

    for p in 0..n_profiles {
        let subject_id = batch.metadata.profile_ids[p].0.clone();
        let obs_metrics = &nca_output.observed_only[p];
        let ml_metrics = &nca_output.model_assisted[p];

        for ml_m in ml_metrics {
            let metric_id = ml_m.result.metric;
            let metric_name = format!("{metric_id:?}");
            let obs_m = obs_metrics.iter().find(|m| m.metric == metric_id);

            let obs_val = obs_m.and_then(|m| m.value);
            let ml_val = ml_m.result.value;
            let ratio = match (obs_val, ml_val) {
                (Some(o), Some(m)) if o > 0.0 => Some(m / o),
                _ => None,
            };

            exp_subj.push(subject_id.clone());
            exp_metric.push(metric_name);
            exp_obs.push(obs_val.unwrap_or(f64::NAN));
            exp_mean.push(ml_val.unwrap_or(f64::NAN));
            exp_low.push(ml_m.interval_lower.unwrap_or(f64::NAN));
            exp_high.push(ml_m.interval_upper.unwrap_or(f64::NAN));
            exp_ratio.push(ratio.unwrap_or(f64::NAN));
        }
    }

    let exposures_list = List::from_names_and_values(
        [
            "subject",
            "metric",
            "observed_value",
            "reconstructed_mean",
            "reconstructed_interval_lower",
            "reconstructed_interval_upper",
            "ratio",
        ],
        [
            Robj::from(exp_subj),
            Robj::from(exp_metric),
            Robj::from(exp_obs),
            Robj::from(exp_mean),
            Robj::from(exp_low),
            Robj::from(exp_high),
            Robj::from(exp_ratio),
        ],
    )?;

    // 5. Assemble curves list
    let mut crv_subj = Vec::new();
    let mut crv_time = Vec::new();
    let mut crv_obs = Vec::new();
    let mut crv_mean = Vec::new();
    let mut crv_low = Vec::new();
    let mut crv_high = Vec::new();
    let mut crv_contam = Vec::new();
    let mut crv_rel = Vec::new();
    let mut crv_res = Vec::new();

    for p in 0..n_profiles {
        let subject_id = batch.metadata.profile_ids[p].0.clone();
        let curve = &clean_output.curves[p];

        for pt in &curve.points {
            crv_subj.push(subject_id.clone());
            crv_time.push(pt.actual_time);
            crv_obs.push(pt.observed_concentration.unwrap_or(f64::NAN));
            crv_mean.push(pt.clean_median);
            crv_low.push(pt.clean_lower);
            crv_high.push(pt.clean_upper);
            crv_contam.push(pt.contamination_probability.unwrap_or(f64::NAN));
            crv_rel.push(pt.reliability_weight.unwrap_or(f64::NAN));
            crv_res.push(pt.log_residual.unwrap_or(f64::NAN));
        }
    }

    let curves_list = List::from_names_and_values(
        [
            "subject",
            "actual_time",
            "observed_concentration",
            "reconstructed_mean",
            "reconstructed_interval_lower",
            "reconstructed_interval_upper",
            "contamination_probability",
            "reliability_weight",
            "log_residual",
        ],
        [
            Robj::from(crv_subj),
            Robj::from(crv_time),
            Robj::from(crv_obs),
            Robj::from(crv_mean),
            Robj::from(crv_low),
            Robj::from(crv_high),
            Robj::from(crv_contam),
            Robj::from(crv_rel),
            Robj::from(crv_res),
        ],
    )?;

    List::from_names_and_values(
        ["exposures", "curves", "attributions"],
        [
            Robj::from(exposures_list),
            Robj::from(curves_list),
            Robj::from(attributions_list),
        ],
    )
}

/// Maps raw (possibly repeated) string subject ids to a stable, first-seen-order
/// `usize` index -- the `opnca-ml` research modules (C-QTc, dose proportionality,
/// metabolite/unbound) use a bare `usize` clustering key rather than a string id, the
/// same simplification `opnca-cli`'s `ml_io` layer makes.
fn r_subject_index_map(ids: &[String]) -> Vec<usize> {
    let mut index_of: std::collections::BTreeMap<&str, usize> = std::collections::BTreeMap::new();
    let mut next = 0usize;
    ids.iter()
        .map(|id| {
            *index_of.entry(id.as_str()).or_insert_with(|| {
                let idx = next;
                next += 1;
                idx
            })
        })
        .collect()
}

/// `opnca_cqt()`'s Rust half: Concentration-QTc (C-QT) modeling (issue #34/CLAUDE.md
/// "add C-QT ... to the cli and R packages"). `mode` selects the observation schema:
/// `"observations"` (pre-computed delta_qtc, the base random-intercept/slope model),
/// `"placebo_pair"` (active+placebo columns subtracted before fitting), or `"joint"`
/// (pooled active+placebo rows with an explicit `treatment_active` fixed effect).
/// @noRd
#[allow(clippy::too_many_arguments)]
#[extendr]
fn rust_cqt(
    mode: &str,
    subject_ids: Strings,
    concentration: Doubles,
    delta_qtc: Nullable<Doubles>,
    time: Nullable<Doubles>,
    treatment_active: Nullable<Logicals>,
    active_delta_qtc: Nullable<Doubles>,
    placebo_delta_qtc: Nullable<Doubles>,
    alpha: f64,
    target_threshold_ms: f64,
    random_slope: bool,
    categorical_time: bool,
    time_bin_tolerance_hours: f64,
    therapeutic_cmax: f64,
    supratherapeutic_cmax: Nullable<f64>,
    delta_delta_cmax: bool,
    include_intercept: bool,
    diagnostics: bool,
    baseline_qt_ms: Nullable<Doubles>,
    baseline_rr_ms: Nullable<Doubles>,
) -> extendr_api::Result<List> {
    let raw_ids = to_string_vec(&subject_ids);
    let subject_idx = r_subject_index_map(&raw_ids);
    let conc = to_f64_vec(&concentration);
    let time_vec: Option<Vec<f64>> = match &time {
        Nullable::NotNull(t) => Some(to_f64_vec(t)),
        Nullable::Null => None,
    };

    let config = opnca_ml::CqtModelConfig {
        alpha,
        target_threshold_ms,
        random_slope,
        time_covariate: if categorical_time {
            opnca_ml::TimeCovariateMode::Categorical {
                bin_tolerance_hours: time_bin_tolerance_hours,
            }
        } else {
            opnca_ml::TimeCovariateMode::None
        },
    };

    let observations: Option<Vec<opnca_ml::CqtObservation>> = match mode {
        "placebo_pair" => {
            let active = match &active_delta_qtc {
                Nullable::NotNull(v) => to_f64_vec(v),
                Nullable::Null => {
                    return Err(Error::from(
                        "active_delta_qtc is required for mode = \"placebo_pair\"",
                    ))
                }
            };
            let placebo = match &placebo_delta_qtc {
                Nullable::NotNull(v) => to_f64_vec(v),
                Nullable::Null => {
                    return Err(Error::from(
                        "placebo_delta_qtc is required for mode = \"placebo_pair\"",
                    ))
                }
            };
            let pairs: Vec<opnca_ml::DeltaDeltaQtcPair> = (0..conc.len())
                .map(|i| opnca_ml::DeltaDeltaQtcPair {
                    subject_id: subject_idx[i],
                    concentration: conc[i],
                    active_delta_qtc: active[i],
                    placebo_delta_qtc: placebo[i],
                    time: time_vec.as_ref().map(|t| t[i]),
                })
                .collect();
            Some(opnca_ml::compute_placebo_corrected_delta_delta(&pairs))
        }
        "observations" => {
            let dqtc = match &delta_qtc {
                Nullable::NotNull(v) => to_f64_vec(v),
                Nullable::Null => {
                    return Err(Error::from(
                        "delta_qtc is required for mode = \"observations\"",
                    ))
                }
            };
            Some(
                (0..conc.len())
                    .map(|i| opnca_ml::CqtObservation {
                        subject_id: subject_idx[i],
                        concentration: conc[i],
                        delta_qtc: dqtc[i],
                        time: time_vec.as_ref().map(|t| t[i]),
                    })
                    .collect(),
            )
        }
        "joint" => None,
        other => {
            return Err(Error::from(format!(
                "unrecognized mode {other:?} (expected observations, placebo_pair, or joint)"
            )))
        }
    };

    let fit = if mode == "joint" {
        let dqtc = match &delta_qtc {
            Nullable::NotNull(v) => to_f64_vec(v),
            Nullable::Null => {
                return Err(Error::from("delta_qtc is required for mode = \"joint\""))
            }
        };
        let treat = match &treatment_active {
            Nullable::NotNull(v) => to_bool_vec(v, "treatment_active")?,
            Nullable::Null => {
                return Err(Error::from(
                    "treatment_active is required for mode = \"joint\"",
                ))
            }
        };
        let joint_obs: Vec<opnca_ml::CqtJointObservation> = (0..conc.len())
            .map(|i| opnca_ml::CqtJointObservation {
                subject_id: subject_idx[i],
                treatment_active: treat[i],
                concentration: conc[i],
                delta_qtc: dqtc[i],
                time: time_vec.as_ref().map(|t| t[i]),
            })
            .collect();
        opnca_ml::fit_cqt_joint_model(&joint_obs, &config).map_err(Error::from)?
    } else {
        opnca_ml::fit_cqt_model(observations.as_ref().expect("built above"), &config)
            .map_err(Error::from)?
    };

    let supra_cmax: Option<f64> = nullable_f64(supratherapeutic_cmax);
    let (therapeutic, supratherapeutic) = if delta_delta_cmax {
        opnca_ml::evaluate_delta_delta_cmax(
            &fit,
            therapeutic_cmax,
            supra_cmax,
            &config,
            include_intercept,
        )
    } else {
        opnca_ml::evaluate_cqt_at_cmax(&fit, therapeutic_cmax, supra_cmax, &config)
    };

    let diag = if diagnostics && mode != "joint" {
        let baseline_qtc_vec: Option<Vec<f64>> = match &baseline_qt_ms {
            Nullable::NotNull(v) => Some(to_f64_vec(v)),
            Nullable::Null => None,
        };
        let baseline_rr_vec: Option<Vec<f64>> = match &baseline_rr_ms {
            Nullable::NotNull(v) => Some(to_f64_vec(v)),
            Nullable::Null => None,
        };
        Some(
            opnca_ml::evaluate_cqt_diagnostics(
                observations.as_ref().expect("built above"),
                &fit,
                baseline_qtc_vec.as_deref(),
                baseline_rr_vec.as_deref(),
            )
            .map_err(Error::from)?,
        )
    } else {
        None
    };

    let fixed_effects_list = List::from_names_and_values(
        ["name", "estimate"],
        [
            Robj::from(fit.fixed_effect_names.clone()),
            Robj::from(fit.fixed_effect_estimates.clone()),
        ],
    )?;

    let mut names = vec![
        "n_observations",
        "n_subjects",
        "intercept",
        "se_intercept",
        "slope",
        "se_slope",
        "p_value_slope",
        "sigma_between",
        "sigma_residual",
        "r_squared",
        "residual_df",
        "random_slope_sd",
        "random_effect_correlation",
        "fixed_effects",
        "therapeutic_concentration",
        "therapeutic_predicted_delta_qtc",
        "therapeutic_se",
        "therapeutic_ci_lower",
        "therapeutic_ci_upper",
        "therapeutic_ich_e14_negative",
    ];
    let mut values = vec![
        Robj::from(fit.n_observations as i32),
        Robj::from(fit.n_subjects as i32),
        Robj::from(fit.intercept),
        Robj::from(fit.se_intercept),
        Robj::from(fit.slope),
        Robj::from(fit.se_slope),
        Robj::from(fit.p_value_slope),
        Robj::from(fit.sigma_between),
        Robj::from(fit.sigma_residual),
        Robj::from(fit.r_squared),
        Robj::from(fit.residual_df as i32),
        Robj::from(fit.random_slope_sd.unwrap_or(f64::NAN)),
        Robj::from(fit.random_effect_correlation.unwrap_or(f64::NAN)),
        Robj::from(fixed_effects_list),
        Robj::from(therapeutic.concentration),
        Robj::from(therapeutic.predicted_delta_qtc),
        Robj::from(therapeutic.se_prediction),
        Robj::from(therapeutic.ci_lower),
        Robj::from(therapeutic.ci_upper),
        Robj::from(therapeutic.ich_e14_negative),
    ];
    if let Some(supra) = &supratherapeutic {
        names.extend([
            "supratherapeutic_concentration",
            "supratherapeutic_predicted_delta_qtc",
            "supratherapeutic_se",
            "supratherapeutic_ci_lower",
            "supratherapeutic_ci_upper",
            "supratherapeutic_ich_e14_negative",
        ]);
        values.extend([
            Robj::from(supra.concentration),
            Robj::from(supra.predicted_delta_qtc),
            Robj::from(supra.se_prediction),
            Robj::from(supra.ci_lower),
            Robj::from(supra.ci_upper),
            Robj::from(supra.ich_e14_negative),
        ]);
    }
    if let Some(d) = &diag {
        names.extend([
            "linearity_is_linear",
            "linearity_p_value_curvature",
            "hysteresis_detected",
            "hysteresis_p_value",
            "baseline_adequate_rate_correction",
            "baseline_p_value",
        ]);
        values.extend([
            Robj::from(d.linearity.is_linear),
            Robj::from(d.linearity.p_value_curvature),
            Robj::from(
                d.hysteresis
                    .as_ref()
                    .map(|h| h.hysteresis_detected)
                    .unwrap_or(false),
            ),
            Robj::from(d.hysteresis.as_ref().map(|h| h.p_value).unwrap_or(f64::NAN)),
            Robj::from(
                d.baseline_correction
                    .as_ref()
                    .map(|b| b.adequate_rate_correction)
                    .unwrap_or(false),
            ),
            Robj::from(
                d.baseline_correction
                    .as_ref()
                    .map(|b| b.p_value)
                    .unwrap_or(f64::NAN),
            ),
        ]);
    }

    List::from_names_and_values(names, values)
}

/// `opnca_dose_proportionality()`'s Rust half: the Gough/Smith/Hummel power model,
/// strict + liberal Hummel decisions, curvature/ANOVA diagnostics, and lack-of-fit
/// (issue #34/CLAUDE.md "add ... dose-prop ... to the cli and R packages").
/// @noRd
#[allow(clippy::too_many_arguments)]
#[extendr]
fn rust_dose_proportionality(
    subject_ids: Strings,
    dose: Doubles,
    metric_value: Doubles,
    lower_limit: f64,
    upper_limit: f64,
    alpha: f64,
    liberal_lower_limit: f64,
    liberal_upper_limit: f64,
    min_dose: Nullable<f64>,
    max_dose: Nullable<f64>,
    curvature_tolerance: f64,
    lack_of_fit_alpha: f64,
) -> extendr_api::Result<List> {
    let raw_ids = to_string_vec(&subject_ids);
    let subject_idx = r_subject_index_map(&raw_ids);
    let doses = to_f64_vec(&dose);
    let metrics = to_f64_vec(&metric_value);

    let observations: Vec<opnca_ml::DoseObservation> = (0..doses.len())
        .map(|i| opnca_ml::DoseObservation {
            subject_id: subject_idx[i],
            dose: doses[i],
            metric_value: metrics[i],
        })
        .collect();

    let strict = opnca_ml::HummelCriteria {
        lower_limit,
        upper_limit,
        alpha,
    };
    let liberal = opnca_ml::HummelCriteria {
        lower_limit: liberal_lower_limit,
        upper_limit: liberal_upper_limit,
        alpha,
    };
    let min_d = nullable_f64(min_dose)
        .unwrap_or_else(|| doses.iter().cloned().fold(f64::INFINITY, f64::min));
    let max_d = nullable_f64(max_dose)
        .unwrap_or_else(|| doses.iter().cloned().fold(f64::NEG_INFINITY, f64::max));

    let summary = opnca_ml::compile_dose_proportionality_csr_summary(
        &observations,
        &strict,
        min_d,
        max_d,
        curvature_tolerance,
        lack_of_fit_alpha,
    )
    .map_err(Error::from)?;
    let liberal_decision =
        opnca_ml::evaluate_dose_proportionality(&summary.power_model_fit, min_d, max_d, &liberal)
            .map_err(Error::from)?;

    let fit = &summary.power_model_fit;
    let decision = &summary.decision;

    let cohorts_list = List::from_names_and_values(
        [
            "dose",
            "n_subjects",
            "mean_metric",
            "geometric_mean_metric",
            "mean_dose_normalized",
            "sd_dose_normalized",
            "cv_dose_normalized",
        ],
        [
            Robj::from(
                summary
                    .curvature
                    .cohorts
                    .iter()
                    .map(|c| c.dose)
                    .collect::<Vec<_>>(),
            ),
            Robj::from(
                summary
                    .curvature
                    .cohorts
                    .iter()
                    .map(|c| c.n_subjects as i32)
                    .collect::<Vec<_>>(),
            ),
            Robj::from(
                summary
                    .curvature
                    .cohorts
                    .iter()
                    .map(|c| c.mean_metric)
                    .collect::<Vec<_>>(),
            ),
            Robj::from(
                summary
                    .curvature
                    .cohorts
                    .iter()
                    .map(|c| c.geometric_mean_metric)
                    .collect::<Vec<_>>(),
            ),
            Robj::from(
                summary
                    .curvature
                    .cohorts
                    .iter()
                    .map(|c| c.mean_dose_normalized)
                    .collect::<Vec<_>>(),
            ),
            Robj::from(
                summary
                    .curvature
                    .cohorts
                    .iter()
                    .map(|c| c.sd_dose_normalized)
                    .collect::<Vec<_>>(),
            ),
            Robj::from(
                summary
                    .curvature
                    .cohorts
                    .iter()
                    .map(|c| c.cv_dose_normalized)
                    .collect::<Vec<_>>(),
            ),
        ],
    )?;

    let elasticity_list = List::from_names_and_values(
        [
            "dose_start",
            "dose_end",
            "dose_ratio",
            "local_beta",
            "is_locally_proportional",
        ],
        [
            Robj::from(
                summary
                    .curvature
                    .elasticity_segments
                    .iter()
                    .map(|s| s.dose_start)
                    .collect::<Vec<_>>(),
            ),
            Robj::from(
                summary
                    .curvature
                    .elasticity_segments
                    .iter()
                    .map(|s| s.dose_end)
                    .collect::<Vec<_>>(),
            ),
            Robj::from(
                summary
                    .curvature
                    .elasticity_segments
                    .iter()
                    .map(|s| s.dose_ratio)
                    .collect::<Vec<_>>(),
            ),
            Robj::from(
                summary
                    .curvature
                    .elasticity_segments
                    .iter()
                    .map(|s| s.local_beta)
                    .collect::<Vec<_>>(),
            ),
            Robj::from(
                summary
                    .curvature
                    .elasticity_segments
                    .iter()
                    .map(|s| s.is_locally_proportional)
                    .collect::<Vec<_>>(),
            ),
        ],
    )?;

    List::from_names_and_values(
        [
            "n_observations",
            "n_subjects",
            "se_method",
            "alpha_intercept",
            "beta_slope",
            "se_beta",
            "ci_beta_lower",
            "ci_beta_upper",
            "p_value_slope_one",
            "r_squared",
            "sigma_residual",
            "residual_df",
            "dose_ratio",
            "gmr_at_dose_ratio",
            "gmr_ci_lower",
            "gmr_ci_upper",
            "strict_is_dose_proportional",
            "strict_classification",
            "liberal_is_dose_proportional",
            "liberal_classification",
            "lack_of_fit_f_statistic",
            "lack_of_fit_p_value",
            "lack_of_fit_adequate_fit",
            "curvature_anova_f_stat",
            "curvature_anova_p_value",
            "onset_dose_tier",
            "cohorts",
            "elasticity_segments",
        ],
        [
            Robj::from(fit.n_observations as i32),
            Robj::from(fit.n_subjects as i32),
            Robj::from(format!("{:?}", fit.se_method)),
            Robj::from(fit.alpha_intercept),
            Robj::from(fit.beta_slope),
            Robj::from(fit.se_beta),
            Robj::from(fit.ci_beta_lower),
            Robj::from(fit.ci_beta_upper),
            Robj::from(fit.p_value_slope_one),
            Robj::from(fit.r_squared),
            Robj::from(fit.sigma_residual),
            Robj::from(fit.residual_df as i32),
            Robj::from(decision.dose_ratio),
            Robj::from(decision.gmr_at_dose_ratio),
            Robj::from(decision.gmr_ci_lower),
            Robj::from(decision.gmr_ci_upper),
            Robj::from(decision.is_dose_proportional),
            Robj::from(format!("{:?}", decision.classification)),
            Robj::from(liberal_decision.is_dose_proportional),
            Robj::from(format!("{:?}", liberal_decision.classification)),
            Robj::from(
                summary
                    .lack_of_fit
                    .as_ref()
                    .map(|l| l.f_statistic)
                    .unwrap_or(f64::NAN),
            ),
            Robj::from(
                summary
                    .lack_of_fit
                    .as_ref()
                    .map(|l| l.p_value)
                    .unwrap_or(f64::NAN),
            ),
            Robj::from(
                summary
                    .lack_of_fit
                    .as_ref()
                    .map(|l| l.adequate_fit)
                    .unwrap_or(false),
            ),
            Robj::from(summary.curvature.anova_f_stat),
            Robj::from(summary.curvature.anova_p_value),
            Robj::from(summary.curvature.onset_dose_tier.unwrap_or(f64::NAN)),
            Robj::from(cohorts_list),
            Robj::from(elasticity_list),
        ],
    )
}

/// `opnca_sampling_design()`'s Rust half: proposes optimal sampling times from one or
/// more prior PK scenarios (CL/V/ka, optionally scaled from preclinical/IVIVE
/// estimates), an explicit sample-count constraint, and exposure-metric weights
/// (issue #36). `dose`/`clearance`/`volume`/`bioavailability` are parallel numeric
/// vectors, one entry per prior scenario; `ka` is the same shape but `NA` means IV
/// bolus for that scenario. Calls the same `opnca_ml::propose_sampling_design` the CLI
/// calls, so R and CLI output are bit-identical on the same input.
/// @noRd
#[allow(clippy::too_many_arguments)]
#[extendr]
fn rust_sampling_design(
    dose: Doubles,
    clearance: Doubles,
    volume: Doubles,
    ka: Doubles,
    bioavailability: Doubles,
    n_samples: i32,
    min_time: f64,
    max_time: f64,
    min_spacing: f64,
    weight_auc: f64,
    weight_cmax: f64,
    weight_terminal: f64,
    max_iterations: i32,
    learning_rate: f64,
) -> extendr_api::Result<List> {
    let doses = to_f64_vec(&dose);
    let clearances = to_f64_vec(&clearance);
    let volumes = to_f64_vec(&volume);
    let kas = to_f64_opt_vec(&ka);
    let bioavailabilities = to_f64_vec(&bioavailability);

    if doses.is_empty()
        || doses.len() != clearances.len()
        || doses.len() != volumes.len()
        || doses.len() != kas.len()
        || doses.len() != bioavailabilities.len()
    {
        return Err(Error::from(
            "dose/clearance/volume/ka/bioavailability must be non-empty, equal-length vectors"
                .to_string(),
        ));
    }

    let scenarios: Vec<opnca_ml::OneCompParameters> = (0..doses.len())
        .map(|i| opnca_ml::OneCompParameters {
            dose: doses[i],
            clearance: clearances[i],
            volume: volumes[i],
            ka: kas[i],
            bioavailability: bioavailabilities[i],
        })
        .collect();

    let mut config =
        opnca_ml::DesignOptimizationConfig::with_bounds(min_time, max_time, min_spacing);
    config.max_iterations = max_iterations.max(1) as usize;
    config.learning_rate = learning_rate;

    let weights = opnca_ml::SamplingObjectiveWeights {
        auc: weight_auc,
        cmax: weight_cmax,
        terminal_spread: weight_terminal,
    };

    let proposal = opnca_ml::propose_sampling_design(
        &scenarios,
        (n_samples.max(2)) as usize,
        &weights,
        &config,
    )
    .map_err(|e| Error::from(e.to_string()))?;

    let diagnostics_list = List::from_names_and_values(
        [
            "true_auc",
            "achieved_auc",
            "auc_relative_error",
            "true_tmax",
            "true_cmax",
            "achieved_cmax_proxy",
            "terminal_spread",
        ],
        [
            Robj::from(
                proposal
                    .per_scenario_diagnostics
                    .iter()
                    .map(|d| d.true_auc)
                    .collect::<Vec<_>>(),
            ),
            Robj::from(
                proposal
                    .per_scenario_diagnostics
                    .iter()
                    .map(|d| d.achieved_auc)
                    .collect::<Vec<_>>(),
            ),
            Robj::from(
                proposal
                    .per_scenario_diagnostics
                    .iter()
                    .map(|d| d.auc_relative_error)
                    .collect::<Vec<_>>(),
            ),
            Robj::from(
                proposal
                    .per_scenario_diagnostics
                    .iter()
                    .map(|d| d.true_tmax)
                    .collect::<Vec<_>>(),
            ),
            Robj::from(
                proposal
                    .per_scenario_diagnostics
                    .iter()
                    .map(|d| d.true_cmax)
                    .collect::<Vec<_>>(),
            ),
            Robj::from(
                proposal
                    .per_scenario_diagnostics
                    .iter()
                    .map(|d| d.achieved_cmax_proxy)
                    .collect::<Vec<_>>(),
            ),
            Robj::from(
                proposal
                    .per_scenario_diagnostics
                    .iter()
                    .map(|d| d.terminal_spread)
                    .collect::<Vec<_>>(),
            ),
        ],
    )?;

    List::from_names_and_values(
        [
            "optimal_times",
            "method",
            "iterations",
            "initial_loss",
            "final_loss",
            "diagnostics",
        ],
        [
            Robj::from(proposal.optimal_times.clone()),
            Robj::from(proposal.optimization.method.clone()),
            Robj::from(proposal.optimization.iterations as i32),
            Robj::from(proposal.optimization.initial_loss),
            Robj::from(proposal.optimization.final_loss),
            Robj::from(diagnostics_list),
        ],
    )
}

/// `opnca_metabolite()`'s Rust half: metabolite-to-parent MPR + ICH M3(R2)/FDA-MIST
/// screening, flip-flop kinetics diagnosis, and linear/saturable unbound (fu) exposure
/// (issue #34/CLAUDE.md "add ... metabolite/unbound ... to the cli and R packages").
/// `mode` selects which sub-analysis runs: `"ratio"`, `"kinetics"`, `"unbound_linear"`,
/// or `"unbound_saturable"`.
/// @noRd
#[allow(clippy::too_many_arguments)]
#[extendr]
fn rust_metabolite(
    mode: &str,
    subject_ids: Strings,
    parent_auc: Nullable<Doubles>,
    metabolite_auc: Nullable<Doubles>,
    parent_cmax: Nullable<Doubles>,
    metabolite_cmax: Nullable<Doubles>,
    parent_mw: Nullable<Doubles>,
    metabolite_mw: Nullable<Doubles>,
    parent_dose: Nullable<Doubles>,
    mist: bool,
    mist_threshold: f64,
    auc_basis: &str,
    lambda_z_parent: Nullable<Doubles>,
    lambda_z_metabolite: Nullable<Doubles>,
    flip_flop_rel_tol: f64,
    total_auc: Nullable<Doubles>,
    total_cmax: Nullable<Doubles>,
    fu: Nullable<Doubles>,
    fu_cv_percent: Nullable<Doubles>,
    fu_n_replicates: Nullable<Doubles>,
    dose: Nullable<Doubles>,
    vss: Nullable<Doubles>,
    time: Nullable<Doubles>,
    total_concentration: Nullable<Doubles>,
    kd: Nullable<f64>,
    bmax: Nullable<f64>,
    kd_cv_percent: Nullable<f64>,
    bmax_cv_percent: Nullable<f64>,
    alpha: f64,
) -> extendr_api::Result<List> {
    let raw_ids = to_string_vec(&subject_ids);

    match mode {
        "ratio" => {
            let subject_idx = r_subject_index_map(&raw_ids);
            let p_auc = to_f64_vec(&opnca_nonnull(parent_auc, "parent_auc")?);
            let m_auc = to_f64_vec(&opnca_nonnull(metabolite_auc, "metabolite_auc")?);
            let p_cmax = to_f64_vec(&opnca_nonnull(parent_cmax, "parent_cmax")?);
            let m_cmax = to_f64_vec(&opnca_nonnull(metabolite_cmax, "metabolite_cmax")?);
            let p_mw = to_f64_vec(&opnca_nonnull(parent_mw, "parent_mw")?);
            let m_mw = to_f64_vec(&opnca_nonnull(metabolite_mw, "metabolite_mw")?);
            let p_dose: Option<Vec<f64>> = match &parent_dose {
                Nullable::NotNull(v) => Some(to_f64_vec(v)),
                Nullable::Null => None,
            };
            let pairs: Vec<opnca_ml::ParentMetabolitePair> = (0..p_auc.len())
                .map(|i| opnca_ml::ParentMetabolitePair {
                    subject_id: subject_idx[i],
                    parent_auc: p_auc[i],
                    metabolite_auc: m_auc[i],
                    parent_cmax: p_cmax[i],
                    metabolite_cmax: m_cmax[i],
                    parent_mw: p_mw[i],
                    metabolite_mw: m_mw[i],
                    parent_dose: p_dose.as_ref().map(|v| v[i]),
                })
                .collect();
            let summary = opnca_ml::compute_metabolite_ratios(&pairs, alpha).map_err(Error::from)?;

            let basis = match auc_basis {
                "last" => opnca_ml::AucBasis::Last,
                "inf" => opnca_ml::AucBasis::Inf,
                _ => opnca_ml::AucBasis::SteadyStateTau,
            };
            let mut mist_ids = Vec::new();
            let mut mist_fractions = Vec::new();
            let mut mist_flags = Vec::new();
            let mut cohort_mist: Option<opnca_ml::MistDisproportionateAssessment> = None;
            if mist {
                for p in &pairs {
                    if let Ok(a) = opnca_ml::evaluate_mist_disproportionate_metabolite(
                        p.parent_auc,
                        p.metabolite_auc,
                        mist_threshold,
                        basis,
                    ) {
                        mist_ids.push(raw_ids[p.subject_id.min(raw_ids.len() - 1)].clone());
                        mist_fractions.push(a.metabolite_fraction_of_total);
                        mist_flags.push(a.is_disproportionate);
                    }
                }
                let n = pairs.len() as f64;
                if n > 0.0 {
                    let mean_p = pairs.iter().map(|p| p.parent_auc).sum::<f64>() / n;
                    let mean_m = pairs.iter().map(|p| p.metabolite_auc).sum::<f64>() / n;
                    cohort_mist = opnca_ml::evaluate_mist_disproportionate_metabolite(
                        mean_p,
                        mean_m,
                        mist_threshold,
                        basis,
                    )
                    .ok();
                }
            }
            let mist_list = List::from_names_and_values(
                ["subject_id", "fraction_of_total", "is_disproportionate"],
                [
                    Robj::from(mist_ids),
                    Robj::from(mist_fractions),
                    Robj::from(mist_flags),
                ],
            )?;

            List::from_names_and_values(
                [
                    "n_pairs",
                    "geometric_mean_mpr_auc",
                    "mpr_auc_ci_lower",
                    "mpr_auc_ci_upper",
                    "geometric_mean_mpr_cmax",
                    "mpr_cmax_ci_lower",
                    "mpr_cmax_ci_upper",
                    "apparent_formation_clearance",
                    "cohort_mist_fraction_of_total",
                    "cohort_mist_is_disproportionate",
                    "per_subject_mist",
                ],
                [
                    Robj::from(summary.n_pairs as i32),
                    Robj::from(summary.geometric_mean_mpr_auc),
                    Robj::from(summary.mpr_auc_ci_lower),
                    Robj::from(summary.mpr_auc_ci_upper),
                    Robj::from(summary.geometric_mean_mpr_cmax),
                    Robj::from(summary.mpr_cmax_ci_lower),
                    Robj::from(summary.mpr_cmax_ci_upper),
                    Robj::from(summary.apparent_formation_clearance.unwrap_or(f64::NAN)),
                    Robj::from(
                        cohort_mist
                            .as_ref()
                            .map(|c| c.metabolite_fraction_of_total)
                            .unwrap_or(f64::NAN),
                    ),
                    Robj::from(
                        cohort_mist
                            .as_ref()
                            .map(|c| c.is_disproportionate)
                            .unwrap_or(false),
                    ),
                    Robj::from(mist_list),
                ],
            )
        }
        "kinetics" => {
            let lp = to_f64_vec(&opnca_nonnull(lambda_z_parent, "lambda_z_parent")?);
            let lm = to_f64_vec(&opnca_nonnull(lambda_z_metabolite, "lambda_z_metabolite")?);
            let mut per_subject_class = Vec::new();
            let mut per_subject_half_life_p = Vec::new();
            let mut per_subject_half_life_m = Vec::new();
            for i in 0..lp.len() {
                let d = opnca_ml::diagnose_metabolite_kinetics(lp[i], lm[i], flip_flop_rel_tol)
                    .map_err(Error::from)?;
                per_subject_class.push(format!("{:?}", d.rate_limiting_kinetics));
                per_subject_half_life_p.push(d.half_life_parent);
                per_subject_half_life_m.push(d.half_life_metabolite);
            }
            let cohort = opnca_ml::diagnose_cohort_metabolite_kinetics(&lp, &lm, flip_flop_rel_tol).ok();

            List::from_names_and_values(
                [
                    "subject_id",
                    "lambda_z_parent",
                    "lambda_z_metabolite",
                    "half_life_parent",
                    "half_life_metabolite",
                    "classification",
                    "mean_lambda_z_parent",
                    "mean_lambda_z_metabolite",
                    "paired_t_statistic",
                    "p_value_equality",
                    "flip_flop_prevalence",
                ],
                [
                    Robj::from(raw_ids),
                    Robj::from(lp),
                    Robj::from(lm),
                    Robj::from(per_subject_half_life_p),
                    Robj::from(per_subject_half_life_m),
                    Robj::from(per_subject_class),
                    Robj::from(cohort.as_ref().map(|c| c.mean_lambda_z_parent).unwrap_or(f64::NAN)),
                    Robj::from(
                        cohort
                            .as_ref()
                            .map(|c| c.mean_lambda_z_metabolite)
                            .unwrap_or(f64::NAN),
                    ),
                    Robj::from(cohort.as_ref().map(|c| c.paired_t_statistic).unwrap_or(f64::NAN)),
                    Robj::from(cohort.as_ref().map(|c| c.p_value_equality).unwrap_or(f64::NAN)),
                    Robj::from(cohort.as_ref().map(|c| c.flip_flop_prevalence).unwrap_or(f64::NAN)),
                ],
            )
        }
        "unbound_linear" => {
            let t_auc = to_f64_vec(&opnca_nonnull(total_auc, "total_auc")?);
            let t_cmax = to_f64_vec(&opnca_nonnull(total_cmax, "total_cmax")?);
            let fu_vec = to_f64_vec(&opnca_nonnull(fu, "fu")?);
            let cv_vec: Option<Vec<f64>> = match &fu_cv_percent {
                Nullable::NotNull(v) => Some(to_f64_vec(v)),
                Nullable::Null => None,
            };
            let n_vec: Option<Vec<f64>> = match &fu_n_replicates {
                Nullable::NotNull(v) => Some(to_f64_vec(v)),
                Nullable::Null => None,
            };
            let dose_vec: Option<Vec<f64>> = match &dose {
                Nullable::NotNull(v) => Some(to_f64_vec(v)),
                Nullable::Null => None,
            };
            let vss_vec: Option<Vec<f64>> = match &vss {
                Nullable::NotNull(v) => Some(to_f64_vec(v)),
                Nullable::Null => None,
            };

            let mut unbound_fraction = Vec::new();
            let mut unbound_auc = Vec::new();
            let mut unbound_cmax = Vec::new();
            let mut ci_lower = Vec::new();
            let mut ci_upper = Vec::new();
            for i in 0..t_auc.len() {
                let d = dose_vec.as_ref().map(|v| v[i]);
                let v = vss_vec.as_ref().map(|v| v[i]);
                let has_precision = cv_vec.is_some() && n_vec.is_some();
                if has_precision {
                    let fu_measurement = opnca_ml::FuMeasurement {
                        value: fu_vec[i],
                        method: opnca_ml::FuAssayMethod::EquilibriumDialysis,
                        cv_percent: cv_vec.as_ref().map(|v| v[i]),
                        n_replicates: n_vec.as_ref().map(|v| v[i] as usize),
                    };
                    match opnca_ml::compute_constant_unbound_exposure_with_uncertainty(
                        t_auc[i],
                        t_cmax[i],
                        &fu_measurement,
                        d,
                        v,
                        alpha,
                    ) {
                        Ok(r) => {
                            unbound_fraction.push(r.unbound_fraction);
                            unbound_auc.push(r.unbound_auc);
                            unbound_cmax.push(r.unbound_cmax);
                            ci_lower.push(r.unbound_auc_ci_lower);
                            ci_upper.push(r.unbound_auc_ci_upper);
                        }
                        Err(e) => return Err(Error::from(e)),
                    }
                } else {
                    let r = opnca_ml::compute_constant_unbound_exposure(
                        t_auc[i], t_cmax[i], fu_vec[i], d, v,
                    )
                    .map_err(Error::from)?;
                    unbound_fraction.push(r.unbound_fraction);
                    unbound_auc.push(r.unbound_auc);
                    unbound_cmax.push(r.unbound_cmax);
                    ci_lower.push(f64::NAN);
                    ci_upper.push(f64::NAN);
                }
            }

            List::from_names_and_values(
                [
                    "subject_id",
                    "unbound_fraction",
                    "unbound_auc",
                    "unbound_cmax",
                    "unbound_auc_ci_lower",
                    "unbound_auc_ci_upper",
                ],
                [
                    Robj::from(raw_ids),
                    Robj::from(unbound_fraction),
                    Robj::from(unbound_auc),
                    Robj::from(unbound_cmax),
                    Robj::from(ci_lower),
                    Robj::from(ci_upper),
                ],
            )
        }
        "unbound_saturable" => {
            let kd_val = nullable_f64(kd)
                .ok_or_else(|| Error::from("kd is required for mode = \"unbound_saturable\""))?;
            let bmax_val = nullable_f64(bmax)
                .ok_or_else(|| Error::from("bmax is required for mode = \"unbound_saturable\""))?;
            let params = opnca_ml::LangmuirBindingParameters {
                kd: kd_val,
                bmax: bmax_val,
            };
            let times = to_f64_vec(&opnca_nonnull(time, "time")?);
            let concs = to_f64_vec(&opnca_nonnull(total_concentration, "total_concentration")?);

            // Group rows by subject id, preserving first-seen order, mirroring the CLI's ml_io layer.
            let mut order: Vec<String> = Vec::new();
            let mut grouped: std::collections::BTreeMap<String, (Vec<f64>, Vec<f64>)> =
                std::collections::BTreeMap::new();
            for i in 0..times.len() {
                let id = raw_ids[i].clone();
                if !grouped.contains_key(&id) {
                    order.push(id.clone());
                }
                let entry = grouped.entry(id).or_default();
                entry.0.push(times[i]);
                entry.1.push(concs[i]);
            }

            let kd_cv = nullable_f64(kd_cv_percent);
            let bmax_cv = nullable_f64(bmax_cv_percent);

            let mut out_ids = Vec::new();
            let mut auc_u = Vec::new();
            let mut linear_auc_u = Vec::new();
            let mut bias_pct = Vec::new();
            let mut cmax_u = Vec::new();
            let mut d_kd = Vec::new();
            let mut d_bmax = Vec::new();
            let mut ci_lower = Vec::new();
            let mut ci_upper = Vec::new();
            for id in order {
                let (t, c) = grouped.get(&id).expect("just inserted");
                let profile =
                    opnca_ml::compute_saturable_unbound_profile(t, c, &params).map_err(Error::from)?;
                let sensitivity = opnca_ml::evaluate_saturable_unbound_sensitivity(t, c, &params)
                    .map_err(Error::from)?;
                let uncertainty = match (kd_cv, bmax_cv) {
                    (Some(kcv), Some(bcv)) => Some(
                        opnca_ml::propagate_saturable_unbound_uncertainty(
                            profile.unbound_auc_last,
                            &sensitivity,
                            kd_val,
                            bmax_val,
                            kcv,
                            bcv,
                            alpha,
                        )
                        .map_err(Error::from)?,
                    ),
                    _ => None,
                };
                out_ids.push(id);
                auc_u.push(profile.unbound_auc_last);
                linear_auc_u.push(profile.linear_approx_auc);
                bias_pct.push(profile.saturation_bias_pct);
                cmax_u.push(profile.unbound_cmax);
                d_kd.push(sensitivity.d_auc_u_d_kd);
                d_bmax.push(sensitivity.d_auc_u_d_bmax);
                ci_lower.push(uncertainty.as_ref().map(|u| u.auc_unbound_ci_lower).unwrap_or(f64::NAN));
                ci_upper.push(uncertainty.as_ref().map(|u| u.auc_unbound_ci_upper).unwrap_or(f64::NAN));
            }

            List::from_names_and_values(
                [
                    "subject_id",
                    "unbound_auc_last",
                    "linear_approx_auc",
                    "saturation_bias_pct",
                    "unbound_cmax",
                    "d_auc_u_d_kd",
                    "d_auc_u_d_bmax",
                    "auc_u_ci_lower",
                    "auc_u_ci_upper",
                ],
                [
                    Robj::from(out_ids),
                    Robj::from(auc_u),
                    Robj::from(linear_auc_u),
                    Robj::from(bias_pct),
                    Robj::from(cmax_u),
                    Robj::from(d_kd),
                    Robj::from(d_bmax),
                    Robj::from(ci_lower),
                    Robj::from(ci_upper),
                ],
            )
        }
        other => Err(Error::from(format!(
            "unrecognized mode {other:?} (expected ratio, kinetics, unbound_linear, or unbound_saturable)"
        ))),
    }
}

fn parse_route_str_r(s: &str) -> Option<opnca_ml::AdministrationRoute> {
    let lower = s.to_lowercase();
    if lower.contains("oral")
        || lower.contains("extravascular")
        || lower == "po"
        || lower == "p.o."
        || lower.contains("tablet")
        || lower.contains("capsule")
        || lower.contains("solution")
    {
        Some(opnca_ml::AdministrationRoute::Oral)
    } else if lower.contains("bolus") || lower == "iv" || lower == "i.v." || lower == "iv_bolus" {
        Some(opnca_ml::AdministrationRoute::IvBolus)
    } else if lower.contains("infusion") || lower == "iv_infusion" {
        Some(opnca_ml::AdministrationRoute::Infusion)
    } else {
        None
    }
}

/// Normalizes a structure label for comparison: lowercase, with every run of
/// whitespace, `_`, `-` collapsed to one `-`, and `/` surrounded by nothing.
fn normalize_structure_label(spec: &str) -> String {
    let mut out = String::new();
    let mut pending_sep = false;
    for ch in spec.trim().to_lowercase().chars() {
        if ch.is_whitespace() || ch == '_' || ch == '-' || ch == '/' {
            if ch == '/' {
                out.push('/');
                pending_sep = false;
            } else {
                pending_sep = true;
            }
        } else {
            if pending_sep && !out.is_empty() && !out.ends_with('/') {
                out.push('-');
            }
            pending_sep = false;
            out.push(ch);
        }
    }
    out
}

/// Resolves `target_model`: first an exact match against the candidate
/// structures' own labels (the strings `ranked_candidates$structure` reports),
/// then the keyword heuristic, which must recognize at least one token.
fn resolve_target_structure(
    spec: &str,
    default_route: opnca_ml::AdministrationRoute,
) -> extendr_api::Result<opnca_ml::ModelStructure> {
    let wanted = normalize_structure_label(spec);
    for route in [
        default_route,
        opnca_ml::AdministrationRoute::Oral,
        opnca_ml::AdministrationRoute::IvBolus,
        opnca_ml::AdministrationRoute::Infusion,
    ] {
        for candidate in opnca_ml::default_candidate_pool(route) {
            if normalize_structure_label(&candidate.to_string()) == wanted {
                return Ok(candidate);
            }
        }
    }
    const KEYWORDS: &[&str] = &[
        "comp",
        "2c",
        "3c",
        "oral",
        "iv",
        "infusion",
        "extravascular",
        "po",
        "lag",
        "parallel",
        "saturable",
        "transit",
        "savic",
        "gamma",
        "zero-order",
        "zo",
        "mixed",
        "double-peak",
        "doublepeak",
        "michaelis",
        "mm",
        "ehr",
        "biliary",
        "recirc",
        "first-order",
    ];
    let raw = normalize_structure_label(spec);
    let recognized = raw
        .split(|c: char| !c.is_alphanumeric())
        .any(|w| KEYWORDS.contains(&w))
        || KEYWORDS.iter().any(|k| k.len() > 3 && raw.contains(k));
    if !recognized {
        return Err(Error::from(format!(
            "`target_model` {spec:?} does not match any candidate structure; use a structure \
             string from `ranked_candidates$structure` (e.g. \"1-Comp Oral / first-order\") or a \
             keyword such as \"1-comp-oral\""
        )));
    }
    parse_model_structure_r(spec, default_route)
}

fn parse_model_structure_r(
    spec: &str,
    default_route: opnca_ml::AdministrationRoute,
) -> extendr_api::Result<opnca_ml::ModelStructure> {
    let raw = normalize_structure_label(spec);
    let route = if raw.contains("iv-bolus") || raw.contains("ivbolus") || raw.contains("-iv") {
        opnca_ml::AdministrationRoute::IvBolus
    } else if raw.contains("infusion") {
        opnca_ml::AdministrationRoute::Infusion
    } else if raw.contains("oral") || raw.contains("extravascular") || raw.contains("-po") {
        opnca_ml::AdministrationRoute::Oral
    } else {
        default_route
    };

    let disposition = if raw.contains("3-comp") || raw.contains("3c") || raw.contains("three-comp")
    {
        opnca_ml::DispositionStructure::ThreeCompartment
    } else if raw.contains("2-comp") || raw.contains("2c") || raw.contains("two-comp") {
        opnca_ml::DispositionStructure::TwoCompartment
    } else {
        opnca_ml::DispositionStructure::OneCompartment
    };

    let elimination =
        if raw.contains("michaelis") || raw.contains("mm") || raw.contains("saturable-elim") {
            opnca_ml::EliminationStructure::MichaelisMenten
        } else {
            opnca_ml::EliminationStructure::Linear
        };

    let ehr = if raw.contains("ehr") || raw.contains("biliary") || raw.contains("recirc") {
        opnca_ml::EhrStructure::MassBalancedReservoir
    } else {
        opnca_ml::EhrStructure::None
    };

    let absorption = if route == opnca_ml::AdministrationRoute::Oral {
        if raw.contains("lag") {
            Some(opnca_ml::OralAbsorptionStructure::LaggedFirstOrder)
        } else if raw.contains("parallel") {
            Some(opnca_ml::OralAbsorptionStructure::ParallelFirstOrder)
        } else if raw.contains("saturable-abs") || raw.contains("saturable-absorption") {
            Some(opnca_ml::OralAbsorptionStructure::Saturable)
        } else if raw.contains("double-peak") || raw.contains("doublepeak") {
            Some(opnca_ml::OralAbsorptionStructure::DoublePeak)
        } else if raw.contains("zero-order") || raw.contains("zo") {
            Some(opnca_ml::OralAbsorptionStructure::ZeroOrder)
        } else if raw.contains("mixed") {
            Some(opnca_ml::OralAbsorptionStructure::MixedZeroFirstOrder)
        } else if raw.contains("transit-1")
            || raw.contains("1-transit")
            || raw.contains("1-stage-transit")
        {
            Some(opnca_ml::OralAbsorptionStructure::Transit { stages: 1 })
        } else if raw.contains("transit-2")
            || raw.contains("2-transit")
            || raw.contains("2-stage-transit")
        {
            Some(opnca_ml::OralAbsorptionStructure::Transit { stages: 2 })
        } else if raw.contains("transit-3")
            || raw.contains("3-transit")
            || raw.contains("3-stage-transit")
        {
            Some(opnca_ml::OralAbsorptionStructure::Transit { stages: 3 })
        } else if raw.contains("transit-4")
            || raw.contains("4-transit")
            || raw.contains("4-stage-transit")
        {
            Some(opnca_ml::OralAbsorptionStructure::Transit { stages: 4 })
        } else if raw.contains("savic") || raw.contains("gamma-transit") || raw.contains("gamma") {
            Some(opnca_ml::OralAbsorptionStructure::SavicGammaTransit)
        } else {
            Some(opnca_ml::OralAbsorptionStructure::FirstOrder)
        }
    } else {
        None
    };

    let structure = opnca_ml::ModelStructure {
        route,
        absorption,
        disposition,
        elimination,
        ehr,
    };
    structure
        .validate()
        .map_err(|e| Error::from(format!("invalid model structure {spec:?}: {e}")))
}

/// `opnca_fim()`'s Rust half: information-geometric FIM diagnostics,
/// compositional base model identification, and cohort IIV screening.
/// @noRd
#[allow(clippy::too_many_arguments)]
#[extendr]
fn rust_fim(
    ids: Strings,
    actual_time: Doubles,
    concentration: Doubles,
    dose: Doubles,
    route: Strings,
    infusion_duration: Nullable<Doubles>,
    lloq: Nullable<Doubles>,
    excluded: Nullable<Logicals>,
    blq: Nullable<Logicals>,
    missing: Nullable<Logicals>,
    predose: &str,
    profile_id: Nullable<&str>,
    mode: &str,
    error_model: &str,
    sigma: f64,
    sigma_add: f64,
    sigma_prop: f64,
    target_model: Nullable<&str>,
    top_k: i32,
    max_iterations: i32,
    tolerance: f64,
    min_coverage: f64,
    delta_gic: f64,
    iiv_min_subjects: i32,
    iiv_alpha: f64,
    iiv_min_i_squared: f64,
    iiv_min_variability: f64,
    export_ie: bool,
) -> extendr_api::Result<List> {
    let ids_vec = to_string_vec(&ids);
    let times_vec = to_f64_vec(&actual_time);
    let concs_vec = to_f64_vec(&concentration);
    let dose_vec = to_f64_vec(&dose);
    let route_vec = to_string_vec(&route);
    let n_rows = ids_vec.len();
    if n_rows == 0 {
        return Err(Error::from("input dataset is empty"));
    }
    let per_row = |name: &str, len: usize| -> extendr_api::Result<()> {
        if len == n_rows {
            Ok(())
        } else {
            Err(Error::from(format!(
                "{name} has {len} values but the data has {n_rows} rows"
            )))
        }
    };
    per_row("actual_time", times_vec.len())?;
    per_row("concentration", concs_vec.len())?;
    per_row("dose", dose_vec.len())?;
    per_row("route", route_vec.len())?;
    let tinf_vec = match infusion_duration {
        Nullable::NotNull(d) => {
            per_row("infusion_duration", d.len())?;
            Some(to_f64_vec(&d))
        }
        Nullable::Null => None,
    };
    let lloq_vec = match lloq {
        Nullable::NotNull(d) => {
            per_row("lloq", d.len())?;
            Some(to_f64_vec(&d))
        }
        Nullable::Null => None,
    };
    let state_mask =
        |x: Nullable<Logicals>, name: &str| -> extendr_api::Result<Option<Vec<bool>>> {
            match x {
                Nullable::NotNull(v) => {
                    per_row(name, v.len())?;
                    to_bool_vec(&v, name).map(Some)
                }
                Nullable::Null => Ok(None),
            }
        };
    let excluded_vec = state_mask(excluded, "excluded")?;
    let blq_vec = state_mask(blq, "blq")?;
    let missing_vec = state_mask(missing, "missing")?;
    let flag = |v: &Option<Vec<bool>>, i: usize| v.as_ref().is_some_and(|x| x[i]);
    if let Some(row) = (0..n_rows).find(|&i| flag(&blq_vec, i) && flag(&missing_vec, i)) {
        return Err(Error::from(format!(
            "row {} is flagged both BLQ and missing; a BLQ assay result is not an absent sample",
            row + 1
        )));
    }
    let predose_policy = match predose.to_lowercase().as_str() {
        "omit" => opnca_ml::PredosePolicy::Omit,
        "error" => opnca_ml::PredosePolicy::Error,
        other => {
            return Err(Error::from(format!(
                "unrecognized predose policy {other:?} (expected \"omit\" or \"error\")"
            )))
        }
    };
    let lognormal = !matches!(
        error_model.to_lowercase().as_str(),
        "additive" | "proportional" | "combined"
    );

    // Group rows by profile (first-seen order), then resolve each profile from its RETAINED
    // (non-excluded) rows only: dose, route and infusion duration must agree there, and an
    // excluded row (a predose record, a withdrawn sample, an undosed subject) may leave them
    // blank. Nothing is filled in from another profile.
    let mut order: Vec<String> = Vec::new();
    let mut rows_of: std::collections::HashMap<String, Vec<usize>> =
        std::collections::HashMap::new();
    for (i, id) in ids_vec.iter().enumerate() {
        rows_of
            .entry(id.clone())
            .or_insert_with(|| {
                order.push(id.clone());
                Vec::new()
            })
            .push(i);
    }
    let first_in_data = order[0].clone();

    #[derive(Default)]
    struct Accounting {
        profile: String,
        supplied: i32,
        retained: i32,
        excluded: i32,
        missing: i32,
        predose: i32,
        blq: i32,
        status: String,
        reason: String,
    }
    let mut accounting: Vec<Accounting> = Vec::new();
    let mut profiles: Vec<opnca_ml::FimProfile> = Vec::new();

    for id in &order {
        let rows = &rows_of[id];
        let mut acc = Accounting {
            profile: id.clone(),
            supplied: rows.len() as i32,
            status: "fit".into(),
            ..Accounting::default()
        };
        let retained: Vec<usize> = rows
            .iter()
            .copied()
            .filter(|&r| !flag(&excluded_vec, r))
            .collect();
        if retained.is_empty() {
            acc.excluded = rows.len() as i32;
            acc.status = "skipped".into();
            acc.reason = "ALL_EXCLUDED: every observation of this profile is excluded".into();
            accounting.push(acc);
            continue;
        }

        // Dose, route and infusion duration are read from the retained rows. A blank cell on a
        // later row states nothing (as everywhere else in the package, only the first retained
        // row's value is the profile's), but two different stated values conflict, and a profile
        // whose first retained row has no usable value is refused rather than filled in.
        let dose_of = |r: usize| dose_vec[r];
        let first = retained[0];
        if !dose_of(first).is_finite() || dose_of(first) <= 0.0 {
            return Err(Error::from(format!(
                "profile {id:?} has a missing or non-positive dose on its first retained row \
                 (data row {}); supply the dose or exclude the row",
                first + 1
            )));
        }
        if let Some(&other) = retained
            .iter()
            .find(|&&r| !dose_of(r).is_nan() && dose_of(r) != dose_of(first))
        {
            return Err(Error::from(format!(
                "profile {id:?} has conflicting doses on its retained rows: {} (data row {}) and {} \
                 (data row {}); the dose must be constant within a profile",
                dose_of(first),
                first + 1,
                dose_of(other),
                other + 1
            )));
        }
        // Route: recognised on the first retained row, and never contradicted by another.
        let route_of = |r: usize| parse_route_str_r(&route_vec[r]);
        let route_first = route_of(first).ok_or_else(|| {
            Error::from(format!(
                "profile {id:?} has an unrecognised route {:?} on its first retained row (data row {})",
                route_vec[first],
                first + 1
            ))
        })?;
        if let Some(&other) = retained
            .iter()
            .find(|&&r| !route_vec[r].trim().is_empty() && route_of(r) != Some(route_first))
        {
            return Err(Error::from(format!(
                "profile {id:?} has conflicting routes on its retained rows: {:?} (data row {}) and \
                 {:?} (data row {})",
                route_vec[first],
                first + 1,
                route_vec[other],
                other + 1
            )));
        }
        // Infusion duration: required for an infusion, never guessed.
        let administration = match route_first {
            opnca_ml::AdministrationRoute::IvBolus => opnca_ml::Administration::iv_bolus(),
            opnca_ml::AdministrationRoute::Oral => opnca_ml::Administration::oral(),
            opnca_ml::AdministrationRoute::Infusion => {
                let durations = tinf_vec.as_ref().ok_or_else(|| {
                    Error::from(format!(
                        "profile {id:?} is an infusion but no infusion_duration was supplied"
                    ))
                })?;
                let d = durations[first];
                if !d.is_finite() || d <= 0.0 {
                    return Err(Error::from(format!(
                        "profile {id:?} has a missing or non-positive infusion duration on its \
                         first retained row (data row {})",
                        first + 1
                    )));
                }
                if let Some(&other) = retained
                    .iter()
                    .find(|&&r| !durations[r].is_nan() && durations[r] != d)
                {
                    return Err(Error::from(format!(
                        "profile {id:?} has conflicting infusion durations on its retained rows: \
                         {} (data row {}) and {} (data row {})",
                        d,
                        first + 1,
                        durations[other],
                        other + 1
                    )));
                }
                opnca_ml::Administration::infusion(d).map_err(|e| Error::from(e.to_string()))?
            }
        };
        // LLOQ: one value per profile. Different profiles may differ; a profile whose own
        // retained rows disagree is refused rather than fitted with one of the values.
        let profile_lloq = match &lloq_vec {
            None => None,
            Some(values) => {
                let mut distinct: Vec<f64> = Vec::new();
                for &r in &retained {
                    let v = values[r];
                    if v.is_finite() && !distinct.contains(&v) {
                        distinct.push(v);
                    }
                }
                if distinct.len() > 1 {
                    return Err(Error::from(format!(
                        "profile {id:?} has more than one LLOQ on its retained rows ({}); the \
                         likelihood supports one LLOQ per profile (different profiles may differ), \
                         so this is an unsupported policy",
                        distinct
                            .iter()
                            .map(|v| v.to_string())
                            .collect::<Vec<_>>()
                            .join(", ")
                    )));
                }
                distinct.first().copied()
            }
        };
        if !lognormal && retained.iter().any(|&r| flag(&blq_vec, r)) {
            return Err(Error::from(format!(
                "profile {id:?} has BLQ observations, which only the lognormal error model \
                 censors; use error_model = \"lognormal\", or flag them missing or excluded"
            )));
        }

        let observations: Vec<opnca_ml::FimObservation> = rows
            .iter()
            .map(|&r| {
                let state = if flag(&excluded_vec, r) {
                    opnca_ml::ObservationState::Excluded
                } else if flag(&missing_vec, r) {
                    opnca_ml::ObservationState::Missing
                } else if flag(&blq_vec, r) {
                    opnca_ml::ObservationState::Blq
                } else {
                    opnca_ml::ObservationState::Quantified
                };
                opnca_ml::FimObservation {
                    time: times_vec[r],
                    concentration: (!concs_vec[r].is_nan()).then_some(concs_vec[r]),
                    state,
                }
            })
            .collect();
        let (profile, counts) = opnca_ml::FimProfile::from_observations(
            id,
            dose_of(first),
            administration,
            profile_lloq,
            &observations,
            predose_policy,
        )
        .map_err(|e| Error::from(e.to_string()))?;
        acc.retained = counts.retained as i32;
        acc.excluded = counts.excluded as i32;
        acc.missing = counts.missing as i32;
        acc.predose = counts.predose as i32;
        acc.blq = counts.blq as i32;
        match profile.validate() {
            Ok(()) => profiles.push(profile),
            Err(e) => {
                acc.status = "skipped".into();
                acc.reason = format!("INELIGIBLE: {e}");
            }
        }
        accounting.push(acc);
    }

    // Which profile do the profile and initial-estimate modes fit? The one named by
    // `profile_id`, or the first profile of the data. If it cannot be fitted the call says
    // why; it never falls through to a different subject.
    let cohort_mode = mode == "cohort";
    let selected_index = if cohort_mode {
        None
    } else {
        let wanted = match profile_id {
            Nullable::NotNull(p) if !p.trim().is_empty() => p.to_string(),
            _ => first_in_data,
        };
        if !rows_of.contains_key(&wanted) {
            return Err(Error::from(format!(
                "profile_id {wanted:?} is not in the data"
            )));
        }
        match profiles.iter().position(|p| p.profile_id == wanted) {
            Some(i) => Some(i),
            None => {
                let reason = accounting
                    .iter()
                    .find(|a| a.profile == wanted)
                    .map(|a| a.reason.clone())
                    .unwrap_or_default();
                return Err(Error::from(format!(
                    "profile {wanted:?} cannot be fitted ({reason}); no other profile was fitted \
                     in its place"
                )));
            }
        }
    };

    if profiles.is_empty() {
        let reasons: Vec<String> = accounting
            .iter()
            .map(|a| format!("{}: {}", a.profile, a.reason))
            .collect();
        return Err(Error::from(format!(
            "no profile is eligible for fitting ({})",
            reasons.join("; ")
        )));
    }
    let fit_index = selected_index.unwrap_or(0);
    let default_route = profiles[fit_index].administration.route;

    let error_structure = match error_model.to_lowercase().as_str() {
        "additive" => opnca_ml::ResidualErrorStructure::Additive { sigma_add },
        "proportional" => opnca_ml::ResidualErrorStructure::Proportional { sigma_prop },
        "combined" => opnca_ml::ResidualErrorStructure::Combined {
            sigma_add,
            sigma_prop,
        },
        // The LLOQ is per profile (`FimProfile::lloq`), not a cohort-wide constant.
        _ => opnca_ml::ResidualErrorStructure::LogNormal {
            sigma_log: sigma,
            lloq: None,
        },
    };

    let target_spec = match target_model {
        Nullable::NotNull(s) if !s.trim().is_empty() => Some(s.trim()),
        _ => None,
    };

    let candidate_pool = if let Some(spec) = target_spec {
        let s = resolve_target_structure(spec, default_route)?;
        Some(vec![s])
    } else {
        None
    };

    let search_config = opnca_ml::ModelSearchConfig {
        error_structure,
        candidate_pool,
        max_iterations: max_iterations.max(1) as usize,
        tolerance,
        minimum_cohort_coverage: min_coverage,
        alternative_delta_gic: delta_gic,
        iiv_minimum_subjects: iiv_min_subjects.max(2) as usize,
        iiv_heterogeneity_alpha: iiv_alpha,
        iiv_minimum_i_squared_pct: iiv_min_i_squared,
        iiv_minimum_practical_variability_pct: iiv_min_variability,
    };

    let result: extendr_api::Result<List> = match mode {
        "cohort" => {
            let report = opnca_ml::identify_cohort_base_model(&profiles, &search_config)
                .map_err(|e| Error::from(e.to_string()))?;

            let cand_structures: Vec<String> = report
                .candidate_support
                .iter()
                .map(|c| c.structure.to_string())
                .collect();
            let cand_eligible: Vec<i32> = report
                .candidate_support
                .iter()
                .map(|c| c.eligible_subjects as i32)
                .collect();
            let cand_successful: Vec<i32> = report
                .candidate_support
                .iter()
                .map(|c| c.successful_subjects as i32)
                .collect();
            let cand_coverage: Vec<f64> = report
                .candidate_support
                .iter()
                .map(|c| c.coverage)
                .collect();
            let cand_mean_dgic: Vec<f64> = report
                .candidate_support
                .iter()
                .map(|c| c.mean_delta_gic)
                .collect();
            let cand_med_dgic: Vec<f64> = report
                .candidate_support
                .iter()
                .map(|c| c.median_delta_gic)
                .collect();
            let cand_winners: Vec<i32> = report
                .candidate_support
                .iter()
                .map(|c| c.individual_winner_count as i32)
                .collect();

            let candidate_support_list = List::from_names_and_values(
                [
                    "structure",
                    "eligible_subjects",
                    "successful_subjects",
                    "coverage",
                    "mean_delta_gic",
                    "median_delta_gic",
                    "winner_count",
                ],
                [
                    Robj::from(cand_structures),
                    Robj::from(cand_eligible),
                    Robj::from(cand_successful),
                    Robj::from(cand_coverage),
                    Robj::from(cand_mean_dgic),
                    Robj::from(cand_med_dgic),
                    Robj::from(cand_winners),
                ],
            );

            let param_names: Vec<String> = report
                .cohort_parameters
                .iter()
                .map(|p| p.name.clone())
                .collect();
            let param_transforms: Vec<String> = report
                .cohort_parameters
                .iter()
                .map(|p| p.transform.clone())
                .collect();
            let param_typical: Vec<f64> = report
                .cohort_parameters
                .iter()
                .map(|p| p.typical_value)
                .collect();
            let param_ci_low: Vec<f64> = report
                .cohort_parameters
                .iter()
                .map(|p| p.confidence_interval_lower)
                .collect();
            let param_ci_upp: Vec<f64> = report
                .cohort_parameters
                .iter()
                .map(|p| p.confidence_interval_upper)
                .collect();
            let param_bsv: Vec<f64> = report
                .cohort_parameters
                .iter()
                .map(|p| p.iiv_cv_or_relative_spread_pct)
                .collect();
            let param_cochran_q: Vec<f64> = report
                .cohort_parameters
                .iter()
                .map(|p| p.cochran_q)
                .collect();
            let param_p_val: Vec<f64> = report
                .cohort_parameters
                .iter()
                .map(|p| p.heterogeneity_p_value)
                .collect();
            let param_i2: Vec<f64> = report
                .cohort_parameters
                .iter()
                .map(|p| p.i_squared_pct)
                .collect();
            let param_iiv_rec: Vec<bool> = report
                .cohort_parameters
                .iter()
                .map(|p| p.iiv_recommended)
                .collect();
            let param_reasons: Vec<String> = report
                .cohort_parameters
                .iter()
                .map(|p| p.recommendation_reason.clone())
                .collect();

            let cohort_parameters_list = List::from_names_and_values(
                [
                    "parameter",
                    "transform",
                    "typical_value",
                    "ci_lower",
                    "ci_upper",
                    "bsv_pct",
                    "cochran_q",
                    "p_value",
                    "i_squared_pct",
                    "iiv_recommended",
                    "recommendation_reason",
                ],
                [
                    Robj::from(param_names),
                    Robj::from(param_transforms),
                    Robj::from(param_typical),
                    Robj::from(param_ci_low),
                    Robj::from(param_ci_upp),
                    Robj::from(param_bsv),
                    Robj::from(param_cochran_q),
                    Robj::from(param_p_val),
                    Robj::from(param_i2),
                    Robj::from(param_iiv_rec),
                    Robj::from(param_reasons),
                ],
            );

            let sub_ids: Vec<String> = report
                .subject_reports
                .iter()
                .map(|s| s.profile_id.clone())
                .collect();
            let sub_models: Vec<String> = report
                .subject_reports
                .iter()
                .map(|s| s.recommended_structure.to_string())
                .collect();
            let sub_loglik: Vec<f64> = report
                .subject_reports
                .iter()
                .map(|s| s.recommended_fit.log_likelihood)
                .collect();
            let sub_aic: Vec<f64> = report
                .subject_reports
                .iter()
                .map(|s| s.recommended_fit.aic)
                .collect();
            let sub_bic: Vec<f64> = report
                .subject_reports
                .iter()
                .map(|s| s.recommended_fit.bic)
                .collect();
            let sub_gic: Vec<f64> = report
                .subject_reports
                .iter()
                .map(|s| s.recommended_fit.gic)
                .collect();
            let sub_cond: Vec<f64> = report
                .subject_reports
                .iter()
                .map(|s| s.recommended_fit.fim_diagnostics.condition_number)
                .collect();
            let sub_rse: Vec<f64> = report
                .subject_reports
                .iter()
                .map(|s| s.recommended_fit.fim_diagnostics.max_rse_pct)
                .collect();
            let sub_status: Vec<String> = report
                .subject_reports
                .iter()
                .map(|s| {
                    format!(
                        "{:?}",
                        s.recommended_fit.fim_diagnostics.identifiability_status
                    )
                })
                .collect();
            let sub_conv: Vec<bool> = report
                .subject_reports
                .iter()
                .map(|s| s.recommended_fit.converged)
                .collect();

            let subject_winners_list = List::from_names_and_values(
                [
                    "profile_id",
                    "recommended_model",
                    "log_likelihood",
                    "aic",
                    "bic",
                    "gic",
                    "condition_number",
                    "max_rse_pct",
                    "identifiability_status",
                    "converged",
                ],
                [
                    Robj::from(sub_ids),
                    Robj::from(sub_models),
                    Robj::from(sub_loglik),
                    Robj::from(sub_aic),
                    Robj::from(sub_bic),
                    Robj::from(sub_gic),
                    Robj::from(sub_cond),
                    Robj::from(sub_rse),
                    Robj::from(sub_status),
                    Robj::from(sub_conv),
                ],
            );

            let (nonmem, monolix, pumas, nlmixr2) = if export_ie {
                opnca_ml::format_cohort_parameter_blocks(&report.cohort_parameters)
            } else {
                (String::new(), String::new(), String::new(), String::new())
            };

            let ie_list = List::from_names_and_values(
                ["nonmem", "monolix", "pumas", "nlmixr2"],
                [
                    Robj::from(nonmem),
                    Robj::from(monolix),
                    Robj::from(pumas),
                    Robj::from(nlmixr2),
                ],
            );

            List::from_names_and_values(
                [
                    "mode",
                    "recommended_structure",
                    "route",
                    "subject_count",
                    "candidate_support",
                    "cohort_parameters",
                    "subject_winners",
                    "initial_estimates",
                    "disclaimer",
                ],
                [
                    Robj::from("cohort"),
                    Robj::from(report.cohort_recommended_structure.to_string()),
                    Robj::from(report.route.to_string()),
                    Robj::from(report.subject_count as i32),
                    candidate_support_list.into_robj(),
                    cohort_parameters_list.into_robj(),
                    subject_winners_list.into_robj(),
                    ie_list.into_robj(),
                    Robj::from(report.screening_disclaimer),
                ],
            )
        }
        "profile" => {
            let report = opnca_ml::identify_base_model(&profiles[fit_index], &search_config)
                .map_err(|e| Error::from(e.to_string()))?;

            let ranks: Vec<i32> = (1..=report.ranked_candidates.len() as i32).collect();
            let structures: Vec<String> = report
                .ranked_candidates
                .iter()
                .map(|f| f.structure.to_string())
                .collect();
            let deviances: Vec<f64> = report
                .ranked_candidates
                .iter()
                .map(|f| f.objective_deviance)
                .collect();
            let residual_ses: Vec<f64> = report
                .ranked_candidates
                .iter()
                .map(|f| f.residual_se)
                .collect();
            let log_liks: Vec<f64> = report
                .ranked_candidates
                .iter()
                .map(|f| f.log_likelihood)
                .collect();
            let aics: Vec<f64> = report.ranked_candidates.iter().map(|f| f.aic).collect();
            let bics: Vec<f64> = report.ranked_candidates.iter().map(|f| f.bic).collect();
            let gics: Vec<f64> = report.ranked_candidates.iter().map(|f| f.gic).collect();
            let cond_nos: Vec<f64> = report
                .ranked_candidates
                .iter()
                .map(|f| f.fim_diagnostics.condition_number)
                .collect();
            let max_rses: Vec<f64> = report
                .ranked_candidates
                .iter()
                .map(|f| f.fim_diagnostics.max_rse_pct)
                .collect();
            let statuses: Vec<String> = report
                .ranked_candidates
                .iter()
                .map(|f| format!("{:?}", f.fim_diagnostics.identifiability_status))
                .collect();
            let convs: Vec<bool> = report
                .ranked_candidates
                .iter()
                .map(|f| f.converged)
                .collect();

            let ranked_list = List::from_names_and_values(
                [
                    "rank",
                    "structure",
                    "deviance",
                    "residual_se",
                    "log_likelihood",
                    "aic",
                    "bic",
                    "gic",
                    "condition_number",
                    "max_rse_pct",
                    "identifiability_status",
                    "converged",
                ],
                [
                    Robj::from(ranks),
                    Robj::from(structures),
                    Robj::from(deviances),
                    Robj::from(residual_ses),
                    Robj::from(log_liks),
                    Robj::from(aics),
                    Robj::from(bics),
                    Robj::from(gics),
                    Robj::from(cond_nos),
                    Robj::from(max_rses),
                    Robj::from(statuses),
                    Robj::from(convs),
                ],
            );

            let win = &report.recommended_fit;
            let p_names = win.parameter_names.clone();
            let p_ests = win.parameter_estimates.clone();
            let p_ses = win.fim_diagnostics.standard_errors.clone();
            let p_rses = win.fim_diagnostics.relative_standard_errors_pct.clone();

            let param_list = List::from_names_and_values(
                ["parameter", "estimate", "standard_error", "rse_pct"],
                [
                    Robj::from(p_names),
                    Robj::from(p_ests),
                    Robj::from(p_ses),
                    Robj::from(p_rses),
                ],
            );

            // Fitted-curve-vs-observed overlay for the app's FIM `profile`
            // mode plot (opnca-r issue #5): a dense time grid across the
            // observed span, evaluated through the winning fit's own
            // PkManifoldModel - not a re-derivation, this is the same model
            // `win` already carries its estimated parameters on.
            let observed_time = profiles[fit_index].times.clone();
            let observed_concentration = profiles[fit_index].concentrations.clone();
            let t_max = observed_time.iter().cloned().fold(0.0_f64, f64::max);
            let fitted_time: Vec<f64> = (0..=200).map(|i| t_max * (i as f64) / 200.0).collect();
            let fitted_concentration = win
                .model
                .evaluate_concentrations(&fitted_time)
                .map_err(|e| Error::from(e.to_string()))?;

            // Optional per-candidate curves and parameters for the top `top_k`
            // ranked fits (opnca issue #50), in long form. Empty when top_k = 0.
            let k = top_k.max(0) as usize;
            let mut curve_structure: Vec<String> = Vec::new();
            let mut curve_rank: Vec<i32> = Vec::new();
            let mut curve_time: Vec<f64> = Vec::new();
            let mut curve_conc: Vec<f64> = Vec::new();
            let mut cp_structure: Vec<String> = Vec::new();
            let mut cp_rank: Vec<i32> = Vec::new();
            let mut cp_name: Vec<String> = Vec::new();
            let mut cp_est: Vec<f64> = Vec::new();
            let mut cp_se: Vec<f64> = Vec::new();
            let mut cp_rse: Vec<f64> = Vec::new();
            for (i, fit) in report.ranked_candidates.iter().take(k).enumerate() {
                let label = fit.structure.to_string();
                let conc = fit
                    .model
                    .evaluate_concentrations(&fitted_time)
                    .map_err(|e| Error::from(e.to_string()))?;
                for (t, c) in fitted_time.iter().zip(conc) {
                    curve_structure.push(label.clone());
                    curve_rank.push(i as i32 + 1);
                    curve_time.push(*t);
                    curve_conc.push(c);
                }
                let diag = &fit.fim_diagnostics;
                for (j, name) in fit.parameter_names.iter().enumerate() {
                    cp_structure.push(label.clone());
                    cp_rank.push(i as i32 + 1);
                    cp_name.push(name.clone());
                    cp_est.push(fit.parameter_estimates[j]);
                    cp_se.push(diag.standard_errors.get(j).copied().unwrap_or(f64::NAN));
                    cp_rse.push(
                        diag.relative_standard_errors_pct
                            .get(j)
                            .copied()
                            .unwrap_or(f64::NAN),
                    );
                }
            }

            List::from_names_and_values(
                [
                    "mode",
                    "profile_id",
                    "route",
                    "dose",
                    "sample_count",
                    "recommended_structure",
                    "selection_rationale",
                    "ranked_candidates",
                    "parameter_estimates",
                    "observed_time",
                    "observed_concentration",
                    "fitted_time",
                    "fitted_concentration",
                    "curve_structure",
                    "curve_rank",
                    "curve_time",
                    "curve_concentration",
                    "cand_param_structure",
                    "cand_param_rank",
                    "cand_param_name",
                    "cand_param_estimate",
                    "cand_param_se",
                    "cand_param_rse_pct",
                ],
                [
                    Robj::from("profile"),
                    Robj::from(report.profile_id),
                    Robj::from(report.administration.route.to_string()),
                    Robj::from(report.dose),
                    Robj::from(report.sample_count as i32),
                    Robj::from(report.recommended_structure.to_string()),
                    Robj::from(report.selection_rationale),
                    ranked_list.into_robj(),
                    param_list.into_robj(),
                    Robj::from(observed_time),
                    Robj::from(observed_concentration),
                    Robj::from(fitted_time),
                    Robj::from(fitted_concentration),
                    Robj::from(curve_structure),
                    Robj::from(curve_rank),
                    Robj::from(curve_time),
                    Robj::from(curve_conc),
                    Robj::from(cp_structure),
                    Robj::from(cp_rank),
                    Robj::from(cp_name),
                    Robj::from(cp_est),
                    Robj::from(cp_se),
                    Robj::from(cp_rse),
                ],
            )
        }
        "initial_estimates" | "initial-estimates" | "ie" => {
            let target_structure = if let Some(spec) = target_spec {
                resolve_target_structure(spec, default_route)?
            } else {
                let ident = opnca_ml::identify_base_model(&profiles[fit_index], &search_config)
                    .map_err(|e| Error::from(e.to_string()))?;
                ident.recommended_structure
            };

            let report = opnca_ml::provide_robust_initial_estimates(
                &profiles[fit_index],
                target_structure,
                &search_config,
            )
            .map_err(|e| Error::from(e.to_string()))?;

            let anchors_list = List::from_names_and_values(
                [
                    "cmax",
                    "tmax",
                    "auc_last",
                    "auc_inf",
                    "lambda_z",
                    "cl_anchor",
                    "vz_anchor",
                ],
                [
                    Robj::from(report.nca_anchors.cmax),
                    Robj::from(report.nca_anchors.tmax),
                    Robj::from(report.nca_anchors.auc_last),
                    Robj::from(report.nca_anchors.auc_inf),
                    Robj::from(report.nca_anchors.lambda_z),
                    Robj::from(report.nca_anchors.cl_anchor),
                    Robj::from(report.nca_anchors.vz_anchor),
                ],
            );

            let params_list = List::from_names_and_values(
                ["parameter", "estimate"],
                [
                    Robj::from(report.refined_fit.parameter_names),
                    Robj::from(report.refined_fit.parameter_estimates),
                ],
            );

            List::from_names_and_values(
                [
                    "mode",
                    "target_structure",
                    "nca_anchors",
                    "refined_parameters",
                    "nonmem_theta_block",
                    "monolix_block",
                    "pumas_block",
                    "nlmixr2_block",
                ],
                [
                    Robj::from("initial_estimates"),
                    Robj::from(report.target_structure.to_string()),
                    anchors_list.into_robj(),
                    params_list.into_robj(),
                    Robj::from(report.nonmem_theta_block),
                    Robj::from(report.monolix_block),
                    Robj::from(report.pumas_block),
                    Robj::from(report.nlmixr2_block),
                ],
            )
        }
        other => Err(Error::from(format!(
            "unrecognized mode {other:?} (expected cohort, profile, or initial_estimates)"
        ))),
    };

    // Row accounting for every profile in the data, fitted or skipped, so a caller can see
    // what was left out and why. The existing result fields are unchanged.
    let result = result?;
    let mut names: Vec<String> = Vec::new();
    let mut values: Vec<Robj> = Vec::new();
    for (name, value) in result.iter() {
        names.push(name.to_string());
        values.push(value);
    }
    names.push("observation_accounting".into());
    values.push(
        List::from_names_and_values(
            [
                "profile_id",
                "supplied",
                "retained",
                "excluded",
                "missing",
                "predose",
                "blq",
                "status",
                "reason",
            ],
            [
                Robj::from(
                    accounting
                        .iter()
                        .map(|a| a.profile.clone())
                        .collect::<Vec<_>>(),
                ),
                Robj::from(accounting.iter().map(|a| a.supplied).collect::<Vec<_>>()),
                Robj::from(accounting.iter().map(|a| a.retained).collect::<Vec<_>>()),
                Robj::from(accounting.iter().map(|a| a.excluded).collect::<Vec<_>>()),
                Robj::from(accounting.iter().map(|a| a.missing).collect::<Vec<_>>()),
                Robj::from(accounting.iter().map(|a| a.predose).collect::<Vec<_>>()),
                Robj::from(accounting.iter().map(|a| a.blq).collect::<Vec<_>>()),
                Robj::from(
                    accounting
                        .iter()
                        .map(|a| a.status.clone())
                        .collect::<Vec<_>>(),
                ),
                Robj::from(
                    accounting
                        .iter()
                        .map(|a| a.reason.clone())
                        .collect::<Vec<_>>(),
                ),
            ],
        )?
        .into_robj(),
    );
    List::from_names_and_values(names, values)
}

fn opnca_nonnull(x: Nullable<Doubles>, name: &str) -> extendr_api::Result<Doubles> {
    match x {
        Nullable::NotNull(v) => Ok(v),
        Nullable::Null => Err(Error::from(format!("{name} is required for this mode"))),
    }
}

// Macro to generate exports.
// This ensures exported functions are registered with R.
// See corresponding C code in `entrypoint.c`.
/// Matrix of an `f64` tensor in R's column-major `[profile, time]` layout.
fn robj_f64_matrix(a: &opnca_types::TensorF64) -> Robj {
    let (n, t) = a.dim();
    RMatrix::<f64>::new_matrix(n, t, |r, c| a[[r, c]]).into()
}

/// Matrix of a boolean mask in R's column-major `[profile, time]` layout.
fn robj_bool_matrix(a: &opnca_types::TensorBool) -> Robj {
    let (n, t) = a.dim();
    RMatrix::<Rbool>::new_matrix(n, t, |r, c| Rbool::from(a[[r, c]])).into()
}

fn robj_snapshot_tensor(tensor: &SnapshotTensor) -> Robj {
    match &tensor.data {
        TensorData::F64(a) => robj_f64_matrix(a),
        TensorData::Bool(a) => robj_bool_matrix(a),
    }
}

/// `opnca_tensors()`'s Rust half: one batch-level call into the core's shared
/// `opnca_io::tensors::snapshots_for` (the same function `opnca tensors` calls), so R
/// reimplements neither the tensorization nor the BLQ/missingness policy. Returns one
/// list per requested stage (named by stage) holding R matrices in `[profile, time]`
/// order, plus the snapshot's coordinates and metadata. With `output`, the core's own
/// `.npz` + manifest writer produces the portable export.
/// @noRd
#[extendr]
#[allow(clippy::too_many_arguments)]
fn rust_tensors(
    ids: Strings,
    actual_time: Doubles,
    concentration: Doubles,
    dose: Doubles,
    route: Strings,
    lloq: Nullable<Doubles>,
    nominal_time: Nullable<Doubles>,
    blq: Nullable<Logicals>,
    missing: Nullable<Logicals>,
    excluded: Nullable<Logicals>,
    blq_predose: &str,
    blq_postdose: &str,
    blq_terminal: &str,
    missingness: &str,
    stages: Strings,
    fields: Nullable<Strings>,
    engine: &str,
    output: Nullable<String>,
    concentration_unit: &str,
    time_unit: &str,
    dose_unit: &str,
) -> extendr_api::Result<List> {
    let units = parse_units(concentration_unit, time_unit, dose_unit)?;
    let cols = build_raw_columns(
        &ids,
        &actual_time,
        &concentration,
        &dose,
        &route,
        Nullable::Null,
        lloq,
        nominal_time,
        blq,
        missing,
        excluded,
        Nullable::Null,
    )?;
    let batch = input::batch_from_columns_with_units(&cols, &units)
        .map_err(|e| Error::from(e.to_string()))?;

    let parse_rule =
        |rule: &str| input::parse_blq_substitution(rule).map_err(|e| Error::from(e.to_string()));
    let blq_policy = BlqPolicy {
        predose: parse_rule(blq_predose)?,
        postdose: parse_rule(blq_postdose)?,
        terminal: parse_rule(blq_terminal)?,
    };
    let missingness = match missingness {
        "exclude-and-bridge" | "bridge" => MissingnessPolicy::ExcludeAndBridge,
        "exclude-no-bridge" | "no-bridge" => MissingnessPolicy::ExcludeNoBridge,
        "multiple-imputation" => {
            return Err(Error::from(
                "opnca_tensors() exports conventional (observed-only) data; multiple-imputation tensors are not part of the v1 snapshot schema",
            ))
        }
        other => {
            return Err(Error::from(format!(
                "unknown missingness policy {other:?}, expected exclude-and-bridge or exclude-no-bridge"
            )))
        }
    };
    let stage_list = to_string_vec(&stages)
        .iter()
        .map(|s| match s.as_str() {
            "input" => Ok(TensorStage::Input),
            "prepared" => Ok(TensorStage::Prepared),
            other => Err(Error::from(format!(
                "unknown stage {other:?}, expected input or prepared"
            ))),
        })
        .collect::<extendr_api::Result<Vec<_>>>()?;
    let selection = match &fields {
        Nullable::NotNull(f) => TensorSelection::only(to_string_vec(f)),
        Nullable::Null => TensorSelection::all(),
    };
    let snapshot_engine = match engine {
        "tensor" => opnca_io::tensors::SnapshotEngine::Tensor,
        "reference" => opnca_io::tensors::SnapshotEngine::Reference,
        other => {
            return Err(Error::from(format!(
                "unknown engine {other:?}, expected tensor or reference"
            )))
        }
    };

    let snapshots = opnca_io::tensors::snapshots_for(
        &batch,
        &stage_list,
        &selection,
        &blq_policy,
        missingness,
        snapshot_engine,
    )
    .map_err(Error::from)?;

    let manifest_path = match &output {
        Nullable::NotNull(path) => Some(
            opnca_io::tensors::write_export(
                std::path::Path::new(path),
                &snapshots,
                &opnca_io::tensors::ExportContext {
                    engine: snapshot_engine.label().to_string(),
                    input_file: None,
                },
            )
            .map_err(|e| Error::from(e.to_string()))?
            .display()
            .to_string(),
        ),
        Nullable::Null => None,
    };

    let mut named: Vec<(String, Robj)> = Vec::with_capacity(snapshots.len());
    for snap in &snapshots {
        let tensors: Vec<(String, Robj)> = snap
            .tensors
            .iter()
            .map(|t| (t.name.clone(), robj_snapshot_tensor(t)))
            .collect();
        let dtypes: Vec<(String, Robj)> = snap
            .tensors
            .iter()
            .map(|t| {
                let kind = match t.data {
                    TensorData::F64(_) => "f64",
                    TensorData::Bool(_) => "bool",
                };
                (t.name.clone(), Robj::from(kind))
            })
            .collect();
        let policies = match &snap.policies {
            Some(p) => List::from_pairs([
                ("blq_predose", Robj::from(p.blq_predose.as_str())),
                ("blq_postdose", Robj::from(p.blq_postdose.as_str())),
                ("blq_terminal", Robj::from(p.blq_terminal.as_str())),
                ("missingness", Robj::from(p.missingness.as_str())),
            ])
            .into(),
            None => Robj::from(()),
        };
        let provenance = match &snap.observation_provenance {
            Some(rows) => {
                let col = |f: fn(&opnca_types::ObservationProvenance) -> usize| -> Robj {
                    Integers::from_values(rows.iter().map(|r| f(r) as i32)).into()
                };
                List::from_pairs([
                    ("structural_cells", col(|r| r.structural_cells)),
                    ("missing_cells", col(|r| r.missing_cells)),
                    ("excluded_cells", col(|r| r.excluded_cells)),
                    ("blq_cells", col(|r| r.blq_cells)),
                    ("blq_substituted_cells", col(|r| r.blq_substituted_cells)),
                    ("blq_excluded_cells", col(|r| r.blq_excluded_cells)),
                    ("bridged_gaps", col(|r| r.bridged_gaps)),
                    ("unbridged_gaps", col(|r| r.unbridged_gaps)),
                ])
                .into()
            }
            None => Robj::from(()),
        };
        let item = List::from_pairs([
            ("schema_version", Robj::from(snap.schema_version)),
            ("stage", Robj::from(snap.stage.as_str())),
            (
                "profile_id",
                Strings::from_values(snap.coordinates.profile_id.iter().map(String::as_str)).into(),
            ),
            ("n_time", Robj::from(snap.axes[1].size as i32)),
            ("tensors", List::from_pairs(tensors).into()),
            ("dtypes", List::from_pairs(dtypes).into()),
            (
                "units",
                List::from_pairs([
                    (
                        "concentration",
                        Robj::from(snap.metadata.units.concentration.as_str()),
                    ),
                    ("time", Robj::from(snap.metadata.units.time.as_str())),
                    ("dose", Robj::from(snap.metadata.units.dose.as_str())),
                ])
                .into(),
            ),
            ("layout", Robj::from(format!("{:?}", snap.metadata.layout))),
            (
                "route",
                Strings::from_values(snap.metadata.route.iter().map(|r| format!("{r:?}"))).into(),
            ),
            (
                "dose",
                Doubles::from_values(snap.metadata.dose.iter().copied()).into(),
            ),
            ("policies", policies),
            ("observation_provenance", provenance),
        ]);
        named.push((snap.stage.as_str().to_string(), item.into()));
    }
    let mut out = List::from_pairs(named);
    out.set_attrib(
        "manifest_path",
        manifest_path
            .map(Robj::from)
            .unwrap_or_else(|| Robj::from(())),
    )?;
    Ok(out)
}

// ---------------------------------------------------------------------------------------
// Grouping (opnca-r#21, opnca#68): thin wrappers over the core's `opnca_io::grouping`, the
// implementation `opnca calculate --group-col/--group-summary` and the MCP server use, so
// group labels, counts and statistics agree across the three interfaces.
// ---------------------------------------------------------------------------------------

// Zero-length vectors are never iterated: R 4.5+ does not give them a data pointer,
// so reading one through extendr aborts the session instead of returning nothing.
fn strings_vec(x: &Strings) -> Vec<String> {
    if x.len() == 0 {
        return Vec::new();
    }
    to_string_vec(x)
}

fn strings_opt(x: &Strings) -> Vec<Option<String>> {
    if x.len() == 0 {
        return Vec::new();
    }
    x.iter()
        .map(|v| {
            if v.is_na() {
                None
            } else {
                Some(AsRef::<str>::as_ref(v).to_string())
            }
        })
        .collect()
}

fn strings_from_opt(v: &[Option<String>]) -> Strings {
    Strings::from_values(v.iter().map(|x| match x {
        Some(s) => Rstr::from(s.as_str()),
        None => Rstr::na(),
    }))
}

fn doubles_from_opt(v: impl Iterator<Item = Option<f64>>) -> Doubles {
    let v: Vec<Option<f64>> = v.collect();
    Doubles::from_values(v.into_iter().map(|x| match x {
        Some(x) => Rfloat::from(x),
        None => Rfloat::na(),
    }))
}

fn integers_from_opt(v: impl Iterator<Item = Option<usize>>) -> Integers {
    let v: Vec<Option<usize>> = v.collect();
    Integers::from_values(v.into_iter().map(|x| match x {
        Some(x) => Rint::from(x as i32),
        None => Rint::na(),
    }))
}

fn list_of_strings(x: &List, what: &str) -> extendr_api::Result<Vec<Vec<Option<String>>>> {
    x.values()
        .map(|v| {
            Strings::try_from(v)
                .map(|s| strings_opt(&s))
                .map_err(|_| Error::from(format!("{what} must be character vectors")))
        })
        .collect()
}

/// Composite profile keys for a multi-column `id`: each row's values joined with `|`,
/// with `\` and `|` escaped (the MCP prepared datasets' `PROFILE_KEY` rule).
/// @noRd
#[extendr]
fn rust_composite_key(parts: List) -> extendr_api::Result<Strings> {
    let cols = list_of_strings(&parts, "id columns")?;
    let n = cols.first().map(Vec::len).unwrap_or(0);
    if cols.iter().any(|c| c.len() != n) {
        return Err(Error::from("id columns must have equal length"));
    }
    let keys: Vec<Option<String>> = (0..n)
        .map(|i| {
            let row: Option<Vec<String>> = cols.iter().map(|c| c[i].clone()).collect();
            row.map(|r| opnca_io::grouping::composite_profile_key(&r))
        })
        .collect();
    Ok(strings_from_opt(&keys))
}

/// Per-profile grouping values from row-level data, validated constant within each
/// profile. Returns `profile_id`, one normalised character vector per column (`NA` when
/// missing) under `values`, and the `notes` about missing values.
/// @noRd
#[extendr]
fn rust_profile_groups(ids: Strings, columns: Strings, values: List) -> extendr_api::Result<List> {
    let ids = strings_vec(&ids);
    let columns = strings_vec(&columns);
    let values = list_of_strings(&values, "grouping columns")?;
    let groups = opnca_io::grouping::ProfileGroups::from_rows(&ids, &columns, &values)
        .map_err(|e| Error::from(e.to_string()))?;
    let profiles = groups.profiles().to_vec();
    let per_column: Vec<Robj> = (0..columns.len())
        .map(|c| {
            let v: Vec<Option<String>> = profiles
                .iter()
                .map(|p| groups.values_of(p).and_then(|v| v[c].clone()))
                .collect();
            Robj::from(strings_from_opt(&v))
        })
        .collect();
    Ok(list!(
        profile_id = profiles,
        values = List::from_names_and_values(&columns, per_column)?,
        notes = groups.missing_notes()
    ))
}

/// Grouped descriptive summary of `opnca()` result columns by the declared grouping
/// columns (`group_values`, aligned with `group_profiles`), or by the `by` subset.
/// @noRd
#[extendr]
#[allow(clippy::too_many_arguments)]
fn rust_group_summary(
    profile_id: Strings,
    metric: Strings,
    estimand: Strings,
    unit: Strings,
    status: Strings,
    value: Doubles,
    flags: Strings,
    sensitivity_index: Integers,
    sensitivity_shift_log: Doubles,
    group_profiles: Strings,
    group_columns: Strings,
    group_values: List,
    by: Nullable<Strings>,
) -> extendr_api::Result<List> {
    let columns = strings_vec(&group_columns);
    let values = list_of_strings(&group_values, "grouping columns")?;
    let groups = if columns.is_empty() {
        opnca_io::grouping::ProfileGroups::none()
    } else {
        opnca_io::grouping::ProfileGroups::from_rows(
            &strings_vec(&group_profiles),
            &columns,
            &values,
        )
        .map_err(|e| Error::from(e.to_string()))?
    };
    let pid = strings_vec(&profile_id);
    let metric = strings_vec(&metric);
    let estimand = strings_vec(&estimand);
    let unit = strings_vec(&unit);
    let status = strings_vec(&status);
    let flags = strings_opt(&flags);
    let value: Vec<Option<f64>> = if value.len() == 0 {
        Vec::new()
    } else {
        value
            .iter()
            .map(|v| (!v.is_na() && v.0.is_finite()).then_some(v.0))
            .collect()
    };
    let sidx: Vec<Option<usize>> = if sensitivity_index.len() == 0 {
        Vec::new()
    } else {
        sensitivity_index
            .iter()
            .map(|v| (!v.is_na() && v.0 >= 0).then_some(v.0 as usize))
            .collect()
    };
    let shift: Vec<f64> = if sensitivity_shift_log.len() == 0 {
        Vec::new()
    } else {
        sensitivity_shift_log.iter().map(|v| v.0).collect()
    };
    let n = pid.len();
    for (name, len) in [
        ("metric", metric.len()),
        ("estimand", estimand.len()),
        ("unit", unit.len()),
        ("status", status.len()),
        ("value", value.len()),
        ("flags", flags.len()),
        ("sensitivity_index", sidx.len()),
        ("sensitivity_shift_log", shift.len()),
    ] {
        if len != n {
            return Err(Error::from(format!(
                "{name} has {len} values for {n} result rows"
            )));
        }
    }
    let inputs: Vec<opnca_io::grouping::SummaryInput> = (0..n)
        .map(|i| {
            let f: Vec<&str> = flags[i]
                .as_deref()
                .map(|f| f.split(';').filter(|x| !x.is_empty()).collect())
                .unwrap_or_default();
            opnca_io::grouping::SummaryInput {
                profile_id: pid[i].clone(),
                metric: metric[i].clone(),
                estimand: estimand[i].clone(),
                unit: unit[i].clone(),
                status: status[i].clone(),
                value: value[i],
                flagged: opnca_io::grouping::is_quality_flagged(&f),
                sensitivity_index: sidx[i],
                sensitivity_shift_log: sidx[i].map(|_| shift[i]),
            }
        })
        .collect();
    let by: Option<Vec<String>> = match by {
        Nullable::NotNull(b) => Some(strings_vec(&b)),
        Nullable::Null => None,
    };
    let summary = opnca_io::grouping::summarize(&inputs, &groups, by.as_deref())
        .map_err(|e| Error::from(e.to_string()))?;
    let rows = &summary.rows;
    let mut names: Vec<String> = summary.group_columns.clone();
    let mut cols: Vec<Robj> = (0..summary.group_columns.len())
        .map(|c| {
            let v: Vec<Option<String>> = rows.iter().map(|r| r.group.0[c].1.clone()).collect();
            Robj::from(strings_from_opt(&v))
        })
        .collect();
    let text = |f: fn(&opnca_io::grouping::GroupSummaryRow) -> &String| -> Robj {
        Robj::from(rows.iter().map(|r| f(r).clone()).collect::<Vec<_>>())
    };
    let count = |f: fn(&opnca_io::grouping::GroupSummaryRow) -> usize| -> Robj {
        Robj::from(rows.iter().map(|r| f(r) as i32).collect::<Vec<_>>())
    };
    let num = |f: fn(&opnca_io::grouping::GroupSummaryRow) -> Option<f64>| -> Robj {
        Robj::from(doubles_from_opt(rows.iter().map(f)))
    };
    for (name, col) in [
        ("metric", text(|r| &r.metric)),
        ("estimand", text(|r| &r.estimand)),
        (
            "sensitivity_index",
            Robj::from(integers_from_opt(rows.iter().map(|r| r.sensitivity_index))),
        ),
        ("sensitivity_shift_log", num(|r| r.sensitivity_shift_log)),
        ("unit", text(|r| &r.unit)),
        ("n_profiles", count(|r| r.n_profiles)),
        ("n_contributing", count(|r| r.n_contributing)),
        ("n_not_identifiable", count(|r| r.n_not_identifiable)),
        ("n_insufficient_data", count(|r| r.n_insufficient_data)),
        ("n_failed", count(|r| r.n_failed)),
        ("n_flagged", count(|r| r.n_flagged)),
        ("n_positive", count(|r| r.n_positive)),
        ("mean", num(|r| r.mean)),
        ("sd", num(|r| r.sd)),
        ("cv_pct", num(|r| r.cv_pct)),
        ("geomean", num(|r| r.geomean)),
        ("geocv_pct", num(|r| r.geocv_pct)),
        ("median", num(|r| r.median)),
        ("min", num(|r| r.min)),
        ("max", num(|r| r.max)),
    ] {
        names.push(name.to_string());
        cols.push(col);
    }
    List::from_names_and_values(&names, cols)
}

/// SHA-256 of a file's bytes, as lowercase hex, for the app's run export (opnca-r#26):
/// `artifacts.json` and the analysis record name each file by its hash. Done here
/// because base R only gained `tools::sha256sum()` in R 4.5.
/// @noRd
#[extendr]
fn rust_sha256_file(path: &str) -> extendr_api::Result<String> {
    use sha2::{Digest, Sha256};
    use std::io::Read;
    let mut file = std::fs::File::open(path)
        .map_err(|e| extendr_api::Error::Other(format!("cannot open {path}: {e}")))?;
    let mut hasher = Sha256::new();
    let mut buffer = [0u8; 65536];
    loop {
        let n = file
            .read(&mut buffer)
            .map_err(|e| extendr_api::Error::Other(format!("cannot read {path}: {e}")))?;
        if n == 0 {
            break;
        }
        hasher.update(&buffer[..n]);
    }
    Ok(hex_lower(&hasher.finalize()))
}

/// SHA-256 of a UTF-8 string, as lowercase hex (the app's result identifier).
/// @noRd
#[extendr]
fn rust_sha256_text(text: &str) -> String {
    use sha2::{Digest, Sha256};
    hex_lower(&Sha256::digest(text.as_bytes()))
}

/// Flush a file or directory to stable storage (fsync), so a run export's files and
/// renames are durable before the completion marker is written. Returns FALSE if the
/// platform cannot sync that path (a directory on Windows), TRUE otherwise.
/// @noRd
#[extendr]
fn rust_sync_path(path: &str) -> bool {
    match std::fs::File::open(path) {
        Ok(file) => file.sync_all().is_ok(),
        Err(_) => false,
    }
}

fn hex_lower(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// `opnca_serve()`'s SIGTERM hook. Base R cannot trap SIGTERM (it ends the process
/// at once), so `action = "install"` sets a handler that only records the signal,
/// `"pending"` reports whether one arrived (the server loop polls this once per cycle
/// and then stops in an orderly way), and `"restore"` puts the previous handler back.
/// Returns FALSE where there is no SIGTERM (Windows) or the call fails.
/// @noRd
#[extendr]
fn rust_serve_sigterm(action: &str) -> bool {
    serve_signals::call(action)
}

#[cfg(unix)]
mod serve_signals {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Mutex;

    static PENDING: AtomicBool = AtomicBool::new(false);
    static PREVIOUS: Mutex<Option<libc::sigaction>> = Mutex::new(None);

    extern "C" fn on_sigterm(_signal: libc::c_int) {
        PENDING.store(true, Ordering::SeqCst);
    }

    pub fn call(action: &str) -> bool {
        match action {
            "install" => install(),
            "pending" => PENDING.load(Ordering::SeqCst),
            "restore" => restore(),
            _ => false,
        }
    }

    fn install() -> bool {
        PENDING.store(false, Ordering::SeqCst);
        // SAFETY: a zeroed sigaction is a valid starting value; the handler only
        // stores to an atomic, which is async-signal-safe.
        unsafe {
            let mut action: libc::sigaction = std::mem::zeroed();
            action.sa_sigaction = on_sigterm as extern "C" fn(libc::c_int) as libc::sighandler_t;
            libc::sigemptyset(&mut action.sa_mask);
            let mut previous: libc::sigaction = std::mem::zeroed();
            if libc::sigaction(libc::SIGTERM, &action, &mut previous) != 0 {
                return false;
            }
            if let Ok(mut slot) = PREVIOUS.lock() {
                if slot.is_none() {
                    *slot = Some(previous);
                }
            }
        }
        true
    }

    fn restore() -> bool {
        let previous = PREVIOUS.lock().ok().and_then(|mut slot| slot.take());
        match previous {
            // SAFETY: restores the action saved by install().
            Some(previous) => unsafe {
                libc::sigaction(libc::SIGTERM, &previous, std::ptr::null_mut()) == 0
            },
            None => false,
        }
    }
}

#[cfg(not(unix))]
mod serve_signals {
    pub fn call(_action: &str) -> bool {
        false
    }
}

extendr_module! {
    mod opnca;
    fn rust_calculate;
    fn rust_tensors;
    fn rust_validate_engines;
    fn rust_terminal_candidates;
    fn rust_benchmark_opnca;
    fn rust_bioequivalence;
    fn rust_screen_outliers;
    fn rust_morphometry;
    fn rust_cqt;
    fn rust_dose_proportionality;
    fn rust_metabolite;
    fn rust_fim;
    fn rust_sampling_design;
    fn rust_composite_key;
    fn rust_profile_groups;
    fn rust_group_summary;
    fn rust_serve_sigterm;
    fn rust_sha256_file;
    fn rust_sha256_text;
    fn rust_sync_path;
}
