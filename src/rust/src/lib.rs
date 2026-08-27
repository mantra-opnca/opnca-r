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
use opnca_policy::{
    BlqPolicy, BlqSubstitution, CompatibilityMode, IntegrationMethod, IntegrationPolicy,
    MissingnessPolicy, RoutePolicy, TerminalEstimator, TerminalSelectionPolicy,
};
use opnca_reference_engine::{ReferenceEngine, ReferenceTerminalMode};
use opnca_tensor_engine::TensorEngine;
use opnca_types::{Estimand, MetricId, MetricResult, QualityFlag, ResultStatus};

fn to_f64_vec(x: &Doubles) -> Vec<f64> {
    x.iter().map(|v| v.0).collect()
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
/// straight from R instead of from a parsed CSV file.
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
) -> extendr_api::Result<opnca_types::BatchInput> {
    let cols = RawColumns {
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
    };
    input::batch_from_columns(&cols).map_err(|e| Error::from(e.to_string()))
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
        QualityFlag::UrineCollectionIncomplete => "urine_collection_incomplete",
    }
}

/// `opnca()`'s Rust half: one batch-level call, per spec §13.6/§11.8's non-negotiable.
/// Builds the batch, builds policy from individual arguments (mirroring `opnca-cli`'s
/// own flag vocabulary — `terminal_min_points`, `terminal_adjusted_r2_tolerance`, etc.
/// — so the R and CLI interfaces read as the same product), dispatches to the tensor
/// or reference engine, and returns a flat named list of equal-length vectors the R
/// wrapper turns into a data frame.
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
    blq_predose: &str,
    blq_postdose: &str,
    blq_terminal: &str,
    missingness: &str,
    metrics: Strings,
    engine: &str,
    reference_terminal: &str,
    integration_method: &str,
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
) -> extendr_api::Result<List> {
    let batch = build_batch(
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
    )?;
    let metric_tokens = to_string_vec(&metrics);
    let metric_ids = parse_metrics(&metric_tokens)?;

    let integration = IntegrationPolicy {
        method: parse_integration(integration_method)?,
        bridge_missing: true,
        actual_time_required: true,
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

    let results = match engine {
        "tensor" => {
            let eng = TensorEngine::new(NdarrayBackend);
            match (&imputation, &censored) {
                (Some(policy), _) => gather::gather_tensor_imputed(
                    &eng,
                    &batch,
                    &metric_ids,
                    &integration,
                    &terminal,
                    &route_policy,
                    &blq_policy,
                    missingness,
                    policy,
                ),
                (None, Some(policy)) => gather::gather_tensor_censored(
                    &eng,
                    &batch,
                    &metric_ids,
                    &integration,
                    &terminal,
                    &route_policy,
                    &blq_policy,
                    missingness,
                    policy,
                ),
                (None, None) => gather::gather_tensor(
                    &eng,
                    &batch,
                    &metric_ids,
                    &integration,
                    &terminal,
                    &route_policy,
                    &blq_policy,
                    missingness,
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
            gather::gather_reference(
                &eng,
                &batch,
                &metric_ids,
                &integration,
                &terminal,
                &route_policy,
                &blq_policy,
                missingness,
                label,
            )
            .map_err(|e| Error::from(e.to_string()))?
        }
        other => {
            return Err(Error::from(format!(
                "unknown engine {other:?}, expected \"tensor\" or \"reference\""
            )))
        }
    };

    let profile_ids: Vec<String> = batch
        .metadata
        .profile_ids
        .iter()
        .map(|p| p.0.clone())
        .collect();
    results_to_list(&profile_ids, &results)
}

/// `validate_engines()`'s Rust half: run both engines on the *user's own* batch (not a
/// synthetic battery) across every currently-supported metric, one batch-level call
/// per engine, and report per-profile-per-metric agreement.
#[extendr]
fn rust_validate_engines(
    ids: Strings,
    actual_time: Doubles,
    concentration: Doubles,
    dose: Doubles,
    route: Strings,
    lloq: Nullable<Doubles>,
    compatibility: &str,
) -> extendr_api::Result<List> {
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
) -> extendr_api::Result<List> {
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

// Macro to generate exports.
// This ensures exported functions are registered with R.
// See corresponding C code in `entrypoint.c`.
extendr_module! {
    mod opnca;
    fn rust_calculate;
    fn rust_validate_engines;
    fn rust_terminal_candidates;
    fn rust_benchmark_opnca;
}
