//! [`MetricResult`] -> CSV/JSON (spec §13.8's "stable schema versions and unit
//! metadata"). CSV is a flattened one-row-per-(profile, metric) table; JSON keeps the
//! per-profile nesting inside a versioned envelope.

use std::path::Path;

use opnca_types::{Estimand, MetricResult, QualityFlag, ResultStatus};
use serde::Serialize;

use crate::error::IoError;
use crate::grouping::{GroupValues, GroupingError, ProfileGroups};
use crate::metric_id;

pub const RESULTS_SCHEMA_VERSION: &str = "opnca-results/v4";

#[derive(Debug, Serialize)]
pub struct ResultsEnvelope<'a> {
    pub schema_version: &'a str,
    pub engine: &'a str,
    /// Declared grouping columns (issue #68); omitted when none are selected.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub group_columns: Vec<String>,
    pub profiles: Vec<ProfileResults>,
}

#[derive(Debug, Serialize)]
pub struct ProfileResults {
    pub profile_id: String,
    /// The profile's grouping values in `group_columns` order; omitted when none.
    #[serde(skip_serializing_if = "GroupValues::is_empty")]
    pub groups: GroupValues,
    pub results: Vec<MetricResult>,
}

impl ResultsEnvelope<'_> {
    /// Attach grouping values to every profile. A no-op without grouping columns.
    pub fn with_groups(mut self, groups: &ProfileGroups) -> Result<Self, GroupingError> {
        if groups.is_empty() {
            return Ok(self);
        }
        for p in &mut self.profiles {
            if groups.values_of(&p.profile_id).is_none() {
                return Err(GroupingError::UnknownProfile(p.profile_id.clone()));
            }
            p.groups = groups.group_values(&p.profile_id);
        }
        self.group_columns = groups.columns().to_vec();
        Ok(self)
    }
}

pub fn status_str(status: ResultStatus) -> &'static str {
    match status {
        ResultStatus::Ok => "ok",
        ResultStatus::NotIdentifiable => "not_identifiable",
        ResultStatus::InsufficientData => "insufficient_data",
        ResultStatus::Failed => "failed",
    }
}

/// Profile ids (from `profile_ids`, aligned with `results`) with at least one metric
/// carrying `LeadingAreaMissing`: IV-bolus profiles without a dose-time sample whose
/// leading area was not added. Used for the CLI warning.
pub fn leading_area_missing_profiles(
    profile_ids: &[String],
    results: &[Vec<opnca_types::MetricResult>],
) -> Vec<String> {
    results
        .iter()
        .zip(profile_ids)
        .filter(|(rows, _)| {
            rows.iter()
                .any(|r| r.flags.contains(&QualityFlag::LeadingAreaMissing))
        })
        .map(|(_, id)| id.clone())
        .collect()
}

pub fn flag_str(flag: QualityFlag) -> &'static str {
    match flag {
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

pub fn estimand_str(estimand: Estimand) -> &'static str {
    match estimand {
        Estimand::ObservedOnly => "observed_only",
        Estimand::ModelAssisted => "model_assisted",
        Estimand::MultipleImputation => "multiple_imputation",
    }
}

/// Build the envelope both `write_csv` and `write_json` consume.
pub fn to_envelope<'a>(
    profile_ids: &[String],
    results: &[Vec<MetricResult>],
    engine: &'a str,
) -> ResultsEnvelope<'a> {
    ResultsEnvelope {
        schema_version: RESULTS_SCHEMA_VERSION,
        engine,
        group_columns: Vec::new(),
        profiles: profile_ids
            .iter()
            .zip(results.iter())
            .map(|(id, r)| ProfileResults {
                profile_id: id.clone(),
                groups: GroupValues::default(),
                results: r.clone(),
            })
            .collect(),
    }
}

pub fn write_json(path: &Path, envelope: &ResultsEnvelope) -> Result<(), IoError> {
    let json = serde_json::to_string_pretty(envelope)?;
    std::fs::write(path, json).map_err(|source| IoError::Write {
        path: path.display().to_string(),
        source,
    })
}

/// Fixed columns of the per-profile results CSV after `profile_id` (and after the
/// grouping columns, when any are selected).
pub const RESULT_CSV_COLUMNS: &[&str] = &[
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
];

pub fn write_csv(path: &Path, envelope: &ResultsEnvelope) -> Result<(), IoError> {
    let mut writer = csv::Writer::from_path(path).map_err(|source| IoError::Csv {
        path: path.display().to_string(),
        source,
    })?;
    let header: Vec<&str> = std::iter::once("profile_id")
        .chain(envelope.group_columns.iter().map(String::as_str))
        .chain(RESULT_CSV_COLUMNS.iter().copied())
        .collect();
    writer
        .write_record(&header)
        .map_err(|source| IoError::Csv {
            path: path.display().to_string(),
            source,
        })?;
    for profile in &envelope.profiles {
        for r in &profile.results {
            let value = r.value.map(|v| v.to_string()).unwrap_or_default();
            let flags = r
                .flags
                .iter()
                .map(|f| flag_str(*f))
                .collect::<Vec<_>>()
                .join(";");
            let observations = r.provenance.observations.as_ref();
            let count = |value: Option<usize>| value.map(|x| x.to_string()).unwrap_or_default();
            let structural_cells = count(observations.map(|x| x.structural_cells));
            let missing_cells = count(observations.map(|x| x.missing_cells));
            let excluded_cells = count(observations.map(|x| x.excluded_cells));
            let blq_cells = count(observations.map(|x| x.blq_cells));
            let blq_substituted_cells = count(observations.map(|x| x.blq_substituted_cells));
            let blq_excluded_cells = count(observations.map(|x| x.blq_excluded_cells));
            let bridged_gaps = count(observations.map(|x| x.bridged_gaps));
            let unbridged_gaps = count(observations.map(|x| x.unbridged_gaps));
            let model = r.provenance.model.as_ref();
            let optional = |value: Option<f64>| value.map(|x| x.to_string()).unwrap_or_default();
            let selected_start_index = count(model.and_then(|x| x.selected_start_index));
            let model_observed_cells = count(model.map(|x| x.observed_cells));
            let model_censored_cells = count(model.map(|x| x.censored_cells));
            let optimizer_iterations = count(model.map(|x| x.iterations));
            let projected_gradient_norm = optional(model.and_then(|x| x.projected_gradient_norm));
            let fitted_sigma = optional(model.and_then(|x| x.sigma));
            let log_likelihood = optional(model.and_then(|x| x.log_likelihood));
            let criterion_value = optional(model.and_then(|x| x.criterion_value));
            let imputation = r.provenance.imputation.as_ref();
            let imputation_seed = imputation.map(|x| x.seed.to_string()).unwrap_or_default();
            let replicates_requested = count(imputation.map(|x| x.replicates_requested));
            let replicates_used = count(imputation.map(|x| x.replicates_used));
            let replicate_tile_size = count(imputation.map(|x| x.replicate_tile_size));
            let sensitivity_shift_log = optional(imputation.map(|x| x.sensitivity_shift_log));
            let sensitivity_index = count(imputation.map(|x| x.sensitivity_index));
            let imputed_missing_cells = count(imputation.map(|x| x.imputed_missing_cells));
            let imputed_blq_cells = count(imputation.map(|x| x.imputed_blq_cells));
            let fitted_occasions = count(imputation.map(|x| x.fitted_occasions));
            let between_imputation_variance =
                optional(imputation.and_then(|x| x.between_imputation_variance));
            let between_imputation_sd = optional(imputation.and_then(|x| x.between_imputation_sd));
            let within_imputation_variance =
                optional(imputation.and_then(|x| x.within_imputation_variance));
            let total_variance = optional(imputation.and_then(|x| x.total_variance));
            let record = [
                profile.profile_id.as_str(),
                metric_id::token(r.metric),
                estimand_str(r.estimand),
                value.as_str(),
                r.unit.as_str(),
                status_str(r.status),
                flags.as_str(),
                r.provenance.engine.as_str(),
                r.provenance.backend.as_str(),
                structural_cells.as_str(),
                missing_cells.as_str(),
                excluded_cells.as_str(),
                blq_cells.as_str(),
                blq_substituted_cells.as_str(),
                blq_excluded_cells.as_str(),
                bridged_gaps.as_str(),
                unbridged_gaps.as_str(),
                model.map(|x| x.model.as_str()).unwrap_or(""),
                model.map(|x| x.censoring_assumption.as_str()).unwrap_or(""),
                model.map(|x| x.selection_criterion.as_str()).unwrap_or(""),
                selected_start_index.as_str(),
                model_observed_cells.as_str(),
                model_censored_cells.as_str(),
                model
                    .map(|x| if x.converged { "true" } else { "false" })
                    .unwrap_or(""),
                optimizer_iterations.as_str(),
                projected_gradient_norm.as_str(),
                model
                    .map(|x| if x.boundary_limited { "true" } else { "false" })
                    .unwrap_or(""),
                model
                    .map(|x| if x.separation { "true" } else { "false" })
                    .unwrap_or(""),
                model
                    .map(|x| {
                        if x.insufficient_quantifiable_information {
                            "true"
                        } else {
                            "false"
                        }
                    })
                    .unwrap_or(""),
                fitted_sigma.as_str(),
                log_likelihood.as_str(),
                criterion_value.as_str(),
                imputation.map(|x| x.model.as_str()).unwrap_or(""),
                imputation
                    .map(|x| x.missingness_assumption.as_str())
                    .unwrap_or(""),
                imputation
                    .map(|x| x.censoring_assumption.as_str())
                    .unwrap_or(""),
                imputation_seed.as_str(),
                replicates_requested.as_str(),
                replicates_used.as_str(),
                replicate_tile_size.as_str(),
                sensitivity_shift_log.as_str(),
                sensitivity_index.as_str(),
                imputed_missing_cells.as_str(),
                imputed_blq_cells.as_str(),
                fitted_occasions.as_str(),
                imputation
                    .map(|x| {
                        if x.optimizer_converged {
                            "true"
                        } else {
                            "false"
                        }
                    })
                    .unwrap_or(""),
                imputation
                    .map(|x| {
                        if x.optimizer_boundary_limited {
                            "true"
                        } else {
                            "false"
                        }
                    })
                    .unwrap_or(""),
                imputation
                    .map(|x| {
                        if x.optimizer_separation {
                            "true"
                        } else {
                            "false"
                        }
                    })
                    .unwrap_or(""),
                between_imputation_variance.as_str(),
                between_imputation_sd.as_str(),
                within_imputation_variance.as_str(),
                total_variance.as_str(),
                imputation
                    .map(|x| x.uncertainty_kind.as_str())
                    .unwrap_or(""),
                r.provenance.plan_hash.as_deref().unwrap_or(""),
                r.provenance.input_hash.as_deref().unwrap_or(""),
            ];
            let result = if profile.groups.is_empty() {
                writer.write_record(record)
            } else {
                let groups: Vec<&str> = profile
                    .groups
                    .0
                    .iter()
                    .map(|(_, v)| v.as_deref().unwrap_or(""))
                    .collect();
                writer.write_record(
                    std::iter::once(record[0])
                        .chain(groups)
                        .chain(record[1..].iter().copied()),
                )
            };
            result.map_err(|source| IoError::Csv {
                path: path.display().to_string(),
                source,
            })?;
        }
    }
    writer.flush().map_err(|source| IoError::Write {
        path: path.display().to_string(),
        source,
    })?;
    Ok(())
}

/// Infer csv/json from the output path's extension; error if ambiguous.
pub fn infer_format(path: &Path) -> Result<&'static str, IoError> {
    match path.extension().and_then(|e| e.to_str()) {
        Some("csv") => Ok("csv"),
        Some("json") => Ok("json"),
        other => Err(IoError::UnknownFormat(
            other.unwrap_or("<none>").to_string(),
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use opnca_types::{MetricId, MetricProvenance};

    fn sample_results() -> Vec<Vec<MetricResult>> {
        vec![vec![MetricResult {
            metric: MetricId::Cmax,
            estimand: Estimand::ObservedOnly,
            value: Some(12.5),
            unit: "ng/mL".into(),
            status: ResultStatus::Ok,
            flags: vec![],
            provenance: MetricProvenance {
                engine: "tensor".into(),
                backend: "ndarray-cpu".into(),
                plan_hash: None,
                input_hash: None,
                observations: None,
                model: None,
                imputation: None,
            },
        }]]
    }

    #[test]
    fn csv_and_json_round_trip_write() {
        let dir = std::env::temp_dir();
        let envelope = to_envelope(&["S1".to_string()], &sample_results(), "tensor");

        let csv_path = dir.join(format!("opnca-io-out-{}.csv", std::process::id()));
        write_csv(&csv_path, &envelope).unwrap();
        let content = std::fs::read_to_string(&csv_path).unwrap();
        assert!(content.contains("cmax"));
        assert!(content.contains("12.5"));
        std::fs::remove_file(&csv_path).ok();

        let json_path = dir.join(format!("opnca-io-out-{}.json", std::process::id()));
        write_json(&json_path, &envelope).unwrap();
        let content = std::fs::read_to_string(&json_path).unwrap();
        assert!(content.contains("opnca-results/v4"));
        std::fs::remove_file(&json_path).ok();
    }
}
