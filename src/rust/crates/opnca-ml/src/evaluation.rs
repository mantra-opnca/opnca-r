//! Deterministic masked-point and downstream-endpoint evaluation.
//!
//! The full batch is treated as the evaluation target. Each supplied fold hides a
//! subset of those values. Model predictions are compared with a linear-interpolation
//! control, while downstream NCA errors are compared with conventional observed-only
//! calculation and (when requested) the existing occasion-lognormal MI implementation.

use std::collections::BTreeMap;

use opnca_backend_ndarray::NdarrayBackend;
use opnca_io::gather::{gather_tensor, gather_tensor_imputed, ImputationOutputPolicy};
use opnca_likelihood::MultipleImputationConfig;
use opnca_tensor_engine::TensorEngine;
use opnca_types::{BatchInput, Estimand, MetricId, MetricResult};
use serde::{Deserialize, Serialize};

use crate::data::{CorpusPartition, SyntheticCorpus, SyntheticCorruptionKind};
use crate::readout::{model_assisted_nca, ModelAssistedNcaConfig};
use crate::reconstruction::{ProfileReconstructor, QueryGridPolicy, ReconstructionRequest};
use crate::MlError;
use crate::{reconstruct_clean_curves, CleanCurveConfig, EndpointConditioningBatch};

#[derive(Debug, Clone)]
pub struct MaskedEvaluationConfig {
    pub nca: ModelAssistedNcaConfig,
    pub draws: usize,
    pub draw_tile_size: usize,
    pub seed: u64,
    pub imputation: Option<MultipleImputationConfig>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct RobustnessGateConfig {
    pub clean_curve: CleanCurveConfig,
    pub contamination_threshold: f64,
    pub max_clean_point_log_rmse: f64,
    pub max_auc_relative_error: f64,
    pub max_false_positive_rate: f64,
    pub min_contamination_sensitivity: f64,
    pub min_contamination_roc_auc: f64,
    pub min_corruption_rmse_reduction_fraction: f64,
    /// Minimum improvement over ordinary, non-corrupted noisy observations. This
    /// prevents an identity-like reconstruction from passing as a clean curve.
    pub min_ordinary_rmse_reduction_fraction: f64,
    /// Maximum RMS error in the dimensionless local-curvature statistic relative to
    /// the latent synthetic curve.
    pub max_normalized_curvature_rmse: f64,
}

impl Default for RobustnessGateConfig {
    fn default() -> Self {
        Self {
            clean_curve: CleanCurveConfig::default(),
            // Calibrated on the deterministic synthetic validation corpus. The
            // model's probabilities are conservative around the decision boundary.
            contamination_threshold: 0.45,
            max_clean_point_log_rmse: 0.25,
            max_auc_relative_error: 0.10,
            max_false_positive_rate: 0.10,
            min_contamination_sensitivity: 0.50,
            min_contamination_roc_auc: 0.75,
            min_corruption_rmse_reduction_fraction: 0.20,
            min_ordinary_rmse_reduction_fraction: 0.05,
            max_normalized_curvature_rmse: 0.15,
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct SyntheticRobustnessReport {
    pub profiles: usize,
    pub evaluated_points: usize,
    pub contaminated_points: usize,
    pub clean_point_log_rmse: Option<f64>,
    pub ordinary_observation_log_rmse: Option<f64>,
    pub ordinary_reconstructed_log_rmse: Option<f64>,
    pub ordinary_rmse_reduction_fraction: Option<f64>,
    pub corrupted_observation_log_rmse: Option<f64>,
    pub reconstructed_corrupted_point_log_rmse: Option<f64>,
    pub median_auc_relative_error: Option<f64>,
    pub contamination_sensitivity: Option<f64>,
    pub contamination_false_positive_rate: Option<f64>,
    pub contamination_roc_auc: Option<f64>,
    pub mean_contaminated_probability: Option<f64>,
    pub mean_ordinary_probability: Option<f64>,
    pub corruption_rmse_reduction_fraction: Option<f64>,
    pub normalized_curvature_rmse: Option<f64>,
    pub corruption_recovery_improved: bool,
    pub all_gates_passed: bool,
}

/// Assess the actual denoising task: clean-truth recovery, preservation of ordinary
/// points/exposure, and discrimination of deliberately corrupted observations.
pub fn evaluate_synthetic_robustness<R: ProfileReconstructor>(
    reconstructor: &R,
    corpus: &SyntheticCorpus,
    endpoint_conditioning: Option<&EndpointConditioningBatch>,
    config: &RobustnessGateConfig,
) -> Result<SyntheticRobustnessReport, MlError> {
    if !(0.0..1.0).contains(&config.contamination_threshold)
        || config.max_clean_point_log_rmse <= 0.0
        || config.max_auc_relative_error <= 0.0
        || !(0.0..1.0).contains(&config.max_false_positive_rate)
        || !(0.0..=1.0).contains(&config.min_contamination_sensitivity)
        || !(0.0..=1.0).contains(&config.min_contamination_roc_auc)
        || !(0.0..1.0).contains(&config.min_corruption_rmse_reduction_fraction)
        || !(0.0..1.0).contains(&config.min_ordinary_rmse_reduction_fraction)
        || !config.max_normalized_curvature_rmse.is_finite()
        || config.max_normalized_curvature_rmse <= 0.0
    {
        return Err(MlError::InvalidRequest(
            "invalid robust-reconstruction gate thresholds".into(),
        ));
    }
    let grid = QueryGridPolicy::InputGrid;
    let mut request = ReconstructionRequest::from_batch(
        &corpus.observed,
        &grid,
        config.clean_curve.draws,
        config.clean_curve.draw_tile_size,
        config.clean_curve.seed,
    );
    if let Some(endpoints) = endpoint_conditioning {
        request = request.with_endpoint_conditioning(endpoints);
    }
    let output = reconstruct_clean_curves(reconstructor, &request, &config.clean_curve)?;
    let mut clean_squared = Vec::new();
    let mut ordinary_raw_squared = Vec::new();
    let mut corrupt_raw_squared = Vec::new();
    let mut corrupt_reconstructed_squared = Vec::new();
    let mut auc_errors = Vec::new();
    let mut true_positive = 0usize;
    let mut positive = 0usize;
    let mut false_positive = 0usize;
    let mut negative = 0usize;
    let mut contaminated_scores = Vec::new();
    let mut ordinary_scores = Vec::new();
    let mut curvature_squared = Vec::new();
    let mut evaluated_profiles = 0usize;

    for (profile, curve) in output.curves.iter().enumerate() {
        if !matches!(
            corpus.profiles[profile].partition,
            CorpusPartition::Validation | CorpusPartition::CompoundHoldout
        ) {
            continue;
        }
        evaluated_profiles += 1;
        let mut predicted_auc = 0.0;
        let mut truth_auc = 0.0;
        for (query, point) in curve.points.iter().enumerate() {
            let time = point
                .input_index
                .expect("InputGrid queries always retain a source index");
            let truth = corpus.truth.concentration[[profile, time]].max(1e-12);
            let prediction = point.clean_median.max(1e-12);
            let corrupted = corpus.corruptions[[profile, time]] != SyntheticCorruptionKind::None;
            let quantifiable = point.observed_concentration.is_some();
            if quantifiable {
                if corrupted {
                    positive += 1;
                    corrupt_raw_squared.push(
                        (point.observed_concentration.unwrap().max(1e-12).ln() - truth.ln())
                            .powi(2),
                    );
                    corrupt_reconstructed_squared.push((prediction.ln() - truth.ln()).powi(2));
                    if point
                        .contamination_probability
                        .is_some_and(|value| value >= config.contamination_threshold)
                    {
                        true_positive += 1;
                    }
                    if let Some(value) = point.contamination_probability {
                        contaminated_scores.push(value);
                    }
                } else {
                    negative += 1;
                    clean_squared.push((prediction.ln() - truth.ln()).powi(2));
                    ordinary_raw_squared.push(
                        (point.observed_concentration.unwrap().max(1e-12).ln() - truth.ln())
                            .powi(2),
                    );
                    if point
                        .contamination_probability
                        .is_some_and(|value| value >= config.contamination_threshold)
                    {
                        false_positive += 1;
                    }
                    if let Some(value) = point.contamination_probability {
                        ordinary_scores.push(value);
                    }
                }
            }
            if query > 0 {
                let prior = &curve.points[query - 1];
                let prior_truth = corpus.truth.concentration[[
                    profile,
                    curve.points[query - 1]
                        .input_index
                        .expect("InputGrid queries always retain a source index"),
                ]];
                let width = point.actual_time - prior.actual_time;
                predicted_auc += width * (prior.clean_median + point.clean_median) * 0.5;
                truth_auc += width * (prior_truth + truth) * 0.5;
            }
        }
        for window in curve.points.windows(3) {
            let (Some(left_index), Some(middle_index), Some(right_index)) = (
                window[0].input_index,
                window[1].input_index,
                window[2].input_index,
            ) else {
                continue;
            };
            let left_time = window[0].actual_time;
            let middle_time = window[1].actual_time;
            let right_time = window[2].actual_time;
            let width = right_time - left_time;
            if width <= 0.0 {
                continue;
            }
            let fraction = (middle_time - left_time) / width;
            let local_curvature = |left: f64, middle: f64, right: f64| {
                let linear = left * (1.0 - fraction) + right * fraction;
                (middle - linear) / left.max(middle).max(right).max(corpus.config.lloq)
            };
            let predicted = local_curvature(
                window[0].clean_median,
                window[1].clean_median,
                window[2].clean_median,
            );
            let truth = local_curvature(
                corpus.truth.concentration[[profile, left_index]],
                corpus.truth.concentration[[profile, middle_index]],
                corpus.truth.concentration[[profile, right_index]],
            );
            curvature_squared.push((predicted - truth).powi(2));
        }
        if truth_auc > 0.0 && predicted_auc.is_finite() {
            auc_errors.push((predicted_auc / truth_auc - 1.0).abs());
        }
    }
    auc_errors.sort_by(f64::total_cmp);
    let raw_rmse = rmse(&corrupt_raw_squared);
    let reconstructed_rmse = rmse(&corrupt_reconstructed_squared);
    let false_positive_rate = ratio(false_positive, negative);
    let clean_rmse = rmse(&clean_squared);
    let ordinary_raw_rmse = rmse(&ordinary_raw_squared);
    let ordinary_reconstructed_rmse = clean_rmse;
    let ordinary_reduction = ordinary_raw_rmse
        .zip(ordinary_reconstructed_rmse)
        .map(|(raw, reconstructed)| 1.0 - reconstructed / raw);
    let normalized_curvature_rmse = rmse(&curvature_squared);
    let median_auc = median(&auc_errors);
    let reduction = raw_rmse
        .zip(reconstructed_rmse)
        .map(|(raw, reconstructed)| 1.0 - reconstructed / raw);
    let improved =
        reduction.is_some_and(|value| value >= config.min_corruption_rmse_reduction_fraction);
    let sensitivity = ratio(true_positive, positive);
    let roc_auc = binary_roc_auc(&contaminated_scores, &ordinary_scores);
    let all_gates_passed = improved
        && clean_rmse.is_some_and(|value| value <= config.max_clean_point_log_rmse)
        && median_auc.is_some_and(|value| value <= config.max_auc_relative_error)
        && false_positive_rate.is_some_and(|value| value <= config.max_false_positive_rate)
        && sensitivity.is_some_and(|value| value >= config.min_contamination_sensitivity)
        && roc_auc.is_some_and(|value| value >= config.min_contamination_roc_auc);
    let all_gates_passed = all_gates_passed
        && ordinary_reduction
            .is_some_and(|value| value >= config.min_ordinary_rmse_reduction_fraction)
        && normalized_curvature_rmse
            .is_some_and(|value| value <= config.max_normalized_curvature_rmse);
    Ok(SyntheticRobustnessReport {
        profiles: evaluated_profiles,
        evaluated_points: clean_squared.len() + corrupt_reconstructed_squared.len(),
        contaminated_points: corrupt_reconstructed_squared.len(),
        clean_point_log_rmse: clean_rmse,
        ordinary_observation_log_rmse: ordinary_raw_rmse,
        ordinary_reconstructed_log_rmse: ordinary_reconstructed_rmse,
        ordinary_rmse_reduction_fraction: ordinary_reduction,
        corrupted_observation_log_rmse: raw_rmse,
        reconstructed_corrupted_point_log_rmse: reconstructed_rmse,
        median_auc_relative_error: median_auc,
        contamination_sensitivity: sensitivity,
        contamination_false_positive_rate: false_positive_rate,
        contamination_roc_auc: roc_auc,
        mean_contaminated_probability: mean_score(&contaminated_scores),
        mean_ordinary_probability: mean_score(&ordinary_scores),
        corruption_rmse_reduction_fraction: reduction,
        normalized_curvature_rmse,
        corruption_recovery_improved: improved,
        all_gates_passed,
    })
}

fn mean_score(values: &[f64]) -> Option<f64> {
    (!values.is_empty()).then(|| values.iter().sum::<f64>() / values.len() as f64)
}

fn binary_roc_auc(positive: &[f64], negative: &[f64]) -> Option<f64> {
    if positive.is_empty() || negative.is_empty() {
        return None;
    }
    let favorable = positive
        .iter()
        .flat_map(|left| negative.iter().map(move |right| left.total_cmp(right)))
        .map(|ordering| match ordering {
            std::cmp::Ordering::Greater => 1.0,
            std::cmp::Ordering::Equal => 0.5,
            std::cmp::Ordering::Less => 0.0,
        })
        .sum::<f64>();
    Some(favorable / (positive.len() * negative.len()) as f64)
}

fn rmse(squared: &[f64]) -> Option<f64> {
    (!squared.is_empty()).then(|| (squared.iter().sum::<f64>() / squared.len() as f64).sqrt())
}

fn ratio(numerator: usize, denominator: usize) -> Option<f64> {
    (denominator > 0).then_some(numerator as f64 / denominator as f64)
}

fn median(sorted: &[f64]) -> Option<f64> {
    if sorted.is_empty() {
        None
    } else if sorted.len().is_multiple_of(2) {
        Some((sorted[sorted.len() / 2 - 1] + sorted[sorted.len() / 2]) * 0.5)
    } else {
        Some(sorted[sorted.len() / 2])
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct PointPredictionSummary {
    pub held_out_points: usize,
    pub log_rmse: Option<f64>,
    pub log_mae: Option<f64>,
    pub interval_coverage: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct EndpointErrorSummary {
    pub method: String,
    pub metric: MetricId,
    pub comparisons: usize,
    pub mean_absolute_relative_error: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct MaskedEvaluationReport {
    pub folds: usize,
    pub model_points: PointPredictionSummary,
    pub linear_interpolation_points: PointPredictionSummary,
    pub endpoint_errors: Vec<EndpointErrorSummary>,
    pub warnings: Vec<String>,
}

#[derive(Default)]
struct PointAccumulator {
    count: usize,
    squared_log_error: f64,
    absolute_log_error: f64,
    covered: usize,
    intervals: usize,
}

impl PointAccumulator {
    fn update(&mut self, prediction: f64, truth: f64, interval: Option<(f64, f64)>) {
        if prediction <= 0.0 || truth <= 0.0 || !prediction.is_finite() || !truth.is_finite() {
            return;
        }
        let error = prediction.ln() - truth.ln();
        self.count += 1;
        self.squared_log_error += error * error;
        self.absolute_log_error += error.abs();
        if let Some((lower, upper)) = interval {
            self.intervals += 1;
            self.covered += (truth >= lower && truth <= upper) as usize;
        }
    }

    fn finish(self) -> PointPredictionSummary {
        PointPredictionSummary {
            held_out_points: self.count,
            log_rmse: (self.count > 0).then(|| (self.squared_log_error / self.count as f64).sqrt()),
            log_mae: (self.count > 0).then(|| self.absolute_log_error / self.count as f64),
            interval_coverage: (self.intervals > 0)
                .then(|| self.covered as f64 / self.intervals as f64),
        }
    }
}

/// Evaluate deterministic masking folds against the supplied complete evaluation batch.
pub fn evaluate_masked_folds<R>(
    reconstructor: &R,
    complete: &BatchInput,
    folds: &[BatchInput],
    config: &MaskedEvaluationConfig,
) -> Result<MaskedEvaluationReport, MlError>
where
    R: ProfileReconstructor,
{
    if folds.is_empty() || config.draws < 2 || config.draw_tile_size == 0 {
        return Err(MlError::InvalidRequest(
            "evaluation requires folds, at least two draws, and a positive tile size".into(),
        ));
    }
    let engine = TensorEngine::new(NdarrayBackend);
    let truth_endpoints = gather_tensor(
        &engine,
        complete,
        &config.nca.metrics,
        &config.nca.integration,
        &config.nca.terminal,
        &config.nca.route,
        &config.nca.blq,
        config.nca.observed_missingness,
    )
    .map_err(|error| MlError::Readout(error.to_string()))?;
    let grid = QueryGridPolicy::InputGrid;
    let alpha = (1.0 - config.nca.interval_probability) / 2.0;
    let mut model_points = PointAccumulator::default();
    let mut linear_points = PointAccumulator::default();
    let mut endpoint_errors: BTreeMap<(String, String), (MetricId, Vec<f64>)> = BTreeMap::new();
    let mut warnings = Vec::new();

    for (fold_index, fold) in folds.iter().enumerate() {
        validate_fold(complete, fold)?;
        let endpoint_conditioning = EndpointConditioningBatch::from_observed_nca(fold)?;
        let request = ReconstructionRequest::from_batch(
            fold,
            &grid,
            config.draws,
            config.draw_tile_size,
            config.seed.wrapping_add(fold_index as u64),
        )
        .with_endpoint_conditioning(&endpoint_conditioning);
        let mut point_draws = vec![Vec::<f64>::new(); complete.concentration.len()];
        for start in (0..config.draws).step_by(config.draw_tile_size) {
            let end = (start + config.draw_tile_size).min(config.draws);
            let tile = reconstructor
                .reconstruct_tile(&request, start..end)
                .map_err(|error| MlError::Reconstruction(error.to_string()))?;
            let (_, times) = complete.concentration.dim();
            for local_draw in 0..tile.layout.draw_count {
                for profile in 0..tile.layout.original_profiles {
                    let lane = tile.layout.lane(profile, local_draw);
                    for time in 0..times {
                        if held_out(complete, fold, profile, time) {
                            point_draws[profile * times + time]
                                .push(tile.batch.concentration[[lane, time]]);
                        }
                    }
                }
            }
        }
        let (profiles, times) = complete.concentration.dim();
        for profile in 0..profiles {
            for time in 0..times {
                if !held_out(complete, fold, profile, time) {
                    continue;
                }
                let truth = complete.concentration[[profile, time]];
                let values = &mut point_draws[profile * times + time];
                values.retain(|value| value.is_finite() && *value > 0.0);
                values.sort_by(f64::total_cmp);
                if !values.is_empty() {
                    let mean = values.iter().sum::<f64>() / values.len() as f64;
                    let interval = empirical_quantile(values, alpha)
                        .zip(empirical_quantile(values, 1.0 - alpha));
                    model_points.update(mean, truth, interval);
                }
                if let Some(linear) = linear_interpolation(fold, profile, time) {
                    linear_points.update(linear, truth, None);
                }
            }
        }

        let assisted = model_assisted_nca(reconstructor, &request, &config.nca)?;
        let conventional = &assisted.observed_only;
        collect_endpoint_errors(
            "profile_reconstruction",
            &truth_endpoints,
            &assisted
                .model_assisted
                .iter()
                .map(|row| row.iter().map(|summary| summary.result.clone()).collect())
                .collect::<Vec<Vec<_>>>(),
            &mut endpoint_errors,
        );
        collect_endpoint_errors(
            "conventional_observed_only",
            &truth_endpoints,
            conventional,
            &mut endpoint_errors,
        );

        if let Some(imputation) = &config.imputation {
            match gather_tensor_imputed(
                &engine,
                fold,
                &config.nca.metrics,
                &config.nca.integration,
                &config.nca.terminal,
                &config.nca.route,
                &config.nca.blq,
                config.nca.observed_missingness,
                &ImputationOutputPolicy {
                    config: imputation.clone(),
                    include_observed_only: false,
                    impute_blq: false,
                },
            ) {
                Ok(rows) => {
                    let rows = rows
                        .into_iter()
                        .map(|row| {
                            row.into_iter()
                                .filter(|result| result.estimand == Estimand::MultipleImputation)
                                .collect::<Vec<_>>()
                        })
                        .collect::<Vec<_>>();
                    collect_endpoint_errors(
                        "occasion_lognormal_multiple_imputation",
                        &truth_endpoints,
                        &rows,
                        &mut endpoint_errors,
                    );
                }
                Err(error) => warnings.push(format!(
                    "fold {fold_index}: multiple-imputation baseline unavailable: {error}"
                )),
            }
        }
    }

    let endpoint_errors = endpoint_errors
        .into_iter()
        .map(|((method, _), (metric, values))| EndpointErrorSummary {
            method,
            metric,
            comparisons: values.len(),
            mean_absolute_relative_error: (!values.is_empty())
                .then(|| values.iter().sum::<f64>() / values.len() as f64),
        })
        .collect();
    Ok(MaskedEvaluationReport {
        folds: folds.len(),
        model_points: model_points.finish(),
        linear_interpolation_points: linear_points.finish(),
        endpoint_errors,
        warnings,
    })
}

fn validate_fold(complete: &BatchInput, fold: &BatchInput) -> Result<(), MlError> {
    if complete.concentration.dim() != fold.concentration.dim()
        || complete.actual_time != fold.actual_time
        || complete.metadata.profile_ids != fold.metadata.profile_ids
    {
        return Err(MlError::Dataset(
            "evaluation fold shape, actual times, or profile identifiers changed".into(),
        ));
    }
    Ok(())
}

fn held_out(complete: &BatchInput, fold: &BatchInput, profile: usize, time: usize) -> bool {
    complete.observed[[profile, time]]
        && !complete.structural[[profile, time]]
        && fold.missing[[profile, time]]
        && !complete.missing[[profile, time]]
}

fn linear_interpolation(fold: &BatchInput, profile: usize, target: usize) -> Option<f64> {
    let usable = |time: usize| {
        !fold.structural[[profile, time]]
            && fold.observed[[profile, time]]
            && !fold.blq[[profile, time]]
            && !fold.missing[[profile, time]]
            && !fold.excluded[[profile, time]]
            && fold.concentration[[profile, time]].is_finite()
    };
    let left = (0..target).rev().find(|&time| usable(time));
    let right = (target + 1..fold.concentration.dim().1).find(|&time| usable(time));
    match (left, right) {
        (Some(left), Some(right)) => {
            let fraction = (fold.actual_time[[profile, target]]
                - fold.actual_time[[profile, left]])
                / (fold.actual_time[[profile, right]] - fold.actual_time[[profile, left]]);
            Some(
                fold.concentration[[profile, left]] * (1.0 - fraction)
                    + fold.concentration[[profile, right]] * fraction,
            )
        }
        (Some(left), None) => Some(fold.concentration[[profile, left]]),
        (None, Some(right)) => Some(fold.concentration[[profile, right]]),
        (None, None) => None,
    }
}

fn collect_endpoint_errors(
    method: &str,
    truth: &[Vec<MetricResult>],
    estimates: &[Vec<MetricResult>],
    out: &mut BTreeMap<(String, String), (MetricId, Vec<f64>)>,
) {
    for (truth_row, estimate_row) in truth.iter().zip(estimates) {
        for truth_result in truth_row {
            let Some(truth_value) = truth_result
                .value
                .filter(|value| value.is_finite() && value.abs() > 1e-12)
            else {
                continue;
            };
            let Some(estimate) = estimate_row
                .iter()
                .find(|result| result.metric == truth_result.metric)
                .and_then(|result| result.value)
                .filter(|value| value.is_finite())
            else {
                continue;
            };
            let scale = truth_value.abs();
            let key = (method.to_string(), format!("{:?}", truth_result.metric));
            out.entry(key)
                .or_insert_with(|| (truth_result.metric, Vec::new()))
                .1
                .push((estimate - truth_value).abs() / scale);
        }
    }
}

fn empirical_quantile(sorted: &[f64], probability: f64) -> Option<f64> {
    if sorted.is_empty() {
        return None;
    }
    let position = probability.clamp(0.0, 1.0) * (sorted.len() - 1) as f64;
    let lower = position.floor() as usize;
    let upper = position.ceil() as usize;
    let fraction = position - lower as f64;
    Some(sorted[lower] * (1.0 - fraction) + sorted[upper] * fraction)
}

#[cfg(test)]
mod tests {
    use std::ops::Range;

    use ndarray::{array, Array2, Array3};
    use opnca_policy::{
        BlqPolicy, BlqSubstitution, CompatibilityMode, IntegrationMethod, IntegrationPolicy,
        MissingnessPolicy, RoutePolicy, TerminalEstimator, TerminalSelectionPolicy,
    };
    use opnca_types::{AxisLayout, BatchMetadata, ProfileId, Route, UnitSpecification};

    use super::*;
    use crate::reconstruction::{
        completed_tile_from_draws, resolve_query_grid, ReconstructionDiagnostics,
        ReconstructionProvenance, ReconstructionTile,
    };

    struct Exact;

    impl ProfileReconstructor for Exact {
        type Error = MlError;

        fn reconstruct_tile(
            &self,
            request: &ReconstructionRequest<'_>,
            range: Range<usize>,
        ) -> Result<ReconstructionTile, Self::Error> {
            let grid = resolve_query_grid(request.batch, request.query_grid)?;
            let (profiles, times) = request.batch.concentration.dim();
            let draws = Array3::from_shape_fn((range.len(), profiles, times), |(_, p, t)| {
                10.0 * 0.5f64.powi(t as i32) + p as f64
            });
            completed_tile_from_draws(
                request.batch,
                &grid,
                draws,
                range.start,
                vec![ReconstructionDiagnostics::default(); profiles],
            )
        }

        fn provenance(
            &self,
            request: &ReconstructionRequest<'_>,
        ) -> Result<ReconstructionProvenance, Self::Error> {
            Ok(ReconstructionProvenance {
                model_name: "exact-test".into(),
                model_version: "1".into(),
                checkpoint_sha256: "0".repeat(64),
                config_sha256: "1".repeat(64),
                burn_version: None,
                backend: "test".into(),
                inference_precision: "f64".into(),
                nca_precision: "f64".into(),
                seed: request.seed,
                draws_requested: request.draws,
                draw_tile_size: request.draw_tile_size,
                query_grid: request.query_grid.clone(),
                query_grid_sha256: "2".repeat(64),
                training_manifest_sha256: "3".repeat(64),
                endpoint_conditioning: None,
            })
        }
    }

    fn batch() -> BatchInput {
        BatchInput {
            concentration: array![[10.0, 5.0, 2.5, 1.25]],
            actual_time: array![[0.0, 1.0, 2.0, 3.0]],
            nominal_time: None,
            structural: Array2::from_elem((1, 4), false),
            observed: Array2::from_elem((1, 4), true),
            blq: Array2::from_elem((1, 4), false),
            missing: Array2::from_elem((1, 4), false),
            excluded: Array2::from_elem((1, 4), false),
            lloq: None,
            layout: AxisLayout::DenseRectangular,
            metadata: BatchMetadata {
                profile_ids: vec![ProfileId("p".into())],
                dose: array![[100.0]],
                route: vec![Route::IntravenousBolus],
                infusion_duration: None,
                interval_bounds: None,
                urine: None,
                first_dose_profile_index: None,
                units: UnitSpecification {
                    concentration: "mg/L".into(),
                    time: "h".into(),
                    dose: "mg".into(),
                },
            },
        }
    }

    #[test]
    fn exact_reconstructor_has_zero_masked_point_and_endpoint_error() {
        let complete = batch();
        let mut fold = complete.clone();
        fold.concentration[[0, 1]] = 0.0;
        fold.observed[[0, 1]] = false;
        fold.missing[[0, 1]] = true;
        let nca = ModelAssistedNcaConfig {
            metrics: vec![MetricId::Cmax, MetricId::AucLast],
            integration: IntegrationPolicy {
                method: IntegrationMethod::Linear,
                bridge_missing: true,
                actual_time_required: true,
                aumc_linear_rule: opnca_policy::AumcLinearRule::default(),
                iv_bolus_c0: opnca_policy::IvBolusC0Policy::default(),
            },
            terminal: TerminalSelectionPolicy {
                min_points: 3,
                adjusted_r2_tolerance: 1e-4,
                exclude_tmax: false,
                require_positive_lambda: true,
                min_adjusted_r2: None,
                min_half_life_span: None,
                max_auc_extrapolated_pct: None,
                estimator: TerminalEstimator::Ols,
                compatibility: CompatibilityMode::Pknca,
            },
            route: RoutePolicy {
                require_identifiable_systemic_volume: true,
            },
            blq: BlqPolicy {
                predose: BlqSubstitution::Zero,
                postdose: BlqSubstitution::Exclude,
                terminal: BlqSubstitution::Exclude,
            },
            observed_missingness: MissingnessPolicy::ExcludeAndBridge,
            include_observed_only: true,
            interval_probability: 0.8,
            retain_draw_values: false,
        };
        let report = evaluate_masked_folds(
            &Exact,
            &complete,
            &[fold],
            &MaskedEvaluationConfig {
                nca,
                draws: 4,
                draw_tile_size: 2,
                seed: 4,
                imputation: None,
            },
        )
        .unwrap();
        assert_eq!(report.model_points.held_out_points, 1);
        assert_eq!(report.model_points.log_rmse, Some(0.0));
        assert!(report.endpoint_errors.iter().any(|summary| {
            summary.method == "profile_reconstruction"
                && summary.metric == MetricId::AucLast
                && summary.mean_absolute_relative_error == Some(0.0)
        }));
    }
}
