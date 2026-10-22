use std::collections::BTreeMap;

use opnca_backend_ndarray::NdarrayBackend;
use opnca_io::gather::gather_tensor;
use opnca_policy::{
    BlqPolicy, IntegrationPolicy, MissingnessPolicy, RoutePolicy, TerminalSelectionPolicy,
};
use opnca_tensor_engine::TensorEngine;
use opnca_types::{Estimand, MetricId, MetricResult, QualityFlag, ResultStatus};
use serde::{Deserialize, Serialize};

use crate::reconstruction::{
    ProfileReconstructor, ReconstructionDiagnostics, ReconstructionProvenance,
    ReconstructionRequest,
};
use crate::MlError;

#[derive(Debug, Clone)]
pub struct ModelAssistedNcaConfig {
    pub metrics: Vec<MetricId>,
    pub integration: IntegrationPolicy,
    pub terminal: TerminalSelectionPolicy,
    pub route: RoutePolicy,
    pub blq: BlqPolicy,
    pub observed_missingness: MissingnessPolicy,
    pub include_observed_only: bool,
    pub interval_probability: f64,
    pub retain_draw_values: bool,
}

impl ModelAssistedNcaConfig {
    fn validate(&self) -> Result<(), MlError> {
        if self.metrics.is_empty() {
            return Err(MlError::InvalidRequest(
                "at least one NCA metric must be requested".into(),
            ));
        }
        if !self.interval_probability.is_finite()
            || self.interval_probability <= 0.0
            || self.interval_probability >= 1.0
        {
            return Err(MlError::InvalidRequest(
                "interval probability must be strictly between zero and one".into(),
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MlMetricSummary {
    /// Posterior draw mean represented on the ordinary result surface. It is always
    /// explicitly labeled `ModelAssisted` and `ModelAssistedEstimate`.
    pub result: MetricResult,
    pub median: Option<f64>,
    pub interval_lower: Option<f64>,
    pub interval_upper: Option<f64>,
    pub posterior_sd: Option<f64>,
    pub draws_requested: usize,
    pub draws_used: usize,
    pub draw_values: Option<Vec<f64>>,
    pub reconstruction: ReconstructionProvenance,
    pub diagnostics: ReconstructionDiagnostics,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelAssistedNcaOutput {
    pub observed_only: Vec<Vec<MetricResult>>,
    pub model_assisted: Vec<Vec<MlMetricSummary>>,
}

#[derive(Debug, Clone, Default)]
struct DrawPool {
    values: Vec<f64>,
    template: Option<MetricResult>,
    flags: Vec<QualityFlag>,
}

impl DrawPool {
    fn update(&mut self, result: &MetricResult) {
        if self.template.is_none() {
            self.template = Some(result.clone());
        }
        for &flag in &result.flags {
            if !self.flags.contains(&flag) {
                self.flags.push(flag);
            }
        }
        if let Some(value) = result.value.filter(|value| value.is_finite()) {
            self.values.push(value);
        }
    }
}

pub fn model_assisted_nca<R>(
    reconstructor: &R,
    request: &ReconstructionRequest<'_>,
    config: &ModelAssistedNcaConfig,
) -> Result<ModelAssistedNcaOutput, MlError>
where
    R: ProfileReconstructor,
{
    request.validate()?;
    config.validate()?;
    let engine = TensorEngine::new(NdarrayBackend);
    let observed_only = if config.include_observed_only {
        gather_tensor(
            &engine,
            request.batch,
            &config.metrics,
            &config.integration,
            &config.terminal,
            &config.route,
            &config.blq,
            config.observed_missingness,
        )
        .map_err(|error| MlError::Readout(error.to_string()))?
    } else {
        vec![Vec::new(); request.batch.concentration.dim().0]
    };

    let profiles = request.batch.concentration.dim().0;
    let mut pools = vec![vec![DrawPool::default(); config.metrics.len()]; profiles];
    let mut diagnostics: Option<Vec<ReconstructionDiagnostics>> = None;
    for draw_start in (0..request.draws).step_by(request.draw_tile_size) {
        let draw_end = (draw_start + request.draw_tile_size).min(request.draws);
        let tile = reconstructor
            .reconstruct_tile(request, draw_start..draw_end)
            .map_err(|error| MlError::Reconstruction(error.to_string()))?;
        if tile.layout.original_profiles != profiles
            || tile.layout.draw_start != draw_start
            || tile.layout.draw_count != draw_end - draw_start
            || tile.diagnostics.len() != profiles
        {
            return Err(MlError::Reconstruction(
                "reconstructor returned an inconsistent draw tile layout".into(),
            ));
        }
        if diagnostics.is_none() {
            diagnostics = Some(tile.diagnostics.clone());
        }
        let completed = gather_tensor(
            &engine,
            &tile.batch,
            &config.metrics,
            &config.integration,
            &config.terminal,
            &config.route,
            &config.blq,
            MissingnessPolicy::ExcludeNoBridge,
        )
        .map_err(|error| MlError::Readout(error.to_string()))?;
        for local_draw in 0..tile.layout.draw_count {
            for (profile, profile_pools) in pools.iter_mut().enumerate() {
                let lane = tile.layout.lane(profile, local_draw);
                for (metric_index, result) in completed[lane].iter().enumerate() {
                    profile_pools[metric_index].update(result);
                }
            }
        }
    }

    let provenance = reconstructor
        .provenance(request)
        .map_err(|error| MlError::Reconstruction(error.to_string()))?;
    let diagnostics = diagnostics.unwrap_or_default();
    let alpha = (1.0 - config.interval_probability) / 2.0;
    let mut model_assisted = Vec::with_capacity(profiles);
    for (profile, profile_pools) in pools.into_iter().enumerate() {
        let mut row = Vec::with_capacity(config.metrics.len());
        for (metric_index, mut pool) in profile_pools.into_iter().enumerate() {
            pool.values.sort_by(f64::total_cmp);
            let used = pool.values.len();
            let mean = (used > 0).then(|| pool.values.iter().sum::<f64>() / used as f64);
            let sd = (used > 1).then(|| {
                let mean = mean.expect("nonempty pool");
                (pool
                    .values
                    .iter()
                    .map(|value| (value - mean).powi(2))
                    .sum::<f64>()
                    / (used - 1) as f64)
                    .sqrt()
            });
            let median = empirical_quantile(&pool.values, 0.5);
            let lower = empirical_quantile(&pool.values, alpha);
            let upper = empirical_quantile(&pool.values, 1.0 - alpha);
            let mut result = pool.template.unwrap_or_else(|| MetricResult {
                metric: config.metrics[metric_index],
                estimand: Estimand::ModelAssisted,
                value: None,
                unit: String::new(),
                status: ResultStatus::Failed,
                flags: Vec::new(),
                provenance: opnca_types::MetricProvenance {
                    engine: "tensor:profile-reconstruction".into(),
                    backend: "ndarray-cpu:f64-readout".into(),
                    plan_hash: None,
                    input_hash: None,
                    observations: None,
                    model: None,
                    imputation: None,
                },
            });
            result.estimand = Estimand::ModelAssisted;
            result.value = mean;
            result.status = if used >= 2 {
                ResultStatus::Ok
            } else if used == 1 {
                ResultStatus::InsufficientData
            } else {
                result.status
            };
            result.flags = pool.flags;
            if !result.flags.contains(&QualityFlag::ModelAssistedEstimate) {
                result.flags.push(QualityFlag::ModelAssistedEstimate);
            }
            result.provenance.engine = "tensor:profile-reconstruction".into();
            result.provenance.backend = "ndarray-cpu:f64-readout".into();
            result.provenance.model = None;
            result.provenance.imputation = None;
            row.push(MlMetricSummary {
                result,
                median,
                interval_lower: lower,
                interval_upper: upper,
                posterior_sd: sd,
                draws_requested: request.draws,
                draws_used: used,
                draw_values: config.retain_draw_values.then_some(pool.values),
                reconstruction: provenance.clone(),
                diagnostics: diagnostics[profile].clone(),
            });
        }
        model_assisted.push(row);
    }

    Ok(ModelAssistedNcaOutput {
        observed_only,
        model_assisted,
    })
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

/// Convert summary rows to a metric-indexed map for evaluation reports without
/// assuming the caller requested the full metric vocabulary.
pub fn summaries_by_metric(row: &[MlMetricSummary]) -> BTreeMap<String, &MlMetricSummary> {
    row.iter()
        .map(|summary| (format!("{:?}", summary.result.metric), summary))
        .collect()
}

#[cfg(test)]
mod tests {
    use std::ops::Range;

    use ndarray::{array, Array2, Array3};
    use opnca_policy::{BlqSubstitution, CompatibilityMode, IntegrationMethod, TerminalEstimator};
    use opnca_types::{AxisLayout, BatchInput, BatchMetadata, ProfileId, Route, UnitSpecification};

    use super::*;
    use crate::reconstruction::{
        completed_tile_from_draws, resolve_query_grid, QueryGridPolicy, ReconstructionProvenance,
        ReconstructionRequest, ReconstructionTile,
    };

    struct ScalingReconstructor;

    impl ProfileReconstructor for ScalingReconstructor {
        type Error = MlError;

        fn reconstruct_tile(
            &self,
            request: &ReconstructionRequest<'_>,
            range: Range<usize>,
        ) -> Result<ReconstructionTile, Self::Error> {
            let grid = resolve_query_grid(request.batch, request.query_grid)?;
            let profiles = request.batch.concentration.dim().0;
            let max_time = grid.iter().map(Vec::len).max().unwrap();
            let draws = Array3::from_shape_fn(
                (range.len(), profiles, max_time),
                |(draw, profile, time)| {
                    request.batch.concentration[[profile, time]]
                        * (1.0 + 0.1 * (range.start + draw) as f64)
                },
            );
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
                model_name: "test".into(),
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
    fn readout_is_explicitly_model_assisted_and_pools_drawwise_exact_auc() {
        let batch = batch();
        let grid = QueryGridPolicy::InputGrid;
        let request = ReconstructionRequest::from_batch(&batch, &grid, 4, 2, 9);
        let config = ModelAssistedNcaConfig {
            metrics: vec![MetricId::AucLast, MetricId::LambdaZ],
            integration: IntegrationPolicy {
                method: IntegrationMethod::Linear,
                bridge_missing: false,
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
                predose: BlqSubstitution::Exclude,
                postdose: BlqSubstitution::Exclude,
                terminal: BlqSubstitution::Exclude,
            },
            observed_missingness: MissingnessPolicy::ExcludeNoBridge,
            include_observed_only: true,
            interval_probability: 0.95,
            retain_draw_values: true,
        };
        let output = model_assisted_nca(&ScalingReconstructor, &request, &config).unwrap();
        assert_eq!(output.observed_only[0].len(), 2);
        for summary in &output.model_assisted[0] {
            assert_eq!(summary.result.estimand, Estimand::ModelAssisted);
            assert!(summary
                .result
                .flags
                .contains(&QualityFlag::ModelAssistedEstimate));
            assert_eq!(summary.draws_used, 4);
            assert!(summary.posterior_sd.unwrap() > 0.0);
        }
    }
}
