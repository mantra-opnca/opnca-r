use std::path::Path;

use opnca_likelihood::MultipleImputationConfig;
use opnca_ml::burn_model::{BurnFlexReconstructor, LatentAttentiveNpConfig};
use opnca_ml::data::{load_theoph_csv, mask_theoph_folds};
use opnca_ml::empirical_ode_model::{EmpiricalOdeConfig, EmpiricalOdeReconstructor};
use opnca_ml::pk_ode_model::{PkOdeModelConfig, PkOdeReconstructor};
use opnca_ml::{
    evaluate_masked_folds, model_assisted_nca, reconstruct_clean_curves, CleanCurveConfig,
    EndpointConditioningBatch, MaskedEvaluationConfig, ModelAssistedNcaConfig,
    ModelAssistedNcaOutput, ProfileReconstructor, QueryGridPolicy, ReconstructionProvenance,
    ReconstructionRequest,
};
use opnca_policy::{
    BlqPolicy, BlqSubstitution, CompatibilityMode, IntegrationMethod, IntegrationPolicy,
    MissingnessPolicy, RoutePolicy, TerminalEstimator, TerminalSelectionPolicy,
};
use opnca_types::MetricId;
use serde::{Deserialize, Serialize};

#[derive(Deserialize)]
struct TrainingResult {
    training_manifest_sha256: String,
}

enum AssessmentReconstructor {
    NeuralProcess(Box<BurnFlexReconstructor>),
    PkOde(Box<PkOdeReconstructor>),
    EmpiricalOde(Box<EmpiricalOdeReconstructor>),
}

impl ProfileReconstructor for AssessmentReconstructor {
    type Error = opnca_ml::MlError;

    fn reconstruct_tile(
        &self,
        request: &ReconstructionRequest<'_>,
        draw_range: std::ops::Range<usize>,
    ) -> Result<opnca_ml::ReconstructionTile, Self::Error> {
        match self {
            Self::NeuralProcess(model) => model.reconstruct_tile(request, draw_range),
            Self::PkOde(model) => model.reconstruct_tile(request, draw_range),
            Self::EmpiricalOde(model) => model.reconstruct_tile(request, draw_range),
        }
    }

    fn provenance(
        &self,
        request: &ReconstructionRequest<'_>,
    ) -> Result<ReconstructionProvenance, Self::Error> {
        match self {
            Self::NeuralProcess(model) => model.provenance(request),
            Self::PkOde(model) => model.provenance(request),
            Self::EmpiricalOde(model) => model.provenance(request),
        }
    }
}

#[derive(Serialize)]
struct ExternalReport {
    dataset: opnca_ml::data::TheophDatasetManifest,
    reconstruction: ReconstructionProvenance,
    full_profile_exposure: Vec<FullProfileExposure>,
    full_profile_curve: Vec<FullProfileCurvePoint>,
    evaluation: opnca_ml::MaskedEvaluationReport,
}

#[derive(Serialize)]
struct FullProfileExposure {
    subject: String,
    metric: MetricId,
    observed_value: Option<f64>,
    reconstructed_mean: Option<f64>,
    reconstructed_interval_lower: Option<f64>,
    reconstructed_interval_upper: Option<f64>,
    reconstructed_over_observed: Option<f64>,
}

#[derive(Serialize)]
struct FullProfileCurvePoint {
    subject: String,
    actual_time: f64,
    observed_concentration: Option<f64>,
    reconstructed_mean: f64,
    reconstructed_interval_lower: f64,
    reconstructed_interval_upper: f64,
    contamination_probability: Option<f64>,
    reliability_weight: Option<f64>,
    log_residual: Option<f64>,
    profile_out_of_domain_score: Option<f64>,
    profile_recommended_for_use: bool,
    profile_warnings: Vec<String>,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = std::env::args().collect::<Vec<_>>();
    if args.len() < 5 {
        return Err(
            "usage: evaluate_theoph THEOPH.csv CHECKPOINT.safetensors TRAINING_REPORT.json REPORT.json [folds] [draws]".into(),
        );
    }
    let fold_count = args.get(5).map_or(Ok(5), |value| value.parse())?;
    let draws = args.get(6).map_or(Ok(50), |value| value.parse())?;
    let (batch, dataset) = load_theoph_csv(Path::new(&args[1]))?;
    let folds = mask_theoph_folds(&batch, fold_count)?;
    let training: serde_json::Value = serde_json::from_slice(&std::fs::read(&args[3])?)?;
    let manifest_sha256 = serde_json::from_value::<TrainingResult>(
        training
            .get("result")
            .cloned()
            .ok_or("training report is missing result")?,
    )?
    .training_manifest_sha256;
    let model = training
        .get("model")
        .cloned()
        .ok_or("training report is missing model")?;
    let reconstructor = if model.get("derivative_hidden_size").is_some() {
        AssessmentReconstructor::EmpiricalOde(Box::new(EmpiricalOdeReconstructor::from_checkpoint(
            Path::new(&args[2]),
            serde_json::from_value::<EmpiricalOdeConfig>(model)?,
            manifest_sha256,
        )?))
    } else if model.get("solver").is_some() {
        AssessmentReconstructor::PkOde(Box::new(PkOdeReconstructor::from_checkpoint(
            Path::new(&args[2]),
            serde_json::from_value::<PkOdeModelConfig>(model)?,
            manifest_sha256,
        )?))
    } else {
        AssessmentReconstructor::NeuralProcess(Box::new(BurnFlexReconstructor::from_checkpoint(
            Path::new(&args[2]),
            serde_json::from_value::<LatentAttentiveNpConfig>(model)?,
            manifest_sha256,
        )?))
    };
    let endpoint_conditioning = EndpointConditioningBatch::from_observed_nca(&batch)?;
    let provenance_grid = QueryGridPolicy::InputGrid;
    let provenance_request = ReconstructionRequest::from_batch(
        &batch,
        &provenance_grid,
        draws,
        draws.min(8),
        20_260_825,
    )
    .with_endpoint_conditioning(&endpoint_conditioning);
    let reconstruction = reconstructor.provenance(&provenance_request)?;
    let nca = nca_config();
    let full_profile = model_assisted_nca(&reconstructor, &provenance_request, &nca)?;
    let full_profile_exposure = exposure_comparison(&batch, &full_profile);
    let full_profile_curve = curve_comparison(&reconstructor, &provenance_request)?;
    let evaluation = evaluate_masked_folds(
        &reconstructor,
        &batch,
        &folds,
        &MaskedEvaluationConfig {
            nca,
            draws,
            draw_tile_size: draws.min(8),
            seed: 20_260_825,
            imputation: Some(MultipleImputationConfig {
                replicates: draws.max(2),
                replicate_tile_size: draws.min(8),
                ..MultipleImputationConfig::default()
            }),
        },
    )?;
    std::fs::write(
        &args[4],
        serde_json::to_vec_pretty(&ExternalReport {
            dataset,
            reconstruction,
            full_profile_exposure,
            full_profile_curve,
            evaluation,
        })?,
    )?;
    println!("external evaluation report: {}", args[4]);
    Ok(())
}

fn curve_comparison<R: ProfileReconstructor<Error = opnca_ml::MlError>>(
    reconstructor: &R,
    request: &ReconstructionRequest<'_>,
) -> Result<Vec<FullProfileCurvePoint>, opnca_ml::MlError> {
    let times = (0..request.batch.concentration.dim().0)
        .map(|profile| {
            let observed = (0..request.batch.concentration.dim().1)
                .filter(|&time| !request.batch.structural[[profile, time]])
                .map(|time| request.batch.actual_time[[profile, time]])
                .collect::<Vec<_>>();
            let mut dense = Vec::with_capacity(observed.len() * 8);
            for pair in observed.windows(2) {
                for subdivision in 0..8 {
                    dense.push(pair[0] + (pair[1] - pair[0]) * subdivision as f64 / 8.0);
                }
            }
            dense.extend(observed.last().copied());
            dense
        })
        .collect::<Vec<_>>();
    let dense_grid = QueryGridPolicy::ExplicitPerProfile { times };
    let dense_request = ReconstructionRequest {
        batch: request.batch,
        dose_events: request.dose_events,
        covariates: request.covariates,
        endpoint_conditioning: request.endpoint_conditioning,
        query_grid: &dense_grid,
        draws: request.draws,
        draw_tile_size: request.draw_tile_size,
        seed: request.seed,
    };
    let output = reconstruct_clean_curves(
        reconstructor,
        &dense_request,
        &CleanCurveConfig {
            draws: request.draws,
            draw_tile_size: request.draw_tile_size,
            seed: request.seed,
            interval_probability: 0.90,
        },
    )?;
    Ok(output
        .curves
        .into_iter()
        .flat_map(|curve| {
            let subject = curve.profile_id.0;
            let out_of_domain_score = curve.out_of_domain_score;
            let recommended_for_use = curve.recommended_for_use;
            let warnings = curve.warnings;
            curve
                .points
                .into_iter()
                .map(move |point| FullProfileCurvePoint {
                    subject: subject.clone(),
                    actual_time: point.actual_time,
                    observed_concentration: point.observed_concentration,
                    reconstructed_mean: point.clean_median,
                    reconstructed_interval_lower: point.clean_lower,
                    reconstructed_interval_upper: point.clean_upper,
                    contamination_probability: point.contamination_probability,
                    reliability_weight: point.reliability_weight,
                    log_residual: point.log_residual,
                    profile_out_of_domain_score: out_of_domain_score,
                    profile_recommended_for_use: recommended_for_use,
                    profile_warnings: warnings.clone(),
                })
        })
        .collect())
}

fn exposure_comparison(
    batch: &opnca_types::BatchInput,
    output: &ModelAssistedNcaOutput,
) -> Vec<FullProfileExposure> {
    const EXPOSURE_METRICS: [MetricId; 3] =
        [MetricId::Cmax, MetricId::AucLast, MetricId::AucInfObs];
    let mut rows = Vec::new();
    for profile in 0..batch.concentration.dim().0 {
        for metric in EXPOSURE_METRICS {
            let observed_value = output.observed_only[profile]
                .iter()
                .find(|result| result.metric == metric)
                .and_then(|result| result.value);
            let reconstructed = output.model_assisted[profile]
                .iter()
                .find(|summary| summary.result.metric == metric);
            let reconstructed_mean = reconstructed.and_then(|summary| summary.result.value);
            rows.push(FullProfileExposure {
                subject: batch.metadata.profile_ids[profile].0.clone(),
                metric,
                observed_value,
                reconstructed_mean,
                reconstructed_interval_lower: reconstructed
                    .and_then(|summary| summary.interval_lower),
                reconstructed_interval_upper: reconstructed
                    .and_then(|summary| summary.interval_upper),
                reconstructed_over_observed: observed_value
                    .filter(|value| value.abs() > 1e-12)
                    .zip(reconstructed_mean)
                    .map(|(observed, reconstructed)| reconstructed / observed),
            });
        }
    }
    rows
}

fn nca_config() -> ModelAssistedNcaConfig {
    ModelAssistedNcaConfig {
        // All metrics currently accepted by the presentation-boundary gather API.
        metrics: vec![
            MetricId::Cmax,
            MetricId::Tmax,
            MetricId::Cmin,
            MetricId::Tmin,
            MetricId::Clast,
            MetricId::Tlast,
            MetricId::AucLast,
            MetricId::AucTau,
            MetricId::AumcLast,
            MetricId::LambdaZ,
            MetricId::HalfLife,
            MetricId::AucInfObs,
            MetricId::AucInfPred,
            MetricId::PctAucExtrapolated,
            MetricId::AumcInfObs,
            MetricId::AumcInfPred,
            MetricId::TerminalSpan,
            MetricId::NumberTerminalHalfLives,
            MetricId::Cl,
            MetricId::Vz,
            MetricId::ClOverF,
            MetricId::VzOverF,
            MetricId::MrtInf,
            MetricId::Vss,
            MetricId::MrtSystem,
            MetricId::Cavgss,
            MetricId::FluctuationPct,
            MetricId::SwingPct,
            MetricId::PeakTroughRatio,
            MetricId::RaccAuc,
            MetricId::AmountExcreted,
            MetricId::FractionExcreted,
            MetricId::RenalClearance,
            MetricId::CmaxDoseNormalized,
            MetricId::AucLastDoseNormalized,
        ],
        integration: IntegrationPolicy {
            method: IntegrationMethod::LinearUpLogDown,
            bridge_missing: true,
            actual_time_required: true,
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
            require_identifiable_systemic_volume: true,
        },
        blq: BlqPolicy {
            predose: BlqSubstitution::Zero,
            postdose: BlqSubstitution::Exclude,
            terminal: BlqSubstitution::Exclude,
        },
        observed_missingness: MissingnessPolicy::ExcludeAndBridge,
        include_observed_only: true,
        interval_probability: 0.9,
        retain_draw_values: false,
    }
}
