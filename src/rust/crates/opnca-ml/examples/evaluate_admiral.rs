use serde::Serialize;
use std::path::Path;

use opnca_ml::clean_curve::{reconstruct_clean_curves, CleanCurveConfig};
use opnca_ml::data::external::extract_admiral_single_dose_batch;
use opnca_ml::empirical_ode_model::{
    EmpiricalOdeConfig, EmpiricalOdeReconstructor, LatentAdaptationConfig,
};
use opnca_ml::reconstruction::{QueryGridPolicy, ReconstructionRequest};
use opnca_ml::{
    model_assisted_nca, EndpointConditioningBatch, ModelAssistedNcaConfig, ModelAssistedNcaOutput,
};
use opnca_policy::{
    BlqPolicy, BlqSubstitution, CompatibilityMode, IntegrationMethod, IntegrationPolicy,
    MissingnessPolicy, RoutePolicy, TerminalEstimator, TerminalSelectionPolicy,
};
use opnca_types::MetricId;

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
}

#[derive(Serialize)]
struct AdmiralExternalReport {
    profiles_count: usize,
    times_count: usize,
    full_profile_exposure: Vec<FullProfileExposure>,
    full_profile_curve: Vec<FullProfileCurvePoint>,
}

fn nca_config() -> ModelAssistedNcaConfig {
    ModelAssistedNcaConfig {
        metrics: vec![
            MetricId::Cmax,
            MetricId::Tmax,
            MetricId::AucLast,
            MetricId::LambdaZ,
            MetricId::HalfLife,
            MetricId::AucInfObs,
            MetricId::ClOverF,
            MetricId::VzOverF,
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

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = std::env::args().collect::<Vec<_>>();
    if args.len() < 4 {
        eprintln!("usage: evaluate_admiral PC.csv EX.csv REPORT.json [CHECKPOINT.safetensors]");
        std::process::exit(1);
    }
    let pc_path = Path::new(&args[1]);
    let ex_path = Path::new(&args[2]);
    let report_path = Path::new(&args[3]);

    let batch = extract_admiral_single_dose_batch(pc_path, ex_path)?;
    let (profiles, times) = batch.concentration.dim();
    println!("# Admiral Single-Dose Profile Extraction & ML Evaluation\n");
    println!(
        "Extracted **{profiles}** single-dose subjects across **{times}** sampling time points."
    );

    let (config, manifest_sha256) = if let Some(rep_path) = args.get(5) {
        let training: serde_json::Value = serde_json::from_slice(&std::fs::read(rep_path)?)?;
        let manifest = training
            .get("result")
            .and_then(|r| r.get("training_manifest_sha256"))
            .and_then(|s| s.as_str())
            .unwrap_or("manifest-sha256")
            .to_string();
        let cfg = training
            .get("model")
            .cloned()
            .map(|m| serde_json::from_value::<EmpiricalOdeConfig>(m))
            .transpose()?
            .unwrap_or_default();
        (cfg, manifest)
    } else {
        (
            EmpiricalOdeConfig {
                adaptation: LatentAdaptationConfig {
                    steps: 60,
                    learning_rate: 0.05,
                    prior_regularization_weight: 0.001,
                    early_stopping_tolerance: 1e-6,
                    huber_delta: 0.5,
                    linear_loss_weight: 0.5,
                    enabled: true,
                },
                ..EmpiricalOdeConfig::default()
            },
            "manifest-sha256".to_string(),
        )
    };

    let reconstructor = if let Some(ckpt) = args.get(4) {
        println!("Loading checkpoint from {ckpt}...");
        EmpiricalOdeReconstructor::from_checkpoint(Path::new(ckpt), config, manifest_sha256)?
    } else {
        println!("Using multi-state ODE prior with test-time latent adaptation...");
        EmpiricalOdeReconstructor::new_untrained(config, 42)?
    };

    let endpoints = EndpointConditioningBatch::from_observed_nca(&batch)?;
    let request =
        ReconstructionRequest::from_batch(&batch, &QueryGridPolicy::InputGrid, 20, 10, 42)
            .with_endpoint_conditioning(&endpoints);

    let nca = nca_config();
    let nca_result = model_assisted_nca(&reconstructor, &request, &nca)?;
    let full_profile_exposure = exposure_comparison(&batch, &nca_result);

    // Dense grid reconstruction for plotting (all 168 subjects)
    let subset_profiles = profiles.min(16);
    let mut dense_times = Vec::with_capacity(profiles);
    for p in 0..profiles {
        let mut pts = Vec::new();
        for t in 0..times {
            if !batch.structural[[p, t]] {
                pts.push(batch.actual_time[[p, t]]);
            }
        }
        let max_t = pts.iter().copied().fold(0.0f64, f64::max).max(24.0);
        for i in 0..80 {
            pts.push((i as f64) * max_t / 79.0);
        }
        pts.sort_by(|a, b| a.partial_cmp(b).unwrap());
        pts.dedup_by(|a, b| (*a - *b).abs() < 1e-6);
        dense_times.push(pts);
    }
    let dense_grid = QueryGridPolicy::ExplicitPerProfile { times: dense_times };
    let dense_request = ReconstructionRequest {
        batch: &batch,
        dose_events: request.dose_events,
        covariates: request.covariates,
        endpoint_conditioning: request.endpoint_conditioning,
        query_grid: &dense_grid,
        draws: request.draws,
        draw_tile_size: request.draw_tile_size,
        seed: request.seed,
    };
    let curve_output = reconstruct_clean_curves(
        &reconstructor,
        &dense_request,
        &CleanCurveConfig {
            draws: 20,
            draw_tile_size: 10,
            seed: 42,
            interval_probability: 0.90,
        },
    )?;

    let full_profile_curve = curve_output
        .curves
        .into_iter()
        .take(subset_profiles)
        .flat_map(|curve| {
            let subject = curve.profile_id.0;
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
                })
        })
        .collect::<Vec<_>>();

    let report = AdmiralExternalReport {
        profiles_count: profiles,
        times_count: times,
        full_profile_exposure,
        full_profile_curve,
    };

    std::fs::write(report_path, serde_json::to_vec_pretty(&report)?)?;
    println!("Wrote Admiral evaluation report to {:?}", report_path);

    Ok(())
}
