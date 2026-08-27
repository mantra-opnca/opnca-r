use serde::{Deserialize, Serialize};
use std::path::Path;

use opnca_io::input::{batch_from_columns, read_csv, CsvColumns};
use opnca_ml::clean_curve::{reconstruct_clean_curves, CleanCurveConfig};
use opnca_ml::empirical_ode_model::{
    EmpiricalOdeConfig, EmpiricalOdeReconstructor, LatentAdaptationConfig,
};
use opnca_ml::reconstruction::{QueryGridPolicy, ReconstructionRequest};
use opnca_ml::{model_assisted_nca, EndpointConditioningBatch, ModelAssistedNcaConfig};
use opnca_policy::{
    BlqPolicy, BlqSubstitution, CompatibilityMode, IntegrationMethod, IntegrationPolicy,
    MissingnessPolicy, RoutePolicy, TerminalEstimator, TerminalSelectionPolicy,
};
use opnca_types::MetricId;

#[derive(Debug, Serialize, Deserialize)]
pub struct ProfileExposure {
    pub subject: String,
    pub metric: MetricId,
    pub observed_value: Option<f64>,
    pub reconstructed_mean: Option<f64>,
    pub reconstructed_interval_lower: Option<f64>,
    pub reconstructed_interval_upper: Option<f64>,
    pub ratio: Option<f64>,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct FullProfileCurvePoint {
    pub subject: String,
    pub actual_time: f64,
    pub observed_concentration: Option<f64>,
    pub reconstructed_mean: f64,
    pub reconstructed_interval_lower: f64,
    pub reconstructed_interval_upper: f64,
    pub contamination_probability: Option<f64>,
    pub reliability_weight: Option<f64>,
    pub log_residual: Option<f64>,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct PublicDatasetReport {
    pub dataset_name: String,
    pub profiles_count: usize,
    pub times_count: usize,
    pub cohort_cmax_ratio: Option<f64>,
    pub cohort_auc_last_ratio: Option<f64>,
    pub cohort_auc_inf_ratio: Option<f64>,
    pub cohort_log_rmse: f64,
    pub exposures: Vec<ProfileExposure>,
    pub full_profile_curve: Vec<FullProfileCurvePoint>,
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
            MetricId::Cl,
            MetricId::Vz,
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

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = std::env::args().collect::<Vec<_>>();
    if args.len() < 2 {
        eprintln!(
            "usage: evaluate_public_dataset INPUT.csv [CHECKPOINT.safetensors] [REPORT.json]"
        );
        std::process::exit(1);
    }
    let input_path = Path::new(&args[1]);
    let dataset_name = input_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("dataset")
        .to_string();

    let mut cols = CsvColumns::default();
    cols.infusion_duration = Some("INFUSION_DURATION_H".into());
    let raw =
        read_csv(input_path, &cols).or_else(|_| read_csv(input_path, &CsvColumns::default()))?;
    let batch = batch_from_columns(&raw)?;
    let (profiles, times) = batch.concentration.dim();

    println!("# Evaluating Public Dataset: {}\n", input_path.display());
    println!(
        "Loaded {} profiles across {} maximum sampling time points.",
        profiles, times
    );

    let (config, manifest_sha256) = if let Some(rep_path) = args.get(4) {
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
                    steps: 40,
                    learning_rate: 0.08,
                    prior_regularization_weight: 0.001,
                    early_stopping_tolerance: 1e-6,
                    huber_delta: 0.5,
                    linear_loss_weight: 0.5,
                    enabled: true,
                },
                ..EmpiricalOdeConfig::default()
            },
            "evaluation-run".to_string(),
        )
    };

    let reconstructor = if let Some(ckpt) = args.get(2) {
        println!("Loading checkpoint from {}...", ckpt);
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

    // Compute input-grid clean curves for exact log RMSE
    let input_curve_output = reconstruct_clean_curves(
        &reconstructor,
        &request,
        &CleanCurveConfig {
            draws: 20,
            draw_tile_size: 10,
            seed: 42,
            interval_probability: 0.90,
        },
    )?;

    let mut log_sq_err_sum = 0.0;
    let mut point_count = 0;
    for curve in &input_curve_output.curves {
        for pt in &curve.points {
            if let Some(obs) = pt.observed_concentration {
                if obs > 1e-6 && pt.clean_median > 1e-6 {
                    let diff = obs.ln() - pt.clean_median.ln();
                    log_sq_err_sum += diff * diff;
                    point_count += 1;
                }
            }
        }
    }
    let log_rmse = if point_count > 0 {
        (log_sq_err_sum / point_count as f64).sqrt()
    } else {
        0.0
    };

    // Build dense interpolation grid for high-resolution plotting
    let subset_profiles = profiles.min(32);
    let mut dense_times = Vec::with_capacity(profiles);
    for p in 0..profiles {
        let mut pts = Vec::new();
        let mut min_t = f64::INFINITY;
        let mut max_t = f64::NEG_INFINITY;
        for t in 0..times {
            if !batch.structural[[p, t]] {
                let actual = batch.actual_time[[p, t]];
                pts.push(actual);
                min_t = min_t.min(actual);
                max_t = max_t.max(actual);
            }
        }
        if min_t.is_finite() && max_t.is_finite() && max_t > min_t {
            for i in 0..80 {
                pts.push(min_t + (i as f64) * (max_t - min_t) / 79.0);
            }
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
    let dense_curve_output = reconstruct_clean_curves(
        &reconstructor,
        &dense_request,
        &CleanCurveConfig {
            draws: 20,
            draw_tile_size: 10,
            seed: 42,
            interval_probability: 0.90,
        },
    )?;

    let full_profile_curve = dense_curve_output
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

    // Calculate exposure metrics & recovery ratios
    let mut exposures = Vec::new();
    let mut cmax_ratios = Vec::new();
    let mut auc_last_ratios = Vec::new();
    let mut auc_inf_ratios = Vec::new();

    const METRICS: [MetricId; 3] = [MetricId::Cmax, MetricId::AucLast, MetricId::AucInfObs];

    for p in 0..profiles {
        let subject = batch.metadata.profile_ids[p].0.clone();
        for &m in &METRICS {
            let observed = nca_result.observed_only[p]
                .iter()
                .find(|r| r.metric == m)
                .and_then(|r| r.value);
            let recon = nca_result.model_assisted[p]
                .iter()
                .find(|r| r.result.metric == m);
            let mean = recon.and_then(|r| r.result.value);
            let ratio = match (observed, mean) {
                (Some(o), Some(r)) if o.abs() > 1e-8 => {
                    let rat = r / o;
                    if m == MetricId::Cmax {
                        cmax_ratios.push(rat);
                    } else if m == MetricId::AucLast {
                        auc_last_ratios.push(rat);
                    } else if m == MetricId::AucInfObs {
                        auc_inf_ratios.push(rat);
                    }
                    Some(rat)
                }
                _ => None,
            };
            exposures.push(ProfileExposure {
                subject: subject.clone(),
                metric: m,
                observed_value: observed,
                reconstructed_mean: mean,
                reconstructed_interval_lower: recon.and_then(|r| r.interval_lower),
                reconstructed_interval_upper: recon.and_then(|r| r.interval_upper),
                ratio,
            });
        }
    }

    let mean_of = |vec: &[f64]| {
        if vec.is_empty() {
            None
        } else {
            Some(vec.iter().sum::<f64>() / vec.len() as f64)
        }
    };
    let mean_cmax_ratio = mean_of(&cmax_ratios);
    let mean_auc_last_ratio = mean_of(&auc_last_ratios);
    let mean_auc_inf_ratio = mean_of(&auc_inf_ratios);

    println!("\n## Validation Summary for {}\n", dataset_name);
    println!("- Evaluated Profiles: {}", profiles);
    println!("- Total Sampling Points: {}", point_count);
    println!("- Clean Reconstruction Log-RMSE: {:.4}", log_rmse);
    if let Some(r) = mean_cmax_ratio {
        println!("- Cohort Mean Cmax Ratio: {:.4}", r);
    }
    if let Some(r) = mean_auc_last_ratio {
        println!("- Cohort Mean AUC_last Ratio: {:.4}", r);
    }
    if let Some(r) = mean_auc_inf_ratio {
        println!("- Cohort Mean AUC_inf Ratio: {:.4}", r);
    }

    let report = PublicDatasetReport {
        dataset_name,
        profiles_count: profiles,
        times_count: times,
        cohort_cmax_ratio: mean_cmax_ratio,
        cohort_auc_last_ratio: mean_auc_last_ratio,
        cohort_auc_inf_ratio: mean_auc_inf_ratio,
        cohort_log_rmse: log_rmse,
        exposures,
        full_profile_curve,
    };

    if let Some(out_path) = args.get(3) {
        std::fs::write(out_path, serde_json::to_vec_pretty(&report)?)?;
        println!("\nWrote report to {}", out_path);
    }

    Ok(())
}
