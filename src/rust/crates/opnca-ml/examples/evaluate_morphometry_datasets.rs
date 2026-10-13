//! Multi-dataset evaluation binary for Cohort-Conditioned PK Shape Manifolds & Functional Morphometry (TNO-Morph).
//!
//! Evaluates TNO-Morph across public PK datasets (Theophylline, Warfarin, Mavoglurant,
//! Cefamandole, Indomethacin), generating exposure tables, feature attribution reports,
//! and clean curve reconstructions.

use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};

use opnca_io::input::{batch_from_columns, read_csv, CsvColumns};
use opnca_ml::clean_curve::{reconstruct_clean_curves, CleanCurveConfig};
use opnca_ml::data::load_theoph_csv;
use opnca_ml::morphometry::{
    evaluate_feature_attribution, CohortMorphometryConfig, CohortMorphometryReconstructor,
    CohortShapeDictionary, FeatureAttributionReport,
};
use opnca_ml::readout::{model_assisted_nca, ModelAssistedNcaConfig};
use opnca_ml::reconstruction::{QueryGridPolicy, ReconstructionRequest};
use opnca_policy::{
    BlqPolicy, BlqSubstitution, CompatibilityMode, IntegrationMethod, IntegrationPolicy,
    MissingnessPolicy, RoutePolicy, TerminalEstimator, TerminalSelectionPolicy,
};
use opnca_types::{BatchInput, MetricId};
use serde::{Deserialize, Serialize};

#[derive(Debug, Serialize, Deserialize)]
pub struct ProfileExposureRow {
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
pub struct DatasetMorphometryReport {
    pub dataset_name: String,
    pub profiles_count: usize,
    pub times_count: usize,
    pub cohort_cmax_ratio: Option<f64>,
    pub cohort_auc_last_ratio: Option<f64>,
    pub cohort_auc_inf_ratio: Option<f64>,
    pub cohort_log_rmse: f64,
    /// `CohortMorphometryConfig.base_smoothing_penalty` used for `full_profile_curve`
    /// (the config default — the "current" reconstruction end users get out of the
    /// box).
    pub base_smoothing_penalty: f64,
    /// A second, more heavily smoothed reconstruction at `smoother_base_smoothing_penalty`
    /// (3x the default), so end users can see what a smoother curve looks like and
    /// which knob (`--base-smoothing-penalty`) produces it.
    pub smoother_base_smoothing_penalty: f64,
    pub smoother_cohort_log_rmse: f64,
    pub exposures: Vec<ProfileExposureRow>,
    pub full_profile_curve: Vec<FullProfileCurvePoint>,
    pub smoother_full_profile_curve: Vec<FullProfileCurvePoint>,
    pub feature_attributions: Vec<FeatureAttributionReport>,
}

fn nca_policy_config() -> ModelAssistedNcaConfig {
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
    }
}

/// Reconstructs a dense continuous clean curve (100 uniform points + observed sample
/// times per profile) at the given `base_smoothing_penalty`, returning the assembled
/// curve points and the observed-vs-reconstructed log-RMSE. Used to produce two
/// smoothness levels side by side: the config default (what end users get out of the
/// box) and a visibly smoother alternative, so a plot can show what tuning
/// `--base-smoothing-penalty` up actually looks like.
fn reconstruct_dense_curve(
    batch: &BatchInput,
    raw_profiles: &[(Vec<f64>, Vec<f64>)],
    base_smoothing_penalty: f64,
) -> Result<(Vec<FullProfileCurvePoint>, f64), Box<dyn std::error::Error>> {
    let reconstructor = CohortMorphometryReconstructor::new(CohortMorphometryConfig {
        grid_size: 48,
        max_eigenmodes: 4,
        mcmc_draws: 1000,
        base_smoothing_penalty,
        ..Default::default()
    });

    let n_profiles = batch.concentration.dim().0;
    let mut dense_grids = Vec::with_capacity(n_profiles);
    for (sample_times, _) in raw_profiles {
        let t_min = sample_times.first().copied().unwrap_or(0.0);
        let t_max = sample_times.last().copied().unwrap_or(24.0);
        let mut grid_p = Vec::new();
        let n_steps = 100;
        for i in 0..=n_steps {
            let t = t_min + (t_max - t_min) * (i as f64) / (n_steps as f64);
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
    let dense_req = ReconstructionRequest::from_batch(batch, &dense_q_policy, 1000, 100, 20260827);

    let clean_config = CleanCurveConfig {
        draws: 1000,
        draw_tile_size: 100,
        seed: 20260827,
        interval_probability: 0.95,
    };
    let clean_output = reconstruct_clean_curves(&reconstructor, &dense_req, &clean_config)?;

    let mut full_profile_curve = Vec::new();
    let mut log_sq_errs = Vec::new();

    for p in 0..n_profiles {
        let subject_id = batch.metadata.profile_ids[p].0.clone();
        let curve = &clean_output.curves[p];

        for pt in &curve.points {
            if let Some(obs) = pt.observed_concentration {
                if obs > 0.0 && pt.clean_median > 0.0 {
                    let diff = obs.ln() - pt.clean_median.ln();
                    log_sq_errs.push(diff * diff);
                }
            }

            full_profile_curve.push(FullProfileCurvePoint {
                subject: subject_id.clone(),
                actual_time: pt.actual_time,
                observed_concentration: pt.observed_concentration,
                reconstructed_mean: pt.clean_median,
                reconstructed_interval_lower: pt.clean_lower,
                reconstructed_interval_upper: pt.clean_upper,
                contamination_probability: pt.contamination_probability,
                reliability_weight: pt.reliability_weight,
                log_residual: pt.log_residual,
            });
        }
    }

    let cohort_log_rmse = if !log_sq_errs.is_empty() {
        (log_sq_errs.iter().sum::<f64>() / log_sq_errs.len() as f64).sqrt()
    } else {
        0.0
    };

    Ok((full_profile_curve, cohort_log_rmse))
}

pub fn evaluate_dataset(
    dataset_name: &str,
    batch: &BatchInput,
    output_dir: &Path,
) -> Result<DatasetMorphometryReport, Box<dyn std::error::Error>> {
    std::fs::create_dir_all(output_dir)?;
    let (n_profiles, n_times) = batch.concentration.dim();

    println!(
        "=== Evaluating Dataset: {} (Profiles: {}, Max Times: {}) ===",
        dataset_name, n_profiles, n_times
    );

    let reconstructor = CohortMorphometryReconstructor::new(CohortMorphometryConfig {
        grid_size: 48,
        max_eigenmodes: 4,
        mcmc_draws: 1000,
        ..Default::default()
    });

    let q_policy = QueryGridPolicy::InputGrid;
    let req = ReconstructionRequest::from_batch(batch, &q_policy, 1000, 100, 20260827);

    // 1. Run NCA readout on input grid
    let nca_config = nca_policy_config();
    let nca_output = model_assisted_nca(&reconstructor, &req, &nca_config)?;

    // 2. Extract feature attributions
    let raw_profiles = CohortMorphometryReconstructor::extract_batch_profiles(batch);
    let dict = CohortShapeDictionary::fit_from_cohort(&raw_profiles, 48, 4)
        .map_err(|e| format!("Failed to fit dictionary: {e}"))?;

    let mut feature_attributions = Vec::with_capacity(n_profiles);
    for (times, concs) in &raw_profiles {
        let (proj, _) = dict.project_profile(times, concs);
        let attr = evaluate_feature_attribution(times, concs, &dict, &proj);
        feature_attributions.push(attr);
    }

    // 4. Assemble profile exposure rows and compute cohort ratios
    let mut exposures = Vec::new();
    let mut cmax_ratios = Vec::new();
    let mut auc_last_ratios = Vec::new();
    let mut auc_inf_ratios = Vec::new();

    for p in 0..n_profiles {
        let subject_id = batch.metadata.profile_ids[p].0.clone();
        let obs_metrics = &nca_output.observed_only[p];
        let ml_metrics = &nca_output.model_assisted[p];

        for ml_m in ml_metrics {
            let metric_id = ml_m.result.metric;
            let obs_m = obs_metrics.iter().find(|m| m.metric == metric_id);

            let obs_val = obs_m.and_then(|m| m.value);
            let ml_val = ml_m.result.value;
            let ratio = match (obs_val, ml_val) {
                (Some(o), Some(m)) if o > 0.0 => Some(m / o),
                _ => None,
            };

            if let Some(r) = ratio {
                match metric_id {
                    MetricId::Cmax => cmax_ratios.push(r),
                    MetricId::AucLast => auc_last_ratios.push(r),
                    MetricId::AucInfObs => auc_inf_ratios.push(r),
                    _ => {}
                }
            }

            exposures.push(ProfileExposureRow {
                subject: subject_id.clone(),
                metric: metric_id,
                observed_value: obs_val,
                reconstructed_mean: ml_val,
                reconstructed_interval_lower: ml_m.interval_lower,
                reconstructed_interval_upper: ml_m.interval_upper,
                ratio,
            });
        }
    }

    let cohort_cmax_ratio = if !cmax_ratios.is_empty() {
        Some(cmax_ratios.iter().sum::<f64>() / cmax_ratios.len() as f64)
    } else {
        None
    };

    let cohort_auc_last_ratio = if !auc_last_ratios.is_empty() {
        Some(auc_last_ratios.iter().sum::<f64>() / auc_last_ratios.len() as f64)
    } else {
        None
    };

    let cohort_auc_inf_ratio = if !auc_inf_ratios.is_empty() {
        Some(auc_inf_ratios.iter().sum::<f64>() / auc_inf_ratios.len() as f64)
    } else {
        None
    };

    // 5. Assemble full profile curve points at two smoothness levels: the config
    // default (what end users get out of the box) and a visibly smoother alternative,
    // so the plots can show both side by side and make the tuning knob explicit.
    //
    // 10x the default base_smoothing_penalty was chosen empirically (not derived):
    // 3x produced a barely-visible difference (the likelihood at the default 10%
    // assay CV still dominates), while 30x started producing overshoot artifacts
    // (an exaggerated, shifted peak in some profiles, rather than a rounder one) --
    // 10x gave a clearly visible, undistorted rounding in most datasets. Raising
    // assay_cv instead (tried up to 5x) was also considered, since it weakens the
    // likelihood's pull more sharply than base_smoothing_penalty raises the prior --
    // but past roughly 3x it produced wide, noisy per-point-median ribbons with
    // spurious secondary bumps (an artifact of summarizing less-constrained,
    // higher-variance individual draws pointwise), not a cleanly smoother curve, so
    // it was not used here. Note the effect size still varies a lot by dataset: on
    // the small cohorts (Theophylline, Cefamandole, Indomethacin) it's clearly
    // visible; on Mavoglurant (N=198) it stays subtle even at 10x, because its dense
    // cohort evidence coverage keeps the confirmation gate saturated near 1.0 almost
    // everywhere, capping how much the smoothing penalty change can move the curve.
    let default_base_smoothing_penalty = CohortMorphometryConfig::default().base_smoothing_penalty;
    let smoother_base_smoothing_penalty = default_base_smoothing_penalty * 10.0;

    let (full_profile_curve, cohort_log_rmse) =
        reconstruct_dense_curve(batch, &raw_profiles, default_base_smoothing_penalty)?;
    let (smoother_full_profile_curve, smoother_cohort_log_rmse) =
        reconstruct_dense_curve(batch, &raw_profiles, smoother_base_smoothing_penalty)?;

    let report = DatasetMorphometryReport {
        dataset_name: dataset_name.to_string(),
        profiles_count: n_profiles,
        times_count: n_times,
        cohort_cmax_ratio,
        cohort_auc_last_ratio,
        cohort_auc_inf_ratio,
        cohort_log_rmse,
        base_smoothing_penalty: default_base_smoothing_penalty,
        smoother_base_smoothing_penalty,
        smoother_cohort_log_rmse,
        exposures,
        full_profile_curve,
        smoother_full_profile_curve,
        feature_attributions,
    };

    // Write JSON report
    let report_json_path = output_dir.join(format!("{dataset_name}_morphometry_report.json"));
    let mut file = File::create(&report_json_path)?;
    serde_json::to_writer_pretty(&mut file, &report)?;

    // Write Exposure CSV
    let exposure_csv_path = output_dir.join(format!("{dataset_name}_morphometry_exposure.csv"));
    let mut csv_file = File::create(&exposure_csv_path)?;
    writeln!(
        csv_file,
        "subject,metric,observed_value,reconstructed_mean,interval_lower,interval_upper,ratio"
    )?;
    for row in &report.exposures {
        writeln!(
            csv_file,
            "{},{:?},{},{},{},{},{}",
            row.subject,
            row.metric,
            row.observed_value
                .map(|v| v.to_string())
                .unwrap_or_default(),
            row.reconstructed_mean
                .map(|v| v.to_string())
                .unwrap_or_default(),
            row.reconstructed_interval_lower
                .map(|v| v.to_string())
                .unwrap_or_default(),
            row.reconstructed_interval_upper
                .map(|v| v.to_string())
                .unwrap_or_default(),
            row.ratio.map(|v| v.to_string()).unwrap_or_default(),
        )?;
    }

    println!("  Cmax Ratio: {:?}", cohort_cmax_ratio);
    println!("  AUC_last Ratio: {:?}", cohort_auc_last_ratio);
    println!("  AUC_inf Ratio: {:?}", cohort_auc_inf_ratio);
    println!(
        "  Log-RMSE: {:.4} (default base_smoothing_penalty={:.1}); smoother variant {:.4} (base_smoothing_penalty={:.1})",
        cohort_log_rmse,
        default_base_smoothing_penalty,
        smoother_cohort_log_rmse,
        smoother_base_smoothing_penalty
    );
    println!("  Artifacts written to: {}", output_dir.display());

    Ok(report)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("# Cohort Morphometry (TNO-Morph) Public Datasets Evaluator\n");

    let repo_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf();

    let public_dir = repo_root.join("validation/ml/public_datasets");
    let morphometry_out_dir = repo_root.join("validation/ml/morphometry");
    std::fs::create_dir_all(&morphometry_out_dir)?;

    // 1. Theophylline
    let theoph_path = repo_root.join("target/theoph.csv");
    if theoph_path.exists() {
        let (theoph_batch, _) = load_theoph_csv(&theoph_path)?;
        evaluate_dataset("theoph", &theoph_batch, &morphometry_out_dir)?;
    }

    // 2. Warfarin
    let warfarin_path = public_dir.join("warfarin/opnca_input.csv");
    if warfarin_path.exists() {
        let raw = read_csv(&warfarin_path, &CsvColumns::default())?;
        let batch = batch_from_columns(&raw)?;
        let out_dir = public_dir.join("warfarin");
        evaluate_dataset("warfarin", &batch, &out_dir)?;
        evaluate_dataset("warfarin", &batch, &morphometry_out_dir)?;
    }

    // 3. Mavoglurant (Finite IV Infusion)
    let mavo_path = public_dir.join("mavoglurant/opnca_input.csv");
    if mavo_path.exists() {
        let cols = CsvColumns {
            infusion_duration: Some("INFUSION_DURATION_H".into()),
            ..Default::default()
        };
        let raw = read_csv(&mavo_path, &cols)
            .or_else(|_| read_csv(&mavo_path, &CsvColumns::default()))?;
        let batch = batch_from_columns(&raw)?;
        let out_dir = public_dir.join("mavoglurant");
        evaluate_dataset("mavoglurant", &batch, &out_dir)?;
        evaluate_dataset("mavoglurant", &batch, &morphometry_out_dir)?;
    }

    // 4. Cefamandole (IV Bolus)
    let cefa_path = public_dir.join("cefamandole/opnca_input.csv");
    if cefa_path.exists() {
        let raw = read_csv(&cefa_path, &CsvColumns::default())?;
        let batch = batch_from_columns(&raw)?;
        let out_dir = public_dir.join("cefamandole");
        evaluate_dataset("cefamandole", &batch, &out_dir)?;
        evaluate_dataset("cefamandole", &batch, &morphometry_out_dir)?;
    }

    // 5. Indomethacin (IV injection multi-exponential)
    let indo_path = public_dir.join("indometh/opnca_input.csv");
    if indo_path.exists() {
        let raw = read_csv(&indo_path, &CsvColumns::default())?;
        let batch = batch_from_columns(&raw)?;
        let out_dir = public_dir.join("indometh");
        evaluate_dataset("indometh", &batch, &out_dir)?;
        evaluate_dataset("indometh", &batch, &morphometry_out_dir)?;
    }

    println!("\nAll public datasets successfully evaluated under Cohort Morphometry!");
    Ok(())
}
