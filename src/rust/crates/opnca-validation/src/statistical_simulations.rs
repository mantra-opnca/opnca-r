//! Statistical simulation and validation engine for Bioequivalence and Outlier Detection.
//!
//! Generates Monte Carlo crossover clinical trial ensembles across varying sample
//! sizes $N$, evaluating:
//! 1. Empirical Power curves for clean and outlier-contaminated studies.
//! 2. Empirical Type 1 Error rates at the regulatory boundary ($\text{GMR} = 1.25$)
//!    and beyond ($\text{GMR} = 1.28$).
//! 3. Comparative outlier detection datasets contrasting conventional point-level,
//!    conventional metric-level, and tensor-native multi-tiered methods.

use ndarray::Array2;
use opnca_backend_ndarray::NdarrayBackend;
use opnca_policy::ExposureSpec;
use opnca_tensor_engine::bioequivalence::{
    compute_decision_sensitivity, evaluate_bioequivalence, evaluate_joint_bioequivalence,
    wild_bootstrap_bioequivalence,
};
use opnca_tensor_engine::outliers::{detect_trajectory_outliers, screen_observation_outliers};
use opnca_tensor_engine::TensorEngine;
use opnca_types::{
    AxisLayout, BatchInput, BatchMetadata, BioequivalenceCriteria, CrossoverDesignSpec,
    CrossoverDesignType, MetricId, OutlierScale, PointOutlierRule, ProfileId, Route,
    UnitSpecification,
};
use serde::{Deserialize, Serialize};

/// Configuration for the statistical simulation grid.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SimulationGridConfig {
    pub sample_sizes: Vec<usize>,
    pub n_simulations: usize,
    pub true_power_gmr: f64,
    pub true_type1_gmr_boundary: f64,
    pub true_type1_gmr_outside: f64,
    pub intra_subject_cv: f64,
    pub inter_subject_cv: f64,
    pub contamination_rate: f64,
    pub contamination_magnitude: f64,
    pub seed: u64,
}

impl Default for SimulationGridConfig {
    fn default() -> Self {
        Self {
            sample_sizes: vec![8, 12, 16, 20, 24, 32, 48, 64],
            n_simulations: 500,
            true_power_gmr: 1.05,
            true_type1_gmr_boundary: 1.25,
            true_type1_gmr_outside: 1.28,
            intra_subject_cv: 0.20,
            inter_subject_cv: 0.30,
            contamination_rate: 0.05,
            contamination_magnitude: 2.5,
            seed: 20_260_827,
        }
    }
}

/// Comprehensive statistical report of power and Type 1 error per N across all methods.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StatisticalSimulationReport {
    pub sample_sizes: Vec<usize>,
    pub power_clean_tost: Vec<f64>,
    pub power_clean_joint: Vec<f64>,
    pub power_clean_bootstrap: Vec<f64>,
    pub power_contaminated_naive: Vec<f64>,
    pub power_contaminated_robust: Vec<f64>,
    // Type 1 error at regulatory boundary (GMR = 1.25) across all methods
    pub type1_125_clean_tost: Vec<f64>,
    pub type1_125_clean_joint: Vec<f64>,
    pub type1_125_clean_bootstrap: Vec<f64>,
    pub type1_125_contam_naive: Vec<f64>,
    pub type1_125_contam_robust: Vec<f64>,
    // Type 1 error outside boundary (GMR = 1.28) across all methods
    pub type1_128_clean_tost: Vec<f64>,
    pub type1_128_clean_joint: Vec<f64>,
    pub type1_128_clean_bootstrap: Vec<f64>,
    pub type1_128_contam_naive: Vec<f64>,
    pub type1_128_contam_robust: Vec<f64>,
    pub mean_gmr_power: Vec<f64>,
    pub mean_ci_width_power: Vec<f64>,
}

/// Pairwise decision concordance entry between two BE assessment methods.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DecisionConcordanceEntry {
    pub method_a: String,
    pub method_b: String,
    pub concordance_rate: f64,
    pub cohens_kappa: f64,
    pub both_pass_count: usize,
    pub both_fail_count: usize,
    pub a_pass_b_fail: usize,
    pub a_fail_b_pass: usize,
}

/// Comprehensive report on decision agreement between methods across trial replicates.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DecisionConcordanceReport {
    pub n_simulated_trials: usize,
    pub sample_size: usize,
    pub true_gmr: f64,
    pub pairwise_concordance: Vec<DecisionConcordanceEntry>,
}

/// A simulated profile record for outlier comparison.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OutlierComparisonProfile {
    pub subject_id: String,
    pub period: usize,
    pub sequence: String,
    pub treatment: String,
    pub concentrations: Vec<f64>,
    pub actual_times: Vec<f64>,
    pub auc_last: f64,
    pub cmax: f64,
    pub is_true_outlier: bool,
    pub anomaly_type: String,
    pub flagged_conventional_point: Vec<bool>,
    pub flagged_conventional_auc_fence: bool,
    pub flagged_conventional_cmax_fence: bool,
    pub flagged_tensor_point_rules: Vec<bool>,
    pub flagged_tensor_mahalanobis: bool,
    pub max_decision_leverage: f64,
    pub decision_leverage_by_time: Vec<f64>,
}

/// Complete dataset comparing outlier detection methodologies.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OutlierComparisonDataset {
    pub sampling_times: Vec<f64>,
    pub profiles: Vec<OutlierComparisonProfile>,
    pub true_outlier_count: usize,
    pub detected_conventional_point_count: usize,
    pub detected_conventional_metric_count: usize,
    pub detected_tensor_point_count: usize,
    pub detected_tensor_trajectory_count: usize,
}

/// Runs the complete empirical power and Type 1 error simulation suite across all methods.
pub fn run_statistical_simulation_grid(
    config: &SimulationGridConfig,
) -> Result<StatisticalSimulationReport, String> {
    let mut power_clean_tost = Vec::new();
    let mut power_clean_joint = Vec::new();
    let mut power_clean_bootstrap = Vec::new();
    let mut power_contaminated_naive = Vec::new();
    let mut power_contaminated_robust = Vec::new();

    let mut type1_125_clean_tost = Vec::new();
    let mut type1_125_clean_joint = Vec::new();
    let mut type1_125_clean_bootstrap = Vec::new();
    let mut type1_125_contam_naive = Vec::new();
    let mut type1_125_contam_robust = Vec::new();

    let mut type1_128_clean_tost = Vec::new();
    let mut type1_128_clean_joint = Vec::new();
    let mut type1_128_clean_bootstrap = Vec::new();
    let mut type1_128_contam_naive = Vec::new();
    let mut type1_128_contam_robust = Vec::new();

    let mut mean_gmr_power = Vec::new();
    let mut mean_ci_width_power = Vec::new();

    let criteria = BioequivalenceCriteria::default();
    let times = vec![0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0];
    let rules = [
        PointOutlierRule::ZScore { threshold: 2.5 },
        PointOutlierRule::KineticCurvature {
            max_curvature: 30.0,
        },
        PointOutlierRule::DixonsQ { alpha: 0.05 },
    ];

    for (n_idx, &n_subj) in config.sample_sizes.iter().enumerate() {
        let mut count_clean_tost = 0;
        let mut count_clean_joint = 0;
        let mut count_clean_boot = 0;
        let mut count_contam_naive = 0;
        let mut count_contam_robust = 0;

        let mut sum_gmr = 0.0;
        let mut sum_ci_width = 0.0;

        let mut count_125_tost = 0;
        let mut count_125_joint = 0;
        let mut count_125_boot = 0;
        let mut count_125_contam_naive = 0;
        let mut count_125_contam_robust = 0;

        let mut count_128_tost = 0;
        let mut count_128_joint = 0;
        let mut count_128_boot = 0;
        let mut count_128_contam_naive = 0;
        let mut count_128_contam_robust = 0;

        for sim in 0..config.n_simulations {
            let sim_seed = config.seed + (n_idx * config.n_simulations + sim) as u64 * 1337;

            // 1. Power simulation (True GMR = 1.05)
            let (batch_clean, design) = generate_simulated_crossover_batch(
                n_subj,
                &times,
                config.true_power_gmr,
                config.intra_subject_cv,
                config.inter_subject_cv,
                0.0,
                1.0,
                sim_seed,
            );

            // Clean TOST
            if let Ok(be) = evaluate_bioequivalence(
                &te(),
                &batch_clean,
                &design,
                &criteria,
                MetricId::AucLast,
                &ExposureSpec::default(),
            ) {
                if be.is_be_regulatory {
                    count_clean_tost += 1;
                }
                sum_gmr += be.geometric_mean_ratio;
                sum_ci_width += be.ci_upper - be.ci_lower;
            }

            // Clean Joint Bivariate TOST
            if let Ok(joint) = evaluate_joint_bioequivalence(
                &te(),
                &batch_clean,
                &design,
                &criteria,
                &ExposureSpec::default(),
            ) {
                if joint.joint_passed {
                    count_clean_joint += 1;
                }
            }

            // Clean Wild Bootstrap (run on 100 simulations for speed)
            if sim < 100 {
                if let Ok(boot) = wild_bootstrap_bioequivalence(
                    &te(),
                    &batch_clean,
                    &design,
                    &criteria,
                    MetricId::AucLast,
                    200,
                    sim_seed,
                    &ExposureSpec::default(),
                ) {
                    if boot.bootstrap_passed {
                        count_clean_boot += 1;
                    }
                }
            }

            // Contaminated simulation (5% outlier spikes)
            let (mut batch_contam, _) = generate_simulated_crossover_batch(
                n_subj,
                &times,
                config.true_power_gmr,
                config.intra_subject_cv,
                config.inter_subject_cv,
                config.contamination_rate,
                config.contamination_magnitude,
                sim_seed + 1,
            );

            // Naive evaluation on contaminated batch
            if let Ok(be_naive) = evaluate_bioequivalence(
                &te(),
                &batch_contam,
                &design,
                &criteria,
                MetricId::AucLast,
                &ExposureSpec::default(),
            ) {
                if be_naive.is_be_regulatory {
                    count_contam_naive += 1;
                }
            }

            // Robust evaluation: apply point-level outlier screening to exclude anomalous points
            if let Ok(outlier_rep) =
                screen_observation_outliers(&batch_contam, &rules, OutlierScale::Identity)
            {
                batch_contam.excluded = outlier_rep.flagged_mask;
                if let Ok(be_robust) = evaluate_bioequivalence(
                    &te(),
                    &batch_contam,
                    &design,
                    &criteria,
                    MetricId::AucLast,
                    &ExposureSpec::default(),
                ) {
                    if be_robust.is_be_regulatory {
                        count_contam_robust += 1;
                    }
                }
            }

            // 2. Type 1 Error at Regulatory Boundary (True GMR = 1.25)
            let (batch_t1_125, _) = generate_simulated_crossover_batch(
                n_subj,
                &times,
                config.true_type1_gmr_boundary,
                config.intra_subject_cv,
                config.inter_subject_cv,
                0.0,
                1.0,
                sim_seed + 2,
            );
            if let Ok(be_125) = evaluate_bioequivalence(
                &te(),
                &batch_t1_125,
                &design,
                &criteria,
                MetricId::AucLast,
                &ExposureSpec::default(),
            ) {
                if be_125.is_be_regulatory {
                    count_125_tost += 1;
                }
            }
            if let Ok(joint_125) = evaluate_joint_bioequivalence(
                &te(),
                &batch_t1_125,
                &design,
                &criteria,
                &ExposureSpec::default(),
            ) {
                if joint_125.joint_passed {
                    count_125_joint += 1;
                }
            }
            if sim < 100 {
                if let Ok(boot_125) = wild_bootstrap_bioequivalence(
                    &te(),
                    &batch_t1_125,
                    &design,
                    &criteria,
                    MetricId::AucLast,
                    200,
                    sim_seed + 2,
                    &ExposureSpec::default(),
                ) {
                    if boot_125.bootstrap_passed {
                        count_125_boot += 1;
                    }
                }
            }

            // Contaminated 1.25 batch
            let (mut batch_t1_125_contam, _) = generate_simulated_crossover_batch(
                n_subj,
                &times,
                config.true_type1_gmr_boundary,
                config.intra_subject_cv,
                config.inter_subject_cv,
                config.contamination_rate,
                config.contamination_magnitude,
                sim_seed + 3,
            );
            if let Ok(be_125_naive) = evaluate_bioequivalence(
                &te(),
                &batch_t1_125_contam,
                &design,
                &criteria,
                MetricId::AucLast,
                &ExposureSpec::default(),
            ) {
                if be_125_naive.is_be_regulatory {
                    count_125_contam_naive += 1;
                }
            }
            if let Ok(outlier_rep) =
                screen_observation_outliers(&batch_t1_125_contam, &rules, OutlierScale::Identity)
            {
                batch_t1_125_contam.excluded = outlier_rep.flagged_mask;
                if let Ok(be_125_rob) = evaluate_bioequivalence(
                    &te(),
                    &batch_t1_125_contam,
                    &design,
                    &criteria,
                    MetricId::AucLast,
                    &ExposureSpec::default(),
                ) {
                    if be_125_rob.is_be_regulatory {
                        count_125_contam_robust += 1;
                    }
                }
            }

            // 3. Type 1 Error Outside Boundary (True GMR = 1.28)
            let (batch_t1_128, _) = generate_simulated_crossover_batch(
                n_subj,
                &times,
                config.true_type1_gmr_outside,
                config.intra_subject_cv,
                config.inter_subject_cv,
                0.0,
                1.0,
                sim_seed + 4,
            );
            if let Ok(be_128) = evaluate_bioequivalence(
                &te(),
                &batch_t1_128,
                &design,
                &criteria,
                MetricId::AucLast,
                &ExposureSpec::default(),
            ) {
                if be_128.is_be_regulatory {
                    count_128_tost += 1;
                }
            }
            if let Ok(joint_128) = evaluate_joint_bioequivalence(
                &te(),
                &batch_t1_128,
                &design,
                &criteria,
                &ExposureSpec::default(),
            ) {
                if joint_128.joint_passed {
                    count_128_joint += 1;
                }
            }
            if sim < 100 {
                if let Ok(boot_128) = wild_bootstrap_bioequivalence(
                    &te(),
                    &batch_t1_128,
                    &design,
                    &criteria,
                    MetricId::AucLast,
                    200,
                    sim_seed + 4,
                    &ExposureSpec::default(),
                ) {
                    if boot_128.bootstrap_passed {
                        count_128_boot += 1;
                    }
                }
            }

            // Contaminated 1.28 batch
            let (mut batch_t1_128_contam, _) = generate_simulated_crossover_batch(
                n_subj,
                &times,
                config.true_type1_gmr_outside,
                config.intra_subject_cv,
                config.inter_subject_cv,
                config.contamination_rate,
                config.contamination_magnitude,
                sim_seed + 5,
            );
            if let Ok(be_128_naive) = evaluate_bioequivalence(
                &te(),
                &batch_t1_128_contam,
                &design,
                &criteria,
                MetricId::AucLast,
                &ExposureSpec::default(),
            ) {
                if be_128_naive.is_be_regulatory {
                    count_128_contam_naive += 1;
                }
            }
            if let Ok(outlier_rep) =
                screen_observation_outliers(&batch_t1_128_contam, &rules, OutlierScale::Identity)
            {
                batch_t1_128_contam.excluded = outlier_rep.flagged_mask;
                if let Ok(be_128_rob) = evaluate_bioequivalence(
                    &te(),
                    &batch_t1_128_contam,
                    &design,
                    &criteria,
                    MetricId::AucLast,
                    &ExposureSpec::default(),
                ) {
                    if be_128_rob.is_be_regulatory {
                        count_128_contam_robust += 1;
                    }
                }
            }
        }

        let n_sim_f = config.n_simulations as f64;
        let n_boot_f = config.n_simulations.min(100) as f64;

        power_clean_tost.push(count_clean_tost as f64 / n_sim_f);
        power_clean_joint.push(count_clean_joint as f64 / n_sim_f);
        power_clean_bootstrap.push(count_clean_boot as f64 / n_boot_f);
        power_contaminated_naive.push(count_contam_naive as f64 / n_sim_f);
        power_contaminated_robust.push(count_contam_robust as f64 / n_sim_f);

        type1_125_clean_tost.push(count_125_tost as f64 / n_sim_f);
        type1_125_clean_joint.push(count_125_joint as f64 / n_sim_f);
        type1_125_clean_bootstrap.push(count_125_boot as f64 / n_boot_f);
        type1_125_contam_naive.push(count_125_contam_naive as f64 / n_sim_f);
        type1_125_contam_robust.push(count_125_contam_robust as f64 / n_sim_f);

        type1_128_clean_tost.push(count_128_tost as f64 / n_sim_f);
        type1_128_clean_joint.push(count_128_joint as f64 / n_sim_f);
        type1_128_clean_bootstrap.push(count_128_boot as f64 / n_boot_f);
        type1_128_contam_naive.push(count_128_contam_naive as f64 / n_sim_f);
        type1_128_contam_robust.push(count_128_contam_robust as f64 / n_sim_f);

        mean_gmr_power.push(sum_gmr / n_sim_f);
        mean_ci_width_power.push(sum_ci_width / n_sim_f);
    }

    Ok(StatisticalSimulationReport {
        sample_sizes: config.sample_sizes.clone(),
        power_clean_tost,
        power_clean_joint,
        power_clean_bootstrap,
        power_contaminated_naive,
        power_contaminated_robust,
        type1_125_clean_tost,
        type1_125_clean_joint,
        type1_125_clean_bootstrap,
        type1_125_contam_naive,
        type1_125_contam_robust,
        type1_128_clean_tost,
        type1_128_clean_joint,
        type1_128_clean_bootstrap,
        type1_128_contam_naive,
        type1_128_contam_robust,
        mean_gmr_power,
        mean_ci_width_power,
    })
}

/// Computes pairwise decision concordance rates and Cohen's kappa across methods.
pub fn generate_decision_concordance_report(
    n_trials: usize,
    n_subj: usize,
    true_gmr: f64,
    seed: u64,
) -> Result<DecisionConcordanceReport, String> {
    let times = vec![0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0];
    let criteria = BioequivalenceCriteria::default();
    let rules = [
        PointOutlierRule::ZScore { threshold: 2.5 },
        PointOutlierRule::KineticCurvature {
            max_curvature: 30.0,
        },
        PointOutlierRule::DixonsQ { alpha: 0.05 },
    ];

    let mut dec_tensor = Vec::with_capacity(n_trials);
    let mut dec_joint = Vec::with_capacity(n_trials);
    let mut dec_boot = Vec::with_capacity(n_trials);
    let mut dec_robust = Vec::with_capacity(n_trials);

    for sim in 0..n_trials {
        let sim_seed = seed + (sim as u64) * 7919;
        let (mut batch, design) = generate_simulated_crossover_batch(
            n_subj, &times, true_gmr, 0.20, 0.30, 0.03, // Slight 3% contamination
            2.5, sim_seed,
        );

        let pass_tensor = evaluate_bioequivalence(
            &te(),
            &batch,
            &design,
            &criteria,
            MetricId::AucLast,
            &ExposureSpec::default(),
        )
        .map(|s| s.is_be_regulatory)
        .unwrap_or(false);

        let pass_joint = evaluate_joint_bioequivalence(
            &te(),
            &batch,
            &design,
            &criteria,
            &ExposureSpec::default(),
        )
        .map(|s| s.joint_passed)
        .unwrap_or(false);

        let pass_boot = wild_bootstrap_bioequivalence(
            &te(),
            &batch,
            &design,
            &criteria,
            MetricId::AucLast,
            200,
            sim_seed,
            &ExposureSpec::default(),
        )
        .map(|s| s.bootstrap_passed)
        .unwrap_or(false);

        if let Ok(rep) = screen_observation_outliers(&batch, &rules, OutlierScale::Identity) {
            batch.excluded = rep.flagged_mask;
        }
        let pass_rob = evaluate_bioequivalence(
            &te(),
            &batch,
            &design,
            &criteria,
            MetricId::AucLast,
            &ExposureSpec::default(),
        )
        .map(|s| s.is_be_regulatory)
        .unwrap_or(false);

        dec_tensor.push(pass_tensor);
        dec_joint.push(pass_joint);
        dec_boot.push(pass_boot);
        dec_robust.push(pass_rob);
    }

    let methods = [
        ("Tensor TOST (Exact LME)", &dec_tensor),
        ("Joint Bivariate TOST", &dec_joint),
        ("Wild Bootstrap TOST", &dec_boot),
        ("Robust Bounded-Influence BE", &dec_robust),
    ];

    let mut pairwise_concordance = Vec::new();

    for i in 0..methods.len() {
        for j in (i + 1)..methods.len() {
            let (name_a, vec_a) = methods[i];
            let (name_b, vec_b) = methods[j];

            let mut both_pass = 0;
            let mut both_fail = 0;
            let mut a_pass_b_fail = 0;
            let mut a_fail_b_pass = 0;

            for k in 0..n_trials {
                match (vec_a[k], vec_b[k]) {
                    (true, true) => both_pass += 1,
                    (false, false) => both_fail += 1,
                    (true, false) => a_pass_b_fail += 1,
                    (false, true) => a_fail_b_pass += 1,
                }
            }

            let po = (both_pass + both_fail) as f64 / n_trials as f64;
            let p_a_pass = (both_pass + a_pass_b_fail) as f64 / n_trials as f64;
            let p_b_pass = (both_pass + a_fail_b_pass) as f64 / n_trials as f64;
            let pe = (p_a_pass * p_b_pass) + ((1.0 - p_a_pass) * (1.0 - p_b_pass));
            let kappa = if (1.0 - pe).abs() > 1e-6 {
                (po - pe) / (1.0 - pe)
            } else {
                1.0
            };

            pairwise_concordance.push(DecisionConcordanceEntry {
                method_a: name_a.to_string(),
                method_b: name_b.to_string(),
                concordance_rate: po,
                cohens_kappa: kappa,
                both_pass_count: both_pass,
                both_fail_count: both_fail,
                a_pass_b_fail,
                a_fail_b_pass,
            });
        }
    }

    Ok(DecisionConcordanceReport {
        n_simulated_trials: n_trials,
        sample_size: n_subj,
        true_gmr,
        pairwise_concordance,
    })
}

/// Generates a rich benchmark dataset comparing conventional vs tensor-native outlier detection.
pub fn generate_outlier_comparison_dataset() -> Result<OutlierComparisonDataset, String> {
    let n_subj = 12;
    let times = vec![0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0];
    let (batch, design) =
        generate_simulated_crossover_batch(n_subj, &times, 1.05, 0.18, 0.25, 0.0, 1.0, 20_260_827);

    let (n_profiles, n_time) = batch.concentration.dim();
    let mut modified_conc = batch.concentration.clone();

    // Inject 4 distinct types of anomalies for methodological contrast
    // 1. Subject 2, Period 1, Time 4h: Sharp elimination spike (caught by kinetic curvature & Dixon Q)
    modified_conc[[5, 4]] *= 3.2;

    // 2. Subject 4, Period 0, Time 1h: Early missed absorption blip (zero/low draw)
    modified_conc[[8, 2]] *= 0.15;

    // 3. Subject 7: Coordinated multi-timepoint kinetic shift (caught by Trajectory Mahalanobis)
    for t in 1..n_time {
        modified_conc[[14, t]] *= 1.85;
    }

    // 4. Subject 10, Period 1, Time 24h: Late terminal noise point (low decision influence)
    modified_conc[[21, 7]] += 0.8;

    let test_batch = BatchInput {
        concentration: modified_conc,
        actual_time: batch.actual_time.clone(),
        nominal_time: None,
        structural: batch.structural.clone(),
        observed: batch.observed.clone(),
        blq: batch.blq.clone(),
        missing: batch.missing.clone(),
        excluded: batch.excluded.clone(),
        lloq: None,
        layout: AxisLayout::DenseRectangular,
        metadata: batch.metadata.clone(),
    };

    // 1. Tensor point-level screening
    let tensor_rules = [
        PointOutlierRule::ZScore { threshold: 2.5 },
        PointOutlierRule::KineticCurvature {
            max_curvature: 25.0,
        },
        PointOutlierRule::DixonsQ { alpha: 0.05 },
    ];
    let tensor_point_rep =
        screen_observation_outliers(&test_batch, &tensor_rules, OutlierScale::Identity)?;

    // 2. Tensor trajectory Mahalanobis
    let tensor_traj_rep = detect_trajectory_outliers(
        &te(),
        &test_batch,
        0.85,
        OutlierScale::Identity,
        &ExposureSpec::default(),
    )?;

    // 3. Decision sensitivity derivatives
    let sens_rep = compute_decision_sensitivity(
        &te(),
        &test_batch,
        &design,
        &BioequivalenceCriteria::default(),
        MetricId::AucLast,
        &ExposureSpec::default(),
    )?;

    // 4. Conventional point-level static timepoint IQR fences
    let mut conventional_point_flags = Array2::<bool>::from_elem((n_profiles, n_time), false);
    for t in 0..n_time {
        let mut col_vals: Vec<f64> = (0..n_profiles)
            .map(|p| test_batch.concentration[[p, t]])
            .collect();
        col_vals.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let q1 = col_vals[n_profiles / 4];
        let q3 = col_vals[3 * n_profiles / 4];
        let iqr = (q3 - q1).max(1e-6);
        let lower = q1 - 1.5 * iqr;
        let upper = q3 + 1.5 * iqr;
        for p in 0..n_profiles {
            let v = test_batch.concentration[[p, t]];
            if v < lower || v > upper {
                conventional_point_flags[[p, t]] = true;
            }
        }
    }

    // 5. Conventional metric-level scalar AUC and Cmax Tukey fences
    let mut auc_vals = Vec::with_capacity(n_profiles);
    let mut cmax_vals = Vec::with_capacity(n_profiles);
    for p in 0..n_profiles {
        let mut auc = 0.0f64;
        let mut cmax = 0.0f64;
        for t in 0..n_time {
            let c = test_batch.concentration[[p, t]];
            cmax = cmax.max(c);
            if t > 0 {
                let dt = test_batch.actual_time[[p, t]] - test_batch.actual_time[[p, t - 1]];
                let c_prev = test_batch.concentration[[p, t - 1]];
                auc += 0.5 * dt * (c_prev + c);
            }
        }
        auc_vals.push(auc);
        cmax_vals.push(cmax);
    }

    let mut sorted_auc = auc_vals.clone();
    sorted_auc.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let auc_q1 = sorted_auc[n_profiles / 4];
    let auc_q3 = sorted_auc[3 * n_profiles / 4];
    let auc_iqr = auc_q3 - auc_q1;
    let auc_upper = auc_q3 + 1.5 * auc_iqr;

    let mut sorted_cmax = cmax_vals.clone();
    sorted_cmax.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let cmax_q1 = sorted_cmax[n_profiles / 4];
    let cmax_q3 = sorted_cmax[3 * n_profiles / 4];
    let cmax_iqr = cmax_q3 - cmax_q1;
    let cmax_upper = cmax_q3 + 1.5 * cmax_iqr;

    let mut profiles = Vec::with_capacity(n_profiles);
    let mut true_outliers = 0;
    let mut det_conv_pt = 0;
    let mut det_conv_met = 0;
    let mut det_tens_pt = 0;
    let mut det_tens_traj = 0;

    for p in 0..n_profiles {
        let s = design.profile_subject[p];
        let per = design.profile_period[p];
        let seq = if design.subject_sequence[s] == 0 {
            "RT"
        } else {
            "TR"
        };
        let trt = design.profile_treatment[p].clone();

        let is_true = p == 5 || p == 8 || p == 14 || p == 21;
        if is_true {
            true_outliers += 1;
        }

        let anom_type = match p {
            5 => "EliminationSpike",
            8 => "AbsorptionDrop",
            14 => "CoordinatedTrajectoryShift",
            21 => "LateTailNoise",
            _ => "Normal",
        };

        let pt_flags_conv: Vec<bool> = (0..n_time)
            .map(|t| conventional_point_flags[[p, t]])
            .collect();
        let pt_flags_tens: Vec<bool> = (0..n_time)
            .map(|t| tensor_point_rep.flagged_mask[[p, t]])
            .collect();

        let auc_flag_conv = auc_vals[p] > auc_upper;
        let cmax_flag_conv = cmax_vals[p] > cmax_upper;
        let traj_flag_tens = tensor_traj_rep.flagged_profiles[p];

        if pt_flags_conv.iter().any(|&f| f) {
            det_conv_pt += 1;
        }
        if auc_flag_conv || cmax_flag_conv {
            det_conv_met += 1;
        }
        if pt_flags_tens.iter().any(|&f| f) {
            det_tens_pt += 1;
        }
        if traj_flag_tens {
            det_tens_traj += 1;
        }

        let levs: Vec<f64> = (0..n_time)
            .map(|t| sens_rep.d_gmr_d_conc[[p, t]].abs())
            .collect();
        let max_lev = levs.iter().fold(0.0f64, |a, &b| a.max(b));

        profiles.push(OutlierComparisonProfile {
            subject_id: format!("S{s:02}"),
            period: per,
            sequence: seq.to_string(),
            treatment: trt,
            concentrations: (0..n_time)
                .map(|t| test_batch.concentration[[p, t]])
                .collect(),
            actual_times: (0..n_time)
                .map(|t| test_batch.actual_time[[p, t]])
                .collect(),
            auc_last: auc_vals[p],
            cmax: cmax_vals[p],
            is_true_outlier: is_true,
            anomaly_type: anom_type.to_string(),
            flagged_conventional_point: pt_flags_conv,
            flagged_conventional_auc_fence: auc_flag_conv,
            flagged_conventional_cmax_fence: cmax_flag_conv,
            flagged_tensor_point_rules: pt_flags_tens,
            flagged_tensor_mahalanobis: traj_flag_tens,
            max_decision_leverage: max_lev,
            decision_leverage_by_time: levs,
        });
    }

    Ok(OutlierComparisonDataset {
        sampling_times: times,
        profiles,
        true_outlier_count: true_outliers,
        detected_conventional_point_count: det_conv_pt,
        detected_conventional_metric_count: det_conv_met,
        detected_tensor_point_count: det_tens_pt,
        detected_tensor_trajectory_count: det_tens_traj,
    })
}

#[allow(clippy::too_many_arguments)]
fn generate_simulated_crossover_batch(
    n_subjects: usize,
    times: &[f64],
    true_gmr: f64,
    intra_cv: f64,
    inter_cv: f64,
    contam_rate: f64,
    contam_mag: f64,
    seed: u64,
) -> (BatchInput, CrossoverDesignSpec) {
    let n_profiles = n_subjects * 2;
    let n_time = times.len();

    let mut concentration = Array2::<f64>::zeros((n_profiles, n_time));
    let mut actual_time = Array2::<f64>::zeros((n_profiles, n_time));

    let mut subject_sequence = Vec::with_capacity(n_subjects);
    let mut profile_subject = Vec::with_capacity(n_profiles);
    let mut profile_period = Vec::with_capacity(n_profiles);
    let mut profile_treatment = Vec::with_capacity(n_profiles);

    let mut rng_state = seed ^ 0x517cc1b727220a95;

    let sigma_w = (intra_cv.powi(2) + 1.0).ln().sqrt();
    let sigma_b = (inter_cv.powi(2) + 1.0).ln().sqrt();

    for s in 0..n_subjects {
        let seq = s % 2;
        subject_sequence.push(seq);

        // Subject random effect (between-subject variation)
        let eta_s = draw_standard_normal(&mut rng_state) * sigma_b;
        let subj_scale = eta_s.exp();

        for p in 0..2 {
            let prof_idx = s * 2 + p;
            profile_subject.push(s);
            profile_period.push(p);

            let is_test = (seq == 0 && p == 1) || (seq == 1 && p == 0);
            let trt = if is_test { "T" } else { "R" };
            profile_treatment.push(trt.to_string());

            let form_scale = if is_test { true_gmr } else { 1.0 };

            // Within-subject occasion random effect
            let eps_p = draw_standard_normal(&mut rng_state) * sigma_w;
            let occasion_scale = eps_p.exp();

            for (t_idx, &t) in times.iter().enumerate() {
                actual_time[[prof_idx, t_idx]] = t;

                // 1-compartment oral absorption model: C(t) = Scale * (e^{-kel*t} - e^{-ka*t})
                let ka = 1.8;
                let kel = 0.15;
                let nominal_c = if t > 0.0 {
                    20.0 * ((-kel * t).exp() - (-ka * t).exp())
                } else {
                    0.0
                };

                // Measurement error
                let residual_err = 1.0 + 0.05 * draw_standard_normal(&mut rng_state);
                let mut c = form_scale * subj_scale * occasion_scale * nominal_c * residual_err;

                // Optional outlier contamination
                if contam_rate > 0.0 && t > 0.0 {
                    let u = draw_uniform01(&mut rng_state);
                    if u < contam_rate {
                        c *= contam_mag;
                    }
                }

                concentration[[prof_idx, t_idx]] = c.max(0.0);
            }
        }
    }

    let batch = BatchInput {
        concentration,
        actual_time,
        nominal_time: None,
        structural: Array2::from_elem((n_profiles, n_time), false),
        observed: Array2::from_elem((n_profiles, n_time), true),
        blq: Array2::from_elem((n_profiles, n_time), false),
        missing: Array2::from_elem((n_profiles, n_time), false),
        excluded: Array2::from_elem((n_profiles, n_time), false),
        lloq: None,
        layout: AxisLayout::DenseRectangular,
        metadata: BatchMetadata {
            profile_ids: (0..n_profiles)
                .map(|i| ProfileId(format!("P{i}")))
                .collect(),
            dose: Array2::from_elem((n_profiles, 1), 100.0),
            route: vec![Route::Extravascular; n_profiles],
            infusion_duration: None,
            interval_bounds: None,
            urine: None,
            first_dose_profile_index: None,
            units: UnitSpecification {
                concentration: "ng/mL".into(),
                time: "h".into(),
                dose: "mg".into(),
            },
        },
    };

    let design = CrossoverDesignSpec {
        design_type: CrossoverDesignType::TwoByTwo,
        sequences: vec!["RT".into(), "TR".into()],
        subject_sequence,
        profile_period,
        profile_treatment,
        profile_subject,
    };

    (batch, design)
}

fn draw_uniform01(state: &mut u64) -> f64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    (*state as f64) / (u64::MAX as f64)
}

fn draw_standard_normal(state: &mut u64) -> f64 {
    // Box-Muller transform
    let u1 = draw_uniform01(state).max(1e-12);
    let u2 = draw_uniform01(state);
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
}

fn te() -> TensorEngine<NdarrayBackend> {
    TensorEngine::new(NdarrayBackend)
}
