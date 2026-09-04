//! Outlier screening and sensitivity reporting / serialization layer.
//!
//! Provides rule configuration builders and CSV/JSON/table formatters for
//! point-level observation screening, trajectory Mahalanobis detection,
//! scalar metric outliers, crossover delta screening, and LOTO leverage.

use opnca_types::{
    BatchInput, CohortMeanSensitivityReport, CrossoverDeltaOutlierReport, MetricOutlierReport,
    MetricSensitivityReport, ObservationOutlierReport, PointOutlierRule, TrajectoryOutlierReport,
};

use crate::metric_id;

/// Configuration options for point-level observation outlier rules.
#[derive(Debug, Clone)]
pub struct PointRuleConfig {
    pub zscore_threshold: Option<f64>,
    pub mad_threshold: Option<f64>,
    pub iqr_multiplier: Option<f64>,
    pub dixon_alpha: Option<f64>,
    pub grubbs_alpha: Option<f64>,
    pub max_curvature: Option<f64>,
}

impl Default for PointRuleConfig {
    fn default() -> Self {
        Self {
            zscore_threshold: Some(3.0),
            mad_threshold: Some(3.0),
            iqr_multiplier: Some(1.5),
            dixon_alpha: Some(0.05),
            grubbs_alpha: Some(0.05),
            max_curvature: Some(50.0),
        }
    }
}

/// Builds active [`PointOutlierRule`] instances from config.
pub fn build_point_rules(config: &PointRuleConfig) -> Vec<PointOutlierRule> {
    let mut rules = Vec::new();
    if let Some(t) = config.zscore_threshold {
        if t > 0.0 {
            rules.push(PointOutlierRule::ZScore { threshold: t });
        }
    }
    if let Some(t) = config.mad_threshold {
        if t > 0.0 {
            rules.push(PointOutlierRule::RobustMad { threshold: t });
        }
    }
    if let Some(m) = config.iqr_multiplier {
        if m > 0.0 {
            rules.push(PointOutlierRule::TukeyIqr { multiplier: m });
        }
    }
    if let Some(a) = config.dixon_alpha {
        if a > 0.0 && a < 1.0 {
            rules.push(PointOutlierRule::DixonsQ { alpha: a });
        }
    }
    if let Some(a) = config.grubbs_alpha {
        if a > 0.0 && a < 1.0 {
            rules.push(PointOutlierRule::Grubbs { alpha: a });
        }
    }
    if let Some(c) = config.max_curvature {
        if c > 0.0 {
            rules.push(PointOutlierRule::KineticCurvature { max_curvature: c });
        }
    }
    rules
}

/// Formats observation outlier triggers and summary to clean terminal text.
pub fn format_observation_outliers_table(
    batch: &BatchInput,
    report: &ObservationOutlierReport,
) -> String {
    let total_flagged: usize = report.flags_per_profile.iter().sum();
    let n_profiles = batch.metadata.profile_ids.len();

    let mut out = format!(
        "================================================================================\n\
         OBSERVATION OUTLIER SCREENING: {total_flagged} flagged point(s) across {n_profiles} profile(s)\n\
         ================================================================================\n"
    );

    if report.triggers.is_empty() {
        out.push_str("No observation outliers detected under active statistical rules.\n");
    } else {
        out.push_str(&format!(
            "{:<12} {:>8} {:>10} {:<18} {:>12} {:>12}\n",
            "profile_id", "time", "conc", "rule", "statistic", "threshold"
        ));
        out.push_str(&format!("{:-<76}\n", ""));
        for trg in &report.triggers {
            out.push_str(&format!(
                "{:<12} {:>8.3} {:>10.4} {:<18} {:>12.4} {:>12.4}\n",
                trg.profile_id.0,
                trg.actual_time,
                trg.concentration,
                trg.rule,
                trg.test_statistic,
                trg.threshold
            ));
        }
    }
    out.push_str(
        "================================================================================\n",
    );
    out
}

/// Formats observation outlier triggers as CSV text.
pub fn observation_triggers_to_csv(report: &ObservationOutlierReport) -> String {
    let mut out = String::from(
        "profile_id,profile_index,time_index,actual_time,concentration,rule,test_statistic,threshold\n",
    );
    for trg in &report.triggers {
        out.push_str(&format!(
            "{},{},{},{},{},{},{},{}\n",
            trg.profile_id.0,
            trg.profile_index,
            trg.time_index,
            trg.actual_time,
            trg.concentration,
            trg.rule,
            trg.test_statistic,
            trg.threshold
        ));
    }
    out
}

/// Formats trajectory-level Mahalanobis and LOTO AUC swings as CSV text.
pub fn trajectory_report_to_csv(batch: &BatchInput, report: &TrajectoryOutlierReport) -> String {
    let mut out = String::from(
        "profile_id,profile_index,mahalanobis_distance,flagged_trajectory,max_loto_auc_swing\n",
    );
    for (i, pid) in batch.metadata.profile_ids.iter().enumerate() {
        let md = report.mahalanobis_distance.get(i).copied().unwrap_or(0.0);
        let flg = report.flagged_profiles.get(i).copied().unwrap_or(false);
        let loto = report.max_loto_auc_swing.get(i).copied().unwrap_or(0.0);
        out.push_str(&format!("{},{},{},{},{}\n", pid.0, i, md, flg, loto));
    }
    out
}

/// Formats metric-level outlier screening report as CSV text.
pub fn metric_outlier_report_to_csv(report: &MetricOutlierReport) -> String {
    let mut out = String::from(
        "metric,profile_id,profile_index,value,rule,test_statistic,threshold,clean_mean,clean_sd\n",
    );
    let m = metric_id::token(report.metric);
    for trg in &report.triggers {
        out.push_str(&format!(
            "{},{},{},{},{},{},{},{},{}\n",
            m,
            trg.profile_id.0,
            trg.profile_index,
            trg.value,
            trg.rule,
            trg.test_statistic,
            trg.threshold,
            report.clean_mean,
            report.clean_sd
        ));
    }
    out
}

/// Formats crossover delta outlier report as CSV text.
pub fn crossover_delta_report_to_csv(report: &CrossoverDeltaOutlierReport) -> String {
    let mut out = String::from(
        "metric,subject_index,subject_delta,sequence_mean_delta,bivariate_mahalanobis,flagged_subject\n",
    );
    let m = metric_id::token(report.metric);
    for (s, &d) in report.subject_deltas.iter().enumerate() {
        let seq_mean = report.sequence_mean_deltas.get(s).copied().unwrap_or(0.0);
        let bmd = report
            .bivariate_mahalanobis_distances
            .as_ref()
            .and_then(|v| v.get(s).copied())
            .map(|v| v.to_string())
            .unwrap_or_else(|| "".into());
        let flg = report.flagged_subjects.contains(&s);
        out.push_str(&format!("{},{},{},{},{},{}\n", m, s, d, seq_mean, bmd, flg));
    }
    out
}

/// Formats a design-independent cohort bias-sensitivity report (Tier 5) as CSV text.
///
/// `metric`/`mean_kind`/`cohort_mean` are always emitted at least once, even when
/// `top_influential_samples` is empty (e.g. Tmax, whose per-point derivative is always
/// zero) — a prior version only emitted rows per sample, silently dropping the cohort mean
/// entirely for a metric with no influential samples.
pub fn cohort_mean_sensitivity_to_csv(report: &CohortMeanSensitivityReport) -> String {
    let mut out = String::from(
        "metric,mean_kind,cohort_mean,profile_id,profile_index,time_index,actual_time,concentration,d_mean_d_conc,leverage_score\n",
    );
    let m = metric_id::token(report.metric);
    if report.top_influential_samples.is_empty() {
        out.push_str(&format!(
            "{},{:?},{},,,,,,,\n",
            m, report.mean_kind, report.cohort_mean
        ));
        return out;
    }
    for s in &report.top_influential_samples {
        out.push_str(&format!(
            "{},{:?},{},{},{},{},{},{},{},{}\n",
            m,
            report.mean_kind,
            report.cohort_mean,
            s.profile_id.0,
            s.profile_index,
            s.time_index,
            s.actual_time,
            s.concentration,
            s.d_gmr_d_conc,
            s.leverage_score
        ));
    }
    out
}

/// Formats Leave-One-Timepoint-Out (LOTO) and sensitivity derivatives as CSV text.
pub fn metric_sensitivity_to_csv(batch: &BatchInput, report: &MetricSensitivityReport) -> String {
    let (n_profiles, n_time) = batch.concentration.dim();
    let mut out = String::from(
        "metric,profile_id,profile_index,time_index,actual_time,concentration,point_derivative,loto_delta_impact,is_max_leverage_time\n",
    );
    let m = metric_id::token(report.metric);
    for p in 0..n_profiles {
        let pid = &batch.metadata.profile_ids[p].0;
        let max_idx = report
            .max_leverage_time_indices
            .get(p)
            .copied()
            .unwrap_or(0);
        for t in 0..n_time {
            if !batch.structural[[p, t]] {
                let tm = batch.actual_time[[p, t]];
                let c = batch.concentration[[p, t]];
                let deriv = report.point_derivatives[[p, t]];
                let loto = report.loto_delta_impacts[[p, t]];
                let is_max = t == max_idx;
                out.push_str(&format!(
                    "{},{},{},{},{},{},{},{},{}\n",
                    m, pid, p, t, tm, c, deriv, loto, is_max
                ));
            }
        }
    }
    out
}
