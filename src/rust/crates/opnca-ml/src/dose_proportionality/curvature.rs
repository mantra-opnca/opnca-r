//! Multi-dose local elasticity, non-proportionality onset detection, and dose-normalized ANOVA.
//!
//! Evaluates:
//! - Local elasticity profiles $\beta(D) = \frac{\Delta \ln \bar{Y}}{\Delta \ln D}$ across adjacent dose tiers.
//! - Non-proportionality onset detection (the dose tier where linear kinetics break down).
//! - Cohort-level one-way ANOVA on dose-normalized exposure ($Y / D$).

use serde::{Deserialize, Serialize};

use super::grouping::group_observations_by_dose;
use super::power_model::DoseObservation;
use crate::stats_shared::f_distribution_upper_tail;

/// Summary statistics for a single dose cohort.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DoseCohortSummary {
    /// Nominal or actual dose amount.
    pub dose: f64,
    /// Number of subjects in this cohort.
    pub n_subjects: usize,
    /// Arithmetic mean of the raw metric value.
    pub mean_metric: f64,
    /// Geometric mean of the raw metric value.
    pub geometric_mean_metric: f64,
    /// Arithmetic mean of the dose-normalized metric ($Y / D$).
    pub mean_dose_normalized: f64,
    /// Standard deviation of the dose-normalized metric.
    pub sd_dose_normalized: f64,
    /// Coefficient of variation (% CV) of the dose-normalized metric.
    pub cv_dose_normalized: f64,
}

/// Local elasticity and power slope between two adjacent dose tiers.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct LocalElasticitySegment {
    /// Lower dose tier $D_k$.
    pub dose_start: f64,
    /// Upper dose tier $D_{k+1}$.
    pub dose_end: f64,
    /// Ratio between adjacent doses $D_{k+1} / D_k$.
    pub dose_ratio: f64,
    /// Pointwise power elasticity $\beta_k = \frac{\ln(\bar{Y}_{k+1}) - \ln(\bar{Y}_k)}{\ln(D_{k+1}) - \ln(D_k)}$.
    pub local_beta: f64,
    /// Whether local elasticity is within tolerance of 1.0 ($|\beta_k - 1.0| \le \text{tolerance}$).
    pub is_locally_proportional: bool,
}

/// Comprehensive report on dose curvature, elasticity, and cohort-level exposure normalization.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DoseCurvatureReport {
    /// Cohort-level summary statistics.
    pub cohorts: Vec<DoseCohortSummary>,
    /// Stepwise local elasticity segments across consecutive dose tiers.
    pub elasticity_segments: Vec<LocalElasticitySegment>,
    /// One-way ANOVA F-statistic testing equality of dose-normalized means across cohorts.
    pub anova_f_stat: f64,
    /// One-way ANOVA p-value.
    pub anova_p_value: f64,
    /// Estimated dose tier where non-proportionality first manifests (if any).
    pub onset_dose_tier: Option<f64>,
}

/// Evaluates multi-dose curvature, elasticity segments, and dose-normalized ANOVA.
pub fn evaluate_dose_curvature(
    observations: &[DoseObservation],
    proportionality_tolerance: f64,
) -> Result<DoseCurvatureReport, String> {
    let valid: Vec<&DoseObservation> = observations
        .iter()
        .filter(|o| {
            o.dose.is_finite() && o.metric_value.is_finite() && o.dose > 0.0 && o.metric_value > 0.0
        })
        .collect();

    if valid.len() < 4 {
        return Err("at least 4 observations required for dose curvature analysis".into());
    }

    let dose_groups = group_observations_by_dose(&valid);

    if dose_groups.len() < 2 {
        return Err("at least 2 distinct dose cohorts required for curvature analysis".into());
    }

    let mut cohorts = Vec::new();
    let mut all_normalized_values: Vec<(usize, f64)> = Vec::new(); // (group_idx, norm_val)

    for (group_idx, (dose, group_obs)) in dose_groups.iter().enumerate() {
        let dose = *dose;
        let n = group_obs.len();
        let sum_raw: f64 = group_obs.iter().map(|o| o.metric_value).sum();
        let sum_log: f64 = group_obs.iter().map(|o| o.metric_value.ln()).sum();
        let mean_raw = sum_raw / (n as f64);
        let geo_mean = (sum_log / (n as f64)).exp();

        let normalized: Vec<f64> = group_obs.iter().map(|o| o.metric_value / dose).collect();
        for &val in &normalized {
            all_normalized_values.push((group_idx, val));
        }

        let mean_norm = normalized.iter().sum::<f64>() / (n as f64);
        let var_norm = if n > 1 {
            normalized
                .iter()
                .map(|&v| (v - mean_norm).powi(2))
                .sum::<f64>()
                / ((n - 1) as f64)
        } else {
            0.0
        };
        let sd_norm = var_norm.sqrt();
        let cv_norm = if mean_norm > 1e-12 {
            (sd_norm / mean_norm) * 100.0
        } else {
            0.0
        };

        cohorts.push(DoseCohortSummary {
            dose,
            n_subjects: n,
            mean_metric: mean_raw,
            geometric_mean_metric: geo_mean,
            mean_dose_normalized: mean_norm,
            sd_dose_normalized: sd_norm,
            cv_dose_normalized: cv_norm,
        });
    }

    // Compute pairwise local elasticity across adjacent cohorts
    let mut elasticity_segments = Vec::new();
    let mut onset_dose_tier = None;

    for i in 0..(cohorts.len() - 1) {
        let c1 = &cohorts[i];
        let c2 = &cohorts[i + 1];

        let d1 = c1.dose;
        let d2 = c2.dose;
        let y1 = c1.geometric_mean_metric;
        let y2 = c2.geometric_mean_metric;

        let delta_ln_y = y2.ln() - y1.ln();
        let delta_ln_d = d2.ln() - d1.ln();

        let local_beta = if delta_ln_d.abs() > 1e-12 {
            delta_ln_y / delta_ln_d
        } else {
            1.0
        };

        let is_prop = (local_beta - 1.0).abs() <= proportionality_tolerance;
        if !is_prop && onset_dose_tier.is_none() {
            onset_dose_tier = Some(d1);
        }

        elasticity_segments.push(LocalElasticitySegment {
            dose_start: d1,
            dose_end: d2,
            dose_ratio: d2 / d1,
            local_beta,
            is_locally_proportional: is_prop,
        });
    }

    // One-way ANOVA on dose-normalized metric values across cohorts
    let k = cohorts.len() as f64;
    let n_total = all_normalized_values.len() as f64;
    let grand_mean = all_normalized_values.iter().map(|&(_, v)| v).sum::<f64>() / n_total;

    let mut ss_between = 0.0f64;
    let mut ss_within = 0.0f64;

    for c in &cohorts {
        ss_between += (c.n_subjects as f64) * (c.mean_dose_normalized - grand_mean).powi(2);
    }
    for &(grp_idx, val) in &all_normalized_values {
        let grp_mean = cohorts[grp_idx].mean_dose_normalized;
        ss_within += (val - grp_mean).powi(2);
    }

    let df_between = k - 1.0;
    let df_within = (n_total - k).max(1.0);

    let ms_between = ss_between / df_between;
    let anova_f_stat = if ss_within > 1e-12 {
        ms_between / (ss_within / df_within)
    } else if ss_between > 1e-6 {
        1e9
    } else {
        0.0
    };
    let anova_p_value = f_distribution_upper_tail(df_between, df_within, anova_f_stat);

    Ok(DoseCurvatureReport {
        cohorts,
        elasticity_segments,
        anova_f_stat,
        anova_p_value,
        onset_dose_tier,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn curvature_identifies_constant_dose_normalized_metric() {
        let doses = vec![10.0, 20.0, 50.0, 100.0];
        let mut obs = Vec::new();
        for &d in &doses {
            for s in 0..4 {
                obs.push(DoseObservation {
                    subject_id: s,
                    dose: d,
                    metric_value: 3.5 * d,
                });
            }
        }

        let report = evaluate_dose_curvature(&obs, 0.05).expect("curvature evaluation succeeds");
        assert_eq!(report.cohorts.len(), 4);
        assert!(report.onset_dose_tier.is_none());
        assert!(report.anova_p_value > 0.99);
        for seg in &report.elasticity_segments {
            assert!((seg.local_beta - 1.0).abs() < 1e-10);
            assert!(seg.is_locally_proportional);
        }
    }
}
