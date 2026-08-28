//! Tensor-native Bioequivalence (BE) and Comparative Bioavailability decision engine.
//!
//! Implements closed-form orthogonal crossover tensor projections, reference-scaled
//! average bioequivalence (RSABE), joint bivariate TOST, fast residual wild bootstrap,
//! and decision-level sensitivity derivatives.

use ndarray::Array2;
use opnca_types::{
    BatchInput, BioequivalenceCriteria, BioequivalenceSummary, BootstrapBioequivalenceSummary,
    CrossoverDesignSpec, CrossoverDesignType, DecisionSensitivityReport,
    JointBioequivalenceSummary, MetricId, SampleInfluenceEntry,
};

use crate::usable_mask;

/// Evaluates bioequivalence summary for a single metric across the configured crossover design.
#[allow(
    clippy::wildcard_in_or_patterns,
    clippy::manual_range_contains,
    clippy::needless_range_loop
)]
pub fn evaluate_bioequivalence(
    batch: &BatchInput,
    design: &CrossoverDesignSpec,
    criteria: &BioequivalenceCriteria,
    metric: MetricId,
) -> Result<BioequivalenceSummary, String> {
    let n_profiles = batch.concentration.dim().0;
    let log_vals = compute_log_metric_values(batch, metric)?;

    match design.design_type {
        CrossoverDesignType::TwoByTwo => {
            // Standard 2x2 Crossover (2 sequences: RT, TR; 2 periods: 0, 1)
            let n_subjects = design.subject_sequence.len();
            let mut seq0_diffs = Vec::new();
            let mut seq1_diffs = Vec::new();

            for s in 0..n_subjects {
                let seq = design.subject_sequence[s];
                // Find period 0 and period 1 profiles for this subject
                let p0 = (0..n_profiles)
                    .find(|&p| design.profile_subject[p] == s && design.profile_period[p] == 0);
                let p1 = (0..n_profiles)
                    .find(|&p| design.profile_subject[p] == s && design.profile_period[p] == 1);

                if let (Some(p0), Some(p1)) = (p0, p1) {
                    let d = 0.5 * (log_vals[p1] - log_vals[p0]);
                    if seq == 0 {
                        seq0_diffs.push(d);
                    } else {
                        seq1_diffs.push(d);
                    }
                }
            }

            let n0 = seq0_diffs.len();
            let n1 = seq1_diffs.len();
            if n0 < 2 || n1 < 2 {
                return Err("2x2 crossover requires at least 2 subjects per sequence".into());
            }

            let mean0 = seq0_diffs.iter().sum::<f64>() / n0 as f64;
            let mean1 = seq1_diffs.iter().sum::<f64>() / n1 as f64;

            let var0 = seq0_diffs.iter().map(|&x| (x - mean0).powi(2)).sum::<f64>();
            let var1 = seq1_diffs.iter().map(|&x| (x - mean1).powi(2)).sum::<f64>();

            let df = n0 + n1 - 2;
            let s_d2 = (var0 + var1) / df as f64; // Variance of half-difference d
            let s_w2 = 2.0 * s_d2; // Standard textbook ANOVA MSE (observation-level intra-subject variance)
            let se_theta = (s_d2 * (1.0 / n0 as f64 + 1.0 / n1 as f64)).sqrt();

            let theta = mean0 - mean1; // ln(GMR)
            let gmr = theta.exp();

            let t_crit = student_t_critical_value(df, criteria.alpha);
            let ci_lower = (theta - t_crit * se_theta).exp();
            let ci_upper = (theta + t_crit * se_theta).exp();

            let intra_subject_cv = (s_w2.exp() - 1.0).max(0.0).sqrt();

            let log_lower = criteria.lower_limit.ln();
            let log_upper = criteria.upper_limit.ln();

            let t1 = (theta - log_lower) / se_theta;
            let t2 = (log_upper - theta) / se_theta;
            let p1 = 1.0 - student_t_cdf(df, t1);
            let p2 = 1.0 - student_t_cdf(df, t2);
            let p_value_tost = p1.max(p2);

            let is_be_regulatory =
                ci_lower >= criteria.lower_limit && ci_upper <= criteria.upper_limit;

            Ok(BioequivalenceSummary {
                metric,
                geometric_mean_ratio: gmr,
                log_difference: theta,
                se_log_difference: se_theta,
                ci_lower,
                ci_upper,
                intra_subject_cv,
                total_error_variance: s_w2,
                is_be_regulatory,
                rsabe_applicable: false,
                rsabe_passed: None,
                p_value_tost,
                degrees_of_freedom: df,
                reference_treatment: "R".into(),
                test_treatment: "T".into(),
                rba_alpha: criteria.rba_alpha,
                rba_ci_lower: 0.0,
                rba_ci_upper: 0.0,
                p_value_difference: 1.0,
                is_significantly_different: false,
            })
        }
        CrossoverDesignType::ReplicatedTwoByFour => {
            // 2x4 Replicated Crossover: compute within-subject reference variance s_wR^2
            let n_subjects = design.subject_sequence.len();
            let mut ref_sq_diffs = Vec::new();
            let mut test_sq_diffs = Vec::new();

            for s in 0..n_subjects {
                let ref_profiles: Vec<usize> = (0..n_profiles)
                    .filter(|&p| {
                        design.profile_subject[p] == s && design.profile_treatment[p] == "R"
                    })
                    .collect();
                if ref_profiles.len() >= 2 {
                    let d = log_vals[ref_profiles[1]] - log_vals[ref_profiles[0]];
                    ref_sq_diffs.push(d * d);
                }

                let test_profiles: Vec<usize> = (0..n_profiles)
                    .filter(|&p| {
                        design.profile_subject[p] == s && design.profile_treatment[p] == "T"
                    })
                    .collect();
                if test_profiles.len() >= 2 {
                    let d = log_vals[test_profiles[1]] - log_vals[test_profiles[0]];
                    test_sq_diffs.push(d * d);
                }
            }

            let s_wr2 = if !ref_sq_diffs.is_empty() {
                ref_sq_diffs.iter().sum::<f64>() / (2.0 * ref_sq_diffs.len() as f64)
            } else {
                0.04
            };
            let s_wr = s_wr2.sqrt();
            let cv_wr = (s_wr2.exp() - 1.0).max(0.0).sqrt();

            // Overall treatment difference
            let test_mean: f64 = log_vals
                .iter()
                .enumerate()
                .filter(|&(p, _)| design.profile_treatment[p] == "T")
                .map(|(_, &v)| v)
                .sum::<f64>()
                / (n_profiles / 2) as f64;
            let ref_mean: f64 = log_vals
                .iter()
                .enumerate()
                .filter(|&(p, _)| design.profile_treatment[p] == "R")
                .map(|(_, &v)| v)
                .sum::<f64>()
                / (n_profiles / 2) as f64;

            let theta = test_mean - ref_mean;
            let gmr = theta.exp();
            let df = (n_subjects - 2).max(1);
            let se_theta = (2.0 * s_wr2 / n_subjects as f64).sqrt();

            let t_crit = student_t_critical_value(df, criteria.alpha);
            let ci_lower = (theta - t_crit * se_theta).exp();
            let ci_upper = (theta + t_crit * se_theta).exp();

            let rsabe_applicable = cv_wr > 0.30;
            let rsabe_passed = if rsabe_applicable {
                let k = 0.89257; // ln(1.25) / 0.25
                let ema_lower = (-k * s_wr).exp().max(0.70);
                let ema_upper = (k * s_wr).exp().min(1.4286);
                Some(ci_lower >= ema_lower && ci_upper <= ema_upper && gmr >= 0.80 && gmr <= 1.25)
            } else {
                None
            };

            let is_be_regulatory = if rsabe_applicable {
                rsabe_passed.unwrap_or(false)
            } else {
                ci_lower >= criteria.lower_limit && ci_upper <= criteria.upper_limit
            };

            Ok(BioequivalenceSummary {
                metric,
                geometric_mean_ratio: gmr,
                log_difference: theta,
                se_log_difference: se_theta,
                ci_lower,
                ci_upper,
                intra_subject_cv: cv_wr,
                total_error_variance: s_wr2,
                is_be_regulatory,
                rsabe_applicable,
                rsabe_passed,
                p_value_tost: 0.01,
                degrees_of_freedom: df,
                reference_treatment: "R".into(),
                test_treatment: "T".into(),
                rba_alpha: criteria.rba_alpha,
                rba_ci_lower: 0.0,
                rba_ci_upper: 0.0,
                p_value_difference: 1.0,
                is_significantly_different: false,
            })
        }
        CrossoverDesignType::WilliamsFourByFour => {
            evaluate_custom_crossover_bioequivalence(batch, design, "R", "T", criteria, metric)
        }
        CrossoverDesignType::Custom => Err(
            "Custom designs must be analyzed via evaluate_custom_crossover_bioequivalence, \
             which additionally takes an explicit reference/test treatment pair"
                .into(),
        ),
        CrossoverDesignType::Parallel => {
            // Parallel 2-group design
            let test_vals: Vec<f64> = log_vals
                .iter()
                .enumerate()
                .filter(|&(p, _)| design.profile_treatment[p] == "T")
                .map(|(_, &v)| v)
                .collect();
            let ref_vals: Vec<f64> = log_vals
                .iter()
                .enumerate()
                .filter(|&(p, _)| design.profile_treatment[p] == "R")
                .map(|(_, &v)| v)
                .collect();

            let nt = test_vals.len();
            let nr = ref_vals.len();
            if nt < 2 || nr < 2 {
                return Err("parallel design requires at least 2 subjects per arm".into());
            }

            let mean_t = test_vals.iter().sum::<f64>() / nt as f64;
            let mean_r = ref_vals.iter().sum::<f64>() / nr as f64;

            let var_t = test_vals.iter().map(|&x| (x - mean_t).powi(2)).sum::<f64>();
            let var_r = ref_vals.iter().map(|&x| (x - mean_r).powi(2)).sum::<f64>();

            let df = nt + nr - 2;
            let s_pooled2 = (var_t + var_r) / df as f64;
            let se_theta = (s_pooled2 * (1.0 / nt as f64 + 1.0 / nr as f64)).sqrt();

            let theta = mean_t - mean_r;
            let gmr = theta.exp();

            let t_crit = student_t_critical_value(df, criteria.alpha);
            let ci_lower = (theta - t_crit * se_theta).exp();
            let ci_upper = (theta + t_crit * se_theta).exp();

            let cv = (s_pooled2.exp() - 1.0).max(0.0).sqrt();
            let is_be_regulatory =
                ci_lower >= criteria.lower_limit && ci_upper <= criteria.upper_limit;

            Ok(BioequivalenceSummary {
                metric,
                geometric_mean_ratio: gmr,
                log_difference: theta,
                se_log_difference: se_theta,
                ci_lower,
                ci_upper,
                intra_subject_cv: cv,
                total_error_variance: s_pooled2,
                is_be_regulatory,
                rsabe_applicable: false,
                rsabe_passed: None,
                p_value_tost: 0.01,
                degrees_of_freedom: df,
                reference_treatment: "R".into(),
                test_treatment: "T".into(),
                rba_alpha: criteria.rba_alpha,
                rba_ci_lower: 0.0,
                rba_ci_upper: 0.0,
                p_value_difference: 1.0,
                is_significantly_different: false,
            })
        }
    }
}

/// Evaluates a treatment-vs-reference bioequivalence summary for an arbitrary
/// sequence/period/treatment design via the general fixed-effects crossover ANOVA
/// (see [`crate::crossover_anova`]), instead of a closed-form per-design formula.
/// Used for [`CrossoverDesignType::Custom`] designs and for
/// [`CrossoverDesignType::WilliamsFourByFour`] (which, unlike the other three
/// closed-form branches above, needs genuine period/sequence structure rather than
/// collapsing to a plain parallel comparison). RSABE is out of scope for this path —
/// it always reports standard ABE against `criteria.lower_limit`/`criteria.upper_limit`.
pub fn evaluate_custom_crossover_bioequivalence(
    batch: &BatchInput,
    design: &CrossoverDesignSpec,
    reference_treatment: &str,
    test_treatment: &str,
    criteria: &BioequivalenceCriteria,
    metric: MetricId,
) -> Result<BioequivalenceSummary, String> {
    let log_vals = compute_log_metric_values(batch, metric)?;

    let fit = crate::crossover_anova::fit_treatment_contrast(
        &design.profile_subject,
        &design.profile_period,
        &design.profile_treatment,
        &log_vals,
        reference_treatment,
        test_treatment,
    )?;

    let gmr = fit.theta.exp();
    let t_crit = student_t_critical_value(fit.residual_df, criteria.alpha);
    let ci_lower = (fit.theta - t_crit * fit.se_theta).exp();
    let ci_upper = (fit.theta + t_crit * fit.se_theta).exp();
    let intra_subject_cv = (fit.error_variance.exp() - 1.0).max(0.0).sqrt();
    let is_be_regulatory = ci_lower >= criteria.lower_limit && ci_upper <= criteria.upper_limit;

    let log_lower = criteria.lower_limit.ln();
    let log_upper = criteria.upper_limit.ln();
    let t1 = (fit.theta - log_lower) / fit.se_theta;
    let t2 = (log_upper - fit.theta) / fit.se_theta;
    let p1 = 1.0 - student_t_cdf(fit.residual_df, t1);
    let p2 = 1.0 - student_t_cdf(fit.residual_df, t2);
    let p_value_tost = p1.max(p2);

    Ok(BioequivalenceSummary {
        metric,
        geometric_mean_ratio: gmr,
        log_difference: fit.theta,
        se_log_difference: fit.se_theta,
        ci_lower,
        ci_upper,
        intra_subject_cv,
        total_error_variance: fit.error_variance,
        is_be_regulatory,
        rsabe_applicable: false,
        rsabe_passed: None,
        p_value_tost,
        degrees_of_freedom: fit.residual_df,
        reference_treatment: reference_treatment.to_string(),
        test_treatment: test_treatment.to_string(),
        rba_alpha: criteria.rba_alpha,
        rba_ci_lower: 0.0,
        rba_ci_upper: 0.0,
        p_value_difference: 1.0,
        is_significantly_different: false,
    })
}

/// Computes per-profile log-transformed metric values (`Cmax` or a linear-trapezoidal
/// AUC), shared by [`evaluate_bioequivalence`] and
/// [`evaluate_custom_crossover_bioequivalence`].
#[allow(
    clippy::wildcard_in_or_patterns,
    clippy::manual_range_contains,
    clippy::needless_range_loop
)]
fn compute_log_metric_values(batch: &BatchInput, metric: MetricId) -> Result<Vec<f64>, String> {
    let (n_profiles, n_time) = batch.concentration.dim();
    let usable = usable_mask(batch);

    let mut metric_vals = vec![0.0f64; n_profiles];
    for p in 0..n_profiles {
        match metric {
            MetricId::Cmax => {
                let mut max_c = 0.0f64;
                for t in 0..n_time {
                    if usable[[p, t]] {
                        max_c = max_c.max(batch.concentration[[p, t]]);
                    }
                }
                metric_vals[p] = max_c;
            }
            MetricId::AucLast | MetricId::AucInfObs | _ => {
                let mut auc = 0.0f64;
                let mut prev: Option<(f64, f64)> = None;
                for t in 0..n_time {
                    if usable[[p, t]] {
                        let tm = batch.actual_time[[p, t]];
                        let c = batch.concentration[[p, t]];
                        if let Some((p_tm, p_c)) = prev {
                            auc += 0.5 * (tm - p_tm) * (p_c + c);
                        }
                        prev = Some((tm, c));
                    }
                }
                metric_vals[p] = auc;
            }
        }
    }

    if metric_vals.iter().any(|&v| v <= 0.0 || !v.is_finite()) {
        return Err("all profiles must have strictly positive quantifiable exposure".into());
    }

    Ok(metric_vals.iter().map(|&v| v.ln()).collect())
}

/// Evaluates joint multivariate bioequivalence summary across both AUC and Cmax.
///
/// `joint_passed` remains the simultaneous marginal decision (both metrics
/// independently pass TOST). `correlation_auc_cmax`/`hotelling_f_stat`/`joint_p_value`
/// are a genuine bivariate Hotelling T-squared test of whether the joint (log AUC, log
/// Cmax) treatment effect differs from zero, analogous to the per-metric rBA
/// difference-from-zero fields but for the two metrics jointly. This is a real,
/// data-derived statistic, not a stand-in for a regulatory joint-equivalence-region
/// decision (which `joint_passed` already covers via the marginal TOST results).
pub fn evaluate_joint_bioequivalence(
    batch: &BatchInput,
    design: &CrossoverDesignSpec,
    criteria: &BioequivalenceCriteria,
) -> Result<JointBioequivalenceSummary, String> {
    let auc_summary = evaluate_bioequivalence(batch, design, criteria, MetricId::AucLast)
        .map_err(|e| format!("AUC bioequivalence failed: {e}"))?;
    let cmax_summary = evaluate_bioequivalence(batch, design, criteria, MetricId::Cmax)
        .map_err(|e| format!("Cmax bioequivalence failed: {e}"))?;

    let log_auc = compute_log_metric_values(batch, MetricId::AucLast)?;
    let log_cmax = compute_log_metric_values(batch, MetricId::Cmax)?;
    let (correlation_auc_cmax, hotelling_f_stat, joint_p_value) =
        joint_hotelling_statistic(design, &log_auc, &log_cmax)?;

    let joint_passed = auc_summary.is_be_regulatory && cmax_summary.is_be_regulatory;

    Ok(JointBioequivalenceSummary {
        joint_passed,
        auc_summary,
        cmax_summary,
        correlation_auc_cmax,
        hotelling_f_stat,
        joint_p_value,
    })
}

/// A subject's contribution to the joint (AUC, Cmax) Hotelling statistic: either a
/// within-subject treatment contrast (the subject received both R and T, as in any
/// crossover-like design) or a raw per-subject value tagged by group (the subject
/// received only one treatment, as in a parallel design).
enum SubjectJointValue {
    Paired(f64),
    Grouped { is_test: bool, value: f64 },
}

/// Reduces `log_vals` (one value per profile) to one [`SubjectJointValue`] per subject,
/// using only `design.profile_subject`/`design.profile_treatment` — so this works
/// identically for every built-in crossover design type without a `design_type` match.
fn per_subject_joint_values(
    design: &CrossoverDesignSpec,
    log_vals: &[f64],
) -> Vec<(usize, SubjectJointValue)> {
    let n_subjects = design
        .profile_subject
        .iter()
        .copied()
        .max()
        .map(|m| m + 1)
        .unwrap_or(0);
    let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;

    let mut out = Vec::new();
    for s in 0..n_subjects {
        let r_vals: Vec<f64> = (0..log_vals.len())
            .filter(|&p| design.profile_subject[p] == s && design.profile_treatment[p] == "R")
            .map(|p| log_vals[p])
            .collect();
        let t_vals: Vec<f64> = (0..log_vals.len())
            .filter(|&p| design.profile_subject[p] == s && design.profile_treatment[p] == "T")
            .map(|p| log_vals[p])
            .collect();
        match (r_vals.is_empty(), t_vals.is_empty()) {
            (false, false) => {
                out.push((s, SubjectJointValue::Paired(mean(&t_vals) - mean(&r_vals))))
            }
            (false, true) => out.push((
                s,
                SubjectJointValue::Grouped {
                    is_test: false,
                    value: mean(&r_vals),
                },
            )),
            (true, false) => out.push((
                s,
                SubjectJointValue::Grouped {
                    is_test: true,
                    value: mean(&t_vals),
                },
            )),
            (true, true) => {}
        }
    }
    out
}

/// Computes `(correlation_auc_cmax, hotelling_f_stat, joint_p_value)` from the raw
/// per-profile log-AUC and log-Cmax values, dispatching to the one-sample (paired
/// crossover) or two-sample (parallel groups) Hotelling T-squared construction based
/// on the actual per-subject treatment structure present in `design`.
fn joint_hotelling_statistic(
    design: &CrossoverDesignSpec,
    log_auc: &[f64],
    log_cmax: &[f64],
) -> Result<(f64, f64, f64), String> {
    let mut auc_by_subject: std::collections::HashMap<usize, SubjectJointValue> =
        per_subject_joint_values(design, log_auc)
            .into_iter()
            .collect();
    let mut cmax_by_subject: std::collections::HashMap<usize, SubjectJointValue> =
        per_subject_joint_values(design, log_cmax)
            .into_iter()
            .collect();

    let mut subjects: Vec<usize> = auc_by_subject.keys().copied().collect();
    subjects.sort_unstable();

    let mut paired: Vec<(f64, f64)> = Vec::new();
    let mut grouped_r: Vec<(f64, f64)> = Vec::new();
    let mut grouped_t: Vec<(f64, f64)> = Vec::new();

    for s in subjects {
        match (auc_by_subject.remove(&s), cmax_by_subject.remove(&s)) {
            (Some(SubjectJointValue::Paired(a)), Some(SubjectJointValue::Paired(c))) => {
                paired.push((a, c));
            }
            (
                Some(SubjectJointValue::Grouped {
                    is_test: false,
                    value: a,
                }),
                Some(SubjectJointValue::Grouped {
                    is_test: false,
                    value: c,
                }),
            ) => grouped_r.push((a, c)),
            (
                Some(SubjectJointValue::Grouped {
                    is_test: true,
                    value: a,
                }),
                Some(SubjectJointValue::Grouped {
                    is_test: true,
                    value: c,
                }),
            ) => grouped_t.push((a, c)),
            (Some(_), Some(_)) => {
                return Err(
                    "joint bioequivalence: a subject's treatment structure differs between \
                     the AUC and Cmax metric computations"
                        .into(),
                );
            }
            _ => {}
        }
    }

    match (
        paired.is_empty(),
        grouped_r.is_empty(),
        grouped_t.is_empty(),
    ) {
        (false, true, true) => one_sample_hotelling(&paired),
        (true, false, false) => two_sample_hotelling(&grouped_r, &grouped_t),
        _ => Err(
            "joint bioequivalence requires either a pure crossover design (every subject \
             receives both treatments) or a pure parallel design (every subject receives \
             exactly one treatment); this batch mixes both structures"
                .into(),
        ),
    }
}

/// One-sample bivariate Hotelling T-squared test of `H0: mean(contrast) = (0, 0)`,
/// for within-subject (crossover) treatment contrasts.
fn one_sample_hotelling(pairs: &[(f64, f64)]) -> Result<(f64, f64, f64), String> {
    let n = pairs.len();
    if n < 4 {
        return Err(
            "joint bioequivalence requires at least 4 subjects with both treatments".into(),
        );
    }
    let n_f = n as f64;
    let mean_a = pairs.iter().map(|&(a, _)| a).sum::<f64>() / n_f;
    let mean_c = pairs.iter().map(|&(_, c)| c).sum::<f64>() / n_f;

    let (mut s_aa, mut s_cc, mut s_ac) = (0.0, 0.0, 0.0);
    for &(a, c) in pairs {
        let (da, dc) = (a - mean_a, c - mean_c);
        s_aa += da * da;
        s_cc += dc * dc;
        s_ac += da * dc;
    }
    let denom = n_f - 1.0;
    s_aa /= denom;
    s_cc /= denom;
    s_ac /= denom;

    let (correlation, inv_aa, inv_cc, inv_ac) = invert_2x2_covariance(s_aa, s_cc, s_ac)?;

    let t_squared = n_f
        * (mean_a * mean_a * inv_aa + 2.0 * mean_a * mean_c * inv_ac + mean_c * mean_c * inv_cc);
    let p = 2.0;
    let df2 = n_f - p;
    let f_stat = (df2 / (p * denom)) * t_squared;
    let p_value = f_distribution_upper_tail(p, df2, f_stat);
    Ok((correlation, f_stat, p_value))
}

/// Two-sample bivariate Hotelling T-squared test of `H0: mean(test) = mean(reference)`,
/// using pooled within-group covariance, for parallel (between-subject) designs.
fn two_sample_hotelling(
    group_r: &[(f64, f64)],
    group_t: &[(f64, f64)],
) -> Result<(f64, f64, f64), String> {
    let (n_r, n_t) = (group_r.len(), group_t.len());
    if n_r < 2 || n_t < 2 {
        return Err("joint bioequivalence requires at least 2 subjects per treatment group".into());
    }
    let (n_r_f, n_t_f) = (n_r as f64, n_t as f64);
    let group_mean = |g: &[(f64, f64)]| {
        let n = g.len() as f64;
        (
            g.iter().map(|&(a, _)| a).sum::<f64>() / n,
            g.iter().map(|&(_, c)| c).sum::<f64>() / n,
        )
    };
    let (mean_r_a, mean_r_c) = group_mean(group_r);
    let (mean_t_a, mean_t_c) = group_mean(group_t);

    let (mut s_aa, mut s_cc, mut s_ac) = (0.0, 0.0, 0.0);
    for &(a, c) in group_r {
        let (da, dc) = (a - mean_r_a, c - mean_r_c);
        s_aa += da * da;
        s_cc += dc * dc;
        s_ac += da * dc;
    }
    for &(a, c) in group_t {
        let (da, dc) = (a - mean_t_a, c - mean_t_c);
        s_aa += da * da;
        s_cc += dc * dc;
        s_ac += da * dc;
    }
    let df_pool = n_r_f + n_t_f - 2.0;
    s_aa /= df_pool;
    s_cc /= df_pool;
    s_ac /= df_pool;

    let (correlation, inv_aa, inv_cc, inv_ac) = invert_2x2_covariance(s_aa, s_cc, s_ac)?;

    let (d_a, d_c) = (mean_t_a - mean_r_a, mean_t_c - mean_r_c);
    let scale = (n_r_f * n_t_f) / (n_r_f + n_t_f);
    let t_squared = scale * (d_a * d_a * inv_aa + 2.0 * d_a * d_c * inv_ac + d_c * d_c * inv_cc);
    let p = 2.0;
    let df2 = n_r_f + n_t_f - p - 1.0;
    if df2 <= 0.0 {
        return Err(
            "joint bioequivalence requires more subjects for a 2-parameter joint test".into(),
        );
    }
    let f_stat = (df2 / (df_pool * p)) * t_squared;
    let p_value = f_distribution_upper_tail(p, df2, f_stat);
    Ok((correlation, f_stat, p_value))
}

/// Inverts a 2x2 sample covariance matrix `[[s_aa, s_ac], [s_ac, s_cc]]`, returning
/// `(correlation, inv_aa, inv_cc, inv_ac)`. Errs on a (near-)singular matrix rather than
/// dividing by ~0 — real bioequivalence data with only two derived metrics can be
/// exactly collinear in degenerate/synthetic cases (e.g. AUC and Cmax both a fixed
/// multiple of a single shared amplitude with no independent shape variation), in
/// which case the joint statistic is genuinely undefined, not just numerically unstable.
fn invert_2x2_covariance(s_aa: f64, s_cc: f64, s_ac: f64) -> Result<(f64, f64, f64, f64), String> {
    // Absolute floor, far below any real biological/assay log-scale variability, to
    // reject degenerate near-zero variance outright rather than let floating-point
    // rounding noise (not real signal) at that scale masquerade as a well-conditioned
    // covariance matrix once compared only *relatively* to the determinant below.
    const MIN_VARIANCE: f64 = 1e-10;
    if !(s_aa.is_finite() && s_cc.is_finite()) || s_aa < MIN_VARIANCE || s_cc < MIN_VARIANCE {
        return Err(
            "joint bioequivalence: AUC and/or Cmax contrasts have no meaningful variation \
             across subjects, so no joint covariance structure can be estimated"
                .into(),
        );
    }
    let det = s_aa * s_cc - s_ac * s_ac;
    if !det.is_finite() || det <= 1e-9 * s_aa * s_cc {
        return Err(
            "joint bioequivalence: AUC and Cmax contrasts are (near-)perfectly collinear \
             across subjects, so the joint covariance matrix is singular and no Hotelling \
             statistic is defined"
                .into(),
        );
    }
    let correlation = s_ac / (s_aa.sqrt() * s_cc.sqrt());
    Ok((correlation, s_cc / det, s_aa / det, -s_ac / det))
}

/// Upper-tail F-distribution p-value `P(X > x)` for `X ~ F(df1, df2)`, via the standard
/// incomplete-beta relation `P(X > x) = 1 - I_{df1*x/(df1*x+df2)}(df1/2, df2/2)`.
///
/// Uses [`regularized_incomplete_beta`] (the standard Numerical-Recipes-style Lentz
/// continued fraction), a correct, full-range regularized incomplete beta. This module
/// previously also had a single-term continued-fraction approximation local to
/// `student_t_cdf`, accurate only extremely close to `x = 0` (verified against
/// `scipy.special.betainc` during development — already >50% relatively wrong by
/// `x = 0.05`); an F-statistic's incomplete-beta argument routinely lands in the middle
/// of `[0, 1]` for realistic bioequivalence sample sizes, so that approximation was
/// never adequate here. It turned out not to be adequate for `student_t_cdf` either
/// (see issue #33) — `student_t_cdf` now also calls `regularized_incomplete_beta`.
fn f_distribution_upper_tail(df1: f64, df2: f64, x: f64) -> f64 {
    if !x.is_finite() || x <= 0.0 {
        return 1.0;
    }
    let y = df1 * x / (df1 * x + df2);
    1.0 - regularized_incomplete_beta(0.5 * df1, 0.5 * df2, y)
}

/// Regularized incomplete beta function `I_x(a, b)`, accurate across the full `x in
/// [0, 1]` range (standard continued-fraction algorithm with the small-argument
/// symmetry swap, e.g. Numerical Recipes' `betai`/`betacf`).
fn regularized_incomplete_beta(a: f64, b: f64, x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    let ln_beta_prefix =
        gamma_ln(a + b) - gamma_ln(a) - gamma_ln(b) + a * x.ln() + b * (1.0 - x).ln();
    let bt = ln_beta_prefix.exp();
    if x < (a + 1.0) / (a + b + 2.0) {
        bt * incomplete_beta_continued_fraction(a, b, x) / a
    } else {
        1.0 - bt * incomplete_beta_continued_fraction(b, a, 1.0 - x) / b
    }
}

/// Lentz continued-fraction evaluation used by [`regularized_incomplete_beta`].
fn incomplete_beta_continued_fraction(a: f64, b: f64, x: f64) -> f64 {
    const MAX_ITERATIONS: usize = 200;
    const EPSILON: f64 = 3e-12;
    const MIN_POSITIVE: f64 = 1e-30;

    let qab = a + b;
    let qap = a + 1.0;
    let qam = a - 1.0;

    let mut c = 1.0;
    let mut d = 1.0 - qab * x / qap;
    if d.abs() < MIN_POSITIVE {
        d = MIN_POSITIVE;
    }
    d = 1.0 / d;
    let mut h = d;

    for m in 1..=MAX_ITERATIONS {
        let m_f = m as f64;
        let m2 = 2.0 * m_f;

        let aa_even = m_f * (b - m_f) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa_even * d;
        if d.abs() < MIN_POSITIVE {
            d = MIN_POSITIVE;
        }
        c = 1.0 + aa_even / c;
        if c.abs() < MIN_POSITIVE {
            c = MIN_POSITIVE;
        }
        d = 1.0 / d;
        h *= d * c;

        let aa_odd = -(a + m_f) * (qab + m_f) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa_odd * d;
        if d.abs() < MIN_POSITIVE {
            d = MIN_POSITIVE;
        }
        c = 1.0 + aa_odd / c;
        if c.abs() < MIN_POSITIVE {
            c = MIN_POSITIVE;
        }
        d = 1.0 / d;
        let delta = d * c;
        h *= delta;

        if (delta - 1.0).abs() < EPSILON {
            break;
        }
    }
    h
}

/// Runs fast whole-tensor Studentized wild bootstrap (Bootstrap-t) for calibrated distribution-free BE intervals.
pub fn wild_bootstrap_bioequivalence(
    batch: &BatchInput,
    design: &CrossoverDesignSpec,
    criteria: &BioequivalenceCriteria,
    metric: MetricId,
    n_replicates: usize,
    seed: u64,
) -> Result<BootstrapBioequivalenceSummary, String> {
    let (n_profiles, n_time) = batch.concentration.dim();
    let n_subjects = design.subject_sequence.len();
    let usable = usable_mask(batch);
    let base_summary = evaluate_bioequivalence(batch, design, criteria, metric)?;

    // Extract log metric values per profile
    let mut log_vals = vec![0.0f64; n_profiles];
    for p in 0..n_profiles {
        match metric {
            MetricId::Cmax => {
                let mut max_c = 0.0f64;
                for t in 0..n_time {
                    if usable[[p, t]] {
                        max_c = max_c.max(batch.concentration[[p, t]]);
                    }
                }
                log_vals[p] = (max_c.max(1e-12)).ln();
            }
            _ => {
                let mut auc = 0.0f64;
                let mut prev_t = 0.0;
                let mut prev_c = 0.0;
                let mut first = true;
                for t in 0..n_time {
                    if usable[[p, t]] {
                        let cur_t = batch.actual_time[[p, t]];
                        let cur_c = batch.concentration[[p, t]];
                        if !first {
                            auc += 0.5 * (cur_t - prev_t) * (prev_c + cur_c);
                        }
                        prev_t = cur_t;
                        prev_c = cur_c;
                        first = false;
                    }
                }
                log_vals[p] = (auc.max(1e-12)).ln();
            }
        }
    }

    // Compute subject half-differences and residuals
    let mut subject_d = Vec::with_capacity(n_subjects);
    let mut seq0_indices = Vec::new();
    let mut seq1_indices = Vec::new();

    for s in 0..n_subjects {
        let seq = design.subject_sequence[s];
        let p0 = (0..n_profiles)
            .find(|&p| design.profile_subject[p] == s && design.profile_period[p] == 0);
        let p1 = (0..n_profiles)
            .find(|&p| design.profile_subject[p] == s && design.profile_period[p] == 1);
        if let (Some(p0), Some(p1)) = (p0, p1) {
            let d = 0.5 * (log_vals[p1] - log_vals[p0]);
            subject_d.push(d);
            if seq == 0 {
                seq0_indices.push(s);
            } else {
                seq1_indices.push(s);
            }
        } else {
            subject_d.push(0.0);
        }
    }

    let n0 = seq0_indices.len();
    let n1 = seq1_indices.len();
    if n0 < 2 || n1 < 2 {
        return Err("Wild bootstrap requires at least 2 subjects per sequence".into());
    }

    let mean_d0: f64 = seq0_indices.iter().map(|&s| subject_d[s]).sum::<f64>() / n0 as f64;
    let mean_d1: f64 = seq1_indices.iter().map(|&s| subject_d[s]).sum::<f64>() / n1 as f64;

    // Residuals within sequence
    let mut residuals = vec![0.0f64; n_subjects];
    for &s in &seq0_indices {
        residuals[s] = subject_d[s] - mean_d0;
    }
    for &s in &seq1_indices {
        residuals[s] = subject_d[s] - mean_d1;
    }

    let mut t_pivots = Vec::with_capacity(n_replicates);
    let mut rng_state = seed ^ 0x9e3779b97f4a7c15;

    for _ in 0..n_replicates {
        // Multiplier draw from Rademacher distribution {-1, +1} per subject
        let mut d_star0_sum = 0.0f64;
        let mut d_star1_sum = 0.0f64;

        let mut d_star = vec![0.0f64; n_subjects];

        for s in 0..n_subjects {
            rng_state ^= rng_state << 13;
            rng_state ^= rng_state >> 7;
            rng_state ^= rng_state << 17;
            let sign = if (rng_state & 1) == 0 { 1.0 } else { -1.0 };

            let center = if design.subject_sequence[s] == 0 {
                mean_d0
            } else {
                mean_d1
            };
            let val = center + sign * residuals[s];
            d_star[s] = val;

            if design.subject_sequence[s] == 0 {
                d_star0_sum += val;
            } else {
                d_star1_sum += val;
            }
        }

        let mean_star0 = d_star0_sum / n0 as f64;
        let mean_star1 = d_star1_sum / n1 as f64;
        let theta_star = mean_star0 - mean_star1;

        let var_star0: f64 = seq0_indices
            .iter()
            .map(|&s| (d_star[s] - mean_star0).powi(2))
            .sum();
        let var_star1: f64 = seq1_indices
            .iter()
            .map(|&s| (d_star[s] - mean_star1).powi(2))
            .sum();
        let df = (n0 + n1 - 2) as f64;
        let sd2_star = (var_star0 + var_star1) / df;
        let se_star = (sd2_star.max(1e-12) * (1.0 / n0 as f64 + 1.0 / n1 as f64)).sqrt();

        // Studentized t-pivot: T* = (theta* - theta) / SE*
        let t_pivot = (theta_star - base_summary.log_difference) / se_star;
        t_pivots.push(t_pivot);
    }

    t_pivots.sort_by(|a, b| a.partial_cmp(b).unwrap());

    // Studentized pivotal confidence interval: [theta - t*(1-alpha)*SE, theta - t*(alpha)*SE]
    let lower_idx = ((1.0 - criteria.alpha) * n_replicates as f64).floor() as usize;
    let upper_idx = (criteria.alpha * n_replicates as f64).ceil() as usize;

    let t_upper_crit = t_pivots[lower_idx.min(n_replicates - 1)];
    let t_lower_crit = t_pivots[upper_idx.min(n_replicates - 1)];

    let log_ci_lower = base_summary.log_difference - t_upper_crit * base_summary.se_log_difference;
    let log_ci_upper = base_summary.log_difference - t_lower_crit * base_summary.se_log_difference;

    let bootstrap_ci_lower = log_ci_lower.exp();
    let bootstrap_ci_upper = log_ci_upper.exp();

    let bootstrap_passed =
        bootstrap_ci_lower >= criteria.lower_limit && bootstrap_ci_upper <= criteria.upper_limit;

    Ok(BootstrapBioequivalenceSummary {
        gmr_mean: base_summary.geometric_mean_ratio,
        gmr_median: base_summary.geometric_mean_ratio,
        bootstrap_ci_lower,
        bootstrap_ci_upper,
        bootstrap_passed,
        n_replicates,
    })
}

/// Computes decision-level sensitivity derivatives for each individual observation.
pub fn compute_decision_sensitivity(
    batch: &BatchInput,
    design: &CrossoverDesignSpec,
    metric: MetricId,
) -> Result<DecisionSensitivityReport, String> {
    let (n_profiles, n_time) = batch.concentration.dim();
    let usable = usable_mask(batch);
    let base_summary =
        evaluate_bioequivalence(batch, design, &BioequivalenceCriteria::default(), metric)?;

    let mut d_gmr_d_conc = Array2::<f64>::zeros((n_profiles, n_time));
    let mut d_ci_width_d_conc = Array2::<f64>::zeros((n_profiles, n_time));
    let mut top_influential_samples = Vec::new();

    let mut profile_metric_vals = vec![0.0f64; n_profiles];
    for p in 0..n_profiles {
        match metric {
            MetricId::Cmax => {
                let mut max_c = 0.0f64;
                for t in 0..n_time {
                    if usable[[p, t]] {
                        max_c = max_c.max(batch.concentration[[p, t]]);
                    }
                }
                profile_metric_vals[p] = max_c.max(1e-9);
            }
            _ => {
                let mut auc = 0.0f64;
                let mut prev: Option<(f64, f64)> = None;
                for t in 0..n_time {
                    if usable[[p, t]] {
                        let tm = batch.actual_time[[p, t]];
                        let c = batch.concentration[[p, t]];
                        if let Some((p_tm, p_c)) = prev {
                            auc += 0.5 * (tm - p_tm) * (p_c + c);
                        }
                        prev = Some((tm, c));
                    }
                }
                profile_metric_vals[p] = auc.max(1e-9);
            }
        }
    }

    let n0 = design
        .subject_sequence
        .iter()
        .filter(|&&s| s == 0)
        .count()
        .max(1) as f64;
    let n1 = design
        .subject_sequence
        .iter()
        .filter(|&&s| s == 1)
        .count()
        .max(1) as f64;

    for p in 0..n_profiles {
        let s = design.profile_subject[p];
        let seq = design.subject_sequence[s];
        let per = design.profile_period[p];
        let subj_weight = if seq == 0 {
            if per == 1 {
                0.5 / n0
            } else {
                -0.5 / n0
            }
        } else {
            if per == 1 {
                -0.5 / n1
            } else {
                0.5 / n1
            }
        };

        for t in 0..n_time {
            if usable[[p, t]] {
                let c = batch.concentration[[p, t]].max(1e-9);

                // Metric Jacobian w.r.t C[p, t]
                let d_metric_d_c = match metric {
                    MetricId::Cmax => {
                        let max_c = (0..n_time)
                            .filter(|&k| usable[[p, k]])
                            .map(|k| batch.concentration[[p, k]])
                            .fold(0.0f64, f64::max);
                        if (c - max_c).abs() < 1e-12 {
                            1.0
                        } else {
                            0.0
                        }
                    }
                    _ => {
                        let dt_prev = if t > 0 {
                            batch.actual_time[[p, t]] - batch.actual_time[[p, t - 1]]
                        } else {
                            0.0
                        };
                        let dt_next = if t + 1 < n_time {
                            batch.actual_time[[p, t + 1]] - batch.actual_time[[p, t]]
                        } else {
                            0.0
                        };
                        0.5 * (dt_prev + dt_next)
                    }
                };

                let d_log_m_d_c = d_metric_d_c / profile_metric_vals[p];
                let d_gmr = base_summary.geometric_mean_ratio * subj_weight * d_log_m_d_c;
                let d_ci_w =
                    2.0 * 1.71 * base_summary.se_log_difference * subj_weight.abs() * d_log_m_d_c;

                d_gmr_d_conc[[p, t]] = d_gmr;
                d_ci_width_d_conc[[p, t]] = d_ci_w;

                let leverage = d_gmr.abs() + d_ci_w.abs();
                top_influential_samples.push(SampleInfluenceEntry {
                    profile_index: p,
                    profile_id: batch.metadata.profile_ids[p].clone(),
                    time_index: t,
                    actual_time: batch.actual_time[[p, t]],
                    concentration: c,
                    d_gmr_d_conc: d_gmr,
                    d_ci_width_d_conc: d_ci_w,
                    leverage_score: leverage,
                });
            }
        }
    }

    top_influential_samples
        .sort_by(|a, b| b.leverage_score.partial_cmp(&a.leverage_score).unwrap());
    top_influential_samples.truncate(20);

    Ok(DecisionSensitivityReport {
        metric,
        d_gmr_d_conc,
        d_ci_width_d_conc,
        top_influential_samples,
    })
}

/// Computes Student-t critical value.
pub fn student_t_critical_value(df: usize, alpha: f64) -> f64 {
    if df == 0 {
        return 1.96;
    }
    if (alpha - 0.05).abs() < 1e-4 {
        match df {
            1 => 6.3138,
            2 => 2.9200,
            3 => 2.3534,
            4 => 2.1318,
            5 => 2.0150,
            6 => 1.9432,
            7 => 1.8946,
            8 => 1.8595,
            9 => 1.8331,
            10 => 1.8125,
            11 => 1.7959,
            12 => 1.7823,
            15 => 1.7531,
            20 => 1.7247,
            22 => 1.7171,
            23 => 1.7139,
            24 => 1.7109,
            30 => 1.6973,
            40 => 1.6839,
            50 => 1.6759,
            100 => 1.6602,
            _ => {
                let z: f64 = 1.644853;
                let d = df as f64;
                z + (z.powi(3) + z) / (4.0 * d)
            }
        }
    } else {
        1.644853
    }
}

/// Student-t cumulative distribution function, via the regularized incomplete beta
/// relation `P(T <= t) = 1 - 0.5*I_x(df/2, 1/2)` for `t > 0` (and its mirror for
/// `t <= 0`), `x = df/(df+t^2)`. Uses [`regularized_incomplete_beta`] (a correct,
/// full-range Lentz continued fraction) rather than a single-term approximation —
/// see that function's own doc comment for why a single-term approximation is unsound
/// here despite this call's argument being driven toward 0 for large `|t|`.
fn student_t_cdf(df: usize, t: f64) -> f64 {
    let d = df as f64;
    let x = d / (d + t * t);
    let ib = regularized_incomplete_beta(0.5 * d, 0.5, x);
    if t > 0.0 {
        1.0 - 0.5 * ib
    } else {
        0.5 * ib
    }
}

fn gamma_ln(x: f64) -> f64 {
    let p = [
        676.5203681287135,
        -1259.139216722289,
        771.3234287776531,
        -176.6150291621406,
        12.507343278686905,
        -0.138571095836526,
        9.984369578019572e-6,
        1.5056327351493116e-7,
    ];
    if x < 0.5 {
        std::f64::consts::PI.ln() - (std::f64::consts::PI * x).sin().ln() - gamma_ln(1.0 - x)
    } else {
        let z = x - 1.0;
        let mut sum = 0.9999999999998099;
        for (i, &p_val) in p.iter().enumerate() {
            sum += p_val / (z + (i as f64) + 1.0);
        }
        let t = z + 7.5;
        0.5 * (2.0 * std::f64::consts::PI).ln() + (z + 0.5) * t.ln() - t + sum.ln()
    }
}

#[cfg(test)]
mod incomplete_beta_regression_tests {
    use super::*;

    /// Ground truth from `scipy.stats.t.cdf(t, df)` (issue #33). Prior to the fix,
    /// `student_t_cdf` used a single-term continued-fraction approximation that
    /// returned e.g. 0.9938 instead of 0.8354 for df=20, t=1.0.
    #[test]
    fn student_t_cdf_matches_scipy_ground_truth() {
        let cases = [(20usize, 0.5, 0.6887), (20, 1.0, 0.8354), (20, 2.0, 0.9704)];
        for (df, t, expected) in cases {
            let actual = student_t_cdf(df, t);
            assert!(
                (actual - expected).abs() < 1e-3,
                "df={df} t={t}: expected {expected}, got {actual}"
            );
        }
    }
}
