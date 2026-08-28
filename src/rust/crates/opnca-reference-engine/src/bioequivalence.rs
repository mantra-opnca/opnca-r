//! Profile-wise reference engine implementation for Bioequivalence (BE) assessments.
//!
//! Evaluates classical 2x2, 2x4, and parallel crossover ANOVA models using
//! explicit profile-wise calculations for differential testing against the tensor engine.

use opnca_types::{
    BatchInput, BioequivalenceCriteria, BioequivalenceSummary, CrossoverDesignSpec,
    CrossoverDesignType, MetricId,
};

/// Profile-wise reference implementation of bioequivalence evaluation.
#[allow(
    clippy::wildcard_in_or_patterns,
    clippy::manual_range_contains,
    clippy::needless_range_loop
)]
pub fn evaluate_bioequivalence_reference(
    batch: &BatchInput,
    design: &CrossoverDesignSpec,
    criteria: &BioequivalenceCriteria,
    metric: MetricId,
) -> Result<BioequivalenceSummary, String> {
    let n_profiles = batch.concentration.dim().0;
    let log_vals = compute_log_metric_values_reference(batch, metric)?;

    match design.design_type {
        CrossoverDesignType::TwoByTwo => {
            let n_subjects = design.subject_sequence.len();
            let mut seq0_diffs = Vec::new();
            let mut seq1_diffs = Vec::new();

            for s in 0..n_subjects {
                let seq = design.subject_sequence[s];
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
            let s_d2 = (var0 + var1) / df as f64;
            let s_w2 = 2.0 * s_d2;
            let se_theta = (s_d2 * (1.0 / n0 as f64 + 1.0 / n1 as f64)).sqrt();

            let theta = mean0 - mean1;
            let gmr = theta.exp();

            let t_crit = student_t_critical_reference(df, criteria.alpha);
            let ci_lower = (theta - t_crit * se_theta).exp();
            let ci_upper = (theta + t_crit * se_theta).exp();

            let intra_subject_cv = (s_w2.exp() - 1.0).max(0.0).sqrt();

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
        CrossoverDesignType::ReplicatedTwoByFour => {
            let n_subjects = design.subject_sequence.len();
            let mut ref_sq_diffs = Vec::new();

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
            }

            let s_wr2 = if !ref_sq_diffs.is_empty() {
                ref_sq_diffs.iter().sum::<f64>() / (2.0 * ref_sq_diffs.len() as f64)
            } else {
                0.04
            };
            let s_wr = s_wr2.sqrt();
            let cv_wr = (s_wr2.exp() - 1.0).max(0.0).sqrt();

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

            let t_crit = student_t_critical_reference(df, criteria.alpha);
            let ci_lower = (theta - t_crit * se_theta).exp();
            let ci_upper = (theta + t_crit * se_theta).exp();

            let rsabe_applicable = cv_wr > 0.30;
            let rsabe_passed = if rsabe_applicable {
                let k = 0.89257;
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
            evaluate_custom_crossover_bioequivalence_reference(
                batch, design, "R", "T", criteria, metric,
            )
        }
        CrossoverDesignType::Custom => Err("Custom designs must be analyzed via \
             evaluate_custom_crossover_bioequivalence_reference, which additionally takes an \
             explicit reference/test treatment pair"
            .into()),
        CrossoverDesignType::Parallel => {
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

            let t_crit = student_t_critical_reference(df, criteria.alpha);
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
/// sequence/period/treatment design via the general fixed-effects crossover ANOVA (see
/// [`crate::crossover_anova`]), independently mirroring
/// `opnca_tensor_engine::bioequivalence::evaluate_custom_crossover_bioequivalence`.
/// Used for [`CrossoverDesignType::Custom`] designs and for
/// [`CrossoverDesignType::WilliamsFourByFour`]. RSABE is out of scope for this path.
pub fn evaluate_custom_crossover_bioequivalence_reference(
    batch: &BatchInput,
    design: &CrossoverDesignSpec,
    reference_treatment: &str,
    test_treatment: &str,
    criteria: &BioequivalenceCriteria,
    metric: MetricId,
) -> Result<BioequivalenceSummary, String> {
    let log_vals = compute_log_metric_values_reference(batch, metric)?;

    let fit = crate::crossover_anova::fit_treatment_contrast_reference(
        &design.profile_subject,
        &design.profile_period,
        &design.profile_treatment,
        &log_vals,
        reference_treatment,
        test_treatment,
    )?;

    let gmr = fit.theta.exp();
    let t_crit = student_t_critical_reference(fit.residual_df, criteria.alpha);
    let ci_lower = (fit.theta - t_crit * fit.se_theta).exp();
    let ci_upper = (fit.theta + t_crit * fit.se_theta).exp();
    let intra_subject_cv = (fit.error_variance.exp() - 1.0).max(0.0).sqrt();
    let is_be_regulatory = ci_lower >= criteria.lower_limit && ci_upper <= criteria.upper_limit;

    let log_lower = criteria.lower_limit.ln();
    let log_upper = criteria.upper_limit.ln();
    let t1 = (fit.theta - log_lower) / fit.se_theta;
    let t2 = (log_upper - fit.theta) / fit.se_theta;
    let p1 = 1.0 - student_t_cdf_reference(fit.residual_df, t1);
    let p2 = 1.0 - student_t_cdf_reference(fit.residual_df, t2);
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

/// Computes per-profile log-transformed metric values, independently mirroring the
/// tensor engine's own `compute_log_metric_values`, using this crate's own inline
/// per-cell usability check rather than a shared mask helper.
#[allow(
    clippy::wildcard_in_or_patterns,
    clippy::manual_range_contains,
    clippy::needless_range_loop
)]
fn compute_log_metric_values_reference(
    batch: &BatchInput,
    metric: MetricId,
) -> Result<Vec<f64>, String> {
    let (n_profiles, n_time) = batch.concentration.dim();

    let mut metric_vals = vec![0.0f64; n_profiles];
    for p in 0..n_profiles {
        match metric {
            MetricId::Cmax => {
                let mut max_c = 0.0f64;
                for t in 0..n_time {
                    let usable = batch.observed[[p, t]]
                        && !batch.structural[[p, t]]
                        && !batch.blq[[p, t]]
                        && !batch.missing[[p, t]]
                        && !batch.excluded[[p, t]];
                    if usable {
                        max_c = max_c.max(batch.concentration[[p, t]]);
                    }
                }
                metric_vals[p] = max_c;
            }
            MetricId::AucLast | MetricId::AucInfObs | _ => {
                let mut auc = 0.0f64;
                let mut prev: Option<(f64, f64)> = None;
                for t in 0..n_time {
                    let usable = batch.observed[[p, t]]
                        && !batch.structural[[p, t]]
                        && !batch.blq[[p, t]]
                        && !batch.missing[[p, t]]
                        && !batch.excluded[[p, t]];
                    if usable {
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

fn student_t_critical_reference(df: usize, alpha: f64) -> f64 {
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

/// Student-t CDF via the regularized incomplete beta function, independently written
/// from the near-identical helper already private in
/// `opnca_tensor_engine::bioequivalence` (used there only for the `TwoByTwo` branch's
/// TOST p-value; needed here for the new general-design branch's real p-value, in place
/// of the other reference-engine branches' longstanding `p_value_tost: 0.01` stub).
fn student_t_cdf_reference(df: usize, t: f64) -> f64 {
    let d = df as f64;
    let x = d / (d + t * t);
    let regularized = incomplete_beta_reference(0.5 * d, 0.5, x);
    if t > 0.0 {
        1.0 - 0.5 * regularized
    } else {
        0.5 * regularized
    }
}

/// Regularized incomplete beta function `I_x(a, b)`, via a standard, full-range Lentz
/// continued fraction (with the small-argument symmetry swap).
///
/// A prior version of this function was a single continued-fraction term, accurate
/// only extremely close to `x = 0` — wrong by >50% (relative) by `x = 0.05` when
/// checked against `scipy.special.betainc` (issue #33), which silently corrupted
/// `student_t_cdf_reference` (and therefore this engine's `p_value_tost`) for ordinary
/// (small-to-moderate `|t|`) test statistics.
fn incomplete_beta_reference(a: f64, b: f64, x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    let ln_beta_prefix = gamma_ln_reference(a + b) - gamma_ln_reference(a) - gamma_ln_reference(b)
        + a * x.ln()
        + b * (1.0 - x).ln();
    let bt = ln_beta_prefix.exp();
    if x < (a + 1.0) / (a + b + 2.0) {
        bt * incomplete_beta_continued_fraction_reference(a, b, x) / a
    } else {
        1.0 - bt * incomplete_beta_continued_fraction_reference(b, a, 1.0 - x) / b
    }
}

/// Lentz continued-fraction evaluation used by [`incomplete_beta_reference`].
fn incomplete_beta_continued_fraction_reference(a: f64, b: f64, x: f64) -> f64 {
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

fn gamma_ln_reference(x: f64) -> f64 {
    let coefficients = [
        676.520_368_128_713_5,
        -1_259.139_216_722_289,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_836_526,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    if x < 0.5 {
        std::f64::consts::PI.ln()
            - (std::f64::consts::PI * x).sin().ln()
            - gamma_ln_reference(1.0 - x)
    } else {
        let z = x - 1.0;
        let mut sum = 0.999_999_999_999_809_9;
        for (i, &c) in coefficients.iter().enumerate() {
            sum += c / (z + (i as f64) + 1.0);
        }
        let t = z + 7.5;
        0.5 * (2.0 * std::f64::consts::PI).ln() + (z + 0.5) * t.ln() - t + sum.ln()
    }
}

#[cfg(test)]
mod incomplete_beta_regression_tests {
    use super::*;

    /// Ground truth from `scipy.stats.t.cdf(t, df)` (issue #33). Prior to the fix,
    /// `student_t_cdf_reference` used a single-term continued-fraction approximation
    /// that was badly wrong away from `x = 0`.
    #[test]
    fn student_t_cdf_reference_matches_scipy_ground_truth() {
        let cases = [(20usize, 0.5, 0.6887), (20, 1.0, 0.8354), (20, 2.0, 0.9704)];
        for (df, t, expected) in cases {
            let actual = student_t_cdf_reference(df, t);
            assert!(
                (actual - expected).abs() < 1e-3,
                "df={df} t={t}: expected {expected}, got {actual}"
            );
        }
    }
}
