//! Lack-of-fit assessment for the power model's log-log linearity assumption.
//!
//! Hummel et al. (Pharm Stat 2009) note that the power model $\ln(Y) = \alpha + \beta
//! \ln(D)$ gives no built-in warning when the true dose-exposure relationship is
//! curved (e.g. saturable absorption/elimination) rather than genuinely log-log
//! linear — a fitted $\beta$ near 1.0 can look "proportional" even when the underlying
//! relationship is not a power law at all. This module implements the classic
//! pure-error F-test (partitioning the fitted line's residual sum of squares into a
//! "lack of fit" component and a "pure error" component, using within-dose-level
//! replicate variance as the pure-error estimate) to check that assumption directly.

use serde::{Deserialize, Serialize};

use super::grouping::group_observations_by_dose;
use super::power_model::{DoseObservation, PowerModelFit};
use crate::stats_shared::f_distribution_upper_tail;

/// Result of a pure-error lack-of-fit F-test on the power model's fitted log-log line.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct LackOfFitResult {
    /// Sum of squares attributable to lack of fit (systematic deviation of dose-level
    /// means from the fitted line, beyond pure within-dose-level replicate scatter).
    pub ss_lack_of_fit: f64,
    /// Degrees of freedom for `ss_lack_of_fit`.
    pub df_lack_of_fit: usize,
    /// Sum of squares attributable to pure (within-dose-level replicate) error.
    pub ss_pure_error: f64,
    /// Degrees of freedom for `ss_pure_error`.
    pub df_pure_error: usize,
    /// F-statistic $\frac{SS_{LOF}/df_{LOF}}{SS_{PE}/df_{PE}}$.
    pub f_statistic: f64,
    /// Upper-tail p-value of `f_statistic` under $F(df_{LOF}, df_{PE})$.
    pub p_value: f64,
    /// True when `p_value > alpha`, i.e. no significant evidence against the
    /// log-log-linear power-model assumption at the given significance level.
    pub adequate_fit: bool,
}

/// Tests whether the power model's assumed log-log linearity holds, via the classic
/// pure-error F-test. Requires replicate observations (from distinct subjects) at at
/// least 2 distinct dose levels, so that "lack of fit" variance can be separated from
/// "pure error" variance; otherwise the test is statistically undefined and this
/// returns an explicit `Err` rather than a silently degenerate result.
///
/// `observations` should be the same set the caller fit `fit` on (this function
/// re-filters to finite, strictly positive dose/metric pairs the same way
/// [`super::power_model::fit_power_model`] does, and errors if the resulting count
/// disagrees with `fit.n_observations` — a defensive check against passing a fit and
/// an inconsistent observation set to this function).
pub fn test_power_model_lack_of_fit(
    observations: &[DoseObservation],
    fit: &PowerModelFit,
    alpha: f64,
) -> Result<LackOfFitResult, String> {
    let valid: Vec<&DoseObservation> = observations
        .iter()
        .filter(|o| {
            o.dose.is_finite() && o.metric_value.is_finite() && o.dose > 0.0 && o.metric_value > 0.0
        })
        .collect();

    if valid.len() != fit.n_observations {
        return Err(
            "observations do not match the fit's observation count; pass the same \
             observations the power model fit was computed from"
                .into(),
        );
    }

    let dose_groups = group_observations_by_dose(&valid);
    let replicate_group_count = dose_groups.iter().filter(|(_, g)| g.len() >= 2).count();
    if replicate_group_count < 2 {
        return Err(
            "lack-of-fit test requires at least 2 distinct dose levels with >= 2 \
             observations each"
                .into(),
        );
    }

    let mut ss_pure_error = 0.0f64;
    let mut df_pure_error = 0usize;
    let mut ss_total_residual = 0.0f64;

    for (dose, group) in &dose_groups {
        let ln_d = dose.ln();
        let predicted = fit.alpha_intercept + fit.beta_slope * ln_d;
        let log_vals: Vec<f64> = group.iter().map(|o| o.metric_value.ln()).collect();

        for &y in &log_vals {
            let resid = y - predicted;
            ss_total_residual += resid * resid;
        }

        if group.len() >= 2 {
            let mean = log_vals.iter().sum::<f64>() / log_vals.len() as f64;
            ss_pure_error += log_vals.iter().map(|&v| (v - mean).powi(2)).sum::<f64>();
            df_pure_error += group.len() - 1;
        }
    }

    let ss_lack_of_fit = (ss_total_residual - ss_pure_error).max(0.0);
    const N_MODEL_PARAMETERS: usize = 2; // intercept + slope
    let df_residual = valid
        .len()
        .checked_sub(N_MODEL_PARAMETERS)
        .ok_or_else(|| "insufficient observations for lack-of-fit test".to_string())?;
    let df_lack_of_fit = df_residual
        .checked_sub(df_pure_error)
        .ok_or_else(|| "insufficient degrees of freedom for lack-of-fit test".to_string())?;

    if df_lack_of_fit == 0 || df_pure_error == 0 {
        return Err("insufficient degrees of freedom to compute the lack-of-fit F-test".into());
    }

    let ms_lack_of_fit = ss_lack_of_fit / df_lack_of_fit as f64;
    let ms_pure_error = ss_pure_error / df_pure_error as f64;
    let f_statistic = if ms_pure_error > 1e-12 {
        ms_lack_of_fit / ms_pure_error
    } else if ms_lack_of_fit > 1e-9 {
        f64::INFINITY
    } else {
        0.0
    };
    let p_value =
        f_distribution_upper_tail(df_lack_of_fit as f64, df_pure_error as f64, f_statistic);

    Ok(LackOfFitResult {
        ss_lack_of_fit,
        df_lack_of_fit,
        ss_pure_error,
        df_pure_error,
        f_statistic,
        p_value,
        adequate_fit: p_value > alpha,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dose_proportionality::power_model::{fit_power_model, HummelCriteria};

    /// A small deterministic hash-based jitter in `[-1.0, 1.0)`, sufficient for these
    /// unit tests (the calibration module uses the shared `sim_rng::Lcg` instead).
    /// Uses a splitmix64-style finalizer (proper avalanche) rather than a bare
    /// multiply-shift, since a naive `seed * small_constant >> large_shift` leaves
    /// consecutive seeds nearly indistinguishable after the shift.
    fn jitter(seed: u64) -> f64 {
        let mut z = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        let unit = (z >> 11) as f64 / (1u64 << 53) as f64; // [0, 1)
        unit * 2.0 - 1.0
    }

    #[test]
    fn power_law_data_does_not_reject_linearity() {
        let doses = [10.0, 25.0, 50.0, 100.0];
        let true_scale = 2.5f64;
        let mut obs = Vec::new();
        let mut seed = 0u64;
        for &d in &doses {
            for _s in 0..6usize {
                seed += 1;
                let noisy = true_scale * d * (1.0 + 0.02 * jitter(seed));
                obs.push(DoseObservation {
                    subject_id: seed as usize,
                    dose: d,
                    metric_value: noisy,
                });
            }
        }

        let fit = fit_power_model(&obs, &HummelCriteria::default()).expect("fit succeeds");
        let result = test_power_model_lack_of_fit(&obs, &fit, 0.05).expect("lof test succeeds");
        assert!(
            result.adequate_fit,
            "expected no evidence of lack of fit on genuinely power-law data, got p={}",
            result.p_value
        );
    }

    #[test]
    fn saturable_data_is_detected_as_lack_of_fit() {
        // Michaelis-Menten saturable exposure: Y = Vmax*D/(Km+D), evaluated at doses
        // straddling Km so the power model's log-log-linear assumption is genuinely
        // violated.
        let doses = [5.0, 20.0, 80.0, 320.0];
        let vmax = 500.0f64;
        let km = 40.0f64;
        let mut obs = Vec::new();
        let mut seed = 1000u64;
        for &d in &doses {
            for _s in 0..6usize {
                seed += 1;
                let mean = vmax * d / (km + d);
                let noisy = mean * (1.0 + 0.02 * jitter(seed));
                obs.push(DoseObservation {
                    subject_id: seed as usize,
                    dose: d,
                    metric_value: noisy.max(1e-6),
                });
            }
        }

        let fit = fit_power_model(&obs, &HummelCriteria::default()).expect("fit succeeds");
        let result = test_power_model_lack_of_fit(&obs, &fit, 0.05).expect("lof test succeeds");
        assert!(
            !result.adequate_fit,
            "expected lack-of-fit to be detected on saturable data, got p={}",
            result.p_value
        );
    }

    #[test]
    fn errors_without_sufficient_replicate_structure() {
        let doses = [10.0, 25.0, 50.0, 100.0];
        let mut obs = Vec::new();
        for (s, &d) in doses.iter().enumerate() {
            obs.push(DoseObservation {
                subject_id: s,
                dose: d,
                metric_value: 2.5 * d,
            });
        }
        let fit = fit_power_model(&obs, &HummelCriteria::default()).expect("fit succeeds");
        let result = test_power_model_lack_of_fit(&obs, &fit, 0.05);
        assert!(result.is_err());
    }
}
