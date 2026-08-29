//! Positive-control assay-sensitivity evaluation for concentration-QTc studies.
//!
//! ICH E14 studies that rely on a C-QTc analysis in place of a dedicated Thorough QT
//! study conventionally include a positive control (moxifloxacin is the standard choice)
//! to demonstrate the study was capable of detecting a QTc effect at all. Assay
//! sensitivity is established when the placebo-corrected double-delta QTc for the
//! positive control has a one-sided 95% (i.e. two-sided 90%-equivalent lower bound,
//! `alpha = 0.05`) confidence interval lower bound exceeding 5 ms at one or more
//! nominal timepoints.

use serde::{Deserialize, Serialize};

use crate::stats_shared::two_sided_t_critical_value;

/// A single positive-control (e.g. moxifloxacin) observation at a nominal timepoint.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PositiveControlObservation {
    /// Subject identifier.
    pub subject_id: usize,
    /// Nominal sampling time (hours).
    pub time: f64,
    /// Placebo-corrected double-delta QTc ($\Delta\Delta\text{QTc}$) at this time.
    pub delta_delta_qtc: f64,
}

/// Configuration for the assay-sensitivity evaluation.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct AssaySensitivityConfig {
    /// Lower-bound threshold in milliseconds a timepoint's CI must exceed to count as
    /// evidence of assay sensitivity (standard ICH E14 moxifloxacin convention: 5.0 ms).
    pub lower_bound_ms: f64,
    /// One-sided significance level (default 0.05, i.e. a one-sided 95% lower bound,
    /// equivalent to the lower bound of a two-sided 90% CI).
    pub alpha: f64,
}

impl Default for AssaySensitivityConfig {
    fn default() -> Self {
        Self {
            lower_bound_ms: 5.0,
            alpha: 0.05,
        }
    }
}

/// Per-nominal-timepoint one-sample confidence interval on positive-control $\Delta\Delta\text{QTc}$.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TimepointCi {
    /// Nominal sampling time (hours).
    pub time: f64,
    /// Mean $\Delta\Delta\text{QTc}$ at this timepoint.
    pub mean_delta_delta_qtc: f64,
    /// One-sided lower confidence bound at this timepoint.
    pub ci_lower: f64,
    /// Number of observations contributing to this timepoint.
    pub n: usize,
}

/// Result of the assay-sensitivity evaluation.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct AssaySensitivityResult {
    /// Per-nominal-timepoint confidence intervals.
    pub per_timepoint: Vec<TimepointCi>,
    /// Whether assay sensitivity is established (any timepoint's CI lower bound exceeds
    /// the configured threshold).
    pub assay_sensitive: bool,
    /// The threshold used for this evaluation (echoed from config for provenance).
    pub lower_bound_ms: f64,
}

/// Evaluates positive-control assay sensitivity per the standard ICH E14 convention.
pub fn evaluate_assay_sensitivity(
    observations: &[PositiveControlObservation],
    config: &AssaySensitivityConfig,
) -> Result<AssaySensitivityResult, String> {
    let valid: Vec<&PositiveControlObservation> = observations
        .iter()
        .filter(|o| o.time.is_finite() && o.delta_delta_qtc.is_finite())
        .collect();
    if valid.is_empty() {
        return Err("at least one valid positive-control observation is required".into());
    }

    let mut times: Vec<f64> = valid.iter().map(|o| o.time).collect();
    times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    times.dedup_by(|a, b| (*a - *b).abs() < 1e-9);

    let mut per_timepoint = Vec::with_capacity(times.len());
    for &t in &times {
        let at_time: Vec<f64> = valid
            .iter()
            .filter(|o| (o.time - t).abs() < 1e-9)
            .map(|o| o.delta_delta_qtc)
            .collect();
        let n = at_time.len();
        let mean = at_time.iter().sum::<f64>() / (n as f64);

        let ci_lower = if n < 2 {
            f64::NEG_INFINITY // cannot bound a single observation's uncertainty
        } else {
            let variance =
                at_time.iter().map(|&v| (v - mean).powi(2)).sum::<f64>() / ((n - 1) as f64);
            let se = (variance / (n as f64)).sqrt();
            // One-sided lower bound: use the two-sided critical value at 2*alpha, which
            // is the standard one-sided-from-two-sided-critical-value identity.
            let t_crit = two_sided_t_critical_value(n - 1, config.alpha * 2.0);
            mean - t_crit * se
        };

        per_timepoint.push(TimepointCi {
            time: t,
            mean_delta_delta_qtc: mean,
            ci_lower,
            n,
        });
    }

    let assay_sensitive = per_timepoint
        .iter()
        .any(|tp| tp.ci_lower > config.lower_bound_ms);

    Ok(AssaySensitivityResult {
        per_timepoint,
        assay_sensitive,
        lower_bound_ms: config.lower_bound_ms,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clearly_sensitive_positive_control_is_detected() {
        // Large, consistent effect (~12ms) with low noise at one timepoint.
        let mut obs = Vec::new();
        for s in 0..20usize {
            let jitter = ((s as f64) * 0.13).sin() * 0.5;
            obs.push(PositiveControlObservation {
                subject_id: s,
                time: 3.0,
                delta_delta_qtc: 12.0 + jitter,
            });
        }
        let result = evaluate_assay_sensitivity(&obs, &AssaySensitivityConfig::default()).unwrap();
        assert!(result.assay_sensitive);
        assert!(result.per_timepoint[0].ci_lower > 5.0);
    }

    #[test]
    fn clearly_insensitive_positive_control_is_detected() {
        // Small effect (~1ms) with substantial noise — should not establish sensitivity.
        let mut obs = Vec::new();
        for s in 0..20usize {
            let jitter = ((s as f64) * 0.37).cos() * 3.0;
            obs.push(PositiveControlObservation {
                subject_id: s,
                time: 3.0,
                delta_delta_qtc: 1.0 + jitter,
            });
        }
        let result = evaluate_assay_sensitivity(&obs, &AssaySensitivityConfig::default()).unwrap();
        assert!(!result.assay_sensitive);
    }

    #[test]
    fn multiple_timepoints_are_evaluated_independently() {
        let mut obs = Vec::new();
        for s in 0..10usize {
            obs.push(PositiveControlObservation {
                subject_id: s,
                time: 1.0,
                delta_delta_qtc: 1.0 + (s as f64) * 0.01,
            });
            obs.push(PositiveControlObservation {
                subject_id: s,
                time: 3.0,
                delta_delta_qtc: 11.0 + (s as f64) * 0.01,
            });
        }
        let result = evaluate_assay_sensitivity(&obs, &AssaySensitivityConfig::default()).unwrap();
        assert_eq!(result.per_timepoint.len(), 2);
        assert!(result.assay_sensitive); // established via the 3h timepoint alone
    }
}
