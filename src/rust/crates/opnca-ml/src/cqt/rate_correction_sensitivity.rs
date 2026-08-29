//! Rate-correction-method sensitivity analysis for concentration-QTc modeling.
//!
//! The 2018 IQ-CSRC white paper recommends QTcF (Fridericia) as the primary
//! rate-correction method, with QTcB (Bazett) and QTcI (individualized) run as
//! sensitivity checks — if the ICH E14 decision changes depending on which correction
//! method is used, that is itself a signal worth surfacing rather than silently masking
//! behind a single chosen method.

use serde::{Deserialize, Serialize};

use super::corrections::{correct_qt, RateCorrectionMethod};
use super::model::{fit_cqt_model, predict_cqt, CqtModelConfig, CqtObservation, CqtPrediction};

/// A raw (uncorrected) post-dose QT/RR observation.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct RawQtObservation {
    /// Subject identifier.
    pub subject_id: usize,
    /// Optional nominal or actual sampling time (hours).
    pub time: Option<f64>,
    /// Plasma drug concentration at this timepoint.
    pub concentration: f64,
    /// Raw (uncorrected) QT interval (ms).
    pub qt_ms: f64,
    /// RR interval (ms).
    pub rr_ms: f64,
}

/// A subject's raw drug-free baseline QT/RR, used to compute change-from-baseline under
/// each rate-correction method.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct SubjectBaseline {
    /// Subject identifier.
    pub subject_id: usize,
    /// Raw (uncorrected) drug-free baseline QT interval (ms).
    pub baseline_qt_ms: f64,
    /// Drug-free baseline RR interval (ms).
    pub baseline_rr_ms: f64,
}

/// One rate-correction method's fit and prediction at the evaluated concentration.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct RateCorrectionSensitivityResult {
    /// The rate-correction method used for this result.
    pub method: RateCorrectionMethod,
    /// The model prediction at the evaluated concentration under this method.
    pub prediction: CqtPrediction,
}

/// Evaluates C-QTc model sensitivity to the choice of rate-correction method.
///
/// For each requested method, corrects every raw observation and its subject's own
/// baseline, forms change-from-baseline QTc observations, fits [`fit_cqt_model`], and
/// predicts at `cmax` via [`predict_cqt`]. Returns one [`RateCorrectionSensitivityResult`]
/// per method plus a flag for whether the ICH E14 decision (`ich_e14_negative`) disagrees
/// across any pair of methods.
pub fn evaluate_rate_correction_sensitivity(
    raw_observations: &[RawQtObservation],
    baselines: &[SubjectBaseline],
    methods: &[RateCorrectionMethod],
    config: &CqtModelConfig,
    cmax: f64,
) -> Result<(Vec<RateCorrectionSensitivityResult>, bool), String> {
    if methods.is_empty() {
        return Err("at least one rate-correction method is required".into());
    }

    let baseline_map: std::collections::HashMap<usize, SubjectBaseline> =
        baselines.iter().map(|b| (b.subject_id, *b)).collect();

    let mut results = Vec::with_capacity(methods.len());
    for &method in methods {
        let mut cqt_obs = Vec::with_capacity(raw_observations.len());
        for raw in raw_observations {
            let baseline = baseline_map.get(&raw.subject_id).ok_or_else(|| {
                format!("no baseline QT/RR provided for subject {}", raw.subject_id)
            })?;
            let baseline_qtc = correct_qt(baseline.baseline_qt_ms, baseline.baseline_rr_ms, method);
            let post_qtc = correct_qt(raw.qt_ms, raw.rr_ms, method);
            if !baseline_qtc.is_finite() || !post_qtc.is_finite() {
                continue;
            }
            cqt_obs.push(CqtObservation {
                subject_id: raw.subject_id,
                concentration: raw.concentration,
                delta_qtc: post_qtc - baseline_qtc,
                time: raw.time,
            });
        }

        let fit = fit_cqt_model(&cqt_obs, config)
            .map_err(|e| format!("fit failed for method {method:?}: {e}"))?;
        let prediction = predict_cqt(&fit, cmax, config);
        results.push(RateCorrectionSensitivityResult { method, prediction });
    }

    let any_disagreement = results.iter().enumerate().any(|(i, a)| {
        results
            .iter()
            .skip(i + 1)
            .any(|b| a.prediction.ich_e14_negative != b.prediction.ich_e14_negative)
    });

    Ok((results, any_disagreement))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn agreeing_methods_produce_no_disagreement() {
        // Small, consistent effect where every correction method should agree it's
        // ICH E14 negative, since RR is close to 1000ms (all methods nearly coincide).
        let mut raw = Vec::new();
        let mut baselines = Vec::new();
        for s in 0..15usize {
            baselines.push(SubjectBaseline {
                subject_id: s,
                baseline_qt_ms: 400.0,
                baseline_rr_ms: 1000.0,
            });
            for &c in &[0.0, 20.0, 40.0, 60.0, 80.0] {
                raw.push(RawQtObservation {
                    subject_id: s,
                    time: None,
                    concentration: c,
                    qt_ms: 400.0 + 0.02 * c,
                    rr_ms: 1000.0,
                });
            }
        }
        let methods = [
            RateCorrectionMethod::Fridericia,
            RateCorrectionMethod::Bazett,
        ];
        let (results, disagreement) = evaluate_rate_correction_sensitivity(
            &raw,
            &baselines,
            &methods,
            &CqtModelConfig::default(),
            80.0,
        )
        .expect("evaluation succeeds");
        assert_eq!(results.len(), 2);
        assert!(!disagreement);
    }

    #[test]
    fn divergent_heart_rates_can_flip_the_ich_e14_decision_across_methods() {
        // A purely heart-rate-mediated correction artifact: raw QT is essentially
        // unchanged by the drug (no true additive effect), but heart rate rises
        // modestly with concentration (RR drops from 1000ms to ~942ms at the highest
        // concentration). At that RR, Fridericia's implied "effect" (400*(rr_sec^{-1/3}
        // - 1)) works out to ~8ms (below the 10ms threshold) while Bazett's
        // (400*(rr_sec^{-1/2} - 1)) works out to ~12ms (above it) — Bazett's known
        // overcorrection at shorter RR should flip the ICH E14 decision relative to
        // Fridericia.
        let mut raw = Vec::new();
        let mut baselines = Vec::new();
        for s in 0..25usize {
            baselines.push(SubjectBaseline {
                subject_id: s,
                baseline_qt_ms: 400.0,
                baseline_rr_ms: 1000.0,
            });
            for &c in &[0.0, 20.0, 40.0, 60.0, 80.0, 100.0] {
                let rr = 1000.0 - 0.577 * c; // heart rate rises modestly with concentration
                raw.push(RawQtObservation {
                    subject_id: s,
                    time: None,
                    concentration: c,
                    qt_ms: 400.0,
                    rr_ms: rr,
                });
            }
        }
        let methods = [
            RateCorrectionMethod::Fridericia,
            RateCorrectionMethod::Bazett,
        ];
        let (results, disagreement) = evaluate_rate_correction_sensitivity(
            &raw,
            &baselines,
            &methods,
            &CqtModelConfig::default(),
            100.0,
        )
        .expect("evaluation succeeds");
        assert_eq!(results.len(), 2);
        assert!(
            disagreement,
            "expected Bazett overcorrection to diverge from Fridericia near the threshold: {:?}",
            results
                .iter()
                .map(|r| (r.method, r.prediction.ich_e14_negative))
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn requires_at_least_one_method() {
        let result =
            evaluate_rate_correction_sensitivity(&[], &[], &[], &CqtModelConfig::default(), 80.0);
        assert!(result.is_err());
    }
}
