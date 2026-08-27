//! Bayesian cohort borrowing of strength, feature attribution, and inter-sample peak inversion.
//!
//! Uses cohort shape manifold support to distinguish authentic biological features
//! (e.g. secondary recirculation humps, TMDD inflections) from residual assay noise,
//! and inverts true peak coordinates when samples straddle the rising and falling edges.

use opnca_types::QualityFlag;
use serde::{Deserialize, Serialize};

use super::features::{
    extract_morphological_features, MorphologicalDiagnostics, PeakSamplePlacement,
};
use super::manifold::CohortShapeDictionary;
use super::srvf::ElasticCurve;

/// Outcome of point-level and profile-level morphological feature attribution.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FeatureAttributionReport {
    /// True unobserved peak coordinates inverted on the continuous manifold trajectory.
    pub interpolated_true_tmax: f64,
    pub interpolated_true_cmax: f64,
    pub observed_discrete_cmax: f64,
    pub observed_discrete_tmax: f64,
    pub peak_boost_ratio: f64,
    /// Point-level contamination probabilities: [point_index].
    pub point_contamination_probabilities: Vec<f64>,
    /// Point-level reliability weights in [0, 1]: [point_index].
    pub point_reliability_weights: Vec<f64>,
    /// Assigned morphological quality flags.
    pub quality_flags: Vec<QualityFlag>,
    /// Detailed geometric diagnostics.
    pub diagnostics: MorphologicalDiagnostics,
}

/// Perform Bayesian feature attribution and peak inversion for an individual profile against the cohort shape dictionary.
pub fn evaluate_feature_attribution(
    sample_times: &[f64],
    sample_concs: &[f64],
    _cohort_dict: &CohortShapeDictionary,
    reconstructed_curve: &ElasticCurve,
) -> FeatureAttributionReport {
    assert_eq!(sample_times.len(), sample_concs.len());
    let n = sample_times.len();

    // 1. Extract geometric diagnostics
    let diagnostics = extract_morphological_features(reconstructed_curve, sample_times);

    // 2. Discrete observed extrema
    let mut obs_max_idx = 0;
    let mut obs_max_c = sample_concs[0];
    for (i, &c) in sample_concs.iter().enumerate() {
        if c > obs_max_c {
            obs_max_c = c;
            obs_max_idx = i;
        }
    }
    let obs_max_t = sample_times[obs_max_idx];

    // 3. Reconstructed continuous peak
    let true_tmax = diagnostics.primary_peak.time;
    let true_cmax = diagnostics.primary_peak.concentration;
    let peak_boost = (true_cmax / obs_max_c.max(1e-6)).max(1.0);

    // 4. Quality flags collection
    let mut flags = Vec::new();

    // Check if the discrete samples straddled the peak (missing true peak)
    let missing_vertex = !diagnostics
        .sample_placements
        .contains(&PeakSamplePlacement::PeakVertex);

    if missing_vertex && peak_boost > 1.01 {
        flags.push(QualityFlag::MorphologicalPeakInterpolated);
    }

    if diagnostics.has_rebound_hump {
        flags.push(QualityFlag::MorphologicalSecondaryExtremumConfirmed);
    }

    if diagnostics.has_saturable_clearance_inflection {
        flags.push(QualityFlag::MorphologicalInflectionConfirmed);
    }

    if diagnostics.has_variable_lag {
        flags.push(QualityFlag::MorphologicalVariableLagDetected);
    }

    if diagnostics.has_sustained_plateau {
        flags.push(QualityFlag::MorphologicalPlateauDetected);
    }

    // 5. Point-level noise / outlier attribution (Borrowing strength from cohort manifold)
    let mut contam_probs = Vec::with_capacity(n);
    let mut reliability_weights = Vec::with_capacity(n);
    let mut has_rejected_spike = false;

    // Estimate residual standard deviation against manifold projection
    let mut residuals = Vec::with_capacity(n);
    for i in 0..n {
        let pred = reconstructed_curve.evaluate_at(sample_times[i]);
        let obs = sample_concs[i];
        residuals.push(obs - pred);
    }

    let mut sorted_abs_res: Vec<f64> = residuals.iter().map(|r| r.abs()).collect();
    sorted_abs_res.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let median_abs_res = sorted_abs_res[n / 2].max(1e-6);
    let sigma_est = 1.4826 * median_abs_res;

    for i in 0..n {
        let pred = reconstructed_curve.evaluate_at(sample_times[i]);
        let obs = sample_concs[i];
        let diff = (obs - pred).abs();
        let z_score = diff / sigma_est.max(1e-6);

        // A single point is an isolated spike if z_score is high (> 3.5) and its neighbors are well-predicted
        let is_isolated_spike = if z_score > 3.5 {
            let left_ok = if i > 0 {
                let diff_l = (sample_concs[i - 1]
                    - reconstructed_curve.evaluate_at(sample_times[i - 1]))
                .abs();
                diff_l / sigma_est < 2.0
            } else {
                true
            };
            let right_ok = if i + 1 < n {
                let diff_r = (sample_concs[i + 1]
                    - reconstructed_curve.evaluate_at(sample_times[i + 1]))
                .abs();
                diff_r / sigma_est < 2.0
            } else {
                true
            };
            left_ok && right_ok
        } else {
            false
        };

        if is_isolated_spike {
            has_rejected_spike = true;
            contam_probs.push(0.95);
            reliability_weights.push(0.05);
        } else {
            let prob = (1.0 / (1.0 + (-0.8 * (z_score - 2.5)).exp())).clamp(0.0, 0.99);
            let weight = (1.0 - prob).clamp(0.01, 1.0);
            contam_probs.push(prob);
            reliability_weights.push(weight);
        }
    }

    if has_rejected_spike {
        flags.push(QualityFlag::MorphologicalSpikeRejectedAsNoise);
    }

    FeatureAttributionReport {
        interpolated_true_tmax: true_tmax,
        interpolated_true_cmax: true_cmax,
        observed_discrete_cmax: obs_max_c,
        observed_discrete_tmax: obs_max_t,
        peak_boost_ratio: peak_boost,
        point_contamination_probabilities: contam_probs,
        point_reliability_weights: reliability_weights,
        quality_flags: flags,
        diagnostics,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_peak_interpolation_when_samples_miss_peak() {
        // True underlying curve has peak at t = 1.5 with C = 15.0
        let true_times = vec![0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 6.0, 12.0];
        let true_values = vec![0.0, 3.0, 10.0, 15.0, 8.0, 4.0, 1.5, 0.2];
        let _true_curve =
            ElasticCurve::new(true_times.clone(), true_values.clone()).resample_uniform(64);

        let cohort_profiles = vec![(true_times.clone(), true_values.clone())];
        let dict = CohortShapeDictionary::fit_from_cohort(&cohort_profiles, 32, 2).unwrap();

        // Sparse observed samples missing t = 1.5: sampled at t = 1.0 (C = 10.0) and t = 2.0 (C = 8.0)
        let sparse_times = vec![0.0, 1.0, 2.0, 4.0, 8.0, 12.0];
        let sparse_concs = vec![0.0, 10.0, 8.0, 2.5, 0.8, 0.2];

        let (reconstructed, _) = dict.project_profile(&sparse_times, &sparse_concs);
        let report =
            evaluate_feature_attribution(&sparse_times, &sparse_concs, &dict, &reconstructed);

        assert_eq!(report.observed_discrete_cmax, 10.0);
        assert_eq!(report.observed_discrete_tmax, 1.0);
        assert!(report.interpolated_true_cmax > report.observed_discrete_cmax);
        assert!(report
            .quality_flags
            .contains(&QualityFlag::MorphologicalPeakInterpolated));
    }

    #[test]
    fn test_isolated_spike_rejection() {
        let times = vec![0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0];
        let concs_clean = vec![0.0, 5.0, 10.0, 7.0, 3.5, 1.0, 0.2];
        let _curve = ElasticCurve::new(times.clone(), concs_clean.clone()).resample_uniform(64);

        let dict =
            CohortShapeDictionary::fit_from_cohort(&[(times.clone(), concs_clean)], 32, 2).unwrap();

        // Corrupt point at t = 4.0 with extreme assay spike: C = 25.0 instead of 3.5
        let concs_spiked = vec![0.0, 5.0, 10.0, 7.0, 25.0, 1.0, 0.2];
        let (reconstructed, _) = dict.project_profile(&times, &concs_spiked);

        let report = evaluate_feature_attribution(&times, &concs_spiked, &dict, &reconstructed);

        assert!(report
            .quality_flags
            .contains(&QualityFlag::MorphologicalSpikeRejectedAsNoise));
        // Spike at index 4 should have high contamination probability
        assert!(report.point_contamination_probabilities[4] > 0.80);
    }
}
