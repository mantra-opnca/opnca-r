//! Profile-wise reference engine implementation for outlier detection.
//!
//! Evaluates point-level rules and trajectory Mahalanobis distances using
//! explicit profile-wise loops for differential testing against the tensor engine.

use ndarray::{Array1, Array2};
use opnca_policy::{ExposureSpec, IntegrationMethod, IntegrationPolicy};
use opnca_types::{
    default_mean_kind_for_metric, BatchInput, CohortMeanSensitivityReport,
    CrossoverDeltaOutlierReport, CrossoverDesignSpec, MeanKind, MetricId, MetricOutlierReport,
    MetricOutlierTrigger, MetricSensitivityReport, ObservationOutlierReport, OutlierScale,
    PointOutlierRule, PointRuleTrigger, ProfileId, SampleInfluenceEntry, TrajectoryOutlierReport,
};

use crate::ReferenceEngine;

/// One-profile copy of `batch` (row `p`), so exposure can be recomputed for a single
/// profile under a hypothetical exclusion without touching the rest of the batch.
fn single_profile_batch(batch: &BatchInput, p: usize) -> BatchInput {
    use ndarray::s;
    let row = |a: &Array2<f64>| a.slice(s![p..p + 1, ..]).to_owned();
    let mask = |a: &Array2<bool>| a.slice(s![p..p + 1, ..]).to_owned();
    let mut metadata = batch.metadata.clone();
    metadata.profile_ids = vec![batch.metadata.profile_ids[p].clone()];
    metadata.dose = batch.metadata.dose.slice(s![p..p + 1, ..]).to_owned();
    metadata.route = vec![batch.metadata.route[p]];
    metadata.infusion_duration = None;
    metadata.interval_bounds = None;
    metadata.urine = None;
    metadata.first_dose_profile_index = None;
    BatchInput {
        concentration: row(&batch.concentration),
        actual_time: row(&batch.actual_time),
        nominal_time: None,
        structural: mask(&batch.structural),
        observed: mask(&batch.observed),
        blq: mask(&batch.blq),
        missing: mask(&batch.missing),
        excluded: mask(&batch.excluded),
        lloq: None,
        layout: batch.layout,
        metadata,
    }
}

/// `AUC_last` of a one-profile batch under `integration`, by this engine's own exposure
/// integration (`None` when no segment forms).
fn single_profile_auc(
    engine: &ReferenceEngine,
    one: &BatchInput,
    integration: &IntegrationPolicy,
) -> Option<f64> {
    let m = engine.compute_exposure_metrics_with_policy(one, integration);
    m[0].auc_last_for(integration.method)
}

/// `∂AUC_last/∂C` per usable cell of a prepared batch, by walking each profile's usable
/// points with this engine's own barrier handling. A log segment `E = h (c0 − c1)/L`
/// with `L = ln(c0/c1)` differentiates by the quotient rule to
/// `∂E/∂c0 = h (L − (c0 − c1)/c0)/L²` and `∂E/∂c1 = h (−L + (c0 − c1)/c1)/L²`.
fn auc_derivatives_reference(batch: &BatchInput, integration: &IntegrationPolicy) -> Array2<f64> {
    let (n_profiles, n_time) = batch.concentration.dim();
    let mut d = Array2::<f64>::zeros((n_profiles, n_time));
    for p in 0..n_profiles {
        let mut previous: Option<usize> = None;
        for t in 0..n_time {
            let usable = batch.observed[[p, t]]
                && !batch.structural[[p, t]]
                && !batch.blq[[p, t]]
                && !batch.missing[[p, t]]
                && !batch.excluded[[p, t]];
            if !usable {
                if batch.structural[[p, t]]
                    || (!integration.bridge_missing
                        && (batch.excluded[[p, t]] || batch.missing[[p, t]]))
                {
                    previous = None;
                }
                continue;
            }
            if let Some(i) = previous {
                let h = batch.actual_time[[p, t]] - batch.actual_time[[p, i]];
                let (c0, c1) = (batch.concentration[[p, i]], batch.concentration[[p, t]]);
                // Linear never takes the log branch; linear-up/log-down only on a
                // decline; the pure log-down rule on any positive, unequal pair.
                let log_segment = c0 > 0.0
                    && c1 > 0.0
                    && match integration.method {
                        IntegrationMethod::Linear => false,
                        IntegrationMethod::LinearUpLogDown => c1 < c0,
                        IntegrationMethod::LogDown => c1 != c0,
                    };
                let l = if log_segment { (c0 / c1).ln() } else { 0.0 };
                if log_segment && l.abs() > 1e-6 {
                    d[[p, i]] += h * (l - (c0 - c1) / c0) / (l * l);
                    d[[p, t]] += h * (-l + (c0 - c1) / c1) / (l * l);
                } else {
                    d[[p, i]] += 0.5 * h;
                    d[[p, t]] += 0.5 * h;
                }
            }
            previous = Some(t);
        }
    }
    d
}

/// `AUC_last − AUC_last(without cell)` per usable cell, by brute-force recomputation with
/// the cell marked excluded (so `bridge_missing` decides whether the gap is bridged).
/// A profile left without a segment counts as zero exposure.
fn auc_loto_reference(
    engine: &ReferenceEngine,
    batch: &BatchInput,
    integration: &IntegrationPolicy,
) -> Array2<f64> {
    let (n_profiles, n_time) = batch.concentration.dim();
    let mut out = Array2::<f64>::zeros((n_profiles, n_time));
    for p in 0..n_profiles {
        let one = single_profile_batch(batch, p);
        let full = single_profile_auc(engine, &one, integration).unwrap_or(0.0);
        for t in 0..n_time {
            let usable = one.observed[[0, t]]
                && !one.structural[[0, t]]
                && !one.blq[[0, t]]
                && !one.missing[[0, t]]
                && !one.excluded[[0, t]];
            if !usable {
                continue;
            }
            let mut without = one.clone();
            without.excluded[[0, t]] = true;
            let loo = single_profile_auc(engine, &without, integration).unwrap_or(0.0);
            out[[p, t]] = full - loo;
        }
    }
    out
}

/// Transforms a raw concentration/metric value for outlier screening under `scale`.
/// Returns `None` under `Log` scale for a non-positive value (true zero, or a BLQ point not
/// already excluded upstream) — independently implemented against
/// `opnca_tensor_engine::outliers::screening_value` for the reference/tensor differential
/// tests to compare against.
pub(crate) fn screening_value_reference(raw: f64, scale: OutlierScale) -> Option<f64> {
    // Non-finite values (a profile with no usable data) cannot be screened.
    if scale == OutlierScale::Identity {
        return raw.is_finite().then_some(raw);
    }
    if raw > 0.0 && raw.is_finite() {
        Some(raw.ln())
    } else {
        None
    }
}

/// Profile-wise reference implementation of observation outlier screening.
#[allow(clippy::manual_range_contains)]
pub fn screen_observation_outliers_reference(
    batch: &BatchInput,
    rules: &[PointOutlierRule],
    scale: OutlierScale,
) -> ObservationOutlierReport {
    let (n_profiles, n_time) = batch.concentration.dim();
    let mut flagged = Array2::<bool>::from_elem((n_profiles, n_time), false);
    let mut test_stats = Array2::<f64>::zeros((n_profiles, n_time));
    let mut triggers = Vec::new();

    for &rule in rules {
        match rule {
            PointOutlierRule::ZScore { threshold } => {
                for t in 0..n_time {
                    let mut vals = Vec::new();
                    let mut prof_idxs = Vec::new();
                    for p in 0..n_profiles {
                        let usable = batch.observed[[p, t]]
                            && !batch.structural[[p, t]]
                            && !batch.blq[[p, t]]
                            && !batch.missing[[p, t]]
                            && !batch.excluded[[p, t]];
                        if usable {
                            if let Some(v) =
                                screening_value_reference(batch.concentration[[p, t]], scale)
                            {
                                vals.push(v);
                                prof_idxs.push(p);
                            }
                        }
                    }
                    if vals.len() >= 2 {
                        let mean = vals.iter().sum::<f64>() / vals.len() as f64;
                        let var = vals.iter().map(|&x| (x - mean).powi(2)).sum::<f64>()
                            / (vals.len() - 1) as f64;
                        let std = var.sqrt();
                        if std > 1e-12 {
                            for (&p, &v) in prof_idxs.iter().zip(vals.iter()) {
                                let z = (v - mean).abs() / std;
                                test_stats[[p, t]] = test_stats[[p, t]].max(z);
                                if z > threshold {
                                    flagged[[p, t]] = true;
                                    triggers.push(PointRuleTrigger {
                                        profile_index: p,
                                        profile_id: batch.metadata.profile_ids[p].clone(),
                                        time_index: t,
                                        actual_time: batch.actual_time[[p, t]],
                                        concentration: batch.concentration[[p, t]],
                                        rule: format!("ZScore(threshold={threshold})"),
                                        test_statistic: z,
                                        threshold,
                                    });
                                }
                            }
                        }
                    }
                }
            }
            PointOutlierRule::RobustMad { threshold } => {
                for t in 0..n_time {
                    let mut vals = Vec::new();
                    let mut prof_idxs = Vec::new();
                    for p in 0..n_profiles {
                        let usable = batch.observed[[p, t]]
                            && !batch.structural[[p, t]]
                            && !batch.blq[[p, t]]
                            && !batch.missing[[p, t]]
                            && !batch.excluded[[p, t]];
                        if usable {
                            if let Some(v) =
                                screening_value_reference(batch.concentration[[p, t]], scale)
                            {
                                vals.push(v);
                                prof_idxs.push(p);
                            }
                        }
                    }
                    if vals.len() >= 2 {
                        let mut sorted = vals.clone();
                        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
                        let med = if sorted.len() % 2 == 1 {
                            sorted[sorted.len() / 2]
                        } else {
                            0.5 * (sorted[sorted.len() / 2 - 1] + sorted[sorted.len() / 2])
                        };
                        let mut abs_devs: Vec<f64> =
                            sorted.iter().map(|&x| (x - med).abs()).collect();
                        abs_devs.sort_by(|a, b| a.partial_cmp(b).unwrap());
                        let mad = if abs_devs.len() % 2 == 1 {
                            abs_devs[abs_devs.len() / 2]
                        } else {
                            0.5 * (abs_devs[abs_devs.len() / 2 - 1] + abs_devs[abs_devs.len() / 2])
                        };
                        let mad_scale = 1.4826 * mad;
                        if mad_scale > 1e-12 {
                            for (&p, &v) in prof_idxs.iter().zip(vals.iter()) {
                                let z = (v - med).abs() / mad_scale;
                                test_stats[[p, t]] = test_stats[[p, t]].max(z);
                                if z > threshold {
                                    flagged[[p, t]] = true;
                                    triggers.push(PointRuleTrigger {
                                        profile_index: p,
                                        profile_id: batch.metadata.profile_ids[p].clone(),
                                        time_index: t,
                                        actual_time: batch.actual_time[[p, t]],
                                        concentration: batch.concentration[[p, t]],
                                        rule: format!("RobustMad(threshold={threshold})"),
                                        test_statistic: z,
                                        threshold,
                                    });
                                }
                            }
                        }
                    }
                }
            }
            PointOutlierRule::TukeyIqr { multiplier } => {
                for t in 0..n_time {
                    let mut vals = Vec::new();
                    let mut prof_idxs = Vec::new();
                    for p in 0..n_profiles {
                        let usable = batch.observed[[p, t]]
                            && !batch.structural[[p, t]]
                            && !batch.blq[[p, t]]
                            && !batch.missing[[p, t]]
                            && !batch.excluded[[p, t]];
                        if usable {
                            if let Some(v) =
                                screening_value_reference(batch.concentration[[p, t]], scale)
                            {
                                vals.push(v);
                                prof_idxs.push(p);
                            }
                        }
                    }
                    if vals.len() >= 4 {
                        let mut sorted = vals.clone();
                        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
                        let n = sorted.len();
                        let pos1 = 0.25 * (n - 1) as f64;
                        let b1 = pos1.floor() as usize;
                        let r1 = pos1 - b1 as f64;
                        let q1 = if b1 + 1 < n {
                            sorted[b1] + r1 * (sorted[b1 + 1] - sorted[b1])
                        } else {
                            sorted[n - 1]
                        };

                        let pos3 = 0.75 * (n - 1) as f64;
                        let b3 = pos3.floor() as usize;
                        let r3 = pos3 - b3 as f64;
                        let q3 = if b3 + 1 < n {
                            sorted[b3] + r3 * (sorted[b3 + 1] - sorted[b3])
                        } else {
                            sorted[n - 1]
                        };

                        let iqr = q3 - q1;
                        if iqr > 1e-12 {
                            let lower = q1 - multiplier * iqr;
                            let upper = q3 + multiplier * iqr;
                            for (&p, &v) in prof_idxs.iter().zip(vals.iter()) {
                                let dev = if v < lower {
                                    (lower - v) / iqr
                                } else if v > upper {
                                    (v - upper) / iqr
                                } else {
                                    0.0
                                };
                                test_stats[[p, t]] = test_stats[[p, t]].max(dev);
                                if v < lower || v > upper {
                                    flagged[[p, t]] = true;
                                    triggers.push(PointRuleTrigger {
                                        profile_index: p,
                                        profile_id: batch.metadata.profile_ids[p].clone(),
                                        time_index: t,
                                        actual_time: batch.actual_time[[p, t]],
                                        concentration: batch.concentration[[p, t]],
                                        rule: format!("TukeyIqr(multiplier={multiplier})"),
                                        test_statistic: dev,
                                        threshold: multiplier,
                                    });
                                }
                            }
                        }
                    }
                }
            }
            PointOutlierRule::DixonsQ { alpha } => {
                for t in 0..n_time {
                    // (profile_index, raw_concentration, screening_value)
                    let mut pairs: Vec<(usize, f64, f64)> = Vec::new();
                    for p in 0..n_profiles {
                        let usable = batch.observed[[p, t]]
                            && !batch.structural[[p, t]]
                            && !batch.blq[[p, t]]
                            && !batch.missing[[p, t]]
                            && !batch.excluded[[p, t]];
                        if usable {
                            let raw = batch.concentration[[p, t]];
                            if let Some(v) = screening_value_reference(raw, scale) {
                                pairs.push((p, raw, v));
                            }
                        }
                    }
                    let k = pairs.len();
                    if k >= 3 && k <= 30 {
                        pairs.sort_by(|a, b| a.2.partial_cmp(&b.2).unwrap());
                        let range = pairs[k - 1].2 - pairs[0].2;
                        if range > 1e-12 {
                            let q_crit = dixon_q_reference(k, alpha);
                            let q_high = (pairs[k - 1].2 - pairs[k - 2].2) / range;
                            let (p_high, raw_high, _) = pairs[k - 1];
                            test_stats[[p_high, t]] = test_stats[[p_high, t]].max(q_high);
                            if q_high > q_crit {
                                flagged[[p_high, t]] = true;
                                triggers.push(PointRuleTrigger {
                                    profile_index: p_high,
                                    profile_id: batch.metadata.profile_ids[p_high].clone(),
                                    time_index: t,
                                    actual_time: batch.actual_time[[p_high, t]],
                                    concentration: raw_high,
                                    rule: format!("DixonsQ(alpha={alpha})"),
                                    test_statistic: q_high,
                                    threshold: q_crit,
                                });
                            }

                            let q_low = (pairs[1].2 - pairs[0].2) / range;
                            let (p_low, raw_low, _) = pairs[0];
                            test_stats[[p_low, t]] = test_stats[[p_low, t]].max(q_low);
                            if q_low > q_crit {
                                flagged[[p_low, t]] = true;
                                triggers.push(PointRuleTrigger {
                                    profile_index: p_low,
                                    profile_id: batch.metadata.profile_ids[p_low].clone(),
                                    time_index: t,
                                    actual_time: batch.actual_time[[p_low, t]],
                                    concentration: raw_low,
                                    rule: format!("DixonsQ(alpha={alpha})"),
                                    test_statistic: q_low,
                                    threshold: q_crit,
                                });
                            }
                        }
                    }
                }
            }
            PointOutlierRule::Grubbs { alpha } => {
                for t in 0..n_time {
                    let mut vals = Vec::new();
                    let mut prof_idxs = Vec::new();
                    for p in 0..n_profiles {
                        let usable = batch.observed[[p, t]]
                            && !batch.structural[[p, t]]
                            && !batch.blq[[p, t]]
                            && !batch.missing[[p, t]]
                            && !batch.excluded[[p, t]];
                        if usable {
                            if let Some(v) =
                                screening_value_reference(batch.concentration[[p, t]], scale)
                            {
                                vals.push(v);
                                prof_idxs.push(p);
                            }
                        }
                    }
                    if vals.len() >= 3 {
                        let mean = vals.iter().sum::<f64>() / vals.len() as f64;
                        let var = vals.iter().map(|&x| (x - mean).powi(2)).sum::<f64>()
                            / (vals.len() - 1) as f64;
                        let std = var.sqrt();
                        if std > 1e-12 {
                            let g_crit = grubbs_reference(vals.len(), alpha);
                            for (&p, &v) in prof_idxs.iter().zip(vals.iter()) {
                                let g = (v - mean).abs() / std;
                                test_stats[[p, t]] = test_stats[[p, t]].max(g);
                                if g > g_crit {
                                    flagged[[p, t]] = true;
                                    triggers.push(PointRuleTrigger {
                                        profile_index: p,
                                        profile_id: batch.metadata.profile_ids[p].clone(),
                                        time_index: t,
                                        actual_time: batch.actual_time[[p, t]],
                                        concentration: batch.concentration[[p, t]],
                                        rule: format!("Grubbs(alpha={alpha})"),
                                        test_statistic: g,
                                        threshold: g_crit,
                                    });
                                }
                            }
                        }
                    }
                }
            }
            PointOutlierRule::KineticCurvature { max_curvature } => {
                // `usable` is the same full 5-condition mask every other rule in this
                // function uses (and what the tensor engine's `usable_mask` uses) — a
                // prior version of this block checked only `observed && !excluded`,
                // silently letting BLQ/missing/structural points participate in curvature
                // triples; caught by a differential test once BLQ was actually wired
                // through for this file's new log-scale/zero handling.
                for p in 0..n_profiles {
                    let usable = |t: usize| {
                        batch.observed[[p, t]]
                            && !batch.structural[[p, t]]
                            && !batch.blq[[p, t]]
                            && !batch.missing[[p, t]]
                            && !batch.excluded[[p, t]]
                    };
                    for t in 1..(n_time - 1) {
                        if usable(t - 1) && usable(t) && usable(t + 1) {
                            let dt = batch.actual_time[[p, t + 1]] - batch.actual_time[[p, t - 1]];
                            let sv0 =
                                screening_value_reference(batch.concentration[[p, t - 1]], scale);
                            let sv1 = screening_value_reference(batch.concentration[[p, t]], scale);
                            let sv2 =
                                screening_value_reference(batch.concentration[[p, t + 1]], scale);
                            if let (Some(c0), Some(c1), Some(c2)) = (sv0, sv1, sv2) {
                                if dt > 1e-6 {
                                    let cur = (c2 - 2.0 * c1 + c0).abs() / (0.5 * dt).powi(2);
                                    test_stats[[p, t]] = test_stats[[p, t]].max(cur);
                                    if cur > max_curvature {
                                        flagged[[p, t]] = true;
                                        triggers.push(PointRuleTrigger {
                                            profile_index: p,
                                            profile_id: batch.metadata.profile_ids[p].clone(),
                                            time_index: t,
                                            actual_time: batch.actual_time[[p, t]],
                                            concentration: batch.concentration[[p, t]],
                                            rule: format!(
                                                "KineticCurvature(max_curvature={max_curvature})"
                                            ),
                                            test_statistic: cur,
                                            threshold: max_curvature,
                                        });
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    let flags_per_profile: Vec<usize> = (0..n_profiles)
        .map(|p| (0..n_time).filter(|&t| flagged[[p, t]]).count())
        .collect();

    ObservationOutlierReport {
        flagged_mask: flagged,
        test_statistics: test_stats,
        flags_per_profile,
        triggers,
    }
}

/// Reference implementation of trajectory outlier detection.
///
/// `usable` below is the full 5-condition mask (`observed && !structural && !blq &&
/// !missing && !excluded`), matching every other rule in this file and the tensor engine's
/// `usable_mask` — a prior version of this function checked only `observed && !excluded`,
/// which would have left BLQ/missing/structural-padding points in the trajectory mean and
/// covariance untouched; fixed here alongside the scale-aware handling below since it's the
/// same "BLQ/zero must be properly excluded" concern this change is making explicit.
pub fn detect_trajectory_outliers_reference(
    engine: &ReferenceEngine,
    batch: &BatchInput,
    threshold_quantile: f64,
    scale: OutlierScale,
    exposure: &ExposureSpec,
) -> Result<TrajectoryOutlierReport, String> {
    let n_profiles = batch.concentration.nrows();
    if n_profiles < 3 {
        return Err("trajectory outlier detection requires at least 3 profiles".into());
    }
    let (mahalanobis_distance, flagged_profiles, _cutoff) =
        mahalanobis_reference(batch, threshold_quantile, scale)?;
    let max_loto_auc_swing = max_loto_swings_reference(engine, batch, exposure)?;

    Ok(TrajectoryOutlierReport {
        mahalanobis_distance,
        flagged_profiles,
        max_loto_auc_swing,
    })
}

/// Mahalanobis distances of one cohort, the flags against the cohort's own
/// `threshold_quantile` cutoff, and that cutoff.
pub(crate) fn mahalanobis_reference(
    batch: &BatchInput,
    threshold_quantile: f64,
    scale: OutlierScale,
) -> Result<(Vec<f64>, Vec<bool>, f64), String> {
    let (n_profiles, n_time) = batch.concentration.dim();

    // Points that pass the usable mask but can't be transformed under `scale` (a true zero
    // under Log) are excluded here too: `screened[[p,t]] = 0.0` and `usable[[p,t]] = false`,
    // contributing no deviation to the trajectory mean/covariance.
    let mut usable = Array2::<bool>::from_elem((n_profiles, n_time), false);
    let mut screened = Array2::<f64>::zeros((n_profiles, n_time));
    for p in 0..n_profiles {
        for t in 0..n_time {
            let base_usable = batch.observed[[p, t]]
                && !batch.structural[[p, t]]
                && !batch.blq[[p, t]]
                && !batch.missing[[p, t]]
                && !batch.excluded[[p, t]];
            if base_usable {
                if let Some(v) = screening_value_reference(batch.concentration[[p, t]], scale) {
                    usable[[p, t]] = true;
                    screened[[p, t]] = v;
                }
            }
        }
    }

    let mut mean_traj = Array1::<f64>::zeros(n_time);
    let mut counts = Array1::<f64>::zeros(n_time);

    for p in 0..n_profiles {
        for t in 0..n_time {
            if usable[[p, t]] {
                mean_traj[t] += screened[[p, t]];
                counts[t] += 1.0;
            }
        }
    }
    for t in 0..n_time {
        if counts[t] > 0.0 {
            mean_traj[t] /= counts[t];
        }
    }

    let mut cov = Array2::<f64>::zeros((n_time, n_time));
    let mut pair_counts = Array2::<f64>::zeros((n_time, n_time));

    for p in 0..n_profiles {
        for t1 in 0..n_time {
            if !usable[[p, t1]] {
                continue;
            }
            let dev1 = screened[[p, t1]] - mean_traj[t1];
            for t2 in 0..n_time {
                if !usable[[p, t2]] {
                    continue;
                }
                let dev2 = screened[[p, t2]] - mean_traj[t2];
                cov[[t1, t2]] += dev1 * dev2;
                pair_counts[[t1, t2]] += 1.0;
            }
        }
    }

    for t1 in 0..n_time {
        for t2 in 0..n_time {
            if pair_counts[[t1, t2]] > 1.0 {
                cov[[t1, t2]] /= pair_counts[[t1, t2]] - 1.0;
            }
        }
    }

    for t in 0..n_time {
        cov[[t, t]] += 1e-4;
    }

    let inv_cov = invert_matrix_ref(&cov)?;

    let mut mahalanobis_distance = Vec::with_capacity(n_profiles);
    for p in 0..n_profiles {
        let mut dev = Array1::<f64>::zeros(n_time);
        for t in 0..n_time {
            if usable[[p, t]] {
                dev[t] = screened[[p, t]] - mean_traj[t];
            }
        }
        let mut d2 = 0.0;
        for t1 in 0..n_time {
            for t2 in 0..n_time {
                d2 += dev[t1] * inv_cov[[t1, t2]] * dev[t2];
            }
        }
        mahalanobis_distance.push(d2.max(0.0).sqrt());
    }

    let mut sorted = mahalanobis_distance.clone();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
    // Linear-interpolated quantile (the same definition Tier 1 IQR and Tier 3 use). A rounded
    // order statistic here agreed with the tensor engine only when (n - 1) * q is an integer.
    let cutoff = quantile_ref(&sorted, threshold_quantile);
    let flagged_profiles: Vec<bool> = mahalanobis_distance.iter().map(|&d| d > cutoff).collect();
    Ok((mahalanobis_distance, flagged_profiles, cutoff))
}

/// Max absolute LOTO AUC swing per profile, by brute-force recomputation. Per profile and
/// independent of any cohort.
pub(crate) fn max_loto_swings_reference(
    engine: &ReferenceEngine,
    batch: &BatchInput,
    exposure: &ExposureSpec,
) -> Result<Vec<f64>, String> {
    let (n_profiles, n_time) = batch.concentration.dim();

    // LOTO max AUC swing under the exposure policy, by brute-force recomputation.
    let prepared =
        engine.apply_conventional_policies(batch, &exposure.blq, exposure.missingness)?;
    let integration = exposure.effective_integration();
    let loto = auc_loto_reference(engine, &prepared.batch, &integration);
    let mut max_loto_auc_swing = Vec::with_capacity(n_profiles);
    for p in 0..n_profiles {
        let usable_cells: Vec<usize> = (0..n_time)
            .filter(|&t| {
                let b = &prepared.batch;
                b.observed[[p, t]]
                    && !b.structural[[p, t]]
                    && !b.blq[[p, t]]
                    && !b.missing[[p, t]]
                    && !b.excluded[[p, t]]
            })
            .collect();
        let mut max_swing = 0.0f64;
        if usable_cells.len() > 2 {
            for &t in &usable_cells {
                max_swing = max_swing.max(loto[[p, t]].abs());
            }
        }
        max_loto_auc_swing.push(max_swing);
    }
    Ok(max_loto_auc_swing)
}

#[allow(clippy::approx_constant)]
fn dixon_q_reference(n: usize, alpha: f64) -> f64 {
    if alpha <= 0.015 {
        match n {
            3 => 0.988,
            4 => 0.889,
            5 => 0.780,
            6 => 0.698,
            7 => 0.637,
            8 => 0.590,
            9 => 0.555,
            10 => 0.527,
            _ => 0.450,
        }
    } else if alpha <= 0.07 {
        match n {
            3 => 0.941,
            4 => 0.765,
            5 => 0.642,
            6 => 0.560,
            7 => 0.507,
            8 => 0.468,
            9 => 0.437,
            10 => 0.412,
            _ => 0.350,
        }
    } else {
        match n {
            3 => 0.886,
            4 => 0.679,
            5 => 0.557,
            6 => 0.482,
            7 => 0.434,
            8 => 0.399,
            9 => 0.370,
            10 => 0.349,
            _ => 0.300,
        }
    }
}

fn grubbs_reference(n: usize, alpha: f64) -> f64 {
    if n < 3 {
        return 1.15;
    }
    let p = alpha / (2.0 * n as f64);
    let df = n - 2;
    let z = if p < 0.5 {
        let t = (-2.0 * p.ln()).sqrt();
        -(t - (2.515517 + 0.802853 * t + 0.010328 * t * t)
            / (1.0 + 1.432788 * t + 0.189269 * t * t + 0.001308 * t * t * t))
    } else {
        let t = (-2.0 * (1.0 - p).ln()).sqrt();
        t - (2.515517 + 0.802853 * t + 0.010328 * t * t)
            / (1.0 + 1.432788 * t + 0.189269 * t * t + 0.001308 * t * t * t)
    };
    let d = df as f64;
    let t_q = z + (z.powi(3) + z) / (4.0 * d);
    let n_f = n as f64;
    (n_f - 1.0) / (n_f.sqrt()) * (t_q.powi(2) / (d + t_q.powi(2))).sqrt()
}

fn invert_matrix_ref(mat: &Array2<f64>) -> Result<Array2<f64>, String> {
    let (n, m) = mat.dim();
    if n != m {
        return Err("matrix must be square to invert".into());
    }
    let mut a = mat.clone();
    let mut inv = Array2::<f64>::eye(n);

    for i in 0..n {
        let mut pivot = a[[i, i]];
        let mut pivot_row = i;
        for k in (i + 1)..n {
            if a[[k, i]].abs() > pivot.abs() {
                pivot = a[[k, i]];
                pivot_row = k;
            }
        }
        if pivot.abs() < 1e-15 {
            return Err("matrix is singular".into());
        }
        if pivot_row != i {
            for j in 0..n {
                let tmp_a = a[[i, j]];
                a[[i, j]] = a[[pivot_row, j]];
                a[[pivot_row, j]] = tmp_a;

                let tmp_inv = inv[[i, j]];
                inv[[i, j]] = inv[[pivot_row, j]];
                inv[[pivot_row, j]] = tmp_inv;
            }
        }
        let diag = a[[i, i]];
        for j in 0..n {
            a[[i, j]] /= diag;
            inv[[i, j]] /= diag;
        }
        for k in 0..n {
            if k != i {
                let factor = a[[k, i]];
                for j in 0..n {
                    a[[k, j]] -= factor * a[[i, j]];
                    inv[[k, j]] -= factor * inv[[i, j]];
                }
            }
        }
    }

    Ok(inv)
}

fn median_slice_ref(slice: &[f64]) -> f64 {
    let n = slice.len();
    if n == 0 {
        return 0.0;
    }
    if n % 2 == 1 {
        slice[n / 2]
    } else {
        0.5 * (slice[n / 2 - 1] + slice[n / 2])
    }
}

fn quantile_ref(sorted: &[f64], q: f64) -> f64 {
    let n = sorted.len();
    if n == 0 {
        return 0.0;
    }
    if n == 1 {
        return sorted[0];
    }
    let pos = q * (n - 1) as f64;
    let base = pos.floor() as usize;
    let rest = pos - base as f64;
    if base + 1 < n {
        sorted[base] + rest * (sorted[base + 1] - sorted[base])
    } else {
        sorted[base]
    }
}

/// Profile-wise reference implementation of scalar metric outlier screening.
///
/// Under `OutlierScale::Log`, `clean_mean`/`clean_sd` are computed on `ln(value)`; a
/// non-positive metric value cannot be logged and is excluded from fence-fitting for that
/// run, never flagged (see `screening_value_reference`).
pub fn screen_metric_outliers_reference(
    metric_values: &[f64],
    profile_ids: &[ProfileId],
    metric: MetricId,
    rules: &[PointOutlierRule],
    scale: OutlierScale,
) -> Result<MetricOutlierReport, String> {
    if metric_values.is_empty() {
        return Err("metric_values cannot be empty".into());
    }

    // orig_idx[k] maps the k-th screened (transformed) value back to its position in
    // `metric_values`/`profile_ids`, so triggers can report the raw metric value.
    let mut orig_idx: Vec<usize> = Vec::new();
    let mut vals: Vec<f64> = Vec::new();
    for (i, &raw) in metric_values.iter().enumerate() {
        if let Some(v) = screening_value_reference(raw, scale) {
            orig_idx.push(i);
            vals.push(v);
        }
    }
    let n = vals.len();

    let mut outlier_indices = Vec::new();
    let mut triggers = Vec::new();

    let mut sum = 0.0;
    for &v in &vals {
        sum += v;
    }
    let mean = if n > 0 { sum / n as f64 } else { 0.0 };
    let mut sum_sq = 0.0;
    for &v in &vals {
        sum_sq += (v - mean).powi(2);
    }
    let var = if n > 1 { sum_sq / (n - 1) as f64 } else { 0.0 };
    let sd = var.sqrt();

    let mut sorted = vals.clone();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let med = median_slice_ref(&sorted);
    let mut abs_devs: Vec<f64> = sorted.iter().map(|&x| (x - med).abs()).collect();
    abs_devs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mad = median_slice_ref(&abs_devs);
    let scale_mad = 1.4826 * mad;

    let q1 = quantile_ref(&sorted, 0.25);
    let q3 = quantile_ref(&sorted, 0.75);
    let iqr = q3 - q1;

    for &rule in rules {
        match rule {
            PointOutlierRule::ZScore { threshold } => {
                if sd > 1e-12 {
                    for (k, &v) in vals.iter().enumerate() {
                        let i = orig_idx[k];
                        let z = (v - mean).abs() / sd;
                        if z > threshold {
                            if !outlier_indices.contains(&i) {
                                outlier_indices.push(i);
                            }
                            triggers.push(MetricOutlierTrigger {
                                profile_index: i,
                                profile_id: profile_ids
                                    .get(i)
                                    .cloned()
                                    .unwrap_or_else(|| ProfileId(format!("P{i}"))),
                                metric,
                                value: metric_values[i],
                                rule: format!("ZScore(threshold={threshold})"),
                                test_statistic: z,
                                threshold,
                            });
                        }
                    }
                }
            }
            PointOutlierRule::RobustMad { threshold } => {
                if scale_mad > 1e-12 {
                    for (k, &v) in vals.iter().enumerate() {
                        let i = orig_idx[k];
                        let z = (v - med).abs() / scale_mad;
                        if z > threshold {
                            if !outlier_indices.contains(&i) {
                                outlier_indices.push(i);
                            }
                            triggers.push(MetricOutlierTrigger {
                                profile_index: i,
                                profile_id: profile_ids
                                    .get(i)
                                    .cloned()
                                    .unwrap_or_else(|| ProfileId(format!("P{i}"))),
                                metric,
                                value: metric_values[i],
                                rule: format!("RobustMad(threshold={threshold})"),
                                test_statistic: z,
                                threshold,
                            });
                        }
                    }
                }
            }
            PointOutlierRule::TukeyIqr { multiplier } => {
                if iqr > 1e-12 {
                    let f_low = q1 - multiplier * iqr;
                    let f_high = q3 + multiplier * iqr;
                    for (k, &v) in vals.iter().enumerate() {
                        let i = orig_idx[k];
                        if v < f_low || v > f_high {
                            let stat = if v < f_low {
                                (f_low - v) / iqr
                            } else {
                                (v - f_high) / iqr
                            };
                            if !outlier_indices.contains(&i) {
                                outlier_indices.push(i);
                            }
                            triggers.push(MetricOutlierTrigger {
                                profile_index: i,
                                profile_id: profile_ids
                                    .get(i)
                                    .cloned()
                                    .unwrap_or_else(|| ProfileId(format!("P{i}"))),
                                metric,
                                value: metric_values[i],
                                rule: format!("TukeyIqr(multiplier={multiplier})"),
                                test_statistic: stat,
                                threshold: multiplier,
                            });
                        }
                    }
                }
            }
            PointOutlierRule::DixonsQ { alpha } => {
                if (3..=30).contains(&n) {
                    let range = sorted[n - 1] - sorted[0];
                    if range > 1e-12 {
                        let q_low = (sorted[1] - sorted[0]) / range;
                        let q_high = (sorted[n - 1] - sorted[n - 2]) / range;
                        let q_crit = dixon_q_reference(n, alpha);

                        if q_low > q_crit {
                            let outlier_val = sorted[0];
                            if let Some(k) =
                                vals.iter().position(|&x| (x - outlier_val).abs() < 1e-12)
                            {
                                let i = orig_idx[k];
                                if !outlier_indices.contains(&i) {
                                    outlier_indices.push(i);
                                }
                                triggers.push(MetricOutlierTrigger {
                                    profile_index: i,
                                    profile_id: profile_ids
                                        .get(i)
                                        .cloned()
                                        .unwrap_or_else(|| ProfileId(format!("P{i}"))),
                                    metric,
                                    value: metric_values[i],
                                    rule: format!("DixonsQ(alpha={alpha})"),
                                    test_statistic: q_low,
                                    threshold: q_crit,
                                });
                            }
                        }
                        if q_high > q_crit {
                            let outlier_val = sorted[n - 1];
                            if let Some(k) =
                                vals.iter().position(|&x| (x - outlier_val).abs() < 1e-12)
                            {
                                let i = orig_idx[k];
                                if !outlier_indices.contains(&i) {
                                    outlier_indices.push(i);
                                }
                                triggers.push(MetricOutlierTrigger {
                                    profile_index: i,
                                    profile_id: profile_ids
                                        .get(i)
                                        .cloned()
                                        .unwrap_or_else(|| ProfileId(format!("P{i}"))),
                                    metric,
                                    value: metric_values[i],
                                    rule: format!("DixonsQ(alpha={alpha})"),
                                    test_statistic: q_high,
                                    threshold: q_crit,
                                });
                            }
                        }
                    }
                }
            }
            PointOutlierRule::Grubbs { alpha } => {
                if n >= 3 && sd > 1e-12 {
                    let g_crit = grubbs_reference(n, alpha);
                    for (k, &v) in vals.iter().enumerate() {
                        let i = orig_idx[k];
                        let g = (v - mean).abs() / sd;
                        if g > g_crit {
                            if !outlier_indices.contains(&i) {
                                outlier_indices.push(i);
                            }
                            triggers.push(MetricOutlierTrigger {
                                profile_index: i,
                                profile_id: profile_ids
                                    .get(i)
                                    .cloned()
                                    .unwrap_or_else(|| ProfileId(format!("P{i}"))),
                                metric,
                                value: metric_values[i],
                                rule: format!("Grubbs(alpha={alpha})"),
                                test_statistic: g,
                                threshold: g_crit,
                            });
                        }
                    }
                }
            }
            PointOutlierRule::KineticCurvature { .. } => {}
        }
    }

    outlier_indices.sort();
    Ok(MetricOutlierReport {
        metric,
        outlier_indices,
        triggers,
        clean_mean: mean,
        clean_sd: sd,
    })
}

/// Profile-wise reference implementation of crossover delta outlier screening.
#[allow(clippy::needless_range_loop)]
pub fn screen_crossover_delta_outliers_reference(
    engine: &ReferenceEngine,
    batch: &BatchInput,
    design: &CrossoverDesignSpec,
    metric: MetricId,
    rules: &[PointOutlierRule],
    exposure: &ExposureSpec,
) -> Result<CrossoverDeltaOutlierReport, String> {
    let n_profiles = batch.concentration.dim().0;
    let n_subjects = design.subject_sequence.len();
    if !matches!(metric, MetricId::Cmax | MetricId::AucLast) {
        return Err(format!(
            "crossover delta screening supports the cmax and auclast metrics, not {metric:?}"
        ));
    }
    let values = engine.profile_metric_values(batch, metric, exposure)?;
    if values.iter().any(|&v| v <= 0.0 || !v.is_finite()) {
        return Err("all profiles must have strictly positive quantifiable exposure".into());
    }
    let log_vals: Vec<f64> = values.iter().map(|v| v.ln()).collect();

    let mut subject_deltas = Vec::with_capacity(n_subjects);
    let mut seq0_subj = Vec::new();
    let mut seq1_subj = Vec::new();
    let first = crate::bioequivalence::first_profile_by_subject_period(
        &design.profile_subject,
        &design.profile_period,
        n_profiles,
    );

    for s in 0..n_subjects {
        let seq = design.subject_sequence[s];
        let p0 = first.get(&(s, 0)).copied();
        let p1 = first.get(&(s, 1)).copied();
        if let (Some(p0), Some(p1)) = (p0, p1) {
            let d = 0.5 * (log_vals[p1] - log_vals[p0]);
            subject_deltas.push(d);
            if seq == 0 {
                seq0_subj.push(s);
            } else {
                seq1_subj.push(s);
            }
        } else {
            subject_deltas.push(0.0);
        }
    }

    let n0 = seq0_subj.len().max(1);
    let n1 = seq1_subj.len().max(1);
    let mean_d0 = seq0_subj.iter().map(|&s| subject_deltas[s]).sum::<f64>() / n0 as f64;
    let mean_d1 = seq1_subj.iter().map(|&s| subject_deltas[s]).sum::<f64>() / n1 as f64;

    let mut residuals = vec![0.0f64; n_subjects];
    for &s in &seq0_subj {
        residuals[s] = subject_deltas[s] - mean_d0;
    }
    for &s in &seq1_subj {
        residuals[s] = subject_deltas[s] - mean_d1;
    }

    let pseudo_ids: Vec<ProfileId> = (0..n_subjects)
        .map(|s| ProfileId(format!("Subject_{s}")))
        .collect();

    // Residuals are already log-scale crossover contrasts (0.5 * (ln Y1 - ln Y0)); screen
    // them directly rather than logging a second time.
    let res_report = screen_metric_outliers_reference(
        &residuals,
        &pseudo_ids,
        metric,
        rules,
        OutlierScale::Identity,
    )?;

    Ok(CrossoverDeltaOutlierReport {
        metric,
        flagged_subjects: res_report.outlier_indices,
        subject_deltas,
        sequence_mean_deltas: vec![mean_d0, mean_d1],
        bivariate_mahalanobis_distances: None,
        triggers: res_report.triggers,
    })
}

/// Profile-wise reference implementation of metric sensitivity and LOTO impacts for
/// `Cmax`, `Tmax` or `AUClast`, independently mirroring
/// `opnca_tensor_engine::outliers::compute_metric_sensitivity_and_loto`. `AUClast`
/// derivatives come from a per-profile segment walk and its LOTO deltas from brute-force
/// recomputation under `exposure`. Cells flagged BLQ in the raw batch carry zero
/// sensitivity.
pub fn compute_metric_sensitivity_and_loto_reference(
    engine: &ReferenceEngine,
    batch: &BatchInput,
    metric: MetricId,
    exposure: &ExposureSpec,
) -> Result<MetricSensitivityReport, String> {
    if !matches!(metric, MetricId::Cmax | MetricId::Tmax | MetricId::AucLast) {
        return Err(format!(
            "sensitivity analysis supports the cmax, tmax and auclast metrics, not {metric:?}"
        ));
    }
    let prepared =
        engine.apply_conventional_policies(batch, &exposure.blq, exposure.missingness)?;
    let pb = &prepared.batch;
    let integration = exposure.effective_integration();
    let (n_profiles, n_time) = pb.concentration.dim();
    let mut point_derivs = Array2::<f64>::zeros((n_profiles, n_time));
    let mut loto_impacts = Array2::<f64>::zeros((n_profiles, n_time));
    let mut max_lev_time_indices = Vec::with_capacity(n_profiles);

    if metric == MetricId::AucLast {
        point_derivs = auc_derivatives_reference(pb, &integration);
        loto_impacts = auc_loto_reference(engine, pb, &integration);
    }

    for p in 0..n_profiles {
        let mut active = Vec::new();
        for t in 0..n_time {
            let usable = pb.observed[[p, t]]
                && !pb.structural[[p, t]]
                && !pb.blq[[p, t]]
                && !pb.missing[[p, t]]
                && !pb.excluded[[p, t]];
            if usable {
                active.push(t);
            }
        }
        if active.is_empty() {
            max_lev_time_indices.push(0);
            continue;
        }

        if metric == MetricId::AucLast {
            let mut best_t = active[0];
            let mut max_val = 0.0f64;
            for &t in &active {
                if batch.blq[[p, t]] {
                    point_derivs[[p, t]] = 0.0;
                    loto_impacts[[p, t]] = 0.0;
                }
                if loto_impacts[[p, t]].abs() > max_val {
                    max_val = loto_impacts[[p, t]].abs();
                    best_t = t;
                }
            }
            max_lev_time_indices.push(best_t);
            continue;
        }

        let mut max_c = -1.0;
        let mut max_t = active[0];
        for &t in &active {
            let c = pb.concentration[[p, t]];
            if c > max_c {
                max_c = c;
                max_t = t;
            }
        }
        // Tmax is a selection (argmax time), not a smooth function of every
        // concentration: per-point derivatives and LOTO deltas stay at their zero
        // default. The argmax index is still reported for reference.
        if metric == MetricId::Cmax && !batch.blq[[p, max_t]] {
            point_derivs[[p, max_t]] = 1.0;
            for &t in &active {
                if batch.blq[[p, t]] {
                    continue;
                }
                let mut other_max = 0.0f64;
                for &j in &active {
                    if j != t {
                        other_max = other_max.max(pb.concentration[[p, j]]);
                    }
                }
                loto_impacts[[p, t]] = max_c - other_max;
            }
        }
        max_lev_time_indices.push(max_t);
    }

    Ok(MetricSensitivityReport {
        metric,
        point_derivatives: point_derivs,
        loto_delta_impacts: loto_impacts,
        max_leverage_time_indices: max_lev_time_indices,
    })
}

/// Profile-wise reference implementation of design-independent cohort bias-sensitivity,
/// independently mirroring `opnca_tensor_engine::outliers::compute_cohort_mean_sensitivity`.
pub fn compute_cohort_mean_sensitivity_reference(
    engine: &ReferenceEngine,
    batch: &BatchInput,
    metric: MetricId,
    exposure: &ExposureSpec,
) -> Result<CohortMeanSensitivityReport, String> {
    let (n_profiles, n_time) = batch.concentration.dim();
    if n_profiles < 2 {
        return Err("cohort mean sensitivity requires at least 2 profiles".into());
    }
    let mean_kind = default_mean_kind_for_metric(metric);
    let sens = compute_metric_sensitivity_and_loto_reference(engine, batch, metric, exposure)?;
    let profile_vals = engine.profile_metric_values(batch, metric, exposure)?;
    if profile_vals.iter().any(|v| !v.is_finite()) {
        return Err("every profile needs a quantifiable value for cohort sensitivity".into());
    }

    if mean_kind == MeanKind::Geometric && profile_vals.iter().any(|&v| v <= 0.0 || !v.is_finite())
    {
        return Err(
            "all profiles must have strictly positive quantifiable exposure for geometric-mean sensitivity"
                .into(),
        );
    }

    let n = n_profiles as f64;
    let cohort_mean = match mean_kind {
        MeanKind::Geometric => {
            let mut sum_log = 0.0;
            for &v in &profile_vals {
                sum_log += v.ln();
            }
            (sum_log / n).exp()
        }
        MeanKind::Arithmetic => {
            let mut sum = 0.0;
            for &v in &profile_vals {
                sum += v;
            }
            sum / n
        }
    };

    let mut d_mean_d_conc = Array2::<f64>::zeros((n_profiles, n_time));
    let mut entries = Vec::new();
    for p in 0..n_profiles {
        for t in 0..n_time {
            let d_metric_d_c = sens.point_derivatives[[p, t]];
            if d_metric_d_c == 0.0 {
                continue;
            }
            let d = match mean_kind {
                MeanKind::Geometric => {
                    cohort_mean * (1.0 / n) * (1.0 / profile_vals[p]) * d_metric_d_c
                }
                MeanKind::Arithmetic => (1.0 / n) * d_metric_d_c,
            };
            d_mean_d_conc[[p, t]] = d;
            entries.push(SampleInfluenceEntry {
                profile_index: p,
                profile_id: batch.metadata.profile_ids[p].clone(),
                time_index: t,
                actual_time: batch.actual_time[[p, t]],
                concentration: batch.concentration[[p, t]],
                d_gmr_d_conc: d,
                d_ci_width_d_conc: 0.0,
                leverage_score: d.abs(),
            });
        }
    }

    entries.sort_by(|a, b| b.leverage_score.partial_cmp(&a.leverage_score).unwrap());
    entries.truncate(20);

    Ok(CohortMeanSensitivityReport {
        metric,
        mean_kind,
        cohort_mean,
        d_mean_d_conc,
        top_influential_samples: entries,
    })
}
