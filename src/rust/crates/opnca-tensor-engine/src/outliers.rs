//! Tensor-native outlier and anomaly detection routines.
//!
//! Evaluates multi-tiered outlier criteria across whole-batch tensors without
//! profile-wise loops:
//! 1. Observation-level statistical screening (Z-score, Robust MAD, Tukey IQR,
//!    Dixon's Q, Grubbs, kinetic curvature) per scheduled occasion.
//! 2. Trajectory-level regularized Mahalanobis distance and APSO leave-one-out leverage.

use ndarray::{Array1, Array2};
use opnca_backend_api::FusedNcaKernels;
use opnca_policy::ExposureSpec;
use opnca_types::{
    default_mean_kind_for_metric, BatchInput, CohortMeanSensitivityReport,
    CrossoverDeltaOutlierReport, CrossoverDesignSpec, MeanKind, MetricId, MetricOutlierReport,
    MetricOutlierTrigger, MetricSensitivityReport, ObservationOutlierReport, OutlierScale,
    PointOutlierRule, PointRuleTrigger, ProfileId, SampleInfluenceEntry, TrajectoryOutlierReport,
};

use crate::{usable_mask, TensorEngine};

/// Transforms a raw concentration/metric value for outlier screening under `scale`.
/// Returns `None` under `Log` scale for a non-positive value (true zero, or a BLQ point not
/// already excluded upstream) — such a point cannot be logged and is excluded from that
/// screening run's fence-fitting rather than corrupting the statistics with `-inf`/`NaN`.
pub(crate) fn screening_value(raw: f64, scale: OutlierScale) -> Option<f64> {
    match scale {
        // A non-finite value (the metric of a profile with no usable data, for example a
        // fully excluded one) cannot be screened and must not reach the sorts below.
        OutlierScale::Identity => raw.is_finite().then_some(raw),
        OutlierScale::Log => {
            if raw > 0.0 && raw.is_finite() {
                Some(raw.ln())
            } else {
                None
            }
        }
    }
}

/// Screens individual observations across the batch tensor using configured rules.
#[allow(clippy::manual_range_contains)]
pub fn screen_observation_outliers(
    batch: &BatchInput,
    rules: &[PointOutlierRule],
    scale: OutlierScale,
) -> Result<ObservationOutlierReport, String> {
    let (n_profiles, n_time) = batch.concentration.dim();
    let usable = usable_mask(batch);

    let mut flagged_mask = Array2::<bool>::from_elem((n_profiles, n_time), false);
    let mut test_statistics = Array2::<f64>::zeros((n_profiles, n_time));
    let mut triggers = Vec::new();

    for &rule in rules {
        match rule {
            PointOutlierRule::ZScore { threshold } => {
                for t in 0..n_time {
                    let mut vals = Vec::new();
                    let mut idxs = Vec::new();
                    for p in 0..n_profiles {
                        if usable[[p, t]] {
                            if let Some(v) = screening_value(batch.concentration[[p, t]], scale) {
                                vals.push(v);
                                idxs.push(p);
                            }
                        }
                    }
                    let k = vals.len();
                    if k < 2 {
                        continue;
                    }
                    let mean = vals.iter().sum::<f64>() / k as f64;
                    let variance =
                        vals.iter().map(|&x| (x - mean).powi(2)).sum::<f64>() / (k - 1) as f64;
                    let std = variance.sqrt();
                    if std <= 1e-12 {
                        continue;
                    }
                    for (&p, &val) in idxs.iter().zip(vals.iter()) {
                        let z = (val - mean).abs() / std;
                        test_statistics[[p, t]] = test_statistics[[p, t]].max(z);
                        if z > threshold {
                            flagged_mask[[p, t]] = true;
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
            PointOutlierRule::RobustMad { threshold } => {
                for t in 0..n_time {
                    let mut vals = Vec::new();
                    let mut idxs = Vec::new();
                    for p in 0..n_profiles {
                        if usable[[p, t]] {
                            if let Some(v) = screening_value(batch.concentration[[p, t]], scale) {
                                vals.push(v);
                                idxs.push(p);
                            }
                        }
                    }
                    let k = vals.len();
                    if k < 2 {
                        continue;
                    }
                    let mut sorted = vals.clone();
                    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
                    let med = median_slice(&sorted);
                    let mut abs_devs: Vec<f64> = sorted.iter().map(|&x| (x - med).abs()).collect();
                    abs_devs.sort_by(|a, b| a.partial_cmp(b).unwrap());
                    let mad = median_slice(&abs_devs);
                    let mad_scale = 1.4826 * mad;
                    if mad_scale <= 1e-12 {
                        continue;
                    }
                    for (&p, &val) in idxs.iter().zip(vals.iter()) {
                        let z = (val - med).abs() / mad_scale;
                        test_statistics[[p, t]] = test_statistics[[p, t]].max(z);
                        if z > threshold {
                            flagged_mask[[p, t]] = true;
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
            PointOutlierRule::TukeyIqr { multiplier } => {
                for t in 0..n_time {
                    let mut vals = Vec::new();
                    let mut idxs = Vec::new();
                    for p in 0..n_profiles {
                        if usable[[p, t]] {
                            if let Some(v) = screening_value(batch.concentration[[p, t]], scale) {
                                vals.push(v);
                                idxs.push(p);
                            }
                        }
                    }
                    let k = vals.len();
                    if k < 4 {
                        continue;
                    }
                    let mut sorted = vals.clone();
                    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
                    let q1 = quantile_sorted(&sorted, 0.25);
                    let q3 = quantile_sorted(&sorted, 0.75);
                    let iqr = q3 - q1;
                    if iqr <= 1e-12 {
                        continue;
                    }
                    let lower = q1 - multiplier * iqr;
                    let upper = q3 + multiplier * iqr;
                    for (&p, &val) in idxs.iter().zip(vals.iter()) {
                        let dev = if val < lower {
                            (lower - val) / iqr
                        } else if val > upper {
                            (val - upper) / iqr
                        } else {
                            0.0
                        };
                        test_statistics[[p, t]] = test_statistics[[p, t]].max(dev);
                        if val < lower || val > upper {
                            flagged_mask[[p, t]] = true;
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
            PointOutlierRule::DixonsQ { alpha } => {
                for t in 0..n_time {
                    // (profile_index, raw_concentration, screening_value)
                    let mut pairs: Vec<(usize, f64, f64)> = Vec::new();
                    for p in 0..n_profiles {
                        if usable[[p, t]] {
                            let raw = batch.concentration[[p, t]];
                            if let Some(v) = screening_value(raw, scale) {
                                pairs.push((p, raw, v));
                            }
                        }
                    }
                    let k = pairs.len();
                    if k < 3 || k > 30 {
                        continue;
                    }
                    pairs.sort_by(|a, b| a.2.partial_cmp(&b.2).unwrap());
                    let range = pairs[k - 1].2 - pairs[0].2;
                    if range <= 1e-12 {
                        continue;
                    }
                    let q_crit = dixon_q_critical_value(k, alpha);

                    // Check upper endpoint
                    let q_high = (pairs[k - 1].2 - pairs[k - 2].2) / range;
                    let (p_high, raw_high, _) = pairs[k - 1];
                    test_statistics[[p_high, t]] = test_statistics[[p_high, t]].max(q_high);
                    if q_high > q_crit {
                        flagged_mask[[p_high, t]] = true;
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

                    // Check lower endpoint
                    let q_low = (pairs[1].2 - pairs[0].2) / range;
                    let (p_low, raw_low, _) = pairs[0];
                    test_statistics[[p_low, t]] = test_statistics[[p_low, t]].max(q_low);
                    if q_low > q_crit {
                        flagged_mask[[p_low, t]] = true;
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
            PointOutlierRule::Grubbs { alpha } => {
                for t in 0..n_time {
                    let mut vals = Vec::new();
                    let mut idxs = Vec::new();
                    for p in 0..n_profiles {
                        if usable[[p, t]] {
                            if let Some(v) = screening_value(batch.concentration[[p, t]], scale) {
                                vals.push(v);
                                idxs.push(p);
                            }
                        }
                    }
                    let k = vals.len();
                    if k < 3 {
                        continue;
                    }
                    let mean = vals.iter().sum::<f64>() / k as f64;
                    let variance =
                        vals.iter().map(|&x| (x - mean).powi(2)).sum::<f64>() / (k - 1) as f64;
                    let std = variance.sqrt();
                    if std <= 1e-12 {
                        continue;
                    }
                    let g_crit = grubbs_critical_value(k, alpha);
                    for (&p, &val) in idxs.iter().zip(vals.iter()) {
                        let g = (val - mean).abs() / std;
                        test_statistics[[p, t]] = test_statistics[[p, t]].max(g);
                        if g > g_crit {
                            flagged_mask[[p, t]] = true;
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
            PointOutlierRule::KineticCurvature { max_curvature } => {
                for p in 0..n_profiles {
                    for t in 1..(n_time - 1) {
                        if usable[[p, t - 1]] && usable[[p, t]] && usable[[p, t + 1]] {
                            let t_prev = batch.actual_time[[p, t - 1]];
                            let t_curr = batch.actual_time[[p, t]];
                            let t_next = batch.actual_time[[p, t + 1]];
                            let dt = t_next - t_prev;
                            let sv_prev = screening_value(batch.concentration[[p, t - 1]], scale);
                            let sv_curr = screening_value(batch.concentration[[p, t]], scale);
                            let sv_next = screening_value(batch.concentration[[p, t + 1]], scale);
                            if let (Some(c_prev), Some(c_curr), Some(c_next)) =
                                (sv_prev, sv_curr, sv_next)
                            {
                                if dt > 1e-6 {
                                    let second_diff = (c_next - 2.0 * c_curr + c_prev).abs();
                                    let curvature = second_diff / (0.5 * dt).powi(2);
                                    test_statistics[[p, t]] =
                                        test_statistics[[p, t]].max(curvature);
                                    if curvature > max_curvature {
                                        flagged_mask[[p, t]] = true;
                                        triggers.push(PointRuleTrigger {
                                            profile_index: p,
                                            profile_id: batch.metadata.profile_ids[p].clone(),
                                            time_index: t,
                                            actual_time: t_curr,
                                            concentration: batch.concentration[[p, t]],
                                            rule: format!(
                                                "KineticCurvature(max_curvature={max_curvature})"
                                            ),
                                            test_statistic: curvature,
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
        .map(|p| (0..n_time).filter(|&t| flagged_mask[[p, t]]).count())
        .collect();

    Ok(ObservationOutlierReport {
        flagged_mask,
        test_statistics,
        flags_per_profile,
        triggers,
    })
}

/// Computes trajectory-level Mahalanobis distance across the batch.
///
/// The Mahalanobis screen works on the raw usable observations. The leave-one-timepoint-out
/// AUC swing reported alongside it follows the exposure integration in `exposure` (see
/// [`crate::auc_sensitivity`]), so it describes the same AUC `calculate` reports.
pub fn detect_trajectory_outliers<B>(
    engine: &TensorEngine<B>,
    batch: &BatchInput,
    threshold_quantile: f64,
    scale: OutlierScale,
    exposure: &ExposureSpec,
) -> Result<TrajectoryOutlierReport, String>
where
    B: FusedNcaKernels<
        FloatTensor = Array2<f64>,
        BoolTensor = Array2<bool>,
        IndexTensor = Array2<i64>,
    >,
{
    let n_profiles = batch.concentration.nrows();
    if n_profiles < 3 {
        return Err("trajectory outlier detection requires at least 3 profiles".into());
    }
    let screen = mahalanobis_screen(batch, threshold_quantile, scale)?;
    let max_loto_auc_swing = max_loto_auc_swings(engine, batch, exposure)?;

    Ok(TrajectoryOutlierReport {
        mahalanobis_distance: screen.distance,
        flagged_profiles: screen.flagged,
        max_loto_auc_swing,
    })
}

/// Tier 2 Mahalanobis screen of one cohort: per-profile distances, the flags against the
/// cohort's own `threshold_quantile` cutoff, and that cutoff.
pub(crate) struct MahalanobisScreen {
    pub(crate) distance: Vec<f64>,
    pub(crate) flagged: Vec<bool>,
    pub(crate) cutoff: f64,
}

pub(crate) fn mahalanobis_screen(
    batch: &BatchInput,
    threshold_quantile: f64,
    scale: OutlierScale,
) -> Result<MahalanobisScreen, String> {
    let (n_profiles, n_time) = batch.concentration.dim();

    let base_usable = usable_mask(batch);

    // Points that pass `usable_mask` but can't be transformed under `scale` (a true zero
    // under Log) are excluded here too: `screened[[p,t]] = 0.0` and `usable[[p,t]] = false`,
    // so they contribute no deviation to the trajectory mean/covariance, matching how an
    // ordinarily-unusable point is already treated.
    let mut usable = Array2::<bool>::from_elem((n_profiles, n_time), false);
    let mut screened = Array2::<f64>::zeros((n_profiles, n_time));
    for p in 0..n_profiles {
        for t in 0..n_time {
            if base_usable[[p, t]] {
                if let Some(v) = screening_value(batch.concentration[[p, t]], scale) {
                    usable[[p, t]] = true;
                    screened[[p, t]] = v;
                }
            }
        }
    }

    // Compute mean trajectory
    let mut mean_traj = Array1::<f64>::zeros(n_time);
    let mut count_traj = Array1::<f64>::zeros(n_time);
    for p in 0..n_profiles {
        for t in 0..n_time {
            if usable[[p, t]] {
                mean_traj[t] += screened[[p, t]];
                count_traj[t] += 1.0;
            }
        }
    }
    for t in 0..n_time {
        if count_traj[t] > 0.0 {
            mean_traj[t] /= count_traj[t];
        }
    }

    // Compute sample covariance matrix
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

    // Regularize covariance diagonal
    let lambda = 1e-4;
    for t in 0..n_time {
        cov[[t, t]] += lambda;
    }

    // Invert regularized covariance matrix using Gauss-Jordan elimination
    let inv_cov = invert_matrix(&cov)?;

    // Compute Mahalanobis distance per profile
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

    // Determine threshold
    let mut sorted_dists = mahalanobis_distance.clone();
    sorted_dists.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let cutoff = quantile_sorted(&sorted_dists, threshold_quantile);
    let flagged_profiles: Vec<bool> = mahalanobis_distance.iter().map(|&d| d > cutoff).collect();
    Ok(MahalanobisScreen {
        distance: mahalanobis_distance,
        flagged: flagged_profiles,
        cutoff,
    })
}

/// Leave-one-timepoint-out (LOTO) max absolute AUC swing per profile under the exposure
/// policy. Per profile and independent of any cohort, so it is the same pooled or grouped.
pub(crate) fn max_loto_auc_swings<B>(
    engine: &TensorEngine<B>,
    batch: &BatchInput,
    exposure: &ExposureSpec,
) -> Result<Vec<f64>, String>
where
    B: FusedNcaKernels<
        FloatTensor = Array2<f64>,
        BoolTensor = Array2<bool>,
        IndexTensor = Array2<i64>,
    >,
{
    let (n_profiles, n_time) = batch.concentration.dim();

    // Compute leave-one-timepoint-out (LOTO) max AUC swing under the exposure policy.
    let prepared =
        engine.apply_conventional_policies(batch, &exposure.blq, exposure.missingness)?;
    let loto = engine
        .auc_last_sensitivity(&prepared.batch, &exposure.effective_integration())
        .map_err(|e| e.to_string())?;
    let loto_usable = usable_mask(&prepared.batch);
    let mut max_loto_auc_swing = Vec::with_capacity(n_profiles);
    for p in 0..n_profiles {
        let n_points = (0..n_time).filter(|&t| loto_usable[[p, t]]).count();
        let mut max_swing = 0.0f64;
        if n_points > 2 {
            for t in 0..n_time {
                if loto_usable[[p, t]] {
                    max_swing = max_swing.max(loto.loto_delta[[p, t]].abs());
                }
            }
        }
        max_loto_auc_swing.push(max_swing);
    }
    Ok(max_loto_auc_swing)
}

fn median_slice(sorted: &[f64]) -> f64 {
    let n = sorted.len();
    if n == 0 {
        return 0.0;
    }
    if n % 2 == 1 {
        sorted[n / 2]
    } else {
        0.5 * (sorted[n / 2 - 1] + sorted[n / 2])
    }
}

pub(crate) fn quantile_sorted(sorted: &[f64], q: f64) -> f64 {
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
        sorted[n - 1]
    }
}

/// Critical values for Dixon's Q test (r10 formula, N=3..=30).
#[allow(clippy::approx_constant)]
pub fn dixon_q_critical_value(n: usize, alpha: f64) -> f64 {
    if alpha <= 0.015 {
        // alpha = 0.01
        match n {
            3 => 0.988,
            4 => 0.889,
            5 => 0.780,
            6 => 0.698,
            7 => 0.637,
            8 => 0.590,
            9 => 0.555,
            10 => 0.527,
            11 => 0.505,
            12 => 0.487,
            13 => 0.471,
            14 => 0.458,
            15 => 0.446,
            16 => 0.437,
            17 => 0.428,
            18 => 0.420,
            19 => 0.413,
            20 => 0.407,
            _ => 0.400,
        }
    } else if alpha <= 0.07 {
        // alpha = 0.05
        match n {
            3 => 0.941,
            4 => 0.765,
            5 => 0.642,
            6 => 0.560,
            7 => 0.507,
            8 => 0.468,
            9 => 0.437,
            10 => 0.412,
            11 => 0.392,
            12 => 0.376,
            13 => 0.361,
            14 => 0.349,
            15 => 0.338,
            16 => 0.329,
            17 => 0.320,
            18 => 0.313,
            19 => 0.306,
            20 => 0.300,
            _ => 0.290,
        }
    } else {
        // alpha = 0.10
        match n {
            3 => 0.886,
            4 => 0.679,
            5 => 0.557,
            6 => 0.482,
            7 => 0.434,
            8 => 0.399,
            9 => 0.370,
            10 => 0.349,
            11 => 0.332,
            12 => 0.318,
            13 => 0.305,
            14 => 0.295,
            15 => 0.286,
            16 => 0.277,
            17 => 0.269,
            18 => 0.263,
            19 => 0.258,
            20 => 0.252,
            _ => 0.240,
        }
    }
}

/// Critical values for Grubbs' test using Student-t distribution approximation.
pub fn grubbs_critical_value(n: usize, alpha: f64) -> f64 {
    if n < 3 {
        return 1.15;
    }
    let p = alpha / (2.0 * n as f64);
    let df = n - 2;
    let t = t_quantile_approx(1.0 - p, df);
    let n_f = n as f64;
    (n_f - 1.0) / (n_f.sqrt()) * (t.powi(2) / (df as f64 + t.powi(2))).sqrt()
}

fn t_quantile_approx(p: f64, df: usize) -> f64 {
    let z = normal_quantile(p);
    let d = df as f64;
    z + (z.powi(3) + z) / (4.0 * d)
}

fn normal_quantile(p: f64) -> f64 {
    let p = p.clamp(1e-7, 1.0 - 1e-7);
    if p < 0.5 {
        -rational_approx((-2.0 * p.ln()).sqrt())
    } else {
        rational_approx((-2.0 * (1.0 - p).ln()).sqrt())
    }
}

fn rational_approx(t: f64) -> f64 {
    let c0 = 2.515517;
    let c1 = 0.802853;
    let c2 = 0.010328;
    let d1 = 1.432788;
    let d2 = 0.189269;
    let d3 = 0.001308;
    t - ((c2 * t + c1) * t + c0) / (((d3 * t + d2) * t + d1) * t + 1.0)
}

fn invert_matrix(mat: &Array2<f64>) -> Result<Array2<f64>, String> {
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
            return Err("matrix is singular or ill-conditioned".into());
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

/// Screens scalar metric values across subjects for statistical outliers.
///
/// Under [`OutlierScale::Log`], `clean_mean`/`clean_sd` are computed on `ln(value)` (so
/// `clean_mean.exp()` recovers the geometric mean); a non-positive metric value (e.g. an
/// all-BLQ subject's AUC of `0.0`) cannot be logged and is excluded from fence-fitting for
/// that run, never flagged.
pub fn screen_metric_outliers(
    metric_values: &[f64],
    profile_ids: &[ProfileId],
    metric: MetricId,
    rules: &[PointOutlierRule],
    scale: OutlierScale,
) -> Result<MetricOutlierReport, String> {
    if metric_values.is_empty() {
        return Err("metric_values slice cannot be empty".into());
    }

    // orig_idx[k] maps the k-th screened (transformed) value back to its position in
    // `metric_values`/`profile_ids`, so triggers can report the raw metric value.
    let mut orig_idx: Vec<usize> = Vec::new();
    let mut vals: Vec<f64> = Vec::new();
    for (i, &raw) in metric_values.iter().enumerate() {
        if let Some(v) = screening_value(raw, scale) {
            orig_idx.push(i);
            vals.push(v);
        }
    }
    let n = vals.len();

    let mut outlier_set = std::collections::BTreeSet::new();
    let mut triggers = Vec::new();

    let mean = if n > 0 {
        vals.iter().sum::<f64>() / n as f64
    } else {
        0.0
    };
    let var = if n > 1 {
        vals.iter().map(|&x| (x - mean).powi(2)).sum::<f64>() / (n - 1) as f64
    } else {
        0.0
    };
    let sd = var.sqrt();

    let mut sorted = vals.clone();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());

    let med = median_slice(&sorted);
    let abs_devs: Vec<f64> = sorted.iter().map(|&x| (x - med).abs()).collect();
    let mut sorted_devs = abs_devs;
    sorted_devs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mad = median_slice(&sorted_devs);
    let scale_mad = 1.4826 * mad;

    let q1 = quantile_sorted(&sorted, 0.25);
    let q3 = quantile_sorted(&sorted, 0.75);
    let iqr = q3 - q1;

    for &rule in rules {
        match rule {
            PointOutlierRule::ZScore { threshold } => {
                if sd > 1e-12 {
                    for (k, &val) in vals.iter().enumerate() {
                        let i = orig_idx[k];
                        let z = (val - mean).abs() / sd;
                        if z > threshold {
                            outlier_set.insert(i);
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
                    for (k, &val) in vals.iter().enumerate() {
                        let i = orig_idx[k];
                        let z = (val - med).abs() / scale_mad;
                        if z > threshold {
                            outlier_set.insert(i);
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
                    let fence_low = q1 - multiplier * iqr;
                    let fence_high = q3 + multiplier * iqr;
                    for (k, &val) in vals.iter().enumerate() {
                        let i = orig_idx[k];
                        if val < fence_low || val > fence_high {
                            let stat = if val < fence_low {
                                (fence_low - val) / iqr
                            } else {
                                (val - fence_high) / iqr
                            };
                            outlier_set.insert(i);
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
                        let q_crit = dixon_q_critical_value(n, alpha);

                        if q_low > q_crit {
                            let outlier_val = sorted[0];
                            if let Some(k) =
                                vals.iter().position(|&x| (x - outlier_val).abs() < 1e-12)
                            {
                                let i = orig_idx[k];
                                outlier_set.insert(i);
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
                                outlier_set.insert(i);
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
                    let g_crit = grubbs_critical_value(n, alpha);
                    for (k, &val) in vals.iter().enumerate() {
                        let i = orig_idx[k];
                        let g = (val - mean).abs() / sd;
                        if g > g_crit {
                            outlier_set.insert(i);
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

    Ok(MetricOutlierReport {
        metric,
        outlier_indices: outlier_set.into_iter().collect(),
        triggers,
        clean_mean: mean,
        clean_sd: sd,
    })
}

/// Screens within-subject crossover delta exposure shifts (dAUC, dCmax) across sequences.
///
/// Per-profile exposure (`Cmax` or `AUClast`) comes from the production exposure kernel
/// under `exposure`; the screen is therefore on the same estimand `calculate` and
/// bioequivalence report.
pub fn screen_crossover_delta_outliers<B>(
    engine: &TensorEngine<B>,
    batch: &BatchInput,
    design: &CrossoverDesignSpec,
    metric: MetricId,
    rules: &[PointOutlierRule],
    exposure: &ExposureSpec,
) -> Result<CrossoverDeltaOutlierReport, String>
where
    B: FusedNcaKernels<
        FloatTensor = Array2<f64>,
        BoolTensor = Array2<bool>,
        IndexTensor = Array2<i64>,
    >,
{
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

    // Compute subject half-differences d_s = 0.5 * (ln Y_1 - ln Y_0)
    let mut subject_deltas = Vec::with_capacity(n_subjects);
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
            subject_deltas.push(d);
            if seq == 0 {
                seq0_indices.push(s);
            } else {
                seq1_indices.push(s);
            }
        } else {
            subject_deltas.push(0.0);
        }
    }

    let n0 = seq0_indices.len().max(1);
    let n1 = seq1_indices.len().max(1);
    let mean_d0 = seq0_indices.iter().map(|&s| subject_deltas[s]).sum::<f64>() / n0 as f64;
    let mean_d1 = seq1_indices.iter().map(|&s| subject_deltas[s]).sum::<f64>() / n1 as f64;

    // Sequence-centered delta residuals e_s = d_s - mean_d(seq)
    let mut residuals = vec![0.0f64; n_subjects];
    for &s in &seq0_indices {
        residuals[s] = subject_deltas[s] - mean_d0;
    }
    for &s in &seq1_indices {
        residuals[s] = subject_deltas[s] - mean_d1;
    }

    // Screen residuals across subjects
    let pseudo_profile_ids: Vec<ProfileId> = (0..n_subjects)
        .map(|s| ProfileId(format!("Subject_{s}")))
        .collect();

    // Residuals are already log-scale crossover contrasts (0.5 * (ln Y1 - ln Y0)); screen
    // them directly rather than logging a second time.
    let res_report = screen_metric_outliers(
        &residuals,
        &pseudo_profile_ids,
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

/// Computes point-level sensitivity derivatives and exact Leave-One-Timepoint-Out (LOTO)
/// leverage impacts for `Cmax`, `Tmax` or `AUClast`.
///
/// `AUClast` derivatives and LOTO deltas follow the integration rule and conventional
/// BLQ/missingness handling in `exposure` (see [`crate::auc_sensitivity`]). Cells flagged
/// BLQ in the raw batch carry zero sensitivity: their value is policy-substituted, not
/// observed.
pub fn compute_metric_sensitivity_and_loto<B>(
    engine: &TensorEngine<B>,
    batch: &BatchInput,
    metric: MetricId,
    exposure: &ExposureSpec,
) -> Result<MetricSensitivityReport, String>
where
    B: FusedNcaKernels<
        FloatTensor = Array2<f64>,
        BoolTensor = Array2<bool>,
        IndexTensor = Array2<i64>,
    >,
{
    if !matches!(metric, MetricId::Cmax | MetricId::Tmax | MetricId::AucLast) {
        return Err(format!(
            "sensitivity analysis supports the cmax, tmax and auclast metrics, not {metric:?}"
        ));
    }
    let prepared =
        engine.apply_conventional_policies(batch, &exposure.blq, exposure.missingness)?;
    let pb = &prepared.batch;
    let (n_profiles, n_time) = pb.concentration.dim();
    let usable = usable_mask(pb);

    let mut point_derivatives = Array2::<f64>::zeros((n_profiles, n_time));
    let mut loto_delta_impacts = Array2::<f64>::zeros((n_profiles, n_time));
    let mut max_leverage_time_indices = Vec::with_capacity(n_profiles);

    if metric == MetricId::AucLast {
        let sens = engine
            .auc_last_sensitivity(pb, &exposure.effective_integration())
            .map_err(|e| e.to_string())?;
        point_derivatives = sens.d_auc_dc;
        loto_delta_impacts = sens.loto_delta;
        for p in 0..n_profiles {
            for t in 0..n_time {
                if batch.blq[[p, t]] {
                    point_derivatives[[p, t]] = 0.0;
                    loto_delta_impacts[[p, t]] = 0.0;
                }
            }
            let mut max_lev_idx = (0..n_time).find(|&t| usable[[p, t]]).unwrap_or(0);
            let mut max_lev_val = 0.0f64;
            for t in 0..n_time {
                if usable[[p, t]] && loto_delta_impacts[[p, t]].abs() > max_lev_val {
                    max_lev_val = loto_delta_impacts[[p, t]].abs();
                    max_lev_idx = t;
                }
            }
            max_leverage_time_indices.push(max_lev_idx);
        }
    } else {
        for p in 0..n_profiles {
            let active_indices: Vec<usize> = (0..n_time).filter(|&t| usable[[p, t]]).collect();
            if active_indices.is_empty() {
                max_leverage_time_indices.push(0);
                continue;
            }
            let mut max_val = -1.0;
            let mut max_idx = active_indices[0];
            for &t in &active_indices {
                let c = pb.concentration[[p, t]];
                if c > max_val {
                    max_val = c;
                    max_idx = t;
                }
            }
            if metric == MetricId::Cmax && !batch.blq[[p, max_idx]] {
                point_derivatives[[p, max_idx]] = 1.0;
                // LOTO Cmax: Cmax - max_{j != t} C_j
                for &t in &active_indices {
                    if batch.blq[[p, t]] {
                        continue;
                    }
                    let mut sub_max = 0.0f64;
                    for &j in &active_indices {
                        if j != t {
                            sub_max = sub_max.max(pb.concentration[[p, j]]);
                        }
                    }
                    loto_delta_impacts[[p, t]] = max_val - sub_max;
                }
            }
            // Tmax is a selection (argmax time), not a smooth function of every
            // concentration: per-point derivatives and LOTO deltas stay at their zero
            // default. The argmax index is still reported for reference.
            max_leverage_time_indices.push(max_idx);
        }
    }

    Ok(MetricSensitivityReport {
        metric,
        point_derivatives,
        loto_delta_impacts,
        max_leverage_time_indices,
    })
}

/// Computes design-independent cohort bias-sensitivity: how much each individual observation
/// moves the reported cohort summary (geometric mean for most metrics, arithmetic mean for
/// Tmax — see [`default_mean_kind_for_metric`]). Unlike
/// [`crate::bioequivalence::compute_decision_sensitivity`], this requires no crossover design
/// or treatment contrast: it directly generalizes that function's
/// `d_gmr = GMR * subj_weight * d_log_m_d_c` by replacing the crossover-contrast weight
/// `subj_weight` (`±0.5/n_seq`) with the design-independent `1/N`.
pub fn compute_cohort_mean_sensitivity<B>(
    engine: &TensorEngine<B>,
    batch: &BatchInput,
    metric: MetricId,
    exposure: &ExposureSpec,
) -> Result<CohortMeanSensitivityReport, String>
where
    B: FusedNcaKernels<
        FloatTensor = Array2<f64>,
        BoolTensor = Array2<bool>,
        IndexTensor = Array2<i64>,
    >,
{
    let (n_profiles, n_time) = batch.concentration.dim();
    if n_profiles < 2 {
        return Err("cohort mean sensitivity requires at least 2 profiles".into());
    }
    let mean_kind = default_mean_kind_for_metric(metric);
    let sens = compute_metric_sensitivity_and_loto(engine, batch, metric, exposure)?;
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
            let mean_log = profile_vals.iter().map(|&v| v.ln()).sum::<f64>() / n;
            mean_log.exp()
        }
        MeanKind::Arithmetic => profile_vals.iter().sum::<f64>() / n,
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
