//! Profile-wise reference engine implementation for outlier detection.
//!
//! Evaluates point-level rules and trajectory Mahalanobis distances using
//! explicit profile-wise loops for differential testing against the tensor engine.

use ndarray::{Array1, Array2};
use opnca_types::{
    BatchInput, CrossoverDeltaOutlierReport, CrossoverDesignSpec, MetricId, MetricOutlierReport,
    MetricOutlierTrigger, MetricSensitivityReport, ObservationOutlierReport, PointOutlierRule,
    PointRuleTrigger, ProfileId, TrajectoryOutlierReport,
};

/// Profile-wise reference implementation of observation outlier screening.
#[allow(clippy::manual_range_contains)]
pub fn screen_observation_outliers_reference(
    batch: &BatchInput,
    rules: &[PointOutlierRule],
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
                            vals.push(batch.concentration[[p, t]]);
                            prof_idxs.push(p);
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
                                        concentration: v,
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
                            vals.push(batch.concentration[[p, t]]);
                            prof_idxs.push(p);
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
                        let scale = 1.4826 * mad;
                        if scale > 1e-12 {
                            for (&p, &v) in prof_idxs.iter().zip(vals.iter()) {
                                let z = (v - med).abs() / scale;
                                test_stats[[p, t]] = test_stats[[p, t]].max(z);
                                if z > threshold {
                                    flagged[[p, t]] = true;
                                    triggers.push(PointRuleTrigger {
                                        profile_index: p,
                                        profile_id: batch.metadata.profile_ids[p].clone(),
                                        time_index: t,
                                        actual_time: batch.actual_time[[p, t]],
                                        concentration: v,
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
                            vals.push(batch.concentration[[p, t]]);
                            prof_idxs.push(p);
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
                                        concentration: v,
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
                    let mut pairs: Vec<(usize, f64)> = Vec::new();
                    for p in 0..n_profiles {
                        let usable = batch.observed[[p, t]]
                            && !batch.structural[[p, t]]
                            && !batch.blq[[p, t]]
                            && !batch.missing[[p, t]]
                            && !batch.excluded[[p, t]];
                        if usable {
                            pairs.push((p, batch.concentration[[p, t]]));
                        }
                    }
                    let k = pairs.len();
                    if k >= 3 && k <= 30 {
                        pairs.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
                        let range = pairs[k - 1].1 - pairs[0].1;
                        if range > 1e-12 {
                            let q_crit = dixon_q_reference(k, alpha);
                            let q_high = (pairs[k - 1].1 - pairs[k - 2].1) / range;
                            let (p_high, val_high) = pairs[k - 1];
                            test_stats[[p_high, t]] = test_stats[[p_high, t]].max(q_high);
                            if q_high > q_crit {
                                flagged[[p_high, t]] = true;
                                triggers.push(PointRuleTrigger {
                                    profile_index: p_high,
                                    profile_id: batch.metadata.profile_ids[p_high].clone(),
                                    time_index: t,
                                    actual_time: batch.actual_time[[p_high, t]],
                                    concentration: val_high,
                                    rule: format!("DixonsQ(alpha={alpha})"),
                                    test_statistic: q_high,
                                    threshold: q_crit,
                                });
                            }

                            let q_low = (pairs[1].1 - pairs[0].1) / range;
                            let (p_low, val_low) = pairs[0];
                            test_stats[[p_low, t]] = test_stats[[p_low, t]].max(q_low);
                            if q_low > q_crit {
                                flagged[[p_low, t]] = true;
                                triggers.push(PointRuleTrigger {
                                    profile_index: p_low,
                                    profile_id: batch.metadata.profile_ids[p_low].clone(),
                                    time_index: t,
                                    actual_time: batch.actual_time[[p_low, t]],
                                    concentration: val_low,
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
                            vals.push(batch.concentration[[p, t]]);
                            prof_idxs.push(p);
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
                                        concentration: v,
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
                for p in 0..n_profiles {
                    for t in 1..(n_time - 1) {
                        let u0 = batch.observed[[p, t - 1]] && !batch.excluded[[p, t - 1]];
                        let u1 = batch.observed[[p, t]] && !batch.excluded[[p, t]];
                        let u2 = batch.observed[[p, t + 1]] && !batch.excluded[[p, t + 1]];
                        if u0 && u1 && u2 {
                            let dt = batch.actual_time[[p, t + 1]] - batch.actual_time[[p, t - 1]];
                            if dt > 1e-6 {
                                let c0 = batch.concentration[[p, t - 1]];
                                let c1 = batch.concentration[[p, t]];
                                let c2 = batch.concentration[[p, t + 1]];
                                let cur = (c2 - 2.0 * c1 + c0).abs() / (0.5 * dt).powi(2);
                                test_stats[[p, t]] = test_stats[[p, t]].max(cur);
                                if cur > max_curvature {
                                    flagged[[p, t]] = true;
                                    triggers.push(PointRuleTrigger {
                                        profile_index: p,
                                        profile_id: batch.metadata.profile_ids[p].clone(),
                                        time_index: t,
                                        actual_time: batch.actual_time[[p, t]],
                                        concentration: c1,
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
pub fn detect_trajectory_outliers_reference(
    batch: &BatchInput,
    threshold_quantile: f64,
) -> Result<TrajectoryOutlierReport, String> {
    let (n_profiles, n_time) = batch.concentration.dim();
    if n_profiles < 3 {
        return Err("trajectory outlier detection requires at least 3 profiles".into());
    }

    let mut mean_traj = Array1::<f64>::zeros(n_time);
    let mut counts = Array1::<f64>::zeros(n_time);

    for p in 0..n_profiles {
        for t in 0..n_time {
            let usable = batch.observed[[p, t]] && !batch.excluded[[p, t]];
            if usable {
                mean_traj[t] += batch.concentration[[p, t]];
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
            let u1 = batch.observed[[p, t1]] && !batch.excluded[[p, t1]];
            if !u1 {
                continue;
            }
            let dev1 = batch.concentration[[p, t1]] - mean_traj[t1];
            for t2 in 0..n_time {
                let u2 = batch.observed[[p, t2]] && !batch.excluded[[p, t2]];
                if !u2 {
                    continue;
                }
                let dev2 = batch.concentration[[p, t2]] - mean_traj[t2];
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
            if batch.observed[[p, t]] && !batch.excluded[[p, t]] {
                dev[t] = batch.concentration[[p, t]] - mean_traj[t];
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
    let cutoff = if sorted.is_empty() {
        0.0
    } else {
        let idx = ((sorted.len() - 1) as f64 * threshold_quantile).round() as usize;
        sorted[idx.min(sorted.len() - 1)]
    };
    let flagged_profiles: Vec<bool> = mahalanobis_distance.iter().map(|&d| d > cutoff).collect();

    let mut max_loto_auc_swing = Vec::with_capacity(n_profiles);
    for p in 0..n_profiles {
        let mut pts: Vec<(f64, f64)> = Vec::new();
        for t in 0..n_time {
            if batch.observed[[p, t]] && !batch.excluded[[p, t]] {
                pts.push((batch.actual_time[[p, t]], batch.concentration[[p, t]]));
            }
        }
        let mut full_auc = 0.0;
        for w in pts.windows(2) {
            full_auc += 0.5 * (w[1].0 - w[0].0) * (w[0].1 + w[1].1);
        }

        let mut max_swing = 0.0f64;
        if pts.len() > 2 {
            for k in 0..pts.len() {
                let mut loo_auc = 0.0;
                let mut prev: Option<(f64, f64)> = None;
                for (idx, &pt) in pts.iter().enumerate() {
                    if idx == k {
                        continue;
                    }
                    if let Some(p_pt) = prev {
                        loo_auc += 0.5 * (pt.0 - p_pt.0) * (p_pt.1 + pt.1);
                    }
                    prev = Some(pt);
                }
                max_swing = max_swing.max((full_auc - loo_auc).abs());
            }
        }
        max_loto_auc_swing.push(max_swing);
    }

    Ok(TrajectoryOutlierReport {
        mahalanobis_distance,
        flagged_profiles,
        max_loto_auc_swing,
    })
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
pub fn screen_metric_outliers_reference(
    metric_values: &[f64],
    profile_ids: &[ProfileId],
    metric: MetricId,
    rules: &[PointOutlierRule],
) -> Result<MetricOutlierReport, String> {
    let n = metric_values.len();
    if n == 0 {
        return Err("metric_values cannot be empty".into());
    }

    let mut outlier_indices = Vec::new();
    let mut triggers = Vec::new();

    let mut sum = 0.0;
    for &v in metric_values {
        sum += v;
    }
    let mean = sum / n as f64;
    let mut sum_sq = 0.0;
    for &v in metric_values {
        sum_sq += (v - mean).powi(2);
    }
    let var = if n > 1 { sum_sq / (n - 1) as f64 } else { 0.0 };
    let sd = var.sqrt();

    let mut sorted = metric_values.to_vec();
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
                    for (i, &v) in metric_values.iter().enumerate() {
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
                                value: v,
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
                    for (i, &v) in metric_values.iter().enumerate() {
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
                                value: v,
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
                    for (i, &v) in metric_values.iter().enumerate() {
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
                                value: v,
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
                            if let Some(i) = metric_values
                                .iter()
                                .position(|&x| (x - outlier_val).abs() < 1e-12)
                            {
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
                                    value: outlier_val,
                                    rule: format!("DixonsQ(alpha={alpha})"),
                                    test_statistic: q_low,
                                    threshold: q_crit,
                                });
                            }
                        }
                        if q_high > q_crit {
                            let outlier_val = sorted[n - 1];
                            if let Some(i) = metric_values
                                .iter()
                                .position(|&x| (x - outlier_val).abs() < 1e-12)
                            {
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
                                    value: outlier_val,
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
                    for (i, &v) in metric_values.iter().enumerate() {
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
                                value: v,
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
    batch: &BatchInput,
    design: &CrossoverDesignSpec,
    metric: MetricId,
    rules: &[PointOutlierRule],
) -> Result<CrossoverDeltaOutlierReport, String> {
    let (n_profiles, n_time) = batch.concentration.dim();
    let n_subjects = design.subject_sequence.len();

    let mut log_vals = vec![0.0f64; n_profiles];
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
                log_vals[p] = (max_c.max(1e-12)).ln();
            }
            _ => {
                let mut auc = 0.0f64;
                let mut prev_t = 0.0;
                let mut prev_c = 0.0;
                let mut first = true;
                for t in 0..n_time {
                    let usable = batch.observed[[p, t]]
                        && !batch.structural[[p, t]]
                        && !batch.blq[[p, t]]
                        && !batch.missing[[p, t]]
                        && !batch.excluded[[p, t]];
                    if usable {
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

    let mut subject_deltas = Vec::with_capacity(n_subjects);
    let mut seq0_subj = Vec::new();
    let mut seq1_subj = Vec::new();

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

    let res_report = screen_metric_outliers_reference(&residuals, &pseudo_ids, metric, rules)?;

    Ok(CrossoverDeltaOutlierReport {
        metric,
        flagged_subjects: res_report.outlier_indices,
        subject_deltas,
        sequence_mean_deltas: vec![mean_d0, mean_d1],
        bivariate_mahalanobis_distances: None,
        triggers: res_report.triggers,
    })
}

/// Profile-wise reference implementation of metric sensitivity and LOTO impacts.
pub fn compute_metric_sensitivity_and_loto_reference(
    batch: &BatchInput,
    metric: MetricId,
) -> Result<MetricSensitivityReport, String> {
    let (n_profiles, n_time) = batch.concentration.dim();
    let mut point_derivs = Array2::<f64>::zeros((n_profiles, n_time));
    let mut loto_impacts = Array2::<f64>::zeros((n_profiles, n_time));
    let mut max_lev_time_indices = Vec::with_capacity(n_profiles);

    for p in 0..n_profiles {
        let mut active = Vec::new();
        for t in 0..n_time {
            let usable = batch.observed[[p, t]]
                && !batch.structural[[p, t]]
                && !batch.blq[[p, t]]
                && !batch.missing[[p, t]]
                && !batch.excluded[[p, t]];
            if usable {
                active.push(t);
            }
        }
        let k_len = active.len();
        if k_len == 0 {
            max_lev_time_indices.push(0);
            continue;
        }

        match metric {
            MetricId::Cmax => {
                let mut max_c = -1.0;
                let mut max_t = active[0];
                for &t in &active {
                    let c = batch.concentration[[p, t]];
                    if c > max_c {
                        max_c = c;
                        max_t = t;
                    }
                }
                point_derivs[[p, max_t]] = 1.0;

                for &t in &active {
                    let mut other_max = 0.0f64;
                    for &j in &active {
                        if j != t {
                            other_max = other_max.max(batch.concentration[[p, j]]);
                        }
                    }
                    loto_impacts[[p, t]] = max_c - other_max;
                }
                max_lev_time_indices.push(max_t);
            }
            _ => {
                for (k, &t) in active.iter().enumerate() {
                    let dt = if k == 0 {
                        if k_len > 1 {
                            0.5 * (batch.actual_time[[p, active[1]]] - batch.actual_time[[p, t]])
                        } else {
                            0.0
                        }
                    } else if k == k_len - 1 {
                        0.5 * (batch.actual_time[[p, t]] - batch.actual_time[[p, active[k - 1]]])
                    } else {
                        0.5 * (batch.actual_time[[p, active[k + 1]]]
                            - batch.actual_time[[p, active[k - 1]]])
                    };
                    point_derivs[[p, t]] = dt;
                }

                let mut best_t = active[0];
                let mut max_val = 0.0f64;

                for (k, &t) in active.iter().enumerate() {
                    let delta = if k == 0 {
                        if k_len > 1 {
                            let t1 = batch.actual_time[[p, active[1]]];
                            let t0 = batch.actual_time[[p, t]];
                            let c0 = batch.concentration[[p, t]];
                            let c1 = batch.concentration[[p, active[1]]];
                            0.5 * (t1 - t0) * (c0 + c1)
                        } else {
                            0.0
                        }
                    } else if k == k_len - 1 {
                        let t_k = batch.actual_time[[p, t]];
                        let t_prev = batch.actual_time[[p, active[k - 1]]];
                        let c_k = batch.concentration[[p, t]];
                        let c_prev = batch.concentration[[p, active[k - 1]]];
                        0.5 * (t_k - t_prev) * (c_prev + c_k)
                    } else {
                        let t_prev = batch.actual_time[[p, active[k - 1]]];
                        let t_k = batch.actual_time[[p, t]];
                        let t_next = batch.actual_time[[p, active[k + 1]]];
                        let c_prev = batch.concentration[[p, active[k - 1]]];
                        let c_k = batch.concentration[[p, t]];
                        let c_next = batch.concentration[[p, active[k + 1]]];

                        0.5 * ((t_next - t_prev) * c_k
                            - (t_next - t_k) * c_prev
                            - (t_k - t_prev) * c_next)
                    };

                    loto_impacts[[p, t]] = delta;
                    if delta.abs() > max_val {
                        max_val = delta.abs();
                        best_t = t;
                    }
                }
                max_lev_time_indices.push(best_t);
            }
        }
    }

    Ok(MetricSensitivityReport {
        metric,
        point_derivatives: point_derivs,
        loto_delta_impacts: loto_impacts,
        max_leverage_time_indices: max_lev_time_indices,
    })
}
