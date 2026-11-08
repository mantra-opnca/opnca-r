//! Group-aware (stratified) outlier screening (issue #72).
//!
//! The cohort-relative tiers are fitted independently inside each comparison stratum of a
//! [`StratumMap`]: Tier 1 point fences, Tier 2 trajectory shape, Tier 3 scalar metric fences
//! and Tier 5 cohort-mean sensitivity. Tier 4 (leave-one-timepoint-out) and the
//! within-profile kinetic-curvature rule have no comparator group, so strata do not touch
//! them: their values are the pooled ones, bit for bit.
//!
//! The execution unit is a stratum, never a profile: each stratum is one sub-batch handed
//! whole to the same batch-wide pooled operator ([`BatchInput::select_profiles`] is data
//! plumbing only), and the results are written back at the profiles' global indices, so a
//! pooled screen is exactly the one-stratum case and stays byte-compatible. Stratum count is
//! a property of the study design (a few arms or dose levels); a grouping column that is
//! unique per profile makes every stratum too small to screen and yields only
//! [`StratumStatus::InsufficientProfiles`] rows.
//!
//! No stratum is silently pooled into another: a stratum below a tier's minimum profile
//! count is reported with an explicit [`StratumStatus`] and does not affect the others.

use ndarray::Array2;
use opnca_backend_api::FusedNcaKernels;
use opnca_policy::ExposureSpec;
use opnca_types::{
    default_mean_kind_for_metric, BatchInput, CohortMeanStratumSummary, MeanKind, MetricId,
    MetricStratumSummary, ObservationOutlierReport, ObservationStratumSummary, OutlierScale,
    PointOutlierRule, ProfileId, StratifiedCohortMeanReport, StratifiedMetricOutlierReport,
    StratifiedObservationReport, StratifiedTrajectoryReport, StratumMap, StratumStatus,
    TrajectoryOutlierReport, TrajectoryStratumSummary, MIN_COHORT_SENSITIVITY_PROFILES,
    MIN_TRAJECTORY_PROFILES,
};

use crate::outliers::{
    compute_cohort_mean_sensitivity, mahalanobis_screen, max_loto_auc_swings,
    screen_metric_outliers, screen_observation_outliers, screening_value,
};
use crate::{usable_mask, TensorEngine};

/// Tier 1 (point fences and kinetic curvature) within each stratum.
///
/// Every per-occasion rule (Z-score, MAD, Tukey IQR, Dixon, Grubbs) is fitted on the
/// stratum's own usable points at each sampling occasion, with its per-rule minimum cohort
/// size applied to the stratum. Actual sampling times and the observation-state masks are
/// used as they are. The curvature rule is within-profile and unaffected.
pub fn screen_observation_outliers_stratified(
    batch: &BatchInput,
    rules: &[PointOutlierRule],
    scale: OutlierScale,
    strata: &StratumMap,
) -> Result<StratifiedObservationReport, String> {
    let (n_profiles, n_time) = batch.concentration.dim();
    strata.check_batch(n_profiles)?;

    let mut flagged_mask = Array2::<bool>::from_elem((n_profiles, n_time), false);
    let mut test_statistics = Array2::<f64>::zeros((n_profiles, n_time));
    let mut triggers = Vec::new();
    let mut summaries = Vec::with_capacity(strata.n_strata());

    for s in 0..strata.n_strata() {
        let members = strata.members(s);
        let sub = batch.select_profiles(&members);
        let part = screen_observation_outliers(&sub, rules, scale)?;
        for (local, &global) in members.iter().enumerate() {
            for t in 0..n_time {
                flagged_mask[[global, t]] = part.flagged_mask[[local, t]];
                test_statistics[[global, t]] = part.test_statistics[[local, t]];
            }
        }
        for mut trigger in part.triggers {
            trigger.profile_index = members[trigger.profile_index];
            triggers.push(trigger);
        }
        summaries.push(ObservationStratumSummary {
            stratum: s,
            n_profiles: members.len(),
            max_occasion_cohort: max_occasion_cohort(&sub, scale),
        });
    }

    let flags_per_profile = (0..n_profiles)
        .map(|p| (0..n_time).filter(|&t| flagged_mask[[p, t]]).count())
        .collect();

    Ok(StratifiedObservationReport {
        report: ObservationOutlierReport {
            flagged_mask,
            test_statistics,
            flags_per_profile,
            triggers,
        },
        strata: summaries,
    })
}

/// Largest count of usable, screenable points at any one sampling occasion.
fn max_occasion_cohort(batch: &BatchInput, scale: OutlierScale) -> usize {
    let (n_profiles, n_time) = batch.concentration.dim();
    let usable = usable_mask(batch);
    (0..n_time)
        .map(|t| {
            (0..n_profiles)
                .filter(|&p| {
                    usable[[p, t]] && screening_value(batch.concentration[[p, t]], scale).is_some()
                })
                .count()
        })
        .max()
        .unwrap_or(0)
}

/// Tier 2 (trajectory shape) within each stratum.
///
/// The mean trajectory, covariance and Mahalanobis flag cutoff are fitted on each stratum's
/// own profiles. A stratum with fewer than [`MIN_TRAJECTORY_PROFILES`] profiles is skipped
/// with [`StratumStatus::InsufficientProfiles`]: its profiles get a `NaN` distance and no
/// flag, and no other stratum is affected. The leave-one-timepoint-out AUC swing is per
/// profile, computed once over the whole batch, and filled for every profile.
pub fn detect_trajectory_outliers_stratified<B>(
    engine: &TensorEngine<B>,
    batch: &BatchInput,
    threshold_quantile: f64,
    scale: OutlierScale,
    exposure: &ExposureSpec,
    strata: &StratumMap,
) -> Result<StratifiedTrajectoryReport, String>
where
    B: FusedNcaKernels<
        FloatTensor = Array2<f64>,
        BoolTensor = Array2<bool>,
        IndexTensor = Array2<i64>,
    >,
{
    let n_profiles = batch.concentration.nrows();
    strata.check_batch(n_profiles)?;

    let max_loto_auc_swing = max_loto_auc_swings(engine, batch, exposure)?;
    let mut mahalanobis_distance = vec![f64::NAN; n_profiles];
    let mut flagged_profiles = vec![false; n_profiles];
    let mut summaries = Vec::with_capacity(strata.n_strata());

    for s in 0..strata.n_strata() {
        let members = strata.members(s);
        if members.len() < MIN_TRAJECTORY_PROFILES {
            summaries.push(TrajectoryStratumSummary {
                stratum: s,
                n_profiles: members.len(),
                status: StratumStatus::InsufficientProfiles {
                    n_profiles: members.len(),
                    min_profiles: MIN_TRAJECTORY_PROFILES,
                },
                cutoff: None,
            });
            continue;
        }
        let sub = batch.select_profiles(&members);
        let screen = mahalanobis_screen(&sub, threshold_quantile, scale)?;
        for (local, &global) in members.iter().enumerate() {
            mahalanobis_distance[global] = screen.distance[local];
            flagged_profiles[global] = screen.flagged[local];
        }
        summaries.push(TrajectoryStratumSummary {
            stratum: s,
            n_profiles: members.len(),
            status: StratumStatus::Computed,
            cutoff: Some(screen.cutoff),
        });
    }

    Ok(StratifiedTrajectoryReport {
        report: TrajectoryOutlierReport {
            mahalanobis_distance,
            flagged_profiles,
            max_loto_auc_swing,
        },
        strata: summaries,
    })
}

/// Tier 3 (scalar metric fences) within each stratum.
///
/// `metric_values` and `profile_ids` are per profile in batch order. Mean, SD, median, MAD,
/// quartiles, Dixon and Grubbs are all taken over the stratum's own values.
pub fn screen_metric_outliers_stratified(
    metric_values: &[f64],
    profile_ids: &[ProfileId],
    metric: MetricId,
    rules: &[PointOutlierRule],
    scale: OutlierScale,
    strata: &StratumMap,
) -> Result<StratifiedMetricOutlierReport, String> {
    strata.check_batch(metric_values.len())?;

    let mut outlier_indices = Vec::new();
    let mut triggers = Vec::new();
    let mut summaries = Vec::with_capacity(strata.n_strata());

    for s in 0..strata.n_strata() {
        let members = strata.members(s);
        let values: Vec<f64> = members.iter().map(|&p| metric_values[p]).collect();
        let ids: Vec<ProfileId> = members
            .iter()
            .map(|&p| {
                profile_ids
                    .get(p)
                    .cloned()
                    .unwrap_or_else(|| ProfileId(format!("P{p}")))
            })
            .collect();
        let part = screen_metric_outliers(&values, &ids, metric, rules, scale)?;
        outlier_indices.extend(part.outlier_indices.iter().map(|&i| members[i]));
        for mut trigger in part.triggers {
            trigger.profile_index = members[trigger.profile_index];
            triggers.push(trigger);
        }
        summaries.push(MetricStratumSummary {
            stratum: s,
            n_profiles: members.len(),
            clean_mean: part.clean_mean,
            clean_sd: part.clean_sd,
        });
    }
    outlier_indices.sort_unstable();
    outlier_indices.dedup();

    Ok(StratifiedMetricOutlierReport {
        metric,
        outlier_indices,
        triggers,
        strata: summaries,
    })
}

/// Tier 5 (cohort-mean bias sensitivity) within each stratum.
///
/// Each stratum has its own cohort mean and its own `1/N`. A stratum with fewer than
/// [`MIN_COHORT_SENSITIVITY_PROFILES`] profiles, or with a profile whose exposure is not
/// finite (or, for a geometric mean, not positive), is skipped with an explicit status
/// instead of aborting the other strata; its rows of `d_mean_d_conc` stay zero.
pub fn compute_cohort_mean_sensitivity_stratified<B>(
    engine: &TensorEngine<B>,
    batch: &BatchInput,
    metric: MetricId,
    exposure: &ExposureSpec,
    strata: &StratumMap,
) -> Result<StratifiedCohortMeanReport, String>
where
    B: FusedNcaKernels<
        FloatTensor = Array2<f64>,
        BoolTensor = Array2<bool>,
        IndexTensor = Array2<i64>,
    >,
{
    let (n_profiles, n_time) = batch.concentration.dim();
    strata.check_batch(n_profiles)?;
    let mean_kind = default_mean_kind_for_metric(metric);
    let profile_vals = engine.profile_metric_values(batch, metric, exposure)?;

    let mut d_mean_d_conc = Array2::<f64>::zeros((n_profiles, n_time));
    let mut entries = Vec::new();
    let mut summaries = Vec::with_capacity(strata.n_strata());

    for s in 0..strata.n_strata() {
        let members = strata.members(s);
        let n = members.len();
        let skip = |status: StratumStatus| CohortMeanStratumSummary {
            stratum: s,
            n_profiles: n,
            status,
            cohort_mean: None,
        };
        if n < MIN_COHORT_SENSITIVITY_PROFILES {
            summaries.push(skip(StratumStatus::InsufficientProfiles {
                n_profiles: n,
                min_profiles: MIN_COHORT_SENSITIVITY_PROFILES,
            }));
            continue;
        }
        let unquantifiable = members.iter().any(|&p| {
            let v = profile_vals[p];
            !v.is_finite() || (mean_kind == MeanKind::Geometric && v <= 0.0)
        });
        if unquantifiable {
            summaries.push(skip(StratumStatus::ExposureNotQuantifiable));
            continue;
        }
        let sub = batch.select_profiles(&members);
        let part = compute_cohort_mean_sensitivity(engine, &sub, metric, exposure)?;
        for (local, &global) in members.iter().enumerate() {
            for t in 0..n_time {
                d_mean_d_conc[[global, t]] = part.d_mean_d_conc[[local, t]];
            }
        }
        for mut entry in part.top_influential_samples {
            entry.profile_index = members[entry.profile_index];
            entries.push(entry);
        }
        summaries.push(CohortMeanStratumSummary {
            stratum: s,
            n_profiles: n,
            status: StratumStatus::Computed,
            cohort_mean: Some(part.cohort_mean),
        });
    }

    Ok(StratifiedCohortMeanReport {
        metric,
        mean_kind,
        d_mean_d_conc,
        top_influential_samples: entries,
        strata: summaries,
    })
}
