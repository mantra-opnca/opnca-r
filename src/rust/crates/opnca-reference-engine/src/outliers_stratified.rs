//! Profile-wise reference implementation of group-aware (stratified) outlier screening
//! (issue #72), independent of the tensor engine's `outliers_stratified` module.
//!
//! Each stratum is screened on its own sub-batch by this engine's own pooled reference
//! routines, using explicit element-wise loops throughout, including the sub-batch builder
//! and the per-stratum status decisions, which deliberately do not use
//! `BatchInput::select_profiles` or any tensor-engine code. Results are written back at the
//! profiles' global indices. The semantics are those documented on the tensor engine's
//! stratified functions: a stratum below a tier's minimum profile count is skipped with an
//! explicit status and never pooled into another stratum; Tier 4 and kinetic curvature are
//! per profile and so unaffected by strata.

use ndarray::Array2;
use opnca_policy::ExposureSpec;
use opnca_types::{
    default_mean_kind_for_metric, BatchInput, BatchMetadata, CohortMeanStratumSummary, MeanKind,
    MetricId, MetricStratumSummary, ObservationOutlierReport, ObservationStratumSummary,
    OutlierScale, PointOutlierRule, ProfileId, StratifiedCohortMeanReport,
    StratifiedMetricOutlierReport, StratifiedObservationReport, StratifiedTrajectoryReport,
    StratumMap, StratumStatus, TrajectoryOutlierReport, TrajectoryStratumSummary,
    UrineCollectionData, MIN_COHORT_SENSITIVITY_PROFILES, MIN_TRAJECTORY_PROFILES,
};

use crate::outliers::{
    compute_cohort_mean_sensitivity_reference, mahalanobis_reference, max_loto_swings_reference,
    screen_metric_outliers_reference, screen_observation_outliers_reference,
    screening_value_reference,
};
use crate::ReferenceEngine;

fn rows_f64(a: &Array2<f64>, members: &[usize]) -> Array2<f64> {
    Array2::from_shape_fn((members.len(), a.ncols()), |(i, j)| a[[members[i], j]])
}

fn rows_bool(a: &Array2<bool>, members: &[usize]) -> Array2<bool> {
    Array2::from_shape_fn((members.len(), a.ncols()), |(i, j)| a[[members[i], j]])
}

/// Sub-batch of `members` (global profile indices, in order), copying every field row by row.
fn stratum_batch(batch: &BatchInput, members: &[usize]) -> BatchInput {
    let md = &batch.metadata;
    let urine = md.urine.as_ref().map(|u| UrineCollectionData {
        concentration: rows_f64(&u.concentration, members),
        volume: rows_f64(&u.volume, members),
        volume_known: rows_bool(&u.volume_known, members),
        interval_complete: rows_bool(&u.interval_complete, members),
    });
    let first_dose = md.first_dose_profile_index.as_ref().map(|fd| {
        members
            .iter()
            .map(|&p| {
                let mut mapped = None;
                if let Some(j) = fd[p] {
                    for (local, &g) in members.iter().enumerate() {
                        if g == j {
                            mapped = Some(local);
                        }
                    }
                }
                mapped
            })
            .collect()
    });
    BatchInput {
        concentration: rows_f64(&batch.concentration, members),
        actual_time: rows_f64(&batch.actual_time, members),
        nominal_time: batch.nominal_time.as_ref().map(|a| rows_f64(a, members)),
        structural: rows_bool(&batch.structural, members),
        observed: rows_bool(&batch.observed, members),
        blq: rows_bool(&batch.blq, members),
        missing: rows_bool(&batch.missing, members),
        excluded: rows_bool(&batch.excluded, members),
        lloq: batch.lloq.as_ref().map(|a| rows_f64(a, members)),
        layout: batch.layout,
        metadata: BatchMetadata {
            profile_ids: members.iter().map(|&p| md.profile_ids[p].clone()).collect(),
            dose: rows_f64(&md.dose, members),
            route: members.iter().map(|&p| md.route[p]).collect(),
            infusion_duration: md.infusion_duration.as_ref().map(|a| rows_f64(a, members)),
            interval_bounds: md.interval_bounds.as_ref().map(|a| rows_f64(a, members)),
            urine,
            first_dose_profile_index: first_dose,
            units: md.units.clone(),
        },
    }
}

/// Reference Tier 1 (point fences and kinetic curvature) within each stratum.
pub fn screen_observation_outliers_stratified_reference(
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
    let mut summaries = Vec::new();

    for s in 0..strata.n_strata() {
        let members = strata.members(s);
        let sub = stratum_batch(batch, &members);
        let part = screen_observation_outliers_reference(&sub, rules, scale);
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

        // Largest per-occasion cohort of usable, screenable points, counted cell by cell.
        let mut largest = 0usize;
        for t in 0..n_time {
            let mut count = 0usize;
            for local in 0..members.len() {
                let usable = sub.observed[[local, t]]
                    && !sub.structural[[local, t]]
                    && !sub.blq[[local, t]]
                    && !sub.missing[[local, t]]
                    && !sub.excluded[[local, t]];
                if usable
                    && screening_value_reference(sub.concentration[[local, t]], scale).is_some()
                {
                    count += 1;
                }
            }
            largest = largest.max(count);
        }
        summaries.push(ObservationStratumSummary {
            stratum: s,
            n_profiles: members.len(),
            max_occasion_cohort: largest,
        });
    }

    let mut flags_per_profile = vec![0usize; n_profiles];
    for p in 0..n_profiles {
        for t in 0..n_time {
            if flagged_mask[[p, t]] {
                flags_per_profile[p] += 1;
            }
        }
    }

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

/// Reference Tier 2 (trajectory shape) within each stratum; a stratum under
/// [`MIN_TRAJECTORY_PROFILES`] profiles is skipped with an explicit status.
pub fn detect_trajectory_outliers_stratified_reference(
    engine: &ReferenceEngine,
    batch: &BatchInput,
    threshold_quantile: f64,
    scale: OutlierScale,
    exposure: &ExposureSpec,
    strata: &StratumMap,
) -> Result<StratifiedTrajectoryReport, String> {
    let n_profiles = batch.concentration.nrows();
    strata.check_batch(n_profiles)?;

    let max_loto_auc_swing = max_loto_swings_reference(engine, batch, exposure)?;
    let mut mahalanobis_distance = vec![f64::NAN; n_profiles];
    let mut flagged_profiles = vec![false; n_profiles];
    let mut summaries = Vec::new();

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
        let sub = stratum_batch(batch, &members);
        let (distance, flags, cutoff) = mahalanobis_reference(&sub, threshold_quantile, scale)?;
        for (local, &global) in members.iter().enumerate() {
            mahalanobis_distance[global] = distance[local];
            flagged_profiles[global] = flags[local];
        }
        summaries.push(TrajectoryStratumSummary {
            stratum: s,
            n_profiles: members.len(),
            status: StratumStatus::Computed,
            cutoff: Some(cutoff),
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

/// Reference Tier 3 (scalar metric fences) within each stratum.
pub fn screen_metric_outliers_stratified_reference(
    metric_values: &[f64],
    profile_ids: &[ProfileId],
    metric: MetricId,
    rules: &[PointOutlierRule],
    scale: OutlierScale,
    strata: &StratumMap,
) -> Result<StratifiedMetricOutlierReport, String> {
    strata.check_batch(metric_values.len())?;

    let mut outlier_indices: Vec<usize> = Vec::new();
    let mut triggers = Vec::new();
    let mut summaries = Vec::new();

    for s in 0..strata.n_strata() {
        let members = strata.members(s);
        let mut values = Vec::new();
        let mut ids = Vec::new();
        for &p in &members {
            values.push(metric_values[p]);
            ids.push(
                profile_ids
                    .get(p)
                    .cloned()
                    .unwrap_or_else(|| ProfileId(format!("P{p}"))),
            );
        }
        let part = screen_metric_outliers_reference(&values, &ids, metric, rules, scale)?;
        for &local in &part.outlier_indices {
            let global = members[local];
            if !outlier_indices.contains(&global) {
                outlier_indices.push(global);
            }
        }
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

    Ok(StratifiedMetricOutlierReport {
        metric,
        outlier_indices,
        triggers,
        strata: summaries,
    })
}

/// Reference Tier 5 (cohort-mean bias sensitivity) within each stratum.
pub fn compute_cohort_mean_sensitivity_stratified_reference(
    engine: &ReferenceEngine,
    batch: &BatchInput,
    metric: MetricId,
    exposure: &ExposureSpec,
    strata: &StratumMap,
) -> Result<StratifiedCohortMeanReport, String> {
    let (n_profiles, n_time) = batch.concentration.dim();
    strata.check_batch(n_profiles)?;
    let mean_kind = default_mean_kind_for_metric(metric);
    let profile_vals = engine.profile_metric_values(batch, metric, exposure)?;

    let mut d_mean_d_conc = Array2::<f64>::zeros((n_profiles, n_time));
    let mut entries = Vec::new();
    let mut summaries = Vec::new();

    for s in 0..strata.n_strata() {
        let members = strata.members(s);
        let n = members.len();
        if n < MIN_COHORT_SENSITIVITY_PROFILES {
            summaries.push(CohortMeanStratumSummary {
                stratum: s,
                n_profiles: n,
                status: StratumStatus::InsufficientProfiles {
                    n_profiles: n,
                    min_profiles: MIN_COHORT_SENSITIVITY_PROFILES,
                },
                cohort_mean: None,
            });
            continue;
        }
        let mut quantifiable = true;
        for &p in &members {
            let v = profile_vals[p];
            if !v.is_finite() {
                quantifiable = false;
            }
            if mean_kind == MeanKind::Geometric && v <= 0.0 {
                quantifiable = false;
            }
        }
        if !quantifiable {
            summaries.push(CohortMeanStratumSummary {
                stratum: s,
                n_profiles: n,
                status: StratumStatus::ExposureNotQuantifiable,
                cohort_mean: None,
            });
            continue;
        }
        let sub = stratum_batch(batch, &members);
        let part = compute_cohort_mean_sensitivity_reference(engine, &sub, metric, exposure)?;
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
