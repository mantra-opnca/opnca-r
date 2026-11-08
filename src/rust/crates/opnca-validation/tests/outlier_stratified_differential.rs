//! Differential and invariant tests for group-aware (stratified) outlier screening
//! (issue #72): the tensor and reference engines must agree on grouped fixtures, a one-stratum
//! map must reproduce the pooled result, Tier 4 and kinetic curvature must be unchanged by
//! strata, and a stratum that is too small must be reported without touching the others.

use ndarray::Array2;
use opnca_backend_ndarray::NdarrayBackend;
use opnca_policy::ExposureSpec;
use opnca_reference_engine::outliers::{
    compute_cohort_mean_sensitivity_reference, compute_metric_sensitivity_and_loto_reference,
    detect_trajectory_outliers_reference, screen_metric_outliers_reference,
    screen_observation_outliers_reference,
};
use opnca_reference_engine::outliers_stratified::{
    compute_cohort_mean_sensitivity_stratified_reference,
    detect_trajectory_outliers_stratified_reference, screen_metric_outliers_stratified_reference,
    screen_observation_outliers_stratified_reference,
};
use opnca_reference_engine::{ReferenceEngine, ReferenceTerminalMode};
use opnca_tensor_engine::outliers::{
    compute_cohort_mean_sensitivity, compute_metric_sensitivity_and_loto,
    detect_trajectory_outliers, screen_metric_outliers, screen_observation_outliers,
};
use opnca_tensor_engine::outliers_stratified::{
    compute_cohort_mean_sensitivity_stratified, detect_trajectory_outliers_stratified,
    screen_metric_outliers_stratified, screen_observation_outliers_stratified,
};
use opnca_tensor_engine::TensorEngine;
use opnca_types::{
    AxisLayout, BatchInput, BatchMetadata, MetricId, OutlierScale, PointOutlierRule,
    PointRuleTrigger, ProfileId, Route, StratumMap, StratumStatus, UnitSpecification,
    UrineCollectionData, MIN_TRAJECTORY_PROFILES,
};

fn te() -> TensorEngine<NdarrayBackend> {
    TensorEngine::new(NdarrayBackend)
}

fn re() -> ReferenceEngine {
    ReferenceEngine::new(ReferenceTerminalMode::RollingSufficientStatistics)
}

const N_TIME: usize = 5;
/// Dose of each stratum (an ascending-dose study).
const DOSES: [f64; 4] = [10.0, 100.0, 1000.0, 10000.0];
/// Stratum of each profile, interleaved on purpose so global indices are not contiguous per
/// stratum. Sizes: 5, 4, 2 and 1 profiles.
const ASSIGNMENT: [usize; 12] = [0, 1, 2, 0, 1, 0, 2, 1, 0, 1, 0, 3];
/// The anomalous profile (dose 10) and sampling occasion.
const SPIKE: (usize, usize) = (3, 2);

fn dose_strata() -> StratumMap {
    StratumMap::new(
        vec!["DOSE".into()],
        DOSES.iter().map(|d| vec![Some(format!("{d}"))]).collect(),
        DOSES.iter().map(|d| format!("DOSE={d}")).collect(),
        ASSIGNMENT.to_vec(),
    )
    .unwrap()
}

/// 12 profiles whose concentrations scale with the dose of their stratum. Profile 3 has a
/// 3.5x spike at t = 2, relative to its own dose group, which is well inside the pooled
/// spread across dose levels.
fn dose_batch() -> BatchInput {
    let n = ASSIGNMENT.len();
    let base = [0.0, 10.0, 8.0, 4.0, 2.0];
    let times = [0.0, 1.0, 2.0, 4.0, 8.0];
    let mut concentration = Array2::<f64>::zeros((n, N_TIME));
    let mut actual_time = Array2::<f64>::zeros((n, N_TIME));
    for p in 0..n {
        let scale = DOSES[ASSIGNMENT[p]] / 10.0;
        for t in 0..N_TIME {
            // Distinct per-cell noise, so no occasion cohort has a zero MAD (which a rule skips).
            let wobble = 1.0 + 0.013 * (((p * 11 + t * 7 + p * p) % 9) as f64 - 4.0);
            concentration[[p, t]] = base[t] * scale * wobble;
            // Actual times differ a little per profile; they must be used as they are.
            actual_time[[p, t]] = times[t] + 0.01 * (p % 3) as f64 * (t as f64).min(1.0);
        }
    }
    concentration[[SPIKE.0, SPIKE.1]] *= 3.5;
    batch_from(
        concentration,
        actual_time,
        ASSIGNMENT.iter().map(|&s| DOSES[s]).collect(),
    )
}

fn batch_from(concentration: Array2<f64>, actual_time: Array2<f64>, doses: Vec<f64>) -> BatchInput {
    let n = concentration.nrows();
    BatchInput {
        concentration,
        actual_time,
        nominal_time: None,
        structural: Array2::from_elem((n, N_TIME), false),
        observed: Array2::from_elem((n, N_TIME), true),
        blq: Array2::from_elem((n, N_TIME), false),
        missing: Array2::from_elem((n, N_TIME), false),
        excluded: Array2::from_elem((n, N_TIME), false),
        lloq: None,
        layout: AxisLayout::DenseRectangular,
        metadata: BatchMetadata {
            profile_ids: (0..n).map(|i| ProfileId(format!("S{i}"))).collect(),
            dose: Array2::from_shape_fn((n, 1), |(i, _)| doses[i]),
            route: vec![Route::Extravascular; n],
            infusion_duration: None,
            interval_bounds: None,
            urine: None,
            first_dose_profile_index: None,
            units: UnitSpecification {
                concentration: "ng/mL".into(),
                time: "h".into(),
                dose: "mg".into(),
            },
        },
    }
}

fn close(a: f64, b: f64, tol: f64) -> bool {
    (a.is_nan() && b.is_nan()) || a == b || (a - b).abs() <= tol
}

fn assert_vec_close(a: &[f64], b: &[f64], tol: f64, what: &str) {
    assert_eq!(a.len(), b.len(), "{what}: length");
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert!(close(*x, *y, tol), "{what}[{i}]: {x} vs {y}");
    }
}

fn assert_matrix_close(a: &Array2<f64>, b: &Array2<f64>, tol: f64, what: &str) {
    assert_eq!(a.dim(), b.dim(), "{what}: shape");
    for ((i, j), x) in a.indexed_iter() {
        assert!(
            close(*x, b[[i, j]], tol),
            "{what}[{i},{j}]: {x} vs {}",
            b[[i, j]]
        );
    }
}

fn sorted_triggers(t: &[PointRuleTrigger]) -> Vec<(usize, usize, String, f64, f64)> {
    let mut v: Vec<_> = t
        .iter()
        .map(|x| {
            (
                x.profile_index,
                x.time_index,
                x.rule.clone(),
                x.test_statistic,
                x.threshold,
            )
        })
        .collect();
    v.sort_by(|a, b| (a.0, a.1, &a.2).cmp(&(b.0, b.1, &b.2)));
    v
}

fn assert_triggers_equal(a: &[PointRuleTrigger], b: &[PointRuleTrigger], what: &str) {
    let (a, b) = (sorted_triggers(a), sorted_triggers(b));
    assert_eq!(a.len(), b.len(), "{what}: trigger count");
    for (x, y) in a.iter().zip(&b) {
        assert_eq!(
            (x.0, x.1, &x.2),
            (y.0, y.1, &y.2),
            "{what}: trigger identity"
        );
        assert!(
            close(x.3, y.3, 1e-10),
            "{what}: statistic {} vs {}",
            x.3,
            y.3
        );
        assert!(
            close(x.4, y.4, 1e-10),
            "{what}: threshold {} vs {}",
            x.4,
            y.4
        );
    }
}

fn mad_grubbs_iqr_rules() -> Vec<PointOutlierRule> {
    vec![
        PointOutlierRule::RobustMad { threshold: 3.0 },
        PointOutlierRule::Grubbs { alpha: 0.05 },
        PointOutlierRule::TukeyIqr { multiplier: 1.5 },
        PointOutlierRule::ZScore { threshold: 1.5 },
        PointOutlierRule::DixonsQ { alpha: 0.05 },
    ]
}

// ---------------------------------------------------------------- Tier 1

#[test]
fn tier1_grouped_flags_the_within_dose_spike_that_pooling_hides() {
    let batch = dose_batch();
    let rules = [PointOutlierRule::RobustMad { threshold: 3.0 }];
    let pooled = screen_observation_outliers(&batch, &rules, OutlierScale::Identity).unwrap();
    assert!(
        !pooled.flagged_mask[[SPIKE.0, SPIKE.1]],
        "pooled MAD compares across dose levels and must not see the spike"
    );
    let grouped = screen_observation_outliers_stratified(
        &batch,
        &rules,
        OutlierScale::Identity,
        &dose_strata(),
    )
    .unwrap();
    assert!(grouped.report.flagged_mask[[SPIKE.0, SPIKE.1]]);
    // The trigger carries the global profile index and id, not an index within its stratum.
    let hit = grouped
        .report
        .triggers
        .iter()
        .find(|t| t.time_index == SPIKE.1)
        .expect("spike trigger");
    assert_eq!(hit.profile_index, SPIKE.0);
    assert_eq!(hit.profile_id, ProfileId(format!("S{}", SPIKE.0)));
    // The actual sampling time of that occasion is the profile's own, not a nominal time.
    assert_eq!(hit.actual_time, batch.actual_time[[SPIKE.0, SPIKE.1]]);
}

#[test]
fn tier1_grouped_tensor_and_reference_agree() {
    let batch = dose_batch();
    let strata = dose_strata();
    for scale in [OutlierScale::Identity, OutlierScale::Log] {
        let rules = mad_grubbs_iqr_rules();
        let a = screen_observation_outliers_stratified(&batch, &rules, scale, &strata).unwrap();
        let b = screen_observation_outliers_stratified_reference(&batch, &rules, scale, &strata)
            .unwrap();
        assert_eq!(
            a.report.flagged_mask, b.report.flagged_mask,
            "mask {scale:?}"
        );
        assert_eq!(a.report.flags_per_profile, b.report.flags_per_profile);
        assert_matrix_close(
            &a.report.test_statistics,
            &b.report.test_statistics,
            1e-10,
            "test_statistics",
        );
        assert_triggers_equal(&a.report.triggers, &b.report.triggers, "tier 1");
        assert_eq!(a.strata, b.strata);
    }
}

#[test]
fn tier1_one_stratum_reproduces_the_pooled_result_in_both_engines() {
    let batch = dose_batch();
    let pooled_map = StratumMap::pooled(batch.concentration.nrows());
    let rules = mad_grubbs_iqr_rules();
    let pooled = screen_observation_outliers(&batch, &rules, OutlierScale::Identity).unwrap();
    let via =
        screen_observation_outliers_stratified(&batch, &rules, OutlierScale::Identity, &pooled_map)
            .unwrap();
    assert_eq!(pooled.flagged_mask, via.report.flagged_mask);
    assert_eq!(pooled.flags_per_profile, via.report.flags_per_profile);
    assert_eq!(pooled.test_statistics, via.report.test_statistics);
    assert_eq!(pooled.triggers, via.report.triggers);

    let ref_pooled = screen_observation_outliers_reference(&batch, &rules, OutlierScale::Identity);
    let ref_via = screen_observation_outliers_stratified_reference(
        &batch,
        &rules,
        OutlierScale::Identity,
        &pooled_map,
    )
    .unwrap();
    assert_eq!(ref_pooled.flagged_mask, ref_via.report.flagged_mask);
    assert_eq!(ref_pooled.test_statistics, ref_via.report.test_statistics);
    assert_eq!(ref_pooled.triggers, ref_via.report.triggers);
}

#[test]
fn kinetic_curvature_is_identical_grouped_and_pooled() {
    let batch = dose_batch();
    // A threshold that fires for some profiles of every dose group, so the comparison has
    // content: grouping must not normalise or otherwise change the raw-scale statistic.
    let rules = [PointOutlierRule::KineticCurvature { max_curvature: 1.0 }];
    let pooled = screen_observation_outliers(&batch, &rules, OutlierScale::Identity).unwrap();
    assert!(
        !pooled.triggers.is_empty(),
        "fixture must trigger curvature"
    );
    let grouped = screen_observation_outliers_stratified(
        &batch,
        &rules,
        OutlierScale::Identity,
        &dose_strata(),
    )
    .unwrap();
    assert_eq!(pooled.flagged_mask, grouped.report.flagged_mask);
    assert_eq!(pooled.test_statistics, grouped.report.test_statistics);
    assert_eq!(pooled.flags_per_profile, grouped.report.flags_per_profile);
    assert_triggers_equal(&pooled.triggers, &grouped.report.triggers, "curvature");
}

#[test]
fn tier1_summary_reports_each_strata_largest_occasion_cohort() {
    let batch = dose_batch();
    let grouped = screen_observation_outliers_stratified(
        &batch,
        &mad_grubbs_iqr_rules(),
        OutlierScale::Identity,
        &dose_strata(),
    )
    .unwrap();
    let sizes: Vec<usize> = grouped.strata.iter().map(|s| s.n_profiles).collect();
    assert_eq!(sizes, vec![5, 4, 2, 1]);
    // t = 0 has concentration 0 for everyone (usable, and identity scale keeps it), so every
    // profile of a stratum is in its occasion cohort.
    let largest: Vec<usize> = grouped
        .strata
        .iter()
        .map(|s| s.max_occasion_cohort)
        .collect();
    assert_eq!(largest, vec![5, 4, 2, 1]);
}

// ---------------------------------------------------------------- Tier 2

#[test]
fn tier2_small_strata_are_skipped_with_a_status_and_do_not_contaminate_others() {
    let batch = dose_batch();
    let strata = dose_strata();
    let spec = ExposureSpec::default();
    let g = detect_trajectory_outliers_stratified(
        &te(),
        &batch,
        0.80,
        OutlierScale::Identity,
        &spec,
        &strata,
    )
    .unwrap();

    let status: Vec<&StratumStatus> = g.strata.iter().map(|s| &s.status).collect();
    assert_eq!(status[0], &StratumStatus::Computed);
    assert_eq!(status[1], &StratumStatus::Computed);
    for (s, n) in [(2, 2usize), (3, 1usize)] {
        assert_eq!(
            status[s],
            &StratumStatus::InsufficientProfiles {
                n_profiles: n,
                min_profiles: MIN_TRAJECTORY_PROFILES
            }
        );
        assert!(g.strata[s].cutoff.is_none());
    }
    for (p, &stratum) in ASSIGNMENT.iter().enumerate() {
        if matches!(stratum, 2 | 3) {
            assert!(g.report.mahalanobis_distance[p].is_nan(), "profile {p}");
            assert!(!g.report.flagged_profiles[p], "profile {p}");
        } else {
            assert!(g.report.mahalanobis_distance[p].is_finite(), "profile {p}");
        }
    }

    // Each computed stratum is exactly the pooled screen of its own profiles alone: no
    // information crosses strata.
    for s in [0usize, 1] {
        let members = strata.members(s);
        let alone = detect_trajectory_outliers(
            &te(),
            &batch.select_profiles(&members),
            0.80,
            OutlierScale::Identity,
            &spec,
        )
        .unwrap();
        for (local, &global) in members.iter().enumerate() {
            assert!(close(
                g.report.mahalanobis_distance[global],
                alone.mahalanobis_distance[local],
                1e-12
            ));
            assert_eq!(
                g.report.flagged_profiles[global],
                alone.flagged_profiles[local]
            );
        }
    }

    // The pooled screen over everyone is a different (and here a dose-dominated) analysis.
    let pooled =
        detect_trajectory_outliers(&te(), &batch, 0.80, OutlierScale::Identity, &spec).unwrap();
    // Tier 4's per-profile LOTO swing is the pooled value for every profile, in skipped
    // strata too.
    assert_vec_close(
        &g.report.max_loto_auc_swing,
        &pooled.max_loto_auc_swing,
        0.0,
        "max_loto_auc_swing",
    );
}

#[test]
fn tier2_grouped_tensor_and_reference_agree_at_small_n_and_non_integral_positions() {
    let batch = dose_batch();
    let strata = dose_strata();
    let spec = ExposureSpec::default();
    // n = 5 and n = 4 strata give (n-1)*q non-integral for these quantiles.
    for q in [0.5, 0.75, 0.80, 0.90] {
        for scale in [OutlierScale::Identity, OutlierScale::Log] {
            let a = detect_trajectory_outliers_stratified(&te(), &batch, q, scale, &spec, &strata)
                .unwrap();
            let b = detect_trajectory_outliers_stratified_reference(
                &re(),
                &batch,
                q,
                scale,
                &spec,
                &strata,
            )
            .unwrap();
            assert_eq!(
                a.report.flagged_profiles, b.report.flagged_profiles,
                "q={q}"
            );
            assert_vec_close(
                &a.report.mahalanobis_distance,
                &b.report.mahalanobis_distance,
                1e-10,
                "distance",
            );
            assert_vec_close(
                &a.report.max_loto_auc_swing,
                &b.report.max_loto_auc_swing,
                1e-10,
                "loto",
            );
            assert_eq!(a.strata.len(), b.strata.len());
            for (x, y) in a.strata.iter().zip(&b.strata) {
                assert_eq!(
                    (x.stratum, x.n_profiles, &x.status),
                    (y.stratum, y.n_profiles, &y.status)
                );
                match (x.cutoff, y.cutoff) {
                    (Some(u), Some(v)) => assert!(close(u, v, 1e-10), "cutoff {u} vs {v}"),
                    (None, None) => {}
                    other => panic!("cutoff mismatch {other:?}"),
                }
            }
        }
    }
}

#[test]
fn tier2_one_stratum_reproduces_the_pooled_result() {
    let batch = dose_batch();
    let spec = ExposureSpec::default();
    let pooled_map = StratumMap::pooled(batch.concentration.nrows());
    let pooled =
        detect_trajectory_outliers(&te(), &batch, 0.80, OutlierScale::Identity, &spec).unwrap();
    let via = detect_trajectory_outliers_stratified(
        &te(),
        &batch,
        0.80,
        OutlierScale::Identity,
        &spec,
        &pooled_map,
    )
    .unwrap();
    assert_eq!(pooled.mahalanobis_distance, via.report.mahalanobis_distance);
    assert_eq!(pooled.flagged_profiles, via.report.flagged_profiles);
    assert_eq!(pooled.max_loto_auc_swing, via.report.max_loto_auc_swing);

    let ref_pooled =
        detect_trajectory_outliers_reference(&re(), &batch, 0.80, OutlierScale::Identity, &spec)
            .unwrap();
    let ref_via = detect_trajectory_outliers_stratified_reference(
        &re(),
        &batch,
        0.80,
        OutlierScale::Identity,
        &spec,
        &pooled_map,
    )
    .unwrap();
    assert_eq!(
        ref_pooled.mahalanobis_distance,
        ref_via.report.mahalanobis_distance
    );
    assert_eq!(ref_pooled.flagged_profiles, ref_via.report.flagged_profiles);
}

// ---------------------------------------------------------------- Tier 3

fn metric_values(batch: &BatchInput, metric: MetricId) -> Vec<f64> {
    te().profile_metric_values(batch, metric, &ExposureSpec::default())
        .unwrap()
}

#[test]
fn tier3_grouped_tensor_and_reference_agree_and_use_stratum_statistics() {
    let batch = dose_batch();
    let strata = dose_strata();
    let ids = batch.metadata.profile_ids.clone();
    let rules = mad_grubbs_iqr_rules();
    for metric in [MetricId::AucLast, MetricId::Cmax] {
        let values = metric_values(&batch, metric);
        for scale in [OutlierScale::Identity, OutlierScale::Log] {
            let a =
                screen_metric_outliers_stratified(&values, &ids, metric, &rules, scale, &strata)
                    .unwrap();
            let b = screen_metric_outliers_stratified_reference(
                &values, &ids, metric, &rules, scale, &strata,
            )
            .unwrap();
            assert_eq!(a.outlier_indices, b.outlier_indices, "{metric:?} {scale:?}");
            if metric == MetricId::AucLast && scale == OutlierScale::Identity {
                assert!(
                    a.outlier_indices.contains(&SPIKE.0),
                    "the spiked dose-10 profile must be a grouped AUClast outlier"
                );
            }
            assert_eq!(a.triggers.len(), b.triggers.len());
            for (x, y) in a.triggers.iter().zip(&b.triggers) {
                assert_eq!((x.profile_index, &x.rule), (y.profile_index, &y.rule));
                assert!(close(x.test_statistic, y.test_statistic, 1e-10));
                assert_eq!(x.profile_id, ids[x.profile_index], "global id");
            }
            for (x, y) in a.strata.iter().zip(&b.strata) {
                assert!(close(x.clean_mean, y.clean_mean, 1e-10));
                assert!(close(x.clean_sd, y.clean_sd, 1e-10));
            }
        }

        // Each stratum's mean/SD come from its own values only.
        let g = screen_metric_outliers_stratified(
            &values,
            &ids,
            metric,
            &rules,
            OutlierScale::Identity,
            &strata,
        )
        .unwrap();
        for s in 0..strata.n_strata() {
            let own: Vec<f64> = strata.members(s).iter().map(|&p| values[p]).collect();
            let mean = own.iter().sum::<f64>() / own.len() as f64;
            assert!(
                close(g.strata[s].clean_mean, mean, 1e-9),
                "stratum {s} mean"
            );
        }
    }
}

#[test]
fn tier3_one_stratum_reproduces_the_pooled_result() {
    let batch = dose_batch();
    let ids = batch.metadata.profile_ids.clone();
    let rules = mad_grubbs_iqr_rules();
    let values = metric_values(&batch, MetricId::AucLast);
    let pooled_map = StratumMap::pooled(values.len());
    let pooled = screen_metric_outliers(
        &values,
        &ids,
        MetricId::AucLast,
        &rules,
        OutlierScale::Identity,
    )
    .unwrap();
    let via = screen_metric_outliers_stratified(
        &values,
        &ids,
        MetricId::AucLast,
        &rules,
        OutlierScale::Identity,
        &pooled_map,
    )
    .unwrap();
    assert_eq!(pooled.outlier_indices, via.outlier_indices);
    assert_eq!(pooled.triggers, via.triggers);
    assert_eq!(pooled.clean_mean, via.strata[0].clean_mean);
    assert_eq!(pooled.clean_sd, via.strata[0].clean_sd);

    let ref_pooled = screen_metric_outliers_reference(
        &values,
        &ids,
        MetricId::AucLast,
        &rules,
        OutlierScale::Identity,
    )
    .unwrap();
    let ref_via = screen_metric_outliers_stratified_reference(
        &values,
        &ids,
        MetricId::AucLast,
        &rules,
        OutlierScale::Identity,
        &pooled_map,
    )
    .unwrap();
    assert_eq!(ref_pooled.outlier_indices, ref_via.outlier_indices);
    assert_eq!(ref_pooled.triggers, ref_via.triggers);
}

// ---------------------------------------------------------------- Tier 4 and 5

#[test]
fn tier4_is_per_profile_so_a_stratum_sub_batch_gives_the_pooled_rows() {
    let batch = dose_batch();
    let strata = dose_strata();
    let spec = ExposureSpec::default();
    let whole =
        compute_metric_sensitivity_and_loto(&te(), &batch, MetricId::AucLast, &spec).unwrap();
    let whole_ref =
        compute_metric_sensitivity_and_loto_reference(&re(), &batch, MetricId::AucLast, &spec)
            .unwrap();
    for s in 0..strata.n_strata() {
        let members = strata.members(s);
        let sub = batch.select_profiles(&members);
        let part =
            compute_metric_sensitivity_and_loto(&te(), &sub, MetricId::AucLast, &spec).unwrap();
        for (local, &global) in members.iter().enumerate() {
            for t in 0..N_TIME {
                assert!(close(
                    part.point_derivatives[[local, t]],
                    whole.point_derivatives[[global, t]],
                    1e-12
                ));
                assert!(close(
                    part.loto_delta_impacts[[local, t]],
                    whole.loto_delta_impacts[[global, t]],
                    1e-12
                ));
            }
        }
    }
    assert_matrix_close(
        &whole.point_derivatives,
        &whole_ref.point_derivatives,
        1e-8,
        "tier 4 derivatives",
    );
}

#[test]
fn tier5_grouped_tensor_and_reference_agree_with_per_stratum_status() {
    let batch = dose_batch();
    let strata = dose_strata();
    let spec = ExposureSpec::default();
    for metric in [MetricId::AucLast, MetricId::Cmax, MetricId::Tmax] {
        let a = compute_cohort_mean_sensitivity_stratified(&te(), &batch, metric, &spec, &strata)
            .unwrap();
        let b = compute_cohort_mean_sensitivity_stratified_reference(
            &re(),
            &batch,
            metric,
            &spec,
            &strata,
        )
        .unwrap();
        assert_eq!(a.mean_kind, b.mean_kind);
        assert_matrix_close(&a.d_mean_d_conc, &b.d_mean_d_conc, 1e-8, "d_mean_d_conc");
        for (x, y) in a.strata.iter().zip(&b.strata) {
            assert_eq!(
                (x.stratum, x.n_profiles, &x.status),
                (y.stratum, y.n_profiles, &y.status)
            );
            match (x.cohort_mean, y.cohort_mean) {
                (Some(u), Some(v)) => assert!(close(u, v, 1e-9)),
                (None, None) => {}
                other => panic!("cohort_mean mismatch {other:?}"),
            }
        }
        // The one-profile stratum cannot support a cohort mean; the 2-profile one can.
        assert_eq!(
            a.strata[3].status,
            StratumStatus::InsufficientProfiles {
                n_profiles: 1,
                min_profiles: 2
            }
        );
        assert!(a.strata[2].status.is_computed());
        for p in (0..batch.concentration.nrows()).filter(|&p| ASSIGNMENT[p] == 3) {
            assert!(a.d_mean_d_conc.row(p).iter().all(|&d| d == 0.0));
        }
    }
}

#[test]
fn tier5_stratum_matches_the_pooled_run_on_its_own_profiles_and_has_its_own_mean() {
    let batch = dose_batch();
    let strata = dose_strata();
    let spec = ExposureSpec::default();
    let g = compute_cohort_mean_sensitivity_stratified(
        &te(),
        &batch,
        MetricId::AucLast,
        &spec,
        &strata,
    )
    .unwrap();
    for s in [0usize, 1, 2] {
        let members = strata.members(s);
        let alone = compute_cohort_mean_sensitivity(
            &te(),
            &batch.select_profiles(&members),
            MetricId::AucLast,
            &spec,
        )
        .unwrap();
        assert_eq!(g.strata[s].cohort_mean, Some(alone.cohort_mean));
        for (local, &global) in members.iter().enumerate() {
            for t in 0..N_TIME {
                assert_eq!(
                    g.d_mean_d_conc[[global, t]],
                    alone.d_mean_d_conc[[local, t]]
                );
            }
        }
    }
    // Dose-scaled strata have clearly different cohort means (pooling them would not).
    let m0 = g.strata[0].cohort_mean.unwrap();
    let m1 = g.strata[1].cohort_mean.unwrap();
    assert!(
        m1 > 5.0 * m0,
        "stratum means {m0} and {m1} must differ by dose"
    );
    // Influential samples are global and capped per stratum.
    assert!(g
        .top_influential_samples
        .iter()
        .all(|e| e.profile_id == batch.metadata.profile_ids[e.profile_index]));
}

#[test]
fn tier5_one_stratum_reproduces_the_pooled_result() {
    let batch = dose_batch();
    let spec = ExposureSpec::default();
    let pooled_map = StratumMap::pooled(batch.concentration.nrows());
    let pooled = compute_cohort_mean_sensitivity(&te(), &batch, MetricId::AucLast, &spec).unwrap();
    let via = compute_cohort_mean_sensitivity_stratified(
        &te(),
        &batch,
        MetricId::AucLast,
        &spec,
        &pooled_map,
    )
    .unwrap();
    assert_eq!(pooled.d_mean_d_conc, via.d_mean_d_conc);
    assert_eq!(Some(pooled.cohort_mean), via.strata[0].cohort_mean);
    assert_eq!(
        pooled.top_influential_samples.len(),
        via.top_influential_samples.len()
    );

    let ref_pooled =
        compute_cohort_mean_sensitivity_reference(&re(), &batch, MetricId::AucLast, &spec).unwrap();
    let ref_via = compute_cohort_mean_sensitivity_stratified_reference(
        &re(),
        &batch,
        MetricId::AucLast,
        &spec,
        &pooled_map,
    )
    .unwrap();
    assert_eq!(ref_pooled.d_mean_d_conc, ref_via.d_mean_d_conc);
}

#[test]
fn tier5_one_unquantifiable_stratum_is_skipped_not_fatal() {
    // Every concentration of profile 7 (dose-100 stratum) is zero, so its AUClast is not
    // positive and a geometric cohort mean over that stratum is undefined. The pooled screen
    // aborts on this batch; the grouped screen skips just that stratum.
    let mut batch = dose_batch();
    for t in 0..N_TIME {
        batch.concentration[[7, t]] = 0.0;
    }
    let strata = dose_strata();
    let spec = ExposureSpec::default();
    assert!(compute_cohort_mean_sensitivity(&te(), &batch, MetricId::AucLast, &spec).is_err());

    let a = compute_cohort_mean_sensitivity_stratified(
        &te(),
        &batch,
        MetricId::AucLast,
        &spec,
        &strata,
    )
    .unwrap();
    let b = compute_cohort_mean_sensitivity_stratified_reference(
        &re(),
        &batch,
        MetricId::AucLast,
        &spec,
        &strata,
    )
    .unwrap();
    for r in [&a, &b] {
        assert_eq!(r.strata[1].status, StratumStatus::ExposureNotQuantifiable);
        assert!(r.strata[0].status.is_computed(), "other strata unaffected");
        assert!(r.strata[2].status.is_computed());
    }
    assert_matrix_close(&a.d_mean_d_conc, &b.d_mean_d_conc, 1e-8, "d_mean_d_conc");
}

// ---------------------------------------------------------------- plumbing

#[test]
fn stratum_map_must_cover_the_batch() {
    let batch = dose_batch();
    let short = StratumMap::pooled(3);
    assert!(screen_observation_outliers_stratified(
        &batch,
        &mad_grubbs_iqr_rules(),
        OutlierScale::Identity,
        &short
    )
    .is_err());
    assert!(screen_observation_outliers_stratified_reference(
        &batch,
        &mad_grubbs_iqr_rules(),
        OutlierScale::Identity,
        &short
    )
    .is_err());
}

#[test]
fn select_profiles_restricts_every_per_profile_field_in_order() {
    let mut batch = dose_batch();
    let (n, t) = batch.concentration.dim();
    batch.nominal_time = Some(Array2::from_shape_fn((n, t), |(i, j)| (i * 10 + j) as f64));
    batch.lloq = Some(Array2::from_shape_fn((n, t), |(i, _)| 0.1 * i as f64));
    batch.blq[[4, 1]] = true;
    batch.excluded[[9, 2]] = true;
    batch.metadata.infusion_duration = Some(Array2::from_shape_fn((n, 1), |(i, _)| i as f64));
    batch.metadata.interval_bounds = Some(Array2::from_shape_fn((n, 1), |(i, _)| 24.0 + i as f64));
    batch.metadata.route[5] = Route::IntravenousBolus;
    batch.metadata.urine = Some(UrineCollectionData {
        concentration: Array2::from_shape_fn((n, 2), |(i, j)| (i * 2 + j) as f64),
        volume: Array2::from_shape_fn((n, 2), |(i, j)| 100.0 + (i + j) as f64),
        volume_known: Array2::from_shape_fn((n, 2), |(i, j)| (i + j) % 2 == 0),
        interval_complete: Array2::from_shape_fn((n, 2), |(i, _)| i % 3 != 0),
    });
    // Profile 8 pairs with profile 5, profile 11 with profile 0 (not selected below).
    let mut first_dose: Vec<Option<usize>> = vec![None; n];
    first_dose[8] = Some(5);
    first_dose[11] = Some(0);
    batch.metadata.first_dose_profile_index = Some(first_dose);

    let pick = [9usize, 4, 5, 8, 11];
    let sub = batch.select_profiles(&pick);
    assert_eq!(sub.concentration.dim(), (pick.len(), t));
    for (local, &g) in pick.iter().enumerate() {
        assert_eq!(sub.concentration.row(local), batch.concentration.row(g));
        assert_eq!(sub.actual_time.row(local), batch.actual_time.row(g));
        assert_eq!(sub.blq.row(local), batch.blq.row(g));
        assert_eq!(sub.excluded.row(local), batch.excluded.row(g));
        assert_eq!(sub.observed.row(local), batch.observed.row(g));
        assert_eq!(
            sub.nominal_time.as_ref().unwrap().row(local),
            batch.nominal_time.as_ref().unwrap().row(g)
        );
        assert_eq!(
            sub.lloq.as_ref().unwrap().row(local),
            batch.lloq.as_ref().unwrap().row(g)
        );
        assert_eq!(
            sub.metadata.profile_ids[local],
            batch.metadata.profile_ids[g]
        );
        assert_eq!(sub.metadata.dose.row(local), batch.metadata.dose.row(g));
        assert_eq!(sub.metadata.route[local], batch.metadata.route[g]);
        let (su, bu) = (
            sub.metadata.urine.as_ref().unwrap(),
            batch.metadata.urine.as_ref().unwrap(),
        );
        assert_eq!(su.concentration.row(local), bu.concentration.row(g));
        assert_eq!(su.volume_known.row(local), bu.volume_known.row(g));
        assert_eq!(su.interval_complete.row(local), bu.interval_complete.row(g));
        assert_eq!(
            sub.metadata.infusion_duration.as_ref().unwrap().row(local),
            batch.metadata.infusion_duration.as_ref().unwrap().row(g)
        );
        assert_eq!(
            sub.metadata.interval_bounds.as_ref().unwrap().row(local),
            batch.metadata.interval_bounds.as_ref().unwrap().row(g)
        );
    }
    // Profile 8 (local 3) pointed at profile 5 (local 2); profile 11 pointed outside.
    let fd = sub.metadata.first_dose_profile_index.as_ref().unwrap();
    assert_eq!(fd[3], Some(2));
    assert_eq!(fd[4], None);
    assert_eq!(sub.metadata.units, batch.metadata.units);
}
