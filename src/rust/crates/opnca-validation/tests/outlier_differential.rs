//! Differential tests for observation and trajectory outlier detection.

use ndarray::array;
use opnca_backend_ndarray::NdarrayBackend;
use opnca_policy::ExposureSpec;
use opnca_reference_engine::outliers::{
    compute_cohort_mean_sensitivity_reference, detect_trajectory_outliers_reference,
    screen_observation_outliers_reference,
};
use opnca_reference_engine::{ReferenceEngine, ReferenceTerminalMode};
use opnca_tensor_engine::outliers::{
    compute_cohort_mean_sensitivity, detect_trajectory_outliers, screen_observation_outliers,
};
use opnca_tensor_engine::TensorEngine;
use opnca_types::{
    AxisLayout, BatchInput, BatchMetadata, MeanKind, MetricId, OutlierScale, PointOutlierRule,
    ProfileId, Route, UnitSpecification,
};

fn create_test_batch() -> BatchInput {
    // 6 subjects, 5 timepoints. Profile 2 has an anomalous spike at t=2.
    let concentration = array![
        [0.0, 10.0, 8.0, 4.0, 2.0],
        [0.0, 10.5, 7.8, 4.2, 1.9],
        [0.0, 9.8, 28.5, 3.9, 2.1], // Spike at t=2 (28.5 vs ~8.0)
        [0.0, 10.2, 8.1, 4.1, 2.0],
        [0.0, 9.9, 8.2, 4.0, 2.2],
        [0.0, 10.1, 7.9, 4.3, 1.8],
    ];
    let actual_time = array![
        [0.0, 1.0, 2.0, 4.0, 8.0],
        [0.0, 1.0, 2.0, 4.0, 8.0],
        [0.0, 1.0, 2.0, 4.0, 8.0],
        [0.0, 1.0, 2.0, 4.0, 8.0],
        [0.0, 1.0, 2.0, 4.0, 8.0],
        [0.0, 1.0, 2.0, 4.0, 8.0],
    ];

    let n = 6;
    let t = 5;
    BatchInput {
        concentration,
        actual_time,
        nominal_time: None,
        structural: ndarray::Array2::from_elem((n, t), false),
        observed: ndarray::Array2::from_elem((n, t), true),
        blq: ndarray::Array2::from_elem((n, t), false),
        missing: ndarray::Array2::from_elem((n, t), false),
        excluded: ndarray::Array2::from_elem((n, t), false),
        lloq: None,
        layout: AxisLayout::DenseRectangular,
        metadata: BatchMetadata {
            profile_ids: (0..n).map(|i| ProfileId(format!("S{i}"))).collect(),
            dose: ndarray::Array2::from_elem((n, 1), 100.0),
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

#[test]
fn zscore_and_grubbs_detect_known_spike() {
    let batch = create_test_batch();
    let rules = vec![
        PointOutlierRule::ZScore { threshold: 2.0 },
        PointOutlierRule::Grubbs { alpha: 0.05 },
        PointOutlierRule::TukeyIqr { multiplier: 1.5 },
        PointOutlierRule::DixonsQ { alpha: 0.05 },
        PointOutlierRule::KineticCurvature {
            max_curvature: 25.0,
        },
    ];

    let tensor_rep = screen_observation_outliers(&batch, &rules, OutlierScale::Identity).unwrap();
    let ref_rep = screen_observation_outliers_reference(&batch, &rules, OutlierScale::Identity);

    assert_eq!(tensor_rep.flagged_mask, ref_rep.flagged_mask);
    assert_eq!(tensor_rep.flags_per_profile, ref_rep.flags_per_profile);

    // Profile 2, timepoint 2 must be flagged
    assert!(
        tensor_rep.flagged_mask[[2, 2]],
        "Profile 2 spike at t=2 must be flagged by outlier rules"
    );
    assert_eq!(tensor_rep.flags_per_profile[2], 1);
    assert_eq!(tensor_rep.flags_per_profile[0], 0);
}

#[test]
fn trajectory_mahalanobis_flags_anomalous_profile() {
    let batch = create_test_batch();

    let tensor_rep = detect_trajectory_outliers(
        &te(),
        &batch,
        0.80,
        OutlierScale::Identity,
        &ExposureSpec::default(),
    )
    .unwrap();
    let ref_rep = detect_trajectory_outliers_reference(
        &re(),
        &batch,
        0.80,
        OutlierScale::Identity,
        &ExposureSpec::default(),
    )
    .unwrap();

    assert_eq!(tensor_rep.flagged_profiles, ref_rep.flagged_profiles);

    // Profile 2 must have the highest Mahalanobis distance
    let max_dist_idx = tensor_rep
        .mahalanobis_distance
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
        .map(|(idx, _)| idx)
        .unwrap();

    assert_eq!(
        max_dist_idx, 2,
        "Profile 2 must have largest Mahalanobis distance"
    );
    assert!(tensor_rep.flagged_profiles[2]);
    assert!(tensor_rep.max_loto_auc_swing[2] > 10.0);
}

/// The Tier 2 flag cutoff is the linear-interpolated `q`-quantile of the cohort's own
/// Mahalanobis distances in both engines. The reference engine used to take a rounded order
/// statistic, which agrees with interpolation only when `(n - 1) * q` is an integer (n = 6,
/// q = 0.80 here), so any other quantile (0.90 gives 4.5) made the engines disagree.
#[test]
fn trajectory_cutoff_agrees_for_non_integral_quantile_positions() {
    let batch = create_test_batch();
    for q in [0.50, 0.55, 0.75, 0.80, 0.90, 0.95] {
        let tensor_rep = detect_trajectory_outliers(
            &te(),
            &batch,
            q,
            OutlierScale::Identity,
            &ExposureSpec::default(),
        )
        .unwrap();
        let ref_rep = detect_trajectory_outliers_reference(
            &re(),
            &batch,
            q,
            OutlierScale::Identity,
            &ExposureSpec::default(),
        )
        .unwrap();
        assert_eq!(
            tensor_rep.flagged_profiles, ref_rep.flagged_profiles,
            "flags differ at q = {q}"
        );
        for (a, b) in tensor_rep
            .mahalanobis_distance
            .iter()
            .zip(&ref_rep.mahalanobis_distance)
        {
            assert!((a - b).abs() < 1e-10, "distance differs at q = {q}");
        }
    }
}

#[test]
fn metric_outliers_screen_differential() {
    use opnca_reference_engine::outliers::screen_metric_outliers_reference;
    use opnca_tensor_engine::outliers::screen_metric_outliers;
    use opnca_types::MetricId;

    let auc_values = vec![
        120.5, 125.0, 119.8, 122.4, 380.0, // Index 4 is a massive outlier
        121.0, 124.5, 118.9, 123.0, 126.1,
    ];
    let profile_ids: Vec<ProfileId> = (0..auc_values.len())
        .map(|i| ProfileId(format!("P{i:02}")))
        .collect();

    let rules = vec![
        PointOutlierRule::ZScore { threshold: 2.5 },
        PointOutlierRule::TukeyIqr { multiplier: 1.5 },
        PointOutlierRule::Grubbs { alpha: 0.05 },
        PointOutlierRule::RobustMad { threshold: 3.0 },
    ];

    let tensor_rep = screen_metric_outliers(
        &auc_values,
        &profile_ids,
        MetricId::AucLast,
        &rules,
        OutlierScale::Identity,
    )
    .unwrap();
    let ref_rep = screen_metric_outliers_reference(
        &auc_values,
        &profile_ids,
        MetricId::AucLast,
        &rules,
        OutlierScale::Identity,
    )
    .unwrap();

    assert_eq!(tensor_rep.outlier_indices, ref_rep.outlier_indices);
    assert_eq!(tensor_rep.outlier_indices, vec![4]);
    assert!((tensor_rep.clean_mean - ref_rep.clean_mean).abs() < 1e-10);
    assert!((tensor_rep.clean_sd - ref_rep.clean_sd).abs() < 1e-10);
    assert_eq!(tensor_rep.triggers.len(), ref_rep.triggers.len());
}

#[test]
fn crossover_delta_outliers_screen_differential() {
    use opnca_reference_engine::outliers::screen_crossover_delta_outliers_reference;
    use opnca_tensor_engine::outliers::screen_crossover_delta_outliers;
    use opnca_types::{CrossoverDesignSpec, CrossoverDesignType, MetricId};

    let batch = create_test_batch();
    // 6 profiles = 3 subjects in 2x2 crossover
    let design = CrossoverDesignSpec {
        design_type: CrossoverDesignType::TwoByTwo,
        sequences: vec!["RT".into(), "TR".into()],
        subject_sequence: vec![0, 1, 0],
        profile_period: vec![0, 1, 0, 1, 0, 1],
        profile_treatment: vec![
            "R".into(),
            "T".into(),
            "T".into(),
            "R".into(),
            "R".into(),
            "T".into(),
        ],
        profile_subject: vec![0, 0, 1, 1, 2, 2],
    };

    let rules = vec![PointOutlierRule::ZScore { threshold: 1.0 }];

    let tensor_rep = screen_crossover_delta_outliers(
        &te(),
        &batch,
        &design,
        MetricId::AucLast,
        &rules,
        &ExposureSpec::default(),
    )
    .unwrap();
    let ref_rep = screen_crossover_delta_outliers_reference(
        &re(),
        &batch,
        &design,
        MetricId::AucLast,
        &rules,
        &ExposureSpec::default(),
    )
    .unwrap();

    assert_eq!(tensor_rep.flagged_subjects, ref_rep.flagged_subjects);
    assert_eq!(tensor_rep.subject_deltas.len(), 3);
    for (d_t, d_r) in tensor_rep
        .subject_deltas
        .iter()
        .zip(ref_rep.subject_deltas.iter())
    {
        assert!((d_t - d_r).abs() < 1e-10);
    }
}

#[test]
fn metric_sensitivity_and_loto_differential() {
    use opnca_reference_engine::outliers::compute_metric_sensitivity_and_loto_reference;
    use opnca_tensor_engine::outliers::compute_metric_sensitivity_and_loto;
    use opnca_types::MetricId;

    let batch = create_test_batch();
    let tensor_rep = compute_metric_sensitivity_and_loto(
        &te(),
        &batch,
        MetricId::AucLast,
        &ExposureSpec::default(),
    )
    .unwrap();
    let ref_rep = compute_metric_sensitivity_and_loto_reference(
        &re(),
        &batch,
        MetricId::AucLast,
        &ExposureSpec::default(),
    )
    .unwrap();

    assert_eq!(
        tensor_rep.max_leverage_time_indices,
        ref_rep.max_leverage_time_indices
    );
    for p in 0..6 {
        for t in 0..5 {
            let diff_deriv =
                (tensor_rep.point_derivatives[[p, t]] - ref_rep.point_derivatives[[p, t]]).abs();
            let diff_loto =
                (tensor_rep.loto_delta_impacts[[p, t]] - ref_rep.loto_delta_impacts[[p, t]]).abs();
            assert!(
                diff_deriv < 1e-10,
                "Derivative diff exceeds 1e-10 at [p={p}, t={t}]: {diff_deriv}"
            );
            assert!(
                diff_loto < 1e-10,
                "LOTO impact diff exceeds 1e-10 at [p={p}, t={t}]: {diff_loto}"
            );
        }
    }
}

#[test]
fn log_scale_excludes_true_zero_and_blq_without_corrupting_statistics() {
    let mut batch = create_test_batch();
    // t=0 is a true zero (predose) for every profile already. Mark profile 5's t=3 point
    // BLQ as well, so both a "true zero" and an explicit BLQ point are exercised.
    batch.blq[[5, 3]] = true;

    let rules = vec![
        PointOutlierRule::ZScore { threshold: 2.0 },
        PointOutlierRule::RobustMad { threshold: 2.5 },
        PointOutlierRule::TukeyIqr { multiplier: 1.5 },
        PointOutlierRule::Grubbs { alpha: 0.05 },
        PointOutlierRule::KineticCurvature {
            max_curvature: 25.0,
        },
    ];

    let tensor_rep = screen_observation_outliers(&batch, &rules, OutlierScale::Log).unwrap();
    let ref_rep = screen_observation_outliers_reference(&batch, &rules, OutlierScale::Log);

    assert_eq!(tensor_rep.flagged_mask, ref_rep.flagged_mask);
    assert_eq!(tensor_rep.flags_per_profile, ref_rep.flags_per_profile);
    for p in 0..6 {
        for t in 0..5 {
            let diff = (tensor_rep.test_statistics[[p, t]] - ref_rep.test_statistics[[p, t]]).abs();
            assert!(
                diff < 1e-10,
                "log-scale test statistic diff exceeds 1e-10 at [p={p}, t={t}]: {diff}"
            );
        }
    }

    // The true-zero predose column and the explicit BLQ point are never flaggable under
    // log scale — they were excluded from that column/point's fence-fitting entirely.
    for p in 0..6 {
        assert!(
            !tensor_rep.flagged_mask[[p, 0]],
            "true zero must never be flagged under log scale"
        );
    }
    assert!(
        !tensor_rep.flagged_mask[[5, 3]],
        "BLQ point must never be flagged under log scale"
    );

    // The known spike at profile 2, t=2 must still be caught on the log scale too.
    assert!(
        tensor_rep.flagged_mask[[2, 2]],
        "profile 2's spike must still be flagged on the log scale"
    );

    // Trajectory-level (Tier 2) screening must also agree and exclude the zero/BLQ points.
    let tensor_traj = detect_trajectory_outliers(
        &te(),
        &batch,
        0.80,
        OutlierScale::Log,
        &ExposureSpec::default(),
    )
    .unwrap();
    let ref_traj = detect_trajectory_outliers_reference(
        &re(),
        &batch,
        0.80,
        OutlierScale::Log,
        &ExposureSpec::default(),
    )
    .unwrap();
    assert_eq!(tensor_traj.flagged_profiles, ref_traj.flagged_profiles);
    for (d_t, d_r) in tensor_traj
        .mahalanobis_distance
        .iter()
        .zip(ref_traj.mahalanobis_distance.iter())
    {
        assert!((d_t - d_r).abs() < 1e-8);
    }
}

#[test]
fn cohort_mean_sensitivity_differential_geometric_and_arithmetic() {
    let batch = create_test_batch();

    // Geometric mean (AucLast): tensor vs. reference agreement, no crossover design needed.
    let tensor_auc =
        compute_cohort_mean_sensitivity(&te(), &batch, MetricId::AucLast, &ExposureSpec::default())
            .unwrap();
    let ref_auc = compute_cohort_mean_sensitivity_reference(
        &re(),
        &batch,
        MetricId::AucLast,
        &ExposureSpec::default(),
    )
    .unwrap();

    assert_eq!(tensor_auc.mean_kind, MeanKind::Geometric);
    assert!((tensor_auc.cohort_mean - ref_auc.cohort_mean).abs() < 1e-8);
    for p in 0..6 {
        for t in 0..5 {
            let diff = (tensor_auc.d_mean_d_conc[[p, t]] - ref_auc.d_mean_d_conc[[p, t]]).abs();
            assert!(diff < 1e-8, "d(GM)/d(C) diff at [p={p}, t={t}]: {diff}");
        }
    }
    // top_influential_samples must agree between engines too.
    assert_eq!(
        tensor_auc.top_influential_samples.len(),
        ref_auc.top_influential_samples.len()
    );
    for (a, b) in tensor_auc
        .top_influential_samples
        .iter()
        .zip(ref_auc.top_influential_samples.iter())
    {
        assert_eq!(a.profile_index, b.profile_index);
        assert_eq!(a.time_index, b.time_index);
        assert!((a.d_gmr_d_conc - b.d_gmr_d_conc).abs() < 1e-8);
    }

    // A real property worth pinning: every profile shares the same time grid, so AUC's
    // derivative w.r.t. C_{p,t} (the time-weight) is identical across profiles at a given
    // t. Geometric-mean leverage d(GM)/d(C_pt) = GM/N * d(AUC_p)/d(C_pt) / AUC_p is
    // therefore *inversely* proportional to the profile's own AUC — profile 2, whose spike
    // makes AUC_2 the cohort's largest, has the *smallest* per-point leverage on the
    // reported geometric mean at t=2, not the largest. This is the correct, if
    // counter-intuitive, behavior of a log-scale summary (an already-large contributor's
    // own points move it proportionally less) and is exactly the kind of nuance this tool
    // is meant to surface.
    let leverage_at_t2: Vec<f64> = (0..6)
        .map(|p| tensor_auc.d_mean_d_conc[[p, 2]].abs())
        .collect();
    let min_idx = leverage_at_t2
        .iter()
        .enumerate()
        .min_by(|a, b| a.1.partial_cmp(b.1).unwrap())
        .map(|(i, _)| i)
        .unwrap();
    assert_eq!(
        min_idx, 2,
        "profile 2's already-large AUC must give it the smallest geometric-mean leverage at t=2"
    );

    // Arithmetic mean (Tmax): agreement, and a correctly all-zero derivative (Tmax is a
    // selection, not a smooth function of any single concentration).
    let tensor_tmax =
        compute_cohort_mean_sensitivity(&te(), &batch, MetricId::Tmax, &ExposureSpec::default())
            .unwrap();
    let ref_tmax = compute_cohort_mean_sensitivity_reference(
        &re(),
        &batch,
        MetricId::Tmax,
        &ExposureSpec::default(),
    )
    .unwrap();
    assert_eq!(tensor_tmax.mean_kind, MeanKind::Arithmetic);
    assert!((tensor_tmax.cohort_mean - ref_tmax.cohort_mean).abs() < 1e-10);
    // Every profile peaks at t=1 (time 1.0) except profile 2, whose injected spike at
    // t=2 (time 2.0) is itself that profile's Tmax: mean = (1+1+2+1+1+1)/6.
    assert!((tensor_tmax.cohort_mean - 7.0 / 6.0).abs() < 1e-10);
    assert!(tensor_tmax.d_mean_d_conc.iter().all(|&d| d == 0.0));
    assert!(tensor_tmax.top_influential_samples.is_empty());
}

fn te() -> TensorEngine<NdarrayBackend> {
    TensorEngine::new(NdarrayBackend)
}

fn re() -> ReferenceEngine {
    ReferenceEngine::new(ReferenceTerminalMode::RollingSufficientStatistics)
}
