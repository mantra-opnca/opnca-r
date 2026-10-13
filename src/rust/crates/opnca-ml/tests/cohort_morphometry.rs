//! Comprehensive integration test suite for Cohort-Conditioned PK Shape Manifolds & Functional Morphometry (TNO-Morph).

use ndarray::Array2;
use opnca_ml::morphometry::{
    evaluate_feature_attribution, extract_morphological_features, CohortMorphometryConfig,
    CohortMorphometryReconstructor, CohortShapeDictionary, ElasticCurve,
};
use opnca_ml::readout::{model_assisted_nca, ModelAssistedNcaConfig};
use opnca_ml::reconstruction::{QueryGridPolicy, ReconstructionRequest};
use opnca_policy::{
    BlqPolicy, CompatibilityMode, IntegrationMethod, IntegrationPolicy, MissingnessPolicy,
    RoutePolicy, TerminalEstimator, TerminalSelectionPolicy,
};
use opnca_types::{
    AxisLayout, BatchInput, BatchMetadata, Estimand, MetricId, ProfileId, QualityFlag, Route,
    UnitSpecification,
};

#[test]
fn test_biphasic_recirculation_vs_isolated_spike() {
    let times = vec![0.0, 0.5, 1.0, 2.0, 3.5, 5.0, 7.0, 10.0, 16.0, 24.0];
    let _n_times = times.len();

    // 3 true biphasic profiles (rebound peak around t=5.0)
    let biphasic_concs = vec![
        vec![0.0, 4.0, 12.0, 8.0, 4.5, 7.5, 4.0, 2.0, 0.8, 0.2],
        vec![0.0, 4.5, 13.0, 8.5, 5.0, 8.0, 4.2, 2.1, 0.85, 0.22],
        vec![0.0, 3.8, 11.5, 7.8, 4.2, 7.0, 3.8, 1.9, 0.75, 0.18],
    ];

    // 4 clean monophasic profiles
    let monophasic_concs = vec![
        vec![0.0, 4.0, 12.0, 8.0, 5.0, 3.0, 1.8, 0.9, 0.3, 0.05],
        vec![0.0, 4.2, 12.5, 8.3, 5.2, 3.1, 1.9, 0.95, 0.32, 0.06],
        vec![0.0, 3.9, 11.8, 7.9, 4.9, 2.9, 1.7, 0.85, 0.28, 0.04],
        vec![0.0, 4.1, 12.2, 8.1, 5.1, 3.05, 1.85, 0.92, 0.31, 0.055],
    ];

    // 1 monophasic profile with a single random assay spike at t = 5.0 (C = 22.0 instead of 3.0)
    let spiked_conc = vec![0.0, 4.0, 12.0, 8.0, 5.0, 22.0, 1.8, 0.9, 0.3, 0.05];

    let mut cohort_profiles = Vec::new();
    for c in &biphasic_concs {
        cohort_profiles.push((times.clone(), c.clone()));
    }
    for c in &monophasic_concs {
        cohort_profiles.push((times.clone(), c.clone()));
    }
    cohort_profiles.push((times.clone(), spiked_conc.clone()));

    let dict = CohortShapeDictionary::fit_from_cohort(&cohort_profiles, 32, 3).unwrap();

    // 1. Verify that true biphasic profiles confirm secondary rebound extremum
    for c in &biphasic_concs {
        let (reconstructed, _) = dict.project_profile(&times, c);
        let report = evaluate_feature_attribution(&times, c, &dict, &reconstructed);
        assert!(
            report
                .quality_flags
                .contains(&QualityFlag::MorphologicalSecondaryExtremumConfirmed),
            "True biphasic profile should confirm secondary extremum"
        );
    }

    // 2. Verify that spiked profile rejects the isolated spike as noise
    let (reconstructed_spiked, _) = dict.project_profile(&times, &spiked_conc);
    let report_spiked =
        evaluate_feature_attribution(&times, &spiked_conc, &dict, &reconstructed_spiked);
    assert!(
        report_spiked
            .quality_flags
            .contains(&QualityFlag::MorphologicalSpikeRejectedAsNoise),
        "Isolated spike must be rejected as noise"
    );
    assert!(report_spiked.point_contamination_probabilities[5] > 0.85);
}

#[test]
fn test_tmdd_nonlinear_clearance_inflection() {
    let times = vec![0.0, 0.5, 1.0, 2.0, 4.0, 6.0, 8.0, 10.0, 14.0, 20.0];
    // TMDD saturable clearance: slow linear initial decline, sharp acceleration below saturation threshold
    let tmdd_concs = vec![
        vec![100.0, 90.0, 82.0, 68.0, 48.0, 28.0, 8.0, 1.2, 0.1, 0.01],
        vec![105.0, 94.0, 85.0, 71.0, 50.0, 29.0, 8.5, 1.3, 0.11, 0.01],
        vec![95.0, 86.0, 78.0, 64.0, 45.0, 26.0, 7.5, 1.1, 0.09, 0.008],
    ];

    let mut profiles = Vec::new();
    for c in &tmdd_concs {
        profiles.push((times.clone(), c.clone()));
    }

    let dict = CohortShapeDictionary::fit_from_cohort(&profiles, 32, 2).unwrap();
    let (reconstructed, _) = dict.project_profile(&times, &tmdd_concs[0]);
    let report = evaluate_feature_attribution(&times, &tmdd_concs[0], &dict, &reconstructed);

    assert!(
        report
            .quality_flags
            .contains(&QualityFlag::MorphologicalInflectionConfirmed),
        "TMDD saturable elimination inflection should be confirmed"
    );
    assert!(report.diagnostics.has_saturable_clearance_inflection);
}

#[test]
fn test_inter_sample_true_peak_inversion() {
    // Ground truth continuous profile with sharp peak at t = 1.4 with C = 18.0
    let rich_times = vec![0.0, 0.3, 0.7, 1.0, 1.4, 1.8, 2.5, 4.0, 8.0, 12.0];
    let rich_concs = vec![0.0, 2.5, 8.0, 13.0, 18.0, 13.5, 8.0, 3.5, 1.0, 0.2];

    let dict = CohortShapeDictionary::fit_from_cohort(&[(rich_times, rich_concs)], 48, 2).unwrap();

    // Sparse sampling missing t = 1.4: sampled at t = 1.0 (C = 13.0) and t = 1.8 (C = 13.5)
    let sparse_times = vec![0.0, 0.5, 1.0, 1.8, 3.0, 6.0, 12.0];
    let sparse_concs = vec![0.0, 5.0, 13.0, 13.5, 6.5, 2.0, 0.2];

    let (reconstructed, _) = dict.project_profile(&sparse_times, &sparse_concs);
    let report = evaluate_feature_attribution(&sparse_times, &sparse_concs, &dict, &reconstructed);

    assert_eq!(report.observed_discrete_cmax, 13.5);
    assert!(
        report.interpolated_true_cmax > report.observed_discrete_cmax,
        "Inverted peak Cmax={} should exceed observed discrete sample max {}",
        report.interpolated_true_cmax,
        report.observed_discrete_cmax
    );
    assert!(
        report
            .quality_flags
            .contains(&QualityFlag::MorphologicalPeakInterpolated),
        "Should flag MorphologicalPeakInterpolated"
    );
}

#[test]
fn test_zero_order_plateau_vs_sharp_cusp() {
    // Sharp immediate-release oral curve
    let sharp_times = vec![0.0, 0.5, 1.0, 1.5, 2.0, 4.0, 8.0, 16.0];
    let sharp_concs = vec![0.0, 4.0, 12.0, 16.0, 10.0, 4.0, 1.2, 0.1];
    let sharp_curve = ElasticCurve::new(sharp_times.clone(), sharp_concs).resample_uniform(48);
    let sharp_diag = extract_morphological_features(&sharp_curve, &sharp_times);
    assert!(sharp_diag.has_sharp_cusp);
    assert!(!sharp_diag.has_sustained_plateau);

    // Sustained-release zero-order plateau curve
    let plateau_times = vec![0.0, 1.0, 2.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0];
    let plateau_concs = vec![0.0, 3.0, 8.0, 10.0, 10.2, 9.9, 9.5, 6.0, 1.5];
    let plateau_curve =
        ElasticCurve::new(plateau_times.clone(), plateau_concs).resample_uniform(48);
    let plateau_diag = extract_morphological_features(&plateau_curve, &plateau_times);
    assert!(plateau_diag.has_sustained_plateau);
}

#[test]
fn test_variable_transit_lag() {
    let times = vec![0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 8.0, 12.0];
    // Absorption lag of 1.5h
    let lag_concs = vec![0.0, 0.0, 0.01, 1.0, 6.0, 12.0, 8.0, 3.0, 0.8];
    let curve = ElasticCurve::new(times.clone(), lag_concs).resample_uniform(48);
    let diag = extract_morphological_features(&curve, &times);
    assert!(diag.has_variable_lag);
    assert!(diag.absorption.lag_duration >= 1.0);
}

#[test]
fn test_end_to_end_model_assisted_nca_readout() {
    let conc = Array2::from_shape_vec(
        (2, 6),
        vec![
            0.0, 8.0, 15.0, 10.0, 4.0, 1.0, 0.0, 6.0, 14.0, 9.0, 3.5, 0.8,
        ],
    )
    .unwrap();
    let times = Array2::from_shape_vec(
        (2, 6),
        vec![0.0, 0.5, 1.5, 3.0, 6.0, 12.0, 0.0, 0.5, 1.5, 3.0, 6.0, 12.0],
    )
    .unwrap();
    let structural = Array2::from_elem((2, 6), false);
    let observed = Array2::from_elem((2, 6), true);
    let blq = Array2::from_elem((2, 6), false);
    let missing = Array2::from_elem((2, 6), false);
    let excluded = Array2::from_elem((2, 6), false);

    let metadata = BatchMetadata {
        profile_ids: vec![ProfileId("P1".into()), ProfileId("P2".into())],
        dose: Array2::from_shape_vec((2, 1), vec![100.0, 100.0]).unwrap(),
        route: vec![Route::Extravascular, Route::Extravascular],
        infusion_duration: None,
        interval_bounds: None,
        urine: None,
        first_dose_profile_index: None,
        units: UnitSpecification {
            concentration: "mg/L".into(),
            time: "h".into(),
            dose: "mg".into(),
        },
    };

    let batch = BatchInput {
        concentration: conc,
        actual_time: times,
        nominal_time: None,
        structural,
        observed,
        blq,
        missing,
        excluded,
        lloq: None,
        metadata,
        layout: AxisLayout::DenseRectangular,
    };

    let reconstructor = CohortMorphometryReconstructor::new(CohortMorphometryConfig::default());
    let q_policy = QueryGridPolicy::InputGrid;
    let req = ReconstructionRequest::from_batch(&batch, &q_policy, 6, 6, 2026);

    let nca_config = ModelAssistedNcaConfig {
        metrics: vec![MetricId::Cmax, MetricId::Tmax, MetricId::AucLast],
        integration: IntegrationPolicy {
            method: IntegrationMethod::Linear,
            bridge_missing: false,
            actual_time_required: true,
            aumc_linear_rule: opnca_policy::AumcLinearRule::default(),
            iv_bolus_c0: opnca_policy::IvBolusC0Policy::default(),
        },
        terminal: TerminalSelectionPolicy {
            min_points: 3,
            adjusted_r2_tolerance: 1e-4,
            exclude_tmax: false,
            require_positive_lambda: true,
            min_adjusted_r2: None,
            min_half_life_span: None,
            max_auc_extrapolated_pct: None,
            estimator: TerminalEstimator::Ols,
            compatibility: CompatibilityMode::Pknca,
        },
        route: RoutePolicy {
            require_identifiable_systemic_volume: false,
        },
        blq: BlqPolicy {
            predose: opnca_policy::BlqSubstitution::Exclude,
            postdose: opnca_policy::BlqSubstitution::Exclude,
            terminal: opnca_policy::BlqSubstitution::Exclude,
        },
        observed_missingness: MissingnessPolicy::ExcludeNoBridge,
        include_observed_only: true,
        interval_probability: 0.90,
        retain_draw_values: true,
    };

    let output = model_assisted_nca(&reconstructor, &req, &nca_config).unwrap();

    assert_eq!(output.model_assisted.len(), 2);
    for profile_summaries in &output.model_assisted {
        assert_eq!(profile_summaries.len(), 3); // Cmax, Tmax, AucLast
        for summary in profile_summaries {
            assert_eq!(summary.result.estimand, Estimand::ModelAssisted);
            assert!(summary
                .result
                .flags
                .contains(&QualityFlag::ModelAssistedEstimate));
            assert!(summary.result.value.is_some());
        }
    }
}

#[test]
fn test_synthetic_corpus_missing_and_blq_handling() {
    let conc = Array2::from_shape_vec(
        (2, 7),
        vec![
            0.0, 8.0, 15.0, 0.0, 4.0, 1.0, 0.0, // Profile 1: index 3 missing, index 6 BLQ
            0.0, 6.0, 14.0, 9.0, 3.5, 0.8, 0.05, // Profile 2: full observation
        ],
    )
    .unwrap();
    let times = Array2::from_shape_vec(
        (2, 7),
        vec![
            0.0, 0.5, 1.5, 3.0, 6.0, 12.0, 24.0, 0.0, 0.5, 1.5, 3.0, 6.0, 12.0, 24.0,
        ],
    )
    .unwrap();
    let structural = Array2::from_elem((2, 7), false);
    let mut observed = Array2::from_elem((2, 7), true);
    let mut blq = Array2::from_elem((2, 7), false);
    let mut missing = Array2::from_elem((2, 7), false);
    let excluded = Array2::from_elem((2, 7), false);

    // Profile 0 has missing sample at t=3.0 and BLQ sample at t=24.0
    missing[[0, 3]] = true;
    observed[[0, 3]] = false;
    blq[[0, 6]] = true;
    observed[[0, 6]] = true;

    let metadata = BatchMetadata {
        profile_ids: vec![ProfileId("P1".into()), ProfileId("P2".into())],
        dose: Array2::from_shape_vec((2, 1), vec![100.0, 100.0]).unwrap(),
        route: vec![Route::Extravascular, Route::Extravascular],
        infusion_duration: None,
        interval_bounds: None,
        urine: None,
        first_dose_profile_index: None,
        units: UnitSpecification {
            concentration: "mg/L".into(),
            time: "h".into(),
            dose: "mg".into(),
        },
    };

    let batch = BatchInput {
        concentration: conc,
        actual_time: times,
        nominal_time: None,
        structural,
        observed,
        blq,
        missing,
        excluded,
        lloq: Some(Array2::from_elem((2, 7), 0.1)),
        metadata,
        layout: AxisLayout::DenseRectangular,
    };

    let reconstructor = CohortMorphometryReconstructor::new(CohortMorphometryConfig {
        base_smoothing_penalty: 0.01,
        cohort_feature_relaxation: 0.85,
        assay_cv: 0.05,
        spike_z_threshold: 3.5,
        cohort_evidence_threshold: 0.20,
        blq_penalty_weight: 1.0,
        grid_size: 48,
        max_eigenmodes: 4,
        ..Default::default()
    });
    let q_policy = QueryGridPolicy::InputGrid;
    let req = ReconstructionRequest::from_batch(&batch, &q_policy, 7, 7, 2026);

    let nca_config = ModelAssistedNcaConfig {
        metrics: vec![MetricId::Cmax, MetricId::Tmax, MetricId::AucLast],
        integration: IntegrationPolicy {
            method: IntegrationMethod::Linear,
            bridge_missing: false,
            actual_time_required: true,
            aumc_linear_rule: opnca_policy::AumcLinearRule::default(),
            iv_bolus_c0: opnca_policy::IvBolusC0Policy::default(),
        },
        terminal: TerminalSelectionPolicy {
            min_points: 3,
            adjusted_r2_tolerance: 1e-4,
            exclude_tmax: false,
            require_positive_lambda: true,
            min_adjusted_r2: None,
            min_half_life_span: None,
            max_auc_extrapolated_pct: None,
            estimator: TerminalEstimator::Ols,
            compatibility: CompatibilityMode::Pknca,
        },
        route: RoutePolicy {
            require_identifiable_systemic_volume: false,
        },
        blq: BlqPolicy {
            predose: opnca_policy::BlqSubstitution::Exclude,
            postdose: opnca_policy::BlqSubstitution::Exclude,
            terminal: opnca_policy::BlqSubstitution::Exclude,
        },
        observed_missingness: MissingnessPolicy::ExcludeNoBridge,
        include_observed_only: true,
        interval_probability: 0.90,
        retain_draw_values: true,
    };

    let output = model_assisted_nca(&reconstructor, &req, &nca_config).unwrap();
    assert_eq!(output.model_assisted.len(), 2);
    for profile_summaries in &output.model_assisted {
        for summary in profile_summaries {
            assert!(summary.result.value.is_some());
        }
    }
}
