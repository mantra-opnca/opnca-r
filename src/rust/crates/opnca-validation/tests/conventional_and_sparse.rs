use ndarray::array;
use opnca_backend_ndarray::NdarrayBackend;
use opnca_policy::{
    BlqPolicy, BlqSubstitution, IntegrationMethod, IntegrationPolicy, MissingnessPolicy,
};
use opnca_reference_engine::{ReferenceEngine, ReferenceTerminalMode};
use opnca_tensor_engine::TensorEngine;
use opnca_types::{
    AxisLayout, BatchInput, BatchMetadata, ProfileId, Route, SparseVarianceDesign,
    UnitSpecification,
};

fn metadata(n: usize) -> BatchMetadata {
    BatchMetadata {
        profile_ids: (0..n).map(|i| ProfileId(format!("P{i}"))).collect(),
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
    }
}

#[test]
fn deterministic_blq_policies_match_independently_implemented_engines() {
    let input = BatchInput {
        concentration: array![[0.0, 10.0, 0.0, 2.0, 0.0]],
        actual_time: array![[0.0, 1.0, 2.0, 3.0, 4.0]],
        nominal_time: None,
        structural: array![[false, false, false, false, false]],
        observed: array![[false, true, false, true, false]],
        blq: array![[true, false, true, false, true]],
        missing: array![[false, false, false, false, false]],
        excluded: array![[false, false, false, false, false]],
        lloq: Some(array![[1.0, 1.0, 2.0, 1.0, 4.0]]),
        layout: AxisLayout::DenseRectangular,
        metadata: metadata(1),
    };
    let policy = BlqPolicy {
        predose: BlqSubstitution::Zero,
        postdose: BlqSubstitution::HalfLloq,
        terminal: BlqSubstitution::Exclude,
    };
    let tensor = TensorEngine::new(NdarrayBackend)
        .apply_conventional_policies(&input, &policy, MissingnessPolicy::ExcludeAndBridge)
        .unwrap();
    let reference = ReferenceEngine::new(ReferenceTerminalMode::RollingSufficientStatistics)
        .apply_conventional_policies(&input, &policy, MissingnessPolicy::ExcludeAndBridge)
        .unwrap();
    assert_eq!(tensor.batch.concentration, reference.batch.concentration);
    assert_eq!(tensor.batch.blq, reference.batch.blq);
    assert_eq!(tensor.batch.excluded, reference.batch.excluded);
    assert_eq!(tensor.batch.concentration[[0, 0]], 0.0);
    assert_eq!(tensor.batch.concentration[[0, 2]], 1.0);
    assert!(tensor.batch.excluded[[0, 4]]);
    assert_eq!(tensor.provenance[0].blq_substituted_cells, 2);
    assert_eq!(tensor.provenance[0].blq_excluded_cells, 1);
    assert_eq!(
        tensor.provenance[0].blq_substituted_cells,
        reference.provenance[0].blq_substituted_cells
    );

    let mut explicitly_excluded = input.clone();
    explicitly_excluded.excluded[[0, 2]] = true;
    let tensor = TensorEngine::new(NdarrayBackend)
        .apply_conventional_policies(
            &explicitly_excluded,
            &policy,
            MissingnessPolicy::ExcludeAndBridge,
        )
        .unwrap();
    let reference = ReferenceEngine::new(ReferenceTerminalMode::RollingSufficientStatistics)
        .apply_conventional_policies(
            &explicitly_excluded,
            &policy,
            MissingnessPolicy::ExcludeAndBridge,
        )
        .unwrap();
    assert!(tensor.batch.excluded[[0, 2]] && tensor.batch.blq[[0, 2]]);
    assert_eq!(tensor.batch.concentration[[0, 2]], 0.0);
    assert_eq!(tensor.batch.excluded, reference.batch.excluded);
    assert_eq!(tensor.batch.blq, reference.batch.blq);
    assert_eq!(tensor.provenance[0].blq_excluded_cells, 2);
}

#[test]
fn bridge_and_no_bridge_preserve_raw_axis_and_change_only_gap_edges() {
    let input = BatchInput {
        concentration: array![[0.0, 0.0, 4.0, 6.0]],
        actual_time: array![[0.0, 1.0, 2.0, 3.0]],
        nominal_time: None,
        structural: array![[false, false, false, false]],
        observed: array![[true, false, true, true]],
        blq: array![[false, false, false, false]],
        missing: array![[false, true, false, false]],
        excluded: array![[false, false, false, false]],
        lloq: None,
        layout: AxisLayout::DenseRectangular,
        metadata: metadata(1),
    };
    let engine = TensorEngine::new(NdarrayBackend);
    let bridge = IntegrationPolicy {
        method: IntegrationMethod::Linear,
        bridge_missing: true,
        actual_time_required: true,
        aumc_linear_rule: opnca_policy::AumcLinearRule::default(),
        iv_bolus_c0: opnca_policy::IvBolusC0Policy::default(),
    };
    let no_bridge = IntegrationPolicy {
        bridge_missing: false,
        ..bridge
    };
    let a = engine.compute_exposure_metrics(&input, &bridge).unwrap();
    let b = engine.compute_exposure_metrics(&input, &no_bridge).unwrap();
    assert!((a.auc_last_linear[[0, 0]] - 9.0).abs() < 1e-12);
    assert!((b.auc_last_linear[[0, 0]] - 5.0).abs() < 1e-12);
    let reference = ReferenceEngine::new(ReferenceTerminalMode::RollingSufficientStatistics);
    assert_eq!(
        reference.compute_exposure_metrics_with_policy(&input, &bridge)[0].auc_last_linear,
        Some(9.0)
    );
    assert_eq!(
        reference.compute_exposure_metrics_with_policy(&input, &no_bridge)[0].auc_last_linear,
        Some(5.0)
    );

    let mut isolated = input.clone();
    isolated.observed = array![[true, false, false, false]];
    isolated.missing = array![[false, true, true, true]];
    let tensor_isolated = engine.compute_exposure_metrics(&isolated, &bridge).unwrap();
    assert!(tensor_isolated.auc_last_linear[[0, 0]].is_nan());
    assert_eq!(
        reference.compute_exposure_metrics_with_policy(&isolated, &bridge)[0].auc_last_linear,
        None
    );
}

#[test]
fn sparse_composite_auc_and_both_variance_designs_match_closed_form() {
    let mut input = BatchInput {
        concentration: array![[1.0, 2.0, 4.0], [3.0, 4.0, 6.0], [5.0, 6.0, 8.0]],
        actual_time: array![[0.0, 1.1, 3.0], [0.1, 1.0, 2.9], [-0.1, 0.9, 3.1]],
        nominal_time: Some(array![[0.0, 1.0, 3.0], [0.0, 1.0, 3.0], [0.0, 1.0, 3.0]]),
        structural: ndarray::Array2::from_elem((3, 3), false),
        observed: ndarray::Array2::from_elem((3, 3), true),
        blq: ndarray::Array2::from_elem((3, 3), false),
        missing: ndarray::Array2::from_elem((3, 3), false),
        excluded: ndarray::Array2::from_elem((3, 3), false),
        lloq: None,
        layout: AxisLayout::DenseRectangular,
        metadata: metadata(3),
    };
    let tensor = TensorEngine::new(NdarrayBackend);
    let reference = ReferenceEngine::new(ReferenceTerminalMode::RollingSufficientStatistics);
    for (design, expected_variance) in [
        (SparseVarianceDesign::IndependentOccasions, 14.0 / 3.0),
        (SparseVarianceDesign::RepeatedSubjectsCompleteCase, 12.0),
    ] {
        let t = tensor.compute_sparse_auc(&input, design).unwrap();
        let r = reference.compute_sparse_auc(&input, design).unwrap();
        assert!((t.auc - 13.5).abs() < 1e-12);
        assert!((t.variance.unwrap() - expected_variance).abs() < 1e-12);
        assert!((t.auc - r.auc).abs() < 1e-12);
        assert!((t.variance.unwrap() - r.variance.unwrap()).abs() < 1e-12);
        assert_eq!(t.actual_time_min[[0, 0]], -0.1);
        assert_eq!(t.actual_time_max[[0, 2]], 3.1);
    }

    // Repeated-subject inference uses one complete-case cohort for both the
    // composite curve and its covariance, rather than mixing occasion-specific
    // sample sizes into a repeated-measures variance.
    input.missing[[1, 1]] = true;
    let t = tensor
        .compute_sparse_auc(&input, SparseVarianceDesign::RepeatedSubjectsCompleteCase)
        .unwrap();
    let r = reference
        .compute_sparse_auc(&input, SparseVarianceDesign::RepeatedSubjectsCompleteCase)
        .unwrap();
    assert!((t.auc - 13.5).abs() < 1e-12);
    assert!((t.variance.unwrap() - 36.0).abs() < 1e-12);
    assert!(t.concentration_n.iter().all(|&count| count == 2.0));
    assert!((t.auc - r.auc).abs() < 1e-12);
    assert!((t.variance.unwrap() - r.variance.unwrap()).abs() < 1e-12);
}

/// Issue 48: an interior `excluded` cell must bridge like a `missing` cell (and
/// like a deleted row) under `bridge_missing = true`, and block only under the
/// no-bridge policy. Structural padding stays a barrier under both.
#[test]
fn excluded_interior_cell_bridges_like_missing_and_deleted_row() {
    let make = |missing: bool, excluded: bool, structural: bool| BatchInput {
        concentration: array![[0.0, 0.0, 4.0, 6.0]],
        actual_time: array![[0.0, 1.0, 2.0, 3.0]],
        nominal_time: None,
        structural: array![[false, structural, false, false]],
        observed: array![[true, false, true, true]],
        blq: array![[false, false, false, false]],
        missing: array![[false, missing, false, false]],
        excluded: array![[false, excluded, false, false]],
        lloq: None,
        layout: AxisLayout::DenseRectangular,
        metadata: metadata(1),
    };
    let bridge = IntegrationPolicy {
        method: IntegrationMethod::Linear,
        bridge_missing: true,
        actual_time_required: true,
        aumc_linear_rule: opnca_policy::AumcLinearRule::default(),
        iv_bolus_c0: opnca_policy::IvBolusC0Policy::default(),
    };
    let no_bridge = IntegrationPolicy {
        bridge_missing: false,
        ..bridge
    };
    let tensor = TensorEngine::new(NdarrayBackend);
    let reference = ReferenceEngine::new(ReferenceTerminalMode::RollingSufficientStatistics);
    let auc = |input: &BatchInput, policy: &IntegrationPolicy| {
        let t = tensor.compute_exposure_metrics(input, policy).unwrap();
        let r = reference.compute_exposure_metrics_with_policy(input, policy)[0].auc_last_linear;
        assert_eq!(r, Some(t.auc_last_linear[[0, 0]]));
        t.auc_last_linear[[0, 0]]
    };

    let excluded = make(false, true, false);
    assert!((auc(&excluded, &bridge) - 9.0).abs() < 1e-12);
    assert!((auc(&make(true, false, false), &bridge) - 9.0).abs() < 1e-12);
    assert!((auc(&excluded, &no_bridge) - 5.0).abs() < 1e-12);
    assert!((auc(&make(false, false, true), &bridge) - 5.0).abs() < 1e-12);

    let conv = tensor
        .apply_conventional_policies(
            &excluded,
            &BlqPolicy {
                predose: BlqSubstitution::Zero,
                postdose: BlqSubstitution::Exclude,
                terminal: BlqSubstitution::Exclude,
            },
            MissingnessPolicy::ExcludeAndBridge,
        )
        .unwrap();
    assert_eq!(conv.provenance[0].bridged_gaps, 1);
    assert_eq!(conv.provenance[0].unbridged_gaps, 0);
}
