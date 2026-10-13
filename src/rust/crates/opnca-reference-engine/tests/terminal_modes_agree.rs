//! `reference:refit` versus `reference:rolling` must select the same terminal
//! candidate and recover the same slope — they compute identical mathematics by
//! different means (spec §7.2, §7.5). This is this crate's own internal differential
//! test, distinct from (and independent of) the tensor-vs-reference test in
//! `opnca-validation`.

use ndarray::Array2;
use opnca_policy::{
    CompatibilityMode, IntegrationMethod, IntegrationPolicy, TerminalEstimator,
    TerminalSelectionPolicy,
};
use opnca_reference_engine::{ReferenceEngine, ReferenceTerminalMode};
use opnca_types::{AxisLayout, BatchInput, BatchMetadata, ProfileId, Route, UnitSpecification};
use proptest::prelude::*;

fn integration_policy() -> IntegrationPolicy {
    IntegrationPolicy {
        method: IntegrationMethod::LogDown,
        bridge_missing: true,
        actual_time_required: true,
        aumc_linear_rule: opnca_policy::AumcLinearRule::default(),
        iv_bolus_c0: opnca_policy::IvBolusC0Policy::default(),
    }
}

fn policy() -> TerminalSelectionPolicy {
    TerminalSelectionPolicy {
        min_points: 3,
        adjusted_r2_tolerance: 1e-4,
        exclude_tmax: false,
        require_positive_lambda: true,
        min_adjusted_r2: None,
        min_half_life_span: None,
        max_auc_extrapolated_pct: None,
        estimator: TerminalEstimator::Ols,
        compatibility: CompatibilityMode::Pknca,
    }
}

fn single_profile_batch(times: &[f64], concentrations: &[f64]) -> BatchInput {
    let n = times.len();
    let mut actual_time = Array2::<f64>::zeros((1, n));
    let mut concentration = Array2::<f64>::zeros((1, n));
    for j in 0..n {
        actual_time[[0, j]] = times[j];
        concentration[[0, j]] = concentrations[j];
    }
    BatchInput {
        concentration,
        actual_time,
        nominal_time: None,
        structural: Array2::from_elem((1, n), false),
        observed: Array2::from_elem((1, n), true),
        blq: Array2::from_elem((1, n), false),
        missing: Array2::from_elem((1, n), false),
        excluded: Array2::from_elem((1, n), false),
        lloq: None,
        layout: AxisLayout::DenseRectangular,
        metadata: BatchMetadata {
            profile_ids: vec![ProfileId("P0".into())],
            dose: Array2::from_elem((1, 1), 100.0),
            route: vec![Route::Extravascular],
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

/// Analytical fixture (spec §14.2): a pure monoexponential decline has an exactly
/// known `lambda_z`, recoverable to machine precision by an unweighted OLS fit on
/// every point.
#[test]
fn monoexponential_decline_recovers_known_lambda_z() {
    let lambda_true = 0.25;
    let times: Vec<f64> = (0..8).map(|i| i as f64).collect();
    let concentrations: Vec<f64> = times
        .iter()
        .map(|&t| 100.0 * (-lambda_true * t).exp())
        .collect();
    let batch = single_profile_batch(&times, &concentrations);
    let plan = policy();

    for mode in [
        ReferenceTerminalMode::RefitEachSuffix,
        ReferenceTerminalMode::RollingSufficientStatistics,
    ] {
        let engine = ReferenceEngine::new(mode);
        let result = engine.compute_terminal(&batch, &integration_policy(), &plan)[0]
            .expect("a terminal slope must be selectable");
        assert!(
            (result.lambda_z - lambda_true).abs() < 1e-9,
            "{mode:?} recovered lambda_z={}, expected {lambda_true}",
            result.lambda_z
        );
        assert_eq!(
            result.n_points, 8,
            "{mode:?} should use every point on a pure exponential"
        );
    }
}

proptest! {
    #[test]
    fn refit_and_rolling_select_identical_candidate(
        n_points in 3usize..12,
        slope in -2.0f64..-0.01,
        intercept in 0.0f64..5.0,
        step in 0.1f64..3.0,
    ) {
        let times: Vec<f64> = (0..n_points).map(|i| i as f64 * step).collect();
        let concentrations: Vec<f64> = times.iter().map(|&t| (intercept + slope * t).exp()).collect();
        let batch = single_profile_batch(&times, &concentrations);
        let plan = policy();

        let refit = ReferenceEngine::new(ReferenceTerminalMode::RefitEachSuffix)
            .compute_terminal(&batch, &integration_policy(), &plan)[0];
        let rolling = ReferenceEngine::new(ReferenceTerminalMode::RollingSufficientStatistics)
            .compute_terminal(&batch, &integration_policy(), &plan)[0];

        match (refit, rolling) {
            (Some(a), Some(b)) => {
                prop_assert!((a.lambda_z - b.lambda_z).abs() < 1e-6);
                prop_assert_eq!(a.n_points, b.n_points);
                prop_assert!((a.adjusted_r2 - b.adjusted_r2).abs() < 1e-6);
            }
            (None, None) => {}
            other => prop_assert!(false, "modes disagree on candidate existence: {other:?}"),
        }
    }
}
