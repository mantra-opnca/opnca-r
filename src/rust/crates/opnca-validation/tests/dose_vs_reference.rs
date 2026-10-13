//! Randomized tensor-versus-reference differential testing for Phase 5's dose/route,
//! steady-state, and urine surface (spec §14.1 Layer 2; Phase 5 gate: "Route-specific
//! identifiability rules are correct and unsupported metrics fail with useful quality
//! flags"). Random batches routinely have no selectable terminal candidate at all —
//! both engines agreeing on that (and hence on every dose metric being
//! not-identifiable) is as much a check as agreeing on a computed value when one
//! exists, the same shape as `terminal_vs_reference.rs`.

use opnca_backend_ndarray::NdarrayBackend;
use opnca_policy::{
    CompatibilityMode, IntegrationMethod, IntegrationPolicy, RoutePolicy, TerminalEstimator,
    TerminalSelectionPolicy,
};
use opnca_reference_engine::{ReferenceEngine, ReferenceTerminalMode};
use opnca_tensor_engine::TensorEngine;
use opnca_types::Route;
use opnca_validation::strategies::arbitrary_batch_with_route;
use proptest::prelude::*;

fn close_enough(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-6 * a.abs().max(b.abs()).max(1.0)
}

fn integration_policy() -> IntegrationPolicy {
    IntegrationPolicy {
        method: IntegrationMethod::LogDown,
        bridge_missing: true,
        actual_time_required: true,
        aumc_linear_rule: opnca_policy::AumcLinearRule::default(),
        iv_bolus_c0: opnca_policy::IvBolusC0Policy::default(),
    }
}

fn terminal_policy() -> TerminalSelectionPolicy {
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

fn route_policy() -> RoutePolicy {
    RoutePolicy {
        require_identifiable_systemic_volume: true,
    }
}

fn check_dose_metrics(route: Route, n_profiles: usize, n_time: usize) {
    let strategy = arbitrary_batch_with_route(n_profiles, n_time, route);
    proptest!(ProptestConfig::with_cases(100), |(batch in strategy)| {
        let integration = integration_policy();
        let terminal = terminal_policy();
        let route_pol = route_policy();

        let reference = ReferenceEngine::new(ReferenceTerminalMode::RefitEachSuffix);
        let reference_results =
            reference.compute_dose_metrics(&batch, &integration, &terminal, &route_pol);

        let tensor = TensorEngine::new(NdarrayBackend);
        let tensor_results = tensor
            .compute_dose_metrics(&batch, &integration, &terminal, &route_pol)
            .unwrap();

        for (i, r) in reference_results.iter().enumerate() {
            prop_assert_eq!(tensor_results.cl_identifiable[[i, 0]], r.cl.is_some());
            prop_assert_eq!(tensor_results.cl_over_f_identifiable[[i, 0]], r.cl_over_f.is_some());
            prop_assert_eq!(tensor_results.vss_identifiable[[i, 0]], r.vss.is_some());

            if let (true, Some(rv)) = (tensor_results.cl_identifiable[[i, 0]], r.cl) {
                prop_assert!(close_enough(tensor_results.cl[[i, 0]], rv));
            }
            if let (true, Some(rv)) = (tensor_results.vz_identifiable[[i, 0]], r.vz) {
                prop_assert!(close_enough(tensor_results.vz[[i, 0]], rv));
            }
            if let (true, Some(rv)) = (tensor_results.cl_over_f_identifiable[[i, 0]], r.cl_over_f) {
                prop_assert!(close_enough(tensor_results.cl_over_f[[i, 0]], rv));
            }
            if let (true, Some(rv)) = (tensor_results.vss_identifiable[[i, 0]], r.vss) {
                prop_assert!(close_enough(tensor_results.vss[[i, 0]], rv));
            }
            if let Some(rv) = r.mrt_inf {
                prop_assert!(close_enough(tensor_results.mrt_inf[[i, 0]], rv));
            } else {
                prop_assert!(tensor_results.mrt_inf[[i, 0]].is_nan());
            }
        }
    });
}

#[test]
fn tensor_and_reference_agree_on_dose_metrics_iv_bolus() {
    check_dose_metrics(Route::IntravenousBolus, 4, 8);
}

#[test]
fn tensor_and_reference_agree_on_dose_metrics_iv_infusion() {
    check_dose_metrics(Route::IntravenousInfusion, 4, 8);
}

#[test]
fn tensor_and_reference_agree_on_dose_metrics_extravascular() {
    check_dose_metrics(Route::Extravascular, 4, 8);
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(100))]

    #[test]
    fn tensor_and_reference_agree_on_steady_state_metrics(
        mut batch in arbitrary_batch_with_route(3, 6, Route::Extravascular),
        tau in 0.5f64..4.0,
    ) {
        let n = batch.concentration.dim().0;
        batch.metadata.interval_bounds = Some(ndarray::Array2::from_elem((n, 1), tau));

        let integration = integration_policy();
        let reference = ReferenceEngine::new(ReferenceTerminalMode::RefitEachSuffix);
        let reference_results = reference.compute_steady_state_metrics(&batch, &integration);

        let tensor = TensorEngine::new(NdarrayBackend);
        let tensor_results = tensor.compute_steady_state_metrics(&batch, &integration).unwrap();

        for (i, r) in reference_results.iter().enumerate() {
            prop_assert!(tensor_results.auc_tau_identifiable[[i, 0]]);
            let rv = r.auc_tau.expect("tau is finite and positive by construction");
            prop_assert!(
                close_enough(tensor_results.auc_tau[[i, 0]], rv),
                "auc_tau mismatch at profile {i}: tensor={}, reference={}",
                tensor_results.auc_tau[[i, 0]],
                rv
            );
            if let (Some(tmx), Some(tmn)) = (r.cmax_ss, r.cmin_ss) {
                prop_assert!(close_enough(tensor_results.cmax_ss[[i, 0]], tmx));
                prop_assert!(close_enough(tensor_results.cmin_ss[[i, 0]], tmn));
            }
        }
    }

    #[test]
    fn tensor_and_reference_agree_on_urine_metrics(
        batch in arbitrary_batch_with_route(2, 5, Route::Extravascular),
        conc in proptest::collection::vec(0.0f64..50.0, 2 * 3),
        vol in proptest::collection::vec(0.1f64..5.0, 2 * 3),
    ) {
        let mut batch = batch;
        let concentration = ndarray::Array2::from_shape_vec((2, 3), conc).unwrap();
        let volume = ndarray::Array2::from_shape_vec((2, 3), vol).unwrap();
        batch.metadata.urine = Some(opnca_types::UrineCollectionData {
            concentration,
            volume,
            volume_known: ndarray::Array2::from_elem((2, 3), true),
            interval_complete: ndarray::Array2::from_elem((2, 3), true),
        });

        let integration = integration_policy();
        let reference = ReferenceEngine::new(ReferenceTerminalMode::RefitEachSuffix);
        let reference_results = reference.compute_urine_metrics(&batch, &integration);

        let tensor = TensorEngine::new(NdarrayBackend);
        let tensor_results = tensor.compute_urine_metrics(&batch, &integration).unwrap();

        for (i, r) in reference_results.iter().enumerate() {
            prop_assert!(tensor_results.amount_excreted_identifiable[[i, 0]]);
            let rv = r.amount_excreted.expect("all intervals complete by construction");
            prop_assert!(close_enough(tensor_results.amount_excreted[[i, 0]], rv));
        }
    }
}
