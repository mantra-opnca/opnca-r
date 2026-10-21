//! The blocked exposure layout (issue #63): `ExposureStrategy::Blocked` runs the fused exposure
//! kernel on `[N/8, T, 8]` blocks. Its results must be those of the profile-major kernel, for
//! batch sizes that are not multiples of the block width, with missing samples, for every
//! integration rule, and through the plan path that `calculate` uses (terminal-slope metrics
//! included).

use ndarray::Array2;
use opnca_backend_ndarray::NdarrayBackend;
use opnca_metric_graph::execute::execute_tensor_plan;
use opnca_policy::{
    AumcLinearRule, CompatibilityMode, DiagnosticPolicy, ExecutionPlan, ExposureSpec,
    ExposureStrategy, IntegrationMethod, IntegrationPolicy, IntervalPolicy, NumericalPolicy,
    OutOfSupportPolicy, RoutePolicy, TerminalEstimator, TerminalSelectionPolicy,
};
use opnca_tensor_engine::TensorEngine;
use opnca_types::MetricId;
use opnca_validation::strategies::arbitrary_batch;
use proptest::prelude::*;

fn same(a: f64, b: f64) -> bool {
    (a.is_nan() && b.is_nan()) || (a - b).abs() <= 1e-12 * (1.0 + a.abs().max(b.abs()))
}

fn same_array(a: &Array2<f64>, b: &Array2<f64>) -> bool {
    a.dim() == b.dim() && a.iter().zip(b.iter()).all(|(&x, &y)| same(x, y))
}

fn integration(method: IntegrationMethod, rule: AumcLinearRule) -> IntegrationPolicy {
    IntegrationPolicy {
        method,
        bridge_missing: true,
        actual_time_required: true,
        aumc_linear_rule: rule,
        iv_bolus_c0: opnca_policy::IvBolusC0Policy::default(),
    }
}

fn plan(strategy: ExposureStrategy, metrics: Vec<MetricId>) -> ExecutionPlan {
    let spec = ExposureSpec::default();
    ExecutionPlan {
        metrics,
        integration: spec.integration,
        terminal: TerminalSelectionPolicy {
            min_points: 3,
            adjusted_r2_tolerance: 1e-4,
            exclude_tmax: true,
            require_positive_lambda: true,
            min_adjusted_r2: None,
            min_half_life_span: None,
            max_auc_extrapolated_pct: None,
            estimator: TerminalEstimator::Ols,
            compatibility: CompatibilityMode::Pknca,
        },
        missingness: spec.missingness,
        blq: spec.blq,
        interval: IntervalPolicy {
            out_of_support: OutOfSupportPolicy::Reject,
        },
        route: RoutePolicy {
            require_identifiable_systemic_volume: true,
        },
        numerical: NumericalPolicy {
            time_origin_centering: true,
            deterministic_reduction: true,
        },
        diagnostics: DiagnosticPolicy {
            include_terminal_candidates: false,
            include_rejection_reasons: false,
        },
        exposure_strategy: strategy,
    }
}

fn arbitrary_rule() -> impl Strategy<Value = AumcLinearRule> {
    prop_oneof![
        Just(AumcLinearRule::TrapezoidOnMoment),
        Just(AumcLinearRule::ExactPiecewiseLinear),
    ]
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(100))]

    /// Every column of the exposure panel, for batch sizes below, at, and above multiples of
    /// the block width of 8.
    #[test]
    fn blocked_exposure_panel_equals_the_profile_major_panel(
        batch in (1usize..22, 3usize..14).prop_flat_map(|(n, t)| arbitrary_batch(n, t)),
        rule in arbitrary_rule(),
    ) {
        let engine = TensorEngine::new(NdarrayBackend);
        let policy = integration(IntegrationMethod::LinearUpLogDown, rule);
        let fused = engine.compute_exposure_metrics(&batch, &policy).unwrap();
        let blocked = engine.compute_exposure_metrics_blocked(&batch, &policy).unwrap();
        prop_assert!(same_array(&fused.cmax, &blocked.cmax));
        prop_assert!(same_array(&fused.tmax, &blocked.tmax));
        prop_assert!(same_array(&fused.cmin, &blocked.cmin));
        prop_assert!(same_array(&fused.tmin, &blocked.tmin));
        prop_assert!(same_array(&fused.clast, &blocked.clast));
        prop_assert!(same_array(&fused.tlast, &blocked.tlast));
        prop_assert!(same_array(&fused.auc_last_linear, &blocked.auc_last_linear));
        prop_assert!(same_array(&fused.aumc_last_linear, &blocked.aumc_last_linear));
        prop_assert!(same_array(&fused.auc_last_hybrid, &blocked.auc_last_hybrid));
        prop_assert!(same_array(&fused.aumc_last_hybrid, &blocked.aumc_last_hybrid));
        prop_assert!(same_array(&fused.auc_last_log, &blocked.auc_last_log));
        prop_assert!(same_array(&fused.aumc_last_log, &blocked.aumc_last_log));
    }

    /// The plan path of `calculate`, with terminal-slope metrics, whose exposure bases now come
    /// from the exposure metrics already computed.
    #[test]
    fn blocked_plan_results_equal_the_fused_plan_results(
        batch in (1usize..22, 4usize..14).prop_flat_map(|(n, t)| arbitrary_batch(n, t)),
    ) {
        let metrics = vec![
            MetricId::Cmax,
            MetricId::Tmax,
            MetricId::AucLast,
            MetricId::AumcLast,
            MetricId::LambdaZ,
            MetricId::HalfLife,
            MetricId::AucInfObs,
        ];
        let engine = TensorEngine::new(NdarrayBackend);
        let fused = execute_tensor_plan(&engine, &batch, &plan(ExposureStrategy::Fused, metrics.clone())).unwrap();
        let blocked = execute_tensor_plan(&engine, &batch, &plan(ExposureStrategy::Blocked, metrics)).unwrap();
        prop_assert_eq!(fused.len(), blocked.len());
        for (f, b) in fused.iter().zip(blocked.iter()) {
            prop_assert_eq!(f.len(), b.len());
            for (x, y) in f.iter().zip(b.iter()) {
                prop_assert_eq!(x.status, y.status);
                let values_agree = match (x.value, y.value) {
                    (Some(a), Some(c)) => same(a, c),
                    (None, None) => true,
                    _ => false,
                };
                prop_assert!(values_agree);
            }
        }
    }
}

#[test]
fn blocked_layout_changes_only_the_strategy_of_the_plan() {
    let fused = plan(ExposureStrategy::Fused, vec![MetricId::Cmax]);
    let blocked = plan(ExposureStrategy::Blocked, vec![MetricId::Cmax]);
    assert_ne!(fused, blocked);
    assert_eq!(
        ExecutionPlan {
            exposure_strategy: ExposureStrategy::Fused,
            ..blocked
        },
        fused
    );
}
