//! Peak-allocation comparison for full-panel eager vs fused graph execution (spec §3.5, §12.5, issue #13).
//!
//! Uses `TrackingAllocator` to measure live peak allocations during execution.

use ndarray::Array2;
use opnca_backend_ndarray::memory::{self, TrackingAllocator};
use opnca_backend_ndarray::NdarrayBackend;
use opnca_metric_graph::execute::execute_tensor_plan;
use opnca_policy::{
    BlqPolicy, BlqSubstitution, CompatibilityMode, DiagnosticPolicy, ExecutionPlan,
    IntegrationMethod, IntegrationPolicy, IntervalPolicy, MissingnessPolicy, NumericalPolicy,
    OutOfSupportPolicy, RoutePolicy, TerminalEstimator, TerminalSelectionPolicy,
};
use opnca_tensor_engine::TensorEngine;
use opnca_types::{
    AxisLayout, BatchInput, BatchMetadata, MetricId, ProfileId, Route, UnitSpecification,
};

#[global_allocator]
static ALLOCATOR: TrackingAllocator = TrackingAllocator;

fn synthetic_batch(n_profiles: usize, n_time: usize) -> BatchInput {
    let actual_time = Array2::from_shape_fn((n_profiles, n_time), |(_, j)| j as f64);
    let concentration = Array2::from_shape_fn((n_profiles, n_time), |(i, j)| {
        let lambda = 0.05 + (i % 11) as f64 * 0.002;
        (100.0 + (i % 7) as f64) * (-lambda * j as f64).exp()
    });
    BatchInput {
        concentration,
        actual_time,
        nominal_time: None,
        structural: Array2::from_elem((n_profiles, n_time), false),
        observed: Array2::from_elem((n_profiles, n_time), true),
        blq: Array2::from_elem((n_profiles, n_time), false),
        missing: Array2::from_elem((n_profiles, n_time), false),
        excluded: Array2::from_elem((n_profiles, n_time), false),
        lloq: None,
        layout: AxisLayout::DenseRectangular,
        metadata: BatchMetadata {
            profile_ids: (0..n_profiles)
                .map(|i| ProfileId(format!("P{i}")))
                .collect(),
            dose: Array2::from_elem((n_profiles, 1), 100.0),
            route: vec![Route::IntravenousBolus; n_profiles],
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

fn full_plan() -> ExecutionPlan {
    ExecutionPlan {
        metrics: vec![
            MetricId::Cmax,
            MetricId::Tmax,
            MetricId::Cmin,
            MetricId::Tmin,
            MetricId::Clast,
            MetricId::Tlast,
            MetricId::AucLast,
            MetricId::AumcLast,
            MetricId::LambdaZ,
            MetricId::HalfLife,
            MetricId::AucInfObs,
            MetricId::AucInfPred,
            MetricId::PctAucExtrapolated,
            MetricId::Cl,
            MetricId::Vz,
            MetricId::Vss,
        ],
        integration: IntegrationPolicy {
            method: IntegrationMethod::LinearUpLogDown,
            bridge_missing: true,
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
        missingness: MissingnessPolicy::ExcludeAndBridge,
        blq: BlqPolicy {
            predose: BlqSubstitution::Zero,
            postdose: BlqSubstitution::Exclude,
            terminal: BlqSubstitution::Exclude,
        },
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
        exposure_strategy: opnca_policy::ExposureStrategy::default(),
    }
}

#[test]
fn fused_graph_execution_uses_less_peak_allocation_than_eager() {
    let batch = synthetic_batch(512, 96);
    let engine = TensorEngine::new(NdarrayBackend);
    let plan = full_plan();

    // Eager baseline measurement
    let eager_baseline = memory::current_bytes();
    memory::reset_peak();
    let exp_eager = engine
        .compute_exposure_metrics_eager(&batch, &plan.integration)
        .unwrap();
    let term_eager = engine
        .compute_terminal_metrics_eager(&batch, &plan.integration, &plan.terminal)
        .unwrap();
    let dose_eager = engine
        .compute_dose_metrics(&batch, &plan.integration, &plan.terminal, &plan.route)
        .unwrap();
    let eager_incremental_peak = memory::peak_bytes() - eager_baseline;
    drop(exp_eager);
    drop(term_eager);
    drop(dose_eager);

    // Fused graph measurement
    let fused_baseline = memory::current_bytes();
    memory::reset_peak();
    let fused_results = execute_tensor_plan(&engine, &batch, &plan).unwrap();
    let fused_incremental_peak = memory::peak_bytes() - fused_baseline;
    drop(fused_results);

    eprintln!(
        "Full panel peak bytes (N=512, T=96): eager = {eager_incremental_peak}, fused_graph = {fused_incremental_peak}"
    );
    assert!(
        fused_incremental_peak < eager_incremental_peak,
        "fused graph peak must be lower than eager: fused={fused_incremental_peak}, eager={eager_incremental_peak}"
    );
    let ratio = eager_incremental_peak as f64 / fused_incremental_peak as f64;
    eprintln!("Full panel memory reduction: ~{ratio:.1}x lower peak live allocation");
}
