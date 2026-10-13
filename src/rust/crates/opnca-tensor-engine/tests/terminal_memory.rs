//! Peak-allocation comparison for the eager candidate frontier and staged terminal
//! selector (spec §3.5, §12.5). This is a separate test binary because a process may
//! install only one global allocator.

use ndarray::Array2;
use opnca_backend_ndarray::memory::{self, TrackingAllocator};
use opnca_backend_ndarray::NdarrayBackend;
use opnca_policy::{
    CompatibilityMode, IntegrationMethod, IntegrationPolicy, TerminalEstimator,
    TerminalSelectionPolicy,
};
use opnca_tensor_engine::TensorEngine;
use opnca_types::{AxisLayout, BatchInput, BatchMetadata, ProfileId, Route, UnitSpecification};

#[global_allocator]
static ALLOCATOR: TrackingAllocator = TrackingAllocator;

fn batch(n_profiles: usize, n_time: usize) -> BatchInput {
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
            route: vec![Route::Extravascular; n_profiles],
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

#[test]
fn staged_terminal_selection_uses_less_peak_allocation_than_eager() {
    let batch = batch(512, 96);
    let engine = TensorEngine::new(NdarrayBackend);
    let integration = integration_policy();
    let terminal = terminal_policy();

    let eager_baseline = memory::current_bytes();
    memory::reset_peak();
    let eager = engine
        .compute_terminal_metrics_eager(&batch, &integration, &terminal)
        .unwrap();
    let eager_incremental_peak = memory::peak_bytes() - eager_baseline;
    drop(eager);

    let staged_baseline = memory::current_bytes();
    memory::reset_peak();
    let staged = engine
        .compute_terminal_metrics(&batch, &integration, &terminal)
        .unwrap();
    let staged_incremental_peak = memory::peak_bytes() - staged_baseline;
    drop(staged);

    assert!(
        staged_incremental_peak < eager_incremental_peak,
        "staged peak must be below eager: staged={staged_incremental_peak}, eager={eager_incremental_peak}"
    );
    eprintln!(
        "terminal incremental peak bytes: eager={eager_incremental_peak}, staged={staged_incremental_peak}"
    );
}
