//! Peak-allocation comparison for the eager candidate frontier and staged terminal
//! selector (spec §3.5, §12.5). This is a separate test binary because a process may
//! install only one global allocator.

use opnca_backend_ndarray::memory::{self, TrackingAllocator};
use opnca_backend_ndarray::NdarrayBackend;
use opnca_policy::{
    CompatibilityMode, IntegrationMethod, IntegrationPolicy, TerminalEstimator,
    TerminalSelectionPolicy,
};
use opnca_tensor_engine::TensorEngine;
use opnca_types::BatchInput;

#[global_allocator]
static ALLOCATOR: TrackingAllocator = TrackingAllocator;

/// The batch of the timing benchmarks (`opnca_io::input::realistic_batch`): noisy oral-dose
/// profiles over 24 h with missing and below-quantification samples.
fn batch(n_profiles: usize, n_time: usize) -> BatchInput {
    opnca_io::input::realistic_batch(n_profiles, n_time, 20_261_012)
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
