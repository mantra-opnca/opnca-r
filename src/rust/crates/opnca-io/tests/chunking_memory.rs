//! Peak memory instrumentation test for chunked profile execution (spec §3.5, §10, §15).
//!
//! Uses `TrackingAllocator` to verify that chunked profile execution directly limits
//! live peak heap allocations proportionally to the chunk size compared to monolithic
//! unbounded execution.

use opnca_backend_ndarray::memory::{self, TrackingAllocator};
use opnca_backend_ndarray::NdarrayBackend;
use opnca_io::gather;
use opnca_io::input::RawColumns;
use opnca_policy::{
    BlqPolicy, BlqSubstitution, CompatibilityMode, IntegrationMethod, IntegrationPolicy,
    MemoryPolicy, MissingnessPolicy, RoutePolicy, TerminalEstimator, TerminalSelectionPolicy,
};
use opnca_tensor_engine::TensorEngine;
use opnca_types::MetricId;

#[global_allocator]
static ALLOCATOR: TrackingAllocator = TrackingAllocator;

fn generate_synthetic_raw_columns(n_profiles: usize, n_times: usize) -> RawColumns {
    let mut ids = Vec::with_capacity(n_profiles * n_times);
    let mut actual_time = Vec::with_capacity(n_profiles * n_times);
    let mut concentration = Vec::with_capacity(n_profiles * n_times);
    let mut dose = Vec::with_capacity(n_profiles * n_times);
    let mut route = Vec::with_capacity(n_profiles * n_times);
    let mut blq = Vec::with_capacity(n_profiles * n_times);
    let mut missing = Vec::with_capacity(n_profiles * n_times);
    let mut excluded = Vec::with_capacity(n_profiles * n_times);

    for p in 0..n_profiles {
        let pid = format!("SUBJ_{:05}", p);
        let dose_val = 100.0;
        let k_el = 0.08 + (p % 20) as f64 * 0.002;
        let c0 = 100.0;

        for j in 0..n_times {
            let t = j as f64 * (24.0 / (n_times as f64 - 1.0).max(1.0));
            ids.push(pid.clone());
            actual_time.push(t);
            let conc = (c0 * (-k_el * t).exp()).max(0.0);
            concentration.push(conc);
            dose.push(dose_val);
            route.push("iv".to_string());
            blq.push(false);
            missing.push(false);
            excluded.push(false);
        }
    }

    RawColumns {
        ids,
        actual_time,
        nominal_time: None,
        concentration,
        dose,
        route,
        infusion_duration: None,
        lloq: Some(vec![0.05; n_profiles * n_times]),
        blq: Some(blq),
        missing: Some(missing),
        excluded: Some(excluded),
        interval: None,
    }
}

#[test]
fn chunking_strictly_bounds_peak_heap_allocation() {
    let n_profiles = 2000;
    let n_times = 64;
    let cols = generate_synthetic_raw_columns(n_profiles, n_times);

    let metrics = vec![
        MetricId::Cmax,
        MetricId::Tmax,
        MetricId::Clast,
        MetricId::Tlast,
        MetricId::AucLast,
        MetricId::AumcLast,
        MetricId::LambdaZ,
        MetricId::HalfLife,
        MetricId::AucInfObs,
        MetricId::PctAucExtrapolated,
        MetricId::Cl,
        MetricId::Vz,
    ];

    let integration = IntegrationPolicy {
        method: IntegrationMethod::LinearUpLogDown,
        bridge_missing: true,
        actual_time_required: true,
        aumc_linear_rule: opnca_policy::AumcLinearRule::default(),
        iv_bolus_c0: opnca_policy::IvBolusC0Policy::default(),
    };
    let terminal = TerminalSelectionPolicy {
        min_points: 3,
        adjusted_r2_tolerance: 1e-4,
        exclude_tmax: false,
        require_positive_lambda: true,
        min_adjusted_r2: None,
        min_half_life_span: None,
        max_auc_extrapolated_pct: None,
        estimator: TerminalEstimator::Ols,
        compatibility: CompatibilityMode::Pknca,
    };
    let route = RoutePolicy {
        require_identifiable_systemic_volume: true,
    };
    let blq = BlqPolicy {
        predose: BlqSubstitution::Zero,
        postdose: BlqSubstitution::Exclude,
        terminal: BlqSubstitution::Exclude,
    };
    let missingness = MissingnessPolicy::ExcludeAndBridge;

    let engine = TensorEngine::new(NdarrayBackend);

    // 1. Monolithic Unlimited Execution: Ingests all 1,000 profiles into tensor memory at once
    let baseline_unlimited = memory::current_bytes();
    memory::reset_peak();
    let res_unlimited = gather::gather_tensor_chunked(
        &engine,
        &cols,
        &Default::default(),
        &metrics,
        &integration,
        &terminal,
        &route,
        &blq,
        missingness,
        &MemoryPolicy::unlimited(),
    )
    .expect("unlimited execution failed");
    let peak_unlimited = memory::peak_bytes().saturating_sub(baseline_unlimited);
    drop(res_unlimited);

    // 2. Chunked Execution with chunk_size = 50 (20 chunks of 50 profiles)
    let baseline_chunked = memory::current_bytes();
    memory::reset_peak();
    let res_chunked = gather::gather_tensor_chunked(
        &engine,
        &cols,
        &Default::default(),
        &metrics,
        &integration,
        &terminal,
        &route,
        &blq,
        missingness,
        &MemoryPolicy::with_chunk_size(50),
    )
    .expect("chunked execution failed");
    let peak_chunked = memory::peak_bytes().saturating_sub(baseline_chunked);
    drop(res_chunked);

    eprintln!(
        "Memory comparison (N={n_profiles}, T={n_times}):\n  \
         Unlimited monolithic peak = {peak_unlimited} bytes\n  \
         Chunked (size=50) peak     = {peak_chunked} bytes"
    );

    // Verify peak memory reduction
    assert!(
        peak_chunked < peak_unlimited,
        "chunked execution must register lower peak memory: chunked={peak_chunked}, unlimited={peak_unlimited}"
    );

    let saved_bytes = peak_unlimited - peak_chunked;
    let ratio = peak_unlimited as f64 / peak_chunked as f64;
    eprintln!(
        "Measured overall pipeline peak memory: unlimited={peak_unlimited} bytes, chunked={peak_chunked} bytes (saved {saved_bytes} bytes, {ratio:.2}x)"
    );
    assert!(
        saved_bytes >= 2_000_000,
        "chunked execution should save at least 2 MB of peak allocation, saved {saved_bytes} bytes"
    );
}

#[test]
fn tensor_working_memory_scales_proportionally_with_chunk_size() {
    let n_profiles = 2000;
    let n_times = 64;
    let cols = generate_synthetic_raw_columns(n_profiles, n_times);
    let full_batch = opnca_io::input::batch_from_columns(&cols).expect("batch creation failed");

    let metrics = vec![
        MetricId::Cmax,
        MetricId::Tmax,
        MetricId::Clast,
        MetricId::Tlast,
        MetricId::AucLast,
        MetricId::AumcLast,
        MetricId::LambdaZ,
        MetricId::HalfLife,
        MetricId::AucInfObs,
        MetricId::PctAucExtrapolated,
        MetricId::Cl,
        MetricId::Vz,
    ];

    let integration = IntegrationPolicy {
        method: IntegrationMethod::LinearUpLogDown,
        bridge_missing: true,
        actual_time_required: true,
        aumc_linear_rule: opnca_policy::AumcLinearRule::default(),
        iv_bolus_c0: opnca_policy::IvBolusC0Policy::default(),
    };
    let terminal = TerminalSelectionPolicy {
        min_points: 3,
        adjusted_r2_tolerance: 1e-4,
        exclude_tmax: false,
        require_positive_lambda: true,
        min_adjusted_r2: None,
        min_half_life_span: None,
        max_auc_extrapolated_pct: None,
        estimator: TerminalEstimator::Ols,
        compatibility: CompatibilityMode::Pknca,
    };
    let route = RoutePolicy {
        require_identifiable_systemic_volume: true,
    };
    let blq = BlqPolicy {
        predose: BlqSubstitution::Zero,
        postdose: BlqSubstitution::Exclude,
        terminal: BlqSubstitution::Exclude,
    };
    let missingness = MissingnessPolicy::ExcludeAndBridge;

    let engine = TensorEngine::new(NdarrayBackend);

    // 1. Measure peak memory during full monolithic batch tensor execution
    let base_monolithic = memory::current_bytes();
    memory::reset_peak();
    let res_monolithic = gather::gather_tensor(
        &engine,
        &full_batch,
        &metrics,
        &integration,
        &terminal,
        &route,
        &blq,
        missingness,
    )
    .expect("monolithic tensor execution failed");
    let peak_monolithic = memory::peak_bytes().saturating_sub(base_monolithic);
    drop(res_monolithic);

    // 2. Measure peak memory during chunked tensor sub-batch execution (size = 50)
    let single_chunk_batch = {
        let mut batches = opnca_io::input::batch_from_columns_chunked(
            &cols,
            &MemoryPolicy::with_chunk_size(50),
            &Default::default(),
        )
        .expect("chunked batch creation failed");
        assert_eq!(batches.len(), 40);
        batches.swap_remove(0)
    };

    let base_chunked = memory::current_bytes();
    memory::reset_peak();
    let chunk_res = gather::gather_tensor(
        &engine,
        &single_chunk_batch,
        &metrics,
        &integration,
        &terminal,
        &route,
        &blq,
        missingness,
    )
    .expect("chunk tensor execution failed");
    let peak_sub_batch = memory::peak_bytes().saturating_sub(base_chunked);
    drop(chunk_res);
    drop(single_chunk_batch);

    eprintln!(
        "Tensor workspace peak bytes (N={n_profiles}, T={n_times}):\n  \
         Monolithic (N=2000) tensor peak = {peak_monolithic} bytes\n  \
         Chunked (K=50) tensor peak      = {peak_sub_batch} bytes"
    );

    assert!(
        peak_sub_batch < peak_monolithic,
        "chunked sub-batch execution must have lower peak tensor allocation: chunked={peak_sub_batch}, monolithic={peak_monolithic}"
    );

    let tensor_ratio = peak_monolithic as f64 / peak_sub_batch as f64;
    eprintln!(
        "Pure tensor workspace reduction: ~{tensor_ratio:.1}x lower peak live tensor allocations"
    );

    assert!(
        tensor_ratio >= 10.0,
        "pure tensor execution peak memory should drop by at least 10x with 40x chunking, got {tensor_ratio:.2}x"
    );
}
