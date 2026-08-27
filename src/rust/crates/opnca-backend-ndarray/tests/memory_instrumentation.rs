//! Peak-memory instrumentation demonstration (Phase 1 gate deliverable, spec §3.5).
//!
//! `TrackingAllocator` is only installed here, in its own integration-test binary, so
//! it doesn't affect any other test binary in the workspace.

use ndarray::Array2;
use opnca_backend_api::TensorNcaBackend;
use opnca_backend_ndarray::memory::{self, TrackingAllocator};
use opnca_backend_ndarray::NdarrayBackend;

#[global_allocator]
static ALLOCATOR: TrackingAllocator = TrackingAllocator;

#[test]
fn peak_memory_grows_with_batch_size_and_is_measurable() {
    let backend = NdarrayBackend;

    memory::reset_peak();
    let small = Array2::<f64>::zeros((8, 12));
    let _ = backend.cumsum_time(&small).unwrap();
    let small_peak = memory::peak_bytes();
    assert!(
        small_peak > 0,
        "allocator must observe the small batch's allocations"
    );

    memory::reset_peak();
    let large = Array2::<f64>::zeros((512, 96));
    let _ = backend.cumsum_time(&large).unwrap();
    let large_peak = memory::peak_bytes();

    assert!(
        large_peak > small_peak,
        "a larger batch must register more peak memory: small={small_peak}, large={large_peak}"
    );
}
