//! Peak-memory instrumentation (spec §3.5: "Measure peak memory together with
//! runtime"; Phase 1 gate deliverable).
//!
//! [`TrackingAllocator`] wraps the system allocator with atomic byte counters. It is
//! not installed by default — a binary (test, bench, or the future CLI) that wants
//! peak-memory numbers installs it itself with `#[global_allocator]`, since a process
//! can only have one global allocator.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

static CURRENT_BYTES: AtomicUsize = AtomicUsize::new(0);
static PEAK_BYTES: AtomicUsize = AtomicUsize::new(0);

/// A `GlobalAlloc` that tracks current and peak live allocation size.
pub struct TrackingAllocator;

unsafe impl GlobalAlloc for TrackingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() {
            let now = CURRENT_BYTES.fetch_add(layout.size(), Ordering::SeqCst) + layout.size();
            PEAK_BYTES.fetch_max(now, Ordering::SeqCst);
        }
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) };
        CURRENT_BYTES.fetch_sub(layout.size(), Ordering::SeqCst);
    }
}

/// Bytes currently live through [`TrackingAllocator`].
pub fn current_bytes() -> usize {
    CURRENT_BYTES.load(Ordering::SeqCst)
}

/// Highest [`current_bytes`] has reached since the last [`reset_peak`].
pub fn peak_bytes() -> usize {
    PEAK_BYTES.load(Ordering::SeqCst)
}

/// Reset the peak watermark to the current live size, so a subsequent measurement
/// reflects only allocation from this point forward.
pub fn reset_peak() {
    PEAK_BYTES.store(CURRENT_BYTES.load(Ordering::SeqCst), Ordering::SeqCst);
}
