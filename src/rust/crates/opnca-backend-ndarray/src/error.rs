use thiserror::Error;

/// Errors from the CPU `ndarray` backend (spec §11.7's Phase 1 recommendation).
#[derive(Debug, Error, PartialEq, Eq)]
pub enum NdarrayBackendError {
    #[error("shape mismatch: expected {expected:?}, got {got:?}")]
    ShapeMismatch {
        expected: (usize, usize),
        got: (usize, usize),
    },
    #[error("time axis must have at least {min} position(s), got {actual}")]
    TimeAxisTooShort { min: usize, actual: usize },
    #[error("broadcast_over_time requires a [profile, 1] tensor, got shape {0:?}")]
    NotBroadcastable((usize, usize)),
    #[error("profile axis length mismatch: {0} vs {1}")]
    ProfileCountMismatch(usize, usize),
}
