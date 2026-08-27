//! Error types for the metric dependency graph and execution planner (spec §6.1, §11.6).

use opnca_types::MetricId;
use thiserror::Error;

#[derive(Debug, Error, PartialEq, Eq)]
pub enum GraphError {
    #[error("unsupported metric: {0:?}")]
    UnsupportedMetric(MetricId),

    #[error("cycle detected in dependency graph: {0}")]
    CycleDetected(String),

    #[error("missing batch metadata required for metric: {0}")]
    MissingMetadata(String),

    #[error("engine execution error: {0}")]
    Engine(String),

    #[error("backend error: {0}")]
    Backend(String),

    #[error("serialization error: {0}")]
    Serialization(String),
}
