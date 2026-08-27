use opnca_types::MetricId;

#[derive(Debug, thiserror::Error)]
pub enum MlError {
    #[error("invalid reconstruction request: {0}")]
    InvalidRequest(String),
    #[error("reconstruction failed: {0}")]
    Reconstruction(String),
    #[error("NCA readout failed: {0}")]
    Readout(String),
    #[error("unsupported model-assisted metric: {0:?}")]
    UnsupportedMetric(MetricId),
    #[error("model artifact error: {0}")]
    Artifact(String),
    #[error("dataset error: {0}")]
    Dataset(String),
}
