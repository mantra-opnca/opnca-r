use thiserror::Error;

#[derive(Debug, Error)]
pub enum IoError {
    #[error("failed to read {path}: {source}")]
    Read {
        path: String,
        #[source]
        source: std::io::Error,
    },
    #[error("failed to write {path}: {source}")]
    Write {
        path: String,
        #[source]
        source: std::io::Error,
    },
    #[error("csv error reading {path}: {source}")]
    Csv {
        path: String,
        #[source]
        source: csv::Error,
    },
    #[error("csv input {path} is missing required column {column:?}")]
    MissingColumn { path: String, column: String },
    #[error("toml config error in {path}: {source}")]
    Toml {
        path: String,
        #[source]
        source: toml::de::Error,
    },
    #[error("yaml design error in {path}: {source}")]
    Yaml {
        path: String,
        #[source]
        source: serde_yaml::Error,
    },
    #[error("invalid design file {path}: {reason}")]
    InvalidDesign { path: String, reason: String },
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("unsupported config schema_version {found}, expected {expected}")]
    UnsupportedSchemaVersion { found: u32, expected: u32 },
    #[error("could not parse value {value:?} in column {column:?} at row {row}: {reason}")]
    InvalidValue {
        column: String,
        row: usize,
        value: String,
        reason: String,
    },
    #[error("input has no rows")]
    Empty,
    #[error("unrecognized output format {0:?} (expected \"csv\" or \"json\")")]
    UnknownFormat(String),
    #[error("{0}")]
    Grouping(#[from] crate::grouping::GroupingError),
    #[error("{0}")]
    Units(#[from] opnca_types::UnitSpecificationError),
}

#[derive(Debug, Error)]
pub enum GatherError {
    #[error("metric {0:?} is not yet computed by either engine this phase")]
    UnsupportedMetric(opnca_types::MetricId),
    #[error("tensor backend error: {0}")]
    Backend(String),
    #[error("invalid model-assisted request: {0}")]
    InvalidModelAssistedRequest(String),
    #[error("io / batch construction error: {0}")]
    Io(#[from] IoError),
}

impl From<opnca_metric_graph::GraphError> for GatherError {
    fn from(err: opnca_metric_graph::GraphError) -> Self {
        match err {
            opnca_metric_graph::GraphError::UnsupportedMetric(m) => {
                GatherError::UnsupportedMetric(m)
            }
            other => GatherError::Backend(other.to_string()),
        }
    }
}
