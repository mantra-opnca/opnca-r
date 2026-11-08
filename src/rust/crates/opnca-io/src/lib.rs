//! CSV/config/output I/O and the metric-gathering presentation layer (spec §13.8,
//! §11.11) — Phase 6's `opnca-cli` and (later) the R `extendr` binding both depend on
//! this crate rather than duplicating batch construction or result assembly.

pub mod bundle;
pub mod design;
pub mod error;
pub mod gather;
pub mod grouping;
pub mod input;
pub mod metric_id;
pub mod outliers;
pub mod outliers_grouped;
pub mod output;
pub mod stats;
pub mod tensors;
pub mod validate;

pub use bundle::{generate_bundle_manifest, verify_bundle_manifest, ReproducibilityManifest};
pub use error::{GatherError, IoError};
