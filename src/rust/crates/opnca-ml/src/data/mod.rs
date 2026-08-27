//! Reproducible research datasets. None of these generators participate in the
//! validated clinical calculation path.

pub mod external;
pub mod synthetic;
pub mod theoph;

pub use external::{audit_admiral_pk_csv, audit_phenobarb_csv, ExternalDatasetCompatibilityAudit};

pub use synthetic::{
    generate_synthetic_corpus, AbsorptionModel, CorpusPartition, DispositionModel,
    EliminationModel, SyntheticCorpus, SyntheticCorpusConfig, SyntheticCorruptionKind,
    SyntheticProfileTruth,
};
pub use theoph::{load_theoph_csv, mask_theoph_folds, TheophDatasetManifest};
