//! Multi-dimensional simulation and bioequivalence decision workflows.
//!
//! Provides batched 5D population PK simulations `[sim, design, subject, period, time]`,
//! whole-batch Two One-Sided Tests (TOST) bioequivalence decisions, and accelerator-/tensor-
//! resident execution pipeline comparisons.

pub mod batched_pk;
pub mod bioequivalence;
pub mod resident_pipeline;

pub use batched_pk::{simulate_batched_population_pk, SimulationBatch, SimulationConfig};
pub use bioequivalence::{
    compute_batched_exposure, evaluate_batched_bioequivalence, student_t_critical_value,
    BioequivalenceCriteria, BioequivalenceReport,
};
pub use resident_pipeline::{
    run_profile_wise_unrolled_pipeline, run_tensor_resident_simulation_pipeline, PipelineTelemetry,
};
