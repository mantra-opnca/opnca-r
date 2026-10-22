//! Multi-dimensional simulation and bioequivalence decision workflows.
//!
//! Provides batched 5D population PK simulations `[sim, design, subject, period, time]`,
//! Two One-Sided Tests (TOST) bioequivalence decisions over the simulated exposures, and three
//! pipelines (scalar loops, one tensor-engine call per design, one engine call per profile) that
//! make the same exposures. Nothing here uses an accelerator.

pub mod batched_pk;
pub mod bioequivalence;
pub mod resident_pipeline;

pub use batched_pk::{simulate_batched_population_pk, SimulationBatch, SimulationConfig};
pub use bioequivalence::{
    compute_batched_exposure, evaluate_batched_bioequivalence, student_t_critical_value,
    BioequivalenceCriteria, BioequivalenceReport,
};
#[allow(deprecated)]
pub use resident_pipeline::run_tensor_resident_simulation_pipeline;
pub use resident_pipeline::{
    run_inline_loop_pipeline, run_profile_wise_unrolled_pipeline, run_whole_batch_engine_pipeline,
    PipelineTelemetry,
};
