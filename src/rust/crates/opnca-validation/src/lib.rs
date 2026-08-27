//! Differential-testing harness support (spec §14.1 Layer 2): randomized batch
//! generation shared by the tensor-versus-reference property tests. Nothing in this
//! crate computes an NCA metric itself — it only builds inputs and hands them to both
//! engines from the outside.

pub mod censoring;
pub mod imputation;
pub mod statistical_simulations;
pub mod strategies;
