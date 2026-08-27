//! Gradient-based, finite-difference, and heuristic design/dose optimization workflows.
//!
//! Provides continuous sampling-design optimization and target-exposure dose titration.

pub mod design;
pub mod dose;

pub use crate::geometry::simplex_manifold::{
    optimize_sampling_design_diffeomorphic, optimize_sampling_design_riemannian,
};
pub use design::{
    evaluate_design_loss_and_gradient, optimize_sampling_design_finite_difference,
    optimize_sampling_design_gradient, DesignOptimizationConfig, DesignOptimizationResult,
};
pub use dose::{
    optimize_dose_bisection, optimize_dose_gradient, DoseOptimizationConfig, DoseOptimizationResult,
};
