//! Gradient-based, finite-difference, and heuristic design/dose optimization workflows.
//!
//! Provides continuous sampling-design optimization and target-exposure dose titration.

pub mod design;
pub mod design_calibration;
pub mod dose;

pub use crate::geometry::simplex_manifold::{
    optimize_sampling_design_diffeomorphic, optimize_sampling_design_riemannian,
};
pub use design::{
    analytic_auc_inf, analytic_tmax_cmax, evaluate_composite_design_loss_and_gradient,
    evaluate_design_loss_and_gradient, optimize_composite_sampling_design,
    optimize_sampling_design_finite_difference, optimize_sampling_design_gradient,
    propose_sampling_design, DesignOptimizationConfig, DesignOptimizationResult,
    SamplingDesignProposal, SamplingObjectiveWeights, ScenarioDiagnostic,
};
pub use design_calibration::{
    run_sampling_design_calibration, SamplingDesignCalibrationCell,
    SamplingDesignCalibrationConfig, SamplingDesignCalibrationReport,
};
pub use dose::{
    optimize_dose_bisection, optimize_dose_gradient, DoseOptimizationConfig, DoseOptimizationResult,
};
