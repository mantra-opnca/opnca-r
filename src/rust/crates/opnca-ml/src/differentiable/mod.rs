//! Differentiable pharmacokinetic operator library and analytical sensitivities.
//!
//! Provides exact closed-form Jacobians for exposure and terminal metrics,
//! end-to-end parameter sensitivity chain rules, and isolated smooth surrogate
//! objectives.

pub mod exposure;
pub mod pk_sensitivity;
pub mod surrogates;
pub mod terminal;

pub use exposure::{
    exposure_sensitivity, hybrid_auc_sensitivity, hybrid_aumc_sensitivity, linear_auc_sensitivity,
    linear_aumc_sensitivity, log_down_auc_sensitivity, ExposureSensitivity,
};
pub use pk_sensitivity::{
    end_to_end_auc_sensitivity, one_compartment_sensitivities, OneCompParameters,
};
pub use surrogates::{
    evaluate_soft_blq_gate, evaluate_soft_cmax, evaluate_soft_tmax, SurrogateEvaluation,
    SurrogateMetric,
};
pub use terminal::{frozen_suffix_terminal_sensitivity, TerminalSensitivity};
