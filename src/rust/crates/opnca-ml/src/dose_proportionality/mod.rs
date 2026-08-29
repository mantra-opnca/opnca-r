//! Research module for pharmacokinetic Dose Proportionality analysis.
//!
//! Features:
//! - Gough / Smith / Hummel Power Model: [`fit_power_model`], [`evaluate_dose_proportionality`].
//! - Hummel equivalence region — the strict, dose-ratio-dependent default, or
//!   [`HummelCriteria::liberal_exploratory`]'s fixed 0.5-2.0 bounds for exploratory
//!   Phase 1 use — and dose-adjusted geometric mean ratio (GMR) CI.
//! - Local power elasticity $\beta(D)$, non-proportionality onset detection, and dose-normalized ANOVA: [`evaluate_dose_curvature`].
//! - Pure-error lack-of-fit F-test on the power model's log-log linearity assumption: [`test_power_model_lack_of_fit`].
//! - CSR-standard bundled summary: [`compile_dose_proportionality_csr_summary`].
//! - Synthetic-ground-truth calibration/coverage assessment: [`calibration`].

pub mod calibration;
pub mod curvature;
mod grouping;
pub mod lack_of_fit;
pub mod power_model;
pub mod summary;

pub use curvature::{
    evaluate_dose_curvature, DoseCohortSummary, DoseCurvatureReport, LocalElasticitySegment,
};
pub use lack_of_fit::{test_power_model_lack_of_fit, LackOfFitResult};
pub use power_model::{
    evaluate_dose_proportionality, fit_power_model, DoseObservation, DoseProportionalityDecision,
    HummelCriteria, PowerModelFit, ProportionalityClassification, StandardErrorMethod,
};
pub use summary::{compile_dose_proportionality_csr_summary, DoseProportionalityCsrSummary};
