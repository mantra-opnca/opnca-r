//! Research module for Concentration-QTc (C-QT) modeling and pharmacometric ECG analysis.
//!
//! Features:
//! - Rate correction methods: [`RateCorrectionMethod`] (Fridericia, Bazett, Framingham, Hodges, Individualized).
//! - Garnett et al. White Paper Linear Mixed-Effects / Generalized Least Squares (GLS) Model: [`fit_cqt_model`], [`predict_cqt`], [`evaluate_cqt_at_cmax`].
//! - Random-slope EM extension and categorical nominal-time covariates: [`CqtModelConfig::random_slope`], [`TimeCovariateMode`].
//! - Joint pooled active/placebo model with an explicit treatment fixed effect: [`fit_cqt_joint_model`].
//! - Regulatory ICH E14 10 ms upper-bound threshold evaluation.
//! - Diagnostic screening: [`evaluate_cqt_diagnostics`], [`test_cqt_linearity`], [`screen_cqt_hysteresis`], [`check_baseline_rate_correction`].
//! - Positive-control assay sensitivity: [`evaluate_assay_sensitivity`].
//! - Rate-correction-method sensitivity analysis: [`evaluate_rate_correction_sensitivity`].

pub mod assay_sensitivity;
pub mod calibration;
pub mod corrections;
pub mod diagnostics;
pub mod joint_model;
pub mod model;
pub mod rate_correction_sensitivity;

pub use assay_sensitivity::{
    evaluate_assay_sensitivity, AssaySensitivityConfig, AssaySensitivityResult,
    PositiveControlObservation, TimepointCi,
};
pub use calibration::{
    run_cqt_calibration, CqtCalibrationConfig, CqtCalibrationReport, CqtScenario,
    CqtScenarioAssessment, SlopeRegime,
};
pub use corrections::{
    apply_rate_correction_batch, correct_qt, estimate_individual_qtc_exponent, RateCorrectionMethod,
};
pub use diagnostics::{
    check_baseline_rate_correction, evaluate_cqt_diagnostics, screen_cqt_hysteresis,
    test_cqt_linearity, BaselineCorrectionCheckResult, CqtDiagnosticsReport, HysteresisTestResult,
    LinearityTestResult,
};
pub use joint_model::{fit_cqt_joint_model, CqtJointObservation};
pub use model::{
    compute_placebo_corrected_delta_delta, evaluate_cqt_at_cmax, evaluate_delta_delta_cmax,
    fit_cqt_model, predict_cqt, predict_delta_delta_qtc, CqtModelConfig, CqtModelFit,
    CqtObservation, CqtPrediction, DeltaDeltaQtcPair, TimeCovariateMode,
};
pub use rate_correction_sensitivity::{
    evaluate_rate_correction_sensitivity, RateCorrectionSensitivityResult, RawQtObservation,
    SubjectBaseline,
};
