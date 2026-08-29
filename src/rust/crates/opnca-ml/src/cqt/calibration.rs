//! Synthetic-ground-truth calibration/coverage assessment for the C-QTc linear
//! mixed-effects model (issue #34 follow-up validation work).
//!
//! Mirrors this crate's established precedent for model-assisted statistical features
//! (`morphometry::calibration`; Phase 8's `opnca_validation::censoring` assay-censoring
//! assessment; Phase 9's `opnca_validation::imputation` assessment): simulate data from
//! a *known* true intercept/slope/variance-component generative process, fit it through
//! the real production [`fit_cqt_model`]/[`predict_delta_delta_qtc`] path, and report the
//! true coverage/decision-accuracy properties of the resulting confidence interval and
//! ICH E14 decision rule — honestly, whatever the number turns out to be.
//!
//! # Scope
//!
//! This assessment calibrates the base random-intercept-only model
//! (`CqtModelConfig::random_slope = false`, `time_covariate = TimeCovariateMode::None`)
//! only. Calibrating the random-slope EM path and the categorical-time-covariate path
//! separately is a documented follow-up gap, not implemented here — both are new
//! literature-driven additions covered by their own unit tests (parameter recovery on a
//! single simulated fixture) rather than a full scenario-matrix coverage sweep.
//!
//! The generative random-intercept-only process here is exactly what the fitted model
//! assumes (no model misspecification is being tested); this isolates estimator/CI
//! calibration from generative-model-adequacy questions, the same scoping choice
//! `morphometry::calibration`'s own doc comment makes for its posterior sampler.

use serde::{Deserialize, Serialize};

use crate::cqt::model::{
    fit_cqt_model, predict_delta_delta_qtc, CqtModelConfig, CqtObservation, TimeCovariateMode,
};
use crate::sim_rng::Lcg;

/// Which region of the true concentration-QTc effect a scenario probes: no true drug
/// effect (`Null`), an effect whose true ΔΔQTc at Cmax sits close to the 10 ms ICH E14
/// threshold (`NearThreshold`), a clearly-safe effect well under it (`ClearlySafe`), or a
/// clearly-unsafe effect well over it (`ClearlyUnsafe`). `NearThreshold`/`ClearlySafe`
/// both have a truly-negative label (true effect < threshold); `ClearlyUnsafe` has a
/// truly-positive label (true effect >= threshold) — used to decide whether a scenario's
/// decision-accuracy number is reported as a Type I error rate or as power (see
/// [`CqtScenarioAssessment`]).
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub enum SlopeRegime {
    Null,
    NearThreshold,
    ClearlySafe,
    ClearlyUnsafe,
}

/// One scenario in the calibration scenario matrix.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CqtScenario {
    pub label: String,
    /// Concentration levels every simulated subject is sampled at (a balanced design).
    pub concentrations: Vec<f64>,
    pub sigma_between: f64,
    pub sigma_residual: f64,
    pub true_intercept: f64,
    pub true_slope: f64,
    pub regime: SlopeRegime,
}

fn default_scenarios(cmax: f64) -> Vec<CqtScenario> {
    let sparse = vec![0.0, cmax * 0.5, cmax];
    let dense = vec![0.0, cmax * 0.2, cmax * 0.4, cmax * 0.6, cmax * 0.8, cmax];
    let regimes: [(&str, SlopeRegime, f64); 4] = [
        ("null", SlopeRegime::Null, 0.0),
        ("near_threshold", SlopeRegime::NearThreshold, 9.5 / cmax),
        ("clearly_safe", SlopeRegime::ClearlySafe, 3.0 / cmax),
        ("clearly_unsafe", SlopeRegime::ClearlyUnsafe, 20.0 / cmax),
    ];

    let mut scenarios = Vec::with_capacity(16);
    for (density_label, concentrations) in [("sparse", sparse), ("dense", dense)] {
        for (var_label, sigma_between) in [("low_var", 1.0), ("high_var", 4.0)] {
            for (regime_label, regime, true_slope) in regimes {
                scenarios.push(CqtScenario {
                    label: format!("{density_label}_{var_label}_{regime_label}"),
                    concentrations: concentrations.clone(),
                    sigma_between,
                    sigma_residual: 1.5,
                    true_intercept: 1.0,
                    true_slope,
                    regime,
                });
            }
        }
    }
    scenarios
}

/// Configuration for the calibration/coverage assessment.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CqtCalibrationConfig {
    pub seed: u64,
    /// Subjects simulated per replication (each subject is sampled at every
    /// concentration level in its scenario's `concentrations`).
    pub n_subjects: usize,
    pub n_replications: usize,
    /// Concentration at which ΔΔQTc is predicted/evaluated for coverage and the ICH E14
    /// decision. Deliberately at the top of every scenario's `concentrations` range
    /// (built from `default_scenarios(cmax)`), matching real practice of evaluating at
    /// or near the highest studied exposure rather than extrapolating beyond it.
    pub cmax: f64,
    pub alpha: f64,
    pub target_threshold_ms: f64,
    pub scenarios: Vec<CqtScenario>,
}

impl Default for CqtCalibrationConfig {
    fn default() -> Self {
        let cmax = 100.0;
        Self {
            seed: 20_260_829,
            n_subjects: 30,
            n_replications: 1000,
            cmax,
            alpha: 0.05,
            target_threshold_ms: 10.0,
            scenarios: default_scenarios(cmax),
        }
    }
}

/// Calibration/coverage results for one scenario.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CqtScenarioAssessment {
    pub label: String,
    pub sigma_between: f64,
    pub sigma_residual: f64,
    pub n_concentration_levels: usize,
    pub true_slope: f64,
    /// The true model-implied ΔΔQTc at `config.cmax` (`true_slope * config.cmax`, the
    /// no-intercept delta-delta convention `predict_delta_delta_qtc(.., include_intercept
    /// = false)` also uses).
    pub true_mean_delta_delta_qtc_at_cmax: f64,
    /// Whether the true label at this scenario's true effect is "ICH E14 negative"
    /// (`true_mean_delta_delta_qtc_at_cmax < target_threshold_ms`).
    pub true_label_negative: bool,
    pub n_replications: usize,
    pub n_fit_failures: usize,
    /// Fraction of successful fits whose 2-sided `(1 - 2*alpha)` CI (90% at the default
    /// `alpha = 0.05`) covers the true mean ΔΔQTc at Cmax.
    pub ci_coverage_rate: f64,
    /// Fraction of successful fits whose `ich_e14_negative` decision matches
    /// `true_label_negative`.
    pub decision_accuracy: f64,
    /// `Some(1.0 - decision_accuracy)` when `true_label_negative` (the false-positive
    /// "prolongs QT" flag rate under a truly-negative effect); `None` otherwise.
    pub type_i_error_rate: Option<f64>,
    /// `Some(decision_accuracy)` when `!true_label_negative` (the probability of
    /// correctly flagging a truly-unsafe effect as not ICH E14 negative); `None`
    /// otherwise.
    pub power: Option<f64>,
}

/// Schema-versioned calibration report.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CqtCalibrationReport {
    pub schema_version: &'static str,
    pub assumptions: Vec<String>,
    pub coverage_definition: String,
    pub config: CqtCalibrationConfig,
    pub scenarios: Vec<CqtScenarioAssessment>,
}

/// Runs the synthetic-ground-truth calibration/coverage assessment across the configured
/// scenario matrix. Deterministic given `config` (fixed-seed PRNG, no wall-clock or
/// thread-order dependence).
pub fn run_cqt_calibration(config: &CqtCalibrationConfig) -> Result<CqtCalibrationReport, String> {
    if config.n_subjects < 4 {
        return Err("cqt calibration requires at least 4 subjects".into());
    }
    if config.scenarios.is_empty() {
        return Err("cqt calibration requires at least one scenario".into());
    }
    if config.n_replications < 1 {
        return Err("cqt calibration requires at least 1 replication".into());
    }

    let mut rng = Lcg::new(config.seed);
    let model_config = CqtModelConfig {
        alpha: config.alpha,
        target_threshold_ms: config.target_threshold_ms,
        random_slope: false,
        time_covariate: TimeCovariateMode::None,
    };

    let mut scenario_reports = Vec::with_capacity(config.scenarios.len());
    for scenario in &config.scenarios {
        let true_mean = scenario.true_slope * config.cmax;
        let true_label_negative = true_mean < config.target_threshold_ms;

        let mut covered = 0usize;
        let mut correct_decisions = 0usize;
        let mut fit_failures = 0usize;

        for _ in 0..config.n_replications {
            let mut obs = Vec::with_capacity(config.n_subjects * scenario.concentrations.len());
            for s in 0..config.n_subjects {
                let b_i = scenario.sigma_between * rng.normal();
                for &c in &scenario.concentrations {
                    let y = scenario.true_intercept
                        + scenario.true_slope * c
                        + b_i
                        + scenario.sigma_residual * rng.normal();
                    obs.push(CqtObservation {
                        subject_id: s,
                        concentration: c,
                        delta_qtc: y,
                        time: None,
                    });
                }
            }

            match fit_cqt_model(&obs, &model_config) {
                Ok(fit) => {
                    let pred = predict_delta_delta_qtc(&fit, config.cmax, &model_config, false);
                    if pred.ci_lower <= true_mean && true_mean <= pred.ci_upper {
                        covered += 1;
                    }
                    if pred.ich_e14_negative == true_label_negative {
                        correct_decisions += 1;
                    }
                }
                Err(_) => fit_failures += 1,
            }
        }

        let total_success = config.n_replications - fit_failures;
        let ci_coverage_rate = if total_success > 0 {
            covered as f64 / total_success as f64
        } else {
            f64::NAN
        };
        let decision_accuracy = if total_success > 0 {
            correct_decisions as f64 / total_success as f64
        } else {
            f64::NAN
        };
        let (type_i_error_rate, power) = if true_label_negative {
            (Some(1.0 - decision_accuracy), None)
        } else {
            (None, Some(decision_accuracy))
        };

        scenario_reports.push(CqtScenarioAssessment {
            label: scenario.label.clone(),
            sigma_between: scenario.sigma_between,
            sigma_residual: scenario.sigma_residual,
            n_concentration_levels: scenario.concentrations.len(),
            true_slope: scenario.true_slope,
            true_mean_delta_delta_qtc_at_cmax: true_mean,
            true_label_negative,
            n_replications: config.n_replications,
            n_fit_failures: fit_failures,
            ci_coverage_rate,
            decision_accuracy,
            type_i_error_rate,
            power,
        });
    }

    Ok(CqtCalibrationReport {
        schema_version: "opnca-cqt-calibration/v1",
        assumptions: vec![
            "the generative process is exactly random-intercept-only (subject random \
             intercepts b_i ~ N(0, sigma_between^2), independent residual noise ~ \
             N(0, sigma_residual^2), delta_qtc = true_intercept + true_slope * \
             concentration + b_i + noise), matching CqtModelConfig{random_slope: false, \
             time_covariate: TimeCovariateMode::None} exactly — this isolates \
             estimator/CI calibration from generative-model-adequacy questions, not a \
             claim that real C-QTc data always follow this exact structure"
                .into(),
            "the random-slope EM path and the categorical-time-covariate path are NOT \
             separately calibrated by this scenario-matrix sweep (documented follow-up \
             gap); they have their own unit-test parameter-recovery checks in \
             cqt/model.rs instead"
                .into(),
            "predictions use predict_delta_delta_qtc(.., include_intercept = false), the \
             standard delta-delta convention: the true target is true_slope * cmax, not \
             true_intercept + true_slope * cmax"
                .into(),
            format!(
                "the nominal two-sided CI level is {:.0}% (alpha = {}, so the CI itself \
                 uses a 2-tailed alpha of {:.2} per predict_cqt's own convention); \
                 well-calibrated scenarios should show ci_coverage_rate near that nominal \
                 level",
                (1.0 - config.alpha) * 100.0,
                config.alpha,
                config.alpha
            ),
        ],
        coverage_definition: "empirical coverage: the fraction of replications (each an \
             independently re-simulated cohort at the scenario's true parameters) whose \
             ICH E14 confidence interval at Cmax covers the scenario's true mean ΔΔQTc; \
             decision_accuracy/type_i_error_rate/power are computed from the same \
             replications' ich_e14_negative flag against the scenario's true label"
            .to_string(),
        config: config.clone(),
        scenarios: scenario_reports,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny_config() -> CqtCalibrationConfig {
        let cmax = 100.0;
        let scenarios = default_scenarios(cmax)
            .into_iter()
            .filter(|s| s.label.starts_with("dense_low_var"))
            .collect();
        CqtCalibrationConfig {
            seed: 20_260_829,
            n_subjects: 10,
            n_replications: 50,
            cmax,
            alpha: 0.05,
            target_threshold_ms: 10.0,
            scenarios,
        }
    }

    #[test]
    fn calibration_report_is_reproducible() {
        let config = tiny_config();
        let first = run_cqt_calibration(&config).unwrap();
        let second = run_cqt_calibration(&config).unwrap();
        assert_eq!(
            serde_json::to_string(&first).unwrap(),
            serde_json::to_string(&second).unwrap()
        );
    }

    #[test]
    fn null_and_unsafe_scenarios_get_type_i_and_power_respectively() {
        let config = tiny_config();
        let report = run_cqt_calibration(&config).unwrap();
        for scenario in &report.scenarios {
            if scenario.label.ends_with("null") || scenario.label.ends_with("clearly_safe") {
                assert!(scenario.true_label_negative);
                assert!(scenario.type_i_error_rate.is_some());
                assert!(scenario.power.is_none());
            } else if scenario.label.ends_with("clearly_unsafe") {
                assert!(!scenario.true_label_negative);
                assert!(scenario.power.is_some());
                assert!(scenario.type_i_error_rate.is_none());
            }
        }
    }

    /// Loose soundness check (not a strict calibration assertion — that's what the pinned
    /// `validation/ml/cqt/calibration_assessment.json` full run is for): a dense,
    /// low-variance, clearly-unsafe scenario with a real effect 2x the threshold should
    /// have high power, and a dense, low-variance, null scenario should have a low
    /// false-flag rate, at a moderate replication count.
    #[test]
    fn sanity_check_decision_accuracy_directionality() {
        let cmax = 100.0;
        let mut config = CqtCalibrationConfig {
            seed: 7,
            n_subjects: 24,
            n_replications: 300,
            cmax,
            alpha: 0.05,
            target_threshold_ms: 10.0,
            scenarios: default_scenarios(cmax)
                .into_iter()
                .filter(|s| s.label == "dense_low_var_clearly_unsafe")
                .collect(),
        };
        let unsafe_report = run_cqt_calibration(&config).unwrap();
        let power = unsafe_report.scenarios[0].power.unwrap();
        assert!(power > 0.7, "power={power}");

        config.scenarios = default_scenarios(cmax)
            .into_iter()
            .filter(|s| s.label == "dense_low_var_null")
            .collect();
        let null_report = run_cqt_calibration(&config).unwrap();
        let type_i = null_report.scenarios[0].type_i_error_rate.unwrap();
        assert!(type_i < 0.5, "type_i={type_i}");
    }
}
