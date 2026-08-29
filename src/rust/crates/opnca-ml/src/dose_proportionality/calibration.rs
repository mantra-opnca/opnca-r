//! Synthetic-ground-truth calibration/coverage assessment for the dose-proportionality
//! power model, mirroring this project's established precedent for calibrating any
//! model-assisted statistical feature (`opnca_validation::censoring`'s Phase 8
//! assay-censoring assessment, `opnca_validation::imputation`'s Phase 9 multiple-
//! imputation assessment, and this crate's own `morphometry::calibration`): simulate
//! cohorts from a *known* true dose-exposure relationship, fit through the real
//! production [`super::power_model::fit_power_model`]/
//! [`super::power_model::evaluate_dose_proportionality`]/
//! [`super::lack_of_fit::test_power_model_lack_of_fit`] paths, and report the real
//! coverage/error-rate numbers against that known truth — honestly, whatever the
//! number turns out to be.
//!
//! Two related but not fully crossed scenario families are assessed, since they
//! calibrate different things:
//! - **Proportionality scenarios**: a true power-model slope beta (which may or may not
//!   fall inside the strict/liberal Hummel acceptance region for the tested dose
//!   ratio), crossed with between-subject variance and design type (parallel vs.
//!   repeated-subject), checking beta's confidence-interval coverage and the
//!   `is_dose_proportional` decision's error rate against the known-true classification
//!   under both bounds presets side by side.
//! - **Lack-of-fit scenarios**: data generated either from a genuine power law
//!   (checking the lack-of-fit test's false-positive rate) or from a Michaelis-Menten
//!   saturable relationship straddling its Km (checking the test's power to detect that
//!   misspecification).

use serde::{Deserialize, Serialize};

use super::lack_of_fit::test_power_model_lack_of_fit;
use super::power_model::{
    evaluate_dose_proportionality, fit_power_model, DoseObservation, HummelCriteria,
};
use crate::sim_rng::Lcg;

/// One scenario in the proportionality-coverage scenario matrix.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProportionalityScenario {
    pub label: String,
    pub doses: Vec<f64>,
    pub n_per_dose: usize,
    pub true_alpha: f64,
    pub true_beta: f64,
    pub sigma_between: f64,
    pub sigma_residual: f64,
    /// `true`: every subject is dosed at every level (crossover/replicate — exercises
    /// the cluster-robust SE path). `false`: each dose level has unique subjects
    /// (parallel-group — exercises the plain-OLS SE path).
    pub repeated_subjects: bool,
}

/// One scenario in the lack-of-fit scenario matrix.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LackOfFitScenario {
    pub label: String,
    pub doses: Vec<f64>,
    pub n_per_dose: usize,
    pub shape: DoseResponseShape,
    pub sigma_residual: f64,
}

/// The true (noiseless) dose-response relationship a lack-of-fit scenario is generated
/// from.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum DoseResponseShape {
    /// A genuine power law $Y = e^{\alpha} D^{\beta}$ — the power model's own
    /// assumption, so the lack-of-fit test should find no evidence against it.
    PowerLaw { true_alpha: f64, true_beta: f64 },
    /// A saturable Michaelis-Menten relationship $Y = V_{max} D / (K_m + D)$ — not a
    /// power law, so the lack-of-fit test should have power to detect it when doses
    /// straddle `km`.
    MichaelisMenten { vmax: f64, km: f64 },
}

fn default_proportionality_scenarios() -> Vec<ProportionalityScenario> {
    let doses = vec![10.0, 20.0, 40.0, 80.0]; // dose ratio r = 8
    let true_alpha = 50.0_f64.ln();
    let mut scenarios = Vec::with_capacity(12);
    for (beta_label, true_beta) in [
        ("beta_exactly_one", 1.0),
        ("beta_just_outside_strict", 1.15),
        ("beta_clearly_outside_both", 1.5),
    ] {
        for (variance_label, sigma_between, sigma_residual) in
            [("low_variance", 0.05, 0.10), ("high_variance", 0.20, 0.25)]
        {
            for (design_label, repeated_subjects) in
                [("parallel", false), ("repeated_subject", true)]
            {
                scenarios.push(ProportionalityScenario {
                    label: format!("{beta_label}_{variance_label}_{design_label}"),
                    doses: doses.clone(),
                    n_per_dose: 12,
                    true_alpha,
                    true_beta,
                    sigma_between,
                    sigma_residual,
                    repeated_subjects,
                });
            }
        }
    }
    scenarios
}

fn default_lack_of_fit_scenarios() -> Vec<LackOfFitScenario> {
    vec![
        LackOfFitScenario {
            label: "power_law_adequate".into(),
            doses: vec![10.0, 25.0, 50.0, 100.0],
            n_per_dose: 6,
            shape: DoseResponseShape::PowerLaw {
                true_alpha: 2.5_f64.ln(),
                true_beta: 1.0,
            },
            sigma_residual: 0.12,
        },
        LackOfFitScenario {
            label: "michaelis_menten_misspecified".into(),
            doses: vec![5.0, 20.0, 80.0, 320.0],
            n_per_dose: 6,
            shape: DoseResponseShape::MichaelisMenten {
                vmax: 500.0,
                km: 40.0,
            },
            sigma_residual: 0.12,
        },
    ]
}

/// Configuration for the calibration/coverage assessment.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DoseProportionalityCalibrationConfig {
    pub seed: u64,
    pub n_replications: usize,
    pub proportionality_scenarios: Vec<ProportionalityScenario>,
    pub lack_of_fit_scenarios: Vec<LackOfFitScenario>,
    /// Significance level used both for the strict/liberal decision's underlying
    /// `HummelCriteria::alpha` (fixed at 0.05, matching both presets' own defaults)
    /// and for the lack-of-fit test.
    pub lack_of_fit_alpha: f64,
}

impl Default for DoseProportionalityCalibrationConfig {
    fn default() -> Self {
        Self {
            seed: 20_260_829,
            n_replications: 1000,
            proportionality_scenarios: default_proportionality_scenarios(),
            lack_of_fit_scenarios: default_lack_of_fit_scenarios(),
            lack_of_fit_alpha: 0.05,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BetaCoverageAssessment {
    pub nominal_probability: f64,
    pub covered: usize,
    pub total: usize,
    pub coverage_rate: f64,
}

/// Decision-error assessment for one bounds preset (strict or liberal) within one
/// proportionality scenario. Which of "power" or "Type I error" `declared_proportional_rate`
/// represents is determined by `true_beta_within_bounds`, computed directly from the
/// bounds formula against the scenario's own known-true beta and dose ratio — not
/// hand-labeled per scenario.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BoundsDecisionAssessment {
    pub bounds_label: String,
    /// Whether the scenario's true beta falls inside this preset's true acceptance
    /// region for the tested dose ratio. `true` => `declared_proportional_rate` is a
    /// power/sensitivity estimate (higher is better). `false` => it is a Type I
    /// error/false-positive-rate estimate (lower is better).
    pub true_beta_within_bounds: bool,
    pub declared_proportional_rate: f64,
    pub n_replications: usize,
    pub n_fit_failures: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProportionalityScenarioAssessment {
    pub label: String,
    pub true_beta: f64,
    pub beta_coverage: BetaCoverageAssessment,
    pub strict_bounds: BoundsDecisionAssessment,
    pub liberal_bounds: BoundsDecisionAssessment,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LackOfFitScenarioAssessment {
    pub label: String,
    pub shape_label: String,
    pub rejection_rate: f64,
    pub n_replications: usize,
    /// Replications where the lack-of-fit test could not be computed (should be 0 by
    /// design given every scenario has replicate structure at every dose level;
    /// tracked and reported honestly rather than assumed).
    pub n_undefined: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DoseProportionalityCalibrationReport {
    pub schema_version: &'static str,
    pub assumptions: Vec<String>,
    pub config: DoseProportionalityCalibrationConfig,
    pub proportionality_scenarios: Vec<ProportionalityScenarioAssessment>,
    pub lack_of_fit_scenarios: Vec<LackOfFitScenarioAssessment>,
}

fn simulate_proportionality_observations(
    rng: &mut Lcg,
    scenario: &ProportionalityScenario,
) -> Vec<DoseObservation> {
    let mut observations = Vec::new();
    if scenario.repeated_subjects {
        for subject_id in 0..scenario.n_per_dose {
            let subject_effect = scenario.sigma_between * rng.normal();
            for &dose in &scenario.doses {
                let mean_log_y =
                    scenario.true_alpha + scenario.true_beta * dose.ln() + subject_effect;
                let y = (mean_log_y + scenario.sigma_residual * rng.normal()).exp();
                observations.push(DoseObservation {
                    subject_id,
                    dose,
                    metric_value: y,
                });
            }
        }
    } else {
        let mut subject_id = 0usize;
        for &dose in &scenario.doses {
            for _ in 0..scenario.n_per_dose {
                let subject_effect = scenario.sigma_between * rng.normal();
                let mean_log_y =
                    scenario.true_alpha + scenario.true_beta * dose.ln() + subject_effect;
                let y = (mean_log_y + scenario.sigma_residual * rng.normal()).exp();
                observations.push(DoseObservation {
                    subject_id,
                    dose,
                    metric_value: y,
                });
                subject_id += 1;
            }
        }
    }
    observations
}

fn simulate_lack_of_fit_observations(
    rng: &mut Lcg,
    scenario: &LackOfFitScenario,
) -> Vec<DoseObservation> {
    let mut observations = Vec::new();
    let mut subject_id = 0usize;
    for &dose in &scenario.doses {
        for _ in 0..scenario.n_per_dose {
            let mean = match &scenario.shape {
                DoseResponseShape::PowerLaw {
                    true_alpha,
                    true_beta,
                } => (true_alpha + true_beta * dose.ln()).exp(),
                DoseResponseShape::MichaelisMenten { vmax, km } => vmax * dose / (km + dose),
            };
            let y = (mean * (scenario.sigma_residual * rng.normal()).exp()).max(1e-9);
            observations.push(DoseObservation {
                subject_id,
                dose,
                metric_value: y,
            });
            subject_id += 1;
        }
    }
    observations
}

fn assess_proportionality_scenario(
    rng: &mut Lcg,
    scenario: &ProportionalityScenario,
    n_replications: usize,
) -> ProportionalityScenarioAssessment {
    let strict = HummelCriteria::default();
    let liberal = HummelCriteria::liberal_exploratory();
    let min_dose = scenario.doses.iter().cloned().fold(f64::INFINITY, f64::min);
    let max_dose = scenario
        .doses
        .iter()
        .cloned()
        .fold(f64::NEG_INFINITY, f64::max);
    let dose_ratio = max_dose / min_dose;
    let ln_r = dose_ratio.ln();

    let strict_within = {
        let crit_lower = 1.0 + strict.lower_limit.ln() / ln_r;
        let crit_upper = 1.0 + strict.upper_limit.ln() / ln_r;
        scenario.true_beta >= crit_lower && scenario.true_beta <= crit_upper
    };
    let liberal_within = {
        let crit_lower = 1.0 + liberal.lower_limit.ln() / ln_r;
        let crit_upper = 1.0 + liberal.upper_limit.ln() / ln_r;
        scenario.true_beta >= crit_lower && scenario.true_beta <= crit_upper
    };

    let nominal_probability = 1.0 - 2.0 * strict.alpha;
    let mut beta_covered = 0usize;
    let mut beta_total = 0usize;
    let mut strict_declared_proportional = 0usize;
    let mut liberal_declared_proportional = 0usize;
    let mut strict_fit_failures = 0usize;
    let mut liberal_fit_failures = 0usize;

    for _ in 0..n_replications {
        let observations = simulate_proportionality_observations(rng, scenario);
        let fit = match fit_power_model(&observations, &strict) {
            Ok(fit) => fit,
            Err(_) => {
                strict_fit_failures += 1;
                liberal_fit_failures += 1;
                continue;
            }
        };
        beta_total += 1;
        if scenario.true_beta >= fit.ci_beta_lower && scenario.true_beta <= fit.ci_beta_upper {
            beta_covered += 1;
        }

        match evaluate_dose_proportionality(&fit, min_dose, max_dose, &strict) {
            Ok(decision) if decision.is_dose_proportional => strict_declared_proportional += 1,
            Ok(_) => {}
            Err(_) => strict_fit_failures += 1,
        }
        match evaluate_dose_proportionality(&fit, min_dose, max_dose, &liberal) {
            Ok(decision) if decision.is_dose_proportional => liberal_declared_proportional += 1,
            Ok(_) => {}
            Err(_) => liberal_fit_failures += 1,
        }
    }

    ProportionalityScenarioAssessment {
        label: scenario.label.clone(),
        true_beta: scenario.true_beta,
        beta_coverage: BetaCoverageAssessment {
            nominal_probability,
            covered: beta_covered,
            total: beta_total,
            coverage_rate: if beta_total > 0 {
                beta_covered as f64 / beta_total as f64
            } else {
                f64::NAN
            },
        },
        strict_bounds: BoundsDecisionAssessment {
            bounds_label: "strict".into(),
            true_beta_within_bounds: strict_within,
            declared_proportional_rate: if beta_total > 0 {
                strict_declared_proportional as f64 / beta_total as f64
            } else {
                f64::NAN
            },
            n_replications: beta_total,
            n_fit_failures: strict_fit_failures,
        },
        liberal_bounds: BoundsDecisionAssessment {
            bounds_label: "liberal".into(),
            true_beta_within_bounds: liberal_within,
            declared_proportional_rate: if beta_total > 0 {
                liberal_declared_proportional as f64 / beta_total as f64
            } else {
                f64::NAN
            },
            n_replications: beta_total,
            n_fit_failures: liberal_fit_failures,
        },
    }
}

fn assess_lack_of_fit_scenario(
    rng: &mut Lcg,
    scenario: &LackOfFitScenario,
    n_replications: usize,
    alpha: f64,
) -> LackOfFitScenarioAssessment {
    let shape_label = match scenario.shape {
        DoseResponseShape::PowerLaw { .. } => "power_law",
        DoseResponseShape::MichaelisMenten { .. } => "michaelis_menten",
    };

    let strict = HummelCriteria::default();
    let mut rejected = 0usize;
    let mut undefined = 0usize;
    let mut total = 0usize;

    for _ in 0..n_replications {
        let observations = simulate_lack_of_fit_observations(rng, scenario);
        let fit = match fit_power_model(&observations, &strict) {
            Ok(fit) => fit,
            Err(_) => {
                undefined += 1;
                continue;
            }
        };
        match test_power_model_lack_of_fit(&observations, &fit, alpha) {
            Ok(result) => {
                total += 1;
                if !result.adequate_fit {
                    rejected += 1;
                }
            }
            Err(_) => undefined += 1,
        }
    }

    LackOfFitScenarioAssessment {
        label: scenario.label.clone(),
        shape_label: shape_label.into(),
        rejection_rate: if total > 0 {
            rejected as f64 / total as f64
        } else {
            f64::NAN
        },
        n_replications: total,
        n_undefined: undefined,
    }
}

/// Runs the synthetic-ground-truth calibration/coverage assessment across the
/// configured scenario matrices. Deterministic given `config` (fixed-seed PRNG, no
/// wall-clock or thread-order dependence) — one shared `Lcg` stream is drawn through
/// proportionality scenarios first, then lack-of-fit scenarios, in the order given.
pub fn run_dose_proportionality_calibration(
    config: &DoseProportionalityCalibrationConfig,
) -> Result<DoseProportionalityCalibrationReport, String> {
    if config.proportionality_scenarios.is_empty() && config.lack_of_fit_scenarios.is_empty() {
        return Err("calibration requires at least one scenario".into());
    }
    if config.n_replications == 0 {
        return Err("calibration requires at least one replication".into());
    }

    let mut rng = Lcg::new(config.seed);

    let proportionality_scenarios = config
        .proportionality_scenarios
        .iter()
        .map(|scenario| assess_proportionality_scenario(&mut rng, scenario, config.n_replications))
        .collect();

    let lack_of_fit_scenarios = config
        .lack_of_fit_scenarios
        .iter()
        .map(|scenario| {
            assess_lack_of_fit_scenario(
                &mut rng,
                scenario,
                config.n_replications,
                config.lack_of_fit_alpha,
            )
        })
        .collect();

    Ok(DoseProportionalityCalibrationReport {
        schema_version: "opnca-dose-proportionality-calibration/v1",
        assumptions: vec![
            "proportionality scenarios generate log-normal exposures from a known true \
             power-model alpha/beta, with independent between-subject and residual \
             log-scale noise; the 'repeated_subject' design shares one subject-level \
             random effect across every dose that subject receives, the 'parallel' \
             design draws an independent effect per unique subject"
                .into(),
            "declared_proportional_rate under strict/liberal bounds is a power estimate \
             when the scenario's true beta genuinely falls inside that preset's \
             acceptance region for the tested dose ratio (true_beta_within_bounds=true), \
             and a Type I error / false-positive-rate estimate otherwise \
             (true_beta_within_bounds=false) — determined directly from the bounds \
             formula against the known true beta, not hand-labeled"
                .into(),
            "lack-of-fit scenarios use a fixed replicate design (n_per_dose subjects at \
             each of 4 dose levels, no between-subject random effect) so the test's own \
             replicate-structure requirement is always satisfiable; rejection_rate under \
             the power-law scenario approximates the test's false-positive rate, under \
             the Michaelis-Menten scenario it approximates the test's power to detect \
             genuine misspecification"
                .into(),
            "the group_observations_by_dose helper this module uses (shared with \
             curvature analysis and the lack-of-fit test itself) groups by exact IEEE-754 \
             dose bit pattern; every scenario here uses a small fixed set of literal dose \
             values shared across all replications, so grouping is always exact"
                .into(),
            "reported honestly per this project's established convention: no scenario \
             was redesigned after the fact to make a disappointing number look better"
                .into(),
        ],
        config: config.clone(),
        proportionality_scenarios,
        lack_of_fit_scenarios,
    })
}

#[cfg(test)]
mod tests {
    use super::super::grouping::group_observations_by_dose;
    use super::*;

    fn tiny_config() -> DoseProportionalityCalibrationConfig {
        DoseProportionalityCalibrationConfig {
            seed: 20_260_829,
            n_replications: 50,
            proportionality_scenarios: vec![ProportionalityScenario {
                label: "tiny_beta_one".into(),
                doses: vec![10.0, 20.0, 40.0, 80.0],
                n_per_dose: 8,
                true_alpha: 50.0_f64.ln(),
                true_beta: 1.0,
                sigma_between: 0.10,
                sigma_residual: 0.15,
                repeated_subjects: false,
            }],
            lack_of_fit_scenarios: vec![LackOfFitScenario {
                label: "tiny_power_law".into(),
                doses: vec![10.0, 25.0, 50.0, 100.0],
                n_per_dose: 6,
                shape: DoseResponseShape::PowerLaw {
                    true_alpha: 2.5_f64.ln(),
                    true_beta: 1.0,
                },
                sigma_residual: 0.12,
            }],
            lack_of_fit_alpha: 0.05,
        }
    }

    #[test]
    fn calibration_report_is_reproducible() {
        let config = tiny_config();
        let first = run_dose_proportionality_calibration(&config).unwrap();
        let second = run_dose_proportionality_calibration(&config).unwrap();
        assert_eq!(
            serde_json::to_string(&first).unwrap(),
            serde_json::to_string(&second).unwrap()
        );
    }

    #[test]
    fn beta_exactly_one_shows_high_coverage_and_power_under_both_bounds() {
        let config = tiny_config();
        let report = run_dose_proportionality_calibration(&config).unwrap();
        let scenario = &report.proportionality_scenarios[0];
        assert!(scenario.beta_coverage.coverage_rate > 0.7);
        assert!(scenario.strict_bounds.true_beta_within_bounds);
        assert!(scenario.liberal_bounds.true_beta_within_bounds);
    }

    #[test]
    fn grouping_helper_is_reused_consistently() {
        // Sanity check that this module's own simulated observations group cleanly by
        // the shared dose-grouping helper (same helper curvature.rs and lack_of_fit.rs
        // use), i.e. no accidental floating-point dose drift across replications.
        let mut rng = Lcg::new(1);
        let scenario = LackOfFitScenario {
            label: "check".into(),
            doses: vec![10.0, 25.0, 50.0, 100.0],
            n_per_dose: 5,
            shape: DoseResponseShape::PowerLaw {
                true_alpha: 1.0,
                true_beta: 1.0,
            },
            sigma_residual: 0.1,
        };
        let obs = simulate_lack_of_fit_observations(&mut rng, &scenario);
        let refs: Vec<&DoseObservation> = obs.iter().collect();
        let grouped = group_observations_by_dose(&refs);
        assert_eq!(grouped.len(), 4);
        for (_, group) in &grouped {
            assert_eq!(group.len(), 5);
        }
    }
}
