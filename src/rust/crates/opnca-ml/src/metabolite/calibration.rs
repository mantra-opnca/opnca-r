//! Synthetic-ground-truth calibration/coverage assessment for the metabolite-ratio
//! (ICH M3(R2)/FDA-MIST) and unbound-exposure (linear $f_u$ / saturable Langmuir)
//! estimators in this module (issue #34 follow-up).
//!
//! Mirrors this project's established precedent for calibrating any model-assisted
//! statistical feature (Phase 8's censoring assessment, Phase 9's imputation
//! assessment, issue #31's morphometry assessment): generate data with a *known*
//! ground truth, run the real production estimator, and report the actual bias/
//! coverage/error rates — honestly, whatever the number turns out to be.
//!
//! Three independent sub-assessments:
//! 1. [`run_mpr_mist_calibration`] — bias/coverage of [`compute_metabolite_ratios`]'s
//!    geometric-mean MPR, and Type I/II error of
//!    [`evaluate_mist_disproportionate_metabolite`]'s disproportionate-metabolite flag
//!    near the 10% boundary.
//! 2. [`run_unbound_calibration`] — bias/coverage of
//!    [`compute_constant_unbound_exposure_with_uncertainty`]'s $f_u$-uncertainty-
//!    propagated unbound AUC, and of
//!    [`propagate_saturable_unbound_uncertainty`]'s Kd/Bmax-uncertainty-propagated
//!    saturable unbound AUC.
//! 3. [`run_saturable_misspecification_assessment`] — the bias incurred when a real
//!    saturable (Langmuir) binding relationship is, as commonly done in practice,
//!    approximated with a single "representative" constant $f_u$ instead of full
//!    saturable integration.

use serde::{Deserialize, Serialize};

use crate::metabolite::mist::{evaluate_mist_disproportionate_metabolite, AucBasis};
use crate::metabolite::ratio::{compute_metabolite_ratios, ParentMetabolitePair};
use crate::metabolite::unbound::{
    compute_constant_unbound_exposure, compute_constant_unbound_exposure_with_uncertainty,
    compute_saturable_unbound_profile, FuAssayMethod, FuMeasurement, LangmuirBindingParameters,
};
use crate::sim_rng::Lcg;

const SCHEMA_VERSION: &str = "opnca-metabolite-calibration/v1";

// ---------------------------------------------------------------------------------
// (1) Metabolite ratio / MIST disproportionate-metabolite calibration
// ---------------------------------------------------------------------------------

/// One scenario in the MPR/MIST calibration matrix.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MprScenario {
    pub label: String,
    pub cohort_size: usize,
    pub between_subject_cv: f64,
    /// True population metabolite-to-parent AUC ratio (parent/metabolite MW assumed
    /// equal in this synthetic design, so MPR == the raw AUC ratio here).
    pub true_mpr: f64,
}

fn default_mpr_scenarios() -> Vec<MprScenario> {
    let mut scenarios = Vec::with_capacity(16);
    for (cohort_label, cohort_size) in [("small", 8usize), ("large", 40usize)] {
        for (cv_label, cv) in [("low_cv", 0.15), ("high_cv", 0.50)] {
            // MIST fraction = mpr / (1 + mpr); fraction=0.10 <=> mpr = 0.10/0.90 = 0.1111...
            for (mpr_label, true_mpr) in [
                ("clearly_below", 0.03),
                ("just_below", 0.09),
                ("just_above", 0.13),
                ("clearly_above", 0.30),
            ] {
                scenarios.push(MprScenario {
                    label: format!("{cohort_label}_{cv_label}_{mpr_label}"),
                    cohort_size,
                    between_subject_cv: cv,
                    true_mpr,
                });
            }
        }
    }
    scenarios
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MprScenarioAssessment {
    pub label: String,
    pub true_mpr: f64,
    pub true_metabolite_fraction: f64,
    pub true_is_disproportionate: bool,
    pub n_replications: usize,
    /// Mean of `geometric_mean_mpr_auc - true_mpr` across replications.
    pub mpr_bias: f64,
    /// Fraction of replications where the MPR 90% CI covers `true_mpr`.
    pub mpr_ci_coverage_rate: f64,
    /// Fraction of replications where the estimated-cohort-level MIST decision
    /// disagreed with `true_is_disproportionate` (a false positive when truth is
    /// proportionate, a false negative when truth is disproportionate).
    pub mist_decision_error_rate: f64,
}

/// Runs the MPR/MIST calibration matrix. `n_replications` independent cohorts are
/// simulated per scenario.
pub fn run_mpr_mist_calibration(
    scenarios: &[MprScenario],
    n_replications: usize,
    seed: u64,
) -> Result<Vec<MprScenarioAssessment>, String> {
    if n_replications == 0 {
        return Err("n_replications must be at least 1".into());
    }
    let mut rng = Lcg::new(seed);
    let mut out = Vec::with_capacity(scenarios.len());

    for scenario in scenarios {
        if scenario.cohort_size < 2 {
            return Err(format!(
                "scenario '{}': cohort_size must be at least 2",
                scenario.label
            ));
        }
        let true_fraction = scenario.true_mpr / (1.0 + scenario.true_mpr);
        let true_is_disproportionate =
            true_fraction > crate::metabolite::mist::DEFAULT_MIST_THRESHOLD_FRACTION;

        let sigma = (1.0 + scenario.between_subject_cv * scenario.between_subject_cv)
            .ln()
            .sqrt();
        let mut covered = 0usize;
        let mut bias_sum = 0.0f64;
        let mut mist_errors = 0usize;

        for _ in 0..n_replications {
            let mut pairs = Vec::with_capacity(scenario.cohort_size);
            let mut parent_sum = 0.0f64;
            let mut metabolite_sum = 0.0f64;
            for subject_id in 0..scenario.cohort_size {
                let parent_auc = 100.0 * (0.10 * rng.normal()).exp();
                let metabolite_auc = scenario.true_mpr * parent_auc * (sigma * rng.normal()).exp();
                parent_sum += parent_auc;
                metabolite_sum += metabolite_auc;
                pairs.push(ParentMetabolitePair {
                    subject_id,
                    parent_auc,
                    metabolite_auc,
                    parent_cmax: parent_auc / 8.0,
                    metabolite_cmax: metabolite_auc / 8.0,
                    parent_mw: 300.0,
                    metabolite_mw: 300.0,
                    parent_dose: None,
                });
            }

            let summary = compute_metabolite_ratios(&pairs, 0.05)?;
            bias_sum += summary.geometric_mean_mpr_auc - scenario.true_mpr;
            if scenario.true_mpr >= summary.mpr_auc_ci_lower
                && scenario.true_mpr <= summary.mpr_auc_ci_upper
            {
                covered += 1;
            }

            // Estimated cohort-level steady-state AUCs (arithmetic mean across the
            // cohort, representing what a real CSR would report as population
            // exposure), evaluated against the MIST threshold.
            let est_parent = parent_sum / scenario.cohort_size as f64;
            let est_metabolite = metabolite_sum / scenario.cohort_size as f64;
            let assessment = evaluate_mist_disproportionate_metabolite(
                est_parent,
                est_metabolite,
                crate::metabolite::mist::DEFAULT_MIST_THRESHOLD_FRACTION,
                AucBasis::SteadyStateTau,
            )?;
            if assessment.is_disproportionate != true_is_disproportionate {
                mist_errors += 1;
            }
        }

        let nf = n_replications as f64;
        out.push(MprScenarioAssessment {
            label: scenario.label.clone(),
            true_mpr: scenario.true_mpr,
            true_metabolite_fraction: true_fraction,
            true_is_disproportionate,
            n_replications,
            mpr_bias: bias_sum / nf,
            mpr_ci_coverage_rate: covered as f64 / nf,
            mist_decision_error_rate: mist_errors as f64 / nf,
        });
    }

    Ok(out)
}

// ---------------------------------------------------------------------------------
// (2) Unbound exposure calibration: linear fu and saturable Langmuir
// ---------------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LinearFuScenario {
    pub label: String,
    pub true_fu: f64,
    pub true_cv: f64,
    pub n_replicates: usize,
}

fn default_linear_fu_scenarios() -> Vec<LinearFuScenario> {
    let mut scenarios = Vec::with_capacity(4);
    for (cv_label, true_cv) in [("low_cv", 0.05), ("high_cv", 0.20)] {
        for (rep_label, n_replicates) in [("few_replicates", 3usize), ("many_replicates", 10)] {
            scenarios.push(LinearFuScenario {
                label: format!("{cv_label}_{rep_label}"),
                true_fu: 0.05,
                true_cv,
                n_replicates,
            });
        }
    }
    scenarios
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LinearFuScenarioAssessment {
    pub label: String,
    pub n_replications: usize,
    pub auc_bias: f64,
    pub auc_ci_coverage_rate: f64,
}

/// Fixed "known" total exposure used across the linear-fu calibration (this
/// sub-assessment only tests propagation of $f_u$'s own uncertainty, so total AUC/Cmax
/// are held at known constants rather than separately simulated with their own noise).
const LINEAR_FU_TOTAL_AUC: f64 = 100.0;
const LINEAR_FU_TOTAL_CMAX: f64 = 20.0;

pub fn run_linear_fu_calibration(
    scenarios: &[LinearFuScenario],
    n_replications: usize,
    seed: u64,
) -> Result<Vec<LinearFuScenarioAssessment>, String> {
    if n_replications == 0 {
        return Err("n_replications must be at least 1".into());
    }
    let mut rng = Lcg::new(seed);
    let mut out = Vec::with_capacity(scenarios.len());

    for scenario in scenarios {
        if scenario.n_replicates < 2 {
            return Err(format!(
                "scenario '{}': n_replicates must be at least 2",
                scenario.label
            ));
        }
        let true_unbound_auc = scenario.true_fu * LINEAR_FU_TOTAL_AUC;
        let mut covered = 0usize;
        let mut bias_sum = 0.0f64;

        for _ in 0..n_replications {
            let mut draws = Vec::with_capacity(scenario.n_replicates);
            for _ in 0..scenario.n_replicates {
                let draw = scenario.true_fu * (1.0 + scenario.true_cv * rng.normal());
                draws.push(draw.max(1e-6));
            }
            let mean: f64 = draws.iter().sum::<f64>() / draws.len() as f64;
            let sd = (draws.iter().map(|v| (v - mean).powi(2)).sum::<f64>()
                / (draws.len() as f64 - 1.0))
                .sqrt();
            let sample_cv_percent = (sd / mean) * 100.0;

            let fu = FuMeasurement {
                value: mean,
                method: FuAssayMethod::EquilibriumDialysis,
                cv_percent: Some(sample_cv_percent),
                n_replicates: Some(scenario.n_replicates),
            };
            let summary = compute_constant_unbound_exposure_with_uncertainty(
                LINEAR_FU_TOTAL_AUC,
                LINEAR_FU_TOTAL_CMAX,
                &fu,
                None,
                None,
                0.05,
            )?;
            bias_sum += summary.unbound_auc - true_unbound_auc;
            if true_unbound_auc >= summary.unbound_auc_ci_lower
                && true_unbound_auc <= summary.unbound_auc_ci_upper
            {
                covered += 1;
            }
        }

        let nf = n_replications as f64;
        out.push(LinearFuScenarioAssessment {
            label: scenario.label.clone(),
            n_replications,
            auc_bias: bias_sum / nf,
            auc_ci_coverage_rate: covered as f64 / nf,
        });
    }

    Ok(out)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SaturableScenario {
    pub label: String,
    pub true_kd: f64,
    pub true_bmax: f64,
    pub kd_cv: f64,
    pub bmax_cv: f64,
    pub times: Vec<f64>,
    pub total_concentrations: Vec<f64>,
}

fn default_saturable_scenarios() -> Vec<SaturableScenario> {
    let times = vec![0.0, 1.0, 2.0, 4.0, 8.0, 12.0];
    let concs = vec![0.0, 55.0, 42.0, 24.0, 9.0, 2.5];
    vec![
        SaturableScenario {
            label: "moderate_kd_bmax_precision".into(),
            true_kd: 8.0,
            true_bmax: 40.0,
            kd_cv: 0.10,
            bmax_cv: 0.10,
            times: times.clone(),
            total_concentrations: concs.clone(),
        },
        SaturableScenario {
            label: "poor_kd_bmax_precision".into(),
            true_kd: 8.0,
            true_bmax: 40.0,
            kd_cv: 0.30,
            bmax_cv: 0.30,
            times,
            total_concentrations: concs,
        },
    ]
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SaturableScenarioAssessment {
    pub label: String,
    pub n_replications: usize,
    pub auc_bias: f64,
    pub auc_ci_coverage_rate: f64,
}

pub fn run_saturable_calibration(
    scenarios: &[SaturableScenario],
    n_replications: usize,
    seed: u64,
) -> Result<Vec<SaturableScenarioAssessment>, String> {
    if n_replications == 0 {
        return Err("n_replications must be at least 1".into());
    }
    let mut rng = Lcg::new(seed);
    let mut out = Vec::with_capacity(scenarios.len());

    for scenario in scenarios {
        let true_params = LangmuirBindingParameters {
            kd: scenario.true_kd,
            bmax: scenario.true_bmax,
        };
        let true_profile = compute_saturable_unbound_profile(
            &scenario.times,
            &scenario.total_concentrations,
            &true_params,
        )?;
        let true_auc = true_profile.unbound_auc_last;

        let mut covered = 0usize;
        let mut bias_sum = 0.0f64;

        for _ in 0..n_replications {
            // The analyst only has a noisy Kd/Bmax estimate from their own binding
            // assay characterization, not the true values.
            let kd_hat = scenario.true_kd * (scenario.kd_cv * rng.normal()).exp();
            let bmax_hat = scenario.true_bmax * (scenario.bmax_cv * rng.normal()).exp();
            let hat_params = LangmuirBindingParameters {
                kd: kd_hat,
                bmax: bmax_hat,
            };
            let hat_profile = compute_saturable_unbound_profile(
                &scenario.times,
                &scenario.total_concentrations,
                &hat_params,
            )?;
            let sens = crate::metabolite::gradients::evaluate_saturable_unbound_sensitivity(
                &scenario.times,
                &scenario.total_concentrations,
                &hat_params,
            )?;
            let uncertainty =
                crate::metabolite::gradients::propagate_saturable_unbound_uncertainty(
                    hat_profile.unbound_auc_last,
                    &sens,
                    kd_hat,
                    bmax_hat,
                    scenario.kd_cv * 100.0,
                    scenario.bmax_cv * 100.0,
                    0.05,
                )?;

            bias_sum += hat_profile.unbound_auc_last - true_auc;
            if true_auc >= uncertainty.auc_unbound_ci_lower
                && true_auc <= uncertainty.auc_unbound_ci_upper
            {
                covered += 1;
            }
        }

        let nf = n_replications as f64;
        out.push(SaturableScenarioAssessment {
            label: scenario.label.clone(),
            n_replications,
            auc_bias: bias_sum / nf,
            auc_ci_coverage_rate: covered as f64 / nf,
        });
    }

    Ok(out)
}

// ---------------------------------------------------------------------------------
// (3) Saturable-binding misspecification: naive constant-fu bias
// ---------------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MisspecificationScenarioAssessment {
    pub label: String,
    pub n_replications: usize,
    /// Mean percent bias in AUC_u when a naive representative constant fu is used in
    /// place of full saturable integration: `(naive - true) / true * 100`.
    pub mean_bias_pct: f64,
    pub min_bias_pct: f64,
    pub max_bias_pct: f64,
}

/// Simulates randomized one-compartment Bateman profiles under a fixed, meaningfully
/// saturating Langmuir binding relationship, and reports the bias incurred when unbound
/// exposure is instead approximated with [`compute_constant_unbound_exposure`] using a
/// single fu measured at the profile's peak (Cmax) concentration — a common real-world
/// simplification when only one "representative" fu measurement is available.
pub fn run_saturable_misspecification_assessment(
    n_replications: usize,
    seed: u64,
) -> Result<MisspecificationScenarioAssessment, String> {
    if n_replications == 0 {
        return Err("n_replications must be at least 1".into());
    }
    let kd = 10.0;
    let bmax = 50.0;
    let params = LangmuirBindingParameters { kd, bmax };
    let times: Vec<f64> = vec![0.0, 0.5, 1.0, 2.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0];

    let mut rng = Lcg::new(seed);
    let mut biases = Vec::with_capacity(n_replications);

    for _ in 0..n_replications {
        // Randomized one-compartment Bateman shape with peak concentration ranging
        // widely relative to Bmax (=50) so binding meaningfully saturates.
        let dose_amplitude = 60.0 * (0.4 * rng.normal()).exp();
        let ka = 1.0 * (0.2 * rng.normal()).exp();
        let ke = 0.2 * (0.2 * rng.normal()).exp();
        if (ka - ke).abs() < 1e-6 {
            continue;
        }
        let concs: Vec<f64> = times
            .iter()
            .map(|&t| {
                (dose_amplitude * ka / (ka - ke) * ((-ke * t).exp() - (-ka * t).exp())).max(0.0)
            })
            .collect();

        let true_profile = compute_saturable_unbound_profile(&times, &concs, &params)?;
        let total_cmax = concs.iter().cloned().fold(0.0f64, f64::max);
        if total_cmax <= 1e-9 || true_profile.unbound_auc_last <= 1e-9 {
            continue;
        }
        let total_auc: f64 = {
            let mut auc = 0.0;
            for i in 1..times.len() {
                let dt = times[i] - times[i - 1];
                auc += 0.5 * dt * (concs[i - 1] + concs[i]);
            }
            auc
        };

        let fu_at_cmax =
            crate::metabolite::unbound::solve_langmuir_unbound_concentration(total_cmax, kd, bmax)
                / total_cmax;
        let naive =
            compute_constant_unbound_exposure(total_auc, total_cmax, fu_at_cmax, None, None)?;

        let bias_pct = (naive.unbound_auc - true_profile.unbound_auc_last)
            / true_profile.unbound_auc_last
            * 100.0;
        biases.push(bias_pct);
    }

    if biases.is_empty() {
        return Err("no valid replications produced (all degenerate)".into());
    }

    let n = biases.len();
    let mean = biases.iter().sum::<f64>() / n as f64;
    let min = biases.iter().cloned().fold(f64::INFINITY, f64::min);
    let max = biases.iter().cloned().fold(f64::NEG_INFINITY, f64::max);

    Ok(MisspecificationScenarioAssessment {
        label: "cmax_representative_fu_vs_saturable_integration".into(),
        n_replications: n,
        mean_bias_pct: mean,
        min_bias_pct: min,
        max_bias_pct: max,
    })
}

// ---------------------------------------------------------------------------------
// Combined report and configuration
// ---------------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MetaboliteCalibrationConfig {
    pub seed: u64,
    pub n_replications: usize,
    pub mpr_scenarios: Vec<MprScenario>,
    pub linear_fu_scenarios: Vec<LinearFuScenario>,
    pub saturable_scenarios: Vec<SaturableScenario>,
}

impl Default for MetaboliteCalibrationConfig {
    fn default() -> Self {
        Self {
            seed: 20_260_829,
            n_replications: 500,
            mpr_scenarios: default_mpr_scenarios(),
            linear_fu_scenarios: default_linear_fu_scenarios(),
            saturable_scenarios: default_saturable_scenarios(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MetaboliteCalibrationReport {
    pub schema_version: &'static str,
    pub assumptions: Vec<String>,
    pub config: MetaboliteCalibrationConfig,
    pub mpr_scenarios: Vec<MprScenarioAssessment>,
    pub linear_fu_scenarios: Vec<LinearFuScenarioAssessment>,
    pub saturable_scenarios: Vec<SaturableScenarioAssessment>,
    pub saturable_misspecification: MisspecificationScenarioAssessment,
}

/// Runs all three sub-assessments and returns a single combined, schema-versioned
/// report. Deterministic given `config` (fixed-seed PRNG throughout).
pub fn run_metabolite_calibration(
    config: &MetaboliteCalibrationConfig,
) -> Result<MetaboliteCalibrationReport, String> {
    let mpr_scenarios =
        run_mpr_mist_calibration(&config.mpr_scenarios, config.n_replications, config.seed)?;
    let linear_fu_scenarios = run_linear_fu_calibration(
        &config.linear_fu_scenarios,
        config.n_replications,
        config.seed.wrapping_add(1),
    )?;
    let saturable_scenarios = run_saturable_calibration(
        &config.saturable_scenarios,
        config.n_replications,
        config.seed.wrapping_add(2),
    )?;
    let saturable_misspecification = run_saturable_misspecification_assessment(
        config.n_replications,
        config.seed.wrapping_add(3),
    )?;

    Ok(MetaboliteCalibrationReport {
        schema_version: SCHEMA_VERSION,
        assumptions: vec![
            "MPR/MIST calibration assumes equal parent/metabolite molecular weight (so the \
             molecular-weight-adjusted MPR reduces to the raw AUC ratio) and per-subject \
             lognormal noise around a known true population MPR; the MIST decision is \
             evaluated against arithmetic-mean estimated cohort-level steady-state AUCs, \
             representing what a real CSR would report as population exposure."
                .into(),
            "Linear-fu calibration holds total AUC/Cmax at known fixed constants and only \
             simulates fu measurement replicate noise, since compute_constant_unbound_exposure_with_uncertainty \
             propagates fu's uncertainty specifically, not total-exposure NCA uncertainty."
                .into(),
            "Saturable-binding calibration simulates noisy Kd/Bmax point estimates (as an \
             analyst would obtain from their own binding assay) around known true values, and \
             checks whether propagate_saturable_unbound_uncertainty's delta-method CI covers \
             the AUC_u computed from the true (not noisy) Kd/Bmax on the same concentration \
             profile."
                .into(),
            "The saturable-misspecification assessment is a bias demonstration, not a coverage \
             check: it quantifies how far a naive Cmax-representative constant-fu \
             approximation drifts from full saturable integration truth, across randomized \
             one-compartment Bateman profile shapes under one fixed, meaningfully saturating \
             Kd/Bmax."
                .into(),
        ],
        config: config.clone(),
        mpr_scenarios,
        linear_fu_scenarios,
        saturable_scenarios,
        saturable_misspecification,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny_config() -> MetaboliteCalibrationConfig {
        MetaboliteCalibrationConfig {
            seed: 20_260_829,
            n_replications: 50,
            mpr_scenarios: vec![MprScenario {
                label: "tiny".into(),
                cohort_size: 8,
                between_subject_cv: 0.20,
                true_mpr: 0.15,
            }],
            linear_fu_scenarios: vec![LinearFuScenario {
                label: "tiny".into(),
                true_fu: 0.05,
                true_cv: 0.10,
                n_replicates: 4,
            }],
            saturable_scenarios: vec![SaturableScenario {
                label: "tiny".into(),
                true_kd: 8.0,
                true_bmax: 40.0,
                kd_cv: 0.10,
                bmax_cv: 0.10,
                times: vec![0.0, 1.0, 2.0, 4.0, 8.0, 12.0],
                total_concentrations: vec![0.0, 55.0, 42.0, 24.0, 9.0, 2.5],
            }],
        }
    }

    #[test]
    fn calibration_report_is_reproducible() {
        let config = tiny_config();
        let first = run_metabolite_calibration(&config).unwrap();
        let second = run_metabolite_calibration(&config).unwrap();
        assert_eq!(
            serde_json::to_string(&first).unwrap(),
            serde_json::to_string(&second).unwrap()
        );
    }

    #[test]
    fn mist_decision_error_rate_is_low_for_clearly_separated_scenarios() {
        let scenarios = vec![
            MprScenario {
                label: "clearly_proportionate".into(),
                cohort_size: 30,
                between_subject_cv: 0.15,
                true_mpr: 0.02,
            },
            MprScenario {
                label: "clearly_disproportionate".into(),
                cohort_size: 30,
                between_subject_cv: 0.15,
                true_mpr: 0.50,
            },
        ];
        let assessments = run_mpr_mist_calibration(&scenarios, 200, 20260829).unwrap();
        for assessment in &assessments {
            assert!(
                assessment.mist_decision_error_rate < 0.10,
                "scenario {} had error rate {}",
                assessment.label,
                assessment.mist_decision_error_rate
            );
        }
    }
}
