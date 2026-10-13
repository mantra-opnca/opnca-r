//! Deterministic Phase 9 robustness assessment for occasion-lognormal imputation.

use ndarray::Array2;
use opnca_backend_ndarray::NdarrayBackend;
use opnca_likelihood::{
    build_imputation_tile, fit_occasion_imputation_model, MultipleImputationConfig,
};
use opnca_policy::{
    BlqPolicy, BlqSubstitution, IntegrationMethod, IntegrationPolicy, MissingnessPolicy,
};
use opnca_tensor_engine::TensorEngine;
use opnca_types::{AxisLayout, BatchInput, BatchMetadata, ProfileId, Route, UnitSpecification};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct ImputationAssessmentConfig {
    pub profiles: usize,
    pub imputation_replicates: usize,
    pub seed: u64,
}

impl Default for ImputationAssessmentConfig {
    fn default() -> Self {
        Self {
            profiles: 256,
            imputation_replicates: 32,
            seed: 20_260_824,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SensitivityAssessment {
    pub shift_log: f64,
    pub estimate_rate: f64,
    pub bias: f64,
    pub rmse: f64,
    /// Coverage of `mean +/- 1.96 * sqrt((1 + 1/R) B)`. This deliberately excludes
    /// complete-data variance and is not described as Rubin or calibrated coverage.
    pub between_dispersion_conditional_coverage: f64,
    pub mean_between_imputation_sd: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct MechanismAssessment {
    pub mechanism: String,
    pub data_model: String,
    pub missingness_model: String,
    pub missing_rate: f64,
    pub observed_only_estimate_rate: f64,
    pub observed_only_bias: f64,
    pub observed_only_rmse: f64,
    pub imputation_model_converged: bool,
    pub boundary_limited_occasion_rate: f64,
    pub sensitivity: Vec<SensitivityAssessment>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ImputationAssessmentReport {
    pub phase: u8,
    pub seed: u64,
    pub profiles: usize,
    pub time_points: usize,
    pub imputation_replicates: usize,
    pub replicate_tile_size: usize,
    pub sensitivity_shifts_log: Vec<f64>,
    pub metric: String,
    pub integration: String,
    pub uncertainty_note: String,
    pub mechanisms: Vec<MechanismAssessment>,
}

#[derive(Clone, Copy)]
enum Mechanism {
    GaussianMar,
    HeavyTailMar,
    GaussianMnarLow,
}

struct Lcg {
    state: u64,
    spare: Option<f64>,
}

impl Lcg {
    fn new(seed: u64) -> Self {
        Self {
            state: seed,
            spare: None,
        }
    }

    fn uniform(&mut self) -> f64 {
        self.state = self
            .state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (((self.state >> 11) as f64) + 0.5) / 9_007_199_254_740_992.0
    }

    fn normal(&mut self) -> f64 {
        if let Some(value) = self.spare.take() {
            return value;
        }
        let radius = (-2.0 * self.uniform().ln()).sqrt();
        let angle = std::f64::consts::TAU * self.uniform();
        self.spare = Some(radius * angle.sin());
        radius * angle.cos()
    }
}

fn integrate_linear(time: &[f64], concentration: &[f64]) -> f64 {
    time.windows(2)
        .zip(concentration.windows(2))
        .map(|(t, c)| 0.5 * (t[1] - t[0]) * (c[0] + c[1]))
        .sum()
}

fn simulation_batch(
    mechanism: Mechanism,
    profiles: usize,
    seed: u64,
) -> (BatchInput, Vec<f64>, f64) {
    let n_time = 9;
    let mut rng = Lcg::new(seed);
    let mut concentration = Array2::zeros((profiles, n_time));
    let mut actual_time = Array2::zeros((profiles, n_time));
    let nominal_time = Array2::from_shape_fn((profiles, n_time), |(_, time)| 2.0 * time as f64);
    let mut observed = Array2::from_elem((profiles, n_time), true);
    let mut missing = Array2::from_elem((profiles, n_time), false);
    let mut truth = vec![0.0; profiles];
    let mut missing_count = 0;

    for profile in 0..profiles {
        let random_intercept = 0.18 * rng.normal();
        let mut full = vec![0.0; n_time];
        let mut times = vec![0.0; n_time];
        for time in 0..n_time {
            let t = 2.0 * time as f64;
            let base_residual = 0.16 * rng.normal();
            let residual = match mechanism {
                Mechanism::HeavyTailMar if rng.uniform() < 0.10 => 4.0 * base_residual,
                _ => base_residual,
            };
            let log_concentration = 80.0_f64.ln() + random_intercept - 0.25 * t + residual;
            let value = log_concentration.exp();
            full[time] = value;
            times[time] = t;
            actual_time[[profile, time]] = t;
            concentration[[profile, time]] = value;

            // Endpoints stay observed so observed-only AUC remains defined. The MNAR
            // mechanism preferentially hides below-occasion-mean concentrations.
            let probability = if time == 0 || time + 1 == n_time {
                0.0
            } else {
                match mechanism {
                    Mechanism::GaussianMar | Mechanism::HeavyTailMar => 0.25,
                    Mechanism::GaussianMnarLow => {
                        let centered = log_concentration - (80.0_f64.ln() - 0.25 * t);
                        0.08 + 0.62 / (1.0 + (4.0 * centered).exp())
                    }
                }
            };
            if rng.uniform() < probability {
                concentration[[profile, time]] = 0.0;
                observed[[profile, time]] = false;
                missing[[profile, time]] = true;
                missing_count += 1;
            }
        }
        truth[profile] = integrate_linear(&times, &full);
    }

    let batch = BatchInput {
        concentration,
        actual_time,
        nominal_time: Some(nominal_time),
        structural: Array2::from_elem((profiles, n_time), false),
        observed,
        blq: Array2::from_elem((profiles, n_time), false),
        missing,
        excluded: Array2::from_elem((profiles, n_time), false),
        lloq: None,
        layout: AxisLayout::DenseRectangular,
        metadata: BatchMetadata {
            profile_ids: (0..profiles)
                .map(|profile| ProfileId(format!("SIM{profile:04}")))
                .collect(),
            dose: Array2::from_elem((profiles, 1), 100.0),
            route: vec![Route::Extravascular; profiles],
            infusion_duration: None,
            interval_bounds: None,
            urine: None,
            first_dose_profile_index: None,
            units: UnitSpecification {
                concentration: "ng/mL".into(),
                time: "h".into(),
                dose: "mg".into(),
            },
        },
    };
    (
        batch,
        truth,
        missing_count as f64 / (profiles * n_time) as f64,
    )
}

fn summarize(estimates: &[Option<f64>], truth: &[f64]) -> (f64, f64, f64) {
    let errors: Vec<f64> = estimates
        .iter()
        .zip(truth)
        .filter_map(|(estimate, truth)| estimate.map(|estimate| estimate - truth))
        .collect();
    if errors.is_empty() {
        return (0.0, f64::NAN, f64::NAN);
    }
    let bias = errors.iter().sum::<f64>() / errors.len() as f64;
    let rmse = (errors.iter().map(|error| error * error).sum::<f64>() / errors.len() as f64).sqrt();
    (errors.len() as f64 / truth.len() as f64, bias, rmse)
}

fn assess_mechanism(
    mechanism: Mechanism,
    config: ImputationAssessmentConfig,
    mechanism_seed: u64,
) -> Result<MechanismAssessment, String> {
    let (batch, truth, missing_rate) = simulation_batch(mechanism, config.profiles, mechanism_seed);
    let engine = TensorEngine::new(NdarrayBackend);
    let integration = IntegrationPolicy {
        method: IntegrationMethod::Linear,
        bridge_missing: true,
        actual_time_required: true,
        aumc_linear_rule: opnca_policy::AumcLinearRule::default(),
        iv_bolus_c0: opnca_policy::IvBolusC0Policy::default(),
    };
    let prepared = engine.apply_conventional_policies(
        &batch,
        &BlqPolicy {
            predose: BlqSubstitution::Zero,
            postdose: BlqSubstitution::Exclude,
            terminal: BlqSubstitution::Exclude,
        },
        MissingnessPolicy::ExcludeAndBridge,
    )?;
    let observed = engine
        .compute_exposure_metrics(&prepared.batch, &integration)
        .map_err(|error| error.to_string())?;
    let observed_estimates: Vec<Option<f64>> = (0..config.profiles)
        .map(|profile| {
            let value = observed.auc_last_linear[[profile, 0]];
            value.is_finite().then_some(value)
        })
        .collect();
    let (observed_rate, observed_bias, observed_rmse) = summarize(&observed_estimates, &truth);

    let imputation_config = MultipleImputationConfig {
        replicates: config.imputation_replicates,
        seed: mechanism_seed ^ 0x517c_c1b7_2722_0a95,
        replicate_tile_size: config.imputation_replicates.min(8),
        sensitivity_shifts: vec![-0.5, 0.0, 0.5],
        ..MultipleImputationConfig::default()
    };
    let model = fit_occasion_imputation_model(&batch, &imputation_config)
        .map_err(|error| error.to_string())?;
    let n_sensitivity = imputation_config.sensitivity_shifts.len();
    let mut count = vec![vec![0usize; config.profiles]; n_sensitivity];
    let mut mean = vec![vec![0.0; config.profiles]; n_sensitivity];
    let mut m2 = vec![vec![0.0; config.profiles]; n_sensitivity];
    for start in (0..imputation_config.replicates).step_by(imputation_config.replicate_tile_size) {
        let end = (start + imputation_config.replicate_tile_size).min(imputation_config.replicates);
        let tile = build_imputation_tile(&batch, &model, &imputation_config, start..end)
            .map_err(|error| error.to_string())?;
        let exposure = engine
            .compute_exposure_metrics(&tile.batch, &integration)
            .map_err(|error| error.to_string())?;
        for sensitivity in 0..n_sensitivity {
            for replicate in 0..tile.replicate_count {
                for profile in 0..config.profiles {
                    let value =
                        exposure.auc_last_linear[[tile.lane(profile, sensitivity, replicate), 0]];
                    if !value.is_finite() {
                        continue;
                    }
                    count[sensitivity][profile] += 1;
                    let n = count[sensitivity][profile] as f64;
                    let delta = value - mean[sensitivity][profile];
                    mean[sensitivity][profile] += delta / n;
                    m2[sensitivity][profile] += delta * (value - mean[sensitivity][profile]);
                }
            }
        }
    }

    let mut sensitivity = Vec::with_capacity(n_sensitivity);
    for scenario in 0..n_sensitivity {
        let estimates: Vec<Option<f64>> = (0..config.profiles)
            .map(|profile| (count[scenario][profile] >= 2).then_some(mean[scenario][profile]))
            .collect();
        let (estimate_rate, bias, rmse) = summarize(&estimates, &truth);
        let mut covered = 0usize;
        let mut eligible = 0usize;
        let mut sd_sum = 0.0;
        for profile in 0..config.profiles {
            let n = count[scenario][profile];
            if n < 2 {
                continue;
            }
            let between = m2[scenario][profile] / (n - 1) as f64;
            let sd = between.sqrt();
            let half_width = 1.96 * ((1.0 + 1.0 / n as f64) * between).sqrt();
            eligible += 1;
            sd_sum += sd;
            if (mean[scenario][profile] - half_width..=mean[scenario][profile] + half_width)
                .contains(&truth[profile])
            {
                covered += 1;
            }
        }
        sensitivity.push(SensitivityAssessment {
            shift_log: imputation_config.sensitivity_shifts[scenario],
            estimate_rate,
            bias,
            rmse,
            between_dispersion_conditional_coverage: if eligible > 0 {
                covered as f64 / eligible as f64
            } else {
                f64::NAN
            },
            mean_between_imputation_sd: if eligible > 0 {
                sd_sum / eligible as f64
            } else {
                f64::NAN
            },
        });
    }

    let required = model
        .required_occasion
        .iter()
        .enumerate()
        .filter(|(_, required)| **required)
        .map(|(time, _)| time)
        .collect::<Vec<_>>();
    let boundary_rate = required
        .iter()
        .filter(|&&time| model.fit.diagnostics.boundary_limited[[0, time]])
        .count() as f64
        / required.len() as f64;
    let converged = required
        .iter()
        .all(|&time| model.fit.diagnostics.converged[[0, time]]);
    let (name, data_model, missingness_model) = match mechanism {
        Mechanism::GaussianMar => (
            "gaussian_mar",
            "occasion-lognormal marginal model with Gaussian profile and residual effects",
            "25% outcome-independent interior-occasion missingness",
        ),
        Mechanism::HeavyTailMar => (
            "heavy_tail_mar",
            "10% four-scale Gaussian contamination on the log-concentration residual",
            "25% outcome-independent interior-occasion missingness",
        ),
        Mechanism::GaussianMnarLow => (
            "gaussian_mnar_low",
            "occasion-lognormal marginal model with Gaussian profile and residual effects",
            "outcome-dependent missingness preferentially hiding low log concentrations",
        ),
    };
    Ok(MechanismAssessment {
        mechanism: name.into(),
        data_model: data_model.into(),
        missingness_model: missingness_model.into(),
        missing_rate,
        observed_only_estimate_rate: observed_rate,
        observed_only_bias: observed_bias,
        observed_only_rmse: observed_rmse,
        imputation_model_converged: converged,
        boundary_limited_occasion_rate: boundary_rate,
        sensitivity,
    })
}

pub fn run_imputation_assessment(
    config: ImputationAssessmentConfig,
) -> Result<ImputationAssessmentReport, String> {
    if config.profiles < 8 || config.imputation_replicates < 2 {
        return Err("imputation assessment requires at least 8 profiles and 2 imputations".into());
    }
    let mechanisms = [
        Mechanism::GaussianMar,
        Mechanism::HeavyTailMar,
        Mechanism::GaussianMnarLow,
    ]
    .into_iter()
    .enumerate()
    .map(|(index, mechanism)| {
        assess_mechanism(
            mechanism,
            config,
            config.seed ^ (index as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15),
        )
    })
    .collect::<Result<Vec<_>, _>>()?;
    Ok(ImputationAssessmentReport {
        phase: 9,
        seed: config.seed,
        profiles: config.profiles,
        time_points: 9,
        imputation_replicates: config.imputation_replicates,
        replicate_tile_size: config.imputation_replicates.min(8),
        sensitivity_shifts_log: vec![-0.5, 0.0, 0.5],
        metric: "individual linear AUC_last".into(),
        integration: "actual-time linear trapezoids".into(),
        uncertainty_note: "Coverage uses between-imputation dispersion only because no complete-data within-imputation variance is available; it is a sensitivity diagnostic, not full Rubin or calibrated inferential coverage.".into(),
        mechanisms,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn assessment_is_exactly_reproducible() {
        let config = ImputationAssessmentConfig {
            profiles: 32,
            imputation_replicates: 6,
            seed: 1234,
        };
        assert_eq!(
            run_imputation_assessment(config).unwrap(),
            run_imputation_assessment(config).unwrap()
        );
    }
}
