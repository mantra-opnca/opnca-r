//! Deterministic Phase 8 simulation under assay left-censoring.
//!
//! The simulation generates independent monoexponential lognormal profiles, applies
//! fixed assay LLOQs, and compares the adjusted-R² OLS prescreen winner with the
//! OLS-prescreened/tiled censored-terminal fit. It reports estimation rate, bias,
//! RMSE, selection/convergence/failure diagnostics, and nominal 95% Wald coverage.
//! Wald intervals use the OLS covariance formula or a finite-difference observed
//! information matrix for the fitted censored likelihood; coverage is conditional on
//! a finite positive variance estimate and is not presented as exact small-sample
//! coverage.

use ndarray::Array2;
use opnca_likelihood::{
    fit_censored_terminal_candidates, normal_log_cdf, prescreen_terminal_candidates,
    CensoredTerminalConfig, LikelihoodError,
};
use opnca_types::{AxisLayout, BatchInput, BatchMetadata, ProfileId, Route, UnitSpecification};
use serde::{Deserialize, Serialize};

const LOG_SQRT_2_PI: f64 = 0.918_938_533_204_672_7;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CensoringSimulationConfig {
    pub replications: usize,
    pub seed: u64,
    pub n_time: usize,
    pub time_step: f64,
    pub intercept: f64,
    pub lambda_z: f64,
    pub residual_sigma: f64,
    pub lloq_levels: Vec<f64>,
    pub terminal: CensoringTerminalSettings,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct CensoringTerminalSettings {
    pub shortlist_size: usize,
    pub tile_size: usize,
    pub min_observed: usize,
    pub max_iterations: usize,
}

impl Default for CensoringSimulationConfig {
    fn default() -> Self {
        Self {
            replications: 256,
            seed: 20_260_824,
            n_time: 9,
            time_step: 2.0,
            intercept: 80.0_f64.ln(),
            lambda_z: 0.25,
            residual_sigma: 0.20,
            lloq_levels: vec![0.5, 1.5, 3.0, 6.0, 12.0],
            terminal: CensoringTerminalSettings {
                shortlist_size: 4,
                tile_size: 2,
                min_observed: 3,
                max_iterations: 100,
            },
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EstimatorAssessment {
    pub estimates: usize,
    pub estimation_rate: f64,
    pub bias: Option<f64>,
    pub rmse: Option<f64>,
    pub finite_wald_intervals: usize,
    /// Conditional on a finite, positive estimated variance.
    pub nominal_95_wald_coverage: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CensoringScenarioAssessment {
    pub lloq: f64,
    pub censored_fraction: f64,
    pub ols: EstimatorAssessment,
    pub censored_mle: EstimatorAssessment,
    pub selected_profiles: usize,
    pub selection_rate: f64,
    pub any_candidate_convergence_rate: f64,
    pub separation_rate: f64,
    pub boundary_limited_rate: f64,
    pub insufficient_information_rate: f64,
    pub mean_selected_points: Option<f64>,
    pub mean_selected_iterations: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CensoringSimulationReport {
    pub schema_version: &'static str,
    pub assumptions: Vec<String>,
    pub coverage_definition: String,
    pub complexity: String,
    pub config: CensoringSimulationConfig,
    pub scenarios: Vec<CensoringScenarioAssessment>,
}

#[derive(Clone, Copy)]
struct Estimate {
    value: f64,
    se: Option<f64>,
}

#[derive(Clone)]
struct Lcg {
    state: u64,
    spare_normal: Option<f64>,
}

impl Lcg {
    fn new(seed: u64) -> Self {
        Self {
            state: seed,
            spare_normal: None,
        }
    }

    fn uniform_open(&mut self) -> f64 {
        self.state = self
            .state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let mantissa = self.state >> 11;
        ((mantissa as f64) + 0.5) / ((1_u64 << 53) as f64)
    }

    fn normal(&mut self) -> f64 {
        if let Some(spare) = self.spare_normal.take() {
            return spare;
        }
        let radius = (-2.0 * self.uniform_open().ln()).sqrt();
        let angle = std::f64::consts::TAU * self.uniform_open();
        self.spare_normal = Some(radius * angle.sin());
        radius * angle.cos()
    }
}

fn simulate_latent(config: &CensoringSimulationConfig) -> Array2<f64> {
    let mut rng = Lcg::new(config.seed);
    Array2::from_shape_fn((config.replications, config.n_time), |(_, time)| {
        let actual_time = time as f64 * config.time_step;
        config.intercept - config.lambda_z * actual_time + config.residual_sigma * rng.normal()
    })
}

fn assay_batch(config: &CensoringSimulationConfig, latent: &Array2<f64>, lloq: f64) -> BatchInput {
    let shape = latent.dim();
    let log_lloq = lloq.ln();
    let blq = latent.mapv(|log_concentration| log_concentration < log_lloq);
    let observed = blq.mapv(|is_blq| !is_blq);
    let concentration = Array2::from_shape_fn(shape, |index| {
        if observed[index] {
            latent[index].exp()
        } else {
            0.0
        }
    });
    BatchInput {
        concentration,
        actual_time: Array2::from_shape_fn(shape, |(_, time)| time as f64 * config.time_step),
        nominal_time: None,
        structural: Array2::from_elem(shape, false),
        observed,
        blq,
        missing: Array2::from_elem(shape, false),
        excluded: Array2::from_elem(shape, false),
        lloq: Some(Array2::from_elem(shape, lloq)),
        layout: AxisLayout::DenseRectangular,
        metadata: BatchMetadata {
            profile_ids: (0..config.replications)
                .map(|profile| ProfileId(format!("SIM{profile:05}")))
                .collect(),
            dose: Array2::ones((config.replications, 1)),
            route: vec![Route::Extravascular; config.replications],
            infusion_duration: None,
            interval_bounds: None,
            urine: None,
            first_dose_profile_index: None,
            units: UnitSpecification {
                concentration: "arbitrary".into(),
                time: "h".into(),
                dose: "arbitrary".into(),
            },
        },
    }
}

fn ols_estimate(batch: &BatchInput, profile: usize, start: usize) -> Option<Estimate> {
    let mut x = Vec::new();
    let mut y = Vec::new();
    for time in start..batch.concentration.dim().1 {
        if batch.observed[[profile, time]]
            && !batch.structural[[profile, time]]
            && !batch.missing[[profile, time]]
            && !batch.excluded[[profile, time]]
        {
            x.push(batch.actual_time[[profile, time]]);
            y.push(batch.concentration[[profile, time]].ln());
        }
    }
    if x.len() < 3 {
        return None;
    }
    let n = x.len() as f64;
    let mean_x = x.iter().sum::<f64>() / n;
    let mean_y = y.iter().sum::<f64>() / n;
    let qxx = x.iter().map(|value| (value - mean_x).powi(2)).sum::<f64>();
    let qxy = x
        .iter()
        .zip(&y)
        .map(|(x, y)| (x - mean_x) * (y - mean_y))
        .sum::<f64>();
    if qxx <= 0.0 {
        return None;
    }
    let slope = qxy / qxx;
    let intercept = mean_y - slope * mean_x;
    let sse = x
        .iter()
        .zip(&y)
        .map(|(x, y)| (y - intercept - slope * x).powi(2))
        .sum::<f64>();
    let variance = sse / (n - 2.0) / qxx;
    Some(Estimate {
        value: -slope,
        se: (variance.is_finite() && variance > 0.0).then(|| variance.sqrt()),
    })
}

fn negative_log_likelihood(
    batch: &BatchInput,
    profile: usize,
    start: usize,
    theta: [f64; 3],
) -> f64 {
    let sigma = theta[2].exp();
    let mut value = 0.0;
    for time in start..batch.concentration.dim().1 {
        if batch.structural[[profile, time]]
            || batch.missing[[profile, time]]
            || batch.excluded[[profile, time]]
        {
            continue;
        }
        let mean = theta[0] + theta[1] * batch.actual_time[[profile, time]];
        if batch.observed[[profile, time]] && !batch.blq[[profile, time]] {
            let z = (batch.concentration[[profile, time]].ln() - mean) / sigma;
            value += theta[2] + 0.5 * z * z + LOG_SQRT_2_PI;
        } else if batch.blq[[profile, time]] {
            let limit = batch.lloq.as_ref().expect("simulation always has LLOQ")[[profile, time]];
            value -= normal_log_cdf((limit.ln() - mean) / sigma);
        }
    }
    value
}

fn invert_3x3(mut matrix: [[f64; 3]; 3]) -> Option<[[f64; 3]; 3]> {
    let mut inverse = [[0.0; 3]; 3];
    for (index, row) in inverse.iter_mut().enumerate() {
        row[index] = 1.0;
    }
    for pivot in 0..3 {
        let best = (pivot..3).max_by(|&left, &right| {
            matrix[left][pivot]
                .abs()
                .total_cmp(&matrix[right][pivot].abs())
        })?;
        if !matrix[best][pivot].is_finite() || matrix[best][pivot].abs() < 1e-12 {
            return None;
        }
        matrix.swap(pivot, best);
        inverse.swap(pivot, best);
        let scale = matrix[pivot][pivot];
        for column in 0..3 {
            matrix[pivot][column] /= scale;
            inverse[pivot][column] /= scale;
        }
        for row in 0..3 {
            if row == pivot {
                continue;
            }
            let factor = matrix[row][pivot];
            for column in 0..3 {
                matrix[row][column] -= factor * matrix[pivot][column];
                inverse[row][column] -= factor * inverse[pivot][column];
            }
        }
    }
    Some(inverse)
}

fn censored_slope_se(
    batch: &BatchInput,
    profile: usize,
    start: usize,
    theta: [f64; 3],
) -> Option<f64> {
    let step = [
        1e-4 * theta[0].abs().max(1.0),
        1e-5 * theta[1].abs().max(1.0),
        1e-4 * theta[2].abs().max(1.0),
    ];
    let center = negative_log_likelihood(batch, profile, start, theta);
    let mut hessian = [[0.0; 3]; 3];
    for dimension in 0..3 {
        let mut plus = theta;
        let mut minus = theta;
        plus[dimension] += step[dimension];
        minus[dimension] -= step[dimension];
        hessian[dimension][dimension] = (negative_log_likelihood(batch, profile, start, plus)
            - 2.0 * center
            + negative_log_likelihood(batch, profile, start, minus))
            / (step[dimension] * step[dimension]);
        for other in 0..dimension {
            let mut plus_plus = theta;
            let mut plus_minus = theta;
            let mut minus_plus = theta;
            let mut minus_minus = theta;
            plus_plus[dimension] += step[dimension];
            plus_plus[other] += step[other];
            plus_minus[dimension] += step[dimension];
            plus_minus[other] -= step[other];
            minus_plus[dimension] -= step[dimension];
            minus_plus[other] += step[other];
            minus_minus[dimension] -= step[dimension];
            minus_minus[other] -= step[other];
            let value = (negative_log_likelihood(batch, profile, start, plus_plus)
                - negative_log_likelihood(batch, profile, start, plus_minus)
                - negative_log_likelihood(batch, profile, start, minus_plus)
                + negative_log_likelihood(batch, profile, start, minus_minus))
                / (4.0 * step[dimension] * step[other]);
            hessian[dimension][other] = value;
            hessian[other][dimension] = value;
        }
    }
    let inverse = invert_3x3(hessian)?;
    let variance = inverse[1][1];
    (variance.is_finite() && variance > 0.0).then(|| variance.sqrt())
}

fn summarize(estimates: &[Estimate], truth: f64, replications: usize) -> EstimatorAssessment {
    let bias = (!estimates.is_empty()).then(|| {
        estimates
            .iter()
            .map(|estimate| estimate.value - truth)
            .sum::<f64>()
            / estimates.len() as f64
    });
    let rmse = (!estimates.is_empty()).then(|| {
        (estimates
            .iter()
            .map(|estimate| (estimate.value - truth).powi(2))
            .sum::<f64>()
            / estimates.len() as f64)
            .sqrt()
    });
    let finite_intervals: Vec<_> = estimates
        .iter()
        .filter_map(|estimate| estimate.se.map(|se| (estimate.value, se)))
        .collect();
    let covered = finite_intervals
        .iter()
        .filter(|(estimate, se)| (estimate - 1.96 * se..=estimate + 1.96 * se).contains(&truth))
        .count();
    EstimatorAssessment {
        estimates: estimates.len(),
        estimation_rate: estimates.len() as f64 / replications as f64,
        bias,
        rmse,
        finite_wald_intervals: finite_intervals.len(),
        nominal_95_wald_coverage: (!finite_intervals.is_empty())
            .then_some(covered as f64 / finite_intervals.len() as f64),
    }
}

/// Run the complete deterministic censoring assessment. Each assay level is fitted
/// as one whole profile batch; simulation generation and report gathering may loop,
/// but the production optimizer remains the same batched path used by CLI/R.
pub fn run_censoring_simulation(
    config: &CensoringSimulationConfig,
) -> Result<CensoringSimulationReport, LikelihoodError> {
    if config.replications == 0 || config.n_time < 4 || config.lloq_levels.is_empty() {
        return Err(LikelihoodError::InvalidOptimizerConfig(
            "simulation requires replications, at least four time points, and LLOQ levels",
        ));
    }
    let latent = simulate_latent(config);
    let defaults = CensoredTerminalConfig::default();
    let terminal = CensoredTerminalConfig {
        optimizer: opnca_likelihood::BoundedOptimizerConfig {
            max_iterations: config.terminal.max_iterations,
            ..defaults.optimizer
        },
        shortlist_size: config.terminal.shortlist_size,
        tile_size: config.terminal.tile_size,
        min_observed: config.terminal.min_observed,
        exclude_tmax: true,
        ..defaults
    };

    let mut scenarios = Vec::with_capacity(config.lloq_levels.len());
    for &lloq in &config.lloq_levels {
        if !lloq.is_finite() || lloq <= 0.0 {
            return Err(LikelihoodError::InvalidOptimizerConfig(
                "simulation LLOQ levels must be finite and positive",
            ));
        }
        let batch = assay_batch(config, &latent, lloq);
        let prescreen = prescreen_terminal_candidates(&batch, &terminal)?;
        let fit = fit_censored_terminal_candidates(&batch, &terminal)?;
        let censored_cells = batch.blq.iter().filter(|&&value| value).count();
        let total_cells = config.replications * config.n_time;
        let mut ols = Vec::new();
        let mut mle = Vec::new();
        let mut selected_points = 0_usize;
        let mut selected_iterations = 0_usize;
        let mut selected_profiles = 0_usize;
        let mut any_candidate_converged = 0_usize;
        let mut separated = 0_usize;
        let mut boundary_limited = 0_usize;
        let mut insufficient = 0_usize;

        for profile in 0..config.replications {
            let ols_start = prescreen.start_index[[profile, 0]];
            if ols_start >= 0 {
                if let Some(estimate) = ols_estimate(&batch, profile, ols_start as usize) {
                    ols.push(estimate);
                }
            }
            let valid_slots: Vec<_> = (0..terminal.shortlist_size)
                .filter(|&slot| fit.prescreen.start_index[[profile, slot]] >= 0)
                .collect();
            if valid_slots
                .iter()
                .any(|&slot| fit.diagnostics.converged[[profile, slot]])
            {
                any_candidate_converged += 1;
            }
            if valid_slots
                .iter()
                .any(|&slot| fit.diagnostics.separation[[profile, slot]])
            {
                separated += 1;
            }
            if valid_slots
                .iter()
                .any(|&slot| fit.diagnostics.boundary_limited[[profile, slot]])
            {
                boundary_limited += 1;
            }
            if valid_slots.is_empty()
                || valid_slots.iter().all(|&slot| {
                    fit.diagnostics.insufficient_quantifiable_information[[profile, slot]]
                })
            {
                insufficient += 1;
            }

            let selected = fit.selected_slot[[profile, 0]];
            if selected >= 0 {
                let slot = selected as usize;
                let start = fit.selected_start_index[[profile, 0]] as usize;
                let theta = [
                    fit.intercept[[profile, slot]],
                    fit.slope[[profile, slot]],
                    fit.sigma[[profile, slot]].ln(),
                ];
                mle.push(Estimate {
                    value: -theta[1],
                    se: censored_slope_se(&batch, profile, start, theta),
                });
                selected_profiles += 1;
                selected_points +=
                    fit.observed_count[[profile, slot]] + fit.blq_count[[profile, slot]];
                selected_iterations += fit.diagnostics.iterations[[profile, slot]];
            }
        }

        scenarios.push(CensoringScenarioAssessment {
            lloq,
            censored_fraction: censored_cells as f64 / total_cells as f64,
            ols: summarize(&ols, config.lambda_z, config.replications),
            censored_mle: summarize(&mle, config.lambda_z, config.replications),
            selected_profiles,
            selection_rate: selected_profiles as f64 / config.replications as f64,
            any_candidate_convergence_rate: any_candidate_converged as f64
                / config.replications as f64,
            separation_rate: separated as f64 / config.replications as f64,
            boundary_limited_rate: boundary_limited as f64 / config.replications as f64,
            insufficient_information_rate: insufficient as f64 / config.replications as f64,
            mean_selected_points: (selected_profiles > 0)
                .then_some(selected_points as f64 / selected_profiles as f64),
            mean_selected_iterations: (selected_profiles > 0)
                .then_some(selected_iterations as f64 / selected_profiles as f64),
        });
    }

    Ok(CensoringSimulationReport {
        schema_version: "opnca-censoring-simulation/v1",
        assumptions: vec![
            "monoexponential terminal decline is correctly specified".into(),
            "log-concentration residuals are independent homoscedastic normal draws".into(),
            "BLQ is deterministic left-censoring at a fixed known assay LLOQ".into(),
            "there is no non-assay missingness, covariance, or model misspecification".into(),
            "OLS and censored fitting both use the configured bounded OLS shortlist".into(),
        ],
        coverage_definition: "nominal 95% Wald coverage conditional on a finite positive variance estimate; censored-MLE variance is the inverse finite-difference observed information for (intercept, slope, log sigma) on the selected suffix"
            .into(),
        complexity: "for each LLOQ scenario: O(NT) centered OLS scan, O(NTK) bounded top-K retention when K varies, and O(NKTI) tiled censored fitting; simulation replication is the profile batch axis"
            .into(),
        config: config.clone(),
        scenarios,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn assay_censoring_assessment_is_reproducible_and_increasing() {
        let config = CensoringSimulationConfig {
            replications: 48,
            lloq_levels: vec![0.5, 3.0, 12.0],
            ..CensoringSimulationConfig::default()
        };
        let first = run_censoring_simulation(&config).unwrap();
        let second = run_censoring_simulation(&config).unwrap();
        assert_eq!(
            serde_json::to_string(&first).unwrap(),
            serde_json::to_string(&second).unwrap()
        );
        assert_eq!(first.scenarios.len(), 3);
        assert!(first
            .scenarios
            .windows(2)
            .all(|window| { window[0].censored_fraction < window[1].censored_fraction }));
        for scenario in &first.scenarios {
            assert!((0.0..=1.0).contains(&scenario.selection_rate));
            assert!((0.0..=1.0).contains(&scenario.ols.estimation_rate));
            assert!((0.0..=1.0).contains(&scenario.censored_mle.estimation_rate));
            assert!(scenario.ols.bias.is_some());
            assert!(scenario.censored_mle.bias.is_some());
        }
    }
}
