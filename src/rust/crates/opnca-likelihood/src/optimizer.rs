//! Bounded whole-batch optimization for censored normal models.
//!
//! The optimizer is a projected batched BFGS method. Optimization iterations and
//! backtracking stages are global control-flow axes; every objective/score evaluation
//! scans a complete profile/candidate or occasion batch. Individual lanes carry
//! convergence masks, so a converged lane remains fixed while the rest of the batch
//! continues. This is the bounded batched optimization permitted by spec §8.4, not a
//! dispatcher that invokes one optimizer per profile.

use ndarray::Array2;
use opnca_types::BatchInput;

use crate::{
    active_blq, active_observed, normal_inverse_mills_ratio, validate_batch_shapes,
    CensoredLikelihoodBatch, LikelihoodError, LocalModelParameters, OccasionModelParameters,
    LOG_SQRT_2_PI,
};

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ParameterBounds {
    pub lower: f64,
    pub upper: f64,
}

impl ParameterBounds {
    fn valid(self) -> bool {
        self.lower.is_finite() && self.upper.is_finite() && self.lower < self.upper
    }

    fn clamp(self, value: f64) -> f64 {
        value.clamp(self.lower, self.upper)
    }
}

/// Numerical policy for the projected batched BFGS optimizer.
///
/// `sigma_bounds` are on the standard-deviation scale. Internally sigma is optimized
/// as `log(sigma)`, which enforces positivity before the explicit bounds are applied.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoundedOptimizerConfig {
    pub max_iterations: usize,
    pub max_backtracking_steps: usize,
    pub gradient_tolerance: f64,
    pub parameter_tolerance: f64,
    pub objective_tolerance: f64,
    pub armijo_constant: f64,
    pub minimum_step: f64,
    pub intercept_or_mean_bounds: ParameterBounds,
    pub slope_bounds: ParameterBounds,
    pub sigma_bounds: ParameterBounds,
}

impl Default for BoundedOptimizerConfig {
    fn default() -> Self {
        Self {
            max_iterations: 100,
            max_backtracking_steps: 24,
            gradient_tolerance: 1e-4,
            parameter_tolerance: 1e-9,
            objective_tolerance: 1e-10,
            armijo_constant: 1e-4,
            minimum_step: 2f64.powi(-24),
            intercept_or_mean_bounds: ParameterBounds {
                lower: -750.0,
                upper: 750.0,
            },
            slope_bounds: ParameterBounds {
                lower: -1_000.0,
                upper: 1_000.0,
            },
            sigma_bounds: ParameterBounds {
                lower: 1e-6,
                upper: 100.0,
            },
        }
    }
}

impl BoundedOptimizerConfig {
    fn validate(&self) -> Result<(), LikelihoodError> {
        if self.max_iterations == 0 || self.max_backtracking_steps == 0 {
            return Err(LikelihoodError::InvalidOptimizerConfig(
                "iteration limits must be positive",
            ));
        }
        if !self.gradient_tolerance.is_finite()
            || self.gradient_tolerance <= 0.0
            || !self.parameter_tolerance.is_finite()
            || self.parameter_tolerance <= 0.0
            || !self.objective_tolerance.is_finite()
            || self.objective_tolerance <= 0.0
            || !self.minimum_step.is_finite()
            || self.minimum_step <= 0.0
            || !self.armijo_constant.is_finite()
            || !(0.0..0.5).contains(&self.armijo_constant)
        {
            return Err(LikelihoodError::InvalidOptimizerConfig(
                "tolerances and line-search constants are invalid",
            ));
        }
        if !self.intercept_or_mean_bounds.valid()
            || !self.slope_bounds.valid()
            || !self.sigma_bounds.valid()
            || self.sigma_bounds.lower <= 0.0
        {
            return Err(LikelihoodError::InvalidOptimizerConfig(
                "parameter bounds must be finite, ordered, and sigma-positive",
            ));
        }
        Ok(())
    }
}

/// Per-lane optimizer state and diagnostic masks. A boundary-limited solution is not
/// automatically called separation. `separation` requires censoring plus an outward
/// score that is stopped by a parameter bound; `insufficient_quantifiable_information`
/// is reported separately and never treated as convergence.
#[derive(Debug, Clone)]
pub struct ConvergenceDiagnosticsBatch {
    pub converged: Array2<bool>,
    pub iterations: Array2<usize>,
    pub projected_gradient_norm: Array2<f64>,
    pub boundary_limited: Array2<bool>,
    pub separation: Array2<bool>,
    pub insufficient_quantifiable_information: Array2<bool>,
    pub finite: Array2<bool>,
}

#[derive(Debug, Clone)]
pub struct LocalCensoredFitBatch {
    pub parameters: LocalModelParameters,
    pub likelihood: CensoredLikelihoodBatch,
    pub diagnostics: ConvergenceDiagnosticsBatch,
}

#[derive(Debug, Clone)]
pub struct OccasionCensoredFitBatch {
    pub parameters: OccasionModelParameters,
    pub likelihood: CensoredLikelihoodBatch,
    pub diagnostics: ConvergenceDiagnosticsBatch,
}

#[derive(Clone)]
struct LaneEvaluation<const D: usize> {
    objective: Vec<f64>,
    gradient: Vec<[f64; D]>,
    observed_count: Vec<usize>,
    blq_count: Vec<usize>,
    identifiable: Vec<bool>,
}

pub(crate) struct LocalLaneFit {
    pub theta: Vec<[f64; 3]>,
    pub objective: Vec<f64>,
    pub observed_count: Vec<usize>,
    pub blq_count: Vec<usize>,
    pub identifiable: Vec<bool>,
    pub converged: Vec<bool>,
    pub iterations: Vec<usize>,
    pub projected_gradient_norm: Vec<f64>,
    pub boundary_limited: Vec<bool>,
    pub separation: Vec<bool>,
    pub finite: Vec<bool>,
}

fn bounds<const D: usize>(config: &BoundedOptimizerConfig) -> [(f64, f64); D] {
    let mut output = [(0.0, 0.0); D];
    output[0] = (
        config.intercept_or_mean_bounds.lower,
        config.intercept_or_mean_bounds.upper,
    );
    if D == 3 {
        output[1] = (config.slope_bounds.lower, config.slope_bounds.upper);
        output[2] = (
            config.sigma_bounds.lower.ln(),
            config.sigma_bounds.upper.ln(),
        );
    } else {
        output[1] = (
            config.sigma_bounds.lower.ln(),
            config.sigma_bounds.upper.ln(),
        );
    }
    output
}

fn projected_gradient<const D: usize>(
    theta: &[f64; D],
    gradient: &[f64; D],
    parameter_bounds: &[(f64, f64); D],
) -> ([f64; D], f64) {
    let mut projected = [0.0; D];
    let mut norm_squared = 0.0;
    for d in 0..D {
        let scale = theta[d].abs().max(1.0);
        let at_lower = theta[d] <= parameter_bounds[d].0 + 1e-12 * scale;
        let at_upper = theta[d] >= parameter_bounds[d].1 - 1e-12 * scale;
        projected[d] = if (at_lower && gradient[d] < 0.0) || (at_upper && gradient[d] > 0.0) {
            0.0
        } else {
            gradient[d]
        };
        norm_squared += projected[d] * projected[d];
    }
    (projected, norm_squared.sqrt())
}

fn identity<const D: usize>() -> [[f64; D]; D] {
    let mut matrix = [[0.0; D]; D];
    for (d, row) in matrix.iter_mut().enumerate() {
        row[d] = 1.0;
    }
    matrix
}

struct OptimizationResult<const D: usize> {
    theta: Vec<[f64; D]>,
    evaluation: LaneEvaluation<D>,
    converged: Vec<bool>,
    iterations: Vec<usize>,
    projected_gradient_norm: Vec<f64>,
    boundary_limited: Vec<bool>,
    separation: Vec<bool>,
}

fn optimize<const D: usize, F>(
    mut theta: Vec<[f64; D]>,
    config: &BoundedOptimizerConfig,
    mut evaluate: F,
) -> Result<OptimizationResult<D>, LikelihoodError>
where
    F: FnMut(&[[f64; D]]) -> Result<LaneEvaluation<D>, LikelihoodError>,
{
    config.validate()?;
    let parameter_bounds = bounds::<D>(config);
    for lane in &mut theta {
        for d in 0..D {
            lane[d] = lane[d].clamp(parameter_bounds[d].0, parameter_bounds[d].1);
        }
    }
    let lane_count = theta.len();
    let mut evaluation = evaluate(&theta)?;
    let mut inverse_hessian = vec![identity::<D>(); lane_count];
    let mut converged = vec![false; lane_count];
    let mut iterations = vec![0; lane_count];
    let mut last_parameter_change = vec![f64::INFINITY; lane_count];
    let mut last_objective_change = vec![f64::INFINITY; lane_count];

    for iteration in 0..config.max_iterations {
        let mut directions = vec![[0.0; D]; lane_count];
        let mut active = vec![false; lane_count];
        for lane in 0..lane_count {
            if !evaluation.identifiable[lane]
                || !evaluation.objective[lane].is_finite()
                || evaluation.gradient[lane]
                    .iter()
                    .any(|value| !value.is_finite())
            {
                continue;
            }
            let (projected, gradient_norm) =
                projected_gradient(&theta[lane], &evaluation.gradient[lane], &parameter_bounds);
            if gradient_norm <= config.gradient_tolerance
                || (last_parameter_change[lane] <= config.parameter_tolerance
                    && last_objective_change[lane] <= config.objective_tolerance)
            {
                converged[lane] = true;
                continue;
            }
            for row in 0..D {
                directions[lane][row] = (0..D)
                    .map(|column| inverse_hessian[lane][row][column] * projected[column])
                    .sum();
            }
            let ascent: f64 = directions[lane]
                .iter()
                .zip(projected.iter())
                .map(|(direction, gradient)| direction * gradient)
                .sum();
            if !ascent.is_finite() || ascent <= 0.0 {
                directions[lane] = projected;
                inverse_hessian[lane] = identity();
            }
            active[lane] = true;
            iterations[lane] = iteration + 1;
        }
        if !active.iter().any(|&value| value) {
            break;
        }

        let old_theta = theta.clone();
        let old_evaluation = evaluation.clone();
        let mut step = vec![1.0; lane_count];
        let mut accepted = vec![false; lane_count];
        let mut trial = theta.clone();
        for _ in 0..config.max_backtracking_steps {
            for lane in 0..lane_count {
                if !active[lane] || accepted[lane] {
                    trial[lane] = theta[lane];
                    continue;
                }
                for d in 0..D {
                    trial[lane][d] = (old_theta[lane][d] + step[lane] * directions[lane][d])
                        .clamp(parameter_bounds[d].0, parameter_bounds[d].1);
                }
            }
            let trial_evaluation = evaluate(&trial)?;
            for lane in 0..lane_count {
                if !active[lane] || accepted[lane] {
                    continue;
                }
                let displacement: [f64; D] =
                    std::array::from_fn(|d| trial[lane][d] - old_theta[lane][d]);
                let directional_gain: f64 = old_evaluation.gradient[lane]
                    .iter()
                    .zip(displacement.iter())
                    .map(|(gradient, change)| gradient * change)
                    .sum();
                if trial_evaluation.objective[lane].is_finite()
                    && trial_evaluation.objective[lane]
                        >= old_evaluation.objective[lane]
                            + config.armijo_constant * directional_gain
                {
                    accepted[lane] = true;
                    theta[lane] = trial[lane];
                } else {
                    step[lane] *= 0.5;
                    if step[lane] < config.minimum_step {
                        active[lane] = false;
                    }
                }
            }
            if (0..lane_count).all(|lane| !active[lane] || accepted[lane]) {
                break;
            }
        }
        evaluation = evaluate(&theta)?;

        for lane in 0..lane_count {
            if !accepted[lane] {
                // A failed line search is stalling, not convergence. Leave both
                // changes infinite so only a genuine projected-gradient condition
                // can subsequently mark this lane converged.
                last_parameter_change[lane] = f64::INFINITY;
                last_objective_change[lane] = f64::INFINITY;
                continue;
            }
            let s: [f64; D] = std::array::from_fn(|d| theta[lane][d] - old_theta[lane][d]);
            // Standard BFGS is written for minimization. For maximizing log likelihood,
            // y is the change in the gradient of -ell: old_score - new_score.
            let y: [f64; D] = std::array::from_fn(|d| {
                old_evaluation.gradient[lane][d] - evaluation.gradient[lane][d]
            });
            let ys: f64 = y.iter().zip(s.iter()).map(|(a, b)| a * b).sum();
            let parameter_change = s.iter().fold(0.0_f64, |value, x| value.max(x.abs()));
            last_parameter_change[lane] = parameter_change;
            last_objective_change[lane] =
                (evaluation.objective[lane] - old_evaluation.objective[lane]).abs();
            if ys > 1e-12 * parameter_change.max(1.0) {
                let rho = 1.0 / ys;
                let h = inverse_hessian[lane];
                let mut left = identity::<D>();
                let mut right = identity::<D>();
                for row in 0..D {
                    for column in 0..D {
                        left[row][column] -= rho * s[row] * y[column];
                        right[row][column] -= rho * y[row] * s[column];
                    }
                }
                let mut temporary = [[0.0; D]; D];
                let mut updated = [[0.0; D]; D];
                for row in 0..D {
                    for column in 0..D {
                        temporary[row][column] = (0..D).map(|k| left[row][k] * h[k][column]).sum();
                        updated[row][column] = (0..D)
                            .map(|k| temporary[row][k] * right[k][column])
                            .sum::<f64>()
                            + rho * s[row] * s[column];
                    }
                }
                inverse_hessian[lane] = updated;
            } else {
                inverse_hessian[lane] = identity();
            }
        }
    }

    let mut projected_gradient_norm = vec![f64::NAN; lane_count];
    let mut boundary_limited = vec![false; lane_count];
    let mut separation = vec![false; lane_count];
    for lane in 0..lane_count {
        if evaluation.objective[lane].is_finite()
            && evaluation.gradient[lane]
                .iter()
                .all(|value| value.is_finite())
        {
            let (_, norm) =
                projected_gradient(&theta[lane], &evaluation.gradient[lane], &parameter_bounds);
            projected_gradient_norm[lane] = norm;
            let mut outward_score = false;
            for d in 0..D {
                let scale = theta[lane][d].abs().max(1.0);
                let at_lower = theta[lane][d] <= parameter_bounds[d].0 + 1e-8 * scale;
                let at_upper = theta[lane][d] >= parameter_bounds[d].1 - 1e-8 * scale;
                boundary_limited[lane] |= at_lower || at_upper;
                // Location/regression coefficients can exhibit censoring separation.
                // A residual-scale bound is a distinct variance-collapse diagnostic,
                // already represented by `boundary_limited`, and is not separation.
                if d + 1 < D {
                    outward_score |= (at_lower
                        && evaluation.gradient[lane][d] < -config.gradient_tolerance)
                        || (at_upper && evaluation.gradient[lane][d] > config.gradient_tolerance);
                }
            }
            separation[lane] = evaluation.blq_count[lane] > 0 && outward_score;
            if separation[lane] {
                converged[lane] = false;
            } else {
                converged[lane] |=
                    evaluation.identifiable[lane] && norm <= config.gradient_tolerance;
            }
        }
    }

    Ok(OptimizationResult {
        theta,
        evaluation,
        converged,
        iterations,
        projected_gradient_norm,
        boundary_limited,
        separation,
    })
}

fn local_evaluation(
    batch: &BatchInput,
    starts: &[i64],
    n_candidates: usize,
    theta: &[[f64; 3]],
) -> Result<LaneEvaluation<3>, LikelihoodError> {
    let (n_profiles, n_time) = validate_batch_shapes(batch)?;
    let lane_count = n_profiles * n_candidates;
    debug_assert_eq!(starts.len(), lane_count);
    debug_assert_eq!(theta.len(), lane_count);
    let mut output = LaneEvaluation {
        objective: vec![0.0; lane_count],
        gradient: vec![[0.0; 3]; lane_count],
        observed_count: vec![0; lane_count],
        blq_count: vec![0; lane_count],
        identifiable: vec![false; lane_count],
    };
    let mut first_observed = vec![f64::NAN; lane_count];
    let mut last_observed = vec![f64::NAN; lane_count];
    let lloq = batch.lloq.as_ref();

    for time in 0..n_time {
        for profile in 0..n_profiles {
            let is_observed = active_observed(batch, profile, time);
            let is_blq = active_blq(batch, profile, time);
            if !is_observed && !is_blq {
                continue;
            }
            let actual_time = batch.actual_time[[profile, time]];
            if !actual_time.is_finite() {
                return Err(LikelihoodError::InvalidCell {
                    field: "actual time",
                    profile,
                    time,
                });
            }
            let observed_y = if is_observed {
                let concentration = batch.concentration[[profile, time]];
                if !concentration.is_finite() || concentration <= 0.0 {
                    return Err(LikelihoodError::InvalidCell {
                        field: "observed concentration",
                        profile,
                        time,
                    });
                }
                concentration.ln()
            } else {
                f64::NAN
            };
            let censor_y = if is_blq {
                let limit = lloq.ok_or(LikelihoodError::MissingLloq)?[[profile, time]];
                if !limit.is_finite() || limit <= 0.0 {
                    return Err(LikelihoodError::InvalidCell {
                        field: "LLOQ",
                        profile,
                        time,
                    });
                }
                limit.ln()
            } else {
                f64::NAN
            };
            for candidate in 0..n_candidates {
                let lane = profile * n_candidates + candidate;
                if starts[lane] < 0 || time < starts[lane] as usize {
                    continue;
                }
                let [intercept, slope, log_sigma] = theta[lane];
                let sigma = log_sigma.exp();
                let mean = intercept + slope * actual_time;
                if !mean.is_finite() || !sigma.is_finite() || sigma <= 0.0 {
                    output.objective[lane] = f64::NEG_INFINITY;
                    output.gradient[lane] = [f64::NAN; 3];
                    continue;
                }
                if is_observed {
                    let residual = (observed_y - mean) / sigma;
                    output.objective[lane] +=
                        -log_sigma - 0.5 * residual * residual - LOG_SQRT_2_PI;
                    let mean_score = residual / sigma;
                    output.gradient[lane][0] += mean_score;
                    output.gradient[lane][1] += mean_score * actual_time;
                    output.gradient[lane][2] += -1.0 + residual * residual;
                    output.observed_count[lane] += 1;
                    if first_observed[lane].is_nan() {
                        first_observed[lane] = actual_time;
                    }
                    last_observed[lane] = actual_time;
                } else {
                    let z = (censor_y - mean) / sigma;
                    let mills = normal_inverse_mills_ratio(z);
                    output.objective[lane] += crate::normal_log_cdf(z);
                    let mean_score = -mills / sigma;
                    output.gradient[lane][0] += mean_score;
                    output.gradient[lane][1] += mean_score * actual_time;
                    output.gradient[lane][2] += -z * mills;
                    output.blq_count[lane] += 1;
                }
            }
        }
    }
    for lane in 0..lane_count {
        output.identifiable[lane] = output.observed_count[lane] >= 3
            && first_observed[lane].is_finite()
            && last_observed[lane] > first_observed[lane];
    }
    Ok(output)
}

pub(crate) fn initial_local_theta(
    batch: &BatchInput,
    starts: &[i64],
    n_candidates: usize,
    config: &BoundedOptimizerConfig,
) -> Result<Vec<[f64; 3]>, LikelihoodError> {
    let (n_profiles, n_time) = validate_batch_shapes(batch)?;
    let mut n = vec![0.0; n_profiles * n_candidates];
    let mut mean_t = vec![0.0; n.len()];
    let mut mean_y = vec![0.0; n.len()];
    let mut m_tt = vec![0.0; n.len()];
    let mut m_ty = vec![0.0; n.len()];
    let mut m_yy = vec![0.0; n.len()];
    for time in 0..n_time {
        for profile in 0..n_profiles {
            if !active_observed(batch, profile, time) {
                continue;
            }
            let x = batch.actual_time[[profile, time]];
            let concentration = batch.concentration[[profile, time]];
            if !x.is_finite() || !concentration.is_finite() || concentration <= 0.0 {
                return Err(LikelihoodError::InvalidCell {
                    field: "OLS initialization cell",
                    profile,
                    time,
                });
            }
            let y = concentration.ln();
            for candidate in 0..n_candidates {
                let lane = profile * n_candidates + candidate;
                if starts[lane] < 0 || time < starts[lane] as usize {
                    continue;
                }
                let old_n = n[lane];
                let new_n = old_n + 1.0;
                let dx = x - mean_t[lane];
                let dy = y - mean_y[lane];
                mean_t[lane] += dx / new_n;
                mean_y[lane] += dy / new_n;
                m_tt[lane] += dx * (x - mean_t[lane]);
                m_ty[lane] += dx * (y - mean_y[lane]);
                m_yy[lane] += dy * (y - mean_y[lane]);
                n[lane] = new_n;
            }
        }
    }
    Ok((0..n.len())
        .map(|lane| {
            let slope = if n[lane] >= 2.0 && m_tt[lane] > 0.0 {
                m_ty[lane] / m_tt[lane]
            } else {
                0.0
            };
            let intercept = mean_y[lane] - slope * mean_t[lane];
            let sse = if m_tt[lane] > 0.0 {
                (m_yy[lane] - m_ty[lane] * m_ty[lane] / m_tt[lane]).max(0.0)
            } else {
                m_yy[lane].max(0.0)
            };
            let sigma = if n[lane] >= 2.0 {
                (sse / n[lane]).sqrt().max(0.05)
            } else {
                1.0
            };
            [
                config
                    .intercept_or_mean_bounds
                    .clamp(if intercept.is_finite() {
                        intercept
                    } else {
                        0.0
                    }),
                config.slope_bounds.clamp(slope),
                config.sigma_bounds.clamp(sigma).ln(),
            ]
        })
        .collect())
}

pub(crate) fn fit_local_lanes(
    batch: &BatchInput,
    starts: &[i64],
    n_candidates: usize,
    config: &BoundedOptimizerConfig,
) -> Result<LocalLaneFit, LikelihoodError> {
    let initial = initial_local_theta(batch, starts, n_candidates, config)?;
    let result = optimize(initial, config, |theta| {
        local_evaluation(batch, starts, n_candidates, theta)
    })?;
    Ok(LocalLaneFit {
        theta: result.theta,
        objective: result.evaluation.objective.clone(),
        observed_count: result.evaluation.observed_count.clone(),
        blq_count: result.evaluation.blq_count.clone(),
        identifiable: result.evaluation.identifiable.clone(),
        converged: result.converged,
        iterations: result.iterations,
        projected_gradient_norm: result.projected_gradient_norm,
        boundary_limited: result.boundary_limited,
        separation: result.separation,
        finite: result
            .evaluation
            .objective
            .iter()
            .map(|value| value.is_finite())
            .collect(),
    })
}

fn diagnostics_from_local(
    fit: &LocalLaneFit,
    shape: (usize, usize),
) -> ConvergenceDiagnosticsBatch {
    ConvergenceDiagnosticsBatch {
        converged: Array2::from_shape_vec(shape, fit.converged.clone()).unwrap(),
        iterations: Array2::from_shape_vec(shape, fit.iterations.clone()).unwrap(),
        projected_gradient_norm: Array2::from_shape_vec(shape, fit.projected_gradient_norm.clone())
            .unwrap(),
        boundary_limited: Array2::from_shape_vec(shape, fit.boundary_limited.clone()).unwrap(),
        separation: Array2::from_shape_vec(shape, fit.separation.clone()).unwrap(),
        insufficient_quantifiable_information: Array2::from_shape_vec(
            shape,
            fit.identifiable.iter().map(|value| !value).collect(),
        )
        .unwrap(),
        finite: Array2::from_shape_vec(shape, fit.finite.clone()).unwrap(),
    }
}

pub fn fit_local_censored(
    batch: &BatchInput,
    config: &BoundedOptimizerConfig,
) -> Result<LocalCensoredFitBatch, LikelihoodError> {
    let (n_profiles, _) = validate_batch_shapes(batch)?;
    let starts = vec![0; n_profiles];
    let fit = fit_local_lanes(batch, &starts, 1, config)?;
    let shape = (n_profiles, 1);
    let intercept = Array2::from_shape_fn(shape, |(profile, _)| fit.theta[profile][0]);
    let slope = Array2::from_shape_fn(shape, |(profile, _)| fit.theta[profile][1]);
    let sigma = Array2::from_shape_fn(shape, |(profile, _)| fit.theta[profile][2].exp());
    Ok(LocalCensoredFitBatch {
        parameters: LocalModelParameters {
            intercept,
            slope,
            sigma,
        },
        likelihood: CensoredLikelihoodBatch {
            log_likelihood: Array2::from_shape_vec(shape, fit.objective.clone()).unwrap(),
            observed_count: Array2::from_shape_vec(shape, fit.observed_count.clone()).unwrap(),
            blq_count: Array2::from_shape_vec(shape, fit.blq_count.clone()).unwrap(),
            structurally_identifiable: Array2::from_shape_vec(shape, fit.identifiable.clone())
                .unwrap(),
            finite: Array2::from_shape_vec(shape, fit.finite.clone()).unwrap(),
        },
        diagnostics: diagnostics_from_local(&fit, shape),
    })
}

fn occasion_evaluation(
    batch: &BatchInput,
    theta: &[[f64; 2]],
) -> Result<LaneEvaluation<2>, LikelihoodError> {
    let (n_profiles, n_time) = validate_batch_shapes(batch)?;
    let nominal = batch
        .nominal_time
        .as_ref()
        .ok_or(LikelihoodError::MissingNominalTime)?;
    if nominal.dim() != (n_profiles, n_time) {
        return Err(LikelihoodError::ShapeMismatch {
            name: "nominal_time",
            expected: (n_profiles, n_time),
            got: nominal.dim(),
        });
    }
    let mut output = LaneEvaluation {
        objective: vec![0.0; n_time],
        gradient: vec![[0.0; 2]; n_time],
        observed_count: vec![0; n_time],
        blq_count: vec![0; n_time],
        identifiable: vec![false; n_time],
    };
    for time in 0..n_time {
        let mut label = None;
        for profile in 0..n_profiles {
            let is_observed = active_observed(batch, profile, time);
            let is_blq = active_blq(batch, profile, time);
            if !is_observed && !is_blq {
                continue;
            }
            let current_label = nominal[[profile, time]];
            if !current_label.is_finite()
                || label
                    .map(|expected| expected != current_label)
                    .unwrap_or(false)
            {
                return Err(LikelihoodError::MisalignedNominalOccasion { time });
            }
            label = Some(current_label);
            let mean = theta[time][0];
            let log_sigma = theta[time][1];
            let sigma = log_sigma.exp();
            if is_observed {
                let concentration = batch.concentration[[profile, time]];
                if !concentration.is_finite() || concentration <= 0.0 {
                    return Err(LikelihoodError::InvalidCell {
                        field: "observed concentration",
                        profile,
                        time,
                    });
                }
                let residual = (concentration.ln() - mean) / sigma;
                output.objective[time] += -log_sigma - 0.5 * residual * residual - LOG_SQRT_2_PI;
                output.gradient[time][0] += residual / sigma;
                output.gradient[time][1] += -1.0 + residual * residual;
                output.observed_count[time] += 1;
            } else {
                let limit =
                    batch.lloq.as_ref().ok_or(LikelihoodError::MissingLloq)?[[profile, time]];
                if !limit.is_finite() || limit <= 0.0 {
                    return Err(LikelihoodError::InvalidCell {
                        field: "LLOQ",
                        profile,
                        time,
                    });
                }
                let z = (limit.ln() - mean) / sigma;
                let mills = normal_inverse_mills_ratio(z);
                output.objective[time] += crate::normal_log_cdf(z);
                output.gradient[time][0] += -mills / sigma;
                output.gradient[time][1] += -z * mills;
                output.blq_count[time] += 1;
            }
        }
        output.identifiable[time] = output.observed_count[time] >= 2;
    }
    Ok(output)
}

pub fn fit_occasion_censored(
    batch: &BatchInput,
    config: &BoundedOptimizerConfig,
) -> Result<OccasionCensoredFitBatch, LikelihoodError> {
    let (n_profiles, n_time) = validate_batch_shapes(batch)?;
    config.validate()?;
    // Moment initialization is a profile-axis reduction for all occasions.
    let mut initial = vec![[0.0; 2]; n_time];
    for (time, initial_lane) in initial.iter_mut().enumerate() {
        let mut n = 0.0;
        let mut mean = 0.0;
        let mut m2 = 0.0;
        for profile in 0..n_profiles {
            if !active_observed(batch, profile, time) {
                continue;
            }
            let concentration = batch.concentration[[profile, time]];
            if !concentration.is_finite() || concentration <= 0.0 {
                return Err(LikelihoodError::InvalidCell {
                    field: "observed concentration",
                    profile,
                    time,
                });
            }
            let y = concentration.ln();
            n += 1.0;
            let delta = y - mean;
            mean += delta / n;
            m2 += delta * (y - mean);
        }
        let sigma = if n >= 2.0 {
            (m2 / n).sqrt().max(0.05)
        } else {
            1.0
        };
        *initial_lane = [
            config.intercept_or_mean_bounds.clamp(mean),
            config.sigma_bounds.clamp(sigma).ln(),
        ];
    }
    let result = optimize(initial, config, |theta| occasion_evaluation(batch, theta))?;
    let shape = (1, n_time);
    let mean = Array2::from_shape_fn(shape, |(_, time)| result.theta[time][0]);
    let sigma = Array2::from_shape_fn(shape, |(_, time)| result.theta[time][1].exp());
    let likelihood = CensoredLikelihoodBatch {
        log_likelihood: Array2::from_shape_vec(shape, result.evaluation.objective.clone()).unwrap(),
        observed_count: Array2::from_shape_vec(shape, result.evaluation.observed_count.clone())
            .unwrap(),
        blq_count: Array2::from_shape_vec(shape, result.evaluation.blq_count.clone()).unwrap(),
        structurally_identifiable: Array2::from_shape_vec(
            shape,
            result.evaluation.identifiable.clone(),
        )
        .unwrap(),
        finite: Array2::from_shape_fn(shape, |(_, time)| {
            result.evaluation.objective[time].is_finite()
        }),
    };
    let local_like = LocalLaneFit {
        theta: Vec::new(),
        objective: result.evaluation.objective.clone(),
        observed_count: result.evaluation.observed_count.clone(),
        blq_count: result.evaluation.blq_count.clone(),
        identifiable: result.evaluation.identifiable.clone(),
        converged: result.converged,
        iterations: result.iterations,
        projected_gradient_norm: result.projected_gradient_norm,
        boundary_limited: result.boundary_limited,
        separation: result.separation,
        finite: result
            .evaluation
            .objective
            .iter()
            .map(|value| value.is_finite())
            .collect(),
    };
    Ok(OccasionCensoredFitBatch {
        parameters: OccasionModelParameters { mean, sigma },
        likelihood,
        diagnostics: diagnostics_from_local(&local_like, shape),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;
    use opnca_types::{AxisLayout, BatchMetadata, ProfileId, Route, UnitSpecification};

    fn optimizer_batch() -> BatchInput {
        let log_values = [2.0, 1.72, 1.37, 1.08, 0.76, 0.42];
        BatchInput {
            concentration: Array2::from_shape_fn((2, 6), |(profile, time)| {
                if time == 5 {
                    0.0
                } else {
                    (log_values[time] + 0.03 * profile as f64 * (time as f64 - 2.0)).exp()
                }
            }),
            actual_time: Array2::from_shape_fn((2, 6), |(_, time)| time as f64),
            nominal_time: Some(Array2::from_shape_fn((2, 6), |(_, time)| time as f64)),
            structural: Array2::from_elem((2, 6), false),
            observed: Array2::from_shape_fn((2, 6), |(_, time)| time < 5),
            blq: Array2::from_shape_fn((2, 6), |(_, time)| time == 5),
            missing: Array2::from_elem((2, 6), false),
            excluded: Array2::from_elem((2, 6), false),
            lloq: Some(Array2::from_elem((2, 6), 2.0)),
            layout: AxisLayout::DenseRectangular,
            metadata: BatchMetadata {
                profile_ids: vec![ProfileId("A".into()), ProfileId("B".into())],
                dose: Array2::ones((2, 1)),
                route: vec![Route::Extravascular; 2],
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
        }
    }

    #[test]
    fn local_optimizer_improves_ols_start_and_converges_as_one_batch() {
        let batch = optimizer_batch();
        let config = BoundedOptimizerConfig::default();
        let starts = vec![0, 0];
        let initial = initial_local_theta(&batch, &starts, 1, &config).unwrap();
        let initial_eval = local_evaluation(&batch, &starts, 1, &initial).unwrap();
        let fit = fit_local_censored(&batch, &config).unwrap();
        assert!(fit.diagnostics.converged.iter().all(|&value| value));
        assert!(fit.parameters.slope.iter().all(|&value| value < 0.0));
        for profile in 0..2 {
            assert!(fit.likelihood.log_likelihood[[profile, 0]] >= initial_eval.objective[profile]);
            assert_eq!(fit.likelihood.observed_count[[profile, 0]], 5);
            assert_eq!(fit.likelihood.blq_count[[profile, 0]], 1);
        }
    }

    #[test]
    fn local_analytic_score_matches_central_differences() {
        let batch = optimizer_batch();
        let starts = vec![0, 0];
        let theta = vec![[1.7, -0.23, 0.4_f64.ln()], [1.8, -0.27, 0.5_f64.ln()]];
        let analytical = local_evaluation(&batch, &starts, 1, &theta).unwrap();
        for lane in 0..theta.len() {
            for dimension in 0..3 {
                let h = 1e-6;
                let mut lower = theta.clone();
                let mut upper = theta.clone();
                lower[lane][dimension] -= h;
                upper[lane][dimension] += h;
                let lower_value = local_evaluation(&batch, &starts, 1, &lower)
                    .unwrap()
                    .objective[lane];
                let upper_value = local_evaluation(&batch, &starts, 1, &upper)
                    .unwrap()
                    .objective[lane];
                let numerical = (upper_value - lower_value) / (2.0 * h);
                let expected = analytical.gradient[lane][dimension];
                assert!(
                    (numerical - expected).abs() < 2e-6 * expected.abs().max(1.0),
                    "lane {lane}, dimension {dimension}: {numerical} vs {expected}"
                );
            }
        }
    }

    #[test]
    fn occasion_optimizer_matches_uncensored_normal_mle() {
        let mut batch = optimizer_batch();
        batch.blq.fill(false);
        batch.observed.fill(true);
        batch.concentration = array![
            [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            [2.0, 4.0, 6.0, 8.0, 10.0, 12.0]
        ];
        let fit = fit_occasion_censored(&batch, &BoundedOptimizerConfig::default()).unwrap();
        assert!(fit.diagnostics.converged.iter().all(|&value| value));
        for time in 0..6 {
            let y0 = batch.concentration[[0, time]].ln();
            let y1 = batch.concentration[[1, time]].ln();
            assert!((fit.parameters.mean[[0, time]] - 0.5 * (y0 + y1)).abs() < 1e-6);
            assert!((fit.parameters.sigma[[0, time]] - 0.5 * (y1 - y0).abs()).abs() < 1e-6);
        }
    }

    #[test]
    fn insufficient_information_is_not_reported_as_convergence() {
        let mut batch = optimizer_batch();
        for time in 1..6 {
            batch.observed[[0, time]] = false;
            batch.blq[[0, time]] = true;
        }
        let fit = fit_local_censored(&batch, &BoundedOptimizerConfig::default()).unwrap();
        assert!(fit.diagnostics.insufficient_quantifiable_information[[0, 0]]);
        assert!(!fit.diagnostics.converged[[0, 0]]);
    }

    #[test]
    fn outward_censored_score_at_a_bound_is_labeled_separation() {
        let batch = optimizer_batch();
        let config = BoundedOptimizerConfig {
            slope_bounds: ParameterBounds {
                lower: -0.01,
                upper: 0.01,
            },
            ..BoundedOptimizerConfig::default()
        };
        let fit = fit_local_censored(&batch, &config).unwrap();
        assert!(fit.diagnostics.boundary_limited.iter().all(|&value| value));
        assert!(fit.diagnostics.separation.iter().all(|&value| value));
        assert!(fit.diagnostics.converged.iter().all(|&value| !value));
    }
}
