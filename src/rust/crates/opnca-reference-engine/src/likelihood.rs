//! Independent profile-wise controls for censored likelihood evaluation and fitting.
//!
//! The normal log-CDF scalar is shared as an allowed low-level numerical primitive;
//! mask handling, model construction, accumulation, and diagnostics are independently
//! implemented here rather than calling `opnca-likelihood`'s batch evaluators or
//! projected BFGS optimizer. The fitted control uses derivative-free coordinate search.

use opnca_likelihood::{
    normal_log_cdf, BoundedOptimizerConfig, LocalModelParameters, OccasionModelParameters,
};
use opnca_types::BatchInput;

const LOG_SQRT_2_PI: f64 = 0.918_938_533_204_672_7;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReferenceCensoredLikelihood {
    pub log_likelihood: f64,
    pub observed_count: usize,
    pub blq_count: usize,
    pub structurally_identifiable: bool,
    pub finite: bool,
}

/// Independently optimized scalar control. The reference engine intentionally uses a
/// derivative-free coordinate pattern search rather than the production module's
/// projected batched BFGS implementation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReferenceCensoredFit {
    pub intercept_or_mean: f64,
    pub slope: Option<f64>,
    pub sigma: f64,
    pub log_likelihood: f64,
    pub observed_count: usize,
    pub blq_count: usize,
    pub structurally_identifiable: bool,
    pub converged: bool,
    pub iterations: usize,
    pub boundary_limited: bool,
    pub separation: bool,
    pub finite: bool,
}

fn observed(batch: &BatchInput, profile: usize, time: usize) -> bool {
    batch.observed[[profile, time]]
        && !batch.structural[[profile, time]]
        && !batch.blq[[profile, time]]
        && !batch.missing[[profile, time]]
        && !batch.excluded[[profile, time]]
}

fn censored(batch: &BatchInput, profile: usize, time: usize) -> bool {
    batch.blq[[profile, time]]
        && !batch.structural[[profile, time]]
        && !batch.missing[[profile, time]]
        && !batch.excluded[[profile, time]]
}

fn scalar_contribution(
    batch: &BatchInput,
    profile: usize,
    time: usize,
    mean: f64,
    sigma: f64,
) -> Result<Option<(f64, bool)>, String> {
    let is_observed = observed(batch, profile, time);
    let is_censored = censored(batch, profile, time);
    if !is_observed && !is_censored {
        return Ok(None);
    }
    if !mean.is_finite() || !sigma.is_finite() || sigma <= 0.0 {
        return Err(format!(
            "invalid model parameter at profile {profile}, time {time}"
        ));
    }
    if is_observed {
        let concentration = batch.concentration[[profile, time]];
        if !concentration.is_finite() || concentration <= 0.0 {
            return Err(format!(
                "invalid observed concentration at profile {profile}, time {time}"
            ));
        }
        let residual = (concentration.ln() - mean) / sigma;
        Ok(Some((
            -sigma.ln() - residual * residual / 2.0 - LOG_SQRT_2_PI,
            true,
        )))
    } else if is_censored {
        let lloq = batch
            .lloq
            .as_ref()
            .ok_or_else(|| "active BLQ cell has no LLOQ tensor".to_owned())?[[profile, time]];
        if !lloq.is_finite() || lloq <= 0.0 {
            return Err(format!("invalid LLOQ at profile {profile}, time {time}"));
        }
        Ok(Some((normal_log_cdf((lloq.ln() - mean) / sigma), false)))
    } else {
        unreachable!("active contribution state checked above")
    }
}

pub fn local_log_likelihood_reference(
    batch: &BatchInput,
    parameters: &LocalModelParameters,
) -> Result<Vec<ReferenceCensoredLikelihood>, String> {
    let (n_profiles, n_time) = batch.concentration.dim();
    if parameters.intercept.dim() != (n_profiles, 1)
        || parameters.slope.dim() != (n_profiles, 1)
        || parameters.sigma.dim() != (n_profiles, 1)
    {
        return Err("local parameter shape mismatch".into());
    }
    let mut output = Vec::with_capacity(n_profiles);
    for profile in 0..n_profiles {
        let mut log_likelihood = 0.0;
        let mut observed_count = 0;
        let mut blq_count = 0;
        let mut first_time: Option<f64> = None;
        let mut last_time: Option<f64> = None;
        for time in 0..n_time {
            let mean = parameters.intercept[[profile, 0]]
                + parameters.slope[[profile, 0]] * batch.actual_time[[profile, time]];
            if let Some((value, is_observed)) =
                scalar_contribution(batch, profile, time, mean, parameters.sigma[[profile, 0]])?
            {
                log_likelihood += value;
                if is_observed {
                    observed_count += 1;
                    first_time.get_or_insert(batch.actual_time[[profile, time]]);
                    last_time = Some(batch.actual_time[[profile, time]]);
                } else {
                    blq_count += 1;
                }
            }
        }
        let structurally_identifiable = observed_count >= 3
            && matches!((first_time, last_time), (Some(first), Some(last)) if last > first);
        output.push(ReferenceCensoredLikelihood {
            log_likelihood,
            observed_count,
            blq_count,
            structurally_identifiable,
            finite: log_likelihood.is_finite(),
        });
    }
    Ok(output)
}

pub fn occasion_log_likelihood_reference(
    batch: &BatchInput,
    parameters: &OccasionModelParameters,
) -> Result<Vec<ReferenceCensoredLikelihood>, String> {
    let (n_profiles, n_time) = batch.concentration.dim();
    if parameters.mean.dim() != (1, n_time) || parameters.sigma.dim() != (1, n_time) {
        return Err("occasion parameter shape mismatch".into());
    }
    let nominal = batch
        .nominal_time
        .as_ref()
        .ok_or_else(|| "occasion likelihood requires nominal time".to_owned())?;
    let mut output = Vec::with_capacity(n_time);
    for time in 0..n_time {
        let mut log_likelihood = 0.0;
        let mut observed_count = 0;
        let mut blq_count = 0;
        let mut label: Option<f64> = None;
        for profile in 0..n_profiles {
            if !observed(batch, profile, time) && !censored(batch, profile, time) {
                continue;
            }
            let current = nominal[[profile, time]];
            if !current.is_finite() || label.map(|expected| expected != current).unwrap_or(false) {
                return Err(format!("misaligned nominal occasion at column {time}"));
            }
            label = Some(current);
            if let Some((value, is_observed)) = scalar_contribution(
                batch,
                profile,
                time,
                parameters.mean[[0, time]],
                parameters.sigma[[0, time]],
            )? {
                log_likelihood += value;
                if is_observed {
                    observed_count += 1;
                } else {
                    blq_count += 1;
                }
            }
        }
        output.push(ReferenceCensoredLikelihood {
            log_likelihood,
            observed_count,
            blq_count,
            structurally_identifiable: observed_count >= 2,
            finite: log_likelihood.is_finite(),
        });
    }
    Ok(output)
}

fn validate_optimizer(config: &BoundedOptimizerConfig) -> Result<(), String> {
    if config.max_iterations == 0
        || config.intercept_or_mean_bounds.lower >= config.intercept_or_mean_bounds.upper
        || config.slope_bounds.lower >= config.slope_bounds.upper
        || config.sigma_bounds.lower <= 0.0
        || config.sigma_bounds.lower >= config.sigma_bounds.upper
    {
        return Err("invalid bounded optimizer configuration".into());
    }
    Ok(())
}

fn coordinate_maximize<const D: usize, F>(
    mut theta: [f64; D],
    bounds: [(f64, f64); D],
    mut steps: [f64; D],
    config: &BoundedOptimizerConfig,
    mut objective: F,
) -> ([f64; D], f64, usize, bool)
where
    F: FnMut(&[f64; D]) -> f64,
{
    let mut value = objective(&theta);
    let mut iterations = 0;
    let mut converged = false;
    // This derivative-free control is intentionally allowed more scalar iterations
    // than production BFGS; it is a correctness comparator, not a speed condition.
    let limit = config.max_iterations.saturating_mul(8);
    for iteration in 0..limit {
        iterations = iteration + 1;
        let mut improved = false;
        for dimension in 0..D {
            let mut best_theta = theta;
            let mut best_value = value;
            for direction in [-1.0, 1.0] {
                let mut trial = theta;
                trial[dimension] = (theta[dimension] + direction * steps[dimension])
                    .clamp(bounds[dimension].0, bounds[dimension].1);
                if trial[dimension] == theta[dimension] {
                    continue;
                }
                let trial_value = objective(&trial);
                if trial_value > best_value {
                    best_value = trial_value;
                    best_theta = trial;
                }
            }
            if best_value > value + config.objective_tolerance {
                theta = best_theta;
                value = best_value;
                improved = true;
            }
        }
        if !improved {
            for step in &mut steps {
                *step *= 0.5;
            }
        }
        if (0..D).all(|dimension| {
            steps[dimension] <= config.parameter_tolerance * theta[dimension].abs().max(1.0)
        }) {
            converged = true;
            break;
        }
    }
    (theta, value, iterations, converged)
}

struct LocalScalarSummary {
    observed_count: usize,
    blq_count: usize,
    mean_t: f64,
    mean_y: f64,
    m_tt: f64,
    m_ty: f64,
    m_yy: f64,
    slope: f64,
}

fn local_scalar_summary(
    batch: &BatchInput,
    profile: usize,
    start: usize,
) -> Result<LocalScalarSummary, String> {
    let n_time = batch.concentration.ncols();
    let mut n = 0.0;
    let mut mean_t = 0.0;
    let mut mean_y = 0.0;
    let mut m_tt = 0.0;
    let mut m_ty = 0.0;
    let mut m_yy = 0.0;
    let mut blq_count = 0;
    for time in start..n_time {
        if censored(batch, profile, time) {
            blq_count += 1;
        }
        if !observed(batch, profile, time) {
            continue;
        }
        let x = batch.actual_time[[profile, time]];
        let concentration = batch.concentration[[profile, time]];
        if !x.is_finite() || !concentration.is_finite() || concentration <= 0.0 {
            return Err(format!(
                "invalid OLS initialization cell at profile {profile}, time {time}"
            ));
        }
        let y = concentration.ln();
        let new_n = n + 1.0;
        let dx = x - mean_t;
        let dy = y - mean_y;
        mean_t += dx / new_n;
        mean_y += dy / new_n;
        m_tt += dx * (x - mean_t);
        m_ty += dx * (y - mean_y);
        m_yy += dy * (y - mean_y);
        n = new_n;
    }
    Ok(LocalScalarSummary {
        observed_count: n as usize,
        blq_count,
        mean_t,
        mean_y,
        m_tt,
        m_ty,
        m_yy,
        slope: if m_tt > 0.0 { m_ty / m_tt } else { 0.0 },
    })
}

fn local_scalar_objective(
    batch: &BatchInput,
    profile: usize,
    start: usize,
    theta: &[f64; 3],
) -> f64 {
    let sigma = theta[2].exp();
    let mut value = 0.0;
    for time in start..batch.concentration.ncols() {
        let mean = theta[0] + theta[1] * batch.actual_time[[profile, time]];
        match scalar_contribution(batch, profile, time, mean, sigma) {
            Ok(Some((contribution, _))) => value += contribution,
            Ok(None) => {}
            Err(_) => return f64::NEG_INFINITY,
        }
    }
    value
}

fn numerical_score<const D: usize, F>(
    theta: &[f64; D],
    bounds: &[(f64, f64); D],
    mut objective: F,
) -> [f64; D]
where
    F: FnMut(&[f64; D]) -> f64,
{
    std::array::from_fn(|dimension| {
        let h = 1e-6 * theta[dimension].abs().max(1.0);
        let mut lower = *theta;
        let mut upper = *theta;
        lower[dimension] = (theta[dimension] - h).max(bounds[dimension].0);
        upper[dimension] = (theta[dimension] + h).min(bounds[dimension].1);
        if upper[dimension] == lower[dimension] {
            0.0
        } else {
            (objective(&upper) - objective(&lower)) / (upper[dimension] - lower[dimension])
        }
    })
}

fn boundary_diagnostics<const D: usize>(
    theta: &[f64; D],
    score: &[f64; D],
    bounds: &[(f64, f64); D],
    blq_count: usize,
    tolerance: f64,
) -> (bool, bool) {
    let mut boundary = false;
    let mut outward = false;
    for dimension in 0..D {
        let scale = theta[dimension].abs().max(1.0);
        let at_lower = theta[dimension] <= bounds[dimension].0 + 1e-8 * scale;
        let at_upper = theta[dimension] >= bounds[dimension].1 - 1e-8 * scale;
        boundary |= at_lower || at_upper;
        if dimension + 1 < D {
            outward |= (at_lower && score[dimension] < -tolerance)
                || (at_upper && score[dimension] > tolerance);
        }
    }
    (boundary, blq_count > 0 && outward)
}

/// Fit each local model independently as the explicit profile-wise reference control.
pub fn fit_local_censored_reference(
    batch: &BatchInput,
    config: &BoundedOptimizerConfig,
) -> Result<Vec<ReferenceCensoredFit>, String> {
    validate_optimizer(config)?;
    let (n_profiles, _) = batch.concentration.dim();
    let bounds = [
        (
            config.intercept_or_mean_bounds.lower,
            config.intercept_or_mean_bounds.upper,
        ),
        (config.slope_bounds.lower, config.slope_bounds.upper),
        (
            config.sigma_bounds.lower.ln(),
            config.sigma_bounds.upper.ln(),
        ),
    ];
    let mut output = Vec::with_capacity(n_profiles);
    for profile in 0..n_profiles {
        let summary = local_scalar_summary(batch, profile, 0)?;
        let intercept = summary.mean_y - summary.slope * summary.mean_t;
        let sse = if summary.m_tt > 0.0 {
            (summary.m_yy - summary.m_ty * summary.m_ty / summary.m_tt).max(0.0)
        } else {
            summary.m_yy.max(0.0)
        };
        let sigma = if summary.observed_count >= 2 {
            (sse / summary.observed_count as f64).sqrt().max(0.05)
        } else {
            1.0
        };
        let initial = [
            intercept.clamp(bounds[0].0, bounds[0].1),
            summary.slope.clamp(bounds[1].0, bounds[1].1),
            sigma
                .clamp(config.sigma_bounds.lower, config.sigma_bounds.upper)
                .ln(),
        ];
        let identifiable = summary.observed_count >= 3 && summary.m_tt > 0.0;
        let (theta, value, iterations, converged) = if identifiable {
            coordinate_maximize(
                initial,
                bounds,
                [0.5, summary.slope.abs().mul_add(0.25, 0.05), 0.25],
                config,
                |parameters| local_scalar_objective(batch, profile, 0, parameters),
            )
        } else {
            (
                initial,
                local_scalar_objective(batch, profile, 0, &initial),
                0,
                false,
            )
        };
        let score = numerical_score(&theta, &bounds, |parameters| {
            local_scalar_objective(batch, profile, 0, parameters)
        });
        let (boundary_limited, separation) = boundary_diagnostics(
            &theta,
            &score,
            &bounds,
            summary.blq_count,
            config.gradient_tolerance,
        );
        output.push(ReferenceCensoredFit {
            intercept_or_mean: theta[0],
            slope: Some(theta[1]),
            sigma: theta[2].exp(),
            log_likelihood: value,
            observed_count: summary.observed_count,
            blq_count: summary.blq_count,
            structurally_identifiable: identifiable,
            converged: converged && !separation,
            iterations,
            boundary_limited,
            separation,
            finite: value.is_finite(),
        });
    }
    Ok(output)
}

fn occasion_scalar_objective(batch: &BatchInput, time: usize, theta: &[f64; 2]) -> f64 {
    let sigma = theta[1].exp();
    let mut value = 0.0;
    for profile in 0..batch.concentration.nrows() {
        match scalar_contribution(batch, profile, time, theta[0], sigma) {
            Ok(Some((contribution, _))) => value += contribution,
            Ok(None) => {}
            Err(_) => return f64::NEG_INFINITY,
        }
    }
    value
}

/// Fit each nominal occasion independently as the profile-reduction reference control.
pub fn fit_occasion_censored_reference(
    batch: &BatchInput,
    config: &BoundedOptimizerConfig,
) -> Result<Vec<ReferenceCensoredFit>, String> {
    validate_optimizer(config)?;
    // Reuse the independent supplied-parameter routine's nominal-alignment check.
    let n_time = batch.concentration.ncols();
    let nominal = batch
        .nominal_time
        .as_ref()
        .ok_or_else(|| "occasion likelihood requires nominal time".to_owned())?;
    let bounds = [
        (
            config.intercept_or_mean_bounds.lower,
            config.intercept_or_mean_bounds.upper,
        ),
        (
            config.sigma_bounds.lower.ln(),
            config.sigma_bounds.upper.ln(),
        ),
    ];
    let mut output = Vec::with_capacity(n_time);
    for time in 0..n_time {
        let mut label = None;
        let mut values = Vec::new();
        let mut blq_count = 0;
        for profile in 0..batch.concentration.nrows() {
            if !observed(batch, profile, time) && !censored(batch, profile, time) {
                continue;
            }
            let current = nominal[[profile, time]];
            if !current.is_finite() || label.map(|value| value != current).unwrap_or(false) {
                return Err(format!("misaligned nominal occasion at column {time}"));
            }
            label = Some(current);
            if observed(batch, profile, time) {
                values.push(batch.concentration[[profile, time]].ln());
            } else {
                blq_count += 1;
            }
        }
        let mean = if values.is_empty() {
            0.0
        } else {
            values.iter().sum::<f64>() / values.len() as f64
        };
        let variance = values
            .iter()
            .map(|value| (value - mean) * (value - mean))
            .sum::<f64>()
            / values.len().max(1) as f64;
        let initial = [
            mean.clamp(bounds[0].0, bounds[0].1),
            variance
                .sqrt()
                .max(0.05)
                .clamp(config.sigma_bounds.lower, config.sigma_bounds.upper)
                .ln(),
        ];
        let identifiable = values.len() >= 2;
        let (theta, value, iterations, converged) = if identifiable {
            coordinate_maximize(initial, bounds, [0.5, 0.25], config, |parameters| {
                occasion_scalar_objective(batch, time, parameters)
            })
        } else {
            (
                initial,
                occasion_scalar_objective(batch, time, &initial),
                0,
                false,
            )
        };
        let score = numerical_score(&theta, &bounds, |parameters| {
            occasion_scalar_objective(batch, time, parameters)
        });
        let (boundary_limited, separation) = boundary_diagnostics(
            &theta,
            &score,
            &bounds,
            blq_count,
            config.gradient_tolerance,
        );
        output.push(ReferenceCensoredFit {
            intercept_or_mean: theta[0],
            slope: None,
            sigma: theta[1].exp(),
            log_likelihood: value,
            observed_count: values.len(),
            blq_count,
            structurally_identifiable: identifiable,
            converged: converged && !separation,
            iterations,
            boundary_limited,
            separation,
            finite: value.is_finite(),
        });
    }
    Ok(output)
}
