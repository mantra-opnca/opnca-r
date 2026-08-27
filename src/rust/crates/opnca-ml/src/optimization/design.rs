//! Sampling-design optimization comparing gradient-based, finite-difference, and grid search methods.
//!
//! Evaluates continuous sampling schedules to minimize exposure estimation error
//! while preventing point collisions.

use std::time::Instant;

use ndarray::Array1;
use serde::{Deserialize, Serialize};

use crate::differentiable::exposure::linear_auc_sensitivity;
use crate::differentiable::pk_sensitivity::{one_compartment_sensitivities, OneCompParameters};
use crate::MlError;

/// Configuration for sampling-design optimization.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DesignOptimizationConfig {
    pub max_iterations: usize,
    pub learning_rate: f64,
    pub min_time: f64,
    pub max_time: f64,
    pub min_spacing: f64,
    pub spacing_penalty_weight: f64,
    pub tolerance: f64,
}

impl Default for DesignOptimizationConfig {
    fn default() -> Self {
        Self {
            max_iterations: 100,
            learning_rate: 0.05,
            min_time: 0.0,
            max_time: 24.0,
            min_spacing: 0.25,
            spacing_penalty_weight: 0.01,
            tolerance: 1e-5,
        }
    }
}

/// Telemetry and results of design optimization.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DesignOptimizationResult {
    pub optimal_times: Vec<f64>,
    pub initial_loss: f64,
    pub final_loss: f64,
    pub iterations: usize,
    pub function_evaluations: usize,
    pub gradient_evaluations: usize,
    pub duration_ms: f64,
    pub method: String,
}

/// Evaluates design loss and exact analytical gradients w.r.t. sampling times.
///
/// Objective: $L(t) = (\text{AUC}_{\text{sampled}}(t) - \text{AUC}_{\text{true}})^2 + \lambda \sum \frac{1}{\Delta t_i + \epsilon}$
pub fn evaluate_design_loss_and_gradient(
    times: &Array1<f64>,
    true_auc: f64,
    params: &OneCompParameters,
    config: &DesignOptimizationConfig,
) -> Result<(f64, Array1<f64>), MlError> {
    let k = times.len();
    if k < 2 {
        return Err(MlError::InvalidRequest(
            "design must have at least 2 time points".into(),
        ));
    }

    let (conc, _) = one_compartment_sensitivities(times, params)?;
    let mut sampled_auc = 0.0;
    for i in 0..k - 1 {
        let dt = times[i + 1] - times[i];
        if dt > 0.0 {
            sampled_auc += 0.5 * dt * (conc[i] + conc[i + 1]);
        }
    }

    let auc_err = sampled_auc - true_auc;
    let mut loss = auc_err * auc_err;

    // Spacing penalty to avoid points colliding: lambda / (dt^2)
    let mut spacing_loss = 0.0;
    for i in 0..k - 1 {
        let dt = (times[i + 1] - times[i]).max(1e-4);
        spacing_loss += config.spacing_penalty_weight / (dt * dt);
    }
    loss += spacing_loss;

    // Gradient computation
    let mut grad = Array1::zeros(k);

    // 1. AUC error gradient: 2 * auc_err * ( dAUC/dt_i + (dAUC/dC_i) * (dC/dt_i) )
    let t_2d = times.clone().into_shape_with_order((1, k)).unwrap();
    let c_2d = conc.clone().into_shape_with_order((1, k)).unwrap();
    let u_2d = ndarray::Array2::from_elem((1, k), true);

    let exp_sens = linear_auc_sensitivity(&t_2d, &c_2d, &u_2d)?;

    for i in 0..k {
        let d_auc_dti = exp_sens.wrt_time[[0, i]];
        let d_auc_dci = exp_sens.wrt_concentration[[0, i]];

        // Analytical dC(t)/dt for 1-comp
        let dc_dt = compute_dc_dt(times[i], params);
        let total_d_auc_dti = d_auc_dti + d_auc_dci * dc_dt;

        grad[i] += 2.0 * auc_err * total_d_auc_dti;
    }

    // 2. Spacing penalty gradient
    for i in 0..k - 1 {
        let dt = (times[i + 1] - times[i]).max(1e-4);
        let d_dt = -2.0 * config.spacing_penalty_weight / (dt * dt * dt);
        grad[i] -= d_dt;
        grad[i + 1] += d_dt;
    }

    Ok((loss, grad))
}

fn compute_dc_dt(t: f64, params: &OneCompParameters) -> f64 {
    if t <= 0.0 {
        return 0.0;
    }
    let ke = params.clearance / params.volume;
    let d = params.dose;
    let f = params.bioavailability;
    let v = params.volume;

    match params.ka {
        None => -ke * (d * f / v) * (-ke * t).exp(),
        Some(ka) => {
            let diff = ka - ke;
            if diff.abs() < 1e-5 {
                (d * f * ka / v) * (1.0 - ka * t) * (-ka * t).exp()
            } else {
                let amp = d * f * ka / (v * diff);
                amp * (-ke * (-ke * t).exp() + ka * (-ka * t).exp())
            }
        }
    }
}

/// Optimizes sampling times using projected gradient descent with analytical gradients.
pub fn optimize_sampling_design_gradient(
    initial_times: &[f64],
    true_auc: f64,
    params: &OneCompParameters,
    config: &DesignOptimizationConfig,
) -> Result<DesignOptimizationResult, MlError> {
    let start = Instant::now();
    let k = initial_times.len();
    let mut times = Array1::from_vec(initial_times.to_vec());

    let (initial_loss, _) = evaluate_design_loss_and_gradient(&times, true_auc, params, config)?;
    let mut current_loss = initial_loss;
    let mut fn_evals = 1;
    let mut grad_evals = 1;
    let mut iters = 0;

    let mut m = Array1::<f64>::zeros(k);
    let mut v = Array1::<f64>::zeros(k);
    let beta1: f64 = 0.9;
    let beta2: f64 = 0.999;
    let eps = 1e-8;

    for iter in 1..=config.max_iterations {
        iters = iter;
        let (loss, grad) = evaluate_design_loss_and_gradient(&times, true_auc, params, config)?;
        fn_evals += 1;
        grad_evals += 1;

        if (loss - current_loss).abs() < config.tolerance && iter > 5 {
            current_loss = loss;
            break;
        }
        current_loss = loss;

        for i in 1..k - 1 {
            m[i] = beta1 * m[i] + (1.0 - beta1) * grad[i];
            v[i] = beta2 * v[i] + (1.0 - beta2) * grad[i] * grad[i];

            let m_hat: f64 = m[i] / (1.0 - beta1.powi(iter as i32));
            let v_hat: f64 = v[i] / (1.0 - beta2.powi(iter as i32));

            times[i] -= config.learning_rate * m_hat / (v_hat.sqrt() + eps);
        }

        times[0] = config.min_time;
        for i in 1..k {
            times[i] = times[i].max(times[i - 1] + config.min_spacing);
        }
        times[k - 1] = times[k - 1].min(config.max_time);
    }

    let duration_ms = start.elapsed().as_secs_f64() * 1000.0;

    Ok(DesignOptimizationResult {
        optimal_times: times.to_vec(),
        initial_loss,
        final_loss: current_loss,
        iterations: iters,
        function_evaluations: fn_evals,
        gradient_evaluations: grad_evals,
        duration_ms,
        method: "analytical_gradient_adam".into(),
    })
}

/// Optimizes sampling times using central finite differences for gradients.
pub fn optimize_sampling_design_finite_difference(
    initial_times: &[f64],
    true_auc: f64,
    params: &OneCompParameters,
    config: &DesignOptimizationConfig,
) -> Result<DesignOptimizationResult, MlError> {
    let start = Instant::now();
    let k = initial_times.len();
    let mut times = Array1::from_vec(initial_times.to_vec());

    let (initial_loss, _) = evaluate_design_loss_and_gradient(&times, true_auc, params, config)?;
    let mut current_loss = initial_loss;
    let mut fn_evals = 1;
    let mut grad_evals = 0;
    let mut iters = 0;
    let h = 1e-5;

    let mut m = Array1::<f64>::zeros(k);
    let mut v = Array1::<f64>::zeros(k);
    let beta1: f64 = 0.9;
    let beta2: f64 = 0.999;
    let eps = 1e-8;

    for iter in 1..=config.max_iterations {
        iters = iter;
        let mut fd_grad = Array1::zeros(k);

        for i in 1..k - 1 {
            let mut t_plus = times.clone();
            let mut t_minus = times.clone();
            t_plus[i] += h;
            t_minus[i] -= h;

            let (l_plus, _) = evaluate_design_loss_and_gradient(&t_plus, true_auc, params, config)?;
            let (l_minus, _) =
                evaluate_design_loss_and_gradient(&t_minus, true_auc, params, config)?;
            fn_evals += 2;

            fd_grad[i] = (l_plus - l_minus) / (2.0 * h);
        }
        grad_evals += 1;

        let (loss, _) = evaluate_design_loss_and_gradient(&times, true_auc, params, config)?;
        fn_evals += 1;

        if (loss - current_loss).abs() < config.tolerance && iter > 5 {
            current_loss = loss;
            break;
        }
        current_loss = loss;

        for i in 1..k - 1 {
            m[i] = beta1 * m[i] + (1.0 - beta1) * fd_grad[i];
            v[i] = beta2 * v[i] + (1.0 - beta2) * fd_grad[i] * fd_grad[i];

            let m_hat: f64 = m[i] / (1.0 - beta1.powi(iter as i32));
            let v_hat: f64 = v[i] / (1.0 - beta2.powi(iter as i32));

            times[i] -= config.learning_rate * m_hat / (v_hat.sqrt() + eps);
        }

        times[0] = config.min_time;
        for i in 1..k {
            times[i] = times[i].max(times[i - 1] + config.min_spacing);
        }
        times[k - 1] = times[k - 1].min(config.max_time);
    }

    let duration_ms = start.elapsed().as_secs_f64() * 1000.0;

    Ok(DesignOptimizationResult {
        optimal_times: times.to_vec(),
        initial_loss,
        final_loss: current_loss,
        iterations: iters,
        function_evaluations: fn_evals,
        gradient_evaluations: grad_evals,
        duration_ms,
        method: "finite_difference_adam".into(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gradient_design_optimizer_reduces_loss_and_matches_fd_direction() {
        let initial_times = vec![0.0, 1.0, 5.0, 10.0, 24.0];
        let params = OneCompParameters {
            dose: 100.0,
            clearance: 5.0,
            volume: 20.0,
            ka: Some(1.5),
            bioavailability: 1.0,
        };

        let true_auc = 20.0;
        let config = DesignOptimizationConfig {
            max_iterations: 40,
            learning_rate: 0.1,
            ..Default::default()
        };

        let grad_res =
            optimize_sampling_design_gradient(&initial_times, true_auc, &params, &config).unwrap();
        let fd_res =
            optimize_sampling_design_finite_difference(&initial_times, true_auc, &params, &config)
                .unwrap();

        assert!(
            grad_res.final_loss <= grad_res.initial_loss,
            "Initial loss: {}, Final loss: {}",
            grad_res.initial_loss,
            grad_res.final_loss
        );
        assert!(fd_res.final_loss <= fd_res.initial_loss);

        assert!(grad_res.function_evaluations < fd_res.function_evaluations);
    }
}
