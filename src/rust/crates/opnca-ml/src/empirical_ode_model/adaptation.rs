//! Batched test-time latent adaptation for empirical neural ODEs.
//!
//! Under a frozen learned ODE prior, test-time adaptation optimizes the low-dimensional
//! latent vector `w` for each profile in a batch to minimize observation reconstruction error.
//! Because the ODE derivative field is frozen, the resulting continuous curve is strictly
//! constrained to valid pharmacokinetic dynamics without overfitting noise or requiring
//! structural parameter estimation.

use burn::prelude::*;
use burn::tensor::backend::AutodiffBackend;
use burn::tensor::ElementConversion;
use serde::{Deserialize, Serialize};

use super::{EmpiricalNeuralOde, EmpiricalOdeInput};
use crate::MlError;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct LatentAdaptationConfig {
    /// Number of gradient steps for test-time latent adaptation. Default 20.
    #[serde(default = "default_adaptation_steps")]
    pub steps: usize,
    /// Learning rate for latent optimization. Default 0.05.
    #[serde(default = "default_adaptation_learning_rate")]
    pub learning_rate: f64,
    /// L2 regularization weight penalizing deviation from encoder prior w0. Default 0.01.
    #[serde(default = "default_prior_regularization_weight")]
    pub prior_regularization_weight: f64,
    /// Early stopping loss delta tolerance. Default 1e-4.
    #[serde(default = "default_early_stopping_tolerance")]
    pub early_stopping_tolerance: f64,
    /// Huber loss delta for robust log-residual penalty. Default 0.5.
    #[serde(default = "default_huber_delta")]
    pub huber_delta: f32,
    /// Relative weight of linear scale-normalized error in joint loss [0.0, 1.0]. Default 0.5 (equal balance).
    #[serde(default = "default_linear_loss_weight")]
    pub linear_loss_weight: f32,
    /// Whether test-time adaptation is enabled. Default true.
    #[serde(default = "default_enabled")]
    pub enabled: bool,
}

const fn default_adaptation_steps() -> usize {
    80
}

const fn default_adaptation_learning_rate() -> f64 {
    0.08
}

const fn default_prior_regularization_weight() -> f64 {
    0.001
}

const fn default_early_stopping_tolerance() -> f64 {
    1e-6
}

const fn default_huber_delta() -> f32 {
    0.5
}

const fn default_linear_loss_weight() -> f32 {
    0.5
}

const fn default_enabled() -> bool {
    true
}

impl Default for LatentAdaptationConfig {
    fn default() -> Self {
        Self {
            steps: default_adaptation_steps(),
            learning_rate: default_adaptation_learning_rate(),
            prior_regularization_weight: default_prior_regularization_weight(),
            early_stopping_tolerance: default_early_stopping_tolerance(),
            huber_delta: default_huber_delta(),
            linear_loss_weight: default_linear_loss_weight(),
            enabled: default_enabled(),
        }
    }
}

impl LatentAdaptationConfig {
    pub fn validate(&self) -> Result<(), MlError> {
        if !self.learning_rate.is_finite()
            || self.learning_rate <= 0.0
            || !self.prior_regularization_weight.is_finite()
            || self.prior_regularization_weight < 0.0
            || !self.early_stopping_tolerance.is_finite()
            || self.early_stopping_tolerance < 0.0
            || !self.huber_delta.is_finite()
            || self.huber_delta <= 0.0
            || !self.linear_loss_weight.is_finite()
            || self.linear_loss_weight < 0.0
            || self.linear_loss_weight > 1.0
        {
            return Err(MlError::InvalidRequest(
                "invalid latent adaptation configuration parameters".into(),
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct AdaptationTelemetry {
    pub initial_loss: f32,
    pub final_loss: f32,
    pub steps_taken: usize,
    pub loss_reduction_pct: f32,
}

/// Adapt latent vectors for a batch of profiles to match observed quantifiable points.
pub fn adapt_latents_batched<B: AutodiffBackend>(
    model: &EmpiricalNeuralOde<B>,
    pooled: Tensor<B, 2>,
    initial_latent: Tensor<B, 2>,
    input: &EmpiricalOdeInput<B>,
    observed_log: Tensor<B, 2>,
    observed_weight: Tensor<B, 2>,
    config: &LatentAdaptationConfig,
) -> Result<(Tensor<B, 2>, AdaptationTelemetry), MlError> {
    config.validate()?;
    if !config.enabled || config.steps == 0 {
        return Ok((
            initial_latent,
            AdaptationTelemetry {
                initial_loss: 0.0,
                final_loss: 0.0,
                steps_taken: 0,
                loss_reduction_pct: 0.0,
            },
        ));
    }

    let raw_inner = initial_latent.inner();
    let prior_latent = Tensor::<B, 2>::from_inner(raw_inner.clone());
    let mut current_latent = Tensor::<B, 2>::from_inner(raw_inner).require_grad();
    let mut initial_loss_val: Option<f32> = None;
    let mut prev_loss_val = f32::INFINITY;
    let mut final_loss_val = 0.0f32;
    let mut steps_taken = 0;

    // Adam optimizer moments
    let mut m = Tensor::<B, 2>::zeros_like(&current_latent);
    let mut v = Tensor::<B, 2>::zeros_like(&current_latent);
    let beta1 = 0.9f32;
    let beta2 = 0.999f32;
    let eps = 1e-8f32;
    let lr = config.learning_rate as f32;

    for step in 0..config.steps {
        let output = model.solve_from_latent(pooled.clone(), current_latent.clone(), input);
        let predicted = output.clean_concentration.clamp_min(1e-12);
        let predicted_log = predicted.clone().log();
        let log_residual = predicted_log - observed_log.clone();

        // 1. Proportional / Log-Residual Robust Penalty
        let sigma = 0.12f32;
        let scaled_log_sq = (log_residual / sigma).powf_scalar(2.0);
        let robust_log = ((Tensor::ones_like(&scaled_log_sq) + scaled_log_sq.clone()).sqrt()
            - Tensor::ones_like(&scaled_log_sq))
            * 2.0;

        // 2. Scale-Normalized Linear Residual Robust Penalty
        let scale = input.concentration_scale.clone().clamp_min(1e-6);
        let observed_linear = observed_log.clone().exp();
        let linear_residual = (predicted - observed_linear) / scale;
        let scaled_lin_sq = (linear_residual / sigma).powf_scalar(2.0);
        let robust_lin = ((Tensor::ones_like(&scaled_lin_sq) + scaled_lin_sq.clone()).sqrt()
            - Tensor::ones_like(&scaled_lin_sq))
            * 2.0;

        // 3. Clean Joint Likelihood (configured log/linear balance)
        let w_lin = config.linear_loss_weight;
        let joint_pointwise = robust_log * (1.0 - w_lin) + robust_lin * w_lin;
        let obs_loss = (joint_pointwise * observed_weight.clone()).sum_dim(1).sum();

        // Empirical Bayes (EBE) prior shrinkage: eta^T Omega^-1 eta
        let lat_dim = current_latent.dims()[1];
        let omega_diag = vec![1.0f32; lat_dim];
        let omega_tensor = Tensor::from_data(
            burn::tensor::TensorData::new(omega_diag, [1, lat_dim]),
            &current_latent.device(),
        );
        let eta_sq = (current_latent.clone() - prior_latent.clone()).powf_scalar(2.0);
        let prior_loss =
            (eta_sq / omega_tensor).sum_dim(1).sum() * (config.prior_regularization_weight as f32);

        let total_loss = obs_loss + prior_loss;
        let loss_scalar: f32 = total_loss.clone().into_scalar().elem();

        if !loss_scalar.is_finite() {
            break;
        }

        if initial_loss_val.is_none() {
            initial_loss_val = Some(loss_scalar);
        }
        final_loss_val = loss_scalar;
        steps_taken = step + 1;

        if (prev_loss_val - loss_scalar).abs() < config.early_stopping_tolerance as f32 && step > 10
        {
            break;
        }
        prev_loss_val = loss_scalar;

        let grads = total_loss.backward();
        if let Some(grad) = current_latent.grad(&grads) {
            let t = (step + 1) as i32;
            let grad_val = Tensor::<B, 2>::from_inner(grad);
            m = m * beta1 + grad_val.clone() * (1.0 - beta1);
            v = v * beta2 + grad_val.powf_scalar(2.0) * (1.0 - beta2);
            let m_hat = m.clone() / (1.0 - beta1.powi(t));
            let v_hat = v.clone() / (1.0 - beta2.powi(t));
            let step_update = m_hat / (v_hat.sqrt() + eps) * lr;
            let updated = current_latent.inner() - step_update.inner();
            current_latent = Tensor::from_inner(updated).require_grad();
        } else {
            break;
        }
    }

    let initial_loss = initial_loss_val.unwrap_or(final_loss_val);
    let loss_reduction_pct = if initial_loss > 1e-6 {
        ((initial_loss - final_loss_val) / initial_loss * 100.0).max(0.0)
    } else {
        0.0
    };

    Ok((
        current_latent,
        AdaptationTelemetry {
            initial_loss,
            final_loss: final_loss_val,
            steps_taken,
            loss_reduction_pct,
        },
    ))
}
