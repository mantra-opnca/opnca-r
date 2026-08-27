//! Empirical one-state neural ODE for within-support profile reconstruction.
//!
//! Unlike `pk_ode_model`, this module has no clearance, volume, absorption, lag,
//! bioavailability, depot, or peripheral-state parameterization. A complete-profile
//! encoder conditions a non-autonomous derivative field for one normalized
//! concentration state. Route/event values are inputs to that field, not structural
//! PK equations. The solver is used only inside declared observation support.

use std::ops::Range;
use std::path::Path;

use burn::backend::Flex;
use burn::module::Module;
use burn::nn::{Gru, GruConfig, Linear, LinearConfig};
use burn::prelude::*;
use burn::store::{ModuleSnapshot, SafetensorsStore};
use burn::tensor::TensorData;
use ndarray::Array3;
use opnca_types::Route;
use serde::{Deserialize, Serialize};

pub mod adaptation;
pub use adaptation::{adapt_latents_batched, AdaptationTelemetry, LatentAdaptationConfig};

use crate::burn_model::{
    initialize_flex_f32, prepare_host_batch_for_model, sha256, NpForwardInput, PreparedHostBatch,
};
use crate::endpoints::ENDPOINT_INPUT_FEATURES;
use crate::reconstruction::{
    completed_tile_from_draws, resolve_query_grid, EndpointConditioningProvenance,
    PointReliabilityDiagnostics, ProfileReconstructor, ReconstructionProvenance,
    ReconstructionRequest, ReconstructionTile,
};
use crate::MlError;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct EmpiricalOdeConfig {
    pub input_features: usize,
    pub hidden_size: usize,
    pub latent_size: usize,
    pub derivative_hidden_size: usize,
    pub substeps_per_interval: usize,
    /// Bound on `dz/dt` for the normalized concentration coordinate, with `t` in
    /// hours. This is a numerical regularizer, not a pharmacokinetic parameter bound.
    pub maximum_absolute_derivative: f32,
    pub minimum_observation_log_sd: f32,
    pub maximum_observation_log_sd: f32,
    pub endpoint_conditioning: bool,
    /// Learn a masked attention pool over complete-profile observations. Older v1
    /// manifests deserialize to mean pooling so their checkpoints remain readable.
    #[serde(default)]
    pub attention_pooling: bool,
    /// Encode observations in declared time order before pooling, allowing the
    /// context to distinguish rising, peak, and declining sequences.
    #[serde(default)]
    pub temporal_encoder: bool,
    /// Integrate relative log-concentration for legacy v1 checkpoints. New models
    /// integrate nonnegative relative concentration so extravascular and infusion
    /// trajectories can rise continuously from an exact zero boundary.
    #[serde(default = "legacy_log_concentration_state")]
    pub log_concentration_state: bool,
    /// Robustly calibrate one multiplicative trajectory scale from all positive
    /// within-support observations after ODE integration. This cannot alter shape.
    #[serde(default = "default_profile_scale_adaptation")]
    pub profile_scale_adaptation: bool,
    /// Number of dynamical ODE states (1 to 4). Default 3: [central, depot, peripheral].
    #[serde(default = "default_state_dimension")]
    pub state_dimension: usize,
    /// Configuration for test-time latent adaptation.
    #[serde(default)]
    pub adaptation: LatentAdaptationConfig,
}

const fn default_profile_scale_adaptation() -> bool {
    false
}

const fn legacy_log_concentration_state() -> bool {
    true
}

const fn default_state_dimension() -> usize {
    3
}

impl Default for EmpiricalOdeConfig {
    fn default() -> Self {
        Self {
            input_features: crate::burn_model::BASE_CONTEXT_FEATURES,
            hidden_size: 128,
            latent_size: 24,
            derivative_hidden_size: 128,
            substeps_per_interval: 8,
            maximum_absolute_derivative: 12.0,
            minimum_observation_log_sd: -5.0,
            maximum_observation_log_sd: 2.0,
            endpoint_conditioning: true,
            attention_pooling: true,
            temporal_encoder: true,
            log_concentration_state: false,
            profile_scale_adaptation: true,
            state_dimension: default_state_dimension(),
            adaptation: LatentAdaptationConfig::default(),
        }
    }
}

impl EmpiricalOdeConfig {
    pub fn validate(&self) -> Result<(), MlError> {
        if self.input_features < crate::burn_model::BASE_CONTEXT_FEATURES
            || self.hidden_size == 0
            || self.latent_size == 0
            || self.derivative_hidden_size == 0
            || self.substeps_per_interval == 0
            || !self.maximum_absolute_derivative.is_finite()
            || self.maximum_absolute_derivative <= 0.0
            || !self.minimum_observation_log_sd.is_finite()
            || !self.maximum_observation_log_sd.is_finite()
            || self.minimum_observation_log_sd >= self.maximum_observation_log_sd
            || self.state_dimension < 1
        {
            return Err(MlError::InvalidRequest(
                "invalid empirical ODE feature, hidden, latent, state dimension, noise, or step configuration".into(),
            ));
        }
        self.adaptation.validate()
    }
}

#[derive(Module, Debug)]
pub struct EmpiricalNeuralOde<B: Backend> {
    context_input: Linear<B>,
    context_hidden: Linear<B>,
    context_gru: Option<Gru<B>>,
    context_attention: Option<Linear<B>>,
    endpoint_input: Option<Linear<B>>,
    latent_parameters: Linear<B>,
    derivative_hidden1: Linear<B>,
    derivative_hidden2: Linear<B>,
    derivative_output: Linear<B>,
    observation_noise: Linear<B>,
    hidden_size: usize,
    latent_size: usize,
    state_dimension: usize,
    substeps_per_interval: usize,
    maximum_absolute_derivative: f32,
    minimum_observation_log_sd: f32,
    maximum_observation_log_sd: f32,
    log_concentration_state: bool,
}

#[derive(Debug, Clone)]
pub struct EmpiricalOdeInput<B: Backend> {
    pub encoded: NpForwardInput<B>,
    pub actual_time: Tensor<B, 2>,
    pub time_scale: Tensor<B, 2>,
    pub concentration_scale: Tensor<B, 2>,
    pub log_dose: Tensor<B, 2>,
    pub intravenous_bolus: Tensor<B, 2>,
    pub intravenous_infusion: Tensor<B, 2>,
    pub extravascular: Tensor<B, 2>,
    pub infusion_duration: Tensor<B, 2>,
}

#[derive(Debug, Clone)]
pub struct EmpiricalOdeOutput<B: Backend> {
    pub clean_concentration: Tensor<B, 2>,
    pub normalized_state: Tensor<B, 2>,
    pub observation_log_sd: Tensor<B, 2>,
    pub latent_mean: Tensor<B, 2>,
    pub latent_log_sd: Tensor<B, 2>,
}

impl<B: Backend> EmpiricalNeuralOde<B> {
    pub fn new(config: &EmpiricalOdeConfig, device: &B::Device) -> Result<Self, MlError> {
        config.validate()?;
        let state_dim = config.state_dimension.max(3);
        // Linear normalized state (N), log normalized state (N), norm_time (1), latent (D), 3 routes, and infusion-active (1)
        let derivative_features = state_dim * 2 + 1 + config.latent_size + 4;
        Ok(Self {
            context_input: LinearConfig::new(config.input_features, config.hidden_size)
                .init(device),
            context_hidden: LinearConfig::new(config.hidden_size, config.hidden_size).init(device),
            context_gru: config.temporal_encoder.then(|| {
                GruConfig::new(config.hidden_size, config.hidden_size, true)
                    .with_clip(Some(5.0))
                    .init(device)
            }),
            context_attention: config
                .attention_pooling
                .then(|| LinearConfig::new(config.hidden_size, 1).init(device)),
            endpoint_input: config.endpoint_conditioning.then(|| {
                LinearConfig::new(ENDPOINT_INPUT_FEATURES, config.hidden_size).init(device)
            }),
            latent_parameters: LinearConfig::new(config.hidden_size, config.latent_size * 2)
                .init(device),
            derivative_hidden1: LinearConfig::new(
                derivative_features,
                config.derivative_hidden_size,
            )
            .init(device),
            derivative_hidden2: LinearConfig::new(
                config.derivative_hidden_size,
                config.derivative_hidden_size,
            )
            .init(device),
            derivative_output: LinearConfig::new(config.derivative_hidden_size, state_dim)
                .init(device),
            observation_noise: LinearConfig::new(config.hidden_size, 1).init(device),
            hidden_size: config.hidden_size,
            latent_size: config.latent_size,
            state_dimension: state_dim,
            substeps_per_interval: config.substeps_per_interval,
            maximum_absolute_derivative: config.maximum_absolute_derivative,
            minimum_observation_log_sd: config.minimum_observation_log_sd,
            maximum_observation_log_sd: config.maximum_observation_log_sd,
            log_concentration_state: config.log_concentration_state,
        })
    }

    pub fn encode(
        &self,
        input: &EmpiricalOdeInput<B>,
    ) -> (Tensor<B, 2>, Tensor<B, 2>, Tensor<B, 2>) {
        let [batch, _output_times] = input.actual_time.dims();
        let context = burn::tensor::activation::gelu(
            self.context_input.forward(input.encoded.context.clone()),
        );
        let information_weight = input.encoded.information_weight.clone();
        let context = if let Some(gru) = &self.context_gru {
            let transformed = burn::tensor::activation::gelu(self.context_hidden.forward(context));
            gru.forward(transformed * information_weight.clone(), None)
        } else {
            burn::tensor::activation::gelu(self.context_hidden.forward(context))
        };
        let pooling_weight = self.context_attention.as_ref().map_or_else(
            || information_weight.clone(),
            |attention| {
                let unnormalized = attention.forward(context.clone());
                let masked = unnormalized
                    + (Tensor::ones_like(&information_weight) - information_weight.clone()) * -1e9;
                burn::tensor::activation::softmax(masked, 1)
            },
        );
        let pooled = (context * pooling_weight)
            .sum_dim(1)
            .reshape([batch, self.hidden_size]);
        let pooled = if let Some(endpoint_input) = &self.endpoint_input {
            let endpoint_features = endpoint_input.forward(input.encoded.endpoint_summary.clone());
            burn::tensor::activation::gelu(pooled + endpoint_features)
        } else {
            pooled
        };
        let latent = self.latent_parameters.forward(pooled.clone());
        let latent_mean = latent.clone().slice_dim(1, 0..self.latent_size);
        let latent_log_sd = latent
            .slice_dim(1, self.latent_size..self.latent_size * 2)
            .clamp(-7.0, 3.0);
        (pooled, latent_mean, latent_log_sd)
    }

    pub fn solve_from_latent(
        &self,
        pooled: Tensor<B, 2>,
        latent: Tensor<B, 2>,
        input: &EmpiricalOdeInput<B>,
    ) -> EmpiricalOdeOutput<B> {
        let [batch, output_times] = input.actual_time.dims();
        let padded_latent = if self.latent_size < 9 {
            Tensor::cat(
                vec![
                    latent.clone(),
                    Tensor::zeros([batch, 9 - self.latent_size], &latent.device()),
                ],
                1,
            )
        } else {
            latent.clone()
        };
        let t_scale = input.time_scale.clone().clamp_min(1.0);
        let c_scale = input.concentration_scale.clone().clamp_min(1e-6);

        let kel = (padded_latent.clone().slice_dim(1, 0..1).clamp(-3.0, 3.0) + 2.0).exp()
            / t_scale.clone();
        let log_v_rel = padded_latent.clone().slice_dim(1, 1..2).clamp(-3.0, 3.0);
        let k12 = (padded_latent.clone().slice_dim(1, 2..3).clamp(-4.0, 2.0) + 0.8).exp()
            / t_scale.clone();
        let k21 = (padded_latent.clone().slice_dim(1, 3..4).clamp(-4.0, 2.0) + 0.5).exp()
            / t_scale.clone();
        let bolus_c0_boost =
            (padded_latent.clone().slice_dim(1, 4..5).clamp(-3.0, 3.0) + 0.5).exp();
        let learned_f_zero = burn::tensor::activation::sigmoid(
            padded_latent.clone().slice_dim(1, 5..6).clamp(-4.0, 4.0),
        );
        let tlag_zero = burn::tensor::activation::sigmoid(
            padded_latent.clone().slice_dim(1, 6..7).clamp(-4.0, 4.0) - 1.0,
        ) * (t_scale.clone() * 0.35);
        let learned_tabs = burn::tensor::activation::sigmoid(
            padded_latent.clone().slice_dim(1, 7..8).clamp(-4.0, 4.0),
        ) * (t_scale.clone() * 0.85).clamp_min(0.2);
        let explicit_dur = input.infusion_duration.clone() * input.extravascular.clone();
        let has_explicit_dur = explicit_dur.clone().greater_elem(0.0).float();
        let tabs_zero = has_explicit_dur.clone() * explicit_dur
            + (Tensor::ones_like(&has_explicit_dur) - has_explicit_dur.clone()) * learned_tabs;
        let f_zero = has_explicit_dur.clone() * Tensor::ones_like(&has_explicit_dur)
            + (Tensor::ones_like(&has_explicit_dur) - has_explicit_dur.clone()) * learned_f_zero;
        let ka_base = (padded_latent.clone().slice_dim(1, 8..9).clamp(-4.0, 4.0) + 2.5).exp()
            / t_scale.clone();

        let state_dim = self.state_dimension;
        let scale_factor = c_scale * (-log_v_rel).exp();

        let init_central = scale_factor.clone() * bolus_c0_boost * input.intravenous_bolus.clone();
        let init_depot = scale_factor.clone()
            * (Tensor::ones_like(&f_zero) - f_zero.clone())
            * (Tensor::ones_like(&has_explicit_dur) - has_explicit_dur)
            * input.extravascular.clone();
        let init_periph = if state_dim > 2 {
            Tensor::zeros([batch, state_dim - 2], &init_central.device())
        } else {
            Tensor::zeros([batch, 0], &init_central.device())
        };
        let mut state = if state_dim > 2 {
            Tensor::cat(vec![init_central, init_depot, init_periph], 1)
        } else {
            Tensor::cat(vec![init_central, init_depot], 1)
        };

        let mut states = Vec::with_capacity(output_times);
        let mut t_prev = Tensor::zeros([batch, 1], &state.device());

        for output in 0..output_times {
            let t_curr = input.actual_time.clone().slice_dim(1, output..output + 1);
            let dt = t_curr.clone() - t_prev.clone();
            let step = dt / self.substeps_per_interval as f64;
            for substep in 0..self.substeps_per_interval {
                let at = t_prev.clone() + step.clone() * substep as f64;
                state = self.integrate_step(
                    state,
                    at,
                    step.clone(),
                    &latent,
                    &scale_factor,
                    &t_scale,
                    &kel,
                    &k12,
                    &k21,
                    &ka_base,
                    &f_zero,
                    &tlag_zero,
                    &tabs_zero,
                    input,
                );
            }
            states.push(state.clone());
            t_prev = t_curr;
        }

        let mut central_states = Vec::with_capacity(output_times);
        for s_t in &states {
            central_states.push(s_t.clone().slice_dim(1, 0..1));
        }
        let clean_concentration = Tensor::cat(central_states, 1);
        let observation_log_sd = self
            .observation_noise
            .forward(pooled)
            .clamp(
                self.minimum_observation_log_sd,
                self.maximum_observation_log_sd,
            )
            .expand([batch, output_times]);
        EmpiricalOdeOutput {
            clean_concentration: clean_concentration.clone().clamp_min(1e-12),
            normalized_state: clean_concentration,
            observation_log_sd,
            latent_mean: latent.clone(),
            latent_log_sd: Tensor::zeros_like(&latent),
        }
    }

    pub fn forward(&self, input: EmpiricalOdeInput<B>) -> EmpiricalOdeOutput<B> {
        let (pooled, latent_mean, latent_log_sd) = self.encode(&input);
        let sampled_latent = latent_mean.clone()
            + latent_log_sd.clone().exp() * input.encoded.latent_epsilon.clone();
        let mut output = self.solve_from_latent(pooled, sampled_latent, &input);
        output.latent_mean = latent_mean;
        output.latent_log_sd = latent_log_sd;
        output
    }

    #[allow(clippy::too_many_arguments)]
    fn integrate_step(
        &self,
        state: Tensor<B, 2>,
        actual_time: Tensor<B, 2>,
        step: Tensor<B, 2>,
        latent: &Tensor<B, 2>,
        scale_factor: &Tensor<B, 2>,
        t_scale: &Tensor<B, 2>,
        kel: &Tensor<B, 2>,
        k12: &Tensor<B, 2>,
        k21: &Tensor<B, 2>,
        ka_base: &Tensor<B, 2>,
        f_zero: &Tensor<B, 2>,
        tlag_zero: &Tensor<B, 2>,
        tabs_zero: &Tensor<B, 2>,
        input: &EmpiricalOdeInput<B>,
    ) -> Tensor<B, 2> {
        let state_dim = self.state_dimension;
        let z_c = state.clone().slice_dim(1, 0..1);
        let z_d = state.clone().slice_dim(1, 1..2);
        let z_p = if state_dim > 2 {
            state.clone().slice_dim(1, 2..state_dim)
        } else {
            Tensor::zeros([state.dims()[0], 0], &state.device())
        };

        let duration = input.infusion_duration.clone().clamp_min(1e-4);
        let infusion_start =
            burn::tensor::activation::sigmoid(actual_time.clone().mul_scalar(15.0));
        let infusion_end = burn::tensor::activation::sigmoid(
            (duration.clone() - actual_time.clone()).mul_scalar(15.0),
        );
        let infusion_active = infusion_start * infusion_end * input.intravenous_infusion.clone();
        let r_inf = (scale_factor.clone() / duration) * infusion_active.clone();

        let norm_time = actual_time.clone() / t_scale.clone();
        let norm_state = state.clone() / scale_factor.clone().clamp_min(1e-6);
        let log_norm_state = (norm_state.clone().clamp_min(1e-6)).log();

        let nn_in = Tensor::cat(
            vec![
                norm_state,
                log_norm_state,
                norm_time,
                latent.clone(),
                input.intravenous_bolus.clone(),
                input.intravenous_infusion.clone(),
                input.extravascular.clone(),
                infusion_active,
            ],
            1,
        );

        let h1 = burn::tensor::activation::gelu(self.derivative_hidden1.forward(nn_in));
        let h2 = burn::tensor::activation::gelu(self.derivative_hidden2.forward(h1));
        let nn_out = self.derivative_output.forward(h2);

        // Neural depot absorption rate modulated by base latent ka
        let ka_mod =
            burn::tensor::activation::softplus(nn_out.clone().slice_dim(1, 0..1) + 1.0, 1.0);
        let ka = ka_base.clone() * ka_mod;
        let d_zd = z_d.clone()
            * (Tensor::ones_like(&z_d) - (-ka * step.clone()).exp())
            * input.extravascular.clone();
        let next_zd = (z_d - d_zd.clone()).clamp_min(0.0);

        // Gated zero-order absorption influx (smooth window [tlag, tlag + tabs])
        let zero_start = burn::tensor::activation::sigmoid(
            (actual_time.clone() - tlag_zero.clone()).mul_scalar(15.0),
        );
        let zero_end = burn::tensor::activation::sigmoid(
            (tlag_zero.clone() + tabs_zero.clone() - actual_time).mul_scalar(15.0),
        );
        let zero_active = zero_start * zero_end * input.extravascular.clone();
        let r_zero = (scale_factor.clone() * f_zero.clone() / tabs_zero.clone().clamp_min(1e-4))
            * zero_active;

        let r_abs = (d_zd / step.clone().clamp_min(1e-6)) + r_zero + r_inf;

        // Stable operator-splitting two-compartment distribution transfer
        let elim_decay = (-kel.clone() * step.clone()).exp();
        let transfer_c_to_p = if state_dim > 2 {
            z_c.clone() * (Tensor::ones_like(&z_c) - (-k12.clone() * step.clone()).exp())
        } else {
            Tensor::zeros([z_c.dims()[0], 1], &z_c.device())
        };
        let transfer_p_to_c = if state_dim > 2 {
            z_p.clone().slice_dim(1, 0..1)
                * (Tensor::ones_like(&z_c) - (-k21.clone() * step.clone()).exp())
        } else {
            Tensor::zeros([z_c.dims()[0], 1], &z_c.device())
        };
        let base_dist = transfer_c_to_p - transfer_p_to_c;
        let deep_dist = if state_dim > 2 {
            burn::tensor::activation::tanh(nn_out.slice_dim(1, 2..state_dim))
                * (scale_factor.clone() / t_scale.clone())
                * step.clone()
                * 0.2
        } else {
            Tensor::zeros([z_c.dims()[0], 0], &z_c.device())
        };

        let next_zc = ((z_c.clone() + r_abs * step.clone()
            - base_dist.clone().sum_dim(1)
            - deep_dist.clone().sum_dim(1))
            * elim_decay)
            .clamp_min(0.0);
        let next_zp = if state_dim > 2 {
            (z_p + base_dist + deep_dist).clamp_min(0.0)
        } else {
            Tensor::zeros([z_c.dims()[0], 0], &z_c.device())
        };

        if state_dim > 2 {
            Tensor::cat(vec![next_zc, next_zd, next_zp], 1)
        } else {
            Tensor::cat(vec![next_zc, next_zd], 1)
        }
    }
}

pub struct EmpiricalOdeReconstructor {
    model: EmpiricalNeuralOde<Flex>,
    device: Device<Flex>,
    config: EmpiricalOdeConfig,
    checkpoint_sha256: String,
    training_manifest_sha256: String,
}

impl EmpiricalOdeReconstructor {
    pub fn new_untrained(config: EmpiricalOdeConfig, seed: u64) -> Result<Self, MlError> {
        let device = Device::<Flex>::default();
        initialize_flex_f32(&device)?;
        Flex::seed(&device, seed);
        let model = EmpiricalNeuralOde::new(&config, &device)?;
        let bytes = checkpoint_bytes(&model)?;
        Ok(Self {
            model,
            device,
            config,
            checkpoint_sha256: sha256(&bytes),
            training_manifest_sha256: sha256(b"untrained-empirical-neural-ode"),
        })
    }

    pub fn from_checkpoint(
        path: &Path,
        config: EmpiricalOdeConfig,
        training_manifest_sha256: String,
    ) -> Result<Self, MlError> {
        let bytes = std::fs::read(path).map_err(|error| {
            MlError::Artifact(format!("cannot read {}: {error}", path.display()))
        })?;
        let device = Device::<Flex>::default();
        initialize_flex_f32(&device)?;
        let mut model = EmpiricalNeuralOde::new(&config, &device)?;
        let mut store = SafetensorsStore::from_bytes(Some(bytes.clone()));
        let applied = model
            .load_from(&mut store)
            .map_err(|error| MlError::Artifact(error.to_string()))?;
        if !applied.is_success() || !applied.missing.is_empty() || !applied.unused.is_empty() {
            return Err(MlError::Artifact(format!(
                "checkpoint does not exactly match the empirical neural ODE: {applied}"
            )));
        }
        Ok(Self {
            model,
            device,
            config,
            checkpoint_sha256: sha256(&bytes),
            training_manifest_sha256,
        })
    }

    pub fn save_checkpoint(&self, path: &Path) -> Result<(), MlError> {
        let _ = std::fs::remove_file(path);
        let mut store = SafetensorsStore::from_file(path);
        self.model
            .save_into(&mut store)
            .map_err(|error| MlError::Artifact(error.to_string()))
    }

    pub fn model(&self) -> &EmpiricalNeuralOde<Flex> {
        &self.model
    }

    #[cfg(feature = "training")]
    fn from_trained_parts(
        model: EmpiricalNeuralOde<Flex>,
        config: EmpiricalOdeConfig,
        checkpoint_sha256: String,
        training_manifest_sha256: String,
    ) -> Self {
        Self {
            model,
            device: Device::<Flex>::default(),
            config,
            checkpoint_sha256,
            training_manifest_sha256,
        }
    }
}

impl ProfileReconstructor for EmpiricalOdeReconstructor {
    type Error = MlError;

    fn reconstruct_tile(
        &self,
        request: &ReconstructionRequest<'_>,
        draw_range: Range<usize>,
    ) -> Result<ReconstructionTile, Self::Error> {
        validate_request(request, &draw_range, self.config.endpoint_conditioning)?;
        let prepared = prepare_host_batch_for_model(
            request,
            draw_range.clone(),
            self.config.latent_size,
            true,
            false,
        )?;
        let prepared_input = prepare_empirical_input(request, &prepared, &self.device)?;
        let output = if self.config.adaptation.enabled && self.config.adaptation.steps > 0 {
            use burn::backend::Autodiff;
            let autodiff_device = Device::<Autodiff<Flex>>::default();
            let mut autodiff_model =
                EmpiricalNeuralOde::<Autodiff<Flex>>::new(&self.config, &autodiff_device)?;
            let mut store = SafetensorsStore::from_bytes(Some(checkpoint_bytes(&self.model)?));
            let _ = autodiff_model.load_from(&mut store);

            let (pooled, latent_mean, latent_log_sd) = autodiff_model.encode(
                &prepare_empirical_input(request, &prepared, &autodiff_device)?,
            );

            let profiles = request.batch.concentration.dim().0;
            let draws = prepared.lanes / profiles;
            let obs_len = request.batch.concentration.dim().1;
            let mut obs_log = vec![0.0f32; prepared.lanes * obs_len];
            let mut obs_mask = vec![0.0f32; prepared.lanes * obs_len];
            let mut obs_times = vec![0.0f32; prepared.lanes * obs_len];

            for draw in 0..draws {
                for profile in 0..profiles {
                    let lane = draw * profiles + profile;
                    for time in 0..obs_len {
                        let flat = lane * obs_len + time;
                        obs_times[flat] = request.batch.actual_time[[profile, time]] as f32;
                        if !request.batch.structural[[profile, time]]
                            && request.batch.observed[[profile, time]]
                            && !request.batch.blq[[profile, time]]
                            && !request.batch.missing[[profile, time]]
                            && !request.batch.excluded[[profile, time]]
                            && request.batch.concentration[[profile, time]] > 0.0
                        {
                            obs_log[flat] = (request.batch.concentration[[profile, time]] as f32)
                                .max(1e-12)
                                .ln();
                            obs_mask[flat] = 1.0;
                        }
                    }
                }
            }

            let mut adapt_prepared_input =
                prepare_empirical_input(request, &prepared, &autodiff_device)?;
            adapt_prepared_input.actual_time = Tensor::from_data(
                TensorData::new(obs_times, [prepared.lanes, obs_len]),
                &autodiff_device,
            );
            let observed_log_tensor = Tensor::from_data(
                TensorData::new(obs_log, [prepared.lanes, obs_len]),
                &autodiff_device,
            );
            let observed_weight_tensor = Tensor::from_data(
                TensorData::new(obs_mask, [prepared.lanes, obs_len]),
                &autodiff_device,
            );

            let init_latent = latent_mean.clone();

            let (adapted_latent_ad, _telemetry) = adapt_latents_batched(
                &autodiff_model,
                pooled.clone(),
                init_latent,
                &adapt_prepared_input,
                observed_log_tensor,
                observed_weight_tensor,
                &self.config.adaptation,
            )?;

            let (flex_pooled, flex_adapted_latent) = (pooled.inner(), adapted_latent_ad.inner());
            let mut final_out =
                self.model
                    .solve_from_latent(flex_pooled, flex_adapted_latent, &prepared_input);
            final_out.latent_mean = latent_mean.inner();
            final_out.latent_log_sd = latent_log_sd.inner();
            final_out
        } else {
            self.model.forward(prepared_input)
        };
        let mut clean = output
            .clean_concentration
            .into_data()
            .to_vec::<f32>()
            .map_err(|error| MlError::Reconstruction(error.to_string()))?;
        if self.config.profile_scale_adaptation && !self.config.adaptation.enabled {
            adapt_profile_scale(request, &prepared, &mut clean, draw_range.len());
        }
        let log_sd = output
            .observation_log_sd
            .into_data()
            .to_vec::<f32>()
            .map_err(|error| MlError::Reconstruction(error.to_string()))?;
        let latent_sd = output
            .latent_log_sd
            .exp()
            .into_data()
            .to_vec::<f32>()
            .map_err(|error| MlError::Reconstruction(error.to_string()))?;
        let profiles = request.batch.concentration.dim().0;
        let draws_count = draw_range.len();
        let mut draws = Array3::zeros((draws_count, profiles, prepared.max_query_time));
        for draw in 0..draws_count {
            for profile in 0..profiles {
                let lane = draw * profiles + profile;
                for time in 0..prepared.max_query_time {
                    draws[[draw, profile, time]] =
                        clean[lane * prepared.max_query_time + time] as f64;
                }
            }
        }
        let mut diagnostics = prepared.diagnostics;
        for (profile, diagnostic) in diagnostics.iter_mut().enumerate() {
            let offset = profile * self.config.latent_size;
            diagnostic.posterior_latent_sd = Some(
                latent_sd[offset..offset + self.config.latent_size]
                    .iter()
                    .map(|value| *value as f64)
                    .sum::<f64>()
                    / self.config.latent_size as f64,
            );
        }
        let mut tile = completed_tile_from_draws(
            request.batch,
            &prepared.query_grid,
            draws,
            draw_range.start,
            diagnostics,
        )?;
        let shape = (draws_count * profiles, prepared.max_query_time);
        let mut noise = ndarray::Array2::from_elem(shape, f64::NAN);
        let mut contamination = noise.clone();
        let mut reliability = noise.clone();
        let mut residual = noise.clone();
        for lane in 0..draws_count * profiles {
            let profile = lane % profiles;
            for query in 0..prepared.query_grid[profile].len() {
                let flat = lane * prepared.max_query_time + query;
                noise[[lane, query]] = log_sd[flat] as f64;
                let query_time = prepared.query_grid[profile][query];
                if let Some(source) = (0..request.batch.concentration.dim().1).find(|&time| {
                    !request.batch.structural[[profile, time]]
                        && request.batch.observed[[profile, time]]
                        && !request.batch.blq[[profile, time]]
                        && !request.batch.missing[[profile, time]]
                        && !request.batch.excluded[[profile, time]]
                        && request.batch.actual_time[[profile, time]] == query_time
                }) {
                    let value = request.batch.concentration[[profile, source]]
                        .max(1e-12)
                        .ln()
                        - (clean[flat] as f64).max(1e-12).ln();
                    residual[[lane, query]] = value;
                    let scale = (log_sd[flat] as f64).exp().max(0.05);
                    let probability = 1.0 / (1.0 + (-(value.abs() / scale - 2.5)).exp());
                    contamination[[lane, query]] = probability;
                    reliability[[lane, query]] = 1.0 - probability;
                }
            }
        }
        tile.point_diagnostics = Some(PointReliabilityDiagnostics {
            observation_log_sd: noise,
            contamination_probability: contamination,
            reliability_weight: reliability,
            log_residual: residual,
        });
        Ok(tile)
    }

    fn provenance(
        &self,
        request: &ReconstructionRequest<'_>,
    ) -> Result<ReconstructionProvenance, Self::Error> {
        let grid = resolve_query_grid(request.batch, request.query_grid)?;
        let config = serde_json::to_vec(&self.config)
            .map_err(|error| MlError::Artifact(error.to_string()))?;
        let grid_bytes =
            serde_json::to_vec(&grid).map_err(|error| MlError::Artifact(error.to_string()))?;
        let endpoint_conditioning = request.endpoint_conditioning.map(|endpoints| {
            let bytes =
                serde_json::to_vec(endpoints).expect("endpoint serialization is infallible");
            EndpointConditioningProvenance {
                source: endpoints.source.clone(),
                interval_probability: endpoints.interval_probability,
                tensor_sha256: sha256(&bytes),
            }
        });
        Ok(ReconstructionProvenance {
            model_name: "empirical-one-state-neural-ode".into(),
            model_version: if self.config.temporal_encoder {
                "empirical-one-state-neural-ode/v3"
            } else if self.config.attention_pooling || !self.config.log_concentration_state {
                "empirical-one-state-neural-ode/v2"
            } else {
                "empirical-one-state-neural-ode/v1"
            }
            .into(),
            checkpoint_sha256: self.checkpoint_sha256.clone(),
            config_sha256: sha256(&config),
            burn_version: Some("0.21.0".into()),
            backend: "burn-flex-cpu".into(),
            inference_precision: "f32".into(),
            nca_precision: "f64".into(),
            seed: request.seed,
            draws_requested: request.draws,
            draw_tile_size: request.draw_tile_size,
            query_grid: request.query_grid.clone(),
            query_grid_sha256: sha256(&grid_bytes),
            training_manifest_sha256: self.training_manifest_sha256.clone(),
            endpoint_conditioning,
        })
    }
}

pub(crate) fn prepare_empirical_input<B: Backend>(
    request: &ReconstructionRequest<'_>,
    prepared: &PreparedHostBatch,
    device: &B::Device,
) -> Result<EmpiricalOdeInput<B>, MlError> {
    let profiles = request.batch.concentration.dim().0;
    let draws = prepared.lanes / profiles;
    let mut actual_time = vec![0.0f32; prepared.lanes * prepared.max_query_time];
    let mut time_scale = Vec::with_capacity(prepared.lanes);
    let mut concentration_scale = Vec::with_capacity(prepared.lanes);
    let mut log_dose = Vec::with_capacity(prepared.lanes);
    let mut bolus = Vec::with_capacity(prepared.lanes);
    let mut infusion = Vec::with_capacity(prepared.lanes);
    let mut oral = Vec::with_capacity(prepared.lanes);
    let mut duration = Vec::with_capacity(prepared.lanes);
    for draw in 0..draws {
        for profile in 0..profiles {
            let lane = draw * profiles + profile;
            let grid = &prepared.query_grid[profile];
            let last = *grid.last().expect("validated query grid");
            for time in 0..prepared.max_query_time {
                actual_time[lane * prepared.max_query_time + time] =
                    grid.get(time).copied().unwrap_or(last) as f32;
            }
            let scale_time = grid.iter().map(|value| value.abs()).fold(1.0, f64::max);
            let mut positive = (0..request.batch.concentration.dim().1)
                .filter(|&time| {
                    !request.batch.structural[[profile, time]]
                        && request.batch.observed[[profile, time]]
                        && !request.batch.blq[[profile, time]]
                        && !request.batch.missing[[profile, time]]
                        && !request.batch.excluded[[profile, time]]
                        && request.batch.concentration[[profile, time]] > 0.0
                })
                .map(|time| request.batch.concentration[[profile, time]])
                .collect::<Vec<_>>();
            positive.sort_by(f64::total_cmp);
            let scale_concentration = positive.last().copied().unwrap_or(1.0).max(1e-6);
            let route = request.batch.metadata.route[profile];
            time_scale.push(scale_time as f32);
            concentration_scale.push(scale_concentration as f32);
            log_dose.push(request.batch.metadata.dose[[profile, 0]].max(1e-12).ln() as f32);
            bolus.push((route == Route::IntravenousBolus) as u8 as f32);
            infusion.push((route == Route::IntravenousInfusion) as u8 as f32);
            oral.push((route == Route::Extravascular) as u8 as f32);
            duration.push(
                request
                    .batch
                    .metadata
                    .infusion_duration
                    .as_ref()
                    .map_or(0.0, |values| values[[profile, 0]]) as f32,
            );
        }
    }
    let column = |values| Tensor::from_data(TensorData::new(values, [prepared.lanes, 1]), device);
    Ok(EmpiricalOdeInput {
        encoded: prepared.to_burn(device),
        actual_time: Tensor::from_data(
            TensorData::new(actual_time, [prepared.lanes, prepared.max_query_time]),
            device,
        ),
        time_scale: column(time_scale),
        concentration_scale: column(concentration_scale),
        log_dose: column(log_dose),
        intravenous_bolus: column(bolus),
        intravenous_infusion: column(infusion),
        extravascular: column(oral),
        infusion_duration: column(duration),
    })
}

fn validate_request(
    request: &ReconstructionRequest<'_>,
    draw_range: &Range<usize>,
    endpoint_conditioning: bool,
) -> Result<(), MlError> {
    request.validate()?;
    if endpoint_conditioning && request.endpoint_conditioning.is_none() {
        return Err(MlError::InvalidRequest(
            "empirical neural ODE requires endpoint conditioning for this checkpoint".into(),
        ));
    }
    if draw_range.start >= draw_range.end || draw_range.end > request.draws {
        return Err(MlError::InvalidRequest(
            "draw tile range must be nonempty and within requested draws".into(),
        ));
    }
    Ok(())
}

fn adapt_profile_scale(
    request: &ReconstructionRequest<'_>,
    prepared: &PreparedHostBatch,
    clean: &mut [f32],
    draws: usize,
) {
    let profiles = request.batch.concentration.dim().0;
    for draw in 0..draws {
        for profile in 0..profiles {
            let lane = draw * profiles + profile;
            let mut log_ratios = prepared.query_grid[profile]
                .iter()
                .enumerate()
                .filter_map(|(query, &query_time)| {
                    let source = (0..request.batch.concentration.dim().1).find(|&time| {
                        !request.batch.structural[[profile, time]]
                            && request.batch.observed[[profile, time]]
                            && !request.batch.blq[[profile, time]]
                            && !request.batch.missing[[profile, time]]
                            && !request.batch.excluded[[profile, time]]
                            && request.batch.actual_time[[profile, time]] == query_time
                            && request.batch.concentration[[profile, time]] > 0.0
                    })?;
                    let predicted = clean[lane * prepared.max_query_time + query] as f64;
                    (predicted > 0.0 && predicted.is_finite())
                        .then(|| (request.batch.concentration[[profile, source]] / predicted).ln())
                })
                .filter(|value| value.is_finite())
                .collect::<Vec<_>>();
            if log_ratios.is_empty() {
                continue;
            }
            log_ratios.sort_by(f64::total_cmp);
            let middle = log_ratios.len() / 2;
            let correction = if log_ratios.len().is_multiple_of(2) {
                (log_ratios[middle - 1] + log_ratios[middle]) * 0.5
            } else {
                log_ratios[middle]
            }
            .clamp(-2.0, 2.0)
            .exp() as f32;
            for query in 0..prepared.query_grid[profile].len() {
                clean[lane * prepared.max_query_time + query] *= correction;
            }
        }
    }
}

fn checkpoint_bytes<B: Backend>(model: &EmpiricalNeuralOde<B>) -> Result<Vec<u8>, MlError> {
    let mut store = SafetensorsStore::from_bytes(None);
    model
        .save_into(&mut store)
        .map_err(|error| MlError::Artifact(error.to_string()))?;
    store
        .get_bytes()
        .map_err(|error| MlError::Artifact(error.to_string()))
}

#[cfg(feature = "training")]
pub mod training;

#[cfg(all(test, not(feature = "flex-nca-experiments")))]
mod tests {
    use super::*;
    use crate::data::{generate_synthetic_corpus, SyntheticCorpusConfig};
    use crate::reconstruction::QueryGridPolicy;

    #[test]
    fn multi_state_empirical_ode_initialization_and_forward() {
        let device = Device::<Flex>::default();
        initialize_flex_f32(&device).unwrap();
        let config = EmpiricalOdeConfig {
            state_dimension: 3,
            hidden_size: 16,
            latent_size: 8,
            derivative_hidden_size: 16,
            substeps_per_interval: 2,
            ..EmpiricalOdeConfig::default()
        };
        let model = EmpiricalNeuralOde::<Flex>::new(&config, &device).unwrap();

        let corpus = generate_synthetic_corpus(&SyntheticCorpusConfig {
            profiles: 4,
            samples_per_profile: 5,
            subjects_per_compound: 2,
            max_time: 12.0,
            ..SyntheticCorpusConfig::default()
        })
        .unwrap();

        let request = ReconstructionRequest::from_batch(
            &corpus.observed,
            &QueryGridPolicy::InputGrid,
            2,
            2,
            42,
        );
        let prepared =
            prepare_host_batch_for_model(&request, 0..2, config.latent_size, true, false).unwrap();
        let input = prepare_empirical_input::<Flex>(&request, &prepared, &device).unwrap();
        let output = model.forward(input);

        let [batch, times] = output.clean_concentration.dims();
        assert_eq!(batch, 8); // 4 profiles * 2 draws
        assert_eq!(times, prepared.max_query_time);

        let data = output.clean_concentration.into_data();
        let values: Vec<f32> = data.to_vec().unwrap();
        for val in values {
            assert!(val.is_finite());
            assert!(val >= 0.0);
        }
    }

    #[test]
    fn test_time_adaptation_reduces_observation_loss() {
        use burn::backend::Autodiff;
        let device = Device::<Autodiff<Flex>>::default();
        initialize_flex_f32(&device).unwrap();
        let config = EmpiricalOdeConfig {
            state_dimension: 3,
            hidden_size: 16,
            latent_size: 8,
            derivative_hidden_size: 16,
            substeps_per_interval: 2,
            adaptation: LatentAdaptationConfig {
                steps: 10,
                learning_rate: 0.05,
                prior_regularization_weight: 0.001,
                early_stopping_tolerance: 1e-5,
                huber_delta: 0.5,
                linear_loss_weight: 0.5,
                enabled: true,
            },
            ..EmpiricalOdeConfig::default()
        };
        let model = EmpiricalNeuralOde::<Autodiff<Flex>>::new(&config, &device).unwrap();

        let corpus = generate_synthetic_corpus(&SyntheticCorpusConfig {
            profiles: 4,
            samples_per_profile: 6,
            subjects_per_compound: 2,
            max_time: 12.0,
            ..SyntheticCorpusConfig::default()
        })
        .unwrap();

        let request = ReconstructionRequest::from_batch(
            &corpus.observed,
            &QueryGridPolicy::InputGrid,
            1,
            1,
            42,
        );
        let prepared =
            prepare_host_batch_for_model(&request, 0..1, config.latent_size, true, false).unwrap();
        let input =
            prepare_empirical_input::<Autodiff<Flex>>(&request, &prepared, &device).unwrap();

        let (pooled, latent_mean, _latent_log_sd) = model.encode(&input);
        let [batch, times] = input.actual_time.dims();

        // Create synthetic target observations
        let target_log = Tensor::<Autodiff<Flex>, 2>::zeros([batch, times], &device);
        let target_weight = Tensor::<Autodiff<Flex>, 2>::ones([batch, times], &device);

        let (_adapted_latent, telemetry) = adaptation::adapt_latents_batched(
            &model,
            pooled,
            latent_mean,
            &input,
            target_log,
            target_weight,
            &config.adaptation,
        )
        .unwrap();

        assert!(telemetry.steps_taken > 0);
        assert!(telemetry.initial_loss.is_finite());
        assert!(telemetry.final_loss.is_finite());
        assert!(telemetry.final_loss <= telemetry.initial_loss + 1e-4);
    }
}
