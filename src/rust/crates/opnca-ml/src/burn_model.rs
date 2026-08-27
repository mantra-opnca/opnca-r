//! Burn/Flex latent attentive neural-process reconstruction.
//!
//! Model inference is intentionally `f32`. The [`ProfileReconstructor`] implementation
//! converts clean log-concentration draws to ordinary `f64` arrays before the exact
//! operator-NCA readout. Observation noise is learned for the likelihood but is not
//! added independently to clean-profile NCA draws.

use std::ops::Range;
use std::path::Path;

use burn::backend::Flex;
use burn::module::Module;
use burn::nn::attention::{MhaInput, MultiHeadAttention, MultiHeadAttentionConfig};
use burn::nn::{Linear, LinearConfig};
use burn::prelude::*;
use burn::store::{ModuleSnapshot, SafetensorsStore};
use burn::tensor::{
    get_device_settings, set_default_dtypes, Bool, FloatDType, IntDType, TensorData,
};
use ndarray::Array3;
use opnca_types::Route;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::endpoints::{
    EndpointEvidenceSource, EndpointMetric, ENDPOINT_COUNT, ENDPOINT_INPUT_FEATURES,
};
use crate::reconstruction::{
    completed_tile_from_draws, resolve_query_grid, EndpointConditioningProvenance,
    PointReliabilityDiagnostics, ProfileReconstructor, ReconstructionDiagnostics,
    ReconstructionProvenance, ReconstructionRequest, ReconstructionTile,
};
use crate::MlError;

const BASE_QUERY_FEATURES: usize = 7;
const RELIABILITY_QUERY_FEATURES: usize = 5;
pub const BASE_CONTEXT_FEATURES: usize = 14;

const fn default_max_clean_log_correction() -> f32 {
    1.0
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct LatentAttentiveNpConfig {
    /// Must equal `12 + 2 * covariate_count` for a request.
    pub input_features: usize,
    pub hidden_size: usize,
    pub latent_size: usize,
    pub attention_heads: usize,
    pub minimum_observation_log_sd: f32,
    pub maximum_observation_log_sd: f32,
    /// Add a separately encoded NCA-summary tensor to the latent and query paths.
    /// `serde(default)` keeps pre-v2 assessment reports loadable as v1 models.
    #[serde(default)]
    pub endpoint_conditioning: bool,
    /// Use a learned ordinary-observation/contamination mixture rather than asking a
    /// single Gaussian variance to explain both assay noise and implausible points.
    #[serde(default)]
    pub robust_contamination: bool,
    /// Let context observations attend to the complete ordered profile before query
    /// cross-attention. Kept optional so archived v1/v2 checkpoints remain loadable.
    #[serde(default)]
    pub temporal_self_attention: bool,
    /// Center context/output log concentrations on the median quantifiable value of
    /// the input profile. The returned curve remains in the original units.
    #[serde(default)]
    pub profile_log_scale: bool,
    /// Blend each raw query observation toward a leave-one-out local expectation
    /// according to the learned contamination probability.
    #[serde(default)]
    pub reliability_blend: bool,
    /// Decode concentration as a continuous neural field of query time. Raw input
    /// concentrations condition the encoder but never bypass the decoder as output.
    #[serde(default)]
    pub smooth_neural_field: bool,
    /// Largest learned log-scale correction around the raw/local blend.
    #[serde(default = "default_max_clean_log_correction")]
    pub max_clean_log_correction: f32,
}

impl Default for LatentAttentiveNpConfig {
    fn default() -> Self {
        Self {
            input_features: BASE_CONTEXT_FEATURES,
            hidden_size: 64,
            latent_size: 16,
            attention_heads: 4,
            minimum_observation_log_sd: -5.0,
            maximum_observation_log_sd: 2.0,
            endpoint_conditioning: false,
            robust_contamination: true,
            temporal_self_attention: true,
            profile_log_scale: true,
            reliability_blend: false,
            smooth_neural_field: true,
            max_clean_log_correction: default_max_clean_log_correction(),
        }
    }
}

impl LatentAttentiveNpConfig {
    pub fn validate(&self) -> Result<(), MlError> {
        if self.input_features < BASE_CONTEXT_FEATURES
            || self.hidden_size == 0
            || self.latent_size == 0
            || self.attention_heads == 0
            || !self.hidden_size.is_multiple_of(self.attention_heads)
            || !self.minimum_observation_log_sd.is_finite()
            || !self.maximum_observation_log_sd.is_finite()
            || self.minimum_observation_log_sd >= self.maximum_observation_log_sd
            || !self.max_clean_log_correction.is_finite()
            || self.max_clean_log_correction <= 0.0
            || (self.reliability_blend && self.smooth_neural_field)
        {
            return Err(MlError::InvalidRequest(
                "invalid attentive-NP feature, hidden, latent, head, noise, or mutually exclusive output configuration".into(),
            ));
        }
        Ok(())
    }
}

#[derive(Module, Debug)]
pub struct LatentAttentiveNp<B: Backend> {
    context_input: Linear<B>,
    context_hidden: Linear<B>,
    query_input: Linear<B>,
    endpoint_input: Option<Linear<B>>,
    context_self_attention: Option<MultiHeadAttention<B>>,
    cross_attention: MultiHeadAttention<B>,
    latent_parameters: Linear<B>,
    decoder_hidden: Linear<B>,
    decoder_output: Linear<B>,
    diagnostic_input: Option<Linear<B>>,
    latent_size: usize,
    hidden_size: usize,
    minimum_observation_log_sd: f32,
    maximum_observation_log_sd: f32,
    robust_contamination: bool,
    profile_log_scale: bool,
    reliability_blend: bool,
    smooth_neural_field: bool,
    max_clean_log_correction: f32,
}

#[derive(Debug, Clone)]
pub struct NpForwardInput<B: Backend> {
    pub context: Tensor<B, 3>,
    /// `true` means the context cell is padding/excluded and must be masked.
    pub context_padding: Tensor<B, 2, Bool>,
    /// One for quantifiable/BLQ information and zero for missing/padding cells.
    pub information_weight: Tensor<B, 3>,
    pub query: Tensor<B, 3>,
    /// Fixed endpoint evidence features; all zeros for a v1/unconditioned model.
    pub endpoint_summary: Tensor<B, 2>,
    /// One standard-normal vector per profile draw; shared across all query times.
    pub latent_epsilon: Tensor<B, 2>,
}

#[derive(Debug, Clone)]
pub struct NpForwardOutput<B: Backend> {
    pub clean_log_concentration: Tensor<B, 3>,
    pub observation_log_sd: Tensor<B, 3>,
    pub contamination_probability: Tensor<B, 3>,
    pub latent_mean: Tensor<B, 2>,
    pub latent_log_sd: Tensor<B, 2>,
    pub attention_weights: Tensor<B, 4>,
}

impl<B: Backend> LatentAttentiveNp<B> {
    pub fn new(config: &LatentAttentiveNpConfig, device: &B::Device) -> Result<Self, MlError> {
        config.validate()?;
        Ok(Self {
            context_input: LinearConfig::new(config.input_features, config.hidden_size)
                .init(device),
            context_hidden: LinearConfig::new(config.hidden_size, config.hidden_size).init(device),
            query_input: LinearConfig::new(
                BASE_QUERY_FEATURES
                    + usize::from(config.profile_log_scale)
                    + RELIABILITY_QUERY_FEATURES * usize::from(config.reliability_blend)
                    + usize::from(config.smooth_neural_field),
                // Query-aligned raw/local features make the denoising decision
                // explicit rather than asking cross-attention to rediscover it.
                //
                // This addition is conditional for archived checkpoint compatibility.
                config.hidden_size,
            )
            .init(device),
            endpoint_input: config.endpoint_conditioning.then(|| {
                LinearConfig::new(ENDPOINT_INPUT_FEATURES, config.hidden_size).init(device)
            }),
            context_self_attention: config.temporal_self_attention.then(|| {
                MultiHeadAttentionConfig::new(config.hidden_size, config.attention_heads)
                    .with_dropout(0.0)
                    .init(device)
            }),
            cross_attention: MultiHeadAttentionConfig::new(
                config.hidden_size,
                config.attention_heads,
            )
            .with_dropout(0.0)
            .init(device),
            latent_parameters: LinearConfig::new(config.hidden_size, config.latent_size * 2)
                .init(device),
            decoder_hidden: LinearConfig::new(
                config.hidden_size * 2 + config.latent_size,
                config.hidden_size,
            )
            .init(device),
            decoder_output: LinearConfig::new(
                config.hidden_size,
                if config.robust_contamination { 3 } else { 2 },
            )
            .init(device),
            diagnostic_input: config
                .smooth_neural_field
                .then(|| LinearConfig::new(RELIABILITY_QUERY_FEATURES + 1, 1).init(device)),
            latent_size: config.latent_size,
            hidden_size: config.hidden_size,
            minimum_observation_log_sd: config.minimum_observation_log_sd,
            maximum_observation_log_sd: config.maximum_observation_log_sd,
            robust_contamination: config.robust_contamination,
            profile_log_scale: config.profile_log_scale,
            reliability_blend: config.reliability_blend,
            smooth_neural_field: config.smooth_neural_field,
            max_clean_log_correction: config.max_clean_log_correction,
        })
    }

    pub fn forward(&self, input: NpForwardInput<B>) -> NpForwardOutput<B> {
        let [batch, query_time, query_features] = input.query.dims();
        let anchor_index = BASE_QUERY_FEATURES;
        let reliability_index = anchor_index + usize::from(self.profile_log_scale);
        let zero_time = input
            .query
            .clone()
            .slice_dim(2, 1..2)
            .lower_equal_elem(0.0)
            .float();
        let non_bolus_route =
            input.query.clone().slice_dim(2, 4..5) + input.query.clone().slice_dim(2, 5..6);
        let zero_boundary = zero_time * non_bolus_route;
        let profile_log_scale = self.profile_log_scale.then(|| {
            input
                .query
                .clone()
                .slice_dim(2, anchor_index..anchor_index + 1)
        });
        let diagnostic_features = (self.reliability_blend || self.smooth_neural_field).then(|| {
            input.query.clone().slice_dim(
                2,
                reliability_index..reliability_index + RELIABILITY_QUERY_FEATURES,
            )
        });
        let reliability_features = self.reliability_blend.then(|| {
            (
                input
                    .query
                    .clone()
                    .slice_dim(2, reliability_index..reliability_index + 1),
                input
                    .query
                    .clone()
                    .slice_dim(2, reliability_index + 1..reliability_index + 2),
                input
                    .query
                    .clone()
                    .slice_dim(2, reliability_index + 3..reliability_index + 4),
            )
        });
        debug_assert_eq!(
            query_features,
            BASE_QUERY_FEATURES
                + usize::from(self.profile_log_scale)
                + RELIABILITY_QUERY_FEATURES
                    * usize::from(self.reliability_blend || self.smooth_neural_field)
        );
        let context = burn::tensor::activation::gelu(self.context_input.forward(input.context));
        let mut context = burn::tensor::activation::gelu(self.context_hidden.forward(context));
        if let Some(self_attention) = &self.context_self_attention {
            let contextualized = self_attention.forward(
                MhaInput::new(context.clone(), context.clone(), context.clone())
                    .mask_pad(input.context_padding.clone()),
            );
            context = context + contextualized.context;
        }
        let clean_query = if self.smooth_neural_field {
            Tensor::cat(
                vec![
                    input.query.clone().slice_dim(2, 0..reliability_index),
                    input
                        .query
                        .clone()
                        .slice_dim(2, reliability_index + 1..reliability_index + 2),
                ],
                2,
            )
        } else {
            let clean_query_features = BASE_QUERY_FEATURES
                + usize::from(self.profile_log_scale)
                + RELIABILITY_QUERY_FEATURES * usize::from(self.reliability_blend);
            input.query.clone().slice_dim(2, 0..clean_query_features)
        };
        let mut query = burn::tensor::activation::gelu(self.query_input.forward(clean_query));
        let endpoint = self
            .endpoint_input
            .as_ref()
            .map(|encoder| burn::tensor::activation::gelu(encoder.forward(input.endpoint_summary)));
        if let Some(endpoint) = &endpoint {
            query = query
                + endpoint.clone().unsqueeze_dim::<3>(1).expand([
                    batch,
                    query_time,
                    self.hidden_size,
                ]);
        }
        let attention = self.cross_attention.forward(
            MhaInput::new(query.clone(), context.clone(), context.clone())
                .mask_pad(input.context_padding),
        );

        let weighted = context * input.information_weight.clone();
        let denominator =
            input
                .information_weight
                .sum_dim(1)
                .clamp_min(1.0)
                .expand([batch, 1, self.hidden_size]);
        let mut pooled = weighted.sum_dim(1) / denominator;
        if let Some(endpoint) = endpoint {
            pooled = pooled + endpoint.unsqueeze_dim::<3>(1);
        }
        let latent = self.latent_parameters.forward(pooled).squeeze_dim::<2>(1);
        let latent_mean = latent.clone().slice_dim(1, 0..self.latent_size);
        let latent_log_sd = latent
            .slice_dim(1, self.latent_size..self.latent_size * 2)
            .clamp(-7.0, 3.0);
        let sampled_latent =
            latent_mean.clone() + latent_log_sd.clone().exp() * input.latent_epsilon;
        let sampled_latent =
            sampled_latent
                .unsqueeze_dim::<3>(1)
                .expand([batch, query_time, self.latent_size]);
        let decoder_input = Tensor::cat(vec![attention.context, query, sampled_latent], 2);
        let decoder = burn::tensor::activation::gelu(self.decoder_hidden.forward(decoder_input));
        let output = self.decoder_output.forward(decoder);
        let contamination_probability = if self.robust_contamination {
            let mut logit = output.clone().slice_dim(2, 2..3);
            if let (Some(encoder), Some(features)) = (&self.diagnostic_input, &diagnostic_features)
            {
                let residual_magnitude = features.clone().slice_dim(2, 2..3).abs();
                logit = logit
                    + encoder.forward(Tensor::cat(vec![features.clone(), residual_magnitude], 2));
            }
            burn::tensor::activation::sigmoid(logit).clamp(1e-5, 1.0 - 1e-5)
        } else {
            Tensor::zeros([batch, query_time, 1], &output.device())
        };
        let raw_clean_output = output.clone().slice_dim(2, 0..1);
        let mut clean_log_concentration = if self.smooth_neural_field {
            let local = diagnostic_features
                .as_ref()
                .expect("smooth neural fields include a continuous local summary")
                .clone()
                .slice_dim(2, 1..2);
            local + burn::tensor::activation::tanh(raw_clean_output) * self.max_clean_log_correction
        } else if let Some((raw, local, raw_available)) = reliability_features {
            let correction =
                burn::tensor::activation::tanh(raw_clean_output) * self.max_clean_log_correction;
            let blend_probability = contamination_probability.clone() * raw_available.clone()
                + (Tensor::ones_like(&raw_available) - raw_available);
            raw.clone() + blend_probability * (local - raw + correction)
        } else {
            raw_clean_output
        };
        if let Some(profile_log_scale) = profile_log_scale {
            clean_log_concentration = clean_log_concentration + profile_log_scale;
        }
        let clean_log_concentration = (clean_log_concentration
            * (Tensor::ones_like(&zero_boundary) - zero_boundary.clone())
            + zero_boundary * -27.631_021)
            .clamp(-30.0, 30.0);
        let observation_log_sd = output.clone().slice_dim(2, 1..2).clamp(
            self.minimum_observation_log_sd,
            self.maximum_observation_log_sd,
        );
        NpForwardOutput {
            clean_log_concentration,
            observation_log_sd,
            contamination_probability,
            latent_mean,
            latent_log_sd,
            attention_weights: attention.weights,
        }
    }
}

pub struct BurnFlexReconstructor {
    model: LatentAttentiveNp<Flex>,
    device: Device<Flex>,
    config: LatentAttentiveNpConfig,
    checkpoint_sha256: String,
    training_manifest_sha256: String,
    model_version: String,
}

impl BurnFlexReconstructor {
    pub fn new_untrained(config: LatentAttentiveNpConfig, seed: u64) -> Result<Self, MlError> {
        let device = Device::<Flex>::default();
        initialize_flex_f32(&device)?;
        Flex::seed(&device, seed);
        let model = LatentAttentiveNp::new(&config, &device)?;
        let bytes = checkpoint_bytes(&model)?;
        let model_version = if config.smooth_neural_field {
            "smooth-attentive-neural-field/v5-untrained"
        } else if config.reliability_blend {
            "robust-reliability-blend/v4-untrained"
        } else if config.robust_contamination {
            "robust-attentive-reconstructor/v3-untrained"
        } else if config.endpoint_conditioning {
            "latent-attentive-np/v2-endpoint-conditioned-untrained"
        } else {
            "latent-attentive-np/v1-untrained"
        }
        .into();
        Ok(Self {
            model,
            device,
            config,
            checkpoint_sha256: sha256(&bytes),
            training_manifest_sha256: sha256(b"untrained-miniature-fixture"),
            model_version,
        })
    }

    pub fn from_checkpoint(
        path: &Path,
        config: LatentAttentiveNpConfig,
        training_manifest_sha256: String,
    ) -> Result<Self, MlError> {
        let bytes = std::fs::read(path).map_err(|error| {
            MlError::Artifact(format!("cannot read {}: {error}", path.display()))
        })?;
        Self::from_checkpoint_bytes(&bytes, config, training_manifest_sha256)
    }

    pub fn from_checkpoint_bytes(
        bytes: &[u8],
        config: LatentAttentiveNpConfig,
        training_manifest_sha256: String,
    ) -> Result<Self, MlError> {
        let device = Device::<Flex>::default();
        initialize_flex_f32(&device)?;
        let mut model = LatentAttentiveNp::new(&config, &device)?;
        let mut store = SafetensorsStore::from_bytes(Some(bytes.to_vec()));
        let applied = model
            .load_from(&mut store)
            .map_err(|error| MlError::Artifact(error.to_string()))?;
        if !applied.is_success() || !applied.missing.is_empty() || !applied.unused.is_empty() {
            return Err(MlError::Artifact(format!(
                "checkpoint does not exactly match the attentive-NP module: {applied}"
            )));
        }
        let model_version = if config.smooth_neural_field {
            "smooth-attentive-neural-field/v5"
        } else if config.reliability_blend {
            "robust-reliability-blend/v4"
        } else if config.robust_contamination {
            "robust-attentive-reconstructor/v3"
        } else if config.endpoint_conditioning {
            "latent-attentive-np/v2-endpoint-conditioned"
        } else {
            "latent-attentive-np/v1"
        }
        .into();
        Ok(Self {
            model,
            device,
            config,
            checkpoint_sha256: sha256(bytes),
            training_manifest_sha256,
            model_version,
        })
    }

    pub fn save_checkpoint(&self, path: &Path) -> Result<(), MlError> {
        let mut store = SafetensorsStore::from_file(path);
        self.model
            .save_into(&mut store)
            .map_err(|error| MlError::Artifact(error.to_string()))
    }

    pub fn miniature_fixture_bytes(
        config: LatentAttentiveNpConfig,
        seed: u64,
    ) -> Result<Vec<u8>, MlError> {
        let reconstructor = Self::new_untrained(config, seed)?;
        checkpoint_bytes(&reconstructor.model)
    }

    pub fn model(&self) -> &LatentAttentiveNp<Flex> {
        &self.model
    }

    #[cfg(feature = "training")]
    fn from_trained_parts(
        model: LatentAttentiveNp<Flex>,
        config: LatentAttentiveNpConfig,
        checkpoint_sha256: String,
        training_manifest_sha256: String,
    ) -> Self {
        let model_version = if config.smooth_neural_field {
            "smooth-attentive-neural-field/v5"
        } else if config.reliability_blend {
            "robust-reliability-blend/v4"
        } else if config.robust_contamination {
            "robust-attentive-reconstructor/v3"
        } else if config.endpoint_conditioning {
            "latent-attentive-np/v2-endpoint-conditioned"
        } else {
            "latent-attentive-np/v1"
        }
        .into();
        Self {
            model,
            device: Device::<Flex>::default(),
            config,
            checkpoint_sha256,
            training_manifest_sha256,
            model_version,
        }
    }
}

impl ProfileReconstructor for BurnFlexReconstructor {
    type Error = MlError;

    fn reconstruct_tile(
        &self,
        request: &ReconstructionRequest<'_>,
        draw_range: Range<usize>,
    ) -> Result<ReconstructionTile, Self::Error> {
        request.validate()?;
        if self.config.endpoint_conditioning && request.endpoint_conditioning.is_none() {
            return Err(MlError::InvalidRequest(
                "this v2 model requires an endpoint-conditioning tensor".into(),
            ));
        }
        if draw_range.start >= draw_range.end || draw_range.end > request.draws {
            return Err(MlError::InvalidRequest(
                "draw tile range must be nonempty and within the requested draws".into(),
            ));
        }
        let prepared = prepare_host_batch_for_model(
            request,
            draw_range.clone(),
            self.config.latent_size,
            self.config.profile_log_scale,
            self.config.reliability_blend || self.config.smooth_neural_field,
        )?;
        if prepared.context_features != self.config.input_features {
            return Err(MlError::InvalidRequest(format!(
                "model expects {} context features but request encodes {}",
                self.config.input_features, prepared.context_features
            )));
        }
        let input = prepared.to_burn::<Flex>(&self.device);
        let output = self.model.forward(input);
        let clean = output
            .clean_log_concentration
            .exp()
            .into_data()
            .to_vec::<f32>()
            .map_err(|error| MlError::Reconstruction(error.to_string()))?;
        let latent_sd = output
            .latent_log_sd
            .exp()
            .into_data()
            .to_vec::<f32>()
            .map_err(|error| MlError::Reconstruction(error.to_string()))?;
        let observation_log_sd = output
            .observation_log_sd
            .into_data()
            .to_vec::<f32>()
            .map_err(|error| MlError::Reconstruction(error.to_string()))?;
        let contamination_probability = output
            .contamination_probability
            .into_data()
            .to_vec::<f32>()
            .map_err(|error| MlError::Reconstruction(error.to_string()))?;
        let profiles = request.batch.concentration.dim().0;
        let draw_count = draw_range.len();
        let mut draws = Array3::zeros((draw_count, profiles, prepared.max_query_time));
        for local_draw in 0..draw_count {
            for profile in 0..profiles {
                let lane = local_draw * profiles + profile;
                for time in 0..prepared.max_query_time {
                    draws[[local_draw, profile, time]] =
                        clean[(lane * prepared.max_query_time) + time] as f64;
                }
            }
        }
        let mut diagnostics = prepared.diagnostics;
        for (profile, diagnostic) in diagnostics.iter_mut().enumerate() {
            let offset = profile * self.config.latent_size;
            let mean_sd = latent_sd[offset..offset + self.config.latent_size]
                .iter()
                .map(|value| *value as f64)
                .sum::<f64>()
                / self.config.latent_size as f64;
            diagnostic.posterior_latent_sd = Some(mean_sd);
        }
        let mut tile = completed_tile_from_draws(
            request.batch,
            &prepared.query_grid,
            draws,
            draw_range.start,
            diagnostics,
        )?;
        let mut log_sd =
            ndarray::Array2::from_elem((draw_count * profiles, prepared.max_query_time), f64::NAN);
        let mut contamination = log_sd.clone();
        let mut reliability = log_sd.clone();
        let mut residual = log_sd.clone();
        for lane in 0..draw_count * profiles {
            let profile = lane % profiles;
            for query in 0..prepared.query_grid[profile].len() {
                let index = lane * prepared.max_query_time + query;
                log_sd[[lane, query]] = observation_log_sd[index] as f64;
                contamination[[lane, query]] = contamination_probability[index] as f64;
                reliability[[lane, query]] = 1.0 - contamination[[lane, query]];
                let query_time = prepared.query_grid[profile][query];
                if let Some(source_time) = (0..request.batch.concentration.dim().1).find(|&time| {
                    !request.batch.structural[[profile, time]]
                        && request.batch.observed[[profile, time]]
                        && !request.batch.blq[[profile, time]]
                        && !request.batch.missing[[profile, time]]
                        && !request.batch.excluded[[profile, time]]
                        && request.batch.actual_time[[profile, time]] == query_time
                }) {
                    residual[[lane, query]] = request.batch.concentration[[profile, source_time]]
                        .max(1e-12)
                        .ln()
                        - clean[index].max(1e-12).ln() as f64;
                }
            }
        }
        tile.point_diagnostics = Some(PointReliabilityDiagnostics {
            observation_log_sd: log_sd,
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
        let endpoint_conditioning = if self.config.endpoint_conditioning {
            let endpoints = request.endpoint_conditioning.ok_or_else(|| {
                MlError::InvalidRequest(
                    "this v2 model requires an endpoint-conditioning tensor".into(),
                )
            })?;
            let bytes = serde_json::to_vec(endpoints)
                .map_err(|error| MlError::Artifact(error.to_string()))?;
            Some(EndpointConditioningProvenance {
                source: endpoints.source.clone(),
                interval_probability: endpoints.interval_probability,
                tensor_sha256: sha256(&bytes),
            })
        } else {
            None
        };
        Ok(ReconstructionProvenance {
            model_name: if self.config.robust_contamination {
                "robust-attentive-profile-reconstructor"
            } else {
                "latent-attentive-neural-process"
            }
            .into(),
            model_version: self.model_version.clone(),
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

#[derive(Clone)]
pub(crate) struct PreparedHostBatch {
    pub(crate) context: Vec<f32>,
    pub(crate) context_padding: Vec<bool>,
    pub(crate) information_weight: Vec<f32>,
    pub(crate) query: Vec<f32>,
    pub(crate) endpoint_summary: Vec<f32>,
    pub(crate) latent_epsilon: Vec<f32>,
    pub(crate) lanes: usize,
    pub(crate) context_time: usize,
    pub(crate) max_query_time: usize,
    pub(crate) query_features: usize,
    pub(crate) context_features: usize,
    pub(crate) latent_size: usize,
    pub(crate) query_grid: Vec<Vec<f64>>,
    pub(crate) diagnostics: Vec<ReconstructionDiagnostics>,
}

impl PreparedHostBatch {
    pub(crate) fn to_burn<B: Backend>(&self, device: &B::Device) -> NpForwardInput<B> {
        NpForwardInput {
            context: Tensor::from_data(
                TensorData::new(
                    self.context.clone(),
                    [self.lanes, self.context_time, self.context_features],
                ),
                device,
            ),
            context_padding: Tensor::from_data(
                TensorData::new(
                    self.context_padding.clone(),
                    [self.lanes, self.context_time],
                ),
                device,
            ),
            information_weight: Tensor::from_data(
                TensorData::new(
                    self.information_weight.clone(),
                    [self.lanes, self.context_time, 1],
                ),
                device,
            ),
            query: Tensor::from_data(
                TensorData::new(
                    self.query.clone(),
                    [self.lanes, self.max_query_time, self.query_features],
                ),
                device,
            ),
            endpoint_summary: Tensor::from_data(
                TensorData::new(
                    self.endpoint_summary.clone(),
                    [self.lanes, ENDPOINT_INPUT_FEATURES],
                ),
                device,
            ),
            latent_epsilon: Tensor::from_data(
                TensorData::new(self.latent_epsilon.clone(), [self.lanes, self.latent_size]),
                device,
            ),
        }
    }
}

pub(crate) fn prepare_host_batch(
    request: &ReconstructionRequest<'_>,
    draw_range: Range<usize>,
    latent_size: usize,
) -> Result<PreparedHostBatch, MlError> {
    prepare_host_batch_for_model(request, draw_range, latent_size, false, false)
}

pub(crate) fn prepare_host_batch_for_model(
    request: &ReconstructionRequest<'_>,
    draw_range: Range<usize>,
    latent_size: usize,
    profile_log_scale: bool,
    reliability_blend: bool,
) -> Result<PreparedHostBatch, MlError> {
    let query_grid = resolve_query_grid(request.batch, request.query_grid)?;
    let (profiles, context_time) = request.batch.concentration.dim();
    let max_query_time = query_grid.iter().map(Vec::len).max().unwrap_or(1);
    let draw_count = draw_range.len();
    let lanes = profiles * draw_count;
    let covariates = request.covariates.map_or(0, |batch| batch.names.len());
    let context_features = BASE_CONTEXT_FEATURES + 2 * covariates;
    let mut context = vec![0.0; lanes * context_time * context_features];
    let mut context_padding = vec![true; lanes * context_time];
    let mut information_weight = vec![0.0; lanes * context_time];
    let query_features = BASE_QUERY_FEATURES
        + usize::from(profile_log_scale)
        + RELIABILITY_QUERY_FEATURES * usize::from(reliability_blend);
    let mut query = vec![0.0; lanes * max_query_time * query_features];
    let mut endpoint_summary = vec![0.0; lanes * ENDPOINT_INPUT_FEATURES];
    let mut latent_epsilon = vec![0.0; lanes * latent_size];
    let mut diagnostics = Vec::with_capacity(profiles);

    for profile in 0..profiles {
        let mut diagnostic = ReconstructionDiagnostics::default();
        for time in 0..context_time {
            if request.batch.structural[[profile, time]] || request.batch.excluded[[profile, time]]
            {
                continue;
            }
            diagnostic.context_points += 1;
            if request.batch.blq[[profile, time]] {
                diagnostic.blq_points += 1;
            } else if request.batch.missing[[profile, time]] {
                diagnostic.missing_points += 1;
            } else if request.batch.observed[[profile, time]]
                && request.batch.concentration[[profile, time]] >= 0.0
            {
                diagnostic.quantifiable_points += 1;
            }
        }
        diagnostic.out_of_domain_score = Some(if diagnostic.quantifiable_points < 3 {
            diagnostic
                .warnings
                .push("fewer than three quantifiable context observations".into());
            1.0
        } else {
            0.0
        });
        let positive_at_declared_extravascular_dose = request.batch.metadata.route[profile]
            == Route::Extravascular
            && (0..context_time).any(|time| {
                !request.batch.structural[[profile, time]]
                    && request.batch.observed[[profile, time]]
                    && !request.batch.blq[[profile, time]]
                    && !request.batch.missing[[profile, time]]
                    && request.batch.actual_time[[profile, time]].abs() <= 8.0 * f64::EPSILON
                    && request.batch.concentration[[profile, time]] > 0.0
            });
        if positive_at_declared_extravascular_dose {
            diagnostic.out_of_domain_score = Some(1.0);
            diagnostic.warnings.push(
                "positive concentration at declared extravascular dose time; prior-dose, baseline, or timing semantics may be missing"
                    .into(),
            );
        }
        diagnostics.push(diagnostic);
    }

    for local_draw in 0..draw_count {
        let absolute_draw = draw_range.start + local_draw;
        for profile in 0..profiles {
            let lane = local_draw * profiles + profile;
            let concentration_anchor = if profile_log_scale {
                robust_profile_log_scale(request.batch, profile)
            } else {
                0.0
            };
            let time_scale = query_grid[profile]
                .iter()
                .copied()
                .chain((0..context_time).filter_map(|time| {
                    (!request.batch.structural[[profile, time]])
                        .then_some(request.batch.actual_time[[profile, time]])
                }))
                .map(f64::abs)
                .fold(1.0, f64::max);
            if let Some(endpoints) = request.endpoint_conditioning {
                let endpoint_base = lane * ENDPOINT_INPUT_FEATURES;
                for endpoint in 0..ENDPOINT_COUNT {
                    let feature_base = endpoint_base + endpoint * 5;
                    if !endpoints.available[[profile, endpoint]] {
                        continue;
                    }
                    let transform = |value: f64| {
                        if EndpointMetric::ALL[endpoint] == EndpointMetric::Tmax {
                            value / time_scale
                        } else {
                            value.max(1e-12).ln()
                        }
                    };
                    let median = transform(endpoints.median[[profile, endpoint]]);
                    let lower = transform(endpoints.lower[[profile, endpoint]]);
                    let upper = transform(endpoints.upper[[profile, endpoint]]);
                    endpoint_summary[feature_base] = median as f32;
                    endpoint_summary[feature_base + 1] = (median - lower).max(0.0) as f32;
                    endpoint_summary[feature_base + 2] = (upper - median).max(0.0) as f32;
                    endpoint_summary[feature_base + 3] = 1.0;
                    endpoint_summary[feature_base + 4] =
                        endpoints.interval_available[[profile, endpoint]] as u8 as f32;
                }
                endpoint_summary[endpoint_base + ENDPOINT_COUNT * 5 + 1] =
                    (endpoints.source == EndpointEvidenceSource::ExternalSummary) as u8 as f32;
            }
            let scale_concentration = (0..context_time)
                .filter_map(|time| {
                    (!request.batch.structural[[profile, time]]
                        && request.batch.observed[[profile, time]]
                        && !request.batch.blq[[profile, time]]
                        && !request.batch.missing[[profile, time]]
                        && !request.batch.excluded[[profile, time]]
                        && request.batch.concentration[[profile, time]] > 0.0)
                        .then_some(request.batch.concentration[[profile, time]])
                })
                .fold(1.0f64, f64::max)
                .max(1e-6);

            for time in 0..context_time {
                let base = (lane * context_time + time) * context_features;
                let padding = request.batch.structural[[profile, time]]
                    || request.batch.excluded[[profile, time]];
                context_padding[lane * context_time + time] = padding;
                if padding {
                    continue;
                }
                let actual_time = request.batch.actual_time[[profile, time]];
                let event = event_features(request, profile, actual_time);
                let quantifiable = request.batch.observed[[profile, time]]
                    && !request.batch.blq[[profile, time]]
                    && !request.batch.missing[[profile, time]]
                    && request.batch.concentration[[profile, time]] >= 0.0;
                let blq =
                    request.batch.blq[[profile, time]] && !request.batch.missing[[profile, time]];
                let conc = if quantifiable {
                    request.batch.concentration[[profile, time]]
                } else {
                    0.0
                };
                let c_norm = conc / scale_concentration;
                let c_log_norm = if quantifiable {
                    (conc.max(1e-12) / scale_concentration)
                        .ln()
                        .clamp(-15.0, 0.0)
                } else {
                    0.0
                };
                let raw_lloq = request.batch.lloq.as_ref().map(|v| v[[profile, time]]);
                let lloq_norm = raw_lloq.map_or(0.0, |v| v / scale_concentration);
                let lloq_log_norm = raw_lloq.map_or(0.0, |v| {
                    (v.max(1e-12) / scale_concentration).ln().clamp(-15.0, 0.0)
                });
                let features = [
                    actual_time / time_scale,
                    event.time_since_dose / time_scale,
                    c_norm,
                    c_log_norm,
                    quantifiable as u8 as f64,
                    blq as u8 as f64,
                    request.batch.missing[[profile, time]] as u8 as f64,
                    lloq_norm,
                    lloq_log_norm,
                    event.amount.max(1e-12).ln(),
                    (event.route == Route::IntravenousBolus) as u8 as f64,
                    (event.route == Route::IntravenousInfusion) as u8 as f64,
                    (event.route == Route::Extravascular) as u8 as f64,
                    event.infusion_duration / time_scale,
                ];
                for (feature, value) in features.into_iter().enumerate() {
                    context[base + feature] = value as f32;
                }
                if let Some(covariates) = request.covariates {
                    for covariate in 0..covariates.names.len() {
                        context[base + BASE_CONTEXT_FEATURES + 2 * covariate] =
                            covariates.values[[profile, covariate]] as f32;
                        context[base + BASE_CONTEXT_FEATURES + 2 * covariate + 1] =
                            covariates.observed[[profile, covariate]] as u8 as f32;
                    }
                }
                information_weight[lane * context_time + time] = (quantifiable || blq) as u8 as f32;
            }
            for (time, &actual_time) in query_grid[profile].iter().enumerate() {
                let event = event_features(request, profile, actual_time);
                let base = (lane * max_query_time + time) * query_features;
                let features = [
                    actual_time / time_scale,
                    event.time_since_dose / time_scale,
                    event.amount.max(1e-12).ln(),
                    (event.route == Route::IntravenousBolus) as u8 as f64,
                    (event.route == Route::IntravenousInfusion) as u8 as f64,
                    (event.route == Route::Extravascular) as u8 as f64,
                    event.infusion_duration / time_scale,
                ];
                for (feature, value) in features.into_iter().enumerate() {
                    query[base + feature] = value as f32;
                }
                if profile_log_scale {
                    query[base + BASE_QUERY_FEATURES] = concentration_anchor as f32;
                }
                if reliability_blend {
                    let reliability_base = BASE_QUERY_FEATURES + usize::from(profile_log_scale);
                    let local = query_aligned_reliability_features(
                        request.batch,
                        profile,
                        actual_time,
                        concentration_anchor,
                        time_scale,
                    );
                    for (feature, value) in local.into_iter().enumerate() {
                        query[base + reliability_base + feature] = value as f32;
                    }
                }
            }
            for latent in 0..latent_size {
                latent_epsilon[lane * latent_size + latent] =
                    counter_normal(request.seed, profile, absolute_draw, latent) as f32;
            }
        }
    }
    Ok(PreparedHostBatch {
        context,
        context_padding,
        information_weight,
        query,
        endpoint_summary,
        latent_epsilon,
        lanes,
        context_time,
        max_query_time,
        query_features,
        context_features,
        latent_size,
        query_grid,
        diagnostics,
    })
}

/// Raw normalized log concentration, leave-one-out local expectation, their
/// residual, raw-availability indicator, and normalized neighbor span.
fn query_aligned_reliability_features(
    batch: &opnca_types::BatchInput,
    profile: usize,
    query_time: f64,
    anchor: f64,
    time_scale: f64,
) -> [f64; RELIABILITY_QUERY_FEATURES] {
    let quantifiable = |time: usize| {
        !batch.structural[[profile, time]]
            && batch.observed[[profile, time]]
            && !batch.blq[[profile, time]]
            && !batch.missing[[profile, time]]
            && !batch.excluded[[profile, time]]
            && batch.concentration[[profile, time]] >= 0.0
    };
    let matching = (0..batch.concentration.dim().1)
        .find(|&time| quantifiable(time) && batch.actual_time[[profile, time]] == query_time);
    let mut left = (0..batch.concentration.dim().1)
        .filter(|&time| quantifiable(time) && Some(time) != matching)
        .filter(|&time| batch.actual_time[[profile, time]] < query_time)
        .collect::<Vec<_>>();
    left.sort_by(|&first, &second| {
        batch.actual_time[[profile, second]].total_cmp(&batch.actual_time[[profile, first]])
    });
    let mut right = (0..batch.concentration.dim().1)
        .filter(|&time| quantifiable(time) && Some(time) != matching)
        .filter(|&time| batch.actual_time[[profile, time]] > query_time)
        .collect::<Vec<_>>();
    right.sort_by(|&first, &second| {
        batch.actual_time[[profile, first]].total_cmp(&batch.actual_time[[profile, second]])
    });
    let concentration = |time: usize| batch.concentration[[profile, time]].max(0.0);
    let informative = (0..batch.concentration.dim().1)
        .filter(|&time| quantifiable(time) && concentration(time) > 0.0)
        .collect::<Vec<_>>();
    let mut spacings = informative
        .windows(2)
        .map(|pair| batch.actual_time[[profile, pair[1]]] - batch.actual_time[[profile, pair[0]]])
        .filter(|spacing| *spacing > 8.0 * f64::EPSILON)
        .collect::<Vec<_>>();
    spacings.sort_by(f64::total_cmp);
    // A fixed profile-level bandwidth makes the Gaussian expectation continuous in
    // query time. The median observed spacing adapts it to the sampling design.
    // Unlike interpolation, no input value is a mandatory knot and the expectation
    // is continuous in query time.
    let bandwidth = spacings
        .get(spacings.len() / 2)
        .copied()
        .unwrap_or(time_scale)
        .mul_add(0.40, 0.0)
        .max(time_scale / 200.0)
        .max(f64::EPSILON);
    let (weighted_log_sum, weight_sum) = informative.iter().fold((0.0, 0.0), |sum, &time| {
        let distance = batch.actual_time[[profile, time]] - query_time;
        let weight = (-0.5 * (distance / bandwidth).powi(2)).exp();
        (sum.0 + weight * concentration(time).ln(), sum.1 + weight)
    });
    let mut local_concentration = if weight_sum > 0.0 {
        (weighted_log_sum / weight_sum).exp()
    } else {
        anchor.exp()
    };
    let zero_at_support_start = (0..batch.concentration.dim().1).any(|time| {
        quantifiable(time)
            && batch.actual_time[[profile, time]].abs() <= 8.0 * f64::EPSILON
            && concentration(time) == 0.0
    });
    if zero_at_support_start {
        if let Some(&first_positive) = informative.first() {
            let first_positive_time = batch.actual_time[[profile, first_positive]];
            if query_time >= 0.0 && query_time < first_positive_time && first_positive_time > 0.0 {
                let fraction = (query_time / first_positive_time).clamp(0.0, 1.0);
                let smooth_onset = fraction * fraction * (3.0 - 2.0 * fraction);
                local_concentration = concentration(first_positive) * smooth_onset;
            }
        }
    }
    let local = local_concentration.max(1e-12).ln();
    let raw = matching.map_or(local, |time| concentration(time).max(1e-12).ln());
    let neighbor_span = match (left.first().copied(), right.first().copied()) {
        (Some(left), Some(right)) => {
            batch.actual_time[[profile, right]] - batch.actual_time[[profile, left]]
        }
        (Some(left), None) => query_time - batch.actual_time[[profile, left]],
        (None, Some(right)) => batch.actual_time[[profile, right]] - query_time,
        (None, None) => time_scale,
    };
    [
        raw - anchor,
        local - anchor,
        raw - local,
        f64::from(matching.is_some()),
        neighbor_span / time_scale.max(1.0),
    ]
}

fn robust_profile_log_scale(batch: &opnca_types::BatchInput, profile: usize) -> f64 {
    let mut values = (0..batch.concentration.dim().1)
        .filter(|&time| {
            !batch.structural[[profile, time]]
                && batch.observed[[profile, time]]
                && !batch.blq[[profile, time]]
                && !batch.missing[[profile, time]]
                && !batch.excluded[[profile, time]]
                && batch.concentration[[profile, time]] >= 0.0
        })
        .map(|time| batch.concentration[[profile, time]].max(1e-12).ln())
        .collect::<Vec<_>>();
    if values.is_empty() {
        return 0.0;
    }
    values.sort_by(f64::total_cmp);
    let middle = values.len() / 2;
    if values.len().is_multiple_of(2) {
        (values[middle - 1] + values[middle]) * 0.5
    } else {
        values[middle]
    }
}

#[derive(Debug, Clone, Copy)]
struct EventFeatures {
    time_since_dose: f64,
    amount: f64,
    route: Route,
    infusion_duration: f64,
}

fn event_features(request: &ReconstructionRequest<'_>, profile: usize, time: f64) -> EventFeatures {
    let implicit = EventFeatures {
        time_since_dose: time,
        amount: request.batch.metadata.dose[[profile, 0]],
        route: request.batch.metadata.route[profile],
        infusion_duration: request
            .batch
            .metadata
            .infusion_duration
            .as_ref()
            .map_or(0.0, |values| values[[profile, 0]]),
    };
    request
        .dose_events
        .iter()
        .filter(|event| event.profile == profile && event.time <= time)
        .max_by(|left, right| left.time.total_cmp(&right.time))
        .map_or(implicit, |event| EventFeatures {
            time_since_dose: time - event.time,
            amount: event.amount,
            route: event.route,
            infusion_duration: event.infusion_duration.unwrap_or(0.0),
        })
}

pub(crate) fn initialize_flex_f32(device: &Device<Flex>) -> Result<(), MlError> {
    if !Flex::supports_dtype(device, FloatDType::F32.into()) {
        return Err(MlError::Artifact(
            "Flex backend does not report f32 support".into(),
        ));
    }
    match set_default_dtypes::<Flex>(device, FloatDType::F32, IntDType::I32) {
        Ok(()) => Ok(()),
        Err(_) if get_device_settings::<Flex>(device).float_dtype == FloatDType::F32 => Ok(()),
        Err(error) => Err(MlError::Artifact(format!(
            "Burn inference requires a fresh process initialized for f32: {error}"
        ))),
    }
}

fn checkpoint_bytes<B: Backend>(model: &LatentAttentiveNp<B>) -> Result<Vec<u8>, MlError> {
    let mut store = SafetensorsStore::from_bytes(None);
    model
        .save_into(&mut store)
        .map_err(|error| MlError::Artifact(error.to_string()))?;
    store
        .get_bytes()
        .map_err(|error| MlError::Artifact(error.to_string()))
}

pub(crate) fn sha256(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn counter_bits(seed: u64, profile: usize, draw: usize, coordinate: usize) -> u64 {
    let mut value = seed;
    for index in [profile, draw, coordinate] {
        value ^= (index as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        value ^= value >> 31;
    }
    value
}

fn counter_uniform(seed: u64, profile: usize, draw: usize, coordinate: usize) -> f64 {
    let mantissa = counter_bits(seed, profile, draw, coordinate) >> 11;
    ((mantissa as f64) + 0.5) * (1.0 / ((1u64 << 53) as f64))
}

fn counter_normal(seed: u64, profile: usize, draw: usize, coordinate: usize) -> f64 {
    let u1 = counter_uniform(seed, profile, draw, coordinate * 2).max(f64::MIN_POSITIVE);
    let u2 = counter_uniform(seed, profile, draw, coordinate * 2 + 1);
    (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
}

/// Stable differentiable `log(Phi(z))`: direct `erf` in the central region and a
/// Mills-ratio expansion in the far negative tail.
pub fn stable_normal_log_cdf<B: Backend, const D: usize>(z: Tensor<B, D>) -> Tensor<B, D> {
    let central = ((z.clone() / std::f64::consts::SQRT_2).erf() + 1.0)
        .mul_scalar(0.5)
        .clamp_min(1e-30)
        .log();
    let negative = z.clone().neg().clamp_min(1e-6);
    let inv_square = negative.clone().powf_scalar(-2.0);
    let correction = (Tensor::ones_like(&negative) - inv_square.clone()
        + inv_square.clone().powf_scalar(2.0).mul_scalar(3.0))
    .clamp_min(1e-6)
    .log();
    let tail = z.clone().powf_scalar(2.0).mul_scalar(-0.5)
        - negative.log()
        - 0.5 * (2.0 * std::f64::consts::PI).ln()
        + correction;
    central.mask_where(z.lower_elem(-5.0), tail)
}

#[cfg(feature = "training")]
pub mod training;

#[cfg(all(test, not(feature = "flex-nca-experiments")))]
mod tests {
    use ndarray::{array, Array2};
    use opnca_types::{AxisLayout, BatchInput, BatchMetadata, ProfileId, UnitSpecification};

    use super::*;

    fn batch() -> BatchInput {
        BatchInput {
            concentration: array![[10.0, 5.0, 2.5, 1.25]],
            actual_time: array![[0.0, 1.0, 2.0, 3.0]],
            nominal_time: None,
            structural: Array2::from_elem((1, 4), false),
            observed: Array2::from_elem((1, 4), true),
            blq: Array2::from_elem((1, 4), false),
            missing: Array2::from_elem((1, 4), false),
            excluded: Array2::from_elem((1, 4), false),
            lloq: Some(Array2::from_elem((1, 4), 0.1)),
            layout: AxisLayout::DenseRectangular,
            metadata: BatchMetadata {
                profile_ids: vec![ProfileId("p".into())],
                dose: array![[100.0]],
                route: vec![Route::IntravenousBolus],
                infusion_duration: None,
                interval_bounds: None,
                urine: None,
                first_dose_profile_index: None,
                units: UnitSpecification {
                    concentration: "mg/L".into(),
                    time: "h".into(),
                    dose: "mg".into(),
                },
            },
        }
    }

    #[test]
    fn burn_reconstruction_is_positive_and_draw_tile_invariant() {
        let reconstructor = BurnFlexReconstructor::new_untrained(
            LatentAttentiveNpConfig {
                hidden_size: 16,
                latent_size: 4,
                attention_heads: 2,
                endpoint_conditioning: true,
                ..LatentAttentiveNpConfig::default()
            },
            7,
        )
        .unwrap();
        let batch = batch();
        let endpoints = crate::EndpointConditioningBatch::from_observed_nca(&batch).unwrap();
        let grid = crate::QueryGridPolicy::InputGrid;
        let request = ReconstructionRequest::from_batch(&batch, &grid, 4, 4, 11)
            .with_endpoint_conditioning(&endpoints);
        let all = reconstructor.reconstruct_tile(&request, 0..4).unwrap();
        let first = reconstructor.reconstruct_tile(&request, 0..2).unwrap();
        let second = reconstructor.reconstruct_tile(&request, 2..4).unwrap();
        let provenance = reconstructor.provenance(&request).unwrap();
        assert!(provenance.endpoint_conditioning.is_some());
        assert!(all.point_diagnostics.is_some());
        assert!(all.batch.concentration.iter().all(|value| *value > 0.0));
        for lane in 0..2 {
            assert_eq!(
                all.batch.concentration.row(lane),
                first.batch.concentration.row(lane)
            );
            assert_eq!(
                all.batch.concentration.row(lane + 2),
                second.batch.concentration.row(lane)
            );
        }
        let clean = crate::reconstruct_clean_curves(
            &reconstructor,
            &request,
            &crate::CleanCurveConfig {
                draws: 4,
                draw_tile_size: 4,
                seed: 11,
                interval_probability: 0.90,
            },
        )
        .unwrap();
        assert_eq!(
            clean.curves[0].estimand,
            opnca_types::Estimand::ModelAssisted
        );
        assert_eq!(clean.curves[0].points.len(), 4);
        assert_eq!(clean.curves[0].points[0].observed_concentration, Some(10.0));
    }

    #[test]
    fn miniature_fixture_round_trips_safetensors_exactly() {
        let config = LatentAttentiveNpConfig {
            hidden_size: 8,
            latent_size: 2,
            attention_heads: 1,
            ..LatentAttentiveNpConfig::default()
        };
        let bytes = BurnFlexReconstructor::miniature_fixture_bytes(config.clone(), 19).unwrap();
        assert!(bytes.len() > 8);
        let loaded = BurnFlexReconstructor::from_checkpoint_bytes(
            &bytes,
            config,
            sha256(b"miniature-fixture"),
        )
        .unwrap();
        assert_eq!(loaded.checkpoint_sha256, sha256(&bytes));
    }

    #[test]
    fn observed_zero_is_informative_context_for_route_boundaries() {
        let mut batch = batch();
        batch.concentration[[0, 0]] = 0.0;
        batch.metadata.route[0] = Route::Extravascular;
        let endpoints = crate::EndpointConditioningBatch::from_observed_nca(&batch).unwrap();
        let grid = crate::QueryGridPolicy::InputGrid;
        let request = ReconstructionRequest::from_batch(&batch, &grid, 2, 2, 11)
            .with_endpoint_conditioning(&endpoints);
        let prepared = prepare_host_batch(&request, 0..1, 2).unwrap();
        assert_eq!(prepared.information_weight[0], 1.0);
        assert_eq!(prepared.context[2], 0.0);
        assert_eq!(prepared.context[3], -15.0);
    }

    #[test]
    fn v1_model_reports_deserialize_without_enabling_v2_endpoint_layer() {
        let config: LatentAttentiveNpConfig = serde_json::from_str(
            r#"{
                "input_features":12,
                "hidden_size":16,
                "latent_size":4,
                "attention_heads":2,
                "minimum_observation_log_sd":-5.0,
                "maximum_observation_log_sd":2.0
            }"#,
        )
        .unwrap();
        assert!(!config.endpoint_conditioning);
    }
}
