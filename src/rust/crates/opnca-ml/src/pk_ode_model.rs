//! Amortized PK-informed neural-ODE profile reconstruction.
//!
//! A masked encoder combines raw observations and endpoint evidence into a
//! variational subject representation. A constrained neural head maps each coherent
//! latent draw to PK parameters, then [`StructuredPkOde`] produces the clean profile.

use std::ops::Range;
use std::path::Path;

use burn::backend::Flex;
use burn::module::Module;
use burn::nn::{Linear, LinearConfig};
use burn::prelude::*;
use burn::store::{ModuleSnapshot, SafetensorsStore};
use burn::tensor::TensorData;
use ndarray::Array3;
use opnca_types::Route;
use serde::{Deserialize, Serialize};

use crate::burn_model::{
    initialize_flex_f32, prepare_host_batch, sha256, NpForwardInput, PreparedHostBatch,
};
use crate::endpoints::ENDPOINT_INPUT_FEATURES;
use crate::pk_ode::{
    PkOdeParameters, PkOdeSolverConfig, PkParameterHead, PkParameterHeadConfig, PkRouteBatch,
    StructuredPkOde,
};
use crate::reconstruction::{
    completed_tile_from_draws, resolve_query_grid, EndpointConditioningProvenance,
    ProfileReconstructor, ReconstructionProvenance, ReconstructionRequest, ReconstructionTile,
};
use crate::MlError;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PkOdeModelConfig {
    /// Must match the request encoder (`12 + 2 * covariate_count`).
    pub input_features: usize,
    pub hidden_size: usize,
    pub latent_size: usize,
    pub minimum_observation_log_sd: f32,
    pub maximum_observation_log_sd: f32,
    pub maximum_lag_time: f32,
    pub solver: PkOdeSolverConfig,
}

impl Default for PkOdeModelConfig {
    fn default() -> Self {
        Self {
            input_features: crate::burn_model::BASE_CONTEXT_FEATURES,
            hidden_size: 64,
            latent_size: 16,
            minimum_observation_log_sd: -5.0,
            maximum_observation_log_sd: 2.0,
            maximum_lag_time: 12.0,
            solver: PkOdeSolverConfig::default(),
        }
    }
}

impl PkOdeModelConfig {
    pub fn validate(&self) -> Result<(), MlError> {
        if self.input_features < crate::burn_model::BASE_CONTEXT_FEATURES
            || self.hidden_size == 0
            || self.latent_size == 0
            || !self.minimum_observation_log_sd.is_finite()
            || !self.maximum_observation_log_sd.is_finite()
            || self.minimum_observation_log_sd >= self.maximum_observation_log_sd
            || !self.maximum_lag_time.is_finite()
            || self.maximum_lag_time <= 0.0
        {
            return Err(MlError::InvalidRequest(
                "invalid PK-ODE encoder dimensions, noise bounds, or lag bound".into(),
            ));
        }
        self.solver.validate()
    }
}

#[derive(Module, Debug)]
pub struct AmortizedPkOde<B: Backend> {
    context_input: Linear<B>,
    context_hidden: Linear<B>,
    endpoint_input: Linear<B>,
    latent_parameters: Linear<B>,
    parameter_head: PkParameterHead<B>,
    observation_noise: Linear<B>,
    hidden_size: usize,
    latent_size: usize,
    minimum_observation_log_sd: f32,
    maximum_observation_log_sd: f32,
    maximum_lag_time: f32,
    solver_config: PkOdeSolverConfig,
}

#[derive(Debug, Clone)]
pub struct PkOdeForwardInput<B: Backend> {
    pub encoded: NpForwardInput<B>,
    pub actual_time: Tensor<B, 2>,
    pub route: PkRouteBatch<B>,
}

#[derive(Debug, Clone)]
pub struct AmortizedPkOdeOutput<B: Backend> {
    pub clean_concentration: Tensor<B, 2>,
    pub observation_log_sd: Tensor<B, 2>,
    pub latent_mean: Tensor<B, 2>,
    pub latent_log_sd: Tensor<B, 2>,
    pub raw_parameters: Tensor<B, 2>,
    pub parameters: PkOdeParameters<B>,
}

impl<B: Backend> AmortizedPkOde<B> {
    pub fn new(config: &PkOdeModelConfig, device: &B::Device) -> Result<Self, MlError> {
        config.validate()?;
        let parameter_config = PkParameterHeadConfig {
            input_features: config.hidden_size + config.latent_size,
            hidden_size: config.hidden_size,
            maximum_lag_time: config.maximum_lag_time,
        };
        Ok(Self {
            context_input: LinearConfig::new(config.input_features, config.hidden_size)
                .init(device),
            context_hidden: LinearConfig::new(config.hidden_size, config.hidden_size).init(device),
            endpoint_input: LinearConfig::new(ENDPOINT_INPUT_FEATURES, config.hidden_size)
                .init(device),
            latent_parameters: LinearConfig::new(config.hidden_size, config.latent_size * 2)
                .init(device),
            parameter_head: PkParameterHead::new(&parameter_config, device)?,
            observation_noise: LinearConfig::new(config.hidden_size, 1).init(device),
            hidden_size: config.hidden_size,
            latent_size: config.latent_size,
            minimum_observation_log_sd: config.minimum_observation_log_sd,
            maximum_observation_log_sd: config.maximum_observation_log_sd,
            maximum_lag_time: config.maximum_lag_time,
            solver_config: config.solver.clone(),
        })
    }

    pub fn forward(&self, input: PkOdeForwardInput<B>) -> Result<AmortizedPkOdeOutput<B>, MlError> {
        let [batch, output_times] = input.actual_time.dims();
        let context =
            burn::tensor::activation::gelu(self.context_input.forward(input.encoded.context));
        let context = burn::tensor::activation::gelu(self.context_hidden.forward(context));
        let weighted = context * input.encoded.information_weight.clone();
        let denominator = input
            .encoded
            .information_weight
            .sum_dim(1)
            .clamp_min(1.0)
            .expand([batch, 1, self.hidden_size]);
        let pooled_context = (weighted.sum_dim(1) / denominator).squeeze_dim::<2>(1);
        let endpoint = burn::tensor::activation::gelu(
            self.endpoint_input.forward(input.encoded.endpoint_summary),
        );
        let pooled = pooled_context + endpoint;
        let latent = self.latent_parameters.forward(pooled.clone());
        let latent_mean = latent.clone().slice_dim(1, 0..self.latent_size);
        let latent_log_sd = latent
            .slice_dim(1, self.latent_size..self.latent_size * 2)
            .clamp(-7.0, 3.0);
        let sampled_latent =
            latent_mean.clone() + latent_log_sd.clone().exp() * input.encoded.latent_epsilon;
        let parameter_embedding = Tensor::cat(vec![pooled.clone(), sampled_latent], 1);
        let raw_parameters = self.parameter_head.forward_raw(parameter_embedding);
        let parameters = PkOdeParameters::from_raw(raw_parameters.clone(), self.maximum_lag_time);
        let observation_log_sd = self
            .observation_noise
            .forward(pooled)
            .clamp(
                self.minimum_observation_log_sd,
                self.maximum_observation_log_sd,
            )
            .expand([batch, output_times]);
        let clean_concentration = StructuredPkOde::new(self.solver_config.clone())?
            .solve(input.actual_time, input.route, parameters.clone())?
            .concentration
            .clamp_min(1e-12);
        Ok(AmortizedPkOdeOutput {
            clean_concentration,
            observation_log_sd,
            latent_mean,
            latent_log_sd,
            raw_parameters,
            parameters,
        })
    }
}

pub struct PkOdeReconstructor {
    model: AmortizedPkOde<Flex>,
    device: Device<Flex>,
    config: PkOdeModelConfig,
    checkpoint_sha256: String,
    training_manifest_sha256: String,
    model_version: String,
}

impl PkOdeReconstructor {
    pub fn new_untrained(config: PkOdeModelConfig, seed: u64) -> Result<Self, MlError> {
        let device = Device::<Flex>::default();
        initialize_flex_f32(&device)?;
        Flex::seed(&device, seed);
        let model = AmortizedPkOde::new(&config, &device)?;
        let bytes = checkpoint_bytes(&model)?;
        Ok(Self {
            model,
            device,
            config,
            checkpoint_sha256: sha256(&bytes),
            training_manifest_sha256: sha256(b"untrained-pk-ode-fixture"),
            model_version: "pk-informed-neural-ode/v0-untrained".into(),
        })
    }

    pub fn from_checkpoint(
        path: &Path,
        config: PkOdeModelConfig,
        training_manifest_sha256: String,
    ) -> Result<Self, MlError> {
        let bytes = std::fs::read(path).map_err(|error| {
            MlError::Artifact(format!("cannot read {}: {error}", path.display()))
        })?;
        Self::from_checkpoint_bytes(&bytes, config, training_manifest_sha256)
    }

    pub fn from_checkpoint_bytes(
        bytes: &[u8],
        config: PkOdeModelConfig,
        training_manifest_sha256: String,
    ) -> Result<Self, MlError> {
        let device = Device::<Flex>::default();
        initialize_flex_f32(&device)?;
        let mut model = AmortizedPkOde::new(&config, &device)?;
        let mut store = SafetensorsStore::from_bytes(Some(bytes.to_vec()));
        let applied = model
            .load_from(&mut store)
            .map_err(|error| MlError::Artifact(error.to_string()))?;
        if !applied.is_success() || !applied.missing.is_empty() || !applied.unused.is_empty() {
            return Err(MlError::Artifact(format!(
                "checkpoint does not exactly match the PK-ODE module: {applied}"
            )));
        }
        Ok(Self {
            model,
            device,
            config,
            checkpoint_sha256: sha256(bytes),
            training_manifest_sha256,
            model_version: "pk-informed-neural-ode/v0".into(),
        })
    }

    pub fn save_checkpoint(&self, path: &Path) -> Result<(), MlError> {
        let mut store = SafetensorsStore::from_file(path);
        self.model
            .save_into(&mut store)
            .map_err(|error| MlError::Artifact(error.to_string()))
    }

    pub fn model(&self) -> &AmortizedPkOde<Flex> {
        &self.model
    }

    #[cfg(feature = "training")]
    pub(crate) fn from_trained_parts(
        model: AmortizedPkOde<Flex>,
        config: PkOdeModelConfig,
        checkpoint_sha256: String,
        training_manifest_sha256: String,
    ) -> Self {
        Self {
            model,
            device: Device::<Flex>::default(),
            config,
            checkpoint_sha256,
            training_manifest_sha256,
            model_version: "pk-informed-neural-ode/v0".into(),
        }
    }
}

impl ProfileReconstructor for PkOdeReconstructor {
    type Error = MlError;

    fn reconstruct_tile(
        &self,
        request: &ReconstructionRequest<'_>,
        draw_range: Range<usize>,
    ) -> Result<ReconstructionTile, Self::Error> {
        validate_request(request, &draw_range)?;
        let prepared = prepare_host_batch(request, draw_range.clone(), self.config.latent_size)?;
        if prepared.context_features != self.config.input_features {
            return Err(MlError::InvalidRequest(format!(
                "model expects {} context features but request encodes {}",
                self.config.input_features, prepared.context_features
            )));
        }
        let input = prepare_ode_input::<Flex>(request, &prepared, &self.device)?;
        let output = self.model.forward(input)?;
        let clean = output
            .clean_concentration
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
        let draw_count = draw_range.len();
        let mut draws = Array3::zeros((draw_count, profiles, prepared.max_query_time));
        for local_draw in 0..draw_count {
            for profile in 0..profiles {
                let lane = local_draw * profiles + profile;
                for time in 0..prepared.max_query_time {
                    draws[[local_draw, profile, time]] =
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
        completed_tile_from_draws(
            request.batch,
            &prepared.query_grid,
            draws,
            draw_range.start,
            diagnostics,
        )
    }

    fn provenance(
        &self,
        request: &ReconstructionRequest<'_>,
    ) -> Result<ReconstructionProvenance, Self::Error> {
        let endpoints = request.endpoint_conditioning.ok_or_else(|| {
            MlError::InvalidRequest("PK-ODE reconstruction requires endpoint conditioning".into())
        })?;
        let grid = resolve_query_grid(request.batch, request.query_grid)?;
        let config = serde_json::to_vec(&self.config)
            .map_err(|error| MlError::Artifact(error.to_string()))?;
        let grid_bytes =
            serde_json::to_vec(&grid).map_err(|error| MlError::Artifact(error.to_string()))?;
        let endpoint_bytes =
            serde_json::to_vec(endpoints).map_err(|error| MlError::Artifact(error.to_string()))?;
        Ok(ReconstructionProvenance {
            model_name: "amortized-pk-informed-neural-ode".into(),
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
            endpoint_conditioning: Some(EndpointConditioningProvenance {
                source: endpoints.source.clone(),
                interval_probability: endpoints.interval_probability,
                tensor_sha256: sha256(&endpoint_bytes),
            }),
        })
    }
}

pub(crate) fn prepare_ode_input<B: Backend>(
    request: &ReconstructionRequest<'_>,
    prepared: &PreparedHostBatch,
    device: &B::Device,
) -> Result<PkOdeForwardInput<B>, MlError> {
    let profiles = request.batch.concentration.dim().0;
    let draws = prepared.lanes / profiles;
    let mut actual_time = vec![0.0f32; prepared.lanes * prepared.max_query_time];
    let mut dose = Vec::with_capacity(prepared.lanes);
    let mut bolus = Vec::with_capacity(prepared.lanes);
    let mut infusion = Vec::with_capacity(prepared.lanes);
    let mut extravascular = Vec::with_capacity(prepared.lanes);
    let mut duration = Vec::with_capacity(prepared.lanes);
    for draw in 0..draws {
        for profile in 0..profiles {
            let lane = draw * profiles + profile;
            let grid = &prepared.query_grid[profile];
            let last = *grid.last().expect("validated nonempty query grid") as f32;
            for time in 0..prepared.max_query_time {
                actual_time[lane * prepared.max_query_time + time] =
                    grid.get(time).copied().unwrap_or(last as f64) as f32;
            }
            let route = request.batch.metadata.route[profile];
            dose.push(request.batch.metadata.dose[[profile, 0]] as f32);
            bolus.push((route == Route::IntravenousBolus) as u8 as f32);
            infusion.push((route == Route::IntravenousInfusion) as u8 as f32);
            extravascular.push((route == Route::Extravascular) as u8 as f32);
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
    Ok(PkOdeForwardInput {
        encoded: prepared.to_burn(device),
        actual_time: Tensor::from_data(
            TensorData::new(actual_time, [prepared.lanes, prepared.max_query_time]),
            device,
        ),
        route: PkRouteBatch {
            dose: column(dose),
            intravenous_bolus: column(bolus),
            intravenous_infusion: column(infusion),
            extravascular: column(extravascular),
            infusion_duration: column(duration),
        },
    })
}

fn validate_request(
    request: &ReconstructionRequest<'_>,
    draw_range: &Range<usize>,
) -> Result<(), MlError> {
    request.validate()?;
    if request.endpoint_conditioning.is_none() {
        return Err(MlError::InvalidRequest(
            "PK-ODE reconstruction requires endpoint conditioning".into(),
        ));
    }
    if !request.dose_events.is_empty() {
        return Err(MlError::InvalidRequest(
            "PK-ODE v0 supports one dose at time zero; explicit/multiple dose events are not yet supported"
                .into(),
        ));
    }
    if draw_range.start >= draw_range.end || draw_range.end > request.draws {
        return Err(MlError::InvalidRequest(
            "draw tile range must be nonempty and within the requested draws".into(),
        ));
    }
    let grid = resolve_query_grid(request.batch, request.query_grid)?;
    if grid.iter().any(|times| times[0] < 0.0) {
        return Err(MlError::InvalidRequest(
            "PK-ODE v0 query grids must begin at or after dose time zero".into(),
        ));
    }
    for (profile, route) in request.batch.metadata.route.iter().enumerate() {
        if *route == Route::IntravenousInfusion
            && request
                .batch
                .metadata
                .infusion_duration
                .as_ref()
                .is_none_or(|values| values[[profile, 0]] <= 0.0)
        {
            return Err(MlError::InvalidRequest(format!(
                "infusion profile {profile} requires positive infusion duration"
            )));
        }
    }
    Ok(())
}

fn checkpoint_bytes<B: Backend>(model: &AmortizedPkOde<B>) -> Result<Vec<u8>, MlError> {
    let mut store = SafetensorsStore::from_bytes(None);
    model
        .save_into(&mut store)
        .map_err(|error| MlError::Artifact(error.to_string()))?;
    store
        .get_bytes()
        .map_err(|error| MlError::Artifact(error.to_string()))
}

#[cfg(feature = "training")]
pub mod direct_fit;
#[cfg(feature = "training")]
pub mod training;

#[cfg(all(test, not(feature = "flex-nca-experiments")))]
mod tests {
    use ndarray::{array, Array2};
    use opnca_types::{AxisLayout, BatchInput, BatchMetadata, ProfileId, UnitSpecification};

    use super::*;
    use crate::endpoints::EndpointConditioningBatch;
    use crate::reconstruction::QueryGridPolicy;

    fn batch(route: Route) -> BatchInput {
        let times = array![[0.0, 0.5, 1.0, 2.0, 4.0]];
        BatchInput {
            concentration: array![[0.0, 1.0, 2.0, 1.5, 0.8]],
            actual_time: times.clone(),
            nominal_time: Some(times),
            structural: Array2::from_elem((1, 5), false),
            observed: Array2::from_elem((1, 5), true),
            blq: Array2::from_elem((1, 5), false),
            missing: Array2::from_elem((1, 5), false),
            excluded: Array2::from_elem((1, 5), false),
            lloq: None,
            layout: AxisLayout::DenseRectangular,
            metadata: BatchMetadata {
                profile_ids: vec![ProfileId("one".into())],
                dose: array![[100.0]],
                route: vec![route],
                infusion_duration: (route == Route::IntravenousInfusion).then_some(array![[1.0]]),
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
    fn untrained_reconstructor_produces_finite_coherent_draws_for_all_routes() {
        for route in [
            Route::IntravenousBolus,
            Route::IntravenousInfusion,
            Route::Extravascular,
        ] {
            let batch = batch(route);
            let endpoints = EndpointConditioningBatch::from_observed_nca(&batch).unwrap();
            let grid = QueryGridPolicy::InputGrid;
            let request = ReconstructionRequest::from_batch(&batch, &grid, 2, 2, 7)
                .with_endpoint_conditioning(&endpoints);
            let reconstructor = PkOdeReconstructor::new_untrained(
                PkOdeModelConfig {
                    hidden_size: 12,
                    latent_size: 4,
                    solver: PkOdeSolverConfig {
                        substeps_per_interval: 2,
                    },
                    ..PkOdeModelConfig::default()
                },
                9,
            )
            .unwrap();
            let tile = reconstructor.reconstruct_tile(&request, 0..2).unwrap();
            assert_eq!(tile.batch.concentration.dim(), (2, 5));
            assert!(tile
                .batch
                .concentration
                .iter()
                .all(|value| value.is_finite() && *value >= 0.0));
            if route != Route::IntravenousBolus {
                assert!(tile
                    .batch
                    .concentration
                    .column(0)
                    .iter()
                    .all(|value| *value <= 1e-10));
            }
        }
    }

    #[test]
    fn provenance_marks_endpoint_conditioning_and_model_family() {
        let batch = batch(Route::Extravascular);
        let endpoints = EndpointConditioningBatch::from_observed_nca(&batch).unwrap();
        let grid = QueryGridPolicy::InputGrid;
        let request = ReconstructionRequest::from_batch(&batch, &grid, 2, 2, 7)
            .with_endpoint_conditioning(&endpoints);
        let reconstructor =
            PkOdeReconstructor::new_untrained(PkOdeModelConfig::default(), 9).unwrap();
        let provenance = reconstructor.provenance(&request).unwrap();
        assert_eq!(provenance.model_name, "amortized-pk-informed-neural-ode");
        assert!(provenance.endpoint_conditioning.is_some());
    }

    #[test]
    fn pk_ode_checkpoint_round_trips_exactly() {
        let batch = batch(Route::IntravenousInfusion);
        let endpoints = EndpointConditioningBatch::from_observed_nca(&batch).unwrap();
        let grid = QueryGridPolicy::InputGrid;
        let request = ReconstructionRequest::from_batch(&batch, &grid, 2, 2, 7)
            .with_endpoint_conditioning(&endpoints);
        let config = PkOdeModelConfig {
            hidden_size: 12,
            latent_size: 4,
            solver: PkOdeSolverConfig {
                substeps_per_interval: 2,
            },
            ..PkOdeModelConfig::default()
        };
        let original = PkOdeReconstructor::new_untrained(config.clone(), 9).unwrap();
        let expected = original
            .reconstruct_tile(&request, 0..2)
            .unwrap()
            .batch
            .concentration;
        let bytes = checkpoint_bytes(original.model()).unwrap();
        let loaded = PkOdeReconstructor::from_checkpoint_bytes(
            &bytes,
            config,
            sha256(b"round-trip-test-manifest"),
        )
        .unwrap();
        let actual = loaded
            .reconstruct_tile(&request, 0..2)
            .unwrap()
            .batch
            .concentration;
        assert_eq!(actual, expected);
    }

    #[test]
    fn current_scope_rejects_explicit_multidose_events() {
        let batch = batch(Route::Extravascular);
        let endpoints = EndpointConditioningBatch::from_observed_nca(&batch).unwrap();
        let grid = QueryGridPolicy::InputGrid;
        let event = crate::reconstruction::DoseEvent {
            profile: 0,
            time: 0.0,
            amount: 100.0,
            route: Route::Extravascular,
            infusion_duration: None,
        };
        let request = ReconstructionRequest {
            dose_events: &[event],
            endpoint_conditioning: Some(&endpoints),
            ..ReconstructionRequest::from_batch(&batch, &grid, 2, 2, 7)
        };
        let reconstructor =
            PkOdeReconstructor::new_untrained(PkOdeModelConfig::default(), 9).unwrap();
        assert!(matches!(
            reconstructor.reconstruct_tile(&request, 0..2),
            Err(MlError::InvalidRequest(message)) if message.contains("one dose")
        ));
    }

    #[test]
    fn parameter_count_is_stable_for_checkpoint_compatibility() {
        assert_eq!(crate::pk_ode::PK_PARAMETER_COUNT, 14);
    }
}
