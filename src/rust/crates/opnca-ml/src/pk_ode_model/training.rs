//! Full-batch synthetic training and mechanism-stratified gates for the PK-ODE model.

use std::collections::BTreeMap;

use burn::backend::{Autodiff, Flex};
use burn::module::AutodiffModule;
use burn::optim::{grad_clipping::GradientClippingConfig, AdamConfig, GradientsParams, Optimizer};
use burn::prelude::*;
use burn::tensor::TensorData;
use serde::{Deserialize, Serialize};

use super::{
    checkpoint_bytes, prepare_ode_input, AmortizedPkOde, PkOdeModelConfig, PkOdeReconstructor,
};
use crate::burn_model::{
    initialize_flex_f32, prepare_host_batch, sha256, stable_normal_log_cdf, PreparedHostBatch,
};
use crate::data::{CorpusPartition, SyntheticCorpus};
use crate::endpoints::{EndpointConditioningBatch, EndpointMetric};
use crate::reconstruction::{QueryGridPolicy, ReconstructionRequest};
use crate::MlError;

pub type TrainingBackend = Autodiff<Flex>;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PkOdeTrainingConfig {
    pub epochs: usize,
    pub learning_rate: f64,
    pub posterior_draws: usize,
    pub context_keep_probability: f64,
    pub observation_weight: f64,
    pub clean_curve_weight: f64,
    pub endpoint_weight: f64,
    pub kl_weight: f64,
    pub population_prior_weight: f64,
    /// Per-parameter gradient-norm clipping used to prevent ODE backpropagation
    /// excursions from corrupting a complete full-batch update.
    pub gradient_clip_norm: Option<f32>,
    /// Reported gates must all fall below this threshold before external assessment.
    pub maximum_stratum_log_rmse: f64,
    pub seed: u64,
}

impl Default for PkOdeTrainingConfig {
    fn default() -> Self {
        Self {
            epochs: 200,
            learning_rate: 5e-4,
            posterior_draws: 4,
            context_keep_probability: 0.65,
            observation_weight: 0.25,
            clean_curve_weight: 1.0,
            endpoint_weight: 0.5,
            kl_weight: 1e-3,
            population_prior_weight: 1e-4,
            gradient_clip_norm: Some(5.0),
            maximum_stratum_log_rmse: 1.0,
            seed: 20_260_825,
        }
    }
}

impl PkOdeTrainingConfig {
    fn validate(&self) -> Result<(), MlError> {
        let nonnegative = [
            self.observation_weight,
            self.clean_curve_weight,
            self.endpoint_weight,
            self.kl_weight,
            self.population_prior_weight,
        ]
        .into_iter()
        .all(|value| value.is_finite() && value >= 0.0);
        if self.epochs == 0
            || !self.learning_rate.is_finite()
            || self.learning_rate <= 0.0
            || self.posterior_draws < 2
            || !self.context_keep_probability.is_finite()
            || !(0.0..=1.0).contains(&self.context_keep_probability)
            || self.context_keep_probability == 0.0
            || !nonnegative
            || self
                .gradient_clip_norm
                .is_some_and(|value| !value.is_finite() || value <= 0.0)
            || !self.maximum_stratum_log_rmse.is_finite()
            || self.maximum_stratum_log_rmse <= 0.0
        {
            return Err(MlError::InvalidRequest(
                "invalid PK-ODE training dimensions, learning rate, weights, or gate threshold"
                    .into(),
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct MechanismGate {
    pub stratum: String,
    pub profiles: usize,
    pub log_rmse: f64,
    pub maximum_log_rmse: f64,
    pub passed: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PkOdeTrainingReport {
    pub initial_loss: f32,
    pub final_loss: f32,
    pub epochs: usize,
    pub training_profiles: usize,
    pub training_manifest_sha256: String,
    pub clean_truth_supervision: bool,
    pub randomized_context_masks: bool,
    pub endpoint_metrics_in_loss: Vec<EndpointMetric>,
    pub population_prior_on_raw_parameters: bool,
    pub gradient_clip_norm: Option<f32>,
    pub mechanism_gates: Vec<MechanismGate>,
    /// Required route/mechanism/holdout strata absent from this corpus. An empty
    /// list is required before the aggregate gate can pass.
    pub missing_required_strata: Vec<String>,
    pub all_mechanism_gates_passed: bool,
}

/// Train the amortized encoder, constrained PK head, and ODE decoder together.
/// Only `Train` profiles contribute gradients; every non-training partition is used
/// by the mechanism-stratified reporting gates.
pub fn train_pk_ode_synthetic(
    corpus: &SyntheticCorpus,
    model_config: &PkOdeModelConfig,
    training_config: &PkOdeTrainingConfig,
) -> Result<(PkOdeReconstructor, PkOdeTrainingReport), MlError> {
    model_config.validate()?;
    training_config.validate()?;
    let training_profiles = corpus
        .profiles
        .iter()
        .filter(|profile| profile.partition == CorpusPartition::Train)
        .count();
    if training_profiles == 0 || training_profiles == corpus.profiles.len() {
        return Err(MlError::Dataset(
            "PK-ODE training corpus requires both training and held-out profiles".into(),
        ));
    }
    let device = Device::<TrainingBackend>::default();
    initialize_flex_f32(&device)?;
    TrainingBackend::seed(&device, training_config.seed);
    let mut model = AmortizedPkOde::<TrainingBackend>::new(model_config, &device)?;
    let mut optimizer = AdamConfig::new()
        .with_grad_clipping(
            training_config
                .gradient_clip_norm
                .map(GradientClippingConfig::Norm),
        )
        .init();
    let endpoint_half_width = (1.645 * corpus.config.residual_log_sd).max(0.15);
    let endpoint_conditioning = EndpointConditioningBatch::from_synthetic_observed(
        &corpus.observed,
        endpoint_half_width,
        0.90,
    )?;
    let grid = QueryGridPolicy::InputGrid;
    let request = ReconstructionRequest::from_batch(
        &corpus.observed,
        &grid,
        training_config.posterior_draws,
        training_config.posterior_draws,
        training_config.seed,
    )
    .with_endpoint_conditioning(&endpoint_conditioning);
    let host = prepare_host_batch(
        &request,
        0..training_config.posterior_draws,
        model_config.latent_size,
    )?;
    let target = Targets::<TrainingBackend>::new(
        corpus,
        &endpoint_conditioning,
        training_config.posterior_draws,
        &device,
    )?;
    let mut initial_loss = None;
    let mut final_loss = 0.0;
    for epoch in 0..training_config.epochs {
        let mut epoch_host = host.clone();
        randomize_context(
            &mut epoch_host,
            training_config.seed,
            epoch,
            training_config.context_keep_probability,
        );
        refresh_latent_noise(
            &mut epoch_host,
            corpus.observed.concentration.dim().0,
            training_config.seed,
            epoch,
        );
        let input = prepare_ode_input::<TrainingBackend>(&request, &epoch_host, &device)?;
        let output = model.forward(input)?;
        let loss = training_loss(&output, &target, training_config, &device);
        let scalar = loss.clone().into_scalar();
        if !scalar.is_finite() {
            return Err(MlError::Reconstruction(format!(
                "PK-ODE training produced non-finite loss at epoch {epoch}"
            )));
        }
        initial_loss.get_or_insert(scalar);
        final_loss = scalar;
        let gradients = GradientsParams::from_grads(loss.backward(), &model);
        model = optimizer.step(training_config.learning_rate, model, gradients);
    }
    let model = model.valid();
    let checkpoint = checkpoint_bytes(&model)?;
    let manifest = serde_json::to_vec(&(
        model_config,
        training_config,
        &corpus.config,
        &corpus.profiles,
        &corpus.observed,
        &corpus.truth,
        &endpoint_conditioning,
    ))
    .map_err(|error| MlError::Artifact(error.to_string()))?;
    let manifest_sha256 = sha256(&manifest);
    let (gates, missing_required_strata) = mechanism_gates(
        &model,
        model_config,
        corpus,
        &endpoint_conditioning,
        training_config,
    )?;
    let all_mechanism_gates_passed =
        missing_required_strata.is_empty() && gates.iter().all(|gate| gate.passed);
    let reconstructor = PkOdeReconstructor::from_trained_parts(
        model,
        model_config.clone(),
        sha256(&checkpoint),
        manifest_sha256.clone(),
    );
    Ok((
        reconstructor,
        PkOdeTrainingReport {
            initial_loss: initial_loss.unwrap_or(final_loss),
            final_loss,
            epochs: training_config.epochs,
            training_profiles,
            training_manifest_sha256: manifest_sha256,
            clean_truth_supervision: true,
            randomized_context_masks: true,
            endpoint_metrics_in_loss: vec![
                EndpointMetric::AucLast,
                EndpointMetric::Cmax,
                EndpointMetric::AumcLast,
                EndpointMetric::Clast,
            ],
            population_prior_on_raw_parameters: true,
            gradient_clip_norm: training_config.gradient_clip_norm,
            mechanism_gates: gates,
            missing_required_strata,
            all_mechanism_gates_passed,
        },
    ))
}

struct Targets<B: Backend> {
    truth_log: Tensor<B, 2>,
    observed_log: Tensor<B, 2>,
    quantifiable: Tensor<B, 2>,
    blq: Tensor<B, 2>,
    log_lloq: Tensor<B, 2>,
    train_weight: Tensor<B, 2>,
    truth_endpoint_log: Tensor<B, 2>,
    summary_lower_log: Tensor<B, 2>,
    summary_upper_log: Tensor<B, 2>,
    summary_available: Tensor<B, 2>,
    endpoint_time: Tensor<B, 2>,
}

impl<B: Backend> Targets<B> {
    fn new(
        corpus: &SyntheticCorpus,
        endpoints: &EndpointConditioningBatch,
        draws: usize,
        device: &B::Device,
    ) -> Result<Self, MlError> {
        let (profiles, times) = corpus.observed.concentration.dim();
        let lanes = profiles * draws;
        let mut truth_log = Vec::with_capacity(lanes * times);
        let mut observed_log = Vec::with_capacity(lanes * times);
        let mut quantifiable = Vec::with_capacity(lanes * times);
        let mut blq = Vec::with_capacity(lanes * times);
        let mut log_lloq = Vec::with_capacity(lanes * times);
        let mut train_weight = Vec::with_capacity(lanes * times);
        let mut endpoint_time = Vec::with_capacity(lanes * times);
        for _draw in 0..draws {
            for profile in 0..profiles {
                let is_train =
                    (corpus.profiles[profile].partition == CorpusPartition::Train) as u8 as f32;
                for time in 0..times {
                    truth_log
                        .push(corpus.truth.concentration[[profile, time]].max(1e-12).ln() as f32);
                    let quant = corpus.observed.observed[[profile, time]]
                        && !corpus.observed.blq[[profile, time]]
                        && !corpus.observed.missing[[profile, time]];
                    observed_log.push(if quant {
                        corpus.observed.concentration[[profile, time]]
                            .max(1e-12)
                            .ln() as f32
                    } else {
                        0.0
                    });
                    quantifiable.push(quant as u8 as f32);
                    blq.push(corpus.observed.blq[[profile, time]] as u8 as f32);
                    log_lloq.push(
                        corpus
                            .observed
                            .lloq
                            .as_ref()
                            .map_or(0.0, |values| values[[profile, time]].max(1e-12).ln())
                            as f32,
                    );
                    train_weight.push(is_train);
                    endpoint_time.push(corpus.observed.actual_time[[profile, time]] as f32);
                }
            }
        }
        let truth_endpoints = EndpointConditioningBatch::from_synthetic_truth(&corpus.truth)?;
        let selected = [0, 1, 3, 4];
        let endpoint_values = |source: &ndarray::Array2<f64>| {
            (0..draws)
                .flat_map(|_| {
                    (0..profiles).flat_map(|profile| {
                        selected
                            .into_iter()
                            .map(move |endpoint| source[[profile, endpoint]].max(1e-12).ln() as f32)
                    })
                })
                .collect::<Vec<_>>()
        };
        let available = (0..draws)
            .flat_map(|_| {
                (0..profiles).flat_map(|profile| {
                    selected
                        .into_iter()
                        .map(move |endpoint| endpoints.available[[profile, endpoint]] as u8 as f32)
                })
            })
            .collect::<Vec<_>>();
        let matrix = |values| Tensor::from_data(TensorData::new(values, [lanes, times]), device);
        let endpoint_matrix =
            |values| Tensor::from_data(TensorData::new(values, [lanes, 4]), device);
        Ok(Self {
            truth_log: matrix(truth_log),
            observed_log: matrix(observed_log),
            quantifiable: matrix(quantifiable),
            blq: matrix(blq),
            log_lloq: matrix(log_lloq),
            train_weight: matrix(train_weight),
            truth_endpoint_log: endpoint_matrix(endpoint_values(&truth_endpoints.median)),
            summary_lower_log: endpoint_matrix(endpoint_values(&endpoints.lower)),
            summary_upper_log: endpoint_matrix(endpoint_values(&endpoints.upper)),
            summary_available: endpoint_matrix(available),
            endpoint_time: matrix(endpoint_time),
        })
    }
}

fn training_loss<B: burn::tensor::backend::AutodiffBackend>(
    output: &super::AmortizedPkOdeOutput<B>,
    target: &Targets<B>,
    config: &PkOdeTrainingConfig,
    device: &B::Device,
) -> Tensor<B, 1> {
    let train = target.train_weight.clone();
    let clean_log = output.clean_concentration.clone().clamp_min(1e-12).log();
    let clean_curve =
        ((clean_log.clone() - target.truth_log.clone()).powf_scalar(2.0) * train.clone()).sum()
            / train.clone().sum().clamp_min(1.0);
    let observation_weight = (target.quantifiable.clone() + target.blq.clone()) * train.clone();
    let residual = target.observed_log.clone() - clean_log.clone();
    let normal_nll =
        residual.powf_scalar(2.0) / output.observation_log_sd.clone().mul_scalar(2.0).exp() * 0.5
            + output.observation_log_sd.clone();
    let censor_z = (target.log_lloq.clone() - clean_log) / output.observation_log_sd.clone().exp();
    let censored_nll = stable_normal_log_cdf(censor_z).neg();
    let observation = ((normal_nll * target.quantifiable.clone()
        + censored_nll * target.blq.clone())
        * train.clone())
    .sum()
        / observation_weight.sum().clamp_min(1.0);
    let endpoint = predicted_endpoint_log(
        output.clean_concentration.clone(),
        target.endpoint_time.clone(),
        device,
    );
    let endpoint_train = train.clone().slice_dim(1, 0..1).expand(endpoint.dims());
    let endpoint_available = target.summary_available.clone() * endpoint_train;
    let truth_endpoint = ((endpoint.clone() - target.truth_endpoint_log.clone()).powf_scalar(2.0)
        * endpoint_available.clone())
    .sum()
        / endpoint_available.clone().sum().clamp_min(1.0);
    let below = (target.summary_lower_log.clone() - endpoint.clone()).clamp_min(0.0);
    let above = (endpoint - target.summary_upper_log.clone()).clamp_min(0.0);
    let interval = ((below.powf_scalar(2.0) + above.powf_scalar(2.0)) * endpoint_available.clone())
        .sum()
        / endpoint_available.sum().clamp_min(1.0);
    let kl = (output.latent_mean.clone().powf_scalar(2.0)
        + output.latent_log_sd.clone().mul_scalar(2.0).exp()
        - 1.0
        - output.latent_log_sd.clone().mul_scalar(2.0))
    .mean()
        * 0.5;
    let population_prior = output.raw_parameters.clone().powf_scalar(2.0).mean();
    clean_curve * config.clean_curve_weight
        + observation * config.observation_weight
        + (truth_endpoint + interval * 0.25) * config.endpoint_weight
        + kl * config.kl_weight
        + population_prior * config.population_prior_weight
}

fn predicted_endpoint_log<B: Backend>(
    concentration: Tensor<B, 2>,
    time: Tensor<B, 2>,
    device: &B::Device,
) -> Tensor<B, 2> {
    let [lanes, times] = concentration.dims();
    if times < 2 {
        return Tensor::zeros([lanes, 4], device);
    }
    let left = concentration.clone().slice_dim(1, 0..times - 1);
    let right = concentration.clone().slice_dim(1, 1..times);
    let left_time = time.clone().slice_dim(1, 0..times - 1);
    let right_time = time.clone().slice_dim(1, 1..times);
    let width = right_time.clone() - left_time.clone();
    let auc = ((left.clone() + right.clone()) * width.clone() * 0.5).sum_dim(1);
    let aumc = ((left * left_time + right * right_time) * width * 0.5).sum_dim(1);
    let cmax = concentration.clone().max_dim(1);
    let clast = concentration.slice_dim(1, times - 1..times);
    Tensor::cat(vec![auc, cmax, aumc, clast], 1)
        .clamp_min(1e-12)
        .log()
}

fn randomize_context(host: &mut PreparedHostBatch, seed: u64, epoch: usize, keep: f64) {
    for lane in 0..host.lanes {
        let informative = (0..host.context_time)
            .filter(|&time| host.information_weight[lane * host.context_time + time] > 0.0)
            .collect::<Vec<_>>();
        let protected = (informative.first().copied(), informative.last().copied());
        for time in informative {
            if protected.0 == Some(time)
                || protected.1 == Some(time)
                || counter_uniform(seed, lane, epoch, time) < keep
            {
                continue;
            }
            let base = (lane * host.context_time + time) * host.context_features;
            host.context[base + 2] = 0.0;
            host.context[base + 3] = 0.0;
            host.context[base + 4] = 0.0;
            host.context[base + 5] = 1.0;
            host.information_weight[lane * host.context_time + time] = 0.0;
        }
    }
}

fn refresh_latent_noise(host: &mut PreparedHostBatch, profiles: usize, seed: u64, epoch: usize) {
    for lane in 0..host.lanes {
        let profile = lane % profiles;
        for latent in 0..host.latent_size {
            host.latent_epsilon[lane * host.latent_size + latent] =
                counter_normal(seed, profile, epoch, lane * host.latent_size + latent) as f32;
        }
    }
}

fn mechanism_gates(
    model: &AmortizedPkOde<Flex>,
    model_config: &PkOdeModelConfig,
    corpus: &SyntheticCorpus,
    endpoints: &EndpointConditioningBatch,
    training: &PkOdeTrainingConfig,
) -> Result<(Vec<MechanismGate>, Vec<String>), MlError> {
    let device = Device::<Flex>::default();
    let grid = QueryGridPolicy::InputGrid;
    let request = ReconstructionRequest::from_batch(&corpus.observed, &grid, 2, 2, training.seed)
        .with_endpoint_conditioning(endpoints);
    let host = prepare_host_batch(&request, 0..2, model_config.latent_size)?;
    let output = model.forward(prepare_ode_input::<Flex>(&request, &host, &device)?)?;
    let predicted = output
        .clean_concentration
        .into_data()
        .to_vec::<f32>()
        .map_err(|error| MlError::Reconstruction(error.to_string()))?;
    let (profiles, times) = corpus.truth.concentration.dim();
    let mut sums: BTreeMap<String, (f64, usize, std::collections::BTreeSet<usize>)> =
        BTreeMap::new();
    for profile in 0..profiles {
        if corpus.profiles[profile].partition == CorpusPartition::Train {
            continue;
        }
        let truth = &corpus.profiles[profile];
        let mut labels = vec![
            format!("route::{:?}", corpus.observed.metadata.route[profile]),
            format!("absorption::{:?}", truth.absorption_model),
            format!("elimination::{:?}", truth.elimination_model),
            format!("disposition::{:?}", truth.disposition_model),
            format!("partition::{:?}", truth.partition),
        ];
        labels.push(format!(
            "joint::route::{:?}::disposition::{:?}::elimination::{:?}",
            corpus.observed.metadata.route[profile],
            truth.disposition_model,
            truth.elimination_model
        ));
        if corpus.observed.metadata.route[profile] == opnca_types::Route::Extravascular {
            labels.push(format!(
                "joint::oral::absorption::{:?}::disposition::{:?}::elimination::{:?}",
                truth.absorption_model, truth.disposition_model, truth.elimination_model
            ));
        }
        for time in 0..times {
            let mut prediction = 0.0;
            for draw in 0..2 {
                prediction += predicted[(draw * profiles + profile) * times + time] as f64 / 2.0;
            }
            let residual = prediction.max(1e-12).ln()
                - corpus.truth.concentration[[profile, time]].max(1e-12).ln();
            for label in &labels {
                let entry = sums.entry(label.clone()).or_default();
                entry.0 += residual * residual;
                entry.1 += 1;
                entry.2.insert(profile);
            }
        }
    }
    let required = [
        "route::IntravenousBolus",
        "route::IntravenousInfusion",
        "route::Extravascular",
        "absorption::NotApplicable",
        "absorption::FirstOrder",
        "absorption::LaggedFirstOrder",
        "absorption::ParallelFirstOrder",
        "absorption::Transit",
        "absorption::MichaelisMenten",
        "absorption::DoublePeak",
        "elimination::Linear",
        "elimination::MichaelisMenten",
        "disposition::OneCompartment",
        "disposition::TwoCompartment",
        "disposition::ThreeCompartment",
        "disposition::TriExponential",
        "partition::Validation",
        "partition::CompoundHoldout",
        "partition::ParameterOod",
        "partition::ScheduleOod",
        "partition::StructuralOod",
    ];
    let missing = required
        .into_iter()
        .filter(|stratum| !sums.contains_key(*stratum))
        .map(str::to_owned)
        .collect::<Vec<_>>();
    let gates = sums
        .into_iter()
        .map(|(stratum, (sum, points, profiles))| {
            let log_rmse = (sum / points.max(1) as f64).sqrt();
            MechanismGate {
                stratum,
                profiles: profiles.len(),
                log_rmse,
                maximum_log_rmse: training.maximum_stratum_log_rmse,
                passed: log_rmse <= training.maximum_stratum_log_rmse,
            }
        })
        .collect();
    Ok((gates, missing))
}

fn counter_uniform(seed: u64, a: usize, b: usize, c: usize) -> f64 {
    let bits = counter_bits(seed, a, b, c);
    (bits as f64 + 0.5) / (u64::MAX as f64 + 1.0)
}

fn counter_normal(seed: u64, a: usize, b: usize, c: usize) -> f64 {
    let u1 = counter_uniform(seed, a, b, c * 2).max(f64::MIN_POSITIVE);
    let u2 = counter_uniform(seed, a, b, c * 2 + 1);
    (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
}

fn counter_bits(seed: u64, a: usize, b: usize, c: usize) -> u64 {
    let mut value = seed
        ^ (a as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (b as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9)
        ^ (c as u64).wrapping_mul(0x94D0_49BB_1331_11EB);
    value ^= value >> 30;
    value = value.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    value ^= value >> 27;
    value = value.wrapping_mul(0x94D0_49BB_1331_11EB);
    value ^ (value >> 31)
}

#[cfg(all(test, not(feature = "flex-nca-experiments")))]
mod tests {
    use super::*;
    use crate::data::{generate_synthetic_corpus, SyntheticCorpusConfig};
    use crate::pk_ode::PkOdeSolverConfig;

    #[test]
    fn short_training_run_is_finite_and_reports_stratified_gates() {
        let corpus = generate_synthetic_corpus(&SyntheticCorpusConfig {
            profiles: 40,
            samples_per_profile: 6,
            subjects_per_compound: 2,
            max_time: 12.0,
            ..SyntheticCorpusConfig::default()
        })
        .unwrap();
        let model = PkOdeModelConfig {
            hidden_size: 12,
            latent_size: 4,
            solver: PkOdeSolverConfig {
                substeps_per_interval: 4,
            },
            ..PkOdeModelConfig::default()
        };
        let training = PkOdeTrainingConfig {
            epochs: 4,
            learning_rate: 1e-3,
            posterior_draws: 2,
            maximum_stratum_log_rmse: 100.0,
            seed: 19,
            ..PkOdeTrainingConfig::default()
        };
        let (reconstructor, report) = train_pk_ode_synthetic(&corpus, &model, &training).unwrap();
        assert!(report.initial_loss.is_finite());
        assert!(report.final_loss.is_finite());
        assert!(!report.mechanism_gates.is_empty());
        assert!(!report.missing_required_strata.is_empty());
        assert!(!report.all_mechanism_gates_passed);
        assert!(report
            .mechanism_gates
            .iter()
            .any(|gate| gate.stratum.starts_with("route::")));
        assert!(!checkpoint_bytes(reconstructor.model()).unwrap().is_empty());
    }
}
