use burn::backend::{Autodiff, Flex};
use burn::module::AutodiffModule;
use burn::optim::{AdamConfig, GradientsParams, Optimizer};
use burn::prelude::*;
use burn::tensor::TensorData;
use serde::{Deserialize, Serialize};

use super::{
    checkpoint_bytes, counter_normal, counter_uniform, initialize_flex_f32,
    prepare_host_batch_for_model, sha256, stable_normal_log_cdf, BurnFlexReconstructor,
    LatentAttentiveNp, LatentAttentiveNpConfig, NpForwardOutput, PreparedHostBatch,
};
use crate::data::{CorpusPartition, SyntheticCorpus, SyntheticCorruptionKind};
use crate::endpoints::{EndpointConditioningBatch, EndpointMetric, ENDPOINT_COUNT};
use crate::evaluation::{
    evaluate_synthetic_robustness, RobustnessGateConfig, SyntheticRobustnessReport,
};
use crate::reconstruction::{QueryGridPolicy, ReconstructionRequest};
use crate::CleanCurveConfig;
use crate::MlError;

pub type TrainingBackend = Autodiff<Flex>;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TrainingConfig {
    pub epochs: usize,
    pub learning_rate: f64,
    pub kl_weight: f64,
    #[serde(default = "default_clean_curve_weight")]
    pub clean_curve_weight: f64,
    #[serde(default = "default_endpoint_weight", alias = "exposure_weight")]
    pub endpoint_weight: f64,
    /// Match the latent curve's local curvature rather than merely its values at
    /// isolated sample times.
    #[serde(default = "default_shape_weight")]
    pub shape_weight: f64,
    #[serde(default = "default_context_keep_probability")]
    pub context_keep_probability: f64,
    #[serde(default = "default_posterior_draws")]
    pub posterior_draws: usize,
    #[serde(default = "default_contamination_weight")]
    pub contamination_weight: f64,
    #[serde(default = "default_contamination_log_scale")]
    pub contamination_log_scale: f64,
    pub seed: u64,
}

const fn default_clean_curve_weight() -> f64 {
    4.0
}

const fn default_endpoint_weight() -> f64 {
    0.2
}

const fn default_shape_weight() -> f64 {
    1.0
}

const fn default_context_keep_probability() -> f64 {
    1.0
}

const fn default_posterior_draws() -> usize {
    4
}

const fn default_contamination_weight() -> f64 {
    2.0
}

const fn default_contamination_log_scale() -> f64 {
    1.5
}

impl Default for TrainingConfig {
    fn default() -> Self {
        Self {
            epochs: 200,
            learning_rate: 1e-3,
            kl_weight: 1e-3,
            clean_curve_weight: default_clean_curve_weight(),
            endpoint_weight: default_endpoint_weight(),
            shape_weight: default_shape_weight(),
            context_keep_probability: default_context_keep_probability(),
            posterior_draws: 4,
            contamination_weight: default_contamination_weight(),
            contamination_log_scale: default_contamination_log_scale(),
            seed: 20_260_825,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TrainingReport {
    pub initial_loss: f32,
    pub final_loss: f32,
    pub epochs: usize,
    pub training_profiles: usize,
    pub training_manifest_sha256: String,
    pub clean_truth_supervision: bool,
    pub randomized_context_masks: bool,
    pub full_profile_context: bool,
    pub robust_contamination_likelihood: bool,
    pub endpoint_metrics: Vec<EndpointMetric>,
    pub robustness_gates: SyntheticRobustnessReport,
}

/// Full-batch research training loop. Only profiles assigned to `Train` contribute
/// to the objective; compound, parameter, schedule, and structural holdouts remain
/// evaluation-only.
pub fn train_synthetic(
    corpus: &SyntheticCorpus,
    model_config: &LatentAttentiveNpConfig,
    training_config: &TrainingConfig,
) -> Result<(BurnFlexReconstructor, TrainingReport), MlError> {
    if training_config.epochs == 0
        || !training_config.learning_rate.is_finite()
        || training_config.learning_rate <= 0.0
        || !training_config.kl_weight.is_finite()
        || training_config.kl_weight < 0.0
        || !training_config.clean_curve_weight.is_finite()
        || training_config.clean_curve_weight < 0.0
        || !training_config.endpoint_weight.is_finite()
        || training_config.endpoint_weight < 0.0
        || !training_config.shape_weight.is_finite()
        || training_config.shape_weight < 0.0
        || !(0.0..=1.0).contains(&training_config.context_keep_probability)
        || training_config.context_keep_probability == 0.0
        || training_config.posterior_draws < 2
        || !training_config.contamination_weight.is_finite()
        || training_config.contamination_weight < 0.0
        || !training_config.contamination_log_scale.is_finite()
        || training_config.contamination_log_scale <= 0.0
    {
        return Err(MlError::InvalidRequest(
            "invalid training epochs, learning rate, or loss weights".into(),
        ));
    }
    let device = Device::<TrainingBackend>::default();
    initialize_flex_f32(&device)?;
    TrainingBackend::seed(&device, training_config.seed);
    let mut model = LatentAttentiveNp::<TrainingBackend>::new(model_config, &device)?;
    let mut optimizer = AdamConfig::new().init();
    let grid = QueryGridPolicy::InputGrid;
    let endpoint_half_width = (1.645 * corpus.config.residual_log_sd).max(0.15);
    let mut endpoint_conditioning = EndpointConditioningBatch::from_synthetic_observed(
        &corpus.observed,
        endpoint_half_width,
        0.90,
    )?;
    // Teach one model both common real-data cases: directly computed point summaries
    // and summaries carrying defensible confidence intervals.
    for profile in (0..corpus.observed.concentration.dim().0).step_by(2) {
        for endpoint in 0..ENDPOINT_COUNT {
            endpoint_conditioning.lower[[profile, endpoint]] =
                endpoint_conditioning.median[[profile, endpoint]];
            endpoint_conditioning.upper[[profile, endpoint]] =
                endpoint_conditioning.median[[profile, endpoint]];
            endpoint_conditioning.interval_available[[profile, endpoint]] = false;
        }
    }
    let request = ReconstructionRequest::from_batch(
        &corpus.observed,
        &grid,
        training_config.posterior_draws,
        training_config.posterior_draws,
        training_config.seed,
    )
    .with_endpoint_conditioning(&endpoint_conditioning);
    request.validate()?;
    let host = prepare_host_batch_for_model(
        &request,
        0..training_config.posterior_draws,
        model_config.latent_size,
        model_config.profile_log_scale,
        model_config.reliability_blend || model_config.smooth_neural_field,
    )?;
    let train_profiles = corpus
        .profiles
        .iter()
        .filter(|profile| profile.partition == CorpusPartition::Train)
        .count();
    let targets = training_targets::<TrainingBackend>(
        corpus,
        &endpoint_conditioning,
        training_config.posterior_draws,
        &device,
    )?;
    let train_weight = training_profile_weight::<TrainingBackend>(
        corpus,
        training_config.posterior_draws,
        &device,
    );
    let mut initial_loss = None;
    let mut final_loss = 0.0;
    for epoch in 0..training_config.epochs {
        let mut epoch_host = host.clone_for_epoch();
        randomize_context(
            &mut epoch_host,
            training_config.seed,
            epoch,
            training_config.context_keep_probability,
        );
        let profiles = corpus.observed.concentration.dim().0;
        for draw in 0..training_config.posterior_draws {
            for profile in 0..profiles {
                let lane = draw * profiles + profile;
                for latent in 0..model_config.latent_size {
                    epoch_host.latent_epsilon[lane * model_config.latent_size + latent] =
                        counter_normal(
                            training_config.seed,
                            profile,
                            epoch,
                            draw * model_config.latent_size + latent,
                        ) as f32;
                }
            }
        }
        let output = model.forward(epoch_host.to_burn::<TrainingBackend>(&device));
        let loss = reconstruction_loss(
            &output,
            &targets,
            &train_weight,
            training_config.kl_weight,
            training_config.clean_curve_weight,
            training_config.endpoint_weight,
            training_config.shape_weight,
            training_config.contamination_weight,
            training_config.contamination_log_scale,
            model_config.robust_contamination,
            &corpus.observed.actual_time,
            &device,
        );
        let scalar = loss.clone().into_scalar();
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
    let training_manifest_sha256 = sha256(&manifest);
    let reconstructor = BurnFlexReconstructor::from_trained_parts(
        model,
        model_config.clone(),
        sha256(&checkpoint),
        training_manifest_sha256.clone(),
    );
    let robustness_gates = evaluate_synthetic_robustness(
        &reconstructor,
        corpus,
        Some(&endpoint_conditioning),
        &RobustnessGateConfig {
            clean_curve: CleanCurveConfig {
                draws: training_config.posterior_draws,
                draw_tile_size: training_config.posterior_draws,
                seed: training_config.seed,
                interval_probability: 0.90,
            },
            ..RobustnessGateConfig::default()
        },
    )?;
    Ok((
        reconstructor,
        TrainingReport {
            initial_loss: initial_loss.unwrap_or(final_loss),
            final_loss,
            epochs: training_config.epochs,
            training_profiles: train_profiles,
            training_manifest_sha256,
            clean_truth_supervision: true,
            randomized_context_masks: training_config.context_keep_probability < 1.0,
            full_profile_context: training_config.context_keep_probability == 1.0,
            robust_contamination_likelihood: model_config.robust_contamination,
            endpoint_metrics: EndpointMetric::ALL.to_vec(),
            robustness_gates,
        },
    ))
}

struct TrainingTargets<B: Backend> {
    observed_log: Tensor<B, 3>,
    truth_log: Tensor<B, 3>,
    quantifiable: Tensor<B, 3>,
    blq: Tensor<B, 3>,
    log_lloq: Tensor<B, 3>,
    contaminated: Tensor<B, 3>,
    truth_endpoints: Tensor<B, 3>,
    summary_median: Tensor<B, 3>,
    summary_lower: Tensor<B, 3>,
    summary_upper: Tensor<B, 3>,
    summary_available: Tensor<B, 3>,
    summary_interval_available: Tensor<B, 3>,
}

fn training_targets<B: Backend>(
    corpus: &SyntheticCorpus,
    endpoint_conditioning: &EndpointConditioningBatch,
    draws: usize,
    device: &B::Device,
) -> Result<TrainingTargets<B>, MlError> {
    let (profiles, times) = corpus.observed.concentration.dim();
    let lanes = profiles * draws;
    let mut observed_log = vec![0.0f32; lanes * times];
    let mut truth_log = vec![0.0f32; lanes * times];
    let mut quantifiable = vec![0.0f32; lanes * times];
    let mut blq = vec![0.0f32; lanes * times];
    let mut log_lloq = vec![0.0f32; lanes * times];
    let mut contaminated = vec![0.0f32; lanes * times];
    for draw in 0..draws {
        for profile in 0..profiles {
            for time in 0..times {
                let index = (draw * profiles + profile) * times + time;
                let clean = corpus.truth.concentration[[profile, time]].max(1e-12);
                truth_log[index] = clean.ln() as f32;
                let quant = corpus.observed.observed[[profile, time]]
                    && !corpus.observed.blq[[profile, time]]
                    && !corpus.observed.missing[[profile, time]];
                quantifiable[index] = quant as u8 as f32;
                blq[index] = corpus.observed.blq[[profile, time]] as u8 as f32;
                if quant {
                    observed_log[index] = corpus.observed.concentration[[profile, time]]
                        .max(1e-12)
                        .ln() as f32;
                }
                log_lloq[index] = corpus
                    .observed
                    .lloq
                    .as_ref()
                    .map_or(0.0, |values| values[[profile, time]].max(1e-12).ln())
                    as f32;
                contaminated[index] = (corpus.corruptions[[profile, time]]
                    != SyntheticCorruptionKind::None) as u8
                    as f32;
            }
        }
    }
    let truth_endpoint_batch = EndpointConditioningBatch::from_synthetic_truth(&corpus.truth)?;
    let endpoint_values =
        |batch: &EndpointConditioningBatch,
         selector: fn(&EndpointConditioningBatch) -> &ndarray::Array2<f64>| {
            let values = selector(batch);
            (0..draws)
                .flat_map(|_| {
                    (0..profiles).flat_map(|profile| {
                        (0..ENDPOINT_COUNT).map(move |endpoint| {
                            transform_endpoint(
                                EndpointMetric::ALL[endpoint],
                                values[[profile, endpoint]],
                                profile_time_scale(corpus, profile),
                            ) as f32
                        })
                    })
                })
                .collect::<Vec<_>>()
        };
    let available = (0..draws)
        .flat_map(|_| {
            (0..profiles).flat_map(|profile| {
                (0..ENDPOINT_COUNT).map(move |endpoint| {
                    endpoint_conditioning.available[[profile, endpoint]] as u8 as f32
                })
            })
        })
        .collect::<Vec<_>>();
    let interval_available = (0..draws)
        .flat_map(|_| {
            (0..profiles).flat_map(|profile| {
                (0..ENDPOINT_COUNT).map(move |endpoint| {
                    endpoint_conditioning.interval_available[[profile, endpoint]] as u8 as f32
                })
            })
        })
        .collect::<Vec<_>>();
    let tensor = |values| Tensor::from_data(TensorData::new(values, [lanes, times, 1]), device);
    let endpoint_tensor =
        |values| Tensor::from_data(TensorData::new(values, [lanes, ENDPOINT_COUNT, 1]), device);
    Ok(TrainingTargets {
        observed_log: tensor(observed_log),
        truth_log: tensor(truth_log),
        quantifiable: tensor(quantifiable),
        blq: tensor(blq),
        log_lloq: tensor(log_lloq),
        contaminated: tensor(contaminated),
        truth_endpoints: endpoint_tensor(endpoint_values(&truth_endpoint_batch, |batch| {
            &batch.median
        })),
        summary_median: endpoint_tensor(endpoint_values(endpoint_conditioning, |batch| {
            &batch.median
        })),
        summary_lower: endpoint_tensor(endpoint_values(endpoint_conditioning, |batch| {
            &batch.lower
        })),
        summary_upper: endpoint_tensor(endpoint_values(endpoint_conditioning, |batch| {
            &batch.upper
        })),
        summary_available: endpoint_tensor(available),
        summary_interval_available: endpoint_tensor(interval_available),
    })
}

fn training_profile_weight<B: Backend>(
    corpus: &SyntheticCorpus,
    draws: usize,
    device: &B::Device,
) -> Tensor<B, 3> {
    let (profiles, times) = corpus.observed.concentration.dim();
    let values = (0..draws)
        .flat_map(|_| {
            (0..profiles).flat_map(|profile| {
                let value =
                    (corpus.profiles[profile].partition == CorpusPartition::Train) as u8 as f32;
                std::iter::repeat_n(value, times)
            })
        })
        .collect::<Vec<_>>();
    Tensor::from_data(
        TensorData::new(values, [profiles * draws, times, 1]),
        device,
    )
}

#[allow(clippy::too_many_arguments)]
fn reconstruction_loss<B: burn::tensor::backend::AutodiffBackend>(
    output: &NpForwardOutput<B>,
    target: &TrainingTargets<B>,
    train_weight: &Tensor<B, 3>,
    kl_weight: f64,
    clean_curve_weight: f64,
    endpoint_weight: f64,
    shape_weight: f64,
    contamination_weight: f64,
    contamination_log_scale: f64,
    robust_contamination: bool,
    actual_time: &ndarray::Array2<f64>,
    device: &B::Device,
) -> Tensor<B, 1> {
    let log_sd = output.observation_log_sd.clone();
    let residual = target.observed_log.clone() - output.clean_log_concentration.clone();
    let normal_nll = residual.clone().powf_scalar(2.0) / log_sd.clone().mul_scalar(2.0).exp() * 0.5
        + log_sd.clone()
        + 0.5 * (2.0 * std::f64::consts::PI).ln();
    let censor_z = (target.log_lloq.clone() - output.clean_log_concentration.clone())
        / output.observation_log_sd.clone().exp();
    let censored_nll = stable_normal_log_cdf(censor_z).neg();
    let likelihood_weight =
        (target.quantifiable.clone() + target.blq.clone()) * train_weight.clone();
    let point_nll = if robust_contamination {
        let broad_log_sd = log_sd.clone() + contamination_log_scale;
        let broad_nll = residual.powf_scalar(2.0) / broad_log_sd.clone().mul_scalar(2.0).exp()
            * 0.5
            + broad_log_sd
            + 0.5 * (2.0 * std::f64::consts::PI).ln();
        let probability = output
            .contamination_probability
            .clone()
            .clamp(1e-5, 1.0 - 1e-5);
        ((normal_nll.clone().neg().exp() * (Tensor::ones_like(&probability) - probability.clone())
            + broad_nll.neg().exp() * probability)
            .clamp_min(1e-20))
        .log()
        .neg()
    } else {
        normal_nll
    };
    let likelihood = (point_nll * target.quantifiable.clone() + censored_nll * target.blq.clone())
        * train_weight.clone();
    let likelihood = likelihood.sum() / likelihood_weight.sum().clamp_min(1.0);

    let contamination = if robust_contamination {
        let probability = output
            .contamination_probability
            .clone()
            .clamp(1e-5, 1.0 - 1e-5);
        let binary_cross_entropy = (target.contaminated.clone() * probability.clone().log()
            + (Tensor::ones_like(&target.contaminated) - target.contaminated.clone())
                * (Tensor::ones_like(&probability) - probability).log())
        .neg();
        let weight = target.quantifiable.clone() * train_weight.clone();
        let positives = (target.contaminated.clone() * weight.clone())
            .sum()
            .clamp_min(1.0);
        let negatives = ((Tensor::ones_like(&target.contaminated) - target.contaminated.clone())
            * weight.clone())
        .sum()
        .clamp_min(1.0);
        let positive_weight = (negatives / positives).detach().reshape([1, 1, 1]);
        let class_weight = target.contaminated.clone() * positive_weight
            + (Tensor::ones_like(&target.contaminated) - target.contaminated.clone());
        (binary_cross_entropy * class_weight * weight.clone()).sum() / weight.sum().clamp_min(1.0)
    } else {
        Tensor::zeros([1], device)
    };

    let clean_curve = ((output.clean_log_concentration.clone() - target.truth_log.clone())
        .powf_scalar(2.0)
        * train_weight.clone())
    .sum()
        / train_weight.clone().sum().clamp_min(1.0);

    let kl = (output.latent_mean.clone().powf_scalar(2.0)
        + output.latent_log_sd.clone().mul_scalar(2.0).exp()
        - 1.0
        - output.latent_log_sd.clone().mul_scalar(2.0))
    .mean()
        * 0.5;
    let endpoints = endpoint_loss(
        output.clean_log_concentration.clone().exp(),
        target,
        train_weight.clone(),
        actual_time,
        device,
        robust_contamination,
    );
    let shape = shape_loss(
        output.clean_log_concentration.clone().exp(),
        target.truth_log.clone().exp(),
        train_weight.clone(),
        actual_time,
        device,
    );
    likelihood
        + clean_curve * clean_curve_weight
        + contamination * contamination_weight
        + kl * kl_weight
        + endpoints * endpoint_weight
        + shape * shape_weight
}

fn shape_loss<B: burn::tensor::backend::AutodiffBackend>(
    predicted: Tensor<B, 3>,
    truth: Tensor<B, 3>,
    train_weight: Tensor<B, 3>,
    actual_time: &ndarray::Array2<f64>,
    device: &B::Device,
) -> Tensor<B, 1> {
    let [lanes, times, _] = predicted.dims();
    if times < 3 {
        return Tensor::zeros([1], device);
    }
    let profiles = actual_time.dim().0;
    let fractions = (0..lanes)
        .flat_map(|lane| {
            let profile = lane % profiles;
            (1..times - 1).map(move |time| {
                let left = actual_time[[profile, time - 1]];
                let middle = actual_time[[profile, time]];
                let right = actual_time[[profile, time + 1]];
                ((middle - left) / (right - left).max(f64::EPSILON)) as f32
            })
        })
        .collect::<Vec<_>>();
    let fraction = Tensor::from_data(TensorData::new(fractions, [lanes, times - 2, 1]), device);
    let curvature = |values: Tensor<B, 3>| {
        let left = values.clone().slice_dim(1, 0..times - 2);
        let middle = values.clone().slice_dim(1, 1..times - 1);
        let right = values.clone().slice_dim(1, 2..times);
        middle - left * (Tensor::ones_like(&fraction) - fraction.clone()) - right * fraction.clone()
    };
    let scale = truth.clone().max_dim(1).clamp_min(1e-6);
    let residual = (curvature(predicted) - curvature(truth)) / scale.expand([lanes, times - 2, 1]);
    let weight = train_weight.slice_dim(1, 1..times - 1);
    (residual.powf_scalar(2.0) * weight.clone()).sum() / weight.sum().clamp_min(1.0)
}

fn endpoint_loss<B: burn::tensor::backend::AutodiffBackend>(
    predicted: Tensor<B, 3>,
    target: &TrainingTargets<B>,
    train_weight: Tensor<B, 3>,
    actual_time: &ndarray::Array2<f64>,
    device: &B::Device,
    robust_reconstruction: bool,
) -> Tensor<B, 1> {
    let [lanes, times, _] = predicted.dims();
    if times < 2 {
        return Tensor::zeros([1], device);
    }
    let profiles = actual_time.dim().0;
    let time_values = (0..lanes)
        .flat_map(|lane| {
            let profile = lane % profiles;
            (0..times).map(move |time| actual_time[[profile, time]] as f32)
        })
        .collect::<Vec<_>>();
    let time_tensor = Tensor::from_data(TensorData::new(time_values, [lanes, times, 1]), device);
    let widths = (0..lanes)
        .flat_map(|lane| {
            let profile = lane % profiles;
            (1..times).map(move |time| {
                (actual_time[[profile, time]] - actual_time[[profile, time - 1]]) as f32
            })
        })
        .collect::<Vec<_>>();
    let widths = Tensor::from_data(TensorData::new(widths, [lanes, times - 1, 1]), device);
    let pred_left = predicted.clone().slice_dim(1, 0..times - 1);
    let pred_right = predicted.clone().slice_dim(1, 1..times);
    let pred_auc = ((pred_left + pred_right) * widths.clone() * 0.5).sum_dim(1);
    let weighted = predicted.clone() * time_tensor.clone();
    let weighted_left = weighted.clone().slice_dim(1, 0..times - 1);
    let weighted_right = weighted.slice_dim(1, 1..times);
    let pred_aumc = ((weighted_left + weighted_right) * widths.clone() * 0.5).sum_dim(1);
    let partial_times = (times / 2 + 1).min(times);
    let pred_partial = {
        let left = predicted.clone().slice_dim(1, 0..partial_times - 1);
        let right = predicted.clone().slice_dim(1, 1..partial_times);
        ((left + right) * widths.clone().slice_dim(1, 0..partial_times - 1) * 0.5).sum_dim(1)
    };
    let pred_cmax = predicted.clone().max_dim(1);
    let pred_clast = predicted.clone().slice_dim(1, times - 1..times);
    let soft_tmax = (burn::tensor::activation::softmax(predicted.clone().log().mul_scalar(6.0), 1)
        * time_tensor.clone())
    .sum_dim(1);
    let time_scale = time_tensor.clone().max_dim(1).clamp_min(1.0);
    let predicted_endpoints = Tensor::cat(
        vec![
            pred_auc.clamp_min(1e-12).log(),
            pred_cmax.clamp_min(1e-12).log(),
            soft_tmax / time_scale,
            pred_aumc.clamp_min(1e-12).log(),
            pred_clast.clamp_min(1e-12).log(),
        ],
        1,
    );

    // Differentiable partial AUC is retained in L_endpoints even though it is not a
    // fixed conditioning channel (its upper boundary is schedule-specific).
    let truth = target.truth_endpoints.clone();
    let endpoint_profile_weight =
        train_weight
            .clone()
            .slice_dim(1, 0..1)
            .expand([lanes, ENDPOINT_COUNT, 1]);
    let clean_endpoint = ((predicted_endpoints.clone() - truth).powf_scalar(2.0)
        * endpoint_profile_weight.clone())
    .sum()
        / endpoint_profile_weight.clone().sum().clamp_min(1.0);

    let below = (target.summary_lower.clone() - predicted_endpoints.clone()).clamp_min(0.0);
    let above = (predicted_endpoints.clone() - target.summary_upper.clone()).clamp_min(0.0);
    let summary_weight = target.summary_available.clone() * endpoint_profile_weight.clone();
    let interval_hinge =
        ((below.powf_scalar(2.0) + above.powf_scalar(2.0)) * summary_weight.clone()).sum()
            / summary_weight.sum().clamp_min(1.0);

    // On the transformed scale, the posterior-draw mean approximates the endpoint
    // median and the draw SD is matched to the supplied central 90% interval. This
    // prevents "inside the interval" from degenerating into a point-mass solution.
    let posterior_draws = lanes / profiles;
    let by_draw = predicted_endpoints.reshape([posterior_draws, profiles, ENDPOINT_COUNT]);
    let draw_mean = by_draw.clone().mean_dim(0);
    let draw_sd = ((by_draw
        - draw_mean
            .clone()
            .expand([posterior_draws, profiles, ENDPOINT_COUNT]))
    .powf_scalar(2.0)
    .mean_dim(0)
        + 1e-8)
        .sqrt();
    let summary_median = target
        .summary_median
        .clone()
        .slice_dim(0, 0..profiles)
        .reshape([1, profiles, ENDPOINT_COUNT]);
    let summary_lower = target
        .summary_lower
        .clone()
        .slice_dim(0, 0..profiles)
        .reshape([1, profiles, ENDPOINT_COUNT]);
    let summary_upper = target
        .summary_upper
        .clone()
        .slice_dim(0, 0..profiles)
        .reshape([1, profiles, ENDPOINT_COUNT]);
    let target_sd = (summary_upper - summary_lower) / (2.0 * 1.645);
    let location_weight = target
        .summary_available
        .clone()
        .slice_dim(0, 0..profiles)
        .reshape([1, profiles, ENDPOINT_COUNT])
        * train_weight
            .clone()
            .slice_dim(0, 0..profiles)
            .slice_dim(1, 0..1)
            .reshape([1, profiles, 1])
            .expand([1, profiles, ENDPOINT_COUNT]);
    let scale_weight = target
        .summary_interval_available
        .clone()
        .slice_dim(0, 0..profiles)
        .reshape([1, profiles, ENDPOINT_COUNT])
        * location_weight.clone();
    let location = ((draw_mean - summary_median).powf_scalar(2.0) * location_weight.clone()).sum()
        / location_weight.sum().clamp_min(1.0);
    let scale = ((draw_sd - target_sd).powf_scalar(2.0) * scale_weight.clone()).sum()
        / scale_weight.sum().clamp_min(1.0);
    let distribution = location + scale;

    let midpoint = partial_times - 1;
    let truth_partial = linear_auc_prefix(
        target.truth_log.clone().exp(),
        actual_time,
        midpoint,
        device,
    );
    let partial_loss = ((pred_partial.clamp_min(1e-12).log()
        - truth_partial.clamp_min(1e-12).log())
    .powf_scalar(2.0)
        * train_weight.slice_dim(1, 0..1))
    .mean();
    if robust_reconstruction {
        // Raw NCA summaries are retained as input features, but a summary distorted
        // by the very point under assessment must not become a hard reconstruction
        // target. Synthetic clean endpoints provide the supervised target here.
        clean_endpoint + partial_loss
    } else {
        clean_endpoint + distribution * 0.5 + interval_hinge * 0.1 + partial_loss
    }
}

fn linear_auc_prefix<B: burn::tensor::backend::AutodiffBackend>(
    concentration: Tensor<B, 3>,
    actual_time: &ndarray::Array2<f64>,
    last: usize,
    device: &B::Device,
) -> Tensor<B, 3> {
    let [lanes, _, _] = concentration.dims();
    let profiles = actual_time.dim().0;
    let widths = (0..lanes)
        .flat_map(|lane| {
            let profile = lane % profiles;
            (1..=last).map(move |time| {
                (actual_time[[profile, time]] - actual_time[[profile, time - 1]]) as f32
            })
        })
        .collect::<Vec<_>>();
    let widths = Tensor::from_data(TensorData::new(widths, [lanes, last, 1]), device);
    let left = concentration.clone().slice_dim(1, 0..last);
    let right = concentration.slice_dim(1, 1..last + 1);
    ((left + right) * widths * 0.5).sum_dim(1)
}

fn profile_time_scale(corpus: &SyntheticCorpus, profile: usize) -> f64 {
    corpus
        .observed
        .actual_time
        .row(profile)
        .iter()
        .copied()
        .filter(|value| value.is_finite())
        .fold(1.0, f64::max)
}

fn transform_endpoint(metric: EndpointMetric, value: f64, time_scale: f64) -> f64 {
    if metric == EndpointMetric::Tmax {
        value / time_scale.max(1.0)
    } else {
        value.max(1e-12).ln()
    }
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

impl PreparedHostBatch {
    fn clone_for_epoch(&self) -> Self {
        Self {
            context: self.context.clone(),
            context_padding: self.context_padding.clone(),
            information_weight: self.information_weight.clone(),
            query: self.query.clone(),
            endpoint_summary: self.endpoint_summary.clone(),
            latent_epsilon: self.latent_epsilon.clone(),
            lanes: self.lanes,
            context_time: self.context_time,
            max_query_time: self.max_query_time,
            query_features: self.query_features,
            context_features: self.context_features,
            latent_size: self.latent_size,
            query_grid: self.query_grid.clone(),
            diagnostics: self.diagnostics.clone(),
        }
    }
}

#[cfg(all(test, not(feature = "flex-nca-experiments")))]
mod tests {
    use super::*;
    use crate::data::{generate_synthetic_corpus, SyntheticCorpusConfig};

    #[test]
    fn short_deterministic_training_run_is_finite_and_improves_objective() {
        let corpus = generate_synthetic_corpus(&SyntheticCorpusConfig {
            profiles: 24,
            samples_per_profile: 8,
            subjects_per_compound: 4,
            ..SyntheticCorpusConfig::default()
        })
        .unwrap();
        let model = LatentAttentiveNpConfig {
            hidden_size: 16,
            latent_size: 4,
            attention_heads: 4,
            ..LatentAttentiveNpConfig::default()
        };
        let training = TrainingConfig {
            epochs: 8,
            learning_rate: 2e-3,
            seed: 17,
            posterior_draws: 2,
            ..TrainingConfig::default()
        };
        let (reconstructor, report) = train_synthetic(&corpus, &model, &training).unwrap();
        assert!(report.initial_loss.is_finite());
        assert!(report.final_loss.is_finite());
        assert!(report.final_loss < report.initial_loss);
        let bytes = checkpoint_bytes(reconstructor.model()).unwrap();
        assert!(!bytes.is_empty());
    }
}
