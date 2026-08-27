//! Batched direct PK-ODE fitting used to distinguish decoder failure from encoder failure.
//!
//! This is an assessment tool, not an inference-time reconstructor. Each profile/restart
//! owns one row in a learned parameter table, but every optimization and ODE step executes
//! across the complete table. No profile is dispatched as an independent execution unit.

use burn::backend::{Autodiff, Flex};
use burn::module::{AutodiffModule, Param};
use burn::optim::{AdamConfig, GradientsParams, Optimizer};
use burn::prelude::*;
use burn::tensor::TensorData;
use opnca_types::{BatchInput, Route};
use serde::{Deserialize, Serialize};

use crate::burn_model::initialize_flex_f32;
use crate::pk_ode::{
    PkOdeParameters, PkOdeSolverConfig, PkRouteBatch, StructuredPkOde, PK_PARAMETER_COUNT,
};
use crate::MlError;

type TrainingBackend = Autodiff<Flex>;

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum DirectFitMode {
    /// Fit every parameter exposed by the current decoder.
    Unconstrained,
    /// Oral data use apparent clearance/volumes, with F fixed to one and lag fixed to zero.
    OralApparentNoLag,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DirectFitConfig {
    pub epochs: usize,
    pub learning_rate: f64,
    pub restarts: usize,
    pub early_phase_end: f64,
    pub early_phase_weight: f64,
    pub raw_parameter_prior_weight: f64,
    pub maximum_lag_time: f32,
    pub seed: u64,
    pub solver: PkOdeSolverConfig,
}

impl Default for DirectFitConfig {
    fn default() -> Self {
        Self {
            epochs: 600,
            learning_rate: 2e-2,
            restarts: 4,
            early_phase_end: 4.0,
            early_phase_weight: 2.0,
            raw_parameter_prior_weight: 1e-6,
            maximum_lag_time: 12.0,
            seed: 20_260_825,
            solver: PkOdeSolverConfig::default(),
        }
    }
}

impl DirectFitConfig {
    fn validate(&self) -> Result<(), MlError> {
        if self.epochs == 0
            || self.restarts == 0
            || !self.learning_rate.is_finite()
            || self.learning_rate <= 0.0
            || !self.early_phase_end.is_finite()
            || self.early_phase_end <= 0.0
            || !self.early_phase_weight.is_finite()
            || self.early_phase_weight < 0.0
            || !self.raw_parameter_prior_weight.is_finite()
            || self.raw_parameter_prior_weight < 0.0
            || !self.maximum_lag_time.is_finite()
            || self.maximum_lag_time <= 0.0
        {
            return Err(MlError::InvalidRequest(
                "invalid direct PK-ODE fit configuration".into(),
            ));
        }
        self.solver.validate()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DirectFitParameterEstimate {
    pub clearance_or_clearance_over_f: f64,
    pub central_volume_or_volume_over_f: f64,
    pub peripheral_clearance: f64,
    pub peripheral_volume_or_volume_over_f: f64,
    pub deep_clearance: f64,
    pub deep_volume_or_volume_over_f: f64,
    pub absorption_fast: f64,
    pub absorption_slow: f64,
    pub transit_rate: f64,
    pub lag_time: f64,
    pub fast_fraction: f64,
    pub slow_fraction: f64,
    pub transit_fraction: f64,
    pub bioavailability: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DirectFitCurvePoint {
    pub actual_time: f64,
    pub target_concentration: f64,
    pub fitted_concentration: f64,
    pub used_for_fit: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DirectFitProfileResult {
    pub profile_id: String,
    pub route: Route,
    pub selected_restart: usize,
    pub log_rmse: f64,
    /// Log-RMSE after the declared dose time. This separates a route-structural
    /// time-zero mismatch from the model's ability to represent the postdose curve.
    pub postdose_log_rmse: Option<f64>,
    pub early_log_rmse: Option<f64>,
    pub auc_target: f64,
    pub auc_fitted: f64,
    pub auc_ratio: Option<f64>,
    pub cmax_target: f64,
    pub cmax_fitted: f64,
    pub cmax_ratio: Option<f64>,
    pub tmax_target: f64,
    pub tmax_fitted: f64,
    pub tmax_error: f64,
    pub parameters: DirectFitParameterEstimate,
    pub curve: Vec<DirectFitCurvePoint>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DirectFitReport {
    pub mode: DirectFitMode,
    pub config: DirectFitConfig,
    pub profiles: usize,
    pub fitted_observations: usize,
    pub initial_loss: f32,
    pub final_loss: f32,
    pub selected_log_rmse: f64,
    pub selected_postdose_log_rmse: Option<f64>,
    pub selected_early_log_rmse: Option<f64>,
    pub profile_results: Vec<DirectFitProfileResult>,
}

#[derive(Module, Debug)]
struct DirectParameterTable<B: Backend> {
    raw: Param<Tensor<B, 2>>,
}

impl<B: Backend> DirectParameterTable<B> {
    fn new(initial: Vec<f32>, lanes: usize, device: &B::Device) -> Self {
        Self {
            raw: Param::from_tensor(Tensor::from_data(
                TensorData::new(initial, [lanes, PK_PARAMETER_COUNT]),
                device,
            )),
        }
    }
}

struct PreparedDirectBatch<B: Backend> {
    actual_time: Tensor<B, 2>,
    route: PkRouteBatch<B>,
    oral: Tensor<B, 2>,
    target_log: Tensor<B, 2>,
    fit_weight: Tensor<B, 2>,
}

/// Directly optimize one parameter row per profile and restart while retaining a
/// single whole-batch ODE execution. The best restart is selected per profile only
/// after optimization, at the assessment/presentation boundary.
pub fn fit_direct_pk_ode(
    batch: &BatchInput,
    mode: DirectFitMode,
    config: &DirectFitConfig,
) -> Result<DirectFitReport, MlError> {
    config.validate()?;
    let (profiles, times) = batch.concentration.dim();
    if profiles == 0 || times < 2 {
        return Err(MlError::Dataset(
            "direct PK-ODE fitting requires profiles with at least two samples".into(),
        ));
    }
    let fitted_observations = fit_mask(batch).into_iter().filter(|value| *value).count();
    if fitted_observations == 0 {
        return Err(MlError::Dataset(
            "direct PK-ODE fitting found no quantifiable observations".into(),
        ));
    }

    let device = Device::<TrainingBackend>::default();
    initialize_flex_f32(&device)?;
    TrainingBackend::seed(&device, config.seed);
    let lanes = profiles * config.restarts;
    let mut table = DirectParameterTable::<TrainingBackend>::new(
        initial_raw_parameters(profiles, config.restarts),
        lanes,
        &device,
    );
    let prepared = prepare_batch::<TrainingBackend>(batch, config.restarts, config, &device)?;
    let solver = StructuredPkOde::new(config.solver.clone())?;
    let mut optimizer = AdamConfig::new().init();
    let mut initial_loss = None;
    let mut final_loss = 0.0;
    for epoch in 0..config.epochs {
        let raw = table.raw.val();
        let parameters = apply_mode(
            PkOdeParameters::from_raw(raw.clone(), config.maximum_lag_time),
            prepared.oral.clone(),
            mode,
        );
        let prediction = solver
            .solve(
                prepared.actual_time.clone(),
                prepared.route.clone(),
                parameters,
            )?
            .concentration
            .clamp_min(1e-12);
        let squared = (prediction.log() - prepared.target_log.clone()).powf_scalar(2.0)
            * prepared.fit_weight.clone();
        let profile_loss =
            squared.sum_dim(1) / prepared.fit_weight.clone().sum_dim(1).clamp_min(1.0);
        let loss =
            profile_loss.mean() + raw.powf_scalar(2.0).mean() * config.raw_parameter_prior_weight;
        let scalar = loss.clone().into_scalar();
        if !scalar.is_finite() {
            return Err(MlError::Reconstruction(format!(
                "direct PK-ODE fitting produced non-finite loss at epoch {epoch}"
            )));
        }
        initial_loss.get_or_insert(scalar);
        final_loss = scalar;
        let gradients = GradientsParams::from_grads(loss.backward(), &table);
        table = optimizer.step(config.learning_rate, table, gradients);
    }

    let table = table.valid();
    let device = Device::<Flex>::default();
    let prepared = prepare_batch::<Flex>(batch, config.restarts, config, &device)?;
    let parameters = apply_mode(
        PkOdeParameters::from_raw(table.raw.val(), config.maximum_lag_time),
        prepared.oral,
        mode,
    );
    let prediction = StructuredPkOde::new(config.solver.clone())?
        .solve(prepared.actual_time, prepared.route, parameters.clone())?
        .concentration
        .into_data()
        .to_vec::<f32>()
        .map_err(|error| MlError::Reconstruction(error.to_string()))?;
    let parameter_values = parameter_values(parameters)?;
    build_report(
        batch,
        mode,
        config,
        prediction,
        parameter_values,
        fitted_observations,
        initial_loss.unwrap_or(final_loss),
        final_loss,
    )
}

fn apply_mode<B: Backend>(
    mut parameters: PkOdeParameters<B>,
    oral: Tensor<B, 2>,
    mode: DirectFitMode,
) -> PkOdeParameters<B> {
    if mode == DirectFitMode::OralApparentNoLag {
        let non_oral = Tensor::ones_like(&oral) - oral.clone();
        parameters.lag_time = parameters.lag_time * non_oral.clone();
        parameters.bioavailability = parameters.bioavailability * non_oral + oral;
    }
    parameters
}

fn prepare_batch<B: Backend>(
    batch: &BatchInput,
    restarts: usize,
    config: &DirectFitConfig,
    device: &B::Device,
) -> Result<PreparedDirectBatch<B>, MlError> {
    let (profiles, times) = batch.concentration.dim();
    let lanes = profiles * restarts;
    let mask = fit_mask(batch);
    let mut actual_time = Vec::with_capacity(lanes * times);
    let mut target_log = Vec::with_capacity(lanes * times);
    let mut fit_weight = Vec::with_capacity(lanes * times);
    let mut dose = Vec::with_capacity(lanes);
    let mut bolus = Vec::with_capacity(lanes);
    let mut infusion = Vec::with_capacity(lanes);
    let mut oral = Vec::with_capacity(lanes);
    let mut duration = Vec::with_capacity(lanes);
    for _restart in 0..restarts {
        for profile in 0..profiles {
            let route = batch.metadata.route[profile];
            dose.push(batch.metadata.dose[[profile, 0]] as f32);
            bolus.push((route == Route::IntravenousBolus) as u8 as f32);
            infusion.push((route == Route::IntravenousInfusion) as u8 as f32);
            oral.push((route == Route::Extravascular) as u8 as f32);
            duration.push(
                batch
                    .metadata
                    .infusion_duration
                    .as_ref()
                    .map_or(0.0, |values| values[[profile, 0]]) as f32,
            );
            for time in 0..times {
                let flat = profile * times + time;
                let value = batch.concentration[[profile, time]];
                if mask[flat] && (!value.is_finite() || value < 0.0) {
                    return Err(MlError::Dataset(format!(
                        "direct PK-ODE target must be finite and nonnegative at profile {profile}, time {time}"
                    )));
                }
                let actual = batch.actual_time[[profile, time]];
                actual_time.push(actual as f32);
                target_log.push(value.max(1e-12).ln() as f32);
                let early = actual <= config.early_phase_end;
                fit_weight.push(if mask[flat] {
                    (1.0 + config.early_phase_weight * early as u8 as f64) as f32
                } else {
                    0.0
                });
            }
        }
    }
    let matrix = |values| Tensor::from_data(TensorData::new(values, [lanes, times]), device);
    let column = |values| Tensor::from_data(TensorData::new(values, [lanes, 1]), device);
    let oral = column(oral);
    Ok(PreparedDirectBatch {
        actual_time: matrix(actual_time),
        route: PkRouteBatch {
            dose: column(dose),
            intravenous_bolus: column(bolus),
            intravenous_infusion: column(infusion),
            extravascular: oral.clone(),
            infusion_duration: column(duration),
        },
        oral,
        target_log: matrix(target_log),
        fit_weight: matrix(fit_weight),
    })
}

fn fit_mask(batch: &BatchInput) -> Vec<bool> {
    let (profiles, times) = batch.concentration.dim();
    (0..profiles)
        .flat_map(|profile| {
            (0..times).map(move |time| {
                !batch.structural[[profile, time]]
                    && batch.observed[[profile, time]]
                    && !batch.blq[[profile, time]]
                    && !batch.missing[[profile, time]]
                    && !batch.excluded[[profile, time]]
            })
        })
        .collect()
}

fn initial_raw_parameters(profiles: usize, restarts: usize) -> Vec<f32> {
    let mut values = vec![0.0; profiles * restarts * PK_PARAMETER_COUNT];
    const SCALE: [f32; 4] = [-0.65, 0.0, 0.65, 0.25];
    const LAG: [f32; 4] = [-6.0, -1.0, 1.0, 3.0];
    const FRACTIONS: [[f32; 3]; 4] = [
        [4.0, -4.0, -4.0],
        [2.0, 1.0, -4.0],
        [-4.0, -4.0, 4.0],
        [0.0, 0.0, 0.0],
    ];
    for restart in 0..restarts {
        for profile in 0..profiles {
            let base = (restart * profiles + profile) * PK_PARAMETER_COUNT;
            let slot = restart % 4;
            for parameter in 0..6 {
                values[base + parameter] = SCALE[slot];
            }
            values[base + 9] = LAG[slot];
            values[base + 10..base + 13].copy_from_slice(&FRACTIONS[slot]);
            values[base + 13] = SCALE[(slot + 1) % 4];
        }
    }
    values
}

struct ParameterValues {
    columns: [Vec<f32>; 11],
    fractions: Vec<f32>,
}

fn parameter_values<B: Backend>(
    parameters: PkOdeParameters<B>,
) -> Result<ParameterValues, MlError> {
    let vector = |tensor: Tensor<B, 2>| {
        tensor
            .into_data()
            .to_vec::<f32>()
            .map_err(|error| MlError::Reconstruction(error.to_string()))
    };
    Ok(ParameterValues {
        columns: [
            vector(parameters.clearance)?,
            vector(parameters.central_volume)?,
            vector(parameters.peripheral_clearance)?,
            vector(parameters.peripheral_volume)?,
            vector(parameters.deep_clearance)?,
            vector(parameters.deep_volume)?,
            vector(parameters.absorption_fast)?,
            vector(parameters.absorption_slow)?,
            vector(parameters.transit_rate)?,
            vector(parameters.lag_time)?,
            vector(parameters.bioavailability)?,
        ],
        fractions: vector(parameters.absorption_fractions)?,
    })
}

#[allow(clippy::too_many_arguments)]
fn build_report(
    batch: &BatchInput,
    mode: DirectFitMode,
    config: &DirectFitConfig,
    prediction: Vec<f32>,
    parameters: ParameterValues,
    fitted_observations: usize,
    initial_loss: f32,
    final_loss: f32,
) -> Result<DirectFitReport, MlError> {
    let (profiles, times) = batch.concentration.dim();
    let mask = fit_mask(batch);
    let mut results = Vec::with_capacity(profiles);
    for profile in 0..profiles {
        let mut best = None;
        for restart in 0..config.restarts {
            let lane = restart * profiles + profile;
            let error = (0..times)
                .filter(|&time| mask[profile * times + time])
                .map(|time| {
                    let fitted = prediction[lane * times + time] as f64;
                    let target = batch.concentration[[profile, time]];
                    (fitted.max(1e-12).ln() - target.max(1e-12).ln()).powi(2)
                })
                .sum::<f64>();
            let count = (0..times)
                .filter(|&time| mask[profile * times + time])
                .count();
            let rmse = (error / count.max(1) as f64).sqrt();
            if best.is_none_or(|(_, best_rmse)| rmse < best_rmse) {
                best = Some((restart, rmse));
            }
        }
        let (restart, log_rmse) = best.expect("at least one configured restart");
        let lane = restart * profiles + profile;
        let target = (0..times)
            .map(|time| batch.concentration[[profile, time]])
            .collect::<Vec<_>>();
        let fitted = (0..times)
            .map(|time| prediction[lane * times + time] as f64)
            .collect::<Vec<_>>();
        let time_values = (0..times)
            .map(|time| batch.actual_time[[profile, time]])
            .collect::<Vec<_>>();
        let early_errors = (0..times)
            .filter(|&time| {
                mask[profile * times + time] && time_values[time] <= config.early_phase_end
            })
            .map(|time| (fitted[time].max(1e-12).ln() - target[time].max(1e-12).ln()).powi(2))
            .collect::<Vec<_>>();
        let postdose_errors = (0..times)
            .filter(|&time| mask[profile * times + time] && time_values[time] > f64::EPSILON)
            .map(|time| (fitted[time].max(1e-12).ln() - target[time].max(1e-12).ln()).powi(2))
            .collect::<Vec<_>>();
        let (cmax_target, tmax_target) = maximum(&target, &time_values, &mask, profile, times);
        let (cmax_fitted, tmax_fitted) = maximum(&fitted, &time_values, &mask, profile, times);
        let auc_target = auc(&target, &time_values, &mask, profile, times);
        let auc_fitted = auc(&fitted, &time_values, &mask, profile, times);
        let fraction_base = lane * 3;
        let column = |index: usize| parameters.columns[index][lane] as f64;
        results.push(DirectFitProfileResult {
            profile_id: batch.metadata.profile_ids[profile].0.clone(),
            route: batch.metadata.route[profile],
            selected_restart: restart,
            log_rmse,
            postdose_log_rmse: (!postdose_errors.is_empty()).then(|| {
                (postdose_errors.iter().sum::<f64>() / postdose_errors.len() as f64).sqrt()
            }),
            early_log_rmse: (!early_errors.is_empty())
                .then(|| (early_errors.iter().sum::<f64>() / early_errors.len() as f64).sqrt()),
            auc_target,
            auc_fitted,
            auc_ratio: ratio(auc_fitted, auc_target),
            cmax_target,
            cmax_fitted,
            cmax_ratio: ratio(cmax_fitted, cmax_target),
            tmax_target,
            tmax_fitted,
            tmax_error: tmax_fitted - tmax_target,
            parameters: DirectFitParameterEstimate {
                clearance_or_clearance_over_f: column(0),
                central_volume_or_volume_over_f: column(1),
                peripheral_clearance: column(2),
                peripheral_volume_or_volume_over_f: column(3),
                deep_clearance: column(4),
                deep_volume_or_volume_over_f: column(5),
                absorption_fast: column(6),
                absorption_slow: column(7),
                transit_rate: column(8),
                lag_time: column(9),
                fast_fraction: parameters.fractions[fraction_base] as f64,
                slow_fraction: parameters.fractions[fraction_base + 1] as f64,
                transit_fraction: parameters.fractions[fraction_base + 2] as f64,
                bioavailability: column(10),
            },
            curve: (0..times)
                .filter(|&time| !batch.structural[[profile, time]])
                .map(|time| DirectFitCurvePoint {
                    actual_time: time_values[time],
                    target_concentration: target[time],
                    fitted_concentration: fitted[time],
                    used_for_fit: mask[profile * times + time],
                })
                .collect(),
        });
    }
    let selected_log_rmse = root_mean_square(results.iter().map(|result| result.log_rmse));
    let selected_postdose = results
        .iter()
        .filter_map(|result| result.postdose_log_rmse)
        .collect::<Vec<_>>();
    let selected_early = results
        .iter()
        .filter_map(|result| result.early_log_rmse)
        .collect::<Vec<_>>();
    Ok(DirectFitReport {
        mode,
        config: config.clone(),
        profiles,
        fitted_observations,
        initial_loss,
        final_loss,
        selected_log_rmse,
        selected_postdose_log_rmse: (!selected_postdose.is_empty())
            .then(|| root_mean_square(selected_postdose.into_iter())),
        selected_early_log_rmse: (!selected_early.is_empty())
            .then(|| root_mean_square(selected_early.into_iter())),
        profile_results: results,
    })
}

fn maximum(
    values: &[f64],
    times: &[f64],
    mask: &[bool],
    profile: usize,
    width: usize,
) -> (f64, f64) {
    (0..width)
        .filter(|&time| mask[profile * width + time])
        .map(|time| (values[time], times[time]))
        .max_by(|left, right| left.0.total_cmp(&right.0))
        .unwrap_or((0.0, 0.0))
}

fn auc(values: &[f64], times: &[f64], mask: &[bool], profile: usize, width: usize) -> f64 {
    (1..width)
        .filter(|&time| mask[profile * width + time - 1] && mask[profile * width + time])
        .map(|time| (times[time] - times[time - 1]) * (values[time] + values[time - 1]) * 0.5)
        .sum()
}

fn ratio(numerator: f64, denominator: f64) -> Option<f64> {
    (denominator.abs() > 1e-12).then_some(numerator / denominator)
}

fn root_mean_square(values: impl Iterator<Item = f64>) -> f64 {
    let values = values.collect::<Vec<_>>();
    (values.iter().map(|value| value * value).sum::<f64>() / values.len().max(1) as f64).sqrt()
}

#[cfg(all(test, not(feature = "flex-nca-experiments")))]
mod tests {
    use ndarray::array;
    use opnca_types::{AxisLayout, BatchMetadata, ProfileId, UnitSpecification};

    use super::*;

    fn oral_batch() -> BatchInput {
        let shape = (1, 6);
        BatchInput {
            concentration: array![[0.0, 2.0, 4.0, 3.0, 1.0, 0.3]],
            actual_time: array![[0.0, 0.5, 1.0, 2.0, 6.0, 12.0]],
            nominal_time: None,
            structural: ndarray::Array2::from_elem(shape, false),
            observed: ndarray::Array2::from_elem(shape, true),
            blq: ndarray::Array2::from_elem(shape, false),
            missing: ndarray::Array2::from_elem(shape, false),
            excluded: ndarray::Array2::from_elem(shape, false),
            lloq: None,
            layout: AxisLayout::DenseRectangular,
            metadata: BatchMetadata {
                profile_ids: vec![ProfileId("oral".into())],
                dose: array![[100.0]],
                route: vec![Route::Extravascular],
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
    fn constrained_direct_fit_fixes_oral_lag_and_bioavailability() {
        let report = fit_direct_pk_ode(
            &oral_batch(),
            DirectFitMode::OralApparentNoLag,
            &DirectFitConfig {
                epochs: 4,
                restarts: 2,
                solver: PkOdeSolverConfig {
                    substeps_per_interval: 2,
                },
                ..DirectFitConfig::default()
            },
        )
        .unwrap();
        assert!(report.final_loss.is_finite());
        assert_eq!(report.profile_results[0].parameters.lag_time, 0.0);
        assert_eq!(report.profile_results[0].parameters.bioavailability, 1.0);
    }
}
