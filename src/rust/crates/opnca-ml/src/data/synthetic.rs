use ndarray::Array2;
use opnca_types::{AxisLayout, BatchInput, BatchMetadata, ProfileId, Route, UnitSpecification};
use serde::{Deserialize, Serialize};

use crate::MlError;

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum CorpusPartition {
    Train,
    Validation,
    CompoundHoldout,
    ParameterOod,
    ScheduleOod,
    StructuralOod,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum AbsorptionModel {
    NotApplicable,
    FirstOrder,
    LaggedFirstOrder,
    ParallelFirstOrder,
    Transit,
    MichaelisMenten,
    DoublePeak,
    ZeroOrder,
    ZeroOrderFirstOrderMixed,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum DispositionModel {
    OneCompartment,
    TwoCompartment,
    ThreeCompartment,
    TriExponential,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum EliminationModel {
    Linear,
    MichaelisMenten,
}

/// Deliberate observation corruption used to train and assess robust reconstruction.
/// These labels describe the observed value, never the latent clean trajectory.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum SyntheticCorruptionKind {
    #[default]
    None,
    UpwardSpike,
    DownwardDrop,
    TimingError,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SyntheticCorpusConfig {
    pub profiles: usize,
    pub samples_per_profile: usize,
    pub subjects_per_compound: usize,
    pub seed: u64,
    pub max_time: f64,
    pub lloq: f64,
    pub residual_log_sd: f64,
    pub mar_probability: f64,
    pub mnar_dropout_probability: f64,
    /// Probability that an otherwise quantifiable internal observation is corrupted.
    #[serde(default = "default_corruption_probability")]
    pub corruption_probability: f64,
    /// Minimum absolute log-scale displacement for upward/downward corruptions.
    #[serde(default = "default_corruption_log_scale")]
    pub corruption_log_scale: f64,
    /// Largest timing displacement as a fraction of the nominal sample spacing.
    #[serde(default = "default_timing_error_fraction")]
    pub timing_error_fraction: f64,
    /// Mix early-dense schedules into ordinary partitions so short absorption and
    /// distribution peaks are actually resolved by the training observations.
    /// Defaults to false when reading older manifests.
    #[serde(default)]
    pub early_dense_schedules: bool,
}

const fn default_corruption_probability() -> f64 {
    0.12
}

const fn default_corruption_log_scale() -> f64 {
    1.0
}

const fn default_timing_error_fraction() -> f64 {
    0.45
}

impl Default for SyntheticCorpusConfig {
    fn default() -> Self {
        Self {
            profiles: 512,
            samples_per_profile: 24,
            subjects_per_compound: 8,
            seed: 20_260_825,
            max_time: 48.0,
            lloq: 0.02,
            residual_log_sd: 0.15,
            mar_probability: 0.08,
            mnar_dropout_probability: 0.04,
            corruption_probability: default_corruption_probability(),
            corruption_log_scale: default_corruption_log_scale(),
            timing_error_fraction: default_timing_error_fraction(),
            early_dense_schedules: false,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SyntheticProfileTruth {
    pub compound_id: usize,
    pub partition: CorpusPartition,
    pub two_compartment: bool,
    pub disposition_model: DispositionModel,
    pub absorption_model: AbsorptionModel,
    pub elimination_model: EliminationModel,
    pub lag_time: f64,
    pub secondary_lag_time: f64,
    pub clearance: f64,
    pub central_volume: f64,
    pub peripheral_volume: f64,
    pub intercompartmental_clearance: f64,
    pub deep_volume: f64,
    pub deep_intercompartmental_clearance: f64,
    pub absorption_rate: f64,
    pub secondary_absorption_rate: f64,
    pub fast_absorption_fraction: f64,
    pub absorption_vmax: f64,
    pub absorption_km: f64,
    pub zero_order_duration: f64,
    pub secondary_zero_order_duration: f64,
    pub elimination_vmax: f64,
    pub elimination_km: f64,
    pub transit_compartments: usize,
    pub infusion_duration: f64,
}

#[derive(Debug, Clone)]
pub struct SyntheticCorpus {
    pub config: SyntheticCorpusConfig,
    /// Noisy/censored/missing observations supplied to a reconstructor.
    pub observed: BatchInput,
    /// Clean latent concentrations at exactly the same declared time grid.
    pub truth: BatchInput,
    pub profiles: Vec<SyntheticProfileTruth>,
    /// `[profile, time]` labels for deliberately corrupted observations.
    pub corruptions: Array2<SyntheticCorruptionKind>,
}

pub fn generate_synthetic_corpus(
    config: &SyntheticCorpusConfig,
) -> Result<SyntheticCorpus, MlError> {
    if config.profiles == 0
        || config.samples_per_profile < 4
        || config.subjects_per_compound == 0
        || !config.max_time.is_finite()
        || config.max_time <= 0.0
        || !config.lloq.is_finite()
        || config.lloq <= 0.0
        || !config.residual_log_sd.is_finite()
        || config.residual_log_sd < 0.0
        || !(0.0..1.0).contains(&config.mar_probability)
        || !(0.0..1.0).contains(&config.mnar_dropout_probability)
        || !(0.0..1.0).contains(&config.corruption_probability)
        || !config.corruption_log_scale.is_finite()
        || config.corruption_log_scale <= 0.0
        || !config.timing_error_fraction.is_finite()
        || !(0.0..=1.0).contains(&config.timing_error_fraction)
    {
        return Err(MlError::Dataset(
            "invalid synthetic corpus dimensions, scales, or probabilities".into(),
        ));
    }

    let shape = (config.profiles, config.samples_per_profile);
    let mut actual_time = Array2::zeros(shape);
    let mut nominal_time = Array2::zeros(shape);
    let mut truth_concentration = Array2::zeros(shape);
    let mut observed_concentration = Array2::zeros(shape);
    let structural = Array2::from_elem(shape, false);
    let mut observed = Array2::from_elem(shape, true);
    let mut blq = Array2::from_elem(shape, false);
    let mut missing = Array2::from_elem(shape, false);
    let excluded = Array2::from_elem(shape, false);
    let lloq = Array2::from_elem(shape, config.lloq);
    let mut doses = Array2::zeros((config.profiles, 1));
    let mut routes = Vec::with_capacity(config.profiles);
    let mut infusion_duration = Array2::zeros((config.profiles, 1));
    let mut any_infusion = false;
    let mut profile_ids = Vec::with_capacity(config.profiles);
    let mut truths = Vec::with_capacity(config.profiles);
    let mut corruptions = Array2::from_elem(shape, SyntheticCorruptionKind::None);

    for profile in 0..config.profiles {
        let compound_id = profile / config.subjects_per_compound;
        let partition = partition_for(compound_id);
        let route = match compound_id % 3 {
            0 => Route::IntravenousBolus,
            1 => Route::IntravenousInfusion,
            _ => Route::Extravascular,
        };
        let structure = compound_id / 3;
        let disposition_model = match structure % 4 {
            0 => DispositionModel::OneCompartment,
            1 => DispositionModel::TwoCompartment,
            2 => DispositionModel::ThreeCompartment,
            _ => DispositionModel::TriExponential,
        };
        // Retained for v1 manifest compatibility; the enum is authoritative in v2.
        let two_compartment = disposition_model == DispositionModel::TwoCompartment;
        // All six oral input families occur among ordinary training compounds. The
        // structural holdout is therefore a new compound/mechanism combination, not
        // the only place where delayed absorption is ever seen.
        let mut absorption_model = if route == Route::Extravascular {
            // Mix structure with coprime 5 to cover all 8 mechanisms in training and holdout partitions
            match (structure * 5 + compound_id / 20) % 8 {
                0 => AbsorptionModel::FirstOrder,
                1 => AbsorptionModel::LaggedFirstOrder,
                2 => AbsorptionModel::ParallelFirstOrder,
                3 => AbsorptionModel::Transit,
                4 => AbsorptionModel::MichaelisMenten,
                5 => AbsorptionModel::DoublePeak,
                6 => AbsorptionModel::ZeroOrder,
                _ => AbsorptionModel::ZeroOrderFirstOrderMixed,
            }
        } else {
            AbsorptionModel::NotApplicable
        };
        let mut elimination_model = if (structure / 4 + compound_id / 20).is_multiple_of(2) {
            EliminationModel::Linear
        } else {
            EliminationModel::MichaelisMenten
        };
        // The empirical tri-exponential family is an impulse-response mixture, not
        // a mechanistic state model. Keep it paired with linear elimination and the
        // analytically supported oral inputs; mechanistic three-compartment profiles
        // carry the nonlinear combinations instead.
        if disposition_model == DispositionModel::TriExponential {
            elimination_model = EliminationModel::Linear;
            if matches!(
                absorption_model,
                AbsorptionModel::MichaelisMenten
                    | AbsorptionModel::DoublePeak
                    | AbsorptionModel::ZeroOrderFirstOrderMixed
            ) {
                absorption_model = if structure.is_multiple_of(2) {
                    AbsorptionModel::ParallelFirstOrder
                } else {
                    AbsorptionModel::ZeroOrder
                };
            }
        }
        let lag_time = if matches!(
            absorption_model,
            AbsorptionModel::LaggedFirstOrder | AbsorptionModel::ZeroOrder
        ) {
            (0.005 + 0.15 * uniform(config.seed, compound_id, 3)) * config.max_time
        } else {
            0.0
        };
        let secondary_lag_time = if matches!(
            absorption_model,
            AbsorptionModel::DoublePeak | AbsorptionModel::ZeroOrderFirstOrderMixed
        ) {
            // Wide variable separation covering typical post-dose gastrohepatic / secondary bump
            (0.05 + 0.45 * uniform(config.seed, compound_id, 4)) * config.max_time
        } else {
            0.0
        };
        let zero_order_duration = if matches!(
            absorption_model,
            AbsorptionModel::ZeroOrder | AbsorptionModel::ZeroOrderFirstOrderMixed
        ) {
            (0.01 + 0.95 * uniform(config.seed, compound_id, 34)) * config.max_time
        } else {
            0.0
        };
        let secondary_zero_order_duration = if matches!(
            absorption_model,
            AbsorptionModel::DoublePeak | AbsorptionModel::ZeroOrderFirstOrderMixed
        ) {
            (0.01 + 0.60 * uniform(config.seed, compound_id, 35)) * config.max_time
        } else {
            0.0
        };
        let parameter_scale = if partition == CorpusPartition::ParameterOod {
            2.5
        } else {
            1.0
        };
        let time_rate_scale = 48.0 / config.max_time;
        let eta_cl = 0.18 * normal(config.seed, profile, 10);
        let eta_v = 0.16 * normal(config.seed, profile, 12);
        let clearance = parameter_scale
            * (0.4 + 1.6 * uniform(config.seed, compound_id, 20))
            * eta_cl.exp()
            * time_rate_scale;
        let central_volume = (4.0 + 16.0 * uniform(config.seed, compound_id, 21)) * eta_v.exp();
        let peripheral_volume = 3.0 + 24.0 * uniform(config.seed, compound_id, 22);
        let intercompartmental_clearance =
            (0.2 + 2.0 * uniform(config.seed, compound_id, 23)) * time_rate_scale;
        let deep_volume = 8.0 + 42.0 * uniform(config.seed, compound_id, 28);
        let deep_intercompartmental_clearance =
            (0.05 + 0.95 * uniform(config.seed, compound_id, 29)) * time_rate_scale;
        let absorption_rate =
            (0.25 + 5.0 * uniform(config.seed, compound_id, 24)) * time_rate_scale;
        let secondary_absorption_rate =
            (0.04 + 0.85 * uniform(config.seed, compound_id, 26)) * time_rate_scale;
        let fast_absorption_fraction = if matches!(
            absorption_model,
            AbsorptionModel::ParallelFirstOrder
                | AbsorptionModel::DoublePeak
                | AbsorptionModel::ZeroOrderFirstOrderMixed
        ) {
            0.35 + 0.55 * uniform(config.seed, compound_id, 27)
        } else {
            1.0
        };
        let transit_compartments = 2 + compound_id % 3;
        // Geometric dose support covers low-dose studies through the total oral dose
        // represented by Theoph after its mg/kg-to-mg conversion.
        let dose = 20.0 * 2.0f64.powi((compound_id % 5) as i32);
        let absorption_vmax =
            dose * (0.25 + 1.25 * uniform(config.seed, compound_id, 30)) * time_rate_scale;
        let absorption_km = dose * (0.10 + 0.90 * uniform(config.seed, compound_id, 31));
        let elimination_km = 0.5 + 7.5 * uniform(config.seed, compound_id, 32);
        let elimination_vmax =
            clearance * elimination_km * (0.7 + 0.8 * uniform(config.seed, compound_id, 33));
        let duration = if route == Route::IntravenousInfusion {
            any_infusion = true;
            (0.01 + 0.50 * uniform(config.seed, compound_id, 25)) * config.max_time
        } else {
            0.0
        };
        doses[[profile, 0]] = dose;
        infusion_duration[[profile, 0]] = duration;
        routes.push(route);
        profile_ids.push(ProfileId(format!("syn-{profile:06}")));

        let schedule_power = if partition == CorpusPartition::ScheduleOod {
            0.55
        } else if config.early_dense_schedules {
            // At max_time=48 h and T=24, powers 1.8, 2.2, and 2.6 place the first
            // postdose samples near 0.17, 0.05, and 0.01 h rather than 0.69 h. Retaining
            // 1.35 in the mix prevents specialization to only early-dense studies.
            match compound_id % 4 {
                0 => 1.35,
                1 => 1.8,
                2 => 2.2,
                _ => 2.6,
            }
        } else {
            1.35
        };
        let mut dropout = false;
        for sample in 0..config.samples_per_profile {
            let fraction = sample as f64 / (config.samples_per_profile - 1) as f64;
            let nominal = config.max_time * fraction.powf(schedule_power);
            let jitter = if sample == 0 || sample + 1 == config.samples_per_profile {
                0.0
            } else {
                (uniform(config.seed, profile, 100 + sample) - 0.5) * config.max_time
                    / config.samples_per_profile as f64
                    * 0.35
            };
            let time = if sample == 0 {
                0.0
            } else {
                (nominal + jitter).max(actual_time[[profile, sample - 1]] + f64::EPSILON)
            };
            nominal_time[[profile, sample]] = nominal;
            actual_time[[profile, sample]] = time;
            let clean = extended_concentration(
                time,
                &ExtendedMechanism {
                    route,
                    dose,
                    infusion_duration: duration,
                    lag_time,
                    secondary_lag_time,
                    clearance,
                    central_volume,
                    peripheral_volume,
                    intercompartmental_clearance,
                    deep_volume,
                    deep_intercompartmental_clearance,
                    absorption_rate,
                    secondary_absorption_rate,
                    fast_absorption_fraction,
                    absorption_vmax,
                    absorption_km,
                    zero_order_duration,
                    secondary_zero_order_duration,
                    elimination_vmax,
                    elimination_km,
                    transit_compartments,
                    disposition_model,
                    absorption_model,
                    elimination_model,
                },
            )
            .max(1e-12);
            truth_concentration[[profile, sample]] = clean;
            let corruption = if sample > 0
                && sample + 1 < config.samples_per_profile
                && uniform(config.seed, profile, 4_000 + sample) < config.corruption_probability
            {
                match (uniform(config.seed, profile, 5_000 + sample) * 3.0).floor() as usize {
                    0 => SyntheticCorruptionKind::UpwardSpike,
                    1 => SyntheticCorruptionKind::DownwardDrop,
                    _ => SyntheticCorruptionKind::TimingError,
                }
            } else {
                SyntheticCorruptionKind::None
            };
            corruptions[[profile, sample]] = corruption;
            let corrupted_clean = match corruption {
                SyntheticCorruptionKind::None => clean,
                SyntheticCorruptionKind::UpwardSpike => {
                    let displacement = config.corruption_log_scale
                        * (1.0 + uniform(config.seed, profile, 6_000 + sample));
                    clean * displacement.exp()
                }
                SyntheticCorruptionKind::DownwardDrop => {
                    let displacement = config.corruption_log_scale
                        * (1.0 + uniform(config.seed, profile, 6_000 + sample));
                    clean * (-displacement).exp()
                }
                SyntheticCorruptionKind::TimingError => {
                    let nominal_spacing = config.max_time / config.samples_per_profile as f64;
                    let signed = 2.0 * uniform(config.seed, profile, 6_000 + sample) - 1.0;
                    let displaced_time =
                        (time + signed * config.timing_error_fraction * nominal_spacing).max(0.0);
                    extended_concentration(
                        displaced_time,
                        &ExtendedMechanism {
                            route,
                            dose,
                            infusion_duration: duration,
                            lag_time,
                            secondary_lag_time,
                            clearance,
                            central_volume,
                            peripheral_volume,
                            intercompartmental_clearance,
                            deep_volume,
                            deep_intercompartmental_clearance,
                            absorption_rate,
                            secondary_absorption_rate,
                            fast_absorption_fraction,
                            absorption_vmax,
                            absorption_km,
                            zero_order_duration,
                            secondary_zero_order_duration,
                            elimination_vmax,
                            elimination_km,
                            transit_compartments,
                            disposition_model,
                            absorption_model,
                            elimination_model,
                        },
                    )
                    .max(1e-12)
                }
            };
            let noisy = corrupted_clean
                * (config.residual_log_sd * normal(config.seed, profile, 1_000 + sample)).exp();
            observed_concentration[[profile, sample]] = noisy;

            if dropout {
                observed[[profile, sample]] = false;
                missing[[profile, sample]] = true;
                observed_concentration[[profile, sample]] = 0.0;
                continue;
            }
            if sample == 0 && clean <= 1e-12 {
                // Exact predose zeros are observed boundary information in public
                // datasets such as Theoph, not assay-censoring events. Retaining
                // them teaches the cleaner that zero -> early rise is ordinary.
                observed_concentration[[profile, sample]] = 0.0;
            } else if noisy < config.lloq {
                blq[[profile, sample]] = true;
                observed_concentration[[profile, sample]] = 0.0;
            } else if sample > 0
                && sample + 1 < config.samples_per_profile
                && uniform(config.seed, profile, 2_000 + sample) < config.mar_probability
            {
                observed[[profile, sample]] = false;
                missing[[profile, sample]] = true;
                observed_concentration[[profile, sample]] = 0.0;
            }
            if sample > config.samples_per_profile / 2
                && noisy < config.lloq * 4.0
                && uniform(config.seed, profile, 3_000 + sample) < config.mnar_dropout_probability
            {
                dropout = true;
            }
        }
        truths.push(SyntheticProfileTruth {
            compound_id,
            partition,
            two_compartment,
            disposition_model,
            absorption_model,
            elimination_model,
            lag_time,
            secondary_lag_time,
            clearance,
            central_volume,
            peripheral_volume,
            intercompartmental_clearance,
            deep_volume,
            deep_intercompartmental_clearance,
            absorption_rate,
            secondary_absorption_rate,
            fast_absorption_fraction,
            absorption_vmax,
            absorption_km,
            zero_order_duration,
            secondary_zero_order_duration,
            elimination_vmax,
            elimination_km,
            transit_compartments,
            infusion_duration: duration,
        });
    }

    let metadata = BatchMetadata {
        profile_ids,
        dose: doses,
        route: routes,
        infusion_duration: any_infusion.then_some(infusion_duration),
        interval_bounds: None,
        urine: None,
        first_dose_profile_index: None,
        units: UnitSpecification {
            concentration: "mg/L".into(),
            time: "h".into(),
            dose: "mg".into(),
        },
    };
    let truth = BatchInput {
        concentration: truth_concentration,
        actual_time: actual_time.clone(),
        nominal_time: Some(nominal_time.clone()),
        structural: structural.clone(),
        observed: Array2::from_elem(shape, true),
        blq: Array2::from_elem(shape, false),
        missing: Array2::from_elem(shape, false),
        excluded: excluded.clone(),
        lloq: None,
        layout: AxisLayout::DenseRectangular,
        metadata: metadata.clone(),
    };
    let observed_batch = BatchInput {
        concentration: observed_concentration,
        actual_time,
        nominal_time: Some(nominal_time),
        structural,
        observed,
        blq,
        missing,
        excluded,
        lloq: Some(lloq),
        layout: AxisLayout::DenseRectangular,
        metadata,
    };
    Ok(SyntheticCorpus {
        config: config.clone(),
        observed: observed_batch,
        truth,
        profiles: truths,
        corruptions,
    })
}

fn partition_for(compound_id: usize) -> CorpusPartition {
    match compound_id % 20 {
        0..=11 => CorpusPartition::Train,
        12..=13 => CorpusPartition::Validation,
        14..=15 => CorpusPartition::CompoundHoldout,
        16 => CorpusPartition::ParameterOod,
        17..=18 => CorpusPartition::ScheduleOod,
        _ => CorpusPartition::StructuralOod,
    }
}

#[derive(Debug, Clone, Copy)]
struct ExtendedMechanism {
    route: Route,
    dose: f64,
    infusion_duration: f64,
    lag_time: f64,
    secondary_lag_time: f64,
    clearance: f64,
    central_volume: f64,
    peripheral_volume: f64,
    intercompartmental_clearance: f64,
    deep_volume: f64,
    deep_intercompartmental_clearance: f64,
    absorption_rate: f64,
    secondary_absorption_rate: f64,
    fast_absorption_fraction: f64,
    absorption_vmax: f64,
    absorption_km: f64,
    zero_order_duration: f64,
    secondary_zero_order_duration: f64,
    elimination_vmax: f64,
    elimination_km: f64,
    transit_compartments: usize,
    disposition_model: DispositionModel,
    absorption_model: AbsorptionModel,
    elimination_model: EliminationModel,
}

fn extended_concentration(time: f64, mechanism: &ExtendedMechanism) -> f64 {
    let needs_mechanistic_integration = mechanism.disposition_model
        == DispositionModel::ThreeCompartment
        || mechanism.elimination_model == EliminationModel::MichaelisMenten
        || matches!(
            mechanism.absorption_model,
            AbsorptionModel::MichaelisMenten
                | AbsorptionModel::DoublePeak
                | AbsorptionModel::ZeroOrderFirstOrderMixed
        );
    if !needs_mechanistic_integration {
        return concentration(
            time,
            mechanism.route,
            mechanism.dose,
            mechanism.infusion_duration,
            mechanism.lag_time,
            mechanism.clearance,
            mechanism.central_volume,
            mechanism.peripheral_volume,
            mechanism.intercompartmental_clearance,
            mechanism.absorption_rate,
            mechanism.secondary_absorption_rate,
            mechanism.fast_absorption_fraction,
            mechanism.zero_order_duration,
            mechanism.transit_compartments,
            mechanism.disposition_model,
            mechanism.absorption_model,
        );
    }
    mechanistic_concentration(time, mechanism)
}

// State order: fast depot, slow depot, four transit compartments, central,
// peripheral, deep. This deterministic scalar RK4 generator is research data
// preparation; it is deliberately independent of the Burn decoder implementation.
fn mechanistic_concentration(time: f64, mechanism: &ExtendedMechanism) -> f64 {
    const STATE_COUNT: usize = 9;
    if time <= 0.0 {
        return if mechanism.route == Route::IntravenousBolus {
            mechanism.dose / mechanism.central_volume
        } else {
            0.0
        };
    }
    let mut state = [0.0; STATE_COUNT];
    match mechanism.route {
        Route::IntravenousBolus => state[6] = mechanism.dose,
        Route::IntravenousInfusion => {}
        Route::Extravascular => match mechanism.absorption_model {
            AbsorptionModel::FirstOrder
            | AbsorptionModel::LaggedFirstOrder
            | AbsorptionModel::MichaelisMenten
            | AbsorptionModel::ZeroOrder => state[0] = mechanism.dose,
            AbsorptionModel::ParallelFirstOrder
            | AbsorptionModel::DoublePeak
            | AbsorptionModel::ZeroOrderFirstOrderMixed => {
                state[0] = mechanism.dose * mechanism.fast_absorption_fraction;
                state[1] = mechanism.dose * (1.0 - mechanism.fast_absorption_fraction);
            }
            AbsorptionModel::Transit => state[2] = mechanism.dose,
            AbsorptionModel::NotApplicable => {}
        },
    }
    let steps = ((time * 16.0).ceil() as usize).max(16);
    let width = time / steps as f64;
    for step in 0..steps {
        let at = step as f64 * width;
        state = scalar_rk4(state, at, width, mechanism);
        for value in &mut state {
            *value = value.max(0.0);
        }
    }
    state[6] / mechanism.central_volume
}

fn scalar_rk4(state: [f64; 9], time: f64, width: f64, mechanism: &ExtendedMechanism) -> [f64; 9] {
    let k1 = mechanistic_derivative(state, time, mechanism);
    let k2 = mechanistic_derivative(
        add_scaled(state, k1, width * 0.5),
        time + width * 0.5,
        mechanism,
    );
    let k3 = mechanistic_derivative(
        add_scaled(state, k2, width * 0.5),
        time + width * 0.5,
        mechanism,
    );
    let k4 = mechanistic_derivative(add_scaled(state, k3, width), time + width, mechanism);
    let mut out = state;
    for index in 0..out.len() {
        out[index] += width * (k1[index] + 2.0 * k2[index] + 2.0 * k3[index] + k4[index]) / 6.0;
    }
    out
}

fn add_scaled(mut state: [f64; 9], derivative: [f64; 9], scale: f64) -> [f64; 9] {
    for index in 0..state.len() {
        state[index] += derivative[index] * scale;
    }
    state
}

fn mechanistic_derivative(state: [f64; 9], time: f64, mechanism: &ExtendedMechanism) -> [f64; 9] {
    let fast_active = time >= mechanism.lag_time;
    let slow_active = time
        >= if matches!(
            mechanism.absorption_model,
            AbsorptionModel::DoublePeak | AbsorptionModel::ZeroOrderFirstOrderMixed
        ) {
            mechanism.secondary_lag_time
        } else {
            mechanism.lag_time
        };
    let fast_flux = if fast_active {
        match mechanism.absorption_model {
            AbsorptionModel::MichaelisMenten => {
                mechanism.absorption_vmax * state[0] / (mechanism.absorption_km + state[0])
            }
            AbsorptionModel::FirstOrder
            | AbsorptionModel::LaggedFirstOrder
            | AbsorptionModel::ParallelFirstOrder
            | AbsorptionModel::DoublePeak => mechanism.absorption_rate * state[0],
            AbsorptionModel::ZeroOrder => {
                let dur = mechanism.zero_order_duration.max(1e-4);
                if time < mechanism.lag_time + dur && state[0] > 0.0 {
                    (mechanism.dose / dur).min(state[0] * 100.0)
                } else {
                    0.0
                }
            }
            AbsorptionModel::ZeroOrderFirstOrderMixed => {
                let dur = mechanism.zero_order_duration.max(1e-4);
                if time < mechanism.lag_time + dur && state[0] > 0.0 {
                    (mechanism.dose * mechanism.fast_absorption_fraction / dur)
                        .min(state[0] * 100.0)
                } else {
                    0.0
                }
            }
            AbsorptionModel::NotApplicable | AbsorptionModel::Transit => 0.0,
        }
    } else {
        0.0
    };
    let slow_flux = if slow_active {
        match mechanism.absorption_model {
            AbsorptionModel::ParallelFirstOrder | AbsorptionModel::DoublePeak => {
                mechanism.secondary_absorption_rate * state[1]
            }
            AbsorptionModel::ZeroOrderFirstOrderMixed => {
                if mechanism.secondary_zero_order_duration > 0.0 {
                    let dur = mechanism.secondary_zero_order_duration.max(1e-4);
                    if time < mechanism.secondary_lag_time + dur && state[1] > 0.0 {
                        (mechanism.dose * (1.0 - mechanism.fast_absorption_fraction) / dur)
                            .min(state[1] * 100.0)
                    } else {
                        0.0
                    }
                } else {
                    mechanism.secondary_absorption_rate * state[1]
                }
            }
            _ => 0.0,
        }
    } else {
        0.0
    };
    let mut transit_flux = [0.0; 4];
    if mechanism.absorption_model == AbsorptionModel::Transit && fast_active {
        for stage in 0..mechanism.transit_compartments.clamp(2, 4) {
            transit_flux[stage] = mechanism.absorption_rate * state[2 + stage];
        }
    }
    let terminal_transit_flux = transit_flux[mechanism.transit_compartments.clamp(2, 4) - 1];
    let infusion = if mechanism.route == Route::IntravenousInfusion
        && time >= 0.0
        && time < mechanism.infusion_duration
    {
        mechanism.dose / mechanism.infusion_duration
    } else {
        0.0
    };
    let central_concentration = state[6] / mechanism.central_volume;
    let peripheral_concentration = state[7] / mechanism.peripheral_volume;
    let deep_concentration = state[8] / mechanism.deep_volume;
    let elimination = match mechanism.elimination_model {
        EliminationModel::Linear => mechanism.clearance * central_concentration,
        EliminationModel::MichaelisMenten => {
            mechanism.elimination_vmax * central_concentration
                / (mechanism.elimination_km + central_concentration)
        }
    };
    let peripheral_flux = if matches!(
        mechanism.disposition_model,
        DispositionModel::TwoCompartment | DispositionModel::ThreeCompartment
    ) {
        mechanism.intercompartmental_clearance * (central_concentration - peripheral_concentration)
    } else {
        0.0
    };
    let deep_flux = if mechanism.disposition_model == DispositionModel::ThreeCompartment {
        mechanism.deep_intercompartmental_clearance * (central_concentration - deep_concentration)
    } else {
        0.0
    };
    let mut derivative = [0.0; 9];
    derivative[0] = -fast_flux;
    derivative[1] = -slow_flux;
    let stages = mechanism.transit_compartments.clamp(2, 4);
    for stage in 0..stages {
        derivative[2 + stage] = if stage == 0 {
            -transit_flux[stage]
        } else {
            transit_flux[stage - 1] - transit_flux[stage]
        };
    }
    derivative[6] = fast_flux + slow_flux + terminal_transit_flux + infusion
        - elimination
        - peripheral_flux
        - deep_flux;
    derivative[7] = peripheral_flux;
    derivative[8] = deep_flux;
    derivative
}

#[allow(clippy::too_many_arguments)]
fn concentration(
    time: f64,
    route: Route,
    dose: f64,
    infusion_duration: f64,
    lag_time: f64,
    clearance: f64,
    central_volume: f64,
    peripheral_volume: f64,
    intercompartmental_clearance: f64,
    absorption_rate: f64,
    secondary_absorption_rate: f64,
    fast_absorption_fraction: f64,
    zero_order_duration: f64,
    transit_compartments: usize,
    disposition_model: DispositionModel,
    absorption_model: AbsorptionModel,
) -> f64 {
    let shifted = (time - lag_time).max(0.0);
    if route == Route::Extravascular && time < lag_time {
        return 0.0;
    }
    let k10 = clearance / central_volume;
    if disposition_model == DispositionModel::OneCompartment {
        return match route {
            Route::IntravenousBolus => dose / central_volume * (-k10 * time).exp(),
            Route::IntravenousInfusion => infusion_component(
                time,
                dose / infusion_duration / central_volume,
                k10,
                infusion_duration,
            ),
            Route::Extravascular => {
                dose / central_volume
                    * oral_component(
                        shifted,
                        k10,
                        absorption_model,
                        absorption_rate,
                        secondary_absorption_rate,
                        fast_absorption_fraction,
                        zero_order_duration,
                        transit_compartments,
                    )
            }
        };
    }

    let k12 = intercompartmental_clearance / central_volume;
    let k21 = intercompartmental_clearance / peripheral_volume;
    let sum = k10 + k12 + k21;
    let discriminant = (sum * sum - 4.0 * k10 * k21).max(0.0).sqrt();
    let alpha = 0.5 * (sum + discriminant);
    let beta = 0.5 * (sum - discriminant).max(1e-8);
    let (rates, weights) = if disposition_model == DispositionModel::TriExponential {
        // A deliberately broader empirical disposition family. It is labelled
        // tri-exponential rather than a mechanistic three-compartment model because
        // these positive mixture weights are generated directly, not recovered from
        // a microconstant parameterization.
        (
            [alpha * 1.8, beta, (beta * 0.12).max(1e-4)],
            [0.52, 0.33, 0.15],
        )
    } else {
        let a = (alpha - k21) / (alpha - beta);
        let b = (k21 - beta) / (alpha - beta);
        ([alpha, beta, beta], [a, b, 0.0])
    };
    match route {
        Route::IntravenousBolus => {
            dose / central_volume
                * weights
                    .into_iter()
                    .zip(rates)
                    .map(|(weight, rate)| weight * (-rate * time).exp())
                    .sum::<f64>()
        }
        Route::IntravenousInfusion => {
            let rate_over_volume = dose / infusion_duration / central_volume;
            weights
                .into_iter()
                .zip(rates)
                .map(|(weight, rate)| {
                    weight * infusion_component(time, rate_over_volume, rate, infusion_duration)
                })
                .sum()
        }
        Route::Extravascular => {
            dose / central_volume
                * weights
                    .into_iter()
                    .zip(rates)
                    .map(|(weight, rate)| {
                        weight
                            * oral_component(
                                shifted,
                                rate,
                                absorption_model,
                                absorption_rate,
                                secondary_absorption_rate,
                                fast_absorption_fraction,
                                zero_order_duration,
                                transit_compartments,
                            )
                    })
                    .sum::<f64>()
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn oral_component(
    time: f64,
    disposition_rate: f64,
    model: AbsorptionModel,
    absorption_rate: f64,
    secondary_rate: f64,
    fast_fraction: f64,
    zero_order_duration: f64,
    transit_compartments: usize,
) -> f64 {
    match model {
        AbsorptionModel::NotApplicable => 0.0,
        AbsorptionModel::FirstOrder | AbsorptionModel::LaggedFirstOrder => {
            absorption_rate * exp_convolution(absorption_rate, disposition_rate, time)
        }
        AbsorptionModel::ParallelFirstOrder => {
            fast_fraction
                * absorption_rate
                * exp_convolution(absorption_rate, disposition_rate, time)
                + (1.0 - fast_fraction)
                    * secondary_rate
                    * exp_convolution(secondary_rate, disposition_rate, time)
        }
        AbsorptionModel::Transit => transit_convolution(
            time,
            disposition_rate,
            absorption_rate,
            transit_compartments,
        ),
        AbsorptionModel::ZeroOrder => {
            let dur = zero_order_duration.max(1e-4);
            infusion_component(time, 1.0 / dur, disposition_rate, dur)
        }
        AbsorptionModel::MichaelisMenten
        | AbsorptionModel::DoublePeak
        | AbsorptionModel::ZeroOrderFirstOrderMixed => {
            unreachable!("nonlinear/mixed/double-peak absorption uses the mechanistic generator")
        }
    }
}

/// Midpoint quadrature of an Erlang transit-chain input convolved with an exponential
/// disposition term. The density integrates to one, so dose remains interpretable.
fn transit_convolution(time: f64, disposition_rate: f64, rate: f64, stages: usize) -> f64 {
    if time <= 0.0 || stages == 0 {
        return 0.0;
    }
    const STEPS: usize = 64;
    let width = time / STEPS as f64;
    let factorial = (1..stages).product::<usize>().max(1) as f64;
    (0..STEPS)
        .map(|step| {
            let input_time = (step as f64 + 0.5) * width;
            let density = rate.powi(stages as i32)
                * input_time.powi(stages as i32 - 1)
                * (-rate * input_time).exp()
                / factorial;
            density * (-disposition_rate * (time - input_time)).exp() * width
        })
        .sum()
}

fn infusion_component(time: f64, rate_over_volume: f64, rate: f64, duration: f64) -> f64 {
    if time <= duration {
        rate_over_volume / rate * (1.0 - (-rate * time).exp())
    } else {
        rate_over_volume / rate
            * (1.0 - (-rate * duration).exp())
            * (-rate * (time - duration)).exp()
    }
}

fn exp_convolution(input_rate: f64, disposition_rate: f64, time: f64) -> f64 {
    let difference = input_rate - disposition_rate;
    if difference.abs() < 1e-8 {
        time * (-disposition_rate * time).exp()
    } else {
        ((-disposition_rate * time).exp() - (-input_rate * time).exp()) / difference
    }
}

fn mixed(seed: u64, a: usize, b: usize) -> u64 {
    let mut value = seed ^ (a as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    value ^= (b as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    value ^ (value >> 31)
}

fn uniform(seed: u64, a: usize, b: usize) -> f64 {
    let mantissa = mixed(seed, a, b) >> 11;
    ((mantissa as f64) + 0.5) * (1.0 / ((1u64 << 53) as f64))
}

fn normal(seed: u64, a: usize, b: usize) -> f64 {
    let u1 = uniform(seed, a, b * 2).max(f64::MIN_POSITIVE);
    let u2 = uniform(seed, a, b * 2 + 1);
    (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mechanism() -> ExtendedMechanism {
        ExtendedMechanism {
            route: Route::Extravascular,
            dose: 100.0,
            infusion_duration: 0.0,
            lag_time: 0.0,
            secondary_lag_time: 4.0,
            clearance: 1.0,
            central_volume: 10.0,
            peripheral_volume: 15.0,
            intercompartmental_clearance: 1.0,
            deep_volume: 30.0,
            deep_intercompartmental_clearance: 0.3,
            absorption_rate: 2.0,
            secondary_absorption_rate: 1.2,
            fast_absorption_fraction: 0.5,
            absorption_vmax: 40.0,
            absorption_km: 30.0,
            zero_order_duration: 2.0,
            secondary_zero_order_duration: 2.0,
            elimination_vmax: 2.0,
            elimination_km: 1.0,
            transit_compartments: 3,
            disposition_model: DispositionModel::OneCompartment,
            absorption_model: AbsorptionModel::FirstOrder,
            elimination_model: EliminationModel::Linear,
        }
    }

    #[test]
    fn corpus_is_reproducible_and_preserves_orthogonal_states() {
        let config = SyntheticCorpusConfig {
            profiles: 40,
            samples_per_profile: 12,
            subjects_per_compound: 2,
            ..SyntheticCorpusConfig::default()
        };
        let a = generate_synthetic_corpus(&config).unwrap();
        let b = generate_synthetic_corpus(&config).unwrap();
        assert_eq!(a.observed.concentration, b.observed.concentration);
        assert_eq!(a.corruptions, b.corruptions);
        assert_eq!(a.profiles, b.profiles);
        assert!(a
            .profiles
            .iter()
            .any(|profile| profile.partition == CorpusPartition::StructuralOod));
        for ((&blq, &missing), &structural) in a
            .observed
            .blq
            .iter()
            .zip(a.observed.missing.iter())
            .zip(a.observed.structural.iter())
        {
            assert!(!(blq && missing));
            assert!(!(blq && structural));
        }
        assert!(a
            .corruptions
            .iter()
            .any(|kind| *kind != SyntheticCorruptionKind::None));
    }

    #[test]
    fn training_partition_contains_rich_route_and_structure_combinations() {
        let corpus = generate_synthetic_corpus(&SyntheticCorpusConfig {
            profiles: 128,
            subjects_per_compound: 1,
            samples_per_profile: 16,
            ..SyntheticCorpusConfig::default()
        })
        .unwrap();
        let training = corpus
            .profiles
            .iter()
            .filter(|profile| profile.partition == CorpusPartition::Train)
            .collect::<Vec<_>>();
        for model in [
            AbsorptionModel::FirstOrder,
            AbsorptionModel::LaggedFirstOrder,
            AbsorptionModel::ParallelFirstOrder,
            AbsorptionModel::Transit,
            AbsorptionModel::MichaelisMenten,
            AbsorptionModel::DoublePeak,
            AbsorptionModel::ZeroOrder,
            AbsorptionModel::ZeroOrderFirstOrderMixed,
        ] {
            assert!(
                training
                    .iter()
                    .any(|profile| profile.absorption_model == model),
                "missing {model:?}"
            );
        }
        for model in [
            DispositionModel::OneCompartment,
            DispositionModel::TwoCompartment,
            DispositionModel::ThreeCompartment,
            DispositionModel::TriExponential,
        ] {
            assert!(training
                .iter()
                .any(|profile| profile.disposition_model == model));
        }
        for model in [EliminationModel::Linear, EliminationModel::MichaelisMenten] {
            assert!(training
                .iter()
                .any(|profile| profile.elimination_model == model));
        }
        for disposition in [
            DispositionModel::OneCompartment,
            DispositionModel::TwoCompartment,
            DispositionModel::ThreeCompartment,
        ] {
            for elimination in [EliminationModel::Linear, EliminationModel::MichaelisMenten] {
                assert!(training.iter().any(|profile| {
                    profile.disposition_model == disposition
                        && profile.elimination_model == elimination
                }));
            }
        }
        assert!(training
            .iter()
            .any(|profile| profile.infusion_duration > 0.0));
    }

    #[test]
    fn constant_rate_infusion_rises_during_input_and_declines_after_stop() {
        let at_one = concentration(
            1.0,
            Route::IntravenousInfusion,
            100.0,
            4.0,
            0.0,
            1.0,
            10.0,
            8.0,
            1.0,
            1.0,
            0.2,
            0.7,
            0.0,
            2,
            DispositionModel::OneCompartment,
            AbsorptionModel::NotApplicable,
        );
        let at_stop = concentration(
            4.0,
            Route::IntravenousInfusion,
            100.0,
            4.0,
            0.0,
            1.0,
            10.0,
            8.0,
            1.0,
            1.0,
            0.2,
            0.7,
            0.0,
            2,
            DispositionModel::OneCompartment,
            AbsorptionModel::NotApplicable,
        );
        let after_stop = concentration(
            8.0,
            Route::IntravenousInfusion,
            100.0,
            4.0,
            0.0,
            1.0,
            10.0,
            8.0,
            1.0,
            1.0,
            0.2,
            0.7,
            0.0,
            2,
            DispositionModel::OneCompartment,
            AbsorptionModel::NotApplicable,
        );
        assert!(at_one > 0.0);
        assert!(at_stop > at_one);
        assert!(after_stop < at_stop);
    }

    #[test]
    fn zero_order_absorption_produces_constant_influx_and_sharp_peak() {
        let mut zero_order = mechanism();
        zero_order.absorption_model = AbsorptionModel::ZeroOrder;
        zero_order.lag_time = 0.5;
        zero_order.zero_order_duration = 2.0;

        let before_lag = extended_concentration(0.2, &zero_order);
        let during_rise_1 = extended_concentration(1.0, &zero_order);
        let during_rise_2 = extended_concentration(2.0, &zero_order);
        let at_peak = extended_concentration(2.5, &zero_order);
        let after_peak = extended_concentration(4.0, &zero_order);

        assert_eq!(before_lag, 0.0);
        assert!(during_rise_1 > 0.0);
        assert!(during_rise_2 > during_rise_1);
        assert!(at_peak > during_rise_2);
        assert!(after_peak < at_peak);
    }

    #[test]
    fn mixed_zero_first_order_and_delayed_bump_have_expected_profiles() {
        let mut mixed = mechanism();
        mixed.absorption_model = AbsorptionModel::ZeroOrderFirstOrderMixed;
        mixed.lag_time = 0.0;
        mixed.zero_order_duration = 1.0;
        mixed.secondary_lag_time = 6.0;
        mixed.fast_absorption_fraction = 0.75;
        mixed.secondary_absorption_rate = 0.8;
        mixed.secondary_zero_order_duration = 0.0;

        let early_peak = extended_concentration(1.0, &mixed);
        let trough = extended_concentration(5.9, &mixed);
        let delayed_bump = extended_concentration(7.5, &mixed);
        let late_tail = extended_concentration(16.0, &mixed);

        assert!(early_peak > trough);
        assert!(delayed_bump > trough);
        assert!(late_tail < delayed_bump);
    }

    #[test]
    fn nonlinear_and_multipeak_mechanisms_have_distinct_expected_shapes() {
        let mut absorption = mechanism();
        absorption.absorption_model = AbsorptionModel::MichaelisMenten;
        let low = extended_concentration(2.0, &absorption);
        absorption.dose = 200.0;
        let high = extended_concentration(2.0, &absorption);
        assert!(high / 200.0 < low / 100.0);

        let mut elimination = mechanism();
        elimination.route = Route::IntravenousBolus;
        elimination.elimination_model = EliminationModel::MichaelisMenten;
        let low = extended_concentration(8.0, &elimination);
        elimination.dose = 200.0;
        let high = extended_concentration(8.0, &elimination);
        assert!(high / 200.0 > low / 100.0);

        let mut double_peak = mechanism();
        double_peak.absorption_model = AbsorptionModel::DoublePeak;
        let first_peak = extended_concentration(1.0, &double_peak);
        let trough = extended_concentration(3.5, &double_peak);
        let second_peak = extended_concentration(5.0, &double_peak);
        assert!(first_peak > trough);
        assert!(second_peak > trough);

        let mut one = mechanism();
        one.route = Route::IntravenousBolus;
        let one_late = extended_concentration(48.0, &one);
        one.disposition_model = DispositionModel::ThreeCompartment;
        let three_late = extended_concentration(48.0, &one);
        assert!(three_late > one_late);
    }
}
