//! Synthetic-ground-truth calibration for compositional FIM model search.

use serde::{Deserialize, Serialize};

use super::fim_analysis::{
    default_candidate_pool, evaluate_corpus_fim_analysis, identify_base_model,
    provide_robust_initial_estimates, CorpusFimEvaluationReport, FimProfile, ModelSearchConfig,
};
use super::natural_gradient::{
    Administration, AdministrationRoute, DispositionStructure, EhrStructure, EliminationStructure,
    ModelStructure, OralAbsorptionStructure, PkManifoldModel,
};
use crate::data::synthetic::{generate_synthetic_corpus, SyntheticCorpusConfig};
use crate::sim_rng::Lcg;
use crate::MlError;

const SCHEMA_VERSION: &str = "opnca-fim-calibration/v2";

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum SamplingDensity {
    Dense,
    Moderate,
    Sparse,
}

impl SamplingDensity {
    pub fn times_for_max_time(self, max_time: f64) -> Vec<f64> {
        let fractions: &[f64] = match self {
            Self::Dense => &[
                0.002, 0.006, 0.015, 0.03, 0.06, 0.10, 0.17, 0.25, 0.38, 0.50, 0.67, 0.83, 1.0,
            ],
            Self::Moderate => &[0.01, 0.025, 0.05, 0.10, 0.20, 0.33, 0.50, 0.75, 1.0],
            Self::Sparse => &[0.02, 0.08, 0.25, 0.50, 1.0],
        };
        fractions
            .iter()
            .map(|fraction| fraction * max_time)
            .collect()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct FimCalibrationScenario {
    pub name: String,
    pub true_model: PkManifoldModel,
    pub administration: Administration,
    pub sampling_density: SamplingDensity,
    pub max_time: f64,
    pub residual_cv: f64,
    pub description: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct FimCalibrationConfig {
    pub n_replications: usize,
    pub seed: u64,
    pub scenarios: Vec<FimCalibrationScenario>,
    pub corpus_profiles: usize,
}

impl Default for FimCalibrationConfig {
    fn default() -> Self {
        Self {
            n_replications: 100,
            seed: 20_260_830,
            scenarios: default_fim_calibration_scenarios(),
            corpus_profiles: 96,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct FimCalibrationAssessment {
    pub scenario_name: String,
    pub true_model_type: String,
    pub sampling_density: String,
    pub residual_cv: f64,
    pub replications: usize,
    pub base_model_identification_accuracy_pct: f64,
    pub overparameterization_rejection_rate_pct: f64,
    pub ie_convergence_rate_pct: f64,
    pub naive_ie_convergence_rate_pct: f64,
    pub natural_gradient_speedup_factor: f64,
    pub crlb_coverage_95_pct: f64,
    pub average_condition_number: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct FimCalibrationReport {
    pub schema_version: String,
    pub seed: u64,
    pub scenarios: Vec<FimCalibrationAssessment>,
    pub corpus_evaluation: CorpusFimEvaluationReport,
}

fn structure(
    route: AdministrationRoute,
    absorption: Option<OralAbsorptionStructure>,
    disposition: DispositionStructure,
    elimination: EliminationStructure,
    ehr: EhrStructure,
) -> ModelStructure {
    ModelStructure {
        route,
        absorption,
        disposition,
        elimination,
        ehr,
    }
}

fn scenario(
    name: &str,
    administration: Administration,
    candidate: ModelStructure,
    parameters: Vec<f64>,
    description: &str,
) -> FimCalibrationScenario {
    FimCalibrationScenario {
        name: name.into(),
        true_model: PkManifoldModel::new(
            candidate,
            100.0,
            administration.infusion_duration,
            parameters,
        )
        .expect("valid built-in calibration model"),
        administration,
        sampling_density: SamplingDensity::Dense,
        max_time: 36.0,
        residual_cv: 0.08,
        description: description.into(),
    }
}

pub fn default_fim_calibration_scenarios() -> Vec<FimCalibrationScenario> {
    let oral = Administration::oral();
    let iv = Administration::iv_bolus();
    let infusion = Administration::infusion(2.0).expect("fixed duration");
    vec![
        scenario(
            "one_comp_iv",
            iv,
            structure(
                AdministrationRoute::IvBolus,
                None,
                DispositionStructure::OneCompartment,
                EliminationStructure::Linear,
                EhrStructure::None,
            ),
            vec![4.0, 20.0],
            "one-compartment IV bolus",
        ),
        scenario(
            "two_comp_iv",
            iv,
            structure(
                AdministrationRoute::IvBolus,
                None,
                DispositionStructure::TwoCompartment,
                EliminationStructure::Linear,
                EhrStructure::None,
            ),
            vec![4.0, 15.0, 3.0, 30.0],
            "two-compartment IV bolus",
        ),
        scenario(
            "three_comp_infusion",
            infusion,
            structure(
                AdministrationRoute::Infusion,
                None,
                DispositionStructure::ThreeCompartment,
                EliminationStructure::Linear,
                EhrStructure::None,
            ),
            vec![3.5, 12.0, 2.5, 25.0, 0.8, 50.0],
            "three-compartment fixed-duration infusion",
        ),
        scenario(
            "first_order_oral",
            oral,
            structure(
                AdministrationRoute::Oral,
                Some(OralAbsorptionStructure::FirstOrder),
                DispositionStructure::OneCompartment,
                EliminationStructure::Linear,
                EhrStructure::None,
            ),
            vec![3.5, 20.0, 1.4],
            "first-order oral input",
        ),
        scenario(
            "lagged_two_comp_oral",
            oral,
            structure(
                AdministrationRoute::Oral,
                Some(OralAbsorptionStructure::LaggedFirstOrder),
                DispositionStructure::TwoCompartment,
                EliminationStructure::Linear,
                EhrStructure::None,
            ),
            vec![3.5, 18.0, 2.0, 30.0, 1.4, 0.6],
            "lagged absorption with two disposition compartments",
        ),
        scenario(
            "parallel_first_order_oral",
            oral,
            structure(
                AdministrationRoute::Oral,
                Some(OralAbsorptionStructure::ParallelFirstOrder),
                DispositionStructure::OneCompartment,
                EliminationStructure::Linear,
                EhrStructure::None,
            ),
            vec![3.5, 20.0, 2.4, 0.45, 0.65],
            "parallel fast and slow first-order oral inputs",
        ),
        scenario(
            "transit_three_comp_oral",
            oral,
            structure(
                AdministrationRoute::Oral,
                Some(OralAbsorptionStructure::Transit { stages: 3 }),
                DispositionStructure::ThreeCompartment,
                EliminationStructure::Linear,
                EhrStructure::None,
            ),
            vec![3.0, 12.0, 2.0, 20.0, 0.7, 45.0, 2.4],
            "three-stage transit absorption with three disposition compartments",
        ),
        scenario(
            "savic_gamma_transit_oral",
            oral,
            structure(
                AdministrationRoute::Oral,
                Some(OralAbsorptionStructure::SavicGammaTransit),
                DispositionStructure::OneCompartment,
                EliminationStructure::Linear,
                EhrStructure::None,
            ),
            vec![3.5, 20.0, 1.2, 3.5, 2.0],
            "Savic analytical gamma transit input with continuous NN and MTT",
        ),
        scenario(
            "saturable_absorption_oral",
            oral,
            structure(
                AdministrationRoute::Oral,
                Some(OralAbsorptionStructure::Saturable),
                DispositionStructure::OneCompartment,
                EliminationStructure::Linear,
                EhrStructure::None,
            ),
            vec![3.5, 20.0, 120.0, 45.0],
            "capacity-limited oral absorption",
        ),
        scenario(
            "double_peak_ehr_oral",
            oral,
            structure(
                AdministrationRoute::Oral,
                Some(OralAbsorptionStructure::DoublePeak),
                DispositionStructure::OneCompartment,
                EliminationStructure::Linear,
                EhrStructure::MassBalancedReservoir,
            ),
            vec![3.5, 20.0, 2.0, 0.7, 0.65, 4.0, 0.25, 6.0, 1.1],
            "double-peak absorption plus mass-balanced EHR",
        ),
        scenario(
            "zero_order_oral",
            oral,
            structure(
                AdministrationRoute::Oral,
                Some(OralAbsorptionStructure::ZeroOrder),
                DispositionStructure::OneCompartment,
                EliminationStructure::Linear,
                EhrStructure::None,
            ),
            vec![3.5, 20.0, 3.0],
            "zero-order oral input",
        ),
        scenario(
            "mixed_zero_first_order_oral",
            oral,
            structure(
                AdministrationRoute::Oral,
                Some(OralAbsorptionStructure::MixedZeroFirstOrder),
                DispositionStructure::TwoCompartment,
                EliminationStructure::Linear,
                EhrStructure::None,
            ),
            vec![3.5, 16.0, 2.2, 28.0, 3.0, 0.55, 0.45],
            "mixed zero-order and first-order oral input",
        ),
        scenario(
            "mm_elimination_oral",
            oral,
            structure(
                AdministrationRoute::Oral,
                Some(OralAbsorptionStructure::FirstOrder),
                DispositionStructure::OneCompartment,
                EliminationStructure::MichaelisMenten,
                EhrStructure::None,
            ),
            vec![12.0, 1.5, 18.0, 1.3],
            "Michaelis-Menten elimination after oral input",
        ),
    ]
}

pub fn run_fim_calibration(config: &FimCalibrationConfig) -> Result<FimCalibrationReport, MlError> {
    if config.n_replications == 0 || config.corpus_profiles == 0 {
        return Err(MlError::InvalidRequest(
            "calibration replication and corpus counts must be positive".into(),
        ));
    }
    // Scenarios are statistically independent and have disjoint RNG streams.
    // Scoped threads reduce artifact-regeneration wall time without changing
    // any per-profile fit, seed, candidate pool, or result ordering.
    let assessments = std::thread::scope(|scope| {
        let handles: Vec<_> = config
            .scenarios
            .iter()
            .enumerate()
            .map(|(scenario_index, scenario)| {
                scope.spawn(move || calibrate_scenario(config, scenario_index, scenario))
            })
            .collect();
        handles
            .into_iter()
            .map(|handle| {
                handle.join().map_err(|_| {
                    MlError::Reconstruction("FIM calibration worker panicked".into())
                })?
            })
            .collect::<Result<Vec<_>, MlError>>()
    })?;
    let corpus = generate_synthetic_corpus(&SyntheticCorpusConfig {
        profiles: config.corpus_profiles,
        samples_per_profile: 16,
        seed: config.seed,
        ..Default::default()
    })?;
    Ok(FimCalibrationReport {
        schema_version: SCHEMA_VERSION.into(),
        seed: config.seed,
        scenarios: assessments,
        corpus_evaluation: evaluate_corpus_fim_analysis(&corpus)?,
    })
}

fn calibrate_scenario(
    config: &FimCalibrationConfig,
    scenario_index: usize,
    scenario: &FimCalibrationScenario,
) -> Result<FimCalibrationAssessment, MlError> {
    let times = scenario
        .sampling_density
        .times_for_max_time(scenario.max_time);
    let truth = scenario.true_model.evaluate_concentrations(&times)?;
    let mut rng = Lcg::new(config.seed.wrapping_add(scenario_index as u64));
    let mut correct = 0;
    let mut converged = 0;
    let mut condition_sum = 0.0;
    let mut coverage_hits = 0;
    let mut coverage_total = 0;
    for replication in 0..config.n_replications {
        let concentrations: Vec<_> = truth
            .iter()
            .map(|value| value * (scenario.residual_cv * rng.normal()).exp())
            .collect();
        let profile = FimProfile {
            profile_id: format!("{}-{replication}", scenario.name),
            times: times.clone(),
            concentrations,
            dose: scenario.true_model.dose,
            administration: scenario.administration,
            lloq: None,
        };
        let search = ModelSearchConfig {
            candidate_pool: Some(default_candidate_pool(scenario.administration.route)),
            max_iterations: 8,
            ..Default::default()
        };
        if let Ok(report) = identify_base_model(&profile, &search) {
            if report.recommended_structure == scenario.true_model.structure {
                correct += 1;
            }
            condition_sum += report.recommended_fit.fim_diagnostics.condition_number;
            let target =
                provide_robust_initial_estimates(&profile, scenario.true_model.structure, &search);
            if let Ok(initial) = target {
                if initial.refined_fit.converged {
                    converged += 1;
                }
                for ((estimate, standard_error), true_value) in initial
                    .refined_fit
                    .parameter_estimates
                    .iter()
                    .zip(&initial.refined_fit.fim_diagnostics.standard_errors)
                    .zip(&scenario.true_model.parameter_values)
                {
                    coverage_total += 1;
                    if *true_value >= estimate - 1.96 * standard_error
                        && *true_value <= estimate + 1.96 * standard_error
                    {
                        coverage_hits += 1;
                    }
                }
            }
        }
    }
    let replications = config.n_replications as f64;
    Ok(FimCalibrationAssessment {
        scenario_name: scenario.name.clone(),
        true_model_type: scenario.true_model.structure.to_string(),
        sampling_density: format!("{:?}", scenario.sampling_density),
        residual_cv: scenario.residual_cv,
        replications: config.n_replications,
        base_model_identification_accuracy_pct: 100.0 * correct as f64 / replications,
        overparameterization_rejection_rate_pct: if scenario.true_model.structure.disposition
            == DispositionStructure::OneCompartment
        {
            100.0 * correct as f64 / replications
        } else {
            f64::NAN
        },
        ie_convergence_rate_pct: 100.0 * converged as f64 / replications,
        naive_ie_convergence_rate_pct: f64::NAN,
        natural_gradient_speedup_factor: f64::NAN,
        crlb_coverage_95_pct: 100.0 * coverage_hits as f64 / coverage_total.max(1) as f64,
        average_condition_number: condition_sum / replications,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::IdentifiabilityStatus;

    #[test]
    fn calibration_matrix_covers_requested_dimensions() {
        let scenarios = default_fim_calibration_scenarios();
        assert!(scenarios
            .iter()
            .any(|scenario| scenario.true_model.structure.disposition
                == DispositionStructure::ThreeCompartment));
        assert!(scenarios
            .iter()
            .any(|scenario| scenario.true_model.structure.absorption
                == Some(OralAbsorptionStructure::LaggedFirstOrder)
                && scenario.true_model.structure.disposition
                    == DispositionStructure::TwoCompartment));
        assert!(scenarios.iter().any(
            |scenario| scenario.true_model.structure.ehr == EhrStructure::MassBalancedReservoir
        ));
        assert!(scenarios
            .iter()
            .any(|scenario| scenario.true_model.structure.absorption
                == Some(OralAbsorptionStructure::SavicGammaTransit)));
        assert!(scenarios
            .iter()
            .any(|scenario| scenario.true_model.structure.elimination
                == EliminationStructure::MichaelisMenten));
    }

    #[test]
    fn fim_status_type_remains_serializable() {
        assert_eq!(
            serde_json::to_string(&IdentifiabilityStatus::WellIdentified).unwrap(),
            "\"well_identified\""
        );
    }
}
