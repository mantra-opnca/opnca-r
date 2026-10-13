//! Self-simulation NCA-recovery calibration study for the sampling-design proposal
//! utility (issue #36): does an optimized design actually recover known exposure
//! metrics better than a naive evenly-spaced design at the same sample count?
//!
//! Unlike `validation/comparators/sampling_design/` (an implementation-equivalence
//! check against an independent optimizer), this is a self-simulation calibration
//! study in the established style of Phase 8/9's censoring/imputation assessments and
//! issue #31's morphometry calibration: a known, deterministic ground truth is
//! simulated with realistic measurement noise, real production NCA machinery
//! (`TensorEngine::compute_exposure_metrics`/`compute_terminal_metrics`, the same
//! kernels `opnca calculate` uses) is run on the simulated sparse-sampled profiles,
//! and recovery bias/RMSE is reported honestly -- including any cells where the
//! optimized design does not meaningfully beat the naive baseline.
//!
//! Population inter-individual variability (IIV/IOV) is deliberately disabled in this
//! study (`omega_log_sd`/`gamma_iov_sd` set to zero when calling
//! [`simulate_batched_population_pk`]): every simulated replicate shares the same
//! true underlying PK parameters, varying only by measurement/assay noise
//! (`sigma_prop`/`sigma_add`). This keeps the ground truth for AUC/Cmax/lambda_z
//! exactly known in closed form for every replicate (via
//! [`super::design::analytic_auc_inf`]/[`super::design::analytic_tmax_cmax`]/`CL/V`)
//! without needing per-subject realized-parameter bookkeeping that
//! [`SimulationBatch`](super::batched_pk::SimulationBatch) does not currently expose.
//! A documented v1 scope limit, not an oversight: this study measures how well a
//! design recovers a *known* underlying curve under realistic sampling noise, not how
//! a design performs under population parameter uncertainty as well.

use ndarray::{array, Array2};
use opnca_backend_ndarray::NdarrayBackend;
use opnca_policy::{
    CompatibilityMode, IntegrationMethod, IntegrationPolicy, TerminalEstimator,
    TerminalSelectionPolicy,
};
use opnca_tensor_engine::TensorEngine;
use opnca_types::{AxisLayout, BatchInput, BatchMetadata, ProfileId, Route, UnitSpecification};
use serde::{Deserialize, Serialize};

use crate::simulation::batched_pk::{simulate_batched_population_pk, SimulationConfig};

use super::design::{
    analytic_auc_inf, analytic_tmax_cmax, propose_sampling_design, DesignOptimizationConfig,
    SamplingObjectiveWeights,
};
use crate::differentiable::pk_sensitivity::OneCompParameters;
use crate::MlError;

/// Configuration for the sampling-design self-simulation calibration study.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SamplingDesignCalibrationConfig {
    /// Simulated replicate profiles per (route, weight preset, N, design) cell.
    pub replicates: usize,
    pub seed: u64,
    /// Sample-count constraints swept for every (route, weight preset) combination.
    pub n_samples_values: Vec<usize>,
    /// Proportional and additive residual measurement noise standard deviations
    /// (matching [`SimulationConfig`]'s fields), applied identically to every
    /// simulated replicate regardless of design.
    pub sigma_prop: f64,
    pub sigma_add: f64,
    pub min_time: f64,
    pub max_time: f64,
    pub min_spacing: f64,
}

impl Default for SamplingDesignCalibrationConfig {
    fn default() -> Self {
        Self {
            replicates: 200,
            seed: 20_260_904,
            n_samples_values: vec![4, 6, 8],
            sigma_prop: 0.10,
            sigma_add: 0.02,
            min_time: 0.0,
            max_time: 24.0,
            min_spacing: 0.25,
        }
    }
}

/// Recovery bias/RMSE for one (route, weight preset, N, design-kind) cell.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SamplingDesignCalibrationCell {
    pub route: String,
    pub weight_preset: String,
    pub n_samples: usize,
    pub design_kind: String,
    pub design_times: Vec<f64>,
    pub true_auc: f64,
    pub true_cmax: f64,
    pub true_lambda_z: f64,
    pub replicates: usize,
    pub auc_bias: f64,
    pub auc_rmse: f64,
    pub cmax_bias: f64,
    pub cmax_rmse: f64,
    /// Replicates where the reference terminal-slope selection rule actually
    /// selected a terminal phase (can be well below `replicates` at small N -- an
    /// honest, expected finding, not a bug).
    pub lambda_z_n_valid: usize,
    pub lambda_z_bias: Option<f64>,
    pub lambda_z_rmse: Option<f64>,
}

/// Full calibration report: one cell per (route, weight preset, N, design-kind).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SamplingDesignCalibrationReport {
    pub config: SamplingDesignCalibrationConfig,
    pub cells: Vec<SamplingDesignCalibrationCell>,
}

fn bolus_scenario() -> OneCompParameters {
    OneCompParameters {
        dose: 100.0,
        clearance: 5.0,
        volume: 20.0,
        ka: None,
        bioavailability: 1.0,
    }
}

fn oral_scenario() -> OneCompParameters {
    OneCompParameters {
        dose: 100.0,
        clearance: 5.0,
        volume: 20.0,
        ka: Some(1.2),
        bioavailability: 1.0,
    }
}

fn weight_presets() -> Vec<(&'static str, SamplingObjectiveWeights)> {
    vec![
        (
            "auc_only",
            SamplingObjectiveWeights {
                auc: 1.0,
                cmax: 0.0,
                terminal_spread: 0.0,
            },
        ),
        (
            "auc_cmax",
            SamplingObjectiveWeights {
                auc: 1.0,
                cmax: 1.0,
                terminal_spread: 0.0,
            },
        ),
        (
            "auc_cmax_terminal",
            SamplingObjectiveWeights {
                auc: 1.0,
                cmax: 1.0,
                terminal_spread: 0.5,
            },
        ),
    ]
}

fn naive_even_design(n_samples: usize, min_time: f64, max_time: f64) -> Vec<f64> {
    if n_samples <= 1 {
        return vec![min_time];
    }
    (0..n_samples)
        .map(|i| min_time + (max_time - min_time) * (i as f64) / (n_samples - 1) as f64)
        .collect()
}

fn terminal_policy() -> TerminalSelectionPolicy {
    TerminalSelectionPolicy {
        min_points: 2,
        adjusted_r2_tolerance: 1e-4,
        exclude_tmax: true,
        require_positive_lambda: true,
        min_adjusted_r2: None,
        min_half_life_span: None,
        max_auc_extrapolated_pct: None,
        estimator: TerminalEstimator::Ols,
        compatibility: CompatibilityMode::Pknca,
    }
}

fn integration_policy() -> IntegrationPolicy {
    IntegrationPolicy {
        method: IntegrationMethod::Linear,
        bridge_missing: true,
        actual_time_required: true,
        aumc_linear_rule: opnca_policy::AumcLinearRule::default(),
        iv_bolus_c0: opnca_policy::IvBolusC0Policy::default(),
    }
}

struct RecoveryScores {
    auc_bias: f64,
    auc_rmse: f64,
    cmax_bias: f64,
    cmax_rmse: f64,
    lambda_z_n_valid: usize,
    lambda_z_bias: Option<f64>,
    lambda_z_rmse: Option<f64>,
}

#[allow(clippy::too_many_arguments)]
fn simulate_and_score(
    engine: &TensorEngine<NdarrayBackend>,
    scenario: &OneCompParameters,
    route: Route,
    times: &[f64],
    replicates: usize,
    sigma_prop: f64,
    sigma_add: f64,
    seed: u64,
    true_auc: f64,
    true_cmax: f64,
    true_lambda_z: f64,
) -> Result<RecoveryScores, MlError> {
    let sim_config = SimulationConfig {
        simulations: 1,
        subjects: replicates,
        periods: 1,
        base_params: scenario.clone(),
        omega_log_sd: [0.0, 0.0, 0.0],
        gamma_iov_sd: 0.0,
        sigma_prop,
        sigma_add,
        test_formulation_ratio: 1.0,
        seed,
    };
    let designs = vec![times.to_vec()];
    let batch = simulate_batched_population_pk(&sim_config, &designs)?;
    let t = times.len();
    let time_row: Array2<f64> = batch
        .design_times
        .slice(ndarray::s![0, 0..t])
        .to_owned()
        .into_shape_with_order((1, t))
        .unwrap();

    let integration = integration_policy();
    let terminal = terminal_policy();

    let mut auc_sq_err = 0.0;
    let mut auc_err_sum = 0.0;
    let mut cmax_sq_err = 0.0;
    let mut cmax_err_sum = 0.0;
    let mut lambda_z_err_sum = 0.0;
    let mut lambda_z_sq_err = 0.0;
    let mut lambda_z_n_valid = 0usize;

    for subj in 0..replicates {
        let conc_row: Array2<f64> = batch
            .concentration
            .slice(ndarray::s![0, 0, subj, 0, 0..t])
            .to_owned()
            .into_shape_with_order((1, t))
            .unwrap();

        let profile_batch = BatchInput {
            concentration: conc_row,
            actual_time: time_row.clone(),
            nominal_time: None,
            structural: Array2::from_elem((1, t), false),
            observed: Array2::from_elem((1, t), true),
            blq: Array2::from_elem((1, t), false),
            missing: Array2::from_elem((1, t), false),
            excluded: Array2::from_elem((1, t), false),
            lloq: None,
            layout: AxisLayout::DenseRectangular,
            metadata: BatchMetadata {
                profile_ids: vec![ProfileId(format!("rep{subj}"))],
                dose: array![[scenario.dose]],
                route: vec![route],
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
        };

        let exposure = engine
            .compute_exposure_metrics(&profile_batch, &integration)
            .map_err(|e| MlError::Readout(e.to_string()))?;
        let observed_auc = exposure.auc_last_linear[[0, 0]];
        let observed_cmax = exposure.cmax[[0, 0]];

        auc_err_sum += observed_auc - true_auc;
        auc_sq_err += (observed_auc - true_auc).powi(2);
        cmax_err_sum += observed_cmax - true_cmax;
        cmax_sq_err += (observed_cmax - true_cmax).powi(2);

        let term = engine
            .compute_terminal_metrics(&profile_batch, &integration, &terminal)
            .map_err(|e| MlError::Readout(e.to_string()))?;
        if term.selected[[0, 0]] {
            let lambda_z = term.lambda_z[[0, 0]];
            if lambda_z.is_finite() {
                lambda_z_n_valid += 1;
                lambda_z_err_sum += lambda_z - true_lambda_z;
                lambda_z_sq_err += (lambda_z - true_lambda_z).powi(2);
            }
        }
    }

    let n = replicates as f64;
    let auc_bias = auc_err_sum / n;
    let auc_rmse = (auc_sq_err / n).sqrt();
    let cmax_bias = cmax_err_sum / n;
    let cmax_rmse = (cmax_sq_err / n).sqrt();
    let (lambda_z_bias, lambda_z_rmse) = if lambda_z_n_valid > 0 {
        let nv = lambda_z_n_valid as f64;
        (
            Some(lambda_z_err_sum / nv),
            Some((lambda_z_sq_err / nv).sqrt()),
        )
    } else {
        (None, None)
    };

    Ok(RecoveryScores {
        auc_bias,
        auc_rmse,
        cmax_bias,
        cmax_rmse,
        lambda_z_n_valid,
        lambda_z_bias,
        lambda_z_rmse,
    })
}

/// Runs the full self-simulation calibration study: for every (route, weight preset,
/// N) combination, proposes an optimized design and a naive evenly-spaced design at
/// the same N, simulates `config.replicates` noisy profiles under each, and scores
/// AUClast/Cmax/lambda_z recovery against the known closed-form truth via the real
/// production tensor-engine kernels.
pub fn run_sampling_design_calibration(
    config: &SamplingDesignCalibrationConfig,
) -> Result<SamplingDesignCalibrationReport, MlError> {
    let engine = TensorEngine::new(NdarrayBackend);
    let mut cells = Vec::new();
    let mut seed_counter = config.seed;

    let scenarios: [(&str, OneCompParameters, Route); 2] = [
        ("iv_bolus", bolus_scenario(), Route::IntravenousBolus),
        ("oral", oral_scenario(), Route::Extravascular),
    ];

    for (route_label, scenario, route) in &scenarios {
        let true_auc = analytic_auc_inf(scenario);
        let (_true_tmax, true_cmax) = analytic_tmax_cmax(scenario)?;
        let true_lambda_z = scenario.clearance / scenario.volume;

        for (preset_label, weights) in weight_presets() {
            for &n_samples in &config.n_samples_values {
                let design_config = DesignOptimizationConfig::with_bounds(
                    config.min_time,
                    config.max_time,
                    config.min_spacing,
                );
                let proposal = propose_sampling_design(
                    std::slice::from_ref(scenario),
                    n_samples,
                    &weights,
                    &design_config,
                )?;
                let naive_times = naive_even_design(n_samples, config.min_time, config.max_time);

                for (design_kind, times) in [
                    ("optimized", proposal.optimal_times.clone()),
                    ("naive_even", naive_times),
                ] {
                    seed_counter = seed_counter.wrapping_add(1);
                    let scores = simulate_and_score(
                        &engine,
                        scenario,
                        *route,
                        &times,
                        config.replicates,
                        config.sigma_prop,
                        config.sigma_add,
                        seed_counter,
                        true_auc,
                        true_cmax,
                        true_lambda_z,
                    )?;

                    cells.push(SamplingDesignCalibrationCell {
                        route: route_label.to_string(),
                        weight_preset: preset_label.to_string(),
                        n_samples,
                        design_kind: design_kind.to_string(),
                        design_times: times,
                        true_auc,
                        true_cmax,
                        true_lambda_z,
                        replicates: config.replicates,
                        auc_bias: scores.auc_bias,
                        auc_rmse: scores.auc_rmse,
                        cmax_bias: scores.cmax_bias,
                        cmax_rmse: scores.cmax_rmse,
                        lambda_z_n_valid: scores.lambda_z_n_valid,
                        lambda_z_bias: scores.lambda_z_bias,
                        lambda_z_rmse: scores.lambda_z_rmse,
                    });
                }
            }
        }
    }

    Ok(SamplingDesignCalibrationReport {
        config: config.clone(),
        cells,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn calibration_report_is_reproducible() {
        let config = SamplingDesignCalibrationConfig {
            replicates: 20,
            n_samples_values: vec![4, 6],
            ..Default::default()
        };
        let a = run_sampling_design_calibration(&config).unwrap();
        let b = run_sampling_design_calibration(&config).unwrap();
        assert_eq!(
            serde_json::to_string(&a).unwrap(),
            serde_json::to_string(&b).unwrap()
        );
    }

    #[test]
    fn calibration_report_covers_every_combination() {
        let config = SamplingDesignCalibrationConfig {
            replicates: 10,
            n_samples_values: vec![4, 6],
            ..Default::default()
        };
        let report = run_sampling_design_calibration(&config).unwrap();
        // 2 routes * 3 weight presets * 2 N values * 2 design kinds
        assert_eq!(report.cells.len(), 2 * 3 * 2 * 2);
        for cell in &report.cells {
            assert_eq!(cell.design_times.len(), cell.n_samples);
            assert!(cell.auc_rmse.is_finite());
            assert!(cell.cmax_rmse.is_finite());
        }
    }
}
