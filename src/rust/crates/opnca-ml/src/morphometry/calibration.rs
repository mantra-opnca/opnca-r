//! Synthetic-ground-truth calibration/coverage assessment for Cohort Morphometry's
//! MCMC posterior credible intervals (issue #31).
//!
//! Cohort Morphometry's posterior sampler (`CohortShapeSampler`, see [`super::mcmc`])
//! had never had a calibration study, unlike this project's own established precedent
//! for other interval-producing model-assisted features
//! (`opnca_validation::censoring`'s Phase 8 assay-censoring assessment and
//! `opnca_validation::imputation`'s Phase 9 multiple-imputation assessment): generate
//! profiles with a *known* latent curve, run the actual production consumer paths, and
//! report the real coverage of the produced credible intervals against that known
//! truth — honestly, whatever the number turns out to be.
//!
//! This module deliberately does **not** compare against the noisy observation (the
//! way an earlier ad hoc check for issue #31 did) — it compares against the noiseless
//! latent curve/exposure metrics that generated each noisy observation, which is the
//! only way to assess whether an interval actually contains truth.
//!
//! For efficiency across a scenario matrix, this module calls
//! [`super::reconstructor::CohortMorphometryReconstructor::reconstruct_tile`] directly
//! (the same underlying call both [`crate::clean_curve::reconstruct_clean_curves`] and
//! [`crate::readout::model_assisted_nca`] make) once per scenario, then derives
//! point-level and exposure-metric-level quantiles itself from that one draw tensor —
//! instead of invoking those two wrapper functions multiple times per scenario (once
//! per interval probability), which would re-run the expensive MCMC posterior sampler
//! redundantly for numerically identical draws. The quantile formula used here is
//! exactly theirs (`alpha = (1 - probability) / 2`, linear-interpolated order
//! statistic); a unit test below confirms this reproduces `reconstruct_clean_curves`'s
//! own output bit-for-bit at a shared probability, and the exposure-metric path calls
//! the same `opnca_io::gather::gather_tensor` function `model_assisted_nca` uses
//! internally, on the same completed draw batch.

#![allow(clippy::needless_range_loop)]

use ndarray::Array2;
use opnca_backend_ndarray::NdarrayBackend;
use opnca_io::gather::gather_tensor;
use opnca_policy::{
    BlqPolicy, BlqSubstitution, CompatibilityMode, IntegrationMethod, IntegrationPolicy,
    MissingnessPolicy, RoutePolicy, TerminalEstimator, TerminalSelectionPolicy,
};
use opnca_tensor_engine::TensorEngine;
use opnca_types::{
    AxisLayout, BatchInput, BatchMetadata, MetricId, ProfileId, Route, UnitSpecification,
};
use serde::{Deserialize, Serialize};

use super::reconstructor::{CohortMorphometryConfig, CohortMorphometryReconstructor};
use crate::reconstruction::{
    resolve_query_grid, ProfileReconstructor, QueryGridPolicy, ReconstructionRequest,
};
use crate::MlError;

/// One scenario in the calibration scenario matrix: how densely a profile is sampled,
/// how noisy the assay is, and whether the latent curve is simple (monophasic
/// absorption/elimination) or complex (an added delayed secondary bump, stressing the
/// same feature-preservation behavior the publication's morphometry claims describe).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MorphometryScenario {
    pub label: String,
    pub sample_times: Vec<f64>,
    pub assay_cv: f64,
    pub biphasic: bool,
}

fn default_scenarios() -> Vec<MorphometryScenario> {
    let sparse = vec![0.0, 1.0, 3.0, 6.0, 12.0, 24.0];
    let dense = vec![
        0.0, 0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0, 12.0, 16.0, 20.0, 24.0,
    ];
    let mut scenarios = Vec::with_capacity(8);
    for (density_label, sample_times) in [("sparse", sparse), ("dense", dense)] {
        for (cv_label, assay_cv) in [("low_cv", 0.05), ("high_cv", 0.20)] {
            for (shape_label, biphasic) in [("monophasic", false), ("biphasic", true)] {
                scenarios.push(MorphometryScenario {
                    label: format!("{density_label}_{cv_label}_{shape_label}"),
                    sample_times: sample_times.clone(),
                    assay_cv,
                    biphasic,
                });
            }
        }
    }
    scenarios
}

/// Configuration for the calibration/coverage assessment.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MorphometryCalibrationConfig {
    pub seed: u64,
    pub cohort_size: usize,
    pub scenarios: Vec<MorphometryScenario>,
    /// Probability levels assessed for point-level (dense clean-curve) coverage.
    pub point_interval_probabilities: Vec<f64>,
    /// Probability level assessed for exposure-metric (Cmax/Tmax/AUC-last) coverage —
    /// a single level, matching what the production dataset-evaluation example and R
    /// plotting script actually configure (0.95; see the accompanying publication fix
    /// for the "90% vs. 95%" discrepancy this assessment also found).
    pub exposure_interval_probability: f64,
    /// MCMC posterior draws per profile (also sets `CohortMorphometryConfig.mcmc_draws`,
    /// so `reconstruct_tile` performs exactly this many draws, not more). Deliberately
    /// smaller than the production default (1000, per
    /// `examples/evaluate_morphometry_datasets.rs`) to keep an 8-scenario sweep
    /// tractable — matching this project's own precedent of scaling simulation size
    /// for tractability (Phase 8 used 256 replications, not a literal production
    /// scale either).
    pub draws: usize,
    pub grid_size: usize,
    pub max_eigenmodes: usize,
    /// Step size for the dense point-level query grid (`0.0..=last_sample_time`).
    pub dense_query_step: f64,
    /// Grid resolution for the trapezoidal ground-truth Cmax/Tmax/AUC-last
    /// computation. Not the assay sampling grid — a separate, much finer,
    /// noiseless grid used only to numerically integrate/maximize the known latent
    /// curve to high precision.
    pub truth_grid_points: usize,
}

impl Default for MorphometryCalibrationConfig {
    fn default() -> Self {
        Self {
            seed: 20_260_828,
            cohort_size: 48,
            scenarios: default_scenarios(),
            point_interval_probabilities: vec![0.80, 0.90, 0.95],
            exposure_interval_probability: 0.95,
            draws: 500,
            grid_size: 48,
            max_eigenmodes: 4,
            dense_query_step: 2.0,
            truth_grid_points: 4001,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PointCoverageAssessment {
    pub interval_probability: f64,
    pub covered: usize,
    pub total: usize,
    pub coverage_rate: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExposureCoverageAssessment {
    pub metric: MetricId,
    pub interval_probability: f64,
    pub covered: usize,
    pub total: usize,
    pub coverage_rate: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MorphometryScenarioAssessment {
    pub label: String,
    pub sample_count: usize,
    pub assay_cv: f64,
    pub biphasic: bool,
    pub point_coverage: Vec<PointCoverageAssessment>,
    pub exposure_coverage: Vec<ExposureCoverageAssessment>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MorphometryCalibrationReport {
    pub schema_version: &'static str,
    pub assumptions: Vec<String>,
    pub coverage_definition: String,
    pub config: MorphometryCalibrationConfig,
    pub scenarios: Vec<MorphometryScenarioAssessment>,
}

use crate::sim_rng::Lcg;

/// Known latent one-/two-peak Bateman curve parameters for one synthetic profile.
/// `a2 == 0.0` degenerates to a plain monophasic curve.
#[derive(Debug, Clone, Copy)]
struct ProfileTruth {
    a1: f64,
    ka1: f64,
    ke1: f64,
    a2: f64,
    ka2: f64,
    ke2: f64,
    t0: f64,
}

fn sample_truth(rng: &mut Lcg, biphasic: bool) -> ProfileTruth {
    let a1 = 100.0 * (0.20 * rng.normal()).exp();
    let ka1 = 1.1 * (0.15 * rng.normal()).exp();
    let ke1 = 0.15 * (0.15 * rng.normal()).exp();
    let (a2, ka2, ke2, t0) = if biphasic {
        (
            0.4 * 100.0 * (0.25 * rng.normal()).exp(),
            0.9 * (0.15 * rng.normal()).exp(),
            0.15 * (0.15 * rng.normal()).exp(),
            (6.0 + 0.5 * rng.normal()).max(2.0),
        )
    } else {
        (0.0, 1.0, 1.0, 0.0)
    };
    ProfileTruth {
        a1,
        ka1,
        ke1,
        a2,
        ka2,
        ke2,
        t0,
    }
}

/// The known noiseless latent concentration at time `t`.
fn true_concentration(truth: &ProfileTruth, t: f64) -> f64 {
    let mut c = truth.a1 * ((-truth.ke1 * t).exp() - (-truth.ka1 * t).exp());
    if truth.a2 > 0.0 && t > truth.t0 {
        let dt = t - truth.t0;
        c += truth.a2 * ((-truth.ke2 * dt).exp() - (-truth.ka2 * dt).exp());
    }
    c.max(0.0)
}

/// True Cmax/Tmax/AUC-last, computed by trapezoidal integration and max-search on a
/// fine, deterministic, noiseless grid over `[0, t_last]` — not sampled/measured
/// data. `grid_points` controls precision (the default 4001 gives a step of ~6ms for
/// a 24h horizon).
fn true_metrics(truth: &ProfileTruth, t_last: f64, grid_points: usize) -> (f64, f64, f64) {
    let steps = grid_points.max(2) - 1;
    let step = t_last / steps as f64;
    let mut cmax = true_concentration(truth, 0.0);
    let mut tmax = 0.0;
    let mut auc = 0.0;
    let mut prev_c = cmax;
    for i in 1..=steps {
        let t = i as f64 * step;
        let c = true_concentration(truth, t);
        auc += 0.5 * (prev_c + c) * step;
        if c > cmax {
            cmax = c;
            tmax = t;
        }
        prev_c = c;
    }
    (cmax, tmax, auc)
}

fn quantile(sorted: &[f64], probability: f64) -> Option<f64> {
    if sorted.is_empty() {
        return None;
    }
    let position = probability.clamp(0.0, 1.0) * (sorted.len() - 1) as f64;
    let lower = position.floor() as usize;
    let upper = position.ceil() as usize;
    let fraction = position - lower as f64;
    Some(sorted[lower] * (1.0 - fraction) + sorted[upper] * fraction)
}

fn build_scenario_batch(
    scenario: &MorphometryScenario,
    cohort_size: usize,
    rng: &mut Lcg,
) -> (BatchInput, Vec<ProfileTruth>) {
    let n_times = scenario.sample_times.len();
    let shape = (cohort_size, n_times);
    let mut truths = Vec::with_capacity(cohort_size);
    let mut concentration = Array2::<f64>::zeros(shape);
    let mut actual_time = Array2::<f64>::zeros(shape);
    let sigma = (1.0 + scenario.assay_cv * scenario.assay_cv).ln().sqrt();

    for profile in 0..cohort_size {
        let truth = sample_truth(rng, scenario.biphasic);
        for (t_idx, &t) in scenario.sample_times.iter().enumerate() {
            let clean = true_concentration(&truth, t);
            let noisy = if clean > 0.0 {
                clean * (sigma * rng.normal()).exp()
            } else {
                0.0
            };
            concentration[[profile, t_idx]] = noisy;
            actual_time[[profile, t_idx]] = t;
        }
        truths.push(truth);
    }

    let batch = BatchInput {
        concentration,
        actual_time,
        nominal_time: None,
        structural: Array2::from_elem(shape, false),
        observed: Array2::from_elem(shape, true),
        blq: Array2::from_elem(shape, false),
        missing: Array2::from_elem(shape, false),
        excluded: Array2::from_elem(shape, false),
        lloq: None,
        metadata: BatchMetadata {
            profile_ids: (0..cohort_size)
                .map(|p| ProfileId(format!("SIM{p:04}")))
                .collect(),
            dose: Array2::from_elem((cohort_size, 1), 100.0),
            route: vec![Route::Extravascular; cohort_size],
            infusion_duration: None,
            interval_bounds: None,
            urine: None,
            first_dose_profile_index: None,
            units: UnitSpecification {
                concentration: "arbitrary".into(),
                time: "h".into(),
                dose: "arbitrary".into(),
            },
        },
        layout: AxisLayout::DenseRectangular,
    };
    (batch, truths)
}

fn exposure_metric_config() -> (
    [MetricId; 3],
    IntegrationPolicy,
    TerminalSelectionPolicy,
    RoutePolicy,
    BlqPolicy,
) {
    (
        [MetricId::Cmax, MetricId::Tmax, MetricId::AucLast],
        IntegrationPolicy {
            method: IntegrationMethod::Linear,
            bridge_missing: true,
            actual_time_required: true,
            aumc_linear_rule: opnca_policy::AumcLinearRule::default(),
            iv_bolus_c0: opnca_policy::IvBolusC0Policy::default(),
        },
        TerminalSelectionPolicy {
            min_points: 3,
            adjusted_r2_tolerance: 1e-4,
            exclude_tmax: true,
            require_positive_lambda: true,
            min_adjusted_r2: None,
            min_half_life_span: None,
            max_auc_extrapolated_pct: None,
            estimator: TerminalEstimator::Ols,
            compatibility: CompatibilityMode::Pknca,
        },
        RoutePolicy {
            require_identifiable_systemic_volume: false,
        },
        BlqPolicy {
            predose: BlqSubstitution::Zero,
            postdose: BlqSubstitution::Exclude,
            terminal: BlqSubstitution::Exclude,
        },
    )
}

/// Runs the synthetic-ground-truth calibration/coverage assessment across the
/// configured scenario matrix. Deterministic given `config` (fixed-seed PRNG,
/// no wall-clock or thread-order dependence).
pub fn run_morphometry_calibration(
    config: &MorphometryCalibrationConfig,
) -> Result<MorphometryCalibrationReport, MlError> {
    if config.cohort_size < 4 {
        return Err(MlError::InvalidRequest(
            "morphometry calibration requires a cohort of at least 4 profiles".into(),
        ));
    }
    if config.scenarios.is_empty() {
        return Err(MlError::InvalidRequest(
            "morphometry calibration requires at least one scenario".into(),
        ));
    }
    if config.draws < 8 {
        return Err(MlError::InvalidRequest(
            "morphometry calibration requires at least 8 posterior draws".into(),
        ));
    }

    let mut rng = Lcg::new(config.seed);
    let engine = TensorEngine::new(NdarrayBackend);
    let (metrics, integration, terminal, route, blq) = exposure_metric_config();
    let mut scenario_reports = Vec::with_capacity(config.scenarios.len());

    for (scenario_index, scenario) in config.scenarios.iter().enumerate() {
        let (batch, truths) = build_scenario_batch(scenario, config.cohort_size, &mut rng);
        let horizon = *scenario
            .sample_times
            .last()
            .expect("scenario sample_times is non-empty");

        let reconstructor = CohortMorphometryReconstructor::new(CohortMorphometryConfig {
            grid_size: config.grid_size,
            max_eigenmodes: config.max_eigenmodes,
            mcmc_draws: config.draws,
            ..CohortMorphometryConfig::default()
        });

        let query_policy = QueryGridPolicy::Regular {
            start: 0.0,
            end: horizon,
            step: config.dense_query_step,
        };
        let request_seed = config
            .seed
            .wrapping_add((scenario_index as u64 + 1).wrapping_mul(104_729));
        let request = ReconstructionRequest::from_batch(
            &batch,
            &query_policy,
            config.draws,
            config.draws,
            request_seed,
        );
        let tile = reconstructor
            .reconstruct_tile(&request, 0..config.draws)
            .map_err(|error| MlError::Reconstruction(error.to_string()))?;
        let query_grids = resolve_query_grid(&batch, &query_policy)?;

        let mut point_coverage = Vec::with_capacity(config.point_interval_probabilities.len());
        for &probability in &config.point_interval_probabilities {
            let alpha = (1.0 - probability) / 2.0;
            let mut covered = 0usize;
            let mut total = 0usize;
            for profile in 0..config.cohort_size {
                for (q_idx, &t) in query_grids[profile].iter().enumerate() {
                    let mut draws_at_point: Vec<f64> = (0..config.draws)
                        .map(|draw| {
                            let lane = tile.layout.lane(profile, draw);
                            tile.batch.concentration[[lane, q_idx]]
                        })
                        .collect();
                    draws_at_point.sort_by(f64::total_cmp);
                    if let (Some(lower), Some(upper)) = (
                        quantile(&draws_at_point, alpha),
                        quantile(&draws_at_point, 1.0 - alpha),
                    ) {
                        total += 1;
                        let truth = true_concentration(&truths[profile], t);
                        if truth >= lower && truth <= upper {
                            covered += 1;
                        }
                    }
                }
            }
            point_coverage.push(PointCoverageAssessment {
                interval_probability: probability,
                covered,
                total,
                coverage_rate: if total > 0 {
                    covered as f64 / total as f64
                } else {
                    f64::NAN
                },
            });
        }

        let per_lane_results = gather_tensor(
            &engine,
            &tile.batch,
            &metrics,
            &integration,
            &terminal,
            &route,
            &blq,
            MissingnessPolicy::ExcludeNoBridge,
        )
        .map_err(|error| MlError::Readout(error.to_string()))?;

        let exposure_alpha = (1.0 - config.exposure_interval_probability) / 2.0;
        let mut exposure_coverage = Vec::with_capacity(metrics.len());
        for (metric_index, &metric) in metrics.iter().enumerate() {
            let mut covered = 0usize;
            let mut total = 0usize;
            for profile in 0..config.cohort_size {
                let mut values: Vec<f64> = (0..config.draws)
                    .filter_map(|draw| {
                        let lane = tile.layout.lane(profile, draw);
                        per_lane_results[lane][metric_index]
                            .value
                            .filter(|value| value.is_finite())
                    })
                    .collect();
                if values.len() < 2 {
                    continue;
                }
                values.sort_by(f64::total_cmp);
                if let (Some(lower), Some(upper)) = (
                    quantile(&values, exposure_alpha),
                    quantile(&values, 1.0 - exposure_alpha),
                ) {
                    let (true_cmax, true_tmax, true_auc) =
                        true_metrics(&truths[profile], horizon, config.truth_grid_points);
                    let truth_value = match metric {
                        MetricId::Cmax => true_cmax,
                        MetricId::Tmax => true_tmax,
                        MetricId::AucLast => true_auc,
                        other => {
                            return Err(MlError::UnsupportedMetric(other));
                        }
                    };
                    total += 1;
                    if truth_value >= lower && truth_value <= upper {
                        covered += 1;
                    }
                }
            }
            exposure_coverage.push(ExposureCoverageAssessment {
                metric,
                interval_probability: config.exposure_interval_probability,
                covered,
                total,
                coverage_rate: if total > 0 {
                    covered as f64 / total as f64
                } else {
                    f64::NAN
                },
            });
        }

        scenario_reports.push(MorphometryScenarioAssessment {
            label: scenario.label.clone(),
            sample_count: scenario.sample_times.len(),
            assay_cv: scenario.assay_cv,
            biphasic: scenario.biphasic,
            point_coverage,
            exposure_coverage,
        });
    }

    Ok(MorphometryCalibrationReport {
        schema_version: "opnca-morphometry-calibration/v1",
        assumptions: vec![
            "the latent curve is a known one- or two-peak Bateman (absorption/elimination) \
             function, not recovered or assumed by the model under test"
                .into(),
            "assay noise is independent multiplicative lognormal, applied only to \
             genuinely positive latent concentrations (predose baselines stay exactly zero)"
                .into(),
            "ground truth (point values and Cmax/Tmax/AUC-last) is computed from the \
             noiseless latent curve via fine-grid trapezoidal integration/max-search, \
             never from the noisy simulated observations"
                .into(),
            "point-level and exposure-level credible intervals are computed with the exact \
             quantile formula production uses (alpha = (1 - probability) / 2, linear order \
             statistic), applied here directly to one CohortMorphometryReconstructor::reconstruct_tile \
             draw tensor per scenario rather than through repeated reconstruct_clean_curves/ \
             model_assisted_nca calls, to avoid redundant MCMC re-sampling across probability levels"
                .into(),
            "there is no missingness, BLQ, or dosing/route heterogeneity in this assessment; \
             it isolates posterior-interval calibration from those separately-tested concerns"
                .into(),
        ],
        coverage_definition: "empirical coverage: the fraction of (profile, query-point-or-metric) \
             cases where the known noiseless truth falls inside the produced credible interval \
             at the stated nominal probability; not a claim about frequentist repeated-sampling \
             coverage of any single fixed profile, since each profile's latent curve is itself \
             randomly drawn per replicate"
            .to_string(),
        config: config.clone(),
        scenarios: scenario_reports,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::clean_curve::{reconstruct_clean_curves, CleanCurveConfig};

    fn tiny_config() -> MorphometryCalibrationConfig {
        MorphometryCalibrationConfig {
            seed: 20_260_828,
            cohort_size: 6,
            scenarios: vec![MorphometryScenario {
                label: "tiny".into(),
                sample_times: vec![0.0, 1.0, 3.0, 6.0, 12.0, 24.0],
                assay_cv: 0.10,
                biphasic: false,
            }],
            point_interval_probabilities: vec![0.90],
            exposure_interval_probability: 0.90,
            draws: 40,
            grid_size: 16,
            max_eigenmodes: 3,
            dense_query_step: 4.0,
            truth_grid_points: 501,
        }
    }

    #[test]
    fn calibration_report_is_reproducible() {
        let config = tiny_config();
        let first = run_morphometry_calibration(&config).unwrap();
        let second = run_morphometry_calibration(&config).unwrap();
        assert_eq!(
            serde_json::to_string(&first).unwrap(),
            serde_json::to_string(&second).unwrap()
        );
    }

    #[test]
    fn true_concentration_recovers_known_bateman_shape() {
        let truth = ProfileTruth {
            a1: 100.0,
            ka1: 1.0,
            ke1: 0.2,
            a2: 0.0,
            ka2: 1.0,
            ke2: 1.0,
            t0: 0.0,
        };
        assert!((true_concentration(&truth, 0.0)).abs() < 1e-12);
        let (cmax, tmax, _auc) = true_metrics(&truth, 24.0, 20001);
        let analytic_tmax = (truth.ka1 / truth.ke1).ln() / (truth.ka1 - truth.ke1);
        let analytic_cmax = true_concentration(&truth, analytic_tmax);
        assert!((tmax - analytic_tmax).abs() < 5e-3);
        assert!((cmax - analytic_cmax).abs() / analytic_cmax < 1e-3);
    }

    /// Confirms the local quantile computation used for point-level coverage matches
    /// `reconstruct_clean_curves`'s own real output at a shared probability, so the
    /// efficiency shortcut this module takes (one `reconstruct_tile` call reused
    /// across probability levels, instead of calling `reconstruct_clean_curves`
    /// repeatedly) is provably equivalent, not just assumed.
    #[test]
    fn local_point_quantiles_match_reconstruct_clean_curves() {
        let config = tiny_config();
        let mut rng = Lcg::new(config.seed);
        let scenario = &config.scenarios[0];
        let (batch, _truths) = build_scenario_batch(scenario, config.cohort_size, &mut rng);
        let horizon = *scenario.sample_times.last().unwrap();

        let reconstructor = CohortMorphometryReconstructor::new(CohortMorphometryConfig {
            grid_size: config.grid_size,
            max_eigenmodes: config.max_eigenmodes,
            mcmc_draws: config.draws,
            ..CohortMorphometryConfig::default()
        });
        let query_policy = QueryGridPolicy::Regular {
            start: 0.0,
            end: horizon,
            step: config.dense_query_step,
        };
        let request =
            ReconstructionRequest::from_batch(&batch, &query_policy, config.draws, config.draws, 7);

        let tile = reconstructor
            .reconstruct_tile(&request, 0..config.draws)
            .unwrap();
        let query_grids = resolve_query_grid(&batch, &query_policy).unwrap();

        let clean_config = CleanCurveConfig {
            draws: config.draws,
            draw_tile_size: config.draws,
            seed: 7,
            interval_probability: 0.90,
        };
        let clean_output =
            reconstruct_clean_curves(&reconstructor, &request, &clean_config).unwrap();

        let alpha = (1.0 - 0.90) / 2.0;
        for profile in 0..config.cohort_size {
            for (q_idx, &_t) in query_grids[profile].iter().enumerate() {
                let mut draws_at_point: Vec<f64> = (0..config.draws)
                    .map(|draw| {
                        let lane = tile.layout.lane(profile, draw);
                        tile.batch.concentration[[lane, q_idx]]
                    })
                    .collect();
                draws_at_point.sort_by(f64::total_cmp);
                let local_lower = quantile(&draws_at_point, alpha).unwrap();
                let local_upper = quantile(&draws_at_point, 1.0 - alpha).unwrap();
                let point = &clean_output.curves[profile].points[q_idx];
                assert!((local_lower - point.clean_lower).abs() < 1e-9);
                assert!((local_upper - point.clean_upper).abs() < 1e-9);
            }
        }
    }
}
