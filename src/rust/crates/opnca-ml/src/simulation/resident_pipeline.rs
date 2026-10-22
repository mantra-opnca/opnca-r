//! Three ways to run the same simulation $\to$ exposure $\to$ TOST $\to$ power pipeline.
//!
//! The simulation (`simulate_batched_population_pk`) is a sequential scalar loop over one random
//! number stream and is shared by all three, so the pipelines differ only in how exposures are made:
//!
//! - [`run_inline_loop_pipeline`]: scalar loops over the 5D array with an inline trapezoid (the
//!   cheapest possible profile-wise implementation; no policy, missing-value or BLQ handling);
//! - [`run_whole_batch_engine_pipeline`]: one `TensorEngine::compute_exposure_metrics` call per
//!   design on a single `BatchInput` that holds every profile of that design;
//! - [`run_profile_wise_unrolled_pipeline`]: one `BatchInput` and one engine call per profile. This
//!   measures the cost of constructing a general-purpose input object for every profile, not a
//!   difference between tensor and profile-wise execution.
//!
//! None of them uses an accelerator.

use std::time::Instant;

use ndarray::{s, Array2, Array4};
use opnca_backend_ndarray::NdarrayBackend;
use opnca_policy::{IntegrationMethod, IntegrationPolicy};
use opnca_tensor_engine::TensorEngine;
use opnca_types::{AxisLayout, BatchInput, BatchMetadata, ProfileId, Route, UnitSpecification};
use serde::{Deserialize, Serialize};

use super::batched_pk::{simulate_batched_population_pk, SimulationConfig};
use super::bioequivalence::{
    evaluate_batched_bioequivalence, report_from_exposure, BioequivalenceCriteria,
    BioequivalenceReport,
};
use crate::MlError;

/// Telemetry metrics recorded during pipeline execution.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PipelineTelemetry {
    /// Total simulated concentration-time profiles.
    pub total_profiles: usize,
    /// Total wall-clock duration in milliseconds.
    pub duration_ms: f64,
    /// Throughput in profiles per second.
    pub throughput_profiles_per_sec: f64,
    /// Mode description.
    pub mode: String,
}

fn telemetry(
    config: &SimulationConfig,
    n_designs: usize,
    start: Instant,
    mode: &str,
) -> PipelineTelemetry {
    let duration = start.elapsed().as_secs_f64();
    let total_profiles = config.simulations * n_designs * config.subjects * config.periods;
    PipelineTelemetry {
        total_profiles,
        duration_ms: duration * 1000.0,
        throughput_profiles_per_sec: total_profiles as f64 / duration.max(1e-9),
        mode: mode.into(),
    }
}

/// Simulation, scalar-loop exposure with an inline trapezoid, TOST, and power aggregation.
pub fn run_inline_loop_pipeline(
    config: &SimulationConfig,
    designs: &[Vec<f64>],
    criteria: &BioequivalenceCriteria,
) -> Result<(BioequivalenceReport, PipelineTelemetry), MlError> {
    let start = Instant::now();
    let batch = simulate_batched_population_pk(config, designs)?;
    let report = evaluate_batched_bioequivalence(&batch, criteria)?;
    Ok((
        report,
        telemetry(config, designs.len(), start, "inline_scalar_loops"),
    ))
}

/// Deprecated name of [`run_inline_loop_pipeline`]; the pipeline never used the tensor engine.
#[deprecated(
    note = "this is a scalar loop, not a tensor-engine pipeline; use run_inline_loop_pipeline"
)]
pub fn run_tensor_resident_simulation_pipeline(
    config: &SimulationConfig,
    designs: &[Vec<f64>],
    criteria: &BioequivalenceCriteria,
) -> Result<(BioequivalenceReport, PipelineTelemetry), MlError> {
    run_inline_loop_pipeline(config, designs, criteria)
}

fn linear_policy() -> IntegrationPolicy {
    IntegrationPolicy {
        method: IntegrationMethod::Linear,
        bridge_missing: true,
        actual_time_required: true,
        aumc_linear_rule: opnca_policy::AumcLinearRule::default(),
        iv_bolus_c0: opnca_policy::IvBolusC0Policy::default(),
    }
}

fn batch_input(
    concentration: Array2<f64>,
    actual_time: Array2<f64>,
    ids: Vec<ProfileId>,
    dose: f64,
) -> BatchInput {
    let (n, t) = concentration.dim();
    BatchInput {
        concentration,
        actual_time,
        nominal_time: None,
        structural: Array2::from_elem((n, t), false),
        observed: Array2::from_elem((n, t), true),
        blq: Array2::from_elem((n, t), false),
        missing: Array2::from_elem((n, t), false),
        excluded: Array2::from_elem((n, t), false),
        lloq: None,
        layout: AxisLayout::DenseRectangular,
        metadata: BatchMetadata {
            profile_ids: ids,
            dose: Array2::from_elem((n, 1), dose),
            route: vec![Route::Extravascular; n],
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

fn profile_id(sim: usize, d: usize, subj: usize, p: usize) -> ProfileId {
    ProfileId(format!("s{sim}_d{d}_sub{subj}_p{p}"))
}

/// Simulation, then one tensor-engine call per design on a single `BatchInput` holding every
/// profile of that design (rows ordered simulation, subject, period).
pub fn run_whole_batch_engine_pipeline(
    config: &SimulationConfig,
    designs: &[Vec<f64>],
    criteria: &BioequivalenceCriteria,
) -> Result<(BioequivalenceReport, PipelineTelemetry), MlError> {
    let start = Instant::now();
    let batch = simulate_batched_population_pk(config, designs)?;
    let (n_sim, n_des, n_subj, n_per, _) = batch.concentration.dim();
    let engine = TensorEngine::new(NdarrayBackend);
    let policy = linear_policy();
    let mut auc = Array4::zeros((n_sim, n_des, n_subj, n_per));
    let mut cmax = Array4::zeros((n_sim, n_des, n_subj, n_per));

    for d in 0..n_des {
        let len = designs[d].len();
        let n = n_sim * n_subj * n_per;
        let mut conc = Array2::zeros((n, len));
        let mut ids = Vec::with_capacity(n);
        let mut row = 0;
        for sim in 0..n_sim {
            for subj in 0..n_subj {
                for p in 0..n_per {
                    conc.row_mut(row).assign(&batch.concentration.slice(s![
                        sim,
                        d,
                        subj,
                        p,
                        0..len
                    ]));
                    ids.push(profile_id(sim, d, subj, p));
                    row += 1;
                }
            }
        }
        let time = Array2::from_shape_fn((n, len), |(_, t)| batch.design_times[[d, t]]);
        let input = batch_input(conc, time, ids, config.base_params.dose);
        let exp = engine
            .compute_exposure_metrics(&input, &policy)
            .map_err(|e| MlError::Readout(e.to_string()))?;
        let mut row = 0;
        for sim in 0..n_sim {
            for subj in 0..n_subj {
                for p in 0..n_per {
                    auc[[sim, d, subj, p]] = exp.auc_last_linear[[row, 0]];
                    cmax[[sim, d, subj, p]] = exp.cmax[[row, 0]];
                    row += 1;
                }
            }
        }
    }

    let report = report_from_exposure(&auc, &cmax, criteria);
    Ok((
        report,
        telemetry(config, n_des, start, "whole_batch_engine_call_per_design"),
    ))
}

/// Simulation, then one `BatchInput` and one engine call per profile. The time is dominated by
/// building the input object for every profile: it measures that construction overhead, not a
/// difference between tensor and profile-wise execution.
pub fn run_profile_wise_unrolled_pipeline(
    config: &SimulationConfig,
    designs: &[Vec<f64>],
    criteria: &BioequivalenceCriteria,
) -> Result<(BioequivalenceReport, PipelineTelemetry), MlError> {
    let start = Instant::now();
    let batch = simulate_batched_population_pk(config, designs)?;
    let (n_sim, n_des, n_subj, n_per, _) = batch.concentration.dim();
    let engine = TensorEngine::new(NdarrayBackend);
    let policy = linear_policy();
    let mut auc = Array4::zeros((n_sim, n_des, n_subj, n_per));
    let mut cmax = Array4::zeros((n_sim, n_des, n_subj, n_per));

    for d in 0..n_des {
        let len = designs[d].len();
        let time_row = batch.design_times.slice(s![d, 0..len]).to_owned();
        for sim in 0..n_sim {
            for subj in 0..n_subj {
                for p in 0..n_per {
                    let conc_row = batch
                        .concentration
                        .slice(s![sim, d, subj, p, 0..len])
                        .to_owned()
                        .into_shape_with_order((1, len))
                        .unwrap();
                    let profile = batch_input(
                        conc_row,
                        time_row.clone().into_shape_with_order((1, len)).unwrap(),
                        vec![profile_id(sim, d, subj, p)],
                        config.base_params.dose,
                    );
                    let exp = engine
                        .compute_exposure_metrics(&profile, &policy)
                        .map_err(|e| MlError::Readout(e.to_string()))?;
                    auc[[sim, d, subj, p]] = exp.auc_last_linear[[0, 0]];
                    cmax[[sim, d, subj, p]] = exp.cmax[[0, 0]];
                }
            }
        }
    }

    let report = report_from_exposure(&auc, &cmax, criteria);
    Ok((
        report,
        telemetry(config, n_des, start, "per_profile_batchinput_construction"),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg(simulations: usize, subjects: usize, seed: u64) -> SimulationConfig {
        SimulationConfig {
            simulations,
            subjects,
            periods: 2,
            seed,
            ..Default::default()
        }
    }

    #[test]
    fn the_three_pipelines_agree_on_decisions_power_and_gmr() {
        let config = cfg(20, 12, 42);
        let designs = vec![
            vec![0.0, 1.0, 2.0, 4.0, 8.0, 24.0],
            vec![0.0, 2.0, 6.0, 24.0],
        ];
        let criteria = BioequivalenceCriteria::default();

        let (inline, t_inline) = run_inline_loop_pipeline(&config, &designs, &criteria).unwrap();
        let (whole, t_whole) =
            run_whole_batch_engine_pipeline(&config, &designs, &criteria).unwrap();
        let (unrolled, t_unrolled) =
            run_profile_wise_unrolled_pipeline(&config, &designs, &criteria).unwrap();

        for other in [&whole, &unrolled] {
            assert_eq!(inline.be_pass_joint, other.be_pass_joint);
            assert_eq!(inline.power_joint, other.power_joint);
            for d in 0..designs.len() {
                assert!((inline.mean_gmr_auc[d] - other.mean_gmr_auc[d]).abs() < 1e-10);
                assert!((inline.mean_gmr_cmax[d] - other.mean_gmr_cmax[d]).abs() < 1e-10);
            }
        }
        assert_eq!(t_inline.total_profiles, t_whole.total_profiles);
        assert_eq!(t_inline.total_profiles, t_unrolled.total_profiles);
    }

    #[test]
    fn deprecated_name_still_runs_the_inline_pipeline() {
        let config = cfg(5, 6, 7);
        let designs = vec![vec![0.0, 1.0, 4.0, 24.0]];
        let criteria = BioequivalenceCriteria::default();
        #[allow(deprecated)]
        let (old, t) =
            run_tensor_resident_simulation_pipeline(&config, &designs, &criteria).unwrap();
        let (new, _) = run_inline_loop_pipeline(&config, &designs, &criteria).unwrap();
        assert_eq!(old.be_pass_joint, new.be_pass_joint);
        assert_eq!(t.mode, "inline_scalar_loops");
    }
}
