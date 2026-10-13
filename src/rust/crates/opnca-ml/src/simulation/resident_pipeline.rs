//! Pipeline comparison: Tensor-Resident execution vs. Profile-Wise unrolled baseline.
//!
//! Demonstrates the speedup and memory efficiency of keeping high-dimensional
//! simulation dimensions as tensor axes rather than looping over profile objects.

use std::time::Instant;

use ndarray::{array, Array2};
use opnca_backend_ndarray::NdarrayBackend;
use opnca_policy::{IntegrationMethod, IntegrationPolicy};
use opnca_tensor_engine::TensorEngine;
use opnca_types::{AxisLayout, BatchInput, BatchMetadata, ProfileId, Route, UnitSpecification};
use serde::{Deserialize, Serialize};

use super::batched_pk::{simulate_batched_population_pk, SimulationConfig};
use super::bioequivalence::{
    evaluate_batched_bioequivalence, student_t_critical_value, BioequivalenceCriteria,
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

/// Runs the complete tensor-resident simulation $\to$ exposure $\to$ TOST $\to$ power pipeline.
pub fn run_tensor_resident_simulation_pipeline(
    config: &SimulationConfig,
    designs: &[Vec<f64>],
    criteria: &BioequivalenceCriteria,
) -> Result<(BioequivalenceReport, PipelineTelemetry), MlError> {
    let start = Instant::now();
    let batch = simulate_batched_population_pk(config, designs)?;
    let report = evaluate_batched_bioequivalence(&batch, criteria)?;
    let duration = start.elapsed().as_secs_f64();

    let total_profiles = config.simulations * designs.len() * config.subjects * config.periods;
    let telemetry = PipelineTelemetry {
        total_profiles,
        duration_ms: duration * 1000.0,
        throughput_profiles_per_sec: total_profiles as f64 / duration.max(1e-9),
        mode: "tensor_resident_whole_batch".into(),
    };

    Ok((report, telemetry))
}

/// Runs the unrolled profile-wise baseline, materializing individual `BatchInput` objects.
pub fn run_profile_wise_unrolled_pipeline(
    config: &SimulationConfig,
    designs: &[Vec<f64>],
    criteria: &BioequivalenceCriteria,
) -> Result<(BioequivalenceReport, PipelineTelemetry), MlError> {
    let start = Instant::now();
    let batch = simulate_batched_population_pk(config, designs)?;

    let (n_sim, n_des, n_subj, n_per, _max_times) = batch.concentration.dim();
    let engine = TensorEngine::new(NdarrayBackend);
    let policy = IntegrationPolicy {
        method: IntegrationMethod::Linear,
        bridge_missing: true,
        actual_time_required: true,
        aumc_linear_rule: opnca_policy::AumcLinearRule::default(),
        iv_bolus_c0: opnca_policy::IvBolusC0Policy::default(),
    };

    // Arrays to collect results
    let mut auc = ndarray::Array4::zeros((n_sim, n_des, n_subj, n_per));
    let mut cmax = ndarray::Array4::zeros((n_sim, n_des, n_subj, n_per));

    for d in 0..n_des {
        let times_len = designs[d].len();
        let time_row = batch
            .design_times
            .slice(ndarray::s![d, 0..times_len])
            .to_owned()
            .into_shape_with_order((1, times_len))
            .unwrap();

        for s in 0..n_sim {
            for subj in 0..n_subj {
                for p in 0..n_per {
                    let conc_row = batch
                        .concentration
                        .slice(ndarray::s![s, d, subj, p, 0..times_len])
                        .to_owned()
                        .into_shape_with_order((1, times_len))
                        .unwrap();

                    // Materialize individual BatchInput profile
                    let profile_batch = BatchInput {
                        concentration: conc_row,
                        actual_time: time_row.clone(),
                        nominal_time: None,
                        structural: Array2::from_elem((1, times_len), false),
                        observed: Array2::from_elem((1, times_len), true),
                        blq: Array2::from_elem((1, times_len), false),
                        missing: Array2::from_elem((1, times_len), false),
                        excluded: Array2::from_elem((1, times_len), false),
                        lloq: None,
                        layout: AxisLayout::DenseRectangular,
                        metadata: BatchMetadata {
                            profile_ids: vec![ProfileId(format!("s{s}_d{d}_sub{subj}_p{p}"))],
                            dose: array![[config.base_params.dose]],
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
                    };

                    let exp = engine
                        .compute_exposure_metrics(&profile_batch, &policy)
                        .map_err(|e| MlError::Readout(e.to_string()))?;

                    auc[[s, d, subj, p]] = exp.auc_last_linear[[0, 0]];
                    cmax[[s, d, subj, p]] = exp.cmax[[0, 0]];
                }
            }
        }
    }

    // TOST evaluation
    let t_crit = student_t_critical_value(n_subj - 1, criteria.alpha);
    let log_lower = criteria.lower_limit.ln();
    let log_upper = criteria.upper_limit.ln();

    let mut pass_auc = Array2::from_elem((n_sim, n_des), false);
    let mut pass_cmax = Array2::from_elem((n_sim, n_des), false);
    let mut pass_joint = Array2::from_elem((n_sim, n_des), false);
    let mut gmr_auc = Array2::zeros((n_sim, n_des));
    let mut gmr_cmax = Array2::zeros((n_sim, n_des));

    for d in 0..n_des {
        for s in 0..n_sim {
            let (is_be_auc, gmr_a) = super::bioequivalence::evaluate_tost_single(
                &auc, s, d, n_subj, t_crit, log_lower, log_upper,
            );
            pass_auc[[s, d]] = is_be_auc;
            gmr_auc[[s, d]] = gmr_a;

            let (is_be_cmax, gmr_c) = super::bioequivalence::evaluate_tost_single(
                &cmax, s, d, n_subj, t_crit, log_lower, log_upper,
            );
            pass_cmax[[s, d]] = is_be_cmax;
            gmr_cmax[[s, d]] = gmr_c;

            pass_joint[[s, d]] = is_be_auc && is_be_cmax;
        }
    }

    let mut power_auc = ndarray::Array1::zeros(n_des);
    let mut power_cmax = ndarray::Array1::zeros(n_des);
    let mut power_joint = ndarray::Array1::zeros(n_des);
    let mut mean_gmr_auc = ndarray::Array1::zeros(n_des);
    let mut mean_gmr_cmax = ndarray::Array1::zeros(n_des);

    for d in 0..n_des {
        power_auc[d] = (0..n_sim).filter(|&s| pass_auc[[s, d]]).count() as f64 / n_sim as f64;
        power_cmax[d] = (0..n_sim).filter(|&s| pass_cmax[[s, d]]).count() as f64 / n_sim as f64;
        power_joint[d] = (0..n_sim).filter(|&s| pass_joint[[s, d]]).count() as f64 / n_sim as f64;
        mean_gmr_auc[d] = (0..n_sim).map(|s| gmr_auc[[s, d]]).sum::<f64>() / n_sim as f64;
        mean_gmr_cmax[d] = (0..n_sim).map(|s| gmr_cmax[[s, d]]).sum::<f64>() / n_sim as f64;
    }

    let duration = start.elapsed().as_secs_f64();
    let total_profiles = n_sim * n_des * n_subj * n_per;
    let telemetry = PipelineTelemetry {
        total_profiles,
        duration_ms: duration * 1000.0,
        throughput_profiles_per_sec: total_profiles as f64 / duration.max(1e-9),
        mode: "profile_wise_unrolled_baseline".into(),
    };

    Ok((
        BioequivalenceReport {
            power_auc,
            power_cmax,
            power_joint,
            mean_gmr_auc,
            mean_gmr_cmax,
            be_pass_joint: pass_joint,
        },
        telemetry,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resident_and_unrolled_pipelines_agree_exactly_on_power_and_gmr() {
        let config = SimulationConfig {
            simulations: 20,
            subjects: 12,
            periods: 2,
            seed: 42,
            ..Default::default()
        };
        let designs = vec![
            vec![0.0, 1.0, 2.0, 4.0, 8.0, 24.0],
            vec![0.0, 2.0, 6.0, 24.0],
        ];
        let criteria = BioequivalenceCriteria::default();

        let (res_report, res_telem) =
            run_tensor_resident_simulation_pipeline(&config, &designs, &criteria).unwrap();
        let (unroll_report, unroll_telem) =
            run_profile_wise_unrolled_pipeline(&config, &designs, &criteria).unwrap();

        assert_eq!(res_report.power_joint, unroll_report.power_joint);
        assert_eq!(res_report.be_pass_joint, unroll_report.be_pass_joint);
        for d in 0..designs.len() {
            assert!((res_report.mean_gmr_auc[d] - unroll_report.mean_gmr_auc[d]).abs() < 1e-10);
            assert!((res_report.mean_gmr_cmax[d] - unroll_report.mean_gmr_cmax[d]).abs() < 1e-10);
        }

        assert_eq!(res_telem.total_profiles, unroll_telem.total_profiles);
    }
}
