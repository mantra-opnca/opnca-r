//! Batched Two One-Sided Tests (TOST) and Bioequivalence (BE) decision engine.
//!
//! Evaluates bioequivalence acceptance across a `[simulation, design, subject, period]` array of
//! exposures. The exposure kernel here (`compute_batched_exposure`) is a scalar loop over the
//! array, not a call to the tensor engine; the aggregation (`report_from_exposure`) is shared by
//! every pipeline in `resident_pipeline`, so that pipelines differ only in how exposures are made.

use ndarray::{Array1, Array2, Array4};
use serde::{Deserialize, Serialize};

use super::batched_pk::SimulationBatch;
use crate::MlError;

/// Bioequivalence regulatory decision limits and significance level.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct BioequivalenceCriteria {
    /// Lower equivalence limit for geometric mean ratio (default 0.80).
    pub lower_limit: f64,
    /// Upper equivalence limit for geometric mean ratio (default 1.25).
    pub upper_limit: f64,
    /// Alpha level for two one-sided tests (default 0.05 for 90% confidence interval).
    pub alpha: f64,
}

impl Default for BioequivalenceCriteria {
    fn default() -> Self {
        Self {
            lower_limit: 0.80,
            upper_limit: 1.25,
            alpha: 0.05,
        }
    }
}

/// Power and decision summary across candidate sampling designs.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct BioequivalenceReport {
    /// Empirical power for AUC bioequivalence per design: `[designs]`.
    pub power_auc: Array1<f64>,
    /// Empirical power for Cmax bioequivalence per design: `[designs]`.
    pub power_cmax: Array1<f64>,
    /// Empirical power for joint (AUC and Cmax) bioequivalence per design: `[designs]`.
    pub power_joint: Array1<f64>,
    /// Mean Geometric Mean Ratio (GMR) for AUC across simulations: `[designs]`.
    pub mean_gmr_auc: Array1<f64>,
    /// Mean Geometric Mean Ratio (GMR) for Cmax across simulations: `[designs]`.
    pub mean_gmr_cmax: Array1<f64>,
    /// Individual simulation pass/fail decisions: `[simulations, designs]`.
    pub be_pass_joint: Array2<bool>,
}

/// Evaluates linear AUC and Cmax from a 5D simulation batch with scalar loops over the array
/// (inline trapezoid; no missing-value or policy handling, no call to the tensor engine).
///
/// Returns `(auc, cmax)` tensors of shape `[simulations, designs, subjects, periods]`.
pub fn compute_batched_exposure(
    batch: &SimulationBatch,
) -> Result<(Array4<f64>, Array4<f64>), MlError> {
    let (n_sim, n_des, n_subj, n_per, max_times) = batch.concentration.dim();
    let mut auc = Array4::zeros((n_sim, n_des, n_subj, n_per));
    let mut cmax = Array4::zeros((n_sim, n_des, n_subj, n_per));

    for d in 0..n_des {
        for s in 0..n_sim {
            for subj in 0..n_subj {
                for p in 0..n_per {
                    let mut sum_auc = 0.0;
                    let mut max_c = 0.0f64;

                    for t in 0..max_times {
                        let c = batch.concentration[[s, d, subj, p, t]];
                        max_c = max_c.max(c);

                        if t > 0 {
                            let t_prev = batch.design_times[[d, t - 1]];
                            let t_curr = batch.design_times[[d, t]];
                            if t_curr > t_prev {
                                let c_prev = batch.concentration[[s, d, subj, p, t - 1]];
                                sum_auc += 0.5 * (t_curr - t_prev) * (c_prev + c);
                            }
                        }
                    }

                    auc[[s, d, subj, p]] = sum_auc;
                    cmax[[s, d, subj, p]] = max_c;
                }
            }
        }
    }

    Ok((auc, cmax))
}

/// Evaluates Two One-Sided Tests (TOST) bioequivalence power across all designs in batch.
pub fn evaluate_batched_bioequivalence(
    batch: &SimulationBatch,
    criteria: &BioequivalenceCriteria,
) -> Result<BioequivalenceReport, MlError> {
    if batch.concentration.dim().3 < 2 {
        return Err(MlError::InvalidRequest(
            "bioequivalence evaluation requires at least 2 periods (Reference and Test)".into(),
        ));
    }

    let (auc, cmax) = compute_batched_exposure(batch)?;
    Ok(report_from_exposure(&auc, &cmax, criteria))
}

/// TOST decisions and power aggregation from exposures `[simulations, designs, subjects, periods]`
/// (period 0 reference, period 1 test).
pub(crate) fn report_from_exposure(
    auc: &Array4<f64>,
    cmax: &Array4<f64>,
    criteria: &BioequivalenceCriteria,
) -> BioequivalenceReport {
    let (n_sim, n_des, n_subj, _) = auc.dim();

    let mut pass_auc = Array2::from_elem((n_sim, n_des), false);
    let mut pass_cmax = Array2::from_elem((n_sim, n_des), false);
    let mut pass_joint = Array2::from_elem((n_sim, n_des), false);

    let mut gmr_auc = Array2::zeros((n_sim, n_des));
    let mut gmr_cmax = Array2::zeros((n_sim, n_des));

    let t_crit = student_t_critical_value(n_subj - 1, criteria.alpha);
    let log_lower = criteria.lower_limit.ln();
    let log_upper = criteria.upper_limit.ln();

    for d in 0..n_des {
        for s in 0..n_sim {
            // AUC TOST
            let (is_be_auc, gmr_a) =
                evaluate_tost_single(auc, s, d, n_subj, t_crit, log_lower, log_upper);
            pass_auc[[s, d]] = is_be_auc;
            gmr_auc[[s, d]] = gmr_a;

            // Cmax TOST
            let (is_be_cmax, gmr_c) =
                evaluate_tost_single(cmax, s, d, n_subj, t_crit, log_lower, log_upper);
            pass_cmax[[s, d]] = is_be_cmax;
            gmr_cmax[[s, d]] = gmr_c;

            pass_joint[[s, d]] = is_be_auc && is_be_cmax;
        }
    }

    // Power aggregation across simulations
    let mut power_auc = Array1::zeros(n_des);
    let mut power_cmax = Array1::zeros(n_des);
    let mut power_joint = Array1::zeros(n_des);
    let mut mean_gmr_auc = Array1::zeros(n_des);
    let mut mean_gmr_cmax = Array1::zeros(n_des);

    for d in 0..n_des {
        let count_auc = (0..n_sim).filter(|&s| pass_auc[[s, d]]).count();
        let count_cmax = (0..n_sim).filter(|&s| pass_cmax[[s, d]]).count();
        let count_joint = (0..n_sim).filter(|&s| pass_joint[[s, d]]).count();

        power_auc[d] = count_auc as f64 / n_sim as f64;
        power_cmax[d] = count_cmax as f64 / n_sim as f64;
        power_joint[d] = count_joint as f64 / n_sim as f64;

        mean_gmr_auc[d] = (0..n_sim).map(|s| gmr_auc[[s, d]]).sum::<f64>() / n_sim as f64;
        mean_gmr_cmax[d] = (0..n_sim).map(|s| gmr_cmax[[s, d]]).sum::<f64>() / n_sim as f64;
    }

    BioequivalenceReport {
        power_auc,
        power_cmax,
        power_joint,
        mean_gmr_auc,
        mean_gmr_cmax,
        be_pass_joint: pass_joint,
    }
}

pub(crate) fn evaluate_tost_single(
    tensor: &Array4<f64>,
    s: usize,
    d: usize,
    n_subj: usize,
    t_crit: f64,
    log_lower: f64,
    log_upper: f64,
) -> (bool, f64) {
    let mut diffs = Vec::with_capacity(n_subj);
    for subj in 0..n_subj {
        let ref_val = tensor[[s, d, subj, 0]].max(1e-12);
        let test_val = tensor[[s, d, subj, 1]].max(1e-12);
        diffs.push(test_val.ln() - ref_val.ln());
    }

    let mean_diff = diffs.iter().sum::<f64>() / n_subj as f64;
    let var_diff = if n_subj > 1 {
        diffs.iter().map(|&x| (x - mean_diff).powi(2)).sum::<f64>() / (n_subj - 1) as f64
    } else {
        0.0
    };

    let se = (var_diff / n_subj as f64).sqrt();
    let ci_lower = mean_diff - t_crit * se;
    let ci_upper = mean_diff + t_crit * se;

    let is_be = ci_lower >= log_lower && ci_upper <= log_upper;
    (is_be, mean_diff.exp())
}

/// Computes Student-t critical value for degrees of freedom `df` and one-tailed alpha `alpha`.
pub fn student_t_critical_value(df: usize, alpha: f64) -> f64 {
    if df == 0 {
        return 1.96;
    }
    if (alpha - 0.05).abs() < 1e-4 {
        match df {
            1 => 6.3138,
            2 => 2.9200,
            3 => 2.3534,
            4 => 2.1318,
            5 => 2.0150,
            6 => 1.9432,
            7 => 1.8946,
            8 => 1.8595,
            9 => 1.8331,
            10 => 1.8125,
            11 => 1.7959,
            12 => 1.7823,
            15 => 1.7531,
            20 => 1.7247,
            23 => 1.7139,
            24 => 1.7109,
            30 => 1.6973,
            40 => 1.6839,
            50 => 1.6759,
            100 => 1.6602,
            _ => {
                let z: f64 = 1.644853;
                let d = df as f64;
                z + (z.powi(3) + z) / (4.0 * d)
            }
        }
    } else {
        1.644853
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simulation::batched_pk::SimulationConfig;

    #[test]
    fn evaluate_batched_bioequivalence_recovers_high_power_for_true_be() {
        let config = SimulationConfig {
            simulations: 50,
            subjects: 24,
            periods: 2,
            test_formulation_ratio: 1.0,
            sigma_prop: 0.05,
            gamma_iov_sd: 0.05,
            ..Default::default()
        };
        let designs = vec![vec![0.0, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0]];

        let batch =
            crate::simulation::batched_pk::simulate_batched_population_pk(&config, &designs)
                .unwrap();
        let report =
            evaluate_batched_bioequivalence(&batch, &BioequivalenceCriteria::default()).unwrap();

        assert_eq!(report.power_joint.len(), 1);
        assert!(
            report.power_joint[0] >= 0.80,
            "True BE power was {}",
            report.power_joint[0]
        );
        assert!((report.mean_gmr_auc[0] - 1.0).abs() < 0.05);
    }
}
