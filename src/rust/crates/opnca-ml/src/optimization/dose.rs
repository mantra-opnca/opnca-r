//! Target-exposure dose titration optimization.
//!
//! Compares gradient-based Newton-Raphson titration against bisection search
//! for achieving target exposure.

use std::time::Instant;

use ndarray::Array1;
use serde::{Deserialize, Serialize};

use crate::differentiable::pk_sensitivity::{end_to_end_auc_sensitivity, OneCompParameters};
use crate::MlError;

/// Configuration for dose titration optimization.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DoseOptimizationConfig {
    pub max_iterations: usize,
    pub tolerance: f64,
    pub min_dose: f64,
    pub max_dose: f64,
}

impl Default for DoseOptimizationConfig {
    fn default() -> Self {
        Self {
            max_iterations: 30,
            tolerance: 1e-6,
            min_dose: 1.0,
            max_dose: 2000.0,
        }
    }
}

/// Dose optimization result summary.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DoseOptimizationResult {
    pub optimal_dose: f64,
    pub achieved_auc: f64,
    pub target_auc: f64,
    pub iterations: usize,
    pub duration_ms: f64,
    pub method: String,
}

/// Optimizes dose to match a target AUC using analytical gradient (Newton-Raphson).
pub fn optimize_dose_gradient(
    initial_dose: f64,
    target_auc: f64,
    times: &Array1<f64>,
    base_params: &OneCompParameters,
    config: &DoseOptimizationConfig,
) -> Result<DoseOptimizationResult, MlError> {
    let start = Instant::now();
    let mut current_dose = initial_dose.clamp(config.min_dose, config.max_dose);
    let mut iters = 0;
    let mut achieved_auc = 0.0;

    for iter in 1..=config.max_iterations {
        iters = iter;
        let mut p = base_params.clone();
        p.dose = current_dose;

        let (auc, d_auc) = end_to_end_auc_sensitivity(times, &p)?;
        achieved_auc = auc;

        let err = auc - target_auc;
        if err.abs() < config.tolerance {
            break;
        }

        let d_auc_d_dose = d_auc[0];
        if d_auc_d_dose.abs() < 1e-12 {
            break;
        }

        let step = err / d_auc_d_dose;
        current_dose = (current_dose - step).clamp(config.min_dose, config.max_dose);
    }

    let duration_ms = start.elapsed().as_secs_f64() * 1000.0;

    Ok(DoseOptimizationResult {
        optimal_dose: current_dose,
        achieved_auc,
        target_auc,
        iterations: iters,
        duration_ms,
        method: "newton_raphson_analytical_gradient".into(),
    })
}

/// Optimizes dose using bisection search.
pub fn optimize_dose_bisection(
    target_auc: f64,
    times: &Array1<f64>,
    base_params: &OneCompParameters,
    config: &DoseOptimizationConfig,
) -> Result<DoseOptimizationResult, MlError> {
    let start = Instant::now();
    let mut low = config.min_dose;
    let mut high = config.max_dose;
    let mut mid = (low + high) / 2.0;
    let mut achieved_auc = 0.0;
    let mut iters = 0;

    for iter in 1..=config.max_iterations {
        iters = iter;
        mid = (low + high) / 2.0;

        let mut p = base_params.clone();
        p.dose = mid;
        let (auc, _) = end_to_end_auc_sensitivity(times, &p)?;
        achieved_auc = auc;

        let err = auc - target_auc;
        if err.abs() < config.tolerance || (high - low) < config.tolerance {
            break;
        }

        if err < 0.0 {
            low = mid;
        } else {
            high = mid;
        }
    }

    let duration_ms = start.elapsed().as_secs_f64() * 1000.0;

    Ok(DoseOptimizationResult {
        optimal_dose: mid,
        achieved_auc,
        target_auc,
        iterations: iters,
        duration_ms,
        method: "bisection_search".into(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dose_optimization_converges_to_target_auc_on_both_methods() {
        let times = Array1::from_vec(vec![0.0, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0]);
        let base_params = OneCompParameters {
            dose: 100.0,
            clearance: 4.0,
            volume: 20.0,
            ka: Some(1.2),
            bioavailability: 1.0,
        };
        let target_auc = 50.0;
        let config = DoseOptimizationConfig::default();

        let grad_res =
            optimize_dose_gradient(50.0, target_auc, &times, &base_params, &config).unwrap();
        let bis_res = optimize_dose_bisection(target_auc, &times, &base_params, &config).unwrap();

        assert!((grad_res.achieved_auc - target_auc).abs() < 1e-4);
        assert!((bis_res.achieved_auc - target_auc).abs() < 1e-4);
        assert!((grad_res.optimal_dose - bis_res.optimal_dose).abs() < 1e-3);

        // Newton should converge in very few iterations
        assert!(grad_res.iterations <= 3);
    }
}
