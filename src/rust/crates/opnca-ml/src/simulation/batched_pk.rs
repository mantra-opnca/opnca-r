//! Batched 5D population PK simulation.
//!
//! Generates 5D tensor arrays `[simulations, designs, subjects, periods, times]`
//! with inter-individual variability (IIV), inter-occasion variability (IOV),
//! and residual unexplained variability (RUV).

use ndarray::{Array2, Array5};
use serde::{Deserialize, Serialize};

use crate::differentiable::pk_sensitivity::OneCompParameters;
use crate::MlError;

/// Population PK simulation configuration.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SimulationConfig {
    pub simulations: usize,
    pub subjects: usize,
    pub periods: usize,
    pub base_params: OneCompParameters,
    /// IIV standard deviations on log-scale for `[clearance, volume, ka]`.
    pub omega_log_sd: [f64; 3],
    /// IOV standard deviation on log-scale between periods.
    pub gamma_iov_sd: f64,
    /// Proportional residual error standard deviation.
    pub sigma_prop: f64,
    /// Additive residual error standard deviation.
    pub sigma_add: f64,
    /// Relative bioavailability of Test vs Reference formulation in period 1 vs 0.
    pub test_formulation_ratio: f64,
    pub seed: u64,
}

impl Default for SimulationConfig {
    fn default() -> Self {
        Self {
            simulations: 100,
            subjects: 24,
            periods: 2,
            base_params: OneCompParameters {
                dose: 100.0,
                clearance: 5.0,
                volume: 25.0,
                ka: Some(1.2),
                bioavailability: 1.0,
            },
            omega_log_sd: [0.25, 0.20, 0.30],
            gamma_iov_sd: 0.10,
            sigma_prop: 0.10,
            sigma_add: 0.05,
            test_formulation_ratio: 1.0, // True BE under null
            seed: 20_260_825,
        }
    }
}

/// Batched simulation result containing 5D concentration tensor and design times.
#[derive(Debug, Clone)]
pub struct SimulationBatch {
    /// 5D concentration tensor: `[simulations, designs, subjects, periods, times]`.
    pub concentration: Array5<f64>,
    /// Design sampling times: `[designs, max_times]`.
    pub design_times: Array2<f64>,
    /// True baseline parameter configuration.
    pub config: SimulationConfig,
}

/// Simulates a 5D concentration tensor across multiple candidate sampling designs.
pub fn simulate_batched_population_pk(
    config: &SimulationConfig,
    designs: &[Vec<f64>],
) -> Result<SimulationBatch, MlError> {
    if config.simulations == 0 || config.subjects == 0 || config.periods == 0 || designs.is_empty()
    {
        return Err(MlError::InvalidRequest(
            "simulations, subjects, periods, and designs must be non-empty".into(),
        ));
    }

    let n_sim = config.simulations;
    let n_des = designs.len();
    let n_subj = config.subjects;
    let n_per = config.periods;
    let max_times = designs.iter().map(Vec::len).max().unwrap_or(0);

    if max_times < 2 {
        return Err(MlError::InvalidRequest(
            "each sampling design must have at least 2 time points".into(),
        ));
    }

    let mut design_times = Array2::zeros((n_des, max_times));
    for (d, design) in designs.iter().enumerate() {
        for (t, &time) in design.iter().enumerate() {
            design_times[[d, t]] = time;
        }
    }

    let mut conc = Array5::zeros((n_sim, n_des, n_subj, n_per, max_times));
    let mut rng_state = config.seed;

    for s in 0..n_sim {
        for subj in 0..n_subj {
            // Subject IIV
            let eta_cl = next_gaussian(&mut rng_state) * config.omega_log_sd[0];
            let eta_v = next_gaussian(&mut rng_state) * config.omega_log_sd[1];
            let eta_ka = next_gaussian(&mut rng_state) * config.omega_log_sd[2];

            let cl_subj = config.base_params.clearance * eta_cl.exp();
            let v_subj = config.base_params.volume * eta_v.exp();
            let ka_subj = config.base_params.ka.map(|ka| ka * eta_ka.exp());

            for p in 0..n_per {
                // Period IOV & Formulation effect
                let iov = next_gaussian(&mut rng_state) * config.gamma_iov_sd;
                let cl_per = cl_subj * iov.exp();

                let f_per = if p == 1 {
                    config.base_params.bioavailability * config.test_formulation_ratio
                } else {
                    config.base_params.bioavailability
                };

                let subj_params = OneCompParameters {
                    dose: config.base_params.dose,
                    clearance: cl_per,
                    volume: v_subj,
                    ka: ka_subj,
                    bioavailability: f_per,
                };

                for d in 0..n_des {
                    let times_vec = &designs[d];
                    for (t_idx, &t) in times_vec.iter().enumerate() {
                        let c_true = evaluate_one_comp_at_time(t, &subj_params);
                        let eps_prop = next_gaussian(&mut rng_state) * config.sigma_prop;
                        let eps_add = next_gaussian(&mut rng_state) * config.sigma_add;

                        let c_obs = (c_true * (1.0 + eps_prop) + eps_add).max(0.0);
                        conc[[s, d, subj, p, t_idx]] = c_obs;
                    }
                }
            }
        }
    }

    Ok(SimulationBatch {
        concentration: conc,
        design_times,
        config: config.clone(),
    })
}

fn evaluate_one_comp_at_time(t: f64, params: &OneCompParameters) -> f64 {
    if t <= 0.0 {
        return 0.0;
    }
    let ke = params.clearance / params.volume;
    let d = params.dose;
    let f = params.bioavailability;
    let v = params.volume;

    match params.ka {
        None => (d * f / v) * (-ke * t).exp(),
        Some(ka) => {
            let diff = ka - ke;
            if diff.abs() < 1e-5 {
                (d * f * ka / v) * t * (-ka * t).exp()
            } else {
                let amp = d * f * ka / (v * diff);
                (amp * ((-ke * t).exp() - (-ka * t).exp())).max(0.0)
            }
        }
    }
}

/// Simple deterministic xorshift64* pseudo-random Gaussian generator for exact reproducibility.
fn next_gaussian(state: &mut u64) -> f64 {
    // Generate two uniform random numbers via xorshift
    let u1 = next_uniform(state);
    let u2 = next_uniform(state);
    // Box-Muller transform
    let r = (-2.0 * u1.max(1e-15).ln()).sqrt();
    let theta = 2.0 * std::f64::consts::PI * u2;
    r * theta.cos()
}

fn next_uniform(state: &mut u64) -> f64 {
    *state ^= *state >> 12;
    *state ^= *state << 25;
    *state ^= *state >> 27;
    let val = state.wrapping_mul(0x2545F4914F6CDD1D);
    (val as f64) / (u64::MAX as f64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn simulate_batched_population_pk_produces_consistent_5d_tensor() {
        let config = SimulationConfig {
            simulations: 10,
            subjects: 12,
            periods: 2,
            ..Default::default()
        };
        let designs = vec![
            vec![0.0, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0],
            vec![0.0, 2.0, 6.0, 24.0],
        ];

        let batch = simulate_batched_population_pk(&config, &designs).unwrap();
        assert_eq!(batch.concentration.dim(), (10, 2, 12, 2, 7));
        assert_eq!(batch.design_times.dim(), (2, 7));

        for s in 0..10 {
            for d in 0..2 {
                for subj in 0..12 {
                    for p in 0..2 {
                        assert!(batch.concentration[[s, d, subj, p, 0]] >= 0.0);
                        assert!(batch.concentration[[s, d, subj, p, 1]] >= 0.0);
                    }
                }
            }
        }
    }
}
