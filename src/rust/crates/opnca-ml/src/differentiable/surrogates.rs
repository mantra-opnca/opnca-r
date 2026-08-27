//! Smooth surrogate objectives for non-smooth NCA operations.
//!
//! # Safety & Clinical NCA Invariant
//! Discrete operations ($T_{\text{max}}$, $C_{\text{max}}$, BLQ thresholding) are non-smooth.
//! Smooth approximations provided in this module are explicitly typed as [`SurrogateEvaluation`]
//! and can NEVER be emitted as clinical NCA outputs or converted to `MetricResult`.

use ndarray::Array2;
use serde::{Deserialize, Serialize};

use crate::MlError;

/// Declared smooth surrogate metric types.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
#[serde(tag = "surrogate_type", rename_all = "snake_case")]
pub enum SurrogateMetric {
    /// Soft maximum concentration via LogSumExp: $\tau \ln \sum \exp(C_i / \tau)$.
    SoftCmax { temperature: f64 },
    /// Soft time of maximum concentration: $\sum t_i \text{softmax}(C / \tau)_i$.
    SoftTmax { temperature: f64 },
    /// Smooth sigmoidal BLQ detection gate: $\sigma((C - \text{LLOQ}) / \tau)$.
    SoftBlqGate { temperature: f64, lloq: f64 },
}

/// Evaluated surrogate objective value and its analytical gradients.
///
/// This type is explicitly separate from clinical NCA metric records.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SurrogateEvaluation {
    pub metric: SurrogateMetric,
    /// Computed surrogate values: `[profiles, 1]` or `[profiles, times]`.
    pub value: Array2<f64>,
    /// Gradients with respect to concentration: `[profiles, times]`.
    pub wrt_concentration: Array2<f64>,
    /// Gradients with respect to time (if applicable): `[profiles, times]`.
    pub wrt_time: Option<Array2<f64>>,
    /// Explicit surrogate tag.
    pub is_surrogate_objective: bool,
}

/// Computes Soft-Cmax and its exact analytical gradient with temperature scaling.
pub fn evaluate_soft_cmax(
    concentration: &Array2<f64>,
    temperature: f64,
) -> Result<SurrogateEvaluation, MlError> {
    if !temperature.is_finite() || temperature <= 0.0 {
        return Err(MlError::InvalidRequest(
            "temperature must be strictly positive".into(),
        ));
    }
    let (profiles, times) = concentration.dim();
    let mut values = Array2::zeros((profiles, 1));
    let mut wrt_c = Array2::zeros((profiles, times));

    for profile in 0..profiles {
        let max_c = concentration
            .row(profile)
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);

        let mut sum_exp = 0.0;
        for t in 0..times {
            let exp_val = ((concentration[[profile, t]] - max_c) / temperature).exp();
            sum_exp += exp_val;
        }

        let lse = max_c + temperature * sum_exp.ln();
        values[[profile, 0]] = lse;

        for t in 0..times {
            let prob = ((concentration[[profile, t]] - max_c) / temperature).exp() / sum_exp;
            wrt_c[[profile, t]] = prob;
        }
    }

    Ok(SurrogateEvaluation {
        metric: SurrogateMetric::SoftCmax { temperature },
        value: values,
        wrt_concentration: wrt_c,
        wrt_time: None,
        is_surrogate_objective: true,
    })
}

/// Computes Soft-Tmax and its exact analytical gradients w.r.t concentration and time.
pub fn evaluate_soft_tmax(
    actual_time: &Array2<f64>,
    concentration: &Array2<f64>,
    temperature: f64,
) -> Result<SurrogateEvaluation, MlError> {
    if actual_time.dim() != concentration.dim() {
        return Err(MlError::InvalidRequest(
            "time and concentration dimensions must match".into(),
        ));
    }
    if !temperature.is_finite() || temperature <= 0.0 {
        return Err(MlError::InvalidRequest(
            "temperature must be strictly positive".into(),
        ));
    }

    let (profiles, times) = concentration.dim();
    let mut values = Array2::zeros((profiles, 1));
    let mut wrt_c = Array2::zeros((profiles, times));
    let mut wrt_t = Array2::zeros((profiles, times));

    for profile in 0..profiles {
        let max_c = concentration
            .row(profile)
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);

        let mut sum_exp = 0.0;
        let mut probs = vec![0.0; times];
        for t in 0..times {
            let exp_val = ((concentration[[profile, t]] - max_c) / temperature).exp();
            probs[t] = exp_val;
            sum_exp += exp_val;
        }

        for prob in &mut probs {
            *prob /= sum_exp;
        }

        let mut soft_tmax = 0.0;
        for t in 0..times {
            soft_tmax += actual_time[[profile, t]] * probs[t];
            wrt_t[[profile, t]] = probs[t];
        }
        values[[profile, 0]] = soft_tmax;

        for t in 0..times {
            // d(SoftTmax)/dc_t = (1 / tau) * prob_t * (time_t - SoftTmax)
            wrt_c[[profile, t]] =
                (probs[t] / temperature) * (actual_time[[profile, t]] - soft_tmax);
        }
    }

    Ok(SurrogateEvaluation {
        metric: SurrogateMetric::SoftTmax { temperature },
        value: values,
        wrt_concentration: wrt_c,
        wrt_time: Some(wrt_t),
        is_surrogate_objective: true,
    })
}

/// Computes smooth sigmoidal BLQ detection gate: $\sigma((C - \text{LLOQ}) / \tau)$.
pub fn evaluate_soft_blq_gate(
    concentration: &Array2<f64>,
    lloq: f64,
    temperature: f64,
) -> Result<SurrogateEvaluation, MlError> {
    if !temperature.is_finite() || temperature <= 0.0 {
        return Err(MlError::InvalidRequest(
            "temperature must be strictly positive".into(),
        ));
    }
    let (profiles, times) = concentration.dim();
    let mut values = Array2::zeros((profiles, times));
    let mut wrt_c = Array2::zeros((profiles, times));

    for profile in 0..profiles {
        for t in 0..times {
            let z = (concentration[[profile, t]] - lloq) / temperature;
            let gate = if z >= 0.0 {
                1.0 / (1.0 + (-z).exp())
            } else {
                let ez = z.exp();
                ez / (1.0 + ez)
            };
            values[[profile, t]] = gate;
            // d(gate)/dc = (1 / tau) * gate * (1 - gate)
            wrt_c[[profile, t]] = (gate * (1.0 - gate)) / temperature;
        }
    }

    Ok(SurrogateEvaluation {
        metric: SurrogateMetric::SoftBlqGate { temperature, lloq },
        value: values,
        wrt_concentration: wrt_c,
        wrt_time: None,
        is_surrogate_objective: true,
    })
}

#[cfg(test)]
mod tests {
    use ndarray::array;

    use super::*;

    #[test]
    fn soft_cmax_converges_to_exact_cmax_and_matches_finite_differences() {
        let c = array![[2.0, 8.5, 4.0, 1.2]];
        let tau = 0.2;

        let eval = evaluate_soft_cmax(&c, tau).unwrap();
        assert!((eval.value[[0, 0]] - 8.5).abs() < 0.1);

        let h = 1e-6;
        for i in 0..4 {
            let mut c_plus = c.clone();
            let mut c_minus = c.clone();
            c_plus[[0, i]] += h;
            c_minus[[0, i]] -= h;

            let val_plus = evaluate_soft_cmax(&c_plus, tau).unwrap().value[[0, 0]];
            let val_minus = evaluate_soft_cmax(&c_minus, tau).unwrap().value[[0, 0]];
            let fd = (val_plus - val_minus) / (2.0 * h);

            let analytical = eval.wrt_concentration[[0, i]];
            assert!(
                (analytical - fd).abs() < 1e-6,
                "SoftCmax d/dc[{i}] analytical={analytical}, fd={fd}"
            );
        }
    }

    #[test]
    fn soft_tmax_matches_finite_differences() {
        let t = array![[0.0, 1.0, 2.0, 4.0]];
        let c = array![[1.0, 9.0, 6.0, 2.0]];
        let tau = 0.5;

        let eval = evaluate_soft_tmax(&t, &c, tau).unwrap();
        let h = 1e-6;

        // Check d/dc
        for i in 0..4 {
            let mut c_plus = c.clone();
            let mut c_minus = c.clone();
            c_plus[[0, i]] += h;
            c_minus[[0, i]] -= h;

            let val_plus = evaluate_soft_tmax(&t, &c_plus, tau).unwrap().value[[0, 0]];
            let val_minus = evaluate_soft_tmax(&t, &c_minus, tau).unwrap().value[[0, 0]];
            let fd = (val_plus - val_minus) / (2.0 * h);

            let analytical = eval.wrt_concentration[[0, i]];
            assert!(
                (analytical - fd).abs() < 1e-6,
                "SoftTmax d/dc[{i}] analytical={analytical}, fd={fd}"
            );
        }

        // Check d/dt
        for i in 0..4 {
            let mut t_plus = t.clone();
            let mut t_minus = t.clone();
            t_plus[[0, i]] += h;
            t_minus[[0, i]] -= h;

            let val_plus = evaluate_soft_tmax(&t_plus, &c, tau).unwrap().value[[0, 0]];
            let val_minus = evaluate_soft_tmax(&t_minus, &c, tau).unwrap().value[[0, 0]];
            let fd = (val_plus - val_minus) / (2.0 * h);

            let analytical = eval.wrt_time.as_ref().unwrap()[[0, i]];
            assert!(
                (analytical - fd).abs() < 1e-6,
                "SoftTmax d/dt[{i}] analytical={analytical}, fd={fd}"
            );
        }
    }

    #[test]
    fn soft_blq_gate_matches_finite_differences() {
        let c = array![[0.05, 0.1, 0.2, 0.5]];
        let lloq = 0.1;
        let tau = 0.05;

        let eval = evaluate_soft_blq_gate(&c, lloq, tau).unwrap();
        let h = 1e-6;

        for i in 0..4 {
            let mut c_plus = c.clone();
            let mut c_minus = c.clone();
            c_plus[[0, i]] += h;
            c_minus[[0, i]] -= h;

            let val_plus = evaluate_soft_blq_gate(&c_plus, lloq, tau).unwrap().value[[0, i]];
            let val_minus = evaluate_soft_blq_gate(&c_minus, lloq, tau).unwrap().value[[0, i]];
            let fd = (val_plus - val_minus) / (2.0 * h);

            let analytical = eval.wrt_concentration[[0, i]];
            assert!(
                (analytical - fd).abs() < 1e-6,
                "SoftBlq d/dc[{i}] analytical={analytical}, fd={fd}"
            );
        }
    }
}
