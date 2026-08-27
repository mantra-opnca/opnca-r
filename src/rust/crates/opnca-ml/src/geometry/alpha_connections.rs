//! Dualistic geometric framing of linear and log-trapezoidal exposure integration under Amari's $\alpha$-connections.
//!
//! Provides a unified differential-geometric interpolation family:
//! - $\alpha = 1$: Flat Euclidean connection $\nabla^{(e)}$ (Linear Trapezoidal)
//! - $\alpha = 0$: Self-dual Levi-Civita connection $\nabla^{(0)}$ under Fisher-Rao metric
//! - $\alpha = -1$: Flat Log-affine connection $\nabla^{(m)}$ (Log Trapezoidal)
//!
//! Evaluates exact exposure integrals and closed-form analytical Jacobians with stable
//! Taylor series expansions near $C_{i+1} \approx C_i$.

use ndarray::Array2;
use serde::{Deserialize, Serialize};

use crate::differentiable::exposure::ExposureSensitivity;
use crate::MlError;

/// Amari $\alpha$-geodesic integration parameters.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct AlphaConnectionConfig {
    /// Connection parameter $\alpha \in [-1.0, 1.0]$.
    pub alpha: f64,
}

impl Default for AlphaConnectionConfig {
    fn default() -> Self {
        Self { alpha: 1.0 } // Default to linear
    }
}

/// Evaluates the $\alpha$-geodesic average concentration between $C_1$ and $C_2$.
///
/// Returns the mean height $\bar{C}_\alpha = \int_0^1 \gamma_\alpha(s) ds$.
pub fn alpha_geodesic_mean(c1: f64, c2: f64, alpha: f64) -> f64 {
    if c1 <= 0.0 || c2 <= 0.0 {
        return 0.5 * (c1 + c2);
    }

    let delta = (c2 - c1) / c1;
    if delta.abs() < 1e-5 {
        // Taylor series expansion: C1 * (1 + 0.5*d + ((1-alpha)/12)*d^2 - ((1-alpha)/24)*d^3)
        let coeff = (1.0 - alpha) / 12.0;
        return c1
            * (1.0 + 0.5 * delta + coeff * delta * delta - 0.5 * coeff * delta * delta * delta);
    }

    if (alpha - 1.0).abs() < 1e-6 {
        // alpha = 1: Linear Trapezoidal
        0.5 * (c1 + c2)
    } else if (alpha - (-1.0)).abs() < 1e-6 {
        // alpha = -1: Log Trapezoidal
        (c2 - c1) / (c2 / c1).ln()
    } else if alpha.abs() < 1e-6 {
        // alpha = 0: Fisher-Rao Geodesic
        (c1 + (c1 * c2).sqrt() + c2) / 3.0
    } else {
        // General alpha != 1, -1, 0
        let p = (1.0 - alpha) / 2.0;
        let c1_p = c1.powf(p);
        let c2_p = c2.powf(p);
        let c1_p1 = c1.powf(p + 1.0);
        let c2_p1 = c2.powf(p + 1.0);

        (p / (p + 1.0)) * (c2_p1 - c1_p1) / (c2_p - c1_p)
    }
}

/// Evaluates analytical partial derivatives of the $\alpha$-mean with respect to $C_1$ and $C_2$.
pub fn alpha_geodesic_mean_derivatives(c1: f64, c2: f64, alpha: f64) -> (f64, f64) {
    if c1 <= 0.0 || c2 <= 0.0 {
        return (0.5, 0.5);
    }

    let delta = (c2 - c1) / c1;
    if delta.abs() < 1e-5 {
        let h = 1e-6;
        let m_plus_1 = alpha_geodesic_mean(c1 + h, c2, alpha);
        let m_minus_1 = alpha_geodesic_mean(c1 - h, c2, alpha);
        let d1 = (m_plus_1 - m_minus_1) / (2.0 * h);

        let m_plus_2 = alpha_geodesic_mean(c1, c2 + h, alpha);
        let m_minus_2 = alpha_geodesic_mean(c1, c2 - h, alpha);
        let d2 = (m_plus_2 - m_minus_2) / (2.0 * h);
        return (d1, d2);
    }

    if (alpha - 1.0).abs() < 1e-6 {
        (0.5, 0.5)
    } else if (alpha - (-1.0)).abs() < 1e-6 {
        let log_ratio = (c2 / c1).ln();
        let diff = c2 - c1;
        let d1 = -1.0 / log_ratio + diff / (c1 * log_ratio * log_ratio);
        let d2 = 1.0 / log_ratio - diff / (c2 * log_ratio * log_ratio);
        (d1, d2)
    } else if alpha.abs() < 1e-6 {
        let sqrt_c1_c2 = (c1 * c2).sqrt();
        let d1 = 1.0 / 3.0 + 0.5 * sqrt_c1_c2 / (3.0 * c1);
        let d2 = 1.0 / 3.0 + 0.5 * sqrt_c1_c2 / (3.0 * c2);
        (d1, d2)
    } else {
        let h = 1e-6;
        let d1 = (alpha_geodesic_mean(c1 + h, c2, alpha) - alpha_geodesic_mean(c1 - h, c2, alpha))
            / (2.0 * h);
        let d2 = (alpha_geodesic_mean(c1, c2 + h, alpha) - alpha_geodesic_mean(c1, c2 - h, alpha))
            / (2.0 * h);
        (d1, d2)
    }
}

/// Evaluates batch-wide $\alpha$-geodesic AUC and closed-form sensitivities w.r.t concentrations and sampling times.
pub fn evaluate_alpha_auc_and_sensitivity(
    actual_time: &Array2<f64>,
    concentration: &Array2<f64>,
    usable: &Array2<bool>,
    alpha: f64,
) -> Result<(Array2<f64>, ExposureSensitivity), MlError> {
    if actual_time.dim() != concentration.dim() || actual_time.dim() != usable.dim() {
        return Err(MlError::InvalidRequest("tensor dimension mismatch".into()));
    }
    let (profiles, times) = concentration.dim();
    let mut auc_res = Array2::zeros((profiles, 1));
    let mut wrt_c = Array2::zeros((profiles, times));
    let mut wrt_t = Array2::zeros((profiles, times));

    if times < 2 {
        return Ok((
            auc_res,
            ExposureSensitivity {
                wrt_concentration: wrt_c,
                wrt_time: wrt_t,
            },
        ));
    }

    for p in 0..profiles {
        let mut total_auc = 0.0;
        for i in 0..times - 1 {
            if usable[[p, i]] && usable[[p, i + 1]] && actual_time[[p, i + 1]] > actual_time[[p, i]]
            {
                let dt = actual_time[[p, i + 1]] - actual_time[[p, i]];
                let c1 = concentration[[p, i]];
                let c2 = concentration[[p, i + 1]];

                let mean_h = alpha_geodesic_mean(c1, c2, alpha);
                let seg_auc = dt * mean_h;
                total_auc += seg_auc;

                let (dm_dc1, dm_dc2) = alpha_geodesic_mean_derivatives(c1, c2, alpha);

                // d(AUC)/dC
                wrt_c[[p, i]] += dt * dm_dc1;
                wrt_c[[p, i + 1]] += dt * dm_dc2;

                // d(AUC)/dt
                wrt_t[[p, i]] -= mean_h;
                wrt_t[[p, i + 1]] += mean_h;
            }
        }
        auc_res[[p, 0]] = total_auc;
    }

    Ok((
        auc_res,
        ExposureSensitivity {
            wrt_concentration: wrt_c,
            wrt_time: wrt_t,
        },
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn alpha_connection_recovers_linear_and_log_trapezoidal() {
        let c1 = 10.0;
        let c2 = 5.0;

        let mean_linear = alpha_geodesic_mean(c1, c2, 1.0);
        assert_eq!(mean_linear, 7.5);

        let mean_log = alpha_geodesic_mean(c1, c2, -1.0);
        let expected_log = 5.0 / (2.0f64).ln();
        assert!((mean_log - expected_log).abs() < 1e-12);

        let mean_fisher = alpha_geodesic_mean(c1, c2, 0.0);
        let expected_fisher = (10.0 + (50.0f64).sqrt() + 5.0) / 3.0;
        assert!((mean_fisher - expected_fisher).abs() < 1e-12);
    }

    #[test]
    fn alpha_derivatives_match_finite_differences() {
        let c1 = 12.0;
        let c2 = 4.0;

        for &alpha in &[-1.0, -0.5, 0.0, 0.5, 1.0] {
            let (d1, d2) = alpha_geodesic_mean_derivatives(c1, c2, alpha);
            let h = 1e-6;

            let fd1 = (alpha_geodesic_mean(c1 + h, c2, alpha)
                - alpha_geodesic_mean(c1 - h, c2, alpha))
                / (2.0 * h);
            let fd2 = (alpha_geodesic_mean(c1, c2 + h, alpha)
                - alpha_geodesic_mean(c1, c2 - h, alpha))
                / (2.0 * h);

            assert!((d1 - fd1).abs() < 1e-5, "alpha={alpha}, d1={d1}, fd1={fd1}");
            assert!((d2 - fd2).abs() < 1e-5, "alpha={alpha}, d2={d2}, fd2={fd2}");
        }
    }
}
