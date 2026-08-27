//! Analytical exposure Jacobians and sensitivity tensors.
//!
//! Provides exact closed-form gradients for linear and log-trapezoidal AUC and AUMC
//! with respect to concentration values and sampling times, using numerically stable
//! Taylor expansions near equal concentration boundaries.

use ndarray::Array2;
use opnca_policy::{IntegrationMethod, IntegrationPolicy};

use crate::MlError;

/// Gradients of an exposure metric with respect to concentrations and sampling times.
#[derive(Debug, Clone, PartialEq)]
pub struct ExposureSensitivity {
    /// Gradient with respect to concentration: `[profiles, times]`.
    pub wrt_concentration: Array2<f64>,
    /// Gradient with respect to actual sampling times: `[profiles, times]`.
    pub wrt_time: Array2<f64>,
}

/// Evaluates linear trapezoidal AUC sensitivity with respect to concentration and time.
///
/// For a usable profile, the linear AUC is:
/// $$ \text{AUC} = \sum_{i=0}^{T-2} \frac{1}{2}(t_{i+1} - t_i)(C_i + C_{i+1}) $$
pub fn linear_auc_sensitivity(
    actual_time: &Array2<f64>,
    concentration: &Array2<f64>,
    usable: &Array2<bool>,
) -> Result<ExposureSensitivity, MlError> {
    validate_dimensions(actual_time, concentration, usable)?;
    let (profiles, times) = concentration.dim();
    let mut wrt_c = Array2::zeros((profiles, times));
    let mut wrt_t = Array2::zeros((profiles, times));

    if times < 2 {
        return Ok(ExposureSensitivity {
            wrt_concentration: wrt_c,
            wrt_time: wrt_t,
        });
    }

    for profile in 0..profiles {
        for i in 0..times - 1 {
            if usable[[profile, i]]
                && usable[[profile, i + 1]]
                && actual_time[[profile, i + 1]] > actual_time[[profile, i]]
            {
                let dt = actual_time[[profile, i + 1]] - actual_time[[profile, i]];
                let c_i = concentration[[profile, i]];
                let c_ip1 = concentration[[profile, i + 1]];

                // AUC = 0.5 * dt * (c_i + c_ip1)
                // dAUC/dc_i += 0.5 * dt
                // dAUC/dc_ip1 += 0.5 * dt
                wrt_c[[profile, i]] += 0.5 * dt;
                wrt_c[[profile, i + 1]] += 0.5 * dt;

                // dAUC/dt_i += -0.5 * (c_i + c_ip1)
                // dAUC/dt_ip1 += 0.5 * (c_i + c_ip1)
                wrt_t[[profile, i]] -= 0.5 * (c_i + c_ip1);
                wrt_t[[profile, i + 1]] += 0.5 * (c_i + c_ip1);
            }
        }
    }

    Ok(ExposureSensitivity {
        wrt_concentration: wrt_c,
        wrt_time: wrt_t,
    })
}

/// Evaluates linear trapezoidal AUMC sensitivity with respect to concentration and time.
///
/// For a usable profile, linear AUMC segment is:
/// $$ \Delta \text{AUMC}_i = \frac{1}{2}(t_{i+1} - t_i)(t_i C_i + t_{i+1} C_{i+1}) $$
pub fn linear_aumc_sensitivity(
    actual_time: &Array2<f64>,
    concentration: &Array2<f64>,
    usable: &Array2<bool>,
) -> Result<ExposureSensitivity, MlError> {
    validate_dimensions(actual_time, concentration, usable)?;
    let (profiles, times) = concentration.dim();
    let mut wrt_c = Array2::zeros((profiles, times));
    let mut wrt_t = Array2::zeros((profiles, times));

    if times < 2 {
        return Ok(ExposureSensitivity {
            wrt_concentration: wrt_c,
            wrt_time: wrt_t,
        });
    }

    for profile in 0..profiles {
        for i in 0..times - 1 {
            if usable[[profile, i]]
                && usable[[profile, i + 1]]
                && actual_time[[profile, i + 1]] > actual_time[[profile, i]]
            {
                let t_i = actual_time[[profile, i]];
                let t_ip1 = actual_time[[profile, i + 1]];
                let dt = t_ip1 - t_i;
                let c_i = concentration[[profile, i]];
                let c_ip1 = concentration[[profile, i + 1]];

                // dAUMC/dc_i += 0.5 * dt * t_i
                // dAUMC/dc_ip1 += 0.5 * dt * t_ip1
                wrt_c[[profile, i]] += 0.5 * dt * t_i;
                wrt_c[[profile, i + 1]] += 0.5 * dt * t_ip1;

                // Segment is 0.5 * (t_ip1 - t_i) * (t_i * c_i + t_ip1 * c_ip1)
                wrt_t[[profile, i]] += 0.5 * ((t_ip1 - 2.0 * t_i) * c_i - t_ip1 * c_ip1);
                wrt_t[[profile, i + 1]] += 0.5 * (t_i * c_i + (2.0 * t_ip1 - t_i) * c_ip1);
            }
        }
    }

    Ok(ExposureSensitivity {
        wrt_concentration: wrt_c,
        wrt_time: wrt_t,
    })
}

/// Evaluates hybrid linear-up / log-down trapezoidal AUC sensitivity.
pub fn hybrid_auc_sensitivity(
    actual_time: &Array2<f64>,
    concentration: &Array2<f64>,
    usable: &Array2<bool>,
) -> Result<ExposureSensitivity, MlError> {
    validate_dimensions(actual_time, concentration, usable)?;
    let (profiles, times) = concentration.dim();
    let mut wrt_c = Array2::zeros((profiles, times));
    let mut wrt_t = Array2::zeros((profiles, times));

    if times < 2 {
        return Ok(ExposureSensitivity {
            wrt_concentration: wrt_c,
            wrt_time: wrt_t,
        });
    }

    for profile in 0..profiles {
        for i in 0..times - 1 {
            if usable[[profile, i]]
                && usable[[profile, i + 1]]
                && actual_time[[profile, i + 1]] > actual_time[[profile, i]]
            {
                let dt = actual_time[[profile, i + 1]] - actual_time[[profile, i]];
                let c_i = concentration[[profile, i]];
                let c_ip1 = concentration[[profile, i + 1]];

                if c_i <= 0.0 || c_ip1 <= 0.0 || c_ip1 >= c_i {
                    // Linear segment
                    wrt_c[[profile, i]] += 0.5 * dt;
                    wrt_c[[profile, i + 1]] += 0.5 * dt;
                    wrt_t[[profile, i]] -= 0.5 * (c_i + c_ip1);
                    wrt_t[[profile, i + 1]] += 0.5 * (c_i + c_ip1);
                } else {
                    // Log-down segment: AUC = dt * (c_i - c_ip1) / ln(c_i / c_ip1) = dt * L(c_i, c_ip1)
                    let (l_mean, dl_dci, dl_dcip1) = log_mean_and_derivatives(c_i, c_ip1);
                    wrt_c[[profile, i]] += dt * dl_dci;
                    wrt_c[[profile, i + 1]] += dt * dl_dcip1;
                    wrt_t[[profile, i]] -= l_mean;
                    wrt_t[[profile, i + 1]] += l_mean;
                }
            }
        }
    }

    Ok(ExposureSensitivity {
        wrt_concentration: wrt_c,
        wrt_time: wrt_t,
    })
}

/// Evaluates hybrid linear-up / log-down trapezoidal AUMC sensitivity.
pub fn hybrid_aumc_sensitivity(
    actual_time: &Array2<f64>,
    concentration: &Array2<f64>,
    usable: &Array2<bool>,
) -> Result<ExposureSensitivity, MlError> {
    validate_dimensions(actual_time, concentration, usable)?;
    let (profiles, times) = concentration.dim();
    let mut wrt_c = Array2::zeros((profiles, times));
    let mut wrt_t = Array2::zeros((profiles, times));

    if times < 2 {
        return Ok(ExposureSensitivity {
            wrt_concentration: wrt_c,
            wrt_time: wrt_t,
        });
    }

    for profile in 0..profiles {
        for i in 0..times - 1 {
            if usable[[profile, i]]
                && usable[[profile, i + 1]]
                && actual_time[[profile, i + 1]] > actual_time[[profile, i]]
            {
                let t_i = actual_time[[profile, i]];
                let t_ip1 = actual_time[[profile, i + 1]];
                let dt = t_ip1 - t_i;
                let c_i = concentration[[profile, i]];
                let c_ip1 = concentration[[profile, i + 1]];

                if c_i <= 0.0 || c_ip1 <= 0.0 || c_ip1 >= c_i {
                    // Linear segment
                    wrt_c[[profile, i]] += 0.5 * dt * t_i;
                    wrt_c[[profile, i + 1]] += 0.5 * dt * t_ip1;
                    wrt_t[[profile, i]] += 0.5 * ((t_ip1 - 2.0 * t_i) * c_i - t_ip1 * c_ip1);
                    wrt_t[[profile, i + 1]] += 0.5 * (t_i * c_i + (2.0 * t_ip1 - t_i) * c_ip1);
                } else {
                    // Log-down AUMC segment
                    let (_aumc_seg, daumc_dci, daumc_dcip1, daumc_dti, daumc_dtip1) =
                        log_aumc_derivatives(t_i, t_ip1, c_i, c_ip1);
                    wrt_c[[profile, i]] += daumc_dci;
                    wrt_c[[profile, i + 1]] += daumc_dcip1;
                    wrt_t[[profile, i]] += daumc_dti;
                    wrt_t[[profile, i + 1]] += daumc_dtip1;
                }
            }
        }
    }

    Ok(ExposureSensitivity {
        wrt_concentration: wrt_c,
        wrt_time: wrt_t,
    })
}

/// Evaluates sensitivity according to integration policy.
pub fn exposure_sensitivity(
    actual_time: &Array2<f64>,
    concentration: &Array2<f64>,
    usable: &Array2<bool>,
    policy: &IntegrationPolicy,
) -> Result<ExposureSensitivity, MlError> {
    match policy.method {
        IntegrationMethod::Linear => linear_auc_sensitivity(actual_time, concentration, usable),
        IntegrationMethod::LinearUpLogDown | IntegrationMethod::LogDown => {
            hybrid_auc_sensitivity(actual_time, concentration, usable)
        }
    }
}

/// Computes logarithmic mean L(u, v) = (u - v)/ln(u/v) and its partial derivatives dL/du, dL/dv.
fn log_mean_and_derivatives(u: f64, v: f64) -> (f64, f64, f64) {
    let delta_ln = (u / v).ln();
    if delta_ln.abs() < 1e-4 {
        let x = (u - v) / v;
        let l_mean = v * (1.0 + 0.5 * x - x * x / 12.0 + x * x * x / 24.0);
        let dl_du = 0.5 - x / 6.0 + x * x / 12.0;
        let dl_dv = 0.5 + x / 6.0 - x * x / 12.0;
        (l_mean, dl_du, dl_dv)
    } else {
        let diff = u - v;
        let l_mean = diff / delta_ln;
        let dl_du = (delta_ln - 1.0 + v / u) / (delta_ln * delta_ln);
        let dl_dv = (-delta_ln + u / v - 1.0) / (delta_ln * delta_ln);
        (l_mean, dl_du, dl_dv)
    }
}

/// Computes log-down AUMC segment and its analytical derivatives w.r.t (c_i, c_ip1, t_i, t_ip1).
fn log_aumc_derivatives(t_i: f64, t_ip1: f64, c_i: f64, c_ip1: f64) -> (f64, f64, f64, f64, f64) {
    let dt = t_ip1 - t_i;
    let delta_ln = (c_i / c_ip1).ln();

    if delta_ln.abs() < 1e-4 {
        let seg = 0.5 * dt * (t_i * c_i + t_ip1 * c_ip1);
        let dci = 0.5 * dt * t_i;
        let dcip1 = 0.5 * dt * t_ip1;
        let dti = 0.5 * ((t_ip1 - 2.0 * t_i) * c_i - t_ip1 * c_ip1);
        let dtip1 = 0.5 * (t_i * c_i + (2.0 * t_ip1 - t_i) * c_ip1);
        (seg, dci, dcip1, dti, dtip1)
    } else {
        let term1 = dt * (t_i * c_i - t_ip1 * c_ip1) / delta_ln;
        let term2 = dt * dt * (c_i - c_ip1) / (delta_ln * delta_ln);
        let seg = term1 - term2;

        let dterm1_dci =
            dt * (t_i * delta_ln - (t_i * c_i - t_ip1 * c_ip1) / c_i) / (delta_ln * delta_ln);
        let dterm2_dci =
            dt * dt * (delta_ln - 2.0 * (c_i - c_ip1) / c_i) / (delta_ln * delta_ln * delta_ln);
        let dci = dterm1_dci - dterm2_dci;

        let dterm1_dcip1 =
            dt * (-t_ip1 * delta_ln + (t_i * c_i - t_ip1 * c_ip1) / c_i) / (delta_ln * delta_ln);
        let dterm2_dcip1 =
            dt * dt * (-delta_ln + 2.0 * (c_i - c_ip1) / c_i) / (delta_ln * delta_ln * delta_ln);
        let dcip1 = dterm1_dcip1 - dterm2_dcip1;

        let dterm1_dti = (t_ip1 * (c_i + c_ip1) - 2.0 * t_i * c_i) / delta_ln;
        let dterm2_dti = -2.0 * dt * (c_i - c_ip1) / (delta_ln * delta_ln);
        let dti = dterm1_dti - dterm2_dti;

        let dterm1_dtip1 = (t_i * (c_i + c_ip1) - 2.0 * t_ip1 * c_ip1) / delta_ln;
        let dterm2_dtip1 = 2.0 * dt * (c_i - c_ip1) / (delta_ln * delta_ln);
        let dtip1 = dterm1_dtip1 - dterm2_dtip1;

        (seg, dci, dcip1, dti, dtip1)
    }
}

fn validate_dimensions(
    actual_time: &Array2<f64>,
    concentration: &Array2<f64>,
    usable: &Array2<bool>,
) -> Result<(), MlError> {
    if actual_time.dim() != concentration.dim() || usable.dim() != concentration.dim() {
        return Err(MlError::InvalidRequest(
            "actual_time, concentration, and usable must have identical dimensions".into(),
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use ndarray::array;

    use super::*;

    #[test]
    fn linear_auc_sensitivity_matches_central_finite_difference() {
        let t = array![[0.0, 1.2, 3.5, 6.0, 10.0]];
        let c = array![[0.0, 8.4, 5.2, 2.1, 0.4]];
        let u = array![[true, true, true, true, true]];

        let sens = linear_auc_sensitivity(&t, &c, &u).unwrap();
        let h = 1e-6;

        for i in 0..5 {
            let mut c_plus = c.clone();
            let mut c_minus = c.clone();
            c_plus[[0, i]] += h;
            c_minus[[0, i]] -= h;

            let auc_plus = compute_linear_auc(&t, &c_plus, &u);
            let auc_minus = compute_linear_auc(&t, &c_minus, &u);
            let fd = (auc_plus - auc_minus) / (2.0 * h);

            let analytical = sens.wrt_concentration[[0, i]];
            assert!(
                (analytical - fd).abs() < 1e-7,
                "dAUC/dc[{i}] analytical={analytical}, fd={fd}"
            );
        }

        for i in 0..5 {
            let mut t_plus = t.clone();
            let mut t_minus = t.clone();
            t_plus[[0, i]] += h;
            t_minus[[0, i]] -= h;

            let auc_plus = compute_linear_auc(&t_plus, &c, &u);
            let auc_minus = compute_linear_auc(&t_minus, &c, &u);
            let fd = (auc_plus - auc_minus) / (2.0 * h);

            let analytical = sens.wrt_time[[0, i]];
            assert!(
                (analytical - fd).abs() < 1e-7,
                "dAUC/dt[{i}] analytical={analytical}, fd={fd}"
            );
        }
    }

    #[test]
    fn hybrid_auc_sensitivity_matches_central_finite_difference() {
        let t = array![[0.0, 1.0, 2.5, 5.0, 8.0]];
        let c = array![[0.0, 10.0, 6.0, 3.0, 1.0]];
        let u = array![[true, true, true, true, true]];

        let sens = hybrid_auc_sensitivity(&t, &c, &u).unwrap();
        let h = 1e-6;

        for i in 0..5 {
            let mut c_plus = c.clone();
            let mut c_minus = c.clone();
            c_plus[[0, i]] += h;
            c_minus[[0, i]] -= h;

            let auc_plus = compute_hybrid_auc(&t, &c_plus, &u);
            let auc_minus = compute_hybrid_auc(&t, &c_minus, &u);
            let fd = (auc_plus - auc_minus) / (2.0 * h);

            let analytical = sens.wrt_concentration[[0, i]];
            assert!(
                (analytical - fd).abs() < 1e-6 * analytical.abs().max(1.0),
                "Hybrid dAUC/dc[{i}] analytical={analytical}, fd={fd}"
            );
        }

        for i in 0..5 {
            let mut t_plus = t.clone();
            let mut t_minus = t.clone();
            t_plus[[0, i]] += h;
            t_minus[[0, i]] -= h;

            let auc_plus = compute_hybrid_auc(&t_plus, &c, &u);
            let auc_minus = compute_hybrid_auc(&t_minus, &c, &u);
            let fd = (auc_plus - auc_minus) / (2.0 * h);

            let analytical = sens.wrt_time[[0, i]];
            assert!(
                (analytical - fd).abs() < 1e-6 * analytical.abs().max(1.0),
                "Hybrid dAUC/dt[{i}] analytical={analytical}, fd={fd}"
            );
        }
    }

    #[test]
    fn linear_aumc_sensitivity_matches_central_finite_difference() {
        let t = array![[0.0, 1.0, 2.5, 5.0, 8.0]];
        let c = array![[0.0, 10.0, 6.0, 3.0, 1.0]];
        let u = array![[true, true, true, true, true]];

        let sens = linear_aumc_sensitivity(&t, &c, &u).unwrap();
        let h = 1e-6;

        for i in 0..5 {
            let mut c_plus = c.clone();
            let mut c_minus = c.clone();
            c_plus[[0, i]] += h;
            c_minus[[0, i]] -= h;

            let aumc_plus = compute_linear_aumc(&t, &c_plus, &u);
            let aumc_minus = compute_linear_aumc(&t, &c_minus, &u);
            let fd = (aumc_plus - aumc_minus) / (2.0 * h);

            let analytical = sens.wrt_concentration[[0, i]];
            assert!(
                (analytical - fd).abs() < 1e-6 * analytical.abs().max(1.0),
                "Linear dAUMC/dc[{i}] analytical={analytical}, fd={fd}"
            );
        }

        for i in 0..5 {
            let mut t_plus = t.clone();
            let mut t_minus = t.clone();
            t_plus[[0, i]] += h;
            t_minus[[0, i]] -= h;

            let aumc_plus = compute_linear_aumc(&t_plus, &c, &u);
            let aumc_minus = compute_linear_aumc(&t_minus, &c, &u);
            let fd = (aumc_plus - aumc_minus) / (2.0 * h);

            let analytical = sens.wrt_time[[0, i]];
            assert!(
                (analytical - fd).abs() < 1e-6 * analytical.abs().max(1.0),
                "Linear dAUMC/dt[{i}] analytical={analytical}, fd={fd}"
            );
        }
    }

    fn compute_linear_auc(t: &Array2<f64>, c: &Array2<f64>, u: &Array2<bool>) -> f64 {
        let mut sum = 0.0;
        for i in 0..t.dim().1 - 1 {
            if u[[0, i]] && u[[0, i + 1]] && t[[0, i + 1]] > t[[0, i]] {
                sum += 0.5 * (t[[0, i + 1]] - t[[0, i]]) * (c[[0, i]] + c[[0, i + 1]]);
            }
        }
        sum
    }

    fn compute_hybrid_auc(t: &Array2<f64>, c: &Array2<f64>, u: &Array2<bool>) -> f64 {
        let mut sum = 0.0;
        for i in 0..t.dim().1 - 1 {
            if u[[0, i]] && u[[0, i + 1]] && t[[0, i + 1]] > t[[0, i]] {
                let dt = t[[0, i + 1]] - t[[0, i]];
                let c_i = c[[0, i]];
                let c_ip1 = c[[0, i + 1]];
                if c_i <= 0.0 || c_ip1 <= 0.0 || c_ip1 >= c_i {
                    sum += 0.5 * dt * (c_i + c_ip1);
                } else {
                    sum += dt * (c_i - c_ip1) / (c_i / c_ip1).ln();
                }
            }
        }
        sum
    }

    fn compute_linear_aumc(t: &Array2<f64>, c: &Array2<f64>, u: &Array2<bool>) -> f64 {
        let mut sum = 0.0;
        for i in 0..t.dim().1 - 1 {
            if u[[0, i]] && u[[0, i + 1]] && t[[0, i + 1]] > t[[0, i]] {
                sum += 0.5
                    * (t[[0, i + 1]] - t[[0, i]])
                    * (t[[0, i]] * c[[0, i]] + t[[0, i + 1]] * c[[0, i + 1]]);
            }
        }
        sum
    }
}
