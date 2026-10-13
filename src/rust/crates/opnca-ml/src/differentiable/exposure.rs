//! Analytical exposure Jacobians and sensitivity tensors.
//!
//! Provides exact closed-form gradients for linear and log-trapezoidal AUC and AUMC
//! with respect to concentration values and sampling times, using numerically stable
//! Taylor expansions near equal concentration boundaries.

use ndarray::Array2;
use opnca_policy::{AumcLinearRule, IntegrationMethod, IntegrationPolicy};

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

/// Evaluates linear-method AUMC sensitivity with respect to concentration and time,
/// under the caller's [`AumcLinearRule`] (the same rule the production
/// `IntegrationPolicy` carries, so these gradients differentiate exactly the value
/// `TensorEngine::compute_exposure_metrics` reports for `aumc_last_linear`).
///
/// Per usable segment:
/// - `TrapezoidOnMoment` (default): $\Delta\text{AUMC}_i = \tfrac12 (t_{i+1}-t_i)(t_i C_i + t_{i+1} C_{i+1})$
/// - `ExactPiecewiseLinear`: $\Delta\text{AUMC}_i = \tfrac16 (t_{i+1}-t_i)\left[(2t_i+t_{i+1})C_i + (t_i+2t_{i+1})C_{i+1}\right]$
pub fn linear_aumc_sensitivity(
    actual_time: &Array2<f64>,
    concentration: &Array2<f64>,
    usable: &Array2<bool>,
    aumc_linear_rule: AumcLinearRule,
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
                let c_i = concentration[[profile, i]];
                let c_ip1 = concentration[[profile, i + 1]];
                let (dci, dcip1, dti, dtip1) =
                    linear_aumc_derivatives(aumc_linear_rule, t_i, t_ip1, c_i, c_ip1);
                wrt_c[[profile, i]] += dci;
                wrt_c[[profile, i + 1]] += dcip1;
                wrt_t[[profile, i]] += dti;
                wrt_t[[profile, i + 1]] += dtip1;
            }
        }
    }

    Ok(ExposureSensitivity {
        wrt_concentration: wrt_c,
        wrt_time: wrt_t,
    })
}

/// Partial derivatives `(d/dc_i, d/dc_{i+1}, d/dt_i, d/dt_{i+1})` of one linearly
/// integrated segment's AUMC contribution under `rule`.
fn linear_aumc_derivatives(
    rule: AumcLinearRule,
    t_i: f64,
    t_ip1: f64,
    c_i: f64,
    c_ip1: f64,
) -> (f64, f64, f64, f64) {
    let dt = t_ip1 - t_i;
    match rule {
        AumcLinearRule::TrapezoidOnMoment => {
            // Segment is 0.5 * (t_ip1 - t_i) * (t_i * c_i + t_ip1 * c_ip1)
            (
                0.5 * dt * t_i,
                0.5 * dt * t_ip1,
                0.5 * ((t_ip1 - 2.0 * t_i) * c_i - t_ip1 * c_ip1),
                0.5 * (t_i * c_i + (2.0 * t_ip1 - t_i) * c_ip1),
            )
        }
        AumcLinearRule::ExactPiecewiseLinear => {
            // Segment is (dt / 6) * ((2 t_i + t_ip1) c_i + (t_i + 2 t_ip1) c_ip1)
            let bracket = (2.0 * t_i + t_ip1) * c_i + (t_i + 2.0 * t_ip1) * c_ip1;
            (
                dt / 6.0 * (2.0 * t_i + t_ip1),
                dt / 6.0 * (t_i + 2.0 * t_ip1),
                -bracket / 6.0 + dt / 6.0 * (2.0 * c_i + c_ip1),
                bracket / 6.0 + dt / 6.0 * (c_i + 2.0 * c_ip1),
            )
        }
    }
}

/// Evaluates hybrid linear-up / log-down trapezoidal AUC sensitivity.
pub fn hybrid_auc_sensitivity(
    actual_time: &Array2<f64>,
    concentration: &Array2<f64>,
    usable: &Array2<bool>,
) -> Result<ExposureSensitivity, MlError> {
    log_auc_sensitivity(actual_time, concentration, usable, false)
}

/// Evaluates pure log-down trapezoidal AUC sensitivity (`IntegrationMethod::LogDown`):
/// every positive segment with unequal endpoints is log-integrated, rising ones too
/// (the logarithmic mean is symmetric, so its derivatives hold for either direction).
pub fn log_down_auc_sensitivity(
    actual_time: &Array2<f64>,
    concentration: &Array2<f64>,
    usable: &Array2<bool>,
) -> Result<ExposureSensitivity, MlError> {
    log_auc_sensitivity(actual_time, concentration, usable, true)
}

fn log_auc_sensitivity(
    actual_time: &Array2<f64>,
    concentration: &Array2<f64>,
    usable: &Array2<bool>,
    log_rising: bool,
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

                let log_segment = c_i > 0.0
                    && c_ip1 > 0.0
                    && if log_rising {
                        c_ip1 != c_i
                    } else {
                        c_ip1 < c_i
                    };
                if !log_segment {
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

/// Evaluates hybrid linear-up / log-down AUMC sensitivity. Rising or non-positive
/// segments use the linear rule selected by `aumc_linear_rule`; strictly declining
/// positive segments use the exact log-linear moment (the same formula as the
/// production kernel and PKNCA's `aumcintegrate_log`).
pub fn hybrid_aumc_sensitivity(
    actual_time: &Array2<f64>,
    concentration: &Array2<f64>,
    usable: &Array2<bool>,
    aumc_linear_rule: AumcLinearRule,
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
                let c_i = concentration[[profile, i]];
                let c_ip1 = concentration[[profile, i + 1]];

                if c_i <= 0.0 || c_ip1 <= 0.0 || c_ip1 >= c_i {
                    // Linear segment
                    let (dci, dcip1, dti, dtip1) =
                        linear_aumc_derivatives(aumc_linear_rule, t_i, t_ip1, c_i, c_ip1);
                    wrt_c[[profile, i]] += dci;
                    wrt_c[[profile, i + 1]] += dcip1;
                    wrt_t[[profile, i]] += dti;
                    wrt_t[[profile, i + 1]] += dtip1;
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
        IntegrationMethod::LinearUpLogDown => {
            hybrid_auc_sensitivity(actual_time, concentration, usable)
        }
        IntegrationMethod::LogDown => log_down_auc_sensitivity(actual_time, concentration, usable),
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

/// Computes the log-down AUMC segment and its analytical derivatives w.r.t.
/// `(c_i, c_ip1, t_i, t_ip1)`.
///
/// For `C(t) = c_i e^{-k(t - t_i)}` with `L = ln(c_i / c_ip1)` and `dt = t_ip1 - t_i`,
/// the exact first moment is
/// `∫ t C(t) dt = dt (t_i c_i - t_ip1 c_ip1) / L + dt² (c_i - c_ip1) / L²`
/// — both terms **added** (this matches the production kernel's
/// `t_i·E_log + dt²·c_i·φ₂(L)` form and PKNCA's `aumcintegrate_log`). An earlier
/// version of this function subtracted the second term and used `c_i` in place of
/// `c_ip1` in two of the `c_ip1` partials; both errors were untested because no
/// finite-difference check against the production value existed (see this module's
/// tests, which now compare against `TensorEngine::compute_exposure_metrics`).
fn log_aumc_derivatives(t_i: f64, t_ip1: f64, c_i: f64, c_ip1: f64) -> (f64, f64, f64, f64, f64) {
    let dt = t_ip1 - t_i;
    let delta_ln = (c_i / c_ip1).ln();

    if delta_ln.abs() < 1e-4 {
        // Equal-concentration limit of the log moment is the exact piecewise-linear
        // moment of a constant segment, for which every linear rule coincides with
        // the trapezoid on the (t, t*C) points.
        let seg = 0.5 * dt * (t_i * c_i + t_ip1 * c_ip1);
        let (dci, dcip1, dti, dtip1) =
            linear_aumc_derivatives(AumcLinearRule::TrapezoidOnMoment, t_i, t_ip1, c_i, c_ip1);
        (seg, dci, dcip1, dti, dtip1)
    } else {
        let l2 = delta_ln * delta_ln;
        let l3 = l2 * delta_ln;
        let moment_diff = t_i * c_i - t_ip1 * c_ip1;
        let conc_diff = c_i - c_ip1;
        let term1 = dt * moment_diff / delta_ln;
        let term2 = dt * dt * conc_diff / l2;
        let seg = term1 + term2;

        // dL/dc_i = 1/c_i, dL/dc_ip1 = -1/c_ip1.
        let dterm1_dci = dt * (t_i * delta_ln - moment_diff / c_i) / l2;
        let dterm2_dci = dt * dt * (delta_ln - 2.0 * conc_diff / c_i) / l3;
        let dci = dterm1_dci + dterm2_dci;

        let dterm1_dcip1 = dt * (-t_ip1 * delta_ln + moment_diff / c_ip1) / l2;
        let dterm2_dcip1 = dt * dt * (-delta_ln + 2.0 * conc_diff / c_ip1) / l3;
        let dcip1 = dterm1_dcip1 + dterm2_dcip1;

        let dterm1_dti = (t_ip1 * (c_i + c_ip1) - 2.0 * t_i * c_i) / delta_ln;
        let dterm2_dti = -2.0 * dt * conc_diff / l2;
        let dti = dterm1_dti + dterm2_dti;

        let dterm1_dtip1 = (t_i * (c_i + c_ip1) - 2.0 * t_ip1 * c_ip1) / delta_ln;
        let dterm2_dtip1 = 2.0 * dt * conc_diff / l2;
        let dtip1 = dterm1_dtip1 + dterm2_dtip1;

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

    /// Production `aumc_last_linear` / `aumc_last_hybrid` for a single profile, via
    /// the real `TensorEngine<NdarrayBackend>` kernel — so these finite-difference
    /// checks pin the Jacobians to the value the engine actually reports, not to a
    /// local re-implementation of the same formula.
    fn production_aumc(
        t: &Array2<f64>,
        c: &Array2<f64>,
        u: &Array2<bool>,
        rule: AumcLinearRule,
        hybrid: bool,
    ) -> f64 {
        use opnca_backend_ndarray::NdarrayBackend;
        use opnca_tensor_engine::TensorEngine;
        use opnca_types::{
            AxisLayout, BatchInput, BatchMetadata, ProfileId, Route, UnitSpecification,
        };
        let n = t.dim().1;
        let batch = BatchInput {
            concentration: c.clone(),
            actual_time: t.clone(),
            nominal_time: None,
            structural: Array2::from_elem((1, n), false),
            observed: u.clone(),
            blq: Array2::from_elem((1, n), false),
            missing: u.map(|&x| !x),
            excluded: Array2::from_elem((1, n), false),
            lloq: None,
            layout: AxisLayout::DenseRectangular,
            metadata: BatchMetadata {
                profile_ids: vec![ProfileId("p".into())],
                dose: array![[100.0]],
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
        let policy = IntegrationPolicy {
            aumc_linear_rule: rule,
            iv_bolus_c0: opnca_policy::IvBolusC0Policy::default(),
            ..IntegrationPolicy::default()
        };
        let out = TensorEngine::new(NdarrayBackend)
            .compute_exposure_metrics(&batch, &policy)
            .unwrap();
        if hybrid {
            out.aumc_last_hybrid[[0, 0]]
        } else {
            out.aumc_last_linear[[0, 0]]
        }
    }

    fn check_aumc_jacobian_against_production(
        t: &Array2<f64>,
        c: &Array2<f64>,
        u: &Array2<bool>,
        rule: AumcLinearRule,
        hybrid: bool,
    ) {
        let sens = if hybrid {
            hybrid_aumc_sensitivity(t, c, u, rule).unwrap()
        } else {
            linear_aumc_sensitivity(t, c, u, rule).unwrap()
        };
        let h = 1e-6;
        let n = t.dim().1;
        for i in 0..n {
            let mut c_plus = c.clone();
            let mut c_minus = c.clone();
            c_plus[[0, i]] += h;
            c_minus[[0, i]] -= h;
            let fd = (production_aumc(t, &c_plus, u, rule, hybrid)
                - production_aumc(t, &c_minus, u, rule, hybrid))
                / (2.0 * h);
            let analytical = sens.wrt_concentration[[0, i]];
            assert!(
                (analytical - fd).abs() < 1e-6 * analytical.abs().max(1.0),
                "{rule:?} hybrid={hybrid} dAUMC/dc[{i}] analytical={analytical}, fd={fd}"
            );
        }
        for i in 0..n {
            let mut t_plus = t.clone();
            let mut t_minus = t.clone();
            t_plus[[0, i]] += h;
            t_minus[[0, i]] -= h;
            let fd = (production_aumc(&t_plus, c, u, rule, hybrid)
                - production_aumc(&t_minus, c, u, rule, hybrid))
                / (2.0 * h);
            let analytical = sens.wrt_time[[0, i]];
            assert!(
                (analytical - fd).abs() < 1e-6 * analytical.abs().max(1.0),
                "{rule:?} hybrid={hybrid} dAUMC/dt[{i}] analytical={analytical}, fd={fd}"
            );
        }
    }

    #[test]
    fn linear_aumc_sensitivity_matches_production_finite_difference_under_both_rules() {
        let t = array![[0.0, 1.0, 2.5, 5.0, 8.0]];
        let c = array![[0.0, 10.0, 6.0, 3.0, 1.0]];
        let u = array![[true, true, true, true, true]];
        for rule in [
            AumcLinearRule::TrapezoidOnMoment,
            AumcLinearRule::ExactPiecewiseLinear,
        ] {
            check_aumc_jacobian_against_production(&t, &c, &u, rule, false);
        }
        // Under the exact rule the two Jacobians genuinely differ on a rising segment.
        let trap = linear_aumc_sensitivity(&t, &c, &u, AumcLinearRule::TrapezoidOnMoment).unwrap();
        let exact =
            linear_aumc_sensitivity(&t, &c, &u, AumcLinearRule::ExactPiecewiseLinear).unwrap();
        assert!((trap.wrt_concentration[[0, 1]] - exact.wrt_concentration[[0, 1]]).abs() > 1e-6);
    }

    /// Covers the log-down branch (`log_aumc_derivatives`), which had a sign error
    /// and two wrong `c_ip1` partials until this test existed — under the old code
    /// every declining segment below fails this check.
    #[test]
    fn hybrid_aumc_sensitivity_matches_production_finite_difference_under_both_rules() {
        let t = array![[0.0, 1.0, 2.5, 5.0, 8.0, 12.0]];
        let c = array![[0.0, 10.0, 6.0, 3.0, 4.0, 1.0]];
        let u = array![[true, true, true, true, true, true]];
        for rule in [
            AumcLinearRule::TrapezoidOnMoment,
            AumcLinearRule::ExactPiecewiseLinear,
        ] {
            check_aumc_jacobian_against_production(&t, &c, &u, rule, true);
        }
    }

    #[test]
    fn log_aumc_segment_value_matches_closed_form_exponential_moment() {
        // C(t) = c0 * exp(-k (t - t0)); exact ∫ t C dt over [t0, t1] is
        // t0 * AUC_log + c0 * (1 - (1 + k dt) e^{-k dt}) / k^2.
        let (t0, t1, c0, k) = (1.5_f64, 4.0_f64, 12.0_f64, 0.35_f64);
        let dt = t1 - t0;
        let c1 = c0 * (-k * dt).exp();
        let auc_log = c0 * (1.0 - (-k * dt).exp()) / k;
        let expected = t0 * auc_log + c0 * (1.0 - (1.0 + k * dt) * (-k * dt).exp()) / (k * k);
        let (seg, ..) = log_aumc_derivatives(t0, t1, c0, c1);
        assert!(
            (seg - expected).abs() < 1e-10,
            "seg={seg} expected={expected}"
        );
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
}
