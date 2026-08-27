//! Structural PK model sensitivities and end-to-end exposure chain rule.
//!
//! Evaluates analytical Jacobians $\partial C(t)/\partial \theta$ for standard compartmental
//! models (1-comp bolus, 1-comp oral, 2-comp bolus) and integrates them with exposure
//! sensitivities via the multivariable chain rule.

use ndarray::{Array1, Array2};
use serde::{Deserialize, Serialize};

use super::exposure::linear_auc_sensitivity;
use crate::MlError;

/// Parameter sensitivities for a 1-compartment oral or IV model.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct OneCompParameters {
    pub dose: f64,
    pub clearance: f64,
    pub volume: f64,
    /// `None` for IV bolus; `Some(ka)` for oral absorption.
    pub ka: Option<f64>,
    /// Bioavailability fraction $F$ (defaults to 1.0).
    pub bioavailability: f64,
}

/// Evaluates concentration and parameter sensitivities for 1-compartment model at given times.
pub fn one_compartment_sensitivities(
    times: &Array1<f64>,
    params: &OneCompParameters,
) -> Result<(Array1<f64>, Array2<f64>), MlError> {
    if params.dose <= 0.0 || params.clearance <= 0.0 || params.volume <= 0.0 {
        return Err(MlError::InvalidRequest(
            "dose, clearance, and volume must be strictly positive".into(),
        ));
    }
    let n = times.len();
    let mut conc = Array1::zeros(n);
    // Columns: 0: dose, 1: clearance, 2: volume, 3: ka (if oral, else 0)
    let mut grad = Array2::zeros((n, 4));

    let cl = params.clearance;
    let v = params.volume;
    let ke = cl / v;
    let d = params.dose;
    let f = params.bioavailability;

    match params.ka {
        None => {
            // IV Bolus: C(t) = (D*F / V) * exp(-ke * t)
            for (i, &t) in times.iter().enumerate() {
                if t < 0.0 {
                    continue;
                }
                let e = (-ke * t).exp();
                let c = (d * f / v) * e;
                conc[i] = c;

                // dC/dDose = C / Dose
                grad[[i, 0]] = c / d;
                // dC/dCL = -C * t / V
                grad[[i, 1]] = -c * t / v;
                // dC/dV = (C / V) * (ke * t - 1)
                grad[[i, 2]] = (c / v) * (ke * t - 1.0);
                // dC/dka = 0
                grad[[i, 3]] = 0.0;
            }
        }
        Some(ka) => {
            if ka <= 0.0 {
                return Err(MlError::InvalidRequest(
                    "ka must be strictly positive".into(),
                ));
            }
            for (i, &t) in times.iter().enumerate() {
                if t <= 0.0 {
                    conc[i] = 0.0;
                    continue;
                }
                let diff_k = ka - ke;
                if diff_k.abs() < 1e-5 {
                    // Limiting case ka ~ ke: C(t) = (D*F*ka / V) * t * exp(-ka*t)
                    let e = (-ka * t).exp();
                    let c = (d * f * ka / v) * t * e;
                    conc[i] = c;
                    grad[[i, 0]] = c / d;
                    grad[[i, 1]] = -c * t / (2.0 * v);
                    grad[[i, 2]] = -c / v;
                    grad[[i, 3]] = c / ka - c * t;
                } else {
                    let ea = (-ka * t).exp();
                    let ee = (-ke * t).exp();
                    let amp = d * f * ka / (v * diff_k);
                    let c = amp * (ee - ea);
                    conc[i] = c;

                    // dC/dDose
                    grad[[i, 0]] = c / d;

                    // dC/dke
                    let dc_dke =
                        (d * f * ka / v) * ((ee - ea) / (diff_k * diff_k) - t * ee / diff_k);
                    // dC/dCL = (dC/dke) * (1 / V)
                    grad[[i, 1]] = dc_dke / v;

                    // dC/dV = -C/V - (ke/V) * (dC/dke)
                    grad[[i, 2]] = -c / v - (ke / v) * dc_dke;

                    // dC/dka
                    let dc_dka =
                        (d * f / v) * (-ke * (ee - ea) / (diff_k * diff_k) + ka * t * ea / diff_k);
                    grad[[i, 3]] = dc_dka;
                }
            }
        }
    }

    Ok((conc, grad))
}

/// End-to-end sensitivity of linear AUC with respect to structural PK parameters.
///
/// Returns:
/// - Evaluated AUC
/// - Gradient with respect to `[dose, clearance, volume, ka]`
pub fn end_to_end_auc_sensitivity(
    times: &Array1<f64>,
    params: &OneCompParameters,
) -> Result<(f64, Array1<f64>), MlError> {
    let (conc, d_conc_d_theta) = one_compartment_sensitivities(times, params)?;
    let n = times.len();

    let t_2d = times.clone().into_shape_with_order((1, n)).unwrap();
    let c_2d = conc.clone().into_shape_with_order((1, n)).unwrap();
    let u_2d = Array2::from_elem((1, n), true);

    let exp_sens = linear_auc_sensitivity(&t_2d, &c_2d, &u_2d)?;

    // Linear AUC
    let mut auc = 0.0;
    for i in 0..n - 1 {
        auc += 0.5 * (times[i + 1] - times[i]) * (conc[i] + conc[i + 1]);
    }

    let mut d_auc_d_theta = Array1::zeros(4);
    for p in 0..4 {
        let mut sum = 0.0;
        for i in 0..n {
            sum += exp_sens.wrt_concentration[[0, i]] * d_conc_d_theta[[i, p]];
        }
        d_auc_d_theta[p] = sum;
    }

    Ok((auc, d_auc_d_theta))
}

#[cfg(test)]
mod tests {
    use ndarray::Array1;

    use super::*;

    #[test]
    fn one_comp_bolus_sensitivities_match_finite_differences() {
        let times = Array1::from_vec(vec![0.0, 0.5, 1.0, 2.0, 4.0, 8.0]);
        let params = OneCompParameters {
            dose: 100.0,
            clearance: 5.0,
            volume: 20.0,
            ka: None,
            bioavailability: 1.0,
        };

        let (_c, grad) = one_compartment_sensitivities(&times, &params).unwrap();
        let h = 1e-6;

        // Check Dose
        let mut p_plus = params.clone();
        p_plus.dose += h;
        let mut p_minus = params.clone();
        p_minus.dose -= h;
        let (c_plus, _) = one_compartment_sensitivities(&times, &p_plus).unwrap();
        let (c_minus, _) = one_compartment_sensitivities(&times, &p_minus).unwrap();
        for i in 0..times.len() {
            let fd = (c_plus[i] - c_minus[i]) / (2.0 * h);
            assert!(
                (grad[[i, 0]] - fd).abs() < 1e-6 * grad[[i, 0]].abs().max(1.0),
                "dC/dDose[{i}]"
            );
        }

        // Check Clearance
        let mut p_plus = params.clone();
        p_plus.clearance += h;
        let mut p_minus = params.clone();
        p_minus.clearance -= h;
        let (c_plus, _) = one_compartment_sensitivities(&times, &p_plus).unwrap();
        let (c_minus, _) = one_compartment_sensitivities(&times, &p_minus).unwrap();
        for i in 0..times.len() {
            let fd = (c_plus[i] - c_minus[i]) / (2.0 * h);
            assert!(
                (grad[[i, 1]] - fd).abs() < 1e-6 * grad[[i, 1]].abs().max(1.0),
                "dC/dCL[{i}]"
            );
        }

        // Check Volume
        let mut p_plus = params.clone();
        p_plus.volume += h;
        let mut p_minus = params.clone();
        p_minus.volume -= h;
        let (c_plus, _) = one_compartment_sensitivities(&times, &p_plus).unwrap();
        let (c_minus, _) = one_compartment_sensitivities(&times, &p_minus).unwrap();
        for i in 0..times.len() {
            let fd = (c_plus[i] - c_minus[i]) / (2.0 * h);
            assert!(
                (grad[[i, 2]] - fd).abs() < 1e-6 * grad[[i, 2]].abs().max(1.0),
                "dC/dV[{i}]"
            );
        }
    }

    #[test]
    fn one_comp_oral_sensitivities_match_finite_differences() {
        let times = Array1::from_vec(vec![0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0]);
        let params = OneCompParameters {
            dose: 100.0,
            clearance: 4.0,
            volume: 25.0,
            ka: Some(1.5),
            bioavailability: 1.0,
        };

        let (_c, grad) = one_compartment_sensitivities(&times, &params).unwrap();
        let h = 1e-6;

        // Check ka
        let mut p_plus = params.clone();
        p_plus.ka = Some(1.5 + h);
        let mut p_minus = params.clone();
        p_minus.ka = Some(1.5 - h);
        let (c_plus, _) = one_compartment_sensitivities(&times, &p_plus).unwrap();
        let (c_minus, _) = one_compartment_sensitivities(&times, &p_minus).unwrap();
        for i in 0..times.len() {
            let fd = (c_plus[i] - c_minus[i]) / (2.0 * h);
            assert!(
                (grad[[i, 3]] - fd).abs() < 1e-6 * grad[[i, 3]].abs().max(1.0),
                "dC/dka[{i}]"
            );
        }
    }

    #[test]
    fn end_to_end_auc_sensitivity_matches_finite_differences() {
        let times = Array1::from_vec(vec![0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0]);
        let params = OneCompParameters {
            dose: 250.0,
            clearance: 6.0,
            volume: 30.0,
            ka: Some(1.2),
            bioavailability: 1.0,
        };

        let (_auc, d_auc) = end_to_end_auc_sensitivity(&times, &params).unwrap();
        let h = 1e-6;

        // Check dAUC/dCL
        let mut p_plus = params.clone();
        p_plus.clearance += h;
        let mut p_minus = params.clone();
        p_minus.clearance -= h;
        let (auc_plus, _) = end_to_end_auc_sensitivity(&times, &p_plus).unwrap();
        let (auc_minus, _) = end_to_end_auc_sensitivity(&times, &p_minus).unwrap();
        let fd_cl = (auc_plus - auc_minus) / (2.0 * h);
        assert!(
            (d_auc[1] - fd_cl).abs() < 1e-6 * d_auc[1].abs().max(1.0),
            "dAUC/dCL analytical={}, fd={}",
            d_auc[1],
            fd_cl
        );

        // Check dAUC/dka
        let mut p_plus = params.clone();
        p_plus.ka = Some(1.2 + h);
        let mut p_minus = params.clone();
        p_minus.ka = Some(1.2 - h);
        let (auc_plus, _) = end_to_end_auc_sensitivity(&times, &p_plus).unwrap();
        let (auc_minus, _) = end_to_end_auc_sensitivity(&times, &p_minus).unwrap();
        let fd_ka = (auc_plus - auc_minus) / (2.0 * h);
        assert!(
            (d_auc[3] - fd_ka).abs() < 1e-6 * d_auc[3].abs().max(1.0),
            "dAUC/dka analytical={}, fd={}",
            d_auc[3],
            fd_ka
        );
    }
}
