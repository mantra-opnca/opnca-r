//! Analytical sensitivities for terminal elimination rate and extrapolated AUC.
//!
//! Provides exact closed-form gradients for $\lambda_z$, $t_{1/2}$, and $\text{AUC}_\infty$
//! under a frozen-selection suffix assumption (envelope theorem).

use ndarray::Array2;

use super::exposure::linear_auc_sensitivity;
use crate::MlError;

/// Gradients of terminal elimination metrics ($\lambda_z, t_{1/2}, \text{AUC}_\infty$)
/// with respect to concentration and time under a frozen-selection terminal suffix.
#[derive(Debug, Clone, PartialEq)]
pub struct TerminalSensitivity {
    /// Gradient of lambda_z with respect to concentration: `[profiles, times]`.
    pub lambda_z_wrt_concentration: Array2<f64>,
    /// Gradient of lambda_z with respect to time: `[profiles, times]`.
    pub lambda_z_wrt_time: Array2<f64>,
    /// Gradient of AUC_infinity with respect to concentration: `[profiles, times]`.
    pub auc_inf_wrt_concentration: Array2<f64>,
    /// Gradient of AUC_infinity with respect to time: `[profiles, times]`.
    pub auc_inf_wrt_time: Array2<f64>,
    /// Evaluated lambda_z value per profile: `[profiles, 1]`.
    pub lambda_z: Array2<f64>,
    /// Evaluated AUC_infinity value per profile: `[profiles, 1]`.
    pub auc_inf: Array2<f64>,
}

/// Evaluates terminal sensitivities for each profile given an active suffix mask.
///
/// `suffix_mask` marks the subset of points included in the terminal OLS regression
/// ($m \ge 3$ points with $C > 0$).
pub fn frozen_suffix_terminal_sensitivity(
    actual_time: &Array2<f64>,
    concentration: &Array2<f64>,
    usable: &Array2<bool>,
    suffix_mask: &Array2<bool>,
) -> Result<TerminalSensitivity, MlError> {
    if actual_time.dim() != concentration.dim()
        || usable.dim() != concentration.dim()
        || suffix_mask.dim() != concentration.dim()
    {
        return Err(MlError::InvalidRequest(
            "time, concentration, usable, and suffix_mask must have matching shapes".into(),
        ));
    }

    let (profiles, times) = concentration.dim();
    let mut d_lz_dc = Array2::zeros((profiles, times));
    let mut d_lz_dt = Array2::zeros((profiles, times));
    let mut d_aucinf_dc = Array2::zeros((profiles, times));
    let mut d_aucinf_dt = Array2::zeros((profiles, times));
    let mut lz_out = Array2::zeros((profiles, 1));
    let mut aucinf_out = Array2::zeros((profiles, 1));

    let auc_sens = linear_auc_sensitivity(actual_time, concentration, usable)?;

    for profile in 0..profiles {
        // Collect active suffix points
        let mut active_indices = Vec::new();
        for t in 0..times {
            if usable[[profile, t]]
                && suffix_mask[[profile, t]]
                && concentration[[profile, t]] > 0.0
            {
                active_indices.push(t);
            }
        }

        let m = active_indices.len();
        if m < 3 {
            // Cannot fit terminal OLS with fewer than 3 points
            continue;
        }

        let mean_t = active_indices
            .iter()
            .map(|&i| actual_time[[profile, i]])
            .sum::<f64>()
            / m as f64;
        let mean_y = active_indices
            .iter()
            .map(|&i| concentration[[profile, i]].ln())
            .sum::<f64>()
            / m as f64;

        let mut s_tt = 0.0;
        let mut s_ty = 0.0;
        for &i in &active_indices {
            let dt = actual_time[[profile, i]] - mean_t;
            let dy = concentration[[profile, i]].ln() - mean_y;
            s_tt += dt * dt;
            s_ty += dt * dy;
        }

        if s_tt <= 1e-15 {
            continue;
        }

        let beta = s_ty / s_tt;
        let lambda_z = -beta;

        lz_out[[profile, 0]] = lambda_z;

        // Find last usable point for C_last and AUC_last
        let last_usable_opt = (0..times)
            .rev()
            .find(|&i| usable[[profile, i]] && concentration[[profile, i]] > 0.0);

        let (last_idx, c_last) = match last_usable_opt {
            Some(idx) => (idx, concentration[[profile, idx]]),
            None => continue,
        };

        // Linear AUC_last
        let mut auc_last = 0.0;
        for i in 0..times - 1 {
            if usable[[profile, i]]
                && usable[[profile, i + 1]]
                && actual_time[[profile, i + 1]] > actual_time[[profile, i]]
            {
                auc_last += 0.5
                    * (actual_time[[profile, i + 1]] - actual_time[[profile, i]])
                    * (concentration[[profile, i]] + concentration[[profile, i + 1]]);
            }
        }

        let auc_inf = if lambda_z > 0.0 {
            auc_last + c_last / lambda_z
        } else {
            auc_last
        };
        aucinf_out[[profile, 0]] = auc_inf;

        // Compute derivatives of lambda_z
        for &i in &active_indices {
            let t_i = actual_time[[profile, i]];
            let c_i = concentration[[profile, i]];
            let y_i = c_i.ln();

            let d_lz_dyi = -(t_i - mean_t) / s_tt;
            let d_lz_dci = d_lz_dyi / c_i;
            d_lz_dc[[profile, i]] = d_lz_dci;

            // d(lambda_z)/dt_i = - [ (y_i - mean_y) + 2 * lambda_z * (t_i - mean_t) ] / S_tt
            let d_lz_dti = -((y_i - mean_y) + 2.0 * lambda_z * (t_i - mean_t)) / s_tt;
            d_lz_dt[[profile, i]] = d_lz_dti;
        }

        // Compute derivatives of AUC_inf
        // dAUC_inf/dc_i = dAUC_last/dc_i + delta(i, last)/lambda_z - (c_last / lambda_z^2) * d_lz/dc_i
        // dAUC_inf/dt_i = dAUC_last/dt_i - (c_last / lambda_z^2) * d_lz/dt_i
        if lambda_z > 0.0 {
            let factor = c_last / (lambda_z * lambda_z);
            for i in 0..times {
                let d_auc_dci = auc_sens.wrt_concentration[[profile, i]];
                let d_auc_dti = auc_sens.wrt_time[[profile, i]];

                let last_term_c = if i == last_idx { 1.0 / lambda_z } else { 0.0 };

                d_aucinf_dc[[profile, i]] =
                    d_auc_dci + last_term_c - factor * d_lz_dc[[profile, i]];
                d_aucinf_dt[[profile, i]] = d_auc_dti - factor * d_lz_dt[[profile, i]];
            }
        }
    }

    Ok(TerminalSensitivity {
        lambda_z_wrt_concentration: d_lz_dc,
        lambda_z_wrt_time: d_lz_dt,
        auc_inf_wrt_concentration: d_aucinf_dc,
        auc_inf_wrt_time: d_aucinf_dt,
        lambda_z: lz_out,
        auc_inf: aucinf_out,
    })
}

#[cfg(test)]
mod tests {
    use ndarray::array;

    use super::*;

    #[test]
    fn lambda_z_and_auc_inf_sensitivities_match_finite_differences() {
        let t = array![[0.0, 1.0, 2.0, 4.0, 6.0, 8.0]];
        let c = array![[0.0, 10.0, 7.5, 4.0, 2.2, 1.2]];
        let u = array![[true, true, true, true, true, true]];
        // Suffix points: indices 3, 4, 5 (times 4, 6, 8)
        let s = array![[false, false, false, true, true, true]];

        let sens = frozen_suffix_terminal_sensitivity(&t, &c, &u, &s).unwrap();
        let h = 1e-6;

        assert!(sens.lambda_z[[0, 0]] > 0.0);

        // Verify d(lambda_z)/dc_i for suffix points
        for i in 3..6 {
            let mut c_plus = c.clone();
            let mut c_minus = c.clone();
            c_plus[[0, i]] += h;
            c_minus[[0, i]] -= h;

            let lz_plus = compute_frozen_lambda_z(&t, &c_plus, &s);
            let lz_minus = compute_frozen_lambda_z(&t, &c_minus, &s);
            let fd = (lz_plus - lz_minus) / (2.0 * h);

            let analytical = sens.lambda_z_wrt_concentration[[0, i]];
            assert!(
                (analytical - fd).abs() < 1e-6 * analytical.abs().max(1.0),
                "d_lz/dc[{i}] analytical={analytical}, fd={fd}"
            );
        }

        // Verify d(lambda_z)/dt_i for suffix points
        for i in 3..6 {
            let mut t_plus = t.clone();
            let mut t_minus = t.clone();
            t_plus[[0, i]] += h;
            t_minus[[0, i]] -= h;

            let lz_plus = compute_frozen_lambda_z(&t_plus, &c, &s);
            let lz_minus = compute_frozen_lambda_z(&t_minus, &c, &s);
            let fd = (lz_plus - lz_minus) / (2.0 * h);

            let analytical = sens.lambda_z_wrt_time[[0, i]];
            assert!(
                (analytical - fd).abs() < 1e-6 * analytical.abs().max(1.0),
                "d_lz/dt[{i}] analytical={analytical}, fd={fd}"
            );
        }

        // Verify d(auc_inf)/dc_i
        for i in 0..6 {
            let mut c_plus = c.clone();
            let mut c_minus = c.clone();
            c_plus[[0, i]] += h;
            c_minus[[0, i]] -= h;

            let auc_inf_plus = compute_frozen_auc_inf(&t, &c_plus, &u, &s);
            let auc_inf_minus = compute_frozen_auc_inf(&t, &c_minus, &u, &s);
            let fd = (auc_inf_plus - auc_inf_minus) / (2.0 * h);

            let analytical = sens.auc_inf_wrt_concentration[[0, i]];
            assert!(
                (analytical - fd).abs() < 1e-6 * analytical.abs().max(1.0),
                "d_aucinf/dc[{i}] analytical={analytical}, fd={fd}"
            );
        }
    }

    fn compute_frozen_lambda_z(t: &Array2<f64>, c: &Array2<f64>, s: &Array2<bool>) -> f64 {
        let mut times_v = Vec::new();
        let mut logs_v = Vec::new();
        for i in 0..t.dim().1 {
            if s[[0, i]] {
                times_v.push(t[[0, i]]);
                logs_v.push(c[[0, i]].ln());
            }
        }
        let m = times_v.len() as f64;
        let mean_t = times_v.iter().sum::<f64>() / m;
        let mean_y = logs_v.iter().sum::<f64>() / m;
        let mut s_tt = 0.0;
        let mut s_ty = 0.0;
        for (&ti, &yi) in times_v.iter().zip(logs_v.iter()) {
            s_tt += (ti - mean_t).powi(2);
            s_ty += (ti - mean_t) * (yi - mean_y);
        }
        -s_ty / s_tt
    }

    fn compute_frozen_auc_inf(
        t: &Array2<f64>,
        c: &Array2<f64>,
        u: &Array2<bool>,
        s: &Array2<bool>,
    ) -> f64 {
        let mut auc_last = 0.0;
        let times = t.dim().1;
        for i in 0..times - 1 {
            if u[[0, i]] && u[[0, i + 1]] && t[[0, i + 1]] > t[[0, i]] {
                auc_last += 0.5 * (t[[0, i + 1]] - t[[0, i]]) * (c[[0, i]] + c[[0, i + 1]]);
            }
        }
        let lz = compute_frozen_lambda_z(t, c, s);
        let c_last = c[[0, times - 1]];
        auc_last + c_last / lz
    }
}
