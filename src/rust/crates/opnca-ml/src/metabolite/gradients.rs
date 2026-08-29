//! Analytical sensitivity gradients and Jacobians for multi-analyte and unbound exposure metrics.
//!
//! Evaluates:
//! 1. $\frac{\partial \text{MPR}}{\partial C_{M, t}}$ and $\frac{\partial \text{MPR}}{\partial C_{P, t}}$ (sensitivity of metabolite-to-parent ratio w.r.t. point concentrations).
//! 2. $\frac{\partial \text{AUC}_u}{\partial K_d}$ and $\frac{\partial \text{AUC}_u}{\partial B_{\max}}$ (sensitivity of saturable unbound exposure w.r.t. protein binding affinity and capacity).

use serde::{Deserialize, Serialize};

use super::unbound::{solve_langmuir_unbound_concentration, LangmuirBindingParameters};
use crate::stats_shared::two_sided_t_critical_value;

/// Point-level analytical gradients of Metabolite-to-Parent exposure ratio.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct MprSensitivity {
    /// Analytical derivatives w.r.t. parent concentration points $\frac{\partial \text{MPR}}{\partial C_{P, t}}$.
    pub d_mpr_d_parent_conc: Vec<f64>,
    /// Analytical derivatives w.r.t. metabolite concentration points $\frac{\partial \text{MPR}}{\partial C_{M, t}}$.
    pub d_mpr_d_metabolite_conc: Vec<f64>,
}

/// Analytical parameter sensitivities of saturable unbound exposure $\text{AUC}_u$.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct SaturableUnboundSensitivity {
    /// Derivative w.r.t. dissociation constant $\frac{\partial \text{AUC}_u}{\partial K_d}$.
    pub d_auc_u_d_kd: f64,
    /// Derivative w.r.t. binding capacity $\frac{\partial \text{AUC}_u}{\partial B_{\max}}$.
    pub d_auc_u_d_bmax: f64,
}

/// Computes point-level sensitivity gradients for the molecular-weight adjusted MPR.
pub fn evaluate_mpr_sensitivity(
    times: &[f64],
    parent_concs: &[f64],
    metabolite_concs: &[f64],
    parent_mw: f64,
    metabolite_mw: f64,
) -> Result<MprSensitivity, String> {
    let n = times.len();
    if n != parent_concs.len() || n != metabolite_concs.len() {
        return Err("times, parent_concs, and metabolite_concs must have identical length".into());
    }
    if n < 2 {
        return Err("at least 2 points required for trapezoidal exposure sensitivity".into());
    }
    if parent_mw <= 0.0 || metabolite_mw <= 0.0 {
        return Err("molecular weights must be strictly positive".into());
    }

    // Compute linear trapezoidal AUC weights w_t where AUC = sum(w_t * C_t)
    let mut weights = vec![0.0f64; n];
    for i in 1..n {
        let dt = times[i] - times[i - 1];
        if dt > 0.0 {
            weights[i - 1] += 0.5 * dt;
            weights[i] += 0.5 * dt;
        }
    }

    let auc_p: f64 = weights
        .iter()
        .zip(parent_concs.iter())
        .map(|(&w, &c)| w * c)
        .sum();
    let auc_m: f64 = weights
        .iter()
        .zip(metabolite_concs.iter())
        .map(|(&w, &c)| w * c)
        .sum();

    if auc_p <= 1e-12 {
        return Err("parent AUC must be strictly positive".into());
    }

    let mw_scale = parent_mw / metabolite_mw;
    let mpr = (auc_m / auc_p) * mw_scale;

    let mut d_mpr_d_cp = Vec::with_capacity(n);
    let mut d_mpr_d_cm = Vec::with_capacity(n);

    for &w in &weights {
        // d(MPR)/d(C_m,t) = (w_t * MW_scale) / AUC_p
        let d_cm = (w * mw_scale) / auc_p;
        // d(MPR)/d(C_p,t) = - (MPR / AUC_p) * w_t
        let d_cp = -(mpr / auc_p) * w;

        d_mpr_d_cm.push(d_cm);
        d_mpr_d_cp.push(d_cp);
    }

    Ok(MprSensitivity {
        d_mpr_d_parent_conc: d_mpr_d_cp,
        d_mpr_d_metabolite_conc: d_mpr_d_cm,
    })
}

/// Computes analytical parameter sensitivities of saturable unbound exposure w.r.t. Kd and Bmax.
pub fn evaluate_saturable_unbound_sensitivity(
    times: &[f64],
    total_concs: &[f64],
    params: &LangmuirBindingParameters,
) -> Result<SaturableUnboundSensitivity, String> {
    let n = times.len();
    if n != total_concs.len() {
        return Err("times and total_concs must have identical length".into());
    }
    if n < 2 {
        return Err("at least 2 points required".into());
    }
    if params.kd <= 0.0 || params.bmax <= 0.0 {
        return Err("Kd and Bmax must be strictly positive".into());
    }

    let mut weights = vec![0.0f64; n];
    for i in 1..n {
        let dt = times[i] - times[i - 1];
        if dt > 0.0 {
            weights[i - 1] += 0.5 * dt;
            weights[i] += 0.5 * dt;
        }
    }

    let mut d_auc_d_kd = 0.0f64;
    let mut d_auc_d_bmax = 0.0f64;

    for (&w, &c_tot) in weights.iter().zip(total_concs.iter()) {
        let cu = solve_langmuir_unbound_concentration(c_tot, params.kd, params.bmax);
        if cu <= 1e-15 || c_tot <= 1e-15 {
            continue;
        }

        // Implicit differentiation of F(Cu) = Cu + Bmax*Cu / (Kd + Cu) - C_tot = 0
        let denom = params.kd + cu;
        let d_f_d_cu = 1.0 + (params.bmax * params.kd) / (denom * denom);

        // d(Cu)/d(Kd) = - (dF/dKd) / (dF/dCu) = (Bmax * Cu / (Kd + Cu)^2) / (dF/dCu)
        let d_cu_d_kd = ((params.bmax * cu) / (denom * denom)) / d_f_d_cu;

        // d(Cu)/d(Bmax) = - (dF/dBmax) / (dF/dCu) = - (Cu / (Kd + Cu)) / (dF/dCu)
        let d_cu_d_bmax = -(cu / denom) / d_f_d_cu;

        d_auc_d_kd += w * d_cu_d_kd;
        d_auc_d_bmax += w * d_cu_d_bmax;
    }

    Ok(SaturableUnboundSensitivity {
        d_auc_u_d_kd: d_auc_d_kd,
        d_auc_u_d_bmax: d_auc_d_bmax,
    })
}

/// Delta-method uncertainty of saturable unbound exposure $\text{AUC}_u$ propagated
/// from measurement uncertainty in the Langmuir binding parameters $K_d$/$B_{\max}$.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct SaturableUnboundUncertainty {
    /// Point estimate $\text{AUC}_u$ (copied from the supplied profile, for convenience).
    pub auc_unbound_point_estimate: f64,
    /// Delta-method standard error of $\text{AUC}_u$.
    pub auc_unbound_se: f64,
    /// Lower bound of the $(1 - 2\alpha)$ confidence interval for $\text{AUC}_u$.
    pub auc_unbound_ci_lower: f64,
    /// Upper bound of the $(1 - 2\alpha)$ confidence interval for $\text{AUC}_u$.
    pub auc_unbound_ci_upper: f64,
}

/// Propagates $K_d$/$B_{\max}$ measurement uncertainty (expressed as coefficients of
/// variation) into a delta-method confidence interval for saturable unbound exposure:
///
/// $$\text{Var}(\text{AUC}_u) \approx \left(\frac{\partial \text{AUC}_u}{\partial K_d}\right)^2 \text{Var}(K_d) + \left(\frac{\partial \text{AUC}_u}{\partial B_{\max}}\right)^2 \text{Var}(B_{\max})$$
///
/// with $\text{Var}(K_d) = (\text{kd\_cv\_percent}/100 \cdot K_d)^2$ and analogously for
/// $B_{\max}$. Unlike [`crate::metabolite::unbound::compute_constant_unbound_exposure_with_uncertainty`]'s
/// exact linear propagation, this **is** a genuine delta-method (first-order Taylor)
/// approximation, since $\text{AUC}_u$ is a nonlinear function of $K_d$/$B_{\max}$
/// through the Langmuir binding equation. It also assumes $K_d$ and $B_{\max}$
/// measurement errors are independent — in practice these are often jointly estimated
/// from the same binding assay and may be correlated, which this approximation ignores.
///
/// The critical value uses a large-degrees-of-freedom Student-t approximation to the
/// normal quantile (`df = 100_000`), since $K_d$/$B_{\max}$ uncertainty is assumed to
/// come from external assay characterization rather than a specific finite in-study
/// sample size the way [`compute_constant_unbound_exposure_with_uncertainty`]'s
/// replicate-count-derived $f_u$ standard error does.
///
/// [`compute_constant_unbound_exposure_with_uncertainty`]: crate::metabolite::unbound::compute_constant_unbound_exposure_with_uncertainty
pub fn propagate_saturable_unbound_uncertainty(
    auc_unbound_point_estimate: f64,
    sensitivity: &SaturableUnboundSensitivity,
    kd: f64,
    bmax: f64,
    kd_cv_percent: f64,
    bmax_cv_percent: f64,
    alpha: f64,
) -> Result<SaturableUnboundUncertainty, String> {
    if kd <= 0.0 || bmax <= 0.0 {
        return Err("kd and bmax must be strictly positive".into());
    }
    if !kd_cv_percent.is_finite() || kd_cv_percent < 0.0 {
        return Err("kd_cv_percent must be finite and non-negative".into());
    }
    if !bmax_cv_percent.is_finite() || bmax_cv_percent < 0.0 {
        return Err("bmax_cv_percent must be finite and non-negative".into());
    }
    if !alpha.is_finite() || alpha <= 0.0 || alpha >= 0.5 {
        return Err("alpha must be in (0, 0.5)".into());
    }

    let var_kd = (kd_cv_percent / 100.0 * kd).powi(2);
    let var_bmax = (bmax_cv_percent / 100.0 * bmax).powi(2);
    let var_auc =
        sensitivity.d_auc_u_d_kd.powi(2) * var_kd + sensitivity.d_auc_u_d_bmax.powi(2) * var_bmax;
    let se = var_auc.max(0.0).sqrt();

    let z = two_sided_t_critical_value(100_000, alpha * 2.0);

    Ok(SaturableUnboundUncertainty {
        auc_unbound_point_estimate,
        auc_unbound_se: se,
        auc_unbound_ci_lower: auc_unbound_point_estimate - z * se,
        auc_unbound_ci_upper: auc_unbound_point_estimate + z * se,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metabolite::unbound::compute_saturable_unbound_profile;

    #[test]
    fn mpr_sensitivities_match_central_finite_differences() {
        let times = vec![0.0, 1.0, 2.0, 4.0, 8.0];
        let p_concs = vec![0.0, 20.0, 15.0, 8.0, 2.0];
        let m_concs = vec![0.0, 5.0, 8.0, 6.0, 3.0];
        let p_mw = 300.0;
        let m_mw = 316.0;

        let sens = evaluate_mpr_sensitivity(&times, &p_concs, &m_concs, p_mw, m_mw)
            .expect("sens succeeds");

        let h = 1e-6;
        for i in 1..times.len() {
            // Check d(MPR)/d(C_m, i)
            let mut m_hi = m_concs.clone();
            let mut m_lo = m_concs.clone();
            m_hi[i] += h;
            m_lo[i] -= h;

            let mpr_hi = compute_simple_mpr(&times, &p_concs, &m_hi, p_mw, m_mw);
            let mpr_lo = compute_simple_mpr(&times, &p_concs, &m_lo, p_mw, m_mw);
            let fd_m = (mpr_hi - mpr_lo) / (2.0 * h);

            assert!(
                (sens.d_mpr_d_metabolite_conc[i] - fd_m).abs() < 1e-8,
                "FD mismatch for dMPR/dCm at {i}"
            );

            // Check d(MPR)/d(C_p, i)
            let mut p_hi = p_concs.clone();
            let mut p_lo = p_concs.clone();
            p_hi[i] += h;
            p_lo[i] -= h;

            let mpr_p_hi = compute_simple_mpr(&times, &p_hi, &m_concs, p_mw, m_mw);
            let mpr_p_lo = compute_simple_mpr(&times, &p_lo, &m_concs, p_mw, m_mw);
            let fd_p = (mpr_p_hi - mpr_p_lo) / (2.0 * h);

            assert!(
                (sens.d_mpr_d_parent_conc[i] - fd_p).abs() < 1e-8,
                "FD mismatch for dMPR/dCp at {i}"
            );
        }
    }

    #[test]
    fn saturable_unbound_sensitivities_match_finite_differences() {
        let times = vec![0.0, 1.0, 2.0, 4.0, 8.0];
        let concs = vec![0.0, 50.0, 35.0, 15.0, 4.0];
        let params = LangmuirBindingParameters {
            kd: 10.0,
            bmax: 40.0,
        };

        let sens =
            evaluate_saturable_unbound_sensitivity(&times, &concs, &params).expect("sens succeeds");

        let h = 1e-5;
        // Check d(AUC_u)/d(Kd)
        let p_kd_hi = LangmuirBindingParameters {
            kd: params.kd + h,
            bmax: params.bmax,
        };
        let p_kd_lo = LangmuirBindingParameters {
            kd: params.kd - h,
            bmax: params.bmax,
        };
        let auc_hi = compute_saturable_unbound_profile(&times, &concs, &p_kd_hi)
            .unwrap()
            .unbound_auc_last;
        let auc_lo = compute_saturable_unbound_profile(&times, &concs, &p_kd_lo)
            .unwrap()
            .unbound_auc_last;
        let fd_kd = (auc_hi - auc_lo) / (2.0 * h);
        assert!((sens.d_auc_u_d_kd - fd_kd).abs() < 1e-6);

        // Check d(AUC_u)/d(Bmax)
        let p_b_hi = LangmuirBindingParameters {
            kd: params.kd,
            bmax: params.bmax + h,
        };
        let p_b_lo = LangmuirBindingParameters {
            kd: params.kd,
            bmax: params.bmax - h,
        };
        let auc_b_hi = compute_saturable_unbound_profile(&times, &concs, &p_b_hi)
            .unwrap()
            .unbound_auc_last;
        let auc_b_lo = compute_saturable_unbound_profile(&times, &concs, &p_b_lo)
            .unwrap()
            .unbound_auc_last;
        let fd_b = (auc_b_hi - auc_b_lo) / (2.0 * h);
        assert!((sens.d_auc_u_d_bmax - fd_b).abs() < 1e-6);
    }

    #[test]
    fn saturable_unbound_uncertainty_matches_monte_carlo_perturbation() {
        use crate::metabolite::unbound::compute_saturable_unbound_profile;
        use crate::sim_rng::Lcg;

        let times = vec![0.0, 1.0, 2.0, 4.0, 8.0, 12.0];
        let concs = vec![0.0, 60.0, 45.0, 25.0, 10.0, 3.0];
        let kd = 8.0;
        let bmax = 40.0;
        let kd_cv_percent = 10.0;
        let bmax_cv_percent = 15.0;

        let params = LangmuirBindingParameters { kd, bmax };
        let profile = compute_saturable_unbound_profile(&times, &concs, &params).unwrap();
        let sens = evaluate_saturable_unbound_sensitivity(&times, &concs, &params).unwrap();

        let analytical = propagate_saturable_unbound_uncertainty(
            profile.unbound_auc_last,
            &sens,
            kd,
            bmax,
            kd_cv_percent,
            bmax_cv_percent,
            0.05,
        )
        .unwrap();

        // Independent second-implementation check: perturb Kd/Bmax by their stated CVs
        // via many random lognormal draws, recompute AUC_u exactly (no linearization)
        // for each draw, and compare the empirical SD to the analytical delta-method SE.
        let mut rng = Lcg::new(20260829);
        let n_draws = 20_000;
        let mut samples = Vec::with_capacity(n_draws);
        for _ in 0..n_draws {
            let kd_draw = kd * (kd_cv_percent / 100.0 * rng.normal()).exp();
            let bmax_draw = bmax * (bmax_cv_percent / 100.0 * rng.normal()).exp();
            let draw_params = LangmuirBindingParameters {
                kd: kd_draw,
                bmax: bmax_draw,
            };
            let draw_profile =
                compute_saturable_unbound_profile(&times, &concs, &draw_params).unwrap();
            samples.push(draw_profile.unbound_auc_last);
        }
        let mean: f64 = samples.iter().sum::<f64>() / n_draws as f64;
        let empirical_var: f64 =
            samples.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n_draws as f64 - 1.0);
        let empirical_se = empirical_var.sqrt();

        // The delta-method linearization and lognormal-vs-normal CV parameterization
        // both introduce genuine approximation error at these CV magnitudes, so this
        // checks agreement to within 25% relative, not exact equality.
        let relative_diff = (analytical.auc_unbound_se - empirical_se).abs() / empirical_se;
        assert!(
            relative_diff < 0.25,
            "analytical SE {} vs Monte Carlo empirical SE {} (relative diff {})",
            analytical.auc_unbound_se,
            empirical_se,
            relative_diff
        );
    }

    fn compute_simple_mpr(
        times: &[f64],
        cp: &[f64],
        cm: &[f64],
        parent_mw: f64,
        metabolite_mw: f64,
    ) -> f64 {
        let mut auc_p = 0.0;
        let mut auc_m = 0.0;
        for i in 1..times.len() {
            let dt = times[i] - times[i - 1];
            auc_p += 0.5 * dt * (cp[i - 1] + cp[i]);
            auc_m += 0.5 * dt * (cm[i - 1] + cm[i]);
        }
        (auc_m / auc_p) * (parent_mw / metabolite_mw)
    }
}
