//! Unbound (free-fraction) pharmacokinetic analysis and saturable protein binding integration.
//!
//! Provides:
//! 1. **Linear / Constant Protein Binding**: $f_u = \frac{C_u}{C}$, $\text{AUC}_u = f_u \cdot \text{AUC}$, $\text{CL}_u = \frac{\text{CL}}{f_u}$, $V_{ss, u} = \frac{V_{ss}}{f_u}$.
//! 2. **Saturable Langmuir 1-Site Binding**: Exact analytical inversion of $C_{\text{total}} = C_u + \frac{B_{\max} C_u}{K_d + C_u}$ to time-varying $C_u(t)$, time-varying $f_u(t)$, and integrated non-linear unbound exposure $\text{AUC}_{u,\text{saturable}}$.

use serde::{Deserialize, Serialize};

use crate::stats_shared::two_sided_t_critical_value;

/// The in vitro assay method used to measure fraction unbound $f_u$.
///
/// Standard practice is equilibrium dialysis; bidirectional equilibrium dialysis is a
/// newer refinement improving reliability for highly-bound (low $f_u$) compounds where
/// standard equilibrium dialysis is imprecise. Recording the method (and, where
/// available, measurement precision — see [`FuMeasurement`]) reflects ICH M12's
/// emphasis on preferring measured $f_u$ over conservative default assumptions "if
/// accuracy and precision of protein binding measurement has been demonstrated."
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum FuAssayMethod {
    EquilibriumDialysis,
    EquilibriumDialysisBidirectional,
    Ultrafiltration,
    Ultracentrifugation,
    Other(String),
}

/// A measured fraction-unbound value together with its assay provenance and, where
/// available, measurement precision.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct FuMeasurement {
    /// Point estimate of $f_u$ (typically the mean across replicates).
    pub value: f64,
    /// Assay method used to obtain `value`.
    pub method: FuAssayMethod,
    /// Coefficient of variation (%) across replicate measurements, if available.
    pub cv_percent: Option<f64>,
    /// Number of replicate measurements `value` was averaged over, if available.
    pub n_replicates: Option<usize>,
}

/// Langmuir 1-site saturable plasma protein binding parameters.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct LangmuirBindingParameters {
    /// Equilibrium dissociation constant $K_d$ (concentration units, e.g. $\mu\text{M}$ or $\text{mg/L}$).
    pub kd: f64,
    /// Maximum binding capacity $B_{\max}$ (concentration units).
    pub bmax: f64,
}

/// Constant (linear) protein binding summary metrics.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ConstantUnboundSummary {
    /// Fraction unbound in plasma $f_u \in (0, 1]$.
    pub unbound_fraction: f64,
    /// Unbound exposure $\text{AUC}_u = f_u \cdot \text{AUC}_{\text{total}}$.
    pub unbound_auc: f64,
    /// Unbound maximum concentration $C_{u,\max} = f_u \cdot C_{\max}$.
    pub unbound_cmax: f64,
    /// Unbound systemic clearance $\text{CL}_u = \text{Dose} / \text{AUC}_u$ (if dose provided).
    pub unbound_clearance: Option<f64>,
    /// Unbound volume of distribution at steady state $V_{ss, u} = V_{ss} / f_u$ (if $V_{ss}$ provided).
    pub unbound_vss: Option<f64>,
}

/// Time-resolved profile and integrated exposure for saturable protein binding.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SaturableUnboundProfile {
    /// Sampling times $t$.
    pub times: Vec<f64>,
    /// Total plasma concentrations $C_{\text{total}}(t)$.
    pub total_concentrations: Vec<f64>,
    /// Free (unbound) plasma concentrations $C_u(t)$.
    pub unbound_concentrations: Vec<f64>,
    /// Time-varying unbound fractions $f_u(t) = C_u(t) / C_{\text{total}}(t)$.
    pub unbound_fractions: Vec<f64>,
    /// Exact trapezoidal integrated unbound exposure $\text{AUC}_{u,\text{saturable}}$.
    pub unbound_auc_last: f64,
    /// Peak unbound concentration $C_{u,\max}$.
    pub unbound_cmax: f64,
    /// Time of peak unbound concentration $T_{u,\max}$.
    pub unbound_tmax: f64,
    /// Linear approximation unbound exposure $f_{u,0} \cdot \text{AUC}_{\text{total}}$ at $C \to 0$.
    pub linear_approx_auc: f64,
    /// Percentage error from using a linear binding assumption rather than saturable integration.
    pub saturation_bias_pct: f64,
}

/// Solves the exact physical positive root for free concentration $C_u$ in Langmuir 1-site binding.
///
/// $$C_{\text{total}} = C_u + \frac{B_{\max} C_u}{K_d + C_u} \implies C_u^2 + (K_d + B_{\max} - C_{\text{total}}) C_u - K_d C_{\text{total}} = 0$$
pub fn solve_langmuir_unbound_concentration(total_c: f64, kd: f64, bmax: f64) -> f64 {
    if !total_c.is_finite() || !kd.is_finite() || !bmax.is_finite() || total_c <= 0.0 {
        return 0.0;
    }
    if kd <= 0.0 || bmax <= 0.0 {
        return total_c; // No binding capacity or zero affinity
    }

    let b = kd + bmax - total_c;
    let disc = b * b + 4.0 * kd * total_c;
    let cu = (-b + disc.sqrt()) / 2.0;
    cu.max(0.0).min(total_c)
}

/// Computes time-resolved unbound concentrations and integrated exposure under saturable binding.
pub fn compute_saturable_unbound_profile(
    times: &[f64],
    total_concentrations: &[f64],
    params: &LangmuirBindingParameters,
) -> Result<SaturableUnboundProfile, String> {
    let n = times.len();
    if n != total_concentrations.len() {
        return Err("times and total_concentrations arrays must have matching length".into());
    }
    if n < 2 {
        return Err("at least 2 time points required for unbound profile integration".into());
    }
    if params.kd <= 0.0 || params.bmax <= 0.0 {
        return Err("Kd and Bmax must be strictly positive".into());
    }

    let mut unbound_concs = Vec::with_capacity(n);
    let mut unbound_fractions = Vec::with_capacity(n);

    let mut max_cu = f64::NEG_INFINITY;
    let mut tmax_cu = times[0];

    for (&t, &c_tot) in times.iter().zip(total_concentrations.iter()) {
        let cu = solve_langmuir_unbound_concentration(c_tot, params.kd, params.bmax);
        let fu = if c_tot > 1e-12 {
            (cu / c_tot).clamp(0.0, 1.0)
        } else {
            params.kd / (params.kd + params.bmax) // Limit as C -> 0
        };

        if cu > max_cu {
            max_cu = cu;
            tmax_cu = t;
        }

        unbound_concs.push(cu);
        unbound_fractions.push(fu);
    }

    // Exact linear trapezoidal integration of Cu(t) and C_total(t)
    let mut auc_u = 0.0f64;
    let mut auc_tot = 0.0f64;
    for i in 1..n {
        let dt = times[i] - times[i - 1];
        if dt > 0.0 {
            auc_u += 0.5 * dt * (unbound_concs[i - 1] + unbound_concs[i]);
            auc_tot += 0.5 * dt * (total_concentrations[i - 1] + total_concentrations[i]);
        }
    }

    let fu_zero = params.kd / (params.kd + params.bmax);
    let lin_approx_auc = fu_zero * auc_tot;
    let bias_pct = if auc_u > 1e-12 {
        ((auc_u - lin_approx_auc) / auc_u) * 100.0
    } else {
        0.0
    };

    Ok(SaturableUnboundProfile {
        times: times.to_vec(),
        total_concentrations: total_concentrations.to_vec(),
        unbound_concentrations: unbound_concs,
        unbound_fractions,
        unbound_auc_last: auc_u,
        unbound_cmax: max_cu.max(0.0),
        unbound_tmax: tmax_cu,
        linear_approx_auc: lin_approx_auc,
        saturation_bias_pct: bias_pct,
    })
}

/// Computes linear/constant protein binding exposure and derived clearance/volume.
pub fn compute_constant_unbound_exposure(
    total_auc: f64,
    total_cmax: f64,
    fu: f64,
    dose: Option<f64>,
    total_vss: Option<f64>,
) -> Result<ConstantUnboundSummary, String> {
    if !total_auc.is_finite()
        || !total_cmax.is_finite()
        || !fu.is_finite()
        || total_auc <= 0.0
        || total_cmax <= 0.0
        || fu <= 0.0
        || fu > 1.0
    {
        return Err("valid positive total AUC, Cmax, and fu in (0, 1] required".into());
    }

    let auc_u = fu * total_auc;
    let cmax_u = fu * total_cmax;

    let cl_u = dose.and_then(|d| {
        if d > 0.0 && auc_u > 0.0 {
            Some(d / auc_u)
        } else {
            None
        }
    });

    let vss_u = total_vss.and_then(|v| if v > 0.0 { Some(v / fu) } else { None });

    Ok(ConstantUnboundSummary {
        unbound_fraction: fu,
        unbound_auc: auc_u,
        unbound_cmax: cmax_u,
        unbound_clearance: cl_u,
        unbound_vss: vss_u,
    })
}

/// Linear/constant protein binding summary with $f_u$-measurement-uncertainty
/// propagated into the unbound AUC/Cmax confidence intervals.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ConstantUnboundSummaryWithCi {
    /// Fraction unbound in plasma $f_u \in (0, 1]$ (the point estimate, `fu.value`).
    pub unbound_fraction: f64,
    /// Unbound exposure $\text{AUC}_u = f_u \cdot \text{AUC}_{\text{total}}$.
    pub unbound_auc: f64,
    /// Unbound maximum concentration $C_{u,\max} = f_u \cdot C_{\max}$.
    pub unbound_cmax: f64,
    /// Unbound systemic clearance $\text{CL}_u = \text{Dose} / \text{AUC}_u$ (if dose provided).
    pub unbound_clearance: Option<f64>,
    /// Unbound volume of distribution at steady state $V_{ss, u} = V_{ss} / f_u$ (if $V_{ss}$ provided).
    pub unbound_vss: Option<f64>,
    /// Lower bound of the $(1 - 2\alpha)$ confidence interval for $\text{AUC}_u$.
    pub unbound_auc_ci_lower: f64,
    /// Upper bound of the $(1 - 2\alpha)$ confidence interval for $\text{AUC}_u$.
    pub unbound_auc_ci_upper: f64,
    /// Lower bound of the $(1 - 2\alpha)$ confidence interval for $C_{u,\max}$.
    pub unbound_cmax_ci_lower: f64,
    /// Upper bound of the $(1 - 2\alpha)$ confidence interval for $C_{u,\max}$.
    pub unbound_cmax_ci_upper: f64,
    /// Assay method the $f_u$ point estimate was obtained by.
    pub fu_method: FuAssayMethod,
}

/// Computes linear/constant protein binding exposure with $f_u$-measurement uncertainty
/// propagated into the unbound AUC/Cmax confidence intervals.
///
/// $\text{AUC}_u = \text{AUC}_{\text{total}} \cdot f_u$ is an **exact** linear function
/// of $f_u$ (with $\text{AUC}_{\text{total}}$ treated as fixed/known — this function
/// propagates only $f_u$'s measurement uncertainty, not the total-exposure NCA
/// estimate's own uncertainty), so $\text{Var}(\text{AUC}_u) = \text{AUC}_{\text{total}}^2
/// \cdot \text{Var}(f_u)$ exactly — this is not a delta-method approximation, unlike
/// [`crate::metabolite::gradients::propagate_saturable_unbound_uncertainty`]'s nonlinear
/// Kd/Bmax propagation. $f_u$'s standard error is derived from its reported replicate
/// coefficient of variation: $\text{SE}(f_u) = (\text{cv\%}/100 \cdot f_u) /
/// \sqrt{n_{\text{replicates}}}$, i.e. `cv_percent` is interpreted as the CV of
/// individual replicate measurements, not already a standard error.
///
/// Returns `Err` when `fu.cv_percent` or `fu.n_replicates` is `None` — per this
/// project's standing principle of never fabricating precision that isn't there, a
/// degenerate zero-width CI would misleadingly imply exact knowledge of $f_u$. Callers
/// without replicate precision information should use [`compute_constant_unbound_exposure`]
/// instead, which reports only the point estimate.
pub fn compute_constant_unbound_exposure_with_uncertainty(
    total_auc: f64,
    total_cmax: f64,
    fu: &FuMeasurement,
    dose: Option<f64>,
    total_vss: Option<f64>,
    alpha: f64,
) -> Result<ConstantUnboundSummaryWithCi, String> {
    let base = compute_constant_unbound_exposure(total_auc, total_cmax, fu.value, dose, total_vss)?;

    let cv_percent = fu
        .cv_percent
        .ok_or("fu.cv_percent is required to propagate unbound-exposure uncertainty")?;
    let n_replicates = fu
        .n_replicates
        .ok_or("fu.n_replicates is required to propagate unbound-exposure uncertainty")?;
    if !cv_percent.is_finite() || cv_percent < 0.0 {
        return Err("fu.cv_percent must be finite and non-negative".into());
    }
    if n_replicates == 0 {
        return Err("fu.n_replicates must be at least 1".into());
    }
    if !alpha.is_finite() || alpha <= 0.0 || alpha >= 0.5 {
        return Err("alpha must be in (0, 0.5)".into());
    }

    let se_fu = (cv_percent / 100.0 * fu.value) / (n_replicates as f64).sqrt();
    let df = n_replicates.saturating_sub(1);
    let t_crit = two_sided_t_critical_value(df, alpha * 2.0);

    let se_auc_u = total_auc.abs() * se_fu;
    let se_cmax_u = total_cmax.abs() * se_fu;

    Ok(ConstantUnboundSummaryWithCi {
        unbound_fraction: base.unbound_fraction,
        unbound_auc: base.unbound_auc,
        unbound_cmax: base.unbound_cmax,
        unbound_clearance: base.unbound_clearance,
        unbound_vss: base.unbound_vss,
        unbound_auc_ci_lower: base.unbound_auc - t_crit * se_auc_u,
        unbound_auc_ci_upper: base.unbound_auc + t_crit * se_auc_u,
        unbound_cmax_ci_lower: base.unbound_cmax - t_crit * se_cmax_u,
        unbound_cmax_ci_upper: base.unbound_cmax + t_crit * se_cmax_u,
        fu_method: fu.method.clone(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn langmuir_solver_round_trips_exact_reconstruction() {
        let kd = 5.0;
        let bmax = 50.0;
        let test_c_totals = vec![0.1, 1.0, 10.0, 50.0, 100.0, 500.0];

        for &c_tot in &test_c_totals {
            let cu = solve_langmuir_unbound_concentration(c_tot, kd, bmax);
            let reconstructed_tot = cu + (bmax * cu) / (kd + cu);
            assert!(
                (reconstructed_tot - c_tot).abs() < 1e-10,
                "Failed roundtrip for C_total = {c_tot}: got cu = {cu}, recon = {reconstructed_tot}"
            );
        }
    }

    #[test]
    fn saturable_unbound_profile_captures_saturation_bias() {
        let times = vec![0.0, 1.0, 2.0, 4.0, 8.0, 12.0];
        let concs = vec![0.0, 80.0, 60.0, 30.0, 10.0, 2.0]; // Reaches 80, high relative to Bmax=50
        let params = LangmuirBindingParameters {
            kd: 5.0,
            bmax: 50.0,
        };

        let profile = compute_saturable_unbound_profile(&times, &concs, &params)
            .expect("profile computation succeeds");

        assert!(profile.unbound_auc_last > profile.linear_approx_auc);
        assert!(profile.saturation_bias_pct > 20.0); // Substantial saturation increase in free AUC
    }

    #[test]
    fn unbound_uncertainty_requires_precision_metadata() {
        let fu_no_cv = FuMeasurement {
            value: 0.05,
            method: FuAssayMethod::EquilibriumDialysis,
            cv_percent: None,
            n_replicates: Some(3),
        };
        assert!(compute_constant_unbound_exposure_with_uncertainty(
            200.0, 20.0, &fu_no_cv, None, None, 0.05
        )
        .is_err());

        let fu_no_n = FuMeasurement {
            value: 0.05,
            method: FuAssayMethod::EquilibriumDialysis,
            cv_percent: Some(10.0),
            n_replicates: None,
        };
        assert!(compute_constant_unbound_exposure_with_uncertainty(
            200.0, 20.0, &fu_no_n, None, None, 0.05
        )
        .is_err());
    }

    #[test]
    fn unbound_uncertainty_ci_width_is_monotone_in_precision() {
        let base_point = compute_constant_unbound_exposure(200.0, 20.0, 0.05, None, None).unwrap();

        let low_cv = FuMeasurement {
            value: 0.05,
            method: FuAssayMethod::EquilibriumDialysis,
            cv_percent: Some(5.0),
            n_replicates: Some(6),
        };
        let high_cv = FuMeasurement {
            value: 0.05,
            method: FuAssayMethod::EquilibriumDialysis,
            cv_percent: Some(30.0),
            n_replicates: Some(6),
        };
        let few_replicates = FuMeasurement {
            value: 0.05,
            method: FuAssayMethod::EquilibriumDialysis,
            cv_percent: Some(5.0),
            n_replicates: Some(2),
        };

        let r_low = compute_constant_unbound_exposure_with_uncertainty(
            200.0, 20.0, &low_cv, None, None, 0.05,
        )
        .unwrap();
        let r_high = compute_constant_unbound_exposure_with_uncertainty(
            200.0, 20.0, &high_cv, None, None, 0.05,
        )
        .unwrap();
        let r_few = compute_constant_unbound_exposure_with_uncertainty(
            200.0,
            20.0,
            &few_replicates,
            None,
            None,
            0.05,
        )
        .unwrap();

        // Same point estimate as the non-uncertainty function, regardless of precision.
        assert!((r_low.unbound_auc - base_point.unbound_auc).abs() < 1e-10);
        assert!((r_high.unbound_auc - base_point.unbound_auc).abs() < 1e-10);

        let width =
            |r: &ConstantUnboundSummaryWithCi| r.unbound_auc_ci_upper - r.unbound_auc_ci_lower;
        assert!(
            width(&r_high) > width(&r_low),
            "higher CV% must widen the CI"
        );
        assert!(
            width(&r_few) > width(&r_low),
            "fewer replicates must widen the CI"
        );
    }
}
