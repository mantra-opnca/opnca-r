//! Metabolite-to-parent exposure ratios and formation clearance analysis.
//!
//! Evaluates molecular-weight normalized exposure ratios:
//!
//! $$\text{MPR}_{\text{AUC}} = \frac{\text{AUC}_{M} / \text{MW}_M}{\text{AUC}_{P} / \text{MW}_P}, \qquad \text{MPR}_{C_{\max}} = \frac{C_{\max, M} / \text{MW}_M}{C_{\max, P} / \text{MW}_P}$$
//!
//! and delta-method confidence intervals across subjects.

use serde::{Deserialize, Serialize};

use crate::stats_shared::two_sided_t_critical_value;

/// Paired pharmacokinetic exposure values for parent drug and a metabolite.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ParentMetabolitePair {
    /// Subject identifier.
    pub subject_id: usize,
    /// Parent drug AUC ($\text{AUC}_{\text{last}}$ or $\text{AUC}_\infty$).
    pub parent_auc: f64,
    /// Metabolite AUC.
    pub metabolite_auc: f64,
    /// Parent drug $C_{\max}$.
    pub parent_cmax: f64,
    /// Metabolite $C_{\max}$.
    pub metabolite_cmax: f64,
    /// Parent molecular weight (g/mol).
    pub parent_mw: f64,
    /// Metabolite molecular weight (g/mol).
    pub metabolite_mw: f64,
    /// Parent administered dose amount (optional, for formation clearance estimation).
    pub parent_dose: Option<f64>,
}

/// Summary report of parent-to-metabolite exposure ratios.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct MetaboliteRatioSummary {
    /// Geometric mean of the molecular-weight adjusted AUC ratio ($\text{MPR}_{\text{AUC}}$).
    pub geometric_mean_mpr_auc: f64,
    /// Lower bound of the $(1 - 2\alpha)$ confidence interval for $\text{MPR}_{\text{AUC}}$ (e.g. 90% CI).
    pub mpr_auc_ci_lower: f64,
    /// Upper bound of the $(1 - 2\alpha)$ confidence interval for $\text{MPR}_{\text{AUC}}$ (e.g. 90% CI).
    pub mpr_auc_ci_upper: f64,
    /// Geometric mean of the molecular-weight adjusted $C_{\max}$ ratio ($\text{MPR}_{C_{\max}}$).
    pub geometric_mean_mpr_cmax: f64,
    /// Lower bound of the $(1 - 2\alpha)$ confidence interval for $\text{MPR}_{C_{\max}}$.
    pub mpr_cmax_ci_lower: f64,
    /// Upper bound of the $(1 - 2\alpha)$ confidence interval for $\text{MPR}_{C_{\max}}$.
    pub mpr_cmax_ci_upper: f64,
    /// Apparent metabolic formation clearance $\text{CL}_{\text{form}, M}$ (if dose provided).
    pub apparent_formation_clearance: Option<f64>,
    /// Number of paired profiles evaluated.
    pub n_pairs: usize,
}

/// Computes molecular-weight adjusted metabolite-to-parent exposure ratios and confidence intervals.
pub fn compute_metabolite_ratios(
    pairs: &[ParentMetabolitePair],
    alpha: f64,
) -> Result<MetaboliteRatioSummary, String> {
    let valid: Vec<&ParentMetabolitePair> = pairs
        .iter()
        .filter(|p| {
            p.parent_auc.is_finite()
                && p.metabolite_auc.is_finite()
                && p.parent_cmax.is_finite()
                && p.metabolite_cmax.is_finite()
                && p.parent_mw.is_finite()
                && p.metabolite_mw.is_finite()
                && p.parent_auc > 0.0
                && p.metabolite_auc > 0.0
                && p.parent_cmax > 0.0
                && p.metabolite_cmax > 0.0
                && p.parent_mw > 0.0
                && p.metabolite_mw > 0.0
        })
        .collect();

    let n = valid.len();
    if n == 0 {
        return Err("no valid parent-metabolite pairs found".into());
    }

    let mut log_mpr_auc = Vec::with_capacity(n);
    let mut log_mpr_cmax = Vec::with_capacity(n);
    let mut form_clearances = Vec::new();

    for p in &valid {
        let mw_ratio = p.parent_mw / p.metabolite_mw;
        let mpr_auc = (p.metabolite_auc / p.parent_auc) * mw_ratio;
        let mpr_cmax = (p.metabolite_cmax / p.parent_cmax) * mw_ratio;

        log_mpr_auc.push(mpr_auc.ln());
        log_mpr_cmax.push(mpr_cmax.ln());

        if let Some(dose) = p.parent_dose {
            if dose > 0.0 {
                // Apparent formation clearance CL_form = (Dose_parent * MPR_AUC) / AUC_parent
                let cl_form = (dose * mpr_auc) / p.parent_auc;
                form_clearances.push(cl_form);
            }
        }
    }

    let nf = n as f64;
    let mean_log_auc = log_mpr_auc.iter().sum::<f64>() / nf;
    let mean_log_cmax = log_mpr_cmax.iter().sum::<f64>() / nf;

    let var_log_auc = if n > 1 {
        log_mpr_auc
            .iter()
            .map(|&v| (v - mean_log_auc).powi(2))
            .sum::<f64>()
            / ((n - 1) as f64)
    } else {
        0.0
    };
    let var_log_cmax = if n > 1 {
        log_mpr_cmax
            .iter()
            .map(|&v| (v - mean_log_cmax).powi(2))
            .sum::<f64>()
            / ((n - 1) as f64)
    } else {
        0.0
    };

    let se_log_auc = (var_log_auc / nf).sqrt();
    let se_log_cmax = (var_log_cmax / nf).sqrt();

    let t_crit = two_sided_t_critical_value(n.saturating_sub(1), alpha * 2.0);

    let gmr_auc = mean_log_auc.exp();
    let gmr_auc_lower = (mean_log_auc - t_crit * se_log_auc).exp();
    let gmr_auc_upper = (mean_log_auc + t_crit * se_log_auc).exp();

    let gmr_cmax = mean_log_cmax.exp();
    let gmr_cmax_lower = (mean_log_cmax - t_crit * se_log_cmax).exp();
    let gmr_cmax_upper = (mean_log_cmax + t_crit * se_log_cmax).exp();

    let mean_form_cl = if !form_clearances.is_empty() {
        let sum: f64 = form_clearances.iter().sum();
        Some(sum / (form_clearances.len() as f64))
    } else {
        None
    };

    Ok(MetaboliteRatioSummary {
        geometric_mean_mpr_auc: gmr_auc,
        mpr_auc_ci_lower: gmr_auc_lower,
        mpr_auc_ci_upper: gmr_auc_upper,
        geometric_mean_mpr_cmax: gmr_cmax,
        mpr_cmax_ci_lower: gmr_cmax_lower,
        mpr_cmax_ci_upper: gmr_cmax_upper,
        apparent_formation_clearance: mean_form_cl,
        n_pairs: n,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metabolite_ratio_recovers_known_mpr() {
        // Parent MW = 300, Metabolite MW = 316 (hydroxylation)
        // Parent AUC = 100, Metabolite AUC = 25
        // Expected MPR = (25 / 100) * (300 / 316) = 0.25 * 0.949367 = 0.2373418
        let pair = ParentMetabolitePair {
            subject_id: 1,
            parent_auc: 100.0,
            metabolite_auc: 25.0,
            parent_cmax: 10.0,
            metabolite_cmax: 2.0,
            parent_mw: 300.0,
            metabolite_mw: 316.0,
            parent_dose: Some(100.0),
        };

        let summary = compute_metabolite_ratios(&[pair], 0.05).expect("ratio compute succeeds");
        assert!((summary.geometric_mean_mpr_auc - (25.0 / 100.0 * 300.0 / 316.0)).abs() < 1e-10);
        assert!((summary.geometric_mean_mpr_cmax - (2.0 / 10.0 * 300.0 / 316.0)).abs() < 1e-10);
    }
}
