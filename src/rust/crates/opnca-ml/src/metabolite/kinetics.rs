//! Rate-limiting kinetics and flip-flop disposition diagnostics.
//!
//! Diagnoses whether a metabolite exhibits:
//! - **Elimination-rate limited disposition**: $\lambda_{z, M} < \lambda_{z, P}$ (metabolite is eliminated slower than parent; observed terminal phase reflects true metabolite clearance).
//! - **Formation-rate limited disposition ("flip-flop kinetics")**: $\lambda_{z, M} \approx \lambda_{z, P}$ (metabolite is eliminated faster than formed; observed terminal slope mirrors parent disposition rate).

use serde::{Deserialize, Serialize};

use crate::stats_shared::two_sided_student_t_p_value;

/// Classification of metabolite kinetic rate-limiting disposition.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum RateLimitingKinetics {
    /// True metabolite disposition observable (metabolite clearance slower than formation).
    EliminationRateLimited,
    /// Formation-rate limited / flip-flop kinetics (metabolite clearance faster than formation; terminal phase governed by parent).
    FormationRateLimited,
    /// Indeterminate or conflicting rates.
    Indeterminate,
}

/// Subject-level flip-flop and terminal rate constant diagnostic result.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct FlipFlopDiagnostic {
    /// Parent drug terminal elimination rate constant $\lambda_{z, P}$ ($h^{-1}$).
    pub lambda_z_parent: f64,
    /// Metabolite terminal elimination rate constant $\lambda_{z, M}$ ($h^{-1}$).
    pub lambda_z_metabolite: f64,
    /// Parent drug terminal half-life $t_{1/2, P}$ ($h$).
    pub half_life_parent: f64,
    /// Metabolite terminal half-life $t_{1/2, M}$ ($h$).
    pub half_life_metabolite: f64,
    /// Relative rate constant difference $|\lambda_{z, M} - \lambda_{z, P}| / \max(\lambda_{z, M}, \lambda_{z, P})$.
    pub relative_rate_difference: f64,
    /// Diagnostic classification.
    pub rate_limiting_kinetics: RateLimitingKinetics,
}

/// Cohort-level statistical test report on parent vs metabolite terminal rate constants.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CohortKineticsReport {
    /// Cohort mean parent terminal rate constant $\bar{\lambda}_{z, P}$.
    pub mean_lambda_z_parent: f64,
    /// Cohort mean metabolite terminal rate constant $\bar{\lambda}_{z, M}$.
    pub mean_lambda_z_metabolite: f64,
    /// Paired t-statistic testing $H_0: \lambda_{z, M} = \lambda_{z, P}$.
    pub paired_t_statistic: f64,
    /// Two-sided p-value for paired slope equality.
    pub p_value_equality: f64,
    /// Proportion of subjects exhibiting formation-rate limited (flip-flop) kinetics.
    pub flip_flop_prevalence: f64,
    /// Number of paired profiles evaluated.
    pub n_profiles: usize,
}

/// Diagnoses single-subject metabolite rate-limiting kinetics.
pub fn diagnose_metabolite_kinetics(
    lambda_z_parent: f64,
    lambda_z_metabolite: f64,
    flip_flop_rel_tol: f64,
) -> Result<FlipFlopDiagnostic, String> {
    if !lambda_z_parent.is_finite()
        || !lambda_z_metabolite.is_finite()
        || lambda_z_parent <= 0.0
        || lambda_z_metabolite <= 0.0
    {
        return Err("rate constants must be strictly positive and finite".into());
    }

    let t_half_p = std::f64::consts::LN_2 / lambda_z_parent;
    let t_half_m = std::f64::consts::LN_2 / lambda_z_metabolite;

    let max_rate = lambda_z_parent.max(lambda_z_metabolite);
    let rel_diff = (lambda_z_metabolite - lambda_z_parent).abs() / max_rate;

    let kinetics = if rel_diff <= flip_flop_rel_tol {
        RateLimitingKinetics::FormationRateLimited
    } else if lambda_z_metabolite < lambda_z_parent {
        RateLimitingKinetics::EliminationRateLimited
    } else {
        RateLimitingKinetics::Indeterminate
    };

    Ok(FlipFlopDiagnostic {
        lambda_z_parent,
        lambda_z_metabolite,
        half_life_parent: t_half_p,
        half_life_metabolite: t_half_m,
        relative_rate_difference: rel_diff,
        rate_limiting_kinetics: kinetics,
    })
}

/// Evaluates cohort-wide paired terminal slopes to detect flip-flop kinetics prevalence.
pub fn diagnose_cohort_metabolite_kinetics(
    parent_lambdas: &[f64],
    metabolite_lambdas: &[f64],
    flip_flop_rel_tol: f64,
) -> Result<CohortKineticsReport, String> {
    let n = parent_lambdas.len();
    if n != metabolite_lambdas.len() {
        return Err("parent and metabolite lambda_z slices must have matching length".into());
    }

    let valid: Vec<(f64, f64)> = parent_lambdas
        .iter()
        .zip(metabolite_lambdas.iter())
        .filter(|(&lp, &lm)| lp.is_finite() && lm.is_finite() && lp > 0.0 && lm > 0.0)
        .map(|(&lp, &lm)| (lp, lm))
        .collect();

    let m = valid.len();
    if m < 3 {
        return Err("at least 3 valid pairs required for cohort kinetics assessment".into());
    }

    let mf = m as f64;
    let sum_p: f64 = valid.iter().map(|&(lp, _)| lp).sum();
    let sum_m: f64 = valid.iter().map(|&(_, lm)| lm).sum();
    let mean_p = sum_p / mf;
    let mean_m = sum_m / mf;

    let diffs: Vec<f64> = valid.iter().map(|&(lp, lm)| lm - lp).collect();
    let mean_diff = diffs.iter().sum::<f64>() / mf;
    let var_diff = diffs.iter().map(|&d| (d - mean_diff).powi(2)).sum::<f64>() / ((m - 1) as f64);
    let se_diff = (var_diff / mf).sqrt();

    let t_stat = if se_diff > 0.0 {
        mean_diff / se_diff
    } else {
        0.0
    };
    let df = m - 1;
    let p_val = two_sided_student_t_p_value(t_stat.abs(), df);

    let flip_flop_count = valid
        .iter()
        .filter(|&&(lp, lm)| {
            let max_r = lp.max(lm);
            (lm - lp).abs() / max_r <= flip_flop_rel_tol
        })
        .count();

    let prevalence = (flip_flop_count as f64) / mf;

    Ok(CohortKineticsReport {
        mean_lambda_z_parent: mean_p,
        mean_lambda_z_metabolite: mean_m,
        paired_t_statistic: t_stat,
        p_value_equality: p_val,
        flip_flop_prevalence: prevalence,
        n_profiles: m,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flip_flop_diagnostics_correctly_distinguishes_cases() {
        // Case 1: True metabolite disposition (metabolite lambda_z = 0.05, parent lambda_z = 0.20)
        let diag1 = diagnose_metabolite_kinetics(0.20, 0.05, 0.10).unwrap();
        assert_eq!(
            diag1.rate_limiting_kinetics,
            RateLimitingKinetics::EliminationRateLimited
        );

        // Case 2: Flip-flop kinetics (metabolite lambda_z = 0.195, parent lambda_z = 0.20)
        let diag2 = diagnose_metabolite_kinetics(0.20, 0.195, 0.10).unwrap();
        assert_eq!(
            diag2.rate_limiting_kinetics,
            RateLimitingKinetics::FormationRateLimited
        );
    }
}
