//! ICH M3(R2) / FDA "Safety Testing of Drug Metabolites" (MIST) disproportionate-metabolite
//! exposure threshold.
//!
//! ICH M3(R2) (nonclinical safety guidance) and the FDA's MIST Guidance for Industry
//! (finalized 2016, harmonized with ICH M3(R2)) define a human metabolite as
//! "disproportionate" — of potential nonclinical safety concern, triggering either a
//! demonstration that some tested species' exposure to the metabolite matches or
//! exceeds human exposure, or direct nonclinical testing of the isolated metabolite —
//! when it represents more than 10% of total drug-related exposure at steady state.
//! This threshold is defined against **steady-state** total exposure specifically
//! ([`AucBasis::SteadyStateTau`]); applying it to a single-dose or non-steady-state AUC
//! is a common analysis error this module flags rather than silently accepting.

use serde::{Deserialize, Serialize};

/// The pharmacokinetic exposure basis an AUC value represents.
///
/// The ICH M3(R2)/FDA-MIST 10% disproportionate-metabolite threshold is specifically
/// defined against steady-state total drug-related exposure — [`SteadyStateTau`](AucBasis::SteadyStateTau).
/// Applying it to `Last` or `Inf` single-dose AUC is a plausible approximation but not
/// the regulatory-defined basis; [`evaluate_mist_disproportionate_metabolite`] still
/// computes a result but attaches a warning when the basis isn't steady-state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum AucBasis {
    /// AUC(0-t), to the last quantifiable observation.
    Last,
    /// AUC(0-∞), extrapolated to infinity after a single dose.
    Inf,
    /// AUC(0-τ) at steady state — the ICH M3(R2)/FDA-MIST regulatory-relevant basis.
    SteadyStateTau,
}

/// The literature-standard ICH M3(R2)/FDA-MIST disproportionate-metabolite threshold
/// (10% of total drug-related exposure at steady state).
pub const DEFAULT_MIST_THRESHOLD_FRACTION: f64 = 0.10;

/// Result of evaluating a single metabolite's exposure against the ICH M3(R2)/FDA-MIST
/// disproportionate-metabolite threshold.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct MistDisproportionateAssessment {
    /// $\text{AUC}_M / (\text{AUC}_P + \text{AUC}_M)$ — the metabolite's fraction of
    /// total (parent + metabolite) drug-related exposure.
    pub metabolite_fraction_of_total: f64,
    /// The threshold fraction evaluated against (ICH M3(R2)/FDA-MIST default 0.10).
    pub threshold: f64,
    /// Whether the metabolite exceeds the threshold and is therefore "disproportionate"
    /// (of potential nonclinical safety concern per ICH M3(R2)/FDA-MIST).
    pub is_disproportionate: bool,
    /// The AUC basis the caller supplied.
    pub auc_basis: AucBasis,
    /// Present when `auc_basis` is not [`AucBasis::SteadyStateTau`] — a plain
    /// informational flag, not an error, since a non-steady-state approximation may
    /// still be the only data available.
    pub basis_warning: Option<String>,
}

/// Evaluates a single parent/metabolite steady-state AUC pair against the ICH
/// M3(R2)/FDA-MIST 10%-of-total-exposure disproportionate-metabolite threshold.
///
/// This is a **single-metabolite simplification**: `parent_auc_ss + metabolite_auc_ss`
/// is treated as the full "total drug-related exposure" denominator. A real
/// multi-metabolite panel (parent plus several circulating metabolites) needs the
/// caller to sum every other metabolite's AUC into `parent_auc_ss` (or, more commonly,
/// evaluate each metabolite against a shared precomputed total) before calling this
/// function — that summation is a documented caller responsibility, not something this
/// function infers.
pub fn evaluate_mist_disproportionate_metabolite(
    parent_auc_ss: f64,
    metabolite_auc_ss: f64,
    threshold_fraction: f64,
    auc_basis: AucBasis,
) -> Result<MistDisproportionateAssessment, String> {
    if !parent_auc_ss.is_finite() || !metabolite_auc_ss.is_finite() {
        return Err("parent_auc_ss and metabolite_auc_ss must be finite".into());
    }
    if parent_auc_ss < 0.0 || metabolite_auc_ss < 0.0 {
        return Err("parent_auc_ss and metabolite_auc_ss must be non-negative".into());
    }
    if !(0.0..=1.0).contains(&threshold_fraction) {
        return Err("threshold_fraction must be in [0, 1]".into());
    }
    let total = parent_auc_ss + metabolite_auc_ss;
    if total <= 0.0 {
        return Err("parent_auc_ss + metabolite_auc_ss must be strictly positive".into());
    }

    let metabolite_fraction_of_total = metabolite_auc_ss / total;
    let is_disproportionate = metabolite_fraction_of_total > threshold_fraction;
    let basis_warning = if auc_basis == AucBasis::SteadyStateTau {
        None
    } else {
        Some(format!(
            "auc_basis is {auc_basis:?}, not SteadyStateTau; the ICH M3(R2)/FDA-MIST 10% \
             disproportionate-metabolite threshold is defined against steady-state total \
             drug-related exposure — this assessment is a single-dose approximation, not the \
             regulatory-defined basis, unless both AUCs are genuinely AUC(0-tau) at steady state"
        ))
    };

    Ok(MistDisproportionateAssessment {
        metabolite_fraction_of_total,
        threshold: threshold_fraction,
        is_disproportionate,
        auc_basis,
        basis_warning,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn boundary_cases_around_the_ten_percent_threshold() {
        // Exactly at 10%: parent=90, metabolite=10 -> fraction = 0.10, not disproportionate
        // (strict inequality: the threshold itself is not flagged).
        let at_threshold =
            evaluate_mist_disproportionate_metabolite(90.0, 10.0, 0.10, AucBasis::SteadyStateTau)
                .unwrap();
        assert!((at_threshold.metabolite_fraction_of_total - 0.10).abs() < 1e-12);
        assert!(!at_threshold.is_disproportionate);

        // Just below: fraction = 9.9/109.9 ~ 0.09009 < 0.10.
        let just_below =
            evaluate_mist_disproportionate_metabolite(90.0, 9.9, 0.10, AucBasis::SteadyStateTau)
                .unwrap();
        assert!(!just_below.is_disproportionate);

        // Just above: fraction = 10.1/100.1 ~ 0.1009 > 0.10.
        let just_above =
            evaluate_mist_disproportionate_metabolite(90.0, 10.1, 0.10, AucBasis::SteadyStateTau)
                .unwrap();
        assert!(just_above.is_disproportionate);

        // Clearly above: fraction = 30/100 = 0.30.
        let clearly_above =
            evaluate_mist_disproportionate_metabolite(70.0, 30.0, 0.10, AucBasis::SteadyStateTau)
                .unwrap();
        assert!(clearly_above.is_disproportionate);
        assert!((clearly_above.metabolite_fraction_of_total - 0.30).abs() < 1e-12);
    }

    #[test]
    fn basis_warning_present_only_when_not_steady_state() {
        let ss =
            evaluate_mist_disproportionate_metabolite(90.0, 30.0, 0.10, AucBasis::SteadyStateTau)
                .unwrap();
        assert!(ss.basis_warning.is_none());

        let last =
            evaluate_mist_disproportionate_metabolite(90.0, 30.0, 0.10, AucBasis::Last).unwrap();
        assert!(last.basis_warning.is_some());

        let inf =
            evaluate_mist_disproportionate_metabolite(90.0, 30.0, 0.10, AucBasis::Inf).unwrap();
        assert!(inf.basis_warning.is_some());
    }

    #[test]
    fn rejects_invalid_input() {
        assert!(evaluate_mist_disproportionate_metabolite(
            -1.0,
            10.0,
            0.10,
            AucBasis::SteadyStateTau
        )
        .is_err());
        assert!(evaluate_mist_disproportionate_metabolite(
            0.0,
            0.0,
            0.10,
            AucBasis::SteadyStateTau
        )
        .is_err());
        assert!(evaluate_mist_disproportionate_metabolite(
            90.0,
            10.0,
            1.5,
            AucBasis::SteadyStateTau
        )
        .is_err());
        assert!(evaluate_mist_disproportionate_metabolite(
            f64::NAN,
            10.0,
            0.10,
            AucBasis::SteadyStateTau
        )
        .is_err());
    }
}
