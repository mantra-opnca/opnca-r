//! Presentation-boundary bundling of the CSR-standard dose-proportionality outputs.
//!
//! The power-model fit, the regulatory PASS/FAIL decision, the dose-normalized/
//! elasticity/ANOVA cross-check, and the lack-of-fit diagnostic already exist as
//! separate function results elsewhere in this module — this file only gathers them
//! into one presentation-boundary struct, computing nothing new itself, matching this
//! project's established "gathered ... only at the presentation boundary" convention
//! (see CLAUDE.md's Phase 5 write-up).

use serde::{Deserialize, Serialize};

use super::curvature::{evaluate_dose_curvature, DoseCurvatureReport};
use super::lack_of_fit::{test_power_model_lack_of_fit, LackOfFitResult};
use super::power_model::{
    evaluate_dose_proportionality, fit_power_model, DoseObservation, DoseProportionalityDecision,
    HummelCriteria, PowerModelFit,
};

/// CSR-standard bundled dose-proportionality summary: the power-model fit, the
/// regulatory decision, the dose-normalized/elasticity/ANOVA cross-check, and (when
/// replicate structure permits it) a lack-of-fit diagnostic on the power model's
/// log-log linearity assumption itself.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DoseProportionalityCsrSummary {
    pub power_model_fit: PowerModelFit,
    pub decision: DoseProportionalityDecision,
    pub curvature: DoseCurvatureReport,
    /// `None` when fewer than 2 dose levels have >= 2 replicate observations each —
    /// insufficient structure to separate lack-of-fit from pure error. A documented
    /// gap in the summary, not a silently-dropped computation.
    pub lack_of_fit: Option<LackOfFitResult>,
}

/// Compiles the CSR-standard dose-proportionality summary from raw observations,
/// orchestrating [`fit_power_model`], [`evaluate_dose_proportionality`],
/// [`evaluate_dose_curvature`], and [`test_power_model_lack_of_fit`] — each already
/// independently callable; this is a thin convenience wrapper for callers who want the
/// full CSR-standard bundle in one call.
pub fn compile_dose_proportionality_csr_summary(
    observations: &[DoseObservation],
    hummel_criteria: &HummelCriteria,
    min_dose: f64,
    max_dose: f64,
    curvature_proportionality_tolerance: f64,
    lack_of_fit_alpha: f64,
) -> Result<DoseProportionalityCsrSummary, String> {
    let power_model_fit = fit_power_model(observations, hummel_criteria)?;
    let decision =
        evaluate_dose_proportionality(&power_model_fit, min_dose, max_dose, hummel_criteria)?;
    let curvature = evaluate_dose_curvature(observations, curvature_proportionality_tolerance)?;
    let lack_of_fit =
        test_power_model_lack_of_fit(observations, &power_model_fit, lack_of_fit_alpha).ok();

    Ok(DoseProportionalityCsrSummary {
        power_model_fit,
        decision,
        curvature,
        lack_of_fit,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_obs(doses: &[f64], subjects_per_dose: usize, scale: f64) -> Vec<DoseObservation> {
        let mut obs = Vec::new();
        let mut subject_id = 0usize;
        for &d in doses {
            for s in 0..subjects_per_dose {
                obs.push(DoseObservation {
                    subject_id,
                    dose: d,
                    metric_value: scale * d * (1.0 + 0.01 * (s as f64 - 1.0)),
                });
                subject_id += 1;
            }
        }
        obs
    }

    #[test]
    fn bundles_all_components_with_replicate_structure() {
        let obs = make_obs(&[10.0, 25.0, 50.0, 100.0], 4, 2.5);
        let summary = compile_dose_proportionality_csr_summary(
            &obs,
            &HummelCriteria::default(),
            10.0,
            100.0,
            0.05,
            0.05,
        )
        .expect("summary compiles");
        assert!(summary.lack_of_fit.is_some());
        assert_eq!(summary.curvature.cohorts.len(), 4);
    }

    #[test]
    fn gracefully_omits_lack_of_fit_without_replicate_structure() {
        // One subject per dose level -> no replicate structure for lack-of-fit.
        let obs = make_obs(&[10.0, 25.0, 50.0, 100.0], 1, 2.5);
        let summary = compile_dose_proportionality_csr_summary(
            &obs,
            &HummelCriteria::default(),
            10.0,
            100.0,
            0.05,
            0.05,
        )
        .expect("summary compiles even without lack-of-fit structure");
        assert!(summary.lack_of_fit.is_none());
    }
}
