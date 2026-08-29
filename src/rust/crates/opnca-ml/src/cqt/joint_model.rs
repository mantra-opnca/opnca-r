//! Joint (pooled active + placebo) concentration-QTc model with an explicit treatment
//! fixed effect.
//!
//! The 2018 IQ-CSRC white paper's own preferred model form fits active and placebo
//! (or time-matched control) data together in a single mixed-effects model with a
//! `treatment_active` fixed-effect indicator, whose coefficient directly tests whether
//! there is a non-concentration-mediated ("intercept-shift") effect — e.g. a genuine
//! placebo/diurnal effect not explained by drug exposure. This is a deliberate
//! alternative to [`super::model::compute_placebo_corrected_delta_delta`]'s time-matched
//! pairwise subtraction, which removes that same effect by construction *before*
//! fitting rather than estimating it. Both approaches are retained in this crate and are
//! **not** numerically equivalent in general.

use serde::{Deserialize, Serialize};

use super::model::{
    append_categorical_time_columns, fit_gls_random_intercept, CqtModelConfig, CqtModelFit,
    TimeCovariateMode,
};

/// A single observation for the joint pooled active/placebo concentration-QTc model.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CqtJointObservation {
    /// Subject identifier.
    pub subject_id: usize,
    /// Whether this observation is from the active-treatment arm/period (`true`) or the
    /// placebo/control arm/period (`false`).
    pub treatment_active: bool,
    /// Plasma drug concentration (zero for placebo observations, in the usual design).
    pub concentration: f64,
    /// Baseline-adjusted change from baseline QTc ($\Delta\text{QTc}$).
    pub delta_qtc: f64,
    /// Optional nominal or actual sampling time (hours).
    pub time: Option<f64>,
}

/// Fits the joint pooled concentration-QTc model with an explicit `treatment_active`
/// fixed effect: `delta_qtc ~ intercept + treatment_active + concentration [+ categorical
/// time]`, random subject intercept, via the same generalized GLS machinery
/// [`super::model::fit_cqt_model`] uses.
///
/// The returned [`CqtModelFit`]'s `fixed_effect_names`/`fixed_effect_estimates`/
/// `fixed_effect_cov` carry the `treatment_active` coefficient (its estimate, SE via
/// `fixed_effect_cov`'s diagonal, and p-value derivable the same way `p_value_slope` is
/// derived for the concentration term) — this is the coefficient that tests the
/// non-concentration-mediated placebo effect the white paper calls for. `intercept` and
/// `slope` on the returned fit continue to describe the intercept and concentration
/// coefficients specifically, matching [`CqtModelFit`]'s documented convention.
pub fn fit_cqt_joint_model(
    observations: &[CqtJointObservation],
    config: &CqtModelConfig,
) -> Result<CqtModelFit, String> {
    let valid: Vec<&CqtJointObservation> = observations
        .iter()
        .filter(|o| {
            o.concentration.is_finite()
                && o.delta_qtc.is_finite()
                && o.concentration >= 0.0
                && o.time.is_none_or(|t| t.is_finite())
        })
        .collect();

    if valid.len() < 5 {
        return Err("at least 5 valid observations required to fit the joint C-QT model".into());
    }

    let has_active = valid.iter().any(|o| o.treatment_active);
    let has_placebo = valid.iter().any(|o| !o.treatment_active);
    if !has_active || !has_placebo {
        return Err(
            "the joint model requires both treatment_active=true and treatment_active=false observations"
                .into(),
        );
    }

    let mut column_names = vec![
        "intercept".to_string(),
        "concentration".to_string(),
        "treatment_active".to_string(),
    ];
    let mut design: Vec<Vec<f64>> = valid
        .iter()
        .map(|o| {
            vec![
                1.0,
                o.concentration,
                if o.treatment_active { 1.0 } else { 0.0 },
            ]
        })
        .collect();

    if let TimeCovariateMode::Categorical {
        bin_tolerance_hours,
    } = config.time_covariate
    {
        let times: Vec<Option<f64>> = valid.iter().map(|o| o.time).collect();
        append_categorical_time_columns(
            &times,
            bin_tolerance_hours,
            &mut column_names,
            &mut design,
        )?;
    }

    let y: Vec<f64> = valid.iter().map(|o| o.delta_qtc).collect();
    let subject_ids: Vec<usize> = valid.iter().map(|o| o.subject_id).collect();
    fit_gls_random_intercept(column_names, design, &y, &subject_ids)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn joint_model_recovers_known_treatment_intercept_shift() {
        // True concentration effect plus a genuine, non-concentration-mediated
        // treatment-arm intercept shift (e.g. a real placebo/vehicle effect) injected
        // directly into the active arm's intercept.
        let true_b0 = 1.0;
        let true_b1 = 0.05;
        let true_treatment_shift = 2.5;
        let mut obs = Vec::new();
        for s in 0..16usize {
            let b_i = ((s as f64) - 7.5) * 0.1;
            // Placebo arm: concentration = 0, no treatment shift.
            obs.push(CqtJointObservation {
                subject_id: s,
                treatment_active: false,
                concentration: 0.0,
                delta_qtc: true_b0 + b_i,
                time: None,
            });
            // Active arm across a concentration range, with the injected shift.
            for &c in &[10.0, 30.0, 60.0, 100.0] {
                obs.push(CqtJointObservation {
                    subject_id: s,
                    treatment_active: true,
                    concentration: c,
                    delta_qtc: true_b0 + true_treatment_shift + true_b1 * c + b_i,
                    time: None,
                });
            }
        }

        let fit = fit_cqt_joint_model(&obs, &CqtModelConfig::default()).expect("fit succeeds");
        assert_eq!(
            fit.fixed_effect_names,
            vec!["intercept", "concentration", "treatment_active"]
        );
        let treatment_idx = fit
            .fixed_effect_names
            .iter()
            .position(|n| n == "treatment_active")
            .unwrap();
        let treatment_estimate = fit.fixed_effect_estimates[treatment_idx];
        assert!(
            (treatment_estimate - true_treatment_shift).abs() < 0.3,
            "treatment_estimate={treatment_estimate}"
        );
        assert!((fit.slope - true_b1).abs() < 0.01);
    }

    #[test]
    fn joint_model_requires_both_arms_present() {
        let obs = vec![
            CqtJointObservation {
                subject_id: 0,
                treatment_active: true,
                concentration: 10.0,
                delta_qtc: 2.0,
                time: None,
            },
            CqtJointObservation {
                subject_id: 1,
                treatment_active: true,
                concentration: 20.0,
                delta_qtc: 3.0,
                time: None,
            },
        ];
        assert!(fit_cqt_joint_model(&obs, &CqtModelConfig::default()).is_err());
    }
}
