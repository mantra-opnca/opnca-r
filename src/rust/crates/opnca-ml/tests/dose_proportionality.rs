//! Integration and property tests for Dose Proportionality analysis.

use opnca_ml::dose_proportionality::{
    evaluate_dose_curvature, evaluate_dose_proportionality, fit_power_model, DoseObservation,
    HummelCriteria, ProportionalityClassification,
};
use proptest::prelude::*;

#[test]
fn power_model_recovers_proportional_and_subproportional_data() {
    let criteria = HummelCriteria {
        lower_limit: 0.80,
        upper_limit: 1.25,
        alpha: 0.05,
    };

    // 1. Exact proportional simulation (beta = 1.0)
    let doses = [10.0, 20.0, 50.0, 100.0];
    let mut prop_obs = Vec::new();
    for (s, &d) in doses.iter().enumerate() {
        for rep in 0..4 {
            let subj = s * 4 + rep;
            let val = 4.0 * d * (1.0 + ((rep as f64) - 1.5) * 0.02);
            prop_obs.push(DoseObservation {
                subject_id: subj,
                dose: d,
                metric_value: val,
            });
        }
    }

    let fit_prop = fit_power_model(&prop_obs, &criteria).expect("fit succeeds");
    assert!((fit_prop.beta_slope - 1.0).abs() < 0.02);
    let dec_prop = evaluate_dose_proportionality(&fit_prop, 10.0, 100.0, &criteria).unwrap();
    assert!(dec_prop.is_dose_proportional);
    assert_eq!(
        dec_prop.classification,
        ProportionalityClassification::StrictlyProportional
    );

    // 2. Sub-proportional simulation (beta = 0.70, e.g. saturable absorption)
    let mut sub_obs = Vec::new();
    for (s, &d) in doses.iter().enumerate() {
        for rep in 0..4 {
            let subj = s * 4 + rep;
            let val = 4.0 * d.powf(0.70) * (1.0 + ((rep as f64) - 1.5) * 0.02);
            sub_obs.push(DoseObservation {
                subject_id: subj,
                dose: d,
                metric_value: val,
            });
        }
    }

    let fit_sub = fit_power_model(&sub_obs, &criteria).expect("fit succeeds");
    assert!((fit_sub.beta_slope - 0.70).abs() < 0.03);
    let dec_sub = evaluate_dose_proportionality(&fit_sub, 10.0, 100.0, &criteria).unwrap();
    assert!(!dec_sub.is_dose_proportional);
    assert_eq!(
        dec_sub.classification,
        ProportionalityClassification::SubProportional
    );
}

#[test]
fn dose_curvature_detects_michaelis_menten_saturation_onset() {
    // Michaelis-Menten elimination simulation where clearance saturates at high doses (yielding supra-proportionality)
    // Exposure Y = Dose / (Vmax - km_term) -> for low dose Y ~ D, for high dose Y grows faster than D
    let doses: [f64; 6] = [5.0, 10.0, 25.0, 50.0, 100.0, 200.0];
    let mut obs = Vec::new();

    for (cohort_idx, &d) in doses.iter().enumerate() {
        for s in 0..6 {
            let subj_id = cohort_idx * 6 + s;
            // Linear at low dose (5, 10, 25), saturable clearance above 50
            let factor = if d <= 25.0 {
                1.0
            } else {
                1.0 + 0.005 * (d - 25.0).powi(2)
            };
            let y = 10.0 * d * factor;
            obs.push(DoseObservation {
                subject_id: subj_id,
                dose: d,
                metric_value: y,
            });
        }
    }

    let report = evaluate_dose_curvature(&obs, 0.08).expect("curvature evaluation succeeds");

    assert_eq!(report.cohorts.len(), 6);
    // At low doses [5..10] and [10..25], local beta is ~1.0
    assert!(report.elasticity_segments[0].is_locally_proportional);
    assert!(report.elasticity_segments[1].is_locally_proportional);

    // At higher doses, beta increases (> 1.0)
    assert!(report.elasticity_segments[3].local_beta > 1.10);
    assert!(report.onset_dose_tier.is_some());
    assert_eq!(report.onset_dose_tier.unwrap(), 25.0);

    // ANOVA rejects constant dose-normalized exposure
    assert!(report.anova_p_value < 0.01);
}

proptest! {
    #[test]
    fn proptest_hummel_acceptance_boundary_consistency(
        r in 2.0f64..50.0f64,
        theta_l in 0.70f64..0.85f64,
        theta_h in 1.15f64..1.35f64,
    ) {
        let crit_lower = 1.0 + theta_l.ln() / r.ln();
        let crit_upper = 1.0 + theta_h.ln() / r.ln();

        // Any slope strictly inside [crit_lower, crit_upper] yields GMR within [theta_l, theta_h]
        let test_beta = 0.5 * (crit_lower + crit_upper);
        let gmr = r.powf(test_beta - 1.0);

        prop_assert!(gmr >= theta_l - 1e-10);
        prop_assert!(gmr <= theta_h + 1e-10);
    }
}
