//! Integration and property tests for Concentration-QTc (C-QT) modeling.

use opnca_ml::cqt::{
    apply_rate_correction_batch, check_baseline_rate_correction, correct_qt,
    estimate_individual_qtc_exponent, evaluate_cqt_at_cmax, evaluate_cqt_diagnostics,
    fit_cqt_model, CqtModelConfig, CqtObservation, RateCorrectionMethod,
};
use proptest::prelude::*;

#[test]
fn rate_correction_monotonicity_and_identities() {
    let qt = 420.0;
    // At 60 bpm, RR = 1000 ms; all correction formulas yield raw QT
    let rr_60 = 1000.0;
    assert!((correct_qt(qt, rr_60, RateCorrectionMethod::Fridericia) - qt).abs() < 1e-10);
    assert!((correct_qt(qt, rr_60, RateCorrectionMethod::Bazett) - qt).abs() < 1e-10);
    assert!((correct_qt(qt, rr_60, RateCorrectionMethod::Framingham) - qt).abs() < 1e-10);
    assert!((correct_qt(qt, rr_60, RateCorrectionMethod::Hodges) - qt).abs() < 1e-10);

    // At 100 bpm (RR = 600 ms), Bazett > Fridericia (known mathematical overcorrection of Bazett)
    let rr_100 = 600.0;
    let qtc_b = correct_qt(qt, rr_100, RateCorrectionMethod::Bazett);
    let qtc_f = correct_qt(qt, rr_100, RateCorrectionMethod::Fridericia);
    assert!(qtc_b > qtc_f);
}

#[test]
fn batch_rate_correction_matches_scalar() {
    use ndarray::array;
    let qt = array![[380.0, 400.0], [420.0, 440.0]];
    let rr = array![[800.0, 1000.0], [750.0, 1200.0]];

    let qtc = apply_rate_correction_batch(&qt, &rr, RateCorrectionMethod::Fridericia);

    for r in 0..2 {
        for c in 0..2 {
            let expected = correct_qt(qt[[r, c]], rr[[r, c]], RateCorrectionMethod::Fridericia);
            assert!((qtc[[r, c]] - expected).abs() < 1e-10);
        }
    }
}

#[test]
fn cqt_lme_recovers_synthetic_parameters_and_assesses_ich_e14() {
    // 20 subjects, 6 nominal timepoints
    let true_beta0 = 1.2;
    let true_beta1 = 0.045; // ms per ng/mL
    let n_subjects = 20;
    let conc_levels = [0.0, 15.0, 30.0, 60.0, 120.0, 200.0];
    let times = [0.0, 0.5, 1.0, 2.0, 4.0, 8.0];

    let mut observations = Vec::new();
    for s in 0..n_subjects {
        // Random intercept ~ N(0, 1.5)
        let b_i = ((s as f64) - 9.5) * 0.15;
        for (&c, &t) in conc_levels.iter().zip(times.iter()) {
            let delta = true_beta0 + true_beta1 * c + b_i;
            observations.push(CqtObservation {
                subject_id: s,
                concentration: c,
                delta_qtc: delta,
                time: Some(t),
            });
        }
    }

    let config = CqtModelConfig {
        alpha: 0.05,
        target_threshold_ms: 10.0,
        ..CqtModelConfig::default()
    };

    let fit = fit_cqt_model(&observations, &config).expect("fit succeeds");

    assert!((fit.intercept - true_beta0).abs() < 0.05);
    assert!((fit.slope - true_beta1).abs() < 0.005);
    assert!(fit.p_value_slope < 1e-4);

    // Predict at therapeutic Cmax = 80 ng/mL -> Expected ~ 1.2 + 0.045 * 80 = 4.8 ms
    let (th_pred, supra_pred) = evaluate_cqt_at_cmax(&fit, 80.0, Some(160.0), &config);

    assert!((th_pred.predicted_delta_qtc - 4.8).abs() < 0.2);
    assert!(th_pred.ci_upper < 10.0);
    assert!(th_pred.ich_e14_negative);

    // Supratherapeutic Cmax = 160 ng/mL -> Expected ~ 1.2 + 0.045 * 160 = 8.4 ms
    let supra = supra_pred.unwrap();
    assert!((supra.predicted_delta_qtc - 8.4).abs() < 0.3);
    assert!(supra.ci_upper < 10.0);
    assert!(supra.ich_e14_negative);
}

#[test]
fn cqt_diagnostics_detects_curvature_and_checks_baseline() {
    // 1. Non-linear dataset with strong quadratic saturation
    let mut quad_obs = Vec::new();
    for s in 0..8 {
        for i in 0..6 {
            let c = (i as f64) * 20.0;
            let y = 1.0 + 0.12 * c - 0.0008 * c * c + ((s as f64) - 3.5) * 0.1;
            quad_obs.push(CqtObservation {
                subject_id: s,
                concentration: c,
                delta_qtc: y,
                time: Some(i as f64),
            });
        }
    }

    let fit_quad = fit_cqt_model(&quad_obs, &CqtModelConfig::default()).unwrap();
    let diag = evaluate_cqt_diagnostics(&quad_obs, &fit_quad, None, None).unwrap();

    assert!(!diag.linearity.is_linear);
    assert!(diag.linearity.p_value_curvature < 0.05);

    // 2. Baseline QTc-RR check on adequately corrected data
    let base_rr = vec![700.0, 800.0, 900.0, 1000.0, 1100.0, 1200.0];
    let base_qtc = vec![410.0, 412.0, 409.0, 411.0, 410.0, 411.5]; // Slope ~ 0

    let base_check = check_baseline_rate_correction(&base_qtc, &base_rr).unwrap();
    assert!(base_check.adequate_rate_correction);
    assert!(base_check.p_value > 0.05);
}

#[test]
fn test_delta_delta_qtc_placebo_correction() {
    use opnca_ml::cqt::{
        compute_placebo_corrected_delta_delta, evaluate_delta_delta_cmax, predict_delta_delta_qtc,
        DeltaDeltaQtcPair,
    };

    let pairs = vec![
        DeltaDeltaQtcPair {
            subject_id: 1,
            concentration: 50.0,
            active_delta_qtc: 6.5,
            placebo_delta_qtc: 1.5, // diurnal placebo drift
            time: Some(2.0),
        },
        DeltaDeltaQtcPair {
            subject_id: 1,
            concentration: 100.0,
            active_delta_qtc: 10.0,
            placebo_delta_qtc: 2.0,
            time: Some(4.0),
        },
        DeltaDeltaQtcPair {
            subject_id: 2,
            concentration: 50.0,
            active_delta_qtc: 6.2,
            placebo_delta_qtc: 1.4,
            time: Some(2.0),
        },
        DeltaDeltaQtcPair {
            subject_id: 2,
            concentration: 100.0,
            active_delta_qtc: 9.8,
            placebo_delta_qtc: 1.8,
            time: Some(4.0),
        },
    ];

    let dd_obs = compute_placebo_corrected_delta_delta(&pairs);
    assert_eq!(dd_obs.len(), 4);
    assert!((dd_obs[0].delta_qtc - 5.0).abs() < 1e-10); // 6.5 - 1.5 = 5.0
    assert!((dd_obs[1].delta_qtc - 8.0).abs() < 1e-10); // 10.0 - 2.0 = 8.0

    let fit = fit_cqt_model(&dd_obs, &CqtModelConfig::default()).unwrap();
    let config = CqtModelConfig::default();
    let dd_pred = predict_delta_delta_qtc(&fit, 100.0, &config, false);
    assert!(dd_pred.predicted_delta_qtc > 0.0);
    assert!(dd_pred.ci_upper > dd_pred.predicted_delta_qtc);

    let (th_pred, supra_pred) = evaluate_delta_delta_cmax(&fit, 80.0, Some(160.0), &config, false);
    assert!(th_pred.predicted_delta_qtc > 0.0);
    assert!(supra_pred.is_some());
}

proptest! {
    #[test]
    fn proptest_individualized_exponent_inversion(
        true_exponent in 0.20f64..0.50f64,
        scale in 350.0f64..450.0f64,
    ) {
        let rr_values = [600.0, 750.0, 900.0, 1050.0, 1200.0];
        let qt_values: Vec<f64> = rr_values
            .iter()
            .map(|&rr| scale * (rr / 1000.0f64).powf(true_exponent))
            .collect();

        let est_exp = estimate_individual_qtc_exponent(&qt_values, &rr_values).unwrap();
        prop_assert!((est_exp - true_exponent).abs() < 1e-9);

        for (&qt, &rr) in qt_values.iter().zip(rr_values.iter()) {
            let qtc = correct_qt(qt, rr, RateCorrectionMethod::Individualized { exponent: est_exp });
            prop_assert!((qtc - scale).abs() < 1e-6);
        }
    }
}
