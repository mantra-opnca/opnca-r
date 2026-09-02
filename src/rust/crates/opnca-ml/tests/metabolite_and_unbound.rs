//! Integration and property tests for Metabolite and Unbound / Free-Fraction PK.

use opnca_ml::metabolite::{
    compute_constant_unbound_exposure, compute_constant_unbound_exposure_with_uncertainty,
    compute_metabolite_ratios, compute_saturable_unbound_profile,
    diagnose_cohort_metabolite_kinetics, diagnose_metabolite_kinetics,
    evaluate_mist_disproportionate_metabolite, evaluate_mpr_sensitivity,
    evaluate_saturable_unbound_sensitivity, propagate_saturable_unbound_uncertainty,
    solve_langmuir_unbound_concentration, AucBasis, FuAssayMethod, FuMeasurement,
    LangmuirBindingParameters, ParentMetabolitePair, RateLimitingKinetics,
};
use proptest::prelude::*;

#[test]
fn mist_disproportionate_metabolite_flag_via_public_api() {
    let below =
        evaluate_mist_disproportionate_metabolite(90.0, 5.0, 0.10, AucBasis::SteadyStateTau)
            .expect("evaluation succeeds");
    assert!(!below.is_disproportionate);
    assert!(below.basis_warning.is_none());

    let above =
        evaluate_mist_disproportionate_metabolite(70.0, 30.0, 0.10, AucBasis::SteadyStateTau)
            .expect("evaluation succeeds");
    assert!(above.is_disproportionate);

    let non_ss = evaluate_mist_disproportionate_metabolite(70.0, 30.0, 0.10, AucBasis::Last)
        .expect("evaluation succeeds");
    assert!(non_ss.basis_warning.is_some());
}

#[test]
fn unbound_exposure_with_uncertainty_via_public_api() {
    let fu = FuMeasurement {
        value: 0.08,
        method: FuAssayMethod::EquilibriumDialysisBidirectional,
        cv_percent: Some(12.0),
        n_replicates: Some(5),
    };
    let summary = compute_constant_unbound_exposure_with_uncertainty(
        250.0,
        30.0,
        &fu,
        Some(100.0),
        None,
        0.05,
    )
    .expect("computation succeeds");

    let point = compute_constant_unbound_exposure(250.0, 30.0, fu.value, Some(100.0), None)
        .expect("point computation succeeds");
    assert!((summary.unbound_auc - point.unbound_auc).abs() < 1e-10);
    assert!(summary.unbound_auc_ci_lower < summary.unbound_auc);
    assert!(summary.unbound_auc_ci_upper > summary.unbound_auc);
    assert_eq!(
        summary.fu_method,
        FuAssayMethod::EquilibriumDialysisBidirectional
    );
}

#[test]
fn saturable_unbound_uncertainty_via_public_api() {
    let times = vec![0.0, 1.0, 2.0, 4.0, 8.0, 12.0];
    let concs = vec![0.0, 55.0, 42.0, 24.0, 9.0, 2.5];
    let params = LangmuirBindingParameters {
        kd: 8.0,
        bmax: 40.0,
    };
    let profile = compute_saturable_unbound_profile(&times, &concs, &params)
        .expect("profile computation succeeds");
    let sensitivity = evaluate_saturable_unbound_sensitivity(&times, &concs, &params)
        .expect("sensitivity computation succeeds");

    let uncertainty = propagate_saturable_unbound_uncertainty(
        profile.unbound_auc_last,
        &sensitivity,
        params.kd,
        params.bmax,
        10.0,
        15.0,
        0.05,
    )
    .expect("uncertainty propagation succeeds");

    assert!((uncertainty.auc_unbound_point_estimate - profile.unbound_auc_last).abs() < 1e-10);
    assert!(uncertainty.auc_unbound_se > 0.0);
    assert!(uncertainty.auc_unbound_ci_lower < profile.unbound_auc_last);
    assert!(uncertainty.auc_unbound_ci_upper > profile.unbound_auc_last);
}

#[test]
fn metabolite_ratio_and_formation_clearance_calculation() {
    let pairs = vec![
        ParentMetabolitePair {
            subject_id: 1,
            parent_auc: 120.0,
            metabolite_auc: 36.0,
            parent_cmax: 12.0,
            metabolite_cmax: 3.0,
            parent_mw: 300.0,
            metabolite_mw: 316.0,
            parent_dose: Some(100.0),
        },
        ParentMetabolitePair {
            subject_id: 2,
            parent_auc: 110.0,
            metabolite_auc: 33.0,
            parent_cmax: 11.0,
            metabolite_cmax: 2.8,
            parent_mw: 300.0,
            metabolite_mw: 316.0,
            parent_dose: Some(100.0),
        },
    ];

    let summary = compute_metabolite_ratios(&pairs, 0.05).expect("ratio calculation succeeds");

    let expected_mpr = (36.0 / 120.0) * (300.0 / 316.0); // 0.30 * 0.949367 = 0.28481
    assert!((summary.geometric_mean_mpr_auc - expected_mpr).abs() < 1e-4);
    assert!(summary.apparent_formation_clearance.is_some());
    assert!(summary.apparent_formation_clearance.unwrap() > 0.0);
}

#[test]
fn flip_flop_diagnostics_on_cohort() {
    // Parent lambda_z = 0.15 (t_1/2 = 4.62 h)
    // Metabolite 1: True disposition (lambda_z = 0.05, t_1/2 = 13.86 h) -> Elimination rate-limited
    // Metabolite 2: Flip-flop (lambda_z = 0.152, t_1/2 = 4.56 h) -> Formation rate-limited

    let parent_lambdas = vec![0.15, 0.14, 0.16, 0.15, 0.155];
    let metab_true_lambdas = vec![0.05, 0.048, 0.052, 0.051, 0.049];
    let metab_ff_lambdas = vec![0.151, 0.139, 0.159, 0.152, 0.154];

    let rep_true =
        diagnose_cohort_metabolite_kinetics(&parent_lambdas, &metab_true_lambdas, 0.08).unwrap();
    assert_eq!(rep_true.flip_flop_prevalence, 0.0);
    assert!(rep_true.p_value_equality < 0.001);

    let rep_ff =
        diagnose_cohort_metabolite_kinetics(&parent_lambdas, &metab_ff_lambdas, 0.08).unwrap();
    assert_eq!(rep_ff.flip_flop_prevalence, 1.0);
    assert!(rep_ff.p_value_equality > 0.50);
}

#[test]
fn constant_and_saturable_unbound_exposure_comparison() {
    // Linear binding
    let const_unb = compute_constant_unbound_exposure(200.0, 20.0, 0.05, Some(100.0), Some(50.0))
        .expect("constant unbound succeeds");

    assert!((const_unb.unbound_auc - 10.0).abs() < 1e-10);
    assert!((const_unb.unbound_cmax - 1.0).abs() < 1e-10);
    assert!((const_unb.unbound_clearance.unwrap() - 10.0).abs() < 1e-10); // CL_u = 100 / 10 = 10
    assert!((const_unb.unbound_vss.unwrap() - 1000.0).abs() < 1e-10); // Vss_u = 50 / 0.05 = 1000

    // Saturable binding profile
    let times = vec![0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0];
    let concs = vec![0.0, 45.0, 80.0, 60.0, 30.0, 10.0, 2.0];
    let params = LangmuirBindingParameters {
        kd: 10.0,
        bmax: 50.0,
    };

    let sat_prof = compute_saturable_unbound_profile(&times, &concs, &params)
        .expect("saturable profile succeeds");

    assert!(sat_prof.unbound_cmax > 0.0);
    assert!(sat_prof.unbound_auc_last > sat_prof.linear_approx_auc);
    assert!(sat_prof.saturation_bias_pct > 15.0);
}

#[test]
fn single_subject_flip_flop_and_sensitivities() {
    let diag = diagnose_metabolite_kinetics(0.20, 0.05, 0.05).unwrap();
    assert_eq!(
        diag.rate_limiting_kinetics,
        RateLimitingKinetics::EliminationRateLimited
    );

    let times = vec![0.0, 1.0, 2.0, 4.0];
    let p_concs = vec![0.0, 20.0, 10.0, 2.0];
    let m_concs = vec![0.0, 5.0, 4.0, 1.0];
    let sens_mpr = evaluate_mpr_sensitivity(&times, &p_concs, &m_concs, 300.0, 316.0).unwrap();
    assert_eq!(sens_mpr.d_mpr_d_parent_conc.len(), 4);
    assert_eq!(sens_mpr.d_mpr_d_metabolite_conc.len(), 4);

    let sat_sens = evaluate_saturable_unbound_sensitivity(
        &times,
        &p_concs,
        &LangmuirBindingParameters {
            kd: 5.0,
            bmax: 20.0,
        },
    )
    .unwrap();
    assert!(sat_sens.d_auc_u_d_kd > 0.0); // Higher Kd (lower affinity) increases free AUC
    assert!(sat_sens.d_auc_u_d_bmax < 0.0); // Higher Bmax (more binding capacity) decreases free AUC
}

proptest! {
    #[test]
    fn proptest_langmuir_root_inversion_identity(
        kd in 0.1f64..100.0f64,
        bmax in 1.0f64..500.0f64,
        c_tot in 0.01f64..1000.0f64,
    ) {
        let cu = solve_langmuir_unbound_concentration(c_tot, kd, bmax);
        let recon = cu + (bmax * cu) / (kd + cu);
        prop_assert!((recon - c_tot).abs() / c_tot < 1e-6);
        prop_assert!(cu <= c_tot);
        prop_assert!(cu >= 0.0);
    }
}
