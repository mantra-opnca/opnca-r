//! Implementation-equivalence validation against an independent R comparator
//! (`validation/comparators/metabolite/`): fixed inputs, R-computed expected outputs
//! (base-R arithmetic for the MPR case, `numDeriv` numerical differentiation for the
//! two uncertainty-propagation cases -- sharing no code with the Rust analytic
//! Jacobians), checked against opnca's own estimators. This is distinct from
//! `metabolite_and_unbound.rs`'s self-consistency finite-difference/Monte-Carlo tests
//! and from `validation/ml/metabolite/`'s calibration simulation -- see
//! `validation/comparators/metabolite/README.md`.

use opnca_ml::metabolite::{
    compute_constant_unbound_exposure_with_uncertainty, compute_metabolite_ratios,
    evaluate_saturable_unbound_sensitivity, propagate_saturable_unbound_uncertainty, FuAssayMethod,
    FuMeasurement, LangmuirBindingParameters, ParentMetabolitePair,
};
use serde::Deserialize;

#[derive(Deserialize)]
struct Fixture {
    mpr_case: MprCase,
    linear_fu_case: LinearFuCase,
    saturable_case: SaturableCase,
}

#[derive(Deserialize)]
struct MprCase {
    parent_mw: f64,
    metabolite_mw: f64,
    alpha: f64,
    pairs: Vec<MprPair>,
    expected: MprExpected,
}

#[derive(Deserialize)]
struct MprPair {
    parent_auc: f64,
    metabolite_auc: f64,
    parent_cmax: f64,
    metabolite_cmax: f64,
}

#[derive(Deserialize)]
struct MprExpected {
    geometric_mean_mpr_auc: f64,
    mpr_auc_ci_lower: f64,
    mpr_auc_ci_upper: f64,
    geometric_mean_mpr_cmax: f64,
    mpr_cmax_ci_lower: f64,
    mpr_cmax_ci_upper: f64,
}

#[derive(Deserialize)]
struct LinearFuCase {
    total_auc: f64,
    total_cmax: f64,
    fu_value: f64,
    fu_cv_percent: f64,
    fu_n_replicates: usize,
    alpha: f64,
    expected: LinearFuExpected,
}

#[derive(Deserialize)]
struct LinearFuExpected {
    unbound_auc: f64,
    unbound_cmax: f64,
    unbound_auc_ci_lower: f64,
    unbound_auc_ci_upper: f64,
    unbound_cmax_ci_lower: f64,
    unbound_cmax_ci_upper: f64,
}

#[derive(Deserialize)]
struct SaturableCase {
    times: Vec<f64>,
    total_concentrations: Vec<f64>,
    kd: f64,
    bmax: f64,
    kd_cv_percent: f64,
    bmax_cv_percent: f64,
    alpha: f64,
    expected: SaturableExpected,
}

#[derive(Deserialize)]
struct SaturableExpected {
    unbound_auc_point_estimate: f64,
    d_auc_u_d_kd: f64,
    d_auc_u_d_bmax: f64,
    se_auc_u: f64,
    auc_unbound_ci_lower: f64,
    auc_unbound_ci_upper: f64,
}

fn load_fixture() -> Fixture {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../validation/comparators/metabolite/metabolite_comparator.json"
    );
    let text = std::fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("failed to read comparator fixture at {path}: {e}"));
    serde_json::from_str(&text).expect("fixture JSON matches expected schema")
}

fn assert_close(label: &str, actual: f64, expected: f64, relative_tol: f64) {
    let diff = (actual - expected).abs();
    let scale = expected.abs().max(1e-12);
    let relative = diff / scale;
    assert!(
        relative <= relative_tol,
        "{label}: opnca={actual} vs R comparator={expected} (relative diff {relative}, tolerance {relative_tol})"
    );
}

#[test]
fn mpr_case_matches_r_base_arithmetic() {
    let fixture = load_fixture();
    let case = &fixture.mpr_case;

    let pairs: Vec<ParentMetabolitePair> = case
        .pairs
        .iter()
        .enumerate()
        .map(|(i, p)| ParentMetabolitePair {
            subject_id: i + 1,
            parent_auc: p.parent_auc,
            metabolite_auc: p.metabolite_auc,
            parent_cmax: p.parent_cmax,
            metabolite_cmax: p.metabolite_cmax,
            parent_mw: case.parent_mw,
            metabolite_mw: case.metabolite_mw,
            parent_dose: None,
        })
        .collect();

    let summary = compute_metabolite_ratios(&pairs, case.alpha).expect("MPR computation succeeds");

    // Geometric-mean arithmetic over independently-listed pairs: opnca and R compute
    // the same log-mean/t-interval formula from the same numbers, so this is a
    // near-exact arithmetic identity.
    assert_close(
        "geometric_mean_mpr_auc",
        summary.geometric_mean_mpr_auc,
        case.expected.geometric_mean_mpr_auc,
        1e-9,
    );
    assert_close(
        "mpr_auc_ci_lower",
        summary.mpr_auc_ci_lower,
        case.expected.mpr_auc_ci_lower,
        1e-9,
    );
    assert_close(
        "mpr_auc_ci_upper",
        summary.mpr_auc_ci_upper,
        case.expected.mpr_auc_ci_upper,
        1e-9,
    );
    assert_close(
        "geometric_mean_mpr_cmax",
        summary.geometric_mean_mpr_cmax,
        case.expected.geometric_mean_mpr_cmax,
        1e-9,
    );
    assert_close(
        "mpr_cmax_ci_lower",
        summary.mpr_cmax_ci_lower,
        case.expected.mpr_cmax_ci_lower,
        1e-9,
    );
    assert_close(
        "mpr_cmax_ci_upper",
        summary.mpr_cmax_ci_upper,
        case.expected.mpr_cmax_ci_upper,
        1e-9,
    );
}

#[test]
fn linear_fu_case_matches_r_numderiv() {
    let fixture = load_fixture();
    let case = &fixture.linear_fu_case;

    let fu = FuMeasurement {
        value: case.fu_value,
        method: FuAssayMethod::EquilibriumDialysis,
        cv_percent: Some(case.fu_cv_percent),
        n_replicates: Some(case.fu_n_replicates),
    };
    let result = compute_constant_unbound_exposure_with_uncertainty(
        case.total_auc,
        case.total_cmax,
        &fu,
        None,
        None,
        case.alpha,
    )
    .expect("unbound exposure with uncertainty succeeds");

    // AUC_u = fu * total_auc is exact and linear, so this is machine-precision exact
    // agreement, not an approximation-tolerant comparison.
    assert_close(
        "unbound_auc",
        result.unbound_auc,
        case.expected.unbound_auc,
        1e-9,
    );
    assert_close(
        "unbound_cmax",
        result.unbound_cmax,
        case.expected.unbound_cmax,
        1e-9,
    );
    assert_close(
        "unbound_auc_ci_lower",
        result.unbound_auc_ci_lower,
        case.expected.unbound_auc_ci_lower,
        1e-9,
    );
    assert_close(
        "unbound_auc_ci_upper",
        result.unbound_auc_ci_upper,
        case.expected.unbound_auc_ci_upper,
        1e-9,
    );
    assert_close(
        "unbound_cmax_ci_lower",
        result.unbound_cmax_ci_lower,
        case.expected.unbound_cmax_ci_lower,
        1e-9,
    );
    assert_close(
        "unbound_cmax_ci_upper",
        result.unbound_cmax_ci_upper,
        case.expected.unbound_cmax_ci_upper,
        1e-9,
    );
}

#[test]
fn saturable_case_matches_r_numderiv() {
    let fixture = load_fixture();
    let case = &fixture.saturable_case;

    let params = LangmuirBindingParameters {
        kd: case.kd,
        bmax: case.bmax,
    };
    let sensitivity =
        evaluate_saturable_unbound_sensitivity(&case.times, &case.total_concentrations, &params)
            .expect("analytic sensitivity succeeds");

    // The analytic Jacobian, cross-checked against numDeriv's independent numerical
    // gradient (re-derived in R from the documented closed-form Langmuir root, not
    // transcribed from the Rust source). numDeriv's default Richardson extrapolation
    // is far more accurate than a plain central difference; measured agreement here
    // is actually ~1e-9 relative -- the looser 1e-6 bound is kept as a safety margin
    // against platform/library-version variance, not because looser agreement was
    // actually observed.
    assert_close(
        "d_auc_u_d_kd",
        sensitivity.d_auc_u_d_kd,
        case.expected.d_auc_u_d_kd,
        1e-6,
    );
    assert_close(
        "d_auc_u_d_bmax",
        sensitivity.d_auc_u_d_bmax,
        case.expected.d_auc_u_d_bmax,
        1e-6,
    );

    let uncertainty = propagate_saturable_unbound_uncertainty(
        case.expected.unbound_auc_point_estimate,
        &sensitivity,
        case.kd,
        case.bmax,
        case.kd_cv_percent,
        case.bmax_cv_percent,
        case.alpha,
    )
    .expect("saturable uncertainty propagation succeeds");

    assert_close(
        "se_auc_u",
        uncertainty.auc_unbound_se,
        case.expected.se_auc_u,
        1e-6,
    );
    assert_close(
        "auc_unbound_ci_lower",
        uncertainty.auc_unbound_ci_lower,
        case.expected.auc_unbound_ci_lower,
        1e-6,
    );
    assert_close(
        "auc_unbound_ci_upper",
        uncertainty.auc_unbound_ci_upper,
        case.expected.auc_unbound_ci_upper,
        1e-6,
    );
}
