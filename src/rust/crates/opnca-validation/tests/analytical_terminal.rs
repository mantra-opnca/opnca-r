//! Analytical fixture for Phase 4's terminal-slope/extrapolation surface (spec
//! §14.2): a pure monoexponential decline has an exactly known `lambda_z`, half-life,
//! and (via the exact identity `AUC_last + Clast/lambda_z = C0/lambda_z`, which holds
//! for *any* observation range on a pure exponential) AUC∞, checked on both engines.

use ndarray::Array2;
use opnca_backend_ndarray::NdarrayBackend;
use opnca_policy::{
    CompatibilityMode, IntegrationMethod, IntegrationPolicy, TerminalEstimator,
    TerminalSelectionPolicy,
};
use opnca_reference_engine::{ReferenceEngine, ReferenceTerminalMode};
use opnca_tensor_engine::TensorEngine;
use opnca_types::{AxisLayout, BatchInput, BatchMetadata, ProfileId, Route, UnitSpecification};

fn batch(times: &[f64], concentrations: &[f64]) -> BatchInput {
    let n = times.len();
    let mut actual_time = Array2::<f64>::zeros((1, n));
    let mut concentration = Array2::<f64>::zeros((1, n));
    for j in 0..n {
        actual_time[[0, j]] = times[j];
        concentration[[0, j]] = concentrations[j];
    }
    BatchInput {
        concentration,
        actual_time,
        nominal_time: None,
        structural: Array2::from_elem((1, n), false),
        observed: Array2::from_elem((1, n), true),
        blq: Array2::from_elem((1, n), false),
        missing: Array2::from_elem((1, n), false),
        excluded: Array2::from_elem((1, n), false),
        lloq: None,
        layout: AxisLayout::DenseRectangular,
        metadata: BatchMetadata {
            profile_ids: vec![ProfileId("P0".into())],
            dose: Array2::from_elem((1, 1), 100.0),
            route: vec![Route::Extravascular],
            infusion_duration: None,
            interval_bounds: None,
            urine: None,
            first_dose_profile_index: None,
            units: UnitSpecification {
                concentration: "ng/mL".into(),
                time: "h".into(),
                dose: "mg".into(),
            },
        },
    }
}

fn integration_policy() -> IntegrationPolicy {
    IntegrationPolicy {
        method: IntegrationMethod::LogDown,
        bridge_missing: true,
        actual_time_required: true,
        aumc_linear_rule: opnca_policy::AumcLinearRule::default(),
        iv_bolus_c0: opnca_policy::IvBolusC0Policy::default(),
    }
}

fn terminal_policy() -> TerminalSelectionPolicy {
    TerminalSelectionPolicy {
        min_points: 3,
        adjusted_r2_tolerance: 1e-4,
        exclude_tmax: false,
        require_positive_lambda: true,
        min_adjusted_r2: None,
        min_half_life_span: None,
        max_auc_extrapolated_pct: None,
        estimator: TerminalEstimator::Ols,
        compatibility: CompatibilityMode::Pknca,
    }
}

/// Relative-or-absolute agreement, for `auc_inf_obs`-scale quantities that can be
/// astronomically large in the adversarial fixture below (mirrors
/// `terminal_vs_reference.rs`'s helper of the same name/rationale).
fn close_enough(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-8 * a.abs().max(b.abs()).max(1.0)
}

/// Regression fixture for the associative-operators companion doc's §14 centered-moment
/// terminal-regression state (`docs/opnca_associative_pharmacokinetic_operators.md`).
///
/// Phase 4's existing time-origin centering (spec §7.3) already protects the *time*
/// axis from `S_xx - S_x^2/n`-style cancellation: every terminal candidate shares the
/// same last-eligible-time anchor as its endpoint, so an epoch offset cancels
/// structurally regardless of how the sufficient statistics are represented. The
/// *log-concentration* axis has no analogous safeguard — `y_j = ln(C_j)` is used as-is,
/// so this fixture gives every point a large common additive offset in log-space (a
/// monoexponential decline multiplied by `exp(300)`, i.e. `C0 ~= 1.9e130`) to exercise
/// the shape of case `S_yy - S_y^2/n` cancellation would affect. Honest caveat (see
/// CLAUDE.md's writeup on this change): because `y = ln(C)` is bounded to roughly
/// `[-700, 700]` by `f64`'s exponent range, the achievable magnitude-to-spread ratio
/// here is nowhere near large enough to make raw sums fail outright the way an
/// unbounded absolute timestamp axis could — empirically the centered-moment path's
/// error stays a modest single-digit-to-low-hundreds factor smaller, not orders of
/// magnitude. This test therefore confirms the centered-moment implementation stays
/// accurate under log-space offset, not that it fixes a demonstrated failure.
#[test]
fn large_log_concentration_offset_recovers_exact_lambda_z_on_scan_based_paths() {
    let lambda_true = 0.001_f64;
    let log_c0 = 300.0_f64;
    let c0 = log_c0.exp();
    let times: Vec<f64> = (0..12).map(|i| i as f64 * 0.75).collect();
    let concentrations: Vec<f64> = times
        .iter()
        .map(|&t| c0 * (-lambda_true * t).exp())
        .collect();
    let b = batch(&times, &concentrations);
    let expected_half_life = std::f64::consts::LN_2 / lambda_true;
    let expected_auc_inf = c0 / lambda_true;

    let tensor = TensorEngine::new(NdarrayBackend);
    let t_out = tensor
        .compute_terminal_metrics(&b, &integration_policy(), &terminal_policy())
        .unwrap();
    assert!(t_out.selected[[0, 0]]);
    assert!(close_enough(t_out.lambda_z[[0, 0]], lambda_true));
    assert!(close_enough(t_out.half_life[[0, 0]], expected_half_life));
    assert!(close_enough(t_out.auc_inf_obs[[0, 0]], expected_auc_inf));

    let reference = ReferenceEngine::new(ReferenceTerminalMode::RollingSufficientStatistics);
    let r_out = reference.compute_terminal(&b, &integration_policy(), &terminal_policy())[0]
        .expect("a terminal slope must be selectable");
    assert!(close_enough(r_out.lambda_z, lambda_true));
    assert!(close_enough(r_out.half_life, expected_half_life));
    assert!(close_enough(r_out.auc_inf_obs, expected_auc_inf));
}

#[test]
fn monoexponential_decline_matches_exact_lambda_z_half_life_and_auc_infinity_on_both_engines() {
    let lambda_true = 0.2_f64;
    let c0 = 60.0_f64;
    let times: Vec<f64> = (0..9).map(|i| i as f64 * 0.75).collect();
    let concentrations: Vec<f64> = times
        .iter()
        .map(|&t| c0 * (-lambda_true * t).exp())
        .collect();
    let b = batch(&times, &concentrations);
    let expected_half_life = std::f64::consts::LN_2 / lambda_true;
    let expected_auc_inf = c0 / lambda_true;

    let tensor = TensorEngine::new(NdarrayBackend);
    let t_out = tensor
        .compute_terminal_metrics(&b, &integration_policy(), &terminal_policy())
        .unwrap();
    assert!(t_out.selected[[0, 0]]);
    assert!((t_out.lambda_z[[0, 0]] - lambda_true).abs() < 1e-8);
    assert!((t_out.half_life[[0, 0]] - expected_half_life).abs() < 1e-8);
    assert!((t_out.auc_inf_obs[[0, 0]] - expected_auc_inf).abs() < 1e-6);

    let reference = ReferenceEngine::new(ReferenceTerminalMode::RefitEachSuffix);
    let r_out = reference.compute_terminal(&b, &integration_policy(), &terminal_policy())[0]
        .expect("a terminal slope must be selectable");
    assert!((r_out.lambda_z - lambda_true).abs() < 1e-8);
    assert!((r_out.half_life - expected_half_life).abs() < 1e-8);
    assert!((r_out.auc_inf_obs - expected_auc_inf).abs() < 1e-6);
}
