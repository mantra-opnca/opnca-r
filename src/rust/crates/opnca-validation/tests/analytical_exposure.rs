//! Analytical fixtures for Phase 3 exposure integration (spec §14.2): closed-form
//! concentration-time profiles whose AUC/AUMC are known exactly, checked against both
//! engines.

use ndarray::Array2;
use opnca_backend_ndarray::NdarrayBackend;
use opnca_policy::{AumcLinearRule, IntegrationMethod, IntegrationPolicy};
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

fn linear_policy() -> IntegrationPolicy {
    IntegrationPolicy {
        method: IntegrationMethod::Linear,
        bridge_missing: true,
        actual_time_required: true,
        aumc_linear_rule: AumcLinearRule::default(),
        iv_bolus_c0: opnca_policy::IvBolusC0Policy::default(),
    }
}

fn linear_policy_with_rule(rule: AumcLinearRule) -> IntegrationPolicy {
    IntegrationPolicy {
        aumc_linear_rule: rule,
        iv_bolus_c0: opnca_policy::IvBolusC0Policy::default(),
        ..linear_policy()
    }
}

/// Constant concentration `C` over `[0, T]`: exact `AUC = C*T`, exact
/// `AUMC = C*T^2/2` (spec §14.2's "Constant concentration, with exact linear AUC and
/// AUMC").
#[test]
fn constant_concentration_matches_exact_auc_and_aumc_on_both_engines() {
    let c = 5.0;
    let times = [0.0, 1.0, 2.0, 3.0];
    let b = batch(&times, &[c, c, c, c]);
    let t = *times.last().unwrap();
    let expected_auc = c * t;
    let expected_aumc = c * t * t / 2.0;

    let tensor = TensorEngine::new(NdarrayBackend);
    let out = tensor
        .compute_exposure_metrics(&b, &linear_policy())
        .unwrap();
    assert!((out.auc_last_linear[[0, 0]] - expected_auc).abs() < 1e-9);
    assert!((out.aumc_last_linear[[0, 0]] - expected_aumc).abs() < 1e-9);

    let reference = ReferenceEngine::new(ReferenceTerminalMode::RefitEachSuffix);
    let r = reference.compute_exposure_metrics(&b)[0];
    assert!((r.auc_last_linear.unwrap() - expected_auc).abs() < 1e-9);
    assert!((r.aumc_last_linear.unwrap() - expected_aumc).abs() < 1e-9);
}

/// Linear concentration ramp `C(t) = a + b*t`: linear trapezoidal integration is exact
/// for a genuinely linear integrand, so `AUC = a*T + b*T^2/2` and — under the
/// opt-in `AumcLinearRule::ExactPiecewiseLinear` — `AUMC = a*T^2/2 + b*T^3/3`
/// exactly, for any sampling grid (spec §14.2's "Linear concentration, with exact
/// piecewise-linear AUC and moment"). Uses an irregular grid to also exercise unequal
/// actual-time spacing.
#[test]
fn linear_ramp_matches_exact_auc_and_aumc_on_an_irregular_grid() {
    let a = 2.0;
    let b_coeff = 3.0;
    let times = [0.0, 0.3, 1.0, 1.4, 2.5];
    let concentrations: Vec<f64> = times.iter().map(|&t| a + b_coeff * t).collect();
    let batch_in = batch(&times, &concentrations);
    let t = *times.last().unwrap();
    let expected_auc = a * t + b_coeff * t * t / 2.0;
    let expected_aumc = a * t * t / 2.0 + b_coeff * t * t * t / 3.0;
    let policy = linear_policy_with_rule(AumcLinearRule::ExactPiecewiseLinear);

    let tensor = TensorEngine::new(NdarrayBackend);
    let out = tensor.compute_exposure_metrics(&batch_in, &policy).unwrap();
    assert!((out.auc_last_linear[[0, 0]] - expected_auc).abs() < 1e-9);
    assert!((out.aumc_last_linear[[0, 0]] - expected_aumc).abs() < 1e-9);

    let reference = ReferenceEngine::new(ReferenceTerminalMode::RefitEachSuffix);
    let r = reference.compute_exposure_metrics_with_policy(&batch_in, &policy)[0];
    assert!((r.auc_last_linear.unwrap() - expected_auc).abs() < 1e-9);
    assert!((r.aumc_last_linear.unwrap() - expected_aumc).abs() < 1e-9);
}

/// The same linear ramp under the default `AumcLinearRule::TrapezoidOnMoment`
/// (Phoenix WinNonlin / PKNCA convention): the trapezoid is applied to the sampled
/// `(t, t*C)` points, which for a genuinely linear `C` is *not* exact — `t*C` is
/// quadratic in `t`. The closed-form expectation is the hand-summed piecewise
/// trapezoid, and it exceeds the exact integral by exactly `Σ h_i^2 (C_{i+1}-C_i)/6`.
/// Both engines (and the no-policy reference entry point, which uses the default
/// rule) must agree with it.
#[test]
fn linear_ramp_matches_moment_trapezoid_under_default_rule() {
    let a = 2.0;
    let b_coeff = 3.0;
    let times = [0.0, 0.3, 1.0, 1.4, 2.5];
    let concentrations: Vec<f64> = times.iter().map(|&t| a + b_coeff * t).collect();
    let batch_in = batch(&times, &concentrations);
    let t = *times.last().unwrap();
    let exact_aumc = a * t * t / 2.0 + b_coeff * t * t * t / 3.0;
    let mut expected_aumc = 0.0;
    let mut expected_gap = 0.0;
    for w in times.windows(2).zip(concentrations.windows(2)) {
        let (t0, t1) = (w.0[0], w.0[1]);
        let (c0, c1) = (w.1[0], w.1[1]);
        let h = t1 - t0;
        expected_aumc += h * (t0 * c0 + t1 * c1) / 2.0;
        expected_gap += h * h * (c1 - c0) / 6.0;
    }
    assert!(expected_gap > 0.0);
    assert!((expected_aumc - exact_aumc - expected_gap).abs() < 1e-9);
    assert_eq!(
        linear_policy().aumc_linear_rule,
        AumcLinearRule::TrapezoidOnMoment
    );

    let tensor = TensorEngine::new(NdarrayBackend);
    let out = tensor
        .compute_exposure_metrics(&batch_in, &linear_policy())
        .unwrap();
    assert!((out.aumc_last_linear[[0, 0]] - expected_aumc).abs() < 1e-9);

    let reference = ReferenceEngine::new(ReferenceTerminalMode::RefitEachSuffix);
    let r = reference.compute_exposure_metrics(&batch_in)[0];
    assert!((r.aumc_last_linear.unwrap() - expected_aumc).abs() < 1e-9);
    let r_policy = reference.compute_exposure_metrics_with_policy(&batch_in, &linear_policy())[0];
    assert!((r_policy.aumc_last_linear.unwrap() - expected_aumc).abs() < 1e-9);
}

/// Monoexponential decline `C(t) = C0*e^{-lambda*t}`: log-trapezoidal ("log-down")
/// integration is exact on every segment, giving exact closed forms for both AUC and
/// AUMC over `[0, T]` (spec §14.2's "Monoexponential decline, with exact
/// log-trapezoidal AUC, terminal slope, and tail").
#[test]
fn monoexponential_decline_matches_exact_log_auc_and_aumc_on_both_engines() {
    let lambda = 0.3_f64;
    let c0 = 80.0_f64;
    let times = [0.0, 0.5, 1.0, 2.0, 4.0];
    let concentrations: Vec<f64> = times.iter().map(|&t| c0 * (-lambda * t).exp()).collect();
    let b = batch(&times, &concentrations);
    let t = *times.last().unwrap();
    let c_last = c0 * (-lambda * t).exp();
    let expected_auc = (c0 - c_last) / lambda;
    let expected_aumc = c0 * (1.0 - (-lambda * t).exp() * (1.0 + lambda * t)) / (lambda * lambda);

    let policy = IntegrationPolicy {
        method: IntegrationMethod::LogDown,
        ..linear_policy()
    };

    let tensor = TensorEngine::new(NdarrayBackend);
    let out = tensor.compute_exposure_metrics(&b, &policy).unwrap();
    // `compute_exposure_metrics` reports every rule; on a pure decline the pure log-down
    // rule and linear-up/log-down both take the log branch on every segment, so each
    // matches the closed form exactly (and `auc_last_for` selects the pure variant).
    assert!((out.auc_last_log[[0, 0]] - expected_auc).abs() < 1e-9);
    assert!((out.aumc_last_log[[0, 0]] - expected_aumc).abs() < 1e-9);
    assert!((out.auc_last_hybrid[[0, 0]] - expected_auc).abs() < 1e-9);
    assert!((out.aumc_last_hybrid[[0, 0]] - expected_aumc).abs() < 1e-9);
    assert_eq!(
        out.auc_last_for(IntegrationMethod::LogDown)[[0, 0]],
        out.auc_last_log[[0, 0]]
    );

    let reference = ReferenceEngine::new(ReferenceTerminalMode::RefitEachSuffix);
    let r = reference.compute_exposure_metrics(&b)[0];
    assert!((r.auc_last_log.unwrap() - expected_auc).abs() < 1e-9);
    assert!((r.aumc_last_log.unwrap() - expected_aumc).abs() < 1e-9);
    assert!((r.auc_last_hybrid.unwrap() - expected_auc).abs() < 1e-9);
    assert!((r.aumc_last_hybrid.unwrap() - expected_aumc).abs() < 1e-9);
}

/// Issue #57: the pure `LogDown` rule log-integrates rising segments too, so on a profile
/// with a rise it differs from both `Linear` and `LinearUpLogDown` (which stays linear
/// on the rise) — in AUC and AUMC, in both engines. Closed form per exponential
/// segment from `(t0, c0)` to `(t1, c1)` with `k = ln(c0/c1)/h` (valid for `k < 0`):
/// `E = (c0 - c1)/k`, `M = (t0 c0 - t1 c1)/k + E/k`.
#[test]
fn pure_log_down_integrates_rising_segments_and_differs_from_linear_and_hybrid() {
    let times = [0.0, 1.0, 3.0];
    let concentrations = [2.0, 5.0, 4.0];
    let b = batch(&times, &concentrations);

    let segment = |t0: f64, c0: f64, t1: f64, c1: f64| {
        let k = (c0 / c1).ln() / (t1 - t0);
        let e = (c0 - c1) / k;
        (e, (t0 * c0 - t1 * c1) / k + e / k)
    };
    let (e1, m1) = segment(0.0, 2.0, 1.0, 5.0);
    let (e2, m2) = segment(1.0, 5.0, 3.0, 4.0);
    let (expected_auc, expected_aumc) = (e1 + e2, m1 + m2);

    let tensor = TensorEngine::new(NdarrayBackend);
    let out = tensor
        .compute_exposure_metrics(&b, &linear_policy())
        .unwrap();
    assert!((out.auc_last_log[[0, 0]] - expected_auc).abs() < 1e-12);
    assert!((out.aumc_last_log[[0, 0]] - expected_aumc).abs() < 1e-12);
    for other in [out.auc_last_linear[[0, 0]], out.auc_last_hybrid[[0, 0]]] {
        assert!((out.auc_last_log[[0, 0]] - other).abs() > 1e-3);
    }
    for other in [out.aumc_last_linear[[0, 0]], out.aumc_last_hybrid[[0, 0]]] {
        assert!((out.aumc_last_log[[0, 0]] - other).abs() > 1e-3);
    }

    let reference = ReferenceEngine::new(ReferenceTerminalMode::RefitEachSuffix);
    let r = reference.compute_exposure_metrics(&b)[0];
    assert!((r.auc_last_log.unwrap() - expected_auc).abs() < 1e-12);
    assert!((r.aumc_last_log.unwrap() - expected_aumc).abs() < 1e-12);
    assert!((r.auc_last_for(IntegrationMethod::LogDown).unwrap() - expected_auc).abs() < 1e-12);
    assert!(
        (r.auc_last_for(IntegrationMethod::LinearUpLogDown).unwrap() - out.auc_last_hybrid[[0, 0]])
            .abs()
            < 1e-12
    );
}
