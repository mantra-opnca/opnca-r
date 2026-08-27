//! Analytical fixtures for Phase 3 exposure integration (spec §14.2): closed-form
//! concentration-time profiles whose AUC/AUMC are known exactly, checked against both
//! engines.

use ndarray::Array2;
use opnca_backend_ndarray::NdarrayBackend;
use opnca_policy::{IntegrationMethod, IntegrationPolicy};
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
/// for a genuinely linear integrand, so `AUC = a*T + b*T^2/2` and
/// `AUMC = a*T^2/2 + b*T^3/3` exactly, for any sampling grid (spec §14.2's "Linear
/// concentration, with exact piecewise-linear AUC and moment"). Uses an irregular grid
/// to also exercise unequal actual-time spacing.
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

    let tensor = TensorEngine::new(NdarrayBackend);
    let out = tensor
        .compute_exposure_metrics(&batch_in, &linear_policy())
        .unwrap();
    assert!((out.auc_last_linear[[0, 0]] - expected_auc).abs() < 1e-9);
    assert!((out.aumc_last_linear[[0, 0]] - expected_aumc).abs() < 1e-9);

    let reference = ReferenceEngine::new(ReferenceTerminalMode::RefitEachSuffix);
    let r = reference.compute_exposure_metrics(&batch_in)[0];
    assert!((r.auc_last_linear.unwrap() - expected_auc).abs() < 1e-9);
    assert!((r.aumc_last_linear.unwrap() - expected_aumc).abs() < 1e-9);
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
    // `compute_exposure_metrics` always reports the linear-up/log-down variant in
    // `_hybrid`; a pure decline is declining everywhere, so `_hybrid` uses the log
    // branch on every segment and matches the `LogDown` closed form exactly.
    assert!((out.auc_last_hybrid[[0, 0]] - expected_auc).abs() < 1e-9);
    assert!((out.aumc_last_hybrid[[0, 0]] - expected_aumc).abs() < 1e-9);

    let reference = ReferenceEngine::new(ReferenceTerminalMode::RefitEachSuffix);
    let r = reference.compute_exposure_metrics(&b)[0];
    assert!((r.auc_last_hybrid.unwrap() - expected_auc).abs() < 1e-9);
    assert!((r.aumc_last_hybrid.unwrap() - expected_aumc).abs() < 1e-9);
}
