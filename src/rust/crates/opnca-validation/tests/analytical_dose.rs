//! Analytical fixture for Phase 5's dose/route surface (spec §14.2): for a pure
//! one-compartment IV bolus monoexponential decline, `MRT_inf = 1/lambda_z` exactly
//! (since `AUC_inf = C0/lambda_z` and `AUMC_inf = C0/lambda_z^2`), giving closed-form
//! `CL = dose*lambda_z/C0`, `Vz = dose/C0`, and `Vss = dose/C0` — checked on both
//! engines.

use ndarray::Array2;
use opnca_backend_ndarray::NdarrayBackend;
use opnca_policy::{
    CompatibilityMode, IntegrationMethod, IntegrationPolicy, RoutePolicy, TerminalEstimator,
    TerminalSelectionPolicy,
};
use opnca_reference_engine::{ReferenceEngine, ReferenceTerminalMode};
use opnca_tensor_engine::TensorEngine;
use opnca_types::{AxisLayout, BatchInput, BatchMetadata, ProfileId, Route, UnitSpecification};

fn batch(times: &[f64], concentrations: &[f64], dose: f64) -> BatchInput {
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
            dose: Array2::from_elem((1, 1), dose),
            route: vec![Route::IntravenousBolus],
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

fn route_policy() -> RoutePolicy {
    RoutePolicy {
        require_identifiable_systemic_volume: true,
    }
}

#[test]
fn iv_bolus_monoexponential_decline_matches_exact_cl_vz_and_vss_on_both_engines() {
    let lambda_true = 0.2_f64;
    let c0 = 80.0_f64;
    let dose = 500.0_f64;
    let times: Vec<f64> = (0..9).map(|i| i as f64 * 0.75).collect();
    let concentrations: Vec<f64> = times
        .iter()
        .map(|&t| c0 * (-lambda_true * t).exp())
        .collect();
    let b = batch(&times, &concentrations, dose);

    let expected_cl = dose * lambda_true / c0;
    let expected_vz = dose / c0;
    let expected_vss = dose / c0;

    let tensor = TensorEngine::new(NdarrayBackend);
    let t_out = tensor
        .compute_dose_metrics(
            &b,
            &integration_policy(),
            &terminal_policy(),
            &route_policy(),
        )
        .unwrap();
    assert!(t_out.cl_identifiable[[0, 0]]);
    assert!(t_out.vss_identifiable[[0, 0]]);
    assert!((t_out.cl[[0, 0]] - expected_cl).abs() < 1e-6);
    assert!((t_out.vz[[0, 0]] - expected_vz).abs() < 1e-6);
    assert!((t_out.vss[[0, 0]] - expected_vss).abs() < 1e-6);

    let reference = ReferenceEngine::new(ReferenceTerminalMode::RefitEachSuffix);
    let r_out = reference.compute_dose_metrics(
        &b,
        &integration_policy(),
        &terminal_policy(),
        &route_policy(),
    );
    let r = r_out[0];
    assert!((r.cl.unwrap() - expected_cl).abs() < 1e-6);
    assert!((r.vz.unwrap() - expected_vz).abs() < 1e-6);
    assert!((r.vss.unwrap() - expected_vss).abs() < 1e-6);
}
