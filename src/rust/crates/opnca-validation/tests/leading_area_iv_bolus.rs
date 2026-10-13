//! IV-bolus leading area (spec §5.8, issue #58): for an `IntravenousBolus` profile whose
//! first usable sample is after the dose time, `C0` is back-extrapolated log-linearly from
//! the first two samples and the `(0, C0) -> (t1, C1)` segment is added to AUC/AUMC.
//!
//! Covers the closed-form recovery on both engines, every not-estimable edge, the three
//! tensor exposure paths (fused, eager, APSO) against the independently written reference
//! engine on random leading-gap batches, and the AUC sensitivity / leave-one-out
//! derivatives against finite differences and recomputation.

use ndarray::Array2;
use opnca_backend_ndarray::NdarrayBackend;
use opnca_policy::{AumcLinearRule, IntegrationMethod, IntegrationPolicy, IvBolusC0Policy};
use opnca_reference_engine::{ReferenceEngine, ReferenceTerminalMode};
use opnca_tensor_engine::TensorEngine;
use opnca_types::{
    AxisLayout, BatchInput, BatchMetadata, LeadingAreaStatus, ProfileId, Route, UnitSpecification,
};
use opnca_validation::strategies::arbitrary_batch_with_route;
use proptest::prelude::*;

fn batch(times: &[f64], conc: &[f64], route: Route) -> BatchInput {
    let n = times.len();
    BatchInput {
        concentration: Array2::from_shape_fn((1, n), |(_, j)| conc[j]),
        actual_time: Array2::from_shape_fn((1, n), |(_, j)| times[j]),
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
            route: vec![route],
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

fn policy(method: IntegrationMethod, iv_bolus_c0: IvBolusC0Policy) -> IntegrationPolicy {
    IntegrationPolicy {
        method,
        bridge_missing: true,
        actual_time_required: true,
        aumc_linear_rule: AumcLinearRule::default(),
        iv_bolus_c0,
    }
}

const TIMES: [f64; 7] = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0];

fn monoexp() -> Vec<f64> {
    TIMES.iter().map(|t| 10.0 * (-0.2 * t).exp()).collect()
}

fn rel_close(a: f64, b: f64, tol: f64) -> bool {
    (a - b).abs() <= tol * (1.0 + a.abs().max(b.abs()))
}

/// `(tensor AUClast, reference AUClast, tensor status, reference status)` for one profile.
fn both_engines(
    b: &BatchInput,
    pol: &IntegrationPolicy,
) -> (f64, f64, LeadingAreaStatus, LeadingAreaStatus) {
    let tensor = TensorEngine::new(NdarrayBackend);
    let reference = ReferenceEngine::new(ReferenceTerminalMode::RefitEachSuffix);
    let t = tensor.compute_exposure_metrics(b, pol).unwrap();
    let r = reference.compute_exposure_metrics_with_policy(b, pol);
    (
        t.auc_last_for(pol.method)[[0, 0]],
        r[0].auc_last_for(pol.method).unwrap_or(f64::NAN),
        tensor.leading_area_status(b, pol)[0],
        reference.leading_area_status(b, pol)[0],
    )
}

#[test]
fn back_extrapolation_recovers_closed_form_auc_on_both_engines() {
    // C(t) = 10 exp(-0.2 t): AUC(0, 12) = 50 (1 - exp(-2.4)).
    let analytic = 50.0 * (1.0 - (-2.4f64).exp());
    let b = batch(&TIMES, &monoexp(), Route::IntravenousBolus);
    for method in [
        IntegrationMethod::LinearUpLogDown,
        IntegrationMethod::LogDown,
    ] {
        let (t, r, ts, rs) = both_engines(&b, &policy(method, IvBolusC0Policy::BackExtrapolate));
        assert!(rel_close(t, analytic, 1e-12), "{method:?} tensor {t}");
        assert!(rel_close(r, analytic, 1e-12), "{method:?} reference {r}");
        assert_eq!(ts, LeadingAreaStatus::BackExtrapolated);
        assert_eq!(rs, LeadingAreaStatus::BackExtrapolated);
    }
}

#[test]
fn policy_none_keeps_observed_only_area_and_reports_missing() {
    let observed_only = 50.0 * ((-0.05f64).exp() - (-2.4f64).exp());
    let b = batch(&TIMES, &monoexp(), Route::IntravenousBolus);
    let pol = policy(IntegrationMethod::LogDown, IvBolusC0Policy::None);
    let (t, r, ts, rs) = both_engines(&b, &pol);
    assert!(rel_close(t, observed_only, 1e-12) && rel_close(r, observed_only, 1e-12));
    assert_eq!(ts, LeadingAreaStatus::Missing);
    assert_eq!(rs, LeadingAreaStatus::Missing);
}

#[test]
fn explicit_dose_time_sample_is_untouched() {
    // Same decay with a t = 0 row: nothing to back-extrapolate, identical under both policies.
    let mut times = vec![0.0];
    times.extend_from_slice(&TIMES);
    let mut conc = vec![10.0];
    conc.extend(monoexp());
    let b = batch(&times, &conc, Route::IntravenousBolus);
    let analytic = 50.0 * (1.0 - (-2.4f64).exp());
    for c0 in [IvBolusC0Policy::BackExtrapolate, IvBolusC0Policy::None] {
        let (t, r, ts, rs) = both_engines(&b, &policy(IntegrationMethod::LogDown, c0));
        assert!(rel_close(t, analytic, 1e-12) && rel_close(r, analytic, 1e-12));
        assert_eq!(ts, LeadingAreaStatus::NotApplicable);
        assert_eq!(rs, LeadingAreaStatus::NotApplicable);
    }
}

#[test]
fn only_iv_bolus_is_affected() {
    for route in [Route::Extravascular, Route::IntravenousInfusion] {
        let b = batch(&TIMES, &monoexp(), route);
        let on = both_engines(
            &b,
            &policy(
                IntegrationMethod::LinearUpLogDown,
                IvBolusC0Policy::BackExtrapolate,
            ),
        );
        let off = both_engines(
            &b,
            &policy(IntegrationMethod::LinearUpLogDown, IvBolusC0Policy::None),
        );
        assert_eq!(on.0, off.0);
        assert_eq!(on.1, off.1);
        assert_eq!(on.2, LeadingAreaStatus::NotApplicable);
        assert_eq!(on.3, LeadingAreaStatus::NotApplicable);
    }
}

#[test]
fn not_estimable_profiles_fall_back_to_missing_on_both_engines() {
    let cases: [(&str, Vec<f64>, Vec<f64>); 4] = [
        (
            "rising first pair",
            vec![0.5, 1.0, 2.0],
            vec![2.0, 5.0, 3.0],
        ),
        ("flat first pair", vec![0.5, 1.0, 2.0], vec![4.0, 4.0, 3.0]),
        (
            "zero second sample",
            vec![0.5, 1.0, 2.0],
            vec![4.0, 0.0, 0.0],
        ),
        ("single sample", vec![0.5], vec![4.0]),
    ];
    for (name, times, conc) in cases {
        let b = batch(&times, &conc, Route::IntravenousBolus);
        let pol = policy(
            IntegrationMethod::LinearUpLogDown,
            IvBolusC0Policy::BackExtrapolate,
        );
        let (t, r, ts, rs) = both_engines(&b, &pol);
        assert_eq!(ts, LeadingAreaStatus::Missing, "{name}");
        assert_eq!(rs, LeadingAreaStatus::Missing, "{name}");
        // Same (possibly undefined) area as the policy-off integration.
        let off = both_engines(
            &b,
            &policy(IntegrationMethod::LinearUpLogDown, IvBolusC0Policy::None),
        );
        assert!(
            (t.is_nan() && off.0.is_nan()) || t == off.0,
            "{name}: tensor {t}"
        );
        assert!(
            (r.is_nan() && off.1.is_nan()) || r == off.1,
            "{name}: reference {r}"
        );
    }
}

#[test]
fn leading_area_never_changes_observed_extrema() {
    let b = batch(&TIMES, &monoexp(), Route::IntravenousBolus);
    let tensor = TensorEngine::new(NdarrayBackend);
    let on = tensor
        .compute_exposure_metrics(
            &b,
            &policy(IntegrationMethod::LogDown, IvBolusC0Policy::BackExtrapolate),
        )
        .unwrap();
    // Cmax is the first observed sample (C(0.25)), not the extrapolated C0 = 10.
    assert!(rel_close(on.cmax[[0, 0]], 10.0 * (-0.05f64).exp(), 1e-12));
    assert_eq!(on.tmax[[0, 0]], 0.25);
}

/// A random IV-bolus batch whose first sample is strictly after the dose time.
fn leading_gap_batch() -> impl Strategy<Value = BatchInput> {
    (
        arbitrary_batch_with_route(4, 8, Route::IntravenousBolus),
        0.05f64..1.5,
    )
        .prop_map(|(mut b, shift)| {
            b.actual_time.mapv_inplace(|t| t + shift);
            b
        })
}

fn arbitrary_aumc_rule() -> impl Strategy<Value = AumcLinearRule> {
    prop_oneof![
        Just(AumcLinearRule::TrapezoidOnMoment),
        Just(AumcLinearRule::ExactPiecewiseLinear),
    ]
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(200))]

    /// Fused, eager and APSO tensor exposure paths agree with the independently
    /// implemented reference engine on every AUC/AUMC variant and on the status.
    #[test]
    fn tensor_paths_and_reference_agree_with_leading_area(
        b in leading_gap_batch(),
        aumc_linear_rule in arbitrary_aumc_rule(),
        extrapolate in any::<bool>(),
    ) {
        let pol = IntegrationPolicy {
            aumc_linear_rule,
            iv_bolus_c0: if extrapolate {
                IvBolusC0Policy::BackExtrapolate
            } else {
                IvBolusC0Policy::None
            },
            ..policy(IntegrationMethod::LinearUpLogDown, IvBolusC0Policy::default())
        };
        let tensor = TensorEngine::new(NdarrayBackend);
        let reference = ReferenceEngine::new(ReferenceTerminalMode::RefitEachSuffix);
        let fused = tensor.compute_exposure_metrics(&b, &pol).unwrap();
        let eager = tensor.compute_exposure_metrics_eager(&b, &pol).unwrap();
        let apso = tensor.compute_exposure_metrics_apso(&b, &pol).unwrap();
        let refs = reference.compute_exposure_metrics_with_policy(&b, &pol);
        let t_status = tensor.leading_area_status(&b, &pol);
        let r_status = reference.leading_area_status(&b, &pol);
        prop_assert_eq!(&t_status, &r_status);

        for (i, r) in refs.iter().enumerate() {
            let columns = [
                (r.auc_last_linear, &fused.auc_last_linear, &eager.auc_last_linear, &apso.auc_last_linear),
                (r.aumc_last_linear, &fused.aumc_last_linear, &eager.aumc_last_linear, &apso.aumc_last_linear),
                (r.auc_last_hybrid, &fused.auc_last_hybrid, &eager.auc_last_hybrid, &apso.auc_last_hybrid),
                (r.aumc_last_hybrid, &fused.aumc_last_hybrid, &eager.aumc_last_hybrid, &apso.aumc_last_hybrid),
                (r.auc_last_log, &fused.auc_last_log, &eager.auc_last_log, &apso.auc_last_log),
                (r.aumc_last_log, &fused.aumc_last_log, &eager.aumc_last_log, &apso.aumc_last_log),
            ];
            for (expected, f, e, a) in columns {
                let expected = expected.expect("generator guarantees a segment");
                prop_assert!(rel_close(f[[i, 0]], expected, 1e-8), "fused {} vs {}", f[[i, 0]], expected);
                prop_assert!(rel_close(e[[i, 0]], expected, 1e-8), "eager {} vs {}", e[[i, 0]], expected);
                prop_assert!(rel_close(a[[i, 0]], expected, 1e-8), "apso {} vs {}", a[[i, 0]], expected);
            }
            // Policy off => status is never BackExtrapolated.
            if !extrapolate {
                prop_assert!(t_status[i] != LeadingAreaStatus::BackExtrapolated);
            }
        }
    }
}

/// Sensitivity (`∂AUC/∂c`) and leave-one-timepoint-out deltas include the leading term.
#[test]
fn auc_sensitivity_includes_the_back_extrapolated_leading_segment() {
    let times = [0.4, 1.0, 2.0, 4.0, 8.0, 12.0];
    let conc = [9.0, 7.0, 5.5, 3.0, 1.2, 0.5];
    let tensor = TensorEngine::new(NdarrayBackend);
    for method in [
        IntegrationMethod::Linear,
        IntegrationMethod::LinearUpLogDown,
        IntegrationMethod::LogDown,
    ] {
        let pol = policy(method, IvBolusC0Policy::BackExtrapolate);
        let b = batch(&times, &conc, Route::IntravenousBolus);
        let s = tensor.auc_last_sensitivity(&b, &pol).unwrap();
        let kernel = tensor.compute_exposure_metrics(&b, &pol).unwrap();
        let auc = kernel.auc_last_for(method)[[0, 0]];
        assert!(
            rel_close(s.auc[0], auc, 1e-12),
            "{method:?}: {} vs {auc}",
            s.auc[0]
        );

        // Central finite differences of the production kernel.
        for k in 0..times.len() {
            let eps = 1e-6 * conc[k];
            let (mut up, mut down) = (conc.to_vec(), conc.to_vec());
            up[k] += eps;
            down[k] -= eps;
            let hi = tensor
                .compute_exposure_metrics(&batch(&times, &up, Route::IntravenousBolus), &pol)
                .unwrap()
                .auc_last_for(method)[[0, 0]];
            let lo = tensor
                .compute_exposure_metrics(&batch(&times, &down, Route::IntravenousBolus), &pol)
                .unwrap()
                .auc_last_for(method)[[0, 0]];
            let fd = (hi - lo) / (2.0 * eps);
            assert!(
                (s.d_auc_dc[[0, k]] - fd).abs() < 1e-5 * (1.0 + fd.abs()),
                "{method:?} cell {k}: analytic {} vs fd {fd}",
                s.d_auc_dc[[0, k]]
            );
        }

        // Leave-one-timepoint-out: remove cell k (bridging) and recompute.
        for k in 0..times.len() {
            let rest_t: Vec<f64> = (0..times.len())
                .filter(|&j| j != k)
                .map(|j| times[j])
                .collect();
            let rest_c: Vec<f64> = (0..times.len())
                .filter(|&j| j != k)
                .map(|j| conc[j])
                .collect();
            let without = tensor
                .compute_exposure_metrics(&batch(&rest_t, &rest_c, Route::IntravenousBolus), &pol)
                .unwrap()
                .auc_last_for(method)[[0, 0]];
            assert!(
                (s.loto_delta[[0, k]] - (auc - without)).abs() < 1e-9 * (1.0 + auc.abs()),
                "{method:?} cell {k}: {} vs {}",
                s.loto_delta[[0, k]],
                auc - without
            );
        }
    }
}
