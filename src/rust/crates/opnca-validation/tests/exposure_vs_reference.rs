//! Randomized tensor-versus-reference differential testing for Phase 3's exposure,
//! extrema, and partial-interval surface (spec §14.1 Layer 2; Phase 3 gate:
//! "Analytical and reference-engine exposure results agree").

use ndarray::Array2;
use opnca_backend_ndarray::NdarrayBackend;
use opnca_policy::{AumcLinearRule, IntegrationMethod, IntegrationPolicy};
use opnca_reference_engine::{ReferenceEngine, ReferenceTerminalMode};
use opnca_tensor_engine::TensorEngine;
use opnca_validation::strategies::arbitrary_batch;
use proptest::prelude::*;

/// Relative-or-absolute agreement for AUMC, which can reach magnitudes in the
/// thousands (it scales as concentration times time-squared): a fixed `1e-5` absolute
/// tolerance is too tight at that scale for two independently-implemented formulas
/// (the tensor engine's `expm1`-based stable `phi1`/`phi2` versus the reference
/// engine's direct `ln`/`exp`) to clear, even though they agree to relative
/// double-precision noise. Same fix, same rationale, as
/// `terminal_vs_reference.rs`'s `close_enough` (spec §7.3's cancellation-sensitivity
/// note applies here too, not only to `1/lambda_z`-scaled terminal quantities) —
/// discovered incidentally by Phase 5's differential tests, not a Phase 5 change
/// itself.
fn close_enough(a: f64, b: f64, abs_tol: f64) -> bool {
    (a - b).abs() <= abs_tol.max(1e-8 * a.abs().max(b.abs()))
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

fn arbitrary_aumc_rule() -> impl Strategy<Value = AumcLinearRule> {
    prop_oneof![
        Just(AumcLinearRule::TrapezoidOnMoment),
        Just(AumcLinearRule::ExactPiecewiseLinear),
    ]
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(200))]

    /// Both engines under both linear-segment AUMC rules (the reference engine's
    /// trapezoid/exact arms are independently written, so this is a real
    /// cross-check of each rule, not one formula copied twice).
    #[test]
    fn tensor_and_reference_agree_on_exposure_metrics(
        batch in arbitrary_batch(4, 7),
        aumc_linear_rule in arbitrary_aumc_rule(),
    ) {
        let policy = IntegrationPolicy { aumc_linear_rule, ..linear_policy() };
        let reference = ReferenceEngine::new(ReferenceTerminalMode::RefitEachSuffix);
        let reference_results = reference.compute_exposure_metrics_with_policy(&batch, &policy);

        let tensor = TensorEngine::new(NdarrayBackend);
        let tensor_results = tensor.compute_exposure_metrics(&batch, &policy).unwrap();
        let eager_results = tensor
            .compute_exposure_metrics_eager(&batch, &policy)
            .unwrap();

        for (i, r) in reference_results.iter().enumerate() {
            let cmax = r.cmax.expect("generator guarantees usable data");
            let tmax = r.tmax.expect("generator guarantees usable data");
            let cmin = r.cmin.expect("generator guarantees usable data");
            let tmin = r.tmin.expect("generator guarantees usable data");
            let clast = r.clast.expect("generator guarantees usable data");
            let tlast = r.tlast.expect("generator guarantees usable data");
            let auc_lin = r.auc_last_linear.expect("generator guarantees usable data");
            let aumc_lin = r.aumc_last_linear.expect("generator guarantees usable data");
            let auc_hyb = r.auc_last_hybrid.expect("generator guarantees usable data");
            let aumc_hyb = r.aumc_last_hybrid.expect("generator guarantees usable data");
            let auc_log = r.auc_last_log.expect("generator guarantees usable data");
            let aumc_log = r.aumc_last_log.expect("generator guarantees usable data");

            prop_assert_eq!(tensor_results.cmax[[i, 0]], eager_results.cmax[[i, 0]]);
            prop_assert_eq!(tensor_results.tmax[[i, 0]], eager_results.tmax[[i, 0]]);
            prop_assert_eq!(tensor_results.cmin[[i, 0]], eager_results.cmin[[i, 0]]);
            prop_assert_eq!(tensor_results.tmin[[i, 0]], eager_results.tmin[[i, 0]]);
            prop_assert_eq!(tensor_results.clast[[i, 0]], eager_results.clast[[i, 0]]);
            prop_assert_eq!(tensor_results.tlast[[i, 0]], eager_results.tlast[[i, 0]]);
            prop_assert!(close_enough(
                tensor_results.auc_last_linear[[i, 0]],
                eager_results.auc_last_linear[[i, 0]],
                1e-10,
            ));
            prop_assert!(close_enough(
                tensor_results.aumc_last_linear[[i, 0]],
                eager_results.aumc_last_linear[[i, 0]],
                1e-10,
            ));
            prop_assert!(close_enough(
                tensor_results.auc_last_hybrid[[i, 0]],
                eager_results.auc_last_hybrid[[i, 0]],
                1e-10,
            ));
            prop_assert!(close_enough(
                tensor_results.aumc_last_hybrid[[i, 0]],
                eager_results.aumc_last_hybrid[[i, 0]],
                1e-10,
            ));

            prop_assert!(close_enough(
                tensor_results.auc_last_log[[i, 0]],
                eager_results.auc_last_log[[i, 0]],
                1e-10,
            ));
            prop_assert!(close_enough(
                tensor_results.aumc_last_log[[i, 0]],
                eager_results.aumc_last_log[[i, 0]],
                1e-10,
            ));

            prop_assert!((tensor_results.cmax[[i, 0]] - cmax).abs() < 1e-9);
            prop_assert!((tensor_results.tmax[[i, 0]] - tmax).abs() < 1e-9);
            prop_assert!((tensor_results.cmin[[i, 0]] - cmin).abs() < 1e-9);
            prop_assert!((tensor_results.tmin[[i, 0]] - tmin).abs() < 1e-9);
            prop_assert!((tensor_results.clast[[i, 0]] - clast).abs() < 1e-9);
            prop_assert!((tensor_results.tlast[[i, 0]] - tlast).abs() < 1e-9);
            prop_assert!(
                (tensor_results.auc_last_linear[[i, 0]] - auc_lin).abs() < 1e-6,
                "auc_last_linear mismatch: tensor={}, reference={}",
                tensor_results.auc_last_linear[[i, 0]],
                auc_lin
            );
            prop_assert!(
                close_enough(tensor_results.aumc_last_linear[[i, 0]], aumc_lin, 1e-5),
                "aumc_last_linear mismatch: tensor={}, reference={}",
                tensor_results.aumc_last_linear[[i, 0]],
                aumc_lin
            );
            prop_assert!(
                (tensor_results.auc_last_hybrid[[i, 0]] - auc_hyb).abs() < 1e-6,
                "auc_last_hybrid mismatch: tensor={}, reference={}",
                tensor_results.auc_last_hybrid[[i, 0]],
                auc_hyb
            );
            prop_assert!(
                close_enough(tensor_results.aumc_last_hybrid[[i, 0]], aumc_hyb, 1e-5),
                "aumc_last_hybrid mismatch: tensor={}, reference={}",
                tensor_results.aumc_last_hybrid[[i, 0]],
                aumc_hyb
            );
            prop_assert!(
                (tensor_results.auc_last_log[[i, 0]] - auc_log).abs() < 1e-6,
                "auc_last_log mismatch: tensor={}, reference={}",
                tensor_results.auc_last_log[[i, 0]],
                auc_log
            );
            prop_assert!(
                close_enough(tensor_results.aumc_last_log[[i, 0]], aumc_log, 1e-5),
                "aumc_last_log mismatch: tensor={}, reference={}",
                tensor_results.aumc_last_log[[i, 0]],
                aumc_log
            );
        }
    }

    #[test]
    fn partial_auc_reuse_naive_and_reference_all_agree(
        batch in arbitrary_batch(3, 6),
        frac_a in 0.0f64..1.0,
        frac_b in 0.0f64..1.0,
    ) {
        let n_profiles = batch.concentration.nrows();
        let last_col = batch.actual_time.ncols() - 1;
        let mut bounds = Array2::<f64>::zeros((n_profiles, 2));
        for i in 0..n_profiles {
            let max_time = batch.actual_time[[i, last_col]];
            bounds[[i, 0]] = max_time * frac_a;
            bounds[[i, 1]] = max_time * frac_b;
        }

        let tensor = TensorEngine::new(NdarrayBackend);
        let reuse = tensor.partial_auc_reuse(&batch, &bounds, &linear_policy()).unwrap();
        let naive_tensor = tensor.partial_auc_naive(&batch, &bounds, &linear_policy()).unwrap();

        let reference = ReferenceEngine::new(ReferenceTerminalMode::RefitEachSuffix);
        let reference_partial =
            reference.compute_partial_auc(&batch, &bounds, IntegrationMethod::Linear);

        for i in 0..n_profiles {
            for k in 0..2 {
                prop_assert!(
                    (reuse[[i, k]] - naive_tensor[[i, k]]).abs() < 1e-6,
                    "reuse vs naive mismatch at [{i},{k}]: reuse={}, naive={}",
                    reuse[[i, k]],
                    naive_tensor[[i, k]]
                );
                prop_assert!(
                    (reuse[[i, k]] - reference_partial[[i, k]]).abs() < 1e-6,
                    "reuse vs reference mismatch at [{i},{k}]: reuse={}, reference={}",
                    reuse[[i, k]],
                    reference_partial[[i, k]]
                );
            }
        }
    }
}

/// Regression test for issue #17: wide dynamic-range bridged gap with a tiny concentration
/// difference (small q ~ 1.2e-4), where catastrophic cancellation in the naive direct
/// log-moment formula previously caused tensor/reference AUMC disagreement.
#[test]
fn issue_17_small_q_bridged_gap_regression() {
    use opnca_types::{AxisLayout, BatchInput, BatchMetadata, ProfileId, Route, UnitSpecification};

    let n = 7;
    let actual_time = ndarray::arr2(&[
        [0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06],
        [0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06],
        [
            0.0,
            0.01,
            4.1932304026979885,
            6.433405177481132,
            6.443405177481131,
            6.453405177481131,
            6.463405177481131,
        ],
        [0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06],
    ]);
    let concentration = ndarray::arr2(&[
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [
            0.0,
            98.94059782705706,
            0.0,
            98.92824648560241,
            0.0,
            0.0,
            0.0,
        ],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    ]);
    let mut missing = Array2::from_elem((4, n), false);
    missing[[2, 2]] = true;

    let batch = BatchInput {
        concentration,
        actual_time,
        nominal_time: None,
        structural: Array2::from_elem((4, n), false),
        observed: Array2::from_elem((4, n), true),
        blq: Array2::from_elem((4, n), false),
        missing,
        excluded: Array2::from_elem((4, n), false),
        lloq: None,
        layout: AxisLayout::DenseRectangular,
        metadata: BatchMetadata {
            profile_ids: vec![
                ProfileId("P0".into()),
                ProfileId("P1".into()),
                ProfileId("P2".into()),
                ProfileId("P3".into()),
            ],
            dose: Array2::from_elem((4, 1), 100.0),
            route: vec![
                Route::Extravascular,
                Route::Extravascular,
                Route::Extravascular,
                Route::Extravascular,
            ],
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
    };

    let reference = ReferenceEngine::new(ReferenceTerminalMode::RefitEachSuffix);
    let ref_results = reference.compute_exposure_metrics(&batch);

    let tensor = TensorEngine::new(NdarrayBackend);
    let tensor_results = tensor
        .compute_exposure_metrics(&batch, &linear_policy())
        .unwrap();

    let t_aumc = tensor_results.aumc_last_hybrid[[2, 0]];
    let r_aumc = ref_results[2].aumc_last_hybrid.unwrap();

    assert!(
        (t_aumc - r_aumc).abs() < 1e-8,
        "AUMC-hybrid mismatch: tensor={t_aumc}, reference={r_aumc}"
    );
}
