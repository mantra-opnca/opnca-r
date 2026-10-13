//! Operator and algebraic property tests for Phase 3 exposure integration (spec
//! §14.3), run against the tensor engine's fused kernel over randomized batches.

use ndarray::Array2;
use opnca_backend_ndarray::NdarrayBackend;
use opnca_policy::{IntegrationMethod, IntegrationPolicy};
use opnca_tensor_engine::TensorEngine;
use opnca_validation::strategies::arbitrary_batch;
use proptest::prelude::*;

fn linear_policy() -> IntegrationPolicy {
    IntegrationPolicy {
        method: IntegrationMethod::Linear,
        bridge_missing: true,
        actual_time_required: true,
        aumc_linear_rule: opnca_policy::AumcLinearRule::default(),
        iv_bolus_c0: opnca_policy::IvBolusC0Policy::default(),
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(200))]

    /// Linear AUC homogeneity in concentration (spec §4.1: linear AUC is linear in
    /// `C` for fixed `A`): scaling every concentration by `k` scales AUC by `k`.
    #[test]
    fn linear_auc_is_homogeneous_in_concentration(
        batch in arbitrary_batch(3, 6),
        k in 0.1f64..10.0,
    ) {
        let tensor = TensorEngine::new(NdarrayBackend);
        let base = tensor.compute_exposure_metrics(&batch, &linear_policy()).unwrap();

        let mut scaled = batch.clone();
        scaled.concentration.mapv_inplace(|c| c * k);
        let scaled_out = tensor.compute_exposure_metrics(&scaled, &linear_policy()).unwrap();

        for i in 0..batch.concentration.nrows() {
            prop_assert!(
                (scaled_out.auc_last_linear[[i, 0]] - k * base.auc_last_linear[[i, 0]]).abs()
                    < 1e-6 * (1.0 + base.auc_last_linear[[i, 0]].abs()),
                "profile {i}: scaled={}, k*base={}",
                scaled_out.auc_last_linear[[i, 0]],
                k * base.auc_last_linear[[i, 0]]
            );
        }
    }

    /// Invariance of AUC to a shared translation of all times (spec §4.1's linear
    /// segment operator depends only on `H = A+ - A-`, not on absolute time; spec
    /// §14.3's "Invariance of AUC to a shared translation of all times").
    #[test]
    fn linear_auc_is_invariant_to_a_shared_time_translation(
        batch in arbitrary_batch(3, 6),
        shift in -50.0f64..50.0,
    ) {
        let tensor = TensorEngine::new(NdarrayBackend);
        let base = tensor.compute_exposure_metrics(&batch, &linear_policy()).unwrap();

        let mut shifted = batch.clone();
        shifted.actual_time.mapv_inplace(|t| t + shift);
        let shifted_out = tensor.compute_exposure_metrics(&shifted, &linear_policy()).unwrap();

        for i in 0..batch.concentration.nrows() {
            prop_assert!(
                (shifted_out.auc_last_linear[[i, 0]] - base.auc_last_linear[[i, 0]]).abs()
                    < 1e-6 * (1.0 + base.auc_last_linear[[i, 0]].abs()),
                "profile {i}: shifted={}, base={}",
                shifted_out.auc_last_linear[[i, 0]],
                base.auc_last_linear[[i, 0]]
            );
        }
    }

    /// Correct translation behavior of AUMC (spec §14.3): unlike AUC, AUMC is NOT
    /// translation-invariant. Shifting every actual time by a constant `c` satisfies
    /// the exact identity `AUMC' = AUMC + c*AUC` (derivable directly from spec §5.5's
    /// segment moment formulas — every segment's linear or log moment picks up exactly
    /// `c` times that segment's own exposure contribution under a constant shift).
    #[test]
    fn aumc_translates_by_shift_times_auc(
        batch in arbitrary_batch(3, 6),
        shift in -50.0f64..50.0,
    ) {
        let tensor = TensorEngine::new(NdarrayBackend);
        let base = tensor.compute_exposure_metrics(&batch, &linear_policy()).unwrap();

        let mut shifted = batch.clone();
        shifted.actual_time.mapv_inplace(|t| t + shift);
        let shifted_out = tensor.compute_exposure_metrics(&shifted, &linear_policy()).unwrap();

        for i in 0..batch.concentration.nrows() {
            let expected = base.aumc_last_linear[[i, 0]] + shift * base.auc_last_linear[[i, 0]];
            prop_assert!(
                (shifted_out.aumc_last_linear[[i, 0]] - expected).abs()
                    < 1e-4 * (1.0 + expected.abs()),
                "profile {i}: shifted_aumc={}, expected={}",
                shifted_out.aumc_last_linear[[i, 0]],
                expected
            );
        }
    }

    /// Agreement between direct integration and cumulative-difference interval
    /// queries (spec §14.3): the reuse-based partial-AUC path evaluated at the last
    /// usable time must equal the directly-reduced `auc_last_linear`.
    #[test]
    fn partial_auc_at_the_final_time_matches_direct_auc_last(
        batch in arbitrary_batch(3, 6),
    ) {
        let tensor = TensorEngine::new(NdarrayBackend);
        let out = tensor.compute_exposure_metrics(&batch, &linear_policy()).unwrap();

        let last_col = batch.actual_time.ncols() - 1;
        let n = batch.concentration.nrows();
        let mut bounds = Array2::<f64>::zeros((n, 1));
        for i in 0..n {
            bounds[[i, 0]] = batch.actual_time[[i, last_col]];
        }
        let partial = tensor.partial_auc_reuse(&batch, &bounds, &linear_policy()).unwrap();

        for i in 0..n {
            prop_assert!(
                (partial[[i, 0]] - out.auc_last_linear[[i, 0]]).abs()
                    < 1e-6 * (1.0 + out.auc_last_linear[[i, 0]].abs()),
                "profile {i}: partial={}, auc_last={}",
                partial[[i, 0]],
                out.auc_last_linear[[i, 0]]
            );
        }
    }

    /// Correct masking of invalid logarithms (spec §14.3, §5.4): a hybrid-method
    /// integration must never produce NaN/infinite AUC or AUMC, even when some
    /// segments are non-positive or rising and therefore ineligible for the log
    /// branch. The `select`/masking discipline in `integrate_segments` must keep the
    /// inactive branch from poisoning the active one.
    #[test]
    fn hybrid_integration_never_produces_nan_even_with_nonpositive_or_rising_segments(
        batch in arbitrary_batch(3, 6),
    ) {
        let tensor = TensorEngine::new(NdarrayBackend);
        let hybrid_policy = IntegrationPolicy {
            method: IntegrationMethod::LinearUpLogDown,
            ..linear_policy()
        };
        let out = tensor.compute_exposure_metrics(&batch, &hybrid_policy).unwrap();
        for i in 0..batch.concentration.nrows() {
            prop_assert!(out.auc_last_hybrid[[i, 0]].is_finite());
            prop_assert!(out.aumc_last_hybrid[[i, 0]].is_finite());
        }
    }

    /// Same masking discipline for the pure log-down rule, which additionally takes the
    /// log branch on rising segments: non-positive endpoints must still fall back to the
    /// linear rule without poisoning the sum.
    #[test]
    fn pure_log_down_integration_never_produces_nan_even_with_nonpositive_segments(
        batch in arbitrary_batch(3, 6),
    ) {
        let tensor = TensorEngine::new(NdarrayBackend);
        let policy = IntegrationPolicy {
            method: IntegrationMethod::LogDown,
            ..linear_policy()
        };
        let out = tensor.compute_exposure_metrics(&batch, &policy).unwrap();
        for i in 0..batch.concentration.nrows() {
            prop_assert!(out.auc_last_log[[i, 0]].is_finite());
            prop_assert!(out.aumc_last_log[[i, 0]].is_finite());
        }
    }

    /// Exact actual-minus-nominal AUC identity for fixed endpoint graphs (spec §5.3,
    /// §14.3): perturbing actual times by small per-position deviations while keeping
    /// the usable mask (and therefore the segment graph) fixed changes AUC by exactly
    /// `(1/2) * sum over valid segments of (C_r + C_s) * (delta_s - delta_r)`.
    #[test]
    fn auc_changes_by_the_exact_timing_deviation_identity(
        batch in arbitrary_batch(3, 6),
        deltas in proptest::collection::vec(-1e-4f64..1e-4, 6),
    ) {
        let tensor = TensorEngine::new(NdarrayBackend);
        let base = tensor.compute_exposure_metrics(&batch, &linear_policy()).unwrap();

        let mut perturbed = batch.clone();
        for i in 0..perturbed.actual_time.nrows() {
            for (j, &delta) in deltas.iter().enumerate() {
                perturbed.actual_time[[i, j]] += delta;
            }
        }
        let perturbed_out = tensor.compute_exposure_metrics(&perturbed, &linear_policy()).unwrap();

        for i in 0..batch.concentration.nrows() {
            let usable: Vec<bool> = (0..batch.concentration.ncols())
                .map(|j| {
                    batch.observed[[i, j]] && !batch.missing[[i, j]] && !batch.excluded[[i, j]]
                })
                .collect();
            let mut predicted_delta = 0.0;
            let mut prev: Option<usize> = None;
            for j in 0..usable.len() {
                if !usable[j] {
                    continue;
                }
                if let Some(p) = prev {
                    let c_r = batch.concentration[[i, p]];
                    let c_s = batch.concentration[[i, j]];
                    predicted_delta += 0.5 * (c_r + c_s) * (deltas[j] - deltas[p]);
                }
                prev = Some(j);
            }
            let actual_delta =
                perturbed_out.auc_last_linear[[i, 0]] - base.auc_last_linear[[i, 0]];
            prop_assert!(
                (actual_delta - predicted_delta).abs() < 1e-6 * (1.0 + predicted_delta.abs()),
                "profile {i}: actual_delta={actual_delta}, predicted_delta={predicted_delta}"
            );
        }
    }
}
