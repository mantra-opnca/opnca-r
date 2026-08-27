//! Randomized tensor-versus-reference differential testing (spec §14.1 Layer 2, Phase
//! 2 gate: "Both engines compute equivalent simple metrics").

use opnca_backend_ndarray::NdarrayBackend;
use opnca_reference_engine::{ReferenceEngine, ReferenceTerminalMode};
use opnca_tensor_engine::TensorEngine;
use opnca_validation::strategies::arbitrary_batch;
use proptest::prelude::*;

proptest! {
    #![proptest_config(ProptestConfig::with_cases(200))]

    #[test]
    fn tensor_and_reference_agree_on_simple_metrics(
        batch in arbitrary_batch(4, 7)
    ) {
        let reference = ReferenceEngine::new(ReferenceTerminalMode::RefitEachSuffix);
        let reference_results = reference.compute_simple_metrics(&batch);

        let tensor = TensorEngine::new(NdarrayBackend);
        let tensor_results = tensor.compute_simple_metrics(&batch).unwrap();

        for (i, reference_metrics) in reference_results.iter().enumerate() {
            // The generator guarantees every profile has at least one valid segment,
            // so both engines must report a value, not a missing/NaN result.
            let ref_cmax = reference_metrics.cmax.expect("generator guarantees usable data");
            let ref_tmax = reference_metrics.tmax.expect("generator guarantees usable data");
            let ref_auc = reference_metrics
                .auc_last_linear
                .expect("generator guarantees usable data");

            prop_assert!(
                (tensor_results.cmax[[i, 0]] - ref_cmax).abs() < 1e-9,
                "cmax mismatch for profile {i}: tensor={}, reference={}",
                tensor_results.cmax[[i, 0]],
                ref_cmax
            );
            prop_assert!(
                (tensor_results.tmax[[i, 0]] - ref_tmax).abs() < 1e-9,
                "tmax mismatch for profile {i}: tensor={}, reference={}",
                tensor_results.tmax[[i, 0]],
                ref_tmax
            );
            prop_assert!(
                (tensor_results.auc_last_linear[[i, 0]] - ref_auc).abs() < 1e-6,
                "auc_last mismatch for profile {i}: tensor={}, reference={}",
                tensor_results.auc_last_linear[[i, 0]],
                ref_auc
            );
        }
    }
}
