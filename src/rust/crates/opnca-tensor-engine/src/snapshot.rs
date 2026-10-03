//! Prepared analysis-tensor snapshot (issue #55): the exact batch an analysis uses
//! after conventional BLQ/missingness policy, plus its effective masks. Every mask is a
//! whole-batch elementwise operation over `[profile, time]`; nothing here dispatches a
//! per-profile loop.

use ndarray::Zip;
use opnca_policy::{BlqPolicy, MissingnessPolicy};
use opnca_types::{
    AnalysisTensorSnapshot, BatchInput, SnapshotPolicies, SnapshotTensor, TensorSelection,
    TensorStage,
};

use crate::TensorEngine;

impl<B> TensorEngine<B> {
    /// Apply the conventional policies and snapshot the result. `input` is not
    /// modified; the `input`-stage snapshot is taken separately with
    /// [`AnalysisTensorSnapshot::from_input`].
    pub fn prepared_snapshot(
        &self,
        input: &BatchInput,
        blq_policy: &BlqPolicy,
        missingness: MissingnessPolicy,
        selection: &TensorSelection,
    ) -> Result<AnalysisTensorSnapshot, String> {
        selection.validate(&[TensorStage::Prepared])?;
        let prepared = self.apply_conventional_policies(input, blq_policy, missingness)?;
        let batch = &prepared.batch;

        let mut derived = Vec::new();
        if selection.wants("usable") {
            derived.push(SnapshotTensor::bool("usable", crate::usable_mask(batch)));
        }
        if selection.wants("barrier") {
            let bridge = missingness == MissingnessPolicy::ExcludeAndBridge;
            derived.push(SnapshotTensor::bool(
                "barrier",
                crate::barrier_mask(batch, bridge),
            ));
        }
        if selection.wants("blq_substituted") {
            let substituted = Zip::from(&input.blq)
                .and(&input.structural)
                .and(&batch.blq)
                .map_collect(|&was_blq, &structural, &still_blq| {
                    was_blq && !structural && !still_blq
                });
            derived.push(SnapshotTensor::bool("blq_substituted", substituted));
        }

        AnalysisTensorSnapshot::assemble(
            TensorStage::Prepared,
            batch,
            selection,
            derived,
            Some(SnapshotPolicies {
                blq_predose: blq_policy.predose.label().into(),
                blq_postdose: blq_policy.postdose.label().into(),
                blq_terminal: blq_policy.terminal.label().into(),
                missingness: missingness.label().into(),
            }),
            Some(prepared.provenance),
        )
    }
}
