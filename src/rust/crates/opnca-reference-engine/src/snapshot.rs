//! Prepared analysis-tensor snapshot for the reference engine (issue #55). Written
//! independently of the tensor engine's batch-wide masks: each effective mask is built
//! with an ordinary profile-by-profile, cell-by-cell loop, so differential tests of
//! the two snapshots are a real cross-check rather than a shared implementation.

use ndarray::Array2;
use opnca_policy::{BlqPolicy, MissingnessPolicy};
use opnca_types::{
    AnalysisTensorSnapshot, BatchInput, SnapshotPolicies, SnapshotTensor, TensorSelection,
    TensorStage,
};

use crate::ReferenceEngine;

impl ReferenceEngine {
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
        let (n, t_len) = batch.concentration.dim();
        let bridge = missingness == MissingnessPolicy::ExcludeAndBridge;

        let mut usable = Array2::<bool>::from_elem((n, t_len), false);
        let mut barrier = Array2::<bool>::from_elem((n, t_len), false);
        let mut substituted = Array2::<bool>::from_elem((n, t_len), false);
        for p in 0..n {
            for t in 0..t_len {
                usable[[p, t]] = batch.observed[[p, t]]
                    && !batch.structural[[p, t]]
                    && !batch.blq[[p, t]]
                    && !batch.missing[[p, t]]
                    && !batch.excluded[[p, t]];
                barrier[[p, t]] = batch.structural[[p, t]]
                    || (!bridge && (batch.excluded[[p, t]] || batch.missing[[p, t]]));
                substituted[[p, t]] =
                    input.blq[[p, t]] && !input.structural[[p, t]] && !batch.blq[[p, t]];
            }
        }

        let mut derived = Vec::new();
        for (name, mask) in [
            ("usable", usable),
            ("barrier", barrier),
            ("blq_substituted", substituted),
        ] {
            if selection.wants(name) {
                derived.push(SnapshotTensor::bool(name, mask));
            }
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
