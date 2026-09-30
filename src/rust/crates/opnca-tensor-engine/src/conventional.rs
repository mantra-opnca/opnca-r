//! Batch-native deterministic BLQ and missingness handling (spec §8.1-§8.2).
//! The time loop is a scan whose inner operation updates every profile column; no
//! profile is compacted or dispatched back through a one-profile NCA algorithm.

use ndarray::{Array2, Axis, Zip};
use opnca_policy::{BlqPolicy, BlqSubstitution, MissingnessPolicy};
use opnca_types::{BatchInput, ObservationProvenance};

use crate::TensorEngine;

#[derive(Debug, Clone)]
pub struct ConventionalBatch {
    pub batch: BatchInput,
    pub provenance: Vec<ObservationProvenance>,
}

impl<B> TensorEngine<B> {
    pub fn apply_conventional_policies(
        &self,
        input: &BatchInput,
        blq_policy: &BlqPolicy,
        missingness: MissingnessPolicy,
    ) -> Result<ConventionalBatch, String> {
        let (n, t_len) = input.concentration.dim();
        let mut batch = input.clone();

        // Reverse scan: a postdose BLQ is "terminal" when no later original
        // quantifiable observation exists. This retains the raw time axis.
        let mut quantifiable_after = vec![false; n];
        let mut terminal_blq = Array2::<bool>::from_elem((n, t_len), false);
        for t in (0..t_len).rev() {
            for p in 0..n {
                let quantifiable = input.observed[[p, t]]
                    && !input.structural[[p, t]]
                    && !input.blq[[p, t]]
                    && !input.missing[[p, t]]
                    && !input.excluded[[p, t]];
                if input.blq[[p, t]] && input.actual_time[[p, t]] > 0.0 {
                    terminal_blq[[p, t]] = !quantifiable_after[p];
                }
                quantifiable_after[p] |= quantifiable;
            }
        }

        for t in 0..t_len {
            for p in 0..n {
                // An explicit analytical exclusion has higher precedence than a
                // deterministic BLQ substitution and must never be silently undone.
                if !input.blq[[p, t]] || input.structural[[p, t]] || input.excluded[[p, t]] {
                    continue;
                }
                let rule = if input.actual_time[[p, t]] <= 0.0 {
                    blq_policy.predose
                } else if terminal_blq[[p, t]] {
                    blq_policy.terminal
                } else {
                    blq_policy.postdose
                };
                match rule {
                    BlqSubstitution::Exclude => {
                        batch.observed[[p, t]] = false;
                        batch.excluded[[p, t]] = true;
                    }
                    substitution => {
                        let value = match substitution {
                            BlqSubstitution::Zero => 0.0,
                            BlqSubstitution::HalfLloq | BlqSubstitution::LloqOverSqrt2 => {
                                let lloq = input
                                    .lloq
                                    .as_ref()
                                    .map(|x| x[[p, t]])
                                    .filter(|x| x.is_finite() && *x >= 0.0)
                                    .ok_or_else(|| {
                                        format!(
                                            "BLQ substitution requires a finite nonnegative LLOQ at profile {p}, time index {t}"
                                        )
                                    })?;
                                if substitution == BlqSubstitution::HalfLloq {
                                    lloq / 2.0
                                } else {
                                    lloq / 2.0_f64.sqrt()
                                }
                            }
                            BlqSubstitution::Exclude => unreachable!(),
                        };
                        batch.concentration[[p, t]] = value;
                        batch.observed[[p, t]] = true;
                        batch.blq[[p, t]] = false;
                        batch.missing[[p, t]] = false;
                        batch.excluded[[p, t]] = false;
                    }
                }
            }
        }

        let original_count =
            |mask: &Array2<bool>| mask.mapv(usize::from).sum_axis(Axis(1)).to_vec();
        let structural = original_count(&input.structural);
        let missing = original_count(&input.missing);
        let excluded = original_count(&input.excluded);
        let blq = original_count(&input.blq);
        let blq_remaining = original_count(&batch.blq);
        let blq_excluded = Zip::from(&batch.blq)
            .and(&batch.excluded)
            .and(&batch.structural)
            .map_collect(|&b, &e, &s| b && e && !s);
        let blq_excluded = original_count(&blq_excluded);

        // Gap scan over the retained raw axis. Structural cells are barriers under
        // both policies; explicit exclusions and ordinary missing cells bridge only
        // under ExcludeAndBridge.
        let bridge_missing = missingness == MissingnessPolicy::ExcludeAndBridge;
        let usable = crate::usable_mask(&batch);
        let mut last_usable = vec![None; n];
        let mut saw_missing = vec![false; n];
        let mut saw_barrier = vec![false; n];
        let mut bridged = vec![0usize; n];
        let mut unbridged = vec![0usize; n];
        for t in 0..t_len {
            for p in 0..n {
                if usable[[p, t]] {
                    if last_usable[p].is_some() && saw_missing[p] {
                        if bridge_missing && !saw_barrier[p] {
                            bridged[p] += 1;
                        } else {
                            unbridged[p] += 1;
                        }
                    }
                    last_usable[p] = Some(t);
                    saw_missing[p] = false;
                    saw_barrier[p] = false;
                } else if last_usable[p].is_some() {
                    saw_missing[p] |= batch.missing[[p, t]]
                        || batch.blq[[p, t]]
                        || batch.excluded[[p, t]]
                        || batch.structural[[p, t]];
                    saw_barrier[p] |=
                        batch.structural[[p, t]] || (!bridge_missing && batch.excluded[[p, t]]);
                }
            }
        }

        let provenance = (0..n)
            .map(|p| ObservationProvenance {
                structural_cells: structural[p],
                missing_cells: missing[p],
                excluded_cells: excluded[p],
                blq_cells: blq[p],
                blq_substituted_cells: blq[p] - blq_remaining[p],
                blq_excluded_cells: blq_excluded[p],
                bridged_gaps: bridged[p],
                unbridged_gaps: unbridged[p],
            })
            .collect();

        Ok(ConventionalBatch { batch, provenance })
    }
}
