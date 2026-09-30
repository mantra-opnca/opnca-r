//! Independent profile-wise reference implementation of conventional BLQ and
//! missingness policies (spec §8.1-§8.2). This intentionally does not share the
//! tensor engine's scan implementation.

use opnca_policy::{BlqPolicy, BlqSubstitution, MissingnessPolicy};
use opnca_types::{BatchInput, ObservationProvenance};

use crate::ReferenceEngine;

#[derive(Debug, Clone)]
pub struct ConventionalBatch {
    pub batch: BatchInput,
    pub provenance: Vec<ObservationProvenance>,
}

impl ReferenceEngine {
    pub fn apply_conventional_policies(
        &self,
        input: &BatchInput,
        policy: &BlqPolicy,
        missingness: MissingnessPolicy,
    ) -> Result<ConventionalBatch, String> {
        let (n, t_len) = input.concentration.dim();
        let mut batch = input.clone();
        let mut provenance = Vec::with_capacity(n);

        for p in 0..n {
            let last_quantifiable = (0..t_len).rev().find(|&t| {
                input.observed[[p, t]]
                    && !input.structural[[p, t]]
                    && !input.blq[[p, t]]
                    && !input.missing[[p, t]]
                    && !input.excluded[[p, t]]
            });
            let mut info = ObservationProvenance::default();
            for t in 0..t_len {
                info.structural_cells += usize::from(input.structural[[p, t]]);
                info.missing_cells += usize::from(input.missing[[p, t]]);
                info.excluded_cells += usize::from(input.excluded[[p, t]]);
                info.blq_cells += usize::from(input.blq[[p, t]]);
                if !input.blq[[p, t]] || input.structural[[p, t]] || input.excluded[[p, t]] {
                    continue;
                }
                let rule = if input.actual_time[[p, t]] <= 0.0 {
                    policy.predose
                } else if last_quantifiable.map(|last| t > last).unwrap_or(true) {
                    policy.terminal
                } else {
                    policy.postdose
                };
                match rule {
                    BlqSubstitution::Exclude => {
                        batch.observed[[p, t]] = false;
                        batch.excluded[[p, t]] = true;
                    }
                    substitution => {
                        let lloq = || {
                            input
                                .lloq
                                .as_ref()
                                .map(|x| x[[p, t]])
                                .filter(|x| x.is_finite() && *x >= 0.0)
                                .ok_or_else(|| {
                                    format!(
                                        "BLQ substitution requires a finite nonnegative LLOQ at profile {p}, time index {t}"
                                    )
                                })
                        };
                        batch.concentration[[p, t]] = match substitution {
                            BlqSubstitution::Zero => 0.0,
                            BlqSubstitution::HalfLloq => lloq()? / 2.0,
                            BlqSubstitution::LloqOverSqrt2 => lloq()? / 2.0_f64.sqrt(),
                            BlqSubstitution::Exclude => unreachable!(),
                        };
                        batch.observed[[p, t]] = true;
                        batch.blq[[p, t]] = false;
                        batch.missing[[p, t]] = false;
                        batch.excluded[[p, t]] = false;
                        info.blq_substituted_cells += 1;
                    }
                }
            }
            info.blq_excluded_cells = (0..t_len)
                .filter(|&t| {
                    batch.blq[[p, t]] && batch.excluded[[p, t]] && !batch.structural[[p, t]]
                })
                .count();

            let mut previous_usable = None;
            let mut missing_gap = false;
            let mut barrier = false;
            for t in 0..t_len {
                let usable = batch.observed[[p, t]]
                    && !batch.structural[[p, t]]
                    && !batch.blq[[p, t]]
                    && !batch.missing[[p, t]]
                    && !batch.excluded[[p, t]];
                if usable {
                    if previous_usable.is_some() && missing_gap {
                        if missingness == MissingnessPolicy::ExcludeAndBridge && !barrier {
                            info.bridged_gaps += 1;
                        } else {
                            info.unbridged_gaps += 1;
                        }
                    }
                    previous_usable = Some(t);
                    missing_gap = false;
                    barrier = false;
                } else if previous_usable.is_some() {
                    missing_gap |= batch.missing[[p, t]]
                        || batch.blq[[p, t]]
                        || batch.excluded[[p, t]]
                        || batch.structural[[p, t]];
                    barrier |= batch.structural[[p, t]]
                        || (missingness != MissingnessPolicy::ExcludeAndBridge
                            && batch.excluded[[p, t]]);
                }
            }
            provenance.push(info);
        }
        Ok(ConventionalBatch { batch, provenance })
    }
}
