//! IV-bolus leading area: the exposure from the dose time to the first sample when no
//! `t = 0` row exists (spec §5.8, issue #58).
//!
//! Time is elapsed-from-dose, so the dose time is `actual_time == 0`. For an
//! `IntravenousBolus` profile whose first usable sample is at `t1 > 0`, the integral that
//! starts at that sample misses `∫_0^{t1} C dt`. Under [`IvBolusC0Policy::BackExtrapolate`]
//! this module estimates `C0 = C1 · exp(k · t1)`, `k = ln(C1/C2) / (t2 − t1)`, from the first
//! two usable samples (`C1 > C2 > 0`) and adds the `(0, C0) → (t1, C1)` segment to every
//! AUC-last/AUMC-last variant.
//!
//! Execution shape: one forward scan over the time axis updates every profile column
//! (first/second usable sample), then the leading segments of *all* profiles are integrated
//! at once by running the production fused exposure kernel on a two-column auxiliary batch
//! `[(0, C0), (t1, C1)]`. Reusing that kernel keeps the leading segment on exactly the same
//! linear / log / AUMC-rule arithmetic as every other segment. `C0` is never used for
//! `Cmax`/`Tmax`/`Clast` or the terminal regression — those stay observed-only.

use ndarray::Array2;
use opnca_backend_api::FusedNcaKernels;
use opnca_policy::{IntegrationPolicy, IvBolusC0Policy};
use opnca_types::{BatchInput, LeadingAreaStatus, Route};

use crate::exposure::ExposureMetricsBatch;
use crate::TensorEngine;

/// Per-profile result of the leading-segment scan, all columns `[profile]`.
pub struct LeadingScan {
    pub status: Vec<LeadingAreaStatus>,
    /// First usable sample time / concentration (valid where `status != NotApplicable`).
    t1: Vec<f64>,
    c1: Vec<f64>,
    /// Back-extrapolated `C0`; `NaN` unless `status == BackExtrapolated`.
    c0: Vec<f64>,
}

impl<B> TensorEngine<B> {
    /// Batch-wide scan: which profiles have a leading gap and whether `C0` is estimable.
    pub fn leading_scan(&self, batch: &BatchInput, integration: &IntegrationPolicy) -> LeadingScan {
        let (n, t_len) = batch.concentration.dim();
        let usable = crate::usable_mask(batch);
        let mut seen = vec![0usize; n];
        let mut t1 = vec![f64::NAN; n];
        let mut c1 = vec![f64::NAN; n];
        let mut t2 = vec![f64::NAN; n];
        let mut c2 = vec![f64::NAN; n];
        for t in 0..t_len {
            for p in 0..n {
                if !usable[[p, t]] {
                    continue;
                }
                match seen[p] {
                    0 => {
                        t1[p] = batch.actual_time[[p, t]];
                        c1[p] = batch.concentration[[p, t]];
                    }
                    1 => {
                        t2[p] = batch.actual_time[[p, t]];
                        c2[p] = batch.concentration[[p, t]];
                    }
                    _ => {}
                }
                seen[p] += 1;
            }
        }

        let mut status = vec![LeadingAreaStatus::NotApplicable; n];
        let mut c0 = vec![f64::NAN; n];
        for p in 0..n {
            let gap =
                batch.metadata.route[p] == Route::IntravenousBolus && seen[p] > 0 && t1[p] > 0.0;
            if !gap {
                continue;
            }
            let estimable = seen[p] >= 2
                && t2[p] > t1[p]
                && c1[p].is_finite()
                && c2[p].is_finite()
                && c2[p] > 0.0
                && c1[p] > c2[p];
            if integration.iv_bolus_c0 == IvBolusC0Policy::BackExtrapolate && estimable {
                let k = (c1[p] / c2[p]).ln() / (t2[p] - t1[p]);
                c0[p] = c1[p] * (k * t1[p]).exp();
                status[p] = LeadingAreaStatus::BackExtrapolated;
            } else {
                status[p] = LeadingAreaStatus::Missing;
            }
        }
        LeadingScan { status, t1, c1, c0 }
    }

    /// Per-profile leading-area outcome, used by the metric graph to attach
    /// `C0BackExtrapolated` / `LeadingAreaMissing`.
    pub fn leading_area_status(
        &self,
        batch: &BatchInput,
        integration: &IntegrationPolicy,
    ) -> Vec<LeadingAreaStatus> {
        self.leading_scan(batch, integration).status
    }
}

impl<B> TensorEngine<B>
where
    B: FusedNcaKernels<
        FloatTensor = Array2<f64>,
        BoolTensor = Array2<bool>,
        IndexTensor = Array2<i64>,
    >,
{
    /// Add the leading `(0, C0) → (t1, C1)` segment to every AUC-last/AUMC-last variant of
    /// `metrics` for the profiles whose `C0` was back-extrapolated. Profiles with no
    /// finite AUC (no usable segment) are left `NaN`.
    pub(crate) fn add_leading_area(
        &self,
        batch: &BatchInput,
        integration: &IntegrationPolicy,
        metrics: &mut ExposureMetricsBatch,
    ) -> Result<(), B::Error> {
        let scan = self.leading_scan(batch, integration);
        let n = scan.status.len();
        if !scan.status.contains(&LeadingAreaStatus::BackExtrapolated) {
            return Ok(());
        }
        let has_lead: Vec<bool> = scan
            .status
            .iter()
            .map(|s| *s == LeadingAreaStatus::BackExtrapolated)
            .collect();
        let mut time = Array2::<f64>::zeros((n, 2));
        let mut conc = Array2::<f64>::zeros((n, 2));
        let mut usable = Array2::<bool>::from_elem((n, 2), false);
        let barrier = Array2::<bool>::from_elem((n, 2), false);
        for p in 0..n {
            if has_lead[p] {
                time[[p, 1]] = scan.t1[p];
                conc[[p, 0]] = scan.c0[p];
                conc[[p, 1]] = scan.c1[p];
                usable[[p, 0]] = true;
                usable[[p, 1]] = true;
            }
        }
        let lead = self.backend.exposure_metrics(
            &time,
            &conc,
            &usable,
            &barrier,
            integration.aumc_linear_rule,
        )?;
        let add = |main: &mut Array2<f64>, extra: &Array2<f64>| {
            for p in 0..n {
                if has_lead[p] && main[[p, 0]].is_finite() && extra[[p, 0]].is_finite() {
                    main[[p, 0]] += extra[[p, 0]];
                }
            }
        };
        add(&mut metrics.auc_last_linear, &lead.auc_last_linear);
        add(&mut metrics.aumc_last_linear, &lead.aumc_last_linear);
        add(&mut metrics.auc_last_hybrid, &lead.auc_last_hybrid);
        add(&mut metrics.aumc_last_hybrid, &lead.aumc_last_hybrid);
        add(&mut metrics.auc_last_log, &lead.auc_last_log);
        add(&mut metrics.aumc_last_log, &lead.aumc_last_log);
        Ok(())
    }
}
