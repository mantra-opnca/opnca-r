//! Whole-batch sensitivity of `AUC_last` to each concentration, under the same segment
//! rule the production exposure kernel integrates with (spec §5.1, §5.4).
//!
//! For a segment between the previous usable point `i` and the current point `j`, with
//! `h = t_j - t_i`:
//!
//! * linear: `E = h (c_i + c_j) / 2`, so `∂E/∂c_i = ∂E/∂c_j = h/2`;
//! * log (`LinearUpLogDown`: `c_j < c_i`, both positive; `LogDown`: `c_j != c_i`, both
//!   positive, so rising segments too): `E = h (c_i - c_j) / q` with
//!   `q = ln c_i - ln c_j`, so `∂E/∂c_i = h·g1(q)` and `∂E/∂c_j = h·g2(q)` where
//!   `g1(q) = (e^{-q} - 1 + q)/q²` and `g2(q) = g1(-q)` (`q < 0` on a rising segment).
//!   Both tend to `1/2` as `q → 0`, so the derivative is continuous across the
//!   linear/log boundary.
//!
//! At exactly `c_j = 0` the segment is linear but the log limit is zero, so the
//! derivative is discontinuous there and large for `c_j ≈ 0`; finite-difference checks
//! must stay away from zero.
//!
//! Every quantity below is a `[profile, time]` array built from whole-batch backend
//! primitives (`previous_valid_index`, `gather_time`, `cumsum_time`) plus bounded
//! `(profile, time)` index bookkeeping — the same shape as `exposure.rs` — with no
//! per-profile execution unit.

use ndarray::Array2;
use opnca_backend_api::FusedNcaKernels;
use opnca_policy::{IntegrationMethod, IntegrationPolicy, IvBolusC0Policy};
use opnca_types::{BatchInput, Route};

use crate::{barrier_mask, usable_mask, TensorEngine};

/// Per-segment exposure rule, one per [`IntegrationMethod`] (see
/// `ExposureMetricsBatch::auc_last_for`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SegmentRule {
    Linear,
    /// Linear-up/log-down: log only on a declining positive segment.
    Hybrid,
    /// Pure log-down: log on any positive segment with unequal endpoints.
    LogDown,
}

impl From<IntegrationMethod> for SegmentRule {
    fn from(method: IntegrationMethod) -> Self {
        match method {
            IntegrationMethod::Linear => SegmentRule::Linear,
            IntegrationMethod::LinearUpLogDown => SegmentRule::Hybrid,
            IntegrationMethod::LogDown => SegmentRule::LogDown,
        }
    }
}

/// Sensitivity of `AUC_last` to each cell of a prepared batch.
#[derive(Debug, Clone)]
pub struct AucSensitivity {
    /// `AUC_last` per profile (`NaN` when no segment forms), `[profile]`.
    pub auc: Vec<f64>,
    /// `∂AUC_last / ∂C[p, t]`; zero at cells that are not usable.
    pub d_auc_dc: Array2<f64>,
    /// `AUC_last − AUC_last(without cell [p, t])`, where removing a cell bridges across
    /// it only when the integration policy bridges (an excluded cell is a barrier
    /// otherwise). Zero at cells that are not usable. A profile left without a segment
    /// counts as zero exposure.
    pub loto_delta: Array2<f64>,
}

/// Exposure of one segment under `rule`.
pub fn segment_exposure(rule: SegmentRule, h: f64, c0: f64, c1: f64) -> f64 {
    if uses_log(rule, c0, c1) {
        h * (c0 - c1) / log_ratio(c0, c1)
    } else {
        h * (c0 + c1) / 2.0
    }
}

/// `(∂E/∂c0, ∂E/∂c1)` of one segment under `rule`.
pub fn segment_partials(rule: SegmentRule, h: f64, c0: f64, c1: f64) -> (f64, f64) {
    if uses_log(rule, c0, c1) {
        let q = log_ratio(c0, c1);
        (h * g1(q), h * g1(-q))
    } else {
        (h / 2.0, h / 2.0)
    }
}

/// Leading IV-bolus segment `(0, C0) -> (t1, c1)` with `C0 = c1 exp(k t1)`,
/// `k = ln(c1/c2)/(t2 - t1)` (spec §5.8): its exposure `L` and `(∂L/∂c1, ∂L/∂c2)` through
/// both the segment endpoint and the back-extrapolated `C0`. `None` when `C0` is not
/// estimable (`t1 <= 0`, `t2 <= t1`, or not `c1 > c2 > 0`).
fn leading_segment(
    rule: SegmentRule,
    (t1, c1): (f64, f64),
    (t2, c2): (f64, f64),
) -> Option<(f64, f64, f64)> {
    if !(t1 > 0.0 && t2 > t1 && c2 > 0.0 && c1 > c2) {
        return None;
    }
    let d = t2 - t1;
    let c0 = c1 * ((c1 / c2).ln() / d * t1).exp();
    let e = segment_exposure(rule, t1, c0, c1);
    let (de0, de1) = segment_partials(rule, t1, c0, c1);
    let dc0_dc1 = c0 / c1 + c0 * t1 / (c1 * d);
    let dc0_dc2 = -c0 * t1 / (c2 * d);
    Some((e, de0 * dc0_dc1 + de1, de0 * dc0_dc2))
}

fn uses_log(rule: SegmentRule, c0: f64, c1: f64) -> bool {
    c0 > 0.0
        && c1 > 0.0
        && match rule {
            SegmentRule::Linear => false,
            SegmentRule::Hybrid => c1 < c0,
            SegmentRule::LogDown => c1 != c0,
        }
}

/// `q = ln(c0 / c1)`, accurate for nearly equal endpoints (`c0 - c1` is exact there),
/// where `ln c0 - ln c1` would lose relative precision on a rising or declining
/// segment of the pure log-down rule.
fn log_ratio(c0: f64, c1: f64) -> f64 {
    ((c0 - c1) / c1).ln_1p()
}

/// `g1(q) = (e^{-q} - 1 + q) / q²`, with a series near zero where the closed form
/// cancels.
fn g1(q: f64) -> f64 {
    if q.abs() < 1e-2 {
        0.5 - q / 6.0 + q * q / 24.0 - q.powi(3) / 120.0 + q.powi(4) / 720.0
    } else {
        ((-q).exp_m1() + q) / (q * q)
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
    /// `∂AUC_last/∂C` and leave-one-timepoint-out `AUC_last` deltas for a batch that
    /// already has its conventional BLQ/missingness policies applied.
    pub fn auc_last_sensitivity(
        &self,
        prepared: &BatchInput,
        integration: &IntegrationPolicy,
    ) -> Result<AucSensitivity, B::Error> {
        let rule = SegmentRule::from(integration.method);
        let time = &prepared.actual_time;
        let conc = &prepared.concentration;
        let usable = usable_mask(prepared);
        let barrier = barrier_mask(prepared, integration.bridge_missing);
        let (n, t_len) = conc.dim();

        // Predecessor structure: nearest earlier usable cell, and whether a semantic
        // barrier lies between the two (barriers are counted by a time-axis cumsum).
        let previous = self.backend.previous_valid_index(&usable)?;
        let prev_time = self.backend.gather_time(time, &previous)?;
        let prev_conc = self.backend.gather_time(conc, &previous)?;
        let barrier_count = self
            .backend
            .cumsum_time(&barrier.map(|&b| if b { 1.0 } else { 0.0 }))?;
        let prev_barrier_count = self.backend.gather_time(&barrier_count, &previous)?;

        let mut left_valid = Array2::<bool>::from_elem((n, t_len), false);
        let mut seg_e = Array2::<f64>::zeros((n, t_len));
        let mut d_left = Array2::<f64>::zeros((n, t_len));
        let mut d_right = Array2::<f64>::zeros((n, t_len));
        let mut next = Array2::<i64>::from_elem((n, t_len), -1);
        for p in 0..n {
            for t in 0..t_len {
                if !usable[[p, t]] || previous[[p, t]] < 0 {
                    continue;
                }
                next[[p, previous[[p, t]] as usize]] = t as i64;
                if barrier_count[[p, t]] - prev_barrier_count[[p, t]] != 0.0 {
                    continue;
                }
                left_valid[[p, t]] = true;
                let h = time[[p, t]] - prev_time[[p, t]];
                let (c0, c1) = (prev_conc[[p, t]], conc[[p, t]]);
                seg_e[[p, t]] = segment_exposure(rule, h, c0, c1);
                let (dc0, dc1) = segment_partials(rule, h, c0, c1);
                d_right[[p, t]] = dc0;
                d_left[[p, t]] = dc1;
            }
        }

        let next_time = self.backend.gather_time(time, &next)?;
        let next_conc = self.backend.gather_time(conc, &next)?;

        let mut auc = vec![f64::NAN; n];
        let mut d_auc_dc = Array2::<f64>::zeros((n, t_len));
        let mut loto_delta = Array2::<f64>::zeros((n, t_len));
        for p in 0..n {
            let mut total = 0.0;
            let mut any = false;
            for t in 0..t_len {
                if left_valid[[p, t]] {
                    total += seg_e[[p, t]];
                    any = true;
                }
            }
            if any {
                auc[p] = total;
            }
            for t in 0..t_len {
                if !usable[[p, t]] {
                    continue;
                }
                let right_t = next[[p, t]];
                let right = right_t >= 0 && left_valid[[p, right_t as usize]];
                let left = left_valid[[p, t]];
                if left {
                    d_auc_dc[[p, t]] += d_left[[p, t]];
                    loto_delta[[p, t]] += seg_e[[p, t]];
                }
                if right {
                    let r = right_t as usize;
                    d_auc_dc[[p, t]] += d_right[[p, r]];
                    loto_delta[[p, t]] += seg_e[[p, r]];
                    if left && integration.bridge_missing {
                        let h = next_time[[p, t]] - prev_time[[p, t]];
                        loto_delta[[p, t]] -=
                            segment_exposure(rule, h, prev_conc[[p, t]], next_conc[[p, t]]);
                    }
                }
            }
        }

        // IV-bolus leading segment (dose time -> first sample), when the production
        // exposure path adds it: `AUC` gains `L(c1, c2)`, so the first two usable cells
        // also carry the chain-rule term through the back-extrapolated `C0`, and removing
        // either of them re-derives `C0` from the remaining first two samples.
        if integration.iv_bolus_c0 == IvBolusC0Policy::BackExtrapolate {
            let mut first = vec![[usize::MAX; 3]; n];
            let mut seen = vec![0usize; n];
            for t in 0..t_len {
                for p in 0..n {
                    if usable[[p, t]] && seen[p] < 3 {
                        first[p][seen[p]] = t;
                        seen[p] += 1;
                    }
                }
            }
            for p in 0..n {
                if prepared.metadata.route[p] != Route::IntravenousBolus
                    || seen[p] < 2
                    || !auc[p].is_finite()
                {
                    continue;
                }
                let at = |k: usize| (time[[p, first[p][k]]], conc[[p, first[p][k]]]);
                if at(0).0 <= 0.0 {
                    continue;
                }
                let Some((lead, d1, d2)) = leading_segment(rule, at(0), at(1)) else {
                    continue;
                };
                auc[p] += lead;
                d_auc_dc[[p, first[p][0]]] += d1;
                d_auc_dc[[p, first[p][1]]] += d2;
                // Leading exposure of the profile with the first / second sample removed.
                let without_first = if seen[p] >= 3 {
                    leading_segment(rule, at(1), at(2)).map_or(0.0, |l| l.0)
                } else {
                    0.0
                };
                let without_second = if seen[p] >= 3 {
                    leading_segment(rule, at(0), at(2)).map_or(0.0, |l| l.0)
                } else {
                    0.0
                };
                loto_delta[[p, first[p][0]]] += lead - without_first;
                loto_delta[[p, first[p][1]]] += lead - without_second;
            }
        }

        Ok(AucSensitivity {
            auc,
            d_auc_dc,
            loto_delta,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use opnca_backend_ndarray::NdarrayBackend;
    use opnca_policy::AumcLinearRule;
    use opnca_types::{AxisLayout, BatchMetadata, ProfileId, Route, UnitSpecification};

    /// One profile per row of `conc`, shared sample times.
    fn batch(times: &[f64], conc: &[&[f64]]) -> BatchInput {
        let (n, t) = (conc.len(), times.len());
        BatchInput {
            concentration: Array2::from_shape_fn((n, t), |(p, j)| conc[p][j]),
            actual_time: Array2::from_shape_fn((n, t), |(_, j)| times[j]),
            nominal_time: None,
            structural: Array2::from_elem((n, t), false),
            observed: Array2::from_elem((n, t), true),
            blq: Array2::from_elem((n, t), false),
            missing: Array2::from_elem((n, t), false),
            excluded: Array2::from_elem((n, t), false),
            lloq: None,
            layout: AxisLayout::DenseRectangular,
            metadata: BatchMetadata {
                profile_ids: (0..n).map(|p| ProfileId(format!("P{p}"))).collect(),
                dose: Array2::from_elem((n, 1), 100.0),
                route: vec![Route::Extravascular; n],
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

    fn policy(method: IntegrationMethod, bridge_missing: bool) -> IntegrationPolicy {
        IntegrationPolicy {
            method,
            bridge_missing,
            actual_time_required: true,
            aumc_linear_rule: AumcLinearRule::default(),
            iv_bolus_c0: opnca_policy::IvBolusC0Policy::default(),
        }
    }

    const TIMES: [f64; 7] = [0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0];
    // Rise then decline, with a plateau-ish pair and a steep drop, so linear and
    // log-down differ and every branch (rising, declining) is exercised.
    const CONC: [f64; 7] = [0.0, 6.0, 9.0, 7.0, 4.0, 1.5, 0.4];

    fn auc_via_kernel(
        engine: &TensorEngine<NdarrayBackend>,
        b: &BatchInput,
        pol: &IntegrationPolicy,
    ) -> Vec<f64> {
        let m = engine.compute_exposure_metrics(b, pol).unwrap();
        m.auc_last_for(pol.method).column(0).to_vec()
    }

    #[test]
    fn auc_matches_production_kernel_and_euler_identity_holds() {
        let engine = TensorEngine::new(NdarrayBackend);
        let b = batch(&TIMES, &[&CONC]);
        for method in [
            IntegrationMethod::Linear,
            IntegrationMethod::LinearUpLogDown,
            IntegrationMethod::LogDown,
        ] {
            let pol = policy(method, true);
            let s = engine.auc_last_sensitivity(&b, &pol).unwrap();
            let kernel = auc_via_kernel(&engine, &b, &pol)[0];
            assert!((s.auc[0] - kernel).abs() < 1e-12, "{method:?}");
            // AUC is homogeneous of degree one in C: sum_k c_k dAUC/dc_k = AUC.
            let euler: f64 = (0..TIMES.len()).map(|t| CONC[t] * s.d_auc_dc[[0, t]]).sum();
            assert!(
                (euler - kernel).abs() < 1e-9,
                "{method:?}: {euler} vs {kernel}"
            );
        }
    }

    #[test]
    fn hybrid_differs_from_linear_on_declining_profile() {
        let engine = TensorEngine::new(NdarrayBackend);
        let b = batch(&TIMES, &[&CONC]);
        let lin = auc_via_kernel(&engine, &b, &policy(IntegrationMethod::Linear, true))[0];
        let hyb = auc_via_kernel(
            &engine,
            &b,
            &policy(IntegrationMethod::LinearUpLogDown, true),
        )[0];
        assert!((lin - hyb).abs() > 1e-3);
    }

    #[test]
    fn pure_log_down_differs_from_hybrid_only_through_rising_segments() {
        let engine = TensorEngine::new(NdarrayBackend);
        let auc = |conc: &[f64], method| {
            let b = batch(&TIMES, &[conc]);
            auc_via_kernel(&engine, &b, &policy(method, true))[0]
        };
        // Rising segments (0 -> 6 is linear either way, 6 -> 9 is log under LogDown only).
        let hybrid = auc(&CONC, IntegrationMethod::LinearUpLogDown);
        let log = auc(&CONC, IntegrationMethod::LogDown);
        let linear = auc(&CONC, IntegrationMethod::Linear);
        assert!((log - hybrid).abs() > 1e-3 && (log - linear).abs() > 1e-3);
        // A strictly declining profile has no rising segment: the two rules coincide.
        let declining = [9.0, 7.0, 6.0, 4.0, 3.0, 1.5, 0.4];
        let (h, l) = (
            auc(&declining, IntegrationMethod::LinearUpLogDown),
            auc(&declining, IntegrationMethod::LogDown),
        );
        assert!((h - l).abs() < 1e-12);
        // Closed form: one rising segment, E = h (c1 - c0) / ln(c1 / c0).
        let two = batch(&[0.0, 2.0], &[&[2.0, 8.0]]);
        let e = auc_via_kernel(&engine, &two, &policy(IntegrationMethod::LogDown, true))[0];
        assert!((e - 2.0 * 6.0 / 4.0_f64.ln()).abs() < 1e-12);
    }

    #[test]
    #[allow(clippy::needless_range_loop)]
    fn jacobian_matches_central_finite_differences() {
        let engine = TensorEngine::new(NdarrayBackend);
        let eps = 1e-6;
        // Include an unusable interior cell and a barrier under no-bridge.
        for (bridge, gap) in [(true, None), (true, Some(3)), (false, Some(3))] {
            for method in [
                IntegrationMethod::Linear,
                IntegrationMethod::LinearUpLogDown,
                IntegrationMethod::LogDown,
            ] {
                let mut base = batch(&TIMES, &[&CONC]);
                if let Some(g) = gap {
                    base.excluded[[0, g]] = true;
                }
                let pol = policy(method, bridge);
                let s = engine.auc_last_sensitivity(&base, &pol).unwrap();
                for t in 0..TIMES.len() {
                    if gap == Some(t) || CONC[t] == 0.0 {
                        continue;
                    }
                    let mut up = base.clone();
                    up.concentration[[0, t]] += eps;
                    let mut dn = base.clone();
                    dn.concentration[[0, t]] -= eps;
                    let fd = (auc_via_kernel(&engine, &up, &pol)[0]
                        - auc_via_kernel(&engine, &dn, &pol)[0])
                        / (2.0 * eps);
                    let an = s.d_auc_dc[[0, t]];
                    assert!(
                        (fd - an).abs() < 1e-6 * (1.0 + an.abs()),
                        "{method:?} bridge={bridge} gap={gap:?} t={t}: fd {fd} vs analytic {an}"
                    );
                }
            }
        }
    }

    #[test]
    fn loto_delta_matches_brute_force_exclusion() {
        let engine = TensorEngine::new(NdarrayBackend);
        for bridge in [true, false] {
            for method in [
                IntegrationMethod::Linear,
                IntegrationMethod::LinearUpLogDown,
                IntegrationMethod::LogDown,
            ] {
                let mut base = batch(&TIMES, &[&CONC]);
                base.missing[[0, 4]] = true;
                let pol = policy(method, bridge);
                let s = engine.auc_last_sensitivity(&base, &pol).unwrap();
                let full = auc_via_kernel(&engine, &base, &pol)[0];
                for t in 0..TIMES.len() {
                    if base.missing[[0, t]] {
                        assert_eq!(s.loto_delta[[0, t]], 0.0);
                        continue;
                    }
                    let mut without = base.clone();
                    without.excluded[[0, t]] = true;
                    let w = auc_via_kernel(&engine, &without, &pol)[0];
                    let expected = full - if w.is_nan() { 0.0 } else { w };
                    assert!(
                        (s.loto_delta[[0, t]] - expected).abs() < 1e-10,
                        "{method:?} bridge={bridge} t={t}: {} vs {expected}",
                        s.loto_delta[[0, t]]
                    );
                }
            }
        }
    }

    #[test]
    fn g1_series_joins_closed_form() {
        // Just inside the series branch must agree with the closed form at the same q.
        for q in [9.99e-3_f64, -9.99e-3, 1e-3, -1e-3] {
            let closed = ((-q).exp_m1() + q) / (q * q);
            assert!((g1(q) - closed).abs() < 1e-8, "q={q}");
        }
        assert!((g1(0.0) - 0.5).abs() < 1e-15);
    }
}
