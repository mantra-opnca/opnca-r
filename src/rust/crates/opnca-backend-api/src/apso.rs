//! Associative Pharmacokinetic Summary Operators (APSO doc §10, §20, §30).
//!
//! Provides the core algebraic types and traits for mergeable pharmacokinetic
//! summaries:
//! - [`ApsoObservation`]: Atomic concentration-time observation with mask/barrier flags.
//! - [`ApsoExposureSummary`]: Ordered associative exposure summary combining endpoints,
//!   extrema, linear and log AUC/AUMC, counts, and barrier states via a 2-cocycle bridge.
//! - [`OrderedSummary`]: General trait for ordered associative pharmacokinetic monoids.

use opnca_policy::{AumcLinearRule, IntegrationPolicy};

/// An atomic concentration-time observation for associative operators.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ApsoObservation {
    pub time: f64,
    pub conc: f64,
    pub usable: bool,
    pub barrier: bool,
}

impl ApsoObservation {
    #[inline]
    pub const fn new(time: f64, conc: f64, usable: bool, barrier: bool) -> Self {
        Self {
            time,
            conc,
            usable,
            barrier,
        }
    }
}

/// Ordered associative pharmacokinetic exposure summary (APSO doc §10, §20, §30).
///
/// Combines endpoints, extrema, linear and logarithmic AUC/AUMC, usable and total
/// observation counts, and barrier state. Satisfies an associative merge algebra with
/// a 2-cocycle bridge correction.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ApsoExposureSummary {
    /// True if this represents the empty summary (identity element).
    pub is_empty: bool,
    /// First usable observation time in this block.
    pub first_time: f64,
    /// First usable observation concentration in this block.
    pub first_conc: f64,
    /// Last usable observation time in this block.
    pub last_time: f64,
    /// Last usable observation concentration in this block.
    pub last_conc: f64,
    /// Whether any observation in this block had a hard barrier set.
    /// Diagnostic/introspection only — bridging itself is gated by the
    /// edge-scoped `leading_barrier`/`trailing_barrier` fields below, not
    /// this whole-block sticky union (see `merge_ordered`).
    pub has_barrier: bool,
    /// Whether a barrier-flagged cell occurs in the still-unresolved run of
    /// unusable cells immediately before `first_time`. Used, together with
    /// `trailing_barrier`, to gate bridging locally at each merge edge.
    pub leading_barrier: bool,
    /// Whether a barrier-flagged cell occurs in the still-unresolved run of
    /// unusable cells immediately after `last_time`. See `leading_barrier`.
    pub trailing_barrier: bool,
    /// Whether at least one adjacent usable-to-usable bridge has ever
    /// actually formed anywhere in this block. Mirrors the production fused
    /// kernel's own sticky `has_segment` tracking: a profile can have two or
    /// more usable points yet never form a valid AUC/AUMC segment if every
    /// gap between them is barrier-blocked, in which case AUC/AUMC are
    /// undefined (`NaN`), not zero, even though `cmax`/`clast`/etc. remain
    /// well-defined from the individual usable points alone.
    pub has_segment: bool,
    /// Maximum observed quantifiable concentration.
    pub cmax: f64,
    /// Time of maximum concentration (earliest tie-breaking).
    pub tmax: f64,
    /// Minimum observed quantifiable concentration.
    pub cmin: f64,
    /// Time of minimum concentration (earliest tie-breaking).
    pub tmin: f64,
    /// Linear trapezoidal AUC.
    pub auc_linear: f64,
    /// Linear-method AUMC. The linear-segment moment formula follows the
    /// `IntegrationPolicy::aumc_linear_rule` passed to `merge_ordered`
    /// (trapezoid-on-moment by default, exact piecewise-linear as opt-in).
    pub aumc_linear: f64,
    /// Linear-up / log-down trapezoidal AUC.
    pub auc_hybrid: f64,
    /// Linear-up / log-down trapezoidal AUMC.
    pub aumc_hybrid: f64,
    /// Pure log-down trapezoidal AUC (log wherever both endpoints are positive and
    /// differ, rising segments included; linear otherwise).
    pub auc_log: f64,
    /// Pure log-down trapezoidal AUMC.
    pub aumc_log: f64,
    /// Number of usable observations.
    pub count_usable: usize,
    /// Total number of observations (usable, missing, and excluded).
    pub count_total: usize,
}

/// General contract for ordered associative pharmacokinetic summaries.
pub trait OrderedSummary: Sized + Clone {
    type Observation;
    type Policy;

    /// Return the identity element (empty summary).
    fn empty() -> Self;

    /// Lift a single observation into an atomic summary.
    fn lift(obs: &Self::Observation) -> Self;

    /// Merge two adjacent, ordered summaries (`self` followed by `other`).
    fn merge_ordered(&self, other: &Self, policy: &Self::Policy) -> Self;
}

impl ApsoExposureSummary {
    /// Return the empty identity summary.
    #[inline]
    pub const fn empty() -> Self {
        Self {
            is_empty: true,
            first_time: f64::NAN,
            first_conc: f64::NAN,
            last_time: f64::NAN,
            last_conc: f64::NAN,
            has_barrier: false,
            leading_barrier: false,
            trailing_barrier: false,
            has_segment: false,
            cmax: f64::NAN,
            tmax: f64::NAN,
            cmin: f64::NAN,
            tmin: f64::NAN,
            auc_linear: 0.0,
            aumc_linear: 0.0,
            auc_hybrid: 0.0,
            aumc_hybrid: 0.0,
            auc_log: 0.0,
            aumc_log: 0.0,
            count_usable: 0,
            count_total: 0,
        }
    }

    /// Calculate the 2-cocycle bridge contributions between a left-last point and a right-first point.
    #[inline]
    fn calculate_bridge(
        t1: f64,
        c1: f64,
        t2: f64,
        c2: f64,
        aumc_linear_rule: AumcLinearRule,
    ) -> (f64, f64, f64, f64, f64, f64) {
        let dt = t2 - t1;
        if dt <= 0.0 {
            return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        }

        // Linear trapezoidal AUC; linear-segment AUMC per the configured rule.
        let auc_lin = 0.5 * (c1 + c2) * dt;
        let aumc_lin = match aumc_linear_rule {
            AumcLinearRule::TrapezoidOnMoment => 0.5 * (t1 * c1 + t2 * c2) * dt,
            AumcLinearRule::ExactPiecewiseLinear => {
                (dt / 6.0) * ((2.0 * t1 + t2) * c1 + (t1 + 2.0 * t2) * c2)
            }
        };

        // Linear-up / log-down trapezoidal AUC & AUMC
        let (auc_hyb, aumc_hyb) = if c1 > c2 && c2 > 0.0 {
            let q = (c1 / c2).ln();
            let (phi1, phi2) = stable_phi1_phi2_internal(q);
            let auc_log = c1 * dt * phi1;
            let aumc_log = t1 * auc_log + c1 * dt * dt * phi2;
            (auc_log, aumc_log)
        } else {
            (auc_lin, aumc_lin)
        };

        // Pure log-down: the same log segment, but also on rising segments.
        let (auc_pure, aumc_pure) = if c1 > 0.0 && c2 > 0.0 && c1 != c2 {
            let q = (c1 / c2).ln();
            let (phi1, phi2) = stable_phi1_phi2_internal(q);
            let auc_log = c1 * dt * phi1;
            let aumc_log = t1 * auc_log + c1 * dt * dt * phi2;
            (auc_log, aumc_log)
        } else {
            (auc_lin, aumc_lin)
        };

        (auc_lin, aumc_lin, auc_hyb, aumc_hyb, auc_pure, aumc_pure)
    }
}

impl OrderedSummary for ApsoExposureSummary {
    type Observation = ApsoObservation;
    type Policy = IntegrationPolicy;

    #[inline]
    fn empty() -> Self {
        Self::empty()
    }

    #[inline]
    fn lift(obs: &ApsoObservation) -> Self {
        if !obs.usable {
            Self {
                is_empty: false,
                first_time: f64::NAN,
                first_conc: f64::NAN,
                last_time: f64::NAN,
                last_conc: f64::NAN,
                has_barrier: obs.barrier,
                leading_barrier: obs.barrier,
                trailing_barrier: obs.barrier,
                has_segment: false,
                cmax: f64::NAN,
                tmax: f64::NAN,
                cmin: f64::NAN,
                tmin: f64::NAN,
                auc_linear: 0.0,
                aumc_linear: 0.0,
                auc_hybrid: 0.0,
                aumc_hybrid: 0.0,
                auc_log: 0.0,
                aumc_log: 0.0,
                count_usable: 0,
                count_total: 1,
            }
        } else {
            Self {
                is_empty: false,
                first_time: obs.time,
                first_conc: obs.conc,
                last_time: obs.time,
                last_conc: obs.conc,
                has_barrier: obs.barrier,
                leading_barrier: false,
                trailing_barrier: false,
                has_segment: false,
                cmax: obs.conc,
                tmax: obs.time,
                cmin: obs.conc,
                tmin: obs.time,
                auc_linear: 0.0,
                aumc_linear: 0.0,
                auc_hybrid: 0.0,
                aumc_hybrid: 0.0,
                auc_log: 0.0,
                aumc_log: 0.0,
                count_usable: 1,
                count_total: 1,
            }
        }
    }

    #[inline]
    fn merge_ordered(&self, other: &Self, policy: &IntegrationPolicy) -> Self {
        if self.is_empty {
            return *other;
        }
        if other.is_empty {
            return *self;
        }

        let count_usable = self.count_usable + other.count_usable;
        let count_total = self.count_total + other.count_total;
        let has_barrier = self.has_barrier || other.has_barrier;

        if self.count_usable == 0 && other.count_usable == 0 {
            return Self {
                is_empty: false,
                first_time: f64::NAN,
                first_conc: f64::NAN,
                last_time: f64::NAN,
                last_conc: f64::NAN,
                has_barrier,
                leading_barrier: has_barrier,
                trailing_barrier: has_barrier,
                has_segment: false,
                cmax: f64::NAN,
                tmax: f64::NAN,
                cmin: f64::NAN,
                tmin: f64::NAN,
                auc_linear: 0.0,
                aumc_linear: 0.0,
                auc_hybrid: 0.0,
                aumc_hybrid: 0.0,
                auc_log: 0.0,
                aumc_log: 0.0,
                count_usable: 0,
                count_total,
            };
        }

        if self.count_usable == 0 {
            return Self {
                is_empty: false,
                first_time: other.first_time,
                first_conc: other.first_conc,
                last_time: other.last_time,
                last_conc: other.last_conc,
                has_barrier,
                leading_barrier: self.has_barrier || other.leading_barrier,
                trailing_barrier: other.trailing_barrier,
                has_segment: other.has_segment,
                cmax: other.cmax,
                tmax: other.tmax,
                cmin: other.cmin,
                tmin: other.tmin,
                auc_linear: other.auc_linear,
                aumc_linear: other.aumc_linear,
                auc_hybrid: other.auc_hybrid,
                aumc_hybrid: other.aumc_hybrid,
                auc_log: other.auc_log,
                aumc_log: other.aumc_log,
                count_usable: other.count_usable,
                count_total,
            };
        }

        if other.count_usable == 0 {
            return Self {
                is_empty: false,
                first_time: self.first_time,
                first_conc: self.first_conc,
                last_time: self.last_time,
                last_conc: self.last_conc,
                has_barrier,
                leading_barrier: self.leading_barrier,
                trailing_barrier: self.trailing_barrier || other.has_barrier,
                has_segment: self.has_segment,
                cmax: self.cmax,
                tmax: self.tmax,
                cmin: self.cmin,
                tmin: self.tmin,
                auc_linear: self.auc_linear,
                aumc_linear: self.aumc_linear,
                auc_hybrid: self.auc_hybrid,
                aumc_hybrid: self.aumc_hybrid,
                auc_log: self.auc_log,
                aumc_log: self.aumc_log,
                count_usable: self.count_usable,
                count_total,
            };
        }

        // Both sides have usable observations
        let first_time = self.first_time;
        let first_conc = self.first_conc;
        let last_time = other.last_time;
        let last_conc = other.last_conc;

        // Merge extrema with earliest tie-breaking
        let (cmax, tmax) = if other.cmax > self.cmax {
            (other.cmax, other.tmax)
        } else if self.cmax > other.cmax {
            (self.cmax, self.tmax)
        } else {
            (self.cmax, self.tmax.min(other.tmax))
        };

        let (cmin, tmin) = if other.cmin < self.cmin {
            (other.cmin, other.tmin)
        } else if self.cmin < other.cmin {
            (self.cmin, self.tmin)
        } else {
            (self.cmin, self.tmin.min(other.tmin))
        };

        // Bridge evaluation: gated purely on the local edge between `self`'s
        // trailing run and `other`'s leading run. `barrier_mask` (the
        // production tensor-engine helper that resolves `IntegrationPolicy`
        // into per-cell barrier flags before any `ApsoObservation` is built)
        // already bakes `bridge_missing` into each cell's `barrier` value —
        // structural padding and explicit exclusions are unconditional hard
        // barriers there, and ordinary missing cells are barriers only when
        // `bridge_missing` is false. Re-consulting `policy.bridge_missing`
        // here would double-apply that policy and (under the common
        // `bridge_missing = true` default) unconditionally bridge across
        // cells that must never bridge. The only policy field this impl reads
        // is `aumc_linear_rule`, which `calculate_bridge` needs to form the
        // linear-segment first moment the same way the fused kernel does;
        // `method` is still ignored (the linear, hybrid and pure-log variants are
        // always computed, matching `compute_exposure_metrics`'s own convention).
        let can_bridge = !(self.trailing_barrier || other.leading_barrier);
        // `has_segment` mirrors the production fused kernel's own sticky
        // per-lane flag: it becomes true the first time two usable-bearing
        // blocks connect across an unbroken (non-barrier) edge, and stays
        // true thereafter regardless of whether later gaps bridge — a
        // profile with usable points that never once connect (every gap
        // barrier-blocked) has no defined AUC/AUMC segment at all.
        let has_segment = self.has_segment || other.has_segment || can_bridge;
        let (b_lin_auc, b_lin_aumc, b_hyb_auc, b_hyb_aumc, b_log_auc, b_log_aumc) = if can_bridge {
            Self::calculate_bridge(
                self.last_time,
                self.last_conc,
                other.first_time,
                other.first_conc,
                policy.aumc_linear_rule,
            )
        } else {
            (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        };

        Self {
            is_empty: false,
            first_time,
            first_conc,
            last_time,
            last_conc,
            has_barrier,
            leading_barrier: self.leading_barrier,
            trailing_barrier: other.trailing_barrier,
            has_segment,
            cmax,
            tmax,
            cmin,
            tmin,
            auc_linear: self.auc_linear + other.auc_linear + b_lin_auc,
            aumc_linear: self.aumc_linear + other.aumc_linear + b_lin_aumc,
            auc_hybrid: self.auc_hybrid + other.auc_hybrid + b_hyb_auc,
            aumc_hybrid: self.aumc_hybrid + other.aumc_hybrid + b_hyb_aumc,
            auc_log: self.auc_log + other.auc_log + b_log_auc,
            aumc_log: self.aumc_log + other.aumc_log + b_log_aumc,
            count_usable,
            count_total,
        }
    }
}

/// Internal stable phi1/phi2 evaluation for logarithmic integration.
#[inline]
fn stable_phi1_phi2_internal(q: f64) -> (f64, f64) {
    if q.abs() < 1e-3 {
        (
            1.0 - q / 2.0 + q * q / 6.0 - q * q * q / 24.0 + q * q * q * q / 120.0,
            0.5 - q / 3.0 + q * q / 8.0 - q * q * q / 30.0 + q * q * q * q / 144.0,
        )
    } else {
        let exp_m1 = (-q).exp_m1();
        let exp = exp_m1 + 1.0;
        (-exp_m1 / q, (-exp_m1 - q * exp) / (q * q))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_is_identity_for_merge() {
        let policy = IntegrationPolicy::default();
        let obs = ApsoObservation::new(1.0, 5.0, true, false);
        let summary = ApsoExposureSummary::lift(&obs);
        let empty = ApsoExposureSummary::empty();

        let merged_left = empty.merge_ordered(&summary, &policy);
        let merged_right = summary.merge_ordered(&empty, &policy);

        assert_eq!(merged_left, summary);
        assert_eq!(merged_right, summary);
    }

    #[test]
    fn single_segment_bridge_matches_trapezoid() {
        let policy = IntegrationPolicy::default();
        let p1 = ApsoExposureSummary::lift(&ApsoObservation::new(0.0, 10.0, true, false));
        let p2 = ApsoExposureSummary::lift(&ApsoObservation::new(2.0, 4.0, true, false));

        let merged = p1.merge_ordered(&p2, &policy);
        assert_eq!(merged.count_usable, 2);
        assert_eq!(merged.cmax, 10.0);
        assert_eq!(merged.tmax, 0.0);
        assert_eq!(merged.cmin, 4.0);
        assert_eq!(merged.tmin, 2.0);

        // Linear AUC = 0.5 * (10 + 4) * 2 = 14
        assert!((merged.auc_linear - 14.0).abs() < 1e-12);
        // Default rule is the trapezoid on the (t, t*C) points (Phoenix/PKNCA):
        // AUMC = 0.5 * (0*10 + 2*4) * 2 = 8
        assert!((merged.aumc_linear - 8.0).abs() < 1e-12);

        // Opt-in exact piecewise-linear moment:
        // AUMC = (2/6) * ((2*0 + 2)*10 + (0 + 2*2)*4) = (1/3) * (20 + 16) = 12
        let exact_policy = IntegrationPolicy {
            aumc_linear_rule: AumcLinearRule::ExactPiecewiseLinear,
            iv_bolus_c0: opnca_policy::IvBolusC0Policy::default(),
            ..IntegrationPolicy::default()
        };
        let merged_exact = p1.merge_ordered(&p2, &exact_policy);
        assert!((merged_exact.aumc_linear - 12.0).abs() < 1e-12);
        // The two rules differ by exactly h^2 * (c2 - c1) / 6 = 4 * (4 - 10) / 6 = -4.
        assert!((merged.aumc_linear - merged_exact.aumc_linear - (-4.0)).abs() < 1e-12);

        // Log decline: q = ln(10/4)
        let q = (10.0_f64 / 4.0).ln();
        let expected_auc_log = (10.0 - 4.0) / (q / 2.0);
        assert!((merged.auc_hybrid - expected_auc_log).abs() < 1e-12);
    }

    #[test]
    fn pure_log_bridge_integrates_a_rising_segment_that_hybrid_keeps_linear() {
        let policy = IntegrationPolicy::default();
        let p1 = ApsoExposureSummary::lift(&ApsoObservation::new(0.0, 2.0, true, false));
        let p2 = ApsoExposureSummary::lift(&ApsoObservation::new(2.0, 8.0, true, false));
        let merged = p1.merge_ordered(&p2, &policy);

        // Rising: hybrid stays linear, pure log-down is log-integrated:
        // E = h (c2 - c1) / ln(c2 / c1) = 2 * 6 / ln 4.
        assert!((merged.auc_hybrid - merged.auc_linear).abs() < 1e-12);
        let expected = 2.0 * 6.0 / 4.0_f64.ln();
        assert!((merged.auc_log - expected).abs() < 1e-12);
        assert!((merged.auc_log - merged.auc_linear).abs() > 1e-3);
        // AUMC of the exponential segment: (t0 c0 - t1 c1)/k + E/k with k = ln(c0/c1)/h.
        let k = (2.0_f64 / 8.0).ln() / 2.0;
        let expected_aumc = (0.0 * 2.0 - 2.0 * 8.0) / k + expected / k;
        assert!((merged.aumc_log - expected_aumc).abs() < 1e-12);

        // A declining segment is identical under hybrid and pure log-down.
        let p3 = ApsoExposureSummary::lift(&ApsoObservation::new(4.0, 3.0, true, false));
        let declined = merged.merge_ordered(&p3, &policy);
        let step_hybrid = declined.auc_hybrid - merged.auc_hybrid;
        let step_log = declined.auc_log - merged.auc_log;
        assert!((step_hybrid - step_log).abs() < 1e-12);
    }

    #[test]
    fn associativity_of_three_points() {
        let policy = IntegrationPolicy::default();
        let p1 = ApsoExposureSummary::lift(&ApsoObservation::new(0.0, 10.0, true, false));
        let p2 = ApsoExposureSummary::lift(&ApsoObservation::new(2.0, 6.0, true, false));
        let p3 = ApsoExposureSummary::lift(&ApsoObservation::new(6.0, 2.0, true, false));

        // (p1 * p2) * p3
        let tree_left = p1.merge_ordered(&p2, &policy).merge_ordered(&p3, &policy);
        // p1 * (p2 * p3)
        let tree_right = p1.merge_ordered(&p2.merge_ordered(&p3, &policy), &policy);

        assert_eq!(tree_left.count_usable, tree_right.count_usable);
        assert_eq!(tree_left.cmax, tree_right.cmax);
        assert_eq!(tree_left.tmax, tree_right.tmax);
        assert_eq!(tree_left.first_time, tree_right.first_time);
        assert_eq!(tree_left.last_time, tree_right.last_time);
        assert!((tree_left.auc_linear - tree_right.auc_linear).abs() < 1e-12);
        assert!((tree_left.aumc_linear - tree_right.aumc_linear).abs() < 1e-12);
        assert!((tree_left.auc_hybrid - tree_right.auc_hybrid).abs() < 1e-12);
        assert!((tree_left.aumc_hybrid - tree_right.aumc_hybrid).abs() < 1e-12);
    }

    // Direct coverage of `leading_barrier`/`trailing_barrier`/`has_segment`
    // propagation through each of `merge_ordered`'s four branches, in
    // isolation from any batch/tensor-engine machinery.

    #[test]
    fn both_unusable_branch_propagates_sticky_barrier() {
        let policy = IntegrationPolicy::default();
        let a = ApsoExposureSummary::lift(&ApsoObservation::new(0.0, 0.0, false, true));
        let b = ApsoExposureSummary::lift(&ApsoObservation::new(1.0, 0.0, false, false));
        let merged = a.merge_ordered(&b, &policy);
        assert_eq!(merged.count_usable, 0);
        assert!(merged.leading_barrier);
        assert!(merged.trailing_barrier);
        assert!(!merged.has_segment);

        // Order shouldn't matter for an all-unusable run.
        let merged_rev = b.merge_ordered(&a, &policy);
        assert!(merged_rev.leading_barrier);
        assert!(merged_rev.trailing_barrier);
    }

    #[test]
    fn self_empty_branch_prepends_leading_barrier_only() {
        let policy = IntegrationPolicy::default();
        // An unusable barrier cell followed by a usable point.
        let gap = ApsoExposureSummary::lift(&ApsoObservation::new(0.0, 0.0, false, true));
        let usable = ApsoExposureSummary::lift(&ApsoObservation::new(1.0, 5.0, true, false));
        let merged = gap.merge_ordered(&usable, &policy);
        assert_eq!(merged.count_usable, 1);
        assert!(merged.leading_barrier, "the prepended gap was a barrier");
        assert!(
            !merged.trailing_barrier,
            "trailing edge belongs to the usable point, unaffected by the leading gap"
        );
        assert!(
            !merged.has_segment,
            "a single usable point forms no segment"
        );
    }

    #[test]
    fn other_empty_branch_appends_trailing_barrier_only() {
        let policy = IntegrationPolicy::default();
        let usable = ApsoExposureSummary::lift(&ApsoObservation::new(0.0, 5.0, true, false));
        let gap = ApsoExposureSummary::lift(&ApsoObservation::new(1.0, 0.0, false, true));
        let merged = usable.merge_ordered(&gap, &policy);
        assert_eq!(merged.count_usable, 1);
        assert!(
            !merged.leading_barrier,
            "leading edge belongs to the usable point, unaffected by the trailing gap"
        );
        assert!(merged.trailing_barrier, "the appended gap was a barrier");
        assert!(!merged.has_segment);
    }

    #[test]
    fn both_usable_branch_gates_on_local_edge_only() {
        let policy = IntegrationPolicy::default();
        // usable -> barrier gap -> usable: the two usable blocks' shared edge
        // (self.trailing_barrier || other.leading_barrier) must block the
        // bridge even though neither usable point itself is a barrier.
        let left = ApsoExposureSummary::lift(&ApsoObservation::new(0.0, 10.0, true, false))
            .merge_ordered(
                &ApsoExposureSummary::lift(&ApsoObservation::new(1.0, 0.0, false, true)),
                &policy,
            );
        let right = ApsoExposureSummary::lift(&ApsoObservation::new(2.0, 5.0, true, false));
        let merged = left.merge_ordered(&right, &policy);
        assert_eq!(merged.count_usable, 2);
        assert!(
            !merged.has_segment,
            "the only possible edge is barrier-blocked"
        );
        assert_eq!(merged.auc_linear, 0.0);
        assert!(
            !merged.leading_barrier && !merged.trailing_barrier,
            "resolved block's own edges are both usable-adjacent, so neither is pending"
        );
    }

    #[test]
    fn both_usable_branch_bridges_when_edge_is_clear() {
        let policy = IntegrationPolicy::default();
        let left = ApsoExposureSummary::lift(&ApsoObservation::new(0.0, 10.0, true, false));
        let right = ApsoExposureSummary::lift(&ApsoObservation::new(2.0, 5.0, true, false));
        let merged = left.merge_ordered(&right, &policy);
        assert!(merged.has_segment);
        assert!(merged.auc_linear > 0.0);
    }
}
