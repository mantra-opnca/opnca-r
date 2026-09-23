//! Stable log-mean and log-moment helper functions for logarithmic segment
//! integration (spec §5.4-§5.5's `phi1`/`phi2`).
//!
//! These are the kind of "shared low-level numerical helper" CLAUDE.md's
//! non-negotiable constraints call out as fine to share (unlike this crate's terminal
//! or exposure *computation*, which must stay independent of `opnca-reference-engine`):
//! a stable evaluation of `(1-e^-q)/q` is pure numerics, not a scientific algorithm
//! choice. `opnca-reference-engine`'s own log-integration path is written
//! independently, using direct `ln`/`exp` rather than these helpers, so the two engines
//! still do not share exposure-computation code.
//!
//! Both functions use `expm1` near `q=0` (spec §5.4's suggestion) where the naive
//! `1.0 - q.exp()` form loses precision to cancellation, and fall back to spec §5.4/
//! §5.5's explicit truncated series ($O(q^4)$ and $O(q^3)$ respectively) below a small
//! `|q|` threshold, since `phi2`'s `expm1`-based form still subtracts two same-order
//! terms and can lose a digit or two in that regime.
use opnca_policy::AumcLinearRule;

const SERIES_THRESHOLD: f64 = 1e-3;

/// `phi1(q) = (1 - e^-q) / q`, the log-trapezoidal segment's stable log-mean factor
/// (spec §5.4). Defined for all real `q != 0`; the log-integration branch this feeds
/// only ever calls it with `q > 0` (declining concentration), but the function itself
/// makes no such assumption.
pub fn stable_phi1(q: f64) -> f64 {
    if q.abs() < SERIES_THRESHOLD {
        1.0 - q / 2.0 + q * q / 6.0 - q * q * q / 24.0 + q * q * q * q / 120.0
    } else {
        -(-q).exp_m1() / q
    }
}

/// `phi2(q) = (1 - (1+q)e^-q) / q^2`, the log-trapezoidal segment's stable
/// first-moment factor (spec §5.5).
pub fn stable_phi2(q: f64) -> f64 {
    if q.abs() < SERIES_THRESHOLD {
        0.5 - q / 3.0 + q * q / 8.0 - q * q * q / 30.0 + q * q * q * q / 144.0
    } else {
        (-(-q).exp_m1() - q * (-q).exp()) / (q * q)
    }
}

/// Evaluate `phi1` and `phi2` together while sharing the transcendental evaluation.
/// Panel and segment kernels almost always need both values; computing them as a pair
/// avoids issuing separate `expm1` and `exp` calls while retaining the same near-zero
/// series branches as [`stable_phi1`] and [`stable_phi2`].
#[inline]
pub fn stable_phi1_phi2(q: f64) -> (f64, f64) {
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

/// First-moment (AUMC) contribution of one *linearly* integrated segment from
/// `(a_minus, c_minus)` to `(a_plus, c_plus)`, under the caller's
/// [`AumcLinearRule`]. Pure per-segment arithmetic shared by this crate's fused
/// kernels and layout variants only — `opnca-reference-engine` writes its own copy.
#[inline]
pub fn linear_moment(
    rule: AumcLinearRule,
    a_minus: f64,
    a_plus: f64,
    c_minus: f64,
    c_plus: f64,
) -> f64 {
    let h = a_plus - a_minus;
    match rule {
        // Trapezoid on the sampled moment curve (t, t·C): Phoenix/PKNCA convention.
        AumcLinearRule::TrapezoidOnMoment => h * (a_minus * c_minus + a_plus * c_plus) / 2.0,
        // Exact ∫ t·C(t) dt for piecewise-linear C (spec §5.5).
        AumcLinearRule::ExactPiecewiseLinear => {
            (h / 6.0) * ((2.0 * a_minus + a_plus) * c_minus + (a_minus + 2.0 * a_plus) * c_plus)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn phi1_matches_direct_formula_away_from_zero() {
        let q = 1.0_f64;
        let direct = (1.0 - (-q).exp()) / q;
        assert!((stable_phi1(q) - direct).abs() < 1e-12);
    }

    #[test]
    fn phi2_matches_direct_formula_away_from_zero() {
        let q = 1.0_f64;
        let direct = (1.0 - (1.0 + q) * (-q).exp()) / (q * q);
        assert!((stable_phi2(q) - direct).abs() < 1e-12);
    }

    /// The series and `expm1`-based branches must agree at the switchover point itself
    /// (evaluated at exactly `SERIES_THRESHOLD` by both formulas), not merely at two
    /// nearby-but-different `q` either side of it — the function's own slope already
    /// accounts for most of the difference across a small `q` interval.
    #[test]
    fn phi1_series_and_direct_formula_agree_at_threshold() {
        let q = SERIES_THRESHOLD;
        let series = 1.0 - q / 2.0 + q * q / 6.0 - q * q * q / 24.0 + q * q * q * q / 120.0;
        let direct = -(-q).exp_m1() / q;
        assert!((series - direct).abs() < 1e-12);
    }

    #[test]
    fn phi2_series_and_direct_formula_agree_at_threshold() {
        let q = SERIES_THRESHOLD;
        let series = 0.5 - q / 3.0 + q * q / 8.0 - q * q * q / 30.0 + q * q * q * q / 144.0;
        let direct = (-(-q).exp_m1() - q * (-q).exp()) / (q * q);
        assert!((series - direct).abs() < 1e-9);
    }

    #[test]
    fn phi1_approaches_one_as_q_approaches_zero() {
        assert!((stable_phi1(0.0) - 1.0).abs() < 1e-15);
    }

    #[test]
    fn phi2_approaches_one_half_as_q_approaches_zero() {
        assert!((stable_phi2(0.0) - 0.5).abs() < 1e-15);
    }

    #[test]
    fn paired_evaluation_matches_individual_helpers() {
        for q in [0.0, 1e-8, 1e-4, 0.25, 1.0, 10.0] {
            let (phi1, phi2) = stable_phi1_phi2(q);
            assert!((phi1 - stable_phi1(q)).abs() < 1e-12);
            assert!((phi2 - stable_phi2(q)).abs() < 1e-8);
        }
    }
}
