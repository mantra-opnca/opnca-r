//! Terminal-slope candidate construction and selection (spec §7), implemented as an
//! ordinary per-profile Rust loop — this crate's entire reason to exist (spec §11.5:
//! "The reference engine is explicitly allowed to iterate over profiles; that is its
//! purpose.").
//!
//! Two independent ways to build the same candidate set are provided, matching spec
//! §12.3's first two benchmark conditions:
//!
//! - [`candidates_refit`]: naive mode — every suffix is refit from scratch,
//!   `O(m^2)` work per profile for `m` eligible points (spec §7.5), from raw
//!   uncentered sufficient-statistic sums — intentionally kept as the naive/raw
//!   baseline.
//! - [`candidates_rolling`]: optimized mode — one backward pass accumulates a
//!   numerically stable centered-moment terminal-regression state incrementally,
//!   `O(m)` work per profile (spec §7.2, §7.5), still as a profile-wise Rust loop
//!   rather than a tensor-wide scan. Uses the same online (Welford/Chan/Pébay)
//!   centered-moment update as `opnca-backend-ndarray`'s
//!   `reverse_terminal_statistics` — independently written here (a scalar per-profile
//!   loop, not a tensor kernel), per CLAUDE.md's reference-engine independence
//!   constraint. See the associative-operators companion doc
//!   (`docs/opnca_associative_pharmacokinetic_operators.md`) §14.
//!
//! They must select the same terminal candidate (up to floating-point tolerance),
//! since they compute the same mathematics by different means — that agreement is
//! this crate's own internal differential test.

use opnca_policy::{CompatibilityMode, TerminalSelectionPolicy};

/// One evaluated terminal-suffix candidate: eligible-list positions `[start, m)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TerminalCandidate {
    /// Index into the eligible-point list (not the raw time axis) where this suffix
    /// starts.
    pub start: usize,
    pub n: usize,
    /// OLS slope of `log(concentration)` on actual time.
    pub slope: f64,
    pub intercept: f64,
    pub r2: f64,
    pub adjusted_r2: f64,
}

/// One eligible terminal-phase point: actual time and log-concentration, plus which
/// raw time-axis position it came from (for diagnostics).
#[derive(Debug, Clone, Copy)]
pub struct EligiblePoint {
    pub raw_index: usize,
    pub time: f64,
    pub log_conc: f64,
}

/// Ordinary least squares from the six sufficient statistics (spec §7.2). Shared
/// between the two reference-engine modes — sharing this arithmetic is fine; what must
/// stay independent is the reference engine's algorithm versus the tensor engine's,
/// not the two reference modes' shared least-squares formula.
fn ols_from_sufficient_stats(
    n: f64,
    sx: f64,
    sy: f64,
    sxx: f64,
    sxy: f64,
    syy: f64,
) -> Option<(f64, f64, f64, f64)> {
    let qxx = sxx - sx * sx / n;
    let qxy = sxy - sx * sy / n;
    let qyy = syy - sy * sy / n;
    // Explicit NaN check alongside `<= 0.0`: a bare `!(x > 0.0)` also rejects NaN but
    // reads as a double negative to clippy's `neg_cmp_op_on_partial_ord` lint.
    if qxx.is_nan() || qxx <= 0.0 || qyy.is_nan() || qyy <= 0.0 {
        return None;
    }
    let slope = qxy / qxx;
    let intercept = (sy - slope * sx) / n;
    let sse = qyy - qxy * qxy / qxx;
    let r2 = 1.0 - sse / qyy;
    let adjusted_r2 = if n > 2.0 {
        1.0 - (1.0 - r2) * (n - 1.0) / (n - 2.0)
    } else {
        f64::NAN
    };
    Some((slope, intercept, r2, adjusted_r2))
}

/// Ordinary least squares from an already-centered terminal-regression state
/// (associative-operators doc §14: `n, mean_t, mean_y, M_tt, M_ty, M_yy`), used only
/// by [`candidates_rolling`] — `M_tt/M_ty/M_yy` are already `Qxx/Qxy/Qyy`, so no
/// `raw_sum - mean*sum`-style conversion (and its cancellation risk) is needed here.
fn ols_from_centered_moments(
    n: f64,
    mean_t: f64,
    mean_y: f64,
    m_tt: f64,
    m_ty: f64,
    m_yy: f64,
) -> Option<(f64, f64, f64, f64)> {
    if m_tt.is_nan() || m_tt <= 0.0 || m_yy.is_nan() || m_yy <= 0.0 {
        return None;
    }
    let slope = m_ty / m_tt;
    let intercept = mean_y - slope * mean_t;
    let sse = m_yy - m_ty * m_ty / m_tt;
    let r2 = 1.0 - sse / m_yy;
    let adjusted_r2 = if n > 2.0 {
        1.0 - (1.0 - r2) * (n - 1.0) / (n - 2.0)
    } else {
        f64::NAN
    };
    Some((slope, intercept, r2, adjusted_r2))
}

/// Time-origin centering anchor (spec §7.3): the last eligible time, so accumulated
/// sums stay well-conditioned even for large absolute timestamps.
fn anchor(points: &[EligiblePoint]) -> f64 {
    points.last().map(|p| p.time).unwrap_or(0.0)
}

/// Naive mode: refit every suffix of length >= 3 from scratch (spec §7.5's
/// `O(m^2)` reference workload).
pub fn candidates_refit(points: &[EligiblePoint]) -> Vec<TerminalCandidate> {
    let m = points.len();
    let t0 = anchor(points);
    let mut out = Vec::new();
    for start in 0..m {
        let n = m - start;
        if n < 3 {
            continue;
        }
        let (mut sx, mut sy, mut sxx, mut sxy, mut syy) = (0.0, 0.0, 0.0, 0.0, 0.0);
        for p in &points[start..] {
            let x = p.time - t0;
            let y = p.log_conc;
            sx += x;
            sy += y;
            sxx += x * x;
            sxy += x * y;
            syy += y * y;
        }
        if let Some((slope, intercept, r2, adjusted_r2)) =
            ols_from_sufficient_stats(n as f64, sx, sy, sxx, sxy, syy)
        {
            out.push(TerminalCandidate {
                start,
                n,
                slope,
                intercept,
                r2,
                adjusted_r2,
            });
        }
    }
    out
}

/// Optimized mode: one backward pass, accumulating a centered-moment
/// terminal-regression state incrementally (spec §7.2, §7.5's `O(m)` reference
/// workload) — still a profile-wise Rust loop, not a tensor-wide scan; the tensor
/// engine's own reverse-scan version is Phase 4 scope (its backend kernel adopted the
/// same centered-moment representation post-Phase-5). Each point is folded in via the
/// single-observation case of the associative-operators doc's §14 pairwise merge
/// (Welford/Chan/Pébay online update), independently written from the ndarray
/// backend's version.
pub fn candidates_rolling(points: &[EligiblePoint]) -> Vec<TerminalCandidate> {
    let m = points.len();
    let t0 = anchor(points);
    let (mut n_acc, mut mean_t, mut mean_y, mut m_tt, mut m_ty, mut m_yy) =
        (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    let mut out = Vec::new();
    for start in (0..m).rev() {
        let p = &points[start];
        let x = p.time - t0;
        let y = p.log_conc;
        let new_n = n_acc + 1.0;
        let delta_t = x - mean_t;
        mean_t += delta_t / new_n;
        let delta_y = y - mean_y;
        mean_y += delta_y / new_n;
        m_tt += delta_t * (x - mean_t);
        m_ty += delta_t * (y - mean_y);
        m_yy += delta_y * (y - mean_y);
        n_acc = new_n;
        let n = m - start;
        if n < 3 {
            continue;
        }
        if let Some((slope, intercept, r2, adjusted_r2)) =
            ols_from_centered_moments(n_acc, mean_t, mean_y, m_tt, m_ty, m_yy)
        {
            out.push(TerminalCandidate {
                start,
                n,
                slope,
                intercept,
                r2,
                adjusted_r2,
            });
        }
    }
    out.reverse();
    out
}

/// Half-life/AUC∞/AUMC∞/extrapolation diagnostics for one terminal candidate (spec
/// §6.3), given the profile's own AUC-last/AUMC-last/Clast/Tlast (independent of which
/// candidate is selected). Both the observed-Clast and fitted-line-predicted-Clast
/// variants are computed.
#[derive(Debug, Clone, Copy)]
pub struct TerminalDiagnostics {
    pub half_life: f64,
    pub start_time: f64,
    pub terminal_span: f64,
    pub n_half_lives: f64,
    pub auc_inf_obs: f64,
    pub auc_inf_pred: f64,
    pub aumc_inf_obs: f64,
    pub aumc_inf_pred: f64,
    pub pct_auc_extrapolated_obs: f64,
}

/// Compute [`TerminalDiagnostics`] for one candidate. `points` is the profile's full
/// eligible-point list (spec §7.1); `anchor` — the time-origin centering anchor spec
/// §7.3 recommends, here the last eligible point's time — is also the fitted line's
/// own evaluation origin, since `candidate.slope`/`.intercept` were fit against
/// [`anchor`]-centered time.
pub fn terminal_diagnostics(
    candidate: &TerminalCandidate,
    points: &[EligiblePoint],
    auc_last: f64,
    aumc_last: f64,
    clast: f64,
    tlast: f64,
) -> TerminalDiagnostics {
    let lambda_z = -candidate.slope;
    let start_time = points[candidate.start].time;
    let anchor = anchor(points);
    let half_life = if lambda_z > 0.0 {
        std::f64::consts::LN_2 / lambda_z
    } else {
        f64::NAN
    };
    // Terminal span is measured to the profile's overall last usable observation
    // (`tlast`), not the log-slope anchor — they coincide unless the very last usable
    // point is itself ineligible (out of this phase's BLQ-free scope).
    let terminal_span = tlast - start_time;
    let n_half_lives = if half_life > 0.0 {
        terminal_span / half_life
    } else {
        f64::NAN
    };
    let (auc_inf_obs, aumc_inf_obs) = if lambda_z > 0.0 {
        (
            auc_last + clast / lambda_z,
            aumc_last + tlast * clast / lambda_z + clast / (lambda_z * lambda_z),
        )
    } else {
        (f64::NAN, f64::NAN)
    };
    let clast_pred = (candidate.intercept + candidate.slope * (tlast - anchor)).exp();
    let (auc_inf_pred, aumc_inf_pred) = if lambda_z > 0.0 {
        (
            auc_last + clast_pred / lambda_z,
            aumc_last + tlast * clast_pred / lambda_z + clast_pred / (lambda_z * lambda_z),
        )
    } else {
        (f64::NAN, f64::NAN)
    };
    let pct_auc_extrapolated_obs = if auc_inf_obs.is_finite() && auc_inf_obs > 0.0 {
        100.0 * (auc_inf_obs - auc_last) / auc_inf_obs
    } else {
        f64::NAN
    };
    TerminalDiagnostics {
        half_life,
        start_time,
        terminal_span,
        n_half_lives,
        auc_inf_obs,
        auc_inf_pred,
        aumc_inf_obs,
        aumc_inf_pred,
        pct_auc_extrapolated_obs,
    }
}

/// Select one terminal candidate from a set already restricted to `n >=
/// policy.min_points` and (when set) `policy.min_adjusted_r2`,
/// `policy.min_half_life_span`, and `policy.max_auc_extrapolated_pct` (spec §7.4's
/// "typical additional rules" — a previously-documented gap in this crate, closed
/// this phase now that half-life/AUC∞ context exists via [`terminal_diagnostics`]),
/// using the lexicographic rule of spec §7.4: maximize point count, then adjusted R^2,
/// then prefer the earliest start as a final deterministic tie-break (spec §14.3's
/// "deterministic tie-breaking under candidate score ties").
#[allow(clippy::too_many_arguments)]
pub fn select_terminal(
    candidates: &[TerminalCandidate],
    points: &[EligiblePoint],
    auc_last: f64,
    aumc_last: f64,
    clast: f64,
    tlast: f64,
    policy: &TerminalSelectionPolicy,
) -> Option<TerminalCandidate> {
    let eligible: Vec<&TerminalCandidate> = candidates
        .iter()
        .filter(|c| {
            if c.n < policy.min_points {
                return false;
            }
            if let Some(min_r2) = policy.min_adjusted_r2 {
                // Explicit NaN check alongside `<`, matching `ols_from_sufficient_stats`
                // above: a bare `!(x >= min_r2)` also rejects NaN but reads as a double
                // negative to clippy's `neg_cmp_op_on_partial_ord` lint.
                if c.adjusted_r2.is_nan() || c.adjusted_r2 < min_r2 {
                    return false;
                }
            }
            if policy.min_half_life_span.is_some() || policy.max_auc_extrapolated_pct.is_some() {
                let diag = terminal_diagnostics(c, points, auc_last, aumc_last, clast, tlast);
                if let Some(min_span) = policy.min_half_life_span {
                    if !(diag.n_half_lives.is_finite() && diag.n_half_lives >= min_span) {
                        return false;
                    }
                }
                if let Some(max_pct) = policy.max_auc_extrapolated_pct {
                    if !(diag.pct_auc_extrapolated_obs.is_finite()
                        && diag.pct_auc_extrapolated_obs <= max_pct)
                    {
                        return false;
                    }
                }
            }
            true
        })
        .collect();
    if eligible.is_empty() {
        return None;
    }

    let harmonized = match policy.compatibility {
        CompatibilityMode::Pknca => {
            // Best adjusted R^2 first, computed *before* the decaying-slope filter
            // (spec §7.4).
            let r_star = eligible
                .iter()
                .map(|c| c.adjusted_r2)
                .fold(f64::NEG_INFINITY, f64::max);
            eligible
                .into_iter()
                .filter(|c| {
                    (!policy.require_positive_lambda || c.slope < 0.0)
                        && c.adjusted_r2 >= r_star - policy.adjusted_r2_tolerance
                })
                .collect::<Vec<_>>()
        }
        CompatibilityMode::SignFirst => {
            // Require a decaying slope first, then compare adjusted R^2 only among
            // those — a distinct, explicitly separate selection policy (spec §7.4).
            let signed: Vec<&TerminalCandidate> = eligible
                .into_iter()
                .filter(|c| !policy.require_positive_lambda || c.slope < 0.0)
                .collect();
            let r_star = signed
                .iter()
                .map(|c| c.adjusted_r2)
                .fold(f64::NEG_INFINITY, f64::max);
            signed
                .into_iter()
                .filter(|c| c.adjusted_r2 >= r_star - policy.adjusted_r2_tolerance)
                .collect()
        }
    };

    harmonized
        .into_iter()
        .max_by(|a, b| {
            a.n.cmp(&b.n)
                .then_with(|| a.adjusted_r2.partial_cmp(&b.adjusted_r2).unwrap())
                .then_with(|| b.start.cmp(&a.start))
        })
        .copied()
}
