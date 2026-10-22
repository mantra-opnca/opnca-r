//! Layout transformation primitives and vectorized cross-subject execution kernels (spec §3.4, issue #14).
//!
//! Evaluates three distinct memory representations on a single CPU core:
//! 1. **Profile-Major `[N, T]`**: Standard row-major layout where time has unit stride.
//! 2. **Time-Major `[T, N]`**: Transposed layout where profiles are contiguous at each time step,
//!    intended to allow contiguous vector loads across independent subjects during time-sequential
//!    recurrences. Measured with equal work in every condition (benches/layout_simd.rs, issue #64),
//!    this layout was slower than profile-major and the blocked layout no faster.
//! 3. **Blocked / AoSoA `[N_blocks, T, L]`**: Array-of-Structures-of-Arrays layout with fixed lane width $L \in \{4, 8\}$.

use ndarray::{Array2, Array3};
use opnca_backend_api::{ExposureMetricsTensorSet, TerminalSelectionTensorSet};
use opnca_policy::{AumcLinearRule, CompatibilityMode, TerminalSelectionPolicy};

use crate::error::NdarrayBackendError;
use crate::numerics::{linear_moment, stable_phi1_phi2};
use crate::{NdarrayBackend, NO_INDEX};

/// Transpose a profile-major `[N, T]` array to a contiguous time-major `[T, N]` array.
pub fn to_time_major(input: &Array2<f64>) -> Array2<f64> {
    let (n, t) = input.dim();
    let mut out = Array2::<f64>::zeros((t, n));
    for i in 0..n {
        for j in 0..t {
            out[[j, i]] = input[[i, j]];
        }
    }
    out
}

/// Transpose a time-major `[T, N]` array back to a contiguous profile-major `[N, T]` array.
pub fn to_profile_major(input: &Array2<f64>) -> Array2<f64> {
    let (t, n) = input.dim();
    let mut out = Array2::<f64>::zeros((n, t));
    for j in 0..t {
        for i in 0..n {
            out[[i, j]] = input[[j, i]];
        }
    }
    out
}

/// Transpose a boolean `[N, T]` mask to a contiguous time-major `[T, N]` mask.
pub fn to_time_major_bool(input: &Array2<bool>) -> Array2<bool> {
    let (n, t) = input.dim();
    let mut out = Array2::<bool>::from_elem((t, n), false);
    for i in 0..n {
        for j in 0..t {
            out[[j, i]] = input[[i, j]];
        }
    }
    out
}

/// Pack a profile-major `[N, T]` array into a blocked AoSoA `[N_blocks, T, L]` array.
/// Returns the packed tensor and the original profile count `N`.
pub fn to_blocked_aosoa<const L: usize>(input: &Array2<f64>) -> (Array3<f64>, usize) {
    let (n, t) = input.dim();
    let n_blocks = n.div_ceil(L);
    let mut out = Array3::<f64>::zeros((n_blocks, t, L));
    for i in 0..n {
        let b = i / L;
        let l = i % L;
        for j in 0..t {
            out[[b, j, l]] = input[[i, j]];
        }
    }
    (out, n)
}

/// Unpack a blocked AoSoA `[N_blocks, T, L]` array back to a profile-major `[N, T]` array.
pub fn from_blocked_aosoa<const L: usize>(input: &Array3<f64>, original_n: usize) -> Array2<f64> {
    let (_n_blocks, t, _) = input.dim();
    let mut out = Array2::<f64>::zeros((original_n, t));
    for i in 0..original_n {
        let b = i / L;
        let l = i % L;
        for j in 0..t {
            out[[i, j]] = input[[b, j, l]];
        }
    }
    out
}

/// Pack a boolean `[N, T]` mask into a blocked AoSoA `[N_blocks, T, L]` mask.
pub fn to_blocked_aosoa_bool<const L: usize>(input: &Array2<bool>) -> (Array3<bool>, usize) {
    let (n, t) = input.dim();
    let n_blocks = n.div_ceil(L);
    let mut out = Array3::<bool>::from_elem((n_blocks, t, L), false);
    for i in 0..n {
        let b = i / L;
        let l = i % L;
        for j in 0..t {
            out[[b, j, l]] = input[[i, j]];
        }
    }
    (out, n)
}

/// Time-Major Fused Exposure Kernel (Issue #14).
///
/// Iterates over time `0..T` as the outer sequential axis. At each time position,
/// contiguous slices across all $N$ profiles are read directly from cache/memory.
pub fn exposure_metrics_time_major(
    time_tm: &Array2<f64>,
    conc_tm: &Array2<f64>,
    usable_tm: &Array2<bool>,
    barrier_tm: &Array2<bool>,
    aumc_linear_rule: AumcLinearRule,
) -> Result<ExposureMetricsTensorSet<NdarrayBackend>, NdarrayBackendError> {
    let (n_time, n_profiles) = conc_tm.dim();
    if time_tm.dim() != (n_time, n_profiles)
        || usable_tm.dim() != (n_time, n_profiles)
        || barrier_tm.dim() != (n_time, n_profiles)
    {
        return Err(NdarrayBackendError::ShapeMismatch {
            expected: (n_time, n_profiles),
            got: time_tm.dim(),
        });
    }

    let mut cmax = Array2::<f64>::from_elem((n_profiles, 1), f64::NAN);
    let mut tmax = Array2::<f64>::from_elem((n_profiles, 1), f64::NAN);
    let mut cmin = Array2::<f64>::from_elem((n_profiles, 1), f64::NAN);
    let mut tmin = Array2::<f64>::from_elem((n_profiles, 1), f64::NAN);
    let mut clast = Array2::<f64>::from_elem((n_profiles, 1), f64::NAN);
    let mut tlast = Array2::<f64>::from_elem((n_profiles, 1), f64::NAN);
    let mut auc_linear = Array2::<f64>::zeros((n_profiles, 1));
    let mut aumc_linear = Array2::<f64>::zeros((n_profiles, 1));
    let mut auc_hybrid = Array2::<f64>::zeros((n_profiles, 1));
    let mut aumc_hybrid = Array2::<f64>::zeros((n_profiles, 1));
    let mut auc_log = Array2::<f64>::zeros((n_profiles, 1));
    let mut aumc_log = Array2::<f64>::zeros((n_profiles, 1));

    let mut prev_time = vec![0.0f64; n_profiles];
    let mut prev_conc = vec![0.0f64; n_profiles];
    let mut has_prev = vec![false; n_profiles];
    let mut has_seg = vec![false; n_profiles];

    for sample in 0..n_time {
        let t_row = time_tm.row(sample);
        let c_row = conc_tm.row(sample);
        let u_row = usable_tm.row(sample);
        let b_row = barrier_tm.row(sample);

        for p in 0..n_profiles {
            if !u_row[p] {
                if b_row[p] {
                    has_prev[p] = false;
                }
                continue;
            }

            let cur_t = t_row[p];
            let cur_c = c_row[p];

            if cmax[[p, 0]].is_nan() || cur_c > cmax[[p, 0]] {
                cmax[[p, 0]] = cur_c;
                tmax[[p, 0]] = cur_t;
            }
            if cmin[[p, 0]].is_nan() || cur_c < cmin[[p, 0]] {
                cmin[[p, 0]] = cur_c;
                tmin[[p, 0]] = cur_t;
            }
            clast[[p, 0]] = cur_c;
            tlast[[p, 0]] = cur_t;

            if has_prev[p] {
                let h = cur_t - prev_time[p];
                let linear_e = h * (prev_conc[p] + cur_c) / 2.0;
                let linear_m =
                    linear_moment(aumc_linear_rule, prev_time[p], cur_t, prev_conc[p], cur_c);
                auc_linear[[p, 0]] += linear_e;
                aumc_linear[[p, 0]] += linear_m;

                if prev_conc[p] > 0.0 && cur_c > 0.0 && cur_c < prev_conc[p] {
                    let q = prev_conc[p].ln() - cur_c.ln();
                    let (phi1, phi2) = stable_phi1_phi2(q);
                    let hybrid_e = h * prev_conc[p] * phi1;
                    auc_hybrid[[p, 0]] += hybrid_e;
                    aumc_hybrid[[p, 0]] += prev_time[p] * hybrid_e + h * h * prev_conc[p] * phi2;
                } else {
                    auc_hybrid[[p, 0]] += linear_e;
                    aumc_hybrid[[p, 0]] += linear_m;
                }

                if prev_conc[p] > 0.0 && cur_c > 0.0 && cur_c != prev_conc[p] {
                    let q = prev_conc[p].ln() - cur_c.ln();
                    let (phi1, phi2) = stable_phi1_phi2(q);
                    let log_e = h * prev_conc[p] * phi1;
                    auc_log[[p, 0]] += log_e;
                    aumc_log[[p, 0]] += prev_time[p] * log_e + h * h * prev_conc[p] * phi2;
                } else {
                    auc_log[[p, 0]] += linear_e;
                    aumc_log[[p, 0]] += linear_m;
                }
                has_seg[p] = true;
            }

            prev_time[p] = cur_t;
            prev_conc[p] = cur_c;
            has_prev[p] = true;
        }
    }

    for p in 0..n_profiles {
        if !has_seg[p] {
            auc_linear[[p, 0]] = f64::NAN;
            aumc_linear[[p, 0]] = f64::NAN;
            auc_hybrid[[p, 0]] = f64::NAN;
            aumc_hybrid[[p, 0]] = f64::NAN;
            auc_log[[p, 0]] = f64::NAN;
            aumc_log[[p, 0]] = f64::NAN;
        }
    }

    Ok(ExposureMetricsTensorSet {
        cmax,
        tmax,
        cmin,
        tmin,
        clast,
        tlast,
        auc_last_linear: auc_linear,
        aumc_last_linear: aumc_linear,
        auc_last_hybrid: auc_hybrid,
        aumc_last_hybrid: aumc_hybrid,
        auc_last_log: auc_log,
        aumc_last_log: aumc_log,
    })
}

/// Blocked AoSoA Fused Exposure Kernel (Issue #14).
///
/// Operates on fixed lane width `L` (e.g. 4 or 8), keeping per-lane working registers
/// for the block.
pub fn exposure_metrics_blocked_aosoa<const L: usize>(
    time_blocked: &Array3<f64>,
    conc_blocked: &Array3<f64>,
    usable_blocked: &Array3<bool>,
    barrier_blocked: &Array3<bool>,
    original_n: usize,
    aumc_linear_rule: AumcLinearRule,
) -> Result<ExposureMetricsTensorSet<NdarrayBackend>, NdarrayBackendError> {
    let (n_blocks, n_time, lane_dim) = conc_blocked.dim();
    if lane_dim != L || time_blocked.dim() != conc_blocked.dim() {
        return Err(NdarrayBackendError::ShapeMismatch {
            expected: (n_blocks, n_time),
            got: (time_blocked.dim().0, time_blocked.dim().1),
        });
    }

    let mut cmax = Array2::<f64>::from_elem((original_n, 1), f64::NAN);
    let mut tmax = Array2::<f64>::from_elem((original_n, 1), f64::NAN);
    let mut cmin = Array2::<f64>::from_elem((original_n, 1), f64::NAN);
    let mut tmin = Array2::<f64>::from_elem((original_n, 1), f64::NAN);
    let mut clast = Array2::<f64>::from_elem((original_n, 1), f64::NAN);
    let mut tlast = Array2::<f64>::from_elem((original_n, 1), f64::NAN);
    let mut auc_linear = Array2::<f64>::zeros((original_n, 1));
    let mut aumc_linear = Array2::<f64>::zeros((original_n, 1));
    let mut auc_hybrid = Array2::<f64>::zeros((original_n, 1));
    let mut aumc_hybrid = Array2::<f64>::zeros((original_n, 1));
    let mut auc_log = Array2::<f64>::zeros((original_n, 1));
    let mut aumc_log = Array2::<f64>::zeros((original_n, 1));

    for b in 0..n_blocks {
        let active_lanes = (original_n - b * L).min(L);
        let mut previous_time = [0.0; L];
        let mut previous_conc = [0.0; L];
        let mut has_previous = [false; L];
        let mut local_cmax = [f64::NAN; L];
        let mut local_tmax = [f64::NAN; L];
        let mut local_cmin = [f64::NAN; L];
        let mut local_tmin = [f64::NAN; L];
        let mut local_clast = [f64::NAN; L];
        let mut local_tlast = [f64::NAN; L];
        let mut local_auc_linear = [0.0; L];
        let mut local_aumc_linear = [0.0; L];
        let mut local_auc_hybrid = [0.0; L];
        let mut local_aumc_hybrid = [0.0; L];
        let mut local_auc_log = [0.0; L];
        let mut local_aumc_log = [0.0; L];
        let mut has_segment = [false; L];

        for sample in 0..n_time {
            for lane in 0..active_lanes {
                if !usable_blocked[[b, sample, lane]] {
                    if barrier_blocked[[b, sample, lane]] {
                        has_previous[lane] = false;
                    }
                    continue;
                }

                let current_time = time_blocked[[b, sample, lane]];
                let current_conc = conc_blocked[[b, sample, lane]];
                if local_cmax[lane].is_nan() || current_conc > local_cmax[lane] {
                    local_cmax[lane] = current_conc;
                    local_tmax[lane] = current_time;
                }
                if local_cmin[lane].is_nan() || current_conc < local_cmin[lane] {
                    local_cmin[lane] = current_conc;
                    local_tmin[lane] = current_time;
                }
                local_clast[lane] = current_conc;
                local_tlast[lane] = current_time;

                if has_previous[lane] {
                    let h = current_time - previous_time[lane];
                    let linear_e = h * (previous_conc[lane] + current_conc) / 2.0;
                    let linear_m = linear_moment(
                        aumc_linear_rule,
                        previous_time[lane],
                        current_time,
                        previous_conc[lane],
                        current_conc,
                    );
                    local_auc_linear[lane] += linear_e;
                    local_aumc_linear[lane] += linear_m;

                    if previous_conc[lane] > 0.0
                        && current_conc > 0.0
                        && current_conc < previous_conc[lane]
                    {
                        let q = previous_conc[lane].ln() - current_conc.ln();
                        let (phi1, phi2) = stable_phi1_phi2(q);
                        let hybrid_e = h * previous_conc[lane] * phi1;
                        local_auc_hybrid[lane] += hybrid_e;
                        local_aumc_hybrid[lane] +=
                            previous_time[lane] * hybrid_e + h * h * previous_conc[lane] * phi2;
                    } else {
                        local_auc_hybrid[lane] += linear_e;
                        local_aumc_hybrid[lane] += linear_m;
                    }

                    if previous_conc[lane] > 0.0
                        && current_conc > 0.0
                        && current_conc != previous_conc[lane]
                    {
                        let q = previous_conc[lane].ln() - current_conc.ln();
                        let (phi1, phi2) = stable_phi1_phi2(q);
                        let log_e = h * previous_conc[lane] * phi1;
                        local_auc_log[lane] += log_e;
                        local_aumc_log[lane] +=
                            previous_time[lane] * log_e + h * h * previous_conc[lane] * phi2;
                    } else {
                        local_auc_log[lane] += linear_e;
                        local_aumc_log[lane] += linear_m;
                    }
                    has_segment[lane] = true;
                }
                previous_time[lane] = current_time;
                previous_conc[lane] = current_conc;
                has_previous[lane] = true;
            }
        }

        for lane in 0..active_lanes {
            let profile = b * L + lane;
            cmax[[profile, 0]] = local_cmax[lane];
            tmax[[profile, 0]] = local_tmax[lane];
            cmin[[profile, 0]] = local_cmin[lane];
            tmin[[profile, 0]] = local_tmin[lane];
            clast[[profile, 0]] = local_clast[lane];
            tlast[[profile, 0]] = local_tlast[lane];
            auc_linear[[profile, 0]] = if has_segment[lane] {
                local_auc_linear[lane]
            } else {
                f64::NAN
            };
            aumc_linear[[profile, 0]] = if has_segment[lane] {
                local_aumc_linear[lane]
            } else {
                f64::NAN
            };
            auc_hybrid[[profile, 0]] = if has_segment[lane] {
                local_auc_hybrid[lane]
            } else {
                f64::NAN
            };
            aumc_hybrid[[profile, 0]] = if has_segment[lane] {
                local_aumc_hybrid[lane]
            } else {
                f64::NAN
            };
            auc_log[[profile, 0]] = if has_segment[lane] {
                local_auc_log[lane]
            } else {
                f64::NAN
            };
            aumc_log[[profile, 0]] = if has_segment[lane] {
                local_aumc_log[lane]
            } else {
                f64::NAN
            };
        }
    }

    Ok(ExposureMetricsTensorSet {
        cmax,
        tmax,
        cmin,
        tmin,
        clast,
        tlast,
        auc_last_linear: auc_linear,
        aumc_last_linear: aumc_linear,
        auc_last_hybrid: auc_hybrid,
        aumc_last_hybrid: aumc_hybrid,
        auc_last_log: auc_log,
        aumc_last_log: aumc_log,
    })
}

/// Time-Major Staged Terminal Candidate Selection Kernel (Issue #14).
///
/// Implements staged 2-pass reverse selection across contiguous profile vectors.
pub fn select_terminal_candidate_time_major(
    time_tm: &Array2<f64>,
    conc_tm: &Array2<f64>,
    eligible_tm: &Array2<bool>,
    auc_last: &Array2<f64>,
    clast: &Array2<f64>,
    tlast: &Array2<f64>,
    policy: &TerminalSelectionPolicy,
) -> Result<TerminalSelectionTensorSet<NdarrayBackend>, NdarrayBackendError> {
    let (n_time, n_profiles) = time_tm.dim();
    if conc_tm.dim() != (n_time, n_profiles) || eligible_tm.dim() != (n_time, n_profiles) {
        return Err(NdarrayBackendError::ShapeMismatch {
            expected: (n_time, n_profiles),
            got: conc_tm.dim(),
        });
    }

    // Stage 1: find anchor per profile
    let mut anchors = vec![f64::NAN; n_profiles];
    for j in 0..n_time {
        let t_row = time_tm.row(j);
        let e_row = eligible_tm.row(j);
        for i in 0..n_profiles {
            if e_row[i] {
                anchors[i] = t_row[i];
            }
        }
    }

    // Stage 2: reverse scan for best adjusted R2
    let mut running = vec![CenteredTerminalState::default(); n_profiles];
    let mut best_adjusted_r2 = vec![f64::NEG_INFINITY; n_profiles];
    let mut has_best = vec![false; n_profiles];

    for j in (0..n_time).rev() {
        let t_row = time_tm.row(j);
        let c_row = conc_tm.row(j);
        let e_row = eligible_tm.row(j);

        for i in 0..n_profiles {
            if !e_row[i] {
                continue;
            }
            running[i].push(t_row[i] - anchors[i], c_row[i].ln());
            let Some(score) = terminal_candidate_score(
                running[i],
                t_row[i],
                auc_last[[i, 0]],
                clast[[i, 0]],
                tlast[[i, 0]],
                policy,
            ) else {
                continue;
            };
            let sign_admitted = !policy.require_positive_lambda || score.slope < 0.0;
            let admitted = match policy.compatibility {
                CompatibilityMode::Pknca => true,
                CompatibilityMode::SignFirst => sign_admitted,
            };
            if admitted && (!has_best[i] || score.adjusted_r2 > best_adjusted_r2[i]) {
                best_adjusted_r2[i] = score.adjusted_r2;
                has_best[i] = true;
            }
        }
    }

    // Stage 3: reverse scan for lexicographic winner
    running.fill(CenteredTerminalState::default());
    let mut selected_state = vec![CenteredTerminalState::default(); n_profiles];
    let mut selected_adjusted_r2 = vec![f64::NEG_INFINITY; n_profiles];
    let mut selected_index = vec![NO_INDEX; n_profiles];

    for j in (0..n_time).rev() {
        let t_row = time_tm.row(j);
        let c_row = conc_tm.row(j);
        let e_row = eligible_tm.row(j);

        for i in 0..n_profiles {
            if !e_row[i] {
                continue;
            }
            running[i].push(t_row[i] - anchors[i], c_row[i].ln());
            let Some(score) = terminal_candidate_score(
                running[i],
                t_row[i],
                auc_last[[i, 0]],
                clast[[i, 0]],
                tlast[[i, 0]],
                policy,
            ) else {
                continue;
            };
            if !has_best[i]
                || (policy.require_positive_lambda && score.slope >= 0.0)
                || score.adjusted_r2 < best_adjusted_r2[i] - policy.adjusted_r2_tolerance
            {
                continue;
            }

            let previous = selected_state[i];
            let should_replace = selected_index[i] == NO_INDEX
                || running[i].n > previous.n
                || (running[i].n == previous.n
                    && (score.adjusted_r2 > selected_adjusted_r2[i]
                        || (score.adjusted_r2 == selected_adjusted_r2[i]
                            && (j as i64) < selected_index[i])));
            if should_replace {
                selected_state[i] = running[i];
                selected_adjusted_r2[i] = score.adjusted_r2;
                selected_index[i] = j as i64;
            }
        }
    }

    let selected_float = |field: fn(CenteredTerminalState) -> f64| {
        Array2::from_shape_fn((n_profiles, 1), |(i, _)| {
            if selected_index[i] == NO_INDEX {
                f64::NAN
            } else {
                field(selected_state[i])
            }
        })
    };
    let anchor_tensor = Array2::from_shape_fn((n_profiles, 1), |(i, _)| {
        if selected_index[i] == NO_INDEX {
            f64::NAN
        } else {
            anchors[i]
        }
    });

    let n = selected_float(|state| state.n);
    let mean_t = selected_float(|state| state.mean_t);
    let mean_y = selected_float(|state| state.mean_y);
    let m_tt = selected_float(|state| state.m_tt);
    let m_ty = selected_float(|state| state.m_ty);
    let m_yy = selected_float(|state| state.m_yy);
    let start_index = Array2::from_shape_fn((n_profiles, 1), |(i, _)| selected_index[i]);

    Ok(TerminalSelectionTensorSet {
        start_index,
        anchor: anchor_tensor,
        n,
        mean_t,
        mean_y,
        m_tt,
        m_ty,
        m_yy,
    })
}

#[derive(Debug, Clone, Copy, Default)]
struct CenteredTerminalState {
    n: f64,
    mean_t: f64,
    mean_y: f64,
    m_tt: f64,
    m_ty: f64,
    m_yy: f64,
}

impl CenteredTerminalState {
    #[inline]
    fn push(&mut self, x: f64, y: f64) {
        let new_n = self.n + 1.0;
        let delta_t = x - self.mean_t;
        self.mean_t += delta_t / new_n;
        let delta_y = y - self.mean_y;
        self.mean_y += delta_y / new_n;
        self.m_tt += delta_t * (x - self.mean_t);
        self.m_ty += delta_t * (y - self.mean_y);
        self.m_yy += delta_y * (y - self.mean_y);
        self.n = new_n;
    }
}

#[derive(Debug, Clone, Copy)]
struct TerminalCandidateScore {
    slope: f64,
    adjusted_r2: f64,
}

fn terminal_candidate_score(
    state: CenteredTerminalState,
    start_time: f64,
    auc_last: f64,
    clast: f64,
    tlast: f64,
    policy: &TerminalSelectionPolicy,
) -> Option<TerminalCandidateScore> {
    if state.n < policy.min_points as f64 || state.m_tt <= 0.0 || state.m_yy <= 0.0 {
        return None;
    }
    let slope = state.m_ty / state.m_tt;
    let sse = state.m_yy - state.m_ty * state.m_ty / state.m_tt;
    let r2 = 1.0 - sse / state.m_yy;
    let adjusted_r2 = if state.n > 2.0 {
        1.0 - (1.0 - r2) * (state.n - 1.0) / (state.n - 2.0)
    } else {
        f64::NAN
    };
    if !adjusted_r2.is_finite()
        || policy
            .min_adjusted_r2
            .is_some_and(|minimum| adjusted_r2 < minimum)
    {
        return None;
    }

    let lambda_z = -slope;
    if let Some(minimum) = policy.min_half_life_span {
        let half_life = if lambda_z > 0.0 {
            std::f64::consts::LN_2 / lambda_z
        } else {
            f64::NAN
        };
        let n_half_lives = (tlast - start_time) / half_life;
        if !(n_half_lives.is_finite() && n_half_lives >= minimum) {
            return None;
        }
    }
    if let Some(maximum) = policy.max_auc_extrapolated_pct {
        let auc_inf = if lambda_z > 0.0 {
            auc_last + clast / lambda_z
        } else {
            f64::NAN
        };
        let pct = if auc_inf.is_finite() && auc_inf > 0.0 {
            100.0 * (auc_inf - auc_last) / auc_inf
        } else {
            f64::NAN
        };
        if !(pct.is_finite() && pct <= maximum) {
            return None;
        }
    }

    Some(TerminalCandidateScore { slope, adjusted_r2 })
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;
    use opnca_backend_api::FusedNcaKernels;
    use opnca_policy::TerminalEstimator;

    fn terminal_policy() -> TerminalSelectionPolicy {
        TerminalSelectionPolicy {
            min_points: 3,
            adjusted_r2_tolerance: 1e-4,
            exclude_tmax: false,
            require_positive_lambda: true,
            min_adjusted_r2: None,
            min_half_life_span: None,
            max_auc_extrapolated_pct: None,
            estimator: TerminalEstimator::Ols,
            compatibility: CompatibilityMode::Pknca,
        }
    }

    #[test]
    fn layout_transpositions_roundtrip() {
        let a = array![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]];
        let tm = to_time_major(&a);
        assert_eq!(tm.dim(), (3, 2));
        assert_eq!(tm[[0, 0]], 1.0);
        assert_eq!(tm[[0, 1]], 4.0);
        let back = to_profile_major(&tm);
        assert_eq!(back, a);

        let (aosoa, orig_n) = to_blocked_aosoa::<4>(&a);
        assert_eq!(orig_n, 2);
        assert_eq!(aosoa.dim(), (1, 3, 4));
        let restored = from_blocked_aosoa::<4>(&aosoa, orig_n);
        assert_eq!(restored, a);
    }

    #[test]
    fn time_major_and_blocked_aosoa_match_profile_major_exposure() {
        let time = array![
            [0.0, 1.0, 2.0, 4.0, 8.0],
            [0.0, 1.5, 3.0, 6.0, 12.0],
            [0.0, 0.5, 1.0, 2.0, 4.0]
        ];
        let conc = array![
            [10.0, 8.0, 6.0, 3.0, 1.0],
            [20.0, 15.0, 10.0, 5.0, 2.0],
            [5.0, 4.0, 3.0, 1.5, 0.5]
        ];
        let usable = Array2::from_elem(time.dim(), true);
        let barrier = Array2::from_elem(time.dim(), false);

        let backend = NdarrayBackend;
        let pm = backend
            .exposure_metrics(&time, &conc, &usable, &barrier, AumcLinearRule::default())
            .unwrap();

        let time_tm = to_time_major(&time);
        let conc_tm = to_time_major(&conc);
        let usable_tm = to_time_major_bool(&usable);
        let barrier_tm = to_time_major_bool(&barrier);
        let tm = exposure_metrics_time_major(
            &time_tm,
            &conc_tm,
            &usable_tm,
            &barrier_tm,
            AumcLinearRule::default(),
        )
        .unwrap();

        let (time_b, orig_n) = to_blocked_aosoa::<4>(&time);
        let (conc_b, _) = to_blocked_aosoa::<4>(&conc);
        let (usable_b, _) = to_blocked_aosoa_bool::<4>(&usable);
        let (barrier_b, _) = to_blocked_aosoa_bool::<4>(&barrier);
        let blk = exposure_metrics_blocked_aosoa::<4>(
            &time_b,
            &conc_b,
            &usable_b,
            &barrier_b,
            orig_n,
            AumcLinearRule::default(),
        )
        .unwrap();

        for i in 0..3 {
            assert_eq!(pm.cmax[[i, 0]], tm.cmax[[i, 0]]);
            assert_eq!(pm.cmax[[i, 0]], blk.cmax[[i, 0]]);
            assert_eq!(pm.tmax[[i, 0]], tm.tmax[[i, 0]]);
            assert_eq!(pm.tmax[[i, 0]], blk.tmax[[i, 0]]);
            assert!((pm.auc_last_linear[[i, 0]] - tm.auc_last_linear[[i, 0]]).abs() < 1e-12);
            assert!((pm.auc_last_linear[[i, 0]] - blk.auc_last_linear[[i, 0]]).abs() < 1e-12);
            assert!((pm.auc_last_hybrid[[i, 0]] - tm.auc_last_hybrid[[i, 0]]).abs() < 1e-12);
            assert!((pm.auc_last_hybrid[[i, 0]] - blk.auc_last_hybrid[[i, 0]]).abs() < 1e-12);
        }
    }

    #[test]
    fn time_major_matches_profile_major_terminal_selection() {
        let time = array![
            [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            [0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0]
        ];
        let conc = array![
            [10.0, 8.0, 6.0, 4.0, 2.5, 1.5, 0.8],
            [50.0, 35.0, 22.0, 14.0, 8.5, 5.0, 3.0]
        ];
        let eligible = Array2::from_elem(time.dim(), true);
        let auc_last = array![[30.0], [150.0]];
        let clast = array![[0.8], [3.0]];
        let tlast = array![[6.0], [12.0]];
        let policy = terminal_policy();

        let backend = NdarrayBackend;
        let pm = backend
            .select_terminal_candidate(&time, &conc, &eligible, &auc_last, &clast, &tlast, &policy)
            .unwrap();

        let time_tm = to_time_major(&time);
        let conc_tm = to_time_major(&conc);
        let eligible_tm = to_time_major_bool(&eligible);
        let tm = select_terminal_candidate_time_major(
            &time_tm,
            &conc_tm,
            &eligible_tm,
            &auc_last,
            &clast,
            &tlast,
            &policy,
        )
        .unwrap();

        for i in 0..2 {
            assert_eq!(pm.start_index[[i, 0]], tm.start_index[[i, 0]]);
            assert_eq!(pm.n[[i, 0]], tm.n[[i, 0]]);
            assert!((pm.m_tt[[i, 0]] - tm.m_tt[[i, 0]]).abs() < 1e-12);
            assert!((pm.m_ty[[i, 0]] - tm.m_ty[[i, 0]]).abs() < 1e-12);
        }
    }
}
