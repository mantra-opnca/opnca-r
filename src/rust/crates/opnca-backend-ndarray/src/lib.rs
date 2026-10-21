//! The Phase 1 CPU tensor backend: `f64` dense `[profile, time]` arrays via `ndarray`
//! (spec §11.7's Phase 1 recommendation).
//!
//! Every primitive here is one call across the whole batch. Where a primitive has an
//! unavoidable sequential dependency along time (`previous_valid_index`,
//! `reverse_cumsum_time`), the loop is bounded by the number of time positions and
//! operates on the entire profile axis at each step via `ndarray::Zip` — not a loop
//! over profiles (spec §10.1).

pub mod error;
pub mod layout;
pub mod memory;
pub mod numerics;

use error::NdarrayBackendError;
use ndarray::{Array1, Array2, Axis, Zip};
use numerics::{linear_moment, stable_phi1_phi2};
use opnca_backend_api::{
    ExposureMetricsTensorSet, ExposureOutputs, ExposureTensorSet, FusedNcaKernels,
    TensorNcaBackend, TerminalSelectionTensorSet, TerminalStatistics,
};
use opnca_policy::{AumcLinearRule, CompatibilityMode, IntegrationMethod, IntegrationPolicy};

/// The Phase 1 CPU backend. Stateless: all state lives in the tensors passed to each
/// call.
#[derive(Debug, Default, Clone, Copy)]
pub struct NdarrayBackend;

/// Sentinel written into an [`TensorNcaBackend::IndexTensor`] position with no valid
/// referent (spec §5.1's `J^-` sentinel).
pub const NO_INDEX: i64 = -1;

impl TensorNcaBackend for NdarrayBackend {
    type FloatTensor = Array2<f64>;
    type BoolTensor = Array2<bool>;
    type IndexTensor = Array2<i64>;
    type Error = NdarrayBackendError;

    fn broadcast_over_time(
        &self,
        per_profile: &Self::FloatTensor,
        time_len: usize,
    ) -> Result<Self::FloatTensor, Self::Error> {
        let (n, t) = per_profile.dim();
        if t != 1 {
            return Err(NdarrayBackendError::NotBroadcastable((n, t)));
        }
        per_profile
            .broadcast((n, time_len))
            .map(|view| view.to_owned())
            .ok_or(NdarrayBackendError::NotBroadcastable((n, t)))
    }

    fn diff_time(&self, values: &Self::FloatTensor) -> Result<Self::FloatTensor, Self::Error> {
        let (_, t) = values.dim();
        if t < 2 {
            return Err(NdarrayBackendError::TimeAxisTooShort { min: 2, actual: t });
        }
        let left = values.slice(ndarray::s![.., ..t - 1]);
        let right = values.slice(ndarray::s![.., 1..]);
        Ok((&right - &left).to_owned())
    }

    fn cumsum_time(&self, values: &Self::FloatTensor) -> Result<Self::FloatTensor, Self::Error> {
        let mut out = values.clone();
        out.accumulate_axis_inplace(Axis(1), |&prev, curr| *curr += prev);
        Ok(out)
    }

    fn reverse_cumsum_time(
        &self,
        values: &Self::FloatTensor,
    ) -> Result<Self::FloatTensor, Self::Error> {
        let mut out = values.clone();
        out.invert_axis(Axis(1));
        out.accumulate_axis_inplace(Axis(1), |&prev, curr| *curr += prev);
        out.invert_axis(Axis(1));
        Ok(out)
    }

    fn previous_valid_index(
        &self,
        mask: &Self::BoolTensor,
    ) -> Result<Self::IndexTensor, Self::Error> {
        let (n, t) = mask.dim();
        let mut out = Array2::<i64>::from_elem((n, t), NO_INDEX);
        let mut running = Array1::<i64>::from_elem(n, NO_INDEX);
        for j in 0..t {
            out.column_mut(j).assign(&running);
            let mask_col = mask.column(j);
            Zip::from(&mut running).and(&mask_col).for_each(|r, &m| {
                if m {
                    *r = j as i64;
                }
            });
        }
        Ok(out)
    }

    fn gather_time(
        &self,
        values: &Self::FloatTensor,
        index: &Self::IndexTensor,
    ) -> Result<Self::FloatTensor, Self::Error> {
        let (n, t_values) = values.dim();
        let (n_index, t_out) = index.dim();
        if n != n_index {
            return Err(NdarrayBackendError::ProfileCountMismatch(n, n_index));
        }
        let mut out = Array2::<f64>::from_elem((n, t_out), f64::NAN);
        Zip::indexed(&mut out)
            .and(index)
            .for_each(|(p, _j), o, &idx| {
                if idx >= 0 && (idx as usize) < t_values {
                    *o = values[[p, idx as usize]];
                }
            });
        Ok(out)
    }

    fn masked_sum_time(
        &self,
        values: &Self::FloatTensor,
        mask: &Self::BoolTensor,
    ) -> Result<Self::FloatTensor, Self::Error> {
        check_same_shape(values, mask)?;
        let masked = Zip::from(values)
            .and(mask)
            .map_collect(|&v, &m| if m { v } else { 0.0 });
        let summed = masked.sum_axis(Axis(1));
        Ok(summed.insert_axis(Axis(1)))
    }

    fn masked_argmax_time(
        &self,
        values: &Self::FloatTensor,
        mask: &Self::BoolTensor,
    ) -> Result<Self::IndexTensor, Self::Error> {
        check_same_shape(values, mask)?;
        let (n, t) = values.dim();
        let mut best_val = Array1::<f64>::from_elem(n, f64::NEG_INFINITY);
        let mut best_idx = Array1::<i64>::from_elem(n, NO_INDEX);
        for j in 0..t {
            let value_col = values.column(j);
            let mask_col = mask.column(j);
            Zip::from(&mut best_val)
                .and(&mut best_idx)
                .and(&value_col)
                .and(&mask_col)
                .for_each(|bv, bi, &v, &m| {
                    if m && (*bi == NO_INDEX || v > *bv) {
                        *bv = v;
                        *bi = j as i64;
                    }
                });
        }
        Ok(best_idx.insert_axis(Axis(1)))
    }

    fn select(
        &self,
        mask: &Self::BoolTensor,
        when_true: &Self::FloatTensor,
        when_false: &Self::FloatTensor,
    ) -> Result<Self::FloatTensor, Self::Error> {
        check_same_shape(when_true, mask)?;
        check_same_shape(when_false, mask)?;
        Ok(Zip::from(mask)
            .and(when_true)
            .and(when_false)
            .map_collect(|&m, &t, &f| if m { t } else { f }))
    }

    fn searchsorted_right_time(
        &self,
        values: &Self::FloatTensor,
        query: &Self::FloatTensor,
    ) -> Result<Self::IndexTensor, Self::Error> {
        let (n, t) = values.dim();
        let (n_query, k) = query.dim();
        if n != n_query {
            return Err(NdarrayBackendError::ProfileCountMismatch(n, n_query));
        }
        let mut out = Array2::<i64>::from_elem((n, k), NO_INDEX);
        for kk in 0..k {
            let query_col = query.column(kk);
            let mut count = Array1::<i64>::zeros(n);
            for tt in 0..t {
                let value_col = values.column(tt);
                Zip::from(&mut count)
                    .and(&value_col)
                    .and(&query_col)
                    .for_each(|c, &v, &q| {
                        if v <= q {
                            *c += 1;
                        }
                    });
            }
            Zip::from(out.column_mut(kk))
                .and(&count)
                .for_each(|o, &c| *o = c - 1);
        }
        Ok(out)
    }
}

/// Phase 3's fused exposure kernel (spec §5.1-§5.5, §11.4). One pass over the
/// previous-valid bridging structure produces the per-segment linear-or-log exposure
/// and moment tensors together, rather than composing the same computation from
/// several separately-materialized `opnca-tensor-engine`-level primitive calls as
/// Phase 2's simple metrics did.
impl FusedNcaKernels for NdarrayBackend {
    /// Packs the batch into the blocked layout (`[N/8, T, 8]`), runs
    /// [`layout::exposure_metrics_blocked_aosoa`], and returns the results in profile order.
    fn exposure_metrics_blocked(
        &self,
        time: &Self::FloatTensor,
        conc: &Self::FloatTensor,
        usable: &Self::BoolTensor,
        barrier: &Self::BoolTensor,
        aumc_linear_rule: AumcLinearRule,
    ) -> Result<ExposureMetricsTensorSet<Self>, Self::Error> {
        check_same_shape(time, usable)?;
        check_same_shape(conc, usable)?;
        if barrier.dim() != usable.dim() {
            return Err(NdarrayBackendError::ShapeMismatch {
                expected: usable.dim(),
                got: barrier.dim(),
            });
        }
        let (time_b, n) = layout::to_blocked_aosoa::<8>(time);
        let (conc_b, _) = layout::to_blocked_aosoa::<8>(conc);
        let (usable_b, _) = layout::to_blocked_aosoa_bool::<8>(usable);
        let (barrier_b, _) = layout::to_blocked_aosoa_bool::<8>(barrier);
        layout::exposure_metrics_blocked_aosoa::<8>(
            &time_b,
            &conc_b,
            &usable_b,
            &barrier_b,
            n,
            aumc_linear_rule,
        )
    }

    #[inline]
    fn exposure_metrics(
        &self,
        time: &Self::FloatTensor,
        conc: &Self::FloatTensor,
        usable: &Self::BoolTensor,
        barrier: &Self::BoolTensor,
        aumc_linear_rule: AumcLinearRule,
    ) -> Result<ExposureMetricsTensorSet<Self>, Self::Error> {
        check_same_shape(time, usable)?;
        check_same_shape(conc, usable)?;
        if barrier.dim() != usable.dim() {
            return Err(NdarrayBackendError::ShapeMismatch {
                expected: usable.dim(),
                got: barrier.dim(),
            });
        }

        let (n_profiles, n_time) = conc.dim();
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

        // One backend dispatch over the whole batch, blocked across profiles so time
        // remains the recurrence axis and no profile is dispatched as the scientific
        // execution unit. Eight profile lanes keep independent predecessor/reduction
        // state in a small fixed working set; the final partial block handles tails.
        // This is portable blocked scalar code first (issue #14); compiler SIMD can be
        // inspected separately before claiming vector instructions.
        const PROFILE_LANES: usize = 8;
        for profile_base in (0..n_profiles).step_by(PROFILE_LANES) {
            let active_lanes = (n_profiles - profile_base).min(PROFILE_LANES);
            let mut previous_time = [0.0; PROFILE_LANES];
            let mut previous_conc = [0.0; PROFILE_LANES];
            let mut has_previous = [false; PROFILE_LANES];
            let mut local_cmax = [f64::NAN; PROFILE_LANES];
            let mut local_tmax = [f64::NAN; PROFILE_LANES];
            let mut local_cmin = [f64::NAN; PROFILE_LANES];
            let mut local_tmin = [f64::NAN; PROFILE_LANES];
            let mut local_clast = [f64::NAN; PROFILE_LANES];
            let mut local_tlast = [f64::NAN; PROFILE_LANES];
            let mut local_auc_linear = [0.0; PROFILE_LANES];
            let mut local_aumc_linear = [0.0; PROFILE_LANES];
            let mut local_auc_hybrid = [0.0; PROFILE_LANES];
            let mut local_aumc_hybrid = [0.0; PROFILE_LANES];
            let mut local_auc_log = [0.0; PROFILE_LANES];
            let mut local_aumc_log = [0.0; PROFILE_LANES];
            let mut has_segment = [false; PROFILE_LANES];

            for sample in 0..n_time {
                for lane in 0..active_lanes {
                    let profile = profile_base + lane;
                    if !usable[[profile, sample]] {
                        if barrier[[profile, sample]] {
                            has_previous[lane] = false;
                        }
                        continue;
                    }

                    let current_time = time[[profile, sample]];
                    let current_conc = conc[[profile, sample]];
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

                        // Pure log-down: any positive, unequal pair is log-integrated,
                        // rising segments included.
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
                let profile = profile_base + lane;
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

    fn integrate_segments(
        &self,
        time: &Self::FloatTensor,
        conc: &Self::FloatTensor,
        usable: &Self::BoolTensor,
        barrier: &Self::BoolTensor,
        policy: &IntegrationPolicy,
        requested: ExposureOutputs,
    ) -> Result<ExposureTensorSet<Self>, Self::Error> {
        check_same_shape(time, usable)?;
        check_same_shape(conc, usable)?;
        if barrier.dim() != usable.dim() {
            return Err(NdarrayBackendError::ShapeMismatch {
                expected: usable.dim(),
                got: barrier.dim(),
            });
        }

        let previous_valid = self.previous_valid_index(usable)?;
        let prev_time = self.gather_time(time, &previous_valid)?;
        let prev_conc = self.gather_time(conc, &previous_valid)?;
        let has_predecessor = previous_valid.map(|&i| i >= 0);
        let mut segment_valid = Zip::from(usable)
            .and(&has_predecessor)
            .map_collect(|&u, &p| u && p);

        // A predecessor scan deliberately compacts only the *edge relation*, not the
        // profile. Reject an edge if any intervening cell is a semantic barrier.
        // The kernel remains one whole-batch call; this bounded element traversal is
        // the backend execution unit permitted by spec §10.1.
        let (n, t) = conc.dim();
        for i in 0..n {
            for j in 0..t {
                if !segment_valid[[i, j]] {
                    continue;
                }
                let previous = previous_valid[[i, j]] as usize;
                if ((previous + 1)..j).any(|k| barrier[[i, k]]) {
                    segment_valid[[i, j]] = false;
                }
            }
        }

        let mut segment_exposure = Array2::<f64>::zeros((n, t));
        let mut segment_moment = Array2::<f64>::zeros((n, t));
        // Direct double-indexed loop rather than a single `Zip` chain: this kernel
        // needs seven arrays in lockstep (two outputs, five inputs), past `ndarray`'s
        // `Zip::and` tuple arity. Still a per-element transform bounded by `(n, t)`,
        // the same shape as `gather_time`'s own indexed loop above — not a per-profile
        // production loop.
        for i in 0..n {
            for j in 0..t {
                if !segment_valid[[i, j]] {
                    continue;
                }
                let a_plus = time[[i, j]];
                let a_minus = prev_time[[i, j]];
                let c_plus = conc[[i, j]];
                let c_minus = prev_conc[[i, j]];
                let h = a_plus - a_minus;
                // Log-integration domain and branch-selection rule (spec §5.4): always
                // active for `LogDown` wherever the domain supports it in either
                // direction; restricted to strictly declining segments for
                // `LinearUpLogDown`'s explicit `B^log` mask. `LogDown` alone isn't
                // separately formularized in spec §5.4 (only the linear-up/log-down
                // branch mask is) — treating it as "log wherever valid, linear as a
                // formal fallback for degenerate segments" is this implementation's own
                // documented scope decision, not a spec transcription.
                let use_log = match policy.method {
                    IntegrationMethod::Linear => false,
                    IntegrationMethod::LogDown => {
                        c_minus > 0.0 && c_plus > 0.0 && c_minus != c_plus
                    }
                    IntegrationMethod::LinearUpLogDown => {
                        c_minus > 0.0 && c_plus > 0.0 && c_plus < c_minus
                    }
                };
                let (e, m) = if use_log {
                    let q = c_minus.ln() - c_plus.ln();
                    let (phi1, phi2) = stable_phi1_phi2(q);
                    let e = h * c_minus * phi1;
                    let m = a_minus * e + h * h * c_minus * phi2;
                    (e, m)
                } else {
                    let e = h * (c_minus + c_plus) / 2.0;
                    let m =
                        linear_moment(policy.aumc_linear_rule, a_minus, a_plus, c_minus, c_plus);
                    (e, m)
                };
                segment_exposure[[i, j]] = e;
                segment_moment[[i, j]] = m;
            }
        }

        let has_segment: Vec<bool> = (0..n)
            .map(|i| segment_valid.row(i).iter().any(|&valid| valid))
            .collect();
        let auc_last = if requested.auc {
            let mut reduced = self.masked_sum_time(&segment_exposure, &segment_valid)?;
            for i in 0..n {
                if !has_segment[i] {
                    reduced[[i, 0]] = f64::NAN;
                }
            }
            Some(reduced)
        } else {
            None
        };
        let aumc_last = if requested.aumc {
            let mut reduced = self.masked_sum_time(&segment_moment, &segment_valid)?;
            for i in 0..n {
                if !has_segment[i] {
                    reduced[[i, 0]] = f64::NAN;
                }
            }
            Some(reduced)
        } else {
            None
        };
        let cumulative_auc = if requested.cumulative {
            Some(self.cumsum_time(&segment_exposure)?)
        } else {
            None
        };

        Ok(ExposureTensorSet {
            segment_valid,
            segment_exposure,
            auc_last,
            aumc_last,
            cumulative_auc,
        })
    }

    fn reverse_terminal_statistics(
        &self,
        time: &Self::FloatTensor,
        log_conc: &Self::FloatTensor,
        eligible: &Self::BoolTensor,
    ) -> Result<TerminalStatistics<Self>, Self::Error> {
        check_same_shape(time, eligible)?;
        check_same_shape(log_conc, eligible)?;

        let (n_profiles, t) = time.dim();
        let mut n = Array2::<f64>::zeros((n_profiles, t));
        let mut mean_t = Array2::<f64>::zeros((n_profiles, t));
        let mut mean_y = Array2::<f64>::zeros((n_profiles, t));
        let mut m_tt = Array2::<f64>::zeros((n_profiles, t));
        let mut m_ty = Array2::<f64>::zeros((n_profiles, t));
        let mut m_yy = Array2::<f64>::zeros((n_profiles, t));

        let mut run_n = Array1::<f64>::zeros(n_profiles);
        let mut run_mean_t = Array1::<f64>::zeros(n_profiles);
        let mut run_mean_y = Array1::<f64>::zeros(n_profiles);
        let mut run_m_tt = Array1::<f64>::zeros(n_profiles);
        let mut run_m_ty = Array1::<f64>::zeros(n_profiles);
        let mut run_m_yy = Array1::<f64>::zeros(n_profiles);

        // One backward pass, all six running centered-moment accumulators updated
        // together (spec §7.2, §11.4). Each eligible point is folded in via the
        // single-observation case of the associative-operators doc's §14 pairwise
        // merge (Welford/Chan/Pébay online update) rather than raw uncentered sums —
        // avoids `S_xx - S_x^2/n`-style cancellation on the log-concentration axis,
        // which (unlike time, spec §7.3) has no existing centering safeguard. Direct
        // double-indexed loop rather than `Zip` for the same reason as
        // `integrate_segments` above — six running accumulators plus three per-column
        // inputs is past `ndarray`'s `Zip::and` chain arity; still bounded by
        // `(n, t)`, not a per-profile production loop.
        for j in (0..t).rev() {
            for i in 0..n_profiles {
                if eligible[[i, j]] {
                    let x = time[[i, j]];
                    let y = log_conc[[i, j]];
                    let new_n = run_n[i] + 1.0;
                    let delta_t = x - run_mean_t[i];
                    run_mean_t[i] += delta_t / new_n;
                    let delta_y = y - run_mean_y[i];
                    run_mean_y[i] += delta_y / new_n;
                    run_m_tt[i] += delta_t * (x - run_mean_t[i]);
                    run_m_ty[i] += delta_t * (y - run_mean_y[i]);
                    run_m_yy[i] += delta_y * (y - run_mean_y[i]);
                    run_n[i] = new_n;
                }
                n[[i, j]] = run_n[i];
                mean_t[[i, j]] = run_mean_t[i];
                mean_y[[i, j]] = run_mean_y[i];
                m_tt[[i, j]] = run_m_tt[i];
                m_ty[[i, j]] = run_m_ty[i];
                m_yy[[i, j]] = run_m_yy[i];
            }
        }

        Ok(TerminalStatistics {
            n,
            mean_t,
            mean_y,
            m_tt,
            m_ty,
            m_yy,
        })
    }

    fn select_terminal_candidate(
        &self,
        time: &Self::FloatTensor,
        conc: &Self::FloatTensor,
        eligible: &Self::BoolTensor,
        auc_last: &Self::FloatTensor,
        clast: &Self::FloatTensor,
        tlast: &Self::FloatTensor,
        policy: &opnca_policy::TerminalSelectionPolicy,
    ) -> Result<TerminalSelectionTensorSet<Self>, Self::Error> {
        check_same_shape(time, eligible)?;
        if conc.dim() != time.dim() {
            return Err(NdarrayBackendError::ShapeMismatch {
                expected: time.dim(),
                got: conc.dim(),
            });
        }
        let (n_profiles, t) = time.dim();
        for values in [auc_last, clast, tlast] {
            if values.dim() != (n_profiles, 1) {
                return Err(NdarrayBackendError::NotBroadcastable(values.dim()));
            }
        }

        // Stage 1: retain only one centering anchor per profile. The caller has
        // already formed the policy-specific eligibility/Tmax mask.
        let mut anchors = Array1::<f64>::from_elem(n_profiles, f64::NAN);
        for j in 0..t {
            for i in 0..n_profiles {
                if eligible[[i, j]] {
                    anchors[i] = time[[i, j]];
                }
            }
        }

        // Stage 2: scan every suffix but retain only the best adjusted R² admitted by
        // the base candidate filters. PKNCA deliberately applies the sign rule after
        // this stage; SignFirst applies it here (spec §7.4).
        let mut running = vec![CenteredTerminalState::default(); n_profiles];
        let mut best_adjusted_r2 = Array1::<f64>::from_elem(n_profiles, f64::NEG_INFINITY);
        let mut has_best = Array1::<bool>::from_elem(n_profiles, false);
        for j in (0..t).rev() {
            for i in 0..n_profiles {
                if !eligible[[i, j]] {
                    continue;
                }
                running[i].push(time[[i, j]] - anchors[i], conc[[i, j]].ln());
                let Some(score) = terminal_candidate_score(
                    running[i],
                    time[[i, j]],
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

        // Stage 3: recompute the centered states, now retaining only the winner under
        // the exact near-best/sign rule and lexicographic n/R²/earliest-start order.
        running.fill(CenteredTerminalState::default());
        let mut selected_state = vec![CenteredTerminalState::default(); n_profiles];
        let mut selected_adjusted_r2 = Array1::<f64>::from_elem(n_profiles, f64::NEG_INFINITY);
        let mut selected_index = Array1::<i64>::from_elem(n_profiles, NO_INDEX);
        for j in (0..t).rev() {
            for i in 0..n_profiles {
                if !eligible[[i, j]] {
                    continue;
                }
                running[i].push(time[[i, j]] - anchors[i], conc[[i, j]].ln());
                let Some(score) = terminal_candidate_score(
                    running[i],
                    time[[i, j]],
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
        let anchor = Array2::from_shape_fn((n_profiles, 1), |(i, _)| {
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

        Ok(TerminalSelectionTensorSet {
            start_index: selected_index.insert_axis(Axis(1)),
            anchor,
            n,
            mean_t,
            mean_y,
            m_tt,
            m_ty,
            m_yy,
        })
    }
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

#[allow(clippy::too_many_arguments)]
fn terminal_candidate_score(
    state: CenteredTerminalState,
    start_time: f64,
    auc_last: f64,
    clast: f64,
    tlast: f64,
    policy: &opnca_policy::TerminalSelectionPolicy,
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

fn check_same_shape(values: &Array2<f64>, mask: &Array2<bool>) -> Result<(), NdarrayBackendError> {
    if values.dim() != mask.dim() {
        return Err(NdarrayBackendError::ShapeMismatch {
            expected: values.dim(),
            got: mask.dim(),
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;
    use opnca_policy::{TerminalEstimator, TerminalSelectionPolicy};

    fn terminal_policy(compatibility: CompatibilityMode) -> TerminalSelectionPolicy {
        TerminalSelectionPolicy {
            min_points: 3,
            adjusted_r2_tolerance: 1e-4,
            exclude_tmax: false,
            require_positive_lambda: true,
            min_adjusted_r2: None,
            min_half_life_span: None,
            max_auc_extrapolated_pct: None,
            estimator: TerminalEstimator::Ols,
            compatibility,
        }
    }

    #[test]
    fn diff_time_computes_forward_intervals() {
        let backend = NdarrayBackend;
        let time = array![[0.0, 1.0, 3.0, 6.0], [0.0, 2.0, 4.0, 8.0]];
        let diffs = backend.diff_time(&time).unwrap();
        assert_eq!(diffs, array![[1.0, 2.0, 3.0], [2.0, 2.0, 4.0]]);
    }

    #[test]
    fn staged_terminal_selection_preserves_compatibility_rule_ordering() {
        // The trailing four points form a perfect rising line, while the complete
        // suffix still decays. PKNCA's best-R²-first rule therefore finds no decaying
        // near-best candidate; SignFirst first removes the rising suffix and selects
        // a decaying candidate. This adversarial frontier catches accidental swapping
        // of the two policy stages during the memory-light rescan.
        let time = array![[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0]];
        let log_conc: Array2<f64> = array![[10.0, 8.0, 6.0, 0.0, 1.0, 2.0, 3.0]];
        let conc = log_conc.map(|value| value.exp());
        let eligible = Array2::from_elem(time.dim(), true);
        let auc_last = array![[100.0]];
        let clast = array![[conc[[0, 6]]]];
        let tlast = array![[6.0]];

        let pknca = NdarrayBackend
            .select_terminal_candidate(
                &time,
                &conc,
                &eligible,
                &auc_last,
                &clast,
                &tlast,
                &terminal_policy(CompatibilityMode::Pknca),
            )
            .unwrap();
        let sign_first = NdarrayBackend
            .select_terminal_candidate(
                &time,
                &conc,
                &eligible,
                &auc_last,
                &clast,
                &tlast,
                &terminal_policy(CompatibilityMode::SignFirst),
            )
            .unwrap();

        assert_eq!(pknca.start_index[[0, 0]], NO_INDEX);
        assert!(sign_first.start_index[[0, 0]] >= 0);
        assert!(sign_first.m_ty[[0, 0]] / sign_first.m_tt[[0, 0]] < 0.0);
    }

    #[test]
    fn diff_time_rejects_single_column() {
        let backend = NdarrayBackend;
        let time = array![[0.0], [0.0]];
        assert_eq!(
            backend.diff_time(&time),
            Err(NdarrayBackendError::TimeAxisTooShort { min: 2, actual: 1 })
        );
    }

    #[test]
    fn cumsum_and_reverse_cumsum_are_consistent() {
        let backend = NdarrayBackend;
        let values = array![[1.0, 2.0, 3.0, 4.0]];
        let forward = backend.cumsum_time(&values).unwrap();
        assert_eq!(forward, array![[1.0, 3.0, 6.0, 10.0]]);
        let reverse = backend.reverse_cumsum_time(&values).unwrap();
        assert_eq!(reverse, array![[10.0, 9.0, 7.0, 4.0]]);
        // Reverse-cumsum at position 0 always equals the row total.
        assert_eq!(reverse[[0, 0]], forward[[0, 3]]);
    }

    #[test]
    fn previous_valid_index_is_exclusive_and_sentineled() {
        let backend = NdarrayBackend;
        // profile 0: valid at t=0,2; profile 1: never valid.
        let mask = array![[true, false, true, false], [false, false, false, false]];
        let prev = backend.previous_valid_index(&mask).unwrap();
        // t=0: no predecessor. t=1: nearest earlier valid is t=0. t=2: still t=0 (t=2
        // is valid *at* t=2, which doesn't change its own strictly-earlier
        // predecessor). t=3: nearest earlier valid is t=2.
        assert_eq!(
            prev,
            array![
                [NO_INDEX, 0, 0, 2],
                [NO_INDEX, NO_INDEX, NO_INDEX, NO_INDEX]
            ]
        );
    }

    #[test]
    fn gather_time_follows_previous_valid_index_and_nans_sentinel() {
        let backend = NdarrayBackend;
        let conc = array![[10.0, 20.0, 30.0, 40.0]];
        let mask = array![[true, false, true, false]];
        let prev = backend.previous_valid_index(&mask).unwrap();
        let gathered = backend.gather_time(&conc, &prev).unwrap();
        assert!(gathered[[0, 0]].is_nan());
        assert_eq!(gathered[[0, 1]], 10.0);
        assert_eq!(gathered[[0, 2]], 10.0);
        assert_eq!(gathered[[0, 3]], 30.0);
    }

    #[test]
    fn masked_sum_time_ignores_masked_out_positions() {
        let backend = NdarrayBackend;
        let values = array![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]];
        let mask = array![[true, false, true], [true, true, true]];
        let sums = backend.masked_sum_time(&values, &mask).unwrap();
        assert_eq!(sums, array![[4.0], [15.0]]);
    }

    #[test]
    fn masked_argmax_time_breaks_ties_toward_earliest_index() {
        let backend = NdarrayBackend;
        let values = array![[1.0, 5.0, 5.0, 2.0]];
        let mask = array![[true, true, true, true]];
        let idx = backend.masked_argmax_time(&values, &mask).unwrap();
        assert_eq!(idx, array![[1]]);
    }

    #[test]
    fn masked_argmax_time_returns_sentinel_when_nothing_eligible() {
        let backend = NdarrayBackend;
        let values = array![[1.0, 2.0]];
        let mask = array![[false, false]];
        let idx = backend.masked_argmax_time(&values, &mask).unwrap();
        assert_eq!(idx, array![[NO_INDEX]]);
    }

    #[test]
    fn select_chooses_branch_per_element() {
        let backend = NdarrayBackend;
        let mask = array![[true, false], [false, true]];
        let a = array![[1.0, 2.0], [3.0, 4.0]];
        let b = array![[10.0, 20.0], [30.0, 40.0]];
        let out = backend.select(&mask, &a, &b).unwrap();
        assert_eq!(out, array![[1.0, 20.0], [30.0, 4.0]]);
    }

    #[test]
    fn broadcast_over_time_repeats_per_profile_scalar() {
        let backend = NdarrayBackend;
        let anchor = array![[5.0], [7.0]];
        let broadcast = backend.broadcast_over_time(&anchor, 3).unwrap();
        assert_eq!(broadcast, array![[5.0, 5.0, 5.0], [7.0, 7.0, 7.0]]);
    }

    #[test]
    fn broadcast_over_time_rejects_non_scalar_input() {
        let backend = NdarrayBackend;
        let not_scalar = array![[1.0, 2.0], [3.0, 4.0]];
        assert_eq!(
            backend.broadcast_over_time(&not_scalar, 5),
            Err(NdarrayBackendError::NotBroadcastable((2, 2)))
        );
    }

    #[test]
    fn searchsorted_right_time_finds_last_position_at_or_below_query() {
        let backend = NdarrayBackend;
        let time = array![[0.0, 1.0, 2.0, 3.0]];
        let query = array![[-1.0, 0.0, 1.5, 3.0, 10.0]];
        let idx = backend.searchsorted_right_time(&time, &query).unwrap();
        assert_eq!(idx, array![[NO_INDEX, 0, 1, 3, 3]]);
    }

    #[test]
    fn integrate_segments_computes_linear_auc_and_aumc_on_constant_concentration() {
        let backend = NdarrayBackend;
        let time = array![[0.0, 1.0, 2.0, 3.0]];
        let conc = array![[5.0, 5.0, 5.0, 5.0]];
        let usable = array![[true, true, true, true]];
        let barrier = array![[false, false, false, false]];
        let policy = IntegrationPolicy {
            method: IntegrationMethod::Linear,
            bridge_missing: true,
            actual_time_required: true,
            aumc_linear_rule: opnca_policy::AumcLinearRule::default(),
            iv_bolus_c0: opnca_policy::IvBolusC0Policy::default(),
        };
        let out = backend
            .integrate_segments(
                &time,
                &conc,
                &usable,
                &barrier,
                &policy,
                ExposureOutputs {
                    auc: true,
                    aumc: true,
                    cumulative: true,
                },
            )
            .unwrap();
        // Constant concentration over [0,3]: AUC = 5*3 = 15, AUMC = integral of 5t dt
        // from 0 to 3 = 5*3^2/2 = 22.5.
        assert!((out.auc_last.unwrap()[[0, 0]] - 15.0).abs() < 1e-9);
        assert!((out.aumc_last.unwrap()[[0, 0]] - 22.5).abs() < 1e-9);
        let cumulative = out.cumulative_auc.unwrap();
        assert!((cumulative[[0, 3]] - 15.0).abs() < 1e-9);
    }

    #[test]
    fn integrate_segments_log_down_recovers_exact_monoexponential_auc() {
        let backend = NdarrayBackend;
        let lambda = 0.25_f64;
        let c0 = 100.0_f64;
        let time = array![[0.0, 1.0, 2.0, 3.0]];
        let conc = time.mapv(|t| c0 * (-lambda * t).exp());
        let usable = array![[true, true, true, true]];
        let barrier = array![[false, false, false, false]];
        let policy = IntegrationPolicy {
            method: IntegrationMethod::LogDown,
            bridge_missing: true,
            actual_time_required: true,
            aumc_linear_rule: opnca_policy::AumcLinearRule::default(),
            iv_bolus_c0: opnca_policy::IvBolusC0Policy::default(),
        };
        let out = backend
            .integrate_segments(
                &time,
                &conc,
                &usable,
                &barrier,
                &policy,
                ExposureOutputs {
                    auc: true,
                    aumc: false,
                    cumulative: false,
                },
            )
            .unwrap();
        // Exact AUC of a pure monoexponential decline: (C0 - C_last) / lambda.
        let c_last = conc[[0, 3]];
        let expected = (c0 - c_last) / lambda;
        assert!((out.auc_last.unwrap()[[0, 0]] - expected).abs() < 1e-9);
    }

    #[test]
    fn reverse_terminal_statistics_accumulates_suffix_sums_backward() {
        let backend = NdarrayBackend;
        let time = array![[0.0, 1.0, 2.0, 3.0]];
        let log_conc = array![[1.0, 2.0, 3.0, 4.0]];
        let eligible = array![[true, true, true, true]];
        let stats = backend
            .reverse_terminal_statistics(&time, &log_conc, &eligible)
            .unwrap();

        // j=0: the full-batch suffix (all four points). Expected centered moments
        // hand-computed from the raw values: mean_t=1.5, mean_y=2.5,
        // M_tt=sum((x-1.5)^2)=5.0, M_ty=sum((x-1.5)(y-2.5))=5.0,
        // M_yy=sum((y-2.5)^2)=5.0.
        assert_eq!(stats.n[[0, 0]], 4.0);
        assert_eq!(stats.mean_t[[0, 0]], 1.5);
        assert_eq!(stats.mean_y[[0, 0]], 2.5);
        assert!((stats.m_tt[[0, 0]] - 5.0).abs() < 1e-12);
        assert!((stats.m_ty[[0, 0]] - 5.0).abs() < 1e-12);
        assert!((stats.m_yy[[0, 0]] - 5.0).abs() < 1e-12);

        // j=3: just the last point — a single-observation state has zero centered
        // moments by definition (spec §14, "for a single observation ... M_tt=M_ty=
        // M_yy=0").
        assert_eq!(stats.n[[0, 3]], 1.0);
        assert_eq!(stats.mean_t[[0, 3]], 3.0);
        assert_eq!(stats.mean_y[[0, 3]], 4.0);
        assert_eq!(stats.m_tt[[0, 3]], 0.0);
        assert_eq!(stats.m_ty[[0, 3]], 0.0);
        assert_eq!(stats.m_yy[[0, 3]], 0.0);
    }

    #[test]
    fn reverse_terminal_statistics_skips_ineligible_positions() {
        let backend = NdarrayBackend;
        let time = array![[0.0, 1.0, 2.0]];
        let log_conc = array![[1.0, 2.0, 3.0]];
        let eligible = array![[true, false, true]];
        let stats = backend
            .reverse_terminal_statistics(&time, &log_conc, &eligible)
            .unwrap();

        // Position 1 is ineligible: its own count/state equal position 2's (unchanged
        // by the skipped position), and position 0 additionally picks up its own
        // contribution (time=0, log_conc=1) on top of that, merged with position 2's
        // (time=2, log_conc=3): mean_t=1.0, mean_y=2.0, M_tt=2.0, M_ty=2.0, M_yy=2.0.
        assert_eq!(stats.n[[0, 2]], 1.0);
        assert_eq!(stats.n[[0, 1]], 1.0);
        assert_eq!(stats.n[[0, 0]], 2.0);
        assert_eq!(stats.mean_t[[0, 1]], 2.0);
        assert_eq!(stats.mean_y[[0, 1]], 3.0);
        assert_eq!(stats.mean_t[[0, 0]], 1.0);
        assert_eq!(stats.mean_y[[0, 0]], 2.0);
        assert!((stats.m_tt[[0, 0]] - 2.0).abs() < 1e-12);
        assert!((stats.m_ty[[0, 0]] - 2.0).abs() < 1e-12);
        assert!((stats.m_yy[[0, 0]] - 2.0).abs() < 1e-12);
    }

    /// Layout test (Phase 1 deliverable, spec §3.4: "The time dimension should
    /// generally have unit stride for scan-heavy CPU execution"). `ndarray`'s default
    /// row-major layout already puts the trailing axis (time) at unit stride; this
    /// pins that assumption so a future layout change can't silently regress it.
    #[test]
    fn time_axis_has_unit_stride_in_default_layout() {
        let values = Array2::<f64>::zeros((4, 96));
        assert_eq!(values.strides()[1], 1, "time axis must be unit-stride");
        assert!(values.is_standard_layout());

        let backend = NdarrayBackend;
        let scanned = backend.cumsum_time(&values).unwrap();
        assert_eq!(scanned.strides()[1], 1, "scan output must stay unit-stride");
    }
}
