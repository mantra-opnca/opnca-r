//! Pure geometric feature extraction on continuous concentration-time curves.
//!
//! Characterizes extrema, curvature breaks, log-slope transitions, absorption lags,
//! zero-order plateaus, and secondary rebound humps without requiring or fitting
//! explicit compartmental structural ODE models.

#![allow(clippy::needless_range_loop)]

use serde::{Deserialize, Serialize};

use super::srvf::ElasticCurve;

/// Classification of a sample point's placement relative to the nearest peak.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PeakSamplePlacement {
    /// Sample lies on the rising edge of the peak (dC/dt > 0).
    Upswing,
    /// Sample coincides with the peak vertex (|t - t*| <= dt_tol).
    PeakVertex,
    /// Sample lies on the descending elimination edge (dC/dt < 0).
    Downswing,
    /// Sample is in pre-dose / baseline lag phase before absorption takeoff.
    BaselineLag,
}

/// Geometric characterization of a local extremum (peak or nadir).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExtremumFeature {
    pub time: f64,
    pub concentration: f64,
    /// Local second derivative d²C/dt² at the extremum.
    pub second_derivative: f64,
    /// Dimensionless peak curvature kappa = |d²C/dt²| / C(t*).
    pub dimensionless_curvature: f64,
    /// True if this is a sharp cusp (high curvature, e.g. kappa >= 1.2).
    pub is_sharp_cusp: bool,
    /// True if this is a broad, smooth plateau (low curvature, e.g. kappa < 0.3).
    pub is_smooth_plateau: bool,
}

/// Log-slope inflection point characterizing non-linear / TMDD clearance breaks.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LogSlopeInflection {
    pub time: f64,
    pub concentration: f64,
    /// Log-slope d(ln C)/dt before inflection.
    pub pre_inflection_slope: f64,
    /// Log-slope d(ln C)/dt after inflection.
    pub post_inflection_slope: f64,
    /// Log-slope acceleration magnitude |d²(ln C)/dt²|.
    pub acceleration_magnitude: f64,
}

/// Geometric absorption characterization.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AbsorptionGeometry {
    /// Duration of initial absorption lag before takeoff (dC/dt > 0.05 * max_slope).
    pub lag_duration: f64,
    /// Duration of linear zero-order rising segment (|d²C/dt²| approx 0 while dC/dt > 0).
    pub linear_rise_duration: f64,
    /// Maximum absorption slope (dC/dt)_max.
    pub max_absorption_slope: f64,
    /// Sustained-release plateau duration near Cmax.
    pub plateau_duration: f64,
}

/// Secondary or tertiary rebound hump (e.g. enterohepatic recirculation / dual-depot).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReboundHumpFeature {
    pub peak_time: f64,
    pub peak_concentration: f64,
    pub preceding_nadir_time: f64,
    pub preceding_nadir_concentration: f64,
    /// Rebound elevation ratio: (peak - nadir) / peak.
    pub rebound_prominence_ratio: f64,
}

/// Comprehensive geometric morphology diagnostics for one continuous curve.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MorphologicalDiagnostics {
    pub primary_peak: ExtremumFeature,
    pub sample_placements: Vec<PeakSamplePlacement>,
    pub absorption: AbsorptionGeometry,
    pub log_inflections: Vec<LogSlopeInflection>,
    pub rebound_humps: Vec<ReboundHumpFeature>,
    pub has_sharp_cusp: bool,
    pub has_sustained_plateau: bool,
    pub has_variable_lag: bool,
    pub has_rebound_hump: bool,
    pub has_saturable_clearance_inflection: bool,
}

/// Extract complete geometric morphology diagnostics from a continuous curve and discrete sample times.
pub fn extract_morphological_features(
    curve: &ElasticCurve,
    sample_times: &[f64],
) -> MorphologicalDiagnostics {
    let n = curve.time_grid.len();
    assert!(
        n >= 4,
        "Curve must have at least 4 points for feature extraction"
    );

    let deriv = curve.derivative();

    // Compute second derivatives
    let mut second_deriv = vec![0.0; n];
    for i in 1..(n - 1) {
        let dt = (curve.time_grid[i + 1] - curve.time_grid[i - 1]).max(1e-12);
        second_deriv[i] = (deriv[i + 1] - deriv[i - 1]) / dt;
    }
    second_deriv[0] = second_deriv[1];
    second_deriv[n - 1] = second_deriv[n - 2];

    // 1. Locate primary peak (global maximum)
    let mut max_idx = 0;
    let mut max_c = curve.values[0];
    for (i, &c) in curve.values.iter().enumerate() {
        if c > max_c {
            max_c = c;
            max_idx = i;
        }
    }

    let t_max = curve.time_grid[max_idx];
    let d2_at_max = second_deriv[max_idx];
    let kappa = (d2_at_max.abs() / max_c.max(1e-6)).max(0.0);

    let is_sharp = kappa >= 0.8;
    let is_plateau = kappa < 0.25;

    let primary_peak = ExtremumFeature {
        time: t_max,
        concentration: max_c,
        second_derivative: d2_at_max,
        dimensionless_curvature: kappa,
        is_sharp_cusp: is_sharp,
        is_smooth_plateau: is_plateau,
    };

    // 2. Classify sample placements
    let mut sample_placements = Vec::with_capacity(sample_times.len());
    let dt_vertex_tol = 0.02 * (curve.time_grid[n - 1] - curve.time_grid[0]);

    for &st in sample_times {
        let d = curve.evaluate_at(st);
        let slope = {
            let srvf = curve.to_srvf();
            let q = srvf.evaluate_q_at(st);
            q * q.abs()
        };

        if (st - t_max).abs() <= dt_vertex_tol {
            sample_placements.push(PeakSamplePlacement::PeakVertex);
        } else if st < t_max {
            if d < 0.05 * max_c && slope.abs() < 0.05 * max_c {
                sample_placements.push(PeakSamplePlacement::BaselineLag);
            } else {
                sample_placements.push(PeakSamplePlacement::Upswing);
            }
        } else {
            sample_placements.push(PeakSamplePlacement::Downswing);
        }
    }

    // 3. Absorption geometry
    let mut max_abs_slope = 0.0;
    for i in 0..max_idx {
        if deriv[i] > max_abs_slope {
            max_abs_slope = deriv[i];
        }
    }

    let mut lag_duration = 0.0;
    for i in 0..max_idx {
        if deriv[i] > 0.10 * max_abs_slope || curve.values[i] > 0.05 * max_c {
            lag_duration = curve.time_grid[i] - curve.time_grid[0];
            break;
        }
    }

    // Linear rising duration
    let mut linear_rise_duration = 0.0;
    let mut curr_linear_start = None;
    for i in 0..max_idx {
        if deriv[i] > 0.3 * max_abs_slope && second_deriv[i].abs() < 0.5 * kappa * max_c {
            if curr_linear_start.is_none() {
                curr_linear_start = Some(curve.time_grid[i]);
            }
        } else if let Some(start) = curr_linear_start {
            let dur = curve.time_grid[i] - start;
            if dur > linear_rise_duration {
                linear_rise_duration = dur;
            }
            curr_linear_start = None;
        }
    }

    // Sustained plateau duration
    let mut plateau_duration = 0.0;
    let plateau_thresh = 0.90 * max_c;
    let mut plat_start = None;
    let mut plat_end = None;
    for (i, &c) in curve.values.iter().enumerate() {
        if c >= plateau_thresh {
            if plat_start.is_none() {
                plat_start = Some(curve.time_grid[i]);
            }
            plat_end = Some(curve.time_grid[i]);
        }
    }
    if let (Some(s), Some(e)) = (plat_start, plat_end) {
        plateau_duration = e - s;
    }

    let absorption = AbsorptionGeometry {
        lag_duration,
        linear_rise_duration,
        max_absorption_slope: max_abs_slope,
        plateau_duration,
    };

    // 4. Log-slope inflections (TMDD / Saturable clearance)
    let mut log_inflections = Vec::new();
    let mut log_slopes = vec![0.0; n];
    for i in max_idx..(n - 1) {
        let c0 = curve.values[i].max(1e-6);
        let c1 = curve.values[i + 1].max(1e-6);
        let dt = (curve.time_grid[i + 1] - curve.time_grid[i]).max(1e-12);
        log_slopes[i] = (c1.ln() - c0.ln()) / dt;
    }

    for i in (max_idx + 1)..(n - 2) {
        let slope_pre = log_slopes[i - 1];
        let slope_post = log_slopes[i + 1];
        let dt = (curve.time_grid[i + 1] - curve.time_grid[i - 1]).max(1e-12);
        let accel = (slope_post - slope_pre) / dt;

        // TMDD inflection: slope becomes significantly steeper (more negative)
        if slope_post < -1e-4
            && slope_pre < -1e-4
            && slope_post < 1.8 * slope_pre
            && accel.abs() > 0.05
        {
            log_inflections.push(LogSlopeInflection {
                time: curve.time_grid[i],
                concentration: curve.values[i],
                pre_inflection_slope: slope_pre,
                post_inflection_slope: slope_post,
                acceleration_magnitude: accel.abs(),
            });
        }
    }

    // 5. Rebound humps (local minima followed by local maxima after Tmax)
    let mut rebound_humps = Vec::new();
    let mut in_decline = true;
    let mut nadir_idx = None;

    for i in (max_idx + 1)..(n - 1) {
        let prev_d = deriv[i - 1];
        let curr_d = deriv[i];

        if prev_d <= 0.0 && curr_d > 0.0 {
            // Reached local nadir
            nadir_idx = Some(i);
            in_decline = false;
        } else if !in_decline && prev_d >= 0.0 && curr_d < 0.0 {
            // Reached local rebound peak
            if let Some(nid) = nadir_idx {
                let nadir_c = curve.values[nid];
                let peak_c = curve.values[i];
                let nadir_t = curve.time_grid[nid];
                let peak_t = curve.time_grid[i];

                let prominence = (peak_c - nadir_c) / peak_c.max(1e-6);
                if prominence > 0.08 && peak_c > 0.10 * max_c {
                    rebound_humps.push(ReboundHumpFeature {
                        peak_time: peak_t,
                        peak_concentration: peak_c,
                        preceding_nadir_time: nadir_t,
                        preceding_nadir_concentration: nadir_c,
                        rebound_prominence_ratio: prominence,
                    });
                }
            }
            in_decline = true;
            nadir_idx = None;
        }
    }

    let has_sharp = is_sharp;
    let has_plateau =
        is_plateau || plateau_duration > 0.20 * (curve.time_grid[n - 1] - curve.time_grid[0]);
    let has_var_lag = lag_duration > 0.05 * (curve.time_grid[n - 1] - curve.time_grid[0]);
    let has_rebound = !rebound_humps.is_empty();
    let has_tmdd = !log_inflections.is_empty();

    MorphologicalDiagnostics {
        primary_peak,
        sample_placements,
        absorption,
        log_inflections,
        rebound_humps,
        has_sharp_cusp: has_sharp,
        has_sustained_plateau: has_plateau,
        has_variable_lag: has_var_lag,
        has_rebound_hump: has_rebound,
        has_saturable_clearance_inflection: has_tmdd,
    }
}

/// Monotonic shape-preserving PCHIP spline for PK trajectories.
///
/// Combines linear absorption geometry with post-peak log-linear clearance anchoring,
/// adaptive cohort feature relaxation, and robust handling of missing and BLQ observations.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MorphologicalSpline {
    pub sample_times: Vec<f64>,
    pub sample_concs: Vec<f64>,
    pub smoothed_concs: Vec<f64>,
    pub peak_index: usize,
    pub terminal_lambda_z: f64,
    pub absorption_derivatives: Vec<f64>,
    pub elimination_log_derivatives: Vec<f64>,
}

impl MorphologicalSpline {
    /// Fit a monotonic shape-preserving spline through observed PK samples with optional cohort evidence.
    pub fn fit(sample_times: &[f64], sample_concs: &[f64]) -> Self {
        Self::fit_with_config(
            sample_times,
            sample_concs,
            &[true; 64][0..sample_times.len().min(64)],
            &[false; 64][0..sample_times.len().min(64)],
            None,
            None,
            0.005,
            0.85,
            0.05,
            3.5,
        )
    }

    /// Fit an adaptive penalized smoothing spline with respect for missingness and BLQ observations.
    #[allow(clippy::too_many_arguments)]
    pub fn fit_with_config(
        sample_times: &[f64],
        sample_concs: &[f64],
        observed_mask: &[bool],
        blq_mask: &[bool],
        lloq: Option<f64>,
        evidence_map: Option<&super::manifold::CohortFeatureEvidenceMap>,
        lambda_0: f64,
        cohort_relaxation: f64,
        assay_cv: f64,
        _spike_z_thresh: f64,
    ) -> Self {
        assert_eq!(sample_times.len(), sample_concs.len());
        let n = sample_times.len();
        if n < 2 {
            return Self {
                sample_times: sample_times.to_vec(),
                sample_concs: sample_concs.to_vec(),
                smoothed_concs: sample_concs.to_vec(),
                peak_index: 0,
                terminal_lambda_z: 0.1,
                absorption_derivatives: vec![0.0; n],
                elimination_log_derivatives: vec![0.0; n],
            };
        }

        // Find discrete peak index among observed points
        let mut peak_idx = 0;
        let mut max_c = 0.0;
        for (i, &c) in sample_concs.iter().enumerate() {
            let is_obs = observed_mask.get(i).copied().unwrap_or(true);
            if is_obs && c > max_c {
                max_c = c;
                peak_idx = i;
            }
        }

        let mut smoothed = sample_concs.to_vec();

        // 1. Absorption derivatives (linear space) for k in 0..=peak_idx
        let abs_len = peak_idx + 1;
        let mut abs_d = vec![0.0; abs_len];
        if abs_len >= 2 {
            let mut secants = Vec::with_capacity(abs_len - 1);
            for i in 0..(abs_len - 1) {
                let dt = (sample_times[i + 1] - sample_times[i]).max(1e-12);
                let dc = smoothed[i + 1] - smoothed[i];
                secants.push(dc / dt);
            }

            abs_d[0] = secants[0].max(0.0);
            for i in 1..(abs_len - 1) {
                let s0 = secants[i - 1];
                let s1 = secants[i];
                if s0 * s1 <= 0.0 {
                    abs_d[i] = 0.0;
                } else {
                    abs_d[i] = (2.0 * s0 * s1) / (s0 + s1);
                }
            }
            abs_d[abs_len - 1] = 0.0; // Zero derivative at peak apex
        }

        // 2. Adaptive penalized smoothing on the elimination phase (log space) for k in peak_idx..n
        let elim_len = n - peak_idx;
        let mut elim_d = vec![0.0; elim_len];

        // Estimate terminal lambda_z from observed positive points
        let mut term_pts = Vec::new();
        for i in (peak_idx..n).rev() {
            let is_obs = observed_mask.get(i).copied().unwrap_or(true);
            let is_blq = blq_mask.get(i).copied().unwrap_or(false);
            if is_obs && !is_blq && sample_concs[i] > 1e-6 {
                term_pts.push((sample_times[i], sample_concs[i].ln()));
                if term_pts.len() >= 3 {
                    break;
                }
            }
        }

        let lambda_z = if term_pts.len() >= 2 {
            let n_pts = term_pts.len() as f64;
            let sum_t: f64 = term_pts.iter().map(|(t, _)| *t).sum();
            let sum_y: f64 = term_pts.iter().map(|(_, y)| *y).sum();
            let sum_tt: f64 = term_pts.iter().map(|(t, _)| t * t).sum();
            let sum_ty: f64 = term_pts.iter().map(|(t, y)| t * y).sum();
            let denom = n_pts * sum_tt - sum_t * sum_t;
            if denom.abs() > 1e-12 {
                let slope = (n_pts * sum_ty - sum_t * sum_y) / denom;
                (-slope).max(1e-4)
            } else {
                0.1
            }
        } else {
            0.1
        };

        if elim_len >= 2 {
            // Apply penalized smoothing to log concentrations
            let mut y_target = Vec::with_capacity(elim_len);
            let mut weights = Vec::with_capacity(elim_len);
            let mut penalties = Vec::with_capacity(elim_len);

            for i in 0..elim_len {
                let idx = peak_idx + i;
                let t = sample_times[idx];
                let c = sample_concs[idx];
                let is_obs = observed_mask.get(idx).copied().unwrap_or(true);
                let is_blq = blq_mask.get(idx).copied().unwrap_or(false);

                let e_val = evidence_map.map(|em| em.evaluate_at(t)).unwrap_or(0.0);
                let eff_lambda = (lambda_0 * (1.0 - cohort_relaxation * e_val)).max(1e-5);
                penalties.push(eff_lambda);

                if !is_obs {
                    // Missing observation: weight = 0 (interpolated by roughness penalty)
                    y_target.push(0.0);
                    weights.push(0.0);
                } else if is_blq {
                    let lloq_val = lloq.unwrap_or(0.05).max(1e-6);
                    y_target.push(lloq_val.ln());
                    weights.push(0.2 / (assay_cv * assay_cv).max(1e-4));
                } else if c > 1e-6 {
                    y_target.push(c.ln());
                    weights.push(1.0 / (assay_cv * assay_cv).max(1e-4));
                } else {
                    y_target.push(-5.0);
                    weights.push(0.1);
                }
            }

            // Perform tridiagonal regularized smoothing step
            let mut y_smooth = y_target.clone();
            if elim_len >= 3 && lambda_0 > 1e-6 {
                for _iter in 0..3 {
                    let mut y_next = y_smooth.clone();
                    for i in 1..(elim_len - 1) {
                        if weights[i] > 1e-6 {
                            let t_prev = sample_times[peak_idx + i - 1];
                            let t_curr = sample_times[peak_idx + i];
                            let t_next_time = sample_times[peak_idx + i + 1];

                            let dt0 = (t_curr - t_prev).max(1e-12);
                            let dt1 = (t_next_time - t_curr).max(1e-12);

                            let linear_pred = ((t_next_time - t_curr) * y_smooth[i - 1]
                                + (t_curr - t_prev) * y_smooth[i + 1])
                                / (dt0 + dt1);
                            let alpha =
                                (weights[i] / (weights[i] + penalties[i] * 4.0)).clamp(0.1, 0.98);
                            y_next[i] = alpha * y_target[i] + (1.0 - alpha) * linear_pred;
                        } else {
                            // Missing point: exact linear interpolation between neighbors
                            let t_prev = sample_times[peak_idx + i - 1];
                            let t_curr = sample_times[peak_idx + i];
                            let t_next_time = sample_times[peak_idx + i + 1];
                            let dt0 = (t_curr - t_prev).max(1e-12);
                            let dt1 = (t_next_time - t_curr).max(1e-12);
                            y_next[i] = ((t_next_time - t_curr) * y_smooth[i - 1]
                                + (t_curr - t_prev) * y_smooth[i + 1])
                                / (dt0 + dt1);
                        }
                    }
                    y_smooth = y_next;
                }
            }

            // Update smoothed concentrations
            for i in 0..elim_len {
                let idx = peak_idx + i;
                smoothed[idx] = y_smooth[i].exp();
            }

            // Compute PCHIP derivatives on smoothed log values
            let mut secants = Vec::with_capacity(elim_len - 1);
            for i in 0..(elim_len - 1) {
                let dt = (sample_times[peak_idx + i + 1] - sample_times[peak_idx + i]).max(1e-12);
                let dy = y_smooth[i + 1] - y_smooth[i];
                secants.push(dy / dt);
            }

            elim_d[0] = 0.0; // Peak apex
            for i in 1..(elim_len - 1) {
                let s0 = secants[i - 1];
                let s1 = secants[i];
                if s0 * s1 <= 0.0 {
                    elim_d[i] = 0.0;
                } else {
                    elim_d[i] = (2.0 * s0 * s1) / (s0 + s1);
                }
            }
            elim_d[elim_len - 1] = -lambda_z;
        }

        Self {
            sample_times: sample_times.to_vec(),
            sample_concs: sample_concs.to_vec(),
            smoothed_concs: smoothed,
            peak_index: peak_idx,
            terminal_lambda_z: lambda_z,
            absorption_derivatives: abs_d,
            elimination_log_derivatives: elim_d,
        }
    }

    /// Fit a robust spline through observed samples, detecting and down-weighting isolated assay spikes.
    #[allow(clippy::too_many_arguments)]
    pub fn fit_robust(
        sample_times: &[f64],
        sample_concs: &[f64],
        observed_mask: &[bool],
        blq_mask: &[bool],
        lloq: Option<f64>,
        evidence_map: Option<&super::manifold::CohortFeatureEvidenceMap>,
        lambda_0: f64,
        cohort_relaxation: f64,
        assay_cv: f64,
        spike_z_thresh: f64,
    ) -> (Self, Vec<f64>, Vec<f64>) {
        let n = sample_times.len();
        let mut cleaned_concs = sample_concs.to_vec();
        let mut contam_probs = vec![0.0; n];
        let mut rel_weights = vec![1.0; n];

        if n >= 4 {
            for i in 1..(n - 1) {
                let is_obs = observed_mask.get(i).copied().unwrap_or(true);
                let is_blq = blq_mask.get(i).copied().unwrap_or(false);
                if !is_obs || is_blq {
                    continue;
                }

                let c_prev = sample_concs[i - 1];
                let c_curr = sample_concs[i];
                let c_next = sample_concs[i + 1];

                let t_prev = sample_times[i - 1];
                let t_curr = sample_times[i];
                let t_next = sample_times[i + 1];

                let alpha = (t_curr - t_prev) / (t_next - t_prev).max(1e-12);
                let expected = (1.0 - alpha) * c_prev + alpha * c_next;

                let t = sample_times[i];
                let e_val = evidence_map.map(|em| em.evaluate_at(t)).unwrap_or(0.0);

                if c_curr > 2.5 * expected && c_curr > 2.0 && expected > 0.0 {
                    let spike_ratio = c_curr / expected;
                    // If spike has no cohort backing (e_val < 0.2) and ratio > spike_z_thresh
                    if spike_ratio > spike_z_thresh && e_val < 0.20 {
                        contam_probs[i] = 0.95;
                        rel_weights[i] = 0.05;
                        cleaned_concs[i] = expected;
                    }
                }
            }
        }

        let spline = Self::fit_with_config(
            sample_times,
            &cleaned_concs,
            observed_mask,
            blq_mask,
            lloq,
            evidence_map,
            lambda_0,
            cohort_relaxation,
            assay_cv,
            spike_z_thresh,
        );

        (spline, contam_probs, rel_weights)
    }

    /// Continuous evaluation of concentration at time t.
    pub fn evaluate_at(&self, t: f64) -> f64 {
        let n = self.sample_times.len();
        if n == 0 {
            return 0.0;
        }
        if n == 1 {
            return self.smoothed_concs[0];
        }

        if t <= self.sample_times[0] {
            return self.smoothed_concs[0];
        }

        let t_peak = self.sample_times[self.peak_index];

        // 1. Absorption phase (linear Hermite)
        if t <= t_peak {
            let idx = match self.sample_times[0..=self.peak_index]
                .binary_search_by(|probe| probe.partial_cmp(&t).unwrap())
            {
                Ok(exact) => return self.smoothed_concs[exact],
                Err(ins) => ins.saturating_sub(1),
            };

            if idx >= self.peak_index {
                return self.smoothed_concs[self.peak_index];
            }

            let t0 = self.sample_times[idx];
            let t1 = self.sample_times[idx + 1];
            let h = (t1 - t0).max(1e-12);
            let theta = ((t - t0) / h).clamp(0.0, 1.0);

            let c0 = self.smoothed_concs[idx];
            let c1 = self.smoothed_concs[idx + 1];
            let d0 = self.absorption_derivatives[idx];
            let d1 = self.absorption_derivatives[idx + 1];

            let h00 = 1.0 - 3.0 * theta * theta + 2.0 * theta * theta * theta;
            let h10 = theta * (1.0 - theta) * (1.0 - theta);
            let h01 = theta * theta * (3.0 - 2.0 * theta);
            let h11 = theta * theta * (theta - 1.0);

            let val = h00 * c0 + h10 * h * d0 + h01 * c1 + h11 * h * d1;
            return val.max(0.0);
        }

        // 2. Elimination phase (log-space Hermite)
        let t_last = *self.sample_times.last().unwrap();
        if t > t_last {
            let c_last = *self.smoothed_concs.last().unwrap();
            if c_last <= 0.0 {
                return 0.0;
            }
            let dt = t - t_last;
            return c_last * (-self.terminal_lambda_z * dt).exp();
        }

        // Find interval within elimination phase
        let sub_times = &self.sample_times[self.peak_index..n];
        let sub_idx = match sub_times.binary_search_by(|probe| probe.partial_cmp(&t).unwrap()) {
            Ok(exact) => return self.smoothed_concs[self.peak_index + exact],
            Err(ins) => ins.saturating_sub(1),
        };

        let idx0 = self.peak_index + sub_idx;
        let idx1 = idx0 + 1;
        if idx1 >= n {
            return self.smoothed_concs[n - 1];
        }

        let t0 = self.sample_times[idx0];
        let t1 = self.sample_times[idx1];
        let h = (t1 - t0).max(1e-12);
        let theta = ((t - t0) / h).clamp(0.0, 1.0);

        let c0 = self.smoothed_concs[idx0].max(1e-6);
        let c1 = self.smoothed_concs[idx1].max(1e-6);
        let y0 = c0.ln();
        let y1 = c1.ln();
        let d0 = self.elimination_log_derivatives[sub_idx];
        let d1 = self.elimination_log_derivatives[sub_idx + 1];

        let h00 = 1.0 - 3.0 * theta * theta + 2.0 * theta * theta * theta;
        let h10 = theta * (1.0 - theta) * (1.0 - theta);
        let h01 = theta * theta * (3.0 - 2.0 * theta);
        let h11 = theta * theta * (theta - 1.0);

        let log_val = h00 * y0 + h10 * h * d0 + h01 * y1 + h11 * h * d1;
        log_val.exp().max(0.0)
    }

    /// Resample spline onto a uniform grid.
    pub fn resample_uniform(&self, k: usize) -> ElasticCurve {
        let t_min = self.sample_times[0];
        let t_max = *self.sample_times.last().unwrap();
        let span = (t_max - t_min).max(1e-12);

        let mut grid = Vec::with_capacity(k);
        let mut values = Vec::with_capacity(k);
        for i in 0..k {
            let t = t_min + (i as f64 / (k - 1) as f64) * span;
            grid.push(t);
            values.push(self.evaluate_at(t));
        }

        ElasticCurve::new(grid, values)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_extract_sharp_peak_and_placements() {
        // Sharp oral profile: Peak at t = 1.5 with C = 15.0
        let times = vec![0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 6.0, 12.0];
        let values = vec![0.0, 3.0, 10.0, 15.0, 8.0, 4.0, 1.5, 0.2];
        let curve = ElasticCurve::new(times.clone(), values).resample_uniform(64);

        let diag = extract_morphological_features(&curve, &times);

        assert!((diag.primary_peak.time - 1.5).abs() < 0.2);
        assert!((diag.primary_peak.concentration - 15.0).abs() < 0.5);
        assert!(diag.primary_peak.is_sharp_cusp);
        assert!(!diag.has_sustained_plateau);

        // Verify placements
        assert_eq!(diag.sample_placements[1], PeakSamplePlacement::Upswing); // t = 0.5
        assert_eq!(diag.sample_placements[3], PeakSamplePlacement::PeakVertex); // t = 1.5
        assert_eq!(diag.sample_placements[4], PeakSamplePlacement::Downswing); // t = 2.0
    }

    #[test]
    fn test_extract_rebound_hump() {
        // Biphasic profile with secondary rebound at t = 5.0
        let times = vec![0.0, 1.0, 2.0, 3.5, 5.0, 7.0, 12.0];
        let values = vec![0.0, 12.0, 8.0, 4.0, 7.0, 3.0, 0.5];
        let curve = ElasticCurve::new(times.clone(), values).resample_uniform(64);

        let diag = extract_morphological_features(&curve, &times);

        assert!(diag.has_rebound_hump);
        assert_eq!(diag.rebound_humps.len(), 1);
        let hump = &diag.rebound_humps[0];
        assert!((hump.peak_time - 5.0).abs() < 0.5);
        assert!((hump.preceding_nadir_time - 3.5).abs() < 0.5);
    }

    #[test]
    fn test_extract_tmdd_log_inflection() {
        // TMDD profile: Slow linear elimination initially, steepening abruptly at t = 6.0
        let times = vec![0.0, 1.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0];
        let values = vec![100.0, 80.0, 65.0, 45.0, 30.0, 8.0, 1.0, 0.05];
        let curve = ElasticCurve::new(times.clone(), values).resample_uniform(64);

        let diag = extract_morphological_features(&curve, &times);
        assert!(diag.has_saturable_clearance_inflection);
    }
}
