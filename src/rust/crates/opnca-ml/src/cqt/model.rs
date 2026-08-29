//! White Paper Standard Linear Mixed-Effects (LME) Concentration-QTc Model.
//!
//! Implements the regulatory standard linear mixed-effects model (Garnett et al. 2018,
//! Ferber et al. 2015, ICH E14/S7B Q&A) for concentration-QTc analysis:
//!
//! $$\Delta\text{QTc}_{ij} = (\beta_0 + b_{0,i}) + \beta_1 C_{ij} + \varepsilon_{ij}$$
//!
//! with subject random intercept $b_{0,i} \sim \mathcal{N}(0, \sigma_b^2)$ and residual
//! error $\varepsilon_{ij} \sim \mathcal{N}(0, \sigma^2)$, solved via exact closed-form
//! Generalized Least Squares (GLS) using a Henderson Method I ANOVA variance-component
//! estimate.
//!
//! Two literature-driven extensions of that base model are also supported, selected via
//! [`CqtModelConfig`]:
//!
//! - `time_covariate: TimeCovariateMode::Categorical` adds nominal-time dummy-coded fixed
//!   effects. The 2018 IQ-CSRC white paper and its 2025 companion tutorial both recommend
//!   categorical (not continuous or omitted) time to absorb diurnal QTc rhythm without
//!   biasing the concentration slope.
//! - `random_slope: true` fits a genuine random-intercept-and-slope model
//!   ($b_{0,i}, b_{1,i}$ jointly, with their own variance-covariance $D$) via EM
//!   (Laird & Ware 1982 / Dempster et al. 1977 style variance-component EM), rather than
//!   the base model's random-intercept-only assumption.

use serde::{Deserialize, Serialize};

use crate::stats_shared::{two_sided_student_t_p_value, two_sided_t_critical_value};

/// An individual concentration-QTc observation.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CqtObservation {
    /// Subject index or identifier.
    pub subject_id: usize,
    /// Plasma concentration at this sampling time.
    pub concentration: f64,
    /// Baseline-adjusted QTc ($\Delta\text{QTc}$) or placebo-corrected double-delta ($\Delta\Delta\text{QTc}$).
    pub delta_qtc: f64,
    /// Optional nominal or actual sampling time (hours).
    pub time: Option<f64>,
}

/// A paired active and placebo observation for evaluating placebo-corrected double-delta QTc ($\Delta\Delta\text{QTc}$).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DeltaDeltaQtcPair {
    /// Subject identifier.
    pub subject_id: usize,
    /// Active drug plasma concentration at this timepoint.
    pub concentration: f64,
    /// Active treatment change from baseline $\Delta\text{QTc}_{\text{active}}(t) = \text{QTc}_{\text{active}}(t) - \text{QTc}_{\text{active}}(0)$.
    pub active_delta_qtc: f64,
    /// Time-matched placebo change from baseline $\Delta\text{QTc}_{\text{placebo}}(t) = \text{QTc}_{\text{placebo}}(t) - \text{QTc}_{\text{placebo}}(0)$.
    pub placebo_delta_qtc: f64,
    /// Optional sampling time (hours).
    pub time: Option<f64>,
}

/// Computes placebo-corrected double-delta QTc ($\Delta\Delta\text{QTc}$) observations from paired active and placebo measurements.
///
/// $$\Delta\Delta\text{QTc}_{i,t} = \Delta\text{QTc}_{i,t,\text{active}} - \Delta\text{QTc}_{i,t,\text{placebo}}$$
///
/// This time-matched-pair subtraction and [`super::joint_model::fit_cqt_joint_model`]'s
/// single pooled model with a `treatment_active` covariate are both retained in this
/// crate and are **not** numerically equivalent in general: this function removes the
/// placebo/time effect by construction before any model is fit, while the joint model
/// estimates a treatment-effect coefficient from pooled active+placebo data. The 2018
/// IQ-CSRC white paper's own preferred form is the joint model (it directly tests
/// whether the treatment intercept-shift differs from zero); this pairwise-subtraction
/// route remains useful when only pre-computed double-delta values are available.
pub fn compute_placebo_corrected_delta_delta(pairs: &[DeltaDeltaQtcPair]) -> Vec<CqtObservation> {
    pairs
        .iter()
        .map(|p| CqtObservation {
            subject_id: p.subject_id,
            concentration: p.concentration,
            delta_qtc: p.active_delta_qtc - p.placebo_delta_qtc,
            time: p.time,
        })
        .collect()
}

/// Time-covariate handling for the fixed-effects design.
///
/// Per Garnett et al. (2018) §4.2 and the 2025 JPKPD companion tutorial, models that omit
/// time or treat it as continuous are biased/underpowered under diurnal QTc rhythm;
/// categorical nominal-time dummy coding is the recommended default.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub enum TimeCovariateMode {
    /// No time covariate (the original model form).
    None,
    /// Categorical nominal-time dummy coding. Distinct nominal bins are derived from the
    /// data itself by greedily clustering sorted observation times: a new bin starts
    /// whenever the gap to the previous bin's boundary exceeds `bin_tolerance_hours`.
    /// Every observation used in the fit must carry `Some(time)`; fewer than 2 distinct
    /// bins is treated as degenerate and no time columns are added (equivalent to
    /// `None`).
    Categorical {
        /// Maximum time gap (hours) for two observations to be treated as the same
        /// nominal timepoint.
        bin_tolerance_hours: f64,
    },
}

/// Configuration options for fitting the concentration-QTc model.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct CqtModelConfig {
    /// Significance level $\alpha$ for confidence intervals (default 0.05 for 90% 2-sided / 95% 1-sided upper bound).
    pub alpha: f64,
    /// Regulatory threshold of clinical concern in milliseconds (default 10.0 ms per ICH E14).
    pub target_threshold_ms: f64,
    /// When `true`, fit a random-intercept-**and**-slope model (subject-specific
    /// concentration sensitivity) via EM instead of the base random-intercept-only
    /// model. Not currently supported in combination with `time_covariate !=
    /// TimeCovariateMode::None` — [`fit_cqt_model`] rejects that combination with a
    /// clear error rather than silently ignoring one setting.
    pub random_slope: bool,
    /// Time-covariate handling for the fixed-effects design. See [`TimeCovariateMode`].
    pub time_covariate: TimeCovariateMode,
}

impl Default for CqtModelConfig {
    fn default() -> Self {
        Self {
            alpha: 0.05,
            target_threshold_ms: 10.0,
            random_slope: false,
            time_covariate: TimeCovariateMode::None,
        }
    }
}

/// Results from fitting the linear mixed-effects concentration-QTc model.
///
/// `intercept`/`slope`/`se_intercept`/`se_slope`/`cov_intercept_slope` always describe
/// the intercept and concentration fixed-effect coefficients specifically, regardless of
/// how many other fixed-effect columns (e.g. categorical time dummies) the design
/// carries. `fixed_effect_names`/`fixed_effect_estimates`/`fixed_effect_cov` expose the
/// full design, in column order, for arbitrary linear-combination predictions.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CqtModelFit {
    /// Population intercept estimate $\hat{\beta}_0$ (ms).
    pub intercept: f64,
    /// Population concentration-QTc slope $\hat{\beta}_1$ (ms per concentration unit).
    pub slope: f64,
    /// Standard error of the intercept.
    pub se_intercept: f64,
    /// Standard error of the slope.
    pub se_slope: f64,
    /// Estimated covariance between intercept and slope estimates.
    pub cov_intercept_slope: f64,
    /// Between-subject random intercept standard deviation $\hat{\sigma}_b$ (ms).
    pub sigma_between: f64,
    /// Residual within-subject standard deviation $\hat{\sigma}$ (ms).
    pub sigma_residual: f64,
    /// Residual degrees of freedom.
    pub residual_df: usize,
    /// Two-sided p-value testing $H_0: \beta_1 = 0$ (no concentration effect).
    pub p_value_slope: f64,
    /// Overall coefficient of determination $R^2$.
    pub r_squared: f64,
    /// Total number of observations fitted.
    pub n_observations: usize,
    /// Total number of unique subjects.
    pub n_subjects: usize,
    /// Fixed-effect column names, in design-matrix order (e.g. `["intercept",
    /// "concentration", "time_1.00h", ...]`).
    pub fixed_effect_names: Vec<String>,
    /// Fixed-effect point estimates, in the same order as `fixed_effect_names`.
    pub fixed_effect_estimates: Vec<f64>,
    /// Full fixed-effect covariance matrix, in the same order as `fixed_effect_names`.
    pub fixed_effect_cov: Vec<Vec<f64>>,
    /// Random-slope standard deviation $\hat{\sigma}_{b_1}$, populated only when the fit
    /// used `CqtModelConfig::random_slope = true`.
    pub random_slope_sd: Option<f64>,
    /// Random-intercept/random-slope correlation $\hat{\rho}(b_0, b_1)$, populated only
    /// when the fit used `CqtModelConfig::random_slope = true`.
    pub random_effect_correlation: Option<f64>,
}

/// Model prediction and regulatory evaluation at a target concentration.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CqtPrediction {
    /// Evaluated plasma drug concentration.
    pub concentration: f64,
    /// Model-predicted mean $\Delta\Delta\text{QTc}$ (ms).
    pub predicted_delta_qtc: f64,
    /// Standard error of the mean prediction.
    pub se_prediction: f64,
    /// Lower bound of the $(1 - 2\alpha)$ confidence interval (e.g. 90% CI lower bound).
    pub ci_lower: f64,
    /// Upper bound of the $(1 - 2\alpha)$ confidence interval / 1-sided $(1-\alpha)$ upper bound (e.g. 90% CI upper bound).
    pub ci_upper: f64,
    /// Whether the upper confidence bound excludes the regulatory threshold (i.e. `ci_upper < config.target_threshold_ms`).
    pub ich_e14_negative: bool,
}

/// Fits the standard linear mixed-effects concentration-QTc model.
///
/// Dispatches to the random-intercept-only path (with optional categorical time
/// covariate) or, when `config.random_slope` is set, to the random-intercept-and-slope
/// EM path. `config.random_slope` combined with `config.time_covariate !=
/// TimeCovariateMode::None` is rejected: the EM path in this version only supports the
/// intercept+concentration design.
pub fn fit_cqt_model(
    observations: &[CqtObservation],
    config: &CqtModelConfig,
) -> Result<CqtModelFit, String> {
    let valid_obs: Vec<&CqtObservation> = observations
        .iter()
        .filter(|o| {
            o.concentration.is_finite()
                && o.delta_qtc.is_finite()
                && o.concentration >= 0.0
                && o.time.is_none_or(|t| t.is_finite())
        })
        .collect();

    let n_total = valid_obs.len();
    if n_total < 4 {
        return Err("at least 4 valid observations required to fit C-QT model".into());
    }

    if config.random_slope {
        if !matches!(config.time_covariate, TimeCovariateMode::None) {
            return Err(
                "combining `random_slope` with a categorical time covariate is not \
                 supported in this version; use one or the other"
                    .into(),
            );
        }
        return fit_cqt_random_slope(&valid_obs);
    }

    let mut column_names = vec!["intercept".to_string(), "concentration".to_string()];
    let mut design: Vec<Vec<f64>> = valid_obs
        .iter()
        .map(|o| vec![1.0, o.concentration])
        .collect();
    if let TimeCovariateMode::Categorical {
        bin_tolerance_hours,
    } = config.time_covariate
    {
        let times: Vec<Option<f64>> = valid_obs.iter().map(|o| o.time).collect();
        append_categorical_time_columns(
            &times,
            bin_tolerance_hours,
            &mut column_names,
            &mut design,
        )?;
    }

    let y: Vec<f64> = valid_obs.iter().map(|o| o.delta_qtc).collect();
    let subject_ids: Vec<usize> = valid_obs.iter().map(|o| o.subject_id).collect();
    fit_gls_random_intercept(column_names, design, &y, &subject_ids)
}

/// Appends categorical nominal-time dummy columns to an existing design matrix in place.
///
/// Every entry of `times` must be `Some`; returns an error otherwise (a categorical time
/// covariate cannot silently default missing timepoints into an arbitrary bin). Distinct
/// bins are derived by greedily clustering sorted times (a new bin starts whenever the
/// gap exceeds `bin_tolerance_hours`); fewer than 2 distinct bins is a documented
/// degenerate case where no columns are added.
pub(crate) fn append_categorical_time_columns(
    times: &[Option<f64>],
    bin_tolerance_hours: f64,
    column_names: &mut Vec<String>,
    rows: &mut [Vec<f64>],
) -> Result<(), String> {
    let mut resolved_times = Vec::with_capacity(times.len());
    for t in times {
        match t {
            Some(v) => resolved_times.push(*v),
            None => {
                return Err(
                    "categorical time covariate requires every fitted observation to carry a `time` value"
                        .into(),
                )
            }
        }
    }

    let mut sorted = resolved_times.clone();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mut bins: Vec<f64> = Vec::new();
    for &t in &sorted {
        let starts_new_bin = match bins.last() {
            Some(&last) => (t - last).abs() > bin_tolerance_hours,
            None => true,
        };
        if starts_new_bin {
            bins.push(t);
        }
    }

    if bins.len() < 2 {
        return Ok(());
    }

    for &bin_center in bins.iter().skip(1) {
        column_names.push(format!("time_{bin_center:.2}h"));
    }
    for (row, &t) in rows.iter_mut().zip(resolved_times.iter()) {
        let bin_idx = bins
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| (t - **a).abs().partial_cmp(&(t - **b).abs()).unwrap())
            .map(|(i, _)| i)
            .unwrap();
        for (b, _) in bins.iter().enumerate().skip(1) {
            row.push(if bin_idx == b { 1.0 } else { 0.0 });
        }
    }
    Ok(())
}

/// Fits a general random-intercept-only GLS model over an arbitrary fixed-effects design
/// (`design` must include a column literally named `"intercept"` and one literally named
/// `"concentration"` — every other column, e.g. categorical time dummies or a joint
/// model's `treatment_active` indicator, is carried along generically). Variance
/// components (`sigma_b_sq`, `sigma_res_sq`) are still estimated via Henderson Method I
/// on the concentration column specifically (the classical technique this crate has
/// always used), then used to weight a generalized per-subject GLS normal-equations
/// solve (Gauss-Jordan elimination with partial pivoting) that is exact regardless of how
/// many fixed-effect columns are present.
pub(crate) fn fit_gls_random_intercept(
    column_names: Vec<String>,
    design: Vec<Vec<f64>>,
    y: &[f64],
    subject_ids: &[usize],
) -> Result<CqtModelFit, String> {
    let n_total = design.len();
    let p = column_names.len();
    if n_total <= p {
        return Err("degrees of freedom exhausted".into());
    }

    let conc_idx = column_names
        .iter()
        .position(|c| c == "concentration")
        .ok_or_else(|| "design matrix missing a \"concentration\" column".to_string())?;
    let intercept_idx = column_names
        .iter()
        .position(|c| c == "intercept")
        .ok_or_else(|| "design matrix missing an \"intercept\" column".to_string())?;

    let mut subject_map: std::collections::HashMap<usize, Vec<usize>> =
        std::collections::HashMap::new();
    for (idx, &sid) in subject_ids.iter().enumerate() {
        subject_map.entry(sid).or_default().push(idx);
    }
    let n_subjects = subject_map.len();
    if n_subjects < 2 {
        return Err("at least 2 unique subjects required for random effects estimation".into());
    }

    // 1. Henderson Method I ANOVA Variance Component Estimation (on concentration).
    let mut sum_xx_within = 0.0f64;
    let mut sum_xy_within = 0.0f64;
    let mut subject_means: Vec<(f64, f64, f64)> = Vec::new(); // (ni, mean_x, mean_y)

    for indices in subject_map.values() {
        let ni = indices.len() as f64;
        let mean_x = indices.iter().map(|&i| design[i][conc_idx]).sum::<f64>() / ni;
        let mean_y = indices.iter().map(|&i| y[i]).sum::<f64>() / ni;
        subject_means.push((ni, mean_x, mean_y));

        for &i in indices {
            let dx = design[i][conc_idx] - mean_x;
            let dy = y[i] - mean_y;
            sum_xx_within += dx * dx;
            sum_xy_within += dx * dy;
        }
    }

    let beta1_within = if sum_xx_within > 1e-12 {
        sum_xy_within / sum_xx_within
    } else {
        0.0
    };

    let mut ss_within = 0.0f64;
    for (s_idx, indices) in subject_map.values().enumerate() {
        let (_, mean_x, mean_y) = subject_means[s_idx];
        for &i in indices {
            let dx = design[i][conc_idx] - mean_x;
            let dy = y[i] - mean_y;
            let pred_y = beta1_within * dx;
            ss_within += (dy - pred_y).powi(2);
        }
    }

    let df_within = (n_total.saturating_sub(n_subjects + 1)).max(1);
    let ms_within = ss_within / (df_within as f64);

    let sum_ni_x: f64 = subject_means.iter().map(|&(ni, mx, _)| ni * mx).sum();
    let sum_ni_y: f64 = subject_means.iter().map(|&(ni, _, my)| ni * my).sum();
    let grand_mean_x = sum_ni_x / (n_total as f64);
    let grand_mean_y = sum_ni_y / (n_total as f64);

    let mut ss_xx_between = 0.0f64;
    let mut ss_xy_between = 0.0f64;
    let mut sum_ni_sq = 0.0f64;
    for &(ni, mx, my) in &subject_means {
        ss_xx_between += ni * (mx - grand_mean_x).powi(2);
        ss_xy_between += ni * (mx - grand_mean_x) * (my - grand_mean_y);
        sum_ni_sq += ni * ni;
    }

    let beta1_between = if ss_xx_between > 1e-12 {
        ss_xy_between / ss_xx_between
    } else {
        beta1_within
    };
    let beta0_between = grand_mean_y - beta1_between * grand_mean_x;

    let mut ss_between = 0.0f64;
    for &(ni, mx, my) in &subject_means {
        let pred = beta0_between + beta1_between * mx;
        ss_between += ni * (my - pred).powi(2);
    }
    let df_between = (n_subjects.saturating_sub(2)).max(1);
    let ms_between = ss_between / (df_between as f64);

    let n0 = if n_subjects > 1 {
        ((n_total as f64) - sum_ni_sq / (n_total as f64)) / ((n_subjects - 1) as f64)
    } else {
        1.0
    };

    let sigma_b_sq = ((ms_between - ms_within) / n0).max(0.0);
    let sigma_res_sq = ms_within.max(1e-12);
    let tau_sq = if ms_within > 1e-12 {
        sigma_b_sq / sigma_res_sq
    } else {
        1000.0
    };

    // 2. Solve the generalized weighted GLS normal equations (p x p) with tau_sq.
    let mut a_mat = vec![vec![0.0f64; p]; p];
    let mut b_vec = vec![0.0f64; p];

    for indices in subject_map.values() {
        let ni = indices.len() as f64;
        let gamma_i = tau_sq / (1.0 + ni * tau_sq);

        let mut colsum = vec![0.0f64; p];
        let mut xty = vec![0.0f64; p];
        let mut xtx = vec![vec![0.0f64; p]; p];
        let mut sum_y = 0.0f64;
        for &i in indices {
            let row = &design[i];
            sum_y += y[i];
            for k in 0..p {
                colsum[k] += row[k];
                xty[k] += row[k] * y[i];
                for l in 0..p {
                    xtx[k][l] += row[k] * row[l];
                }
            }
        }
        for k in 0..p {
            b_vec[k] += xty[k] - gamma_i * colsum[k] * sum_y;
            for l in 0..p {
                a_mat[k][l] += xtx[k][l] - gamma_i * colsum[k] * colsum[l];
            }
        }
    }

    let inv_a = invert_matrix(&a_mat)?;
    let mut beta = vec![0.0f64; p];
    for (k, beta_k) in beta.iter_mut().enumerate() {
        *beta_k = (0..p).map(|l| inv_a[k][l] * b_vec[l]).sum();
    }

    let sigma_b = sigma_b_sq.sqrt();
    let sigma_res = sigma_res_sq.sqrt();

    let cov: Vec<Vec<f64>> = inv_a
        .iter()
        .map(|row| row.iter().map(|&v| v * sigma_res_sq).collect())
        .collect();

    let residual_df = n_total - p;

    let se_intercept = cov[intercept_idx][intercept_idx].max(0.0).sqrt();
    let se_slope = cov[conc_idx][conc_idx].max(0.0).sqrt();
    let cov_intercept_slope = cov[intercept_idx][conc_idx];

    let t_stat = if se_slope > 0.0 {
        beta[conc_idx] / se_slope
    } else {
        0.0
    };
    let p_value_slope = two_sided_student_t_p_value(t_stat.abs(), residual_df);

    let mean_y = y.iter().sum::<f64>() / (n_total as f64);
    let total_ss: f64 = y.iter().map(|&yi| (yi - mean_y).powi(2)).sum();
    let residual_ss: f64 = (0..n_total)
        .map(|i| {
            let pred: f64 = (0..p).map(|k| design[i][k] * beta[k]).sum();
            (y[i] - pred).powi(2)
        })
        .sum();
    let r_squared = if total_ss > 1e-12 {
        (1.0 - residual_ss / total_ss).clamp(0.0, 1.0)
    } else {
        0.0
    };

    Ok(CqtModelFit {
        intercept: beta[intercept_idx],
        slope: beta[conc_idx],
        se_intercept,
        se_slope,
        cov_intercept_slope,
        sigma_between: sigma_b,
        sigma_residual: sigma_res,
        residual_df,
        p_value_slope,
        r_squared,
        n_observations: n_total,
        n_subjects,
        fixed_effect_names: column_names,
        fixed_effect_estimates: beta,
        fixed_effect_cov: cov,
        random_slope_sd: None,
        random_effect_correlation: None,
    })
}

/// Inverts a `p x p` matrix via Gauss-Jordan elimination with partial pivoting.
fn invert_matrix(a: &[Vec<f64>]) -> Result<Vec<Vec<f64>>, String> {
    let n = a.len();
    let mut aug: Vec<Vec<f64>> = a
        .iter()
        .enumerate()
        .map(|(i, row)| {
            let mut r = row.clone();
            r.resize(2 * n, 0.0);
            r[n + i] = 1.0;
            r
        })
        .collect();

    for col in 0..n {
        let mut pivot_row = col;
        let mut max_val = aug[col][col].abs();
        for (r, row) in aug.iter().enumerate().skip(col + 1) {
            if row[col].abs() > max_val {
                max_val = row[col].abs();
                pivot_row = r;
            }
        }
        if max_val < 1e-12 {
            return Err("singular information matrix in C-QT GLS estimation".into());
        }
        aug.swap(col, pivot_row);
        let piv = aug[col][col];
        for v in aug[col].iter_mut() {
            *v /= piv;
        }
        for r in 0..n {
            if r == col {
                continue;
            }
            let factor = aug[r][col];
            if factor == 0.0 {
                continue;
            }
            let pivot_row_vals = aug[col].clone();
            for (c, pv) in pivot_row_vals.iter().enumerate() {
                aug[r][c] -= factor * pv;
            }
        }
    }
    Ok(aug.iter().map(|row| row[n..].to_vec()).collect())
}

// ---------------------------------------------------------------------------
// Random-intercept-and-slope EM fit
// ---------------------------------------------------------------------------

type Mat2 = [[f64; 2]; 2];
type Vec2 = [f64; 2];

fn mat2_mul(a: Mat2, b: Mat2) -> Mat2 {
    [
        [
            a[0][0] * b[0][0] + a[0][1] * b[1][0],
            a[0][0] * b[0][1] + a[0][1] * b[1][1],
        ],
        [
            a[1][0] * b[0][0] + a[1][1] * b[1][0],
            a[1][0] * b[0][1] + a[1][1] * b[1][1],
        ],
    ]
}

fn mat2_vec(a: Mat2, v: Vec2) -> Vec2 {
    [
        a[0][0] * v[0] + a[0][1] * v[1],
        a[1][0] * v[0] + a[1][1] * v[1],
    ]
}

/// Per-subject sufficient statistics for the intercept+concentration random-slope model.
struct SubjStats {
    ni: f64,
    sx: f64,
    sxx: f64,
    sy: f64,
    sxy: f64,
    syy: f64,
}

/// Fits a random-intercept-**and**-slope concentration-QTc model via EM (Laird & Ware
/// 1982 / Dempster et al. 1977 variance-component EM), using per-subject sufficient
/// statistics rather than materializing any per-subject `n_i x n_i` matrix (the random
/// effects covariance `D` is only 2x2, so each subject's `V_i^{-1}` contraction is done
/// via the Woodbury identity in closed form). Initializes from the random-intercept-only
/// Henderson Method I fit.
fn fit_cqt_random_slope(valid_obs: &[&CqtObservation]) -> Result<CqtModelFit, String> {
    let n_total = valid_obs.len();
    if n_total <= 2 {
        return Err("degrees of freedom exhausted".into());
    }

    let mut subject_map: std::collections::HashMap<usize, Vec<usize>> =
        std::collections::HashMap::new();
    for (idx, obs) in valid_obs.iter().enumerate() {
        subject_map.entry(obs.subject_id).or_default().push(idx);
    }
    let n_subjects = subject_map.len();
    if n_subjects < 2 {
        return Err("at least 2 unique subjects required for random effects estimation".into());
    }

    let stats: Vec<SubjStats> = subject_map
        .values()
        .map(|indices| {
            let mut s = SubjStats {
                ni: 0.0,
                sx: 0.0,
                sxx: 0.0,
                sy: 0.0,
                sxy: 0.0,
                syy: 0.0,
            };
            for &i in indices {
                let x = valid_obs[i].concentration;
                let y = valid_obs[i].delta_qtc;
                s.ni += 1.0;
                s.sx += x;
                s.sxx += x * x;
                s.sy += y;
                s.sxy += x * y;
                s.syy += y * y;
            }
            s
        })
        .collect();

    // Initialize from the random-intercept-only Henderson-I fit.
    let init_columns = vec!["intercept".to_string(), "concentration".to_string()];
    let init_design: Vec<Vec<f64>> = valid_obs
        .iter()
        .map(|o| vec![1.0, o.concentration])
        .collect();
    let init_y: Vec<f64> = valid_obs.iter().map(|o| o.delta_qtc).collect();
    let init_subject_ids: Vec<usize> = valid_obs.iter().map(|o| o.subject_id).collect();
    let init_fit = fit_gls_random_intercept(init_columns, init_design, &init_y, &init_subject_ids)?;

    let mut beta: Vec2 = [init_fit.intercept, init_fit.slope];
    let sigma_b_sq_init = (init_fit.sigma_between * init_fit.sigma_between).max(1e-6);
    let mut d00 = sigma_b_sq_init;
    let mut d11 = (sigma_b_sq_init * 1e-4).max(1e-8);
    let mut d01 = 0.0f64;
    let mut sigma_sq = (init_fit.sigma_residual * init_fit.sigma_residual).max(1e-6);

    let mut final_a_inv: Mat2 = [[0.0, 0.0], [0.0, 0.0]];

    for _iter in 0..100 {
        let det_d = d00 * d11 - d01 * d01;
        if det_d <= 1e-14 {
            break;
        }
        let d_inv: Mat2 = [[d11 / det_d, -d01 / det_d], [-d01 / det_d, d00 / det_d]];
        let d_mat: Mat2 = [[d00, d01], [d01, d11]];

        let mut a_acc: Mat2 = [[0.0, 0.0], [0.0, 0.0]];
        let mut b_acc: Vec2 = [0.0, 0.0];
        let mut d_acc: Mat2 = [[0.0, 0.0], [0.0, 0.0]];
        let mut sigma_sq_acc = 0.0f64;

        let inv_sigma = 1.0 / sigma_sq;

        for s in &stats {
            let zz: Mat2 = [[s.ni, s.sx], [s.sx, s.sxx]];
            let m: Mat2 = [
                [
                    d_inv[0][0] + inv_sigma * zz[0][0],
                    d_inv[0][1] + inv_sigma * zz[0][1],
                ],
                [
                    d_inv[1][0] + inv_sigma * zz[1][0],
                    d_inv[1][1] + inv_sigma * zz[1][1],
                ],
            ];
            let det_m = m[0][0] * m[1][1] - m[0][1] * m[1][0];
            if det_m.abs() < 1e-14 {
                continue;
            }
            let m_inv: Mat2 = [
                [m[1][1] / det_m, -m[0][1] / det_m],
                [-m[1][0] / det_m, m[0][0] / det_m],
            ];

            // Zi' V_i^{-1} Zi via Woodbury: inv_sigma*ZZ - inv_sigma^2 * ZZ * M^{-1} * ZZ.
            let zz_minv = mat2_mul(zz, m_inv);
            let zz_minv_zz = mat2_mul(zz_minv, zz);
            let zvz: Mat2 = [
                [
                    inv_sigma * zz[0][0] - inv_sigma * inv_sigma * zz_minv_zz[0][0],
                    inv_sigma * zz[0][1] - inv_sigma * inv_sigma * zz_minv_zz[0][1],
                ],
                [
                    inv_sigma * zz[1][0] - inv_sigma * inv_sigma * zz_minv_zz[1][0],
                    inv_sigma * zz[1][1] - inv_sigma * inv_sigma * zz_minv_zz[1][1],
                ],
            ];

            let zy: Vec2 = [s.sy, s.sxy];
            let zz_minv_zy = mat2_vec(zz_minv, zy);
            let zvy: Vec2 = [
                inv_sigma * zy[0] - inv_sigma * inv_sigma * zz_minv_zy[0],
                inv_sigma * zy[1] - inv_sigma * inv_sigma * zz_minv_zy[1],
            ];

            for k in 0..2 {
                b_acc[k] += zvy[k];
                for l in 0..2 {
                    a_acc[k][l] += zvz[k][l];
                }
            }

            // ri = yi - Xi*beta, in sufficient-statistic form: Zi'ri = Zi'yi - Zi'Zi*beta.
            let zz_beta = mat2_vec(zz, beta);
            let zr: Vec2 = [zy[0] - zz_beta[0], zy[1] - zz_beta[1]];

            // b_i_hat = D * Zi' V_i^{-1} * ri = D * (Zi'V_i^{-1}yi - Zi'V_i^{-1}Xi*beta).
            let zvz_beta = mat2_vec(zvz, beta);
            let resid_term: Vec2 = [zvy[0] - zvz_beta[0], zvy[1] - zvz_beta[1]];
            let b_hat = mat2_vec(d_mat, resid_term);

            // Var(b_i | y) = D - D * Zi'V_i^{-1}Zi * D.
            let d_zvz = mat2_mul(d_mat, zvz);
            let d_zvz_d = mat2_mul(d_zvz, d_mat);
            let var_b: Mat2 = [
                [d00 - d_zvz_d[0][0], d01 - d_zvz_d[0][1]],
                [d01 - d_zvz_d[1][0], d11 - d_zvz_d[1][1]],
            ];

            for k in 0..2 {
                for l in 0..2 {
                    d_acc[k][l] += b_hat[k] * b_hat[l] + var_b[k][l];
                }
            }

            let beta_dot_zy = beta[0] * zy[0] + beta[1] * zy[1];
            let beta_zz_beta = beta[0] * (zz[0][0] * beta[0] + zz[0][1] * beta[1])
                + beta[1] * (zz[1][0] * beta[0] + zz[1][1] * beta[1]);
            let sum_r_sq = s.syy - 2.0 * beta_dot_zy + beta_zz_beta;

            let b_dot_zr = b_hat[0] * zr[0] + b_hat[1] * zr[1];
            let b_zz_b = b_hat[0] * (zz[0][0] * b_hat[0] + zz[0][1] * b_hat[1])
                + b_hat[1] * (zz[1][0] * b_hat[0] + zz[1][1] * b_hat[1]);
            let trace_var_zz = var_b[0][0] * zz[0][0]
                + var_b[0][1] * zz[1][0]
                + var_b[1][0] * zz[0][1]
                + var_b[1][1] * zz[1][1];

            sigma_sq_acc += sum_r_sq - 2.0 * b_dot_zr + b_zz_b + trace_var_zz;
        }

        let det_a = a_acc[0][0] * a_acc[1][1] - a_acc[0][1] * a_acc[1][0];
        if det_a.abs() < 1e-14 {
            break;
        }
        let a_inv: Mat2 = [
            [a_acc[1][1] / det_a, -a_acc[0][1] / det_a],
            [-a_acc[1][0] / det_a, a_acc[0][0] / det_a],
        ];
        let beta_new = mat2_vec(a_inv, b_acc);

        let n_subj_f = n_subjects as f64;
        let d00_new = (d_acc[0][0] / n_subj_f).max(1e-10);
        let d11_new = (d_acc[1][1] / n_subj_f).max(1e-10);
        let d01_raw = (d_acc[0][1] + d_acc[1][0]) / (2.0 * n_subj_f);
        let rho_raw = d01_raw / (d00_new * d11_new).sqrt();
        let rho_clipped = rho_raw.clamp(-0.999, 0.999);
        let d01_new = rho_clipped * (d00_new * d11_new).sqrt();

        let sigma_sq_new = (sigma_sq_acc / (n_total as f64)).max(1e-10);

        let delta = (beta_new[0] - beta[0]).abs()
            + (beta_new[1] - beta[1]).abs()
            + (d00_new - d00).abs()
            + (d11_new - d11).abs()
            + (d01_new - d01).abs()
            + (sigma_sq_new - sigma_sq).abs();

        beta = beta_new;
        d00 = d00_new;
        d11 = d11_new;
        d01 = d01_new;
        sigma_sq = sigma_sq_new;
        final_a_inv = a_inv;

        if delta < 1e-9 {
            break;
        }
    }

    let sigma_res = sigma_sq.sqrt();
    let sigma_between = d00.max(0.0).sqrt();
    let random_slope_sd = Some(d11.max(0.0).sqrt());
    let corr = if d00 > 0.0 && d11 > 0.0 {
        (d01 / (d00 * d11).sqrt()).clamp(-1.0, 1.0)
    } else {
        0.0
    };
    let random_effect_correlation = Some(corr);

    let residual_df = n_total.saturating_sub(2).max(1);
    let se_intercept = final_a_inv[0][0].max(0.0).sqrt();
    let se_slope = final_a_inv[1][1].max(0.0).sqrt();
    let cov_intercept_slope = final_a_inv[0][1];

    let t_stat = if se_slope > 0.0 {
        beta[1] / se_slope
    } else {
        0.0
    };
    let p_value_slope = two_sided_student_t_p_value(t_stat.abs(), residual_df);

    let mean_y = valid_obs.iter().map(|o| o.delta_qtc).sum::<f64>() / (n_total as f64);
    let total_ss: f64 = valid_obs
        .iter()
        .map(|o| (o.delta_qtc - mean_y).powi(2))
        .sum();
    let residual_ss: f64 = valid_obs
        .iter()
        .map(|o| (o.delta_qtc - (beta[0] + beta[1] * o.concentration)).powi(2))
        .sum();
    let r_squared = if total_ss > 1e-12 {
        (1.0 - residual_ss / total_ss).clamp(0.0, 1.0)
    } else {
        0.0
    };

    Ok(CqtModelFit {
        intercept: beta[0],
        slope: beta[1],
        se_intercept,
        se_slope,
        cov_intercept_slope,
        sigma_between,
        sigma_residual: sigma_res,
        residual_df,
        p_value_slope,
        r_squared,
        n_observations: n_total,
        n_subjects,
        fixed_effect_names: vec!["intercept".to_string(), "concentration".to_string()],
        fixed_effect_estimates: vec![beta[0], beta[1]],
        fixed_effect_cov: vec![
            vec![final_a_inv[0][0], final_a_inv[0][1]],
            vec![final_a_inv[1][0], final_a_inv[1][1]],
        ],
        random_slope_sd,
        random_effect_correlation,
    })
}

/// Computes prediction, standard error, confidence intervals, and regulatory ICH E14 outcome at a target concentration.
pub fn predict_cqt(
    fit: &CqtModelFit,
    concentration: f64,
    config: &CqtModelConfig,
) -> CqtPrediction {
    let pred = fit.intercept + fit.slope * concentration;
    let var_pred = fit.se_intercept.powi(2)
        + 2.0 * concentration * fit.cov_intercept_slope
        + concentration.powi(2) * fit.se_slope.powi(2);
    let se_pred = var_pred.max(0.0).sqrt();

    let t_crit = two_sided_t_critical_value(fit.residual_df, config.alpha * 2.0); // For 90% 2-sided CI, 2-tailed alpha = 0.10
    let ci_lower = pred - t_crit * se_pred;
    let ci_upper = pred + t_crit * se_pred;

    CqtPrediction {
        concentration,
        predicted_delta_qtc: pred,
        se_prediction: se_pred,
        ci_lower,
        ci_upper,
        ich_e14_negative: ci_upper < config.target_threshold_ms,
    }
}

/// Predicts the placebo-adjusted change from baseline ($\Delta\Delta\text{QTc}$) at a target concentration.
///
/// In the Garnett et al. (2018) White Paper framework, when fitting a model on baseline-adjusted $\Delta\text{QTc}$
/// with a placebo arm or placebo group, the placebo-corrected change from baseline at concentration $C$
/// is $\Delta\Delta\text{QTc}(C) = \widehat{\Delta\text{QTc}}(C) - \widehat{\Delta\text{QTc}}(0) = \hat{\beta}_1 C$.
///
/// If `include_intercept` is `true` (e.g. when fitting directly on pre-computed $\Delta\Delta\text{QTc}$ data
/// or testing an active-vs-placebo baseline difference), the prediction is $\hat{\beta}_0 + \hat{\beta}_1 C$.
pub fn predict_delta_delta_qtc(
    fit: &CqtModelFit,
    concentration: f64,
    config: &CqtModelConfig,
    include_intercept: bool,
) -> CqtPrediction {
    if include_intercept {
        predict_cqt(fit, concentration, config)
    } else {
        let pred = fit.slope * concentration;
        let se_pred = concentration.abs() * fit.se_slope;
        let t_crit = two_sided_t_critical_value(fit.residual_df, config.alpha * 2.0);
        let ci_lower = pred - t_crit * se_pred;
        let ci_upper = pred + t_crit * se_pred;

        CqtPrediction {
            concentration,
            predicted_delta_qtc: pred,
            se_prediction: se_pred,
            ci_lower,
            ci_upper,
            ich_e14_negative: ci_upper < config.target_threshold_ms,
        }
    }
}

/// Evaluates C-QT predictions at clinical geometric mean Cmax and optional supratherapeutic Cmax.
pub fn evaluate_cqt_at_cmax(
    fit: &CqtModelFit,
    therapeutic_cmax: f64,
    supratherapeutic_cmax: Option<f64>,
    config: &CqtModelConfig,
) -> (CqtPrediction, Option<CqtPrediction>) {
    let th_pred = predict_cqt(fit, therapeutic_cmax, config);
    let supra_pred = supratherapeutic_cmax.map(|c| predict_cqt(fit, c, config));
    (th_pred, supra_pred)
}

/// Evaluates placebo-corrected $\Delta\Delta\text{QTc}$ predictions at therapeutic and optional supratherapeutic Cmax.
pub fn evaluate_delta_delta_cmax(
    fit: &CqtModelFit,
    therapeutic_cmax: f64,
    supratherapeutic_cmax: Option<f64>,
    config: &CqtModelConfig,
    include_intercept: bool,
) -> (CqtPrediction, Option<CqtPrediction>) {
    let th_pred = predict_delta_delta_qtc(fit, therapeutic_cmax, config, include_intercept);
    let supra_pred =
        supratherapeutic_cmax.map(|c| predict_delta_delta_qtc(fit, c, config, include_intercept));
    (th_pred, supra_pred)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cqt_lme_recovers_known_simulation_parameters() {
        // True parameters: beta0 = 1.0, beta1 = 0.05, sigma_b = 2.0, sigma_res = 1.0
        let true_b0 = 1.0;
        let true_b1 = 0.05;
        let mut obs = Vec::new();

        let n_subjects = 10;
        let concs = vec![0.0, 10.0, 25.0, 50.0, 100.0];
        let subject_offsets = [-2.5, -1.8, -1.0, -0.4, 0.0, 0.2, 0.8, 1.2, 1.7, 2.0];

        for (s, &b_i) in subject_offsets.iter().enumerate().take(n_subjects) {
            for &c in &concs {
                let y = true_b0 + true_b1 * c + b_i;
                obs.push(CqtObservation {
                    subject_id: s,
                    concentration: c,
                    delta_qtc: y,
                    time: None,
                });
            }
        }

        let fit = fit_cqt_model(&obs, &CqtModelConfig::default()).expect("fit succeeds");
        assert!((fit.intercept - true_b0).abs() < 0.1);
        assert!((fit.slope - true_b1).abs() < 0.01);
        assert!(fit.sigma_between > 1.0);
        assert!(fit.p_value_slope < 0.001);
        assert_eq!(fit.fixed_effect_names, vec!["intercept", "concentration"]);
        assert!(fit.random_slope_sd.is_none());

        let config = CqtModelConfig::default();
        let pred = predict_cqt(&fit, 100.0, &config);
        assert!((pred.predicted_delta_qtc - 6.0).abs() < 0.2);
        assert!(pred.ich_e14_negative); // Predicted upper CI < 10.0 ms
    }

    /// Structural regression test for the fixed config-threshold bug: `predict_cqt`
    /// must actually read `config.target_threshold_ms` rather than a hardcoded `10.0`
    /// literal, so the same fit/concentration must be able to flip `ich_e14_negative`
    /// purely by changing the configured threshold.
    #[test]
    fn ich_e14_decision_respects_configured_threshold() {
        let true_b0 = 1.0;
        let true_b1 = 0.05;
        let mut obs = Vec::new();
        let subject_offsets = [-1.0, -0.5, 0.0, 0.5, 1.0];
        for (s, &b_i) in subject_offsets.iter().enumerate() {
            for &c in &[0.0, 25.0, 50.0, 75.0, 100.0] {
                obs.push(CqtObservation {
                    subject_id: s,
                    concentration: c,
                    delta_qtc: true_b0 + true_b1 * c + b_i,
                    time: None,
                });
            }
        }
        let fit = fit_cqt_model(&obs, &CqtModelConfig::default()).expect("fit succeeds");

        let strict_config = CqtModelConfig {
            target_threshold_ms: 3.0,
            ..CqtModelConfig::default()
        };
        let lenient_config = CqtModelConfig {
            target_threshold_ms: 15.0,
            ..CqtModelConfig::default()
        };
        let strict_pred = predict_cqt(&fit, 100.0, &strict_config);
        let lenient_pred = predict_cqt(&fit, 100.0, &lenient_config);

        assert_eq!(
            strict_pred.ci_upper, lenient_pred.ci_upper,
            "CI itself is threshold-independent"
        );
        assert!(
            !strict_pred.ich_e14_negative,
            "a 3ms threshold should be exceeded by this ~6ms effect"
        );
        assert!(
            lenient_pred.ich_e14_negative,
            "a 15ms threshold should not be exceeded by this ~6ms effect"
        );
        assert_ne!(strict_pred.ich_e14_negative, lenient_pred.ich_e14_negative);

        // Same structural proof via predict_delta_delta_qtc's no-intercept branch.
        let dd_strict = predict_delta_delta_qtc(&fit, 100.0, &strict_config, false);
        let dd_lenient = predict_delta_delta_qtc(&fit, 100.0, &lenient_config, false);
        assert_ne!(dd_strict.ich_e14_negative, dd_lenient.ich_e14_negative);
    }

    #[test]
    fn categorical_time_covariate_adds_dummy_columns_and_absorbs_diurnal_drift() {
        // Diurnal placebo drift that would otherwise bias the slope if pooled with
        // concentration alone; categorical time dummies should absorb it, leaving the
        // recovered slope close to truth.
        let true_b1 = 0.04;
        let times = [0.0, 4.0, 8.0];
        let diurnal = [0.0, 3.0, -2.0]; // large drift relative to the drug effect
        let mut obs = Vec::new();
        for s in 0..12usize {
            let b_i = ((s as f64) - 5.5) * 0.1;
            for (&t, &drift) in times.iter().zip(diurnal.iter()) {
                let c = 20.0 * (s % 4) as f64;
                obs.push(CqtObservation {
                    subject_id: s,
                    concentration: c,
                    delta_qtc: 1.0 + true_b1 * c + drift + b_i,
                    time: Some(t),
                });
            }
        }

        let config = CqtModelConfig {
            time_covariate: TimeCovariateMode::Categorical {
                bin_tolerance_hours: 0.5,
            },
            ..CqtModelConfig::default()
        };
        let fit = fit_cqt_model(&obs, &config).expect("fit succeeds");
        assert_eq!(fit.fixed_effect_names.len(), 4); // intercept, concentration, 2 time dummies
        assert!(fit
            .fixed_effect_names
            .contains(&"concentration".to_string()));
        assert!((fit.slope - true_b1).abs() < 0.01);
    }

    #[test]
    fn categorical_time_covariate_requires_time_on_every_observation() {
        let obs = vec![
            CqtObservation {
                subject_id: 0,
                concentration: 0.0,
                delta_qtc: 1.0,
                time: Some(0.0),
            },
            CqtObservation {
                subject_id: 0,
                concentration: 10.0,
                delta_qtc: 1.5,
                time: None,
            },
            CqtObservation {
                subject_id: 1,
                concentration: 0.0,
                delta_qtc: 0.9,
                time: Some(0.0),
            },
            CqtObservation {
                subject_id: 1,
                concentration: 10.0,
                delta_qtc: 1.6,
                time: Some(1.0),
            },
        ];
        let config = CqtModelConfig {
            time_covariate: TimeCovariateMode::Categorical {
                bin_tolerance_hours: 0.5,
            },
            ..CqtModelConfig::default()
        };
        assert!(fit_cqt_model(&obs, &config).is_err());
    }

    #[test]
    fn random_slope_and_categorical_time_combination_is_rejected() {
        let obs = vec![
            CqtObservation {
                subject_id: 0,
                concentration: 0.0,
                delta_qtc: 1.0,
                time: Some(0.0),
            },
            CqtObservation {
                subject_id: 0,
                concentration: 10.0,
                delta_qtc: 1.5,
                time: Some(1.0),
            },
            CqtObservation {
                subject_id: 1,
                concentration: 0.0,
                delta_qtc: 0.9,
                time: Some(0.0),
            },
            CqtObservation {
                subject_id: 1,
                concentration: 10.0,
                delta_qtc: 1.6,
                time: Some(1.0),
            },
        ];
        let config = CqtModelConfig {
            random_slope: true,
            time_covariate: TimeCovariateMode::Categorical {
                bin_tolerance_hours: 0.5,
            },
            ..CqtModelConfig::default()
        };
        let err = fit_cqt_model(&obs, &config).unwrap_err();
        assert!(err.contains("random_slope"));
    }

    #[test]
    fn random_slope_recovers_known_subject_specific_sensitivity() {
        // True population parameters plus subject-specific random slope draws with a
        // real between-subject slope variance, so a random-intercept-only model would
        // under-report se_slope relative to the true generative process.
        let true_b0 = 2.0;
        let true_b1 = 0.06;
        let n_subjects = 30usize;
        let concs = [0.0, 20.0, 40.0, 60.0, 80.0, 100.0];
        // Deterministic pseudo-random subject effects (avoid a new RNG dependency).
        let mut obs = Vec::new();
        for s in 0..n_subjects {
            let u = ((s as f64) * 0.6180339887) % 1.0; // low-discrepancy sequence in [0,1)
            let b0_i = (u - 0.5) * 3.0; // intercept offset in [-1.5, 1.5]
            let b1_i = ((u * 7.0) % 1.0 - 0.5) * 0.02; // slope offset in [-0.01, 0.01]
            for &c in &concs {
                obs.push(CqtObservation {
                    subject_id: s,
                    concentration: c,
                    delta_qtc: true_b0 + b0_i + (true_b1 + b1_i) * c,
                    time: None,
                });
            }
        }

        let config = CqtModelConfig {
            random_slope: true,
            ..CqtModelConfig::default()
        };
        let fit = fit_cqt_model(&obs, &config).expect("random-slope fit succeeds");

        assert!(
            (fit.intercept - true_b0).abs() < 0.3,
            "intercept={}",
            fit.intercept
        );
        assert!((fit.slope - true_b1).abs() < 0.01, "slope={}", fit.slope);
        assert!(fit.random_slope_sd.is_some());
        assert!(fit.random_slope_sd.unwrap() > 0.0);
        assert!(fit.random_effect_correlation.is_some());
        let rho = fit.random_effect_correlation.unwrap();
        assert!((-1.0..=1.0).contains(&rho));
    }
}
