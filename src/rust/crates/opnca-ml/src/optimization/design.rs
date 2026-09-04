//! Sampling-design optimization comparing gradient-based, finite-difference, and grid search methods.
//!
//! Evaluates continuous sampling schedules to minimize exposure estimation error
//! while preventing point collisions.
//!
//! ## Prior-driven, metric-weighted proposal (issue #36)
//!
//! [`propose_sampling_design`] generalizes the original AUC-only, single-parameter-set
//! optimizer below into a utility that takes one or more *prior* PK parameter
//! scenarios (e.g. scaled from preclinical/IVIVE estimates), an explicit sample-count
//! constraint, and a weighting over which exposure metrics matter
//! ([`SamplingObjectiveWeights`]). This is a pharmacokinetically-specialized
//! composition of established ideas, not a new optimal-design concept: NCA-targeted
//! sampling-time optimization dates to D'Argenio & Katz (1983,
//! doi:10.1007/BF01058960) and Hughes et al. (2019, doi:10.1111/jphp.13154), and
//! general-purpose optimal-design software (PFIM, PopED) already implements richer
//! ED-optimality criteria over multi-compartment models that this module does not
//! reproduce or benchmark against. See `docs/guide/17_optimal_sampling_design.md` for
//! the full comparison. The Cmax-proximity and terminal-spread objective terms below
//! are documented smooth *proxies* chosen for differentiability, not a unique or
//! canonical formulation of "captures the peak" / "estimates the terminal slope well."

use std::time::Instant;

use ndarray::Array1;
use serde::{Deserialize, Serialize};

use crate::differentiable::exposure::linear_auc_sensitivity;
use crate::differentiable::pk_sensitivity::{one_compartment_sensitivities, OneCompParameters};
use crate::MlError;

/// Configuration for sampling-design optimization.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DesignOptimizationConfig {
    pub max_iterations: usize,
    pub learning_rate: f64,
    pub min_time: f64,
    pub max_time: f64,
    pub min_spacing: f64,
    pub spacing_penalty_weight: f64,
    pub tolerance: f64,
    /// Gaussian-kernel bandwidth (time units) for the soft Cmax-proximity objective
    /// term (see [`SamplingObjectiveWeights::cmax`]). Smaller values require a sample
    /// closer to the analytic Tmax to reduce the loss; larger values relax how close
    /// a "peak-capturing" sample must be to count.
    pub cmax_kernel_bandwidth: f64,
    /// Time after which sample points are (softly) treated as terminal-phase, for the
    /// terminal-spread objective term (see
    /// [`SamplingObjectiveWeights::terminal_spread`]). A single scalar shared across
    /// every prior scenario passed to [`propose_sampling_design`] in one call — not
    /// derived per-scenario from each prior's own predicted half-life. This is a
    /// documented v1 simplification (see [`DesignOptimizationConfig::with_bounds`]),
    /// not a claim that one terminal window is correct for every scenario.
    pub terminal_phase_gate_time: f64,
    /// Softness (time units) of the sigmoid gate separating "terminal" from
    /// "non-terminal" sample points for the terminal-spread objective term.
    pub terminal_gate_softness: f64,
}

impl Default for DesignOptimizationConfig {
    fn default() -> Self {
        Self {
            max_iterations: 100,
            learning_rate: 0.05,
            min_time: 0.0,
            max_time: 24.0,
            min_spacing: 0.25,
            spacing_penalty_weight: 0.01,
            tolerance: 1e-5,
            cmax_kernel_bandwidth: 0.5,
            terminal_phase_gate_time: 12.0,
            terminal_gate_softness: 2.4,
        }
    }
}

impl DesignOptimizationConfig {
    /// Builds a config whose composite-objective fields (Cmax kernel bandwidth,
    /// terminal-phase gate time/softness) scale with the given time bounds instead of
    /// inheriting [`Default`]'s fixed 0-24h assumption. Other fields keep their plain
    /// defaults; override them afterward if needed.
    pub fn with_bounds(min_time: f64, max_time: f64, min_spacing: f64) -> Self {
        let span = (max_time - min_time).max(1e-6);
        Self {
            min_time,
            max_time,
            min_spacing,
            cmax_kernel_bandwidth: min_spacing.max(span * 0.02),
            terminal_phase_gate_time: min_time + 0.5 * span,
            terminal_gate_softness: (span * 0.1).max(1e-3),
            ..Self::default()
        }
    }
}

/// Weights selecting which exposure-metric estimation-quality terms contribute to the
/// composite sampling-design objective ([`evaluate_composite_design_loss_and_gradient`]).
/// A weight of `0.0` removes that term from the objective entirely (not merely
/// down-weights it to negligible), so e.g. `{ auc: 1.0, cmax: 0.0, terminal_spread: 0.0 }`
/// (the default) optimizes purely for AUC-estimation accuracy, matching the original
/// AUC-only optimizer's behavior exactly.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SamplingObjectiveWeights {
    /// Weight on squared relative error of trapezoidal AUC(0-inf) estimated from the
    /// candidate sample times vs. the scenario's closed-form true AUC.
    pub auc: f64,
    /// Weight on the Gaussian-kernel soft-proximity term rewarding a sample time near
    /// the scenario's analytic Tmax/Cmax.
    pub cmax: f64,
    /// Weight on the sigmoid-gated weighted-variance term rewarding spread among
    /// sample times in the (soft) terminal-phase window — a D-optimality-flavored
    /// proxy for terminal-slope estimation precision.
    pub terminal_spread: f64,
}

impl Default for SamplingObjectiveWeights {
    fn default() -> Self {
        Self {
            auc: 1.0,
            cmax: 0.0,
            terminal_spread: 0.0,
        }
    }
}

/// Telemetry and results of design optimization.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DesignOptimizationResult {
    pub optimal_times: Vec<f64>,
    pub initial_loss: f64,
    pub final_loss: f64,
    pub iterations: usize,
    pub function_evaluations: usize,
    pub gradient_evaluations: usize,
    pub duration_ms: f64,
    pub method: String,
}

/// A proposed sampling design plus, per prior scenario, how well the optimized design
/// is expected to recover that scenario's true AUC/Cmax and how spread its (soft)
/// terminal-phase samples are.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SamplingDesignProposal {
    pub optimal_times: Vec<f64>,
    pub optimization: DesignOptimizationResult,
    pub per_scenario_diagnostics: Vec<ScenarioDiagnostic>,
}

/// Per-prior-scenario diagnostics for a proposed design, evaluated at the optimizer's
/// final sample times.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ScenarioDiagnostic {
    pub true_auc: f64,
    pub achieved_auc: f64,
    pub auc_relative_error: f64,
    pub true_tmax: f64,
    pub true_cmax: f64,
    /// Gaussian-kernel soft-selected concentration near this scenario's true Tmax,
    /// evaluated at the optimized sample times — the same proxy quantity the Cmax
    /// objective term minimizes the squared error of. Not the trapezoidal-observed
    /// Cmax an actual NCA run on this design would report; a design-quality proxy.
    pub achieved_cmax_proxy: f64,
    /// Weighted variance of the (softly) terminal-phase-gated sample times at the
    /// optimized design — one scenario-independent value, repeated per scenario for
    /// convenient tabular display. Larger is better (more terminal spread).
    pub terminal_spread: f64,
}

/// Closed-form AUC(0-inf) for a 1-compartment model: `dose * F / CL`. Route-independent
/// — absorption rate `ka` changes the shape and Tmax/Cmax of the curve but not its
/// total area, so this holds for both IV bolus and first-order oral absorption.
pub fn analytic_auc_inf(params: &OneCompParameters) -> f64 {
    params.dose * params.bioavailability / params.clearance
}

/// Closed-form (Tmax, Cmax) for a 1-compartment model.
///
/// IV bolus (`ka: None`): the peak is at `t=0`, `Cmax = dose*F/V`.
/// First-order oral absorption (`ka: Some(_)`): `Tmax = ln(ka/ke)/(ka-ke)` with
/// `ke = CL/V` (the standard 1-compartment extravascular result), except in the
/// limiting case `|ka-ke| < 1e-5` (matching the threshold used elsewhere in this
/// module for the same near-flip-flop condition), where `Tmax = 1/ka`. `Cmax` is then
/// evaluated at that `Tmax` via the same closed form used everywhere else in this
/// crate ([`one_compartment_sensitivities`]), so the two formulas can never drift
/// apart.
pub fn analytic_tmax_cmax(params: &OneCompParameters) -> Result<(f64, f64), MlError> {
    if params.dose <= 0.0 || params.clearance <= 0.0 || params.volume <= 0.0 {
        return Err(MlError::InvalidRequest(
            "dose, clearance, and volume must be strictly positive".into(),
        ));
    }
    let ke = params.clearance / params.volume;
    let d = params.dose;
    let f = params.bioavailability;
    let v = params.volume;

    match params.ka {
        None => Ok((0.0, d * f / v)),
        Some(ka) => {
            if ka <= 0.0 {
                return Err(MlError::InvalidRequest(
                    "ka must be strictly positive".into(),
                ));
            }
            let diff = ka - ke;
            let tmax = if diff.abs() < 1e-5 {
                1.0 / ka
            } else {
                (ka / ke).ln() / diff
            };
            let tmax = tmax.max(0.0);
            let times = Array1::from_vec(vec![tmax]);
            let (conc, _) = one_compartment_sensitivities(&times, params)?;
            Ok((tmax, conc[0]))
        }
    }
}

fn compute_dc_dt(t: f64, params: &OneCompParameters) -> f64 {
    if t <= 0.0 {
        return 0.0;
    }
    let ke = params.clearance / params.volume;
    let d = params.dose;
    let f = params.bioavailability;
    let v = params.volume;

    match params.ka {
        None => -ke * (d * f / v) * (-ke * t).exp(),
        Some(ka) => {
            let diff = ka - ke;
            if diff.abs() < 1e-5 {
                (d * f * ka / v) * (1.0 - ka * t) * (-ka * t).exp()
            } else {
                let amp = d * f * ka / (v * diff);
                amp * (-ke * (-ke * t).exp() + ka * (-ka * t).exp())
            }
        }
    }
}

/// AUC-estimation-error loss/gradient term, factored out of
/// [`evaluate_design_loss_and_gradient`] so it can be reused, unmodified, by the
/// multi-scenario composite objective.
fn auc_term_loss_and_gradient(
    times: &Array1<f64>,
    true_auc: f64,
    params: &OneCompParameters,
) -> Result<(f64, Array1<f64>), MlError> {
    let k = times.len();
    let (conc, _) = one_compartment_sensitivities(times, params)?;
    let mut sampled_auc = 0.0;
    for i in 0..k - 1 {
        let dt = times[i + 1] - times[i];
        if dt > 0.0 {
            sampled_auc += 0.5 * dt * (conc[i] + conc[i + 1]);
        }
    }

    let auc_err = sampled_auc - true_auc;
    let loss = auc_err * auc_err;

    let mut grad = Array1::zeros(k);
    let t_2d = times.clone().into_shape_with_order((1, k)).unwrap();
    let c_2d = conc.clone().into_shape_with_order((1, k)).unwrap();
    let u_2d = ndarray::Array2::from_elem((1, k), true);
    let exp_sens = linear_auc_sensitivity(&t_2d, &c_2d, &u_2d)?;

    for i in 0..k {
        let d_auc_dti = exp_sens.wrt_time[[0, i]];
        let d_auc_dci = exp_sens.wrt_concentration[[0, i]];
        let dc_dt = compute_dc_dt(times[i], params);
        let total_d_auc_dti = d_auc_dti + d_auc_dci * dc_dt;
        grad[i] += 2.0 * auc_err * total_d_auc_dti;
    }

    Ok((loss, grad))
}

/// Collision-avoidance spacing-penalty loss/gradient term, factored out of
/// [`evaluate_design_loss_and_gradient`].
fn spacing_penalty_loss_and_gradient(
    times: &Array1<f64>,
    config: &DesignOptimizationConfig,
) -> (f64, Array1<f64>) {
    let k = times.len();
    let mut loss = 0.0;
    let mut grad = Array1::zeros(k);
    for i in 0..k - 1 {
        let dt = (times[i + 1] - times[i]).max(1e-4);
        loss += config.spacing_penalty_weight / (dt * dt);
        let d_dt = -2.0 * config.spacing_penalty_weight / (dt * dt * dt);
        grad[i] -= d_dt;
        grad[i + 1] += d_dt;
    }
    (loss, grad)
}

/// Gaussian-kernel soft selection of concentration near `t_star`. Returns
/// `(c_soft, per-point weights, weight sum)`; the weights/sum are returned alongside
/// so callers computing the gradient don't need to recompute them.
fn soft_selected_concentration(
    times: &Array1<f64>,
    conc: &Array1<f64>,
    t_star: f64,
    bandwidth: f64,
) -> (f64, Array1<f64>, f64) {
    let h = bandwidth.max(1e-6);
    let k = times.len();
    let mut w = Array1::<f64>::zeros(k);
    let mut wsum = 0.0;
    for i in 0..k {
        let dt = times[i] - t_star;
        let wi = (-(dt * dt) / (2.0 * h * h)).exp();
        w[i] = wi;
        wsum += wi;
    }
    let wsum_safe = wsum.max(1e-12);
    let mut s = 0.0;
    for i in 0..k {
        s += w[i] * conc[i];
    }
    (s / wsum_safe, w, wsum_safe)
}

/// Cmax-proximity loss/gradient term: rewards having sample times close to the
/// scenario's analytic Tmax via a smooth Gaussian-kernel soft-selection of the
/// concentration nearest that time, compared against the true Cmax. Differentiated
/// through both the kernel weights and the sampled concentration (quotient rule).
fn cmax_term_loss_and_gradient(
    times: &Array1<f64>,
    params: &OneCompParameters,
    config: &DesignOptimizationConfig,
) -> Result<(f64, Array1<f64>), MlError> {
    let (t_star, c_star) = analytic_tmax_cmax(params)?;
    let (conc, _) = one_compartment_sensitivities(times, params)?;
    let (c_soft, w, wsum) =
        soft_selected_concentration(times, &conc, t_star, config.cmax_kernel_bandwidth);
    let err = c_soft - c_star;
    let loss = err * err;

    let h = config.cmax_kernel_bandwidth.max(1e-6);
    let k = times.len();
    let s_val = c_soft * wsum;
    let mut grad = Array1::zeros(k);
    for i in 0..k {
        let dt = times[i] - t_star;
        let dw_dti = w[i] * (-dt / (h * h));
        let dc_dt_i = compute_dc_dt(times[i], params);
        let ds_dti = dw_dti * conc[i] + w[i] * dc_dt_i;
        let dcsoft_dti = (ds_dti * wsum - s_val * dw_dti) / (wsum * wsum);
        grad[i] = 2.0 * err * dcsoft_dti;
    }
    Ok((loss, grad))
}

/// Sigmoid soft-gate weights marking which sample times count as "terminal phase" for
/// the terminal-spread objective term. Returns `(per-point gate weights, weight sum)`.
fn terminal_gate_weights(
    times: &Array1<f64>,
    config: &DesignOptimizationConfig,
) -> (Array1<f64>, f64) {
    let t_gate = config.terminal_phase_gate_time;
    let s = config.terminal_gate_softness.max(1e-6);
    let k = times.len();
    let mut g = Array1::<f64>::zeros(k);
    for i in 0..k {
        let z = (times[i] - t_gate) / s;
        g[i] = 1.0 / (1.0 + (-z).exp());
    }
    let gsum = g.sum().max(1e-8);
    (g, gsum)
}

/// Weighted variance of the (softly) terminal-gated sample times. Returns
/// `(variance, per-point gate weights, weight sum, weighted mean)`; the gate weights
/// are returned alongside since [`terminal_spread_term_loss_and_gradient`]'s gradient
/// needs them.
fn terminal_weighted_variance_value(
    times: &Array1<f64>,
    config: &DesignOptimizationConfig,
) -> (f64, Array1<f64>, f64, f64) {
    let (g, gsum) = terminal_gate_weights(times, config);
    let k = times.len();
    let mut tbar = 0.0;
    for i in 0..k {
        tbar += g[i] * times[i];
    }
    tbar /= gsum;
    let mut var_num = 0.0;
    for i in 0..k {
        let d = times[i] - tbar;
        var_num += g[i] * d * d;
    }
    (var_num / gsum, g, gsum, tbar)
}

/// Terminal-spread loss/gradient term. `loss = 1/(var+eps)` so maximizing the weighted
/// variance of terminal-gated sample times (a D-optimality-flavored proxy for
/// terminal-slope estimation precision, since simple-linear-regression slope variance
/// is inversely proportional to the spread of the regressor) minimizes this loss.
///
/// The gradient simplifies because `sum_i g_i*(t_i - tbar) = 0` identically (the
/// defining property of a weighted mean), which eliminates the `d(tbar)/dt_i` cross
/// term from the full derivative — see the module's differential test for a
/// finite-difference cross-check of this simplification.
fn terminal_spread_term_loss_and_gradient(
    times: &Array1<f64>,
    config: &DesignOptimizationConfig,
) -> (f64, Array1<f64>) {
    let (var, g, gsum, tbar) = terminal_weighted_variance_value(times, config);
    let eps = 1e-6;
    let loss = 1.0 / (var + eps);

    let s = config.terminal_gate_softness.max(1e-6);
    let k = times.len();
    let var_num = var * gsum;
    let denom = (var + eps) * (var + eps);
    let mut grad = Array1::zeros(k);
    for i in 0..k {
        let dg_dti = g[i] * (1.0 - g[i]) / s;
        let d = times[i] - tbar;
        let dv_dti = dg_dti * d * d + 2.0 * g[i] * d;
        let dvar_dti = (dv_dti * gsum - var_num * dg_dti) / (gsum * gsum);
        grad[i] = -dvar_dti / denom;
    }
    (loss, grad)
}

/// Evaluates design loss and exact analytical gradients w.r.t. sampling times.
///
/// Objective: $L(t) = (\text{AUC}_{\text{sampled}}(t) - \text{AUC}_{\text{true}})^2 + \lambda \sum \frac{1}{\Delta t_i + \epsilon}$
pub fn evaluate_design_loss_and_gradient(
    times: &Array1<f64>,
    true_auc: f64,
    params: &OneCompParameters,
    config: &DesignOptimizationConfig,
) -> Result<(f64, Array1<f64>), MlError> {
    let k = times.len();
    if k < 2 {
        return Err(MlError::InvalidRequest(
            "design must have at least 2 time points".into(),
        ));
    }

    let (auc_loss, auc_grad) = auc_term_loss_and_gradient(times, true_auc, params)?;
    let (spacing_loss, spacing_grad) = spacing_penalty_loss_and_gradient(times, config);
    Ok((auc_loss + spacing_loss, auc_grad + spacing_grad))
}

/// Composite multi-scenario, multi-metric design loss and gradient (issue #36).
///
/// AUC and Cmax-proximity terms are evaluated per prior `scenario` (each has its own
/// true AUC/Tmax/Cmax) and averaged, so the result is the *mean* loss across the
/// supplied priors — a robust-to-uncertainty design, not a worst-case/minimax one.
/// The terminal-spread term depends only on `times`/`config` (not on any scenario's
/// own parameters — see [`DesignOptimizationConfig::terminal_phase_gate_time`]'s
/// documented v1 simplification) and is applied once, not averaged. The spacing
/// penalty is likewise scenario-independent and applied once. A weight of exactly
/// `0.0` skips that term's (nontrivial) computation entirely, not just its
/// contribution — so `SamplingObjectiveWeights::default()` costs the same as the
/// original AUC-only path.
pub fn evaluate_composite_design_loss_and_gradient(
    times: &Array1<f64>,
    scenarios: &[OneCompParameters],
    weights: &SamplingObjectiveWeights,
    config: &DesignOptimizationConfig,
) -> Result<(f64, Array1<f64>), MlError> {
    let k = times.len();
    if k < 2 {
        return Err(MlError::InvalidRequest(
            "design must have at least 2 time points".into(),
        ));
    }
    if scenarios.is_empty() {
        return Err(MlError::InvalidRequest(
            "at least one prior PK scenario is required".into(),
        ));
    }

    let mut scenario_loss_sum = 0.0;
    let mut scenario_grad_sum = Array1::<f64>::zeros(k);

    for params in scenarios {
        if weights.auc != 0.0 {
            let true_auc = analytic_auc_inf(params);
            let (l, g) = auc_term_loss_and_gradient(times, true_auc, params)?;
            scenario_loss_sum += weights.auc * l;
            scenario_grad_sum += &(weights.auc * &g);
        }
        if weights.cmax != 0.0 {
            let (l, g) = cmax_term_loss_and_gradient(times, params, config)?;
            scenario_loss_sum += weights.cmax * l;
            scenario_grad_sum += &(weights.cmax * &g);
        }
    }

    let n = scenarios.len() as f64;
    let mut total_loss = scenario_loss_sum / n;
    let mut total_grad = scenario_grad_sum.mapv(|x| x / n);

    if weights.terminal_spread != 0.0 {
        let (l, g) = terminal_spread_term_loss_and_gradient(times, config);
        total_loss += weights.terminal_spread * l;
        total_grad += &(weights.terminal_spread * &g);
    }

    let (spacing_loss, spacing_grad) = spacing_penalty_loss_and_gradient(times, config);
    total_loss += spacing_loss;
    total_grad += &spacing_grad;

    Ok((total_loss, total_grad))
}

/// One shared projected-Adam update step: applies the moment update to interior points
/// then re-projects onto the bounds/spacing constraints (endpoints pinned to
/// `min_time`/`max_time`, interior points kept at least `min_spacing` apart). Shared,
/// byte-for-byte, by every optimizer in this module so the projection logic can't
/// silently drift between them.
#[allow(clippy::too_many_arguments)]
fn adam_step_and_project(
    times: &mut Array1<f64>,
    grad: &Array1<f64>,
    m: &mut Array1<f64>,
    v: &mut Array1<f64>,
    iter: usize,
    config: &DesignOptimizationConfig,
) {
    let k = times.len();
    let beta1: f64 = 0.9;
    let beta2: f64 = 0.999;
    let eps = 1e-8;

    for i in 1..k - 1 {
        m[i] = beta1 * m[i] + (1.0 - beta1) * grad[i];
        v[i] = beta2 * v[i] + (1.0 - beta2) * grad[i] * grad[i];

        let m_hat: f64 = m[i] / (1.0 - beta1.powi(iter as i32));
        let v_hat: f64 = v[i] / (1.0 - beta2.powi(iter as i32));

        times[i] -= config.learning_rate * m_hat / (v_hat.sqrt() + eps);
    }

    times[0] = config.min_time;
    for i in 1..k {
        times[i] = times[i].max(times[i - 1] + config.min_spacing);
    }
    let last = k - 1;
    times[last] = times[last].min(config.max_time);
}

/// Optimizes sampling times using projected gradient descent with analytical gradients.
pub fn optimize_sampling_design_gradient(
    initial_times: &[f64],
    true_auc: f64,
    params: &OneCompParameters,
    config: &DesignOptimizationConfig,
) -> Result<DesignOptimizationResult, MlError> {
    let start = Instant::now();
    let k = initial_times.len();
    let mut times = Array1::from_vec(initial_times.to_vec());

    let (initial_loss, _) = evaluate_design_loss_and_gradient(&times, true_auc, params, config)?;
    let mut current_loss = initial_loss;
    let mut fn_evals = 1;
    let mut grad_evals = 1;
    let mut iters = 0;

    let mut m = Array1::<f64>::zeros(k);
    let mut v = Array1::<f64>::zeros(k);

    for iter in 1..=config.max_iterations {
        iters = iter;
        let (loss, grad) = evaluate_design_loss_and_gradient(&times, true_auc, params, config)?;
        fn_evals += 1;
        grad_evals += 1;

        if (loss - current_loss).abs() < config.tolerance && iter > 5 {
            current_loss = loss;
            break;
        }
        current_loss = loss;

        adam_step_and_project(&mut times, &grad, &mut m, &mut v, iter, config);
    }

    let duration_ms = start.elapsed().as_secs_f64() * 1000.0;

    Ok(DesignOptimizationResult {
        optimal_times: times.to_vec(),
        initial_loss,
        final_loss: current_loss,
        iterations: iters,
        function_evaluations: fn_evals,
        gradient_evaluations: grad_evals,
        duration_ms,
        method: "analytical_gradient_adam".into(),
    })
}

/// Optimizes sampling times using central finite differences for gradients.
pub fn optimize_sampling_design_finite_difference(
    initial_times: &[f64],
    true_auc: f64,
    params: &OneCompParameters,
    config: &DesignOptimizationConfig,
) -> Result<DesignOptimizationResult, MlError> {
    let start = Instant::now();
    let k = initial_times.len();
    let mut times = Array1::from_vec(initial_times.to_vec());

    let (initial_loss, _) = evaluate_design_loss_and_gradient(&times, true_auc, params, config)?;
    let mut current_loss = initial_loss;
    let mut fn_evals = 1;
    let mut grad_evals = 0;
    let mut iters = 0;
    let h = 1e-5;

    let mut m = Array1::<f64>::zeros(k);
    let mut v = Array1::<f64>::zeros(k);

    for iter in 1..=config.max_iterations {
        iters = iter;
        let mut fd_grad = Array1::zeros(k);

        for i in 1..k - 1 {
            let mut t_plus = times.clone();
            let mut t_minus = times.clone();
            t_plus[i] += h;
            t_minus[i] -= h;

            let (l_plus, _) = evaluate_design_loss_and_gradient(&t_plus, true_auc, params, config)?;
            let (l_minus, _) =
                evaluate_design_loss_and_gradient(&t_minus, true_auc, params, config)?;
            fn_evals += 2;

            fd_grad[i] = (l_plus - l_minus) / (2.0 * h);
        }
        grad_evals += 1;

        let (loss, _) = evaluate_design_loss_and_gradient(&times, true_auc, params, config)?;
        fn_evals += 1;

        if (loss - current_loss).abs() < config.tolerance && iter > 5 {
            current_loss = loss;
            break;
        }
        current_loss = loss;

        adam_step_and_project(&mut times, &fd_grad, &mut m, &mut v, iter, config);
    }

    let duration_ms = start.elapsed().as_secs_f64() * 1000.0;

    Ok(DesignOptimizationResult {
        optimal_times: times.to_vec(),
        initial_loss,
        final_loss: current_loss,
        iterations: iters,
        function_evaluations: fn_evals,
        gradient_evaluations: grad_evals,
        duration_ms,
        method: "finite_difference_adam".into(),
    })
}

/// Optimizes sampling times against the multi-scenario, multi-metric composite
/// objective ([`evaluate_composite_design_loss_and_gradient`]) using its exact
/// analytical gradient. Structurally identical to
/// [`optimize_sampling_design_gradient`] (same Adam loop via
/// [`adam_step_and_project`]), generalized to the composite objective.
pub fn optimize_composite_sampling_design(
    initial_times: &[f64],
    scenarios: &[OneCompParameters],
    weights: &SamplingObjectiveWeights,
    config: &DesignOptimizationConfig,
) -> Result<DesignOptimizationResult, MlError> {
    let start = Instant::now();
    let k = initial_times.len();
    let mut times = Array1::from_vec(initial_times.to_vec());

    let (initial_loss, _) =
        evaluate_composite_design_loss_and_gradient(&times, scenarios, weights, config)?;
    let mut current_loss = initial_loss;
    let mut fn_evals = 1;
    let mut grad_evals = 1;
    let mut iters = 0;

    let mut m = Array1::<f64>::zeros(k);
    let mut v = Array1::<f64>::zeros(k);

    for iter in 1..=config.max_iterations {
        iters = iter;
        let (loss, grad) =
            evaluate_composite_design_loss_and_gradient(&times, scenarios, weights, config)?;
        fn_evals += 1;
        grad_evals += 1;

        if (loss - current_loss).abs() < config.tolerance && iter > 5 {
            current_loss = loss;
            break;
        }
        current_loss = loss;

        adam_step_and_project(&mut times, &grad, &mut m, &mut v, iter, config);
    }

    let duration_ms = start.elapsed().as_secs_f64() * 1000.0;

    Ok(DesignOptimizationResult {
        optimal_times: times.to_vec(),
        initial_loss,
        final_loss: current_loss,
        iterations: iters,
        function_evaluations: fn_evals,
        gradient_evaluations: grad_evals,
        duration_ms,
        method: "composite_analytical_gradient_adam".into(),
    })
}

/// Generates a starting design of `n_samples` points spanning
/// `[config.min_time, config.max_time]`: the first point is pinned at `min_time`, the
/// last at `max_time`, and interior points are geometrically (log-)spaced between
/// them so early, rapidly-changing absorption/distribution times get denser starting
/// coverage than the flatter terminal tail. This is only a starting point for the
/// gradient optimizer, not itself an optimality claim; monotonic `min_spacing` is
/// enforced afterward as a safety net (the optimizer's own per-iteration projection
/// would fix a violation anyway, but a monotonic start avoids a degenerate first
/// step).
fn generate_initial_guess(n_samples: usize, config: &DesignOptimizationConfig) -> Vec<f64> {
    let min_t = config.min_time;
    let max_t = config.max_time;

    if n_samples <= 1 {
        return vec![min_t];
    }
    if n_samples == 2 {
        return vec![min_t, max_t];
    }

    let mut times = vec![min_t];
    let log_start = (min_t + config.min_spacing).max(1e-3).ln();
    let candidate_log_end = max_t.max(log_start.exp() + config.min_spacing).ln();
    for i in 1..n_samples - 1 {
        let frac = i as f64 / (n_samples - 1) as f64;
        times.push((log_start + frac * (candidate_log_end - log_start)).exp());
    }
    times.push(max_t);

    for i in 1..times.len() {
        if times[i] < times[i - 1] + config.min_spacing {
            times[i] = times[i - 1] + config.min_spacing;
        }
    }
    times
}

/// Proposes optimal sampling times from one or more prior PK parameter scenarios
/// (issue #36).
///
/// `scenarios` represents prior expectations for the PK parameters — e.g. several
/// plausible `(CL, V, ka)` combinations scaled from preclinical or IVIVE estimates —
/// and the returned design minimizes the *mean* composite loss
/// ([`evaluate_composite_design_loss_and_gradient`]) across all of them, i.e. a design
/// robust to which scenario turns out to be closest to the truth, not a design
/// optimized for one point estimate or a worst-case guarantee. `n_samples` is an
/// explicit constraint (the returned design always has exactly this many points);
/// `weights` selects which exposure metrics the design should prioritize capturing
/// well (see [`SamplingObjectiveWeights`]).
pub fn propose_sampling_design(
    scenarios: &[OneCompParameters],
    n_samples: usize,
    weights: &SamplingObjectiveWeights,
    config: &DesignOptimizationConfig,
) -> Result<SamplingDesignProposal, MlError> {
    if scenarios.is_empty() {
        return Err(MlError::InvalidRequest(
            "at least one prior PK scenario is required".into(),
        ));
    }
    if n_samples < 2 {
        return Err(MlError::InvalidRequest(
            "n_samples must be at least 2".into(),
        ));
    }
    for params in scenarios {
        // Validates dose/CL/V/ka up front via the shared closed-form helper, so a bad
        // scenario fails fast with a clear message rather than deep inside the
        // optimizer loop.
        analytic_tmax_cmax(params)?;
    }

    let initial_times = generate_initial_guess(n_samples, config);
    let optimization =
        optimize_composite_sampling_design(&initial_times, scenarios, weights, config)?;

    let times = Array1::from_vec(optimization.optimal_times.clone());
    let (terminal_spread_value, _, _, _) = terminal_weighted_variance_value(&times, config);

    let mut per_scenario_diagnostics = Vec::with_capacity(scenarios.len());
    for params in scenarios {
        let true_auc = analytic_auc_inf(params);
        let (conc, _) = one_compartment_sensitivities(&times, params)?;
        let mut achieved_auc = 0.0;
        for i in 0..times.len() - 1 {
            let dt = times[i + 1] - times[i];
            if dt > 0.0 {
                achieved_auc += 0.5 * dt * (conc[i] + conc[i + 1]);
            }
        }
        let (true_tmax, true_cmax) = analytic_tmax_cmax(params)?;
        let (achieved_cmax_proxy, _, _) =
            soft_selected_concentration(&times, &conc, true_tmax, config.cmax_kernel_bandwidth);
        let auc_relative_error = if true_auc.abs() > 1e-12 {
            (achieved_auc - true_auc).abs() / true_auc.abs()
        } else {
            f64::NAN
        };

        per_scenario_diagnostics.push(ScenarioDiagnostic {
            true_auc,
            achieved_auc,
            auc_relative_error,
            true_tmax,
            true_cmax,
            achieved_cmax_proxy,
            terminal_spread: terminal_spread_value,
        });
    }

    Ok(SamplingDesignProposal {
        optimal_times: optimization.optimal_times.clone(),
        optimization,
        per_scenario_diagnostics,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gradient_design_optimizer_reduces_loss_and_matches_fd_direction() {
        let initial_times = vec![0.0, 1.0, 5.0, 10.0, 24.0];
        let params = OneCompParameters {
            dose: 100.0,
            clearance: 5.0,
            volume: 20.0,
            ka: Some(1.5),
            bioavailability: 1.0,
        };

        let true_auc = 20.0;
        let config = DesignOptimizationConfig {
            max_iterations: 40,
            learning_rate: 0.1,
            ..Default::default()
        };

        let grad_res =
            optimize_sampling_design_gradient(&initial_times, true_auc, &params, &config).unwrap();
        let fd_res =
            optimize_sampling_design_finite_difference(&initial_times, true_auc, &params, &config)
                .unwrap();

        assert!(
            grad_res.final_loss <= grad_res.initial_loss,
            "Initial loss: {}, Final loss: {}",
            grad_res.initial_loss,
            grad_res.final_loss
        );
        assert!(fd_res.final_loss <= fd_res.initial_loss);

        assert!(grad_res.function_evaluations < fd_res.function_evaluations);
    }

    fn bolus_params() -> OneCompParameters {
        OneCompParameters {
            dose: 100.0,
            clearance: 5.0,
            volume: 20.0,
            ka: None,
            bioavailability: 1.0,
        }
    }

    fn oral_params() -> OneCompParameters {
        OneCompParameters {
            dose: 100.0,
            clearance: 5.0,
            volume: 20.0,
            ka: Some(1.5),
            bioavailability: 1.0,
        }
    }

    #[test]
    fn analytic_auc_inf_matches_fine_grid_trapezoidal_integration() {
        for params in [bolus_params(), oral_params()] {
            let analytic = analytic_auc_inf(&params);
            let times: Vec<f64> = (0..200_000).map(|i| i as f64 * 0.001).collect();
            let times = Array1::from_vec(times);
            let (conc, _) = one_compartment_sensitivities(&times, &params).unwrap();
            let mut numeric = 0.0;
            for i in 0..times.len() - 1 {
                numeric += 0.5 * (times[i + 1] - times[i]) * (conc[i] + conc[i + 1]);
            }
            let relative_error = (analytic - numeric).abs() / analytic;
            assert!(
                relative_error < 1e-3,
                "analytic={analytic}, numeric_partial={numeric}, rel_err={relative_error}"
            );
        }
    }

    #[test]
    fn analytic_tmax_cmax_bolus_peak_at_zero() {
        let params = bolus_params();
        let (tmax, cmax) = analytic_tmax_cmax(&params).unwrap();
        assert_eq!(tmax, 0.0);
        assert!((cmax - params.dose * params.bioavailability / params.volume).abs() < 1e-9);
    }

    #[test]
    fn analytic_tmax_cmax_oral_matches_fine_grid_argmax() {
        let params = oral_params();
        let (tmax, cmax) = analytic_tmax_cmax(&params).unwrap();

        let times: Vec<f64> = (0..50_000).map(|i| i as f64 * 0.001).collect();
        let times = Array1::from_vec(times);
        let (conc, _) = one_compartment_sensitivities(&times, &params).unwrap();
        let (argmax_i, &max_c) = conc
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap();
        let numeric_tmax = times[argmax_i];

        assert!(
            (tmax - numeric_tmax).abs() < 0.01,
            "tmax={tmax}, numeric={numeric_tmax}"
        );
        assert!(
            (cmax - max_c).abs() / max_c < 1e-3,
            "cmax={cmax}, numeric_max={max_c}"
        );
    }

    #[test]
    fn analytic_tmax_cmax_oral_limiting_case_ka_near_ke() {
        let mut params = oral_params();
        params.ka = Some(params.clearance / params.volume + 1e-7);
        let result = analytic_tmax_cmax(&params);
        assert!(result.is_ok());
        let (tmax, cmax) = result.unwrap();
        assert!(tmax.is_finite() && tmax > 0.0);
        assert!(cmax.is_finite() && cmax > 0.0);
    }

    #[test]
    fn composite_objective_at_default_weights_matches_auc_only_objective() {
        let times = Array1::from_vec(vec![0.0, 1.0, 5.0, 10.0, 24.0]);
        let params = oral_params();
        let config = DesignOptimizationConfig::default();
        let weights = SamplingObjectiveWeights::default();

        let true_auc = analytic_auc_inf(&params);
        let (single_loss, single_grad) =
            evaluate_design_loss_and_gradient(&times, true_auc, &params, &config).unwrap();
        let (composite_loss, composite_grad) = evaluate_composite_design_loss_and_gradient(
            &times,
            std::slice::from_ref(&params),
            &weights,
            &config,
        )
        .unwrap();

        assert!((single_loss - composite_loss).abs() < 1e-10);
        for i in 0..single_grad.len() {
            assert!(
                (single_grad[i] - composite_grad[i]).abs() < 1e-10,
                "grad[{i}]: single={}, composite={}",
                single_grad[i],
                composite_grad[i]
            );
        }
    }

    #[test]
    fn cmax_and_terminal_terms_match_finite_differences() {
        let times = Array1::from_vec(vec![0.1, 0.5, 1.0, 3.0, 8.0, 16.0, 24.0]);
        let params = oral_params();
        let config = DesignOptimizationConfig::with_bounds(0.0, 24.0, 0.25);
        let h = 1e-6;

        let (_, cmax_grad) = cmax_term_loss_and_gradient(&times, &params, &config).unwrap();
        let (_, terminal_grad) = terminal_spread_term_loss_and_gradient(&times, &config);

        for i in 1..times.len() - 1 {
            let mut t_plus = times.clone();
            let mut t_minus = times.clone();
            t_plus[i] += h;
            t_minus[i] -= h;

            let (l_plus, _) = cmax_term_loss_and_gradient(&t_plus, &params, &config).unwrap();
            let (l_minus, _) = cmax_term_loss_and_gradient(&t_minus, &params, &config).unwrap();
            let fd = (l_plus - l_minus) / (2.0 * h);
            assert!(
                (cmax_grad[i] - fd).abs() < 1e-4 * cmax_grad[i].abs().max(1.0),
                "cmax grad[{i}] analytical={}, fd={}",
                cmax_grad[i],
                fd
            );

            let (l_plus, _) = terminal_spread_term_loss_and_gradient(&t_plus, &config);
            let (l_minus, _) = terminal_spread_term_loss_and_gradient(&t_minus, &config);
            let fd = (l_plus - l_minus) / (2.0 * h);
            assert!(
                (terminal_grad[i] - fd).abs() < 1e-4 * terminal_grad[i].abs().max(1.0),
                "terminal grad[{i}] analytical={}, fd={}",
                terminal_grad[i],
                fd
            );
        }
    }

    #[test]
    fn propose_sampling_design_returns_n_samples_points_within_bounds() {
        let scenarios = vec![bolus_params(), oral_params()];
        let weights = SamplingObjectiveWeights {
            auc: 1.0,
            cmax: 0.5,
            terminal_spread: 0.25,
        };
        let config = DesignOptimizationConfig::with_bounds(0.0, 24.0, 0.25);

        let proposal = propose_sampling_design(&scenarios, 6, &weights, &config).unwrap();
        assert_eq!(proposal.optimal_times.len(), 6);
        assert_eq!(proposal.per_scenario_diagnostics.len(), 2);
        assert!((proposal.optimal_times[0] - config.min_time).abs() < 1e-9);
        assert!(proposal.optimal_times[5] <= config.max_time + 1e-6);
        for w in proposal.optimal_times.windows(2) {
            assert!(w[1] - w[0] >= config.min_spacing - 1e-6);
        }
        assert!(proposal.optimization.final_loss.is_finite());
    }

    #[test]
    fn propose_sampling_design_cmax_weight_moves_a_sample_toward_tmax() {
        let scenarios = vec![oral_params()];
        let config = DesignOptimizationConfig::with_bounds(0.0, 24.0, 0.25);
        let (true_tmax, _) = analytic_tmax_cmax(&oral_params()).unwrap();

        let auc_only =
            propose_sampling_design(&scenarios, 5, &SamplingObjectiveWeights::default(), &config)
                .unwrap();
        let with_cmax = propose_sampling_design(
            &scenarios,
            5,
            &SamplingObjectiveWeights {
                auc: 1.0,
                cmax: 5.0,
                terminal_spread: 0.0,
            },
            &config,
        )
        .unwrap();

        let closest = |times: &[f64]| {
            times
                .iter()
                .map(|t| (t - true_tmax).abs())
                .fold(f64::INFINITY, f64::min)
        };

        assert!(
            closest(&with_cmax.optimal_times) <= closest(&auc_only.optimal_times) + 1e-6,
            "auc_only closest={}, with_cmax closest={}",
            closest(&auc_only.optimal_times),
            closest(&with_cmax.optimal_times)
        );
    }

    #[test]
    fn propose_sampling_design_rejects_empty_scenarios_and_too_few_samples() {
        let config = DesignOptimizationConfig::default();
        let weights = SamplingObjectiveWeights::default();
        assert!(propose_sampling_design(&[], 5, &weights, &config).is_err());
        assert!(propose_sampling_design(&[oral_params()], 1, &weights, &config).is_err());
    }
}
