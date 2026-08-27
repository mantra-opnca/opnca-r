//! Riemannian geometry and optimization on the sampling schedule simplex.
//!
//! Models the domain of strictly ordered sampling schedules
//! $$ \Omega = \{ \mathbf{t} \in \mathbb{R}^K \mid t_{\min} < t_1 < t_2 < \dots < t_d < t_{\max} \} $$
//! as a Riemannian manifold equipped with a barrier-induced Hessian metric.
//!
//! Under this metric, domain boundaries are at infinite geodesic distance, naturally
//! preventing point collapse without heuristic penalty terms.

use std::time::Instant;

use ndarray::Array1;

use crate::differentiable::OneCompParameters;
use crate::optimization::design::{
    evaluate_design_loss_and_gradient, DesignOptimizationConfig, DesignOptimizationResult,
};
use crate::MlError;

/// Riemannian manifold representation of the ordered sampling simplex.
#[derive(Debug, Clone, PartialEq)]
pub struct SamplingSimplexManifold {
    pub min_time: f64,
    pub max_time: f64,
    pub dimension: usize,
}

impl SamplingSimplexManifold {
    /// Creates a new sampling simplex manifold for `dimension` interior time points.
    pub fn new(min_time: f64, max_time: f64, dimension: usize) -> Result<Self, MlError> {
        if max_time <= min_time {
            return Err(MlError::InvalidRequest(
                "max_time must be strictly greater than min_time".into(),
            ));
        }
        if dimension == 0 {
            return Err(MlError::InvalidRequest(
                "dimension must be at least 1".into(),
            ));
        }
        Ok(Self {
            min_time,
            max_time,
            dimension,
        })
    }

    /// Verifies if a set of interior time points strictly lies in the manifold interior.
    pub fn is_interior(&self, interior_times: &[f64]) -> bool {
        if interior_times.len() != self.dimension {
            return false;
        }
        let mut prev = self.min_time;
        for &t in interior_times {
            if t <= prev {
                return false;
            }
            prev = t;
        }
        prev < self.max_time
    }

    /// Computes intervals $\Delta t_i = t_{i+1} - t_i$ for $i = 0, \dots, d$.
    pub fn intervals(&self, interior_times: &[f64]) -> Result<Vec<f64>, MlError> {
        if !self.is_interior(interior_times) {
            return Err(MlError::InvalidRequest(
                "points must strictly lie in the simplex interior".into(),
            ));
        }
        let d = self.dimension;
        let mut deltas = Vec::with_capacity(d + 1);
        deltas.push(interior_times[0] - self.min_time);
        for i in 0..d - 1 {
            deltas.push(interior_times[i + 1] - interior_times[i]);
        }
        deltas.push(self.max_time - interior_times[d - 1]);
        Ok(deltas)
    }

    /// Evaluates the log-barrier potential $\psi(\mathbf{t}) = -\sum_{i=0}^d \ln(t_{i+1} - t_i)$.
    pub fn barrier_potential(&self, interior_times: &[f64]) -> Result<f64, MlError> {
        let deltas = self.intervals(interior_times)?;
        let mut psi = 0.0;
        for dt in deltas {
            psi -= dt.ln();
        }
        Ok(psi)
    }

    /// Computes the diagonal and super-diagonal of the tridiagonal Hessian metric tensor $g_{ij}(\mathbf{t}) = \nabla^2 \psi(\mathbf{t})$.
    ///
    /// Returns `(diag, super_diag)` where:
    /// - `diag[i] = 1/dt_i^2 + 1/dt_{i+1}^2`
    /// - `super_diag[i] = -1/dt_{i+1}^2`
    pub fn tridiagonal_metric_elements(
        &self,
        interior_times: &[f64],
    ) -> Result<(Vec<f64>, Vec<f64>), MlError> {
        let deltas = self.intervals(interior_times)?;
        let d = self.dimension;
        let mut diag = Vec::with_capacity(d);
        let mut super_diag = Vec::with_capacity(d.saturating_sub(1));

        for i in 0..d {
            let dt_left = deltas[i];
            let dt_right = deltas[i + 1];
            diag.push(1.0 / (dt_left * dt_left) + 1.0 / (dt_right * dt_right));
            if i < d - 1 {
                super_diag.push(-1.0 / (dt_right * dt_right));
            }
        }
        Ok((diag, super_diag))
    }

    /// Solves $g(\mathbf{t}) \mathbf{v} = \mathbf{w}$ in $O(d)$ time using the Thomas algorithm.
    ///
    /// The Hessian metric $g$ is symmetric, tridiagonal, and strictly positive definite.
    pub fn solve_riemannian_gradient(
        &self,
        interior_times: &[f64],
        euclidean_grad: &[f64],
    ) -> Result<Vec<f64>, MlError> {
        let d = self.dimension;
        if euclidean_grad.len() != d {
            return Err(MlError::InvalidRequest(
                "gradient dimension mismatch".into(),
            ));
        }

        let (diag, super_diag) = self.tridiagonal_metric_elements(interior_times)?;

        let mut c_prime = vec![0.0; d - 1];
        let mut d_prime = vec![0.0; d];

        if d == 1 {
            return Ok(vec![euclidean_grad[0] / diag[0]]);
        }

        // Forward elimination
        c_prime[0] = super_diag[0] / diag[0];
        d_prime[0] = euclidean_grad[0] / diag[0];

        for i in 1..d {
            let m = diag[i] - super_diag[i - 1] * c_prime[i - 1];
            if i < d - 1 {
                c_prime[i] = super_diag[i] / m;
            }
            d_prime[i] = (euclidean_grad[i] - super_diag[i - 1] * d_prime[i - 1]) / m;
        }

        // Backward substitution
        let mut v = vec![0.0; d];
        v[d - 1] = d_prime[d - 1];
        for i in (0..d - 1).rev() {
            v[i] = d_prime[i] - c_prime[i] * v[i + 1];
        }

        Ok(v)
    }

    /// Retracts a tangent step $\mathbf{v}$ onto the manifold $\Omega$ while strictly enforcing $t_{i+1} > t_i$.
    pub fn retract(
        &self,
        interior_times: &[f64],
        tangent_step: &[f64],
        step_size: f64,
    ) -> Result<Vec<f64>, MlError> {
        let d = self.dimension;
        let deltas = self.intervals(interior_times)?;

        // Find max allowable step alpha \in (0, 1] to prevent any delta from collapsing
        let mut max_alpha = 1.0;
        let min_margin = 1e-4;

        for i in 0..=d {
            let v_left = if i == 0 { 0.0 } else { tangent_step[i - 1] };
            let v_right = if i == d { 0.0 } else { tangent_step[i] };
            let rate = v_right - v_left;
            let current_dt = deltas[i];

            if rate < 0.0 {
                // Interval is shrinking: dt + alpha * step_size * rate >= min_margin
                let allowable = (current_dt - min_margin) / (-rate * step_size);
                if allowable > 0.0 && allowable < max_alpha {
                    max_alpha = allowable;
                }
            }
        }

        let effective_step = step_size * max_alpha * 0.9;
        let mut new_times = Vec::with_capacity(d);
        for i in 0..d {
            new_times.push(interior_times[i] + effective_step * tangent_step[i]);
        }

        Ok(new_times)
    }

    /// Converts unconstrained log-gap coordinates $\boldsymbol{\delta} \in \mathbb{R}^{d+1}$ to ordered simplex times.
    #[allow(clippy::needless_range_loop)]
    pub fn from_log_gaps(&self, log_gaps: &[f64]) -> Result<Vec<f64>, MlError> {
        let d = self.dimension;
        if log_gaps.len() != d + 1 {
            return Err(MlError::InvalidRequest(
                "log_gaps must have length dimension + 1".into(),
            ));
        }

        let max_val = log_gaps.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let mut sum_exp = 0.0;
        let mut exp_vals = Vec::with_capacity(d + 1);
        for &val in log_gaps {
            let e = (val - max_val).exp();
            exp_vals.push(e);
            sum_exp += e;
        }

        let total_span = self.max_time - self.min_time;
        let mut times = Vec::with_capacity(d);
        let mut cumulative = self.min_time;

        for i in 0..d {
            let dt = total_span * (exp_vals[i] / sum_exp);
            cumulative += dt;
            times.push(cumulative);
        }

        Ok(times)
    }

    /// Converts ordered simplex times to centered log-gap coordinates $\boldsymbol{\delta} \in \mathbb{R}^{d+1}$.
    pub fn to_log_gaps(&self, interior_times: &[f64]) -> Result<Vec<f64>, MlError> {
        let deltas = self.intervals(interior_times)?;
        let log_vals: Vec<f64> = deltas.iter().map(|&dt| dt.ln()).collect();
        let mean = log_vals.iter().sum::<f64>() / log_vals.len() as f64;
        Ok(log_vals.into_iter().map(|v| v - mean).collect())
    }

    /// Transforms Euclidean time gradient $\nabla_{\mathbf{t}} \mathcal{L}$ into log-gap gradient $\nabla_{\boldsymbol{\delta}} \mathcal{L}$ via the Jacobian chain rule.
    #[allow(clippy::needless_range_loop)]
    pub fn log_gap_gradient(
        &self,
        interior_times: &[f64],
        time_grad: &[f64],
    ) -> Result<Vec<f64>, MlError> {
        let d = self.dimension;
        let deltas = self.intervals(interior_times)?;
        let total_span = self.max_time - self.min_time;

        // p_i = dt_i / total_span
        let p: Vec<f64> = deltas.iter().map(|&dt| dt / total_span).collect();

        // dt_i/ddelta_j = total_span * p_i * (delta_{ij} - p_j)
        // t_k = min_time + \sum_{i=0}^{k-1} dt_i
        // dt_k/ddelta_j = \sum_{i=0}^{k-1} dt_i/ddelta_j
        let mut grad_delta = vec![0.0; d + 1];

        for j in 0..=d {
            let mut sum_j = 0.0;
            for k in 0..d {
                let mut d_tk_d_deltaj = 0.0;
                for i in 0..=k {
                    let d_dti_d_deltaj =
                        total_span * p[i] * (if i == j { 1.0 } else { 0.0 } - p[j]);
                    d_tk_d_deltaj += d_dti_d_deltaj;
                }
                sum_j += time_grad[k] * d_tk_d_deltaj;
            }
            grad_delta[j] = sum_j;
        }

        Ok(grad_delta)
    }
}

/// Optimizes sampling design using Riemannian Gradient Descent with Thomas-algorithm metric inversion.
pub fn optimize_sampling_design_riemannian(
    initial_times: &[f64],
    true_auc: f64,
    params: &OneCompParameters,
    config: &DesignOptimizationConfig,
) -> Result<DesignOptimizationResult, MlError> {
    let start = Instant::now();
    let k = initial_times.len();
    if k < 3 {
        return Err(MlError::InvalidRequest(
            "Design requires at least 3 points".into(),
        ));
    }

    let min_t = initial_times[0];
    let max_t = initial_times[k - 1];
    let d = k - 2;

    let manifold = SamplingSimplexManifold::new(min_t, max_t, d)?;
    let mut interior = initial_times[1..k - 1].to_vec();

    let mut full_times = Array1::from_vec(initial_times.to_vec());
    let (initial_loss, _) =
        evaluate_design_loss_and_gradient(&full_times, true_auc, params, config)?;
    let mut current_loss = initial_loss;
    let mut fn_evals = 1;
    let mut grad_evals = 1;
    let mut iters = 0;

    for iter in 1..=config.max_iterations {
        iters = iter;
        for i in 0..d {
            full_times[i + 1] = interior[i];
        }

        let (loss, full_grad) =
            evaluate_design_loss_and_gradient(&full_times, true_auc, params, config)?;
        fn_evals += 1;
        grad_evals += 1;

        if (loss - current_loss).abs() < config.tolerance && iter > 5 {
            current_loss = loss;
            break;
        }
        current_loss = loss;

        let euclidean_interior_grad: Vec<f64> = (0..d).map(|i| full_grad[i + 1]).collect();

        // Compute Riemannian natural gradient direction via O(d) Thomas solve: v = - g^{-1} grad
        let natural_grad =
            manifold.solve_riemannian_gradient(&interior, &euclidean_interior_grad)?;
        let tangent_step: Vec<f64> = natural_grad.into_iter().map(|g| -g).collect();

        // Retract step onto the manifold
        interior = manifold.retract(&interior, &tangent_step, config.learning_rate)?;
    }

    for i in 0..d {
        full_times[i + 1] = interior[i];
    }

    let duration_ms = start.elapsed().as_secs_f64() * 1000.0;

    Ok(DesignOptimizationResult {
        optimal_times: full_times.to_vec(),
        initial_loss,
        final_loss: current_loss,
        iterations: iters,
        function_evaluations: fn_evals,
        gradient_evaluations: grad_evals,
        duration_ms,
        method: "riemannian_simplex_descent".into(),
    })
}

/// Optimizes sampling design using unconstrained optimization in the Log-Gap Diffeomorphic Coordinate Chart.
pub fn optimize_sampling_design_diffeomorphic(
    initial_times: &[f64],
    true_auc: f64,
    params: &OneCompParameters,
    config: &DesignOptimizationConfig,
) -> Result<DesignOptimizationResult, MlError> {
    let start = Instant::now();
    let k = initial_times.len();
    if k < 3 {
        return Err(MlError::InvalidRequest(
            "Design requires at least 3 points".into(),
        ));
    }

    let min_t = initial_times[0];
    let max_t = initial_times[k - 1];
    let d = k - 2;

    let manifold = SamplingSimplexManifold::new(min_t, max_t, d)?;
    let interior = initial_times[1..k - 1].to_vec();
    let mut log_gaps = manifold.to_log_gaps(&interior)?;

    let mut full_times = Array1::from_vec(initial_times.to_vec());
    let (initial_loss, _) =
        evaluate_design_loss_and_gradient(&full_times, true_auc, params, config)?;
    let mut current_loss = initial_loss;
    let mut fn_evals = 1;
    let mut grad_evals = 1;
    let mut iters = 0;

    // Adam optimizer in log-gap coordinates
    let mut m = vec![0.0; d + 1];
    let mut v = vec![0.0; d + 1];
    let beta1: f64 = 0.9;
    let beta2: f64 = 0.999;
    let eps = 1e-8;

    for iter in 1..=config.max_iterations {
        iters = iter;
        let interior_times = manifold.from_log_gaps(&log_gaps)?;
        for i in 0..d {
            full_times[i + 1] = interior_times[i];
        }

        let (loss, full_grad) =
            evaluate_design_loss_and_gradient(&full_times, true_auc, params, config)?;
        fn_evals += 1;
        grad_evals += 1;

        if (loss - current_loss).abs() < config.tolerance && iter > 5 {
            current_loss = loss;
            break;
        }
        current_loss = loss;

        let euclidean_interior_grad: Vec<f64> = (0..d).map(|i| full_grad[i + 1]).collect();
        let grad_delta = manifold.log_gap_gradient(&interior_times, &euclidean_interior_grad)?;

        for j in 0..=d {
            m[j] = beta1 * m[j] + (1.0 - beta1) * grad_delta[j];
            v[j] = beta2 * v[j] + (1.0 - beta2) * grad_delta[j] * grad_delta[j];

            let m_hat = m[j] / (1.0 - beta1.powi(iter as i32));
            let v_hat = v[j] / (1.0 - beta2.powi(iter as i32));

            log_gaps[j] -= config.learning_rate * m_hat / (v_hat.sqrt() + eps);
        }
    }

    let final_interior = manifold.from_log_gaps(&log_gaps)?;
    for i in 0..d {
        full_times[i + 1] = final_interior[i];
    }

    let duration_ms = start.elapsed().as_secs_f64() * 1000.0;

    Ok(DesignOptimizationResult {
        optimal_times: full_times.to_vec(),
        initial_loss,
        final_loss: current_loss,
        iterations: iters,
        function_evaluations: fn_evals,
        gradient_evaluations: grad_evals,
        duration_ms,
        method: "diffeomorphic_log_gap_adam".into(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn thomas_solver_matches_dense_inverse() {
        let manifold = SamplingSimplexManifold::new(0.0, 24.0, 4).unwrap();
        let times = vec![1.0, 4.0, 8.0, 16.0];
        let grad = vec![2.0, -1.0, 3.0, 0.5];

        let v_thomas = manifold.solve_riemannian_gradient(&times, &grad).unwrap();

        // Construct dense matrix and check g * v == grad
        let (diag, super_diag) = manifold.tridiagonal_metric_elements(&times).unwrap();
        let d = 4;
        let mut dense = vec![vec![0.0; d]; d];
        for i in 0..d {
            dense[i][i] = diag[i];
            if i < d - 1 {
                dense[i][i + 1] = super_diag[i];
                dense[i + 1][i] = super_diag[i];
            }
        }

        // Multiply dense * v_thomas
        let mut g_v = vec![0.0; d];
        for i in 0..d {
            for j in 0..d {
                g_v[i] += dense[i][j] * v_thomas[j];
            }
        }

        for i in 0..d {
            assert!(
                (g_v[i] - grad[i]).abs() < 1e-10,
                "Component {i} mismatch: g_v={}, grad={}",
                g_v[i],
                grad[i]
            );
        }
    }

    #[test]
    fn log_gap_roundtrip_is_exact() {
        let manifold = SamplingSimplexManifold::new(0.0, 24.0, 3).unwrap();
        let original_times = vec![2.0, 6.0, 14.0];
        let log_gaps = manifold.to_log_gaps(&original_times).unwrap();
        let recovered_times = manifold.from_log_gaps(&log_gaps).unwrap();

        for i in 0..3 {
            assert!((recovered_times[i] - original_times[i]).abs() < 1e-12);
        }
    }

    #[test]
    fn riemannian_and_diffeomorphic_optimizers_reduce_loss() {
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
            max_iterations: 30,
            learning_rate: 0.1,
            ..Default::default()
        };

        let res_riemann =
            optimize_sampling_design_riemannian(&initial_times, true_auc, &params, &config)
                .unwrap();
        let res_diff =
            optimize_sampling_design_diffeomorphic(&initial_times, true_auc, &params, &config)
                .unwrap();

        assert!(res_riemann.final_loss <= res_riemann.initial_loss);
        assert!(res_diff.final_loss <= res_diff.initial_loss);

        // Verify points strictly ordered without collisions
        let mut prev = 0.0;
        for &t in &res_riemann.optimal_times {
            assert!(t >= prev);
            prev = t;
        }
    }
}
