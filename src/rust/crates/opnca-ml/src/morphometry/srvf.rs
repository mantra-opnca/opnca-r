//! Square Root Velocity Function (SRVF) and elastic shape analysis.
//!
//! Provides the mathematical foundation for decoupling phase (biological time warping)
//! and amplitude/shape morphology on concentration-time trajectories under the
//! Fisher-Rao / SRVF Riemannian framework (Srivastava et al.).

#![allow(clippy::needless_range_loop)]

use serde::{Deserialize, Serialize};

/// Discrete representation of an elastic functional curve.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ElasticCurve {
    pub time_grid: Vec<f64>,
    pub values: Vec<f64>,
}

impl ElasticCurve {
    /// Create an elastic curve from sampled time and value vectors.
    pub fn new(time_grid: Vec<f64>, values: Vec<f64>) -> Self {
        assert_eq!(
            time_grid.len(),
            values.len(),
            "time_grid and values must have identical lengths"
        );
        assert!(time_grid.len() >= 2, "curve must have at least 2 points");
        Self { time_grid, values }
    }

    /// Resample the curve onto a uniform grid with `num_points` points on `[t_min, t_max]`.
    pub fn resample_uniform(&self, num_points: usize) -> Self {
        assert!(num_points >= 2);
        let t_min = self.time_grid[0];
        let t_max = *self.time_grid.last().unwrap();
        let span = (t_max - t_min).max(1e-12);

        let mut uniform_t = Vec::with_capacity(num_points);
        let mut uniform_v = Vec::with_capacity(num_points);

        for i in 0..num_points {
            let t = t_min + (i as f64 / (num_points - 1) as f64) * span;
            uniform_t.push(t);
            uniform_v.push(self.evaluate_at(t));
        }

        Self {
            time_grid: uniform_t,
            values: uniform_v,
        }
    }

    /// Continuous linear interpolation evaluation.
    pub fn evaluate_at(&self, t: f64) -> f64 {
        let n = self.time_grid.len();
        if t <= self.time_grid[0] {
            return self.values[0];
        }
        if t >= self.time_grid[n - 1] {
            return self.values[n - 1];
        }

        let idx = match self
            .time_grid
            .binary_search_by(|probe| probe.partial_cmp(&t).unwrap())
        {
            Ok(exact) => return self.values[exact],
            Err(insertion) => insertion - 1,
        };

        let t0 = self.time_grid[idx];
        let t1 = self.time_grid[idx + 1];
        let dt = (t1 - t0).max(1e-12);
        let alpha = (t - t0) / dt;
        (1.0 - alpha) * self.values[idx] + alpha * self.values[idx + 1]
    }

    /// Compute the continuous first derivative of the curve.
    pub fn derivative(&self) -> Vec<f64> {
        let n = self.time_grid.len();
        let mut deriv = vec![0.0; n];
        if n < 2 {
            return deriv;
        }

        for i in 0..(n - 1) {
            let dt = (self.time_grid[i + 1] - self.time_grid[i]).max(1e-12);
            deriv[i] = (self.values[i + 1] - self.values[i]) / dt;
        }
        deriv[n - 1] = deriv[n - 2];

        deriv
    }

    /// Compute the Square Root Velocity Function (SRVF):
    /// q(t) = sign(f'(t)) * sqrt(|f'(t)|)
    pub fn to_srvf(&self) -> SrvfRepresentation {
        let deriv = self.derivative();
        let srvf_values: Vec<f64> = deriv
            .iter()
            .map(|&d| {
                if d.abs() < 1e-15 {
                    0.0
                } else {
                    d.signum() * d.abs().sqrt()
                }
            })
            .collect();

        SrvfRepresentation {
            time_grid: self.time_grid.clone(),
            q_values: srvf_values,
            initial_value: self.values[0],
        }
    }
}

/// Square Root Velocity Function (SRVF) representation on a discrete time grid.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SrvfRepresentation {
    pub time_grid: Vec<f64>,
    pub q_values: Vec<f64>,
    pub initial_value: f64,
}

impl SrvfRepresentation {
    /// Reconstruct the original continuous curve from the SRVF:
    /// f(t) = f(0) + integral_0^t q(s)|q(s)| ds
    pub fn to_curve(&self) -> ElasticCurve {
        let n = self.time_grid.len();
        let mut values = Vec::with_capacity(n);
        values.push(self.initial_value);

        let mut current_f = self.initial_value;
        for i in 1..n {
            let dt = self.time_grid[i] - self.time_grid[i - 1];
            let deriv_step = self.q_values[i - 1] * self.q_values[i - 1].abs();
            current_f += deriv_step * dt;
            values.push(current_f.max(0.0)); // Concentrations are strictly non-negative
        }

        ElasticCurve {
            time_grid: self.time_grid.clone(),
            values,
        }
    }

    /// Compute the L2 norm of the SRVF.
    pub fn l2_norm(&self) -> f64 {
        let n = self.time_grid.len();
        let mut sum_sq = 0.0;
        for i in 1..n {
            let dt = self.time_grid[i] - self.time_grid[i - 1];
            let q_mid = 0.5 * (self.q_values[i - 1] + self.q_values[i]);
            sum_sq += q_mid * q_mid * dt;
        }
        sum_sq.sqrt()
    }

    /// Apply a diffeomorphic time-warping function gamma(t):
    /// (q * gamma)(t) = q(gamma(t)) * sqrt(gamma'(t))
    pub fn warp(&self, gamma: &DiffeomorphicWarping) -> Self {
        let n = self.time_grid.len();
        let mut warped_q = Vec::with_capacity(n);

        let gamma_deriv = gamma.derivative();
        for i in 0..n {
            let t = self.time_grid[i];
            let gamma_t = gamma.evaluate_at(t);
            let q_val = self.evaluate_q_at(gamma_t);
            let g_prime = gamma_deriv[i].max(1e-6);
            warped_q.push(q_val * g_prime.sqrt());
        }

        Self {
            time_grid: self.time_grid.clone(),
            q_values: warped_q,
            initial_value: self.initial_value,
        }
    }

    /// Continuous interpolation of SRVF values.
    pub fn evaluate_q_at(&self, t: f64) -> f64 {
        let n = self.time_grid.len();
        if t <= self.time_grid[0] {
            return self.q_values[0];
        }
        if t >= self.time_grid[n - 1] {
            return self.q_values[n - 1];
        }

        let idx = match self
            .time_grid
            .binary_search_by(|probe| probe.partial_cmp(&t).unwrap())
        {
            Ok(exact) => return self.q_values[exact],
            Err(insertion) => insertion - 1,
        };

        let t0 = self.time_grid[idx];
        let t1 = self.time_grid[idx + 1];
        let dt = (t1 - t0).max(1e-12);
        let alpha = (t - t0) / dt;
        (1.0 - alpha) * self.q_values[idx] + alpha * self.q_values[idx + 1]
    }
}

/// Diffeomorphic time warping mapping gamma: [0, tau] -> [0, tau] with gamma'(t) > 0.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DiffeomorphicWarping {
    pub time_grid: Vec<f64>,
    pub warped_times: Vec<f64>,
}

impl DiffeomorphicWarping {
    /// Identity warping gamma(t) = t.
    pub fn identity(time_grid: Vec<f64>) -> Self {
        let warped_times = time_grid.clone();
        Self {
            time_grid,
            warped_times,
        }
    }

    /// Create from grid and warped values, enforcing monotonicity.
    pub fn new_monotonic(time_grid: Vec<f64>, mut warped_times: Vec<f64>) -> Self {
        assert_eq!(time_grid.len(), warped_times.len());
        let n = time_grid.len();
        // Enforce strict monotonicity
        for i in 1..n {
            if warped_times[i] <= warped_times[i - 1] {
                warped_times[i] = warped_times[i - 1] + 1e-6;
            }
        }
        Self {
            time_grid,
            warped_times,
        }
    }

    /// Continuous interpolation of warped time gamma(t).
    pub fn evaluate_at(&self, t: f64) -> f64 {
        let n = self.time_grid.len();
        if t <= self.time_grid[0] {
            return self.warped_times[0];
        }
        if t >= self.time_grid[n - 1] {
            return self.warped_times[n - 1];
        }

        let idx = match self
            .time_grid
            .binary_search_by(|probe| probe.partial_cmp(&t).unwrap())
        {
            Ok(exact) => return self.warped_times[exact],
            Err(insertion) => insertion - 1,
        };

        let t0 = self.time_grid[idx];
        let t1 = self.time_grid[idx + 1];
        let dt = (t1 - t0).max(1e-12);
        let alpha = (t - t0) / dt;
        (1.0 - alpha) * self.warped_times[idx] + alpha * self.warped_times[idx + 1]
    }

    /// First derivative gamma'(t).
    pub fn derivative(&self) -> Vec<f64> {
        let n = self.time_grid.len();
        let mut deriv = vec![1.0; n];
        if n < 2 {
            return deriv;
        }

        deriv[0] = ((self.warped_times[1] - self.warped_times[0])
            / (self.time_grid[1] - self.time_grid[0]).max(1e-12))
        .max(1e-4);

        for i in 1..(n - 1) {
            let dt = (self.time_grid[i + 1] - self.time_grid[i - 1]).max(1e-12);
            deriv[i] = ((self.warped_times[i + 1] - self.warped_times[i - 1]) / dt).max(1e-4);
        }

        deriv[n - 1] = ((self.warped_times[n - 1] - self.warped_times[n - 2])
            / (self.time_grid[n - 1] - self.time_grid[n - 2]).max(1e-12))
        .max(1e-4);

        deriv
    }

    /// Inverse diffeomorphism gamma^-1(u): maps from warped space back to domain time.
    pub fn invert(&self) -> Self {
        Self::new_monotonic(self.warped_times.clone(), self.time_grid.clone())
    }

    /// Continuous interpolation of inverse warped time gamma^-1(u).
    pub fn evaluate_inverse_at(&self, u: f64) -> f64 {
        let n = self.warped_times.len();
        if u <= self.warped_times[0] {
            return self.time_grid[0];
        }
        if u >= self.warped_times[n - 1] {
            return self.time_grid[n - 1];
        }

        let idx = match self
            .warped_times
            .binary_search_by(|probe| probe.partial_cmp(&u).unwrap())
        {
            Ok(exact) => return self.time_grid[exact],
            Err(insertion) => insertion - 1,
        };

        let u0 = self.warped_times[idx];
        let u1 = self.warped_times[idx + 1];
        let du = (u1 - u0).max(1e-12);
        let alpha = (u - u0) / du;
        (1.0 - alpha) * self.time_grid[idx] + alpha * self.time_grid[idx + 1]
    }
}

/// Compute the L2 distance between two SRVF representations:
/// d(q1, q2) = sqrt( integral (q1(t) - q2(t))^2 dt )
pub fn srvf_l2_distance(q1: &SrvfRepresentation, q2: &SrvfRepresentation) -> f64 {
    assert_eq!(q1.time_grid.len(), q2.time_grid.len());
    let n = q1.time_grid.len();
    let mut sum_sq = 0.0;
    for i in 1..n {
        let dt = q1.time_grid[i] - q1.time_grid[i - 1];
        let diff_0 = q1.q_values[i - 1] - q2.q_values[i - 1];
        let diff_1 = q1.q_values[i] - q2.q_values[i];
        let diff_mid = 0.5 * (diff_0 + diff_1);
        sum_sq += diff_mid * diff_mid * dt;
    }
    sum_sq.sqrt()
}

/// Dynamic programming solver for optimal diffeomorphic time warping between two SRVFs.
/// Finds gamma* = argmin_gamma || q1 - (q2 * gamma) ||_L2
pub fn find_optimal_warping(
    q_target: &SrvfRepresentation,
    q_source: &SrvfRepresentation,
    grid_size: usize,
) -> DiffeomorphicWarping {
    let t_min = q_target.time_grid[0];
    let t_max = *q_target.time_grid.last().unwrap();
    let span = (t_max - t_min).max(1e-12);

    let k = grid_size.max(16);
    let mut uniform_t = Vec::with_capacity(k);
    for i in 0..k {
        uniform_t.push(t_min + (i as f64 / (k - 1) as f64) * span);
    }

    // Dynamic programming cost matrix DP[i, j] representing min cost to map uniform_t[i] -> uniform_t[j]
    let mut dp = vec![vec![f64::INFINITY; k]; k];
    let mut parent = vec![vec![(0usize, 0usize); k]; k];

    dp[0][0] = 0.0;

    // Allowed slope range for valid diffeomorphisms: [1/4, 4]
    for i in 0..k {
        for j in 0..k {
            if dp[i][j].is_infinite() {
                continue;
            }

            // Look ahead for transitions (i -> i + di, j -> j + dj)
            for di in 1..=3 {
                for dj in 1..=3 {
                    let next_i = i + di;
                    let next_j = j + dj;
                    if next_i >= k || next_j >= k {
                        continue;
                    }

                    let slope = (dj as f64) / (di as f64);
                    if slope < 0.25 || slope > 4.0 {
                        continue;
                    }

                    // Cost of this segment: L2 error of (q_target - (q_source * gamma))
                    let t_mid_target = 0.5 * (uniform_t[i] + uniform_t[next_i]);
                    let t_mid_source = 0.5 * (uniform_t[j] + uniform_t[next_j]);

                    let q_tar = q_target.evaluate_q_at(t_mid_target);
                    let q_src = q_source.evaluate_q_at(t_mid_source);
                    let warped_src = q_src * slope.sqrt();

                    let dt = uniform_t[next_i] - uniform_t[i];
                    let diff = q_tar - warped_src;
                    let step_cost = diff * diff * dt;

                    let total_cost = dp[i][j] + step_cost;
                    if total_cost < dp[next_i][next_j] {
                        dp[next_i][next_j] = total_cost;
                        parent[next_i][next_j] = (i, j);
                    }
                }
            }
        }
    }

    // Backtrack optimal path from (k-1, k-1)
    let mut path = Vec::new();
    let mut curr = (k - 1, k - 1);
    path.push(curr);

    while curr != (0, 0) {
        let prev = parent[curr.0][curr.1];
        if prev == curr {
            break;
        }
        path.push(prev);
        curr = prev;
    }
    path.reverse();

    // Convert path to DiffeomorphicWarping
    let mut warped_times = Vec::with_capacity(q_target.time_grid.len());
    for &t in &q_target.time_grid {
        // Find position in path
        let frac = (t - t_min) / span;
        let path_idx = (frac * (path.len() - 1) as f64).round() as usize;
        let clamped_idx = path_idx.min(path.len() - 1);
        let j_val = path[clamped_idx].1;
        let warped_t = uniform_t[j_val];
        warped_times.push(warped_t);
    }

    DiffeomorphicWarping::new_monotonic(q_target.time_grid.clone(), warped_times)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_elastic_curve_srvf_roundtrip() {
        let times = vec![0.0, 1.0, 2.0, 4.0, 8.0, 12.0];
        let values = vec![0.0, 10.0, 8.0, 4.0, 2.0, 0.5];
        let curve = ElasticCurve::new(times.clone(), values.clone());
        let uniform = curve.resample_uniform(32);
        let srvf = uniform.to_srvf();
        let reconstructed = srvf.to_curve();

        assert_eq!(reconstructed.time_grid.len(), 32);
        assert!((reconstructed.values[0] - uniform.values[0]).abs() < 1e-6);
        // Exact trajectory agreement
        for i in 0..32 {
            assert!(
                (reconstructed.values[i] - uniform.values[i]).abs() < 1e-6,
                "Mismatch at i={}: reconstructed={}, expected={}",
                i,
                reconstructed.values[i],
                uniform.values[i]
            );
        }
    }

    #[test]
    fn test_srvf_warping_isometry() {
        let times = vec![0.0, 1.0, 2.0, 4.0, 8.0];
        let values = vec![0.0, 12.0, 6.0, 2.0, 0.5];
        let curve = ElasticCurve::new(times, values).resample_uniform(32);
        let srvf = curve.to_srvf();

        let identity_warp = DiffeomorphicWarping::identity(srvf.time_grid.clone());
        let warped = srvf.warp(&identity_warp);

        let dist = srvf_l2_distance(&srvf, &warped);
        assert!(
            dist < 1e-5,
            "Identity warping must preserve SRVF with zero distance"
        );
    }

    #[test]
    fn test_dynamic_programming_warping_alignment() {
        // Curve 1: Peak at t = 2.0
        let times1 = vec![0.0, 1.0, 2.0, 4.0, 8.0];
        let values1 = vec![0.0, 5.0, 10.0, 4.0, 1.0];
        let c1 = ElasticCurve::new(times1, values1).resample_uniform(24);
        let q1 = c1.to_srvf();

        // Curve 2: Same shape but peak shifted to t = 3.0
        let times2 = vec![0.0, 1.5, 3.0, 5.0, 8.0];
        let values2 = vec![0.0, 5.0, 10.0, 4.0, 1.0];
        let c2 = ElasticCurve::new(times2, values2).resample_uniform(24);
        let q2 = c2.to_srvf();

        let initial_dist = srvf_l2_distance(&q1, &q2);
        let warp = find_optimal_warping(&q1, &q2, 24);
        let q2_aligned = q2.warp(&warp);
        let aligned_dist = srvf_l2_distance(&q1, &q2_aligned);

        assert!(
            aligned_dist < initial_dist,
            "Optimal warping must reduce distance: initial={}, aligned={}",
            initial_dist,
            aligned_dist
        );
    }
}
