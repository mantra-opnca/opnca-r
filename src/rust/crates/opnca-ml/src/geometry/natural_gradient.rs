//! Information geometry, Fisher Information Matrix (FIM), and natural gradient flows on PK manifolds.
//!
//! Evaluates the Fisher-Rao Riemannian metric tensor $g_{ij}(\boldsymbol{\theta})$ on compartmental
//! pharmacokinetic parameter manifolds and computes covariant/natural gradients:
//! $$ \tilde{\nabla} \mathcal{L}(\boldsymbol{\theta}) = g^{-1}(\boldsymbol{\theta}) \nabla \mathcal{L}(\boldsymbol{\theta}) $$
//!
//! Natural gradient flows are invariant to parameter scaling and diffeomorphism, eliminating
//! the ill-conditioning and zig-zagging seen in Euclidean gradient descent when parameter
//! scales differ by orders of magnitude (e.g. $V \sim 10^4\text{ mL}$ vs $k_a \sim 0.5\text{ h}^{-1}$).

use ndarray::Array2;
use serde::{Deserialize, Serialize};

use crate::MlError;

/// Pharmacokinetic structural model specification for Information Geometry and FIM.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "model_type", rename_all = "snake_case")]
pub enum PkManifoldModel {
    /// 1-Compartment IV Bolus: `[CL, Vc]`
    OneCompIvBolus { dose: f64, cl: f64, vc: f64 },
    /// 1-Compartment Oral (First-Order): `[CL, Vc, ka]`
    OneCompOral {
        dose: f64,
        cl: f64,
        vc: f64,
        ka: f64,
        bioavailability: f64,
    },
    /// 1-Compartment Zero-Order Infusion / Absorption: `[CL, Vc, Tinf]`
    OneCompInfusion {
        dose: f64,
        cl: f64,
        vc: f64,
        t_inf: f64,
    },
    /// 2-Compartment IV Bolus: `[CL, V1, Q, V2]`
    TwoCompIvBolus {
        dose: f64,
        cl: f64,
        v1: f64,
        q: f64,
        v2: f64,
    },
    /// 2-Compartment Oral (First-Order): `[CL, V1, Q, V2, ka]`
    TwoCompOral {
        dose: f64,
        cl: f64,
        v1: f64,
        q: f64,
        v2: f64,
        ka: f64,
        bioavailability: f64,
    },
    /// Saturable Michaelis-Menten Elimination: `[Vm, Km, Vc]`
    MichaelisMentenElimination {
        dose: f64,
        vm: f64,
        km: f64,
        vc: f64,
    },
}

impl PkManifoldModel {
    /// Returns the number of structural parameters in this manifold model.
    pub fn parameter_dim(&self) -> usize {
        match self {
            Self::OneCompIvBolus { .. } => 2,
            Self::OneCompOral { .. } => 3,
            Self::OneCompInfusion { .. } => 3,
            Self::TwoCompIvBolus { .. } => 4,
            Self::TwoCompOral { .. } => 5,
            Self::MichaelisMentenElimination { .. } => 3,
        }
    }

    /// Extracts parameter vector $\boldsymbol{\theta}$.
    pub fn parameters(&self) -> Vec<f64> {
        match self {
            Self::OneCompIvBolus { cl, vc, .. } => vec![*cl, *vc],
            Self::OneCompOral { cl, vc, ka, .. } => vec![*cl, *vc, *ka],
            Self::OneCompInfusion { cl, vc, t_inf, .. } => vec![*cl, *vc, *t_inf],
            Self::TwoCompIvBolus { cl, v1, q, v2, .. } => vec![*cl, *v1, *q, *v2],
            Self::TwoCompOral {
                cl, v1, q, v2, ka, ..
            } => vec![*cl, *v1, *q, *v2, *ka],
            Self::MichaelisMentenElimination { vm, km, vc, .. } => vec![*vm, *km, *vc],
        }
    }

    /// Updates the model with new parameter vector $\boldsymbol{\theta}$.
    pub fn with_parameters(&self, p: &[f64]) -> Result<Self, MlError> {
        if p.len() != self.parameter_dim() {
            return Err(MlError::InvalidRequest(
                "parameter dimension mismatch".into(),
            ));
        }
        for &val in p {
            if val <= 0.0 || !val.is_finite() {
                return Err(MlError::InvalidRequest(
                    "parameters must be strictly positive and finite".into(),
                ));
            }
        }

        match self {
            Self::OneCompIvBolus { dose, .. } => Ok(Self::OneCompIvBolus {
                dose: *dose,
                cl: p[0],
                vc: p[1],
            }),
            Self::OneCompOral {
                dose,
                bioavailability,
                ..
            } => Ok(Self::OneCompOral {
                dose: *dose,
                cl: p[0],
                vc: p[1],
                ka: p[2],
                bioavailability: *bioavailability,
            }),
            Self::OneCompInfusion { dose, .. } => Ok(Self::OneCompInfusion {
                dose: *dose,
                cl: p[0],
                vc: p[1],
                t_inf: p[2],
            }),
            Self::TwoCompIvBolus { dose, .. } => Ok(Self::TwoCompIvBolus {
                dose: *dose,
                cl: p[0],
                v1: p[1],
                q: p[2],
                v2: p[3],
            }),
            Self::TwoCompOral {
                dose,
                bioavailability,
                ..
            } => Ok(Self::TwoCompOral {
                dose: *dose,
                cl: p[0],
                v1: p[1],
                q: p[2],
                v2: p[3],
                ka: p[4],
                bioavailability: *bioavailability,
            }),
            Self::MichaelisMentenElimination { dose, .. } => Ok(Self::MichaelisMentenElimination {
                dose: *dose,
                vm: p[0],
                km: p[1],
                vc: p[2],
            }),
        }
    }

    /// Evaluates model expected concentrations $\mu(t_k)$ and parameter Jacobians $J_{ki} = \frac{\partial \mu(t_k)}{\partial \theta_i}$.
    pub fn evaluate_concentrations_and_jacobians(
        &self,
        times: &[f64],
    ) -> Result<(Vec<f64>, Array2<f64>), MlError> {
        let n = times.len();
        let p_dim = self.parameter_dim();
        let mut conc = Vec::with_capacity(n);
        let mut jac = Array2::<f64>::zeros((n, p_dim));

        match self {
            Self::OneCompIvBolus { dose, cl, vc } => {
                let d = *dose;
                let ke = cl / vc;
                for (i, &t) in times.iter().enumerate() {
                    if t < 0.0 {
                        conc.push(0.0);
                        continue;
                    }
                    let c = (d / vc) * (-ke * t).exp();
                    conc.push(c);
                    // dC/dCL = -C * t / Vc
                    jac[[i, 0]] = -c * t / vc;
                    // dC/dVc = (C / Vc) * (ke * t - 1)
                    jac[[i, 1]] = (c / vc) * (ke * t - 1.0);
                }
            }
            Self::OneCompOral {
                dose,
                cl,
                vc,
                ka,
                bioavailability,
            } => {
                let d = dose * bioavailability;
                let ke = cl / vc;
                for (i, &t) in times.iter().enumerate() {
                    if t <= 0.0 {
                        conc.push(0.0);
                        continue;
                    }
                    let diff_k = ka - ke;
                    if diff_k.abs() < 1e-5 {
                        let e = (-ka * t).exp();
                        let c = (d * ka / vc) * t * e;
                        conc.push(c);
                        jac[[i, 0]] = -c * t / (2.0 * vc);
                        jac[[i, 1]] = -c / vc;
                        jac[[i, 2]] = c / ka - c * t;
                    } else {
                        let ea = (-ka * t).exp();
                        let ee = (-ke * t).exp();
                        let amp = d * ka / (vc * diff_k);
                        let c = amp * (ee - ea);
                        conc.push(c);

                        let dc_dke =
                            (d * ka / vc) * ((ee - ea) / (diff_k * diff_k) - t * ee / diff_k);
                        jac[[i, 0]] = dc_dke / vc;
                        jac[[i, 1]] = -c / vc - (ke / vc) * dc_dke;
                        jac[[i, 2]] =
                            (d / vc) * (-ke * (ee - ea) / (diff_k * diff_k) + ka * t * ea / diff_k);
                    }
                }
            }
            Self::OneCompInfusion {
                dose,
                cl,
                vc,
                t_inf,
            } => {
                let d = *dose;
                let ke = cl / vc;
                let r_inf = d / t_inf;
                for (i, &t) in times.iter().enumerate() {
                    if t <= 0.0 {
                        conc.push(0.0);
                        continue;
                    }
                    if t <= *t_inf {
                        let e = (-ke * t).exp();
                        let c = (r_inf / cl) * (1.0 - e);
                        conc.push(c);
                        // dC/dCL
                        jac[[i, 0]] =
                            -(r_inf / (cl * cl)) * (1.0 - e) + (r_inf / cl) * (t / vc) * e;
                        // dC/dVc
                        jac[[i, 1]] = -(r_inf / cl) * (ke * t / vc) * e;
                        // dC/dTinf
                        jac[[i, 2]] = -(d / (t_inf * t_inf * cl)) * (1.0 - e);
                    } else {
                        let e_inf = (-ke * t_inf).exp();
                        let e_post = (-ke * (t - t_inf)).exp();
                        let c = (r_inf / cl) * (1.0 - e_inf) * e_post;
                        conc.push(c);
                        // Numerical sensitivities via small finite difference for robust compound expressions
                        let h = 1e-6;
                        let c_cl_p = ((d / t_inf) / (cl + h))
                            * (1.0 - (-(cl + h) / vc * t_inf).exp())
                            * (-(cl + h) / vc * (t - t_inf)).exp();
                        let c_cl_m = ((d / t_inf) / (cl - h))
                            * (1.0 - (-(cl - h) / vc * t_inf).exp())
                            * (-(cl - h) / vc * (t - t_inf)).exp();
                        jac[[i, 0]] = (c_cl_p - c_cl_m) / (2.0 * h);

                        let c_vc_p = (r_inf / cl)
                            * (1.0 - (-cl / (vc + h) * t_inf).exp())
                            * (-cl / (vc + h) * (t - t_inf)).exp();
                        let c_vc_m = (r_inf / cl)
                            * (1.0 - (-cl / (vc - h) * t_inf).exp())
                            * (-cl / (vc - h) * (t - t_inf)).exp();
                        jac[[i, 1]] = (c_vc_p - c_vc_m) / (2.0 * h);

                        let c_t_p = ((d / (t_inf + h)) / cl)
                            * (1.0 - (-ke * (t_inf + h)).exp())
                            * (-ke * (t - (t_inf + h))).exp();
                        let c_t_m = ((d / (t_inf - h)) / cl)
                            * (1.0 - (-ke * (t_inf - h)).exp())
                            * (-ke * (t - (t_inf - h))).exp();
                        jac[[i, 2]] = (c_t_p - c_t_m) / (2.0 * h);
                    }
                }
            }
            Self::TwoCompIvBolus {
                dose,
                cl,
                v1,
                q,
                v2,
            } => {
                let d = *dose;
                let k10 = cl / v1;
                let k12 = q / v1;
                let k21 = q / v2;

                let sum_k = k10 + k12 + k21;
                let prod_k = k10 * k21;
                let discr = (sum_k * sum_k - 4.0 * prod_k).max(1e-12).sqrt();
                let alpha = 0.5 * (sum_k + discr);
                let beta = 0.5 * (sum_k - discr);

                let a_amp = (d / v1) * (alpha - k21) / (alpha - beta);
                let b_amp = (d / v1) * (k21 - beta) / (alpha - beta);

                for (i, &t) in times.iter().enumerate() {
                    if t < 0.0 {
                        conc.push(0.0);
                        continue;
                    }
                    let c = a_amp * (-alpha * t).exp() + b_amp * (-beta * t).exp();
                    conc.push(c);

                    // Robust finite differences for 2-comp sensitivity verification
                    let h = 1e-6;
                    let eval_two_comp = |c_val: f64, v1_val: f64, q_val: f64, v2_val: f64| {
                        let k10_s = c_val / v1_val;
                        let k12_s = q_val / v1_val;
                        let k21_s = q_val / v2_val;
                        let sk = k10_s + k12_s + k21_s;
                        let pk = k10_s * k21_s;
                        let ds = (sk * sk - 4.0 * pk).max(1e-12).sqrt();
                        let al = 0.5 * (sk + ds);
                        let be = 0.5 * (sk - ds);
                        (d / v1_val) * (al - k21_s) / (al - be) * (-al * t).exp()
                            + (d / v1_val) * (k21_s - be) / (al - be) * (-be * t).exp()
                    };

                    jac[[i, 0]] = (eval_two_comp(cl + h, *v1, *q, *v2)
                        - eval_two_comp(cl - h, *v1, *q, *v2))
                        / (2.0 * h);
                    jac[[i, 1]] = (eval_two_comp(*cl, v1 + h, *q, *v2)
                        - eval_two_comp(*cl, v1 - h, *q, *v2))
                        / (2.0 * h);
                    jac[[i, 2]] = (eval_two_comp(*cl, *v1, q + h, *v2)
                        - eval_two_comp(*cl, *v1, q - h, *v2))
                        / (2.0 * h);
                    jac[[i, 3]] = (eval_two_comp(*cl, *v1, *q, v2 + h)
                        - eval_two_comp(*cl, *v1, *q, v2 - h))
                        / (2.0 * h);
                }
            }
            Self::TwoCompOral {
                dose,
                cl,
                v1,
                q,
                v2,
                ka,
                bioavailability,
            } => {
                let d = dose * bioavailability;
                let eval_two_comp_oral =
                    |cl_v: f64, v1_v: f64, q_v: f64, v2_v: f64, ka_v: f64, t_val: f64| {
                        if t_val <= 0.0 {
                            return 0.0;
                        }
                        let k10 = cl_v / v1_v;
                        let k12 = q_v / v1_v;
                        let k21 = q_v / v2_v;
                        let sk = k10 + k12 + k21;
                        let pk = k10 * k21;
                        let ds = (sk * sk - 4.0 * pk).max(1e-12).sqrt();
                        let al = 0.5 * (sk + ds);
                        let be = 0.5 * (sk - ds);

                        let c_al = (d * ka_v / v1_v) * (k21 - al) / ((ka_v - al) * (be - al));
                        let c_be = (d * ka_v / v1_v) * (k21 - be) / ((ka_v - be) * (al - be));
                        let c_ka = -(c_al + c_be);

                        c_al * (-al * t_val).exp()
                            + c_be * (-be * t_val).exp()
                            + c_ka * (-ka_v * t_val).exp()
                    };

                for (i, &t) in times.iter().enumerate() {
                    let c = eval_two_comp_oral(*cl, *v1, *q, *v2, *ka, t);
                    conc.push(c);

                    let h = 1e-6;
                    jac[[i, 0]] = (eval_two_comp_oral(cl + h, *v1, *q, *v2, *ka, t)
                        - eval_two_comp_oral(cl - h, *v1, *q, *v2, *ka, t))
                        / (2.0 * h);
                    jac[[i, 1]] = (eval_two_comp_oral(*cl, v1 + h, *q, *v2, *ka, t)
                        - eval_two_comp_oral(*cl, v1 - h, *q, *v2, *ka, t))
                        / (2.0 * h);
                    jac[[i, 2]] = (eval_two_comp_oral(*cl, *v1, q + h, *v2, *ka, t)
                        - eval_two_comp_oral(*cl, *v1, q - h, *v2, *ka, t))
                        / (2.0 * h);
                    jac[[i, 3]] = (eval_two_comp_oral(*cl, *v1, *q, v2 + h, *ka, t)
                        - eval_two_comp_oral(*cl, *v1, *q, v2 - h, *ka, t))
                        / (2.0 * h);
                    jac[[i, 4]] = (eval_two_comp_oral(*cl, *v1, *q, *v2, ka + h, t)
                        - eval_two_comp_oral(*cl, *v1, *q, *v2, ka - h, t))
                        / (2.0 * h);
                }
            }
            Self::MichaelisMentenElimination { dose, vm, km, vc } => {
                // Adaptive Runge-Kutta numerical integration for saturable elimination
                let eval_mm = |vm_v: f64, km_v: f64, vc_v: f64, t_targets: &[f64]| -> Vec<f64> {
                    let mut res = Vec::with_capacity(t_targets.len());
                    let mut current_t = 0.0;
                    let mut c = dose / vc_v;
                    let dt: f64 = 0.01;

                    let mut target_idx = 0;
                    if !t_targets.is_empty() && t_targets[0] <= 0.0 {
                        res.push(c);
                        target_idx += 1;
                    }

                    while target_idx < t_targets.len() {
                        let target_t = t_targets[target_idx];
                        while current_t < target_t {
                            let step = dt.min(target_t - current_t);
                            // RK4 step
                            let f = |conc_v: f64| -(vm_v * conc_v) / (vc_v * (km_v + conc_v));
                            let k1 = f(c);
                            let k2 = f(c + 0.5 * step * k1);
                            let k3 = f(c + 0.5 * step * k2);
                            let k4 = f(c + step * k3);
                            c += (step / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
                            current_t += step;
                        }
                        res.push(c);
                        target_idx += 1;
                    }
                    res
                };

                let base_c = eval_mm(*vm, *km, *vc, times);
                conc = base_c.clone();

                let h = 1e-5;
                let c_vm_p = eval_mm(vm + h, *km, *vc, times);
                let c_vm_m = eval_mm(vm - h, *km, *vc, times);
                let c_km_p = eval_mm(*vm, km + h, *vc, times);
                let c_km_m = eval_mm(*vm, km - h, *vc, times);
                let c_vc_p = eval_mm(*vm, *km, vc + h, times);
                let c_vc_m = eval_mm(*vm, *km, vc - h, times);

                for i in 0..n {
                    jac[[i, 0]] = (c_vm_p[i] - c_vm_m[i]) / (2.0 * h);
                    jac[[i, 1]] = (c_km_p[i] - c_km_m[i]) / (2.0 * h);
                    jac[[i, 2]] = (c_vc_p[i] - c_vc_m[i]) / (2.0 * h);
                }
            }
        }

        Ok((conc, jac))
    }
}

/// Residual error structure for Fisher Information Matrix evaluation.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub enum ResidualErrorStructure {
    /// Additive error: $\sigma_k = \sigma_{\text{add}}$
    Additive { sigma_add: f64 },
    /// Proportional error: $\sigma_k = \sigma_{\text{prop}} \mu_k$
    Proportional { sigma_prop: f64 },
    /// Combined error: $\sigma_k^2 = \sigma_{\text{add}}^2 + (\sigma_{\text{prop}} \mu_k)^2$
    Combined { sigma_add: f64, sigma_prop: f64 },
}

impl ResidualErrorStructure {
    pub fn variance(&self, mean_conc: f64) -> f64 {
        match self {
            Self::Additive { sigma_add } => sigma_add * sigma_add,
            Self::Proportional { sigma_prop } => (sigma_prop * mean_conc).powi(2).max(1e-12),
            Self::Combined {
                sigma_add,
                sigma_prop,
            } => (sigma_add * sigma_add + (sigma_prop * mean_conc).powi(2)).max(1e-12),
        }
    }
}

/// Evaluates the Fisher Information Matrix $g_{ij}(\boldsymbol{\theta})$ for a PK model under sampling times and error structure.
pub fn evaluate_fisher_information_matrix(
    model: &PkManifoldModel,
    times: &[f64],
    error_structure: &ResidualErrorStructure,
) -> Result<Array2<f64>, MlError> {
    let p_dim = model.parameter_dim();
    let (conc, jac) = model.evaluate_concentrations_and_jacobians(times)?;
    let mut fim = Array2::<f64>::zeros((p_dim, p_dim));

    for (k, &c_k) in conc.iter().enumerate() {
        let var_k = error_structure.variance(c_k);
        let inv_var = 1.0 / var_k;

        for i in 0..p_dim {
            let j_ki = jac[[k, i]];
            for j in 0..p_dim {
                let j_kj = jac[[k, j]];
                fim[[i, j]] += inv_var * j_ki * j_kj;
            }
        }
    }

    Ok(fim)
}

/// Inverts a small symmetric positive definite matrix $g$ (dimension $P \le 5$) via pivoted Gauss-Jordan elimination with Tikhonov regularization.
pub fn invert_symmetric_metric(matrix: &Array2<f64>) -> Result<Array2<f64>, MlError> {
    let (n, m) = matrix.dim();
    if n != m {
        return Err(MlError::InvalidRequest("matrix must be square".into()));
    }

    let mut a = matrix.clone();
    // Add relative Tikhonov ridge for numerical robustness without distorting matrix scale
    let max_diag = (0..n).map(|i| a[[i, i]].abs()).fold(0.0, f64::max);
    let ridge = 1e-14 * max_diag.max(1e-20);
    for i in 0..n {
        a[[i, i]] += ridge;
    }

    let mut inv = Array2::<f64>::eye(n);

    for col in 0..n {
        let mut pivot_row = col;
        let mut max_val = a[[col, col]].abs();
        for row in col + 1..n {
            if a[[row, col]].abs() > max_val {
                max_val = a[[row, col]].abs();
                pivot_row = row;
            }
        }

        if max_val < 1e-15 * max_diag.max(1e-20) || !max_val.is_finite() {
            return Err(MlError::InvalidRequest(
                "metric tensor is singular or rank-deficient".into(),
            ));
        }

        if pivot_row != col {
            for k in 0..n {
                let tmp_a = a[[col, k]];
                a[[col, k]] = a[[pivot_row, k]];
                a[[pivot_row, k]] = tmp_a;

                let tmp_inv = inv[[col, k]];
                inv[[col, k]] = inv[[pivot_row, k]];
                inv[[pivot_row, k]] = tmp_inv;
            }
        }

        let pivot = a[[col, col]];
        for k in 0..n {
            a[[col, k]] /= pivot;
            inv[[col, k]] /= pivot;
        }

        for row in 0..n {
            if row != col {
                let factor = a[[row, col]];
                for k in 0..n {
                    a[[row, k]] -= factor * a[[col, k]];
                    inv[[row, k]] -= factor * inv[[col, k]];
                }
            }
        }
    }

    Ok(inv)
}

/// Computes the natural gradient direction $\tilde{\nabla} \mathcal{L} = g^{-1}(\boldsymbol{\theta}) \nabla \mathcal{L}$.
pub fn compute_natural_gradient(
    fim_metric: &Array2<f64>,
    euclidean_grad: &[f64],
) -> Result<Vec<f64>, MlError> {
    let p_dim = euclidean_grad.len();
    if fim_metric.dim() != (p_dim, p_dim) {
        return Err(MlError::InvalidRequest("dimension mismatch".into()));
    }

    let inv_g = invert_symmetric_metric(fim_metric)?;
    let mut nat_grad = vec![0.0; p_dim];

    for i in 0..p_dim {
        let mut sum = 0.0;
        for j in 0..p_dim {
            sum += inv_g[[i, j]] * euclidean_grad[j];
        }
        nat_grad[i] = sum;
    }

    Ok(nat_grad)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fim_is_symmetric_positive_definite() {
        let model = PkManifoldModel::OneCompOral {
            dose: 100.0,
            cl: 5.0,
            vc: 20.0,
            ka: 1.2,
            bioavailability: 1.0,
        };
        let times = vec![0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0];
        let error = ResidualErrorStructure::Combined {
            sigma_add: 0.1,
            sigma_prop: 0.05,
        };

        let fim = evaluate_fisher_information_matrix(&model, &times, &error).unwrap();
        let inv_fim = invert_symmetric_metric(&fim).unwrap();

        // Check symmetry
        for i in 0..3 {
            for j in 0..3 {
                assert!((fim[[i, j]] - fim[[j, i]]).abs() < 1e-10);
            }
        }

        // Check FIM * inv(FIM) = I
        for i in 0..3 {
            for j in 0..3 {
                let mut sum = 0.0;
                for k in 0..3 {
                    sum += fim[[i, k]] * inv_fim[[k, j]];
                }
                let expected = if i == j { 1.0 } else { 0.0 };
                assert!((sum - expected).abs() < 1e-8, "i={i}, j={j}, sum={sum}");
            }
        }
    }

    #[test]
    fn natural_gradient_is_scale_invariant_under_unit_change() {
        // Model 1: Volume in Liters (Vc = 20 L, CL = 5 L/h)
        let model_l = PkManifoldModel::OneCompIvBolus {
            dose: 100.0,
            cl: 5.0,
            vc: 20.0,
        };
        // Model 2: Volume in mL (Vc = 20000 mL, CL = 5000 mL/h, Dose = 100000 ug)
        let model_ml = PkManifoldModel::OneCompIvBolus {
            dose: 100_000.0,
            cl: 5000.0,
            vc: 20000.0,
        };

        let times = vec![0.5, 1.0, 2.0, 4.0, 8.0];
        let err_l = ResidualErrorStructure::Additive { sigma_add: 0.1 };
        let err_ml = ResidualErrorStructure::Additive { sigma_add: 0.1 };

        let fim_l = evaluate_fisher_information_matrix(&model_l, &times, &err_l).unwrap();
        let fim_ml = evaluate_fisher_information_matrix(&model_ml, &times, &err_ml).unwrap();

        // Euclidean loss: (C_model - C_target)^2
        // Suppose gradient in L is [g_cl, g_vc]
        let grad_l = vec![1.0, 0.5];
        // In mL units, dL/dCL_ml = (dL/dCL_l) / 1000, dL/dVc_ml = (dL/dVc_l) / 1000
        let grad_ml = vec![grad_l[0] / 1000.0, grad_l[1] / 1000.0];

        let nat_l = compute_natural_gradient(&fim_l, &grad_l).unwrap();
        let nat_ml = compute_natural_gradient(&fim_ml, &grad_ml).unwrap();

        // The natural gradient step in mL should be EXACTLY 1000x the step in L
        assert!((nat_ml[0] - nat_l[0] * 1000.0).abs() < 1e-4 * (nat_ml[0].abs() + 1.0));
        assert!((nat_ml[1] - nat_l[1] * 1000.0).abs() < 1e-4 * (nat_ml[1].abs() + 1.0));
    }
}
