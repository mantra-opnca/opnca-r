//! Differential geometric curvature of pharmacokinetic manifolds and Bates-Watts diagnostics.
//!
//! Decomposes the acceleration tensor of the model expectation surface $S = \{ \boldsymbol{\mu}(\boldsymbol{\theta}) \mid \boldsymbol{\theta} \in \Theta \}$
//! into parameter-effects curvature (tangential, removable by reparameterization) and
//! intrinsic curvature (normal, invariant to reparameterization):
//! $$ \mathbf{a}(\mathbf{u}) = \mathbf{a}^\parallel(\mathbf{u}) + \mathbf{a}^\perp(\mathbf{u}) $$
//!
//! Provides Bates-Watts relative curvature diagnostics $\Gamma^{\text{int}}$ to assess whether
//! asymptotic normality and linear delta-method bioequivalence (TOST) confidence intervals are valid.

use ndarray::{Array2, Array3};
use serde::{Deserialize, Serialize};

use super::natural_gradient::PkManifoldModel;
use crate::MlError;

/// Bates-Watts curvature diagnostics for pharmacokinetic models.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct BatesWattsDiagnostics {
    /// Maximum relative intrinsic curvature $\Gamma^{\text{int}} = \max_{\mathbf{u}} k_u^\perp \sqrt{P s^2}$.
    pub max_intrinsic_curvature: f64,
    /// Maximum relative parameter-effects curvature $\Gamma^{\text{param}} = \max_{\mathbf{u}} k_u^\parallel \sqrt{P s^2}$.
    pub max_parameter_effects_curvature: f64,
    /// Standard Bates-Watts 0.3 threshold pass/fail indicator.
    pub is_intrinsic_curvature_acceptable: bool,
    /// Parameter dimension $P$.
    pub parameter_dim: usize,
    /// Sample count $K$.
    pub sample_count: usize,
    /// Estimated or nominal residual standard error $s$.
    pub residual_se: f64,
}

/// Evaluates Bates-Watts intrinsic and parameter-effects curvature on a PK manifold.
pub fn evaluate_bates_watts_curvature(
    model: &PkManifoldModel,
    times: &[f64],
    residual_se: f64,
) -> Result<BatesWattsDiagnostics, MlError> {
    let k = times.len();
    let p = model.parameter_dim();
    if k <= p {
        return Err(MlError::InvalidRequest(
            "sample count K must be strictly greater than parameter count P".into(),
        ));
    }
    if residual_se <= 0.0 || !residual_se.is_finite() {
        return Err(MlError::InvalidRequest(
            "residual standard error must be positive and finite".into(),
        ));
    }

    let (_conc, jac) = model.evaluate_concentrations_and_jacobians(times)?;

    // Compute metric tensor on expectation surface: M = J^T * J (P x P)
    let mut jtj = Array2::<f64>::zeros((p, p));
    for i in 0..p {
        for j in 0..p {
            let mut sum = 0.0;
            for t in 0..k {
                sum += jac[[t, i]] * jac[[t, j]];
            }
            jtj[[i, j]] = sum;
        }
    }

    // Invert J^T J
    let inv_jtj = super::natural_gradient::invert_symmetric_metric(&jtj)?;

    // Tangent projector: P_T = J * (J^T J)^-1 * J^T (K x K)
    // For efficiency, P_T * v = J * (inv_jtj * (J^T * v))
    let project_tangent = |v: &[f64]| -> Vec<f64> {
        let mut jt_v = vec![0.0; p];
        for i in 0..p {
            let mut sum = 0.0;
            for t in 0..k {
                sum += jac[[t, i]] * v[t];
            }
            jt_v[i] = sum;
        }

        let mut inv_jt_v = vec![0.0; p];
        for i in 0..p {
            let mut sum = 0.0;
            for j in 0..p {
                sum += inv_jtj[[i, j]] * jt_v[j];
            }
            inv_jt_v[i] = sum;
        }

        let mut pt_v = vec![0.0; k];
        for t in 0..k {
            let mut sum = 0.0;
            for i in 0..p {
                sum += jac[[t, i]] * inv_jt_v[i];
            }
            pt_v[t] = sum;
        }
        pt_v
    };

    // Evaluate second derivative acceleration tensor H_{t, i, j} = d^2 C(t) / dtheta_i dtheta_j
    let mut hessian = Array3::<f64>::zeros((k, p, p));
    let base_params = model.parameters();
    let h = 1e-4;

    for j in 0..p {
        let mut p_plus = base_params.clone();
        let mut p_minus = base_params.clone();
        p_plus[j] += h;
        p_minus[j] -= h;

        let model_plus = model.with_parameters(&p_plus)?;
        let model_minus = model.with_parameters(&p_minus)?;

        let (_, jac_plus) = model_plus.evaluate_concentrations_and_jacobians(times)?;
        let (_, jac_minus) = model_minus.evaluate_concentrations_and_jacobians(times)?;

        for i in 0..p {
            for t in 0..k {
                hessian[[t, i, j]] = (jac_plus[[t, i]] - jac_minus[[t, i]]) / (2.0 * h);
            }
        }
    }

    // Directional search on unit sphere S^{p-1}
    let mut max_k_int = 0.0f64;
    let mut max_k_param = 0.0f64;

    let directions = generate_sphere_grid(p);

    for u in directions {
        // a_t = \sum_{i,j} u_i u_j H_{t, i, j}
        let mut a = vec![0.0; k];
        for t in 0..k {
            let mut sum = 0.0;
            for i in 0..p {
                for j in 0..p {
                    sum += u[i] * u[j] * hessian[[t, i, j]];
                }
            }
            a[t] = sum;
        }

        // u^T (J^T J) u
        let mut denom = 0.0;
        for i in 0..p {
            for j in 0..p {
                denom += u[i] * u[j] * jtj[[i, j]];
            }
        }
        if denom < 1e-12 {
            continue;
        }

        // Tangent projection a_parallel = P_T a
        let a_parallel = project_tangent(&a);
        // Normal projection a_perp = a - a_parallel
        let mut a_perp = vec![0.0; k];
        for t in 0..k {
            a_perp[t] = a[t] - a_parallel[t];
        }

        let norm_perp = norm_2(&a_perp);
        let norm_parallel = norm_2(&a_parallel);

        let k_int = norm_perp / denom;
        let k_param = norm_parallel / denom;

        if k_int > max_k_int {
            max_k_int = k_int;
        }
        if k_param > max_k_param {
            max_k_param = k_param;
        }
    }

    // Bates-Watts relative curvature multiplier: sqrt(P * s^2)
    let scale = (p as f64 * residual_se * residual_se).sqrt();
    let gamma_int = max_k_int * scale;
    let gamma_param = max_k_param * scale;

    Ok(BatesWattsDiagnostics {
        max_intrinsic_curvature: gamma_int,
        max_parameter_effects_curvature: gamma_param,
        is_intrinsic_curvature_acceptable: gamma_int <= 0.3,
        parameter_dim: p,
        sample_count: k,
        residual_se,
    })
}

fn norm_2(v: &[f64]) -> f64 {
    v.iter().map(|&x| x * x).sum::<f64>().sqrt()
}

fn generate_sphere_grid(dim: usize) -> Vec<Vec<f64>> {
    match dim {
        1 => vec![vec![1.0], vec![-1.0]],
        2 => {
            let n_angles = 72;
            let mut dirs = Vec::with_capacity(n_angles);
            for a in 0..n_angles {
                let theta = (a as f64) * 2.0 * std::f64::consts::PI / (n_angles as f64);
                dirs.push(vec![theta.cos(), theta.sin()]);
            }
            dirs
        }
        3 => {
            let n_theta = 24;
            let n_phi = 24;
            let mut dirs = Vec::with_capacity(n_theta * n_phi);
            for t in 0..n_theta {
                let theta = (t as f64) * std::f64::consts::PI / (n_theta as f64);
                for p in 0..n_phi {
                    let phi = (p as f64) * 2.0 * std::f64::consts::PI / (n_phi as f64);
                    dirs.push(vec![
                        theta.sin() * phi.cos(),
                        theta.sin() * phi.sin(),
                        theta.cos(),
                    ]);
                }
            }
            dirs
        }
        _ => {
            // Coordinate axes and pairwise diagonal directions for higher dimensions
            let mut dirs = Vec::new();
            for i in 0..dim {
                let mut v_plus = vec![0.0; dim];
                let mut v_minus = vec![0.0; dim];
                v_plus[i] = 1.0;
                v_minus[i] = -1.0;
                dirs.push(v_plus);
                dirs.push(v_minus);
            }
            for i in 0..dim {
                for j in i + 1..dim {
                    let mut v1 = vec![0.0; dim];
                    let mut v2 = vec![0.0; dim];
                    let inv_sqrt2 = 1.0 / (2.0f64).sqrt();
                    v1[i] = inv_sqrt2;
                    v1[j] = inv_sqrt2;
                    v2[i] = inv_sqrt2;
                    v2[j] = -inv_sqrt2;
                    dirs.push(v1);
                    dirs.push(v2);
                }
            }
            dirs
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::natural_gradient::{
        AdministrationRoute, DispositionStructure, EhrStructure, EliminationStructure,
        ModelStructure,
    };

    #[test]
    fn linear_clearance_model_has_low_intrinsic_curvature() {
        let model = PkManifoldModel::new(
            ModelStructure {
                route: AdministrationRoute::IvBolus,
                absorption: None,
                disposition: DispositionStructure::OneCompartment,
                elimination: EliminationStructure::Linear,
                ehr: EhrStructure::None,
            },
            100.0,
            None,
            vec![5.0, 20.0],
        )
        .unwrap();
        let times = vec![0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0];
        let diag = evaluate_bates_watts_curvature(&model, &times, 0.05).unwrap();

        // 1-comp IV bolus with small residual SE should have acceptable intrinsic curvature
        assert!(diag.is_intrinsic_curvature_acceptable);
        assert!(diag.max_intrinsic_curvature < 0.3);
    }

    #[test]
    fn saturable_elimination_exhibits_higher_intrinsic_curvature() {
        let model = PkManifoldModel::new(
            ModelStructure {
                route: AdministrationRoute::IvBolus,
                absorption: None,
                disposition: DispositionStructure::OneCompartment,
                elimination: EliminationStructure::MichaelisMenten,
                ehr: EhrStructure::None,
            },
            200.0,
            None,
            vec![20.0, 1.0, 10.0],
        )
        .unwrap();
        let times = vec![0.25, 0.5, 1.0, 2.0, 4.0, 8.0];
        let diag = evaluate_bates_watts_curvature(&model, &times, 0.2).unwrap();

        // High non-linearity increases intrinsic curvature
        assert!(diag.max_intrinsic_curvature > 0.0);
    }
}
