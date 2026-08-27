//! Comprehensive validation suite for Information Geometry, Riemannian Optimization, and Curvature Diagnostics.

use ndarray::Array2;
use opnca_ml::geometry::*;
use opnca_ml::optimization::DesignOptimizationConfig;
use proptest::prelude::*;

fn compute_alpha_auc_manual(t: &[f64], c: &[f64], alpha: f64) -> f64 {
    let mut sum = 0.0;
    for i in 0..t.len() - 1 {
        let dt = t[i + 1] - t[i];
        let mean_h = alpha_geodesic_mean(c[i], c[i + 1], alpha);
        sum += dt * mean_h;
    }
    sum
}

#[test]
fn test_simplex_barrier_metric_and_thomas_solver() {
    let manifold = SamplingSimplexManifold::new(0.0, 24.0, 5).unwrap();
    let times = vec![0.5, 1.5, 4.0, 8.0, 16.0];
    let grad = vec![1.0, -2.0, 0.5, 3.0, -1.0];

    let v = manifold.solve_riemannian_gradient(&times, &grad).unwrap();
    let (diag, super_diag) = manifold.tridiagonal_metric_elements(&times).unwrap();

    // Verify g * v == grad
    let d = 5;
    for i in 0..d {
        let mut row_val = diag[i] * v[i];
        if i > 0 {
            row_val += super_diag[i - 1] * v[i - 1];
        }
        if i < d - 1 {
            row_val += super_diag[i] * v[i + 1];
        }
        assert!(
            (row_val - grad[i]).abs() < 1e-10,
            "Mismatch at index {i}: computed={}, expected={}",
            row_val,
            grad[i]
        );
    }
}

#[test]
fn test_riemannian_and_diffeomorphic_optimization_convergence() {
    let initial_times = vec![0.0, 0.5, 2.0, 6.0, 12.0, 24.0];
    let params = opnca_ml::differentiable::OneCompParameters {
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

    let res_riemann =
        optimize_sampling_design_riemannian(&initial_times, true_auc, &params, &config).unwrap();
    let res_diff =
        optimize_sampling_design_diffeomorphic(&initial_times, true_auc, &params, &config).unwrap();

    assert!(res_riemann.final_loss <= res_riemann.initial_loss);
    assert!(res_diff.final_loss <= res_diff.initial_loss);

    // Verify strict monotonicity
    let mut prev = 0.0;
    for &t in &res_riemann.optimal_times {
        assert!(t >= prev);
        prev = t;
    }
    prev = 0.0;
    for &t in &res_diff.optimal_times {
        assert!(t >= prev);
        prev = t;
    }
}

#[test]
fn test_fisher_information_matrix_across_all_models() {
    let times = vec![0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0];
    let error = ResidualErrorStructure::Combined {
        sigma_add: 0.05,
        sigma_prop: 0.05,
    };

    let models = vec![
        PkManifoldModel::OneCompIvBolus {
            dose: 100.0,
            cl: 5.0,
            vc: 20.0,
        },
        PkManifoldModel::OneCompOral {
            dose: 100.0,
            cl: 5.0,
            vc: 20.0,
            ka: 1.2,
            bioavailability: 1.0,
        },
        PkManifoldModel::OneCompInfusion {
            dose: 100.0,
            cl: 5.0,
            vc: 20.0,
            t_inf: 1.0,
        },
        PkManifoldModel::TwoCompIvBolus {
            dose: 100.0,
            cl: 4.0,
            v1: 15.0,
            q: 2.0,
            v2: 30.0,
        },
        PkManifoldModel::TwoCompOral {
            dose: 100.0,
            cl: 4.0,
            v1: 15.0,
            q: 2.0,
            v2: 30.0,
            ka: 1.5,
            bioavailability: 1.0,
        },
        PkManifoldModel::MichaelisMentenElimination {
            dose: 100.0,
            vm: 15.0,
            km: 2.0,
            vc: 10.0,
        },
    ];

    for model in models {
        let p_dim = model.parameter_dim();
        let fim = evaluate_fisher_information_matrix(&model, &times, &error).unwrap();
        assert_eq!(fim.dim(), (p_dim, p_dim));

        // Symmetry
        for i in 0..p_dim {
            for j in 0..p_dim {
                assert!(
                    (fim[[i, j]] - fim[[j, i]]).abs() < 1e-6,
                    "FIM asymmetry for {:?}",
                    model
                );
            }
        }

        // Invertibility
        let inv_fim = invert_symmetric_metric(&fim).unwrap();
        assert_eq!(inv_fim.dim(), (p_dim, p_dim));
    }
}

#[test]
fn test_bates_watts_curvature_diagnostics() {
    let times = vec![0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0];

    // Linear clearance 1-comp IV bolus: low intrinsic curvature
    let model_linear = PkManifoldModel::OneCompIvBolus {
        dose: 100.0,
        cl: 5.0,
        vc: 20.0,
    };
    let diag_linear = evaluate_bates_watts_curvature(&model_linear, &times, 0.05).unwrap();
    assert!(diag_linear.is_intrinsic_curvature_acceptable);
    assert!(diag_linear.max_intrinsic_curvature < 0.3);

    // Highly non-linear saturable elimination: higher intrinsic curvature
    let model_saturable = PkManifoldModel::MichaelisMentenElimination {
        dose: 200.0,
        vm: 25.0,
        km: 0.5,
        vc: 8.0,
    };
    let diag_sat = evaluate_bates_watts_curvature(&model_saturable, &times, 0.15).unwrap();
    assert!(diag_sat.max_intrinsic_curvature > 0.0);
}

#[test]
fn test_alpha_geodesic_exposure_exact_limits() {
    let c1 = 20.0;
    let c2 = 4.0;

    // Linear limit (alpha = 1.0)
    let m_lin = alpha_geodesic_mean(c1, c2, 1.0);
    assert_eq!(m_lin, 12.0);

    // Log limit (alpha = -1.0)
    let m_log = alpha_geodesic_mean(c1, c2, -1.0);
    let expected_log = (20.0 - 4.0) / (20.0f64 / 4.0f64).ln();
    assert!((m_log - expected_log).abs() < 1e-12);

    // Fisher-Rao limit (alpha = 0.0)
    let m_fisher = alpha_geodesic_mean(c1, c2, 0.0);
    let expected_fisher = (20.0 + (80.0f64).sqrt() + 4.0) / 3.0;
    assert!((m_fisher - expected_fisher).abs() < 1e-12);
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(30))]

    #[test]
    fn proptest_alpha_auc_sensitivities_match_finite_differences(
        c0 in 2.0f64..30.0,
        c1 in 1.0f64..20.0,
        c2 in 0.5f64..10.0,
        c3 in 0.1f64..5.0,
        alpha in -1.0f64..1.0,
    ) {
        let t_vec = vec![0.0, 1.0, 3.0, 8.0];
        let c_vec = vec![c0, c1, c2, c3];

        let t_arr = Array2::from_shape_vec((1, 4), t_vec.clone()).unwrap();
        let c_arr = Array2::from_shape_vec((1, 4), c_vec.clone()).unwrap();
        let u_arr = Array2::from_elem((1, 4), true);

        let (auc_res, sens) = evaluate_alpha_auc_and_sensitivity(&t_arr, &c_arr, &u_arr, alpha).unwrap();
        let manual_auc = compute_alpha_auc_manual(&t_vec, &c_vec, alpha);
        prop_assert!((auc_res[[0, 0]] - manual_auc).abs() < 1e-10);

        let h = 1e-6;

        // Check wrt concentration
        for i in 0..4 {
            let mut c_plus = c_vec.clone();
            let mut c_minus = c_vec.clone();
            c_plus[i] += h;
            c_minus[i] -= h;

            let a_p = compute_alpha_auc_manual(&t_vec, &c_plus, alpha);
            let a_m = compute_alpha_auc_manual(&t_vec, &c_minus, alpha);
            let fd = (a_p - a_m) / (2.0 * h);

            let analytical = sens.wrt_concentration[[0, i]];
            prop_assert!((analytical - fd).abs() < 1e-4 * analytical.abs().max(1.0));
        }

        // Check wrt time
        for i in 0..4 {
            let mut t_plus = t_vec.clone();
            let mut t_minus = t_vec.clone();
            t_plus[i] += h;
            t_minus[i] -= h;

            let a_p = compute_alpha_auc_manual(&t_plus, &c_vec, alpha);
            let a_m = compute_alpha_auc_manual(&t_minus, &c_vec, alpha);
            let fd = (a_p - a_m) / (2.0 * h);

            let analytical = sens.wrt_time[[0, i]];
            prop_assert!((analytical - fd).abs() < 1e-4 * analytical.abs().max(1.0));
        }
    }
}
