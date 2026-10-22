//! Differential and analytical validation tests for differentiable NCA and simulation pipelines.

use ndarray::Array2;
use opnca_ml::differentiable::*;
use opnca_ml::simulation::*;
use proptest::prelude::*;

fn compute_linear_auc(t: &Array2<f64>, c: &Array2<f64>, u: &Array2<bool>) -> f64 {
    let mut sum = 0.0;
    for i in 0..t.dim().1 - 1 {
        if u[[0, i]] && u[[0, i + 1]] && t[[0, i + 1]] > t[[0, i]] {
            sum += 0.5 * (t[[0, i + 1]] - t[[0, i]]) * (c[[0, i]] + c[[0, i + 1]]);
        }
    }
    sum
}

fn compute_hybrid_auc(t: &Array2<f64>, c: &Array2<f64>, u: &Array2<bool>) -> f64 {
    let mut sum = 0.0;
    for i in 0..t.dim().1 - 1 {
        if u[[0, i]] && u[[0, i + 1]] && t[[0, i + 1]] > t[[0, i]] {
            let dt = t[[0, i + 1]] - t[[0, i]];
            let c_i = c[[0, i]];
            let c_ip1 = c[[0, i + 1]];
            if c_i <= 0.0 || c_ip1 <= 0.0 || c_ip1 >= c_i {
                sum += 0.5 * dt * (c_i + c_ip1);
            } else {
                sum += dt * (c_i - c_ip1) / (c_i / c_ip1).ln();
            }
        }
    }
    sum
}

fn compute_log_down_auc(t: &Array2<f64>, c: &Array2<f64>, u: &Array2<bool>) -> f64 {
    let mut sum = 0.0;
    for i in 0..t.dim().1 - 1 {
        if u[[0, i]] && u[[0, i + 1]] && t[[0, i + 1]] > t[[0, i]] {
            let dt = t[[0, i + 1]] - t[[0, i]];
            let (c_i, c_ip1) = (c[[0, i]], c[[0, i + 1]]);
            if c_i <= 0.0 || c_ip1 <= 0.0 || c_ip1 == c_i {
                sum += 0.5 * dt * (c_i + c_ip1);
            } else {
                sum += dt * (c_i - c_ip1) / (c_i / c_ip1).ln();
            }
        }
    }
    sum
}

#[test]
fn log_down_policy_sensitivity_covers_rising_segments_and_differs_from_hybrid() {
    use opnca_policy::{AumcLinearRule, IntegrationMethod, IntegrationPolicy};
    let t = Array2::from_shape_vec((1, 5), vec![0.0, 1.0, 2.5, 4.0, 7.0]).unwrap();
    let c = Array2::from_shape_vec((1, 5), vec![2.0, 9.0, 11.0, 6.0, 1.5]).unwrap();
    let u = Array2::from_elem((1, 5), true);
    let policy = |method| IntegrationPolicy {
        method,
        bridge_missing: true,
        actual_time_required: true,
        aumc_linear_rule: AumcLinearRule::default(),
        iv_bolus_c0: opnca_policy::IvBolusC0Policy::default(),
    };
    let sens = exposure_sensitivity(&t, &c, &u, &policy(IntegrationMethod::LogDown)).unwrap();
    let hybrid =
        exposure_sensitivity(&t, &c, &u, &policy(IntegrationMethod::LinearUpLogDown)).unwrap();
    assert!((sens.wrt_concentration[[0, 0]] - hybrid.wrt_concentration[[0, 0]]).abs() > 1e-3);

    let h = 1e-6;
    for i in 0..5 {
        let (mut cp, mut cm) = (c.clone(), c.clone());
        cp[[0, i]] += h;
        cm[[0, i]] -= h;
        let fd =
            (compute_log_down_auc(&t, &cp, &u) - compute_log_down_auc(&t, &cm, &u)) / (2.0 * h);
        let an = sens.wrt_concentration[[0, i]];
        assert!(
            (fd - an).abs() < 1e-5 * an.abs().max(1.0),
            "wrt c[{i}]: {fd} vs {an}"
        );
        let (mut tp, mut tm) = (t.clone(), t.clone());
        tp[[0, i]] += h;
        tm[[0, i]] -= h;
        let fd =
            (compute_log_down_auc(&tp, &c, &u) - compute_log_down_auc(&tm, &c, &u)) / (2.0 * h);
        let an = sens.wrt_time[[0, i]];
        assert!(
            (fd - an).abs() < 1e-5 * an.abs().max(1.0),
            "wrt t[{i}]: {fd} vs {an}"
        );
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(50))]

    #[test]
    fn proptest_linear_auc_sensitivity_matches_finite_differences(
        c0 in 0.1f64..20.0,
        c1 in 0.1f64..20.0,
        c2 in 0.1f64..20.0,
        c3 in 0.1f64..20.0,
        dt1 in 0.5f64..3.0,
        dt2 in 0.5f64..3.0,
        dt3 in 0.5f64..3.0,
    ) {
        let t = Array2::from_shape_vec((1, 4), vec![0.0, dt1, dt1 + dt2, dt1 + dt2 + dt3]).unwrap();
        let c = Array2::from_shape_vec((1, 4), vec![c0, c1, c2, c3]).unwrap();
        let u = Array2::from_elem((1, 4), true);

        let sens = linear_auc_sensitivity(&t, &c, &u).unwrap();
        let h = 1e-6;

        for i in 0..4 {
            let mut c_plus = c.clone();
            let mut c_minus = c.clone();
            c_plus[[0, i]] += h;
            c_minus[[0, i]] -= h;

            let auc_p = compute_linear_auc(&t, &c_plus, &u);
            let auc_m = compute_linear_auc(&t, &c_minus, &u);
            let fd = (auc_p - auc_m) / (2.0 * h);

            let analytical = sens.wrt_concentration[[0, i]];
            prop_assert!((analytical - fd).abs() < 1e-6 * analytical.abs().max(1.0));
        }

        for i in 0..4 {
            let mut t_plus = t.clone();
            let mut t_minus = t.clone();
            t_plus[[0, i]] += h;
            t_minus[[0, i]] -= h;

            let auc_p = compute_linear_auc(&t_plus, &c, &u);
            let auc_m = compute_linear_auc(&t_minus, &c, &u);
            let fd = (auc_p - auc_m) / (2.0 * h);

            let analytical = sens.wrt_time[[0, i]];
            prop_assert!((analytical - fd).abs() < 1e-6 * analytical.abs().max(1.0));
        }
    }

    #[test]
    fn proptest_hybrid_auc_sensitivity_matches_finite_differences(
        c0 in 5.0f64..30.0,
        c1 in 2.0f64..20.0,
        c2 in 1.0f64..10.0,
        c3 in 0.2f64..5.0,
        dt1 in 0.5f64..3.0,
        dt2 in 0.5f64..3.0,
        dt3 in 0.5f64..3.0,
    ) {
        let c_arr = if c0 > c1 && c1 > c2 && c2 > c3 {
            vec![c0, c1, c2, c3]
        } else {
            vec![30.0, 15.0, 6.0, 1.5]
        };
        let t = Array2::from_shape_vec((1, 4), vec![0.0, dt1, dt1 + dt2, dt1 + dt2 + dt3]).unwrap();
        let c = Array2::from_shape_vec((1, 4), c_arr).unwrap();
        let u = Array2::from_elem((1, 4), true);

        let sens = hybrid_auc_sensitivity(&t, &c, &u).unwrap();
        let h = 1e-6;

        for i in 0..4 {
            let mut c_plus = c.clone();
            let mut c_minus = c.clone();
            c_plus[[0, i]] += h;
            c_minus[[0, i]] -= h;

            let auc_p = compute_hybrid_auc(&t, &c_plus, &u);
            let auc_m = compute_hybrid_auc(&t, &c_minus, &u);
            let fd = (auc_p - auc_m) / (2.0 * h);

            let analytical = sens.wrt_concentration[[0, i]];
            prop_assert!((analytical - fd).abs() < 1e-4 * analytical.abs().max(1.0));
        }

        for i in 0..4 {
            let mut t_plus = t.clone();
            let mut t_minus = t.clone();
            t_plus[[0, i]] += h;
            t_minus[[0, i]] -= h;

            let auc_p = compute_hybrid_auc(&t_plus, &c, &u);
            let auc_m = compute_hybrid_auc(&t_minus, &c, &u);
            let fd = (auc_p - auc_m) / (2.0 * h);

            let analytical = sens.wrt_time[[0, i]];
            prop_assert!((analytical - fd).abs() < 1e-6 * analytical.abs().max(1.0));
        }
    }
}

#[test]
fn the_three_simulation_pipelines_agree_across_multiple_designs() {
    let config = SimulationConfig {
        simulations: 30,
        subjects: 18,
        periods: 2,
        seed: 12345,
        ..Default::default()
    };
    let designs = vec![
        vec![0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0],
        vec![0.0, 1.0, 3.0, 6.0, 12.0, 24.0],
        vec![0.0, 2.0, 8.0, 24.0],
    ];
    let criteria = BioequivalenceCriteria::default();

    let (res_report, res_telem) = run_inline_loop_pipeline(&config, &designs, &criteria).unwrap();
    let (whole_report, whole_telem) =
        run_whole_batch_engine_pipeline(&config, &designs, &criteria).unwrap();
    let (unroll_report, unroll_telem) =
        run_profile_wise_unrolled_pipeline(&config, &designs, &criteria).unwrap();

    for other in [&whole_report, &unroll_report] {
        assert_eq!(res_report.power_joint, other.power_joint);
        assert_eq!(res_report.be_pass_joint, other.be_pass_joint);
    }
    assert_eq!(res_telem.total_profiles, unroll_telem.total_profiles);
    assert_eq!(res_telem.total_profiles, whole_telem.total_profiles);
    assert_eq!(res_telem.total_profiles, 30 * 3 * 18 * 2);
}
