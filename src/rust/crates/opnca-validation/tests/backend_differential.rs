//! Backend and layout differential testing (Phase 10 / Issue #11 deliverable, spec §11.7, §14.1 Layer 2).
//!
//! Verifies exact mathematical agreement and operator semantics between:
//! 1. `NdarrayBackend` (Default standard profile-major `[N, T]`)
//! 2. Time-Major Layout (`to_time_major` + `exposure_metrics_time_major` / `select_terminal_candidate_time_major`)
//! 3. Blocked AoSoA Layout (`to_blocked_aosoa` + `exposure_metrics_blocked_aosoa::<8>`)
//! 4. Matched profile-wise `ReferenceEngine` (Rolling sufficient statistics)
//!
//! Asserts equivalence across analytical closed-form scenarios and randomized proptest batches.

use ndarray::{array, Array2};
use opnca_backend_api::FusedNcaKernels;
use opnca_backend_ndarray::layout::{
    exposure_metrics_blocked_aosoa, exposure_metrics_time_major,
    select_terminal_candidate_time_major, to_blocked_aosoa, to_blocked_aosoa_bool, to_time_major,
    to_time_major_bool,
};
use opnca_backend_ndarray::NdarrayBackend;
use opnca_policy::{AumcLinearRule, CompatibilityMode, TerminalEstimator, TerminalSelectionPolicy};
use opnca_reference_engine::{ReferenceEngine, ReferenceTerminalMode};
use opnca_types::BatchInput;
use opnca_validation::strategies::arbitrary_batch;
use proptest::prelude::*;

fn close_enough(a: f64, b: f64, abs_tol: f64) -> bool {
    if a.is_nan() && b.is_nan() {
        return true;
    }
    if !a.is_finite() || !b.is_finite() {
        return a == b;
    }
    (a - b).abs() <= abs_tol.max(1e-9 * a.abs().max(b.abs()))
}

fn terminal_policy(compat: CompatibilityMode) -> TerminalSelectionPolicy {
    TerminalSelectionPolicy {
        min_points: 3,
        adjusted_r2_tolerance: 1e-4,
        exclude_tmax: false,
        require_positive_lambda: true,
        min_adjusted_r2: None,
        min_half_life_span: None,
        max_auc_extrapolated_pct: None,
        estimator: TerminalEstimator::Ols,
        compatibility: compat,
    }
}

fn extract_usable_and_barrier(batch: &BatchInput) -> (Array2<bool>, Array2<bool>) {
    let (n, t) = batch.concentration.dim();
    let mut usable = Array2::<bool>::from_elem((n, t), false);
    let mut barrier = Array2::<bool>::from_elem((n, t), false);
    for i in 0..n {
        for j in 0..t {
            let is_usable = !batch.structural[[i, j]]
                && batch.observed[[i, j]]
                && !batch.blq[[i, j]]
                && !batch.missing[[i, j]]
                && !batch.excluded[[i, j]];
            let is_barrier = batch.structural[[i, j]]
                || batch.excluded[[i, j]]
                || (batch.missing[[i, j]] && !batch.observed[[i, j]]);
            usable[[i, j]] = is_usable;
            barrier[[i, j]] = is_barrier;
        }
    }
    (usable, barrier)
}

#[test]
fn analytical_constant_concentration_backend_differential() {
    let time = array![[0.0, 1.0, 2.0, 3.0, 4.0], [0.0, 2.0, 4.0, 6.0, 8.0]];
    let conc = array![[5.0, 5.0, 5.0, 5.0, 5.0], [10.0, 10.0, 10.0, 10.0, 10.0]];
    let usable = Array2::from_elem(time.dim(), true);
    let barrier = Array2::from_elem(time.dim(), false);

    // 1. Standard NdarrayBackend
    let backend = NdarrayBackend;
    let pm = backend
        .exposure_metrics(&time, &conc, &usable, &barrier, AumcLinearRule::default())
        .unwrap();

    // 2. Time-Major
    let time_tm = to_time_major(&time);
    let conc_tm = to_time_major(&conc);
    let usable_tm = to_time_major_bool(&usable);
    let barrier_tm = to_time_major_bool(&barrier);
    let tm = exposure_metrics_time_major(
        &time_tm,
        &conc_tm,
        &usable_tm,
        &barrier_tm,
        AumcLinearRule::default(),
    )
    .unwrap();

    // 3. Blocked AoSoA
    let (time_b, orig_n) = to_blocked_aosoa::<4>(&time);
    let (conc_b, _) = to_blocked_aosoa::<4>(&conc);
    let (usable_b, _) = to_blocked_aosoa_bool::<4>(&usable);
    let (barrier_b, _) = to_blocked_aosoa_bool::<4>(&barrier);
    let blk = exposure_metrics_blocked_aosoa::<4>(
        &time_b,
        &conc_b,
        &usable_b,
        &barrier_b,
        orig_n,
        AumcLinearRule::default(),
    )
    .unwrap();

    // Expected exact analytical values:
    // Profile 0: AUC = 5 * 4 = 20, AUMC = 5 * (4^2)/2 = 40
    // Profile 1: AUC = 10 * 8 = 80, AUMC = 10 * (8^2)/2 = 320
    assert!(close_enough(pm.auc_last_linear[[0, 0]], 20.0, 1e-12));
    assert!(close_enough(pm.aumc_last_linear[[0, 0]], 40.0, 1e-12));
    assert!(close_enough(pm.auc_last_linear[[1, 0]], 80.0, 1e-12));
    assert!(close_enough(pm.aumc_last_linear[[1, 0]], 320.0, 1e-12));

    for p in 0..2 {
        assert_eq!(pm.cmax[[p, 0]], tm.cmax[[p, 0]]);
        assert_eq!(pm.cmax[[p, 0]], blk.cmax[[p, 0]]);
        assert_eq!(pm.tmax[[p, 0]], tm.tmax[[p, 0]]);
        assert_eq!(pm.tmax[[p, 0]], blk.tmax[[p, 0]]);
        assert_eq!(pm.clast[[p, 0]], tm.clast[[p, 0]]);
        assert_eq!(pm.clast[[p, 0]], blk.clast[[p, 0]]);
        assert_eq!(pm.tlast[[p, 0]], tm.tlast[[p, 0]]);
        assert_eq!(pm.tlast[[p, 0]], blk.tlast[[p, 0]]);
        assert!(close_enough(
            pm.auc_last_linear[[p, 0]],
            tm.auc_last_linear[[p, 0]],
            1e-12
        ));
        assert!(close_enough(
            pm.auc_last_linear[[p, 0]],
            blk.auc_last_linear[[p, 0]],
            1e-12
        ));
        assert!(close_enough(
            pm.aumc_last_linear[[p, 0]],
            tm.aumc_last_linear[[p, 0]],
            1e-12
        ));
        assert!(close_enough(
            pm.aumc_last_linear[[p, 0]],
            blk.aumc_last_linear[[p, 0]],
            1e-12
        ));
    }
}

#[test]
fn analytical_monoexponential_terminal_backend_differential() {
    let lambda = 0.23104906018664842; // half-life = 3.0
    let c0 = 100.0;
    let time = array![[0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0]];
    let mut conc = Array2::<f64>::zeros(time.dim());
    for (idx, t) in time.indexed_iter() {
        let t_val: f64 = *t;
        conc[idx] = c0 * (-lambda * t_val).exp();
    }
    let eligible = Array2::from_elem(time.dim(), true);
    let auc_last = array![[413.41]];
    let clast = array![[conc[[0, 7]]]];
    let tlast = array![[12.0]];
    let policy = terminal_policy(CompatibilityMode::Pknca);

    let backend = NdarrayBackend;
    let pm = backend
        .select_terminal_candidate(&time, &conc, &eligible, &auc_last, &clast, &tlast, &policy)
        .unwrap();

    let time_tm = to_time_major(&time);
    let conc_tm = to_time_major(&conc);
    let eligible_tm = to_time_major_bool(&eligible);
    let tm = select_terminal_candidate_time_major(
        &time_tm,
        &conc_tm,
        &eligible_tm,
        &auc_last,
        &clast,
        &tlast,
        &policy,
    )
    .unwrap();

    assert_eq!(pm.start_index[[0, 0]], tm.start_index[[0, 0]]);
    assert_eq!(pm.n[[0, 0]], tm.n[[0, 0]]);
    assert!(close_enough(pm.m_tt[[0, 0]], tm.m_tt[[0, 0]], 1e-12));
    assert!(close_enough(pm.m_ty[[0, 0]], tm.m_ty[[0, 0]], 1e-12));
    assert!(close_enough(pm.m_yy[[0, 0]], tm.m_yy[[0, 0]], 1e-12));

    // Slope calculation: -m_ty / m_tt
    let slope = pm.m_ty[[0, 0]] / pm.m_tt[[0, 0]];
    assert!(close_enough(-slope, lambda, 1e-10));
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(100))]

    #[test]
    fn backends_and_layouts_agree_on_random_batches(
        batch in arbitrary_batch(8, 10)
    ) {
        let (usable, barrier) = extract_usable_and_barrier(&batch);

        // 1. NdarrayBackend
        let backend = NdarrayBackend;
        let pm = backend.exposure_metrics(&batch.actual_time, &batch.concentration, &usable, &barrier, AumcLinearRule::default()).unwrap();

        // 2. Time-Major Layout
        let time_tm = to_time_major(&batch.actual_time);
        let conc_tm = to_time_major(&batch.concentration);
        let usable_tm = to_time_major_bool(&usable);
        let barrier_tm = to_time_major_bool(&barrier);
        let tm = exposure_metrics_time_major(&time_tm, &conc_tm, &usable_tm, &barrier_tm, AumcLinearRule::default()).unwrap();

        // 3. Blocked AoSoA Layout (L=4 and L=8)
        let (time_b4, orig_n) = to_blocked_aosoa::<4>(&batch.actual_time);
        let (conc_b4, _) = to_blocked_aosoa::<4>(&batch.concentration);
        let (usable_b4, _) = to_blocked_aosoa_bool::<4>(&usable);
        let (barrier_b4, _) = to_blocked_aosoa_bool::<4>(&barrier);
        let blk4 = exposure_metrics_blocked_aosoa::<4>(&time_b4, &conc_b4, &usable_b4, &barrier_b4, orig_n, AumcLinearRule::default()).unwrap();

        let (time_b8, _) = to_blocked_aosoa::<8>(&batch.actual_time);
        let (conc_b8, _) = to_blocked_aosoa::<8>(&batch.concentration);
        let (usable_b8, _) = to_blocked_aosoa_bool::<8>(&usable);
        let (barrier_b8, _) = to_blocked_aosoa_bool::<8>(&barrier);
        let blk8 = exposure_metrics_blocked_aosoa::<8>(&time_b8, &conc_b8, &usable_b8, &barrier_b8, orig_n, AumcLinearRule::default()).unwrap();

        // 4. Reference Engine
        let reference = ReferenceEngine::new(ReferenceTerminalMode::RollingSufficientStatistics);
        let ref_results = reference.compute_exposure_metrics(&batch);

        let (n_profiles, _) = batch.concentration.dim();
        for p in 0..n_profiles {
            // Check extrema parity across all backends/layouts
            prop_assert!(close_enough(pm.cmax[[p, 0]], tm.cmax[[p, 0]], 1e-12));
            prop_assert!(close_enough(pm.cmax[[p, 0]], blk4.cmax[[p, 0]], 1e-12));
            prop_assert!(close_enough(pm.cmax[[p, 0]], blk8.cmax[[p, 0]], 1e-12));

            prop_assert!(close_enough(pm.tmax[[p, 0]], tm.tmax[[p, 0]], 1e-12));
            prop_assert!(close_enough(pm.tmax[[p, 0]], blk4.tmax[[p, 0]], 1e-12));
            prop_assert!(close_enough(pm.tmax[[p, 0]], blk8.tmax[[p, 0]], 1e-12));

            prop_assert!(close_enough(pm.cmin[[p, 0]], tm.cmin[[p, 0]], 1e-12));
            prop_assert!(close_enough(pm.cmin[[p, 0]], blk4.cmin[[p, 0]], 1e-12));
            prop_assert!(close_enough(pm.cmin[[p, 0]], blk8.cmin[[p, 0]], 1e-12));

            prop_assert!(close_enough(pm.clast[[p, 0]], tm.clast[[p, 0]], 1e-12));
            prop_assert!(close_enough(pm.clast[[p, 0]], blk4.clast[[p, 0]], 1e-12));
            prop_assert!(close_enough(pm.clast[[p, 0]], blk8.clast[[p, 0]], 1e-12));

            prop_assert!(close_enough(pm.tlast[[p, 0]], tm.tlast[[p, 0]], 1e-12));
            prop_assert!(close_enough(pm.tlast[[p, 0]], blk4.tlast[[p, 0]], 1e-12));
            prop_assert!(close_enough(pm.tlast[[p, 0]], blk8.tlast[[p, 0]], 1e-12));

            // Check exposure metrics
            prop_assert!(close_enough(pm.auc_last_linear[[p, 0]], tm.auc_last_linear[[p, 0]], 1e-10));
            prop_assert!(close_enough(pm.auc_last_linear[[p, 0]], blk4.auc_last_linear[[p, 0]], 1e-10));
            prop_assert!(close_enough(pm.auc_last_linear[[p, 0]], blk8.auc_last_linear[[p, 0]], 1e-10));

            prop_assert!(close_enough(pm.aumc_last_linear[[p, 0]], tm.aumc_last_linear[[p, 0]], 1e-8));
            prop_assert!(close_enough(pm.aumc_last_linear[[p, 0]], blk4.aumc_last_linear[[p, 0]], 1e-8));
            prop_assert!(close_enough(pm.aumc_last_linear[[p, 0]], blk8.aumc_last_linear[[p, 0]], 1e-8));

            prop_assert!(close_enough(pm.auc_last_hybrid[[p, 0]], tm.auc_last_hybrid[[p, 0]], 1e-10));
            prop_assert!(close_enough(pm.auc_last_hybrid[[p, 0]], blk4.auc_last_hybrid[[p, 0]], 1e-10));
            prop_assert!(close_enough(pm.auc_last_hybrid[[p, 0]], blk8.auc_last_hybrid[[p, 0]], 1e-10));

            prop_assert!(close_enough(pm.aumc_last_hybrid[[p, 0]], tm.aumc_last_hybrid[[p, 0]], 1e-8));
            prop_assert!(close_enough(pm.aumc_last_hybrid[[p, 0]], blk4.aumc_last_hybrid[[p, 0]], 1e-8));
            prop_assert!(close_enough(pm.aumc_last_hybrid[[p, 0]], blk8.aumc_last_hybrid[[p, 0]], 1e-8));

            prop_assert!(close_enough(pm.auc_last_log[[p, 0]], tm.auc_last_log[[p, 0]], 1e-10));
            prop_assert!(close_enough(pm.auc_last_log[[p, 0]], blk4.auc_last_log[[p, 0]], 1e-10));
            prop_assert!(close_enough(pm.auc_last_log[[p, 0]], blk8.auc_last_log[[p, 0]], 1e-10));

            prop_assert!(close_enough(pm.aumc_last_log[[p, 0]], tm.aumc_last_log[[p, 0]], 1e-8));
            prop_assert!(close_enough(pm.aumc_last_log[[p, 0]], blk4.aumc_last_log[[p, 0]], 1e-8));
            prop_assert!(close_enough(pm.aumc_last_log[[p, 0]], blk8.aumc_last_log[[p, 0]], 1e-8));

            // Compare with Reference Engine
            if let Some(r) = ref_results.get(p) {
                if let Some(ref_cmax) = r.cmax {
                    prop_assert!(close_enough(pm.cmax[[p, 0]], ref_cmax, 1e-12));
                }
                if let Some(ref_auc_lin) = r.auc_last_linear {
                    prop_assert!(close_enough(pm.auc_last_linear[[p, 0]], ref_auc_lin, 1e-10));
                }
                if let Some(ref_auc_log) = r.auc_last_log {
                    prop_assert!(close_enough(pm.auc_last_log[[p, 0]], ref_auc_log, 1e-10));
                }
                if let Some(ref_auc_hyb) = r.auc_last_hybrid {
                    prop_assert!(close_enough(pm.auc_last_hybrid[[p, 0]], ref_auc_hyb, 1e-10));
                }
            }
        }
    }

    #[test]
    fn terminal_selection_backends_agree_on_random_batches(
        batch in arbitrary_batch(4, 8)
    ) {
        let (usable, _) = extract_usable_and_barrier(&batch);
        let (n_profiles, _) = batch.concentration.dim();

        let backend = NdarrayBackend;
        let pm_exp = backend.exposure_metrics(&batch.actual_time, &batch.concentration, &usable, &usable.map(|&u| !u), AumcLinearRule::default()).unwrap();

        // Eligibility: usable & conc > 0
        let mut eligible = Array2::<bool>::from_elem(batch.concentration.dim(), false);
        for idx in batch.concentration.indexed_iter().map(|(idx, _)| idx) {
            eligible[idx] = usable[idx] && batch.concentration[idx] > 0.0;
        }

        let policy = terminal_policy(CompatibilityMode::Pknca);

        let pm_term = backend.select_terminal_candidate(
            &batch.actual_time,
            &batch.concentration,
            &eligible,
            &pm_exp.auc_last_linear,
            &pm_exp.clast,
            &pm_exp.tlast,
            &policy,
        ).unwrap();

        let time_tm = to_time_major(&batch.actual_time);
        let conc_tm = to_time_major(&batch.concentration);
        let eligible_tm = to_time_major_bool(&eligible);

        let tm_term = select_terminal_candidate_time_major(
            &time_tm,
            &conc_tm,
            &eligible_tm,
            &pm_exp.auc_last_linear,
            &pm_exp.clast,
            &pm_exp.tlast,
            &policy,
        ).unwrap();

        for p in 0..n_profiles {
            prop_assert_eq!(pm_term.start_index[[p, 0]], tm_term.start_index[[p, 0]]);
            prop_assert!(close_enough(pm_term.n[[p, 0]], tm_term.n[[p, 0]], 1e-12));
            prop_assert!(close_enough(pm_term.mean_t[[p, 0]], tm_term.mean_t[[p, 0]], 1e-10));
            prop_assert!(close_enough(pm_term.mean_y[[p, 0]], tm_term.mean_y[[p, 0]], 1e-10));
            prop_assert!(close_enough(pm_term.m_tt[[p, 0]], tm_term.m_tt[[p, 0]], 1e-10));
            prop_assert!(close_enough(pm_term.m_ty[[p, 0]], tm_term.m_ty[[p, 0]], 1e-10));
            prop_assert!(close_enough(pm_term.m_yy[[p, 0]], tm_term.m_yy[[p, 0]], 1e-10));
        }
    }
}
