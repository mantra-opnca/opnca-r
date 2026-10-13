//! Algebraic and differential property tests for Associative Pharmacokinetic Summary Operators (APSO).
//!
//! Validates:
//! - Arbitrary binary merge tree reduction matches whole-batch tensor engine and sequential folds.
//! - Streaming $O(1)$ progressive ingestion matches whole-batch results.
//! - Segment tree $O(\log T)$ point corrections match full scratch recomputation.
//! - Segmented-scan multi-dose resets match independent occasion slicing.
//! - Missingness barrier versus bridge semantics.

use opnca_backend_api::{ApsoExposureSummary, ApsoObservation, OrderedSummary};
use opnca_backend_ndarray::NdarrayBackend;
use opnca_policy::{IntegrationMethod, IntegrationPolicy};
use opnca_tensor_engine::{
    reduce_tree, segmented_scan_profile, NcaSegmentTree, StreamingNcaAccumulator, TensorEngine,
};
use opnca_types::{AxisLayout, BatchInput, BatchMetadata, ProfileId, Route, UnitSpecification};
use proptest::prelude::*;
use proptest::strategy::BoxedStrategy;

/// The associative summaries (`ApsoExposureSummary`, the segment tree and the streaming
/// accumulator) cover the observed samples only; the IV-bolus dose-time -> first-sample
/// segment (spec §5.8) is a function of the origin plus the first two samples and is added
/// by the engines outside the monoid. These comparisons therefore disable it, and the
/// engine-level fused-vs-APSO agreement with it enabled is tested in
/// `leading_area_iv_bolus.rs`.
fn default_policy() -> IntegrationPolicy {
    IntegrationPolicy {
        method: IntegrationMethod::LinearUpLogDown,
        bridge_missing: true,
        actual_time_required: true,
        aumc_linear_rule: opnca_policy::AumcLinearRule::default(),
        iv_bolus_c0: opnca_policy::IvBolusC0Policy::None,
    }
}

/// Helper to build a single-profile BatchInput from a slice of observations.
fn batch_from_observations(obs: &[ApsoObservation]) -> BatchInput {
    let t_len = obs.len();
    let mut times = Vec::with_capacity(t_len);
    let mut concs = Vec::with_capacity(t_len);
    let mut usable = Vec::with_capacity(t_len);
    let mut barrier = Vec::with_capacity(t_len);

    for o in obs {
        times.push(o.time);
        concs.push(o.conc);
        usable.push(o.usable);
        barrier.push(o.barrier);
    }

    let actual_time = ndarray::Array2::from_shape_vec((1, t_len), times).unwrap();
    let concentration = ndarray::Array2::from_shape_vec((1, t_len), concs).unwrap();
    let observed = ndarray::Array2::from_shape_vec((1, t_len), usable).unwrap();
    let missing = ndarray::Array2::from_elem((1, t_len), false);
    let excluded = ndarray::Array2::from_elem((1, t_len), false);
    let structural = ndarray::Array2::from_shape_vec((1, t_len), barrier).unwrap();
    let blq = ndarray::Array2::from_elem((1, t_len), false);

    BatchInput {
        concentration,
        actual_time,
        nominal_time: None,
        structural,
        observed,
        blq,
        missing,
        excluded,
        lloq: None,
        layout: AxisLayout::DenseRectangular,
        metadata: BatchMetadata {
            profile_ids: vec![ProfileId("TEST-1".into())],
            dose: ndarray::array![[100.0]],
            route: vec![Route::IntravenousBolus],
            infusion_duration: None,
            interval_bounds: None,
            urine: None,
            first_dose_profile_index: None,
            units: UnitSpecification {
                concentration: "mg/L".into(),
                time: "h".into(),
                dose: "mg".into(),
            },
        },
    }
}

/// Build a single-profile `BatchInput` from raw per-cell mask columns, for
/// fixtures that need to distinguish `excluded`/`structural`/`missing`
/// directly (unlike [`batch_from_observations`], which always maps
/// `ApsoObservation.barrier` onto `structural`).
fn batch_from_raw(
    times: &[f64],
    concs: &[f64],
    observed: &[bool],
    missing: &[bool],
    excluded: &[bool],
    structural: &[bool],
    blq: &[bool],
) -> BatchInput {
    let t_len = times.len();
    let actual_time = ndarray::Array2::from_shape_vec((1, t_len), times.to_vec()).unwrap();
    let concentration = ndarray::Array2::from_shape_vec((1, t_len), concs.to_vec()).unwrap();
    let observed = ndarray::Array2::from_shape_vec((1, t_len), observed.to_vec()).unwrap();
    let missing = ndarray::Array2::from_shape_vec((1, t_len), missing.to_vec()).unwrap();
    let excluded = ndarray::Array2::from_shape_vec((1, t_len), excluded.to_vec()).unwrap();
    let structural = ndarray::Array2::from_shape_vec((1, t_len), structural.to_vec()).unwrap();
    let blq = ndarray::Array2::from_shape_vec((1, t_len), blq.to_vec()).unwrap();

    BatchInput {
        concentration,
        actual_time,
        nominal_time: None,
        structural,
        observed,
        blq,
        missing,
        excluded,
        lloq: None,
        layout: AxisLayout::DenseRectangular,
        metadata: BatchMetadata {
            profile_ids: vec![ProfileId("TEST-1".into())],
            dose: ndarray::array![[100.0]],
            route: vec![Route::IntravenousBolus],
            infusion_duration: None,
            interval_bounds: None,
            urine: None,
            first_dose_profile_index: None,
            units: UnitSpecification {
                concentration: "mg/L".into(),
                time: "h".into(),
                dose: "mg".into(),
            },
        },
    }
}

/// The `barrier` value a correctly-behaving caller would compute for a given
/// cell and policy, matching `opnca_tensor_engine`'s private `barrier_mask`
/// exactly (`structural || (!bridge_missing && (excluded || missing))`).
fn expected_barrier(structural: bool, excluded: bool, missing: bool, bridge_missing: bool) -> bool {
    structural || (!bridge_missing && (excluded || missing))
}

/// The `usable` value a correctly-behaving caller would compute for a given
/// cell, matching `opnca_tensor_engine`'s private `usable_mask` exactly
/// (`observed && !structural && !blq && !missing && !excluded`).
fn expected_usable(
    observed: bool,
    structural: bool,
    blq: bool,
    missing: bool,
    excluded: bool,
) -> bool {
    observed && !structural && !blq && !missing && !excluded
}

/// NaN-aware equality for comparing `ExposureMetricsBatch` fields, where
/// `NaN` (e.g. an undefined AUC when no segment ever bridges, or an
/// all-unusable profile's extrema) is itself the agreed, meaningful value on
/// both sides rather than a mismatch.
fn nan_aware_eq(a: f64, b: f64) -> bool {
    (a.is_nan() && b.is_nan()) || (a - b).abs() < 1e-8 * (1.0 + a.abs().max(b.abs()))
}

/// Closed-form linear and linear-up/log-down trapezoidal AUC between two
/// adjacent points, for asserting expected bridge contributions directly
/// (mirrors `ApsoExposureSummary::calculate_bridge`'s AUC terms, which are
/// private to `opnca-backend-api`).
fn expected_bridge_auc(t1: f64, c1: f64, t2: f64, c2: f64) -> (f64, f64) {
    let dt = t2 - t1;
    let auc_lin = 0.5 * (c1 + c2) * dt;
    let auc_hyb = if c1 > c2 && c2 > 0.0 {
        (c1 - c2) * dt / (c1 / c2).ln()
    } else {
        auc_lin
    };
    (auc_lin, auc_hyb)
}

/// Strategy for generating a strictly increasing time series with positive
/// concentrations, of exactly `len` observations.
fn arbitrary_observations_of_len(len: usize) -> impl Strategy<Value = Vec<ApsoObservation>> {
    let time_steps = proptest::collection::vec(0.5f64..5.0, len);
    let concs = proptest::collection::vec(0.1f64..100.0, len);
    let usable_flags = proptest::collection::vec(proptest::bool::weighted(0.85), len);
    let barrier_flags = proptest::collection::vec(proptest::bool::weighted(0.1), len);

    (time_steps, concs, usable_flags, barrier_flags).prop_map(
        move |(steps, c_vals, u_flags, b_flags)| {
            let mut current_time = 0.0;
            let mut obs = Vec::with_capacity(steps.len());
            for i in 0..steps.len() {
                if i > 0 {
                    current_time += steps[i];
                }
                // Production `usable_mask`/`barrier_mask` are mutually
                // exclusive: every condition `barrier_mask` sets true
                // (structural, excluded, or non-bridged missing) also
                // forces `usable_mask` false for that same cell. A
                // usable=true, barrier=true observation is therefore not
                // a state `batch_from_observations` can faithfully
                // reproduce as a `BatchInput` (it maps `barrier` onto
                // `structural`, which would independently force
                // `usable_mask` false regardless of the `usable` flag) —
                // force barrier off whenever usable is set, so generated
                // cases stay representable and comparable against
                // `TensorEngine::compute_exposure_metrics`.
                let barrier = b_flags[i] && !u_flags[i];
                obs.push(ApsoObservation::new(
                    current_time,
                    c_vals[i],
                    u_flags[i],
                    barrier,
                ));
            }
            obs
        },
    )
}

/// Strategy for generating a strictly increasing time series with positive concentrations.
fn arbitrary_observations(
    min_len: usize,
    max_len: usize,
) -> impl Strategy<Value = Vec<ApsoObservation>> {
    (min_len..=max_len).prop_flat_map(arbitrary_observations_of_len)
}

/// Strategy for a multi-profile batch: all profiles share one randomly
/// chosen time length (a dense `BatchInput` requires a rectangular array),
/// but each profile's times/concentrations/usable/barrier flags are drawn
/// independently.
fn arbitrary_batch_observations(
    min_profiles: usize,
    max_profiles: usize,
    min_len: usize,
    max_len: usize,
) -> impl Strategy<Value = Vec<Vec<ApsoObservation>>> {
    (min_len..=max_len).prop_flat_map(move |len| {
        proptest::collection::vec(
            arbitrary_observations_of_len(len),
            min_profiles..=max_profiles,
        )
    })
}

/// Build a multi-profile `BatchInput` from same-length per-profile
/// observation vectors (see [`batch_from_observations`] for the single-
/// profile case this generalizes).
fn multi_profile_batch_from_observations(profiles: &[Vec<ApsoObservation>]) -> BatchInput {
    let n_profiles = profiles.len();
    let t_len = profiles[0].len();
    let mut times = Vec::with_capacity(n_profiles * t_len);
    let mut concs = Vec::with_capacity(n_profiles * t_len);
    let mut usable = Vec::with_capacity(n_profiles * t_len);
    let mut barrier = Vec::with_capacity(n_profiles * t_len);
    for profile in profiles {
        assert_eq!(
            profile.len(),
            t_len,
            "all profiles must share one time length"
        );
        for o in profile {
            times.push(o.time);
            concs.push(o.conc);
            usable.push(o.usable);
            barrier.push(o.barrier);
        }
    }

    let actual_time = ndarray::Array2::from_shape_vec((n_profiles, t_len), times).unwrap();
    let concentration = ndarray::Array2::from_shape_vec((n_profiles, t_len), concs).unwrap();
    let observed = ndarray::Array2::from_shape_vec((n_profiles, t_len), usable).unwrap();
    let missing = ndarray::Array2::from_elem((n_profiles, t_len), false);
    let excluded = ndarray::Array2::from_elem((n_profiles, t_len), false);
    let structural = ndarray::Array2::from_shape_vec((n_profiles, t_len), barrier).unwrap();
    let blq = ndarray::Array2::from_elem((n_profiles, t_len), false);

    BatchInput {
        concentration,
        actual_time,
        nominal_time: None,
        structural,
        observed,
        blq,
        missing,
        excluded,
        lloq: None,
        layout: AxisLayout::DenseRectangular,
        metadata: BatchMetadata {
            profile_ids: (0..n_profiles)
                .map(|i| ProfileId(format!("TEST-{i}")))
                .collect(),
            dose: ndarray::Array2::from_elem((n_profiles, 1), 100.0),
            route: vec![Route::IntravenousBolus; n_profiles],
            infusion_duration: None,
            interval_bounds: None,
            urine: None,
            first_dose_profile_index: None,
            units: UnitSpecification {
                concentration: "mg/L".into(),
                time: "h".into(),
                dose: "mg".into(),
            },
        },
    }
}

/// A binary tree for associative evaluation.
#[derive(Debug, Clone)]
enum MergeTree {
    Leaf(usize),
    Node(Box<MergeTree>, Box<MergeTree>),
}

fn arbitrary_tree(l: usize, r: usize) -> BoxedStrategy<MergeTree> {
    if l == r {
        Just(MergeTree::Leaf(l)).boxed()
    } else if r == l + 1 {
        Just(MergeTree::Node(
            Box::new(MergeTree::Leaf(l)),
            Box::new(MergeTree::Leaf(r)),
        ))
        .boxed()
    } else {
        (l..r)
            .prop_flat_map(move |mid| {
                (arbitrary_tree(l, mid), arbitrary_tree(mid + 1, r))
                    .prop_map(|(left, right)| MergeTree::Node(Box::new(left), Box::new(right)))
            })
            .boxed()
    }
}

fn eval_tree(
    tree: &MergeTree,
    obs: &[ApsoObservation],
    policy: &IntegrationPolicy,
) -> ApsoExposureSummary {
    match tree {
        MergeTree::Leaf(idx) => ApsoExposureSummary::lift(&obs[*idx]),
        MergeTree::Node(left, right) => {
            let l_res = eval_tree(left, obs, policy);
            let r_res = eval_tree(right, obs, policy);
            l_res.merge_ordered(&r_res, policy)
        }
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(100))]

    /// Property 1: Arbitrary random binary merge trees agree with linear whole-batch tensor engine.
    #[test]
    fn random_binary_tree_matches_whole_batch_tensor_engine(
        obs in arbitrary_observations(4, 12).prop_flat_map(|obs| {
            let len = obs.len();
            (Just(obs), arbitrary_tree(0, len - 1))
        }),
    ) {
        let (obs, tree) = obs;
        let policy = default_policy();
        let tree_summary = eval_tree(&tree, &obs, &policy);

        // Evaluate with divide-and-conquer
        let dnc_summary = reduce_tree(&obs, &policy);

        // Evaluate with StreamingNcaAccumulator
        let mut stream = StreamingNcaAccumulator::new(policy);
        for p in &obs {
            stream.append(*p);
        }
        let stream_summary = *stream.summary();

        // Evaluate with TensorEngine
        let batch = batch_from_observations(&obs);
        let tensor = TensorEngine::new(NdarrayBackend);
        let tensor_metrics = tensor.compute_exposure_metrics(&batch, &policy).unwrap();

        // Assert equivalence between tree, divide-and-conquer, and streaming
        prop_assert_eq!(tree_summary.count_usable, dnc_summary.count_usable);
        prop_assert_eq!(tree_summary.count_usable, stream_summary.count_usable);

        if tree_summary.count_usable > 0 {
            prop_assert_eq!(tree_summary.cmax, dnc_summary.cmax);
            prop_assert_eq!(tree_summary.tmax, dnc_summary.tmax);
            prop_assert_eq!(tree_summary.cmin, dnc_summary.cmin);
            prop_assert_eq!(tree_summary.tmin, dnc_summary.tmin);

            let tol = 1e-10 * (1.0 + tree_summary.auc_linear.abs());
            prop_assert!((tree_summary.auc_linear - dnc_summary.auc_linear).abs() < tol);
            prop_assert!((tree_summary.auc_linear - stream_summary.auc_linear).abs() < tol);
            prop_assert!((tree_summary.auc_hybrid - dnc_summary.auc_hybrid).abs() < tol);
            prop_assert!((tree_summary.auc_hybrid - stream_summary.auc_hybrid).abs() < tol);
            prop_assert!((tree_summary.auc_log - dnc_summary.auc_log).abs() < tol);
            prop_assert!((tree_summary.auc_log - stream_summary.auc_log).abs() < tol);

            // Compare to TensorEngine whenever there are at least two usable
            // points, including barrier/bridging cases — the differential
            // comparison is no longer skipped for barrier-bearing profiles
            // now that `ApsoExposureSummary::merge_ordered`'s bridge gate is
            // edge-local (`leading_barrier`/`trailing_barrier`) and matches
            // `barrier_mask`'s already-policy-resolved semantics exactly.
            if tree_summary.count_usable >= 2 {
                let t_cmax = tensor_metrics.cmax[[0, 0]];
                let t_auc_lin = tensor_metrics.auc_last_linear[[0, 0]];
                let t_auc_hyb = tensor_metrics.auc_last_hybrid[[0, 0]];
                let t_auc_log = tensor_metrics.auc_last_log[[0, 0]];

                prop_assert!((tree_summary.cmax - t_cmax).abs() < 1e-10);
                // AUC/AUMC are only comparable as finite values when at least
                // one usable-to-usable bridge actually formed anywhere in the
                // profile; otherwise the production fused kernel reports NaN
                // (no defined segment) while the monoid's raw accumulated
                // state is a zero contribution — both are the correct
                // representation for their own layer, so assert the NaN
                // case explicitly rather than comparing zero to NaN.
                if tree_summary.has_segment {
                    prop_assert!((tree_summary.auc_linear - t_auc_lin).abs() < tol);
                    prop_assert!((tree_summary.auc_hybrid - t_auc_hyb).abs() < tol);
                    prop_assert!((tree_summary.auc_log - t_auc_log).abs() < tol);
                } else {
                    prop_assert!(t_auc_lin.is_nan());
                    prop_assert!(t_auc_hyb.is_nan());
                    prop_assert!(t_auc_log.is_nan());
                }
            }
        }
    }

    /// Property 2: Segment tree point updates match full scratch recomputations.
    #[test]
    fn segment_tree_point_updates_match_recompute(
        mut obs in arbitrary_observations(4, 16),
        mut_idx in 0usize..16,
        new_conc in 0.5f64..50.0,
        new_usable in proptest::bool::ANY,
    ) {
        let len = obs.len();
        let mut_idx = mut_idx % len;
        let policy = default_policy();

        let mut st = NcaSegmentTree::from_observations(&obs, policy);

        // Mutate leaf at mut_idx
        obs[mut_idx].conc = new_conc;
        obs[mut_idx].usable = new_usable;
        st.update(mut_idx, obs[mut_idx]);

        let root_res = st.root_summary();
        let expected = reduce_tree(&obs, &policy);

        prop_assert_eq!(root_res.count_usable, expected.count_usable);
        if root_res.count_usable > 0 {
            let tol = 1e-10 * (1.0 + root_res.auc_linear.abs());
            prop_assert!((root_res.cmax - expected.cmax).abs() < 1e-10);
            prop_assert!((root_res.tmax - expected.tmax).abs() < 1e-10);
            prop_assert!((root_res.auc_linear - expected.auc_linear).abs() < tol);
            prop_assert!((root_res.auc_hybrid - expected.auc_hybrid).abs() < tol);
            prop_assert!((root_res.aumc_linear - expected.aumc_linear).abs() < tol);
            prop_assert!((root_res.aumc_hybrid - expected.aumc_hybrid).abs() < tol);
        }
    }

    /// Property 3: Segmented scan across multi-dose occasions matches independent occasion slicing.
    #[test]
    fn segmented_scan_matches_independent_occasion_slicing(
        occ1 in arbitrary_observations(3, 8),
        occ2 in arbitrary_observations(3, 8),
    ) {
        let policy = default_policy();

        // Make occ2 start after occ1 ends
        let t1_last = occ1.last().unwrap().time;
        let mut occ2_shifted = occ2.clone();
        for p in &mut occ2_shifted {
            p.time += t1_last + 2.0;
        }

        let mut combined = occ1.clone();
        combined.extend_from_slice(&occ2_shifted);

        let mut occasion_starts = vec![false; combined.len()];
        occasion_starts[0] = true;
        occasion_starts[occ1.len()] = true;

        let occasion_summaries = segmented_scan_profile(&combined, &occasion_starts, &policy);
        prop_assert_eq!(occasion_summaries.len(), 2);

        let expected1 = reduce_tree(&occ1, &policy);
        let expected2 = reduce_tree(&occ2_shifted, &policy);

        prop_assert_eq!(occasion_summaries[0].count_usable, expected1.count_usable);
        prop_assert_eq!(occasion_summaries[1].count_usable, expected2.count_usable);

        if expected1.count_usable > 0 {
            let tol1 = 1e-10 * (1.0 + expected1.auc_linear.abs());
            prop_assert!((occasion_summaries[0].auc_linear - expected1.auc_linear).abs() < tol1);
            prop_assert!((occasion_summaries[0].auc_hybrid - expected1.auc_hybrid).abs() < tol1);
        }

        if expected2.count_usable > 0 {
            let tol2 = 1e-10 * (1.0 + expected2.auc_linear.abs());
            prop_assert!((occasion_summaries[1].auc_linear - expected2.auc_linear).abs() < tol2);
            prop_assert!((occasion_summaries[1].auc_hybrid - expected2.auc_hybrid).abs() < tol2);
        }
    }

    /// Property 4: `TensorEngine::compute_exposure_metrics_apso` (the production
    /// wiring, issue #12 follow-up) matches `compute_exposure_metrics`'s actual
    /// `ExposureMetricsBatch` output field-for-field on multi-profile batches,
    /// under both `bridge_missing` settings. Earlier coverage (Property 1) only
    /// checked `ApsoExposureSummary`'s own fields via `reduce_tree` on a single
    /// profile — this exercises the real per-row wiring
    /// (`segmented_scan_batch`'s batch indexing) and the actual output type.
    #[test]
    fn apso_wiring_matches_fused_exposure_metrics_batch(
        profiles in arbitrary_batch_observations(1, 6, 4, 12),
        bridge_missing in proptest::bool::ANY,
        exact_aumc in proptest::bool::ANY,
    ) {
        // Both linear-segment AUMC rules: the APSO bridge and the fused kernel each
        // read `aumc_linear_rule` independently, so this also pins that they agree
        // on which formula the policy selects.
        let aumc_linear_rule = if exact_aumc {
            opnca_policy::AumcLinearRule::ExactPiecewiseLinear
        } else {
            opnca_policy::AumcLinearRule::TrapezoidOnMoment
        };
        let policy = IntegrationPolicy {
            method: IntegrationMethod::LinearUpLogDown,
            bridge_missing,
            actual_time_required: true,
            aumc_linear_rule,
            iv_bolus_c0: opnca_policy::IvBolusC0Policy::default(),
        };
        let batch = multi_profile_batch_from_observations(&profiles);
        let tensor = TensorEngine::new(NdarrayBackend);
        let fused = tensor.compute_exposure_metrics(&batch, &policy).unwrap();
        let apso = tensor.compute_exposure_metrics_apso(&batch, &policy).unwrap();

        for p in 0..profiles.len() {
            prop_assert!(
                nan_aware_eq(fused.cmax[[p, 0]], apso.cmax[[p, 0]]),
                "cmax mismatch at profile {p}: fused={} apso={}", fused.cmax[[p, 0]], apso.cmax[[p, 0]]
            );
            prop_assert!(
                nan_aware_eq(fused.tmax[[p, 0]], apso.tmax[[p, 0]]),
                "tmax mismatch at profile {p}: fused={} apso={}", fused.tmax[[p, 0]], apso.tmax[[p, 0]]
            );
            prop_assert!(
                nan_aware_eq(fused.cmin[[p, 0]], apso.cmin[[p, 0]]),
                "cmin mismatch at profile {p}: fused={} apso={}", fused.cmin[[p, 0]], apso.cmin[[p, 0]]
            );
            prop_assert!(
                nan_aware_eq(fused.tmin[[p, 0]], apso.tmin[[p, 0]]),
                "tmin mismatch at profile {p}: fused={} apso={}", fused.tmin[[p, 0]], apso.tmin[[p, 0]]
            );
            prop_assert!(
                nan_aware_eq(fused.clast[[p, 0]], apso.clast[[p, 0]]),
                "clast mismatch at profile {p}: fused={} apso={}", fused.clast[[p, 0]], apso.clast[[p, 0]]
            );
            prop_assert!(
                nan_aware_eq(fused.tlast[[p, 0]], apso.tlast[[p, 0]]),
                "tlast mismatch at profile {p}: fused={} apso={}", fused.tlast[[p, 0]], apso.tlast[[p, 0]]
            );
            prop_assert!(
                nan_aware_eq(fused.auc_last_linear[[p, 0]], apso.auc_last_linear[[p, 0]]),
                "auc_last_linear mismatch at profile {p}: fused={} apso={}",
                fused.auc_last_linear[[p, 0]], apso.auc_last_linear[[p, 0]]
            );
            prop_assert!(
                nan_aware_eq(fused.aumc_last_linear[[p, 0]], apso.aumc_last_linear[[p, 0]]),
                "aumc_last_linear mismatch at profile {p}: fused={} apso={}",
                fused.aumc_last_linear[[p, 0]], apso.aumc_last_linear[[p, 0]]
            );
            prop_assert!(
                nan_aware_eq(fused.auc_last_hybrid[[p, 0]], apso.auc_last_hybrid[[p, 0]]),
                "auc_last_hybrid mismatch at profile {p}: fused={} apso={}",
                fused.auc_last_hybrid[[p, 0]], apso.auc_last_hybrid[[p, 0]]
            );
            prop_assert!(
                nan_aware_eq(fused.aumc_last_hybrid[[p, 0]], apso.aumc_last_hybrid[[p, 0]]),
                "aumc_last_hybrid mismatch at profile {p}: fused={} apso={}",
                fused.aumc_last_hybrid[[p, 0]], apso.aumc_last_hybrid[[p, 0]]
            );
            prop_assert!(
                nan_aware_eq(fused.auc_last_log[[p, 0]], apso.auc_last_log[[p, 0]]),
                "auc_last_log mismatch at profile {p}: fused={} apso={}",
                fused.auc_last_log[[p, 0]], apso.auc_last_log[[p, 0]]
            );
            prop_assert!(
                nan_aware_eq(fused.aumc_last_log[[p, 0]], apso.aumc_last_log[[p, 0]]),
                "aumc_last_log mismatch at profile {p}: fused={} apso={}",
                fused.aumc_last_log[[p, 0]], apso.aumc_last_log[[p, 0]]
            );
        }
    }
}

/// A hard barrier (structural padding) must block bridging even under the
/// default `bridge_missing = true` policy — `barrier_mask` treats structural
/// padding as unconditional, regardless of the
/// missingness-bridging policy (spec §5.1/§8.2). Before the
/// `leading_barrier`/`trailing_barrier` fix, `merge_ordered`'s
/// `can_bridge = policy.bridge_missing || !has_barrier` made this
/// unconditionally `true` whenever `bridge_missing = true`, silently
/// bridging straight across the structural cell.
#[test]
fn hard_barrier_blocks_bridge_under_bridge_missing_true() {
    let policy = default_policy();
    let obs = [
        ApsoObservation::new(0.0, 10.0, true, false),
        ApsoObservation::new(1.0, 0.0, false, true), // structural: hard barrier
        ApsoObservation::new(2.0, 6.0, true, false),
        ApsoObservation::new(3.0, 3.0, true, false),
    ];

    let full = reduce_tree(&obs, &policy);
    // Only the t=2..t=3 trapezoid should contribute; the t=0..t=2 bridge is blocked.
    assert!(full.has_segment, "t=2..t=3 does successfully bridge");
    let tail_only = reduce_tree(&obs[2..], &policy);
    assert!((full.auc_linear - tail_only.auc_linear).abs() < 1e-12);
    assert!((full.auc_hybrid - tail_only.auc_hybrid).abs() < 1e-12);
    assert!((full.aumc_linear - tail_only.aumc_linear).abs() < 1e-12);
    // Cmax/extrema still see every usable point, unaffected by bridging.
    assert_eq!(full.cmax, 10.0);
    assert_eq!(full.tmax, 0.0);
    assert_eq!(full.last_time, 3.0);
    assert_eq!(full.last_conc, 3.0);

    // Cross-check against the independently implemented tensor engine.
    let batch = batch_from_observations(&obs);
    let tensor = TensorEngine::new(NdarrayBackend);
    let metrics = tensor.compute_exposure_metrics(&batch, &policy).unwrap();
    assert!((full.auc_linear - metrics.auc_last_linear[[0, 0]]).abs() < 1e-10);
    assert!((full.auc_hybrid - metrics.auc_last_hybrid[[0, 0]]).abs() < 1e-10);
    assert!((full.aumc_linear - metrics.aumc_last_linear[[0, 0]]).abs() < 1e-10);
    assert_eq!(full.cmax, metrics.cmax[[0, 0]]);
    assert_eq!(full.last_conc, metrics.clast[[0, 0]]);
    assert_eq!(full.last_time, metrics.tlast[[0, 0]]);
}

/// An ordinary missing (not excluded/structural) gap is a soft barrier: it
/// blocks bridging only when the policy disables bridging.
#[test]
fn soft_missing_gap_blocks_bridge_when_bridge_missing_false() {
    let policy = IntegrationPolicy {
        method: IntegrationMethod::LinearUpLogDown,
        bridge_missing: false,
        actual_time_required: true,
        aumc_linear_rule: opnca_policy::AumcLinearRule::default(),
        iv_bolus_c0: opnca_policy::IvBolusC0Policy::default(),
    };
    let times = [0.0, 1.0, 2.0];
    let concs = [10.0, 0.0, 6.0];
    let observed = [true, false, true];
    let missing = [false, true, false];
    let excluded = [false, false, false];
    let structural = [false, false, false];
    let blq = [false, false, false];

    let obs: Vec<ApsoObservation> = (0..3)
        .map(|i| {
            let usable =
                expected_usable(observed[i], structural[i], blq[i], missing[i], excluded[i]);
            let barrier = expected_barrier(
                structural[i],
                excluded[i],
                missing[i],
                policy.bridge_missing,
            );
            ApsoObservation::new(times[i], concs[i], usable, barrier)
        })
        .collect();

    let full = reduce_tree(&obs, &policy);
    // The two usable points never bridge (barrier-blocked), so no segment is
    // ever formed: AUC/AUMC are undefined (matching the fused kernel's own
    // `has_segment`-gated NaN, not a physically meaningless zero), even
    // though the raw accumulated `auc_linear`/`auc_hybrid` internal state is
    // (correctly, for the monoid) a zero contribution rather than NaN.
    assert!(!full.has_segment);
    assert!((full.auc_linear - 0.0).abs() < 1e-12);
    assert!((full.auc_hybrid - 0.0).abs() < 1e-12);

    let batch = batch_from_raw(
        &times,
        &concs,
        &observed,
        &missing,
        &excluded,
        &structural,
        &blq,
    );
    let tensor = TensorEngine::new(NdarrayBackend);
    let metrics = tensor.compute_exposure_metrics(&batch, &policy).unwrap();
    assert!(
        metrics.auc_last_linear[[0, 0]].is_nan(),
        "production fused kernel reports AUC-last as NaN when no segment ever bridges"
    );
    assert!(metrics.auc_last_hybrid[[0, 0]].is_nan());
    // Cmax/Clast/Tlast remain well-defined from the individual usable points.
    assert_eq!(metrics.clast[[0, 0]], 6.0);
    assert_eq!(metrics.tlast[[0, 0]], 2.0);
}

/// The same ordinary missing gap bridges normally once `bridge_missing` is
/// enabled (the soft-barrier suppression must not misfire once switched on).
#[test]
fn soft_missing_gap_bridges_when_bridge_missing_true() {
    let policy = default_policy(); // bridge_missing: true
    let times = [0.0, 1.0, 2.0];
    let concs = [10.0, 0.0, 6.0];
    let observed = [true, false, true];
    let missing = [false, true, false];
    let excluded = [false, false, false];
    let structural = [false, false, false];
    let blq = [false, false, false];

    let obs: Vec<ApsoObservation> = (0..3)
        .map(|i| {
            let usable =
                expected_usable(observed[i], structural[i], blq[i], missing[i], excluded[i]);
            let barrier = expected_barrier(
                structural[i],
                excluded[i],
                missing[i],
                policy.bridge_missing,
            );
            ApsoObservation::new(times[i], concs[i], usable, barrier)
        })
        .collect();

    let full = reduce_tree(&obs, &policy);
    assert!(full.has_segment);
    let (expected_lin, expected_hyb) = expected_bridge_auc(0.0, 10.0, 2.0, 6.0);
    assert!((full.auc_linear - expected_lin).abs() < 1e-12);
    assert!((full.auc_hybrid - expected_hyb).abs() < 1e-12);

    let batch = batch_from_raw(
        &times,
        &concs,
        &observed,
        &missing,
        &excluded,
        &structural,
        &blq,
    );
    let tensor = TensorEngine::new(NdarrayBackend);
    let metrics = tensor.compute_exposure_metrics(&batch, &policy).unwrap();
    assert!((full.auc_linear - metrics.auc_last_linear[[0, 0]]).abs() < 1e-10);
    assert!((full.auc_hybrid - metrics.auc_last_hybrid[[0, 0]]).abs() < 1e-10);
}

/// Regression test for the non-local staleness half of the barrier bug: an
/// early hard barrier must not suppress an unrelated, later, barrier-free
/// gap in the same profile. The "later gap" here is a BLQ-unusable cell,
/// which `barrier_mask` never treats as a barrier (BLQ doesn't appear in its
/// formula at all) — so it must bridge regardless of the earlier exclusion.
/// Before the edge-scoped `leading_barrier`/`trailing_barrier` fix, the old
/// whole-block sticky `has_barrier` field would remain `true` forever after
/// the first excluded cell, wrongly blocking this later bridge too.
#[test]
fn early_barrier_does_not_suppress_unrelated_later_gap() {
    let policy = IntegrationPolicy {
        method: IntegrationMethod::LinearUpLogDown,
        bridge_missing: false,
        actual_time_required: true,
        aumc_linear_rule: opnca_policy::AumcLinearRule::default(),
        iv_bolus_c0: opnca_policy::IvBolusC0Policy::default(),
    };
    let times = [0.0, 1.0, 2.0, 3.0, 4.0];
    let concs = [10.0, 0.0, 8.0, 0.0, 4.0];
    let observed = [true, false, true, true, true];
    let missing = [false, false, false, false, false];
    let excluded = [false, true, false, false, false];
    let structural = [false, false, false, false, false];
    let blq = [false, false, false, true, false];

    let obs: Vec<ApsoObservation> = (0..5)
        .map(|i| {
            let usable =
                expected_usable(observed[i], structural[i], blq[i], missing[i], excluded[i]);
            let barrier = expected_barrier(
                structural[i],
                excluded[i],
                missing[i],
                policy.bridge_missing,
            );
            ApsoObservation::new(times[i], concs[i], usable, barrier)
        })
        .collect();

    let full = reduce_tree(&obs, &policy);
    // t=0..t=2 bridge is blocked (excluded barrier at t=1); t=2..t=4 bridges
    // normally (t=3 is BLQ-unusable, never a barrier).
    assert!(full.has_segment);
    let (expected_lin, expected_hyb) = expected_bridge_auc(2.0, 8.0, 4.0, 4.0);
    assert!((full.auc_linear - expected_lin).abs() < 1e-12);
    assert!((full.auc_hybrid - expected_hyb).abs() < 1e-12);

    let batch = batch_from_raw(
        &times,
        &concs,
        &observed,
        &missing,
        &excluded,
        &structural,
        &blq,
    );
    let tensor = TensorEngine::new(NdarrayBackend);
    let metrics = tensor.compute_exposure_metrics(&batch, &policy).unwrap();
    assert!((full.auc_linear - metrics.auc_last_linear[[0, 0]]).abs() < 1e-10);
    assert!((full.auc_hybrid - metrics.auc_last_hybrid[[0, 0]]).abs() < 1e-10);
}
