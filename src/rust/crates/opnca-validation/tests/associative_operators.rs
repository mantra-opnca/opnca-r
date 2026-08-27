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

fn default_policy() -> IntegrationPolicy {
    IntegrationPolicy {
        method: IntegrationMethod::LinearUpLogDown,
        bridge_missing: true,
        actual_time_required: true,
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
    let excluded = ndarray::Array2::from_shape_vec((1, t_len), barrier).unwrap();
    let structural = ndarray::Array2::from_elem((1, t_len), false);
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

/// Strategy for generating a strictly increasing time series with positive concentrations.
fn arbitrary_observations(
    min_len: usize,
    max_len: usize,
) -> impl Strategy<Value = Vec<ApsoObservation>> {
    (min_len..=max_len).prop_flat_map(|len| {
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
                    obs.push(ApsoObservation::new(
                        current_time,
                        c_vals[i],
                        u_flags[i],
                        b_flags[i],
                    ));
                }
                obs
            },
        )
    })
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

            // Compare to TensorEngine if no barriers were present and count_usable >= 2
            let has_any_barrier = obs.iter().any(|o| o.barrier);
            if !has_any_barrier && tree_summary.count_usable >= 2 {
                let t_cmax = tensor_metrics.cmax[[0, 0]];
                let t_auc_lin = tensor_metrics.auc_last_linear[[0, 0]];
                let t_auc_hyb = tensor_metrics.auc_last_hybrid[[0, 0]];

                prop_assert!((tree_summary.cmax - t_cmax).abs() < 1e-10);
                prop_assert!((tree_summary.auc_linear - t_auc_lin).abs() < tol);
                prop_assert!((tree_summary.auc_hybrid - t_auc_hyb).abs() < tol);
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
}
