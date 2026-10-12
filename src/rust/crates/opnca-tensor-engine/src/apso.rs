//! Associative Pharmacokinetic Summary Operators implementation (APSO doc §20, §21, §23, §24, §30).
//!
//! This module provides:
//! - [`StreamingNcaAccumulator`]: $O(1)$ progressive sample ingestion and real-time exposure telemetry.
//! - [`NcaSegmentTree`]: $O(\log T)$ point updates and $O(\log T)$ interval queries for interactive what-if tooling.
//! - [`reduce_tree`]: Divide-and-conquer associative binary-tree reduction.
//! - [`segmented_scan_profile`] and [`segmented_scan_batch`]: Semiring reset scans `(a, f_a) ⋆ (b, f_b)`
//!   for multi-dose occasion segmentation.

use ndarray::Array2;
use opnca_backend_api::{ApsoExposureSummary, ApsoObservation, OrderedSummary};
use opnca_policy::IntegrationPolicy;

/// Progressive $O(1)$-per-point streaming NCA exposure accumulator (APSO doc §23).
///
/// Maintains a running [`ApsoExposureSummary`] as observations arrive one at a time.
/// Supports continuous real-time exposure dashboards and progressive ingestion.
#[derive(Debug, Clone)]
pub struct StreamingNcaAccumulator {
    summary: ApsoExposureSummary,
    policy: IntegrationPolicy,
}

impl StreamingNcaAccumulator {
    /// Create a new streaming accumulator with the given integration policy.
    pub fn new(policy: IntegrationPolicy) -> Self {
        Self {
            summary: ApsoExposureSummary::empty(),
            policy,
        }
    }

    /// Append one atomic observation in $O(1)$ operations.
    #[inline]
    pub fn append(&mut self, obs: ApsoObservation) {
        let lifted = ApsoExposureSummary::lift(&obs);
        self.summary = self.summary.merge_ordered(&lifted, &self.policy);
    }

    /// Convenience helper to append an observation by individual fields.
    #[inline]
    pub fn append_point(&mut self, time: f64, conc: f64, usable: bool, barrier: bool) {
        self.append(ApsoObservation::new(time, conc, usable, barrier));
    }

    /// Read the current running exposure summary.
    #[inline]
    pub fn summary(&self) -> &ApsoExposureSummary {
        &self.summary
    }

    /// Current running linear trapezoidal AUC.
    #[inline]
    pub fn current_auc_linear(&self) -> f64 {
        self.summary.auc_linear
    }

    /// Current running linear-up / log-down trapezoidal AUC.
    #[inline]
    pub fn current_auc_hybrid(&self) -> f64 {
        self.summary.auc_hybrid
    }

    /// Current running pure log-down trapezoidal AUC.
    #[inline]
    pub fn current_auc_log(&self) -> f64 {
        self.summary.auc_log
    }

    /// Current running linear trapezoidal AUMC.
    #[inline]
    pub fn current_aumc_linear(&self) -> f64 {
        self.summary.aumc_linear
    }

    /// Current running linear-up / log-down trapezoidal AUMC.
    #[inline]
    pub fn current_aumc_hybrid(&self) -> f64 {
        self.summary.aumc_hybrid
    }

    /// Current running pure log-down trapezoidal AUMC.
    #[inline]
    pub fn current_aumc_log(&self) -> f64 {
        self.summary.aumc_log
    }

    /// Current maximum observed concentration.
    #[inline]
    pub fn current_cmax(&self) -> f64 {
        self.summary.cmax
    }

    /// Time of maximum observed concentration.
    #[inline]
    pub fn current_tmax(&self) -> f64 {
        self.summary.tmax
    }

    /// Current minimum observed concentration.
    #[inline]
    pub fn current_cmin(&self) -> f64 {
        self.summary.cmin
    }

    /// Time of minimum observed concentration.
    #[inline]
    pub fn current_tmin(&self) -> f64 {
        self.summary.tmin
    }

    /// Current last observed usable concentration.
    #[inline]
    pub fn current_clast(&self) -> f64 {
        self.summary.last_conc
    }

    /// Current last observed usable time.
    #[inline]
    pub fn current_tlast(&self) -> f64 {
        self.summary.last_time
    }

    /// Count of usable observations ingested so far.
    #[inline]
    pub fn count_usable(&self) -> usize {
        self.summary.count_usable
    }

    /// Total count of observations ingested so far.
    #[inline]
    pub fn count_total(&self) -> usize {
        self.summary.count_total
    }

    /// Reset accumulator to empty state.
    pub fn reset(&mut self) {
        self.summary = ApsoExposureSummary::empty();
    }
}

/// Binary segment tree over pharmacokinetic observations (APSO doc §24).
///
/// Supports $O(\log T)$ single-point updates (e.g. correcting a late-arriving concentration,
/// toggling exclusion, or adjusting BLQ state) and $O(\log T)$ arbitrary interval queries
/// without recomputing the whole profile from scratch.
#[derive(Debug, Clone)]
pub struct NcaSegmentTree {
    n: usize,
    tree: Vec<ApsoExposureSummary>,
    leaves: Vec<ApsoObservation>,
    policy: IntegrationPolicy,
}

impl NcaSegmentTree {
    /// Construct a segment tree from a slice of observations in $O(T)$ time.
    pub fn from_observations(observations: &[ApsoObservation], policy: IntegrationPolicy) -> Self {
        let n = observations.len();
        if n == 0 {
            return Self {
                n: 0,
                tree: Vec::new(),
                leaves: Vec::new(),
                policy,
            };
        }
        let tree = vec![ApsoExposureSummary::empty(); 4 * n];
        let leaves = observations.to_vec();
        let mut st = Self {
            n,
            tree,
            leaves,
            policy,
        };
        st.build(1, 0, n - 1);
        st
    }

    fn build(&mut self, node: usize, l: usize, r: usize) {
        if l == r {
            self.tree[node] = ApsoExposureSummary::lift(&self.leaves[l]);
        } else {
            let mid = l + (r - l) / 2;
            self.build(2 * node, l, mid);
            self.build(2 * node + 1, mid + 1, r);
            self.tree[node] =
                self.tree[2 * node].merge_ordered(&self.tree[2 * node + 1], &self.policy);
        }
    }

    /// Update an observation at `index` in $O(\log T)$ time.
    pub fn update(&mut self, index: usize, new_obs: ApsoObservation) {
        assert!(
            index < self.n,
            "index {} out of bounds (len {})",
            index,
            self.n
        );
        self.leaves[index] = new_obs;
        self.update_node(1, 0, self.n - 1, index, new_obs);
    }

    /// Update an observation by individual fields in $O(\log T)$ time.
    pub fn update_point(
        &mut self,
        index: usize,
        time: f64,
        conc: f64,
        usable: bool,
        barrier: bool,
    ) {
        self.update(index, ApsoObservation::new(time, conc, usable, barrier));
    }

    fn update_node(
        &mut self,
        node: usize,
        l: usize,
        r: usize,
        idx: usize,
        new_obs: ApsoObservation,
    ) {
        if l == r {
            self.tree[node] = ApsoExposureSummary::lift(&new_obs);
        } else {
            let mid = l + (r - l) / 2;
            if idx <= mid {
                self.update_node(2 * node, l, mid, idx, new_obs);
            } else {
                self.update_node(2 * node + 1, mid + 1, r, idx, new_obs);
            }
            self.tree[node] =
                self.tree[2 * node].merge_ordered(&self.tree[2 * node + 1], &self.policy);
        }
    }

    /// Query summary over range `[start, end]` (inclusive) in $O(\log T)$ time.
    pub fn query_range(&self, start: usize, end: usize) -> ApsoExposureSummary {
        if self.n == 0 || start > end || start >= self.n {
            return ApsoExposureSummary::empty();
        }
        let end = end.min(self.n - 1);
        self.query_node(1, 0, self.n - 1, start, end)
    }

    fn query_node(
        &self,
        node: usize,
        l: usize,
        r: usize,
        ql: usize,
        qr: usize,
    ) -> ApsoExposureSummary {
        if ql <= l && r <= qr {
            return self.tree[node];
        }
        let mid = l + (r - l) / 2;
        if qr <= mid {
            self.query_node(2 * node, l, mid, ql, qr)
        } else if ql > mid {
            self.query_node(2 * node + 1, mid + 1, r, ql, qr)
        } else {
            let left_res = self.query_node(2 * node, l, mid, ql, qr);
            let right_res = self.query_node(2 * node + 1, mid + 1, r, ql, qr);
            left_res.merge_ordered(&right_res, &self.policy)
        }
    }

    /// Read the complete profile root summary in $O(1)$ time.
    pub fn root_summary(&self) -> ApsoExposureSummary {
        if self.n == 0 {
            ApsoExposureSummary::empty()
        } else {
            self.tree[1]
        }
    }

    /// Number of observations in the segment tree.
    pub fn len(&self) -> usize {
        self.n
    }

    /// Whether the tree is empty.
    pub fn is_empty(&self) -> bool {
        self.n == 0
    }

    /// Slice of raw observations currently in the leaves.
    pub fn leaves(&self) -> &[ApsoObservation] {
        &self.leaves
    }
}

/// Divide-and-conquer associative binary tree reduction over a slice of observations.
pub fn reduce_tree(
    observations: &[ApsoObservation],
    policy: &IntegrationPolicy,
) -> ApsoExposureSummary {
    let n = observations.len();
    if n == 0 {
        return ApsoExposureSummary::empty();
    }
    if n == 1 {
        return ApsoExposureSummary::lift(&observations[0]);
    }
    let mid = n / 2;
    let left = reduce_tree(&observations[..mid], policy);
    let right = reduce_tree(&observations[mid..], policy);
    left.merge_ordered(&right, policy)
}

/// Multi-dose occasion segmented scan over a single profile (APSO doc §21).
///
/// Applies the semiring reset scan `(a, f_a) ⋆ (b, f_b)` where `occasion_starts[j] = true`
/// marks the start of a new dosing occasion. Emits a completed [`ApsoExposureSummary`]
/// for each completed occasion.
pub fn segmented_scan_profile(
    observations: &[ApsoObservation],
    occasion_starts: &[bool],
    policy: &IntegrationPolicy,
) -> Vec<ApsoExposureSummary> {
    let n = observations.len();
    if n == 0 {
        return Vec::new();
    }
    assert_eq!(
        n,
        occasion_starts.len(),
        "observations and occasion_starts lengths must match"
    );

    let mut completed = Vec::new();
    let mut current_acc = ApsoExposureSummary::empty();

    for i in 0..n {
        let is_reset = occasion_starts[i];
        if is_reset && i > 0 && !current_acc.is_empty {
            completed.push(current_acc);
            current_acc = ApsoExposureSummary::empty();
        }

        let lifted = ApsoExposureSummary::lift(&observations[i]);
        current_acc = current_acc.merge_ordered(&lifted, policy);
    }

    if !current_acc.is_empty {
        completed.push(current_acc);
    }

    completed
}

/// Multi-dose occasion segmented scan over a 2D batch of profiles (APSO doc §21).
///
/// For each profile row, runs the associative segmented scan along time and collects
/// per-occasion summaries.
pub fn segmented_scan_batch(
    time: &Array2<f64>,
    conc: &Array2<f64>,
    usable: &Array2<bool>,
    barrier: &Array2<bool>,
    occasion_starts: &Array2<bool>,
    policy: &IntegrationPolicy,
) -> Vec<Vec<ApsoExposureSummary>> {
    let (n_profiles, n_times) = time.dim();
    assert_eq!(conc.dim(), (n_profiles, n_times));
    assert_eq!(usable.dim(), (n_profiles, n_times));
    assert_eq!(barrier.dim(), (n_profiles, n_times));
    assert_eq!(occasion_starts.dim(), (n_profiles, n_times));

    let mut batch_results = Vec::with_capacity(n_profiles);

    for p in 0..n_profiles {
        let mut obs_vec = Vec::with_capacity(n_times);
        let mut occ_vec = Vec::with_capacity(n_times);
        for t in 0..n_times {
            obs_vec.push(ApsoObservation::new(
                time[[p, t]],
                conc[[p, t]],
                usable[[p, t]],
                barrier[[p, t]],
            ));
            occ_vec.push(occasion_starts[[p, t]]);
        }
        let profile_summaries = segmented_scan_profile(&obs_vec, &occ_vec, policy);
        batch_results.push(profile_summaries);
    }

    batch_results
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn streaming_accumulator_matches_batch_summary() {
        let policy = IntegrationPolicy::default();
        let obs = vec![
            ApsoObservation::new(0.0, 10.0, true, false),
            ApsoObservation::new(1.0, 8.0, true, false),
            ApsoObservation::new(2.0, 4.0, true, false),
            ApsoObservation::new(4.0, 2.0, true, false),
            ApsoObservation::new(8.0, 1.0, true, false),
        ];

        let mut streaming = StreamingNcaAccumulator::new(policy);
        for p in &obs {
            streaming.append(*p);
        }

        let tree_res = reduce_tree(&obs, &policy);
        let stream_res = streaming.summary();

        assert_eq!(stream_res.count_usable, 5);
        assert_eq!(stream_res.cmax, 10.0);
        assert_eq!(stream_res.tmax, 0.0);
        assert_eq!(stream_res.cmin, 1.0);
        assert_eq!(stream_res.tmin, 8.0);
        assert_eq!(stream_res.last_conc, 1.0);
        assert_eq!(stream_res.last_time, 8.0);

        assert!((stream_res.auc_linear - tree_res.auc_linear).abs() < 1e-12);
        assert!((stream_res.aumc_linear - tree_res.aumc_linear).abs() < 1e-12);
        assert!((stream_res.auc_hybrid - tree_res.auc_hybrid).abs() < 1e-12);
        assert!((stream_res.aumc_hybrid - tree_res.aumc_hybrid).abs() < 1e-12);
    }

    #[test]
    fn segment_tree_point_update_and_range_query() {
        let policy = IntegrationPolicy::default();
        let mut obs = vec![
            ApsoObservation::new(0.0, 10.0, true, false),
            ApsoObservation::new(1.0, 8.0, true, false),
            ApsoObservation::new(2.0, 4.0, true, false),
            ApsoObservation::new(4.0, 2.0, true, false),
            ApsoObservation::new(8.0, 1.0, true, false),
        ];

        let mut st = NcaSegmentTree::from_observations(&obs, policy);
        let initial_root = st.root_summary();
        let direct_init = reduce_tree(&obs, &policy);
        assert!((initial_root.auc_linear - direct_init.auc_linear).abs() < 1e-12);

        // Range query [1, 3] -> times 1.0, 2.0, 4.0
        let range_res = st.query_range(1, 3);
        let direct_sub = reduce_tree(&obs[1..=3], &policy);
        assert_eq!(range_res.count_usable, 3);
        assert!((range_res.auc_linear - direct_sub.auc_linear).abs() < 1e-12);
        assert!((range_res.auc_hybrid - direct_sub.auc_hybrid).abs() < 1e-12);

        // Mutate observation at index 2: conc 4.0 -> 6.0
        obs[2] = ApsoObservation::new(2.0, 6.0, true, false);
        st.update(2, obs[2]);

        let updated_root = st.root_summary();
        let expected_updated = reduce_tree(&obs, &policy);
        assert_eq!(updated_root.count_usable, 5);
        assert!((updated_root.auc_linear - expected_updated.auc_linear).abs() < 1e-12);
        assert!((updated_root.auc_hybrid - expected_updated.auc_hybrid).abs() < 1e-12);
    }

    #[test]
    fn segmented_scan_splits_multidose_occasions() {
        let policy = IntegrationPolicy::default();
        // Two occasions: Occasion 1 at t=0..12, Occasion 2 at t=12..24
        let obs = vec![
            // Occasion 1
            ApsoObservation::new(0.0, 0.0, true, false),
            ApsoObservation::new(2.0, 10.0, true, false),
            ApsoObservation::new(6.0, 5.0, true, false),
            ApsoObservation::new(12.0, 2.0, true, false),
            // Occasion 2 (reset at t=12.0)
            ApsoObservation::new(12.0, 12.0, true, false),
            ApsoObservation::new(14.0, 15.0, true, false),
            ApsoObservation::new(18.0, 8.0, true, false),
            ApsoObservation::new(24.0, 3.0, true, false),
        ];
        let occasion_starts = vec![
            true, false, false, false, // Occasion 1
            true, false, false, false, // Occasion 2
        ];

        let summaries = segmented_scan_profile(&obs, &occasion_starts, &policy);
        assert_eq!(summaries.len(), 2);

        // Occasion 1 check
        let occ1_expected = reduce_tree(&obs[0..4], &policy);
        assert_eq!(summaries[0].cmax, occ1_expected.cmax);
        assert_eq!(summaries[0].tmax, occ1_expected.tmax);
        assert!((summaries[0].auc_linear - occ1_expected.auc_linear).abs() < 1e-12);

        // Occasion 2 check
        let occ2_expected = reduce_tree(&obs[4..8], &policy);
        assert_eq!(summaries[1].cmax, occ2_expected.cmax);
        assert_eq!(summaries[1].tmax, occ2_expected.tmax);
        assert!((summaries[1].auc_linear - occ2_expected.auc_linear).abs() < 1e-12);
    }
}
