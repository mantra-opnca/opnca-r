//! `proptest` strategies for generating random-but-valid [`BatchInput`]s.

use ndarray::Array2;
use opnca_types::{AxisLayout, BatchInput, BatchMetadata, ProfileId, Route, UnitSpecification};
use proptest::prelude::*;

/// Same random batch as [`arbitrary_batch`], but every profile is given `route`
/// instead of the default `Extravascular` (spec §6.4's route-dependent identifiability
/// rules need route variety to exercise). Dose is left at `arbitrary_batch`'s fixed
/// `100.0` — nonzero and shared is all Phase 5's dose-metric formulas need to check
/// agreement, no need to randomize it too.
pub fn arbitrary_batch_with_route(
    n_profiles: usize,
    n_time: usize,
    route: Route,
) -> impl Strategy<Value = BatchInput> {
    arbitrary_batch(n_profiles, n_time).prop_map(move |mut batch| {
        batch.metadata.route = vec![route; n_profiles];
        batch
    })
}

/// A random batch with `n_profiles` profiles and `n_time` time positions (`n_time`
/// must be at least 3). Actual times are strictly increasing (spec §3.2's invariant).
/// Each profile's first two positions are always usable, so every profile has at
/// least one valid AUC segment and a defined Cmax/Tmax — this sidesteps the
/// "no usable data at all" edge case, which is covered separately by dedicated unit
/// tests rather than fuzzed here. Positions from index 2 onward are randomly marked
/// missing, to exercise bridging.
pub fn arbitrary_batch(n_profiles: usize, n_time: usize) -> impl Strategy<Value = BatchInput> {
    assert!(
        n_time >= 3,
        "arbitrary_batch needs at least 3 time positions"
    );
    let time_deltas = proptest::collection::vec(1e-2f64..5.0, n_profiles * (n_time - 1));
    let concentrations = proptest::collection::vec(0.0f64..100.0, n_profiles * n_time);
    let extra_missing = proptest::collection::vec(any::<bool>(), n_profiles * (n_time - 2));

    (time_deltas, concentrations, extra_missing).prop_map(move |(deltas, concs, extra)| {
        let mut actual_time = Array2::<f64>::zeros((n_profiles, n_time));
        let mut concentration = Array2::<f64>::zeros((n_profiles, n_time));
        let mut missing = Array2::<bool>::from_elem((n_profiles, n_time), false);

        for i in 0..n_profiles {
            let mut t = 0.0;
            for j in 0..n_time {
                if j > 0 {
                    t += deltas[i * (n_time - 1) + (j - 1)];
                }
                actual_time[[i, j]] = t;
                concentration[[i, j]] = concs[i * n_time + j];
            }
            for j in 2..n_time {
                missing[[i, j]] = extra[i * (n_time - 2) + (j - 2)];
            }
        }

        BatchInput {
            concentration,
            actual_time,
            nominal_time: None,
            structural: Array2::from_elem((n_profiles, n_time), false),
            observed: Array2::from_elem((n_profiles, n_time), true),
            blq: Array2::from_elem((n_profiles, n_time), false),
            missing,
            excluded: Array2::from_elem((n_profiles, n_time), false),
            lloq: None,
            layout: AxisLayout::DenseRectangular,
            metadata: BatchMetadata {
                profile_ids: (0..n_profiles)
                    .map(|i| ProfileId(format!("P{i}")))
                    .collect(),
                dose: Array2::from_elem((n_profiles, 1), 100.0),
                route: vec![Route::Extravascular; n_profiles],
                infusion_duration: None,
                interval_bounds: None,
                urine: None,
                first_dose_profile_index: None,
                units: UnitSpecification {
                    concentration: "ng/mL".into(),
                    time: "h".into(),
                    dose: "mg".into(),
                },
            },
        }
    })
}
