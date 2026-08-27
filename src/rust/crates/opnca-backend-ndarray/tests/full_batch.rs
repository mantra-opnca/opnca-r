//! Phase 1 gate test (spec §15): "A full batch is processed through tensor primitives
//! with no production profile loop."
//!
//! This builds one small synthetic batch (3 profiles x 5 time points, with one
//! internal missing position) and pushes it through a chain of
//! [`TensorNcaBackend`] primitives — bridging via `previous_valid_index` +
//! `gather_time`, a masked reduction, and a masked argmax — as single whole-batch
//! calls. There is no loop over profiles anywhere in this test; every primitive call
//! below is dispatched once for all three profiles at once, and the expected values
//! are checked against a hand computation to prove the masking and bridging are
//! actually being applied per profile, not accidentally ignored.

use ndarray::array;
use opnca_backend_api::TensorNcaBackend;
use opnca_backend_ndarray::NdarrayBackend;

#[test]
fn batch_flows_through_primitives_with_no_profile_loop() {
    let backend = NdarrayBackend;

    // profile 0: fully observed.
    // profile 1: internally missing at t=2 (placeholder value -999.0 must never
    //            surface in a masked result).
    // profile 2: a tied maximum at t=1 and t=2, to check earliest-index tie-breaking.
    let actual_time = array![
        [0.0, 1.0, 2.0, 3.0, 4.0],
        [0.0, 1.0, 2.0, 3.0, 4.0],
        [0.0, 1.0, 2.0, 3.0, 4.0],
    ];
    let concentration = array![
        [0.0, 10.0, 8.0, 6.0, 4.0],
        [0.0, 10.0, -999.0, 6.0, 4.0],
        [0.0, 5.0, 5.0, 5.0, 2.0],
    ];
    let usable = array![
        [true, true, true, true, true],
        [true, true, false, true, true],
        [true, true, true, true, true],
    ];

    // Interval widths (spec §5.1's H = A+ - A-): one whole-batch call.
    let interval_widths = backend.diff_time(&actual_time).unwrap();
    assert_eq!(
        interval_widths,
        array![
            [1.0, 1.0, 1.0, 1.0],
            [1.0, 1.0, 1.0, 1.0],
            [1.0, 1.0, 1.0, 1.0]
        ]
    );

    // Bridging: previous-valid index, then gather concentration and time through it
    // (spec §5.1). Both calls operate on the whole [3, 5] batch at once.
    let previous_valid = backend.previous_valid_index(&usable).unwrap();
    let bridged_concentration = backend
        .gather_time(&concentration, &previous_valid)
        .unwrap();
    let bridged_time = backend.gather_time(&actual_time, &previous_valid).unwrap();

    // Profile 1's missing placeholder (-999.0) must never appear: position t=3's
    // bridge source is t=1 (index 1), not the missing t=2.
    assert_eq!(previous_valid.row(1).to_vec(), vec![-1, 0, 1, 1, 3]);
    assert_eq!(bridged_concentration[[1, 3]], 10.0);
    assert_eq!(bridged_time[[1, 3]], 1.0);
    assert!(
        bridged_concentration[[0, 0]].is_nan(),
        "no predecessor at t=0"
    );

    // A carried-forward "filled" series built with `select`, combining the raw and
    // bridged tensors in one whole-batch call — the -999.0 placeholder must be fully
    // replaced for profile 1 at its missing position.
    let filled = backend
        .select(&usable, &concentration, &bridged_concentration)
        .unwrap();
    assert_eq!(filled.row(1).to_vec(), vec![0.0, 10.0, 10.0, 6.0, 4.0]);

    // Masked reduction (spec §4's masked `sum`): one call reduces all three profiles.
    let usable_totals = backend.masked_sum_time(&concentration, &usable).unwrap();
    assert_eq!(usable_totals, array![[28.0], [20.0], [17.0]]);
    // If the -999.0 placeholder had leaked through the mask, profile 1's total would
    // be deeply negative instead of 20.0.
    assert!(usable_totals[[1, 0]] > 0.0);

    // Masked argmax + gather (spec §6.2's Cmax/Tmax pattern), earliest-index tie
    // break for profile 2's duplicate maximum at t=1 and t=2.
    let cmax_index = backend.masked_argmax_time(&concentration, &usable).unwrap();
    assert_eq!(cmax_index, array![[1], [1], [1]]);
    let tmax = backend.gather_time(&actual_time, &cmax_index).unwrap();
    assert_eq!(tmax, array![[1.0], [1.0], [1.0]]);

    // Broadcast a per-profile anchor (here: each profile's Tmax) back across the full
    // time axis, as terminal-slope centering does in spec §7.3.
    let anchor_broadcast = backend.broadcast_over_time(&tmax, 5).unwrap();
    assert_eq!(
        anchor_broadcast,
        array![
            [1.0, 1.0, 1.0, 1.0, 1.0],
            [1.0, 1.0, 1.0, 1.0, 1.0],
            [1.0, 1.0, 1.0, 1.0, 1.0]
        ]
    );
}
