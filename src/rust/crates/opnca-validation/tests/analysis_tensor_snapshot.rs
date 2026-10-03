//! Analysis-tensor snapshot contract (issue #55): input/prepared stages stay distinct,
//! the independently implemented tensor and reference preparations export identical
//! prepared snapshots, deterministic BLQ substitutions and bridge/no-bridge barriers are
//! visible in the exported masks, and field selection copies only what was asked for.

use ndarray::{array, Array2};
use opnca_backend_ndarray::NdarrayBackend;
use opnca_policy::{BlqPolicy, BlqSubstitution, MissingnessPolicy};
use opnca_reference_engine::{ReferenceEngine, ReferenceTerminalMode};
use opnca_tensor_engine::TensorEngine;
use opnca_types::{
    AnalysisTensorSnapshot, AxisLayout, BatchInput, BatchMetadata, ProfileId, Route,
    TensorSelection, TensorStage, UnitSpecification, ANALYSIS_TENSOR_SCHEMA_VERSION,
};

/// Four profiles in deliberately non-alphabetical order with irregular lengths:
/// `Z` (6 cells, predose + mid + terminal BLQ), `A` (4 cells, 2 structural padding,
/// a missing and an excluded interior cell), `M` (3 cells), `B` (6 cells, clean).
fn batch() -> BatchInput {
    let t: [f64; 6] = [0.0, 0.5, 1.0, 2.0, 4.0, 8.0];
    let actual_time = Array2::from_shape_fn((4, 6), |(p, j)| {
        if (p == 1 && j >= 4) || (p == 2 && j >= 3) {
            0.0
        } else {
            t[j]
        }
    });
    let structural =
        Array2::from_shape_fn((4, 6), |(p, j)| (p == 1 && j >= 4) || (p == 2 && j >= 3));
    let blq = array![
        [true, false, false, true, false, true],
        [false, false, false, false, false, false],
        [false, false, true, false, false, false],
        [false, false, false, false, false, false],
    ];
    let missing = array![
        [false, false, false, false, false, false],
        [false, true, false, false, false, false],
        [false, false, false, false, false, false],
        [false, false, false, false, false, false],
    ];
    let excluded = array![
        [false, false, false, false, false, false],
        [false, false, true, false, false, false],
        [false, false, false, false, false, false],
        [false, false, false, false, false, false],
    ];
    let observed = Array2::from_shape_fn((4, 6), |(p, j)| {
        !structural[[p, j]] && !blq[[p, j]] && !missing[[p, j]]
    });
    let concentration = Array2::from_shape_fn((4, 6), |(p, j)| {
        if structural[[p, j]] || blq[[p, j]] || missing[[p, j]] {
            0.0
        } else {
            20.0 * (-0.3 * t[j]).exp() + p as f64
        }
    });
    let lloq = Array2::from_shape_fn((4, 6), |(p, _)| 1.0 + p as f64);
    BatchInput {
        concentration,
        actual_time,
        nominal_time: None,
        structural,
        observed,
        blq,
        missing,
        excluded,
        lloq: Some(lloq),
        layout: AxisLayout::DenseRectangular,
        metadata: BatchMetadata {
            profile_ids: ["Z", "A", "M", "B"]
                .iter()
                .map(|s| ProfileId((*s).into()))
                .collect(),
            dose: Array2::from_elem((4, 1), 100.0),
            route: vec![Route::Extravascular; 4],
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
}

fn uniform(rule: BlqSubstitution) -> BlqPolicy {
    BlqPolicy {
        predose: rule,
        postdose: rule,
        terminal: rule,
    }
}

fn tensor_snapshot(
    input: &BatchInput,
    blq: &BlqPolicy,
    missingness: MissingnessPolicy,
) -> AnalysisTensorSnapshot {
    TensorEngine::new(NdarrayBackend)
        .prepared_snapshot(input, blq, missingness, &TensorSelection::all())
        .unwrap()
}

fn reference_snapshot(
    input: &BatchInput,
    blq: &BlqPolicy,
    missingness: MissingnessPolicy,
) -> AnalysisTensorSnapshot {
    ReferenceEngine::new(ReferenceTerminalMode::RollingSufficientStatistics)
        .prepared_snapshot(input, blq, missingness, &TensorSelection::all())
        .unwrap()
}

fn bool_tensor<'a>(s: &'a AnalysisTensorSnapshot, name: &str) -> &'a Array2<bool> {
    match &s.tensor(name).unwrap_or_else(|| panic!("no {name}")).data {
        opnca_types::TensorData::Bool(a) => a,
        _ => panic!("{name} is not bool"),
    }
}

fn f64_tensor<'a>(s: &'a AnalysisTensorSnapshot, name: &str) -> &'a Array2<f64> {
    match &s.tensor(name).unwrap_or_else(|| panic!("no {name}")).data {
        opnca_types::TensorData::F64(a) => a,
        _ => panic!("{name} is not f64"),
    }
}

#[test]
fn input_snapshot_is_the_parsed_batch_with_explicit_axes_and_coordinates() {
    let input = batch();
    let snap = AnalysisTensorSnapshot::from_input(&input, &TensorSelection::all()).unwrap();
    assert_eq!(snap.schema_version, ANALYSIS_TENSOR_SCHEMA_VERSION);
    assert_eq!(snap.stage, TensorStage::Input);
    assert_eq!(
        snap.axes
            .iter()
            .map(|a| (a.name.as_str(), a.size))
            .collect::<Vec<_>>(),
        vec![("profile", 4), ("time", 6)]
    );
    // Profile order is preserved exactly (not sorted), and the padded time index is kept.
    assert_eq!(snap.coordinates.profile_id, ["Z", "A", "M", "B"]);
    assert_eq!(snap.coordinates.time_index, [0, 1, 2, 3, 4, 5]);
    // Every v1 tensor, in fixed order; nominal_time is absent because the batch has none.
    let names: Vec<&str> = snap.tensors.iter().map(|t| t.name.as_str()).collect();
    assert_eq!(
        names,
        [
            "concentration",
            "actual_time",
            "lloq",
            "structural",
            "observed",
            "blq",
            "missing",
            "excluded"
        ]
    );
    assert!(snap.tensors.iter().all(|t| t.axes == ["profile", "time"]));
    assert_eq!(f64_tensor(&snap, "concentration"), &input.concentration);
    assert_eq!(bool_tensor(&snap, "structural"), &input.structural);
    assert_eq!(bool_tensor(&snap, "blq"), &input.blq);
    assert!(snap.policies.is_none() && snap.observation_provenance.is_none());
    // Structural padding is present (not compacted) and identifies the irregular lengths.
    let structural = bool_tensor(&snap, "structural");
    assert_eq!(
        structural
            .mapv(usize::from)
            .sum_axis(ndarray::Axis(1))
            .to_vec(),
        [0, 2, 3, 0]
    );
}

#[test]
fn preparing_never_overwrites_the_input_state() {
    let input = batch();
    let before = AnalysisTensorSnapshot::from_input(&input, &TensorSelection::all()).unwrap();
    let blq = uniform(BlqSubstitution::HalfLloq);
    let prepared = tensor_snapshot(&input, &blq, MissingnessPolicy::ExcludeAndBridge);
    let after = AnalysisTensorSnapshot::from_input(&input, &TensorSelection::all()).unwrap();
    assert_eq!(before, after);
    assert_eq!(prepared.stage, TensorStage::Prepared);
    // The prepared stage differs from the input where BLQ was substituted.
    assert_ne!(
        f64_tensor(&prepared, "concentration"),
        f64_tensor(&before, "concentration")
    );
    // ...but the original observation-state masks remain available from the input stage.
    assert!(bool_tensor(&before, "blq")[[0, 0]]);
    assert!(!bool_tensor(&prepared, "blq")[[0, 0]]);
    assert!(bool_tensor(&prepared, "blq_substituted")[[0, 0]]);
}

#[test]
fn each_deterministic_substitution_is_visible_and_matches_the_reference_engine() {
    let input = batch();
    for rule in [
        BlqSubstitution::Exclude,
        BlqSubstitution::Zero,
        BlqSubstitution::HalfLloq,
        BlqSubstitution::LloqOverSqrt2,
    ] {
        for missingness in [
            MissingnessPolicy::ExcludeAndBridge,
            MissingnessPolicy::ExcludeNoBridge,
        ] {
            let blq = uniform(rule);
            let tensor = tensor_snapshot(&input, &blq, missingness);
            let reference = reference_snapshot(&input, &blq, missingness);
            assert_eq!(tensor, reference, "{rule:?} / {missingness:?}");

            let conc = f64_tensor(&tensor, "concentration");
            let substituted = bool_tensor(&tensor, "blq_substituted");
            let usable = bool_tensor(&tensor, "usable");
            // Profile Z (LLOQ 1.0): cells 0, 3, 5 are BLQ.
            for j in [0, 3, 5] {
                match rule {
                    BlqSubstitution::Exclude => {
                        assert!(!substituted[[0, j]] && !usable[[0, j]]);
                        assert!(bool_tensor(&tensor, "excluded")[[0, j]]);
                    }
                    BlqSubstitution::Zero => {
                        assert!(substituted[[0, j]] && usable[[0, j]]);
                        assert_eq!(conc[[0, j]], 0.0);
                    }
                    BlqSubstitution::HalfLloq => assert_eq!(conc[[0, j]], 0.5),
                    BlqSubstitution::LloqOverSqrt2 => {
                        assert_eq!(conc[[0, j]], 1.0 / 2.0_f64.sqrt())
                    }
                }
            }
            // A genuinely quantified cell is never marked as substituted.
            assert!(!substituted[[3, 2]] && usable[[3, 2]]);
        }
    }
}

#[test]
fn barrier_mask_follows_the_bridge_policy_and_structural_cells_stay_unusable() {
    let input = batch();
    let blq = uniform(BlqSubstitution::Zero);
    let bridge = tensor_snapshot(&input, &blq, MissingnessPolicy::ExcludeAndBridge);
    let no_bridge = tensor_snapshot(&input, &blq, MissingnessPolicy::ExcludeNoBridge);
    assert_eq!(
        reference_snapshot(&input, &blq, MissingnessPolicy::ExcludeAndBridge),
        bridge
    );
    assert_eq!(
        reference_snapshot(&input, &blq, MissingnessPolicy::ExcludeNoBridge),
        no_bridge
    );

    let b = bool_tensor(&bridge, "barrier");
    let nb = bool_tensor(&no_bridge, "barrier");
    // Profile A: missing at [1,1], excluded at [1,2], structural padding at [1,4..].
    assert!(!b[[1, 1]] && !b[[1, 2]], "interior gaps bridge");
    assert!(
        nb[[1, 1]] && nb[[1, 2]],
        "interior gaps are barriers without bridging"
    );
    for snap in [&bridge, &no_bridge] {
        let barrier = bool_tensor(snap, "barrier");
        let usable = bool_tensor(snap, "usable");
        for (p, j) in [(1, 4), (1, 5), (2, 3), (2, 4), (2, 5)] {
            assert!(barrier[[p, j]], "structural padding is always a barrier");
            assert!(!usable[[p, j]], "structural padding is never usable");
        }
    }
    assert_eq!(
        bridge.policies.as_ref().unwrap().missingness,
        "exclude-and-bridge"
    );
    assert_eq!(
        no_bridge.policies.as_ref().unwrap().missingness,
        "exclude-no-bridge"
    );
    assert_eq!(bridge.policies.as_ref().unwrap().blq_predose, "zero");
}

#[test]
fn prepared_provenance_matches_between_engines_and_mixed_rules_agree() {
    let input = batch();
    let mixed = BlqPolicy {
        predose: BlqSubstitution::Zero,
        postdose: BlqSubstitution::HalfLloq,
        terminal: BlqSubstitution::Exclude,
    };
    let tensor = tensor_snapshot(&input, &mixed, MissingnessPolicy::ExcludeAndBridge);
    let reference = reference_snapshot(&input, &mixed, MissingnessPolicy::ExcludeAndBridge);
    assert_eq!(tensor, reference);
    let provenance = tensor.observation_provenance.as_ref().unwrap();
    assert_eq!(provenance.len(), 4);
    assert_eq!(provenance[0].blq_cells, 3);
    assert_eq!(provenance[1].structural_cells, 2);
    // Z: predose -> 0, mid-profile BLQ at t=2 -> LLOQ/2, terminal (t=8) -> excluded.
    let conc = f64_tensor(&tensor, "concentration");
    assert_eq!(conc[[0, 0]], 0.0);
    assert_eq!(conc[[0, 3]], 0.5);
    assert!(bool_tensor(&tensor, "excluded")[[0, 5]]);
}

#[test]
fn field_selection_copies_only_the_requested_tensors() {
    let input = batch();
    let only = TensorSelection::only(["usable", "concentration"]);
    let snap = TensorEngine::new(NdarrayBackend)
        .prepared_snapshot(
            &input,
            &uniform(BlqSubstitution::Zero),
            MissingnessPolicy::ExcludeAndBridge,
            &only,
        )
        .unwrap();
    let names: Vec<&str> = snap.tensors.iter().map(|t| t.name.as_str()).collect();
    assert_eq!(names, ["concentration", "usable"]);
    // 24 cells: one f64 tensor + one bool tensor, nothing else allocated.
    assert_eq!(snap.tensor_bytes(), 24 * 8 + 24);

    let full = tensor_snapshot(
        &input,
        &uniform(BlqSubstitution::Zero),
        MissingnessPolicy::ExcludeAndBridge,
    );
    assert!(full.tensor_bytes() > snap.tensor_bytes());
    // Selected values equal the corresponding full-snapshot values.
    assert_eq!(
        f64_tensor(&snap, "concentration"),
        f64_tensor(&full, "concentration")
    );
    assert_eq!(bool_tensor(&snap, "usable"), bool_tensor(&full, "usable"));
    assert_eq!(snap.coordinates, full.coordinates);

    // The reference engine honours the same selection.
    let reference = ReferenceEngine::new(ReferenceTerminalMode::RefitEachSuffix)
        .prepared_snapshot(
            &input,
            &uniform(BlqSubstitution::Zero),
            MissingnessPolicy::ExcludeAndBridge,
            &only,
        )
        .unwrap();
    assert_eq!(reference, snap);
}

#[test]
fn unknown_or_absent_fields_are_errors_not_silent_omissions() {
    let input = batch();
    let engine = TensorEngine::new(NdarrayBackend);
    let blq = uniform(BlqSubstitution::Zero);
    let policy = MissingnessPolicy::ExcludeAndBridge;

    let unknown = engine.prepared_snapshot(&input, &blq, policy, &TensorSelection::only(["bogus"]));
    assert!(unknown.unwrap_err().contains("unknown tensor field"));

    // `usable` exists only at the prepared stage.
    let input_stage =
        AnalysisTensorSnapshot::from_input(&input, &TensorSelection::only(["usable"]));
    assert!(input_stage.unwrap_err().contains("unknown tensor field"));

    // nominal_time is a valid field but this batch does not carry it.
    let absent = engine.prepared_snapshot(
        &input,
        &blq,
        policy,
        &TensorSelection::only(["nominal_time"]),
    );
    assert!(absent.unwrap_err().contains("does not carry it"));
}
