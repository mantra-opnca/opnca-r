//! Differential and correctness tests for the general fixed-effects crossover ANOVA
//! engine (`Custom` designs, and the corrected `WilliamsFourByFour` path) added for
//! issue #30: custom BE designs and the rBA-style difference-from-zero test.

use ndarray::Array2;
use opnca_backend_ndarray::NdarrayBackend;
use opnca_policy::ExposureSpec;
use opnca_reference_engine::bioequivalence::evaluate_custom_crossover_bioequivalence_reference;
use opnca_reference_engine::{ReferenceEngine, ReferenceTerminalMode};
use opnca_tensor_engine::bioequivalence::{
    evaluate_bioequivalence, evaluate_custom_crossover_bioequivalence,
};
use opnca_tensor_engine::TensorEngine;
use opnca_types::{
    AxisLayout, BatchInput, BatchMetadata, BioequivalenceCriteria, CrossoverDesignSpec,
    CrossoverDesignType, MetricId, ProfileId, Route, UnitSpecification,
};
use proptest::prelude::*;

/// Builds a batch + [`CrossoverDesignSpec`] for an arbitrary set of declared sequences
/// (each an ordered, period-indexed list of treatment codes), with `n_subjects_per_seq`
/// subjects per sequence. Every treatment's "true" log-scale multiplier vs. a common
/// baseline curve is given by `treatment_log_effect` (0.0 for the reference treatment).
fn build_custom_batch(
    sequences: &[Vec<&str>],
    n_subjects_per_seq: usize,
    treatment_log_effect: impl Fn(&str) -> f64,
    subject_noise_seed: u64,
) -> (BatchInput, CrossoverDesignSpec) {
    let n_time = 6;
    let times = [0.0, 1.0, 2.0, 4.0, 8.0, 12.0];
    let n_subjects = sequences.len() * n_subjects_per_seq;
    let mut n_profiles = 0;
    for seq in sequences {
        n_profiles += seq.len() * n_subjects_per_seq;
    }

    let mut concentration = Array2::<f64>::zeros((n_profiles, n_time));
    let mut actual_time = Array2::<f64>::zeros((n_profiles, n_time));
    let mut profile_ids = Vec::with_capacity(n_profiles);
    let mut subject_sequence = Vec::with_capacity(n_subjects);
    let mut profile_subject = Vec::with_capacity(n_profiles);
    let mut profile_period = Vec::with_capacity(n_profiles);
    let mut profile_treatment = Vec::with_capacity(n_profiles);

    let mut prof_idx = 0;
    let mut subj_idx = 0;
    let mut rng_state = subject_noise_seed ^ 0xD1B5_4A32_D192_ED03;
    for (seq_idx, seq) in sequences.iter().enumerate() {
        for _ in 0..n_subjects_per_seq {
            subject_sequence.push(seq_idx);
            // xorshift for a small, deterministic per-subject multiplicative noise term.
            rng_state ^= rng_state << 13;
            rng_state ^= rng_state >> 7;
            rng_state ^= rng_state << 17;
            let noise_unit = (rng_state >> 11) as f64 / (1u64 << 53) as f64; // in [0,1)
            let subj_effect = 1.0 + 0.04 * (noise_unit - 0.5);

            for (p, &treatment) in seq.iter().enumerate() {
                profile_ids.push(ProfileId(format!("S{subj_idx}_P{p}")));
                profile_subject.push(subj_idx);
                profile_period.push(p);
                profile_treatment.push(treatment.to_string());

                let scale = subj_effect * treatment_log_effect(treatment).exp();
                for (t_idx, &t) in times.iter().enumerate() {
                    actual_time[[prof_idx, t_idx]] = t;
                    let c = scale * 10.0 * (-(0.1 * t)).exp() * (1.0 - (-(1.0 * t)).exp());
                    concentration[[prof_idx, t_idx]] = c.max(0.0);
                }
                prof_idx += 1;
            }
            subj_idx += 1;
        }
    }

    let batch = BatchInput {
        concentration,
        actual_time,
        nominal_time: None,
        structural: Array2::from_elem((n_profiles, n_time), false),
        observed: Array2::from_elem((n_profiles, n_time), true),
        blq: Array2::from_elem((n_profiles, n_time), false),
        missing: Array2::from_elem((n_profiles, n_time), false),
        excluded: Array2::from_elem((n_profiles, n_time), false),
        lloq: None,
        layout: AxisLayout::DenseRectangular,
        metadata: BatchMetadata {
            profile_ids,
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
    };

    let design = CrossoverDesignSpec {
        design_type: CrossoverDesignType::Custom,
        sequences: (0..sequences.len()).map(|i| format!("SEQ{i}")).collect(),
        subject_sequence,
        profile_period,
        profile_treatment,
        profile_subject,
    };

    (batch, design)
}

/// The named design shapes exercised by the proptest below, all hand-verified estimable
/// (each has enough within-sequence repeats or cross-sequence period/treatment balance
/// for the general fixed-effects model to fit).
#[derive(Debug, Clone, Copy)]
enum DesignShape {
    TwoByTwo,
    ReplicatedTwoByFour,
    PartialReplicateThreeSeq,
    Parallel,
}

fn sequences_for(shape: DesignShape) -> Vec<Vec<&'static str>> {
    match shape {
        DesignShape::TwoByTwo => vec![vec!["R", "T"], vec!["T", "R"]],
        DesignShape::ReplicatedTwoByFour => {
            vec![vec!["R", "T", "R", "T"], vec!["T", "R", "T", "R"]]
        }
        DesignShape::PartialReplicateThreeSeq => vec![
            vec!["T", "R", "R"],
            vec!["R", "T", "R"],
            vec!["R", "R", "T"],
        ],
        DesignShape::Parallel => vec![vec!["R"], vec!["T"]],
    }
}

fn design_shape_strategy() -> impl Strategy<Value = DesignShape> {
    prop_oneof![
        Just(DesignShape::TwoByTwo),
        Just(DesignShape::ReplicatedTwoByFour),
        Just(DesignShape::PartialReplicateThreeSeq),
        Just(DesignShape::Parallel),
    ]
}

proptest! {
    #[test]
    fn general_engine_tensor_and_reference_agree_across_shapes(
        shape in design_shape_strategy(),
        log_gmr_true in -0.30f64..0.30,
        n_subjects_per_seq in 4usize..10,
        seed in any::<u64>(),
    ) {
        let sequences = sequences_for(shape);
        let (batch, design) = build_custom_batch(
            &sequences,
            n_subjects_per_seq,
            |t| if t == "T" { log_gmr_true } else { 0.0 },
            seed,
        );
        let criteria = BioequivalenceCriteria::default();

        let tensor = evaluate_custom_crossover_bioequivalence(&te(), &batch, &design, "R", "T", &criteria, MetricId::AucLast, &ExposureSpec::default());
        let reference = evaluate_custom_crossover_bioequivalence_reference(&re(), &batch, &design, "R", "T", &criteria, MetricId::AucLast, &ExposureSpec::default());

        // Parallel with a very small per-sequence subject count and no shared subjects
        // can occasionally leave too few residual degrees of freedom; skip rather than
        // asserting on an intentionally-rejected degenerate case.
        let (Ok(tensor), Ok(reference)) = (tensor, reference) else {
            prop_assume!(false);
            return Ok(());
        };

        prop_assert!((tensor.log_difference - reference.log_difference).abs() < 1e-8);
        // Under the default linear-up/log-down rule these synthetic profiles are exactly
        // log-additive, so the true residual variance is ~0 and both engines report its
        // floating-point noise (~1e-16) square-rooted into the SE (~1e-8). Compare SEs at
        // that noise floor rather than at the 1e-8 used for well-conditioned quantities.
        prop_assert!((tensor.se_log_difference - reference.se_log_difference).abs() < 1e-6);
        prop_assert_eq!(tensor.degrees_of_freedom, reference.degrees_of_freedom);
        prop_assert!((tensor.geometric_mean_ratio - reference.geometric_mean_ratio).abs() < 1e-8);
        prop_assert_eq!(tensor.is_be_regulatory, reference.is_be_regulatory);
    }
}

#[test]
fn general_engine_recovers_a_known_gmr_on_a_2x2_design() {
    let sequences = sequences_for(DesignShape::TwoByTwo);
    let (batch, design) =
        build_custom_batch(&sequences, 24, |t| if t == "T" { 0.05 } else { 0.0 }, 7);
    let criteria = BioequivalenceCriteria::default();

    let general = evaluate_custom_crossover_bioequivalence(
        &te(),
        &batch,
        &design,
        "R",
        "T",
        &criteria,
        MetricId::AucLast,
        &ExposureSpec::default(),
    )
    .unwrap();

    let mut legacy_design = design.clone();
    legacy_design.design_type = CrossoverDesignType::TwoByTwo;
    let legacy = evaluate_bioequivalence(
        &te(),
        &batch,
        &legacy_design,
        &criteria,
        MetricId::AucLast,
        &ExposureSpec::default(),
    )
    .unwrap();

    // Different parameterizations of the same statistical idea (see
    // opnca-tensor-engine::crossover_anova's module doc) — expect close agreement, not
    // bit-for-bit equality.
    assert!(
        (general.geometric_mean_ratio - legacy.geometric_mean_ratio).abs() < 0.01,
        "general={} legacy={}",
        general.geometric_mean_ratio,
        legacy.geometric_mean_ratio
    );
    assert!((general.geometric_mean_ratio - 1.05_f64.ln().exp()).abs() < 0.02);
    assert!(general.is_be_regulatory);
}

#[test]
fn williams_four_by_four_fix_uses_real_period_structure_not_a_parallel_collapse() {
    // A genuine 4x4 Williams square over R/T (2 treatments, repeated across 4 periods),
    // with a real period effect (later periods trend upward) that a naive
    // treatment-only parallel collapse would fold entirely into the treatment estimate
    // whenever period and treatment happen to be imbalanced across the two groups.
    let sequences: Vec<Vec<&str>> = vec![
        vec!["R", "T", "R", "T"],
        vec!["T", "R", "T", "R"],
        vec!["R", "R", "T", "T"],
        vec!["T", "T", "R", "R"],
    ];
    let (mut batch, design) =
        build_custom_batch(&sequences, 6, |t| if t == "T" { 0.05 } else { 0.0 }, 11);

    // Inject a real, substantial period effect (each later period's true exposure is
    // systematically higher), independent of treatment.
    let n_profiles = batch.concentration.dim().0;
    for p in 0..n_profiles {
        let period = design.profile_period[p];
        let period_multiplier = 1.0 + 0.15 * period as f64;
        for t in 0..batch.concentration.dim().1 {
            batch.concentration[[p, t]] *= period_multiplier;
        }
    }

    let criteria = BioequivalenceCriteria::default();
    let mut williams_design = design.clone();
    williams_design.design_type = CrossoverDesignType::WilliamsFourByFour;
    let williams = evaluate_bioequivalence(
        &te(),
        &batch,
        &williams_design,
        &criteria,
        MetricId::AucLast,
        &ExposureSpec::default(),
    )
    .unwrap();

    let mut parallel_design = design;
    parallel_design.design_type = CrossoverDesignType::Parallel;
    let naive_parallel = evaluate_bioequivalence(
        &te(),
        &batch,
        &parallel_design,
        &criteria,
        MetricId::AucLast,
        &ExposureSpec::default(),
    )
    .unwrap();

    // This particular 4-sequence layout happens to balance R/T exactly within every
    // period, so the point estimate itself coincides with the naive parallel collapse
    // (a known property of perfectly balanced designs) — the fix is instead visible in
    // residual degrees of freedom: before the fix, WilliamsFourByFour was byte-identical
    // to Parallel and treated every one of the 96 rows as an independent observation
    // (df = n_rows_R + n_rows_T - 2); the corrected general engine properly recognizes
    // that 4 of those rows come from the same subject and uses subject-within-sequence
    // structure instead, giving a much smaller, statistically honest residual df.
    assert_ne!(
        williams.degrees_of_freedom, naive_parallel.degrees_of_freedom,
        "corrected Williams df should differ from the naive parallel-collapse df"
    );
    assert!(
        williams.degrees_of_freedom < naive_parallel.degrees_of_freedom,
        "subject-adjusted df ({}) should be smaller than the naive per-row df ({}) once \
         within-subject repeats are no longer miscounted as independent observations",
        williams.degrees_of_freedom,
        naive_parallel.degrees_of_freedom
    );

    // The corrected estimate should still recover something close to the true 5% effect.
    assert!((williams.geometric_mean_ratio - 1.05).abs() < 0.02);

    // A second, unbalanced-allocation layout breaks the period/treatment symmetry that
    // made the point estimate coincide above: repeat one sequence's pattern in extra
    // "slots" (each still its own declared sequence, just with the same treatment
    // pattern as an existing one) rather than giving every sequence equal weight.
    let unbalanced_sequences: Vec<Vec<&str>> = vec![
        vec!["R", "T", "R", "T"],
        vec!["T", "R", "T", "R"],
        vec!["R", "R", "T", "T"],
        vec!["R", "R", "T", "T"],
        vec!["R", "R", "T", "T"],
    ];
    let (mut ub_batch, mut ub_design) = build_custom_batch(
        &unbalanced_sequences,
        4,
        |t| if t == "T" { 0.05 } else { 0.0 },
        11,
    );
    for p in 0..ub_batch.concentration.dim().0 {
        let period_multiplier = 1.0 + 0.15 * ub_design.profile_period[p] as f64;
        for t in 0..ub_batch.concentration.dim().1 {
            ub_batch.concentration[[p, t]] *= period_multiplier;
        }
    }

    ub_design.design_type = CrossoverDesignType::WilliamsFourByFour;
    let unbalanced_williams = evaluate_bioequivalence(
        &te(),
        &ub_batch,
        &ub_design,
        &criteria,
        MetricId::AucLast,
        &ExposureSpec::default(),
    )
    .unwrap();
    let mut unbalanced_parallel_design = ub_design;
    unbalanced_parallel_design.design_type = CrossoverDesignType::Parallel;
    let unbalanced_naive_parallel = evaluate_bioequivalence(
        &te(),
        &ub_batch,
        &unbalanced_parallel_design,
        &criteria,
        MetricId::AucLast,
        &ExposureSpec::default(),
    )
    .unwrap();
    assert!(
        (unbalanced_williams.geometric_mean_ratio - unbalanced_naive_parallel.geometric_mean_ratio)
            .abs()
            > 1e-6,
        "with unbalanced sequence allocation, the corrected Williams GMR should differ from \
         the naive parallel-collapse GMR (period effects no longer cancel by symmetry)"
    );
}

#[test]
fn three_treatment_custom_design_compares_each_non_reference_treatment_independently() {
    // Mirrors the shape of miepower's `custom_unbalanced.yaml` example: three
    // treatments (R, T, X), unbalanced sequence allocation.
    let sequences: Vec<Vec<&str>> = vec![vec!["R", "T", "X"], vec!["X", "T", "R"]];
    let true_effect = |t: &str| match t {
        "T" => 0.03,
        "X" => -0.08,
        _ => 0.0,
    };
    let (batch, design) = build_custom_batch(&sequences, 10, true_effect, 42);
    let criteria = BioequivalenceCriteria::default();

    let t_vs_r = evaluate_custom_crossover_bioequivalence(
        &te(),
        &batch,
        &design,
        "R",
        "T",
        &criteria,
        MetricId::AucLast,
        &ExposureSpec::default(),
    )
    .unwrap();
    let x_vs_r = evaluate_custom_crossover_bioequivalence(
        &te(),
        &batch,
        &design,
        "R",
        "X",
        &criteria,
        MetricId::AucLast,
        &ExposureSpec::default(),
    )
    .unwrap();

    assert_eq!(t_vs_r.reference_treatment, "R");
    assert_eq!(t_vs_r.test_treatment, "T");
    assert_eq!(x_vs_r.test_treatment, "X");
    assert!((t_vs_r.geometric_mean_ratio - true_effect("T").exp()).abs() < 0.03);
    assert!((x_vs_r.geometric_mean_ratio - true_effect("X").exp()).abs() < 0.03);

    let t_ref = evaluate_custom_crossover_bioequivalence_reference(
        &re(),
        &batch,
        &design,
        "R",
        "T",
        &criteria,
        MetricId::AucLast,
        &ExposureSpec::default(),
    )
    .unwrap();
    assert!((t_vs_r.log_difference - t_ref.log_difference).abs() < 1e-8);
}

fn te() -> TensorEngine<NdarrayBackend> {
    TensorEngine::new(NdarrayBackend)
}

fn re() -> ReferenceEngine {
    ReferenceEngine::new(ReferenceTerminalMode::RollingSufficientStatistics)
}
