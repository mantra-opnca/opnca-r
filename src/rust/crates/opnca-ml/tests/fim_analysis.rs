use opnca_ml::geometry::*;

fn structure(
    absorption: OralAbsorptionStructure,
    disposition: DispositionStructure,
) -> ModelStructure {
    ModelStructure {
        route: AdministrationRoute::Oral,
        absorption: Some(absorption),
        disposition,
        elimination: EliminationStructure::Linear,
        ehr: EhrStructure::None,
    }
}

fn profile_from_model(id: &str, model: &PkManifoldModel, times: &[f64]) -> FimProfile {
    FimProfile {
        profile_id: id.into(),
        times: times.to_vec(),
        concentrations: model.evaluate_concentrations(times).unwrap(),
        dose: model.dose,
        administration: match model.structure.route {
            AdministrationRoute::IvBolus => Administration::iv_bolus(),
            AdministrationRoute::Oral => Administration::oral(),
            AdministrationRoute::Infusion => {
                Administration::infusion(model.infusion_duration.unwrap()).unwrap()
            }
        },
        lloq: None,
    }
}

#[test]
fn default_log_likelihood_recovers_indomethacin_biphasic_tail() {
    let one_compartment = ModelStructure {
        route: AdministrationRoute::IvBolus,
        absorption: None,
        disposition: DispositionStructure::OneCompartment,
        elimination: EliminationStructure::Linear,
        ehr: EhrStructure::None,
    };
    let two_compartment = ModelStructure {
        disposition: DispositionStructure::TwoCompartment,
        ..one_compartment
    };
    let profile = FimProfile {
        profile_id: "indometh-1-regression".into(),
        times: vec![0.25, 0.5, 0.75, 1.0, 1.25, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0],
        concentrations: vec![
            1.5, 0.94, 0.78, 0.48, 0.37, 0.19, 0.12, 0.11, 0.08, 0.07, 0.05,
        ],
        dose: 25.0,
        administration: Administration::iv_bolus(),
        lloq: None,
    };
    let config = ModelSearchConfig {
        candidate_pool: Some(vec![one_compartment, two_compartment]),
        max_iterations: 20,
        ..Default::default()
    };
    let report = identify_base_model(&profile, &config).unwrap();
    assert_eq!(report.recommended_structure, two_compartment);
    assert!(matches!(
        report.recommended_fit.observation_error,
        ResidualErrorStructure::LogNormal { .. }
    ));
}

#[test]
fn zero_observation_uses_censored_lognormal_likelihood() {
    let target = structure(
        OralAbsorptionStructure::FirstOrder,
        DispositionStructure::OneCompartment,
    );
    let model = PkManifoldModel::new(target, 100.0, None, vec![4.0, 20.0, 1.2]).unwrap();
    let times = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 24.0];
    let mut profile = profile_from_model("censored", &model, &times);
    profile.concentrations[6] = 0.0;
    let report = identify_base_model(
        &profile,
        &ModelSearchConfig {
            error_structure: ResidualErrorStructure::LogNormal {
                sigma_log: 0.15,
                lloq: Some(0.05),
            },
            candidate_pool: Some(vec![target]),
            max_iterations: 10,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(report.recommended_fit.resolved_lloq, Some(0.05));
    assert!(report.recommended_fit.log_likelihood.is_finite());
}

#[test]
fn lagged_two_compartment_is_a_first_class_candidate() {
    let target = structure(
        OralAbsorptionStructure::LaggedFirstOrder,
        DispositionStructure::TwoCompartment,
    );
    let model =
        PkManifoldModel::new(target, 100.0, None, vec![3.5, 18.0, 2.0, 30.0, 1.4, 0.6]).unwrap();
    let times = [
        0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 24.0, 36.0,
    ];
    let profile = profile_from_model("lag-2c", &model, &times);
    let config = ModelSearchConfig {
        candidate_pool: Some(vec![
            structure(
                OralAbsorptionStructure::FirstOrder,
                DispositionStructure::OneCompartment,
            ),
            structure(
                OralAbsorptionStructure::LaggedFirstOrder,
                DispositionStructure::OneCompartment,
            ),
            structure(
                OralAbsorptionStructure::FirstOrder,
                DispositionStructure::TwoCompartment,
            ),
            target,
        ]),
        max_iterations: 12,
        ..Default::default()
    };
    let report = identify_base_model(&profile, &config).unwrap();
    assert_eq!(report.recommended_structure, target);
}

#[test]
fn fixed_infusion_duration_is_not_a_parameter() {
    let target = ModelStructure {
        route: AdministrationRoute::Infusion,
        absorption: None,
        disposition: DispositionStructure::TwoCompartment,
        elimination: EliminationStructure::Linear,
        ehr: EhrStructure::None,
    };
    assert_eq!(target.parameter_names(), vec!["CL", "V1", "Q2", "V2"]);
    let model = PkManifoldModel::new(target, 100.0, Some(2.0), vec![4.0, 15.0, 2.0, 25.0]).unwrap();
    let profile = profile_from_model(
        "infusion",
        &model,
        &[0.25, 0.5, 1.0, 2.0, 3.0, 6.0, 12.0, 24.0],
    );
    assert_eq!(profile.administration.infusion_duration, Some(2.0));
}

#[test]
fn sparse_candidates_are_reported_as_not_estimable() {
    let simple = structure(
        OralAbsorptionStructure::FirstOrder,
        DispositionStructure::OneCompartment,
    );
    let complex = ModelStructure {
        ehr: EhrStructure::MassBalancedReservoir,
        disposition: DispositionStructure::ThreeCompartment,
        absorption: Some(OralAbsorptionStructure::DoublePeak),
        ..simple
    };
    let model = PkManifoldModel::new(simple, 100.0, None, vec![4.0, 20.0, 1.2]).unwrap();
    let profile = profile_from_model("sparse", &model, &[0.25, 0.5, 1.0, 2.0, 8.0]);
    let report = identify_base_model(
        &profile,
        &ModelSearchConfig {
            candidate_pool: Some(vec![simple, complex]),
            max_iterations: 5,
            ..Default::default()
        },
    )
    .unwrap();
    let failure = report
        .candidate_failures
        .iter()
        .find(|failure| failure.structure == complex)
        .unwrap();
    assert!(!failure.structurally_eligible);
}

#[test]
fn cohort_report_selects_shared_structure_and_emits_iiv_screening() {
    let target = structure(
        OralAbsorptionStructure::FirstOrder,
        DispositionStructure::OneCompartment,
    );
    let times = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0];
    let profiles: Vec<_> = (0..8)
        .map(|index| {
            let model = PkManifoldModel::new(
                target,
                100.0,
                None,
                vec![3.0 + index as f64 * 0.5, 20.0, 1.2],
            )
            .unwrap();
            profile_from_model(&format!("subject-{index}"), &model, &times)
        })
        .collect();
    let report = identify_cohort_base_model(
        &profiles,
        &ModelSearchConfig {
            candidate_pool: Some(vec![target]),
            max_iterations: 8,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(report.cohort_recommended_structure, target);
    assert!(report
        .screening_disclaimer
        .contains("not a nonlinear mixed-effects"));
    assert_eq!(report.cohort_parameters.len(), 3);
    assert!(report
        .cohort_parameters
        .iter()
        .any(|parameter| parameter.name == "CL_F"));
}

#[test]
fn cohort_coverage_uses_every_subject_as_the_denominator() {
    let simple = structure(
        OralAbsorptionStructure::FirstOrder,
        DispositionStructure::OneCompartment,
    );
    let dense_only = ModelStructure {
        disposition: DispositionStructure::ThreeCompartment,
        elimination: EliminationStructure::MichaelisMenten,
        ehr: EhrStructure::MassBalancedReservoir,
        ..simple
    };
    let generating = PkManifoldModel::new(simple, 100.0, None, vec![1.2, 18.0, 1.1]).unwrap();
    let mut profiles = Vec::new();
    for subject in 0..5 {
        let times = if subject == 0 {
            vec![
                0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 18.0,
            ]
        } else {
            vec![0.0, 0.5, 1.0, 2.0, 4.0, 8.0]
        };
        profiles.push(FimProfile {
            profile_id: format!("coverage-{subject}"),
            concentrations: generating.evaluate_concentrations(&times).unwrap(),
            times,
            dose: 100.0,
            administration: Administration::oral(),
            lloq: None,
        });
    }
    let report = identify_cohort_base_model(
        &profiles,
        &ModelSearchConfig {
            candidate_pool: Some(vec![dense_only, simple]),
            minimum_cohort_coverage: 0.80,
            max_iterations: 4,
            ..Default::default()
        },
    )
    .unwrap();
    let support = report
        .candidate_support
        .iter()
        .find(|candidate| candidate.structure == dense_only)
        .unwrap();
    assert_eq!(support.eligible_subjects, 1);
    assert_eq!(support.successful_subjects, 1);
    assert!((support.coverage - 0.2).abs() < 1e-12);
    assert_eq!(report.cohort_recommended_structure, simple);
}

#[test]
fn commutable_fixed_transit_winners_surface_savic_as_a_pooled_solution() {
    let transit_two = structure(
        OralAbsorptionStructure::Transit { stages: 2 },
        DispositionStructure::OneCompartment,
    );
    let transit_four = structure(
        OralAbsorptionStructure::Transit { stages: 4 },
        DispositionStructure::OneCompartment,
    );
    let savic = structure(
        OralAbsorptionStructure::SavicGammaTransit,
        DispositionStructure::OneCompartment,
    );
    let times = [
        0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 18.0, 24.0,
    ];
    let profiles: Vec<_> = (0..8)
        .map(|subject| {
            let generating_structure = if subject % 2 == 0 {
                transit_two
            } else {
                transit_four
            };
            let ktr = if subject % 2 == 0 { 1.8 } else { 3.2 };
            let model =
                PkManifoldModel::new(generating_structure, 100.0, None, vec![3.5, 20.0, ktr])
                    .unwrap();
            profile_from_model(&format!("commutable-{subject}"), &model, &times)
        })
        .collect();
    let report = identify_cohort_base_model(
        &profiles,
        &ModelSearchConfig {
            candidate_pool: Some(vec![transit_two, transit_four, savic]),
            max_iterations: 10,
            ..Default::default()
        },
    )
    .unwrap();
    let pooled = report.pooled_transit_screening.unwrap();
    assert_eq!(pooled.commutable_subjects, profiles.len());
    assert_eq!(pooled.savic_structure, savic);
    assert!(pooled.is_viable_pooled_solution);
    assert_eq!(pooled.savic_successful_subjects, profiles.len());
    assert!(pooled
        .rationale
        .contains("viable pooled screening alternative"));
}

#[test]
fn robust_initial_estimates_preserve_target_structure() {
    let target = structure(
        OralAbsorptionStructure::Transit { stages: 3 },
        DispositionStructure::OneCompartment,
    );
    let model = PkManifoldModel::new(target, 100.0, None, vec![4.0, 20.0, 2.5]).unwrap();
    let profile = profile_from_model(
        "transit",
        &model,
        &[0.1, 0.25, 0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 24.0],
    );
    let report = provide_robust_initial_estimates(
        &profile,
        target,
        &ModelSearchConfig {
            max_iterations: 8,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(report.target_structure, target);
    assert!(report
        .nonmem_theta_block
        .contains("screening initial values"));
}

#[test]
fn excluded_predose_and_missing_rows_leave_the_fit_unchanged() {
    // The same profile fitted (a) from only its quantified postdose points and (b) from an
    // ADaM-style table that also carries an excluded row, a retained predose row and a
    // missing assay. Eligibility is resolved before fitting, so the two must agree exactly.
    let one_compartment = ModelStructure {
        route: AdministrationRoute::IvBolus,
        absorption: None,
        disposition: DispositionStructure::OneCompartment,
        elimination: EliminationStructure::Linear,
        ehr: EhrStructure::None,
    };
    let times = [0.25, 0.5, 0.75, 1.0, 1.25, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0];
    let concs = [
        1.5, 0.94, 0.78, 0.48, 0.37, 0.19, 0.12, 0.11, 0.08, 0.07, 0.05,
    ];
    let quantified = |t: f64, c: f64| FimObservation {
        time: t,
        concentration: Some(c),
        state: ObservationState::Quantified,
    };
    let clean: Vec<FimObservation> = times
        .iter()
        .zip(&concs)
        .map(|(t, c)| quantified(*t, *c))
        .collect();
    let mut noisy = clean.clone();
    noisy.push(FimObservation {
        time: -0.25,
        concentration: Some(0.4),
        state: ObservationState::Quantified,
    });
    noisy.push(FimObservation {
        time: 0.0,
        concentration: Some(99.0),
        state: ObservationState::Excluded,
    });
    noisy.push(FimObservation {
        time: 7.0,
        concentration: None,
        state: ObservationState::Missing,
    });

    let build = |rows: &[FimObservation]| {
        FimProfile::from_observations(
            "TA-003",
            25.0,
            Administration::iv_bolus(),
            None,
            rows,
            PredosePolicy::Omit,
        )
        .unwrap()
    };
    let (clean_profile, clean_counts) = build(&clean);
    let (noisy_profile, noisy_counts) = build(&noisy);
    assert_eq!(clean_profile, noisy_profile);
    assert_eq!(
        (
            noisy_counts.excluded,
            noisy_counts.predose,
            noisy_counts.missing
        ),
        (1, 1, 1)
    );
    assert_eq!(clean_counts.retained, noisy_counts.retained);

    let config = ModelSearchConfig {
        candidate_pool: Some(vec![one_compartment]),
        max_iterations: 20,
        ..Default::default()
    };
    assert_eq!(
        identify_base_model(&clean_profile, &config).unwrap(),
        identify_base_model(&noisy_profile, &config).unwrap()
    );
}
