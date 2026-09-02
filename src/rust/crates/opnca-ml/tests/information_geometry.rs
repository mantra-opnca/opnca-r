use opnca_ml::geometry::*;

fn structure(
    route: AdministrationRoute,
    absorption: Option<OralAbsorptionStructure>,
    disposition: DispositionStructure,
    elimination: EliminationStructure,
    ehr: EhrStructure,
) -> ModelStructure {
    ModelStructure {
        route,
        absorption,
        disposition,
        elimination,
        ehr,
    }
}

#[test]
fn every_compositional_family_produces_finite_concentrations_and_jacobians() {
    let times = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 24.0];
    let cases = [
        PkManifoldModel::new(
            structure(
                AdministrationRoute::IvBolus,
                None,
                DispositionStructure::OneCompartment,
                EliminationStructure::Linear,
                EhrStructure::None,
            ),
            100.0,
            None,
            vec![4.0, 20.0],
        )
        .unwrap(),
        PkManifoldModel::new(
            structure(
                AdministrationRoute::Infusion,
                None,
                DispositionStructure::ThreeCompartment,
                EliminationStructure::Linear,
                EhrStructure::MassBalancedReservoir,
            ),
            100.0,
            Some(2.0),
            vec![4.0, 12.0, 2.0, 20.0, 0.7, 40.0, 0.2, 6.0, 1.0],
        )
        .unwrap(),
        PkManifoldModel::new(
            structure(
                AdministrationRoute::Oral,
                Some(OralAbsorptionStructure::DoublePeak),
                DispositionStructure::TwoCompartment,
                EliminationStructure::MichaelisMenten,
                EhrStructure::MassBalancedReservoir,
            ),
            100.0,
            None,
            vec![
                12.0, 1.5, 18.0, 2.0, 30.0, 2.0, 0.6, 0.65, 4.0, 0.2, 7.0, 1.1,
            ],
        )
        .unwrap(),
        PkManifoldModel::new(
            structure(
                AdministrationRoute::Oral,
                Some(OralAbsorptionStructure::Transit { stages: 4 }),
                DispositionStructure::ThreeCompartment,
                EliminationStructure::Linear,
                EhrStructure::None,
            ),
            100.0,
            None,
            vec![3.5, 12.0, 2.0, 20.0, 0.8, 45.0, 3.0],
        )
        .unwrap(),
        PkManifoldModel::new(
            structure(
                AdministrationRoute::Oral,
                Some(OralAbsorptionStructure::SavicGammaTransit),
                DispositionStructure::TwoCompartment,
                EliminationStructure::Linear,
                EhrStructure::None,
            ),
            100.0,
            None,
            vec![3.5, 18.0, 2.0, 30.0, 1.2, 3.4, 2.2],
        )
        .unwrap(),
    ];
    for model in cases {
        let (concentrations, jacobian) =
            model.evaluate_concentrations_and_jacobians(&times).unwrap();
        assert!(concentrations
            .iter()
            .all(|value| value.is_finite() && *value >= 0.0));
        assert!(jacobian.iter().all(|value| value.is_finite()));
        assert_eq!(jacobian.dim(), (times.len(), model.parameter_dim()));
    }
}

#[test]
fn fim_is_symmetric_and_invertible_for_rich_one_compartment_data() {
    let model = PkManifoldModel::new(
        structure(
            AdministrationRoute::Oral,
            Some(OralAbsorptionStructure::FirstOrder),
            DispositionStructure::OneCompartment,
            EliminationStructure::Linear,
            EhrStructure::None,
        ),
        100.0,
        None,
        vec![5.0, 20.0, 1.2],
    )
    .unwrap();
    let times = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0];
    let error = ResidualErrorStructure::Combined {
        sigma_add: 0.05,
        sigma_prop: 0.05,
    };
    let fim = evaluate_fisher_information_matrix(&model, &times, &error).unwrap();
    let inverse = invert_symmetric_metric(&fim).unwrap();
    for row in 0..model.parameter_dim() {
        for column in 0..model.parameter_dim() {
            assert!((fim[[row, column]] - fim[[column, row]]).abs() < 1e-9);
            let product: f64 = (0..model.parameter_dim())
                .map(|index| fim[[row, index]] * inverse[[index, column]])
                .sum();
            let expected = if row == column { 1.0 } else { 0.0 };
            assert!((product - expected).abs() < 1e-6);
        }
    }
}
