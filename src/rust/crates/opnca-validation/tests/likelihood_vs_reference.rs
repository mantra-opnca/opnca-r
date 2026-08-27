use ndarray::Array2;
use opnca_likelihood::{
    fit_censored_terminal_candidates, fit_local_censored, fit_occasion_censored,
    local_log_likelihood, occasion_log_likelihood, BoundedOptimizerConfig, CensoredTerminalConfig,
    LikelihoodCriterion, LocalModelParameters, OccasionModelParameters,
};
use opnca_reference_engine::likelihood::{
    fit_local_censored_reference, fit_occasion_censored_reference, local_log_likelihood_reference,
    occasion_log_likelihood_reference,
};
use opnca_types::{AxisLayout, BatchInput, BatchMetadata, ProfileId, Route, UnitSpecification};
use proptest::prelude::*;

fn censored_batch(
    n_profiles: usize,
    n_time: usize,
    censor_modulus: usize,
    intercept: f64,
    slope: f64,
    sigma: f64,
) -> (BatchInput, LocalModelParameters, OccasionModelParameters) {
    let mut concentration = Array2::zeros((n_profiles, n_time));
    let mut actual_time = Array2::zeros((n_profiles, n_time));
    let mut nominal_time = Array2::zeros((n_profiles, n_time));
    let mut observed = Array2::from_elem((n_profiles, n_time), true);
    let mut blq = Array2::from_elem((n_profiles, n_time), false);
    let mut lloq = Array2::zeros((n_profiles, n_time));
    let mut local_intercept = Array2::zeros((n_profiles, 1));
    let mut occasion_mean = Array2::zeros((1, n_time));

    for time in 0..n_time {
        occasion_mean[[0, time]] = intercept + slope * time as f64;
        for profile in 0..n_profiles {
            let profile_intercept = intercept + profile as f64 * 0.01;
            local_intercept[[profile, 0]] = profile_intercept;
            let model_mean = profile_intercept + slope * time as f64;
            let residual = ((profile * 11 + time * 7) % 9) as f64 / 20.0 - 0.2;
            concentration[[profile, time]] = (model_mean + residual).exp();
            actual_time[[profile, time]] = time as f64;
            nominal_time[[profile, time]] = time as f64;
            lloq[[profile, time]] = model_mean.exp();
            if (profile + time + 1) % censor_modulus == 0 {
                concentration[[profile, time]] = 0.0;
                observed[[profile, time]] = false;
                blq[[profile, time]] = true;
            }
        }
    }

    let batch = BatchInput {
        concentration,
        actual_time,
        nominal_time: Some(nominal_time),
        structural: Array2::from_elem((n_profiles, n_time), false),
        observed,
        blq,
        missing: Array2::from_elem((n_profiles, n_time), false),
        excluded: Array2::from_elem((n_profiles, n_time), false),
        lloq: Some(lloq),
        layout: AxisLayout::DenseRectangular,
        metadata: BatchMetadata {
            profile_ids: (0..n_profiles)
                .map(|profile| ProfileId(format!("P{profile}")))
                .collect(),
            dose: Array2::from_elem((n_profiles, 1), 1.0),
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
    let local = LocalModelParameters {
        intercept: local_intercept,
        slope: Array2::from_elem((n_profiles, 1), slope),
        sigma: Array2::from_elem((n_profiles, 1), sigma),
    };
    let occasion = OccasionModelParameters {
        mean: occasion_mean,
        sigma: Array2::from_elem((1, n_time), sigma),
    };
    (batch, local, occasion)
}

fn assert_close(left: f64, right: f64) {
    let tolerance = 1e-12 * left.abs().max(right.abs()).max(1.0);
    assert!((left - right).abs() <= tolerance, "{left} vs {right}");
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(200))]

    #[test]
    fn batched_likelihoods_match_independent_reference_evaluators(
        n_profiles in 1usize..20,
        n_time in 3usize..20,
        censor_modulus in 2usize..8,
        intercept in 1.0f64..5.0,
        slope in -0.8f64..-0.01,
        sigma in 0.1f64..2.0,
    ) {
        let (batch, local_parameters, occasion_parameters) = censored_batch(
            n_profiles,
            n_time,
            censor_modulus,
            intercept,
            slope,
            sigma,
        );

        let tensor_local = local_log_likelihood(&batch, &local_parameters).unwrap();
        let reference_local = local_log_likelihood_reference(&batch, &local_parameters).unwrap();
        for (profile, expected) in reference_local.iter().enumerate() {
            assert_close(
                tensor_local.log_likelihood[[profile, 0]],
                expected.log_likelihood,
            );
            prop_assert_eq!(tensor_local.observed_count[[profile, 0]], expected.observed_count);
            prop_assert_eq!(tensor_local.blq_count[[profile, 0]], expected.blq_count);
            prop_assert_eq!(tensor_local.structurally_identifiable[[profile, 0]], expected.structurally_identifiable);
            prop_assert_eq!(tensor_local.finite[[profile, 0]], expected.finite);
        }

        let tensor_occasion = occasion_log_likelihood(&batch, &occasion_parameters).unwrap();
        let reference_occasion = occasion_log_likelihood_reference(&batch, &occasion_parameters).unwrap();
        for (time, expected) in reference_occasion.iter().enumerate() {
            assert_close(
                tensor_occasion.log_likelihood[[0, time]],
                expected.log_likelihood,
            );
            prop_assert_eq!(tensor_occasion.observed_count[[0, time]], expected.observed_count);
            prop_assert_eq!(tensor_occasion.blq_count[[0, time]], expected.blq_count);
            prop_assert_eq!(tensor_occasion.structurally_identifiable[[0, time]], expected.structurally_identifiable);
            prop_assert_eq!(tensor_occasion.finite[[0, time]], expected.finite);
        }
    }
}

#[test]
fn analytical_observed_and_blq_terms_match_closed_form() {
    let (mut batch, _, _) = censored_batch(1, 4, usize::MAX, 2.0, -0.25, 0.5);
    // Three observations lie exactly on the supplied mean; the fourth is censored at
    // exactly that mean, hence contributes log(Phi(0)) = -log(2).
    for time in 0..4 {
        let mean = 2.0 - 0.25 * time as f64;
        batch.concentration[[0, time]] = mean.exp();
        batch.lloq.as_mut().unwrap()[[0, time]] = mean.exp();
    }
    batch.observed[[0, 3]] = false;
    batch.blq[[0, 3]] = true;
    let parameters = LocalModelParameters {
        intercept: Array2::from_elem((1, 1), 2.0),
        slope: Array2::from_elem((1, 1), -0.25),
        sigma: Array2::from_elem((1, 1), 0.5),
    };
    let output = local_log_likelihood(&batch, &parameters).unwrap();
    let expected = 3.0 * (-0.5_f64.ln() - 0.918_938_533_204_672_7) - std::f64::consts::LN_2;
    assert_close(output.log_likelihood[[0, 0]], expected);
}

#[test]
fn batched_optimizers_match_independent_derivative_free_controls() {
    let (batch, _, _) = censored_batch(12, 7, 5, 2.5, -0.31, 0.4);
    let config = BoundedOptimizerConfig {
        parameter_tolerance: 1e-7,
        objective_tolerance: 1e-10,
        ..BoundedOptimizerConfig::default()
    };

    let tensor_local = fit_local_censored(&batch, &config).unwrap();
    let reference_local = fit_local_censored_reference(&batch, &config).unwrap();
    for (profile, reference) in reference_local.iter().enumerate() {
        assert!(tensor_local.diagnostics.converged[[profile, 0]]);
        assert!(reference.converged);
        let actual = tensor_local.likelihood.log_likelihood[[profile, 0]];
        assert!(
            (actual - reference.log_likelihood).abs() < 2e-5,
            "profile {profile}: {actual} vs {}",
            reference.log_likelihood
        );
    }

    let tensor_occasion = fit_occasion_censored(&batch, &config).unwrap();
    let reference_occasion = fit_occasion_censored_reference(&batch, &config).unwrap();
    for (time, reference) in reference_occasion.iter().enumerate() {
        assert!(tensor_occasion.diagnostics.converged[[0, time]]);
        assert!(reference.converged);
        let actual = tensor_occasion.likelihood.log_likelihood[[0, time]];
        assert!(
            (actual - reference.log_likelihood).abs() < 2e-5,
            "occasion {time}: {actual} vs {}",
            reference.log_likelihood
        );
    }
}

#[test]
fn tiled_terminal_selected_fits_match_reference_on_the_same_suffixes() {
    let (batch, _, _) = censored_batch(6, 10, 7, 3.0, -0.28, 0.35);
    let config = CensoredTerminalConfig {
        shortlist_size: 4,
        tile_size: 2,
        exclude_tmax: true,
        criterion: LikelihoodCriterion::Bic,
        optimizer: BoundedOptimizerConfig {
            parameter_tolerance: 1e-7,
            ..BoundedOptimizerConfig::default()
        },
        ..CensoredTerminalConfig::default()
    };
    let fitted = fit_censored_terminal_candidates(&batch, &config).unwrap();
    assert!(fitted.selected_start_index.iter().all(|&start| start >= 0));

    let mut selected_batch = batch.clone();
    for profile in 0..selected_batch.concentration.nrows() {
        let start = fitted.selected_start_index[[profile, 0]] as usize;
        for time in 0..start {
            selected_batch.excluded[[profile, time]] = true;
        }
    }
    let reference = fit_local_censored_reference(&selected_batch, &config.optimizer).unwrap();
    for (profile, expected) in reference.iter().enumerate() {
        let slot = fitted.selected_slot[[profile, 0]] as usize;
        let actual = fitted.log_likelihood[[profile, slot]];
        assert!(expected.converged);
        assert!(
            (actual - expected.log_likelihood).abs() < 2e-5,
            "profile {profile}: {actual} vs {}",
            expected.log_likelihood
        );
    }
}
