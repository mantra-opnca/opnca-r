use std::collections::BTreeMap;
use std::path::Path;

use ndarray::{Array2, Axis};
use opnca_ml::data::{
    generate_synthetic_corpus, load_theoph_csv, AbsorptionModel, CorpusPartition, DispositionModel,
    SyntheticCorpusConfig, SyntheticProfileTruth,
};
use opnca_ml::pk_ode_model::direct_fit::{
    fit_direct_pk_ode, DirectFitConfig, DirectFitMode, DirectFitReport,
};
use opnca_types::{BatchInput, Route};
use serde::{Deserialize, Serialize};

#[derive(Debug, Serialize)]
struct OralDecoderDiagnostic {
    protocol: &'static str,
    interpretation: &'static str,
    synthetic_corpus: SyntheticCorpusConfig,
    synthetic_profiles: Vec<SyntheticProfileDescriptor>,
    synthetic_unconstrained: DirectFitReport,
    synthetic_oral_apparent_no_lag: DirectFitReport,
    synthetic_strata: Vec<StratumComparison>,
    parameter_recovery: Vec<ParameterRecovery>,
    theoph: Option<TheophDiagnostic>,
    amortized_theoph: Option<AmortizedSummary>,
}

#[derive(Debug, Serialize)]
struct SyntheticProfileDescriptor {
    profile_id: String,
    partition: CorpusPartition,
    absorption_model: AbsorptionModel,
    disposition_model: DispositionModel,
    elimination_model: opnca_ml::data::EliminationModel,
}

#[derive(Debug, Serialize)]
struct StratumComparison {
    stratum: String,
    profiles: usize,
    unconstrained_log_rmse: f64,
    oral_apparent_no_lag_log_rmse: f64,
}

#[derive(Debug, Serialize)]
struct ParameterRecovery {
    parameter: String,
    compatible_profiles: usize,
    unconstrained_median_absolute_relative_error: f64,
    oral_apparent_no_lag_median_absolute_relative_error: f64,
}

#[derive(Debug, Serialize)]
struct TheophDiagnostic {
    dataset: opnca_ml::data::TheophDatasetManifest,
    positive_concentrations_at_declared_dose_time: usize,
    note: &'static str,
    unconstrained: DirectFitReport,
    oral_apparent_no_lag: DirectFitReport,
}

#[derive(Debug, Deserialize)]
struct AmortizedAssessment {
    full_profile_curve: Vec<AmortizedCurvePoint>,
}

#[derive(Debug, Deserialize)]
struct AmortizedCurvePoint {
    actual_time: f64,
    observed_concentration: f64,
    reconstructed_mean: f64,
}

#[derive(Debug, Serialize)]
struct AmortizedSummary {
    source_report: String,
    points: usize,
    all_point_log_rmse: f64,
    postdose_log_rmse: f64,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = std::env::args().collect::<Vec<_>>();
    if args.len() < 2 {
        return Err(
            "usage: diagnose_oral_ode REPORT.json [THEOPH.csv] [AMORTIZED_ASSESSMENT.json] [synthetic_profiles] [epochs]"
                .into(),
        );
    }
    let corpus_config = SyntheticCorpusConfig {
        profiles: args.get(4).map_or(Ok(320), |value| value.parse())?,
        ..SyntheticCorpusConfig::default()
    };
    let fit_config = DirectFitConfig {
        epochs: args.get(5).map_or(Ok(400), |value| value.parse())?,
        ..DirectFitConfig::default()
    };
    let corpus = generate_synthetic_corpus(&corpus_config)?;
    let selected = corpus
        .profiles
        .iter()
        .enumerate()
        .filter(|(profile, truth)| {
            corpus.observed.metadata.route[*profile] == Route::Extravascular
                && truth.partition != CorpusPartition::Train
        })
        .map(|(profile, _)| profile)
        .collect::<Vec<_>>();
    if selected.is_empty() {
        return Err("the configured corpus contains no held-out oral profiles".into());
    }
    let synthetic_truth = select_profiles(&corpus.truth, &selected);
    let descriptors = selected
        .iter()
        .map(|&profile| SyntheticProfileDescriptor {
            profile_id: corpus.truth.metadata.profile_ids[profile].0.clone(),
            partition: corpus.profiles[profile].partition,
            absorption_model: corpus.profiles[profile].absorption_model,
            disposition_model: corpus.profiles[profile].disposition_model,
            elimination_model: corpus.profiles[profile].elimination_model,
        })
        .collect::<Vec<_>>();
    let selected_truths = selected
        .iter()
        .map(|&profile| corpus.profiles[profile].clone())
        .collect::<Vec<_>>();
    println!(
        "fitting {} held-out synthetic oral profiles, unconstrained",
        selected.len()
    );
    let synthetic_unconstrained =
        fit_direct_pk_ode(&synthetic_truth, DirectFitMode::Unconstrained, &fit_config)?;
    println!("fitting held-out synthetic oral profiles, lag=0 and F=1");
    let synthetic_constrained = fit_direct_pk_ode(
        &synthetic_truth,
        DirectFitMode::OralApparentNoLag,
        &fit_config,
    )?;
    let synthetic_strata = stratum_comparisons(
        &selected_truths,
        &synthetic_unconstrained,
        &synthetic_constrained,
    );
    let parameter_recovery = parameter_recovery(
        &selected_truths,
        &synthetic_unconstrained,
        &synthetic_constrained,
    );

    let theoph = if let Some(path) = args.get(2) {
        let (batch, dataset) = load_theoph_csv(Path::new(path))?;
        println!("fitting Theoph, unconstrained");
        let unconstrained = fit_direct_pk_ode(&batch, DirectFitMode::Unconstrained, &fit_config)?;
        println!("fitting Theoph, lag=0 and F=1");
        let constrained = fit_direct_pk_ode(&batch, DirectFitMode::OralApparentNoLag, &fit_config)?;
        let positive_at_zero = (0..batch.concentration.dim().0)
            .flat_map(|profile| (0..batch.concentration.dim().1).map(move |time| (profile, time)))
            .filter(|&(profile, time)| {
                !batch.structural[[profile, time]]
                    && batch.actual_time[[profile, time]].abs() <= 1e-12
                    && batch.concentration[[profile, time]] > 1e-12
            })
            .count();
        Some(TheophDiagnostic {
            dataset,
            positive_concentrations_at_declared_dose_time: positive_at_zero,
            note: "A single-dose oral ODE initialized at the declared dose time has structural concentration zero there; positive time-zero values cannot be fitted by either mode.",
            unconstrained,
            oral_apparent_no_lag: constrained,
        })
    } else {
        None
    };
    let amortized_theoph = args
        .get(3)
        .map(|path| amortized_summary(Path::new(path)))
        .transpose()?;
    let report = OralDecoderDiagnostic {
        protocol: "direct-pk-ode-decoder-diagnostic/v1",
        interpretation: "Direct fits bypass the neural encoder. Synthetic fits use clean held-out oral curves; Theoph fits use all quantifiable observations. The lag=0/F=1 run interprets oral clearance and volumes as apparent parameters.",
        synthetic_corpus: corpus_config,
        synthetic_profiles: descriptors,
        synthetic_unconstrained,
        synthetic_oral_apparent_no_lag: synthetic_constrained,
        synthetic_strata,
        parameter_recovery,
        theoph,
        amortized_theoph,
    };
    std::fs::write(&args[1], serde_json::to_vec_pretty(&report)?)?;
    println!("decoder diagnostic report: {}", args[1]);
    Ok(())
}

fn select_profiles(batch: &BatchInput, indices: &[usize]) -> BatchInput {
    let select = |array: &Array2<f64>| array.select(Axis(0), indices);
    let select_bool = |array: &Array2<bool>| array.select(Axis(0), indices);
    let mut selected = batch.clone();
    selected.concentration = select(&batch.concentration);
    selected.actual_time = select(&batch.actual_time);
    selected.nominal_time = batch.nominal_time.as_ref().map(select);
    selected.structural = select_bool(&batch.structural);
    selected.observed = select_bool(&batch.observed);
    selected.blq = select_bool(&batch.blq);
    selected.missing = select_bool(&batch.missing);
    selected.excluded = select_bool(&batch.excluded);
    selected.lloq = batch.lloq.as_ref().map(select);
    selected.metadata.profile_ids = indices
        .iter()
        .map(|&profile| batch.metadata.profile_ids[profile].clone())
        .collect();
    selected.metadata.dose = batch.metadata.dose.select(Axis(0), indices);
    selected.metadata.route = indices
        .iter()
        .map(|&profile| batch.metadata.route[profile])
        .collect();
    selected.metadata.infusion_duration = batch
        .metadata
        .infusion_duration
        .as_ref()
        .map(|values| values.select(Axis(0), indices));
    selected
}

fn stratum_comparisons(
    truths: &[SyntheticProfileTruth],
    unconstrained: &DirectFitReport,
    constrained: &DirectFitReport,
) -> Vec<StratumComparison> {
    let mut groups = BTreeMap::<String, Vec<usize>>::new();
    for (profile, truth) in truths.iter().enumerate() {
        groups
            .entry(format!("absorption::{:?}", truth.absorption_model))
            .or_default()
            .push(profile);
        groups
            .entry(format!("disposition::{:?}", truth.disposition_model))
            .or_default()
            .push(profile);
        groups
            .entry(format!("elimination::{:?}", truth.elimination_model))
            .or_default()
            .push(profile);
        groups
            .entry(format!("partition::{:?}", truth.partition))
            .or_default()
            .push(profile);
    }
    groups
        .into_iter()
        .map(|(stratum, profiles)| StratumComparison {
            stratum,
            profiles: profiles.len(),
            unconstrained_log_rmse: rms(profiles
                .iter()
                .map(|&profile| unconstrained.profile_results[profile].log_rmse)),
            oral_apparent_no_lag_log_rmse: rms(profiles
                .iter()
                .map(|&profile| constrained.profile_results[profile].log_rmse)),
        })
        .collect()
}

fn parameter_recovery(
    truths: &[SyntheticProfileTruth],
    unconstrained: &DirectFitReport,
    constrained: &DirectFitReport,
) -> Vec<ParameterRecovery> {
    let specs = [
        ("clearance", 0usize),
        ("central_volume", 1),
        ("peripheral_clearance", 2),
        ("peripheral_volume", 3),
        ("primary_absorption_rate", 4),
        ("secondary_absorption_rate", 5),
        ("lag_time", 6),
        ("transit_rate", 7),
    ];
    specs
        .into_iter()
        .filter_map(|(name, kind)| {
            let mut left = Vec::new();
            let mut right = Vec::new();
            for (profile, truth) in truths.iter().enumerate() {
                let compatible = match kind {
                    0 => truth.elimination_model == opnca_ml::data::EliminationModel::Linear,
                    2 | 3 => truth.disposition_model == DispositionModel::TwoCompartment,
                    4 => matches!(
                        truth.absorption_model,
                        AbsorptionModel::FirstOrder
                            | AbsorptionModel::LaggedFirstOrder
                            | AbsorptionModel::ParallelFirstOrder
                            | AbsorptionModel::DoublePeak
                            | AbsorptionModel::ZeroOrder
                            | AbsorptionModel::ZeroOrderFirstOrderMixed
                    ),
                    5 => matches!(
                        truth.absorption_model,
                        AbsorptionModel::ParallelFirstOrder
                            | AbsorptionModel::DoublePeak
                            | AbsorptionModel::ZeroOrderFirstOrderMixed
                    ),
                    6 => truth.absorption_model == AbsorptionModel::LaggedFirstOrder,
                    7 => truth.absorption_model == AbsorptionModel::Transit,
                    _ => true,
                };
                if !compatible {
                    continue;
                }
                let target = match kind {
                    0 => truth.clearance,
                    1 => truth.central_volume,
                    2 => truth.intercompartmental_clearance,
                    3 => truth.peripheral_volume,
                    4 => truth.absorption_rate,
                    5 => truth.secondary_absorption_rate,
                    6 => truth.lag_time,
                    7 => truth.absorption_rate,
                    _ => unreachable!(),
                };
                if target <= 1e-12 {
                    continue;
                }
                let fitted = |report: &DirectFitReport| {
                    let parameters = &report.profile_results[profile].parameters;
                    match kind {
                        0 => parameters.clearance_or_clearance_over_f,
                        1 => parameters.central_volume_or_volume_over_f,
                        2 => parameters.peripheral_clearance,
                        3 => parameters.peripheral_volume_or_volume_over_f,
                        4 => match truth.absorption_model {
                            AbsorptionModel::Transit => parameters.transit_rate,
                            _ => parameters.absorption_fast,
                        },
                        5 => parameters.absorption_slow,
                        6 => parameters.lag_time,
                        7 => parameters.transit_rate,
                        _ => unreachable!(),
                    }
                };
                left.push(((fitted(unconstrained) - target) / target).abs());
                right.push(((fitted(constrained) - target) / target).abs());
            }
            (!left.is_empty()).then(|| ParameterRecovery {
                parameter: name.into(),
                compatible_profiles: left.len(),
                unconstrained_median_absolute_relative_error: median(&mut left),
                oral_apparent_no_lag_median_absolute_relative_error: median(&mut right),
            })
        })
        .collect()
}

fn amortized_summary(path: &Path) -> Result<AmortizedSummary, Box<dyn std::error::Error>> {
    let assessment: AmortizedAssessment = serde_json::from_slice(&std::fs::read(path)?)?;
    let all = assessment.full_profile_curve.iter().map(|point| {
        (point.reconstructed_mean.max(1e-12).ln() - point.observed_concentration.max(1e-12).ln())
            .powi(2)
    });
    let postdose = assessment
        .full_profile_curve
        .iter()
        .filter(|point| point.actual_time > 1e-12)
        .map(|point| {
            (point.reconstructed_mean.max(1e-12).ln()
                - point.observed_concentration.max(1e-12).ln())
            .powi(2)
        });
    Ok(AmortizedSummary {
        source_report: path.display().to_string(),
        points: assessment.full_profile_curve.len(),
        all_point_log_rmse: rms_from_squared(all),
        postdose_log_rmse: rms_from_squared(postdose),
    })
}

fn rms(values: impl Iterator<Item = f64>) -> f64 {
    rms_from_squared(values.map(|value| value * value))
}

fn rms_from_squared(values: impl Iterator<Item = f64>) -> f64 {
    let values = values.collect::<Vec<_>>();
    (values.iter().sum::<f64>() / values.len().max(1) as f64).sqrt()
}

fn median(values: &mut [f64]) -> f64 {
    values.sort_by(f64::total_cmp);
    let middle = values.len() / 2;
    if values.len().is_multiple_of(2) {
        (values[middle - 1] + values[middle]) * 0.5
    } else {
        values[middle]
    }
}
