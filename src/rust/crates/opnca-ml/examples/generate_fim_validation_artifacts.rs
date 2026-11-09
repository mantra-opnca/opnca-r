//! Regenerates the clinical and synthetic validation artifacts for compositional
//! FIM structural search and cohort IIV screening.

use std::collections::HashMap;
use std::fs::{create_dir_all, write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use opnca_io::input::{read_csv, CsvColumns};
use opnca_ml::data::synthetic::{generate_synthetic_corpus, SyntheticCorpusConfig};
use opnca_ml::geometry::*;

#[derive(Clone, Copy)]
struct DatasetSpec {
    name: &'static str,
    directory: &'static str,
    route: AdministrationRoute,
    source: &'static str,
    fallback_dose: f64,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root")
        .to_path_buf();
    let output = root.join("validation/ml/fim_analysis");
    create_dir_all(&output)?;
    let datasets = [
        DatasetSpec {
            name: "Theophylline",
            directory: "theoph",
            route: AdministrationRoute::Oral,
            source: "R datasets::Theoph extraction",
            fallback_dose: 320.0,
        },
        DatasetSpec {
            name: "Indomethacin",
            directory: "indometh",
            route: AdministrationRoute::IvBolus,
            source: "R datasets::Indometh extraction",
            fallback_dose: 25.0,
        },
        DatasetSpec {
            name: "Cefamandole",
            directory: "cefamandole",
            route: AdministrationRoute::IvBolus,
            source: "nlmixr2data cefamandole extraction",
            fallback_dose: 15.0,
        },
        DatasetSpec {
            name: "Warfarin",
            directory: "warfarin",
            route: AdministrationRoute::Oral,
            source: "npde::warfarin extraction",
            fallback_dose: 100.0,
        },
    ];
    let search = ModelSearchConfig {
        max_iterations: 12,
        ..Default::default()
    };
    let mut benchmark_rows = Vec::new();
    let mut comparison_csv = String::from(
        "Dataset,Profile,CandidateModel,Parameters,ObjectiveDeviance,AIC,GIC,ConditionNumber,MaxRsePct,IntrinsicCurvature,Recommended\n",
    );
    let mut initial_csv = String::from(
        "Dataset,Profile,TargetModel,Parameters,ConditionNumber,Iterations,Converged\n",
    );
    let mut warfarin_lag_csv = String::from(
        "Profile,ObservedCount,Winner,WinnerGic,LagOneCompStatus,LagOneCompGic,LagTwoCompStatus,LagTwoCompGic,LagTwoMinusLagOneGic,LagTwoMinusWinnerGic\n",
    );
    for spec in datasets {
        println!("Evaluating {}...", spec.name);
        let path = root
            .join("validation/ml/public_datasets")
            .join(spec.directory)
            .join("opnca_input.csv");
        let profiles = load_profiles(&path, spec.route, spec.fallback_dose)?;
        let start = Instant::now();
        let cohort = identify_cohort_base_model(&profiles, &search)?;
        let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
        if spec.name == "Warfarin" {
            append_warfarin_lag_comparison(&mut warfarin_lag_csv, &cohort);
        }
        let profile_json: Vec<_> = cohort
            .subject_reports
            .iter()
            .zip(&profiles)
            .map(|(report, profile)| {
                let max_time = profile.times.last().copied().unwrap_or(1.0);
                let fitted_times: Vec<_> = (0..80)
                    .map(|index| max_time * index as f64 / 79.0)
                    .collect();
                let fitted_concentrations = report
                    .recommended_fit
                    .model
                    .evaluate_concentrations(&fitted_times)
                    .unwrap_or_default();
                let (confidence_lower, confidence_upper) = fim_mean_confidence_band(
                    &report.recommended_fit,
                    &fitted_times,
                    &fitted_concentrations,
                )
                .unwrap_or_default();
                let runner_up = report
                    .ranked_candidates
                    .iter()
                    .find(|candidate| candidate.structure != report.recommended_structure);
                let runner_up_concentrations = runner_up
                    .and_then(|candidate| {
                        candidate.model.evaluate_concentrations(&fitted_times).ok()
                    })
                    .unwrap_or_default();
                serde_json::json!({
                    "profile_id": report.profile_id,
                    "recommended_model": report.recommended_structure.to_string(),
                    "recommended_structure": report.recommended_structure,
                    "objective_deviance": report.recommended_fit.objective_deviance,
                    "log_likelihood": report.recommended_fit.log_likelihood,
                    "aic": report.recommended_fit.aic,
                    "gic": report.recommended_fit.gic,
                    "observation_error": report.recommended_fit.observation_error,
                    "resolved_lloq": report.recommended_fit.resolved_lloq,
                    "condition_number": report.recommended_fit.fim_diagnostics.condition_number,
                    "max_rse_pct": report.recommended_fit.fim_diagnostics.max_rse_pct,
                    "n_obs": report.sample_count,
                    "converged": report.recommended_fit.converged,
                    "obs_times": profile.times,
                    "obs_concs": profile.concentrations,
                    "fitted_times": fitted_times,
                    "fitted_concs": fitted_concentrations,
                    "fitted_mean_ci_lower": confidence_lower,
                    "fitted_mean_ci_upper": confidence_upper,
                    "runner_up_model": runner_up.map(|candidate| candidate.structure.to_string()),
                    "runner_up_gic": runner_up.map(|candidate| candidate.gic),
                    "runner_up_concs": runner_up_concentrations,
                    "parameter_estimates": report.recommended_fit.parameter_estimates,
                    "parameter_names": report.recommended_fit.parameter_names,
                    "candidate_failures": report.candidate_failures,
                })
            })
            .collect();
        // The per-subject exhaustive candidate table is already preserved in
        // `fim_model_comparison_table.csv` (and the first-subject detailed
        // JSON below). Keep the cohort artifact compact instead of embedding
        // the same exhaustive oral-candidate reports a second time.
        let cohort_summary = serde_json::json!({
            "subject_count": cohort.subject_count,
            "route": cohort.route,
            "model_selection_counts": cohort.model_selection_counts,
            "cohort_recommended_structure": cohort.cohort_recommended_structure,
            "candidate_support": cohort.candidate_support,
            "cohort_parameters": cohort.cohort_parameters,
            "pooled_transit_screening": cohort.pooled_transit_screening,
            "screening_disclaimer": cohort.screening_disclaimer,
        });
        let artifact = serde_json::json!({
            "schema": "opnca-fim-clinical/v3",
            "dataset": spec.name,
            "source": spec.source,
            "route": spec.route.to_string(),
            "n_profiles_evaluated": profiles.len(),
            "candidate_count": default_candidate_pool(spec.route).len(),
            "timing": {
                "total_elapsed_ms": elapsed_ms,
                "mean_ms_per_profile": elapsed_ms / profiles.len() as f64,
            },
            "model_spread": cohort.model_selection_counts.iter().map(|(model, count)| (model.to_string(), count)).collect::<HashMap<_, _>>(),
            "cohort_recommendation": cohort_summary,
            "profiles": profile_json,
        });
        let stem = spec.directory;
        write(
            output.join(format!("{stem}_multiprofile_benchmark.json")),
            serde_json::to_string_pretty(&artifact)?,
        )?;
        if spec.name != "Warfarin" {
            let first = &cohort.subject_reports[0];
            write(
                output.join(format!("{stem}_base_model_identification.json")),
                serde_json::to_string_pretty(first)?,
            )?;
        }
        benchmark_rows.push(serde_json::json!({
            "dataset": spec.name,
            "route": spec.route.to_string(),
            "n_profiles": profiles.len(),
            "candidates_per_profile": default_candidate_pool(spec.route).len(),
            "total_elapsed_ms": elapsed_ms,
            "mean_ms_per_profile": elapsed_ms / profiles.len() as f64,
            "shared_structure": artifact["cohort_recommendation"]["cohort_recommended_structure"],
        }));
        for report in &cohort.subject_reports {
            for fit in &report.ranked_candidates {
                let curvature = fit
                    .curvature_diagnostics
                    .as_ref()
                    .map(|diagnostics| diagnostics.max_intrinsic_curvature)
                    .unwrap_or(f64::NAN);
                comparison_csv.push_str(&format!(
                    "{},{},{},{},{:.8},{:.8},{:.8},{:.8},{:.8},{:.8},{}\n",
                    spec.name,
                    report.profile_id,
                    fit.structure,
                    fit.parameter_names.join(";"),
                    fit.objective_deviance,
                    fit.aic,
                    fit.gic,
                    fit.fim_diagnostics.condition_number,
                    fit.fim_diagnostics.max_rse_pct,
                    curvature,
                    fit.structure == report.recommended_structure,
                ));
            }
            let profile = profiles
                .iter()
                .find(|profile| profile.profile_id == report.profile_id)
                .expect("report profile");
            let initial =
                provide_robust_initial_estimates(profile, report.recommended_structure, &search)?;
            initial_csv.push_str(&format!(
                "{},{},{},{},{:.8},{},{}\n",
                spec.name,
                report.profile_id,
                initial.target_structure,
                initial.refined_fit.parameter_names.join(";"),
                initial.refined_fit.fim_diagnostics.condition_number,
                initial.refined_fit.iterations,
                initial.refined_fit.converged,
            ));
        }
    }
    write(
        output.join("identification_benchmark.json"),
        serde_json::to_string_pretty(&serde_json::json!({
            "schema": "identification_benchmark_v3",
            "platform": "release build, single thread, f64",
            "multiprofile_datasets": benchmark_rows,
        }))?,
    )?;
    write(
        output.join("fim_model_comparison_table.csv"),
        comparison_csv,
    )?;
    write(
        output.join("robust_initial_estimates_comparison.csv"),
        initial_csv,
    )?;
    write(
        output.join("warfarin_lag_two_compartment_analysis.csv"),
        warfarin_lag_csv,
    )?;

    println!("Evaluating synthetic mechanism corpus...");
    let corpus = generate_synthetic_corpus(&SyntheticCorpusConfig {
        profiles: 96,
        samples_per_profile: 16,
        seed: 20_260_830,
        ..Default::default()
    })?;
    write(
        output.join("corpus_fim_evaluation_report.json"),
        serde_json::to_string_pretty(&evaluate_corpus_fim_analysis(&corpus)?)?,
    )?;
    Ok(())
}

fn append_warfarin_lag_comparison(output: &mut String, cohort: &CohortBaseModelReport) {
    let lag_one = ModelStructure {
        route: AdministrationRoute::Oral,
        absorption: Some(OralAbsorptionStructure::LaggedFirstOrder),
        disposition: DispositionStructure::OneCompartment,
        elimination: EliminationStructure::Linear,
        ehr: EhrStructure::None,
    };
    let lag_two = ModelStructure {
        disposition: DispositionStructure::TwoCompartment,
        ..lag_one
    };
    for report in &cohort.subject_reports {
        let lag_one_fit = report
            .ranked_candidates
            .iter()
            .find(|fit| fit.structure == lag_one);
        let lag_two_fit = report
            .ranked_candidates
            .iter()
            .find(|fit| fit.structure == lag_two);
        let value = |fit: Option<&ModelFitResult>| {
            fit.map(|fit| format!("{:.8}", fit.gic)).unwrap_or_default()
        };
        let status = |fit: Option<&ModelFitResult>| if fit.is_some() { "fit" } else { "not_fit" };
        let delta = |left: Option<&ModelFitResult>, right: Option<&ModelFitResult>| {
            left.zip(right)
                .map(|(left, right)| format!("{:.8}", left.gic - right.gic))
                .unwrap_or_default()
        };
        output.push_str(&format!(
            "{},{},{},{:.8},{},{},{},{},{},{}\n",
            report.profile_id,
            report.sample_count,
            report.recommended_structure,
            report.recommended_fit.gic,
            status(lag_one_fit),
            value(lag_one_fit),
            status(lag_two_fit),
            value(lag_two_fit),
            delta(lag_two_fit, lag_one_fit),
            delta(lag_two_fit, Some(&report.recommended_fit)),
        ));
    }
}

fn load_profiles(
    path: &Path,
    route: AdministrationRoute,
    fallback_dose: f64,
) -> Result<Vec<FimProfile>, Box<dyn std::error::Error>> {
    let raw = read_csv(path, &CsvColumns::default())?;
    let mut grouped: HashMap<String, (Vec<f64>, Vec<f64>, f64)> = HashMap::new();
    for index in 0..raw.actual_time.len() {
        let dose = if raw.dose[index].is_finite() && raw.dose[index] > 0.0 {
            raw.dose[index]
        } else {
            fallback_dose
        };
        let entry = grouped
            .entry(raw.ids[index].clone())
            .or_insert_with(|| (Vec::new(), Vec::new(), dose));
        if raw.actual_time[index].is_finite()
            && raw.actual_time[index] >= 0.0
            // These single-dose oral structures contain no predose baseline
            // compartment. A positive time-zero concentration is therefore a
            // baseline observation, not an absorption-model residual.
            && (route != AdministrationRoute::Oral || raw.actual_time[index] > 0.0)
            && raw.concentration[index].is_finite()
            && raw.concentration[index] >= 0.0
        {
            entry.0.push(raw.actual_time[index]);
            entry.1.push(raw.concentration[index]);
        }
    }
    let mut profiles: Vec<_> = grouped
        .into_iter()
        .map(|(profile_id, (times, concentrations, dose))| FimProfile {
            profile_id,
            times,
            concentrations,
            dose,
            administration: match route {
                AdministrationRoute::IvBolus => Administration::iv_bolus(),
                AdministrationRoute::Oral => Administration::oral(),
                AdministrationRoute::Infusion => unreachable!("no infusion validation dataset"),
            },
            lloq: None,
        })
        .collect();
    profiles.sort_by(|left, right| left.profile_id.cmp(&right.profile_id));
    Ok(profiles)
}

fn fim_mean_confidence_band(
    fit: &ModelFitResult,
    times: &[f64],
    means: &[f64],
) -> Option<(Vec<f64>, Vec<f64>)> {
    let (_, jacobian) = fit
        .model
        .evaluate_concentrations_and_jacobians(times)
        .ok()?;
    let diagnostics = &fit.fim_diagnostics;
    let dimension = fit.parameter_estimates.len();
    if diagnostics.standard_errors.len() != dimension
        || diagnostics.correlation_matrix.len() != dimension
        || means.len() != times.len()
    {
        return None;
    }
    let mut covariance = vec![vec![0.0; dimension]; dimension];
    for (row, covariance_row) in covariance.iter_mut().enumerate() {
        if diagnostics.correlation_matrix[row].len() != dimension {
            return None;
        }
        for (column, covariance_value) in covariance_row.iter_mut().enumerate() {
            *covariance_value = diagnostics.correlation_matrix[row][column]
                * diagnostics.standard_errors[row]
                * diagnostics.standard_errors[column];
        }
    }
    let mut lower = Vec::with_capacity(times.len());
    let mut upper = Vec::with_capacity(times.len());
    for (time_index, mean) in means.iter().copied().enumerate() {
        let mut variance: f64 = 0.0;
        for row in 0..dimension {
            for column in 0..dimension {
                variance += jacobian[[time_index, row]]
                    * covariance[row][column]
                    * jacobian[[time_index, column]];
            }
        }
        if !variance.is_finite() || variance < -1e-8 || !mean.is_finite() {
            return None;
        }
        let half_width = 1.96 * variance.max(0.0).sqrt();
        lower.push((mean - half_width).max(0.0));
        upper.push(mean + half_width);
    }
    Some((lower, upper))
}
