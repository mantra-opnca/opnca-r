//! Bioequivalence and statistical reporting / serialization layer.
//!
//! Provides crossover study design construction, auto-inference, and CSV/JSON/table
//! formatters for bioequivalence, joint TOST, bootstrap, and decision sensitivity.

use std::collections::{BTreeMap, HashMap};

use opnca_types::{
    BioequivalenceSummary, BootstrapBioequivalenceSummary, CrossoverDesignSpec,
    CrossoverDesignType, DecisionSensitivityReport, JointBioequivalenceSummary, MetricId,
    ProfileId,
};

use crate::error::IoError;
use crate::metric_id;

/// Parameters for building or inferring a [`CrossoverDesignSpec`].
#[derive(Debug, Clone)]
pub struct CrossoverDesignInput {
    pub design_type: CrossoverDesignType,
    pub profile_ids: Vec<ProfileId>,
    /// Per profile subject string identifier. If empty, profile_ids are mapped to subjects.
    pub subject_ids: Vec<String>,
    /// Per profile period (0-indexed or 1-indexed, will be normalized).
    pub periods: Vec<usize>,
    /// Per profile treatment label ("R", "T", "Reference", "Test").
    pub treatments: Vec<String>,
    /// Per profile sequence string (optional, e.g. "RT", "TR"). Inferred if None.
    pub sequences: Option<Vec<String>>,
}

/// Normalizes treatment string to "R" or "T" (or uppercase string).
pub fn normalize_treatment(raw: &str) -> String {
    let t = raw.trim().to_uppercase();
    match t.as_str() {
        "REFERENCE" | "REF" | "R" => "R".into(),
        "TEST" | "TST" | "T" => "T".into(),
        other => other.to_string(),
    }
}

/// Constructs a [`CrossoverDesignSpec`] from tabular input columns with sequence auto-inference.
pub fn build_crossover_design(
    input: &CrossoverDesignInput,
) -> Result<CrossoverDesignSpec, IoError> {
    let n_profiles = input.profile_ids.len();
    if n_profiles == 0 {
        return Err(IoError::Empty);
    }
    if input.periods.len() != n_profiles || input.treatments.len() != n_profiles {
        return Err(IoError::InvalidValue {
            column: "PERIOD/TREATMENT".into(),
            row: 0,
            value: format!(
                "profiles={}, periods={}, treatments={}",
                n_profiles,
                input.periods.len(),
                input.treatments.len()
            ),
            reason: "row count mismatch between profile IDs, periods, and treatments".into(),
        });
    }

    // Determine subject identifiers per profile
    let subj_strs: Vec<String> =
        if input.subject_ids.is_empty() || input.subject_ids.len() != n_profiles {
            input.profile_ids.iter().map(|p| p.0.clone()).collect()
        } else {
            input.subject_ids.clone()
        };

    // Map unique subject strings to 0..n_subjects
    let mut unique_subjects: Vec<String> = Vec::new();
    let mut subj_map: HashMap<String, usize> = HashMap::new();
    let mut profile_subject = Vec::with_capacity(n_profiles);

    for s_str in &subj_strs {
        let s_idx = *subj_map.entry(s_str.clone()).or_insert_with(|| {
            let idx = unique_subjects.len();
            unique_subjects.push(s_str.clone());
            idx
        });
        profile_subject.push(s_idx);
    }

    let n_subjects = unique_subjects.len();

    // Normalize periods to 0-indexed: find min period
    let min_period = *input.periods.iter().min().unwrap_or(&0);
    let profile_period: Vec<usize> = input
        .periods
        .iter()
        .map(|&p| p.saturating_sub(min_period))
        .collect();

    // Normalize treatments
    let profile_treatment: Vec<String> = input
        .treatments
        .iter()
        .map(|t| normalize_treatment(t))
        .collect();

    // Infer or map sequences per subject
    let mut subject_seq_map: BTreeMap<usize, String> = BTreeMap::new();

    if let Some(seq_vec) = &input.sequences {
        if seq_vec.len() == n_profiles {
            for (p, seq_str) in seq_vec.iter().enumerate() {
                let s = profile_subject[p];
                subject_seq_map
                    .entry(s)
                    .or_insert_with(|| seq_str.trim().to_uppercase());
            }
        }
    }

    // Auto-infer missing sequences by inspecting ordered treatments across periods for each subject
    for s in 0..n_subjects {
        subject_seq_map.entry(s).or_insert_with(|| {
            // Find all profiles for this subject, sort by period
            let mut profs: Vec<usize> = (0..n_profiles)
                .filter(|&p| profile_subject[p] == s)
                .collect();
            profs.sort_by_key(|&p| profile_period[p]);
            let inferred: String = profs
                .iter()
                .map(|&p| profile_treatment[p].clone())
                .collect();
            if inferred.is_empty() {
                "RT".into()
            } else {
                inferred
            }
        });
    }

    // Unique sequences list
    let mut unique_seqs: Vec<String> = Vec::new();
    let mut seq_idx_map: HashMap<String, usize> = HashMap::new();
    let mut subject_sequence = Vec::with_capacity(n_subjects);

    for s in 0..n_subjects {
        let seq_str = subject_seq_map
            .get(&s)
            .cloned()
            .unwrap_or_else(|| "RT".into());
        let seq_idx = *seq_idx_map.entry(seq_str.clone()).or_insert_with(|| {
            let idx = unique_seqs.len();
            unique_seqs.push(seq_str);
            idx
        });
        subject_sequence.push(seq_idx);
    }

    Ok(CrossoverDesignSpec {
        design_type: input.design_type,
        sequences: unique_seqs,
        subject_sequence,
        profile_period,
        profile_treatment,
        profile_subject,
    })
}

/// Formats a single bioequivalence summary into a clean terminal string.
pub fn format_bioequivalence_table(summary: &BioequivalenceSummary) -> String {
    let metric_str = metric_id::token(summary.metric);
    let be_decision = if summary.is_be_regulatory {
        "PASS (BE)"
    } else {
        "FAIL (NOT BE)"
    };
    let rsabe_info = if summary.rsabe_applicable {
        format!(
            "RSABE Applied: YES | RSABE Passed: {}",
            if summary.rsabe_passed.unwrap_or(false) {
                "YES"
            } else {
                "NO"
            }
        )
    } else {
        "RSABE Applied: NO (standard ABE)".to_string()
    };

    format!(
        "================================================================================\n\
         BIOEQUIVALENCE SUMMARY: {metric_str}\n\
         ================================================================================\n\
         Geometric Mean Ratio (GMR) : {gmr:.4} ({pct:.2}%)\n\
         Log Difference (Test - Ref) : {log_diff:+.4} (SE: {se:.4})\n\
         90% Confidence Interval     : [{ci_l:.4}, {ci_u:.4}] ([{ci_l_pct:.2}%, {ci_u_pct:.2}%])\n\
         Intra-Subject CV (s_w)      : {cv:.2}%\n\
         Total Error Variance (s_w^2): {var:.6}\n\
         Degrees of Freedom (df)     : {df}\n\
         TOST p-value                : {p_val:.5e}\n\
         Regulatory Criteria [0.8-1.25]: {be_decision}\n\
         {rsabe_info}\n\
         ================================================================================",
        gmr = summary.geometric_mean_ratio,
        pct = summary.geometric_mean_ratio * 100.0,
        log_diff = summary.log_difference,
        se = summary.se_log_difference,
        ci_l = summary.ci_lower,
        ci_u = summary.ci_upper,
        ci_l_pct = summary.ci_lower * 100.0,
        ci_u_pct = summary.ci_upper * 100.0,
        cv = summary.intra_subject_cv * 100.0,
        var = summary.total_error_variance,
        df = summary.degrees_of_freedom,
        p_val = summary.p_value_tost,
    )
}

/// Formats a list of bioequivalence summaries as CSV text.
pub fn bioequivalence_summaries_to_csv(summaries: &[BioequivalenceSummary]) -> String {
    let mut out = String::from(
        "metric,gmr,log_diff,se_log_diff,ci_lower,ci_upper,intra_subject_cv,error_variance,df,p_value_tost,is_be_regulatory,rsabe_applicable,rsabe_passed\n",
    );
    for s in summaries {
        out.push_str(&format!(
            "{},{},{},{},{},{},{},{},{},{},{},{},{}\n",
            metric_id::token(s.metric),
            s.geometric_mean_ratio,
            s.log_difference,
            s.se_log_difference,
            s.ci_lower,
            s.ci_upper,
            s.intra_subject_cv,
            s.total_error_variance,
            s.degrees_of_freedom,
            s.p_value_tost,
            s.is_be_regulatory,
            s.rsabe_applicable,
            s.rsabe_passed
                .map(|b| b.to_string())
                .unwrap_or_else(|| "".into())
        ));
    }
    out
}

/// Formats a joint bioequivalence summary as CSV text.
pub fn joint_bioequivalence_to_csv(joint: &JointBioequivalenceSummary) -> String {
    let mut out = String::from(
        "metric,joint_passed,hotelling_f_stat,joint_p_value,correlation_auc_cmax,auc_gmr,auc_ci_lower,auc_ci_upper,cmax_gmr,cmax_ci_lower,cmax_ci_upper\n",
    );
    out.push_str(&format!(
        "Joint_AUC_Cmax,{},{},{},{},{},{},{},{},{},{}\n",
        joint.joint_passed,
        joint.hotelling_f_stat,
        joint.joint_p_value,
        joint.correlation_auc_cmax,
        joint.auc_summary.geometric_mean_ratio,
        joint.auc_summary.ci_lower,
        joint.auc_summary.ci_upper,
        joint.cmax_summary.geometric_mean_ratio,
        joint.cmax_summary.ci_lower,
        joint.cmax_summary.ci_upper
    ));
    out
}

/// Formats a bootstrap bioequivalence summary as CSV text.
pub fn bootstrap_bioequivalence_to_csv(
    boot: &BootstrapBioequivalenceSummary,
    metric: MetricId,
) -> String {
    let mut out = String::from(
        "metric,bootstrap_replicates,gmr_mean,gmr_median,bootstrap_ci_lower,bootstrap_ci_upper,bootstrap_passed\n",
    );
    out.push_str(&format!(
        "{},{},{},{},{},{},{}\n",
        metric_id::token(metric),
        boot.n_replicates,
        boot.gmr_mean,
        boot.gmr_median,
        boot.bootstrap_ci_lower,
        boot.bootstrap_ci_upper,
        boot.bootstrap_passed
    ));
    out
}

/// Formats top influential samples from decision sensitivity analysis as CSV text.
pub fn decision_sensitivity_to_csv(rep: &DecisionSensitivityReport) -> String {
    let mut out = String::from(
        "metric,profile_id,profile_index,time_index,actual_time,concentration,d_gmr_d_conc,d_ci_width_d_conc,leverage_score\n",
    );
    let m = metric_id::token(rep.metric);
    for s in &rep.top_influential_samples {
        out.push_str(&format!(
            "{},{},{},{},{},{},{},{},{}\n",
            m,
            s.profile_id.0,
            s.profile_index,
            s.time_index,
            s.actual_time,
            s.concentration,
            s.d_gmr_d_conc,
            s.d_ci_width_d_conc,
            s.leverage_score
        ));
    }
    out
}

use crate::input::{batch_from_columns, CsvColumns, RawColumns};
use opnca_types::BatchInput;
use std::path::Path;

/// Column configuration for crossover dataset CSV files.
#[derive(Debug, Clone)]
pub struct CrossoverCsvColumns {
    pub base: CsvColumns,
    pub period: String,
    pub treatment: String,
    pub sequence: Option<String>,
    pub subject: Option<String>,
}

impl Default for CrossoverCsvColumns {
    fn default() -> Self {
        Self {
            base: CsvColumns::default(),
            period: "PERIOD".into(),
            treatment: "TREATMENT".into(),
            sequence: None,
            subject: None,
        }
    }
}

/// Reads a crossover PK dataset CSV into [`BatchInput`] and [`CrossoverDesignSpec`].
pub fn read_crossover_batch(
    path: &Path,
    columns: &CrossoverCsvColumns,
    design_type: CrossoverDesignType,
) -> Result<(BatchInput, CrossoverDesignSpec), IoError> {
    let mut reader = csv::Reader::from_path(path).map_err(|source| IoError::Csv {
        path: path.display().to_string(),
        source,
    })?;

    let headers = reader
        .headers()
        .map_err(|source| IoError::Csv {
            path: path.display().to_string(),
            source,
        })?
        .clone();

    let index_of = |name: &str| -> Result<usize, IoError> {
        headers
            .iter()
            .position(|h| h.eq_ignore_ascii_case(name))
            .ok_or_else(|| IoError::MissingColumn {
                path: path.display().to_string(),
                column: name.to_string(),
            })
    };

    let id_idx = index_of(&columns.base.id)?;
    let time_idx = index_of(&columns.base.actual_time)?;
    let nominal_time_idx = columns
        .base
        .nominal_time
        .as_deref()
        .map(index_of)
        .transpose()?;
    let conc_idx = index_of(&columns.base.concentration)?;
    let dose_idx = index_of(&columns.base.dose)?;
    let route_idx = index_of(&columns.base.route)?;
    let period_idx = index_of(&columns.period)?;
    let treatment_idx = index_of(&columns.treatment)?;
    let seq_idx = columns.sequence.as_deref().map(index_of).transpose()?;
    let subj_idx = columns.subject.as_deref().map(index_of).transpose()?;

    let mut ids = Vec::new();
    let mut actual_time = Vec::new();
    let mut nominal_time = nominal_time_idx.map(|_| Vec::new());
    let mut concentration = Vec::new();
    let mut dose = Vec::new();
    let mut route = Vec::new();
    let mut raw_periods = Vec::new();
    let mut raw_treatments = Vec::new();
    let mut raw_sequences = seq_idx.map(|_| Vec::new());
    let mut raw_subjects = Vec::new();

    for (row_num, record) in reader.records().enumerate() {
        let record = record.map_err(|source| IoError::Csv {
            path: path.display().to_string(),
            source,
        })?;
        let parse_f64 = |col: &str, idx: usize| -> Result<f64, IoError> {
            let raw = &record[idx];
            raw.trim()
                .parse::<f64>()
                .map_err(|e| IoError::InvalidValue {
                    column: col.to_string(),
                    row: row_num,
                    value: raw.to_string(),
                    reason: e.to_string(),
                })
        };
        let parse_usize = |col: &str, idx: usize| -> Result<usize, IoError> {
            let raw = &record[idx];
            raw.trim()
                .parse::<usize>()
                .map_err(|e| IoError::InvalidValue {
                    column: col.to_string(),
                    row: row_num,
                    value: raw.to_string(),
                    reason: e.to_string(),
                })
        };

        let subj_str = if let Some(s_idx) = subj_idx {
            record[s_idx].trim().to_string()
        } else {
            record[id_idx].trim().to_string()
        };
        let per_val = parse_usize(&columns.period, period_idx)?;
        let trt_str = record[treatment_idx].trim().to_string();

        let profile_id = if subj_idx.is_some() || columns.base.id.eq_ignore_ascii_case("USUBJID") {
            format!("{subj_str}_P{per_val}")
        } else {
            record[id_idx].trim().to_string()
        };

        ids.push(profile_id);
        actual_time.push(parse_f64(&columns.base.actual_time, time_idx)?);
        if let (Some(idx), Some(values)) = (nominal_time_idx, nominal_time.as_mut()) {
            values.push(parse_f64(
                columns.base.nominal_time.as_deref().unwrap(),
                idx,
            )?);
        }
        concentration.push(parse_f64(&columns.base.concentration, conc_idx)?);
        dose.push(parse_f64(&columns.base.dose, dose_idx)?);
        route.push(record[route_idx].trim().to_string());
        raw_periods.push(per_val);
        raw_treatments.push(trt_str);
        raw_subjects.push(subj_str);
        if let (Some(idx), Some(values)) = (seq_idx, raw_sequences.as_mut()) {
            values.push(record[idx].trim().to_string());
        }
    }

    let raw_cols = RawColumns {
        ids,
        actual_time,
        nominal_time,
        concentration,
        dose,
        route,
        infusion_duration: None,
        lloq: None,
        blq: None,
        missing: None,
        excluded: None,
    };

    let batch = batch_from_columns(&raw_cols)?;

    let mut prof_subject_ids = Vec::with_capacity(batch.metadata.profile_ids.len());
    let mut prof_periods = Vec::with_capacity(batch.metadata.profile_ids.len());
    let mut prof_treatments = Vec::with_capacity(batch.metadata.profile_ids.len());
    let mut prof_sequences = raw_sequences
        .as_ref()
        .map(|_| Vec::with_capacity(batch.metadata.profile_ids.len()));

    for pid in &batch.metadata.profile_ids {
        if let Some(r_idx) = raw_cols.ids.iter().position(|id| id == &pid.0) {
            prof_subject_ids.push(raw_subjects[r_idx].clone());
            prof_periods.push(raw_periods[r_idx]);
            prof_treatments.push(raw_treatments[r_idx].clone());
            if let (Some(seqs), Some(raw_seqs)) = (prof_sequences.as_mut(), raw_sequences.as_ref())
            {
                seqs.push(raw_seqs[r_idx].clone());
            }
        } else {
            return Err(IoError::InvalidValue {
                column: "profile_id".into(),
                row: 0,
                value: pid.0.clone(),
                reason: "failed to match batch profile ID in crossover mapping".into(),
            });
        }
    }

    let design_input = CrossoverDesignInput {
        design_type,
        profile_ids: batch.metadata.profile_ids.clone(),
        subject_ids: prof_subject_ids,
        periods: prof_periods,
        treatments: prof_treatments,
        sequences: prof_sequences,
    };

    let design = build_crossover_design(&design_input)?;
    Ok((batch, design))
}
