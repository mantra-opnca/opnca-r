//! Bioequivalence and statistical reporting / serialization layer.
//!
//! Provides crossover study design construction, auto-inference, and CSV/JSON/table
//! formatters for bioequivalence, joint TOST, bootstrap, and decision sensitivity.

use std::collections::{BTreeMap, HashMap};

use opnca_types::{
    BioequivalenceSummary, BootstrapBioequivalenceSummary, CrossoverDesignSpec,
    CrossoverDesignType, CustomCrossoverDesign, DecisionSensitivityReport,
    JointBioequivalenceSummary, MetricId, ProfileId,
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

/// Computes the regularized incomplete beta function `I_x(a, b)` via a standard,
/// full-range Lentz continued fraction (with the small-argument symmetry swap), used
/// to derive a two-sided Student-t p-value/critical-value below. A small,
/// self-contained numerical helper (independent of the near-identical helper already
/// private inside `opnca-tensor-engine::bioequivalence` and
/// `opnca-reference-engine::bioequivalence`), in the spirit of this project's
/// convention that low-level numerical helpers may be duplicated rather than shared
/// across the tensor/reference boundary.
///
/// A prior version of this function was a single continued-fraction term, accurate
/// only extremely close to `x = 0` — wrong by >50% (relative) by `x = 0.05` when
/// checked against `scipy.special.betainc` (issue #33). Since `two_sided_p_value`'s
/// argument is driven toward 0 only for large `|t|`, that bug silently corrupted
/// `p_value_difference` and, via `two_sided_t_critical_value`'s Newton solve on the
/// same broken CDF, the reported rBA confidence interval width for ordinary
/// (small-to-moderate `|t|`) cases.
fn incomplete_beta_regularized(a: f64, b: f64, x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    let ln_beta_prefix =
        gamma_ln(a + b) - gamma_ln(a) - gamma_ln(b) + a * x.ln() + b * (1.0 - x).ln();
    let bt = ln_beta_prefix.exp();
    if x < (a + 1.0) / (a + b + 2.0) {
        bt * incomplete_beta_continued_fraction(a, b, x) / a
    } else {
        1.0 - bt * incomplete_beta_continued_fraction(b, a, 1.0 - x) / b
    }
}

/// Lentz continued-fraction evaluation used by [`incomplete_beta_regularized`].
fn incomplete_beta_continued_fraction(a: f64, b: f64, x: f64) -> f64 {
    const MAX_ITERATIONS: usize = 200;
    const EPSILON: f64 = 3e-12;
    const MIN_POSITIVE: f64 = 1e-30;

    let qab = a + b;
    let qap = a + 1.0;
    let qam = a - 1.0;

    let mut c = 1.0;
    let mut d = 1.0 - qab * x / qap;
    if d.abs() < MIN_POSITIVE {
        d = MIN_POSITIVE;
    }
    d = 1.0 / d;
    let mut h = d;

    for m in 1..=MAX_ITERATIONS {
        let m_f = m as f64;
        let m2 = 2.0 * m_f;

        let aa_even = m_f * (b - m_f) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa_even * d;
        if d.abs() < MIN_POSITIVE {
            d = MIN_POSITIVE;
        }
        c = 1.0 + aa_even / c;
        if c.abs() < MIN_POSITIVE {
            c = MIN_POSITIVE;
        }
        d = 1.0 / d;
        h *= d * c;

        let aa_odd = -(a + m_f) * (qab + m_f) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa_odd * d;
        if d.abs() < MIN_POSITIVE {
            d = MIN_POSITIVE;
        }
        c = 1.0 + aa_odd / c;
        if c.abs() < MIN_POSITIVE {
            c = MIN_POSITIVE;
        }
        d = 1.0 / d;
        let delta = d * c;
        h *= delta;

        if (delta - 1.0).abs() < EPSILON {
            break;
        }
    }
    h
}

fn gamma_ln(x: f64) -> f64 {
    let coeffs = [
        676.520_368_128_713_5,
        -1_259.139_216_722_289,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_836_526,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    if x < 0.5 {
        std::f64::consts::PI.ln() - (std::f64::consts::PI * x).sin().ln() - gamma_ln(1.0 - x)
    } else {
        let z = x - 1.0;
        let mut sum = 0.999_999_999_999_809_9;
        for (i, &c) in coeffs.iter().enumerate() {
            sum += c / (z + (i as f64) + 1.0);
        }
        let t = z + 7.5;
        0.5 * (2.0 * std::f64::consts::PI).ln() + (z + 0.5) * t.ln() - t + sum.ln()
    }
}

/// Two-sided Student-t p-value for `H0: theta = 0`, given the fitted difference,
/// its standard error, and residual degrees of freedom.
fn two_sided_p_value(theta: f64, se_theta: f64, df: usize) -> f64 {
    if df == 0 || se_theta <= 0.0 || !theta.is_finite() {
        return 1.0;
    }
    let t = (theta / se_theta).abs();
    let d = df as f64;
    let x = d / (d + t * t);
    incomplete_beta_regularized(0.5 * d, 0.5, x)
}

/// Two-sided Student-t critical value at significance level `alpha` (i.e. the value
/// used for a `100*(1-alpha)%` two-sided confidence interval), via Newton's method on
/// the same incomplete-beta-based CDF used by [`two_sided_p_value`].
fn two_sided_t_critical_value(df: usize, alpha: f64) -> f64 {
    if df == 0 {
        return 1.96;
    }
    let target = alpha; // P(|T| > t) = target
    let mut t = 1.96;
    for _ in 0..100 {
        let p = two_sided_p_value(t, 1.0, df);
        // Numerical derivative via central difference for a stable Newton step.
        let h = 1e-4;
        let p_hi = two_sided_p_value(t + h, 1.0, df);
        let p_lo = two_sided_p_value((t - h).max(1e-6), 1.0, df);
        let derivative = (p_hi - p_lo) / (2.0 * h);
        if derivative.abs() < 1e-12 {
            break;
        }
        let step = (p - target) / derivative;
        let next = t - step;
        if !next.is_finite() || next <= 0.0 {
            break;
        }
        if (next - t).abs() < 1e-10 {
            t = next;
            break;
        }
        t = next;
    }
    t.max(0.0)
}

/// Augments a [`BioequivalenceSummary`] with the conventional (rBA-style) two-sided
/// difference-from-zero CI and p-value, computed purely from the summary's own
/// `log_difference`/`se_log_difference`/`degrees_of_freedom` — applies uniformly
/// regardless of which design/engine produced the summary.
pub fn augment_with_difference_test(
    summary: &BioequivalenceSummary,
    rba_alpha: f64,
) -> BioequivalenceSummary {
    let t_crit = two_sided_t_critical_value(summary.degrees_of_freedom, rba_alpha);
    let rba_ci_lower = (summary.log_difference - t_crit * summary.se_log_difference).exp();
    let rba_ci_upper = (summary.log_difference + t_crit * summary.se_log_difference).exp();
    let p_value_difference = two_sided_p_value(
        summary.log_difference,
        summary.se_log_difference,
        summary.degrees_of_freedom,
    );
    BioequivalenceSummary {
        rba_alpha,
        rba_ci_lower,
        rba_ci_upper,
        p_value_difference,
        is_significantly_different: p_value_difference < rba_alpha,
        ..summary.clone()
    }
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

    let significance = if summary.is_significantly_different {
        "YES"
    } else {
        "NO"
    };

    format!(
        "================================================================================\n\
         BIOEQUIVALENCE SUMMARY: {metric_str} ({test_trt} vs {ref_trt})\n\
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
         --------------------------------------------------------------------------------\n\
         Conventional Difference-from-Zero (rBA-style)\n\
         {rba_ci_pct:.0}% Confidence Interval  : [{rba_l:.4}, {rba_u:.4}] ([{rba_l_pct:.2}%, {rba_u_pct:.2}%])\n\
         Two-sided p-value (H0: no difference): {p_diff:.5e}\n\
         Significantly Different (alpha={alpha:.3}): {significance}\n\
         ================================================================================",
        test_trt = summary.test_treatment,
        ref_trt = summary.reference_treatment,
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
        rba_ci_pct = (1.0 - summary.rba_alpha) * 100.0,
        rba_l = summary.rba_ci_lower,
        rba_u = summary.rba_ci_upper,
        rba_l_pct = summary.rba_ci_lower * 100.0,
        rba_u_pct = summary.rba_ci_upper * 100.0,
        p_diff = summary.p_value_difference,
        alpha = summary.rba_alpha,
        significance = significance,
    )
}

/// Formats a list of bioequivalence summaries as CSV text.
pub fn bioequivalence_summaries_to_csv(summaries: &[BioequivalenceSummary]) -> String {
    let mut out = String::from(
        "metric,reference_treatment,test_treatment,gmr,log_diff,se_log_diff,ci_lower,ci_upper,intra_subject_cv,error_variance,df,p_value_tost,is_be_regulatory,rsabe_applicable,rsabe_passed,rba_alpha,rba_ci_lower,rba_ci_upper,p_value_difference,is_significantly_different\n",
    );
    for s in summaries {
        out.push_str(&format!(
            "{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{}\n",
            metric_id::token(s.metric),
            s.reference_treatment,
            s.test_treatment,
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
                .unwrap_or_else(|| "".into()),
            s.rba_alpha,
            s.rba_ci_lower,
            s.rba_ci_upper,
            s.p_value_difference,
            s.is_significantly_different,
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

/// Raw per-profile crossover columns read from a CSV, before sequence/design resolution.
struct CrossoverCsvRaw {
    batch: BatchInput,
    prof_subject_ids: Vec<String>,
    prof_periods: Vec<usize>,
    prof_treatments: Vec<String>,
    prof_sequences: Option<Vec<String>>,
}

/// Reads a crossover PK dataset CSV's shared columns (subject/period/treatment/optional
/// sequence), independent of how the resulting rows get grouped into a design.
fn read_crossover_csv_raw(
    path: &Path,
    columns: &CrossoverCsvColumns,
) -> Result<CrossoverCsvRaw, IoError> {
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
    let duration_idx = columns
        .base
        .infusion_duration
        .as_deref()
        .map(index_of)
        .transpose()?;
    let lloq_idx = columns.base.lloq.as_deref().map(index_of).transpose()?;
    let blq_idx = columns.base.blq.as_deref().map(index_of).transpose()?;
    let missing_idx = columns.base.missing.as_deref().map(index_of).transpose()?;
    let excluded_idx = columns.base.excluded.as_deref().map(index_of).transpose()?;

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
    let mut infusion_duration = duration_idx.map(|_| Vec::new());
    let mut lloq = lloq_idx.map(|_| Vec::new());
    let mut blq = blq_idx.map(|_| Vec::new());
    let mut missing = missing_idx.map(|_| Vec::new());
    let mut excluded = excluded_idx.map(|_| Vec::new());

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

        let parse_bool = |col: &str, idx: usize| -> Result<bool, IoError> {
            match record[idx].trim().to_ascii_lowercase().as_str() {
                "1" | "true" | "t" | "yes" | "y" => Ok(true),
                "0" | "false" | "f" | "no" | "n" | "" => Ok(false),
                _ => Err(IoError::InvalidValue {
                    column: col.to_string(),
                    row: row_num,
                    value: record[idx].to_string(),
                    reason: "expected boolean (true/false, 1/0, yes/no)".into(),
                }),
            }
        };
        let row_blq = blq_idx
            .map(|idx| parse_bool(columns.base.blq.as_deref().unwrap_or("BLQ"), idx))
            .transpose()?
            .unwrap_or(false);
        let row_missing = missing_idx
            .map(|idx| parse_bool(columns.base.missing.as_deref().unwrap_or("MISSING"), idx))
            .transpose()?
            .unwrap_or(false);
        let row_excluded = excluded_idx
            .map(|idx| parse_bool(columns.base.excluded.as_deref().unwrap_or("EXCLUDED"), idx))
            .transpose()?
            .unwrap_or(false);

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
        if record[conc_idx].trim().is_empty() && (row_missing || row_blq || row_excluded) {
            concentration.push(0.0);
        } else {
            concentration.push(parse_f64(&columns.base.concentration, conc_idx)?);
        }
        // A blank metadata cell on an excluded row is not an error (see `read_csv`).
        let parse_unless_excluded_blank = |col: &str, idx: usize| -> Result<f64, IoError> {
            if row_excluded && record[idx].trim().is_empty() {
                Ok(f64::NAN)
            } else {
                parse_f64(col, idx)
            }
        };
        dose.push(parse_unless_excluded_blank(&columns.base.dose, dose_idx)?);
        route.push(record[route_idx].trim().to_string());
        if let (Some(idx), Some(values)) = (duration_idx, infusion_duration.as_mut()) {
            values.push(parse_unless_excluded_blank(
                columns
                    .base
                    .infusion_duration
                    .as_deref()
                    .unwrap_or("INFUSION_DURATION"),
                idx,
            )?);
        }
        if let (Some(idx), Some(values)) = (lloq_idx, lloq.as_mut()) {
            values.push(parse_unless_excluded_blank(
                columns.base.lloq.as_deref().unwrap_or("LLOQ"),
                idx,
            )?);
        }
        if let Some(values) = blq.as_mut() {
            values.push(row_blq);
        }
        if let Some(values) = missing.as_mut() {
            values.push(row_missing);
        }
        if let Some(values) = excluded.as_mut() {
            values.push(row_excluded);
        }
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
        infusion_duration,
        lloq,
        blq,
        missing,
        excluded,
        interval: None,
    };

    let batch = batch_from_columns(&raw_cols)?;

    let mut prof_subject_ids = Vec::with_capacity(batch.metadata.profile_ids.len());
    let mut prof_periods = Vec::with_capacity(batch.metadata.profile_ids.len());
    let mut prof_treatments = Vec::with_capacity(batch.metadata.profile_ids.len());
    let mut prof_sequences = raw_sequences
        .as_ref()
        .map(|_| Vec::with_capacity(batch.metadata.profile_ids.len()));

    for pid in &batch.metadata.profile_ids {
        // Subject, period, treatment and sequence come from the profile's first retained
        // row, so an excluded row can never define a period; a fully excluded profile falls
        // back to its first row (it contributes no data either way).
        let is_retained = |r: &usize| !raw_cols.excluded.as_ref().is_some_and(|x| x[*r]);
        let matching = || {
            raw_cols
                .ids
                .iter()
                .enumerate()
                .filter(|(_, id)| *id == &pid.0)
                .map(|(r, _)| r)
        };
        let first_row = matching().find(is_retained).or_else(|| matching().next());
        if let Some(r_idx) = first_row {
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

    Ok(CrossoverCsvRaw {
        batch,
        prof_subject_ids,
        prof_periods,
        prof_treatments,
        prof_sequences,
    })
}

/// Reads a crossover PK dataset CSV into [`BatchInput`] and [`CrossoverDesignSpec`].
pub fn read_crossover_batch(
    path: &Path,
    columns: &CrossoverCsvColumns,
    design_type: CrossoverDesignType,
) -> Result<(BatchInput, CrossoverDesignSpec), IoError> {
    let raw = read_crossover_csv_raw(path, columns)?;

    let design_input = CrossoverDesignInput {
        design_type,
        profile_ids: raw.batch.metadata.profile_ids.clone(),
        subject_ids: raw.prof_subject_ids,
        periods: raw.prof_periods,
        treatments: raw.prof_treatments,
        sequences: raw.prof_sequences,
    };

    let design = build_crossover_design(&design_input)?;
    Ok((raw.batch, design))
}

/// Reads a crossover PK dataset CSV into [`BatchInput`] and [`CrossoverDesignSpec`],
/// validating each subject's realized period-ordered treatment sequence against a
/// user-declared [`CustomCrossoverDesign`] rather than auto-inferring it.
pub fn read_custom_crossover_batch(
    path: &Path,
    columns: &CrossoverCsvColumns,
    design: &CustomCrossoverDesign,
) -> Result<(BatchInput, CrossoverDesignSpec), IoError> {
    let raw = read_crossover_csv_raw(path, columns)?;
    let spec = build_custom_crossover_design(
        &raw.prof_subject_ids,
        &raw.prof_periods,
        &raw.prof_treatments,
        design,
        &path.display().to_string(),
    )?;
    Ok((raw.batch, spec))
}

/// Builds a [`CrossoverDesignSpec`] for a [`CustomCrossoverDesign`] from already-parsed
/// per-profile subject/period/treatment columns (shared by [`read_custom_crossover_batch`]
/// and the R binding, which parses its own columns from R vectors rather than a CSV).
/// `source_label` names the input in error messages (a file path for the CSV caller, or
/// any other descriptive string).
pub fn build_custom_crossover_design(
    prof_subject_ids: &[String],
    prof_periods: &[usize],
    prof_treatments: &[String],
    design: &CustomCrossoverDesign,
    source_label: &str,
) -> Result<CrossoverDesignSpec, IoError> {
    let n_profiles = prof_subject_ids.len();
    if prof_periods.len() != n_profiles || prof_treatments.len() != n_profiles {
        return Err(IoError::InvalidValue {
            column: "PERIOD/TREATMENT".into(),
            row: 0,
            value: format!(
                "subjects={}, periods={}, treatments={}",
                n_profiles,
                prof_periods.len(),
                prof_treatments.len()
            ),
            reason: "row count mismatch between subject IDs, periods, and treatments".into(),
        });
    }

    // Map subjects to 0..n_subjects, in first-seen order.
    let mut unique_subjects: Vec<String> = Vec::new();
    let mut subj_map: HashMap<String, usize> = HashMap::new();
    let mut profile_subject = Vec::with_capacity(n_profiles);
    for s_str in prof_subject_ids {
        let s_idx = *subj_map.entry(s_str.clone()).or_insert_with(|| {
            let idx = unique_subjects.len();
            unique_subjects.push(s_str.clone());
            idx
        });
        profile_subject.push(s_idx);
    }
    let n_subjects = unique_subjects.len();

    let min_period = *prof_periods.iter().min().unwrap_or(&0);
    let profile_period: Vec<usize> = prof_periods
        .iter()
        .map(|&p| p.saturating_sub(min_period))
        .collect();
    let profile_treatment: Vec<String> = prof_treatments.to_vec();

    for t in &profile_treatment {
        if !design.treatments.contains(t) {
            return Err(IoError::InvalidValue {
                column: "TREATMENT".into(),
                row: 0,
                value: t.clone(),
                reason: format!(
                    "treatment {t:?} is not declared in design {:?} (declared: {:?})",
                    design.name, design.treatments
                ),
            });
        }
    }

    let sequence_names: Vec<String> = design.sequences.iter().map(|s| s.name.clone()).collect();
    let mut subject_sequence = vec![usize::MAX; n_subjects];

    for s in 0..n_subjects {
        let mut profs: Vec<usize> = (0..n_profiles)
            .filter(|&p| profile_subject[p] == s)
            .collect();
        profs.sort_by_key(|&p| profile_period[p]);
        let realized: Vec<String> = profs
            .iter()
            .map(|&p| profile_treatment[p].clone())
            .collect();

        let matched = design
            .sequences
            .iter()
            .position(|seq| seq.treatments == realized);

        match matched {
            Some(idx) => subject_sequence[s] = idx,
            None => {
                return Err(IoError::InvalidDesign {
                    path: source_label.to_string(),
                    reason: format!(
                        "subject {:?} has realized treatment order {realized:?}, which \
                         matches no declared sequence in design {:?} (declared sequences: {:?})",
                        unique_subjects[s], design.name, sequence_names
                    ),
                });
            }
        }
    }

    Ok(CrossoverDesignSpec {
        design_type: CrossoverDesignType::Custom,
        sequences: sequence_names,
        subject_sequence,
        profile_period,
        profile_treatment,
        profile_subject,
    })
}

#[cfg(test)]
mod incomplete_beta_regression_tests {
    use super::*;

    /// Ground truth from `scipy.stats.t.cdf(t, df)` (issue #33), via
    /// `two_sided_p_value(theta=t, se_theta=1.0, df) == 1 - (cdf(t) - cdf(-t))`, i.e.
    /// `2 * (1 - cdf(t))` for `t > 0`.
    #[test]
    fn two_sided_p_value_matches_scipy_ground_truth() {
        let cases = [
            (20usize, 0.5, 2.0 * (1.0 - 0.6887)),
            (20, 1.0, 2.0 * (1.0 - 0.8354)),
            (20, 2.0, 2.0 * (1.0 - 0.9704)),
        ];
        for (df, t, expected) in cases {
            let actual = two_sided_p_value(t, 1.0, df);
            assert!(
                (actual - expected).abs() < 2e-3,
                "df={df} t={t}: expected {expected}, got {actual}"
            );
        }
    }

    /// Ground truth from `scipy.stats.t.ppf(0.975, df)` (issue #33). Prior to the fix,
    /// this Newton solve against a broken CDF was systematically ~5% too wide (e.g.
    /// 2.2053 instead of 2.0860 at df=20).
    #[test]
    fn two_sided_t_critical_value_matches_scipy_ground_truth() {
        let cases = [(20usize, 2.0860), (28, 2.0484), (46, 2.0129)];
        for (df, expected) in cases {
            let actual = two_sided_t_critical_value(df, 0.05);
            assert!(
                (actual - expected).abs() < 1e-3,
                "df={df}: expected {expected}, got {actual}"
            );
        }
    }
}
