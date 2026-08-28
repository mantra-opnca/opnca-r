//! General fixed-effects crossover ANOVA ("conventional ANOVA method", Chow & Liu),
//! used by [`crate::bioequivalence::evaluate_custom_crossover_bioequivalence`] to
//! estimate a treatment log-difference for an arbitrary sequence/period/treatment
//! design instead of a closed-form per-design formula.
//!
//! Model: `log(y) = intercept + treatment + subject-within-sequence (only for subjects
//! contributing >=2 rows to this comparison) + period + error`. A standalone "sequence"
//! term is intentionally omitted: whatever a sequence main effect would explain is
//! either fully absorbed by a multi-row subject's own dummy (sequence is constant
//! within a subject), or, for a subject contributing exactly one row, is already fully
//! determined by that row's own (period, treatment) pair — so it never carries
//! independent information here. Fit via ordinary least squares on the normal
//! equations, solved by Gauss-Jordan elimination; any column that turns out to be an
//! exact linear combination of columns already processed (most commonly: a design with
//! no repeated subjects, where "every subject gets a dummy" is one dummy too many
//! against the intercept) is dropped rather than failing the fit, so genuinely
//! degenerate designs (e.g. a plain two-arm parallel comparison, where "subject" carries
//! no repeat information at all) are handled by the same general code path.

/// Result of fitting the treatment contrast for one (reference, test) treatment pair.
#[derive(Debug, Clone, Copy)]
pub struct CrossoverAnovaFit {
    pub theta: f64,
    pub se_theta: f64,
    pub residual_df: usize,
    pub error_variance: f64,
}

/// Fits the reference-vs-test log-difference for an arbitrary crossover/parallel design.
///
/// `profile_subject`, `profile_period`, `profile_treatment`, and `log_metric` are
/// parallel arrays over all profiles; rows whose treatment is neither
/// `reference_treatment` nor `test_treatment` are ignored.
pub fn fit_treatment_contrast(
    profile_subject: &[usize],
    profile_period: &[usize],
    profile_treatment: &[String],
    log_metric: &[f64],
    reference_treatment: &str,
    test_treatment: &str,
) -> Result<CrossoverAnovaFit, String> {
    let n_profiles = profile_subject.len();
    if profile_period.len() != n_profiles
        || profile_treatment.len() != n_profiles
        || log_metric.len() != n_profiles
    {
        return Err("crossover ANOVA input arrays must have matching lengths".into());
    }

    let rows: Vec<usize> = (0..n_profiles)
        .filter(|&p| {
            profile_treatment[p] == reference_treatment || profile_treatment[p] == test_treatment
        })
        .collect();
    if rows.is_empty() {
        return Err(format!(
            "no profiles carry treatment {reference_treatment:?} or {test_treatment:?}"
        ));
    }
    let n_ref = rows
        .iter()
        .filter(|&&p| profile_treatment[p] == reference_treatment)
        .count();
    let n_test = rows.len() - n_ref;
    if n_ref == 0 || n_test == 0 {
        return Err(format!(
            "comparison of {test_treatment:?} vs {reference_treatment:?} requires at least \
             one profile of each treatment"
        ));
    }

    // Column 0 = intercept, column 1 = treatment (1 if test, 0 if reference).
    // Then one dummy per subject contributing >=2 rows, then one dummy per non-baseline
    // period value present among the filtered rows.
    let mut subject_row_count: std::collections::HashMap<usize, usize> =
        std::collections::HashMap::new();
    for &p in &rows {
        *subject_row_count.entry(profile_subject[p]).or_insert(0) += 1;
    }
    let mut subject_columns: std::collections::HashMap<usize, usize> =
        std::collections::HashMap::new();
    let mut next_col = 2usize;
    for &p in &rows {
        let s = profile_subject[p];
        if subject_row_count[&s] >= 2 {
            subject_columns.entry(s).or_insert_with(|| {
                let c = next_col;
                next_col += 1;
                c
            });
        }
    }

    let mut periods_present: Vec<usize> = rows.iter().map(|&p| profile_period[p]).collect();
    periods_present.sort_unstable();
    periods_present.dedup();
    let baseline_period = periods_present.first().copied();
    let mut period_columns: std::collections::HashMap<usize, usize> =
        std::collections::HashMap::new();
    for &per in &periods_present {
        if Some(per) != baseline_period {
            let c = next_col;
            next_col += 1;
            period_columns.insert(per, c);
        }
    }

    let n_params = next_col;
    let n_rows = rows.len();

    let mut x = vec![vec![0.0f64; n_params]; n_rows];
    let mut y = vec![0.0f64; n_rows];
    for (row_idx, &p) in rows.iter().enumerate() {
        x[row_idx][0] = 1.0;
        x[row_idx][1] = if profile_treatment[p] == test_treatment {
            1.0
        } else {
            0.0
        };
        if let Some(&col) = subject_columns.get(&profile_subject[p]) {
            x[row_idx][col] = 1.0;
        }
        if let Some(&col) = period_columns.get(&profile_period[p]) {
            x[row_idx][col] = 1.0;
        }
        y[row_idx] = log_metric[p];
    }

    // Normal equations: (X'X) beta = X'y, plus a second RHS column (unit vector at the
    // treatment index) to recover (X'X)^-1's treatment/treatment diagonal element for
    // the standard error, without a full matrix inverse.
    let mut xtx = vec![vec![0.0f64; n_params]; n_params];
    let mut xty = vec![0.0f64; n_params];
    for r in 0..n_rows {
        for i in 0..n_params {
            if x[r][i] == 0.0 {
                continue;
            }
            xty[i] += x[r][i] * y[r];
            for j in 0..n_params {
                if x[r][j] == 0.0 {
                    continue;
                }
                xtx[i][j] += x[r][i] * x[r][j];
            }
        }
    }

    let mut rhs = vec![vec![0.0f64; 2]; n_params];
    for i in 0..n_params {
        rhs[i][0] = xty[i];
    }
    rhs[1][1] = 1.0; // unit vector at the treatment column

    let (solved, rank) = gauss_jordan_rank_revealing(xtx, rhs);
    let beta: Vec<f64> = solved.iter().map(|row| row[0]).collect();
    let inv_treatment_diag = solved[1][1];

    let y_sq_sum: f64 = y.iter().map(|&v| v * v).sum();
    let fit_sum: f64 = (0..n_params).map(|i| beta[i] * xty[i]).sum();
    let residual_ss = (y_sq_sum - fit_sum).max(0.0);

    let residual_df = n_rows.saturating_sub(rank);
    if residual_df == 0 {
        return Err(
            "insufficient degrees of freedom to fit the crossover design for this comparison \
             (too few subjects/periods relative to the number of estimable effects)"
                .into(),
        );
    }
    if inv_treatment_diag < 0.0 {
        return Err("crossover ANOVA fit produced a non-positive treatment variance".into());
    }

    let error_variance = residual_ss / residual_df as f64;
    let se_theta = (error_variance * inv_treatment_diag).sqrt();

    Ok(CrossoverAnovaFit {
        theta: beta[1],
        se_theta,
        residual_df,
        error_variance,
    })
}

/// Solves the symmetric positive-semidefinite system `a * x = b` (multiple right-hand
/// sides) via Gauss-Jordan elimination without row pivoting. A diagonal entry that is
/// numerically negligible relative to the matrix's scale is treated as evidence that
/// its column is an exact linear combination of columns already eliminated: that
/// unknown is fixed at 0 (not divided by ~0), and does not count toward the returned
/// rank. Design matrices here are built from clean 0/1 indicator columns plus a
/// (typically well-scaled) log-concentration-derived response, so this is adequate
/// without needing full pivoted/QR-based rank revelation.
fn gauss_jordan_rank_revealing(
    mut a: Vec<Vec<f64>>,
    mut b: Vec<Vec<f64>>,
) -> (Vec<Vec<f64>>, usize) {
    let n = a.len();
    let n_rhs = b.first().map(|row| row.len()).unwrap_or(0);
    let scale = a
        .iter()
        .flatten()
        .fold(0.0f64, |acc, &v| acc.max(v.abs()))
        .max(1.0);
    let tol = scale * 1e-9;
    let mut rank = 0;

    for k in 0..n {
        if a[k][k].abs() < tol {
            for v in b[k].iter_mut().take(n_rhs) {
                *v = 0.0;
            }
            continue;
        }
        let piv = a[k][k];
        for v in a[k].iter_mut().take(n) {
            *v /= piv;
        }
        for v in b[k].iter_mut().take(n_rhs) {
            *v /= piv;
        }
        for r in 0..n {
            if r == k {
                continue;
            }
            let factor = a[r][k];
            if factor == 0.0 {
                continue;
            }
            let pivot_row = a[k].clone();
            for (v, &pv) in a[r].iter_mut().take(n).zip(pivot_row.iter()) {
                *v -= factor * pv;
            }
            let pivot_rhs = b[k].clone();
            for (v, &pv) in b[r].iter_mut().take(n_rhs).zip(pivot_rhs.iter()) {
                *v -= factor * pv;
            }
        }
        rank += 1;
    }
    (b, rank)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recovers_a_known_treatment_effect_in_a_balanced_2x2() {
        // 4 subjects: 2 in RT, 2 in TR. True log(test) - log(reference) = 0.10.
        let profile_subject = vec![0, 0, 1, 1, 2, 2, 3, 3];
        let profile_period = vec![0, 1, 0, 1, 0, 1, 0, 1];
        let profile_treatment: Vec<String> = vec!["R", "T", "R", "T", "T", "R", "T", "R"]
            .into_iter()
            .map(String::from)
            .collect();
        // log(R)=1.0 baseline for every subject (no true subject effect for simplicity),
        // log(T) = 1.10.
        let log_metric = vec![1.0, 1.10, 1.0, 1.10, 1.10, 1.0, 1.10, 1.0];

        let fit = fit_treatment_contrast(
            &profile_subject,
            &profile_period,
            &profile_treatment,
            &log_metric,
            "R",
            "T",
        )
        .unwrap();
        assert!((fit.theta - 0.10).abs() < 1e-9, "theta = {}", fit.theta);
        assert_eq!(fit.residual_df, 2); // N=4 subjects, df = N-2 matches the classical 2x2 formula
    }

    #[test]
    fn degrades_correctly_to_a_two_sample_parallel_comparison() {
        // 6 subjects, each contributing exactly one row (parallel design): no repeated
        // subjects, so the subject-dummy machinery should self-drop to nothing.
        let profile_subject = vec![0, 1, 2, 3, 4, 5];
        let profile_period = vec![0, 0, 0, 0, 0, 0];
        let profile_treatment: Vec<String> = vec!["R", "R", "R", "T", "T", "T"]
            .into_iter()
            .map(String::from)
            .collect();
        let log_metric = vec![1.00, 1.02, 0.98, 1.10, 1.12, 1.08];

        let fit = fit_treatment_contrast(
            &profile_subject,
            &profile_period,
            &profile_treatment,
            &log_metric,
            "R",
            "T",
        )
        .unwrap();
        // mean(R) = 1.00, mean(T) = 1.10
        assert!((fit.theta - 0.10).abs() < 1e-9, "theta = {}", fit.theta);
        assert_eq!(fit.residual_df, 4); // N=6, 2 groups -> df = N-2
    }

    #[test]
    fn errors_when_a_treatment_is_entirely_absent() {
        let profile_subject = vec![0, 1];
        let profile_period = vec![0, 0];
        let profile_treatment: Vec<String> = vec!["R".to_string(), "R".to_string()];
        let log_metric = vec![1.0, 1.0];
        assert!(fit_treatment_contrast(
            &profile_subject,
            &profile_period,
            &profile_treatment,
            &log_metric,
            "R",
            "T"
        )
        .is_err());
    }
}
