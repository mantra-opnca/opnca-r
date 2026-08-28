//! Reference-engine implementation of the general fixed-effects crossover ANOVA used by
//! [`crate::bioequivalence::evaluate_custom_crossover_bioequivalence_reference`].
//!
//! Independently written from `opnca_tensor_engine::crossover_anova` (differential
//! tests in `opnca-validation` compare the two), but fits the same statistical model:
//! `log(y) = intercept + treatment + subject-within-sequence (subjects with >=2 rows
//! in this comparison only) + period + error`, via ordinary least squares on the
//! normal equations. See the tensor-engine module's doc comment for why a standalone
//! "sequence" term is unnecessary. This copy uses a row-major `DesignMatrix` builder
//! and a differently-organized elimination routine rather than sharing code with the
//! tensor-engine module.

use std::collections::BTreeMap;

/// Result of fitting the treatment contrast for one (reference, test) treatment pair.
#[derive(Debug, Clone, Copy)]
pub struct CrossoverAnovaFitReference {
    pub theta: f64,
    pub se_theta: f64,
    pub residual_df: usize,
    pub error_variance: f64,
}

struct DesignMatrix {
    rows: Vec<Vec<f64>>,
    response: Vec<f64>,
    n_params: usize,
}

impl DesignMatrix {
    fn build(
        profile_subject: &[usize],
        profile_period: &[usize],
        profile_treatment: &[String],
        log_metric: &[f64],
        reference_treatment: &str,
        test_treatment: &str,
    ) -> Result<Self, String> {
        let selected: Vec<usize> = (0..profile_subject.len())
            .filter(|&p| {
                profile_treatment[p] == reference_treatment
                    || profile_treatment[p] == test_treatment
            })
            .collect();
        if selected.is_empty() {
            return Err(format!(
                "no profiles carry treatment {reference_treatment:?} or {test_treatment:?}"
            ));
        }
        let ref_count = selected
            .iter()
            .filter(|&&p| profile_treatment[p] == reference_treatment)
            .count();
        if ref_count == 0 || ref_count == selected.len() {
            return Err(format!(
                "comparison of {test_treatment:?} vs {reference_treatment:?} requires at least \
                 one profile of each treatment"
            ));
        }

        // Count how many selected rows each subject contributes.
        let mut rows_per_subject: BTreeMap<usize, usize> = BTreeMap::new();
        for &p in &selected {
            *rows_per_subject.entry(profile_subject[p]).or_default() += 1;
        }

        // Column layout: 0 = intercept, 1 = treatment indicator, then subject dummies
        // (repeated subjects only), then period dummies (all but the smallest period).
        let mut subject_col: BTreeMap<usize, usize> = BTreeMap::new();
        let mut cursor = 2usize;
        for (&subj, &count) in &rows_per_subject {
            if count >= 2 {
                subject_col.insert(subj, cursor);
                cursor += 1;
            }
        }

        let distinct_periods: Vec<usize> = {
            let mut set: Vec<usize> = selected.iter().map(|&p| profile_period[p]).collect();
            set.sort_unstable();
            set.dedup();
            set
        };
        let mut period_col: BTreeMap<usize, usize> = BTreeMap::new();
        for (idx, &per) in distinct_periods.iter().enumerate() {
            if idx == 0 {
                continue; // baseline period, absorbed by the intercept
            }
            period_col.insert(per, cursor);
            cursor += 1;
        }

        let n_params = cursor;
        let mut rows = Vec::with_capacity(selected.len());
        let mut response = Vec::with_capacity(selected.len());
        for &p in &selected {
            let mut row = vec![0.0f64; n_params];
            row[0] = 1.0;
            row[1] = if profile_treatment[p] == test_treatment {
                1.0
            } else {
                0.0
            };
            if let Some(&c) = subject_col.get(&profile_subject[p]) {
                row[c] = 1.0;
            }
            if let Some(&c) = period_col.get(&profile_period[p]) {
                row[c] = 1.0;
            }
            rows.push(row);
            response.push(log_metric[p]);
        }

        Ok(Self {
            rows,
            response,
            n_params,
        })
    }

    fn normal_equations(&self) -> (Vec<Vec<f64>>, Vec<f64>) {
        let p = self.n_params;
        let mut xtx = vec![vec![0.0f64; p]; p];
        let mut xty = vec![0.0f64; p];
        for (row, &y) in self.rows.iter().zip(self.response.iter()) {
            for i in 0..p {
                let xi = row[i];
                if xi == 0.0 {
                    continue;
                }
                xty[i] += xi * y;
                for (j, xj_val) in row.iter().enumerate().take(p) {
                    if *xj_val != 0.0 {
                        xtx[i][j] += xi * xj_val;
                    }
                }
            }
        }
        (xtx, xty)
    }
}

/// Reduces `matrix` to reduced row-echelon form in place, applying the same operations
/// to every column of `rhs`. A diagonal entry too small relative to the matrix's own
/// scale is treated as already explained by earlier columns: that unknown is pinned at
/// zero (across every `rhs` column) instead of causing a division by ~0, and is not
/// counted in the returned rank.
fn reduce_to_echelon(matrix: &mut [Vec<f64>], rhs: &mut [Vec<f64>]) -> usize {
    let n = matrix.len();
    let magnitude = matrix
        .iter()
        .flat_map(|row| row.iter())
        .fold(1.0f64, |acc, &v| acc.max(v.abs()));
    let epsilon = magnitude * 1e-9;

    let mut effective_rank = 0usize;
    for pivot in 0..n {
        let diag = matrix[pivot][pivot];
        if diag.abs() <= epsilon {
            for col in rhs.iter_mut() {
                col[pivot] = 0.0;
            }
            continue;
        }
        for col in matrix[pivot].iter_mut() {
            *col /= diag;
        }
        for col in rhs.iter_mut() {
            col[pivot] /= diag;
        }
        for row_idx in 0..n {
            if row_idx == pivot {
                continue;
            }
            let multiple = matrix[row_idx][pivot];
            if multiple == 0.0 {
                continue;
            }
            let pivot_row = matrix[pivot].clone();
            for (dest, src) in matrix[row_idx].iter_mut().zip(pivot_row.iter()) {
                *dest -= multiple * src;
            }
            for col in rhs.iter_mut() {
                col[row_idx] -= multiple * col[pivot];
            }
        }
        effective_rank += 1;
    }
    effective_rank
}

/// Fits the reference-vs-test log-difference for an arbitrary crossover/parallel design.
pub fn fit_treatment_contrast_reference(
    profile_subject: &[usize],
    profile_period: &[usize],
    profile_treatment: &[String],
    log_metric: &[f64],
    reference_treatment: &str,
    test_treatment: &str,
) -> Result<CrossoverAnovaFitReference, String> {
    if profile_period.len() != profile_subject.len()
        || profile_treatment.len() != profile_subject.len()
        || log_metric.len() != profile_subject.len()
    {
        return Err("crossover ANOVA input arrays must have matching lengths".into());
    }

    let design = DesignMatrix::build(
        profile_subject,
        profile_period,
        profile_treatment,
        log_metric,
        reference_treatment,
        test_treatment,
    )?;
    let (xtx, xty) = design.normal_equations();
    let n_params = design.n_params;

    // Two right-hand sides, laid out one-column-per-vec: the normal-equations target
    // `X'y`, and a unit vector at the treatment column to pull the corresponding
    // diagonal element of `(X'X)^-1` out of the same elimination pass.
    let mut treatment_unit = vec![0.0f64; n_params];
    treatment_unit[1] = 1.0;
    let mut rhs = vec![xty.clone(), treatment_unit];

    let mut matrix = xtx;
    let rank = reduce_to_echelon(&mut matrix, &mut rhs);

    let beta = &rhs[0];
    let inverse_treatment_diag = rhs[1][1];

    let response_energy: f64 = design.response.iter().map(|&v| v * v).sum();
    let explained_energy: f64 = (0..n_params).map(|i| beta[i] * xty[i]).sum();
    let residual_ss = (response_energy - explained_energy).max(0.0);

    let residual_df = design.rows.len().saturating_sub(rank);
    if residual_df == 0 {
        return Err(
            "insufficient degrees of freedom to fit the crossover design for this comparison \
             (too few subjects/periods relative to the number of estimable effects)"
                .into(),
        );
    }
    if inverse_treatment_diag < 0.0 {
        return Err("crossover ANOVA fit produced a non-positive treatment variance".into());
    }

    let error_variance = residual_ss / residual_df as f64;
    let se_theta = (error_variance * inverse_treatment_diag).sqrt();

    Ok(CrossoverAnovaFitReference {
        theta: beta[1],
        se_theta,
        residual_df,
        error_variance,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recovers_a_known_treatment_effect_in_a_balanced_2x2() {
        let profile_subject = vec![0, 0, 1, 1, 2, 2, 3, 3];
        let profile_period = vec![0, 1, 0, 1, 0, 1, 0, 1];
        let profile_treatment: Vec<String> = vec!["R", "T", "R", "T", "T", "R", "T", "R"]
            .into_iter()
            .map(String::from)
            .collect();
        let log_metric = vec![1.0, 1.10, 1.0, 1.10, 1.10, 1.0, 1.10, 1.0];

        let fit = fit_treatment_contrast_reference(
            &profile_subject,
            &profile_period,
            &profile_treatment,
            &log_metric,
            "R",
            "T",
        )
        .unwrap();
        assert!((fit.theta - 0.10).abs() < 1e-9, "theta = {}", fit.theta);
        assert_eq!(fit.residual_df, 2);
    }

    #[test]
    fn degrades_correctly_to_a_two_sample_parallel_comparison() {
        let profile_subject = vec![0, 1, 2, 3, 4, 5];
        let profile_period = vec![0, 0, 0, 0, 0, 0];
        let profile_treatment: Vec<String> = vec!["R", "R", "R", "T", "T", "T"]
            .into_iter()
            .map(String::from)
            .collect();
        let log_metric = vec![1.00, 1.02, 0.98, 1.10, 1.12, 1.08];

        let fit = fit_treatment_contrast_reference(
            &profile_subject,
            &profile_period,
            &profile_treatment,
            &log_metric,
            "R",
            "T",
        )
        .unwrap();
        assert!((fit.theta - 0.10).abs() < 1e-9, "theta = {}", fit.theta);
        assert_eq!(fit.residual_df, 4);
    }

    #[test]
    fn errors_when_a_treatment_is_entirely_absent() {
        let profile_subject = vec![0, 1];
        let profile_period = vec![0, 0];
        let profile_treatment: Vec<String> = vec!["R".to_string(), "R".to_string()];
        let log_metric = vec![1.0, 1.0];
        assert!(fit_treatment_contrast_reference(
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
