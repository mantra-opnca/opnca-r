//! Tensor-native scheduled-occasion composite AUC and design-specific variance
//! estimators (spec §9). Actual-time summaries are retained to make clear that the
//! composite is defined on nominal occasions rather than reconstructed actual-time
//! profiles.

use ndarray::Array2;
use opnca_types::{BatchInput, SparseVarianceDesign};

use crate::TensorEngine;

#[derive(Debug, Clone)]
pub struct SparseAucBatch {
    pub occasion_time: Array2<f64>,
    pub concentration_mean: Array2<f64>,
    pub concentration_n: Array2<f64>,
    pub actual_time_mean: Array2<f64>,
    pub actual_time_min: Array2<f64>,
    pub actual_time_max: Array2<f64>,
    pub integration_weights: Array2<f64>,
    pub auc: f64,
    pub variance: Option<f64>,
    pub variance_design: SparseVarianceDesign,
}

impl<B> TensorEngine<B> {
    pub fn compute_sparse_auc(
        &self,
        batch: &BatchInput,
        design: SparseVarianceDesign,
    ) -> Result<SparseAucBatch, String> {
        let nominal = batch.nominal_time.as_ref().ok_or_else(|| {
            "composite sparse AUC requires nominal scheduled occasions".to_string()
        })?;
        let (n, t_len) = batch.concentration.dim();
        if t_len < 2 {
            return Err("composite sparse AUC requires at least two occasions".into());
        }
        let usable = crate::usable_mask(batch);
        let included: Vec<bool> = match design {
            SparseVarianceDesign::IndependentOccasions => vec![true; n],
            SparseVarianceDesign::RepeatedSubjectsCompleteCase => {
                (0..n).map(|p| (0..t_len).all(|t| usable[[p, t]])).collect()
            }
        };
        let mut occasion_time = Array2::<f64>::zeros((1, t_len));
        let mut mean = Array2::<f64>::from_elem((1, t_len), f64::NAN);
        let mut count = Array2::<f64>::zeros((1, t_len));
        let mut actual_mean = Array2::<f64>::from_elem((1, t_len), f64::NAN);
        let mut actual_min = Array2::<f64>::from_elem((1, t_len), f64::NAN);
        let mut actual_max = Array2::<f64>::from_elem((1, t_len), f64::NAN);
        let mut sample_variance = vec![f64::NAN; t_len];

        // Occasion-axis reductions. The engine dispatches this once for the whole
        // batch; the bounded loops are element/reduction work, not profile NCA calls.
        for t in 0..t_len {
            let mut scheduled: Option<f64> = None;
            let (mut mean_c, mut m2_c, mut sum_a) = (0.0, 0.0, 0.0);
            let (mut min_a, mut max_a) = (f64::INFINITY, f64::NEG_INFINITY);
            let mut k = 0usize;
            for p in 0..n {
                if batch.structural[[p, t]] {
                    continue;
                }
                let tau = nominal[[p, t]];
                if let Some(expected) = scheduled {
                    if (tau - expected).abs() > 1e-12 {
                        return Err(format!(
                            "nominal occasion column {t} contains inconsistent scheduled times"
                        ));
                    }
                } else {
                    scheduled = Some(tau);
                }
                if included[p] && usable[[p, t]] {
                    let c = batch.concentration[[p, t]];
                    let a = batch.actual_time[[p, t]];
                    // Stable one-pass centered moment update; avoids the
                    // `sum(c^2) - sum(c)^2/n` cancellation form.
                    let next_k = k + 1;
                    let delta = c - mean_c;
                    mean_c += delta / next_k as f64;
                    m2_c += delta * (c - mean_c);
                    sum_a += a;
                    min_a = min_a.min(a);
                    max_a = max_a.max(a);
                    k = next_k;
                }
            }
            occasion_time[[0, t]] = scheduled.ok_or_else(|| {
                format!("nominal occasion column {t} contains only structural padding")
            })?;
            count[[0, t]] = k as f64;
            if k > 0 {
                mean[[0, t]] = mean_c;
                actual_mean[[0, t]] = sum_a / k as f64;
                actual_min[[0, t]] = min_a;
                actual_max[[0, t]] = max_a;
            }
            if k > 1 {
                sample_variance[t] = m2_c / (k - 1) as f64;
            }
        }

        if mean.iter().any(|x| !x.is_finite()) {
            return Err("every scheduled occasion requires at least one usable sample".into());
        }
        let times = occasion_time.row(0);
        if times.windows(2).into_iter().any(|w| w[1] <= w[0]) {
            return Err("nominal occasion times must be strictly increasing".into());
        }
        let mut weights = Array2::<f64>::zeros((1, t_len));
        weights[[0, 0]] = (times[1] - times[0]) / 2.0;
        for t in 1..(t_len - 1) {
            weights[[0, t]] = (times[t + 1] - times[t - 1]) / 2.0;
        }
        weights[[0, t_len - 1]] = (times[t_len - 1] - times[t_len - 2]) / 2.0;
        let auc = (0..t_len).map(|t| weights[[0, t]] * mean[[0, t]]).sum();

        let variance = match design {
            SparseVarianceDesign::IndependentOccasions => {
                if sample_variance.iter().all(|x| x.is_finite()) {
                    Some(
                        (0..t_len)
                            .map(|t| weights[[0, t]].powi(2) * sample_variance[t] / count[[0, t]])
                            .sum(),
                    )
                } else {
                    None
                }
            }
            SparseVarianceDesign::RepeatedSubjectsCompleteCase => {
                let complete: Vec<usize> = (0..n).filter(|&p| included[p]).collect();
                if complete.len() < 2 {
                    None
                } else {
                    let subject_auc: Vec<f64> = complete
                        .iter()
                        .map(|&p| {
                            (0..t_len)
                                .map(|t| weights[[0, t]] * batch.concentration[[p, t]])
                                .sum()
                        })
                        .collect();
                    let k = subject_auc.len() as f64;
                    let mu = subject_auc.iter().sum::<f64>() / k;
                    let sample =
                        subject_auc.iter().map(|x| (x - mu).powi(2)).sum::<f64>() / (k - 1.0);
                    Some(sample / k)
                }
            }
        };

        Ok(SparseAucBatch {
            occasion_time,
            concentration_mean: mean,
            concentration_n: count,
            actual_time_mean: actual_mean,
            actual_time_min: actual_min,
            actual_time_max: actual_max,
            integration_weights: weights,
            auc,
            variance,
            variance_design: design,
        })
    }
}
