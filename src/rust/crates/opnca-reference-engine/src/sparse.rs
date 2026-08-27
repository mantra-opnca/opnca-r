//! Independent reference implementation of scheduled-occasion composite sparse AUC
//! and variance (spec §9).

use opnca_types::{BatchInput, SparseVarianceDesign};

use crate::ReferenceEngine;

#[derive(Debug, Clone)]
pub struct SparseAucResult {
    pub occasion_time: Vec<f64>,
    pub concentration_mean: Vec<f64>,
    pub concentration_n: Vec<usize>,
    pub actual_time_mean: Vec<f64>,
    pub actual_time_min: Vec<f64>,
    pub actual_time_max: Vec<f64>,
    pub integration_weights: Vec<f64>,
    pub auc: f64,
    pub variance: Option<f64>,
    pub variance_design: SparseVarianceDesign,
}

impl ReferenceEngine {
    pub fn compute_sparse_auc(
        &self,
        batch: &BatchInput,
        design: SparseVarianceDesign,
    ) -> Result<SparseAucResult, String> {
        let nominal = batch.nominal_time.as_ref().ok_or_else(|| {
            "composite sparse AUC requires nominal scheduled occasions".to_string()
        })?;
        let (n, t_len) = batch.concentration.dim();
        if t_len < 2 {
            return Err("composite sparse AUC requires at least two occasions".into());
        }
        let usable = |p: usize, t: usize| {
            batch.observed[[p, t]]
                && !batch.structural[[p, t]]
                && !batch.blq[[p, t]]
                && !batch.missing[[p, t]]
                && !batch.excluded[[p, t]]
        };
        let included: Vec<bool> = match design {
            SparseVarianceDesign::IndependentOccasions => vec![true; n],
            SparseVarianceDesign::RepeatedSubjectsCompleteCase => {
                (0..n).map(|p| (0..t_len).all(|t| usable(p, t))).collect()
            }
        };
        let mut times = Vec::with_capacity(t_len);
        let mut means = Vec::with_capacity(t_len);
        let mut counts = Vec::with_capacity(t_len);
        let mut variances = Vec::with_capacity(t_len);
        let mut actual_mean = Vec::with_capacity(t_len);
        let mut actual_min = Vec::with_capacity(t_len);
        let mut actual_max = Vec::with_capacity(t_len);
        for t in 0..t_len {
            let rows: Vec<usize> = (0..n).filter(|&p| !batch.structural[[p, t]]).collect();
            let tau = rows
                .first()
                .map(|&p| nominal[[p, t]])
                .ok_or_else(|| format!("nominal occasion column {t} is structural"))?;
            if rows.iter().any(|&p| (nominal[[p, t]] - tau).abs() > 1e-12) {
                return Err(format!(
                    "nominal occasion column {t} contains inconsistent scheduled times"
                ));
            }
            let values: Vec<(f64, f64)> = rows
                .iter()
                .filter_map(|&p| {
                    (included[p] && usable(p, t))
                        .then_some((batch.concentration[[p, t]], batch.actual_time[[p, t]]))
                })
                .collect();
            if values.is_empty() {
                return Err("every scheduled occasion requires at least one usable sample".into());
            }
            let k = values.len();
            let mean = values.iter().map(|x| x.0).sum::<f64>() / k as f64;
            let variance = (k > 1)
                .then(|| values.iter().map(|x| (x.0 - mean).powi(2)).sum::<f64>() / (k - 1) as f64);
            times.push(tau);
            means.push(mean);
            counts.push(k);
            variances.push(variance);
            actual_mean.push(values.iter().map(|x| x.1).sum::<f64>() / k as f64);
            actual_min.push(values.iter().map(|x| x.1).fold(f64::INFINITY, f64::min));
            actual_max.push(values.iter().map(|x| x.1).fold(f64::NEG_INFINITY, f64::max));
        }
        if times.windows(2).any(|w| w[1] <= w[0]) {
            return Err("nominal occasion times must be strictly increasing".into());
        }
        let mut weights = vec![0.0; t_len];
        weights[0] = (times[1] - times[0]) / 2.0;
        for t in 1..(t_len - 1) {
            weights[t] = (times[t + 1] - times[t - 1]) / 2.0;
        }
        weights[t_len - 1] = (times[t_len - 1] - times[t_len - 2]) / 2.0;
        let auc = weights.iter().zip(&means).map(|(w, c)| w * c).sum();
        let variance = match design {
            SparseVarianceDesign::IndependentOccasions => variances
                .iter()
                .enumerate()
                .map(|(t, v)| v.map(|v| weights[t].powi(2) * v / counts[t] as f64))
                .collect::<Option<Vec<_>>>()
                .map(|x| x.iter().sum()),
            SparseVarianceDesign::RepeatedSubjectsCompleteCase => {
                let subject_auc: Vec<f64> = (0..n)
                    .filter(|&p| included[p])
                    .map(|p| {
                        (0..t_len)
                            .map(|t| weights[t] * batch.concentration[[p, t]])
                            .sum()
                    })
                    .collect();
                if subject_auc.len() < 2 {
                    None
                } else {
                    let k = subject_auc.len() as f64;
                    let mean = subject_auc.iter().sum::<f64>() / k;
                    let sample =
                        subject_auc.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (k - 1.0);
                    Some(sample / k)
                }
            }
        };
        Ok(SparseAucResult {
            occasion_time: times,
            concentration_mean: means,
            concentration_n: counts,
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
