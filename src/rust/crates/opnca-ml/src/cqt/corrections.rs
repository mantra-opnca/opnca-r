//! Rate correction methods for QT intervals.
//!
//! Provides standard rate correction formulas (Fridericia, Bazett, Framingham, Hodges)
//! and data-driven subject-specific individualized correction ($\text{QTcI}$) for
//! establishing heart-rate independent QTc durations.

use ndarray::Array2;
use serde::{Deserialize, Serialize};

/// Rate correction methods for QT intervals.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum RateCorrectionMethod {
    /// Fridericia's cube-root correction: $\text{QTcF} = \text{QT} / (\text{RR} / 1000)^{1/3}$.
    Fridericia,
    /// Bazett's square-root correction: $\text{QTcB} = \text{QT} / \sqrt{\text{RR} / 1000}$.
    Bazett,
    /// Framingham linear correction: $\text{QTcLC} = \text{QT} + 0.154 \cdot (1000 - \text{RR})$.
    Framingham,
    /// Hodges linear heart-rate correction: $\text{QTcH} = \text{QT} + 1.75 \cdot (\text{HR} - 60) = \text{QT} + 1.75 \cdot (60000 / \text{RR} - 60)$.
    Hodges,
    /// Individualized subject-specific power correction: $\text{QTcI} = \text{QT} / (\text{RR} / 1000)^\beta$.
    Individualized { exponent: f64 },
}

/// Applies rate correction to a single $(\text{QT}, \text{RR})$ measurement in milliseconds.
///
/// Both `qt_ms` and `rr_ms` must be strictly positive and finite; returns `NaN` otherwise.
pub fn correct_qt(qt_ms: f64, rr_ms: f64, method: RateCorrectionMethod) -> f64 {
    if !qt_ms.is_finite() || !rr_ms.is_finite() || qt_ms <= 0.0 || rr_ms <= 0.0 {
        return f64::NAN;
    }
    let rr_sec = rr_ms / 1000.0;
    match method {
        RateCorrectionMethod::Fridericia => qt_ms / rr_sec.cbrt(),
        RateCorrectionMethod::Bazett => qt_ms / rr_sec.sqrt(),
        RateCorrectionMethod::Framingham => qt_ms + 0.154 * (1000.0 - rr_ms),
        RateCorrectionMethod::Hodges => {
            let hr = 60000.0 / rr_ms;
            qt_ms + 1.75 * (hr - 60.0)
        }
        RateCorrectionMethod::Individualized { exponent } => {
            if !exponent.is_finite() {
                f64::NAN
            } else {
                qt_ms / rr_sec.powf(exponent)
            }
        }
    }
}

/// Estimates the subject-specific power exponent $\beta$ from drug-free baseline $(\text{QT}, \text{RR})$ data.
///
/// Fits the log-linear model $\ln(\text{QT}) = \alpha + \beta \ln(\text{RR} / 1000)$ via ordinary least squares.
pub fn estimate_individual_qtc_exponent(
    baseline_qt_ms: &[f64],
    baseline_rr_ms: &[f64],
) -> Result<f64, String> {
    let n = baseline_qt_ms.len();
    if n != baseline_rr_ms.len() {
        return Err("baseline QT and RR arrays must have identical length".into());
    }
    let valid_pairs: Vec<(f64, f64)> = baseline_qt_ms
        .iter()
        .zip(baseline_rr_ms.iter())
        .filter(|(&qt, &rr)| qt.is_finite() && rr.is_finite() && qt > 0.0 && rr > 0.0)
        .map(|(&qt, &rr)| (qt.ln(), (rr / 1000.0).ln()))
        .collect();

    if valid_pairs.len() < 3 {
        return Err(
            "at least 3 valid baseline (QT, RR) pairs required to estimate individualized exponent"
                .into(),
        );
    }

    let m = valid_pairs.len() as f64;
    let sum_x: f64 = valid_pairs.iter().map(|&(_, x)| x).sum();
    let sum_y: f64 = valid_pairs.iter().map(|&(y, _)| y).sum();
    let mean_x = sum_x / m;
    let mean_y = sum_y / m;

    let mut s_xx = 0.0f64;
    let mut s_xy = 0.0f64;
    for &(y, x) in &valid_pairs {
        let dx = x - mean_x;
        let dy = y - mean_y;
        s_xx += dx * dx;
        s_xy += dx * dy;
    }

    if s_xx < 1e-12 {
        return Err("baseline RR intervals have near-zero variance; cannot estimate slope".into());
    }

    let beta = s_xy / s_xx;
    Ok(beta)
}

/// Applies rate correction across whole-batch 2D tensors `[profile, time]`.
pub fn apply_rate_correction_batch(
    qt_tensor: &Array2<f64>,
    rr_tensor: &Array2<f64>,
    method: RateCorrectionMethod,
) -> Array2<f64> {
    let mut out = Array2::zeros(qt_tensor.dim());
    ndarray::Zip::from(&mut out)
        .and(qt_tensor)
        .and(rr_tensor)
        .for_each(|dst, &qt, &rr| {
            *dst = correct_qt(qt, rr, method);
        });
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rate_corrections_agree_at_60_bpm() {
        // At 60 bpm, RR = 1000 ms, RR_sec = 1.0. All corrections should equal the raw QT.
        let qt = 400.0;
        let rr = 1000.0;

        assert!((correct_qt(qt, rr, RateCorrectionMethod::Fridericia) - 400.0).abs() < 1e-10);
        assert!((correct_qt(qt, rr, RateCorrectionMethod::Bazett) - 400.0).abs() < 1e-10);
        assert!((correct_qt(qt, rr, RateCorrectionMethod::Framingham) - 400.0).abs() < 1e-10);
        assert!((correct_qt(qt, rr, RateCorrectionMethod::Hodges) - 400.0).abs() < 1e-10);
        assert!(
            (correct_qt(
                qt,
                rr,
                RateCorrectionMethod::Individualized { exponent: 0.38 }
            ) - 400.0)
                .abs()
                < 1e-10
        );
    }

    #[test]
    fn fridericia_and_bazett_at_80_bpm() {
        // At 80 bpm, RR = 750 ms (0.75 s).
        let qt = 360.0;
        let rr = 750.0;

        let qtc_f = correct_qt(qt, rr, RateCorrectionMethod::Fridericia);
        let qtc_b = correct_qt(qt, rr, RateCorrectionMethod::Bazett);

        // QTcF = 360 / (0.75)^(1/3) = 360 / 0.908560... ≈ 396.23
        assert!((qtc_f - 360.0 / (0.75f64.cbrt())).abs() < 1e-8);
        // QTcB = 360 / sqrt(0.75) = 360 / 0.866025... ≈ 415.69
        assert!((qtc_b - 360.0 / (0.75f64.sqrt())).abs() < 1e-8);
        assert!(qtc_b > qtc_f, "Bazett overcorrects at higher heart rates");
    }

    #[test]
    fn individualized_exponent_estimation_recovers_known_slope() {
        let true_beta = 0.35;
        let rr_values = vec![600.0, 750.0, 850.0, 1000.0, 1200.0];
        let qt_values: Vec<f64> = rr_values
            .iter()
            .map(|&rr| 400.0 * (rr / 1000.0f64).powf(true_beta))
            .collect();

        let est_beta =
            estimate_individual_qtc_exponent(&qt_values, &rr_values).expect("estimation succeeds");
        assert!((est_beta - true_beta).abs() < 1e-10);
    }
}
