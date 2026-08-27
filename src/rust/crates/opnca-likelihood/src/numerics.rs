//! Stable scalar functions used by censored normal likelihoods (spec §7.7, §8.4).
//!
//! The normal log-CDF is evaluated without first forming a tail probability that can
//! underflow. The rational approximations are the public-domain Cephes `erf`/`erfc`
//! approximations, rearranged so the negative normal tail is returned directly in
//! log space.

use std::f64::consts::SQRT_2;

const LOG_SQRT_2_PI: f64 = 0.918_938_533_204_672_7;

const ERF_T: [f64; 5] = [
    9.604_973_739_870_516,
    90.026_019_720_384_27,
    2_232.005_345_946_843,
    7_003.325_141_128_051,
    55_592.301_301_039_49,
];
const ERF_U: [f64; 5] = [
    33.561_714_164_750_31,
    521.357_949_780_152_7,
    4_594.323_829_709_801,
    22_629.000_061_389_095,
    49_267.394_260_863_59,
];
const ERFC_P: [f64; 9] = [
    2.461_969_814_735_305e-10,
    0.564_189_564_831_068_9,
    7.463_210_564_422_699,
    48.637_197_098_568_14,
    196.520_832_956_077_1,
    526.445_194_995_477_4,
    934.528_527_171_957_6,
    1_027.551_886_895_157,
    557.535_335_369_399_3,
];
const ERFC_Q: [f64; 8] = [
    13.228_195_115_474_499,
    86.707_214_088_599_59,
    354.937_778_887_819_9,
    975.708_501_743_205_5,
    1_823.909_166_879_097_3,
    2_246.337_608_187_109_7,
    1_656.663_091_941_613_4,
    557.535_340_817_727_7,
];
const ERFC_R: [f64; 6] = [
    0.564_189_583_547_755_1,
    1.275_366_707_599_781,
    5.019_050_422_511_805,
    6.160_210_979_930_536,
    7.409_742_699_504_489,
    2.978_866_653_721_002_2,
];
const ERFC_S: [f64; 6] = [
    2.260_528_632_201_172_6,
    9.396_035_249_380_014,
    12.048_953_980_809_984,
    17.081_445_074_756_59,
    9.608_968_090_632_859,
    3.369_076_451_000_815,
];

fn polevl(x: f64, coefficients: &[f64]) -> f64 {
    coefficients
        .iter()
        .skip(1)
        .fold(coefficients[0], |value, &coefficient| {
            value.mul_add(x, coefficient)
        })
}

fn p1evl(x: f64, coefficients: &[f64]) -> f64 {
    coefficients
        .iter()
        .skip(1)
        .fold(x + coefficients[0], |value, &coefficient| {
            value.mul_add(x, coefficient)
        })
}

fn erf_small(x: f64) -> f64 {
    let z = x * x;
    x * polevl(z, &ERF_T) / p1evl(z, &ERF_U)
}

/// `log(erfc(x))` for nonnegative `x`, retaining a finite answer after ordinary
/// `erfc(x)` would underflow.
fn log_erfc_nonnegative(x: f64) -> f64 {
    if x < 1.0 {
        return (-erf_small(x)).ln_1p();
    }
    let (p, q) = if x < 8.0 {
        (polevl(x, &ERFC_P), p1evl(x, &ERFC_Q))
    } else {
        (polevl(x, &ERFC_R), p1evl(x, &ERFC_S))
    };
    -x * x + (p / q).ln()
}

fn erfc_nonnegative(x: f64) -> f64 {
    log_erfc_nonnegative(x).exp()
}

/// Stable `log(Phi(z))` for a standard normal random variable.
///
/// The negative branch never materializes `Phi(z)`, so values such as `z=-40`
/// remain finite instead of becoming `ln(0)`. Positive values use `ln1p` to retain
/// precision as the CDF approaches one.
pub fn normal_log_cdf(z: f64) -> f64 {
    if z.is_nan() {
        return f64::NAN;
    }
    if z == f64::NEG_INFINITY {
        return f64::NEG_INFINITY;
    }
    if z == f64::INFINITY {
        return 0.0;
    }
    if z < 0.0 {
        log_erfc_nonnegative(-z / SQRT_2) - std::f64::consts::LN_2
    } else {
        (-0.5 * erfc_nonnegative(z / SQRT_2)).ln_1p()
    }
}

/// Stable inverse Mills ratio `phi(z) / Phi(z)` used by the score of a
/// left-censored normal likelihood.
///
/// Computing the ratio from an ordinary CDF underflows in the negative tail.  The
/// log-space form remains accurate throughout the range relevant to `f64` model
/// parameters; the short asymptotic branch also avoids an `inf - inf` cancellation
/// when `z * z` is near the floating-point limit.
pub fn normal_inverse_mills_ratio(z: f64) -> f64 {
    if z.is_nan() {
        return f64::NAN;
    }
    if z == f64::NEG_INFINITY {
        return f64::INFINITY;
    }
    if z == f64::INFINITY {
        return 0.0;
    }
    if z < -1.0e150 {
        // phi(z) / Phi(z) = -z - 1/z + 2/z^3 + O(z^-5).
        let inverse = 1.0 / z;
        return -z - inverse + 2.0 * inverse * inverse * inverse;
    }
    (-0.5 * z * z - LOG_SQRT_2_PI - normal_log_cdf(z)).exp()
}

/// Exact conditional mean `E[C | C < limit]` for `log(C) ~ N(mean, sigma^2)`
/// (spec §8.7), with the normal-CDF ratio evaluated in log space.
pub fn lognormal_left_censored_mean(mean: f64, sigma: f64, limit: f64) -> Option<f64> {
    if !mean.is_finite() || !sigma.is_finite() || sigma <= 0.0 || !limit.is_finite() || limit <= 0.0
    {
        return None;
    }
    let standardized_limit = (limit.ln() - mean) / sigma;
    let log_mean = mean + 0.5 * sigma * sigma + normal_log_cdf(standardized_limit - sigma)
        - normal_log_cdf(standardized_limit);
    Some(log_mean.exp())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normal_log_cdf_matches_known_values_and_extreme_tail() {
        let cases = [
            (-40.0, -804.608_442_013_753_8),
            (-10.0, -53.231_285_150_512_47),
            (-5.0, -15.064_998_393_988_727),
            (-1.0, -1.841_021_645_009_263_4),
            (0.0, -std::f64::consts::LN_2),
            (1.0, -0.172_753_779_023_449_9),
        ];
        for (z, expected) in cases {
            let actual = normal_log_cdf(z);
            let tolerance = 2e-13 * expected.abs().max(1.0);
            assert!(
                (actual - expected).abs() < tolerance,
                "z={z}: {actual} vs {expected}"
            );
        }
    }

    #[test]
    fn inverse_mills_ratio_is_stable_in_the_negative_tail() {
        let cases = [
            (-40.0, 40.024_968_847_207_27),
            (-10.0, 10.098_093_233_962_588),
        ];
        for (z, expected) in cases {
            let actual = normal_inverse_mills_ratio(z);
            assert!((actual - expected).abs() < 2e-11 * expected);
        }
        assert!((normal_inverse_mills_ratio(0.0) - 0.797_884_560_802_865_4).abs() < 1e-14);
        assert!(normal_inverse_mills_ratio(-1.0e200).is_finite());
    }

    #[test]
    fn conditional_mean_is_finite_and_below_the_censoring_limit() {
        for mean in [-10.0, 0.0, 10.0, 40.0] {
            let value = lognormal_left_censored_mean(mean, 1.0, 2.0).unwrap();
            assert!(value.is_finite());
            assert!(value > 0.0 && value < 2.0, "mean={mean}: {value}");
        }
    }

    #[test]
    fn conditional_mean_rejects_invalid_parameters() {
        assert_eq!(lognormal_left_censored_mean(0.0, 0.0, 1.0), None);
        assert_eq!(lognormal_left_censored_mean(0.0, 1.0, 0.0), None);
    }
}
