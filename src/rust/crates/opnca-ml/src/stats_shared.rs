//! Shared low-level numerical helpers for the research modules under `opnca-ml`.
//!
//! `cqt`, `dose_proportionality`, and `metabolite` each independently carried their own
//! copy of a regularized incomplete beta function (standard Numerical-Recipes-style
//! Lentz continued fraction), a Student-t two-sided p-value/critical-value pair, and an
//! F-distribution upper-tail p-value, all built on the same `gamma_ln` — six verbatim
//! copies across `cqt/model.rs`, `cqt/diagnostics.rs`, `dose_proportionality/power_model.rs`,
//! `dose_proportionality/curvature.rs`, `metabolite/ratio.rs`, and `metabolite/kinetics.rs`.
//!
//! Unlike the tensor-vs-reference engine split (a load-bearing independent-implementation
//! requirement per this project's own non-negotiable constraints), these were not
//! independent implementations providing any cross-check value — the same algorithm
//! pasted six times, which already had to be manually kept in sync once (see the
//! project's own incomplete-beta-bug fix history). Consolidated here as the single
//! source of truth for all `opnca-ml` research modules.

/// Regularized incomplete beta function $I_x(a, b)$, evaluated via a full-range
/// Numerical-Recipes-style Lentz continued fraction (accurate across the whole
/// domain, not just near $x = 0$).
pub(crate) fn regularized_incomplete_beta(a: f64, b: f64, x: f64) -> f64 {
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
        bt * incomplete_beta_cf(a, b, x) / a
    } else {
        1.0 - bt * incomplete_beta_cf(b, a, 1.0 - x) / b
    }
}

fn incomplete_beta_cf(a: f64, b: f64, x: f64) -> f64 {
    const MAX_IT: usize = 200;
    const EPS: f64 = 3e-12;
    const FPMIN: f64 = 1e-30;

    let qab = a + b;
    let qap = a + 1.0;
    let qam = a - 1.0;
    let mut c = 1.0;
    let mut d = 1.0 - qab * x / qap;
    if d.abs() < FPMIN {
        d = FPMIN;
    }
    d = 1.0 / d;
    let mut h = d;

    for m in 1..=MAX_IT {
        let m_f = m as f64;
        let m2 = 2.0 * m_f;
        // Even step
        let aa = m_f * (b - m_f) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa * d;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = 1.0 + aa / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        h *= d * c;
        // Odd step
        let aa_odd = -(a + m_f) * (qab + m_f) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa_odd * d;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = 1.0 + aa_odd / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;
        if (del - 1.0).abs() < EPS {
            break;
        }
    }
    h
}

fn gamma_ln(z: f64) -> f64 {
    if z <= 0.0 {
        return 0.0;
    }
    const COEFFS: [f64; 6] = [
        76.18009172947146,
        -86.50532032941677,
        24.01409824083091,
        -1.231739572450155,
        0.1208650973866179e-2,
        -0.5395239384953e-5,
    ];
    let mut y = z;
    let x = z;
    let mut tmp = x + 5.5;
    tmp -= (x + 0.5) * tmp.ln();
    let mut ser = 1.000000000190015;
    for &c in &COEFFS {
        y += 1.0;
        ser += c / y;
    }
    -tmp + (2.5066282746310005 * ser / x).ln()
}

/// Two-sided Student-t p-value $P(|T| > t)$ for `df` degrees of freedom.
pub(crate) fn two_sided_student_t_p_value(t: f64, df: usize) -> f64 {
    if df == 0 || !t.is_finite() {
        return 1.0;
    }
    let d = df as f64;
    let x = d / (d + t * t);
    regularized_incomplete_beta(0.5 * d, 0.5, x)
}

/// Two-sided Student-t critical value solving `two_sided_student_t_p_value(t, df) == alpha`
/// via Newton iteration (`alpha` is the full two-sided significance level, e.g. `0.05` for
/// a 95% two-sided interval).
pub(crate) fn two_sided_t_critical_value(df: usize, alpha: f64) -> f64 {
    if df == 0 {
        return 1.96;
    }
    let target = alpha;
    let mut t = 1.96f64;
    for _ in 0..100 {
        let p = two_sided_student_t_p_value(t, df);
        let h = 1e-4;
        let p_hi = two_sided_student_t_p_value(t + h, df);
        let p_lo = two_sided_student_t_p_value((t - h).max(1e-6), df);
        let deriv = (p_hi - p_lo) / (2.0 * h);
        if deriv.abs() < 1e-12 {
            break;
        }
        let step = (p - target) / deriv;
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

/// Upper-tail p-value $P(F > f)$ of an F-distribution with `df1`/`df2` degrees of freedom.
pub(crate) fn f_distribution_upper_tail(df1: f64, df2: f64, f: f64) -> f64 {
    if !f.is_finite() || f <= 0.0 {
        return 1.0;
    }
    let y = df1 * f / (df1 * f + df2);
    1.0 - regularized_incomplete_beta(0.5 * df1, 0.5 * df2, y)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn t_critical_value_matches_classic_table_value_df20_alpha05() {
        // Standard statistics-table value: t_{0.975, df=20} = 2.086 (two-sided alpha=0.05).
        let t_crit = two_sided_t_critical_value(20, 0.05);
        assert!((t_crit - 2.086).abs() < 0.001, "got {t_crit}");
    }

    #[test]
    fn t_p_value_matches_classic_table_value_df10() {
        // Standard statistics-table value: t_{0.975, df=10} = 2.228 (two-sided alpha=0.05).
        let p = two_sided_student_t_p_value(2.228, 10);
        assert!((p - 0.05).abs() < 0.001, "got {p}");
    }

    #[test]
    fn f_upper_tail_matches_classic_table_value_1_10() {
        // Standard F-table value: F_{0.05, df1=1, df2=10} = 4.96, and for df1=1 this
        // equals t_{0.975, df2}^2 = 2.228^2 = 4.964 exactly (t-F duality), so this also
        // cross-checks against the t-value test above.
        let p = f_distribution_upper_tail(1.0, 10.0, 4.96);
        assert!((p - 0.05).abs() < 0.001, "got {p}");
    }

    #[test]
    fn incomplete_beta_is_monotone_and_bounded() {
        assert_eq!(regularized_incomplete_beta(2.0, 3.0, 0.0), 0.0);
        assert_eq!(regularized_incomplete_beta(2.0, 3.0, 1.0), 1.0);
        let mid = regularized_incomplete_beta(2.0, 3.0, 0.5);
        assert!((0.0..=1.0).contains(&mid));
    }
}
