//! The single source of truth mapping [`MetricId`] variants to the string tokens used
//! in `--metrics` CLI arguments, TOML config, and output column/key names (spec §13.2's
//! own token spelling, e.g. `cmax`, `auclast`, `aucinf_obs`, `lambda_z`, `half_life`).
//!
//! `C0`, `Tlag`, and `AucPartial` are recognized tokens (so a clear "not yet supported"
//! error can name them) but neither engine computes them yet (`C0`/`Tlag`: no computed
//! output field in either engine at all; `AucPartial`: needs an explicit per-interval
//! upper-bound array that doesn't fit the plain per-profile-scalar gather model) — see
//! [`is_supported`].

use opnca_types::MetricId;

const TABLE: &[(MetricId, &str)] = &[
    (MetricId::Cmax, "cmax"),
    (MetricId::Tmax, "tmax"),
    (MetricId::Cmin, "cmin"),
    (MetricId::Tmin, "tmin"),
    (MetricId::Clast, "clast"),
    (MetricId::Tlast, "tlast"),
    (MetricId::C0, "c0"),
    (MetricId::Tlag, "tlag"),
    (MetricId::AucLast, "auclast"),
    (MetricId::AucPartial, "aucpartial"),
    (MetricId::AucTau, "auctau"),
    (MetricId::AumcLast, "aumclast"),
    (MetricId::LambdaZ, "lambda_z"),
    (MetricId::HalfLife, "half_life"),
    (MetricId::AucInfObs, "aucinf_obs"),
    (MetricId::AucInfPred, "aucinf_pred"),
    (MetricId::PctAucExtrapolated, "pct_auc_extrapolated"),
    (MetricId::AumcInfObs, "aumcinf_obs"),
    (MetricId::AumcInfPred, "aumcinf_pred"),
    (MetricId::TerminalSpan, "terminal_span"),
    (
        MetricId::NumberTerminalHalfLives,
        "number_terminal_half_lives",
    ),
    (MetricId::Cl, "cl"),
    (MetricId::Vz, "vz"),
    (MetricId::ClOverF, "cl_f"),
    (MetricId::VzOverF, "vz_f"),
    (MetricId::MrtInf, "mrt_inf"),
    (MetricId::Vss, "vss"),
    (MetricId::MrtSystem, "mrt_system"),
    (MetricId::Cavgss, "cavgss"),
    (MetricId::FluctuationPct, "fluctuation_pct"),
    (MetricId::SwingPct, "swing_pct"),
    (MetricId::PeakTroughRatio, "peak_trough_ratio"),
    (MetricId::RaccAuc, "racc_auc"),
    (MetricId::AmountExcreted, "amount_excreted"),
    (MetricId::FractionExcreted, "fraction_excreted"),
    (MetricId::RenalClearance, "renal_clearance"),
    (MetricId::CmaxDoseNormalized, "cmax_dn"),
    (MetricId::AucLastDoseNormalized, "auclast_dn"),
];

/// Metrics recognized as tokens but not yet computed by either engine this phase
/// (spec §13.2's token vocabulary is broader than what Phase 1-5 built) — reject these
/// early with a clear message rather than silently returning a misleading result.
pub fn is_supported(metric: MetricId) -> bool {
    !matches!(metric, MetricId::C0 | MetricId::Tlag | MetricId::AucPartial)
}

pub fn token(metric: MetricId) -> &'static str {
    TABLE
        .iter()
        .find(|(m, _)| *m == metric)
        .map(|(_, s)| *s)
        .expect("MetricId TABLE is exhaustive over the enum")
}

pub fn parse(token: &str) -> Option<MetricId> {
    TABLE.iter().find(|(_, s)| *s == token).map(|(m, _)| *m)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_metric_id_variant_has_a_token() {
        // Exercised indirectly: token() panics if a variant is missing from TABLE.
        // This list must be kept in sync with opnca_types::MetricId by hand.
        let all = [
            MetricId::Cmax,
            MetricId::Tmax,
            MetricId::Cmin,
            MetricId::Tmin,
            MetricId::Clast,
            MetricId::Tlast,
            MetricId::C0,
            MetricId::Tlag,
            MetricId::AucLast,
            MetricId::AucPartial,
            MetricId::AucTau,
            MetricId::AumcLast,
            MetricId::LambdaZ,
            MetricId::HalfLife,
            MetricId::AucInfObs,
            MetricId::AucInfPred,
            MetricId::PctAucExtrapolated,
            MetricId::AumcInfObs,
            MetricId::AumcInfPred,
            MetricId::TerminalSpan,
            MetricId::NumberTerminalHalfLives,
            MetricId::Cl,
            MetricId::Vz,
            MetricId::ClOverF,
            MetricId::VzOverF,
            MetricId::MrtInf,
            MetricId::Vss,
            MetricId::MrtSystem,
            MetricId::Cavgss,
            MetricId::FluctuationPct,
            MetricId::SwingPct,
            MetricId::PeakTroughRatio,
            MetricId::RaccAuc,
            MetricId::AmountExcreted,
            MetricId::FractionExcreted,
            MetricId::RenalClearance,
            MetricId::CmaxDoseNormalized,
            MetricId::AucLastDoseNormalized,
        ];
        for m in all {
            let t = token(m);
            assert_eq!(parse(t), Some(m));
        }
    }

    #[test]
    fn unsupported_metrics_are_flagged() {
        assert!(!is_supported(MetricId::C0));
        assert!(!is_supported(MetricId::Tlag));
        assert!(!is_supported(MetricId::AucPartial));
        assert!(is_supported(MetricId::Cmax));
    }
}
