//! Research module for Metabolite and Unbound / Free-Fraction pharmacokinetic analysis.
//!
//! Features:
//! - Molecular-weight adjusted Metabolite-to-Parent exposure ratios ($\text{MPR}_{\text{AUC}}$, $\text{MPR}_{C_{\max}}$) and apparent formation clearance: [`compute_metabolite_ratios`].
//! - ICH M3(R2)/FDA-MIST disproportionate-metabolite (>10% of total steady-state exposure) threshold assessment: [`evaluate_mist_disproportionate_metabolite`].
//! - Rate-limiting elimination vs formation "flip-flop" kinetics diagnostics: [`diagnose_metabolite_kinetics`], [`diagnose_cohort_metabolite_kinetics`].
//! - Linear and saturable (Langmuir 1-site) unbound exposure and time-resolved profile integration: [`compute_constant_unbound_exposure`], [`compute_saturable_unbound_profile`], [`solve_langmuir_unbound_concentration`].
//! - $f_u$-measurement-uncertainty-propagated linear unbound exposure: [`compute_constant_unbound_exposure_with_uncertainty`].
//! - Multi-analyte and unbound analytical sensitivity gradients, including Kd/Bmax-uncertainty-propagated saturable unbound exposure: [`evaluate_mpr_sensitivity`], [`evaluate_saturable_unbound_sensitivity`], [`propagate_saturable_unbound_uncertainty`].
//! - Fixed-seed calibration/coverage assessment for all of the above: [`calibration`].

pub mod calibration;
pub mod gradients;
pub mod kinetics;
pub mod mist;
pub mod ratio;
pub mod unbound;

pub use gradients::{
    evaluate_mpr_sensitivity, evaluate_saturable_unbound_sensitivity,
    propagate_saturable_unbound_uncertainty, MprSensitivity, SaturableUnboundSensitivity,
    SaturableUnboundUncertainty,
};
pub use kinetics::{
    diagnose_cohort_metabolite_kinetics, diagnose_metabolite_kinetics, CohortKineticsReport,
    FlipFlopDiagnostic, RateLimitingKinetics,
};
pub use mist::{
    evaluate_mist_disproportionate_metabolite, AucBasis, MistDisproportionateAssessment,
    DEFAULT_MIST_THRESHOLD_FRACTION,
};
pub use ratio::{compute_metabolite_ratios, MetaboliteRatioSummary, ParentMetabolitePair};
pub use unbound::{
    compute_constant_unbound_exposure, compute_constant_unbound_exposure_with_uncertainty,
    compute_saturable_unbound_profile, solve_langmuir_unbound_concentration,
    ConstantUnboundSummary, ConstantUnboundSummaryWithCi, FuAssayMethod, FuMeasurement,
    LangmuirBindingParameters, SaturableUnboundProfile,
};
