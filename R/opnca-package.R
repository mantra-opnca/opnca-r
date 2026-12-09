#' opnca: Tensor-Native Pharmacokinetic Noncompartmental Analysis
#'
#' opnca computes pharmacokinetic noncompartmental analysis (NCA) metrics as one
#' whole-batch computation over every concentration-time profile at once, written in
#' Rust as tensor operators (scans, masked selections, reductions and gathers), rather
#' than as a loop over profiles. An independently written profile-by-profile reference
#' engine computes the same metrics for comparison ([validate_engines()]).
#'
#' The main entry point is [opnca()], which returns an `opnca_fit`. Related functions:
#'
#' * Terminal phase, below-quantification and missing data: [terminal_rules()],
#'   [blq_model()], [imputation_model()], [diagnostics()], [terminal_candidates()].
#'   Censored-likelihood and multiple-imputation results are reported as estimates
#'   distinct from the observed-only ones, never merged into them.
#' * Bioequivalence and outliers: [opnca_bioequivalence()], [screen_outliers()],
#'   [point_outlier_rules()].
#' * Other analyses: [opnca_dose_proportionality()], [opnca_metabolite()],
#'   [opnca_cqt()], [opnca_morphometry()], [opnca_fim()], [opnca_sampling_design()].
#' * Input checks and analysis tensors: [check_data_format()], [suggest_opnca_args()],
#'   [opnca_units()], [opnca_tensors()].
#' * The interactive browser application: [opnca_app()], [opnca_serve()].
#'
#' opnca is for research use only. It is not validated for clinical, diagnostic or
#' regulatory use, and users are responsible for verifying results for their own
#' application.
#'
#' The source package bundles third-party code: the Rust crates listed in the file
#' `AUTHORS`, and the plotly.js library and Inter font described in `COPYRIGHTS`
#' (both installed with the package; see `system.file("COPYRIGHTS", package = "opnca")`).
#'
#' @aliases opnca-package
#' @keywords internal
"_PACKAGE"
