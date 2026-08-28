# Public R interface (spec §13.6). Every function here makes exactly one call into
# the extendr-generated `rust_*` wrappers (see extendr-wrappers.R) per invocation — no
# `lapply()`/`sapply()` over subjects, matching bindings/r/README.md's non-negotiable.

#' Terminal-phase selection rules
#'
#' A small constructor matching the vocabulary already established by `opnca-cli`'s
#' `--terminal-*` flags (`crates/opnca-cli/src/cli.rs`), so the R and CLI interfaces
#' read as the same product (spec §13.1).
#'
#' @param min_points Minimum number of terminal points required (default 3).
#' @param adjusted_r2_tolerance Tolerance used when comparing adjusted R^2 across
#'   candidates (default 1e-4).
#' @param exclude_tmax Exclude Tmax and earlier points from terminal eligibility.
#' @param require_positive_lambda Require a decaying (positive lambda_z) slope.
#' @param min_adjusted_r2 Optional minimum adjusted R^2 filter.
#' @param min_half_life_span Optional minimum number of terminal half-lives spanned.
#' @param max_auc_extrapolated_pct Optional maximum percent AUC extrapolated.
#' @param compatibility `"pknca"` (default) or `"sign-first"`.
#' @export
terminal_rules <- function(min_points = 3L,
                            adjusted_r2_tolerance = 1e-4,
                            exclude_tmax = FALSE,
                            require_positive_lambda = TRUE,
                            min_adjusted_r2 = NULL,
                            min_half_life_span = NULL,
                            max_auc_extrapolated_pct = NULL,
                            compatibility = "pknca") {
  structure(
    list(
      min_points = as.integer(min_points),
      adjusted_r2_tolerance = as.double(adjusted_r2_tolerance),
      exclude_tmax = isTRUE(exclude_tmax),
      require_positive_lambda = isTRUE(require_positive_lambda),
      min_adjusted_r2 = min_adjusted_r2,
      min_half_life_span = min_half_life_span,
      max_auc_extrapolated_pct = max_auc_extrapolated_pct,
      compatibility = compatibility
    ),
    class = "opnca_terminal_rules"
  )
}

#' Censored-lognormal BLQ model controls
#'
#' Explicitly opts into Phase 8's model-assisted terminal estimand. Conventional is
#' the default; censored output retains observed-only rows unless requested otherwise.
#'
#' @param method `"conventional"` or `"censored_lognormal"`.
#' @param include_observed_only Retain conventional observed-only terminal rows next
#'   to the model-assisted variants (default `TRUE`).
#' @param shortlist_size Number of OLS-prescreened suffixes retained per profile.
#' @param tile_size Candidate tile width used by bounded fitting.
#' @param min_observed Minimum quantifiable observations required by OLS prescreening.
#' @param criterion Likelihood selection criterion: `"aic"`, `"aicc"`, or `"bic"`.
#' @param max_iterations Maximum projected-BFGS iterations.
#' @export
blq_model <- function(method = c("conventional", "censored_lognormal"),
                      include_observed_only = TRUE,
                      shortlist_size = 4L,
                      tile_size = 2L,
                      min_observed = 3L,
                      criterion = c("bic", "aic", "aicc"),
                      max_iterations = 100L) {
  method <- match.arg(method)
  criterion <- match.arg(criterion)
  structure(
    list(
      method = method,
      include_observed_only = isTRUE(include_observed_only),
      shortlist_size = as.integer(shortlist_size),
      tile_size = as.integer(tile_size),
      min_observed = as.integer(min_observed),
      criterion = criterion,
      max_iterations = as.integer(max_iterations)
    ),
    class = "opnca_blq_model"
  )
}

#' Multiple-imputation controls
#'
#' Constructs the explicit Phase 9 occasion-lognormal model. Draws are indexed by
#' seed/profile/occasion/replicate, and `sensitivity_shifts` are retained log-scale
#' MNAR scenario values. The output reports between-imputation dispersion only when
#' no complete-data variance is available.
#'
#' @param method `"none"` (default) or `"occasion_lognormal"`.
#' @param include_observed_only Retain conventional observed-only rows.
#' @param impute_blq Also draw BLQ values below their per-cell LLOQ; otherwise BLQ
#'   cells follow the conventional policy.
#' @param replicates Number of completed-data replicates (at least two).
#' @param seed Nonnegative counter-RNG seed.
#' @param tile_size Replicate tile width controlling peak working memory.
#' @param sensitivity_shifts Numeric vector of log-concentration MNAR shifts applied
#'   only to genuinely missing cells.
#' @param max_iterations Maximum projected-BFGS iterations for occasion fits.
#' @export
imputation_model <- function(method = c("none", "occasion_lognormal"),
                             include_observed_only = TRUE,
                             impute_blq = FALSE,
                             replicates = 50L,
                             seed = 20260824,
                             tile_size = 8L,
                             sensitivity_shifts = 0,
                             max_iterations = 100L) {
  method <- match.arg(method)
  structure(
    list(
      method = method,
      include_observed_only = isTRUE(include_observed_only),
      impute_blq = isTRUE(impute_blq),
      replicates = as.integer(replicates),
      seed = as.double(seed),
      tile_size = as.integer(tile_size),
      sensitivity_shifts = as.double(sensitivity_shifts),
      max_iterations = as.integer(max_iterations)
    ),
    class = "opnca_imputation_model"
  )
}

#' Run a tensor-native (or reference-engine) NCA calculation
#'
#' The exported R function makes **one batch-level Rust call** for the whole dataset
#' (spec §11.8, §13.6) — never an R-side `lapply()` over subjects.
#'
#' @param data A data frame with one row per observation.
#' @param id,time,nominal_time,concentration,dose,route Column names in `data`
#'   (strings). `nominal_time` is optional and is retained only for scheduled-occasion
#'   sparse analyses; ordinary NCA continues to use actual `time`.
#' @param infusion_duration Optional column name holding IV infusion durations.
#' @param lloq Optional column name holding the lower limit of quantification.
#' @param blq,missing,excluded Optional logical state-mask column names. These states
#'   remain orthogonal; structural padding is created only after batching.
#' @param blq_predose,blq_postdose,blq_terminal Deterministic BLQ rules: one of
#'   `"exclude"`, `"zero"`, `"half-lloq"`, or `"lloq-over-sqrt2"`.
#' @param missingness `"exclude-and-bridge"` (default), `"exclude-no-bridge"`, or
#'   `"multiple-imputation"`.
#' @param model A [blq_model()] object. `blq_model("censored_lognormal")` appends
#'   explicitly labeled model-assisted terminal estimates and optimizer diagnostics.
#' @param imputation An [imputation_model()] object. Multiple imputation additionally
#'   requires `missingness = "multiple-imputation"` and a common `nominal_time` column.
#' @param engine `"tensor"` (default, production path) or `"reference"` (the
#'   independently implemented comparison engine, spec §13.1).
#' @param reference_terminal `"rolling"` (default) or `"refit"` — only used when
#'   `engine = "reference"`.
#' @param integration `"linear-up-log-down"` (default), `"linear"`, or `"log-down"`.
#' @param metrics Character vector of metric tokens (see `opnca_metrics()`).
#' @param terminal A [terminal_rules()] object.
#' @param route_require_identifiable_systemic_volume Route identifiability switch
#'   (spec §6.4); default `TRUE`.
#' @param max_memory_mb Target maximum working memory in MB (default 512). Set to
#'   `Inf`, `NULL`, or `<= 0` for unlimited memory (single monolithic batch).
#' @param chunk_size Optional explicit profile chunk size override (default `NULL`).
#' @details
#' `opnca()` ingests whole batches of concentration-time profiles and executes all
#' NCA operators simultaneously in compiled Rust tensors with zero per-profile R looping.
#'
#' **Clinical Trial Simulations & Metadata Retention**:
#' When analyzing large-scale simulation panels with multi-column design keys
#' (e.g. `SIM_ID`, `ARM`, `USUBJID`):
#' 1. Create a composite unique profile ID: `sim_data$profile_id <- paste(sim_data$SIM_ID, sim_data$USUBJID, sep = "_")`.
#' 2. Extract profile-level metadata: `meta <- distinct(sim_data, profile_id, SIM_ID, USUBJID, ARM, AGE, WEIGHT, DOSE)`.
#' 3. Execute `fit <- opnca(sim_data, id = "profile_id", ...)`.
#' 4. Pivot wide: `nca_wide <- as.data.frame(fit) |> dplyr::select(profile_id, metric, value) |> tidyr::pivot_wider(names_from = metric, values_from = value)`.
#' 5. Join back: `dplyr::left_join(meta, nca_wide, by = "profile_id")`.
#' @return An `opnca_fit` object. Use [as.data.frame.opnca_fit()], [diagnostics()],
#'   or [terminal_candidates()] to inspect it.
#' @export
opnca <- function(data,
                   id = "USUBJID",
                   time = "ACTUAL_TIME",
                   nominal_time = NULL,
                   concentration = "CONC",
                   dose = "DOSE",
                   route = "ROUTE",
                   infusion_duration = NULL,
                   lloq = NULL,
                   blq = NULL,
                   missing = NULL,
                   excluded = NULL,
                   blq_predose = "zero",
                   blq_postdose = "exclude",
                   blq_terminal = "exclude",
                   missingness = c("exclude-and-bridge", "exclude-no-bridge", "multiple-imputation"),
                   model = blq_model(),
                   imputation = imputation_model(),
                   engine = c("tensor", "reference"),
                   reference_terminal = c("rolling", "refit"),
                   integration = c("linear-up-log-down", "linear", "log-down"),
                   metrics = c("cmax", "tmax", "auclast", "lambda_z", "half_life"),
                   terminal = terminal_rules(),
                   route_require_identifiable_systemic_volume = TRUE,
                   max_memory_mb = 512,
                   chunk_size = NULL) {
  engine <- match.arg(engine)
  reference_terminal <- match.arg(reference_terminal)
  integration <- match.arg(integration)
  missingness <- match.arg(missingness)
  if (!inherits(model, "opnca_blq_model")) {
    stop("model must be constructed with blq_model()", call. = FALSE)
  }
  if (!inherits(imputation, "opnca_imputation_model")) {
    stop("imputation must be constructed with imputation_model()", call. = FALSE)
  }
  multiple_imputation <- identical(missingness, "multiple-imputation")
  if (multiple_imputation != identical(imputation$method, "occasion_lognormal")) {
    stop(
      "missingness = 'multiple-imputation' and imputation_model('occasion_lognormal') must be selected together",
      call. = FALSE
    )
  }

  lloq_vec <- if (is.null(lloq)) NULL else as.double(data[[lloq]])
  nominal_time_vec <- if (is.null(nominal_time)) NULL else as.double(data[[nominal_time]])
  infusion_duration_vec <- if (is.null(infusion_duration)) NULL else as.double(data[[infusion_duration]])
  blq_vec <- if (is.null(blq)) NULL else as.logical(data[[blq]])
  missing_vec <- if (is.null(missing)) NULL else as.logical(data[[missing]])
  excluded_vec <- if (is.null(excluded)) NULL else as.logical(data[[excluded]])
  max_memory_mb_val <- if (is.null(max_memory_mb) || !is.finite(max_memory_mb) || max_memory_mb <= 0) NULL else as.double(max_memory_mb)
  chunk_size_val <- if (is.null(chunk_size) || chunk_size <= 0) NULL else as.integer(chunk_size)

  results <- rust_calculate(
    ids = as.character(data[[id]]),
    actual_time = as.double(data[[time]]),
    concentration = as.double(data[[concentration]]),
    dose = as.double(data[[dose]]),
    route = as.character(data[[route]]),
    infusion_duration = infusion_duration_vec,
    lloq = lloq_vec,
    nominal_time = nominal_time_vec,
    blq = blq_vec,
    missing = missing_vec,
    excluded = excluded_vec,
    blq_predose = blq_predose,
    blq_postdose = blq_postdose,
    blq_terminal = blq_terminal,
    missingness = missingness,
    metrics = metrics,
    engine = engine,
    reference_terminal = reference_terminal,
    integration_method = integration,
    terminal_min_points = terminal$min_points,
    terminal_adjusted_r2_tolerance = terminal$adjusted_r2_tolerance,
    terminal_exclude_tmax = terminal$exclude_tmax,
    terminal_require_positive_lambda = terminal$require_positive_lambda,
    terminal_min_adjusted_r2 = terminal$min_adjusted_r2,
    terminal_min_half_life_span = terminal$min_half_life_span,
    terminal_max_auc_extrapolated_pct = terminal$max_auc_extrapolated_pct,
    terminal_compatibility = terminal$compatibility,
    route_require_identifiable_systemic_volume = route_require_identifiable_systemic_volume,
    censored_likelihood = identical(model$method, "censored_lognormal"),
    include_observed_only = model$include_observed_only,
    censored_shortlist_size = model$shortlist_size,
    censored_tile_size = model$tile_size,
    censored_min_observed = model$min_observed,
    censored_criterion = model$criterion,
    censored_max_iterations = model$max_iterations,
    multiple_imputation = multiple_imputation,
    impute_blq = imputation$impute_blq,
    imputation_replicates = imputation$replicates,
    imputation_seed = imputation$seed,
    imputation_tile_size = imputation$tile_size,
    imputation_sensitivity_shifts = imputation$sensitivity_shifts,
    imputation_max_iterations = imputation$max_iterations,
    max_memory_mb = max_memory_mb_val,
    chunk_size = chunk_size_val
  )

  structure(
    list(
      results = results,
      call_args = list(
        data = data, id = id, time = time, nominal_time = nominal_time,
        concentration = concentration, dose = dose, route = route,
        infusion_duration = infusion_duration, lloq = lloq,
        blq = blq, missing = missing, excluded = excluded,
        blq_predose = blq_predose, blq_postdose = blq_postdose,
        blq_terminal = blq_terminal, missingness = missingness,
        model = model, imputation = imputation,
        engine = engine, reference_terminal = reference_terminal,
        integration = integration, metrics = metrics, terminal = terminal,
        route_require_identifiable_systemic_volume =
          route_require_identifiable_systemic_volume,
        max_memory_mb = max_memory_mb,
        chunk_size = chunk_size
      )
    ),
    class = "opnca_fit"
  )
}

#' @export
#' @method as.data.frame opnca_fit
as.data.frame.opnca_fit <- function(x, ...) {
  as.data.frame(x$results, stringsAsFactors = FALSE)
}

#' @export
print.opnca_fit <- function(x, ...) {
  df <- as.data.frame(x)
  cat(sprintf(
    "<opnca_fit> engine=%s profiles=%d metrics=%d\n",
    x$call_args$engine,
    length(unique(df$profile_id)),
    length(unique(df$metric))
  ))
  print(df)
  invisible(x)
}

#' Diagnostics for an `opnca_fit` (spec §13.7)
#'
#' Re-issues one batch-level Rust call using the same input the fit was built from,
#' returning the terminal-phase selection diagnostics (points/slope/adjusted-R^2/
#' extrapolated-%) alongside the plain results — generated from already-computed
#' tensor-engine quantities, not a separately re-executed per-subject algorithm.
#'
#' @param x An `opnca_fit`.
#' @export
diagnostics <- function(x) UseMethod("diagnostics")

#' @export
diagnostics.opnca_fit <- function(x) {
  df <- as.data.frame(x)
  wanted <- c(
    "profile_id", "metric", "estimand", "value", "status", "flags", "model",
    "selection_criterion", "selected_start_index", "model_observed_cells",
    "model_censored_cells", "optimizer_converged", "optimizer_iterations",
    "projected_gradient_norm", "boundary_limited", "separation",
    "insufficient_quantifiable_information", "fitted_sigma", "log_likelihood",
    "criterion_value", "imputation_model", "missingness_assumption",
    "imputation_censoring_assumption", "imputation_seed", "replicates_requested",
    "replicates_used", "replicate_tile_size", "sensitivity_shift_log",
    "sensitivity_index", "imputed_missing_cells", "imputed_blq_cells",
    "fitted_occasions", "imputation_optimizer_converged",
    "imputation_optimizer_boundary_limited", "imputation_optimizer_separation",
    "between_imputation_variance", "between_imputation_sd",
    "within_imputation_variance", "total_variance", "uncertainty_kind"
  )
  df[, intersect(wanted, names(df)), drop = FALSE]
}

#' Terminal-suffix candidate frontier for an `opnca_fit` (spec §13.4, §13.7)
#'
#' One batch-level Rust call returning every evaluated terminal-suffix candidate for
#' every profile (not just the one selected) — sourced from the reference engine's
#' rolling-sufficient-statistics enumeration for display, since the tensor engine has
#' no public per-candidate-frontier type yet (only the final selected result); the
#' `opnca_fit`'s own `results` always come from the tensor engine unless
#' `engine = "reference"` was requested.
#'
#' @param x An `opnca_fit`.
#' @export
terminal_candidates <- function(x) UseMethod("terminal_candidates")

#' @export
terminal_candidates.opnca_fit <- function(x) {
  a <- x$call_args
  lloq_vec <- if (is.null(a$lloq)) NULL else as.double(a$data[[a$lloq]])
  as.data.frame(rust_terminal_candidates(
    ids = as.character(a$data[[a$id]]),
    actual_time = as.double(a$data[[a$time]]),
    concentration = as.double(a$data[[a$concentration]]),
    dose = as.double(a$data[[a$dose]]),
    route = as.character(a$data[[a$route]]),
    lloq = lloq_vec,
    reference_terminal = a$reference_terminal,
    terminal_exclude_tmax = a$terminal$exclude_tmax
  ), stringsAsFactors = FALSE)
}

#' Cross-check the tensor and reference engines on one dataset (spec §13.6)
#'
#' One batch-level Rust call per engine — not an R-side loop over subjects or metrics.
#'
#' @param data A data frame, same shape as [opnca()] expects.
#' @param id,time,concentration,dose,route Column names in `data`.
#' @param lloq Optional column name holding the lower limit of quantification.
#' @param engines Present for interface parity with spec §13.6's shown call shape;
#'   both engines are always compared (there is nothing else to validate against).
#' @param compatibility `"pknca"` (default) or `"sign-first"`.
#' @export
validate_engines <- function(data,
                              id = "USUBJID",
                              time = "ACTUAL_TIME",
                              concentration = "CONC",
                              dose = "DOSE",
                              route = "ROUTE",
                              lloq = NULL,
                              engines = c("tensor", "reference"),
                              compatibility = "pknca") {
  lloq_vec <- if (is.null(lloq)) NULL else as.double(data[[lloq]])
  as.data.frame(rust_validate_engines(
    ids = as.character(data[[id]]),
    actual_time = as.double(data[[time]]),
    concentration = as.double(data[[concentration]]),
    dose = as.double(data[[dose]]),
    route = as.character(data[[route]]),
    lloq = lloq_vec,
    compatibility = compatibility
  ), stringsAsFactors = FALSE)
}

#' Same-language tensor-vs-reference timing comparison (spec §13.6, §12.3)
#'
#' A lightweight, explicit-control wall-clock harness — the same approach as
#' `opnca-cli benchmark` (`crates/opnca-cli/src/commands/benchmark.rs`), not a
#' Criterion replacement; `benches/` remains the source of the rigorous statistical
#' claims in `benches/README.md`.
#'
#' @param engines Character vector: any of `"tensor"`, `"reference"`.
#' @param reference_terminal Character vector: any of `"refit"`, `"rolling"` — only
#'   used when `"reference"` is in `engines`.
#' @param threads Present for interface parity with spec §13.6; neither engine spawns
#'   worker threads this phase, so any value is accepted trivially (matches
#'   `opnca-cli benchmark`'s own documented behavior).
#' @param profiles,samples Integer vectors of batch sizes to benchmark.
#' @param iterations Timed iterations per condition (default 10, plus 3 warmup).
#' @param include_pknca Present for interface parity with spec §13.6; PKNCA timing is
#'   never included (spec §12.7: PKNCA is a correctness comparator, never a speed
#'   baseline) — passing `TRUE` is an error, not a silently ignored flag.
#' @export
benchmark_opnca <- function(engines = c("tensor", "reference"),
                             reference_terminal = c("refit", "rolling"),
                             threads = 1L,
                             profiles = c(32L, 128L),
                             samples = c(12L, 24L),
                             iterations = 10L,
                             include_pknca = FALSE) {
  if (isTRUE(include_pknca)) {
    stop(
      "include_pknca = TRUE is not supported: PKNCA is a scientific correctness ",
      "comparator, never a speed baseline (spec §12.7)",
      call. = FALSE
    )
  }
  as.data.frame(rust_benchmark_opnca(
    engines = engines,
    reference_terminal = reference_terminal,
    profiles = as.double(profiles),
    samples = as.double(samples),
    iterations = as.integer(iterations)
  ), stringsAsFactors = FALSE)
}

#' Point-level statistical outlier detection rules constructor
#'
#' @param zscore Standard deviation distance threshold (default 3.0). Set to NULL to disable.
#' @param mad Median Absolute Deviation threshold (default 3.0). Set to NULL to disable.
#' @param iqr Tukey Interquartile Range multiplier (default 1.5). Set to NULL to disable.
#' @param dixon_alpha Dixon Q-test significance alpha (default 0.05). Set to NULL to disable.
#' @param grubbs_alpha Grubbs test significance alpha (default 0.05). Set to NULL to disable.
#' @param max_curvature Kinetic acceleration / curvature threshold (default 50.0). Set to NULL to disable.
#' @return An `opnca_outlier_rules` object.
#' @export
point_outlier_rules <- function(zscore = 3.0,
                                mad = 3.0,
                                iqr = 1.5,
                                dixon_alpha = 0.05,
                                grubbs_alpha = 0.05,
                                max_curvature = 50.0) {
  structure(
    list(
      zscore = if (is.null(zscore)) NULL else as.double(zscore),
      mad = if (is.null(mad)) NULL else as.double(mad),
      iqr = if (is.null(iqr)) NULL else as.double(iqr),
      dixon_alpha = if (is.null(dixon_alpha)) NULL else as.double(dixon_alpha),
      grubbs_alpha = if (is.null(grubbs_alpha)) NULL else as.double(grubbs_alpha),
      max_curvature = if (is.null(max_curvature)) NULL else as.double(max_curvature)
    ),
    class = "opnca_outlier_rules"
  )
}

#' Clinical Bioequivalence and Comparative Bioavailability Analysis
#'
#' Performs tensor-native (or reference) average bioequivalence across standard
#' crossover or parallel study designs, including reference-scaled average
#' bioequivalence (RSABE) for highly variable drugs, joint bivariate TOST,
#' Studentized wild bootstrap-t, and decision sensitivity leverage derivatives.
#'
#' @param data A data frame containing pharmacokinetic observations.
#' @param id Column name for profile / occasion identifier (default `"USUBJID"`).
#' @param time Column name for actual sampling times (default `"ACTUAL_TIME"`).
#' @param concentration Column name for drug concentrations (default `"CONC"`).
#' @param dose Column name for administered dose (default `"DOSE"`).
#' @param route Column name for administration route (default `"ROUTE"`).
#' @param period Column name for study period (default `"PERIOD"`).
#' @param treatment Column name for treatment label, e.g. "R", "T" (default `"TREATMENT"`).
#' @param sequence Optional column name for subject sequence, e.g. "RT", "TR". Inferred if NULL.
#' @param subject Optional column name for subject ID when `id` is a composite profile ID.
#' @param design Crossover study design: `"2x2"`, `"2x4"`, `"parallel"`, or `"williams"`.
#'   Ignored when `design_file` is given.
#' @param design_file Optional path to a YAML custom crossover design description (see
#'   the "Custom Study Designs" section of the bioequivalence guide chapter). Overrides
#'   `design` and switches to the general fixed-effects crossover ANOVA engine for
#'   arbitrary sequence/period/treatment layouts.
#' @param test_treatments Optional character vector of treatment code(s) to compare
#'   against the design file's reference treatment. Only used with `design_file`;
#'   defaults to every non-reference treatment declared in the file.
#' @param metrics Character vector of metrics to evaluate (default `c("auclast", "cmax")`).
#' @param alpha Significance level for the TOST confidence interval (default 0.05 for 90% CI).
#' @param lower_limit Lower regulatory bioequivalence limit (default 0.80).
#' @param upper_limit Upper regulatory bioequivalence limit (default 1.25).
#' @param rba_alpha Two-sided significance level for the conventional (rBA-style)
#'   difference-from-zero CI/p-value (default 0.05, giving a 95% two-sided CI) —
#'   independent of `alpha`'s TOST role.
#' @param joint Evaluate joint bivariate (AUC and Cmax) bioequivalence (default `FALSE`).
#'   Not supported with `design_file`.
#' @param bootstrap Run Studentized wild bootstrap-t resampling (default `FALSE`). Not
#'   supported with `design_file`.
#' @param bootstrap_replicates Number of bootstrap iterations (default 1000L).
#' @param bootstrap_seed Random seed for bootstrap (default 20260824).
#' @param sensitivity Compute decision-level sample sensitivity derivatives and leverage
#'   (default `FALSE`). Not supported with `design_file`.
#' @param engine Execution engine: `"tensor"` (default) or `"reference"`.
#' @return An `opnca_be` object. Use [as.data.frame.opnca_be()] or [summary.opnca_be()] to inspect.
#' @export
opnca_bioequivalence <- function(data,
                                 id = "USUBJID",
                                 time = "ACTUAL_TIME",
                                 concentration = "CONC",
                                 dose = "DOSE",
                                 route = "ROUTE",
                                 period = "PERIOD",
                                 treatment = "TREATMENT",
                                 sequence = NULL,
                                 subject = NULL,
                                 design = c("2x2", "2x4", "parallel", "williams"),
                                 design_file = NULL,
                                 test_treatments = NULL,
                                 metrics = c("auclast", "cmax"),
                                 alpha = 0.05,
                                 lower_limit = 0.80,
                                 upper_limit = 1.25,
                                 rba_alpha = 0.05,
                                 joint = FALSE,
                                 bootstrap = FALSE,
                                 bootstrap_replicates = 1000L,
                                 bootstrap_seed = 20260824,
                                 sensitivity = FALSE,
                                 engine = c("tensor", "reference")) {
  design <- match.arg(design)
  engine <- match.arg(engine)

  seq_vec <- if (is.null(sequence)) NULL else as.character(data[[sequence]])
  subj_vec <- if (is.null(subject)) NULL else as.character(data[[subject]])

  # If id column is USUBJID and subjects has multiple periods, build composite profile ID
  ids_raw <- as.character(data[[id]])
  pers_raw <- as.double(data[[period]])
  unique_combos <- length(unique(paste(ids_raw, pers_raw, sep = "_P")))
  ids_vec <- if (unique_combos > length(unique(ids_raw))) {
    paste(ids_raw, pers_raw, sep = "_P")
  } else {
    ids_raw
  }

  raw_res <- rust_bioequivalence(
    ids = ids_vec,
    actual_time = as.double(data[[time]]),
    concentration = as.double(data[[concentration]]),
    dose = as.double(data[[dose]]),
    route = as.character(data[[route]]),
    periods = pers_raw,
    treatments = as.character(data[[treatment]]),
    sequences = seq_vec,
    subjects = if (is.null(subj_vec)) ids_raw else subj_vec,
    design_type = design,
    design_file = design_file,
    test_treatments = test_treatments,
    metrics = metrics,
    alpha = as.double(alpha),
    lower_limit = as.double(lower_limit),
    upper_limit = as.double(upper_limit),
    rba_alpha = as.double(rba_alpha),
    joint = isTRUE(joint),
    bootstrap = isTRUE(bootstrap),
    bootstrap_replicates = as.integer(bootstrap_replicates),
    bootstrap_seed = as.double(bootstrap_seed),
    sensitivity = isTRUE(sensitivity),
    engine = engine
  )

  structure(
    list(
      summaries = as.data.frame(raw_res$summaries, stringsAsFactors = FALSE),
      joint = if (length(raw_res$joint_summary) > 0) as.list(raw_res$joint_summary) else NULL,
      bootstrap = if (length(raw_res$bootstrap_summary) > 0) as.data.frame(raw_res$bootstrap_summary, stringsAsFactors = FALSE) else NULL,
      sensitivity = if (length(raw_res$sensitivity_report) > 0) as.data.frame(raw_res$sensitivity_report, stringsAsFactors = FALSE) else NULL,
      call_args = list(
        design = design, design_file = design_file, engine = engine, metrics = metrics,
        alpha = alpha, lower_limit = lower_limit, upper_limit = upper_limit, rba_alpha = rba_alpha
      )
    ),
    class = "opnca_be"
  )
}

#' @export
#' @method as.data.frame opnca_be
as.data.frame.opnca_be <- function(x, ...) {
  x$summaries
}

#' @export
print.opnca_be <- function(x, ...) {
  design_label <- if (is.null(x$call_args$design_file)) {
    x$call_args$design
  } else {
    sprintf("custom (%s)", x$call_args$design_file)
  }
  cat(sprintf("<opnca_be> design=%s engine=%s\n", design_label, x$call_args$engine))
  print(x$summaries)
  if (!is.null(x$joint)) {
    cat(sprintf(
      "\nJoint Bioequivalence (AUC & Cmax): %s (F = %.4f, p = %.5e, corr = %.4f)\n",
      if (isTRUE(x$joint$joint_passed)) "PASS (BE)" else "FAIL",
      x$joint$hotelling_f_stat,
      x$joint$joint_p_value,
      x$joint$correlation_auc_cmax
    ))
  }
  if (!is.null(x$bootstrap)) {
    cat("\nWild Bootstrap Summary (Bootstrap-t):\n")
    print(x$bootstrap)
  }
  invisible(x)
}

#' Multi-tiered Outlier Screening
#'
#' Evaluates observation-level point rules (ZScore, MAD, IQR, Dixon Q, Grubbs, Curvature),
#' trajectory-level regularized Mahalanobis distance, scalar metric outliers, and
#' Leave-One-Timepoint-Out (LOTO) leverage.
#'
#' @param data A data frame of pharmacokinetic observations.
#' @param id Profile ID column name (default `"USUBJID"`).
#' @param time Actual sampling time column name (default `"ACTUAL_TIME"`).
#' @param concentration Drug concentration column name (default `"CONC"`).
#' @param dose Administered dose column name (default `"DOSE"`).
#' @param route Administration route column name (default `"ROUTE"`).
#' @param rules An [point_outlier_rules()] object configuring statistical thresholds.
#' @param trajectory_quantile Quantile threshold for trajectory Mahalanobis outlier detection (default 0.90).
#' @param metrics Character vector of scalar metrics to screen (default `c("auclast", "cmax")`).
#' @param loto_sensitivity Compute Leave-One-Timepoint-Out (LOTO) sensitivity and derivatives (default `TRUE`).
#' @param engine Execution engine: `"tensor"` (default) or `"reference"`.
#' @return An `opnca_outliers` object. Use [as.data.frame.opnca_outliers()] or [summary.opnca_outliers()] to inspect.
#' @export
screen_outliers <- function(data,
                            id = "USUBJID",
                            time = "ACTUAL_TIME",
                            concentration = "CONC",
                            dose = "DOSE",
                            route = "ROUTE",
                            rules = point_outlier_rules(),
                            trajectory_quantile = 0.90,
                            metrics = c("auclast", "cmax"),
                            loto_sensitivity = TRUE,
                            engine = c("tensor", "reference")) {
  engine <- match.arg(engine)
  if (!inherits(rules, "opnca_outlier_rules")) {
    stop("rules must be constructed with point_outlier_rules()", call. = FALSE)
  }

  raw_res <- rust_screen_outliers(
    ids = as.character(data[[id]]),
    actual_time = as.double(data[[time]]),
    concentration = as.double(data[[concentration]]),
    dose = as.double(data[[dose]]),
    route = as.character(data[[route]]),
    zscore_threshold = rules$zscore,
    mad_threshold = rules$mad,
    iqr_multiplier = rules$iqr,
    dixon_alpha = rules$dixon_alpha,
    grubbs_alpha = rules$grubbs_alpha,
    max_curvature = rules$max_curvature,
    trajectory_quantile = as.double(trajectory_quantile),
    metrics = metrics,
    loto_sensitivity = isTRUE(loto_sensitivity),
    engine = engine
  )

  structure(
    list(
      observation_outliers = as.data.frame(raw_res$observation_outliers, stringsAsFactors = FALSE),
      trajectory_outliers = as.data.frame(raw_res$trajectory_outliers, stringsAsFactors = FALSE),
      metric_outliers = as.data.frame(raw_res$metric_outliers, stringsAsFactors = FALSE),
      sensitivity_leverage = if (length(raw_res$sensitivity_leverage) > 0) as.data.frame(raw_res$sensitivity_leverage, stringsAsFactors = FALSE) else NULL,
      call_args = list(
        engine = engine, trajectory_quantile = trajectory_quantile, metrics = metrics
      )
    ),
    class = "opnca_outliers"
  )
}

#' @export
#' @method as.data.frame opnca_outliers
as.data.frame.opnca_outliers <- function(x, ...) {
  if (nrow(x$observation_outliers) > 0) {
    x$observation_outliers
  } else {
    x$metric_outliers
  }
}

#' @export
print.opnca_outliers <- function(x, ...) {
  n_obs_trg <- nrow(x$observation_outliers)
  n_traj_flg <- sum(x$trajectory_outliers$flagged_trajectory, na.rm = TRUE)
  n_metric_flg <- nrow(x$metric_outliers)

  cat(sprintf(
    "<opnca_outliers> engine=%s | Observation Triggers=%d | Trajectory Outliers=%d | Metric Outliers=%d\n",
    x$call_args$engine, n_obs_trg, n_traj_flg, n_metric_flg
  ))
  if (n_obs_trg > 0) {
    cat("\nObservation-Level Triggers:\n")
    print(x$observation_outliers)
  }
  if (n_traj_flg > 0) {
    cat("\nFlagged Trajectory Outliers:\n")
    print(x$trajectory_outliers[x$trajectory_outliers$flagged_trajectory, , drop = FALSE])
  }
  if (n_metric_flg > 0) {
    cat("\nScalar Metric Outliers:\n")
    print(x$metric_outliers)
  }
  invisible(x)
}

#' Bayesian Cohort Morphometry & Geodesic Manifold Reconstruction (TNO-Morph)
#'
#' Fits a cohort-conditioned Riemannian exposure manifold over whole-study profiles,
#' evaluates functional MCMC posterior shape sampling, computes exact model-assisted
#' noncompartmental exposure parameters, and generates dense continuous trajectories.
#'
#' @param data A data frame of concentration-time observations.
#' @param id Profile ID column name (default `"USUBJID"`).
#' @param time Actual sampling time column name (default `"ACTUAL_TIME"`).
#' @param nominal_time Optional nominal sampling time column name.
#' @param concentration Concentration column name (default `"CONC"`).
#' @param dose Administered dose column name (default `"DOSE"`).
#' @param route Administration route column name (default `"ROUTE"`).
#' @param infusion_duration Optional infusion duration column name.
#' @param lloq Optional Lower Limit of Quantification column name.
#' @param blq Optional Below Limit of Quantification boolean column name.
#' @param missing Optional missing observation boolean column name.
#' @param excluded Optional excluded observation boolean column name.
#' @param base_smoothing_penalty Base Riemannian curvature smoothness penalty lambda_0 (default 16.0).
#' @param cohort_feature_relaxation Relaxation factor alpha_relax near cohort features (default 0.85).
#' @param correlation_length_scale Spatial correlation length rho for Matérn-5/2 covariance (default 0.20).
#' @param prior_smoothing_scale Prior variance scale for continuous geodesic smoothing (default 0.10).
#' @param mcmc_step_size Step size scale for functional MCMC proposals (default 0.12).
#' @param mcmc_draws Number of MCMC posterior shape draws (default 20).
#' @param assay_cv Expected analytical assay CV (default 0.10).
#' @param spike_z_threshold Outlier z-score threshold for isolated spike rejection (default 3.5).
#' @param cohort_evidence_threshold Evidence threshold for confirming secondary features (default 0.20).
#' @param blq_penalty_weight Weight applied to one-sided Tobit barrier penalty (default 1.0).
#' @param dense_points Number of evaluation points per profile for continuous curves (default 100).
#' @return An `opnca_morphometry` object containing:
#'   \item{exposures}{A data frame of observed vs reconstructed NCA parameters with 90% credible intervals.}
#'   \item{curves}{A data frame of dense continuous trajectories with 90% uncertainty ribbons.}
#'   \item{attributions}{A data frame of geometric feature detections, transit lags, and spike rejections.}
#' @export
opnca_morphometry <- function(data,
                              id = "USUBJID",
                              time = "ACTUAL_TIME",
                              nominal_time = NULL,
                              concentration = "CONC",
                              dose = "DOSE",
                              route = "ROUTE",
                              infusion_duration = NULL,
                              lloq = NULL,
                              blq = NULL,
                              missing = NULL,
                              excluded = NULL,
                              base_smoothing_penalty = 16.0,
                              cohort_feature_relaxation = 0.85,
                              correlation_length_scale = 0.20,
                              prior_smoothing_scale = 0.10,
                              mcmc_step_size = 0.12,
                              mcmc_draws = 20L,
                              assay_cv = 0.10,
                              spike_z_threshold = 3.5,
                              cohort_evidence_threshold = 0.20,
                              blq_penalty_weight = 1.0,
                              dense_points = 100L) {
  raw_res <- rust_morphometry(
    ids = as.character(data[[id]]),
    actual_time = as.double(data[[time]]),
    nominal_time = if (!is.null(nominal_time) && nominal_time %in% names(data)) as.double(data[[nominal_time]]) else NULL,
    concentration = as.double(data[[concentration]]),
    dose = as.double(data[[dose]]),
    route = as.character(data[[route]]),
    infusion_duration = if (!is.null(infusion_duration) && infusion_duration %in% names(data)) as.double(data[[infusion_duration]]) else NULL,
    lloq = if (!is.null(lloq) && lloq %in% names(data)) as.double(data[[lloq]]) else NULL,
    blq = if (!is.null(blq) && blq %in% names(data)) as.logical(data[[blq]]) else NULL,
    missing = if (!is.null(missing) && missing %in% names(data)) as.logical(data[[missing]]) else NULL,
    excluded = if (!is.null(excluded) && excluded %in% names(data)) as.logical(data[[excluded]]) else NULL,
    base_smoothing_penalty = as.double(base_smoothing_penalty),
    cohort_feature_relaxation = as.double(cohort_feature_relaxation),
    correlation_length_scale = as.double(correlation_length_scale),
    prior_smoothing_scale = as.double(prior_smoothing_scale),
    mcmc_step_size = as.double(mcmc_step_size),
    mcmc_draws = as.integer(mcmc_draws),
    assay_cv = as.double(assay_cv),
    spike_z_threshold = as.double(spike_z_threshold),
    cohort_evidence_threshold = as.double(cohort_evidence_threshold),
    blq_penalty_weight = as.double(blq_penalty_weight),
    dense_points = as.integer(dense_points)
  )

  structure(
    list(
      exposures = as.data.frame(raw_res$exposures, stringsAsFactors = FALSE),
      curves = as.data.frame(raw_res$curves, stringsAsFactors = FALSE),
      attributions = as.data.frame(raw_res$attributions, stringsAsFactors = FALSE),
      call_args = list(
        base_smoothing_penalty = base_smoothing_penalty,
        correlation_length_scale = correlation_length_scale,
        mcmc_draws = mcmc_draws,
        assay_cv = assay_cv
      )
    ),
    class = "opnca_morphometry"
  )
}

#' @export
#' @method as.data.frame opnca_morphometry
as.data.frame.opnca_morphometry <- function(x, ...) {
  x$exposures
}

#' @export
print.opnca_morphometry <- function(x, ...) {
  n_subj <- length(unique(x$exposures$subject))
  cat(sprintf(
    "<opnca_morphometry> Profiles=%d | Base Smoothing=%.2f | Correlation Length=%.2f | Draws=%d\n\n",
    n_subj, x$call_args$base_smoothing_penalty, x$call_args$correlation_length_scale, x$call_args$mcmc_draws
  ))
  cat("Exposures Preview:\n")
  print(head(x$exposures, 10))
  cat("\nAttributions Preview:\n")
  print(head(x$attributions, 6))
  invisible(x)
}


