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

#' Run a tensor-native (or reference-engine) NCA calculation
#'
#' The exported R function makes **one batch-level Rust call** for the whole dataset
#' (spec §11.8, §13.6) — never an R-side `lapply()` over subjects.
#'
#' @param data A data frame with one row per observation.
#' @param id,time,nominal_time,concentration,dose,route Column names in `data`
#'   (strings). `nominal_time` is optional and is retained only for scheduled-occasion
#'   sparse analyses; ordinary NCA continues to use actual `time`.
#' @param lloq Optional column name holding the lower limit of quantification.
#' @param blq,missing,excluded Optional logical state-mask column names. These states
#'   remain orthogonal; structural padding is created only after batching.
#' @param blq_predose,blq_postdose,blq_terminal Deterministic BLQ rules: one of
#'   `"exclude"`, `"zero"`, `"half-lloq"`, or `"lloq-over-sqrt2"`.
#' @param missingness `"exclude-and-bridge"` (default) or `"exclude-no-bridge"`.
#' @param engine `"tensor"` (default, production path) or `"reference"` (the
#'   independently implemented comparison engine, spec §13.1).
#' @param reference_terminal `"rolling"` (default) or `"refit"` — only used when
#'   `engine = "reference"`.
#' @param integration `"linear-up-log-down"` (default), `"linear"`, or `"log-down"`.
#' @param metrics Character vector of metric tokens (see `opnca_metrics()`).
#' @param terminal A [terminal_rules()] object.
#' @param route_require_identifiable_systemic_volume Route identifiability switch
#'   (spec §6.4); default `TRUE`.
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
                   lloq = NULL,
                   blq = NULL,
                   missing = NULL,
                   excluded = NULL,
                   blq_predose = "zero",
                   blq_postdose = "exclude",
                   blq_terminal = "exclude",
                   missingness = c("exclude-and-bridge", "exclude-no-bridge"),
                   engine = c("tensor", "reference"),
                   reference_terminal = c("rolling", "refit"),
                   integration = c("linear-up-log-down", "linear", "log-down"),
                   metrics = c("cmax", "tmax", "auclast", "lambda_z", "half_life"),
                   terminal = terminal_rules(),
                   route_require_identifiable_systemic_volume = TRUE) {
  engine <- match.arg(engine)
  reference_terminal <- match.arg(reference_terminal)
  integration <- match.arg(integration)
  missingness <- match.arg(missingness)

  lloq_vec <- if (is.null(lloq)) NULL else as.double(data[[lloq]])
  nominal_time_vec <- if (is.null(nominal_time)) NULL else as.double(data[[nominal_time]])
  blq_vec <- if (is.null(blq)) NULL else as.logical(data[[blq]])
  missing_vec <- if (is.null(missing)) NULL else as.logical(data[[missing]])
  excluded_vec <- if (is.null(excluded)) NULL else as.logical(data[[excluded]])

  results <- rust_calculate(
    ids = as.character(data[[id]]),
    actual_time = as.double(data[[time]]),
    concentration = as.double(data[[concentration]]),
    dose = as.double(data[[dose]]),
    route = as.character(data[[route]]),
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
    route_require_identifiable_systemic_volume = route_require_identifiable_systemic_volume
  )

  structure(
    list(
      results = results,
      call_args = list(
        data = data, id = id, time = time, nominal_time = nominal_time,
        concentration = concentration, dose = dose, route = route, lloq = lloq,
        blq = blq, missing = missing, excluded = excluded,
        blq_predose = blq_predose, blq_postdose = blq_postdose,
        blq_terminal = blq_terminal, missingness = missingness,
        engine = engine, reference_terminal = reference_terminal,
        integration = integration, metrics = metrics, terminal = terminal,
        route_require_identifiable_systemic_volume =
          route_require_identifiable_systemic_volume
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
  as.data.frame(x)[, c("profile_id", "metric", "value", "status", "flags"), drop = FALSE]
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
