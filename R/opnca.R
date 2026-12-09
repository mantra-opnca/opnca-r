# Public R interface (spec section 13.6). Every function here makes exactly one call into
# the extendr-generated `rust_*` wrappers (see extendr-wrappers.R) per invocation - no
# `lapply()`/`sapply()` over subjects, matching bindings/r/README.md's non-negotiable.

#' Terminal-phase selection rules
#'
#' A small constructor matching the vocabulary already established by `opnca-cli`'s
#' `--terminal-*` flags (`crates/opnca-cli/src/cli.rs`), so the R and CLI interfaces
#' read as the same product.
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
#' @return An `opnca_terminal_rules` object: a list of the settings above, coerced
#'   to their storage types, for the `terminal` argument of [opnca()].
#' @examples
#' terminal_rules()
#' terminal_rules(min_points = 4, min_adjusted_r2 = 0.95, exclude_tmax = TRUE)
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
#' @return An `opnca_blq_model` object: a list of the settings above, coerced to
#'   their storage types, for the `blq_model` argument of [opnca()].
#' @examples
#' blq_model()
#' blq_model("censored_lognormal", shortlist_size = 4, criterion = "aic")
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
#' @return An `opnca_imputation_model` object: a list of the settings above,
#'   coerced to their storage types, for the `imputation_model` argument of
#'   [opnca()].
#' @examples
#' imputation_model()
#' imputation_model("occasion_lognormal", replicates = 20, seed = 20260904)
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

# One dosing interval per observation row, from `tau` (a positive number, or the
# name of a column of `data`); NULL when no interval is given.
.opnca_resolve_tau <- function(tau, data) {
  if (is.null(tau)) {
    return(NULL)
  }
  if (is.character(tau) && length(tau) == 1L) {
    if (!(tau %in% names(data))) {
      stop("tau column '", tau, "' not found in data", call. = FALSE)
    }
    values <- as.double(data[[tau]])
  } else if (is.numeric(tau) && length(tau) == 1L) {
    values <- rep(as.double(tau), nrow(data))
  } else {
    stop("tau must be a single positive number or the name of a column in data", call. = FALSE)
  }
  if (anyNA(values) || any(!is.finite(values)) || any(values <= 0)) {
    stop("tau must be positive and finite for every row", call. = FALSE)
  }
  values
}

# The optional per-row columns shared by opnca() and opnca_tensors(): each is the
# named column of `data` coerced to the type the engine expects, or NULL when the
# argument is NULL. One definition, so the analysis and extraction paths cannot drift.
.opnca_optional_columns <- function(data, lloq = NULL, nominal_time = NULL,
                                    infusion_duration = NULL, blq = NULL,
                                    missing = NULL, excluded = NULL) {
  pull <- function(name, as_type) if (is.null(name)) NULL else as_type(data[[name]])
  list(
    lloq = pull(lloq, as.double),
    nominal_time = pull(nominal_time, as.double),
    infusion_duration = pull(infusion_duration, as.double),
    blq = pull(blq, as.logical),
    missing = pull(missing, as.logical),
    excluded = pull(excluded, as.logical)
  )
}

# Administration route. The engine needs it for every profile: it decides which
# parameters are identifiable (CL and Vz versus CL/F and Vz/F, IV-bolus
# back-extrapolation, infusion handling). Matching is case-insensitive and
# ignores "-", "_" and spaces, exactly as the Rust parser (`parse_route` in
# opnca-io) does, so the accepted spellings below must stay in step with it
# (a test runs every one through opnca()).
.opnca_route_values <- function() {
  list(
    "IV bolus" = c("iv-bolus", "iv", "intravenous-bolus", "bolus"),
    "IV infusion" = c("iv-infusion", "infusion", "intravenous-infusion"),
    "Extravascular" = c("extravascular", "ev", "po", "oral")
  )
}

.opnca_route_normalise <- function(x) {
  gsub("[-_ ]", "", tolower(as.character(x)))
}

.opnca_route_accepted_text <- function() {
  vals <- .opnca_route_values()
  paste(
    vapply(names(vals), function(n) paste0(n, ": ", paste0("\"", vals[[n]], "\"", collapse = ", ")), character(1)),
    collapse = "; "
  )
}

# The canonical spelling of each accepted route value, for code that hands the
# route on to a parser that is looser than opnca()'s (NA for unrecognised).
.opnca_route_canonical <- function(values) {
  vals <- .opnca_route_values()
  canon <- vapply(vals, function(v) v[[1L]], character(1))
  lookup <- rep(canon, lengths(vals))
  names(lookup) <- .opnca_route_normalise(unlist(vals, use.names = FALSE))
  unname(lookup[.opnca_route_normalise(values)])
}

.opnca_route_hint <- function() {
  paste0(
    "The route is required for every profile; it decides which parameters can be estimated. ",
    "Accepted values (case-insensitive; '-', '_' and spaces are ignored) - ",
    .opnca_route_accepted_text(), ". See the \"Route\" section of ?opnca."
  )
}

# Check one route value per row the way the engine reads them: one value per
# profile, taken from the profile's earliest RETAINED row (a row flagged excluded
# is out of the analysis, so it can neither supply nor block a profile's route;
# a profile whose every row is excluded has no route to check). `retained` is a
# logical vector, TRUE for rows that take part, or NULL when no row is excluded.
# `label` names where the values came from (a column, or a literal) for the
# message. Fails up front with the offending values and profiles and the
# accepted spellings, instead of the engine's "row 0" parse error (or, for
# opnca_fim(), a silent default).
.opnca_check_route_values <- function(values, ids, times, label, retained = NULL) {
  values <- as.character(values)
  ids <- as.character(ids)
  if (is.null(retained)) retained <- rep(TRUE, length(ids))
  retained <- retained & !is.na(retained)
  candidates <- which(retained)
  ord <- candidates[order(suppressWarnings(as.double(times[candidates])), candidates)]
  keep <- logical(length(ids))
  keep[ord[!duplicated(ids[ord])]] <- TRUE
  who <- function(rows) {
    shown <- utils::head(unique(ids[rows]), 5L)
    paste0(paste(shown, collapse = ", "), if (length(unique(ids[rows])) > 5L) ", ..." else "")
  }
  blank <- keep & (is.na(values) | !nzchar(trimws(values)))
  if (any(blank)) {
    stop(label, " is blank for ", sum(blank), " profile(s) (", who(blank), "). ", .opnca_route_hint(), call. = FALSE)
  }
  bad <- keep & is.na(.opnca_route_canonical(values))
  if (any(bad)) {
    stop(
      label, " has unrecognised value(s): ",
      paste0("\"", unique(values[bad]), "\"", collapse = ", "), " (", who(bad), "). ", .opnca_route_hint(),
      call. = FALSE
    )
  }
  invisible(TRUE)
}

# The rows of `data` that take part in the analysis: TRUE unless the `excluded`
# column flags the row. An NA flag is not an exclusion here; the engines refuse
# an NA state flag by name, so it never passes silently.
.opnca_retained_rows <- function(data, excluded) {
  if (is.null(excluded) || length(excluded) != 1L || !(excluded %in% names(data))) {
    return(NULL)
  }
  !(as.logical(data[[excluded]]) %in% TRUE)
}

# The route column of a data frame, checked.
.opnca_check_route <- function(data, route, id = NULL, time = NULL, excluded = NULL) {
  if (is.null(route) || !is.character(route) || length(route) != 1L || is.na(route) || !nzchar(route)) {
    stop("`route` must be the name of the column in `data` that holds the administration route. ", .opnca_route_hint(), call. = FALSE)
  }
  if (!(route %in% names(data))) {
    stop("route column '", route, "' not found in data. ", .opnca_route_hint(), call. = FALSE)
  }
  ids <- if (!is.null(id) && length(id) >= 1L && all(id %in% names(data))) {
    .opnca_profile_ids(data, id)
  } else {
    seq_len(nrow(data))
  }
  times <- if (!is.null(time) && time %in% names(data)) data[[time]] else seq_len(nrow(data))
  .opnca_check_route_values(
    data[[route]], ids, times, paste0("route column '", route, "'"),
    retained = .opnca_retained_rows(data, excluded)
  )
}

#' Run a tensor-native (or reference-engine) NCA calculation
#'
#' The exported R function makes one batch-level Rust call for the whole dataset
#' and never an R-side `lapply()` over subjects.
#'
#' @param data A data frame with one row per observation.
#' @param id Name(s) of the column(s) in `data` that identify a profile. With several
#'   columns (for example `c("SIM_ID", "USUBJID")`), `profile_id` is the composite key
#'   built exactly as the MCP server's `PROFILE_KEY` (the values joined with `|`, a
#'   literal `|` or backslash escaped with a backslash), and the identity columns are
#'   returned after `profile_id`.
#' @param time,nominal_time,concentration,dose Column names in `data`
#'   (strings). `nominal_time` is optional and is retained only for scheduled-occasion
#'   sparse analyses; ordinary NCA continues to use actual `time`.
#' @param route Required. Name of the column in `data` that holds the
#'   administration route of each profile (default `"ROUTE"`). There is no
#'   default route and a literal value cannot be passed: add the column first
#'   (for example `data$ROUTE <- "extravascular"` for an oral-only study). Accepted
#'   values are listed in the "Route" section below.
#' @param infusion_duration Optional column name holding IV infusion durations.
#' @param lloq Optional column name holding the lower limit of quantification.
#' @param blq,missing,excluded Optional logical state-mask column names. These states
#'   remain orthogonal; structural padding is created only after batching. An interior
#'   `missing` or `excluded` observation is treated as absent: under the default
#'   `missingness = "exclude-and-bridge"` integration bridges across it, so AUClast,
#'   AUCinf and AUMC equal those of the same profile with that row deleted; under
#'   `"exclude-no-bridge"` it blocks integration over the adjacent intervals. An
#'   excluded or missing final observation is simply not part of the profile.
#' @param tau Optional dosing interval for steady-state analysis, in the same unit as
#'   `time`: either a single positive number or the name of a column holding one
#'   value per observation (a profile's interval is its first row's). Each profile is
#'   taken to be one dosing interval at steady state, with `time` measured from that
#'   interval's dose; supplying `tau` enables the steady-state metrics (`auctau`,
#'   `cavgss`, `fluctuation_pct`, `swing_pct`, `peak_trough_ratio`). Without it they
#'   are reported as not identifiable.
#' @param blq_predose,blq_postdose,blq_terminal Deterministic BLQ rules: one of
#'   `"exclude"`, `"zero"`, `"half-lloq"`, or `"lloq-over-sqrt2"`.
#' @param missingness `"exclude-and-bridge"` (default), `"exclude-no-bridge"`, or
#'   `"multiple-imputation"`.
#' @param model A [blq_model()] object. `blq_model("censored_lognormal")` appends
#'   explicitly labeled model-assisted terminal estimates and optimizer diagnostics.
#' @param imputation An [imputation_model()] object. Multiple imputation additionally
#'   requires `missingness = "multiple-imputation"` and a common `nominal_time` column.
#' @param engine `"tensor"` (default, production path) or `"reference"` (the
#'   independently implemented comparison engine).
#' @param reference_terminal `"rolling"` (default) or `"refit"` - only used when
#'   `engine = "reference"`.
#' @param exposure_engine `"fused"` (default) or `"blocked"`: how the tensor engine computes
#'   the extrema and the areas to the last sample. `"blocked"` runs the same fused kernel on a
#'   blocked layout in which the values of eight profiles at one sample index are adjacent
#'   (the batch is packed before and unpacked after the kernel). The results are those of
#'   `"fused"` to rounding, and the terminal-slope selection is unchanged. Only for
#'   `engine = "tensor"` without `model = blq_model("censored_lognormal")` or multiple
#'   imputation.
#' @param integration `"linear-up-log-down"` (default; linear on rising segments, log on
#'   declining ones), `"linear"`, or `"log-down"` (log on every positive, unequal segment,
#'   rising ones included; it differs from the default exactly through the rising
#'   segments, and PKNCA has no equivalent). In 0.2.4 and earlier, `"log-down"` silently
#'   returned the `"linear-up-log-down"` numbers.
#' @param iv_bolus_c0 What to do with an IV-bolus profile whose first sample is after
#'   the dose time (no `t = 0` row); see the "IV bolus without a dose-time sample"
#'   section. `"back-extrapolate"` (default) adds the area from the dose time to the
#'   first sample using a log-linear `C0` back-extrapolated from the first two samples
#'   and flags the affected metrics `c0_back_extrapolated`; `"none"` integrates from the
#'   first sample only, flags them `leading_area_missing` and warns. Has no effect on
#'   other routes or on profiles with a sample at time 0. In 0.2.4 and earlier the area
#'   was silently omitted.
#' @param aumc_linear_rule Linear-segment AUMC formula: `"trapezoid-on-moment"`
#'   (default; the trapezoid applied to the sampled `t * C` points, matching Phoenix
#'   WinNonlin and PKNCA) or `"exact-piecewise-linear"` (the exact integral of
#'   `t * C(t)` for linearly interpolated `C`). Log-integrated segments are unaffected;
#'   the two rules differ per segment by exactly `dt^2 * (C_next - C_prev) / 6`.
#' @param metrics Character vector of metric tokens (see `opnca_metrics()`).
#' @param terminal A [terminal_rules()] object.
#' @param route_require_identifiable_systemic_volume Whether the steady-state volume
#'   of distribution (`vss`) is reported at all; default `TRUE`. It is then returned
#'   only for IV bolus profiles and for IV infusion profiles with a known duration.
#'   `FALSE` suppresses `vss` for every profile. Extravascular doses never yield `vss`,
#'   whatever this is set to, because only `Vz/F` is identifiable after an
#'   extravascular dose (see the "Route" section).
#' @param max_memory_mb Target maximum working memory in MB (default 512). Set to
#'   `Inf`, `NULL`, or `<= 0` for unlimited memory (single monolithic batch).
#' @param chunk_size Optional explicit profile chunk size override (default `NULL`).
#' @param group_by Optional character vector naming any number of grouping columns
#'   (for example `c("COHORT", "ARM", "DOSE")`): profile metadata that labels each
#'   profile but is not part of its identity. The values are returned after
#'   `profile_id`, as text, and [summary.opnca_fit()] summarises the results by their
#'   full combination. Names relabel a column (`c(COHORT = "GROUP:COHORT")`). See the
#'   "Grouping" section.
#' @param units Caller-declared unit labels, created with [opnca_units()]: the
#'   concentration, time and dose labels printed beside results (default `ng/mL`, `h`,
#'   `mg`). Labels only: nothing is converted or rescaled, so supply every value of a
#'   role in one consistent unit. See [opnca_units()] for the rules and for what the
#'   labels do not do.
#' @section Grouping:
#' A grouping value must be constant within a profile; a value that changes within a
#' profile stops the call, since it usually means `id` does not separate the profiles
#' (for example, `ARM` varies within `USUBJID` because `SIM_ID` is not part of `id`).
#' A blank or `NA` value is reported as `NA` and forms its own group in
#' [summary.opnca_fit()], with a message counting the profiles concerned. Numbers are
#' written in their shortest exact form, so `10` and `10.0` are one group, which matches
#' the labels of `opnca calculate --group-col` and of the MCP server on the same data.
#' A grouping column may also be a role column such as `dose`. The grouping values never
#' reach the engine, so every estimate, `plan_hash` and `input_hash` is the same with
#' and without `group_by`; observed-only, model-assisted and multiple-imputation rows
#' keep their `estimand` and are never pooled.
#'
#' Covariates that are not used for grouping (for example `AGE` or a true simulation
#' parameter) can still be joined to `as.data.frame(fit)` on `profile_id`.
#'
#' @section Route:
#' Every profile needs an administration route, because it decides which
#' parameters can be estimated: after an extravascular dose clearance and volume
#' are only identifiable as CL/F and Vz/F, an IV bolus is extrapolated back to
#' time zero, and an IV infusion needs its duration (`infusion_duration`). The
#' route is read from the profile's earliest row and must be one of the values
#' below. Matching ignores case and treats `-`, `_` and spaces as nothing, so
#' `"IV_Bolus"` and `"iv bolus"` both work.
#'
#' | Route | Accepted values |
#' |:---|:---|
#' | IV bolus | `"iv-bolus"`, `"iv"`, `"intravenous-bolus"`, `"bolus"` |
#' | IV infusion | `"iv-infusion"`, `"infusion"`, `"intravenous-infusion"` |
#' | Extravascular | `"extravascular"`, `"ev"`, `"po"`, `"oral"` |
#'
#' A missing column, a blank value or any other spelling (for example
#' `"intravascular"`, or an ADaM `EXROUTE` term such as `"INTRAVENOUS"`) stops the
#' call with a message naming the offending values; recode them first. The
#' opnca-native, ADaM and NONMEM column conventions are compared in the "Data
#' format conventions" article. [opnca_morphometry()], [screen_outliers()],
#' [opnca_bioequivalence()], [validate_engines()] and [opnca_fim()] apply the
#' same rule.
#'
#' @section IV bolus without a dose-time sample:
#' `time` is elapsed time from dosing, so the dose time is `0`. An IV-bolus profile
#' whose first sample is after `0` has no observed `C0`, and integrating from the
#' first sample would miss the area before it, so `AUClast`, `AUCinf`, `CL`, `Vz`,
#' `Vss` and `MRT` would be biased (area low, clearance and volumes high). By
#' default (`iv_bolus_c0 = "back-extrapolate"`) `C0` is extrapolated log-linearly from
#' the first two samples (`C1 > C2 > 0`) and the segment from the dose time to the
#' first sample is added with the profile's own `integration` rule. The metrics that
#' depend on that area (`auclast`, `aumclast`, `aucinf_*`, `aumcinf_*`,
#' `pct_auc_extrapolated`, `cl`, `vz`, `vss`, `mrt_*`) carry the flag
#' `c0_back_extrapolated` in `$results$flags`; `cmax`, `tmax`, `clast` and the terminal
#' fit never use the extrapolated `C0`. When the area cannot be added (`iv_bolus_c0 =
#' "none"`, or `C0` is not estimable because the first two samples are not strictly
#' declining and positive) the values are still returned with `status = "ok"` but are
#' flagged `leading_area_missing`, and `opnca()` emits a warning naming the affected
#' profiles. A `0` row in the data avoids the extrapolation. `AUCtau`-family
#' steady-state metrics are not extended.
#'
#' @section Intended use:
#' opnca is a research tool, for research use only. It has not been validated for
#' clinical, diagnostic, or regulatory use. Its own validation covers a selection of
#' synthetic cases, not any particular dataset or intended use, so it is the
#' responsibility of the user to verify that results are accurate and suitable for
#' their application. The software is provided "as is", without warranty of any kind.
#' This applies to every function in the package.
#'
#' @details
#' `opnca()` ingests whole batches of concentration-time profiles and executes all
#' NCA operators simultaneously in compiled Rust tensors with zero per-profile R looping.
#'
#' A simulation panel keyed by several design columns needs no hand-built key or
#' join: `opnca(sim_data, id = c("SIM_ID", "USUBJID"), group_by = c("ARM", "DOSE"))`
#' returns `SIM_ID`, `USUBJID`, `ARM` and `DOSE` beside every result, and
#' `summary(fit)` gives the statistics by `ARM x DOSE`.
#' @return An `opnca_fit` object. Use `as.data.frame()`, [summary.opnca_fit()],
#'   [diagnostics()], or [terminal_candidates()] to inspect it.
#' @examples
#' theoph <- read.csv(system.file("extdata", "theoph_sample.csv", package = "opnca"))
#' fit <- opnca(theoph, metrics = c("cmax", "tmax", "auclast", "lambda_z", "half_life"))
#' as.data.frame(fit)
#'
#' # Grouping columns and a grouped summary:
#' d <- read.csv(system.file("extdata", "ascending_dose_sample.csv", package = "opnca"))
#' fit <- opnca(d, group_by = c("COHORT", "DOSE"), metrics = c("cmax", "auclast"))
#' head(as.data.frame(fit)[, c("profile_id", "COHORT", "DOSE", "metric", "value")])
#' summary(fit)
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
                   tau = NULL,
                   blq_predose = "zero",
                   blq_postdose = "exclude",
                   blq_terminal = "exclude",
                   missingness = c("exclude-and-bridge", "exclude-no-bridge", "multiple-imputation"),
                   model = blq_model(),
                   imputation = imputation_model(),
                   engine = c("tensor", "reference"),
                   reference_terminal = c("rolling", "refit"),
                   exposure_engine = c("fused", "blocked"),
                   integration = c("linear-up-log-down", "linear", "log-down"),
                   aumc_linear_rule = c("trapezoid-on-moment", "exact-piecewise-linear"),
                   iv_bolus_c0 = c("back-extrapolate", "none"),
                   metrics = c("cmax", "tmax", "auclast", "lambda_z", "half_life"),
                   terminal = terminal_rules(),
                   route_require_identifiable_systemic_volume = TRUE,
                   max_memory_mb = 512,
                   chunk_size = NULL,
                   group_by = NULL,
                   units = opnca_units()) {
  units <- .opnca_check_units(units)
  engine <- match.arg(engine)
  reference_terminal <- match.arg(reference_terminal)
  exposure_engine <- match.arg(exposure_engine)
  integration <- match.arg(integration)
  aumc_linear_rule <- match.arg(aumc_linear_rule)
  iv_bolus_c0 <- match.arg(iv_bolus_c0)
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

  ids <- .opnca_profile_ids(data, id)
  .opnca_check_route(data, route, id, time, excluded)
  groups <- .opnca_profile_groups(data, ids, group_by)
  optional <- .opnca_optional_columns(
    data, lloq, nominal_time, infusion_duration, blq, missing, excluded
  )
  lloq_vec <- optional$lloq
  nominal_time_vec <- optional$nominal_time
  infusion_duration_vec <- optional$infusion_duration
  blq_vec <- optional$blq
  missing_vec <- optional$missing
  excluded_vec <- optional$excluded
  tau_vec <- .opnca_resolve_tau(tau, data)
  max_memory_mb_val <- if (is.null(max_memory_mb) || !is.finite(max_memory_mb) || max_memory_mb <= 0) NULL else as.double(max_memory_mb)
  chunk_size_val <- if (is.null(chunk_size) || chunk_size <= 0) NULL else as.integer(chunk_size)

  results <- rust_calculate(
    ids = ids,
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
    interval = tau_vec,
    blq_predose = blq_predose,
    blq_postdose = blq_postdose,
    blq_terminal = blq_terminal,
    missingness = missingness,
    metrics = metrics,
    engine = engine,
    reference_terminal = reference_terminal,
    exposure_engine = exposure_engine,
    integration_method = integration,
    iv_bolus_c0 = iv_bolus_c0,
    aumc_linear_rule = aumc_linear_rule,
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
    chunk_size = chunk_size_val,
    concentration_unit = units$concentration,
    time_unit = units$time,
    dose_unit = units$dose
  )

  .opnca_warn_leading_area(results)
  results <- .opnca_attach_profile_columns(results, data, ids, id, groups)

  structure(
    list(
      results = results,
      groups = groups,
      call_args = list(
        data = data, id = id, time = time, nominal_time = nominal_time,
        concentration = concentration, dose = dose, route = route,
        infusion_duration = infusion_duration, lloq = lloq,
        blq = blq, missing = missing, excluded = excluded, tau = tau,
        blq_predose = blq_predose, blq_postdose = blq_postdose,
        blq_terminal = blq_terminal, missingness = missingness,
        model = model, imputation = imputation,
        engine = engine, reference_terminal = reference_terminal,
        exposure_engine = exposure_engine,
        integration = integration, aumc_linear_rule = aumc_linear_rule,
        iv_bolus_c0 = iv_bolus_c0,
        metrics = metrics, terminal = terminal,
        route_require_identifiable_systemic_volume =
          route_require_identifiable_systemic_volume,
        max_memory_mb = max_memory_mb,
        chunk_size = chunk_size,
        group_by = group_by,
        units = units
      )
    ),
    class = "opnca_fit"
  )
}

#' @rdname opnca
#' @export
#' @method as.data.frame opnca_fit
as.data.frame.opnca_fit <- function(x, ...) {
  as.data.frame(x$results, stringsAsFactors = FALSE)
}

#' @rdname opnca
#' @param x An `opnca_fit` object.
#' @param ... Passed to `print()`/`as.data.frame()` methods; currently unused.
#' @export
#' @method print opnca_fit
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

#' Diagnostics for an `opnca_fit`
#'
#' Re-issues one batch-level Rust call using the same input the fit was built from,
#' returning the terminal-phase selection diagnostics (points/slope/adjusted-R^2/
#' extrapolated-%) alongside the plain results - generated from already-computed
#' tensor-engine quantities, not a separately re-executed per-subject algorithm.
#'
#' @param x An `opnca_fit`.
#' @return A data frame with one row per result of the fit: the identifying
#'   columns (`profile_id`, `metric`, `estimand`, `value`, `status`, `flags`) and
#'   whichever terminal-selection, likelihood-fit and imputation diagnostic columns
#'   the fit produced, such as `selected_start_index`, `log_likelihood` or
#'   `between_imputation_variance`.
#' @examples
#' theoph <- read.csv(system.file("extdata", "theoph_sample.csv", package = "opnca"))
#' fit <- opnca(theoph, metrics = "lambda_z")
#' diagnostics(fit)
#' @export
diagnostics <- function(x) UseMethod("diagnostics")

#' @rdname diagnostics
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

#' Terminal-suffix candidate frontier for an `opnca_fit`
#'
#' One batch-level Rust call returning every evaluated terminal-suffix candidate for
#' every profile (not just the one selected), sourced from the reference engine's
#' rolling-sufficient-statistics enumeration for display, since the tensor engine has
#' no public per-candidate-frontier type yet (only the final selected result); the
#' `opnca_fit`'s own `results` always come from the tensor engine unless
#' `engine = "reference"` was requested.
#'
#' @param x An `opnca_fit`.
#' @return A data frame with one row per evaluated candidate and the columns
#'   `profile_id`, `start_time` (time of the first point of the suffix), `n`
#'   (number of points), `lambda_z`, `r2` and `adjusted_r2`.
#' @examples
#' theoph <- read.csv(system.file("extdata", "theoph_sample.csv", package = "opnca"))
#' fit <- opnca(theoph, metrics = "lambda_z")
#' terminal_candidates(fit)
#' @export
terminal_candidates <- function(x) UseMethod("terminal_candidates")

#' @rdname terminal_candidates
#' @export
terminal_candidates.opnca_fit <- function(x) {
  a <- x$call_args
  units <- .opnca_check_units(if (is.null(a$units)) opnca_units() else a$units)
  lloq_vec <- if (is.null(a$lloq)) NULL else as.double(a$data[[a$lloq]])
  as.data.frame(rust_terminal_candidates(
    ids = .opnca_profile_ids(a$data, a$id),
    actual_time = as.double(a$data[[a$time]]),
    concentration = as.double(a$data[[a$concentration]]),
    dose = as.double(a$data[[a$dose]]),
    route = as.character(a$data[[a$route]]),
    lloq = lloq_vec,
    reference_terminal = a$reference_terminal,
    terminal_exclude_tmax = a$terminal$exclude_tmax,
    concentration_unit = units$concentration,
    time_unit = units$time,
    dose_unit = units$dose
  ), stringsAsFactors = FALSE)
}

#' Cross-check the tensor and reference engines on one dataset
#'
#' One batch-level Rust call per engine - not an R-side loop over subjects or metrics.
#'
#' @param data A data frame, same shape as [opnca()] expects.
#' @param id,time,concentration,dose Column names in `data`.
#' @param route Required column name holding the administration route, as for
#'   [opnca()] (see the "Route" section there for the accepted values).
#' @param lloq Optional column name holding the lower limit of quantification.
#' @param engines Accepted for symmetry with [benchmark_opnca()] but not used: both
#'   engines are always compared, since there is nothing else to validate against.
#' @param compatibility `"pknca"` (default) or `"sign-first"`.
#' @param units Caller-declared unit labels, created with [opnca_units()]: the
#'   concentration, time and dose labels printed beside results (default `ng/mL`, `h`,
#'   `mg`). Labels only: nothing is converted or rescaled, so supply every value of a
#'   role in one consistent unit. See [opnca_units()] for the rules and for what the
#'   labels do not do.
#' @return A data frame with one row per profile and metric and the columns
#'   `profile_id`, `metric`, `tensor` and `reference` (the two engines' values) and
#'   `agree` (logical: `TRUE` when both values are missing, or when they differ
#'   by at most 1e-6 times the largest of their magnitudes and 1).
#' @examples
#' theoph <- read.csv(system.file("extdata", "theoph_sample.csv", package = "opnca"))
#' comparison <- validate_engines(theoph)
#' all(comparison$agree)
#' @export
validate_engines <- function(data,
                              id = "USUBJID",
                              time = "ACTUAL_TIME",
                              concentration = "CONC",
                              dose = "DOSE",
                              route = "ROUTE",
                              lloq = NULL,
                              engines = c("tensor", "reference"),
                              compatibility = "pknca",
                              units = opnca_units()) {
  units <- .opnca_check_units(units)
  .opnca_check_route(data, route, id, time)
  lloq_vec <- if (is.null(lloq)) NULL else as.double(data[[lloq]])
  as.data.frame(rust_validate_engines(
    ids = as.character(data[[id]]),
    actual_time = as.double(data[[time]]),
    concentration = as.double(data[[concentration]]),
    dose = as.double(data[[dose]]),
    route = as.character(data[[route]]),
    lloq = lloq_vec,
    compatibility = compatibility,
    concentration_unit = units$concentration,
    time_unit = units$time,
    dose_unit = units$dose
  ), stringsAsFactors = FALSE)
}

#' Same-language tensor-vs-reference timing comparison
#'
#' A lightweight, explicit-control wall-clock harness - the same approach as
#' `opnca-cli benchmark` (`crates/opnca-cli/src/commands/benchmark.rs`), not a
#' Criterion replacement; `benches/` remains the source of the rigorous statistical
#' claims in `benches/README.md`.
#'
#' @param engines Character vector: any of `"tensor"`, `"reference"`.
#' @param reference_terminal Character vector: any of `"refit"`, `"rolling"` - only
#'   used when `"reference"` is in `engines`.
#' @param threads Accepted but not used: both engines run on one thread, so any value
#'   has the same effect (as for `opnca-cli benchmark`). A single thread keeps the
#'   comparison between the engines like for like.
#' @param profiles,samples Integer vectors of batch sizes to benchmark.
#' @param iterations Timed iterations per condition (default 10, plus 3 warmup).
#' @param include_pknca Must be `FALSE`. PKNCA is a scientific correctness comparator,
#'   never a speed baseline, because a timing comparison with an R package would mix
#'   the language runtime with the algorithm; passing `TRUE` is an error, not a
#'   silently ignored flag.
#' @return A data frame with one row per condition and batch size and the columns
#'   `condition` (`"tensor"`, `"reference:refit"` or `"reference:rolling"`), `profiles`,
#'   `samples` and `mean_ms` (mean wall-clock time per timed iteration, in
#'   milliseconds).
#' @examples
#' \donttest{
#' benchmark_opnca(profiles = c(16L, 32L), samples = 12L, iterations = 3L)
#' }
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
      "comparator, never a speed baseline (spec section 12.7)",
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
#' @examples
#' point_outlier_rules()
#' point_outlier_rules(dixon_alpha = NULL, grubbs_alpha = NULL)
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
#' @param route Required column name for the administration route (default
#'   `"ROUTE"`); accepted values are listed in the "Route" section of [opnca()].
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
#'   difference-from-zero CI/p-value (default 0.05, giving a 95% two-sided CI) -
#'   independent of `alpha`'s TOST role.
#' @param joint Evaluate joint bivariate (AUC and Cmax) bioequivalence (default `FALSE`).
#'   Not supported with `design_file`.
#' @param bootstrap Run Studentized wild bootstrap-t resampling (default `FALSE`). Not
#'   supported with `design_file`.
#' @param bootstrap_replicates Number of bootstrap iterations (default 1000L).
#' @param bootstrap_seed Random seed for bootstrap (default 20260824).
#' @param sensitivity Compute decision-level sample sensitivity derivatives and leverage
#'   (default `FALSE`). 2x2 designs only; not supported with `design_file`. The
#'   derivatives follow `integration`, and `d_ci_width_d_conc` is the exact derivative of
#'   the ratio-scale CI width.
#' @param lloq,blq,missing,excluded Optional column names holding the lower limit of
#'   quantification and the logical BLQ / missing / excluded state masks, handled by the
#'   BLQ and missingness arguments below exactly as in [opnca()].
#' @param blq_predose,blq_postdose,blq_terminal Deterministic BLQ rules applied before
#'   exposure is computed: one of `"exclude"`, `"zero"`, `"half-lloq"`, or
#'   `"lloq-over-sqrt2"`. Defaults match [opnca()].
#' @param missingness `"exclude-and-bridge"` (default) or `"exclude-no-bridge"`.
#'   `"multiple-imputation"` is a model-assisted estimand available only in [opnca()].
#' @param integration AUC integration rule, shared with [opnca()]:
#'   `"linear-up-log-down"` (default), `"linear"`, or `"log-down"` (see [opnca()]; every
#'   rule selects the same `AUClast` [opnca()] reports). `"cmax"` is unaffected.
#'   Per-profile exposure comes from the same path as [opnca()], so the BE log-contrast
#'   equals the treatment contrast of the per-profile `AUClast` that [opnca()] reports for
#'   the same data and options. Releases before 0.2.4 always used a linear trapezoid for
#'   `auclast`, ignoring this choice (opnca-r issue 13); `integration = "linear"`
#'   reproduces them.
#' @param iv_bolus_c0 IV-bolus profiles with no sample at the dose time:
#'   `"back-extrapolate"` (default) or `"none"`, as in [opnca()]; the per-profile
#'   `auclast` used here includes the back-extrapolated dose-time segment by default.
#'   Releases before 0.2.5 omitted that area.
#' @param engine Execution engine: `"tensor"` (default) or `"reference"`.
#' @param units Caller-declared unit labels, created with [opnca_units()]: the
#'   concentration, time and dose labels printed beside results (default `ng/mL`, `h`,
#'   `mg`). Labels only: nothing is converted or rescaled, so supply every value of a
#'   role in one consistent unit. See [opnca_units()] for the rules and for what the
#'   labels do not do.
#' @return An `opnca_be` object. Use `as.data.frame()` or `print()` to inspect.
#'   Its `excluded_profiles` element lists the profiles (subject by period) whose every
#'   observation is excluded: they are left out of the analysis. An excluded row never
#'   defines a profile's period, treatment or sequence, and a subject left without a
#'   required period is refused by the design check, not reassigned or imputed.
#' @examples
#' be <- read.csv(system.file("extdata", "be_2x2_sample.csv", package = "opnca"))
#' result <- opnca_bioequivalence(be, design = "2x2", metrics = c("auclast", "cmax"))
#' as.data.frame(result)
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
                                 lloq = NULL,
                                 blq = NULL,
                                 missing = NULL,
                                 excluded = NULL,
                                 blq_predose = "zero",
                                 blq_postdose = "exclude",
                                 blq_terminal = "exclude",
                                 missingness = c("exclude-and-bridge", "exclude-no-bridge"),
                                 integration = c("linear-up-log-down", "linear", "log-down"),
                                 iv_bolus_c0 = c("back-extrapolate", "none"),
                                 engine = c("tensor", "reference"),
                                 units = opnca_units()) {
  units <- .opnca_check_units(units)
  design <- match.arg(design)
  engine <- match.arg(engine)
  missingness <- match.arg(missingness)
  integration <- match.arg(integration)
  iv_bolus_c0 <- match.arg(iv_bolus_c0)
  optional <- .opnca_optional_columns(data, lloq = lloq, blq = blq, missing = missing, excluded = excluded)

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

  .opnca_check_route(data, route, id, time, excluded)
  raw_res <- rust_bioequivalence(
    ids = ids_vec,
    actual_time = as.double(data[[time]]),
    concentration = as.double(data[[concentration]]),
    dose = as.double(data[[dose]]),
    route = as.character(data[[route]]),
    lloq = optional$lloq,
    blq = optional$blq,
    missing = optional$missing,
    excluded = optional$excluded,
    blq_predose = blq_predose,
    blq_postdose = blq_postdose,
    blq_terminal = blq_terminal,
    missingness = missingness,
    integration_method = integration,
    iv_bolus_c0 = iv_bolus_c0,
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
    engine = engine,
    concentration_unit = units$concentration,
    time_unit = units$time,
    dose_unit = units$dose
  )

  structure(
    list(
      summaries = as.data.frame(raw_res$summaries, stringsAsFactors = FALSE),
      joint = if (length(raw_res$joint_summary) > 0) as.list(raw_res$joint_summary) else NULL,
      bootstrap = if (length(raw_res$bootstrap_summary) > 0) as.data.frame(raw_res$bootstrap_summary, stringsAsFactors = FALSE) else NULL,
      sensitivity = if (length(raw_res$sensitivity_report) > 0) as.data.frame(raw_res$sensitivity_report, stringsAsFactors = FALSE) else NULL,
      excluded_profiles = as.character(raw_res$excluded_profiles),
      call_args = list(
        design = design, design_file = design_file, engine = engine, metrics = metrics,
        alpha = alpha, lower_limit = lower_limit, upper_limit = upper_limit, rba_alpha = rba_alpha,
        integration = integration, missingness = missingness, units = units
      )
    ),
    class = "opnca_be"
  )
}

#' @rdname opnca_bioequivalence
#' @export
#' @method as.data.frame opnca_be
as.data.frame.opnca_be <- function(x, ...) {
  x$summaries
}

#' @rdname opnca_bioequivalence
#' @param x An `opnca_be` object.
#' @param ... Passed to `print()`/`as.data.frame()` methods; currently unused.
#' @export
#' @method print opnca_be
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
#' trajectory-level regularized Mahalanobis distance, scalar metric outliers,
#' Leave-One-Timepoint-Out (LOTO) leverage, and design-independent cohort bias
#' sensitivity (how much each observation moves the reported cohort geometric or
#' arithmetic mean, requiring no crossover design or treatment contrast).
#'
#' @param data A data frame of pharmacokinetic observations.
#' @param id Profile ID column name (default `"USUBJID"`).
#' @param time Actual sampling time column name (default `"ACTUAL_TIME"`).
#' @param concentration Drug concentration column name (default `"CONC"`).
#' @param dose Administered dose column name (default `"DOSE"`).
#' @param route Required column name for the administration route (default
#'   `"ROUTE"`); accepted values are listed in the "Route" section of [opnca()].
#' @param lloq_col Optional lower limit of quantification column name.
#' @param blq_col Optional below-limit-of-quantification logical column name.
#' @param missing_col Optional missing-observation logical column name.
#' @param excluded_col Optional analytical-exclusion logical column name. Excluded
#'   observations are left out of the screening statistics and of the exposures derived
#'   from the remaining points (an interior exclusion is bridged, as in [opnca()]).
#' @param group_by Compare within groups (default `NULL`: every profile is compared with
#'   every other, as before). A character vector of columns of `data` (for example
#'   `"DOSE"`, or `c("COHORT", "ARM")` for the cohort-by-arm cells; names relabel a
#'   column, as in [opnca()]). The cohort-relative checks (Tier 1 point fences, Tier 2
#'   trajectory shape, Tier 3 parameter fences and the cohort bias sensitivity) are then
#'   fitted separately within each group, using the same actual sampling times and
#'   observation masks. Each value must be constant within a profile (an error names the
#'   profile otherwise); `NA` is its own group; the profile identity in every result is
#'   unchanged. A group with fewer than 3 profiles is reported as not screened for
#'   trajectory shape (2 for the cohort bias), never pooled into another group. The
#'   within-profile `max_curvature` rule and the leave-one-timepoint-out sensitivity are
#'   not changed by grouping, and `max_curvature` is a raw-scale threshold that is
#'   dose/scale sensitive: prefer `scale = "log"` for dose-ranging data or set it to
#'   `NULL`. With `group_by`, the rows of the tier tables gain `stratum` and
#'   `stratum_n_profiles` (and `stratum_status` for the trajectory and bias tables), and
#'   the result has `strata` (each group and its profile count) and `strata_status` (one
#'   row per tier, metric and group: whether it was fitted, with its cutoff or mean).
#' @param integration AUC integration rule for every AUC-based quantity (the screened
#'   `auclast` values, LOTO swings and impacts, and derivatives), shared with [opnca()]:
#'   `"linear-up-log-down"` (default), `"linear"`, or `"log-down"`. Releases before
#'   0.2.4 always used a linear trapezoid here.
#' @param iv_bolus_c0 IV-bolus profiles with no sample at the dose time:
#'   `"back-extrapolate"` (default) or `"none"`, as in [opnca()]; applies to every
#'   `auclast`-based quantity screened here.
#' @param blq_predose,blq_postdose,blq_terminal Deterministic BLQ rules applied before
#'   exposure is computed (Tier 1/2 point rules still screen the raw observations): one
#'   of `"exclude"`, `"zero"`, `"half-lloq"`, or `"lloq-over-sqrt2"`. Defaults match [opnca()].
#' @param missingness `"exclude-and-bridge"` (default) or `"exclude-no-bridge"`.
#' @param scale Scale for Tier 1/2/3 screening statistics: `"identity"` (default) or
#'   `"log"`. Under `"log"`, a non-positive (true zero or BLQ) point is excluded from
#'   that run's fence-fitting rather than logged, and never flagged.
#' @param rules An [point_outlier_rules()] object configuring statistical thresholds.
#' @param trajectory_quantile Quantile threshold for trajectory Mahalanobis outlier detection (default 0.90).
#' @param metrics Character vector of scalar metrics to screen (default
#'   `c("auclast", "cmax")`); `"auclast"`, `"cmax"`, `"clast"` and `"tmax"` are supported
#'   (`"aucinf_obs"` and `"lambda_z"` are rejected). Sensitivity and bias sensitivity cover
#'   `"auclast"`, `"cmax"` and `"tmax"`.
#' @param run_observation Run Tier 1 observation-level point-rule screening (default `TRUE`).
#' @param run_trajectory Run Tier 2 trajectory-level Mahalanobis screening (default `TRUE`).
#'   Requires at least 3 profiles; set `FALSE` to screen a smaller cohort with only the
#'   other tiers.
#' @param run_metric Run Tier 3 scalar metric-outlier screening (default `TRUE`).
#' @param loto_sensitivity Compute Leave-One-Timepoint-Out (LOTO) sensitivity and derivatives (default `TRUE`).
#' @param bias_sensitivity Compute design-independent cohort geometric/arithmetic mean
#'   bias-sensitivity per metric (default `TRUE`). Unlike
#'   [opnca_bioequivalence()]'s GMR decision sensitivity, this requires no crossover
#'   design and works on any batch, including a single-arm cohort.
#' @param engine Execution engine: `"tensor"` (default) or `"reference"`.
#' @param units Caller-declared unit labels, created with [opnca_units()]: the
#'   concentration, time and dose labels printed beside results (default `ng/mL`, `h`,
#'   `mg`). Labels only: nothing is converted or rescaled, so supply every value of a
#'   role in one consistent unit. See [opnca_units()] for the rules and for what the
#'   labels do not do.
#' @return An `opnca_outliers` object. Use `as.data.frame()` or `print()` to inspect.
#' @examples
#' cohort <- read.csv(system.file("extdata", "cohort_sample.csv", package = "opnca"))
#' outliers <- screen_outliers(cohort, metrics = c("auclast", "cmax"))
#' outliers
#' @export
screen_outliers <- function(data,
                            id = "USUBJID",
                            time = "ACTUAL_TIME",
                            concentration = "CONC",
                            dose = "DOSE",
                            route = "ROUTE",
                            lloq_col = NULL,
                            blq_col = NULL,
                            missing_col = NULL,
                            excluded_col = NULL,
                            group_by = NULL,
                            integration = c("linear-up-log-down", "linear", "log-down"),
                            iv_bolus_c0 = c("back-extrapolate", "none"),
                            blq_predose = "zero",
                            blq_postdose = "exclude",
                            blq_terminal = "exclude",
                            missingness = c("exclude-and-bridge", "exclude-no-bridge"),
                            scale = c("identity", "log"),
                            rules = point_outlier_rules(),
                            trajectory_quantile = 0.90,
                            metrics = c("auclast", "cmax"),
                            run_observation = TRUE,
                            run_trajectory = TRUE,
                            run_metric = TRUE,
                            loto_sensitivity = TRUE,
                            bias_sensitivity = TRUE,
                            engine = c("tensor", "reference"),
                            units = opnca_units()) {
  units <- .opnca_check_units(units)
  engine <- match.arg(engine)
  scale <- match.arg(scale)
  integration <- match.arg(integration)
  iv_bolus_c0 <- match.arg(iv_bolus_c0)
  missingness <- match.arg(missingness)
  if (!inherits(rules, "opnca_outlier_rules")) {
    stop("rules must be constructed with point_outlier_rules()", call. = FALSE)
  }

  .opnca_check_route(data, route, id, time, excluded_col)
  spec <- .opnca_group_spec(group_by, data)
  raw_res <- rust_screen_outliers(
    ids = as.character(data[[id]]),
    actual_time = as.double(data[[time]]),
    concentration = as.double(data[[concentration]]),
    dose = as.double(data[[dose]]),
    route = as.character(data[[route]]),
    lloq = if (is.null(lloq_col)) NULL else as.double(data[[lloq_col]]),
    blq = if (is.null(blq_col)) NULL else as.logical(data[[blq_col]]),
    missing = if (is.null(missing_col)) NULL else as.logical(data[[missing_col]]),
    excluded = if (is.null(excluded_col)) NULL else as.logical(data[[excluded_col]]),
    integration_method = integration,
    iv_bolus_c0 = iv_bolus_c0,
    blq_predose = blq_predose,
    blq_postdose = blq_postdose,
    blq_terminal = blq_terminal,
    missingness = missingness,
    scale = scale,
    zscore_threshold = rules$zscore,
    mad_threshold = rules$mad,
    iqr_multiplier = rules$iqr,
    dixon_alpha = rules$dixon_alpha,
    grubbs_alpha = rules$grubbs_alpha,
    max_curvature = rules$max_curvature,
    trajectory_quantile = as.double(trajectory_quantile),
    metrics = metrics,
    run_observation = isTRUE(run_observation),
    run_trajectory = isTRUE(run_trajectory),
    run_metric = isTRUE(run_metric),
    loto_sensitivity = isTRUE(loto_sensitivity),
    bias_sensitivity = isTRUE(bias_sensitivity),
    engine = engine,
    concentration_unit = units$concentration,
    time_unit = units$time,
    dose_unit = units$dose,
    group_columns = if (is.null(spec)) character(0) else spec$labels,
    group_values = if (is.null(spec)) list() else lapply(spec$columns, function(col) .opnca_group_text(data[[col]]))
  )

  for (note in raw_res$notes) {
    message(note)
  }
  out <- list(
    observation_outliers = as.data.frame(raw_res$observation_outliers, stringsAsFactors = FALSE),
    trajectory_outliers = as.data.frame(raw_res$trajectory_outliers, stringsAsFactors = FALSE),
    metric_outliers = as.data.frame(raw_res$metric_outliers, stringsAsFactors = FALSE),
    sensitivity_leverage = if (length(raw_res$sensitivity_leverage) > 0) as.data.frame(raw_res$sensitivity_leverage, stringsAsFactors = FALSE) else NULL,
    bias_sensitivity = if (length(raw_res$bias_sensitivity) > 0) as.data.frame(raw_res$bias_sensitivity, stringsAsFactors = FALSE) else NULL
  )
  call_args <- list(
    engine = engine, scale = scale, trajectory_quantile = trajectory_quantile, metrics = metrics,
    integration = integration, missingness = missingness, units = units
  )
  if (!is.null(spec)) {
    # Grouped runs only, so an ungrouped result keeps exactly its previous structure.
    out$strata <- as.data.frame(raw_res$strata, stringsAsFactors = FALSE)
    out$strata_status <- as.data.frame(raw_res$strata_status, stringsAsFactors = FALSE)
    call_args$group_by <- spec$labels
  }
  out$call_args <- call_args
  structure(out, class = "opnca_outliers")
}

#' @rdname screen_outliers
#' @export
#' @method as.data.frame opnca_outliers
as.data.frame.opnca_outliers <- function(x, ...) {
  if (nrow(x$observation_outliers) > 0) {
    x$observation_outliers
  } else {
    x$metric_outliers
  }
}

#' @rdname screen_outliers
#' @param x An `opnca_outliers` object.
#' @param ... Passed to `print()`/`as.data.frame()` methods; currently unused.
#' @export
#' @method print opnca_outliers
print.opnca_outliers <- function(x, ...) {
  n_obs_trg <- nrow(x$observation_outliers)
  n_traj_flg <- sum(x$trajectory_outliers$flagged_trajectory, na.rm = TRUE)
  n_metric_flg <- nrow(x$metric_outliers)

  cat(sprintf(
    "<opnca_outliers> engine=%s | Observation Triggers=%d | Trajectory Outliers=%d | Metric Outliers=%d\n",
    x$call_args$engine, n_obs_trg, n_traj_flg, n_metric_flg
  ))
  if (!is.null(x$strata)) {
    # "Observation Triggers" counts rule hits (one row per rule per point); say how many
    # distinct points that is, and which groups the comparison was made within.
    n_points <- if (n_obs_trg > 0) {
      nrow(unique(x$observation_outliers[c("profile_id", "actual_time")]))
    } else {
      0L
    }
    cat(sprintf(
      "Compared within %s: %s | distinct flagged points=%d (from %d rule triggers)\n",
      paste(x$call_args$group_by, collapse = " x "),
      paste(sprintf("%s (n=%d)", x$strata$stratum, x$strata$n_profiles), collapse = ", "),
      n_points, n_obs_trg
    ))
    skipped <- x$strata_status[x$strata_status$status != "computed", , drop = FALSE]
    if (nrow(skipped) > 0) {
      cat("Not screened (never pooled into another group):\n")
      print(unique(skipped[c("tier", "metric", "stratum", "n_profiles", "status")]), row.names = FALSE)
    }
  }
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
#' @param route Required column name for the administration route (default
#'   `"ROUTE"`); accepted values are listed in the "Route" section of [opnca()].
#' @param infusion_duration Optional infusion duration column name.
#' @param lloq Optional Lower Limit of Quantification column name.
#' @param blq Optional Below Limit of Quantification boolean column name.
#' @param missing Optional missing observation boolean column name.
#' @param excluded Optional excluded observation boolean column name. Excluded
#'   observations are not used in the reconstruction, and the `observed_value` of the
#'   exposures is computed from the remaining points (an interior exclusion is bridged).
#' @param base_smoothing_penalty Base Riemannian curvature smoothness penalty lambda_0 (default 16.0).
#' @param cohort_feature_relaxation Relaxation factor alpha_relax near cohort features (default 0.85).
#' @param correlation_length_scale Spatial correlation length rho for Matern-5/2 covariance (default 0.20).
#' @param prior_smoothing_scale Prior variance scale for continuous geodesic smoothing (default 0.10).
#' @param mcmc_step_size Step size scale for functional MCMC proposals (default 0.12).
#' @param mcmc_draws Number of MCMC posterior shape draws (default 20).
#' @param assay_cv Expected analytical assay CV (default 0.10).
#' @param spike_z_threshold Outlier z-score threshold for isolated spike rejection (default 3.5).
#' @param cohort_evidence_threshold Evidence threshold for confirming secondary features (default 0.20).
#' @param blq_penalty_weight Weight applied to one-sided Tobit barrier penalty (default 1.0).
#' @param dense_points Number of evaluation points per profile for continuous curves (default 100).
#' @param units Caller-declared unit labels, created with [opnca_units()]: the
#'   concentration, time and dose labels printed beside results (default `ng/mL`, `h`,
#'   `mg`). Labels only: nothing is converted or rescaled, so supply every value of a
#'   role in one consistent unit. See [opnca_units()] for the rules and for what the
#'   labels do not do.
#' @return An `opnca_morphometry` object containing:
#'   \item{exposures}{A data frame of observed vs reconstructed NCA parameters with 90% credible intervals.}
#'   \item{curves}{A data frame of dense continuous trajectories with 90% uncertainty ribbons.}
#'   \item{attributions}{A data frame of geometric feature detections, transit lags, and spike rejections.}
#' @examples
#' \donttest{
#' cohort <- read.csv(system.file("extdata", "cohort_sample.csv", package = "opnca"))
#' morph <- opnca_morphometry(cohort, mcmc_draws = 20L, dense_points = 50L)
#' morph
#' }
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
                              dense_points = 100L,
                              units = opnca_units()) {
  units <- .opnca_check_units(units)
  .opnca_check_route(data, route, id, time, excluded)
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
    dense_points = as.integer(dense_points),
    concentration_unit = units$concentration,
    time_unit = units$time,
    dose_unit = units$dose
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
        assay_cv = assay_cv,
        units = units
      )
    ),
    class = "opnca_morphometry"
  )
}

#' @rdname opnca_morphometry
#' @export
#' @method as.data.frame opnca_morphometry
as.data.frame.opnca_morphometry <- function(x, ...) {
  x$exposures
}

#' @rdname opnca_morphometry
#' @param x An `opnca_morphometry` object.
#' @param ... Passed to `print()`/`as.data.frame()` methods; currently unused.
#' @export
#' @method print opnca_morphometry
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

#' Concentration-QTc (C-QT) Modeling
#'
#' Fits the regulatory-standard Garnett et al. (2018) white-paper linear
#' mixed-effects concentration-QTc model (random intercept, optional random
#' slope, optional categorical nominal-time covariate), evaluates the ICH E14
#' decision at therapeutic and optional supratherapeutic Cmax, and (by default)
#' runs linearity/hysteresis/baseline-rate-correction diagnostics.
#'
#' `mode = "observations"` (default) expects one row per concentration/QTc
#' observation with a pre-computed `delta_qtc` (baseline-adjusted change from
#' baseline, or placebo-corrected double-delta). `mode = "placebo_pair"` instead
#' expects separate active and placebo columns, time-matched and subtracted
#' before fitting. `mode = "joint"` fits the alternative pooled active+placebo
#' model with an explicit `treatment_active` fixed effect (the non-concentration
#' -mediated "placebo-shift" test) instead of pairwise subtraction; the two are
#' not numerically equivalent in general. See
#' `docs/guide/15_regulatory_research_modules.md` for the full comparison and
#' `opnca cqt --mode raw-qt` / `--mode assay-sensitivity` (CLI-only for now) for
#' rate-correction-method sensitivity and positive-control assay sensitivity.
#'
#' @param data A data frame of concentration-QTc observations.
#' @param subject Subject identifier column name (default `"SUBJECT_ID"`).
#' @param concentration Plasma concentration column name (default `"CONCENTRATION"`).
#' @param delta_qtc Baseline-adjusted (or placebo-corrected) delta-QTc column
#'   name in ms, used by `mode = "observations"`/`"joint"` (default `"DELTA_QTC"`).
#' @param time Optional nominal/actual sampling time column name in hours
#'   (default `"TIME"`); required when `categorical_time = TRUE`.
#' @param treatment_active Logical treatment-arm column name, used by
#'   `mode = "joint"` (default `"TREATMENT_ACTIVE"`).
#' @param active_delta_qtc,placebo_delta_qtc Paired active/placebo delta-QTc
#'   column names, used by `mode = "placebo_pair"` (defaults
#'   `"ACTIVE_DELTA_QTC"`/`"PLACEBO_DELTA_QTC"`).
#' @param mode `"observations"` (default), `"placebo_pair"`, or `"joint"`.
#' @param alpha Significance level for confidence intervals (default 0.05,
#'   giving a 90% two-sided CI / 95% one-sided upper bound).
#' @param target_threshold_ms Regulatory threshold of clinical concern, ms
#'   (default 10.0 per ICH E14).
#' @param random_slope Fit a random-intercept-and-slope model via EM instead of
#'   the base random-intercept-only model (default `FALSE`). Not supported in
#'   combination with `categorical_time = TRUE`.
#' @param categorical_time Add categorical nominal-time dummy fixed effects
#'   (default `FALSE`); the 2018 IQ-CSRC white paper's recommended way to absorb
#'   diurnal QTc rhythm without biasing the concentration slope.
#' @param time_bin_tolerance_hours Maximum time gap (hours) for two
#'   observations to be treated as the same nominal timepoint (default 0.5).
#' @param therapeutic_cmax Therapeutic geometric-mean Cmax to evaluate the
#'   fitted model at.
#' @param supratherapeutic_cmax Optional supratherapeutic Cmax.
#' @param delta_delta_cmax Evaluate placebo-corrected delta-delta-QTc(C) =
#'   slope * C instead of the plain fitted line (default `FALSE`).
#' @param include_intercept When `delta_delta_cmax = TRUE`, include the
#'   intercept in the prediction (default `FALSE`; `TRUE` is for pre-computed
#'   delta-delta-QTc data or an active-vs-placebo baseline test).
#' @param diagnostics Run linearity/hysteresis/baseline-correction diagnostics
#'   (default `TRUE`; ignored for `mode = "joint"`, whose pooled design is not
#'   representable as plain per-observation diagnostics).
#' @param baseline_qt_ms,baseline_rr_ms Optional baseline QT/RR (or already
#'   rate-corrected QTc/RR) numeric vectors for the baseline-rate-correction
#'   adequacy diagnostic.
#' @return An `opnca_cqt` object: a named list with the fitted model
#'   (`intercept`, `slope`, `sigma_between`, `sigma_residual`,
#'   `fixed_effects` data frame, ...), the therapeutic/supratherapeutic
#'   `CqtPrediction` fields (including `ich_e14_negative`), and diagnostics
#'   fields when requested.
#' @examples
#' cqt_data <- read.csv(system.file("extdata", "cqt_sample.csv", package = "opnca"))
#' cqt_fit <- opnca_cqt(cqt_data, therapeutic_cmax = 50, supratherapeutic_cmax = 70)
#' cqt_fit
#' @export
opnca_cqt <- function(data,
                       subject = "SUBJECT_ID",
                       concentration = "CONCENTRATION",
                       delta_qtc = "DELTA_QTC",
                       time = "TIME",
                       treatment_active = "TREATMENT_ACTIVE",
                       active_delta_qtc = "ACTIVE_DELTA_QTC",
                       placebo_delta_qtc = "PLACEBO_DELTA_QTC",
                       mode = c("observations", "placebo_pair", "joint"),
                       alpha = 0.05,
                       target_threshold_ms = 10.0,
                       random_slope = FALSE,
                       categorical_time = FALSE,
                       time_bin_tolerance_hours = 0.5,
                       therapeutic_cmax,
                       supratherapeutic_cmax = NULL,
                       delta_delta_cmax = FALSE,
                       include_intercept = FALSE,
                       diagnostics = TRUE,
                       baseline_qt_ms = NULL,
                       baseline_rr_ms = NULL) {
  mode <- match.arg(mode)

  time_vec <- if (!is.null(time) && time %in% names(data)) as.double(data[[time]]) else NULL

  raw_res <- rust_cqt(
    mode = mode,
    subject_ids = as.character(data[[subject]]),
    concentration = as.double(data[[concentration]]),
    delta_qtc = if (mode %in% c("observations", "joint") && delta_qtc %in% names(data)) as.double(data[[delta_qtc]]) else NULL,
    time = time_vec,
    treatment_active = if (mode == "joint") as.logical(data[[treatment_active]]) else NULL,
    active_delta_qtc = if (mode == "placebo_pair") as.double(data[[active_delta_qtc]]) else NULL,
    placebo_delta_qtc = if (mode == "placebo_pair") as.double(data[[placebo_delta_qtc]]) else NULL,
    alpha = as.double(alpha),
    target_threshold_ms = as.double(target_threshold_ms),
    random_slope = isTRUE(random_slope),
    categorical_time = isTRUE(categorical_time),
    time_bin_tolerance_hours = as.double(time_bin_tolerance_hours),
    therapeutic_cmax = as.double(therapeutic_cmax),
    supratherapeutic_cmax = if (is.null(supratherapeutic_cmax)) NULL else as.double(supratherapeutic_cmax),
    delta_delta_cmax = isTRUE(delta_delta_cmax),
    include_intercept = isTRUE(include_intercept),
    diagnostics = isTRUE(diagnostics),
    baseline_qt_ms = if (is.null(baseline_qt_ms)) NULL else as.double(baseline_qt_ms),
    baseline_rr_ms = if (is.null(baseline_rr_ms)) NULL else as.double(baseline_rr_ms)
  )
  raw_res$fixed_effects <- as.data.frame(raw_res$fixed_effects, stringsAsFactors = FALSE)

  structure(
    c(raw_res, list(call_args = list(mode = mode, alpha = alpha, target_threshold_ms = target_threshold_ms))),
    class = "opnca_cqt"
  )
}

#' @rdname opnca_cqt
#' @param x An `opnca_cqt` object.
#' @param ... Passed to `print()`/`as.data.frame()` methods; currently unused.
#' @export
#' @method print opnca_cqt
print.opnca_cqt <- function(x, ...) {
  cat(sprintf(
    "<opnca_cqt> mode=%s n=%d (%d subjects)\n",
    x$call_args$mode, x$n_observations, x$n_subjects
  ))
  cat(sprintf(
    "  slope = %.4f ms/unit (SE %.4f), p = %.4e\n",
    x$slope, x$se_slope, x$p_value_slope
  ))
  cat(sprintf(
    "  At Cmax=%.4f: predicted %.4f ms, 90%% CI [%.4f, %.4f], ICH E14 negative: %s\n",
    x$therapeutic_concentration, x$therapeutic_predicted_delta_qtc,
    x$therapeutic_ci_lower, x$therapeutic_ci_upper,
    if (isTRUE(x$therapeutic_ich_e14_negative)) "YES" else "NO"
  ))
  if (!is.null(x$supratherapeutic_concentration)) {
    cat(sprintf(
      "  At Cmax=%.4f: predicted %.4f ms, 90%% CI [%.4f, %.4f], ICH E14 negative: %s\n",
      x$supratherapeutic_concentration, x$supratherapeutic_predicted_delta_qtc,
      x$supratherapeutic_ci_lower, x$supratherapeutic_ci_upper,
      if (isTRUE(x$supratherapeutic_ich_e14_negative)) "YES" else "NO"
    ))
  }
  invisible(x)
}

#' Dose Proportionality Analysis
#'
#' Fits the Gough/Smith/Hummel power model `ln(Y) = alpha + beta * ln(Dose)`,
#' evaluates both the strict (dose-ratio-dependent) and liberal (Hummel et al.
#' 2009 exploratory Phase 1, fixed 0.5-2.0) acceptance-region decisions, local
#' elasticity / non-proportionality-onset curvature diagnostics with a
#' dose-normalized-exposure ANOVA, and a pure-error lack-of-fit test on the
#' power model's log-log linearity assumption.
#'
#' @param data A data frame with one row per subject x dose observation.
#' @param subject Subject identifier column name (default `"SUBJECT_ID"`).
#' @param dose Administered dose column name (default `"DOSE"`).
#' @param metric_value Exposure metric column name (default `"METRIC_VALUE"`) --
#'   whatever metric was chosen (Cmax, AUClast, AUCinf); the underlying model is
#'   metric-agnostic.
#' @param lower_limit,upper_limit Strict (default Hummel dose-ratio-dependent)
#'   equivalence bounds (defaults 0.80/1.25).
#' @param alpha Significance level for the strict decision's confidence
#'   interval (default 0.05, giving a 90% CI).
#' @param liberal_lower_limit,liberal_upper_limit Liberal (Hummel et al. 2009
#'   exploratory Phase 1) fixed acceptance bounds (defaults 0.5/2.0).
#' @param min_dose,max_dose Dose span the regulatory decision is evaluated over
#'   (default: observed min/max).
#' @param curvature_tolerance Local-elasticity "is this segment proportional"
#'   tolerance, `|beta_k - 1.0|` (default 0.08).
#' @param lack_of_fit_alpha Lack-of-fit F-test significance level, independent
#'   of `alpha`'s TOST-style role (default 0.05).
#' @return An `opnca_dose_proportionality` object: a named list with the power
#'   model fit (`beta_slope`, `ci_beta_lower`/`ci_beta_upper`, ...), the strict
#'   and liberal PASS/FAIL decisions (`strict_is_dose_proportional`,
#'   `liberal_is_dose_proportional`, `gmr_at_dose_ratio`, ...), the lack-of-fit
#'   test, and `cohorts`/`elasticity_segments` data frames.
#' @examples
#' dp_data <- read.csv(system.file("extdata", "dose_proportionality_sample.csv", package = "opnca"))
#' dp_fit <- opnca_dose_proportionality(dp_data)
#' dp_fit
#' @export
opnca_dose_proportionality <- function(data,
                                        subject = "SUBJECT_ID",
                                        dose = "DOSE",
                                        metric_value = "METRIC_VALUE",
                                        lower_limit = 0.80,
                                        upper_limit = 1.25,
                                        alpha = 0.05,
                                        liberal_lower_limit = 0.5,
                                        liberal_upper_limit = 2.0,
                                        min_dose = NULL,
                                        max_dose = NULL,
                                        curvature_tolerance = 0.08,
                                        lack_of_fit_alpha = 0.05) {
  raw_res <- rust_dose_proportionality(
    subject_ids = as.character(data[[subject]]),
    dose = as.double(data[[dose]]),
    metric_value = as.double(data[[metric_value]]),
    lower_limit = as.double(lower_limit),
    upper_limit = as.double(upper_limit),
    alpha = as.double(alpha),
    liberal_lower_limit = as.double(liberal_lower_limit),
    liberal_upper_limit = as.double(liberal_upper_limit),
    min_dose = if (is.null(min_dose)) NULL else as.double(min_dose),
    max_dose = if (is.null(max_dose)) NULL else as.double(max_dose),
    curvature_tolerance = as.double(curvature_tolerance),
    lack_of_fit_alpha = as.double(lack_of_fit_alpha)
  )
  raw_res$cohorts <- as.data.frame(raw_res$cohorts, stringsAsFactors = FALSE)
  raw_res$elasticity_segments <- as.data.frame(raw_res$elasticity_segments, stringsAsFactors = FALSE)

  structure(raw_res, class = "opnca_dose_proportionality")
}

#' @rdname opnca_dose_proportionality
#' @param x An `opnca_dose_proportionality` object.
#' @param ... Passed to `print()`/`as.data.frame()` methods; currently unused.
#' @export
#' @method print opnca_dose_proportionality
print.opnca_dose_proportionality <- function(x, ...) {
  cat(sprintf(
    "<opnca_dose_proportionality> n=%d (%d subjects)\n",
    x$n_observations, x$n_subjects
  ))
  cat(sprintf(
    "  beta = %.4f (SE %.4f), 90%% CI [%.4f, %.4f], p(beta=1) = %.4e\n",
    x$beta_slope, x$se_beta, x$ci_beta_lower, x$ci_beta_upper, x$p_value_slope_one
  ))
  cat(sprintf(
    "  Strict (Hummel): %s (%s)   Liberal (0.5-2.0): %s (%s)\n",
    if (isTRUE(x$strict_is_dose_proportional)) "PASS" else "FAIL", x$strict_classification,
    if (isTRUE(x$liberal_is_dose_proportional)) "PASS" else "FAIL", x$liberal_classification
  ))
  if (!is.na(x$lack_of_fit_f_statistic)) {
    cat(sprintf(
      "  Lack-of-fit: F = %.4f, p = %.4e, adequate_fit = %s\n",
      x$lack_of_fit_f_statistic, x$lack_of_fit_p_value,
      if (isTRUE(x$lack_of_fit_adequate_fit)) "TRUE" else "FALSE"
    ))
  }
  invisible(x)
}

#' Metabolite-to-Parent Ratio, MIST Screening, Kinetics, and Unbound Exposure
#'
#' Surfaces the full `opnca-ml` metabolite/unbound module: molecular-weight
#' adjusted metabolite-to-parent exposure ratios (MPR) and apparent formation
#' clearance (`mode = "ratio"`, with an ICH M3(R2)/FDA-MIST disproportionate
#' -metabolite screen folded in), flip-flop / rate-limiting kinetics diagnosis
#' from parent and metabolite terminal rate constants (`mode = "kinetics"`),
#' linear (constant `fu`) unbound exposure with `fu`-measurement-uncertainty
#' propagation (`mode = "unbound_linear"`), and saturable (Langmuir 1-site)
#' time-resolved unbound exposure from a concentration-time profile
#' (`mode = "unbound_saturable"`).
#'
#' @param data A data frame; required columns depend on `mode` (see the
#'   per-argument descriptions below and
#'   `docs/guide/15_regulatory_research_modules.md`).
#' @param subject Subject identifier column name (default `"SUBJECT_ID"`).
#' @param mode `"ratio"` (default), `"kinetics"`, `"unbound_linear"`, or
#'   `"unbound_saturable"`.
#' @param parent_auc,metabolite_auc,parent_cmax,metabolite_cmax,parent_mw,metabolite_mw,parent_dose
#'   Column names for `mode = "ratio"` (defaults `"PARENT_AUC"`,
#'   `"METABOLITE_AUC"`, `"PARENT_CMAX"`, `"METABOLITE_CMAX"`, `"PARENT_MW"`,
#'   `"METABOLITE_MW"`, `"PARENT_DOSE"`; `parent_dose` is optional, and omitting it or
#'   leaving the column absent skips apparent-formation-clearance estimation).
#' @param mist Also run the ICH M3(R2)/FDA-MIST >10%-of-total-exposure
#'   disproportionate-metabolite screen, per subject and on cohort mean exposure
#'   (default `TRUE`).
#' @param mist_threshold MIST threshold fraction (default 0.10).
#' @param auc_basis `"steady_state_tau"` (default, the regulatory-defined
#'   basis), `"last"`, or `"inf"`.
#' @param lambda_z_parent,lambda_z_metabolite Column names for `mode =
#'   "kinetics"` (defaults `"LAMBDA_Z_PARENT"`/`"LAMBDA_Z_METABOLITE"`).
#' @param flip_flop_rel_tol Relative rate-constant difference tolerance below
#'   which kinetics are classified formation-rate-limited ("flip-flop")
#'   (default 0.10).
#' @param total_auc,total_cmax,fu,fu_cv_percent,fu_n_replicates,dose,vss Column
#'   names for `mode = "unbound_linear"` (defaults `"TOTAL_AUC"`,
#'   `"TOTAL_CMAX"`, `"FU"`, `"FU_CV_PERCENT"`, `"FU_N_REPLICATES"`, `"DOSE"`,
#'   `"VSS"`; `fu_cv_percent`/`fu_n_replicates` are optional; when both are
#'   present, the unbound-AUC/Cmax 90% CI from `fu` measurement uncertainty is
#'   also returned).
#' @param time,total_concentration Column names for `mode =
#'   "unbound_saturable"` (defaults `"TIME"`/`"TOTAL_CONCENTRATION"`), one
#'   concentration-time profile per `subject` value.
#' @param kd,bmax Langmuir 1-site binding parameters (dissociation constant,
#'   binding capacity), required for `mode = "unbound_saturable"`.
#' @param kd_cv_percent,bmax_cv_percent Optional Kd/Bmax measurement-precision
#'   coefficients of variation; when both are given, a delta-method 90% CI for
#'   saturable unbound AUC is also returned.
#' @param alpha Significance level for confidence intervals (default 0.05,
#'   giving 90% CIs).
#' @return An `opnca_metabolite` object: a named list (or, for
#'   `mode = "kinetics"`/`"unbound_linear"`/`"unbound_saturable"`, one with
#'   per-subject vector fields suitable for `as.data.frame()`) with fields
#'   documented above and in the guide chapter. Regulatory-relevant fields
#'   (`is_disproportionate`, `classification`, ICH E14/MIST decisions) are
#'   always included, never silently dropped.
#' @examples
#' met_data <- read.csv(system.file("extdata", "metabolite_pairs_sample.csv", package = "opnca"))
#' met_fit <- opnca_metabolite(met_data, mode = "ratio")
#' met_fit
#' @export
opnca_metabolite <- function(data,
                              subject = "SUBJECT_ID",
                              mode = c("ratio", "kinetics", "unbound_linear", "unbound_saturable"),
                              parent_auc = "PARENT_AUC",
                              metabolite_auc = "METABOLITE_AUC",
                              parent_cmax = "PARENT_CMAX",
                              metabolite_cmax = "METABOLITE_CMAX",
                              parent_mw = "PARENT_MW",
                              metabolite_mw = "METABOLITE_MW",
                              parent_dose = "PARENT_DOSE",
                              mist = TRUE,
                              mist_threshold = 0.10,
                              auc_basis = c("steady_state_tau", "last", "inf"),
                              lambda_z_parent = "LAMBDA_Z_PARENT",
                              lambda_z_metabolite = "LAMBDA_Z_METABOLITE",
                              flip_flop_rel_tol = 0.10,
                              total_auc = "TOTAL_AUC",
                              total_cmax = "TOTAL_CMAX",
                              fu = "FU",
                              fu_cv_percent = "FU_CV_PERCENT",
                              fu_n_replicates = "FU_N_REPLICATES",
                              dose = "DOSE",
                              vss = "VSS",
                              time = "TIME",
                              total_concentration = "TOTAL_CONCENTRATION",
                              kd = NULL,
                              bmax = NULL,
                              kd_cv_percent = NULL,
                              bmax_cv_percent = NULL,
                              alpha = 0.05) {
  mode <- match.arg(mode)
  auc_basis <- match.arg(auc_basis)
  col <- function(name) if (!is.null(name) && name %in% names(data)) as.double(data[[name]]) else NULL

  raw_res <- rust_metabolite(
    mode = mode,
    subject_ids = as.character(data[[subject]]),
    parent_auc = col(parent_auc),
    metabolite_auc = col(metabolite_auc),
    parent_cmax = col(parent_cmax),
    metabolite_cmax = col(metabolite_cmax),
    parent_mw = col(parent_mw),
    metabolite_mw = col(metabolite_mw),
    parent_dose = col(parent_dose),
    mist = isTRUE(mist),
    mist_threshold = as.double(mist_threshold),
    auc_basis = auc_basis,
    lambda_z_parent = col(lambda_z_parent),
    lambda_z_metabolite = col(lambda_z_metabolite),
    flip_flop_rel_tol = as.double(flip_flop_rel_tol),
    total_auc = col(total_auc),
    total_cmax = col(total_cmax),
    fu = col(fu),
    fu_cv_percent = col(fu_cv_percent),
    fu_n_replicates = col(fu_n_replicates),
    dose = col(dose),
    vss = col(vss),
    time = col(time),
    total_concentration = col(total_concentration),
    kd = if (is.null(kd)) NULL else as.double(kd),
    bmax = if (is.null(bmax)) NULL else as.double(bmax),
    kd_cv_percent = if (is.null(kd_cv_percent)) NULL else as.double(kd_cv_percent),
    bmax_cv_percent = if (is.null(bmax_cv_percent)) NULL else as.double(bmax_cv_percent),
    alpha = as.double(alpha)
  )
  if (mode == "ratio" && !is.null(raw_res$per_subject_mist)) {
    raw_res$per_subject_mist <- as.data.frame(raw_res$per_subject_mist, stringsAsFactors = FALSE)
  }

  structure(c(raw_res, list(call_args = list(mode = mode))), class = "opnca_metabolite")
}

#' @rdname opnca_metabolite
#' @export
#' @method as.data.frame opnca_metabolite
as.data.frame.opnca_metabolite <- function(x, ...) {
  if (x$call_args$mode == "ratio") {
    x$per_subject_mist
  } else {
    as.data.frame(x[setdiff(names(x), "call_args")], stringsAsFactors = FALSE)
  }
}

#' @rdname opnca_metabolite
#' @param x An `opnca_metabolite` object.
#' @param ... Passed to `print()`/`as.data.frame()` methods; currently unused.
#' @export
#' @method print opnca_metabolite
print.opnca_metabolite <- function(x, ...) {
  mode <- x$call_args$mode
  cat(sprintf("<opnca_metabolite> mode=%s\n", mode))
  if (mode == "ratio") {
    cat(sprintf(
      "  Geometric mean MPR_AUC = %.4f [%.4f, %.4f]   MPR_Cmax = %.4f [%.4f, %.4f]\n",
      x$geometric_mean_mpr_auc, x$mpr_auc_ci_lower, x$mpr_auc_ci_upper,
      x$geometric_mean_mpr_cmax, x$mpr_cmax_ci_lower, x$mpr_cmax_ci_upper
    ))
    if (!is.na(x$apparent_formation_clearance)) {
      cat(sprintf("  Apparent formation clearance = %.4f\n", x$apparent_formation_clearance))
    }
    if (!is.na(x$cohort_mist_fraction_of_total)) {
      cat(sprintf(
        "  MIST: metabolite = %.1f%% of total exposure, disproportionate = %s\n",
        x$cohort_mist_fraction_of_total * 100,
        if (isTRUE(x$cohort_mist_is_disproportionate)) "YES" else "no"
      ))
    }
  } else {
    print(as.data.frame(x))
  }
  invisible(x)
}

#' Information-Geometric FIM Diagnostics, Compositional Base Model Identification & IIV Screening
#'
#' Evaluates candidate compartmental pharmacokinetic model structures across an information-geometric
#' Riemannian parameter manifold, ranks candidates via Geometric Information Criterion (GIC), and
#' performs cohort-level structural synthesis and Cochran's Q / I^2 Inter-Individual Variability (IIV)
#' screening with initial estimate export (NONMEM, Monolix, Pumas, nlmixr2).
#'
#' @param data A data frame containing concentration-time observations.
#' @param id Column name for subject identifier (default `"USUBJID"`).
#' @param time Column name for elapsed actual sampling time (default `"ACTUAL_TIME"`).
#' @param concentration Column name for observed concentration (default `"CONC"`).
#' @param dose Column name for administered dose (default `"DOSE"`), or a single numeric scalar.
#' @param route Required. Column name holding the administration route (default
#'   `"ROUTE"`), or one route string applied to every row. It is checked exactly
#'   as in [opnca()]: every profile needs one of the values in the "Route" section
#'   there, and anything else (or a missing column) is an error.
#' @param infusion_duration Column name for fixed IV infusion duration in hours, or a single numeric scalar.
#' @param lloq Column name for the Lower Limit of Quantification (LLOQ), or a single numeric scalar.
#'   The LLOQ is applied per profile: profiles may have different LLOQs, but one profile's retained rows
#'   must carry a single value (otherwise the call stops and names the profile). Used by the `"lognormal"`
#'   error model, which treats a flagged BLQ row, a zero, and any concentration at or below the LLOQ as
#'   left-censored. Without an LLOQ, a BLQ-flagged row is an error: no LLOQ (or LLOQ/2) is assumed.
#' @param excluded,blq,missing Optional names of logical state-mask columns of `data` (a name that is not a
#'   column is an error; `NA` in a mask is an error naming the row). They are resolved before anything is
#'   fitted, as in [opnca()]:
#'   \itemize{
#'     \item `excluded` rows are out of the analysis. They may have a blank dose, route or concentration
#'       without affecting their profile, they never define the profile's dose, route or infusion
#'       duration, and a profile whose rows are all excluded is skipped (it is not in any cohort
#'       denominator, count or estimate) and reported in `observation_accounting`.
#'     \item `missing` rows have no assay result and are dropped. A blank concentration is not turned into
#'       a zero.
#'     \item `blq` rows are real results below the quantification limit and stay in the fit as left-censored
#'       observations at the profile's LLOQ (lognormal model only).
#'   }
#'   Dose, route and infusion duration are read from each profile's retained (non-excluded) rows, must agree
#'   there, and are never taken from another profile. A retained row with a missing dose, or two retained
#'   rows with different doses or routes, stops the call and names the profile and the data rows.
#' @param predose What to do with a retained observation at a negative time (a predose sample). The model
#'   starts at the dose, so a predose observation cannot be fitted: `"omit"` (default) leaves it out of the
#'   fit and counts it in `observation_accounting`; `"error"` stops. A predose value is never moved to time 0,
#'   treated as a postdose observation, or forced to zero. To keep it out of the count as well, flag it in
#'   `excluded`. [opnca()] is unaffected: its own predose handling is documented there.
#' @param profile_id (`mode = "profile"` and `"initial_estimates"`) The profile to fit. By default the first
#'   profile in `data`. If the chosen profile cannot be fitted (for example all its observations are excluded)
#'   the call stops and says why; it never fits a different subject in its place.
#' @param mode Analysis mode: `"cohort"` (default, whole-cohort structural synthesis and IIV screen), `"profile"` (individual candidate ranking), or `"initial_estimates"` (NCA-anchored initial estimates).
#' @param error_model Residual error structure: `"lognormal"` (default, lognormal with left-censoring for BLQ/zero), `"additive"`, `"proportional"`, or `"combined"`.
#' @param sigma Residual standard deviation for lognormal model (default 0.10).
#' @param sigma_add Additive residual standard deviation (for additive/combined models, default 0.0).
#' @param sigma_prop Proportional residual standard deviation (for proportional/combined models, default 0.0).
#' @param target_model Restrict the search to one candidate structure. Either an exact structure string as
#'   reported in `ranked_candidates$structure` (e.g. `"2-Comp Oral / 2-stage transit"`), which selects that
#'   structure exactly, or a keyword such as `"1-comp-oral"`, `"2-comp-iv"`, `"1-comp-lag"`, `"savic"`.
#'   A value that matches no candidate is an error.
#' @param top_k (`mode = "profile"` only) Number of top-ranked candidates for which to also return
#'   fitted curves and parameter estimates (default 0, none).
#' @param max_iterations Maximum natural gradient iterations per candidate fit (default 25).
#' @param tolerance Convergence tolerance for natural gradient flow (default 1e-4).
#' @param min_coverage Minimum cohort coverage fraction required for a model to be selected (default 0.80).
#' @param delta_gic Delta-GIC margin for alternative model consideration (default 2.0).
#' @param iiv_min_subjects Minimum subjects with successful fits for IIV recommendation (default 6).
#' @param iiv_alpha Cochran's Q test significance level (default 0.05).
#' @param iiv_min_i_squared Minimum I-squared percentage for IIV recommendation (default 25.0).
#' @param iiv_min_variability Minimum practical between-subject CV percentage for IIV recommendation (default 10.0).
#' @param export_ie Whether to generate copy-paste-ready NONMEM, Monolix, Pumas, and nlmixr2 initial estimate blocks (default TRUE).
#'
#' @return An object of class `opnca_fim` containing:
#'   \itemize{
#'     \item \code{recommended_structure}: Winning cohort or profile model structure.
#'     \item \code{candidate_support}: Data frame of candidate support across the cohort.
#'     \item \code{cohort_parameters}: Data frame of population parameter typical values and IIV screening recommendations.
#'     \item \code{subject_winners}: Data frame of per-subject winning model structures and diagnostics.
#'     \item \code{initial_estimates}: List containing NONMEM `$THETA`, Monolix `[POPULATION]`, Pumas `@init`, and nlmixr2 `ini({})` syntax blocks.
#'     \item \code{observed} (`mode = "profile"` only): Data frame of that profile's own observed `time`/`concentration` pairs.
#'     \item \code{fitted_curve} (`mode = "profile"` only): Data frame of a dense `time`/`concentration` curve from the winning fit's own model, for plotting a fitted-curve-vs-observed overlay.
#'     \item \code{fitted_curves} (`mode = "profile"` with `top_k > 0`): Long-format data frame (`structure`, `rank`, `time`, `concentration`) of fitted curves for the top `top_k` ranked candidates.
#'     \item \code{candidate_parameters} (`mode = "profile"` with `top_k > 0`): Long-format data frame (`structure`, `rank`, `parameter`, `estimate`, `standard_error`, `rse_pct`) for the same candidates.
#'     \item \code{observation_accounting}: One row per profile in `data`: `supplied`, `retained`, `excluded`, `missing`, `predose` (omitted) and `blq` row counts, a `status` (`"fit"` or `"skipped"`) and, for a skipped profile, a `reason` (`ALL_EXCLUDED` or `INELIGIBLE`, with the cause). `retained` is the number of observations the fit used.
#'     \item \code{skipped_profiles}: The `observation_accounting` rows with `status == "skipped"`.
#'   }
#' @examples
#' cohort <- read.csv(system.file("extdata", "cohort_sample.csv", package = "opnca"))
#' # Rank the candidate structures for one profile (the first, by default).
#' fim_fit <- opnca_fim(cohort, mode = "profile", max_iterations = 25L)
#' fim_fit
#' # The whole-cohort synthesis with the variability screen fits every candidate
#' # for every profile, so it takes several seconds for this six-profile example:
#' # opnca_fim(cohort, mode = "cohort")
#' @export
opnca_fim <- function(
    data,
    id = "USUBJID",
    time = "ACTUAL_TIME",
    concentration = "CONC",
    dose = "DOSE",
    route = "ROUTE",
    infusion_duration = NULL,
    lloq = NULL,
    excluded = NULL,
    blq = NULL,
    missing = NULL,
    predose = c("omit", "error"),
    profile_id = NULL,
    mode = c("cohort", "profile", "initial_estimates"),
    error_model = c("lognormal", "additive", "proportional", "combined"),
    sigma = 0.10,
    sigma_add = 0.0,
    sigma_prop = 0.0,
    target_model = NULL,
    top_k = 0L,
    max_iterations = 25L,
    tolerance = 1e-4,
    min_coverage = 0.80,
    delta_gic = 2.0,
    iiv_min_subjects = 6L,
    iiv_alpha = 0.05,
    iiv_min_i_squared = 25.0,
    iiv_min_variability = 10.0,
    export_ie = TRUE
) {
  if (!is.data.frame(data)) {
    stop("`data` must be a data frame", call. = FALSE)
  }
  mode <- match.arg(mode)
  error_model <- match.arg(error_model)
  predose <- match.arg(predose)
  if (!is.null(profile_id) &&
      (length(profile_id) != 1L || !is.character(profile_id) || is.na(profile_id) || !nzchar(profile_id))) {
    stop("`profile_id` must be NULL or one profile identifier", call. = FALSE)
  }
  if (length(top_k) != 1L || !is.numeric(top_k) || is.na(top_k) || top_k < 0) {
    stop("`top_k` must be a single non-negative integer", call. = FALSE)
  }

  n <- nrow(data)
  col_vec <- function(name_or_val, default_val = NULL, is_num = TRUE) {
    if (is.null(name_or_val)) {
      if (is.null(default_val)) return(NULL)
      name_or_val <- default_val
    }
    if (length(name_or_val) == 1L && is.character(name_or_val) && name_or_val %in% names(data)) {
      data[[name_or_val]]
    } else if (length(name_or_val) == 1L) {
      rep(name_or_val, n)
    } else if (length(name_or_val) == n) {
      name_or_val
    } else {
      stop(sprintf("column or value for %s has invalid length", deparse(substitute(name_or_val))), call. = FALSE)
    }
  }

  id_vec <- as.character(col_vec(id, "USUBJID", is_num = FALSE))
  time_vec <- as.double(col_vec(time, "ACTUAL_TIME", is_num = TRUE))
  conc_vec <- as.double(col_vec(concentration, "CONC", is_num = TRUE))
  dose_vec <- as.double(col_vec(dose, "DOSE", is_num = TRUE))
  # The route is required and checked as strictly as in opnca(): a column name,
  # or one route string applied to every row, and every profile's value must be
  # an accepted spelling. It is then passed on in canonical form, so the looser
  # matcher inside the FIM engine can never silently read it as something else.
  if (is.null(route) || !is.character(route) || length(route) != 1L || is.na(route) || !nzchar(route)) {
    stop("`route` must be the name of a column in `data`, or one route value for every row. ", .opnca_route_hint(), call. = FALSE)
  }
  route_label <- if (route %in% names(data)) paste0("route column '", route, "'") else paste0("route \"", route, "\" (not a column of `data`; used as a value for every row)")
  route_raw <- as.character(col_vec(route, is_num = FALSE))
  # Observation-state masks: each is the name of a column, never a literal value.
  state_col <- function(name, label) {
    if (is.null(name)) return(NULL)
    if (!is.character(name) || length(name) != 1L || is.na(name) || !(name %in% names(data))) {
      stop("`", label, "` must be the name of a column in `data`", call. = FALSE)
    }
    as.logical(data[[name]])
  }
  excluded_vec <- state_col(excluded, "excluded")
  blq_vec <- state_col(blq, "blq")
  missing_vec <- state_col(missing, "missing")
  .opnca_check_route_values(
    route_raw, id_vec, time_vec, route_label,
    retained = if (is.null(excluded_vec)) NULL else !(excluded_vec %in% TRUE)
  )
  route_vec <- .opnca_route_canonical(route_raw)
  route_vec[is.na(route_vec)] <- route_raw[is.na(route_vec)]
  
  tinf_vec <- if (!is.null(infusion_duration)) as.double(col_vec(infusion_duration, is_num = TRUE)) else NULL
  lloq_vec <- if (!is.null(lloq)) as.double(col_vec(lloq, is_num = TRUE)) else NULL

  raw_res <- rust_fim(
    ids = id_vec,
    actual_time = time_vec,
    concentration = conc_vec,
    dose = dose_vec,
    route = route_vec,
    infusion_duration = tinf_vec,
    lloq = lloq_vec,
    excluded = excluded_vec,
    blq = blq_vec,
    missing = missing_vec,
    predose = predose,
    profile_id = profile_id,
    mode = mode,
    error_model = error_model,
    sigma = as.double(sigma),
    sigma_add = as.double(sigma_add),
    sigma_prop = as.double(sigma_prop),
    target_model = target_model,
    top_k = as.integer(top_k),
    max_iterations = as.integer(max_iterations),
    tolerance = as.double(tolerance),
    min_coverage = as.double(min_coverage),
    delta_gic = as.double(delta_gic),
    iiv_min_subjects = as.integer(iiv_min_subjects),
    iiv_alpha = as.double(iiv_alpha),
    iiv_min_i_squared = as.double(iiv_min_i_squared),
    iiv_min_variability = as.double(iiv_min_variability),
    export_ie = isTRUE(export_ie)
  )

  if (mode == "cohort") {
    raw_res$candidate_support <- as.data.frame(raw_res$candidate_support, stringsAsFactors = FALSE)
    raw_res$cohort_parameters <- as.data.frame(raw_res$cohort_parameters, stringsAsFactors = FALSE)
    raw_res$subject_winners <- as.data.frame(raw_res$subject_winners, stringsAsFactors = FALSE)
  } else if (mode == "profile") {
    raw_res$ranked_candidates <- as.data.frame(raw_res$ranked_candidates, stringsAsFactors = FALSE)
    raw_res$parameter_estimates <- as.data.frame(raw_res$parameter_estimates, stringsAsFactors = FALSE)
    raw_res$observed <- data.frame(
      time = raw_res$observed_time, concentration = raw_res$observed_concentration
    )
    raw_res$fitted_curve <- data.frame(
      time = raw_res$fitted_time, concentration = raw_res$fitted_concentration
    )
    raw_res$observed_time <- NULL
    raw_res$observed_concentration <- NULL
    raw_res$fitted_time <- NULL
    raw_res$fitted_concentration <- NULL
    if (as.integer(top_k) > 0L) {
      raw_res$fitted_curves <- data.frame(
        structure = raw_res$curve_structure, rank = raw_res$curve_rank,
        time = raw_res$curve_time, concentration = raw_res$curve_concentration,
        stringsAsFactors = FALSE
      )
      raw_res$candidate_parameters <- data.frame(
        structure = raw_res$cand_param_structure, rank = raw_res$cand_param_rank,
        parameter = raw_res$cand_param_name, estimate = raw_res$cand_param_estimate,
        standard_error = raw_res$cand_param_se, rse_pct = raw_res$cand_param_rse_pct,
        stringsAsFactors = FALSE
      )
    }
    for (nm in c("curve_structure", "curve_rank", "curve_time", "curve_concentration",
                 "cand_param_structure", "cand_param_rank", "cand_param_name",
                 "cand_param_estimate", "cand_param_se", "cand_param_rse_pct")) {
      raw_res[[nm]] <- NULL
    }
  } else {
    raw_res$refined_parameters <- as.data.frame(raw_res$refined_parameters, stringsAsFactors = FALSE)
  }

  raw_res$observation_accounting <- as.data.frame(raw_res$observation_accounting, stringsAsFactors = FALSE)
  raw_res$skipped_profiles <- raw_res$observation_accounting[
    raw_res$observation_accounting$status == "skipped", , drop = FALSE
  ]
  rownames(raw_res$skipped_profiles) <- NULL

  structure(raw_res, class = c("opnca_fim", "list"))
}

#' @importFrom utils head
#' @rdname opnca_fim
#' @param x An `opnca_fim` object.
#' @param ... Passed to `print()`/`as.data.frame()` methods; currently unused.
#' @export
#' @method print opnca_fim
print.opnca_fim <- function(x, ...) {
  mode <- x$mode
  cat("========================================================================================\n")
  if (mode == "cohort") {
    cat("          FIM COMPOSITIONAL BASE MODEL IDENTIFICATION & COHORT IIV SCREENING\n")
    cat("========================================================================================\n\n")
    cat(sprintf("  Subjects in Cohort : %d\n", x$subject_count))
    cat(sprintf("  Administration     : %s\n", x$route))
    cat(sprintf("  Recommended Model  : %s\n\n", x$recommended_structure))

    cat("  CANDIDATE MODEL SUPPORT (Top Candidates):\n")
    supp <- head(x$candidate_support, 10)
    print(supp, row.names = FALSE)
    cat("\n")

    cat("  COHORT POPULATION PARAMETERS & IIV RECOMMENDATIONS:\n")
    params <- x$cohort_parameters[, c("parameter", "typical_value", "ci_lower", "ci_upper", "bsv_pct", "cochran_q", "i_squared_pct", "iiv_recommended")]
    print(params, row.names = FALSE)
    cat("\n")

    if (!is.null(x$initial_estimates$nonmem) && nzchar(x$initial_estimates$nonmem)) {
      cat("  INITIAL ESTIMATE SYNTAX (Cohort Typical Values):\n")
      cat("  --- nlmixr2 ini Block ---\n")
      cat(x$initial_estimates$nlmixr2, "\n\n")
      cat("  --- NONMEM $THETA Block ---\n")
      cat(x$initial_estimates$nonmem, "\n\n")
    }
  } else if (mode == "profile") {
    cat("              FIM COMPOSITIONAL BASE MODEL IDENTIFICATION (PROFILE)\n")
    cat("========================================================================================\n\n")
    cat(sprintf("  Profile ID         : %s\n", x$profile_id))
    cat(sprintf("  Route              : %s\n", x$route))
    cat(sprintf("  Dose               : %.2f\n", x$dose))
    cat(sprintf("  Recommended Model  : %s\n", x$recommended_structure))
    cat(sprintf("  Rationale          : %s\n\n", x$selection_rationale))

    cat("  RANKED CANDIDATES (Top 5):\n")
    print(head(x$ranked_candidates, 5), row.names = FALSE)
    cat("\n")

    cat("  PARAMETER ESTIMATES:\n")
    print(x$parameter_estimates, row.names = FALSE)
    cat("\n")
  } else {
    cat("           ROBUST INITIAL ESTIMATES & NCA-ANCHORED NATURAL GRADIENT\n")
    cat("========================================================================================\n\n")
    cat(sprintf("  Target Structure   : %s\n\n", x$target_structure))
    cat("  REFINED PARAMETERS:\n")
    print(x$refined_parameters, row.names = FALSE)
    cat("\n")
    cat("  --- nlmixr2 ini Block ---\n")
    cat(x$nlmixr2_block, "\n\n")
    cat("  --- NONMEM $THETA Block ---\n")
    cat(x$nonmem_theta_block, "\n\n")
  }
  acc <- x$observation_accounting
  if (!is.null(acc) && nrow(acc) > 0L) {
    left_out <- acc[, c("excluded", "missing", "predose")]
    cat(sprintf(
      "  OBSERVATIONS: %d fitted profile(s), %d skipped; rows left out: %d excluded, %d missing, %d predose (%d BLQ kept as censored)\n",
      sum(acc$status == "fit"), sum(acc$status == "skipped"),
      sum(left_out$excluded), sum(left_out$missing), sum(left_out$predose), sum(acc$blq)
    ))
    if (any(acc$status == "skipped")) {
      skipped <- acc[acc$status == "skipped", , drop = FALSE]
      for (i in seq_len(nrow(skipped))) {
        cat(sprintf("    skipped %s: %s\n", skipped$profile_id[i], skipped$reason[i]))
      }
    }
    cat("\n")
  }
  cat("========================================================================================\n")
  invisible(x)
}

#' Propose Optimal Sampling Times From Prior PK Expectations
#'
#' Proposes a sampling schedule of `n_samples` time points that minimizes
#' expected exposure-estimation error for one or more prior one-compartment PK
#' parameter scenarios (e.g. CL/V/ka estimates scaled from preclinical or
#' IVIVE data), using projected-gradient-descent on an analytically
#' differentiable composite objective. This is a pharmacokinetically
#' specialized composition of established ideas (see
#' [the optimal sampling design article](https://mantra-opnca.github.io/opnca-r/articles/optimal-sampling-design.html) / the CLI guide chapter for the
#' full comparison to D'Argenio & Katz 1983, Hughes et al. 2019, and
#' general-purpose optimal-design software such as PFIM/PopED), which makes no claim
#' of general optimal-design novelty.
#'
#' Multiple prior scenarios are optimized jointly: the returned design
#' minimizes the *mean* composite loss across all supplied scenarios, i.e. a
#' design robust to which scenario turns out closest to the truth, not a
#' design tuned to one point estimate or a worst-case guarantee.
#'
#' @param priors A data frame with one row per prior PK scenario and columns
#'   `dose`, `clearance`, `volume`, `ka` (`NA` for that row means IV bolus),
#'   and optionally `bioavailability` (defaults to 1.0 if the column is
#'   absent).
#' @param n_samples Number of sampling times to propose (an explicit
#'   constraint; the returned design always has exactly this many points).
#' @param min_time,max_time Sampling window bounds (defaults 0/24).
#' @param min_spacing Minimum allowed spacing between adjacent proposed
#'   sample times (default 0.25).
#' @param weight_auc Weight on AUC-estimation accuracy in the composite
#'   objective (default 1.0).
#' @param weight_cmax Weight on the Cmax/Tmax-capture proxy term; `0` (the
#'   default) disables it entirely.
#' @param weight_terminal Weight on the terminal-phase sample-spread proxy
#'   term (a D-optimality-flavored proxy for terminal-slope estimation
#'   precision); `0` (the default) disables it entirely.
#' @param max_iterations,learning_rate Adam optimizer controls (defaults 100,
#'   0.05).
#' @return An `opnca_sampling_design` object: a named list with
#'   `optimal_times`, `method`, `iterations`, `initial_loss`, `final_loss`,
#'   and a `diagnostics` data frame (one row per prior scenario) reporting
#'   each scenario's true vs. achieved AUC, true Tmax/Cmax vs. the achieved
#'   Cmax-proximity proxy, and the achieved terminal-phase sample spread.
#' @examples
#' priors <- read.csv(system.file("extdata", "sampling_design_priors.csv", package = "opnca"))
#' design <- opnca_sampling_design(priors, n_samples = 6L)
#' design
#' @export
opnca_sampling_design <- function(priors,
                                   n_samples,
                                   min_time = 0,
                                   max_time = 24,
                                   min_spacing = 0.25,
                                   weight_auc = 1.0,
                                   weight_cmax = 0.0,
                                   weight_terminal = 0.0,
                                   max_iterations = 100L,
                                   learning_rate = 0.05) {
  ka_col <- if ("ka" %in% names(priors)) as.double(priors$ka) else rep(NA_real_, nrow(priors))
  bioavailability_col <- if ("bioavailability" %in% names(priors)) {
    as.double(priors$bioavailability)
  } else {
    rep(1.0, nrow(priors))
  }

  raw_res <- rust_sampling_design(
    dose = as.double(priors$dose),
    clearance = as.double(priors$clearance),
    volume = as.double(priors$volume),
    ka = ka_col,
    bioavailability = bioavailability_col,
    n_samples = as.integer(n_samples),
    min_time = as.double(min_time),
    max_time = as.double(max_time),
    min_spacing = as.double(min_spacing),
    weight_auc = as.double(weight_auc),
    weight_cmax = as.double(weight_cmax),
    weight_terminal = as.double(weight_terminal),
    max_iterations = as.integer(max_iterations),
    learning_rate = as.double(learning_rate)
  )
  raw_res$diagnostics <- as.data.frame(raw_res$diagnostics, stringsAsFactors = FALSE)

  structure(raw_res, class = "opnca_sampling_design")
}

#' @rdname opnca_sampling_design
#' @param x An `opnca_sampling_design` object.
#' @param ... Passed to `print()`/`as.data.frame()` methods; currently unused.
#' @export
#' @method print opnca_sampling_design
print.opnca_sampling_design <- function(x, ...) {
  cat(sprintf(
    "<opnca_sampling_design> method=%s iterations=%d\n",
    x$method, x$iterations
  ))
  cat(sprintf(
    "  initial_loss = %.6f, final_loss = %.6f\n",
    x$initial_loss, x$final_loss
  ))
  cat(sprintf(
    "  proposed times: %s\n",
    paste(sprintf("%.3f", x$optimal_times), collapse = ", ")
  ))
  cat("  per-scenario diagnostics:\n")
  print(x$diagnostics, row.names = FALSE)
  invisible(x)
}




# Warn once, naming every profile whose IV-bolus dose-time-to-first-sample area could not be
# added (flag `leading_area_missing`): their AUC-derived metrics are biased.
.opnca_warn_leading_area <- function(results) {
  flags <- results$flags
  if (is.null(flags)) {
    return(invisible(NULL))
  }
  hit <- grepl("(^|;)leading_area_missing(;|$)", flags)
  ids <- unique(as.character(results$profile_id[hit]))
  if (length(ids) > 0L) {
    shown <- utils::head(ids, 10L)
    warning(sprintf(
      paste0(
        "%d IV-bolus profile(s) have no sample at the dose time and the area from the dose ",
        "time to the first sample was not added (flag 'leading_area_missing'): AUC-derived ",
        "metrics are biased low and CL/Vz/Vss high. Affected profile(s): %s%s. Use ",
        "iv_bolus_c0 = \"back-extrapolate\" or add a time-0 row."
      ),
      length(ids), paste(shown, collapse = ", "),
      if (length(ids) > length(shown)) ", ..." else ""
    ), call. = FALSE)
  }
  invisible(NULL)
}
