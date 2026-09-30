# The plumber2 API for opnca_app() (opnca-r issue #3). Route handlers are
# thin: each one validates input, then makes exactly one call into an
# existing exported opnca function (check_data_format(), opnca_morphometry(),
# opnca_fim(), screen_outliers()) - no reimplemented computation, matching
# this package's established "exactly one call per invocation" discipline.
# `/dataset/profiles` is the one route that makes no such call at all: it is
# a plain passthrough of already-loaded tabular data, since a
# concentration-time profile plot needs no live compute (opnca-r issue #3's
# own framing).
#
# Deliberately out of v1 scope (see vignette("a09-interactive-app")): a
# live-run route for opnca() itself, and any bioequivalence or
# sampling-design visualization (outlier screening was added in issue #5).

`%||%` <- function(x, default) if (is.null(x) || (is.character(x) && length(x) == 1L && !nzchar(x))) default else x

.opnca_ok_envelope <- function(data) {
  list(ok = TRUE, data = data, error = NULL)
}

.opnca_error_envelope <- function(code, message) {
  list(ok = FALSE, data = NULL, error = list(code = code, message = message))
}

# Demo datasets bundled for the app - only genuinely concentration-time
# "profile" shaped CSVs from inst/extdata are offered here; the other
# bundled fixtures (bioequivalence, C-QTc, dose-proportionality, metabolite,
# sampling-design priors) are shaped for analyses this app's v1 doesn't
# cover (see the vignette's "what's not here yet" section).
.opnca_app_demo_datasets <- function() {
  list(
    "theoph_sample.csv" = "Theophylline (oral, single dose)",
    "theoph_full.csv" = "Theophylline (oral, all subjects)",
    "cohort_sample.csv" = "Synthetic cohort (mixed profiles)"
  )
}

.opnca_app_load_demo_dataset <- function(name) {
  demos <- .opnca_app_demo_datasets()
  if (!(name %in% names(demos))) {
    return(NULL)
  }
  path <- system.file("extdata", name, package = "opnca")
  if (!nzchar(path)) {
    return(NULL)
  }
  utils::read.csv(path, stringsAsFactors = FALSE)
}

.opnca_app_max_upload_bytes <- function() 5 * 1024 * 1024

.opnca_app_read_uploaded_csv <- function(text) {
  utils::read.csv(text = text, stringsAsFactors = FALSE)
}

.opnca_app_dataset_summary <- function(dataset_env) {
  data <- dataset_env$data
  list(
    source_label = dataset_env$source_label,
    loaded = !is.null(data),
    n_rows = if (is.null(data)) 0L else nrow(data),
    n_columns = if (is.null(data)) 0L else ncol(data)
  )
}

.opnca_app_schema <- function(data) {
  # `as.list()` matters here: jsonlite drops names from a plain atomic
  # vector when serializing (producing a bare JSON array), but keeps them
  # for a list (producing a column-name-keyed JSON object) - the frontend
  # looks up a column's type by name (`schema.types[col]`).
  list(
    columns = names(data),
    types = as.list(vapply(data, function(col) class(col)[1], character(1))),
    n_rows = nrow(data)
  )
}

.opnca_app_preview <- function(data, n = 10L) {
  utils::head(data, n)
}

# Build the report/schema/preview payload shared by both dataset-loading
# routes (demo selection and upload).
.opnca_app_dataset_loaded_payload <- function(data, source_label) {
  report <- check_data_format(data)
  list(
    source_label = source_label,
    report = list(
      standard_detected = report$standard_detected,
      candidates = report$candidates,
      columns = report$columns,
      units = report$units,
      issues = report$issues
    ),
    schema = .opnca_app_schema(data),
    preview = .opnca_app_preview(data)
  )
}

# Extracted as a standalone function (rather than left as a closure inside
# .opnca_build_api()) specifically so it stays directly unit-testable: no
# route reachable through the running app can currently observe
# `dataset_env$data` as NULL (opnca_app() always preloads a data frame, see
# .run_app_server()), so a full-stack HTTP test can never exercise this
# branch - only a direct call with a manually emptied dataset_env can.
.opnca_app_require_dataset <- function(dataset_env) {
  if (is.null(dataset_env$data)) {
    return(.opnca_error_envelope("NO_DATASET", "No dataset is loaded."))
  }
  NULL
}

.opnca_app_missing_columns <- function(data, cols) {
  cols <- cols[!is.na(cols) & nzchar(cols)]
  cols[!(cols %in% names(data))]
}

# Build the [id, time, concentration(, dose, route)] tidy records
# `/dataset/profiles` returns, from a caller-supplied column mapping.
.opnca_app_profile_records <- function(data, id_col, time_col, conc_col, dose_col = NULL, route_col = NULL) {
  out <- data.frame(
    id = as.character(data[[id_col]]),
    time = as.double(data[[time_col]]),
    concentration = as.double(data[[conc_col]]),
    stringsAsFactors = FALSE
  )
  if (!is.null(dose_col) && dose_col %in% names(data)) {
    out$dose <- as.double(data[[dose_col]])
  }
  if (!is.null(route_col) && route_col %in% names(data)) {
    out$route <- as.character(data[[route_col]])
  }
  out
}

.opnca_app_morphometry_defaults <- function() {
  list(
    id = "USUBJID", time = "ACTUAL_TIME", concentration = "CONC", dose = "DOSE", route = "ROUTE",
    nominal_time = NULL, infusion_duration = NULL, lloq = NULL, blq = NULL, missing = NULL, excluded = NULL,
    base_smoothing_penalty = 16.0, cohort_feature_relaxation = 0.85, correlation_length_scale = 0.20,
    prior_smoothing_scale = 0.10, mcmc_step_size = 0.12, mcmc_draws = 20L, assay_cv = 0.10,
    spike_z_threshold = 3.5, cohort_evidence_threshold = 0.20, blq_penalty_weight = 1.0,
    dense_points = 100L
  )
}

.opnca_app_calculate_column_defaults <- function() {
  list(id = "USUBJID", time = "ACTUAL_TIME", concentration = "CONC", dose = "DOSE", route = "ROUTE")
}

.opnca_app_calculate_default_metrics <- function() {
  c("cmax", "tmax", "auclast", "lambda_z", "half_life")
}

# The non-NULL-able subset of terminal_rules()'s own defaults; the three
# optional numeric filters (min_adjusted_r2, min_half_life_span,
# max_auc_extrapolated_pct) are handled separately in
# .opnca_app_run_calculate() since "not set" (NULL) has no meaningful
# default to merge against.
.opnca_app_terminal_rule_defaults <- function() {
  list(
    min_points = 3L,
    adjusted_r2_tolerance = 1e-4,
    exclude_tmax = FALSE,
    require_positive_lambda = TRUE,
    compatibility = "pknca"
  )
}

# Runs a full opnca() calculation - the "Preview results" action in the
# NCA tab - so a user can see real output for the exact
# options the generated code would use, not just the code text. Still
# exactly one call into opnca(), matching this package's own discipline.
.opnca_app_run_calculate <- function(data, body) {
  body <- body %||% list()

  col_args <- .opnca_app_merge_args(.opnca_app_calculate_column_defaults(), body)
  excluded_col <- body$excluded
  missing_cols <- .opnca_app_missing_columns(data, c(unlist(col_args, use.names = FALSE), excluded_col))
  if (length(missing_cols) > 0) {
    stop(paste0("Column(s) not found in the loaded dataset: ", paste(missing_cols, collapse = ", ")), call. = FALSE)
  }

  metrics <- body$metrics
  if (is.null(metrics) || length(metrics) == 0) {
    metrics <- .opnca_app_calculate_default_metrics()
  }
  metrics <- as.character(unlist(metrics))

  engine <- body$engine %||% "tensor"
  blq_method <- body$blq_method %||% "conventional"

  fit <- opnca(
    data,
    id = col_args$id, time = col_args$time, concentration = col_args$concentration,
    dose = col_args$dose, route = col_args$route,
    excluded = if (is.null(excluded_col) || !nzchar(excluded_col)) NULL else excluded_col,
    metrics = metrics, engine = engine, model = blq_model(blq_method),
    terminal = .opnca_app_build_terminal_rules(body$terminal)
  )
  # `as.data.frame(fit)` carries ~40 provenance columns, most blank for an
  # ordinary observed-only result - the app's preview table shows just the
  # core columns, matching the CLI's own established display convention for
  # a quick-look table (docs/guide/01_getting_started.md).
  as.data.frame(fit)[, c("profile_id", "metric", "estimand", "value", "unit", "status")]
}

# Builds an opnca_terminal_rules object from the (possibly partial) JSON
# `terminal` block the NCA and Profiles views send. The three optional numeric
# filters have no meaningful default to merge against, so "absent" and
# "blank" both mean NULL (filter off).
.opnca_app_build_terminal_rules <- function(terminal_body) {
  terminal_body <- terminal_body %||% list()
  terminal_args <- .opnca_app_merge_args(.opnca_app_terminal_rule_defaults(), terminal_body)
  for (key in c("min_adjusted_r2", "min_half_life_span", "max_auc_extrapolated_pct")) {
    value <- terminal_body[[key]]
    terminal_args[[key]] <- if (is.null(value) || (is.character(value) && !nzchar(value))) NULL else as.double(value)
  }
  do.call(terminal_rules, terminal_args)
}

# Why a candidate terminal window fails the user's rules, as a comma-joined
# string ("" when it passes). Covers the rules that can be judged from one
# candidate's own numbers; max_auc_extrapolated_pct needs the AUC and is left
# to opnca() itself (a window it rejects simply shows as not selected).
.opnca_app_candidate_rejections <- function(cand, terminal, t_last) {
  vapply(seq_len(nrow(cand)), function(i) {
    why <- character()
    lz <- cand$lambda_z[i]
    if (cand$n[i] < terminal$min_points) {
      why <- c(why, "min_points")
    }
    if (isTRUE(terminal$require_positive_lambda) && !isTRUE(lz > 0)) {
      why <- c(why, "require_positive_lambda")
    }
    if (!is.null(terminal$min_adjusted_r2) && isTRUE(cand$adjusted_r2[i] < terminal$min_adjusted_r2)) {
      why <- c(why, "min_adjusted_r2")
    }
    if (!is.null(terminal$min_half_life_span) && isTRUE(lz > 0) && is.finite(t_last) &&
      (t_last - cand$start_time[i]) * lz / log(2) < terminal$min_half_life_span) {
      why <- c(why, "min_half_life_span")
    }
    paste(why, collapse = ", ")
  }, character(1))
}

# One profile's terminal-phase picture. `results` is the long-format opnca()
# result, `cand` the terminal_candidates() frontier (both for all profiles in
# the call). Returns the compact summary the profile list needs, plus - when
# `detail` - the observed points (flagged eligible / used in the fit), the
# fitted line, and the candidate table.
#
# The engine's own result stays authoritative: the selected window is found
# by matching the candidate whose lambda_z equals the one opnca() reported,
# then re-checked (same number of points, same slope) before a line is
# drawn. If the check fails the profile reports why and draws no line rather
# than a wrong one - terminal_candidates() always comes from the reference
# engine, so an engine or BLQ method that selects differently can disagree.
.opnca_app_terminal_profile <- function(pid, times, conc, results, cand, terminal, detail) {
  metric_row <- function(metric) {
    rows <- results[results$profile_id == pid & results$metric == metric & results$estimand == "observed_only", , drop = FALSE]
    if (nrow(rows) == 0L) NULL else rows[1L, , drop = FALSE]
  }
  metric_value <- function(metric) {
    row <- metric_row(metric)
    if (is.null(row) || !is.finite(row$value)) NA_real_ else as.double(row$value)
  }

  lambda_row <- metric_row("lambda_z")
  status <- if (is.null(lambda_row)) "missing" else as.character(lambda_row$status)
  lambda_z <- metric_value("lambda_z")

  ord <- order(times)
  times <- times[ord]
  conc <- conc[ord]
  eligible <- is.finite(times) & is.finite(conc) & conc > 0
  if (isTRUE(terminal$exclude_tmax) && any(is.finite(conc))) {
    tmax <- times[which.max(ifelse(is.finite(conc), conc, -Inf))]
    eligible <- eligible & times > tmax
  }
  t_last <- if (any(eligible)) max(times[eligible]) else NA_real_

  cp <- cand[cand$profile_id == pid, , drop = FALSE]
  cp <- cp[order(cp$start_time), c("start_time", "n", "lambda_z", "r2", "adjusted_r2"), drop = FALSE]
  cp$half_life <- log(2) / cp$lambda_z
  cp$rejected_by <- .opnca_app_candidate_rejections(cp, terminal, t_last)

  selected <- NULL
  used <- rep(FALSE, length(times))
  reason <- NULL
  hit <- integer()
  if (is.finite(lambda_z) && nrow(cp) > 0L) {
    close <- which(abs(cp$lambda_z - lambda_z) <= 1e-6 * max(1, abs(lambda_z)))
    if (length(close) > 0L) {
      hit <- close[which.max(cp$n[close])]
      used <- eligible & times >= cp$start_time[hit] - 1e-9
      if (sum(used) == cp$n[hit]) {
        x <- times[used]
        y <- log(conc[used])
        slope <- sum((x - mean(x)) * (y - mean(y))) / sum((x - mean(x))^2)
        intercept <- mean(y) - slope * mean(x)
        if (abs(-slope - lambda_z) <= 1e-4 * max(1, abs(lambda_z))) {
          selected <- list(
            start_time = cp$start_time[hit], end_time = max(x), n = cp$n[hit],
            slope = slope, intercept = intercept,
            r2 = cp$r2[hit], adjusted_r2 = cp$adjusted_r2[hit]
          )
        }
      }
      if (is.null(selected)) {
        used <- rep(FALSE, length(times))
        hit <- integer()
        reason <- "The engine's selected window could not be reconstructed from the candidate table, so no line is drawn."
      }
    } else {
      reason <- "The engine's selected window is not among the candidate windows, so no line is drawn."
    }
  } else if (nrow(cp) == 0L) {
    reason <- "Not enough eligible positive concentrations to fit a terminal phase."
  } else if (all(nzchar(cp$rejected_by))) {
    reason <- paste0(
      "Every candidate window was rejected by: ",
      paste(unique(unlist(strsplit(cp$rejected_by, ", ", fixed = TRUE))), collapse = ", "), "."
    )
  } else {
    reason <- paste0("No terminal phase was selected (opnca() reported status '", status, "').")
  }
  cp$selected <- seq_len(nrow(cp)) %in% hit

  out <- list(
    profile_id = pid,
    status = status,
    lambda_z = lambda_z,
    half_life = metric_value("half_life"),
    terminal_span = metric_value("terminal_span"),
    pct_auc_extrapolated = metric_value("pct_auc_extrapolated"),
    n = if (is.null(selected)) NULL else selected$n,
    adjusted_r2 = if (is.null(selected)) NULL else selected$adjusted_r2,
    start_time = if (is.null(selected)) NULL else selected$start_time,
    reason = reason
  )
  if (detail) {
    out$selected <- selected
    out$points <- data.frame(time = times, concentration = conc, eligible = eligible, used = used)
    out$candidates <- cp
  }
  out
}

# The terminal-phase picture for one profile (`profile_id` given: full detail)
# or every profile (compact summaries). Rows flagged in the `excluded` column
# are dropped first, so the diagnostic matches what an analysis that excludes
# them would fit. Exactly one opnca() call plus one terminal_candidates()
# call, whatever the number of profiles.
.opnca_app_terminal_fit <- function(data, body) {
  body <- body %||% list()

  col_args <- .opnca_app_merge_args(.opnca_app_calculate_column_defaults(), body)
  excluded_col <- body$excluded
  if (!is.null(excluded_col) && !nzchar(excluded_col)) {
    excluded_col <- NULL
  }
  missing_cols <- .opnca_app_missing_columns(data, c(unlist(col_args, use.names = FALSE), excluded_col))
  if (length(missing_cols) > 0) {
    stop(paste0("Column(s) not found in the loaded dataset: ", paste(missing_cols, collapse = ", ")), call. = FALSE)
  }

  if (!is.null(excluded_col)) {
    data <- data[!(as.logical(data[[excluded_col]]) %in% TRUE), , drop = FALSE]
  }
  profile_id <- body$profile_id
  detail <- !is.null(profile_id) && nzchar(profile_id)
  if (detail) {
    data <- data[as.character(data[[col_args$id]]) == profile_id, , drop = FALSE]
    if (nrow(data) == 0L) {
      stop(paste0("Profile '", profile_id, "' has no rows to fit."), call. = FALSE)
    }
  }

  terminal <- .opnca_app_build_terminal_rules(body$terminal)
  fit <- opnca(
    data,
    id = col_args$id, time = col_args$time, concentration = col_args$concentration,
    dose = col_args$dose, route = col_args$route,
    metrics = c("lambda_z", "half_life", "terminal_span", "pct_auc_extrapolated"),
    engine = body$engine %||% "tensor",
    model = blq_model(body$blq_method %||% "conventional"),
    terminal = terminal
  )
  results <- as.data.frame(fit)
  cand <- terminal_candidates(fit)

  ids <- as.character(data[[col_args$id]])
  times <- as.double(data[[col_args$time]])
  conc <- as.double(data[[col_args$concentration]])
  profiles <- lapply(unique(ids), function(pid) {
    rows <- ids == pid
    .opnca_app_terminal_profile(pid, times[rows], conc[rows], results, cand, terminal, detail)
  })
  list(profiles = profiles)
}

.opnca_app_fim_defaults <- function() {
  list(
    id = "USUBJID", time = "ACTUAL_TIME", concentration = "CONC", dose = "DOSE", route = "ROUTE",
    infusion_duration = NULL, lloq = NULL, excluded_col = NULL,
    mode = "cohort", error_model = "lognormal", sigma = 0.10, sigma_add = 0.0, sigma_prop = 0.0,
    target_model = NULL, max_iterations = 25L, tolerance = 1e-4, min_coverage = 0.80, delta_gic = 2.0,
    iiv_min_subjects = 6L, iiv_alpha = 0.05, iiv_min_i_squared = 25.0, iiv_min_variability = 10.0,
    export_ie = TRUE
  )
}

.opnca_app_outliers_defaults <- function() {
  list(
    id = "USUBJID", time = "ACTUAL_TIME", concentration = "CONC", dose = "DOSE", route = "ROUTE",
    lloq_col = NULL, blq_col = NULL, missing_col = NULL, excluded_col = NULL,
    scale = "identity", trajectory_quantile = 0.90, metrics = c("auclast", "cmax"),
    run_observation = TRUE, run_trajectory = TRUE, run_metric = TRUE,
    loto_sensitivity = TRUE, bias_sensitivity = TRUE, engine = "tensor"
  )
}

# point_outlier_rules()'s own defaults - kept separate from
# .opnca_app_outliers_defaults() because each of these six fields is
# independently nullable (an empty value disables just that one rule, per
# point_outlier_rules()'s own contract), which .opnca_app_merge_args()'s
# type-preserving coercion isn't built for.
.opnca_app_outlier_rule_defaults <- function() {
  list(zscore = 3.0, mad = 3.0, iqr = 1.5, dixon_alpha = 0.05, grubbs_alpha = 0.05, max_curvature = 50.0)
}

.opnca_app_build_outlier_rules <- function(body) {
  body <- body %||% list()
  values <- .opnca_app_outlier_rule_defaults()
  for (key in names(values)) {
    if (key %in% names(body)) {
      value <- body[[key]]
      values[[key]] <- if (is.null(value) || (is.character(value) && !nzchar(value))) NULL else as.double(value)
    }
  }
  do.call(point_outlier_rules, values)
}

# Merge a caller-supplied JSON body over a defaults list, keeping the
# default's type for any field the body does override.
.opnca_app_merge_args <- function(defaults, body) {
  args <- defaults
  for (key in intersect(names(body), names(defaults))) {
    value <- body[[key]]
    if (is.null(value)) {
      next
    }
    args[[key]] <- switch(class(defaults[[key]])[1],
      integer = as.integer(value),
      numeric = as.double(value),
      character = as.character(value),
      value
    )
  }
  args
}

## Route logic, as standalone functions rather than closures inline inside
## .opnca_build_api(). plumber2::abort_bad_request() throws an ordinary
## catchable condition even outside an active request-dispatch context,
## confirmed directly - so these are plain, directly unit-testable R
## functions with no plumber2 test harness required, in the same spirit as
## every other helper in this file.
##
## This split exists specifically for test coverage honesty: opnca_app()
## runs its plumber2 API inside a *separate OS process* (spawned via
## processx - see R/app-serve.R and .run_app_server()). covr instruments
## only the R session actually running the test suite; it cannot see code
## that only ever executes inside that spawned child process. Route logic
## kept here, as top-level functions called directly by tests, is real
## in-process coverage; route logic left as inline closures inside
## .opnca_build_api() would report zero coverage forever, no matter how
## thorough the (still valuable, still necessary) full-stack HTTP tests in
## test-app-server.R are.

.opnca_route_validate_host <- function(request, port) {
  if (!.opnca_valid_host_header(request$get_header("Host"), port)) {
    plumber2::abort_bad_request("Invalid Host header.")
  }
  invisible(NULL)
}

.opnca_route_health <- function(request, port) {
  .opnca_route_validate_host(request, port)
  .opnca_ok_envelope(list(status = "ok"))
}

.opnca_route_meta <- function(request, port, dataset_env) {
  .opnca_route_validate_host(request, port)
  .opnca_ok_envelope(c(
    list(package_version = as.character(utils::packageVersion("opnca"))),
    .opnca_app_dataset_summary(dataset_env)
  ))
}

.opnca_route_datasets_demo_list <- function(request, port) {
  .opnca_route_validate_host(request, port)
  demos <- .opnca_app_demo_datasets()
  .opnca_ok_envelope(list(datasets = data.frame(
    name = names(demos), label = unlist(demos, use.names = FALSE),
    stringsAsFactors = FALSE
  )))
}

.opnca_route_datasets_demo_load <- function(request, response, name, port, dataset_env) {
  .opnca_route_validate_host(request, port)

  data <- .opnca_app_load_demo_dataset(name)
  if (is.null(data)) {
    response$status <- 404L
    return(.opnca_error_envelope("UNKNOWN_DATASET", paste0("No demo dataset named '", name, "'.")))
  }
  dataset_env$data <- data
  dataset_env$source_label <- paste0("demo: ", name)
  .opnca_ok_envelope(.opnca_app_dataset_loaded_payload(data, dataset_env$source_label))
}

.opnca_route_datasets_upload <- function(request, response, body, port, dataset_env) {
  .opnca_route_validate_host(request, port)

  # A missing Content-Length header (get_header() returns NULL) makes
  # as.numeric() produce a zero-length vector, not NA - guard with
  # length() first, since `logical(0) && ...` errors rather than
  # evaluating false. Best-effort: an unknown/unparseable length just
  # skips this check rather than blocking the upload.
  content_length <- suppressWarnings(as.numeric(request$get_header("Content-Length")))
  if (length(content_length) == 1 && !is.na(content_length) && content_length > .opnca_app_max_upload_bytes()) {
    response$status <- 413L
    return(.opnca_error_envelope("UPLOAD_TOO_LARGE", "Uploaded file exceeds the size limit."))
  }

  data <- tryCatch(.opnca_app_read_uploaded_csv(body), error = function(e) NULL)
  if (is.null(data) || nrow(data) == 0L) {
    response$status <- 400L
    return(.opnca_error_envelope("INVALID_CSV", "The uploaded file could not be parsed as CSV."))
  }

  dataset_env$data <- data
  dataset_env$source_label <- "uploaded file"
  .opnca_ok_envelope(.opnca_app_dataset_loaded_payload(data, dataset_env$source_label))
}

.opnca_route_dataset_schema <- function(request, response, port, dataset_env) {
  .opnca_route_validate_host(request, port)
  missing_dataset <- .opnca_app_require_dataset(dataset_env)
  if (!is.null(missing_dataset)) {
    response$status <- 404L
    return(missing_dataset)
  }
  .opnca_ok_envelope(.opnca_app_schema(dataset_env$data))
}

# Same payload the demo/upload routes return on load (source label, format
# report, schema, first rows), for a page that opens onto an
# already-loaded dataset - opnca_app() always preloads one - and so has no
# load response to render from.
.opnca_route_dataset_preview <- function(request, response, port, dataset_env) {
  .opnca_route_validate_host(request, port)
  missing_dataset <- .opnca_app_require_dataset(dataset_env)
  if (!is.null(missing_dataset)) {
    response$status <- 404L
    return(missing_dataset)
  }
  .opnca_ok_envelope(.opnca_app_dataset_loaded_payload(dataset_env$data, dataset_env$source_label))
}

.opnca_route_dataset_profiles <- function(request, response, port, dataset_env) {
  .opnca_route_validate_host(request, port)
  missing_dataset <- .opnca_app_require_dataset(dataset_env)
  if (!is.null(missing_dataset)) {
    response$status <- 404L
    return(missing_dataset)
  }

  data <- dataset_env$data
  q <- request$query
  id_col <- q$id %||% "USUBJID"
  time_col <- q$time %||% "ACTUAL_TIME"
  conc_col <- q$concentration %||% "CONC"
  dose_col <- q$dose
  route_col <- q$route

  missing_cols <- .opnca_app_missing_columns(data, c(id_col, time_col, conc_col))
  if (length(missing_cols) > 0) {
    response$status <- 400L
    return(.opnca_error_envelope(
      "UNKNOWN_COLUMN",
      paste0("Column(s) not found in the loaded dataset: ", paste(missing_cols, collapse = ", "))
    ))
  }

  .opnca_ok_envelope(list(profiles = .opnca_app_profile_records(data, id_col, time_col, conc_col, dose_col, route_col)))
}

# The synthetic boolean column the Outliers tab's "Apply exclusions"
# writes flagged points/profiles into, so a later NCA/Morphometry/FIM run
# can exclude the same rows via each function's own `excluded`/
# `excluded_col` parameter - opnca-r issue #5's own follow-up ask, letting
# a screening result actually feed forward into the other tabs rather than
# only ever being read. Fixed name rather than user-configurable: every
# tab's "Excluded" column selector already auto-guesses this exact name
# (see app.js's guessColumnForRole()), so applying once in Outliers is
# immediately visible everywhere else without extra clicks. If the loaded
# dataset already has a real column with this exact name, it is reused
# (and its existing values are preserved) rather than silently overwritten
# with a fresh all-FALSE column.
.opnca_app_exclusion_column_name <- function() "OPNCA_EXCLUDED"

.opnca_route_dataset_exclude <- function(request, response, body, port, dataset_env) {
  .opnca_route_validate_host(request, port)
  missing_dataset <- .opnca_app_require_dataset(dataset_env)
  if (!is.null(missing_dataset)) {
    response$status <- 404L
    return(missing_dataset)
  }

  data <- dataset_env$data
  body <- body %||% list()
  col <- .opnca_app_exclusion_column_name()

  if (isTRUE(body$clear)) {
    data[[col]] <- NULL
    dataset_env$data <- data
    return(.opnca_ok_envelope(list(schema = .opnca_app_schema(data), excluded_count = 0L, column = col)))
  }

  id_col <- body$id %||% "USUBJID"
  time_col <- body$time
  missing_cols <- .opnca_app_missing_columns(data, c(id_col, time_col))
  if (length(missing_cols) > 0) {
    response$status <- 400L
    return(.opnca_error_envelope(
      "UNKNOWN_COLUMN",
      paste0("Column(s) not found in the loaded dataset: ", paste(missing_cols, collapse = ", "))
    ))
  }

  if (is.null(data[[col]])) {
    data[[col]] <- FALSE
  }
  data[[col]] <- as.logical(data[[col]])
  data[[col]][is.na(data[[col]])] <- FALSE

  # Parallel `point_ids`/`point_times` vectors, not an array of `{id, time}`
  # objects: reqres/jsonlite's default JSON body parsing auto-simplifies a
  # JSON array of same-shaped objects into a data.frame, not a list of
  # named lists, so `point$id`/`point$time` would silently break (a 500)
  # the moment a real HTTP request round-trip was involved - confirmed by
  # reproducing that exact failure before switching to this shape.
  point_ids <- body$point_ids %||% character(0)
  point_times <- body$point_times %||% numeric(0)
  if (length(point_ids) > 0 && !is.null(time_col) && nzchar(time_col)) {
    for (i in seq_along(point_ids)) {
      match_rows <- data[[id_col]] == point_ids[[i]] & abs(data[[time_col]] - as.double(point_times[[i]])) < 1e-9
      data[[col]][match_rows] <- TRUE
    }
  }

  profiles <- body$profiles %||% list()
  if (length(profiles) > 0) {
    data[[col]][data[[id_col]] %in% unlist(profiles)] <- TRUE
  }

  dataset_env$data <- data
  .opnca_ok_envelope(list(schema = .opnca_app_schema(data), excluded_count = sum(data[[col]]), column = col))
}

.opnca_route_analysis_calculate <- function(request, response, body, port, dataset_env) {
  .opnca_route_validate_host(request, port)
  missing_dataset <- .opnca_app_require_dataset(dataset_env)
  if (!is.null(missing_dataset)) {
    response$status <- 404L
    return(missing_dataset)
  }

  result <- tryCatch(.opnca_app_run_calculate(dataset_env$data, body), error = function(e) e)
  if (inherits(result, "error")) {
    response$status <- if (grepl("^Column\\(s\\) not found", conditionMessage(result))) 400L else 422L
    return(.opnca_error_envelope("CALCULATION_FAILED", conditionMessage(result)))
  }

  .opnca_ok_envelope(list(results = result))
}

.opnca_route_analysis_terminal <- function(request, response, body, port, dataset_env) {
  .opnca_route_validate_host(request, port)
  missing_dataset <- .opnca_app_require_dataset(dataset_env)
  if (!is.null(missing_dataset)) {
    response$status <- 404L
    return(missing_dataset)
  }

  result <- tryCatch(.opnca_app_terminal_fit(dataset_env$data, body), error = function(e) e)
  if (inherits(result, "error")) {
    response$status <- if (grepl("^Column\\(s\\) not found", conditionMessage(result))) 400L else 422L
    return(.opnca_error_envelope("TERMINAL_FAILED", conditionMessage(result)))
  }
  .opnca_ok_envelope(result)
}

.opnca_route_analysis_morphometry <- function(request, response, body, port, dataset_env) {
  .opnca_route_validate_host(request, port)
  missing_dataset <- .opnca_app_require_dataset(dataset_env)
  if (!is.null(missing_dataset)) {
    response$status <- 404L
    return(missing_dataset)
  }

  data <- dataset_env$data
  args <- .opnca_app_merge_args(.opnca_app_morphometry_defaults(), body %||% list())
  missing_cols <- .opnca_app_missing_columns(data, c(
    args$id, args$time, args$concentration, args$dose, args$route,
    args$nominal_time, args$infusion_duration, args$lloq, args$blq, args$missing, args$excluded
  ))
  if (length(missing_cols) > 0) {
    response$status <- 400L
    return(.opnca_error_envelope(
      "UNKNOWN_COLUMN",
      paste0("Column(s) not found in the loaded dataset: ", paste(missing_cols, collapse = ", "))
    ))
  }

  result <- tryCatch(do.call(opnca_morphometry, c(list(data = data), args)), error = function(e) e)
  if (inherits(result, "error")) {
    response$status <- 422L
    return(.opnca_error_envelope("ANALYSIS_FAILED", conditionMessage(result)))
  }

  .opnca_ok_envelope(list(
    exposures = result$exposures,
    curves = result$curves,
    attributions = result$attributions
  ))
}

.opnca_route_analysis_fim <- function(request, response, body, port, dataset_env) {
  .opnca_route_validate_host(request, port)
  missing_dataset <- .opnca_app_require_dataset(dataset_env)
  if (!is.null(missing_dataset)) {
    response$status <- 404L
    return(missing_dataset)
  }

  data <- dataset_env$data
  args <- .opnca_app_merge_args(.opnca_app_fim_defaults(), body %||% list())
  missing_cols <- .opnca_app_missing_columns(
    data, c(args$id, args$time, args$concentration, args$dose, args$route,
            args$infusion_duration, args$lloq, args$excluded_col)
  )
  if (length(missing_cols) > 0) {
    response$status <- 400L
    return(.opnca_error_envelope(
      "UNKNOWN_COLUMN",
      paste0("Column(s) not found in the loaded dataset: ", paste(missing_cols, collapse = ", "))
    ))
  }

  # opnca_fim() itself has no excluded-observation concept (unlike opnca()/
  # opnca_morphometry()'s native `excluded`/`excluded_col` mask) - dropping
  # excluded rows here, before they ever reach opnca_fim(), is this app's
  # own equivalent: it lets outliers applied from the Outliers tab (see
  # .opnca_route_dataset_exclude) actually change what FIM fits, without
  # needing a new opnca_fim()/rust_fim() parameter.
  excluded_col <- args$excluded_col
  args$excluded_col <- NULL
  if (!is.null(excluded_col) && nzchar(excluded_col)) {
    excluded_values <- as.logical(data[[excluded_col]])
    keep_rows <- is.na(excluded_values) | !excluded_values
    data <- data[keep_rows, , drop = FALSE]
  }

  # `mode = "profile"` always analyzes whichever subject is first in row
  # order (opnca_fim()/rust_fim() have no per-call "which profile" argument)
  # - the app instead lets the caller narrow `data` down to one subject's
  # rows first, via an id value the frontend's profile selector supplies.
  profile_id <- (body %||% list())$profile_id
  if (identical(args$mode, "profile") && !is.null(profile_id) && nzchar(profile_id)) {
    subset_rows <- data[[args$id]] == profile_id
    if (!any(subset_rows, na.rm = TRUE)) {
      response$status <- 400L
      return(.opnca_error_envelope("UNKNOWN_PROFILE", paste0("Profile not found: ", profile_id)))
    }
    data <- data[subset_rows, , drop = FALSE]
  }

  result <- tryCatch(do.call(opnca_fim, c(list(data = data), args)), error = function(e) e)
  if (inherits(result, "error")) {
    response$status <- 422L
    return(.opnca_error_envelope("ANALYSIS_FAILED", conditionMessage(result)))
  }

  .opnca_ok_envelope(unclass(result))
}

.opnca_route_analysis_outliers <- function(request, response, body, port, dataset_env) {
  .opnca_route_validate_host(request, port)
  missing_dataset <- .opnca_app_require_dataset(dataset_env)
  if (!is.null(missing_dataset)) {
    response$status <- 404L
    return(missing_dataset)
  }

  data <- dataset_env$data
  args <- .opnca_app_merge_args(.opnca_app_outliers_defaults(), body %||% list())
  required_cols <- c(args$id, args$time, args$concentration, args$dose, args$route,
                      args$lloq_col, args$blq_col, args$missing_col, args$excluded_col)
  missing_cols <- .opnca_app_missing_columns(data, required_cols)
  if (length(missing_cols) > 0) {
    response$status <- 400L
    return(.opnca_error_envelope(
      "UNKNOWN_COLUMN",
      paste0("Column(s) not found in the loaded dataset: ", paste(missing_cols, collapse = ", "))
    ))
  }

  args$rules <- .opnca_app_build_outlier_rules(body)
  result <- tryCatch(do.call(screen_outliers, c(list(data = data), args)), error = function(e) e)
  if (inherits(result, "error")) {
    response$status <- 422L
    return(.opnca_error_envelope("ANALYSIS_FAILED", conditionMessage(result)))
  }

  .opnca_ok_envelope(list(
    observation_outliers = result$observation_outliers,
    trajectory_outliers = result$trajectory_outliers,
    metric_outliers = result$metric_outliers,
    sensitivity_leverage = result$sensitivity_leverage,
    bias_sensitivity = result$bias_sensitivity
  ))
}

#' Build the plumber2 API used by opnca_app()
#'
#' @param dataset_env A `new.env(parent = emptyenv())` holding `$data` and
#'   `$source_label` for the currently loaded dataset.
#' @param port The port this session is bound to (for Host-header
#'   validation - the actual bind happens later, in `plumber2::api_run()`).
#' @param www_dir Directory containing the static frontend.
#' @noRd
.opnca_build_api <- function(dataset_env, port, www_dir = system.file("www", package = "opnca")) {
  plumber2::register_serializer(
    "json",
    function(...) reqres::format_json(..., auto_unbox = TRUE, null = "null"),
    mime_type = "application/json",
    default = TRUE
  )

  plumber2::api(host = "127.0.0.1") |>
    plumber2::api_statics(at = "/", path = www_dir, fallthrough = TRUE, except = "api") |>
    plumber2::api_get("/api/v1/health", function(request) {
      .opnca_route_health(request, port)
    }) |>
    plumber2::api_get("/api/v1/meta", function(request) {
      .opnca_route_meta(request, port, dataset_env)
    }) |>
    plumber2::api_get("/api/v1/datasets/demo", function(request) {
      .opnca_route_datasets_demo_list(request, port)
    }) |>
    plumber2::api_post("/api/v1/datasets/demo/<name>", function(request, response, name) {
      .opnca_route_datasets_demo_load(request, response, name, port, dataset_env)
    }) |>
    plumber2::api_post("/api/v1/datasets/upload", function(request, response, body) {
      .opnca_route_datasets_upload(request, response, body, port, dataset_env)
    }) |>
    plumber2::api_get("/api/v1/dataset/schema", function(request, response) {
      .opnca_route_dataset_schema(request, response, port, dataset_env)
    }) |>
    plumber2::api_get("/api/v1/dataset/preview", function(request, response) {
      .opnca_route_dataset_preview(request, response, port, dataset_env)
    }) |>
    plumber2::api_get("/api/v1/dataset/profiles", function(request, response) {
      .opnca_route_dataset_profiles(request, response, port, dataset_env)
    }) |>
    plumber2::api_post("/api/v1/dataset/exclude", function(request, response, body) {
      .opnca_route_dataset_exclude(request, response, body, port, dataset_env)
    }) |>
    plumber2::api_post("/api/v1/analysis/calculate", function(request, response, body) {
      .opnca_route_analysis_calculate(request, response, body, port, dataset_env)
    }) |>
    plumber2::api_post("/api/v1/analysis/terminal", function(request, response, body) {
      .opnca_route_analysis_terminal(request, response, body, port, dataset_env)
    }) |>
    plumber2::api_post("/api/v1/analysis/morphometry", function(request, response, body) {
      .opnca_route_analysis_morphometry(request, response, body, port, dataset_env)
    }) |>
    plumber2::api_post("/api/v1/analysis/fim", function(request, response, body) {
      .opnca_route_analysis_fim(request, response, body, port, dataset_env)
    }) |>
    plumber2::api_post("/api/v1/analysis/outliers", function(request, response, body) {
      .opnca_route_analysis_outliers(request, response, body, port, dataset_env)
    })
}
