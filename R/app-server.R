# The plumber2 API for opnca_app() (opnca-r issue #3). Route handlers are
# thin: each one validates input, then makes exactly one call into an
# existing exported opnca function (check_data_format(), opnca_morphometry(),
# opnca_fim()) - no reimplemented computation, matching this package's
# established "exactly one call per invocation" discipline. `/dataset/
# profiles` is the one route that makes no such call at all: it is a plain
# passthrough of already-loaded tabular data, since a concentration-time
# profile plot needs no live compute (opnca-r issue #3's own framing).
#
# Deliberately out of v1 scope (see vignette("a09-interactive-app")): a
# live-run route for opnca() itself, and any bioequivalence/outlier/
# sampling-design visualization.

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
    base_smoothing_penalty = 16.0, cohort_feature_relaxation = 0.85, correlation_length_scale = 0.20,
    prior_smoothing_scale = 0.10, mcmc_step_size = 0.12, mcmc_draws = 20L, assay_cv = 0.10,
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
# Code Generator panel - so a user can see real output for the exact
# options the generated code would use, not just the code text. Still
# exactly one call into opnca(), matching this package's own discipline.
.opnca_app_run_calculate <- function(data, body) {
  body <- body %||% list()

  col_args <- .opnca_app_merge_args(.opnca_app_calculate_column_defaults(), body)
  missing_cols <- .opnca_app_missing_columns(data, unlist(col_args, use.names = FALSE))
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

  terminal_body <- body$terminal %||% list()
  terminal_args <- .opnca_app_merge_args(.opnca_app_terminal_rule_defaults(), terminal_body)
  for (key in c("min_adjusted_r2", "min_half_life_span", "max_auc_extrapolated_pct")) {
    value <- terminal_body[[key]]
    terminal_args[[key]] <- if (is.null(value) || (is.character(value) && !nzchar(value))) NULL else as.double(value)
  }

  fit <- opnca(
    data,
    id = col_args$id, time = col_args$time, concentration = col_args$concentration,
    dose = col_args$dose, route = col_args$route,
    metrics = metrics, engine = engine, model = blq_model(blq_method),
    terminal = do.call(terminal_rules, terminal_args)
  )
  # `as.data.frame(fit)` carries ~40 provenance columns, most blank for an
  # ordinary observed-only result - the app's preview table shows just the
  # core columns, matching the CLI's own established display convention for
  # a quick-look table (docs/guide/01_getting_started.md).
  as.data.frame(fit)[, c("profile_id", "metric", "estimand", "value", "unit", "status")]
}

.opnca_app_fim_defaults <- function() {
  list(
    id = "USUBJID", time = "ACTUAL_TIME", concentration = "CONC", dose = "DOSE", route = "ROUTE",
    mode = "cohort", error_model = "lognormal", sigma = 0.10, max_iterations = 25L, min_coverage = 0.80,
    target_model = NULL
  )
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

.opnca_route_analysis_morphometry <- function(request, response, body, port, dataset_env) {
  .opnca_route_validate_host(request, port)
  missing_dataset <- .opnca_app_require_dataset(dataset_env)
  if (!is.null(missing_dataset)) {
    response$status <- 404L
    return(missing_dataset)
  }

  data <- dataset_env$data
  args <- .opnca_app_merge_args(.opnca_app_morphometry_defaults(), body %||% list())
  missing_cols <- .opnca_app_missing_columns(data, c(args$id, args$time, args$concentration, args$dose, args$route))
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
  missing_cols <- .opnca_app_missing_columns(data, c(args$id, args$time, args$concentration, args$dose, args$route))
  if (length(missing_cols) > 0) {
    response$status <- 400L
    return(.opnca_error_envelope(
      "UNKNOWN_COLUMN",
      paste0("Column(s) not found in the loaded dataset: ", paste(missing_cols, collapse = ", "))
    ))
  }

  result <- tryCatch(do.call(opnca_fim, c(list(data = data), args)), error = function(e) e)
  if (inherits(result, "error")) {
    response$status <- 422L
    return(.opnca_error_envelope("ANALYSIS_FAILED", conditionMessage(result)))
  }

  .opnca_ok_envelope(unclass(result))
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
    plumber2::api_get("/api/v1/dataset/profiles", function(request, response) {
      .opnca_route_dataset_profiles(request, response, port, dataset_env)
    }) |>
    plumber2::api_post("/api/v1/analysis/calculate", function(request, response, body) {
      .opnca_route_analysis_calculate(request, response, body, port, dataset_env)
    }) |>
    plumber2::api_post("/api/v1/analysis/morphometry", function(request, response, body) {
      .opnca_route_analysis_morphometry(request, response, body, port, dataset_env)
    }) |>
    plumber2::api_post("/api/v1/analysis/fim", function(request, response, body) {
      .opnca_route_analysis_fim(request, response, body, port, dataset_env)
    })
}
