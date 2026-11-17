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
# live-run route for opnca() itself, and any sampling-design visualization
# (outlier screening was added in issue #5, bioequivalence in issue #33).

`%||%` <- function(x, default) if (is.null(x) || (is.character(x) && length(x) == 1L && !nzchar(x))) default else x

.opnca_ok_envelope <- function(data) {
  list(ok = TRUE, data = data, error = NULL)
}

.opnca_error_envelope <- function(code, message) {
  list(ok = FALSE, data = NULL, error = list(code = code, message = message))
}

# Demo datasets bundled for the app: the concentration-time "profile" CSVs
# from inst/extdata, and the dose-proportionality metric table, which has its
# own view (see .opnca_app_demo_view()), and the two-period crossover for the
# bioequivalence view. The other bundled fixtures (C-QTc, metabolite,
# sampling-design priors) are shaped for analyses the app does not cover yet
# (the vignette's "Features not available in the app" lists them).
.opnca_app_demo_datasets <- function() {
  list(
    "theoph_sample.csv" = "Theophylline (oral, single dose)",
    "theoph_full.csv" = "Theophylline (oral, all subjects)",
    "cohort_sample.csv" = "Synthetic cohort (mixed profiles)",
    "ascending_dose_sample.csv" = "Synthetic ascending-dose study (10-200 mg, 5 cohorts)",
    "multidose_sample.csv" = "Synthetic multiple-dose regimen (Day 1 and steady state, tau = 12 h)",
    "dose_proportionality_sample.csv" = "Dose-proportionality table (exposure by dose, 5-100 mg)",
    "be_2x2_sample.csv" = "Bioequivalence: two-period crossover (6 subjects, reference and test)"
  )
}

# The view a demo is for, when it is not a concentration-time dataset: it is
# opened after loading, because the Analyze and Profiles views do not apply to it.
.opnca_app_demo_view <- function(file) {
  views <- list(
    "dose_proportionality_sample.csv" = "dose-proportionality",
    "be_2x2_sample.csv" = "bioequivalence"
  )
  views[[file]] %||% ""
}

# Dosing interval (same unit as the time column) that goes with a demo file, so
# loading it can pre-fill the Analyze view's tau. Only steady-state demos have one.
.opnca_app_demo_tau <- function(file) {
  taus <- list("multidose_sample.csv" = 12)
  taus[[file]]
}

# R-side name and load call for a bundled demo file, so generated code refers to
# the package's own data (system.file(..., package = "opnca")) under a stable,
# syntactic variable name rather than a generic "data".
.opnca_app_demo_r_name <- function(file) {
  make.names(tools::file_path_sans_ext(file))
}

# `kind` is "demo", "upload", "provided" (a data frame given to opnca_app())
# or "file" (opnca_serve()). A "file" source also carries `relpath` (where
# generated code reads it, never absolute), `format` ("csv" or "rds"), the
# file's `md5` and the launch `context`.
.opnca_app_source_info <- function(kind, file = NULL, ...) {
  c(
    list(
      kind = kind,
      file = file,
      r_name = if (identical(kind, "demo") && !is.null(file)) .opnca_app_demo_r_name(file) else "df",
      package = "opnca",
      tau = if (identical(kind, "demo")) .opnca_app_demo_tau(file) else NULL
    ),
    list(...)
  )
}

# Every load (demo, upload or the preloaded dataset) goes through here so the
# front end can tell a genuinely new dataset from an exclusion edit: load_id
# moves on each load and on nothing else.
.opnca_app_set_dataset <- function(dataset_env, data, label, source) {
  dataset_env$data <- data
  dataset_env$source_label <- label
  dataset_env$source <- source
  dataset_env$load_id <- (dataset_env$load_id %||% 0L) + 1L
  # The column the in-app exclusions were seeded from belongs to the dataset it
  # was seeded on (opnca-r#49).
  dataset_env$exclusion_seed <- NULL
  invisible(dataset_env)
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

.opnca_app_max_upload_bytes <- function(config = list()) config$max_upload_bytes %||% (5 * 1024 * 1024)

.opnca_app_read_uploaded_csv <- function(text) {
  utils::read.csv(text = text, stringsAsFactors = FALSE)
}

# A session started with lock_dataset = TRUE keeps its dataset (opnca-r#25).
.opnca_app_dataset_locked <- function(dataset_env, response) {
  if (!isTRUE(dataset_env$config$lock_dataset)) {
    return(NULL)
  }
  response$status <- 403L
  .opnca_error_envelope("DATASET_LOCKED", "This session's dataset is fixed; it cannot be replaced.")
}

.opnca_app_dataset_summary <- function(dataset_env) {
  data <- dataset_env$data
  list(
    source_label = dataset_env$source_label,
    load_id = dataset_env$load_id %||% 0L,
    loaded = !is.null(data),
    n_rows = if (is.null(data)) 0L else nrow(data),
    n_columns = if (is.null(data)) 0L else ncol(data)
  )
}

# A stable fingerprint of the loaded data (row/column counts and an MD5 of its
# canonical CSV form), recorded in the analysis record so a result can be tied
# to the exact data it came from. The app's own OPNCA_* bookkeeping columns are
# included: they change what the analysis sees.
.opnca_app_fingerprint <- function(data) {
  path <- tempfile(fileext = ".csv")
  on.exit(unlink(path), add = TRUE)
  utils::write.csv(data, path, row.names = FALSE, na = "")
  list(
    n_rows = nrow(data),
    n_columns = ncol(data),
    md5 = unname(as.character(tools::md5sum(path)))
  )
}

.opnca_route_dataset_fingerprint <- function(request, response, port, dataset_env) {
  .opnca_route_validate_host(request, port)
  missing_dataset <- .opnca_app_require_dataset(dataset_env)
  if (!is.null(missing_dataset)) {
    response$status <- 404L
    return(missing_dataset)
  }
  .opnca_ok_envelope(c(
    list(source_label = dataset_env$source_label, load_id = dataset_env$load_id %||% 0L),
    .opnca_app_fingerprint(dataset_env$data)
  ))
}

.opnca_app_schema <- function(data) {
  # `as.list()` matters here: jsonlite drops names from a plain atomic
  # vector when serializing (producing a bare JSON array), but keeps them
  # for a list (producing a column-name-keyed JSON object) - the frontend
  # looks up a column's type by name (`schema.types[col]`).
  list(
    # I(): with auto_unbox, a one-column dataset would otherwise serialize
    # `columns` as a bare string, not a one-element array.
    columns = I(names(data)),
    types = as.list(vapply(data, function(col) class(col)[1], character(1))),
    n_rows = nrow(data)
  )
}

.opnca_app_preview <- function(data, n = 10L) {
  utils::head(data, n)
}

# Build the report/schema/preview payload shared by both dataset-loading
# routes (demo selection and upload).
.opnca_app_dataset_loaded_payload <- function(data, source_label, source = NULL, load_id = NULL) {
  report <- check_data_format(data)
  list(
    source_label = source_label,
    source = source %||% .opnca_app_source_info("upload"),
    load_id = load_id %||% 0L,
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
.opnca_app_profile_records <- function(data, id_col, time_col, conc_col, dose_col = NULL, route_col = NULL, excluded_col = NULL) {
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
  if (!is.null(excluded_col) && excluded_col %in% names(data)) {
    out$excluded <- as.logical(data[[excluded_col]]) %in% TRUE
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
  .opnca_app_run_calculate_full(data, body)$results
}

# Grouping columns from a request body: any number of dataset columns (a JSON
# array, or one string), in summary order; empty means none.
.opnca_app_group_by <- function(x) {
  x <- as.character(unlist(x %||% character(0), use.names = FALSE))
  x[!is.na(x) & nzchar(x)]
}

# Column roles a session that does not guess them (`guess_roles = FALSE`, opnca-r#57) has not
# been given by a request. The routes fill an omitted role with a default column name
# (USUBJID, ACTUAL_TIME, ...), which is a guess, so such a session refuses the request
# instead. `required` roles must name a column (a blank is no choice); `present` roles must be
# in the request but may be blank, the page's explicit "none" for an optional role (the dose
# column of an analysis that does not need one). Always empty for a session that guesses.
.opnca_app_missing_roles <- function(config, body, required, present = character()) {
  if (!identical((config %||% list())$guess_roles, FALSE)) {
    return(character())
  }
  body <- body %||% list()
  given <- function(role) {
    value <- body[[role]]
    is.character(value) && length(value) == 1L && !is.na(value)
  }
  filled <- function(role) given(role) && nzchar(trimws(body[[role]]))
  c(
    required[!vapply(required, filled, logical(1))],
    setdiff(present[!vapply(present, given, logical(1))], required)
  )
}

# The 400 envelope naming the roles a request must carry.
.opnca_app_role_required_envelope <- function(missing) {
  .opnca_error_envelope(
    "ROLE_REQUIRED",
    paste0(
      "This session does not guess column roles, so the request must name each one. Not set: ",
      paste(missing, collapse = ", "), "."
    )
  )
}

# The NCA-style column roles of an analysis request: id, time, concentration and route name a
# column; dose may be blank (no dose column) but is never defaulted.
.opnca_app_nca_roles_required <- function(config, body) {
  .opnca_app_missing_roles(config, body, c("id", "time", "concentration", "route"), present = "dose")
}

# The calculate action behind the Analyze view: the per-profile results (core
# columns, with the selected grouping columns after profile_id), the grouped
# summary from summary.opnca_fit() (the same shared implementation as the CLI
# and the MCP server, so the app's statistics are the package's), and the
# grouping columns used.
# The optional observation roles and BLQ rules an analysis request may carry
# (opnca-r#29), as opnca() arguments. A role that is absent or "" is left out;
# the BLQ rules default to opnca()'s own defaults.
# What a session that requires an explicit choice (`require_blq_rules` or
# `require_explicit_settings` of opnca_serve()) has not been given: the three
# BLQ rules, in the order of opnca()'s arguments, and, only when every setting is
# required, the BLQ method (`blq_method`). `method = FALSE` leaves the method out,
# for an analysis that takes no BLQ method (the outlier screening). Always empty
# for a session without the requirement. A value counts as given only when the
# request names a real one: "" is not a choice.
.opnca_app_unset_settings <- function(config, body, method = TRUE) {
  unset <- character()
  if (isTRUE(config$require_blq_rules)) {
    rules <- c("blq_predose", "blq_postdose", "blq_terminal")
    given <- vapply(rules, function(rule) {
      value <- body[[rule]]
      is.character(value) && length(value) == 1L && !is.na(value) && value %in% .opnca_app_blq_rules()
    }, logical(1))
    unset <- rules[!given]
  }
  if (method && isTRUE(config$require_explicit_settings)) {
    value <- body[["blq_method"]]
    if (!(is.character(value) && length(value) == 1L && !is.na(value) && value %in% .opnca_app_blq_methods())) {
      unset <- c(unset, "blq_method")
    }
  }
  # The unit labels (opnca-r#56): declared by the preset or named by the request. A request
  # without `units` in a session that requires them has not chosen any, so the default
  # labels are never assumed. (A request that names the default words has chosen them.)
  c(unset, .opnca_app_unset_units(config, body))
}

# "units" when the session requires the labels to be chosen and this request has not chosen
# any (no preset `units`, none in the request), else nothing.
.opnca_app_unset_units <- function(config, body) {
  if (isTRUE(config$require_explicit_units) && is.null(config$preset_units) && is.null((body %||% list())[["units"]])) {
    "units"
  } else {
    character()
  }
}

# The 400 envelope naming what is unset. A session that requires every setting
# answers SETTINGS_REQUIRED; one that requires only the rules keeps answering
# BLQ_RULES_REQUIRED, as it always has.
.opnca_app_settings_required_envelope <- function(config, unset) {
  explicit <- isTRUE(config$require_explicit_settings)
  has_units <- "units" %in% unset
  has_other <- length(setdiff(unset, "units")) > 0L
  # A session that requires only the unit labels answers UNITS_REQUIRED.
  code <- if (explicit) "SETTINGS_REQUIRED" else if (has_other || !has_units) "BLQ_RULES_REQUIRED" else "UNITS_REQUIRED"
  what <- if (explicit) {
    "analysis settings"
  } else if (has_other && has_units) {
    "BLQ rules and unit labels"
  } else if (has_units) {
    "unit labels (units: concentration, time and dose)"
  } else {
    "BLQ rules"
  }
  .opnca_error_envelope(
    code,
    paste0("This session needs the ", what, " chosen explicitly. Not set: ", paste(unset, collapse = ", "), ".")
  )
}

# The 400 answer for a request that lacks them, or NULL.
.opnca_app_blq_rules_required <- function(response, dataset_env, body, method = TRUE) {
  unset <- .opnca_app_unset_settings(dataset_env$config, body, method = method)
  if (length(unset) == 0L) {
    return(NULL)
  }
  response$status <- 400L
  .opnca_app_settings_required_envelope(dataset_env$config, unset)
}

# A numeric BLQ or missing flag column holds 0 or 1. opnca() reads these columns
# with as.logical(), which turns every other number into TRUE (as.logical(2) is
# TRUE), so a 2 would silently mean "BLQ". Logical columns and NAs are checked
# elsewhere; this finds the numbers that are neither 0 nor 1 (opnca-r#46).
.opnca_app_odd_flag_numbers <- function(raw) {
  if (!is.numeric(raw)) {
    return(logical(length(raw)))
  }
  !is.na(raw) & !(raw %in% c(0, 1))
}

# The message for the first flag column of the request that has such a number, or NULL.
.opnca_app_odd_flag_problem <- function(data, cols) {
  for (role in names(cols)) {
    odd <- .opnca_app_odd_flag_numbers(data[[cols[[role]]]])
    if (any(odd)) {
      return(paste0(
        "The ", toupper(role), " column '", cols[[role]], "' has ", sum(odd), " numeric value(s) that are not 0 or 1 ",
        "(e.g. ", format(data[[cols[[role]]]][which(odd)[1]]), "). opnca() would read each as TRUE; ",
        "make a 0/1 or logical column and map that one."
      ))
    }
  }
  NULL
}

# The caller-declared unit labels of a request (opnca-r#32): the optional `units` object
# {concentration, time, dose}. Absent means opnca()'s defaults; anything present must name all
# three roles and pass the same validation as opnca_units(), so a bad label is a clear error
# before any calculation. Labels only: nothing is converted.
.opnca_app_units <- function(body) {
  value <- (body %||% list())[["units"]]
  if (is.null(value)) {
    return(opnca_units())
  }
  .opnca_check_units(value)
}

# The unit labels a request runs with, given the session (opnca-r#56). Returns
# list(body, units, source), `body` being the request with `units` set to the labels used
# (so the routes below read them unchanged), or list(error = list(code, message)).
#   - A bad label is INVALID_UNITS, on every route.
#   - A session whose preset declares `units` runs with exactly those labels; a request that
#     names different ones is refused (UNITS_LOCKED), never silently overridden. A request that
#     names none, or the same ones, runs with the preset's.
#   - Otherwise the request's labels, or opnca()'s defaults when it names none.
# `source` says where the labels came from: "preset", "page" (named by the request) or
# "default" (opnca()'s labels: none named, or the default words named in a session that does
# not require an explicit choice, where typing them cannot be told from leaving them).
# Labels only; nothing is converted.
.opnca_app_resolve_units <- function(config, body) {
  body <- body %||% list()
  roles <- c("concentration", "time", "dose")
  preset <- config$preset_units
  named <- body[["units"]]
  checked <- NULL
  if (!is.null(named)) {
    checked <- tryCatch(.opnca_check_units(named), error = function(e) e)
    if (inherits(checked, "error")) {
      return(list(error = list(code = "INVALID_UNITS", message = conditionMessage(checked))))
    }
  }
  if (!is.null(preset)) {
    if (!is.null(checked) && !identical(unclass(checked)[roles], preset[roles])) {
      return(list(error = list(
        code = "UNITS_LOCKED",
        message = paste0(
          "This session's unit labels are set by the launcher (concentration ", preset$concentration,
          ", time ", preset$time, ", dose ", preset$dose, ") and cannot be changed."
        )
      )))
    }
    units <- .opnca_check_units(preset)
    source <- "preset"
  } else {
    units <- checked %||% opnca_units()
    source <- if (is.null(checked)) {
      "default"
    } else if (!isTRUE(config$require_explicit_units) && .opnca_units_are_default(checked)) {
      "default"
    } else {
      "page"
    }
  }
  body$units <- unclass(units)[roles]
  list(body = body, units = units, source = source)
}

# The 400 answer for a request whose units are refused, or NULL (and the resolved list).
.opnca_app_units_error_envelope <- function(resolved) {
  .opnca_error_envelope(resolved$error$code, resolved$error$message)
}

.opnca_app_observation_args <- function(data, body) {
  roles <- c("nominal_time", "infusion_duration", "lloq", "blq", "missing")
  cols <- list()
  for (role in roles) {
    value <- body[[role]]
    if (!is.null(value) && is.character(value) && length(value) == 1L && nzchar(value)) {
      cols[[role]] <- value
    }
  }
  missing_cols <- .opnca_app_missing_columns(data, unlist(cols, use.names = FALSE))
  if (length(missing_cols) > 0) {
    stop(paste0("Column(s) not found in the loaded dataset: ", paste(missing_cols, collapse = ", ")), call. = FALSE)
  }
  odd_flags <- .opnca_app_odd_flag_problem(data, cols[intersect(names(cols), c("blq", "missing"))])
  if (!is.null(odd_flags)) {
    stop(odd_flags, call. = FALSE)
  }
  defaults <- formals(opnca)[c("blq_predose", "blq_postdose", "blq_terminal")]
  rules <- lapply(names(defaults), function(rule) {
    value <- body[[rule]] %||% defaults[[rule]]
    if (!is.character(value) || length(value) != 1L || !(value %in% .opnca_app_blq_rules())) {
      stop(paste0("`", rule, "` must be one of ", paste(.opnca_app_blq_rules(), collapse = ", "), "."), call. = FALSE)
    }
    value
  })
  names(rules) <- names(defaults)
  c(cols, rules)
}

# Dosing interval: `tau_column` names a column; otherwise `tau` is blank (none),
# a number, or text naming a column (kept for older clients).
.opnca_app_tau_arg <- function(data, body) {
  tau_column <- body[["tau_column"]]
  if (is.character(tau_column) && length(tau_column) == 1L && nzchar(tau_column)) {
    if (!(tau_column %in% names(data))) {
      stop(paste0("Column(s) not found in the loaded dataset: ", tau_column), call. = FALSE)
    }
    return(tau_column)
  }
  tau <- body[["tau"]]
  if (is.character(tau)) {
    tau <- if (!nzchar(trimws(tau))) NULL else if (tau %in% names(data)) tau else suppressWarnings(as.numeric(tau))
  }
  if (length(tau) == 1L && is.numeric(tau) && is.na(tau)) {
    stop("The dosing interval (tau) must be a positive number or a column name.", call. = FALSE)
  }
  tau
}

.opnca_app_run_calculate_full <- function(data, body) {
  body <- body %||% list()

  col_args <- .opnca_app_merge_args(.opnca_app_calculate_column_defaults(), body)
  excluded_col <- body$excluded
  # A body without `grouping` is the older single-tuple request (`group_by`); either way
  # the plan below decides the columns opnca() groups by and the views to summarise.
  legacy_group_by <- if (is.null(body$grouping)) .opnca_app_group_by(body$group_by) else character(0)
  missing_cols <- .opnca_app_missing_columns(data, c(unlist(col_args, use.names = FALSE), excluded_col, legacy_group_by))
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
  tau <- .opnca_app_tau_arg(data, body)
  observation <- .opnca_app_observation_args(data, body)
  units <- .opnca_app_units(body)
  plan <- .opnca_app_grouping_plan(data, body, col_args)
  group_by <- plan$union

  fit <- do.call(opnca, c(
    list(
      data,
      id = col_args$id, time = col_args$time, concentration = col_args$concentration,
      dose = col_args$dose, route = col_args$route,
      excluded = if (is.null(excluded_col) || !nzchar(excluded_col)) NULL else excluded_col,
      tau = tau,
      metrics = metrics, engine = engine, model = blq_model(blq_method),
      terminal = .opnca_app_build_terminal_rules(body$terminal),
      group_by = if (length(group_by)) group_by else NULL,
      units = units
    ),
    observation
  ))
  # `as.data.frame(fit)` carries ~40 provenance columns, most blank for an
  # ordinary observed-only result - the app's preview table shows just the
  # core columns, matching the CLI's own established display convention for
  # a quick-look table (docs/guide/01_getting_started.md).
  results <- as.data.frame(fit)[, c("profile_id", group_by, "metric", "estimand", "value", "unit", "status")]
  # One fit, one summary per usable view (`summary(fit, by = )`); switching views in the
  # app never calls opnca() again.
  by_view <- .opnca_app_grouping_summaries(fit, plan)
  plan$views <- by_view$views
  list(
    results = results,
    # The default view's rows (for a legacy request, the full-tuple summary as before).
    summary = by_view$summaries[[plan$default]],
    group_by = group_by,
    plan = plan,
    summaries = by_view$summaries,
    profile_groups = by_view$profile_groups,
    fit = fit,
    metrics = metrics
  )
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
.opnca_app_terminal_profile <- function(pid, times, conc, excluded, results, cand, terminal, detail) {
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
  excluded <- excluded[ord]
  # Excluded observations stay in the returned points (so the plot can show
  # them struck out) but take no part in the fit: never eligible, and not
  # considered when locating Cmax for `exclude_tmax`.
  eligible <- is.finite(times) & is.finite(conc) & conc > 0 & !excluded
  if (isTRUE(terminal$exclude_tmax) && any(is.finite(conc) & !excluded)) {
    tmax <- times[which.max(ifelse(is.finite(conc) & !excluded, conc, -Inf))]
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
  if (all(excluded)) {
    reason <- "Every observation of this profile is excluded."
  }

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
    out$points <- data.frame(
      time = times, concentration = conc, excluded = excluded, eligible = eligible, used = used
    )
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

  profile_id <- body$profile_id
  detail <- !is.null(profile_id) && nzchar(profile_id)
  if (detail) {
    data <- data[as.character(data[[col_args$id]]) == profile_id, , drop = FALSE]
    if (nrow(data) == 0L) {
      stop(paste0("Profile '", profile_id, "' has no rows to fit."), call. = FALSE)
    }
  }
  # Excluded rows are withheld from the engine (which is what an analysis
  # using the same excluded column does) but kept for display.
  is_excluded <- if (is.null(excluded_col)) rep(FALSE, nrow(data)) else as.logical(data[[excluded_col]]) %in% TRUE
  full_data <- data
  data <- data[!is_excluded, , drop = FALSE]
  if (nrow(data) == 0L) {
    stop("Every row of the selection is excluded.", call. = FALSE)
  }

  terminal <- .opnca_app_build_terminal_rules(body$terminal)
  # The same observation roles and BLQ rules as the analysis, so the profile
  # viewer's terminal fit agrees with the Results.
  observation <- .opnca_app_observation_args(data, body)
  fit <- do.call(opnca, c(
    list(
      data,
      id = col_args$id, time = col_args$time, concentration = col_args$concentration,
      dose = col_args$dose, route = col_args$route,
      metrics = c("lambda_z", "half_life", "terminal_span", "pct_auc_extrapolated"),
      engine = body$engine %||% "tensor",
      model = blq_model(body$blq_method %||% "conventional"),
      terminal = terminal,
      units = .opnca_app_units(body)
    ),
    observation
  ))
  results <- as.data.frame(fit)
  cand <- terminal_candidates(fit)

  ids <- as.character(full_data[[col_args$id]])
  times <- as.double(full_data[[col_args$time]])
  conc <- as.double(full_data[[col_args$concentration]])
  profiles <- lapply(unique(ids), function(pid) {
    rows <- ids == pid
    .opnca_app_terminal_profile(pid, times[rows], conc[rows], is_excluded[rows], results, cand, terminal, detail)
  })
  list(profiles = profiles)
}

# "a, b, c and 4 more" for a finding's profile list.
.opnca_app_qc_ids <- function(ids, max_shown = 5L) {
  ids <- unique(as.character(ids))
  shown <- paste(utils::head(ids, max_shown), collapse = ", ")
  if (length(ids) > max_shown) {
    shown <- paste0(shown, " and ", length(ids) - max_shown, " more")
  }
  shown
}

# Pre-analysis data checks behind the Data view's "Data checks" card. Pure
# inspection - nothing is transformed and no engine call is made. Findings
# carry a severity: "error" means opnca() cannot give a meaningful answer for
# the data as mapped (the UI blocks running the analysis), "warning" means it
# will run but a result may be missing or suspect, "info" is context.
.opnca_app_qc <- function(data, id, time, concentration, dose = NULL, route = NULL, excluded = NULL, group_by = NULL,
                          nominal_time = NULL, infusion_duration = NULL, lloq = NULL, blq = NULL, missing = NULL) {
  findings <- list()
  add <- function(severity, code, message, profiles = NULL, view = NULL) {
    findings[[length(findings) + 1L]] <<- list(
      severity = severity, code = code, message = message,
      profiles = if (is.null(profiles)) NULL else utils::head(unique(as.character(profiles)), 20L),
      view = view
    )
  }
  not_number <- function(raw, num) {
    is.na(num) & !is.na(raw) & nzchar(trimws(as.character(raw)))
  }

  ids <- as.character(data[[id]])
  raw_time <- data[[time]]
  raw_conc <- data[[concentration]]
  t_num <- suppressWarnings(as.numeric(raw_time))
  c_num <- suppressWarnings(as.numeric(raw_conc))

  bad_time <- not_number(raw_time, t_num)
  if (any(bad_time)) {
    add("error", "time_not_numeric", paste0(
      sum(bad_time), " time value(s) are not numbers (e.g. '", as.character(raw_time[which(bad_time)[1]]),
      "'). Time must be elapsed time in a single unit, not a clock time."
    ))
  }
  if (any(is.na(t_num) & !bad_time)) {
    add("error", "time_missing", paste0(sum(is.na(t_num) & !bad_time), " row(s) have no time value."),
      ids[is.na(t_num) & !bad_time])
  }
  bad_conc <- not_number(raw_conc, c_num)
  if (any(bad_conc)) {
    add("warning", "conc_not_numeric", paste0(
      sum(bad_conc), " concentration value(s) are not numbers (e.g. '", as.character(raw_conc[which(bad_conc)[1]]),
      "') and will be treated as missing. Below-quantification results need an LLOQ or BLQ column to be handled explicitly."
    ), ids[bad_conc])
  }
  if (any(is.na(c_num) & !bad_conc)) {
    add("warning", "conc_missing", paste0(sum(is.na(c_num) & !bad_conc), " row(s) have a missing concentration."),
      ids[is.na(c_num) & !bad_conc])
  }
  if (any(c_num < 0, na.rm = TRUE)) {
    add("error", "conc_negative", paste0(sum(c_num < 0, na.rm = TRUE), " negative concentration(s)."), ids[which(c_num < 0)])
  }

  by_id <- split(seq_along(ids), ids)
  # A row flagged excluded is out of the analysis: it cannot make a profile usable, supply its
  # dose or route, or be a duplicate of a retained sample. The checks below read retained rows
  # only; a profile with no retained row is reported once, as excluded, and nothing else about
  # it is (it has no data to judge).
  retained <- if (is.null(excluded)) rep(TRUE, length(ids)) else !(as.logical(data[[excluded]]) %in% TRUE)
  by_id_all <- by_id
  by_id <- lapply(by_id, function(i) i[retained[i]])
  all_excluded <- names(by_id)[lengths(by_id) == 0L]
  by_id <- by_id[lengths(by_id) > 0L]
  if (length(all_excluded) > 0L) {
    add("info", "profile_all_excluded", paste0(
      length(all_excluded), " profile(s) have every row flagged as excluded, so they are left out of the analysis and of every cohort count: ",
      .opnca_app_qc_ids(all_excluded), "."
    ), all_excluded)
  }
  usable <- vapply(by_id, function(i) sum(is.finite(t_num[i]) & is.finite(c_num[i]) & c_num[i] > 0), integer(1))
  none <- names(by_id)[usable == 0L]
  few <- setdiff(names(by_id)[usable < 3L], none)
  if (length(none) > 0L) {
    add("warning", "no_positive_conc", paste0(
      length(none), " profile(s) have no positive concentration, so no exposure can be calculated: ",
      .opnca_app_qc_ids(none), "."
    ), none)
  }
  if (length(few) > 0L) {
    add("warning", "too_few_points", paste0(
      length(few), " profile(s) have fewer than three positive concentrations, so no terminal phase (half-life) is possible: ",
      .opnca_app_qc_ids(few), "."
    ), few)
  }

  dup <- retained & duplicated(data.frame(id = ids, time = t_num, keep = retained, stringsAsFactors = FALSE)) & is.finite(t_num)
  if (any(dup)) {
    add("warning", "duplicate_times", paste0(
      sum(dup), " row(s) repeat a time already present in the same profile: ", .opnca_app_qc_ids(ids[dup]), "."
    ), ids[dup])
  }
  unsorted <- names(by_id)[vapply(by_id, function(i) is.unsorted(t_num[i], na.rm = TRUE), logical(1))]
  if (length(unsorted) > 0L) {
    add("info", "time_not_sorted", paste0(
      length(unsorted), " profile(s) are not in time order in the file; they are sorted before analysis: ",
      .opnca_app_qc_ids(unsorted), "."
    ), unsorted)
  }

  if (!is.null(dose)) {
    d_num <- suppressWarnings(as.numeric(data[[dose]]))
    bad_dose <- retained & (is.na(d_num) | d_num <= 0)
    if (any(bad_dose)) {
      add("warning", "dose_invalid", paste0(
        sum(bad_dose), " row(s) have a missing or non-positive dose; dose-based parameters (clearance, volume) will be unavailable for those profiles."
      ), ids[bad_dose])
    }
    varying <- names(by_id)[vapply(by_id, function(i) length(unique(d_num[i][is.finite(d_num[i])])) > 1L, logical(1))]
    if (length(varying) > 0L) {
      add("warning", "dose_varies", paste0(
        length(varying), " profile(s) have more than one dose value: ", .opnca_app_qc_ids(varying), ". ",
        "The Dose grouping view is unavailable."
      ), varying, view = "dose")
    }
  }
  # The route is required (it decides which parameters can be estimated) and is
  # read from each profile's earliest retained row, so these are errors: opnca() would
  # refuse the data.
  accepted <- .opnca_route_accepted_text()
  if (is.null(route) || !(route %in% names(data))) {
    add("error", "route_unmapped", paste0(
      "No route column is mapped. opnca needs the administration route of every profile; add a column holding one of: ",
      accepted, " (case-insensitive), then map it as Route."
    ))
  } else {
    r <- as.character(data[[route]])
    candidates <- which(retained)
    ord <- candidates[order(t_num[candidates], candidates)]
    first <- logical(length(ids))
    first[ord[!duplicated(ids[ord])]] <- TRUE
    blank <- first & (is.na(r) | !nzchar(trimws(r)))
    if (any(blank)) {
      add("error", "route_missing", paste0(
        sum(blank), " profile(s) have no route value. Every profile needs one of: ", accepted, "."
      ), ids[blank])
    }
    by_route <- names(by_id)[vapply(by_id, function(i) length(unique(trimws(r[i][!is.na(r[i]) & nzchar(trimws(r[i]))]))) > 1L, logical(1))]
    if (length(by_route) > 0L) {
      add("warning", "route_varies", paste0(
        length(by_route), " profile(s) have more than one route value: ", .opnca_app_qc_ids(by_route), ". ",
        "opnca reads each profile's route from its earliest retained row. The Route grouping view is unavailable."
      ), by_route, view = "route")
    }
    known <- .opnca_route_normalise(unlist(.opnca_route_values(), use.names = FALSE))
    unknown <- first & !blank & !(.opnca_route_normalise(r) %in% known)
    if (any(unknown)) {
      shown <- utils::head(unique(r[unknown]), 5L)
      add("error", "route_unrecognised", paste0(
        "Route value(s) opnca does not recognise: ", paste0("'", shown, "'", collapse = ", "),
        if (length(unique(r[unknown])) > 5L) ", ..." else "",
        ". Recode to one of: ", accepted, "."
      ), ids[unknown])
    }
  }
  # Grouping columns: the core decides (the same rule opnca(group_by = ) applies);
  # the listed profiles compare the values as numbers where they are numbers.
  for (g in group_by) {
    text <- .opnca_group_text(data[[g]])
    check <- tryCatch(rust_profile_groups(ids, g, list(text)), error = function(e) e)
    v <- trimws(text)
    v[v %in% c("", "NA")] <- NA
    num <- suppressWarnings(as.numeric(v))
    key <- ifelse(is.na(v), "<missing>", ifelse(is.finite(num), paste0("n:", sprintf("%.15g", num)), paste0("s:", v)))
    if (inherits(check, "error") && !grepl("not constant within profile", conditionMessage(check), fixed = TRUE)) {
      add("error", "group_invalid", paste0("Grouping column '", g, "' cannot be used: ", conditionMessage(check)))
    } else if (inherits(check, "error")) {
      varying <- names(by_id_all)[vapply(by_id_all, function(i) length(unique(key[i])) > 1L, logical(1))]
      add("error", "group_inconsistent", paste0(
        "Grouping column '", g, "' changes within ", max(length(varying), 1L), " profile(s)",
        if (length(varying)) paste0(": ", .opnca_app_qc_ids(varying)) else "",
        ". A grouping value must be constant within a profile; map a subject ID that separates the profiles or correct the data."
      ), varying)
    } else {
      absent <- names(by_id_all)[vapply(by_id_all, function(i) all(is.na(v[i])), logical(1))]
      if (length(absent) > 0L) {
        add("warning", "group_missing", paste0(
          length(absent), " profile(s) have no '", g, "' value; they are shown as their own (missing) group: ",
          .opnca_app_qc_ids(absent), "."
        ), absent)
      }
    }
  }
  if (!is.null(excluded)) {
    n_excl <- sum(as.logical(data[[excluded]]) %in% TRUE)
    if (n_excl > 0L) {
      add("info", "rows_excluded", paste0(n_excl, " row(s) are flagged as excluded and are left out of the analysis."))
    }
  }
  # Optional observation roles (opnca-r#29), checked the way opnca() reads
  # them: numbers through as.double(), state flags through as.logical().
  for (role in c("nominal_time", "infusion_duration", "lloq")) {
    col <- get(role)
    if (is.null(col)) next
    raw <- data[[col]]
    num <- suppressWarnings(as.double(raw))
    bad <- not_number(raw, num)
    if (any(bad)) {
      add("error", paste0(role, "_not_numeric"), paste0(
        "The ", gsub("_", " ", role), " column '", col, "' has ", sum(bad), " value(s) that are not numbers (e.g. '",
        as.character(raw[which(bad)[1]]), "')."
      ), ids[bad])
    }
  }
  for (role in c("blq", "missing")) {
    col <- get(role)
    if (is.null(col)) next
    raw <- data[[col]]
    flag <- if (is.character(raw) || is.factor(raw)) as.logical(as.character(raw)) else as.logical(raw)
    text <- trimws(as.character(raw))
    # opnca() reads these columns with as.logical() and needs TRUE or FALSE in
    # every row: a blank or NA is as unusable as "Y". Nothing is converted for
    # the user (an ADaM "Y"/"" flag is not guessed to mean TRUE/FALSE).
    blank <- is.na(raw) | !nzchar(text)
    # as.logical(2) is TRUE: a number other than 0 or 1 would silently mean "flagged"
    other <- (is.na(flag) & !blank) | .opnca_app_odd_flag_numbers(raw)
    bad <- other | blank
    if (any(bad)) {
      seen <- if (any(other)) {
        paste0("e.g. '", as.character(raw[which(other)[1]]), "'", if (any(blank)) paste0("; ", sum(blank), " blank or missing") else "")
      } else {
        "all blank or missing"
      }
      add("error", paste0(role, "_not_logical"), paste0(
        "The ", toupper(role), " column '", col, "' must hold TRUE/FALSE (or 1/0) in every row; ", sum(bad),
        " value(s) are neither (", seen, "). ",
        "opnca() does not convert other values: make a logical column first, for example ",
        "df$", col, " <- df$", col, " == \"Y\", and map that column."
      ), ids[bad])
    }
  }
  if (!is.null(lloq)) {
    lloq_num <- suppressWarnings(as.double(data[[lloq]]))
    varying <- names(by_id)[vapply(by_id, function(i) length(unique(lloq_num[i][!is.na(lloq_num[i])])) > 1L, logical(1))]
    if (length(varying) > 0L) {
      add("warning", "lloq_varies", paste0(
        "The LLOQ changes within ", length(varying), " profile(s): ", .opnca_app_qc_ids(varying),
        ". Each observation is compared with its own LLOQ; check that this is intended."
      ), varying)
    }
    if (!is.null(blq)) {
      flag <- as.logical(if (is.character(data[[blq]])) as.character(data[[blq]]) else data[[blq]])
      above <- flag %in% TRUE & is.finite(c_num) & is.finite(lloq_num) & c_num > lloq_num
      if (any(above)) {
        add("warning", "blq_above_lloq", paste0(
          sum(above), " row(s) are flagged BLQ but their concentration is above the LLOQ."
        ), ids[above])
      }
    }
  }
  if (length(by_id) == 1L) {
    add("info", "single_profile", "The dataset has a single profile; summary statistics need several.")
  }

  # Sparse designs (a handful of samples per subject) cannot support a
  # terminal phase at all; say so once instead of leaving it to look like a
  # per-profile failure.
  n_capable <- sum(usable >= 3L)
  if (length(by_id) > 0L && n_capable == 0L) {
    add("info", "sparse_sampling", paste0(
      "No profile has three or more positive concentrations, so a terminal phase (half-life, AUCinf and the ",
      "parameters that depend on them) cannot be estimated. Exposure parameters such as Cmax and AUClast are unaffected."
    ))
  }

  counts <- lengths(by_id)
  list(
    summary = list(
      n_terminal_capable = n_capable,
      n_rows = nrow(data),
      # Profiles in the loaded data, as before; `n_profiles_excluded` of them have no retained
      # row. The observation counts below are over retained rows of the other profiles.
      n_subjects = length(by_id_all),
      n_profiles_excluded = length(all_excluded),
      obs_min = if (length(counts)) min(counts) else NA_integer_,
      obs_median = if (length(counts)) .opnca_app_median(counts) else NA_real_,
      obs_max = if (length(counts)) max(counts) else NA_integer_,
      time_min = if (any(is.finite(t_num))) min(t_num, na.rm = TRUE) else NA_real_,
      time_max = if (any(is.finite(t_num))) max(t_num, na.rm = TRUE) else NA_real_,
      n_missing_concentration = sum(is.na(c_num))
    ),
    grouping = list(eligibility = .opnca_app_grouping_eligibility(data, ids, dose, route, group_by)),
    findings = findings
  )
}

# median() without importing stats (which the package does not declare).
.opnca_app_median <- function(x) {
  x <- sort(x)
  n <- length(x)
  if (n %% 2L == 1L) x[(n + 1L) %/% 2L] else mean(x[n / 2L + 0:1])
}

.opnca_app_fim_defaults <- function() {
  list(
    id = "USUBJID", time = "ACTUAL_TIME", concentration = "CONC", dose = "DOSE", route = "ROUTE",
    infusion_duration = NULL, lloq = NULL, excluded_col = NULL,
    mode = "cohort", error_model = "lognormal", sigma = 0.10, sigma_add = 0.0, sigma_prop = 0.0,
    target_model = NULL, top_k = 0L, max_iterations = 25L, tolerance = 1e-4, min_coverage = 0.80, delta_gic = 2.0,
    iiv_min_subjects = 6L, iiv_alpha = 0.05, iiv_min_i_squared = 25.0, iiv_min_variability = 10.0,
    export_ie = TRUE
  )
}

.opnca_app_outliers_defaults <- function() {
  # The BLQ rules are screen_outliers()'s own defaults; a request's values reach it
  # (opnca-r#46: a session that requires them used to run on these silently).
  rules <- formals(screen_outliers)[c("blq_predose", "blq_postdose", "blq_terminal")]
  c(list(
    id = "USUBJID", time = "ACTUAL_TIME", concentration = "CONC", dose = "DOSE", route = "ROUTE",
    lloq_col = NULL, blq_col = NULL, missing_col = NULL, excluded_col = NULL,
    scale = "identity", trajectory_quantile = 0.90, metrics = c("auclast", "cmax"),
    run_observation = TRUE, run_trajectory = TRUE, run_metric = TRUE,
    loto_sensitivity = TRUE, bias_sensitivity = TRUE, engine = "tensor"
  ), lapply(rules, eval, envir = environment(screen_outliers)))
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
      # An empty value is the NULL rule (that rule off). `values[key] <- list(NULL)` keeps the
      # entry: `values[[key]] <- NULL` would delete it, and point_outlier_rules() would then
      # fall back to its default and silently run the rule the user turned off.
      values[key] <- list(if (is.null(value) || (is.character(value) && !nzchar(value))) NULL else as.double(value))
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

# The ids the page's guidance hook answers to (inst/www/embed.js, opnca-r#63),
# listed on health so an embedding launcher can check the version it runs.
# Must match TARGETS and CONDITIONS in embed.js and the data-target markup in
# index.html; test-app-guidance.R checks all three.
.opnca_app_guidance <- function() {
  list(
    version = 1L,
    targets = I(c("opnca.nav.export", "opnca.export.save")),
    conditions = I("opnca.run.saved")
  )
}

.opnca_route_health <- function(request, port) {
  .opnca_route_validate_host(request, port)
  .opnca_ok_envelope(list(status = "ok", guidance = .opnca_app_guidance()))
}

.opnca_route_meta <- function(request, port, dataset_env) {
  .opnca_route_validate_host(request, port)
  .opnca_ok_envelope(c(
    list(
      package_version = as.character(utils::packageVersion("opnca")),
      config = .opnca_app_public_config(dataset_env$config %||% list()),
      source = dataset_env$source,
      context = dataset_env$source$context
    ),
    .opnca_app_dataset_summary(dataset_env)
  ))
}

.opnca_route_datasets_demo_list <- function(request, port) {
  .opnca_route_validate_host(request, port)
  demos <- .opnca_app_demo_datasets()
  .opnca_ok_envelope(list(datasets = data.frame(
    name = names(demos), label = unlist(demos, use.names = FALSE),
    view = vapply(names(demos), .opnca_app_demo_view, "", USE.NAMES = FALSE),
    stringsAsFactors = FALSE
  )))
}

.opnca_route_datasets_demo_load <- function(request, response, name, port, dataset_env) {
  .opnca_route_validate_host(request, port)
  locked <- .opnca_app_dataset_locked(dataset_env, response)
  if (!is.null(locked)) {
    return(locked)
  }

  data <- .opnca_app_load_demo_dataset(name)
  if (is.null(data)) {
    response$status <- 404L
    return(.opnca_error_envelope("UNKNOWN_DATASET", paste0("No demo dataset named '", name, "'.")))
  }
  .opnca_app_set_dataset(dataset_env, data, paste0("demo: ", name), .opnca_app_source_info("demo", name))
  .opnca_ok_envelope(.opnca_app_dataset_loaded_payload(
    data, dataset_env$source_label, dataset_env$source, dataset_env$load_id
  ))
}

.opnca_route_datasets_upload <- function(request, response, body, port, dataset_env) {
  .opnca_route_validate_host(request, port)
  locked <- .opnca_app_dataset_locked(dataset_env, response)
  if (!is.null(locked)) {
    return(locked)
  }

  # A missing Content-Length header (get_header() returns NULL) makes
  # as.numeric() produce a zero-length vector, not NA - guard with
  # length() first, since `logical(0) && ...` errors rather than
  # evaluating false. Best-effort: an unknown/unparseable length just
  # skips this check rather than blocking the upload.
  content_length <- suppressWarnings(as.numeric(request$get_header("Content-Length")))
  if (length(content_length) == 1 && !is.na(content_length) && content_length > .opnca_app_max_upload_bytes(dataset_env$config)) {
    response$status <- 413L
    return(.opnca_error_envelope("UPLOAD_TOO_LARGE", "Uploaded file exceeds the size limit."))
  }

  data <- tryCatch(.opnca_app_read_uploaded_csv(body), error = function(e) NULL)
  if (is.null(data) || nrow(data) == 0L) {
    response$status <- 400L
    return(.opnca_error_envelope("INVALID_CSV", "The uploaded file could not be parsed as CSV."))
  }

  .opnca_app_set_dataset(dataset_env, data, "uploaded file", .opnca_app_source_info("upload"))
  .opnca_ok_envelope(.opnca_app_dataset_loaded_payload(
    data, dataset_env$source_label, dataset_env$source, dataset_env$load_id
  ))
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
  .opnca_ok_envelope(.opnca_app_dataset_loaded_payload(
    dataset_env$data, dataset_env$source_label, dataset_env$source, dataset_env$load_id
  ))
}

.opnca_route_dataset_qc <- function(request, response, port, dataset_env) {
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
  optional <- function(name) if (is.null(q[[name]]) || !nzchar(q[[name]])) NULL else q[[name]]
  dose_col <- optional("dose")
  route_col <- optional("route")
  excluded_col <- optional("excluded")
  # Grouping columns arrive comma-separated (?group_by=COHORT,ARM).
  group_cols <- if (is.null(q$group_by) || !nzchar(q$group_by)) NULL else strsplit(q$group_by, ",", fixed = TRUE)[[1L]]
  observation_roles <- c("nominal_time", "infusion_duration", "lloq", "blq", "missing")
  observation <- lapply(observation_roles, optional)
  names(observation) <- observation_roles

  missing_cols <- .opnca_app_missing_columns(
    data, c(id_col, time_col, conc_col, dose_col, route_col, excluded_col, group_cols, unlist(observation, use.names = FALSE))
  )
  if (length(missing_cols) > 0) {
    response$status <- 400L
    return(.opnca_error_envelope(
      "UNKNOWN_COLUMN",
      paste0("Column(s) not found in the loaded dataset: ", paste(missing_cols, collapse = ", "))
    ))
  }
  .opnca_ok_envelope(do.call(.opnca_app_qc, c(
    list(data, id_col, time_col, conc_col, dose_col, route_col, excluded_col, group_cols),
    observation
  )))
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
  excluded_col <- if (is.null(q$excluded) || !nzchar(q$excluded)) NULL else q$excluded

  missing_cols <- .opnca_app_missing_columns(data, c(id_col, time_col, conc_col, excluded_col))
  if (length(missing_cols) > 0) {
    response$status <- 400L
    return(.opnca_error_envelope(
      "UNKNOWN_COLUMN",
      paste0("Column(s) not found in the loaded dataset: ", paste(missing_cols, collapse = ", "))
    ))
  }

  .opnca_ok_envelope(list(profiles = .opnca_app_profile_records(data, id_col, time_col, conc_col, dose_col, route_col, excluded_col)))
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

# Where each exclusion came from ("manual" for a hand pick in the Profiles
# view, "rule: ..." for a screening result), kept beside the boolean column so
# a person reviewing the analysis can tell judgement calls from rules.
.opnca_app_exclusion_source_column_name <- function() "OPNCA_EXCLUDED_BY"

# The source of rows seeded from the mapped `excluded` column (opnca-r#49): a
# preset or user-chosen column that flagged rows before any in-app exclusion.
# These rows are never restored from inside the app.
.opnca_app_exclusion_mapping_source <- function() "mapping"

# The column the in-app exclusions were seeded from, or NULL: the one this
# dataset was seeded from (see .opnca_app_set_dataset()).
.opnca_app_exclusion_seed_column <- function(dataset_env) {
  seed <- dataset_env$exclusion_seed
  if (is.null(seed) || !identical(seed$load_id, dataset_env$load_id %||% 0L) ||
    is.null(dataset_env$data[[seed$column]])) {
    return(NULL)
  }
  seed$column
}

# The column to seed OPNCA_EXCLUDED from when the first in-app exclusion is made:
# the `excluded` the request names (the Data view's resolved mapping), else the
# launcher's preset when the dataset is the file it was launched with. NULL when
# there is none, or when it is the app's own column.
.opnca_app_exclusion_seed_request <- function(body, dataset_env, data) {
  named <- body$excluded
  if (is.character(named) && length(named) == 1L && !is.na(named) && nzchar(named)) {
    return(named)
  }
  preset <- dataset_env$config$preset_mapping$excluded
  from_file <- identical(dataset_env$source$kind, "file")
  if (from_file && is.character(preset) && length(preset) == 1L && nzchar(preset) && !is.null(data[[preset]])) {
    return(preset)
  }
  NULL
}

.opnca_app_exclusion_counts <- function(data) {
  col <- .opnca_app_exclusion_column_name()
  by_col <- .opnca_app_exclusion_source_column_name()
  flagged <- if (is.null(data[[col]])) logical(nrow(data)) else as.logical(data[[col]]) %in% TRUE
  sources <- if (is.null(data[[by_col]])) rep("", nrow(data)) else as.character(data[[by_col]])
  sources[is.na(sources) | !nzchar(sources)] <- "unspecified"
  by_source <- table(sources[flagged])
  list(
    excluded_count = sum(flagged),
    by_source = .opnca_app_table_list(by_source)
  )
}

# table() -> named integer list without needing the stats package.
.opnca_app_table_list <- function(tab) {
  out <- as.list(as.integer(tab))
  names(out) <- names(tab)
  out
}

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
  by_col <- .opnca_app_exclusion_source_column_name()

  not_restorable <- 0L
  respond <- function(data) {
    dataset_env$data <- data
    counts <- .opnca_app_exclusion_counts(data)
    .opnca_ok_envelope(list(
      schema = .opnca_app_schema(data), excluded_count = counts$excluded_count,
      by_source = counts$by_source, column = col, not_restorable = not_restorable
    ))
  }

  if (isTRUE(body$clear)) {
    data[[col]] <- NULL
    data[[by_col]] <- NULL
    dataset_env$exclusion_seed <- NULL
    return(respond(data))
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

  # Points are addressed by (subject, time): the time column must be numeric,
  # or the comparison below would fail with an opaque server error.
  if (length(body$point_ids %||% character(0)) > 0 && !is.null(time_col) && nzchar(time_col) &&
    !is.numeric(data[[time_col]])) {
    response$status <- 400L
    return(.opnca_error_envelope(
      "TIME_NOT_NUMERIC",
      paste0("The time column '", time_col, "' is not numeric, so individual points cannot be located.")
    ))
  }

  # The first in-app exclusion adds to the exclusions the session started with
  # (the mapped `excluded` column) instead of replacing them: the Data view
  # points the `excluded` role at OPNCA_EXCLUDED from here on (opnca-r#49).
  if (is.null(data[[col]])) {
    seed_col <- .opnca_app_exclusion_seed_request(body, dataset_env, data)
    if (!is.null(seed_col) && !identical(seed_col, col)) {
      if (is.null(data[[seed_col]])) {
        response$status <- 400L
        return(.opnca_error_envelope(
          "UNKNOWN_COLUMN",
          paste0("Column(s) not found in the loaded dataset: ", seed_col)
        ))
      }
      seeded <- as.logical(data[[seed_col]]) %in% TRUE
      data[[col]] <- seeded
      data[[by_col]] <- ifelse(seeded, .opnca_app_exclusion_mapping_source(), "")
      dataset_env$exclusion_seed <- list(column = seed_col, load_id = dataset_env$load_id %||% 0L)
    } else {
      data[[col]] <- FALSE
    }
  }
  data[[col]] <- as.logical(data[[col]])
  data[[col]][is.na(data[[col]])] <- FALSE
  if (is.null(data[[by_col]])) {
    data[[by_col]] <- ""
  }
  data[[by_col]] <- as.character(data[[by_col]])
  data[[by_col]][is.na(data[[by_col]])] <- ""

  # `value = FALSE` restores (un-excludes) the given points/profiles;
  # `source` records who excluded them. Rows the mapped column excluded keep
  # that source and cannot be restored here: an in-app action never undoes an
  # exclusion made before the session.
  value <- !identical(body$value, FALSE)
  source <- as.character(body$source %||% "rule")[1]
  mapping_source <- .opnca_app_exclusion_mapping_source()
  mark <- function(rows) {
    rows[is.na(rows)] <- FALSE
    pinned <- rows & data[[col]] & data[[by_col]] == mapping_source
    if (!value) {
      not_restorable <<- not_restorable + sum(pinned)
    }
    rows <- rows & !pinned
    data[[col]][rows] <<- value
    data[[by_col]][rows] <<- if (value) source else ""
  }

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
      mark(as.character(data[[id_col]]) == as.character(point_ids[[i]]) &
        abs(data[[time_col]] - as.double(point_times[[i]])) < 1e-9)
    }
  }

  profiles <- body$profiles %||% list()
  if (length(profiles) > 0) {
    mark(as.character(data[[id_col]]) %in% as.character(unlist(profiles)))
  }

  respond(data)
}

# The excluded observations, for the "Exclusions" ledger in the Profiles view.
.opnca_route_dataset_exclusions <- function(request, response, port, dataset_env) {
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
  missing_cols <- .opnca_app_missing_columns(data, c(id_col, time_col, conc_col))
  if (length(missing_cols) > 0) {
    response$status <- 400L
    return(.opnca_error_envelope(
      "UNKNOWN_COLUMN",
      paste0("Column(s) not found in the loaded dataset: ", paste(missing_cols, collapse = ", "))
    ))
  }
  col <- .opnca_app_exclusion_column_name()
  by_col <- .opnca_app_exclusion_source_column_name()
  flagged <- if (is.null(data[[col]])) logical(nrow(data)) else as.logical(data[[col]]) %in% TRUE
  sources <- if (is.null(data[[by_col]])) rep("", nrow(data)) else as.character(data[[by_col]])
  sources[is.na(sources) | !nzchar(sources)] <- "unspecified"
  counts <- .opnca_app_exclusion_counts(data)
  rows <- data.frame(
    id = as.character(data[[id_col]])[flagged],
    time = as.double(data[[time_col]])[flagged],
    concentration = as.double(data[[conc_col]])[flagged],
    source = sources[flagged],
    stringsAsFactors = FALSE
  )
  .opnca_ok_envelope(list(
    excluded_count = counts$excluded_count, by_source = counts$by_source, rows = rows,
    mapped_column = .opnca_app_exclusion_seed_column(dataset_env)
  ))
}

.opnca_route_analysis_calculate <- function(request, response, body, port, dataset_env) {
  .opnca_route_validate_host(request, port)
  missing_dataset <- .opnca_app_require_dataset(dataset_env)
  if (!is.null(missing_dataset)) {
    response$status <- 404L
    return(missing_dataset)
  }
  roles <- .opnca_app_nca_roles_required(dataset_env$config, body)
  if (length(roles) > 0L) {
    response$status <- 400L
    return(.opnca_app_role_required_envelope(roles))
  }
  required <- .opnca_app_blq_rules_required(response, dataset_env, body)
  if (!is.null(required)) {
    return(required)
  }
  # The session's unit labels (opnca-r#56): the launcher's, when it declared them.
  units <- .opnca_app_resolve_units(dataset_env$config, body)
  if (!is.null(units$error)) {
    response$status <- 400L
    return(.opnca_app_units_error_envelope(units))
  }
  body <- units$body

  result <- tryCatch(.opnca_app_run_calculate_full(dataset_env$data, body), error = function(e) e)
  if (inherits(result, "opnca_grouping_error")) {
    response$status <- result$status
    return(.opnca_error_envelope(
      if (result$status == 400L) "INVALID_GROUPING" else "CALCULATION_FAILED", conditionMessage(result)
    ))
  }
  if (inherits(result, "error")) {
    response$status <- if (grepl("^Column\\(s\\) not found", conditionMessage(result))) 400L else 422L
    return(.opnca_error_envelope("CALCULATION_FAILED", conditionMessage(result)))
  }

  # A session that can save runs keeps this result for the save
  # (opnca-r#26); the id lets a save check it is the result on screen.
  config_id <- if (is.null(dataset_env$config$output_dir)) NULL else {
    .opnca_app_hold_result(dataset_env, body %||% list(), result$fit, result$metrics, result$plan,
                           units_source = units$source)
  }
  .opnca_ok_envelope(list(
    results = result$results,
    summary = result$summary,
    group_by = I(result$group_by),
    grouping_schema_version = .opnca_app_grouping_schema_version,
    views = .opnca_app_grouping_views_json(result$plan),
    default_view = result$plan$default,
    default_fallback = result$plan$fallback,
    summaries = result$summaries,
    profile_groups = result$profile_groups,
    config_id = config_id
  ))
}

.opnca_route_analysis_terminal <- function(request, response, body, port, dataset_env) {
  .opnca_route_validate_host(request, port)
  missing_dataset <- .opnca_app_require_dataset(dataset_env)
  if (!is.null(missing_dataset)) {
    response$status <- 404L
    return(missing_dataset)
  }
  roles <- .opnca_app_nca_roles_required(dataset_env$config, body)
  if (length(roles) > 0L) {
    response$status <- 400L
    return(.opnca_app_role_required_envelope(roles))
  }
  required <- .opnca_app_blq_rules_required(response, dataset_env, body)
  if (!is.null(required)) {
    return(required)
  }
  units <- .opnca_app_resolve_units(dataset_env$config, body)
  if (!is.null(units$error)) {
    response$status <- 400L
    return(.opnca_app_units_error_envelope(units))
  }
  body <- units$body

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

  roles <- .opnca_app_nca_roles_required(dataset_env$config, body)
  if (length(roles) > 0L) {
    response$status <- 400L
    return(.opnca_app_role_required_envelope(roles))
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

  unset <- .opnca_app_unset_units(dataset_env$config, body)
  if (length(unset) > 0L) {
    response$status <- 400L
    return(.opnca_app_settings_required_envelope(dataset_env$config, unset))
  }
  units <- .opnca_app_resolve_units(dataset_env$config, body)
  if (!is.null(units$error)) {
    response$status <- 400L
    return(.opnca_app_units_error_envelope(units))
  }
  args$units <- units$units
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

# Validates the request and works out what to run, without running it:
# either list(failed = TRUE, status, envelope) or list(fn_name, args, post),
# where `post(result)` finishes the result. The synchronous route and the
# background job (R/app-jobs.R) share this, so they cannot drift apart.
.opnca_prepare_fim <- function(body, dataset_env) {
  fail <- function(status, envelope) list(failed = TRUE, status = status, envelope = envelope)
  missing_dataset <- .opnca_app_require_dataset(dataset_env)
  if (!is.null(missing_dataset)) {
    return(fail(404L, missing_dataset))
  }

  roles <- .opnca_app_nca_roles_required(dataset_env$config, body)
  if (length(roles) > 0L) {
    return(fail(400L, .opnca_app_role_required_envelope(roles)))
  }

  data <- dataset_env$data
  args <- .opnca_app_merge_args(.opnca_app_fim_defaults(), body %||% list())
  missing_cols <- .opnca_app_missing_columns(
    data, c(args$id, args$time, args$concentration, args$dose, args$route,
            args$infusion_duration, args$lloq, args$excluded_col)
  )
  if (length(missing_cols) > 0) {
    return(fail(400L, .opnca_error_envelope(
      "UNKNOWN_COLUMN",
      paste0("Column(s) not found in the loaded dataset: ", paste(missing_cols, collapse = ", "))
    )))
  }

  # The excluded mask goes to opnca_fim() natively (`excluded =`), like opnca() and
  # opnca_morphometry(): excluded rows are resolved there, before any fit, and the call
  # reports what was left out. The request key stays `excluded_col`.
  excluded_col <- args$excluded_col
  args$excluded_col <- NULL
  if (is.null(excluded_col) || !nzchar(excluded_col)) excluded_col <- NULL
  args$excluded <- excluded_col
  excluded_values <- if (is.null(excluded_col)) rep(FALSE, nrow(data)) else as.logical(data[[excluded_col]]) %in% TRUE

  # `mode = "profile"` (and "initial_estimates") fit one profile: the one the frontend's
  # profile selector names, else the first in the data. opnca_fim() takes it as
  # `profile_id`, and says why when that profile cannot be fitted instead of fitting a
  # different subject.
  profile_id <- (body %||% list())$profile_id
  has_profile <- !is.null(profile_id) && nzchar(profile_id)
  if (!identical(args$mode, "cohort") && has_profile) {
    in_profile <- data[[args$id]] == profile_id
    if (!any(in_profile, na.rm = TRUE)) {
      return(fail(400L, .opnca_error_envelope("UNKNOWN_PROFILE", paste0("Profile not found: ", profile_id))))
    }
    if (all(excluded_values[in_profile %in% TRUE])) {
      return(fail(400L, .opnca_error_envelope(
        "ALL_EXCLUDED",
        paste0("Every observation of ", profile_id, " is excluded, so there is nothing to fit. Restore some points in Outliers.")
      )))
    }
    args$profile_id <- profile_id
  }

  # `top_k` (fitted curves and parameters of the best k candidates) only exists
  # for a single profile; leave it out everywhere else.
  if (!identical(args$mode, "profile")) {
    args$top_k <- NULL
  } else if (is.na(args$top_k) || args$top_k < 0L) {
    args$top_k <- 0L
  }

  mode <- args$mode
  post <- function(result) {
    result <- unclass(result)
    if (identical(mode, "profile")) {
      # Drawn on the chart apart from the fitted points, so a point that was left out is
      # never silent: excluded points as crosses, retained predose points (the model
      # starts at the dose, so they are omitted from the fit, not discarded from the data).
      of_profile <- if (is.null(result$profile_id)) rep(TRUE, nrow(data)) else data[[args$id]] == result$profile_id
      of_profile <- of_profile %in% TRUE
      points <- function(rows) {
        lapply(which(rows), function(i) {
          list(time = data[[args$time]][i], concentration = data[[args$concentration]][i])
        })
      }
      if (!is.null(excluded_col)) {
        result$excluded_observations <- points(of_profile & excluded_values)
      }
      result$omitted_predose_observations <- points(
        of_profile & !excluded_values & suppressWarnings(as.double(data[[args$time]])) < 0
      )
    }
    result
  }
  list(fn_name = "opnca_fim", args = c(list(data = data), args), post = post)
}

.opnca_route_analysis_fim <- function(request, response, body, port, dataset_env) {
  .opnca_route_validate_host(request, port)
  prep <- .opnca_prepare_fim(body, dataset_env)
  .opnca_run_prepared(prep, response)
}

# Runs a prepared analysis in this process (the synchronous routes).
.opnca_run_prepared <- function(prep, response) {
  if (isTRUE(prep$failed)) {
    response$status <- prep$status
    return(prep$envelope)
  }
  result <- tryCatch(do.call(get(prep$fn_name, envir = asNamespace("opnca")), prep$args), error = function(e) e)
  if (inherits(result, "error")) {
    response$status <- 422L
    return(.opnca_error_envelope("ANALYSIS_FAILED", conditionMessage(result)))
  }
  .opnca_ok_envelope(prep$post(result))
}

.opnca_prepare_outliers <- function(body, dataset_env) {
  fail <- function(status, envelope) list(failed = TRUE, status = status, envelope = envelope)
  missing_dataset <- .opnca_app_require_dataset(dataset_env)
  if (!is.null(missing_dataset)) {
    return(fail(404L, missing_dataset))
  }

  roles <- .opnca_app_nca_roles_required(dataset_env$config, body)
  if (length(roles) > 0L) {
    return(fail(400L, .opnca_app_role_required_envelope(roles)))
  }

  # The screening takes the three BLQ rules: where the session requires an explicit
  # choice it does not run on defaults (the BLQ method is not an argument of it).
  unset <- .opnca_app_unset_settings(dataset_env$config, body %||% list(), method = FALSE)
  if (length(unset) > 0L) {
    return(fail(400L, .opnca_app_settings_required_envelope(dataset_env$config, unset)))
  }

  data <- dataset_env$data
  args <- .opnca_app_merge_args(.opnca_app_outliers_defaults(), body %||% list())
  # Compare within groups (opnca#72): the columns of the chosen grouping view. Absent or empty
  # is the pooled screen. An unusable column (one that varies within a profile) is refused by
  # screen_outliers() itself, and its message is passed on unchanged.
  group_by <- .opnca_app_group_by((body %||% list())$group_by)
  if (length(group_by) == 0L) {
    group_by <- NULL
  }
  required_cols <- c(args$id, args$time, args$concentration, args$dose, args$route,
                      args$lloq_col, args$blq_col, args$missing_col, args$excluded_col, group_by)
  missing_cols <- .opnca_app_missing_columns(data, required_cols)
  if (length(missing_cols) > 0) {
    return(fail(400L, .opnca_error_envelope(
      "UNKNOWN_COLUMN",
      paste0("Column(s) not found in the loaded dataset: ", paste(missing_cols, collapse = ", "))
    )))
  }

  args$rules <- .opnca_app_build_outlier_rules(body)
  units <- .opnca_app_resolve_units(dataset_env$config, body)
  if (!is.null(units$error)) {
    return(fail(400L, .opnca_app_units_error_envelope(units)))
  }
  args$units <- units$units
  if (!is.null(group_by)) {
    args$group_by <- group_by
  }
  post <- function(result) {
    list(
      observation_outliers = result$observation_outliers,
      trajectory_outliers = result$trajectory_outliers,
      metric_outliers = result$metric_outliers,
      sensitivity_leverage = result$sensitivity_leverage,
      bias_sensitivity = result$bias_sensitivity,
      # Grouped runs only (NULL otherwise): each comparison group with its profile count, and
      # the per-tier status of every group, so the page can say what was not screened.
      strata = result$strata,
      strata_status = result$strata_status,
      meta = list(group_by = if (is.null(group_by)) character(0) else group_by)
    )
  }
  list(fn_name = "screen_outliers", args = c(list(data = data), args), post = post)
}

.opnca_route_analysis_outliers <- function(request, response, body, port, dataset_env) {
  .opnca_route_validate_host(request, port)
  prep <- .opnca_prepare_outliers(body, dataset_env)
  .opnca_run_prepared(prep, response)
}

# The browser-visible part of a session's launch configuration, sent in
# /api/v1/meta. Never carries a filesystem path.
.opnca_app_public_config <- function(config) {
  list(
    base_path = config$base_path %||% "/",
    lock_dataset = isTRUE(config$lock_dataset),
    max_upload_bytes = .opnca_app_max_upload_bytes(config),
    preset_mapping = config$preset_mapping,
    persist_mapping = !identical(config$persist_mapping, FALSE),
    storage_namespace = config$storage_namespace,
    export_enabled = !is.null(config$output_dir),
    allow_overwrite = !identical(config$allow_overwrite, FALSE),
    require_blq_rules = isTRUE(config$require_blq_rules),
    require_explicit_settings = isTRUE(config$require_explicit_settings),
    require_explicit_units = isTRUE(config$require_explicit_units),
    # The launcher's unit labels and where they come from (opnca-r#56): the page shows them
    # read-only. NULL when the launcher declared none.
    units = config$preset_units,
    units_source = if (is.null(config$preset_units)) NULL else "preset",
    guess_roles = !identical(config$guess_roles, FALSE)
  )
}

# Copy the static frontend for a session that runs under a base path and
# point the page at it with <base href>, so relative asset and API URLs
# resolve under the prefix even when the page was opened without its
# trailing slash ("/apps/opnca" instead of "/apps/opnca/") (opnca-r#24).
# Without a base path the installed directory is served unchanged.
.opnca_app_prepare_www <- function(www_dir, base_path = "/") {
  if (identical(base_path, "/")) {
    return(www_dir)
  }
  target <- tempfile("opnca-www-")
  dir.create(target)
  file.copy(list.files(www_dir, full.names = TRUE, all.files = FALSE), target, recursive = TRUE)
  index_path <- file.path(target, "index.html")
  index <- readLines(index_path, warn = FALSE, encoding = "UTF-8")
  head_at <- grep("<head>", index, fixed = TRUE)[1]
  if (is.na(head_at)) {
    stop("The app's index.html has no <head> element.", call. = FALSE)
  }
  index <- append(index, paste0('  <base href="', base_path, '" />'), after = head_at)
  writeLines(index, index_path, useBytes = TRUE)
  target
}

# Every API route as (method, path, handler factory). Handlers receive the
# session's state through the closure built in .opnca_build_api().
.opnca_app_routes <- function(port, dataset_env, job_env) {
  list(
    list("get", "api/v1/health", function(request) {
      .opnca_route_health(request, port)
    }),
    list("get", "api/v1/meta", function(request) {
      .opnca_route_meta(request, port, dataset_env)
    }),
    list("get", "api/v1/datasets/demo", function(request) {
      .opnca_route_datasets_demo_list(request, port)
    }),
    list("post", "api/v1/datasets/demo/<name>", function(request, response, name) {
      .opnca_route_datasets_demo_load(request, response, name, port, dataset_env)
    }),
    list("post", "api/v1/datasets/upload", function(request, response, body) {
      .opnca_route_datasets_upload(request, response, body, port, dataset_env)
    }),
    list("get", "api/v1/dataset/schema", function(request, response) {
      .opnca_route_dataset_schema(request, response, port, dataset_env)
    }),
    list("get", "api/v1/dataset/preview", function(request, response) {
      .opnca_route_dataset_preview(request, response, port, dataset_env)
    }),
    list("get", "api/v1/dataset/qc", function(request, response) {
      .opnca_route_dataset_qc(request, response, port, dataset_env)
    }),
    list("get", "api/v1/dataset/fingerprint", function(request, response) {
      .opnca_route_dataset_fingerprint(request, response, port, dataset_env)
    }),
    list("get", "api/v1/dataset/profiles", function(request, response) {
      .opnca_route_dataset_profiles(request, response, port, dataset_env)
    }),
    list("post", "api/v1/dataset/mean-profiles", function(request, response, body) {
      .opnca_route_dataset_mean_profiles(request, response, body, port, dataset_env)
    }),
    list("get", "api/v1/dataset/exclusions", function(request, response) {
      .opnca_route_dataset_exclusions(request, response, port, dataset_env)
    }),
    list("post", "api/v1/dataset/exclude", function(request, response, body) {
      .opnca_route_dataset_exclude(request, response, body, port, dataset_env)
    }),
    list("post", "api/v1/analysis/calculate", function(request, response, body) {
      .opnca_route_analysis_calculate(request, response, body, port, dataset_env)
    }),
    list("post", "api/v1/analysis/terminal", function(request, response, body) {
      .opnca_route_analysis_terminal(request, response, body, port, dataset_env)
    }),
    list("post", "api/v1/analysis/morphometry", function(request, response, body) {
      .opnca_route_analysis_morphometry(request, response, body, port, dataset_env)
    }),
    list("post", "api/v1/analysis/fim", function(request, response, body) {
      .opnca_route_analysis_fim(request, response, body, port, dataset_env)
    }),
    list("post", "api/v1/analysis/outliers", function(request, response, body) {
      .opnca_route_analysis_outliers(request, response, body, port, dataset_env)
    }),
    list("post", "api/v1/analysis/dose-proportionality", function(request, response, body) {
      .opnca_route_analysis_dose_proportionality(request, response, body, port, dataset_env)
    }),
    list("post", "api/v1/analysis/bioequivalence", function(request, response, body) {
      .opnca_route_analysis_bioequivalence(request, response, body, port, dataset_env)
    }),
    list("post", "api/v1/analysis/bioequivalence/design", function(request, response, body) {
      .opnca_route_analysis_bioequivalence_design(request, response, body, port, dataset_env)
    }),
    list("post", "api/v1/jobs", function(request, response, body) {
      .opnca_route_job_start(request, response, body, port, dataset_env, job_env)
    }),
    list("get", "api/v1/jobs/<id>", function(request, response, id) {
      .opnca_route_job_status(request, response, id, port, job_env)
    }),
    list("post", "api/v1/jobs/<id>/cancel", function(request, response, id) {
      .opnca_route_job_cancel(request, response, id, port, job_env)
    })
  )
}

#' Build the plumber2 API used by opnca_app()
#'
#' @param dataset_env A `new.env(parent = emptyenv())` holding `$data` and
#'   `$source_label` for the currently loaded dataset.
#' @param port The port this session is bound to (for Host-header
#'   validation - the actual bind happens later, in `plumber2::api_run()`).
#' @param www_dir Directory containing the static frontend.
#' @param config Launch configuration: `base_path` (where a reverse proxy
#'   exposes the app, default `"/"`) and `allowed_hosts` (extra `Host`
#'   values to accept, see .opnca_valid_host_header()).
#' @noRd
.opnca_build_api <- function(dataset_env, port, www_dir = system.file("www", package = "opnca"),
                             config = list()) {
  plumber2::register_serializer(
    "json",
    # digits = NA keeps every digit: the default of four decimals would send a TOST p-value
    # of 0.00004 as 0 (as the exports already do, which write digits = NA).
    function(...) reqres::format_json(..., auto_unbox = TRUE, null = "null", digits = NA),
    mime_type = "application/json",
    default = TRUE
  )

  base_path <- config$base_path %||% "/"
  port <- .opnca_app_port(port, config$allowed_hosts %||% character())
  dataset_env$config <- config
  job_env <- .opnca_new_job_env()
  www_dir <- .opnca_app_prepare_www(www_dir, base_path)
  routes <- .opnca_app_routes(port, dataset_env, job_env)

  # The app answers at the root - where a prefix-stripping proxy (Workbench,
  # code-server) delivers requests - and, when a base path is set, also
  # under it, so the session URL including the base path works directly
  # and through a proxy that forwards the full path.
  if (!is.null(config$output_dir)) {
    routes <- c(routes, list(list("post", "api/v1/export/save", function(request, response, body) {
      .opnca_route_export_save(request, response, body, port, dataset_env)
    })))
  }
  if (!is.null(config$shutdown_token)) {
    routes <- c(routes, list(list("post", "api/v1/shutdown", function(request, response) {
      .opnca_route_shutdown(request, response, port, config)
    })))
  }

  api <- plumber2::api(host = "127.0.0.1", max_request_size = config$max_upload_bytes)
  for (prefix in unique(c("/", base_path))) {
    api <- plumber2::api_statics(api, at = prefix, path = www_dir, fallthrough = TRUE, except = "api")
    for (route in routes) {
      add <- if (identical(route[[1]], "get")) plumber2::api_get else plumber2::api_post
      public <- identical(route[[1]], "get") && identical(route[[2]], "api/v1/health")
      handler <- .opnca_guard_handler(route[[3]], config, public = public)
      api <- add(api, paste0(prefix, route[[2]]), handler)
    }
  }
  api
}
