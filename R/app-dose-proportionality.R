# The app's dose-proportionality view (opnca-r#31): POST
# /api/v1/analysis/dose-proportionality runs opnca_dose_proportionality() on
# the loaded metric table, once, with the mapped columns and the form's
# arguments, and returns every field of the result. Nothing is refitted or
# decided here; the checks below only turn inputs the function would reject
# (or would analyse as something else) into a clear 4xx response.

# Exactly the defaults of opnca_dose_proportionality().
.opnca_app_dose_proportionality_defaults <- function() {
  defaults <- formals(opnca_dose_proportionality)
  defaults$data <- NULL
  lapply(defaults, eval, envir = environment(opnca_dose_proportionality))
}

# Why a returned value can be NaN, so the page can say so instead of showing 0.
.opnca_app_dose_proportionality_unavailable <- function() {
  list(
    lack_of_fit_f_statistic = "The lack-of-fit test needs repeated observations at two or more doses.",
    lack_of_fit_p_value = "The lack-of-fit test needs repeated observations at two or more doses.",
    curvature_anova_f_stat = "The curvature test needs at least three dose levels.",
    curvature_anova_p_value = "The curvature test needs at least three dose levels.",
    onset_dose_tier = "No dose tier at which curvature begins was identified."
  )
}

# The tables a saved run holds for the view (opnca-r#54), and that analysis.R rebuilds
# from a fresh opnca_dose_proportionality() call: self-contained, because the script
# carries this function's source. `unavailable` gives the reason for each NaN estimate.
.opnca_app_dose_proportionality_tables <- function(result, data, settings, unavailable = list()) {
  scalars <- setdiff(names(result), c("cohorts", "elasticity_segments"))
  rows <- lapply(scalars, function(f) {
    v <- result[[f]]
    is_text <- is.character(v) || is.logical(v)
    nan <- is.double(v) && length(v) == 1L && is.nan(v)
    data.frame(
      estimate = f,
      value = if (is_text || length(v) != 1L || nan) NA_real_ else as.double(v),
      text = if (is_text) as.character(v) else NA_character_,
      note = if (nan) (if (!is.null(unavailable[[f]])) unavailable[[f]] else "Not available for these data.") else NA_character_,
      stringsAsFactors = FALSE
    )
  })
  list(
    estimates = do.call(rbind, rows),
    cohorts = as.data.frame(result$cohorts),
    elasticity_segments = as.data.frame(result$elasticity_segments),
    observations = data.frame(
      subject = as.character(data[[settings$subject]]),
      dose = as.double(data[[settings$dose]]),
      value = as.double(data[[settings$metric_value]]),
      stringsAsFactors = FALSE
    )
  )
}

# The held result, when it still describes the data a save would write (else NULL).
.opnca_app_dose_proportionality_current <- function(ctx) {
  held <- ctx$dataset_env$last_dose_proportionality
  if (is.null(held) || !identical(held$data_md5, ctx$data_md5)) NULL else held
}

# Registers the view with the export registry (R/app-export-registry.R calls this).
.opnca_app_register_dose_proportionality_export <- function() {
  .opnca_app_register_export_view(
    "dose_proportionality", order = 30,
    tables = function(ctx) {
      held <- .opnca_app_dose_proportionality_current(ctx)
      if (is.null(held)) {
        return(NULL)
      }
      tables <- .opnca_app_dose_proportionality_tables(held$result, ctx$dataset_env$data, held$settings,
                                                        .opnca_app_dose_proportionality_unavailable())
      line <- function(name, id) list(lines = .opnca_app_replay_write_line(paste0("dp_tables$", name), paste0(id, ".csv")))
      # The observations table is one row per subject, labelled by ID; the others are summaries.
      one <- function(name, id, title, subject_level, ...) {
        .opnca_app_export_table(id, title, tables[[name]], "dose_proportionality", subject_level, line(name, id),
                                identifies_subjects = identical(name, "observations"),
                                settings = "/dose_proportionality", ...)
      }
      out <- list(one("estimates", "dose-proportionality-estimates", "Dose-proportionality estimates (power model)", FALSE,
        footnote = "Power model log(exposure) = alpha + beta * log(dose); a note says why an estimate is not available."))
      if (nrow(tables$cohorts)) {
        out[[length(out) + 1L]] <- one("cohorts", "dose-proportionality-cohorts", "Dose-proportionality: summary by dose level", FALSE)
      }
      if (nrow(tables$elasticity_segments)) {
        out[[length(out) + 1L]] <- one("elasticity_segments", "dose-proportionality-elasticity-segments",
                                       "Dose-proportionality: local elasticity between dose levels", FALSE)
      }
      out[[length(out) + 1L]] <- one("observations", "dose-proportionality-observations",
                                     "Dose-proportionality: the observations analysed", TRUE)
      out
    },
    preamble = function(ctx) {
      held <- .opnca_app_dose_proportionality_current(ctx)
      settings <- held$settings
      call <- paste0("dp_fit <- opnca_dose_proportionality(df, ",
                     paste(names(settings), vapply(settings, .opnca_app_r_value, ""), sep = " = ", collapse = ", "), ")")
      c(
        "# Dose proportionality: the power model of the loaded exposure table, with the settings the app used.",
        paste0("dose_proportionality_tables <- ", paste(deparse(.opnca_app_dose_proportionality_tables), collapse = "\n")),
        call,
        paste0("dp_tables <- dose_proportionality_tables(dp_fit, df, ", .opnca_app_r_constructor("list", settings[c("subject", "dose", "metric_value")]),
               ", unavailable = ", .opnca_app_r_constructor("list", .opnca_app_dose_proportionality_unavailable()), ")")
      )
    },
    record = function(ctx) {
      held <- .opnca_app_dose_proportionality_current(ctx)
      if (is.null(held)) {
        return(NULL)
      }
      list(dose_proportionality = list(
        ran_at = held$ran_at,
        settings = held$settings,
        n_observations = held$result$n_observations,
        n_subjects = held$result$n_subjects,
        data_md5 = held$data_md5,
        files = I(c(
          "results/dose-proportionality-estimates.csv",
          if (nrow(held$result$cohorts)) "results/dose-proportionality-cohorts.csv",
          if (nrow(held$result$elasticity_segments)) "results/dose-proportionality-elasticity-segments.csv",
          "results/dose-proportionality-observations.csv"
        ))
      ))
    },
    notes = function(ctx) {
      held <- ctx$dataset_env$last_dose_proportionality
      if (!is.null(held) && is.null(.opnca_app_dose_proportionality_current(ctx))) {
        "The dose-proportionality result is out of date (the data changed after it ran), so it was not saved. Run it again to include it."
      }
    }
  )
}

.opnca_prepare_dose_proportionality <- function(body, dataset_env) {
  fail <- function(status, code, message) {
    list(failed = TRUE, status = status, envelope = .opnca_error_envelope(code, message))
  }
  missing_dataset <- .opnca_app_require_dataset(dataset_env)
  if (!is.null(missing_dataset)) {
    return(list(failed = TRUE, status = 404L, envelope = missing_dataset))
  }
  body <- body %||% list()
  roles <- .opnca_app_missing_roles(dataset_env$config, body, c("subject", "dose", "metric_value"))
  if (length(roles) > 0L) {
    return(list(failed = TRUE, status = 400L, envelope = .opnca_app_role_required_envelope(roles)))
  }
  # The analysis takes no unit labels (it reads metric values), but a session whose launcher
  # declared them refuses a request that names others, as every route does (opnca-r#56).
  if (!is.null(body[["units"]])) {
    resolved <- .opnca_app_resolve_units(dataset_env$config, body)
    if (!is.null(resolved$error)) {
      return(fail(400L, resolved$error$code, resolved$error$message))
    }
  }
  defaults <- .opnca_app_dose_proportionality_defaults()
  args <- .opnca_app_merge_args(defaults, body)
  for (key in c("min_dose", "max_dose")) {
    value <- body[[key]]
    args[key] <- list(if (is.null(value) || (is.character(value) && !nzchar(value))) NULL else suppressWarnings(as.double(value)))
  }

  data <- dataset_env$data
  cols <- c(args$subject, args$dose, args$metric_value)
  missing_cols <- .opnca_app_missing_columns(data, cols)
  if (length(missing_cols) > 0) {
    return(fail(400L, "UNKNOWN_COLUMN", paste0(
      "Column(s) not found in the loaded dataset: ", paste(missing_cols, collapse = ", ")
    )))
  }

  for (key in c("dose", "metric_value")) {
    raw <- data[[args[[key]]]]
    num <- suppressWarnings(as.double(raw))
    label <- if (key == "dose") "dose" else "exposure"
    bad <- is.na(num) & !is.na(raw) & nzchar(trimws(as.character(raw)))
    if (any(bad)) {
      return(fail(400L, "NOT_NUMERIC", paste0(
        "The ", label, " column '", args[[key]], "' has ", sum(bad), " value(s) that are not numbers (e.g. '",
        as.character(raw[which(bad)[1]]), "')."
      )))
    }
    if (any(!is.finite(num))) {
      return(fail(400L, "NOT_FINITE", paste0(
        "The ", label, " column '", args[[key]], "' has ", sum(!is.finite(num)),
        " missing or infinite value(s). Remove those rows; they are not treated as zero."
      )))
    }
    if (any(num <= 0)) {
      return(fail(400L, "NOT_POSITIVE", paste0(
        "The ", label, " column '", args[[key]], "' has ", sum(num <= 0),
        " value(s) at or below zero. The power model is fitted on the log scale, so every dose and exposure must be positive."
      )))
    }
  }
  if (any(is.na(data[[args$subject]]) | !nzchar(trimws(as.character(data[[args$subject]]))))) {
    return(fail(400L, "MISSING_SUBJECT", paste0("The subject column '", args$subject, "' has missing values.")))
  }
  doses <- unique(as.double(data[[args$dose]]))
  if (length(doses) < 2L) {
    return(fail(400L, "TOO_FEW_DOSES", "Dose proportionality needs at least two dose levels."))
  }

  in_unit <- function(x) is.numeric(x) && length(x) == 1L && is.finite(x) && x > 0 && x < 1
  positive <- function(x) is.numeric(x) && length(x) == 1L && is.finite(x) && x > 0
  if (!positive(args$lower_limit) || !positive(args$upper_limit) || args$lower_limit >= 1 || args$upper_limit <= 1) {
    return(fail(400L, "INVALID_BOUNDS", "The strict limits must satisfy 0 < lower < 1 < upper."))
  }
  if (!positive(args$liberal_lower_limit) || !positive(args$liberal_upper_limit) ||
      args$liberal_lower_limit >= 1 || args$liberal_upper_limit <= 1) {
    return(fail(400L, "INVALID_BOUNDS", "The liberal limits must satisfy 0 < lower < 1 < upper."))
  }
  if (!in_unit(args$alpha) || !in_unit(args$lack_of_fit_alpha)) {
    return(fail(400L, "INVALID_ALPHA", "alpha and the lack-of-fit alpha must be between 0 and 1."))
  }
  if (!is.numeric(args$curvature_tolerance) || length(args$curvature_tolerance) != 1L ||
      !is.finite(args$curvature_tolerance) || args$curvature_tolerance < 0) {
    return(fail(400L, "INVALID_TOLERANCE", "The curvature tolerance must be zero or a positive number."))
  }
  for (key in c("min_dose", "max_dose")) {
    if (!is.null(args[[key]]) && !positive(args[[key]])) {
      return(fail(400L, "INVALID_DOSE_RANGE", paste0("`", key, "` must be blank or a positive number.")))
    }
  }
  if (!is.null(args$min_dose) && !is.null(args$max_dose) && args$min_dose >= args$max_dose) {
    return(fail(400L, "INVALID_DOSE_RANGE", "The decision range must have min_dose below max_dose."))
  }

  post <- function(result) {
    # A session that can save runs keeps this result for the save (opnca-r#54), as it
    # does the calculate result; the data fingerprint lets a save tell whether the
    # table still describes the data it would be saved with.
    if (!is.null(dataset_env$config$output_dir)) {
      dataset_env$last_dose_proportionality <- list(
        settings = args, result = result, data_md5 = .opnca_app_fingerprint(data)$md5,
        ran_at = format(Sys.time(), "%Y-%m-%dT%H:%M:%SZ", tz = "UTC")
      )
    }
    unavailable <- .opnca_app_dose_proportionality_unavailable()
    fields <- setdiff(names(result), c("cohorts", "elasticity_segments"))
    scalars <- list()
    reasons <- list()
    for (f in fields) {
      v <- result[[f]]
      if (is.double(v) && length(v) == 1L && is.nan(v)) {
        scalars[f] <- list(NULL)
        reasons[[f]] <- unavailable[[f]] %||% "Not available for these data."
      } else {
        scalars[[f]] <- v
      }
    }
    c(
      list(kind = "dose_proportionality"),
      scalars,
      list(
        unavailable = reasons,
        cohorts = result$cohorts,
        elasticity_segments = result$elasticity_segments,
        settings = args,
        observations = data.frame(
          subject = as.character(data[[args$subject]]),
          dose = as.double(data[[args$dose]]),
          value = as.double(data[[args$metric_value]]),
          stringsAsFactors = FALSE
        )
      )
    )
  }
  list(fn_name = "opnca_dose_proportionality", args = c(list(data = data), args), post = post)
}

.opnca_route_analysis_dose_proportionality <- function(request, response, body, port, dataset_env) {
  .opnca_route_validate_host(request, port)
  .opnca_run_prepared(.opnca_prepare_dose_proportionality(body, dataset_env), response)
}
