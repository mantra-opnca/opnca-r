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
  lapply(defaults, eval)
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

.opnca_prepare_dose_proportionality <- function(body, dataset_env) {
  fail <- function(status, code, message) {
    list(failed = TRUE, status = status, envelope = .opnca_error_envelope(code, message))
  }
  missing_dataset <- .opnca_app_require_dataset(dataset_env)
  if (!is.null(missing_dataset)) {
    return(list(failed = TRUE, status = 404L, envelope = missing_dataset))
  }
  body <- body %||% list()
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
