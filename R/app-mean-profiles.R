# Mean concentration-time profiles for the app's figures and saved runs (opnca-r#50).
#
# R is the authority for the choices a mean over subjects needs: which concentrations
# count (the run's BLQ and missingness rules and exclusions, through
# opnca_tensors(stage = "prepared"), not reimplemented), which time they are pooled on,
# and which statistic and error measure summarise them. The browser only draws the table.
# The table is observed-only: a conventional summary of the prepared concentrations,
# whatever BLQ method the run's parameters used.

.opnca_app_mean_time_bases <- function() c("actual", "nominal")
.opnca_app_mean_statistics <- function() c("arithmetic", "geometric")
.opnca_app_mean_errors <- function() c("sd", "se", "none")

# The choices of a mean figure from a request body. The time basis has no default (the
# issue: refuse rather than guess); the statistic and error measure default to the
# arithmetic mean and the SD. NULL when the time basis is unset, else the validated list.
# Errors with a message for an unknown value.
.opnca_app_mean_options <- function(body) {
  pick <- function(key, allowed) {
    value <- body[[key]]
    if (is.null(value) || identical(value, "") || length(value) == 0L) {
      return(NULL)
    }
    if (!is.character(value) || length(value) != 1L || !(value %in% allowed)) {
      stop("`", key, "` must be one of ", paste(allowed, collapse = ", "), ".", call. = FALSE)
    }
    value
  }
  time_basis <- pick("time_basis", .opnca_app_mean_time_bases())
  if (is.null(time_basis)) {
    return(NULL)
  }
  list(
    time_basis = time_basis,
    statistic = pick("statistic", .opnca_app_mean_statistics()) %||% "arithmetic",
    error = pick("error", .opnca_app_mean_errors()) %||% "sd"
  )
}

# The columns and BLQ rules of the run a request describes, in the shape
# .opnca_app_mean_profiles() takes (and analysis.R writes out): exactly the roles and
# rules calculate used, so the mean sees the same concentrations.
.opnca_app_mean_settings <- function(data, body) {
  col_args <- .opnca_app_merge_args(.opnca_app_calculate_column_defaults(), body)
  excluded <- body[["excluded"]]
  excluded <- if (is.character(excluded) && length(excluded) == 1L && nzchar(excluded)) excluded else NULL
  absent <- .opnca_app_missing_columns(data, c(unlist(col_args, use.names = FALSE), excluded))
  if (length(absent) > 0L) {
    stop("Column(s) not found in the loaded dataset: ", paste(absent, collapse = ", "), call. = FALSE)
  }
  observation <- .opnca_app_observation_args(data, body)
  observation$infusion_duration <- NULL
  c(col_args, observation, if (!is.null(excluded)) list(excluded = excluded))
}

# Self-contained (analysis.R carries this function's source, as it does for
# .opnca_app_export_tables(), so a replay builds the same table).
#
# `settings` is .opnca_app_mean_settings(); `groups` the columns of the grouping view
# ("None" is character(0): one overall series); `time_basis` "actual" pools observations
# whose actual times are equal (to 9 significant digits), "nominal" pools on the nominal
# time column. One row per group and time:
#   n               concentrations the run's rules let through at that time
#   n_blq_substituted  of those, values that came from a BLQ substitution
#   n_stat          values the statistic used (the positive ones for "geometric")
#   mean            arithmetic mean, or geometric mean
#   spread          SD, or SE (the geometric SD / SE on the log scale as a ratio)
#   lower, upper    mean -/+ spread, or mean / spread and mean * spread (geometric)
.opnca_app_mean_profiles <- function(data, settings, groups = character(), grouping = "None",
                                     time_basis = c("actual", "nominal"),
                                     statistic = c("arithmetic", "geometric"),
                                     error = c("sd", "se", "none")) {
  time_basis <- match.arg(time_basis)
  statistic <- match.arg(statistic)
  error <- match.arg(error)
  if (identical(time_basis, "nominal") && is.null(settings[["nominal_time"]])) {
    stop("The nominal time basis needs a nominal time column.", call. = FALSE)
  }
  label <- function(x) {
    x <- as.character(x)
    x[is.na(x) | !nzchar(trimws(x))] <- "(missing)"
    x
  }
  fields <- c("concentration", "actual_time", if (identical(time_basis, "nominal")) "nominal_time",
              "usable", "blq_substituted")
  prepared <- do.call(opnca_tensors, c(
    list(data = data),
    settings[intersect(c("id", "time", "nominal_time", "concentration", "dose", "route", "lloq", "blq",
                         "missing", "excluded", "blq_predose", "blq_postdose", "blq_terminal"), names(settings))],
    list(stage = "prepared", fields = fields)
  ))
  tensors <- prepared$tensors
  masks <- prepared$masks
  profile_id <- rownames(tensors$concentration)

  first <- match(profile_id, as.character(data[[settings$id]]))
  profile_group <- if (length(groups) == 0L) {
    rep("(all profiles)", length(profile_id))
  } else {
    do.call(paste, c(lapply(groups, function(col) label(data[[col]][first])), sep = " \u00d7 "))
  }
  time <- if (identical(time_basis, "nominal")) tensors$nominal_time else tensors$actual_time
  rows <- which(masks$usable & !is.na(tensors$concentration) & !is.na(time), arr.ind = TRUE)
  long <- data.frame(
    group = profile_group[rows[, 1L]],
    time = signif(time[rows], 9L),
    conc = tensors$concentration[rows],
    substituted = masks$blq_substituted[rows],
    stringsAsFactors = FALSE
  )
  order_of <- if (length(groups) == 0L) "(all profiles)" else unique(profile_group)
  out <- list()
  for (g in order_of) {
    one <- long[long$group == g, , drop = FALSE]
    for (t in sort(unique(one$time))) {
      cell <- one[one$time == t, , drop = FALSE]
      x <- cell$conc
      if (identical(statistic, "geometric")) {
        x <- x[x > 0]
        y <- log(x)
      } else {
        y <- x
      }
      n_stat <- length(y)
      centre <- if (n_stat > 0L) mean(y) else NA_real_
      spread <- if (identical(error, "none") || n_stat < 2L) {
        NA_real_
      } else if (identical(error, "sd")) {
        stats::sd(y)
      } else {
        stats::sd(y) / sqrt(n_stat)
      }
      if (identical(statistic, "geometric")) {
        centre <- exp(centre)
        spread <- exp(spread)
        lower <- centre / spread
        upper <- centre * spread
      } else {
        lower <- centre - spread
        upper <- centre + spread
      }
      out[[length(out) + 1L]] <- data.frame(
        grouping = grouping, group = g, time = t, n = nrow(cell),
        n_blq_substituted = sum(cell$substituted), n_stat = n_stat,
        mean = centre, spread = spread, lower = lower, upper = upper,
        stringsAsFactors = FALSE
      )
    }
  }
  if (length(out) == 0L) {
    return(data.frame(
      grouping = character(), group = character(), time = numeric(), n = integer(),
      n_blq_substituted = integer(), n_stat = integer(), mean = numeric(), spread = numeric(),
      lower = numeric(), upper = numeric(), stringsAsFactors = FALSE
    ))
  }
  result <- do.call(rbind, out)
  rownames(result) <- NULL
  result
}

# The mean table of a request: the run's settings, the selected grouping view's columns
# and the three choices. Returns list(table =, options =, settings =, view =).
.opnca_app_mean_for_request <- function(data, body, options = .opnca_app_mean_options(body), plan = NULL) {
  settings <- .opnca_app_mean_settings(data, body)
  plan <- plan %||% .opnca_app_grouping_plan(data, body, settings[c("id", "time", "concentration", "dose", "route")])
  view <- .opnca_app_selected_view(plan, body[["grouping_view"]])
  table <- .opnca_app_mean_profiles(
    data, settings, groups = as.character(unlist(view$columns)), grouping = view$label,
    time_basis = options$time_basis, statistic = options$statistic, error = options$error
  )
  list(table = table, options = options, settings = settings, view = view)
}

.opnca_route_dataset_mean_profiles <- function(request, response, body, port, dataset_env) {
  .opnca_route_validate_host(request, port)
  missing_dataset <- .opnca_app_require_dataset(dataset_env)
  if (!is.null(missing_dataset)) {
    response$status <- 404L
    return(missing_dataset)
  }
  required <- .opnca_app_blq_rules_required(response, dataset_env, body %||% list(), method = FALSE)
  if (!is.null(required)) {
    return(required)
  }
  body <- body %||% list()
  options <- tryCatch(.opnca_app_mean_options(body), error = function(e) e)
  if (inherits(options, "error")) {
    response$status <- 400L
    return(.opnca_error_envelope("INVALID_MEAN_SETTINGS", conditionMessage(options)))
  }
  if (is.null(options)) {
    response$status <- 400L
    return(.opnca_error_envelope(
      "MEAN_SETTINGS_REQUIRED",
      paste0("Choose the time the mean is taken over (time_basis: ",
             paste(.opnca_app_mean_time_bases(), collapse = " or "), ").")
    ))
  }
  result <- tryCatch(.opnca_app_mean_for_request(dataset_env$data, body, options), error = function(e) e)
  if (inherits(result, "error")) {
    response$status <- if (grepl("^Column\\(s\\) not found", conditionMessage(result))) 400L else 422L
    return(.opnca_error_envelope("MEAN_PROFILES_FAILED", conditionMessage(result)))
  }
  .opnca_ok_envelope(list(
    table = result$table, time_basis = options$time_basis, statistic = options$statistic,
    error = options$error, grouping_view = result$view$id, grouping = result$view$label,
    blq_rules = result$settings[c("blq_predose", "blq_postdose", "blq_terminal")]
  ))
}
