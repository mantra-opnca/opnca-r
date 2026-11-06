# Grouping views for the app (opnca-r#37).
#
# The Data view declares *available* grouping metadata: extra dataset columns, plus the
# mapped Dose and Route columns. A "view" is one way to display results by that
# metadata: None, Dose, Route, one extra column, or an explicitly defined combination of
# two or more columns. A calculation runs `opnca()` once with every column the usable
# views need, and each view's summary is `summary(fit, by = <its columns>)` from the
# shared core implementation. Nothing here computes a statistic; this file validates the
# declaration, decides which views the data supports, and labels groups.

.opnca_app_grouping_schema_version <- 1L
.opnca_app_grouping_max_columns <- 12L
.opnca_app_grouping_max_views <- 30L
.opnca_app_grouping_reserved <- c("metric", "profile_id")
.opnca_app_grouping_builtin_labels <- c(none = "None", dose = "Dose", route = "Route")

.opnca_app_grouping_error <- function(message, status = 400L) {
  structure(
    class = c("opnca_grouping_error", "error", "condition"),
    list(message = message, call = NULL, status = status)
  )
}

.opnca_app_grouping_stop <- function(..., status = 400L) {
  stop(.opnca_app_grouping_error(paste0(...), status))
}

# The label a group shows everywhere: a missing or blank grouping value is its own,
# explicit "(missing)" group. The same helper formats the summaries' group columns and
# the per-profile labels, so a legend always matches its summary row.
.opnca_app_group_label <- function(x) {
  x <- as.character(x)
  x[is.na(x) | !nzchar(trimws(x))] <- "(missing)"
  x
}

.opnca_app_view_id <- function(kind, columns) {
  enc <- function(x) vapply(x, utils::URLencode, character(1), reserved = TRUE, USE.NAMES = FALSE)
  switch(kind,
    none = "none",
    dose = "dose",
    route = "route",
    column = paste0("col:", enc(columns)),
    combination = paste0("combo:", paste(enc(columns), collapse = "+")),
    stop("unknown view kind", call. = FALSE)
  )
}

# Filename-safe, collision-free slugs for a set of views, derived from the columns (not
# the label), so a rename never changes a file name. The server always recomputes them.
.opnca_app_view_slugs <- function(kinds, columns) {
  slug <- vapply(seq_along(kinds), function(i) {
    if (identical(kinds[[i]], "none")) {
      return("all-profiles")
    }
    s <- gsub("[^a-z0-9]+", "-", tolower(paste(columns[[i]], collapse = "-by-")))
    s <- gsub("^-+|-+$", "", s)
    if (nzchar(s)) s else "view"
  }, character(1))
  seen <- character(0)
  for (i in seq_along(slug)) {
    base <- slug[[i]]
    k <- 2L
    while (slug[[i]] %in% seen) {
      slug[[i]] <- paste0(base, "-", k)
      k <- k + 1L
    }
    seen <- c(seen, slug[[i]])
  }
  slug
}

# Whether one dataset column is constant within every profile, by the rule
# `opnca(group_by = )` applies (the core's `rust_profile_groups`), so the app never
# promises a grouping the calculation would refuse.
# Returns list(status = "ok" | "inconsistent" | "invalid", varying = <profile ids>,
# message = <core message or "">).
.opnca_app_column_consistency <- function(ids, values, column) {
  text <- .opnca_group_text(values)
  check <- tryCatch(rust_profile_groups(ids, column, list(text)), error = function(e) e)
  if (!inherits(check, "error")) {
    return(list(status = "ok", varying = character(0), message = ""))
  }
  msg <- conditionMessage(check)
  if (!grepl("not constant within profile", msg, fixed = TRUE)) {
    return(list(status = "invalid", varying = character(0), message = msg))
  }
  v <- trimws(text)
  v[v %in% c("", "NA")] <- NA
  num <- suppressWarnings(as.numeric(v))
  key <- ifelse(is.na(v), "<missing>", ifelse(is.finite(num), paste0("n:", sprintf("%.15g", num)), paste0("s:", v)))
  by_id <- split(seq_along(ids), ids)
  varying <- names(by_id)[vapply(by_id, function(i) length(unique(key[i])) > 1L, logical(1))]
  list(status = "inconsistent", varying = varying, message = msg)
}

# An array of objects arrives as a list of lists, or, from the app's JSON parser, as a data
# frame (one row per object, list columns for arrays). Either becomes a list of lists.
.opnca_app_rows <- function(x) {
  if (is.null(x)) {
    return(list())
  }
  if (is.data.frame(x)) {
    return(lapply(seq_len(nrow(x)), function(i) {
      row <- lapply(names(x), function(n) {
        v <- x[[n]]
        if (is.list(v)) v[[i]] else v[[i]]
      })
      names(row) <- names(x)
      row
    }))
  }
  x
}

# Why a column cannot group the data, for a disabled view or a data-check finding.
.opnca_app_column_reason <- function(column, check) {
  if (identical(check$status, "inconsistent")) {
    paste0(
      "'", column, "' changes within ", max(length(check$varying), 1L), " profile(s)",
      if (length(check$varying)) paste0(": ", .opnca_app_qc_ids(check$varying)) else ""
    )
  } else {
    paste0("'", column, "' cannot be used: ", check$message)
  }
}

# Per-column grouping eligibility for the data checks: whether Dose, Route and each
# declared extra column is constant within every profile, so the Data view can disable a
# view with an explanation before any calculation runs.
.opnca_app_grouping_eligibility <- function(data, ids, dose, route, extras) {
  cols <- list()
  for (spec in list(list("dose", dose), list("route", route))) {
    if (!is.null(spec[[2L]])) cols[[length(cols) + 1L]] <- list(role = spec[[1L]], column = spec[[2L]])
  }
  for (col in unique(extras)) {
    if (!(col %in% c(dose, route))) cols[[length(cols) + 1L]] <- list(role = "extra", column = col)
  }
  lapply(cols, function(spec) {
    values <- data[[spec$column]]
    check <- .opnca_app_column_consistency(ids, values, spec$column)
    text <- .opnca_group_text(values)
    levels <- unique(trimws(text[!is.na(text) & nzchar(trimws(text)) & trimws(text) != "NA"]))
    list(
      role = spec$role, column = spec$column, eligible = identical(check$status, "ok"),
      reason = if (identical(check$status, "ok")) NULL else .opnca_app_column_reason(spec$column, check),
      n_levels = length(levels),
      n_profiles_varying = length(check$varying),
      varying_profiles = I(utils::head(check$varying, 20L))
    )
  })
}

# A JSON array of strings arrives as a list or a character vector.
.opnca_app_chr <- function(x) {
  if (is.null(x)) {
    return(character(0))
  }
  if (is.list(x) && any(vapply(x, function(e) is.list(e) || length(e) != 1L, logical(1)))) {
    .opnca_app_grouping_stop("grouping column lists must be arrays of column names")
  }
  x <- unlist(x, use.names = FALSE)
  if (is.null(x)) {
    return(character(0))
  }
  if (!is.character(x) || anyNA(x)) {
    .opnca_app_grouping_stop("grouping column lists must be arrays of column names")
  }
  x
}

.opnca_app_grouping_roles <- function(col_args, body) {
  roles <- c(
    unlist(col_args[c("id", "time", "concentration", "dose", "route")], use.names = FALSE),
    body$excluded, body$tau_column,
    unlist(body[c("nominal_time", "infusion_duration", "lloq", "blq", "missing")], use.names = FALSE)
  )
  roles <- as.character(unlist(roles, use.names = FALSE))
  unique(roles[!is.na(roles) & nzchar(roles)])
}

# Normalise the request's `grouping` block into a data frame-like list of views, check
# every rule that does not need the data's values, and return
# list(extras, views = list(list(id, label, kind, columns)), default).
.opnca_app_grouping_parse <- function(data, grouping, col_args, body) {
  if (!is.list(grouping)) {
    .opnca_app_grouping_stop("`grouping` must be an object")
  }
  version <- grouping$schema_version %||% .opnca_app_grouping_schema_version
  if (!identical(as.integer(version), .opnca_app_grouping_schema_version)) {
    .opnca_app_grouping_stop("Unsupported grouping schema_version ", format(version), "; expected ", .opnca_app_grouping_schema_version, ".")
  }
  extras <- unique(.opnca_app_chr(grouping$columns))
  if (length(extras) > .opnca_app_grouping_max_columns) {
    .opnca_app_grouping_stop("At most ", .opnca_app_grouping_max_columns, " additional grouping columns are supported.")
  }
  roles <- .opnca_app_grouping_roles(col_args, body)
  dose_col <- col_args$dose
  route_col <- col_args$route

  bad <- intersect(extras, .opnca_app_grouping_reserved)
  if (length(bad) > 0L) {
    .opnca_app_grouping_stop("Column name(s) reserved by the results cannot be grouping columns: ", paste(bad, collapse = ", "))
  }
  absent <- .opnca_app_missing_columns(data, extras)
  if (length(absent) > 0L) {
    .opnca_app_grouping_stop("Column(s) not found in the loaded dataset: ", paste(absent, collapse = ", "))
  }
  mapped <- intersect(extras, roles)
  if (length(mapped) > 0L) {
    .opnca_app_grouping_stop(
      "Column(s) ", paste(mapped, collapse = ", "), " are mapped to an analysis role; ",
      "Dose and Route are built-in views, and other roles cannot be grouping columns."
    )
  }

  raw_views <- .opnca_app_rows(grouping$views)
  if (!is.list(raw_views)) {
    .opnca_app_grouping_stop("`grouping$views` must be an array")
  }
  if (length(raw_views) > .opnca_app_grouping_max_views) {
    .opnca_app_grouping_stop("At most ", .opnca_app_grouping_max_views, " grouping views are supported.")
  }
  allowed <- unique(c(dose_col, route_col, extras))
  views <- list()
  seen_ids <- character(0)
  seen_labels <- character(0)
  seen_cols <- character(0)
  for (v in raw_views) {
    if (!is.list(v)) {
      .opnca_app_grouping_stop("Each grouping view must be an object with id, label, kind and columns.")
    }
    kind <- as.character(v$kind %||% "")
    id <- as.character(v$id %||% "")
    label <- trimws(as.character(v$label %||% ""))
    cols <- .opnca_app_chr(v$columns)
    if (length(kind) != 1L || !(kind %in% c("none", "dose", "route", "column", "combination"))) {
      .opnca_app_grouping_stop("Unknown grouping view kind '", paste(kind, collapse = ""), "'.")
    }
    if (length(id) != 1L || !nzchar(id) || nchar(id) > 200L) {
      .opnca_app_grouping_stop("Every grouping view needs an id of 1 to 200 characters.")
    }
    if (id %in% seen_ids) {
      .opnca_app_grouping_stop("Duplicate grouping view id '", id, "'.")
    }
    if (length(label) != 1L || !nzchar(label) || nchar(label) > 200L) {
      .opnca_app_grouping_stop("Grouping view '", id, "' needs a label of 1 to 200 characters.")
    }
    if (kind == "combination" && tolower(label) %in% tolower(.opnca_app_grouping_builtin_labels)) {
      .opnca_app_grouping_stop("The label '", label, "' is reserved for a built-in view; name the combination differently.")
    }
    if (tolower(label) %in% seen_labels) {
      .opnca_app_grouping_stop("Duplicate grouping view label '", label, "'.")
    }
    switch(kind,
      none = if (length(cols) > 0L) .opnca_app_grouping_stop("The None view has no columns."),
      dose = {
        if (is.null(dose_col) || !identical(cols, dose_col)) {
          .opnca_app_grouping_stop("The Dose view must use the mapped dose column.")
        }
      },
      route = {
        if (is.null(route_col) || !identical(cols, route_col)) {
          .opnca_app_grouping_stop("The Route view must use the mapped route column.")
        }
      },
      column = if (length(cols) != 1L || !(cols %in% extras)) {
        .opnca_app_grouping_stop("A column view must name exactly one declared additional column.")
      },
      combination = {
        if (length(cols) < 2L) {
          .opnca_app_grouping_stop("A combination needs at least two columns; '", label, "' has ", length(cols), ".")
        }
        if (anyDuplicated(cols)) {
          .opnca_app_grouping_stop("A combination cannot repeat a column ('", label, "').")
        }
        outside <- setdiff(cols, allowed)
        if (length(outside) > 0L) {
          .opnca_app_grouping_stop(
            "Combination '", label, "' uses column(s) that are not Dose, Route or a declared additional column: ",
            paste(outside, collapse = ", ")
          )
        }
      }
    )
    key <- paste(kind == "none", paste(cols, collapse = "\r"))
    if (key %in% seen_cols) {
      .opnca_app_grouping_stop("Grouping view '", label, "' duplicates another view with the same columns in the same order.")
    }
    seen_ids <- c(seen_ids, id)
    seen_labels <- c(seen_labels, tolower(label))
    seen_cols <- c(seen_cols, key)
    views[[length(views) + 1L]] <- list(id = id, label = label, kind = kind, columns = cols)
  }
  default <- grouping$default_view
  if (!is.null(default)) {
    default <- as.character(default)
    if (length(default) != 1L || !nzchar(default) || !(default %in% c(seen_ids, "none"))) {
      .opnca_app_grouping_stop("`default_view` must be the id of one of the declared views.")
    }
  }
  list(extras = extras, views = views, default = default)
}

# The plan for one calculation: the validated views, which of them the data supports,
# the union of columns `opnca()` needs (in first-appearance order across the usable
# views), and the effective default. A legacy body with only `group_by` becomes one
# combination of the whole tuple (plus None), so older clients see unchanged output.
.opnca_app_grouping_plan <- function(data, body, col_args) {
  ids <- .opnca_profile_ids(data, col_args$id)
  legacy <- is.null(body$grouping)
  if (legacy) {
    group_by <- unique(.opnca_app_group_by(body$group_by))
    views <- list(list(id = "none", label = "None", kind = "none", columns = character(0)))
    if (length(group_by) > 0L) {
      kind <- if (length(group_by) == 1L) "column" else "combination"
      views <- c(list(list(
        id = "legacy", label = paste(group_by, collapse = " \u00d7 "), kind = kind, columns = group_by
      )), views)
    }
    parsed <- list(extras = group_by, views = views, default = views[[1L]]$id)
  } else {
    parsed <- .opnca_app_grouping_parse(data, body$grouping, col_args, body)
    if (!any(vapply(parsed$views, function(v) v$kind == "none", logical(1)))) {
      parsed$views <- c(list(list(id = "none", label = "None", kind = "none", columns = character(0))), parsed$views)
    }
  }

  # Which columns can group this data: constant within every profile.
  all_cols <- unique(unlist(lapply(parsed$views, function(v) v$columns), use.names = FALSE))
  absent <- .opnca_app_missing_columns(data, all_cols)
  if (length(absent) > 0L) {
    .opnca_app_grouping_stop("Column(s) not found in the loaded dataset: ", paste(absent, collapse = ", "))
  }
  consistency <- lapply(all_cols, function(col) .opnca_app_column_consistency(ids, data[[col]], col))
  names(consistency) <- all_cols
  built_in_cols <- c(col_args$dose, col_args$route)
  unusable <- list()
  for (col in all_cols) {
    check <- consistency[[col]]
    if (check$status == "ok") next
    reason <- .opnca_app_column_reason(col, check)
    if (col %in% built_in_cols && !legacy) {
      # A Dose or Route that varies within a profile only disables its views.
      unusable[[col]] <- reason
    } else {
      # A declared additional column must stay consistent: report it exactly as
      # opnca(group_by = ) would, so the existing message and status are unchanged.
      .opnca_app_grouping_stop(
        if (nzchar(check$message)) check$message else paste0("Grouping column ", reason, "."),
        " (", reason, ")",
        status = 422L
      )
    }
  }
  views <- lapply(parsed$views, function(v) {
    bad <- intersect(v$columns, names(unusable))
    v$status <- if (length(bad) > 0L) "disabled" else "ok"
    v$reason <- if (length(bad) > 0L) {
      paste0(unusable[[bad[[1L]]]], "; this view is unavailable.")
    } else {
      NULL
    }
    v
  })
  ok <- Filter(function(v) v$status == "ok", views)
  union <- unique(unlist(lapply(ok, function(v) v$columns), use.names = FALSE))
  if (is.null(union)) union <- character(0)

  slugs <- .opnca_app_view_slugs(
    vapply(views, function(v) v$kind, character(1)),
    lapply(views, function(v) v$columns)
  )
  for (i in seq_along(views)) {
    views[[i]]$slug <- slugs[[i]]
  }

  ids_by_view <- vapply(views, function(v) v$id, character(1))
  default <- parsed$default
  fallback <- NULL
  if (is.null(default)) {
    default <- "none"
  } else if (identical(views[[match(default, ids_by_view)]]$status, "disabled")) {
    fallback <- list(requested = default, reason = views[[match(default, ids_by_view)]]$reason)
    default <- "none"
  }
  list(
    union = union, views = views, default = default, fallback = fallback,
    legacy = legacy, extras = parsed$extras
  )
}

# Per-view summaries and profile labels from one fit. Every statistic is
# `summary(fit, by = )`; the only work here is labelling a missing value "(missing)".
.opnca_app_grouping_summaries <- function(fit, plan) {
  summaries <- list()
  profile_groups <- list()
  groups <- fit$groups
  all_ids <- unique(as.character(fit$results$profile_id))
  for (i in seq_along(plan$views)) {
    v <- plan$views[[i]]
    if (v$status != "ok") next
    s <- as.data.frame(structure(summary(fit, by = v$columns), class = "data.frame"), stringsAsFactors = FALSE)
    for (col in v$columns) {
      s[[col]] <- .opnca_app_group_label(s[[col]])
    }
    summaries[[v$id]] <- s
    plan$views[[i]]$n_groups <- if (length(v$columns) == 0L) 1L else nrow(unique(s[v$columns]))
    if (length(v$columns) == 0L) {
      ids <- all_ids
      labels <- rep("(all profiles)", length(ids))
    } else {
      ids <- as.character(groups$profile_id)
      labels <- do.call(paste, c(lapply(v$columns, function(col) .opnca_app_group_label(groups[[col]])), sep = " \u00d7 "))
    }
    profile_groups[[v$id]] <- as.list(stats::setNames(labels, ids))
  }
  list(summaries = summaries, profile_groups = profile_groups, views = plan$views)
}

# The views as the calculate response reports them (ids, labels, columns, whether the
# data supports each one and why not, and how many groups it has).
.opnca_app_grouping_views_json <- function(plan) {
  lapply(plan$views, function(v) {
    out <- list(
      id = v$id, label = v$label, kind = v$kind, columns = I(v$columns),
      slug = v$slug, status = v$status
    )
    if (!is.null(v$reason)) out$reason <- v$reason
    if (!is.null(v$n_groups)) out$n_groups <- v$n_groups
    out
  })
}
