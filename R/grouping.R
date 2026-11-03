# Composite profile identity and grouping columns (opnca-r#21, opnca#68).
#
# Grouping columns are profile metadata: they label a profile but never enter the batch
# the engine sees, so they cannot change an estimate or a provenance hash. Validation,
# label normalisation and the grouped summary are done by the core's shared
# implementation (`opnca_io::grouping`), the same code `opnca calculate --group-col` and
# the MCP server use.

# Profile keys for a one- or several-column `id`. One column keeps its values as they
# are; several are joined into the MCP prepared datasets' composite PROFILE_KEY (values
# joined with "|", with "|" and "\" escaped).
.opnca_profile_ids <- function(data, id) {
  if (!is.character(id) || length(id) < 1L || anyNA(id) || any(!nzchar(id))) {
    stop("`id` must name one or more columns of `data`", call. = FALSE)
  }
  if (anyDuplicated(id)) {
    stop("`id` lists a column more than once", call. = FALSE)
  }
  absent <- setdiff(id, names(data))
  if (length(absent) > 0L) {
    stop("id column(s) not found in data: ", paste(absent, collapse = ", "), call. = FALSE)
  }
  if (length(id) == 1L) {
    return(as.character(data[[id]]))
  }
  parts <- lapply(id, function(col) trimws(as.character(data[[col]])))
  incomplete <- Reduce(`|`, lapply(parts, is.na))
  if (any(incomplete)) {
    stop(
      "id column(s) ", paste(id, collapse = ", "), " are NA on ", sum(incomplete),
      " row(s) (first: row ", which(incomplete)[1L], "); every row needs a complete profile identity",
      call. = FALSE
    )
  }
  rust_composite_key(parts)
}

# A grouping column as text for the shared normaliser. Doubles are written with 17
# significant digits, so the core's shortest round-trip form gives the same label as the
# same value read from a CSV file (`10` and `10.0` are one group).
.opnca_group_text <- function(x) {
  if (is.factor(x)) {
    x <- as.character(x)
  }
  if (is.double(x)) {
    return(ifelse(is.na(x), NA_character_, sprintf("%.17g", x)))
  }
  as.character(x)
}

# `group_by` as data columns and output labels. Names relabel a column, so
# `c(COHORT = "GROUP:COHORT")` reads GROUP:COHORT and reports it as COHORT.
.opnca_group_spec <- function(group_by, data) {
  if (is.null(group_by) || length(group_by) == 0L) {
    return(NULL)
  }
  if (!is.character(group_by) || anyNA(group_by) || any(!nzchar(group_by))) {
    stop("`group_by` must be a character vector of column names in `data`", call. = FALSE)
  }
  labels <- names(group_by)
  if (is.null(labels)) {
    labels <- unname(group_by)
  }
  labels[is.na(labels) | !nzchar(labels)] <- unname(group_by)[is.na(labels) | !nzchar(labels)]
  absent <- setdiff(unname(group_by), names(data))
  if (length(absent) > 0L) {
    stop("group_by column(s) not found in data: ", paste(absent, collapse = ", "), call. = FALSE)
  }
  list(columns = unname(group_by), labels = unname(labels))
}

# Per-profile grouping table (profile_id plus one character column per label, NA when
# missing), validated constant within each profile by the core. NULL without group_by.
.opnca_profile_groups <- function(data, ids, group_by) {
  spec <- .opnca_group_spec(group_by, data)
  if (is.null(spec)) {
    return(NULL)
  }
  g <- rust_profile_groups(
    ids,
    spec$labels,
    lapply(spec$columns, function(col) .opnca_group_text(data[[col]]))
  )
  for (note in g$notes) {
    message(note)
  }
  out <- data.frame(profile_id = g$profile_id, stringsAsFactors = FALSE)
  for (label in spec$labels) {
    out[[label]] <- g$values[[label]]
  }
  out
}

# Insert the identity components (several-column `id`) and the grouping labels after
# `profile_id` in the result columns. A grouping label that names an identity column
# replaces it, so no column appears twice.
.opnca_attach_profile_columns <- function(results, data, ids, id, groups) {
  extra <- list()
  if (length(id) > 1L) {
    first <- !duplicated(ids)
    idx <- match(results$profile_id, ids[first])
    for (col in id) {
      extra[[col]] <- data[[col]][first][idx]
    }
  }
  if (!is.null(groups)) {
    idx <- match(results$profile_id, groups$profile_id)
    for (label in setdiff(names(groups), "profile_id")) {
      extra[[label]] <- groups[[label]][idx]
    }
  }
  if (length(extra) == 0L) {
    return(results)
  }
  rest <- results[setdiff(names(results), "profile_id")]
  clash <- intersect(names(extra), names(rest))
  if (length(clash) > 0L) {
    stop(
      "column name(s) ", paste(clash, collapse = ", "),
      " are used by the results; rename the id or group_by column(s)",
      call. = FALSE
    )
  }
  c(results["profile_id"], extra, rest)
}

#' Grouped summary of an `opnca_fit`
#'
#' Descriptive statistics of every metric by the full combination of the fit's
#' `group_by` columns, or by a subset of them. Each row is specific to one group,
#' metric, estimand, imputation sensitivity variant and unit, so observed-only,
#' model-assisted and multiple-imputation results are never pooled. Only results with
#' status `"ok"` and a finite value contribute to the statistics; every other status is
#' counted in its own column, and an `"ok"` result without a finite value is counted as
#' failed.
#'
#' The statistics are the sample mean, SD (`n - 1`) and CV% (`SD / |mean|`), the
#' geometric mean and geometric CV% (`sqrt(exp(s^2) - 1)`, with `s` the SD of the
#' logs) over strictly positive values only (`n_positive`), the median, the minimum and
#' the maximum. They come from the same Rust implementation as
#' `opnca calculate --group-summary` and the MCP server's grouped summaries, so the
#' three agree on groups, counts and values. Without `group_by` the summary has one
#' overall group.
#'
#' A missing grouping value (`NA` or blank) is its own group, shown as `NA`.
#'
#' @param object An `opnca_fit`.
#' @param by Optional character vector: a subset of the fit's `group_by` labels, in
#'   the order to group by. `NULL` (default) uses all of them.
#' @param ... Unused.
#' @return An `opnca_group_summary` data frame with the group columns, `metric`,
#'   `estimand`, `sensitivity_index`, `sensitivity_shift_log`, `unit`, `n_profiles`,
#'   `n_contributing`, `n_not_identifiable`, `n_insufficient_data`, `n_failed`,
#'   `n_flagged` (results with a quality flag other than the estimand markers),
#'   `n_positive`, `mean`, `sd`, `cv_pct`, `geomean`, `geocv_pct`, `median`, `min` and
#'   `max`.
#' @examples
#' d <- read.csv(system.file("extdata", "ascending_dose_sample.csv", package = "opnca"))
#' fit <- opnca(d, group_by = "COHORT", metrics = c("cmax", "auclast"))
#' summary(fit)
#' @export
#' @method summary opnca_fit
summary.opnca_fit <- function(object, by = NULL, ...) {
  r <- object$results
  g <- object$groups
  labels <- if (is.null(g)) character(0) else setdiff(names(g), "profile_id")
  if (!is.null(by) && (!is.character(by) || anyNA(by))) {
    stop("`by` must be a character vector of the fit's group_by labels", call. = FALSE)
  }
  out <- rust_group_summary(
    profile_id = as.character(r$profile_id),
    metric = as.character(r$metric),
    estimand = as.character(r$estimand),
    unit = as.character(r$unit),
    status = as.character(r$status),
    value = as.double(r$value),
    flags = as.character(r$flags),
    sensitivity_index = as.integer(r$sensitivity_index),
    sensitivity_shift_log = as.double(r$sensitivity_shift_log),
    group_profiles = if (is.null(g)) character(0) else as.character(g$profile_id),
    group_columns = labels,
    group_values = if (is.null(g)) list() else lapply(labels, function(l) g[[l]]),
    by = by
  )
  df <- as.data.frame(out, stringsAsFactors = FALSE, check.names = FALSE)
  class(df) <- c("opnca_group_summary", "data.frame")
  df
}

#' @rdname summary.opnca_fit
#' @param x An `opnca_group_summary`.
#' @export
#' @method print opnca_group_summary
print.opnca_group_summary <- function(x, ...) {
  at <- match("metric", names(x))
  if (!is.na(at)) {
    cols <- names(x)[seq_len(at - 1L)]
    cat(sprintf(
      "<opnca_group_summary> by %s: %d row(s); statistics use status \"ok\" results only, and each estimand is summarised separately\n",
      if (length(cols)) paste(cols, collapse = " x ") else "(all profiles)", nrow(x)
    ))
  }
  print(structure(x, class = "data.frame"), ...)
  invisible(x)
}
