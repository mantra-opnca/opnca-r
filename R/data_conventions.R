# Data-format convenience checks (opnca-r issue #2). Pure R-side structural
# inspection of a data frame's column names/types/unit labels against the
# opnca-native, ADaM PC/EX, and NONMEM-style conventions. This file
# deliberately makes zero calls into any `rust_*` wrapper: it never computes
# a PK quantity, only inspects `names()`/`class()`/sampled values of the data
# frame the caller is about to hand to `opnca()`. That means it is exempt
# from R/opnca.R's "exactly one Rust call per invocation" rule by
# construction, not by exception - there is nothing here for that rule to
# apply to.
#
# Explicitly NOT in scope, per the issue itself: no automatic dataset
# transformation/coercion, no unit conversion math, and no mandatory gate
# inside opnca() - these are opt-in diagnostics a caller runs by choice.

# Column-role -> real-column-name(s) mapping for opnca's own native
# convention (see docs/guide/03_data_formats.md at the monorepo root, which
# this list must be kept in sync with).
.opnca_native_spec <- function() {
  list(
    standard = "opnca",
    label = "opnca-native",
    roles = list(
      id = list(column = "USUBJID", required = TRUE),
      time = list(column = "ACTUAL_TIME", required = TRUE),
      concentration = list(column = "CONC", required = TRUE),
      dose = list(column = "DOSE", required = FALSE),
      route = list(column = "ROUTE", required = TRUE),
      nominal_time = list(column = "NOMINAL_TIME", required = FALSE),
      infusion_duration = list(column = "INF_DUR", required = FALSE),
      lloq = list(column = "LLOQ", required = FALSE),
      blq = list(column = "BLQ", required = FALSE),
      missing = list(column = "MISSING", required = FALSE),
      excluded = list(column = "EXCLUDED", required = FALSE)
    )
  )
}

# Column-role -> real-column-name(s) mapping for CDISC ADaM PC (Pharmacokinetic
# Concentrations) and EX (Exposure) domains. Per-role `note` entries flag
# known structural gaps between ADaM and opnca's own schema rather than
# silently assuming a conversion.
.adam_pc_ex_spec <- function() {
  list(
    standard = "adam",
    label = "ADaM PC/EX",
    roles = list(
      id = list(column = "USUBJID", required = TRUE),
      time = list(
        column = c("PCELTM", "PCDTC"),
        required = TRUE,
        note = paste(
          "ADaM has no single required elapsed-time column: PCELTM (elapsed",
          "time from dosing) is used directly if present; otherwise a caller",
          "must derive elapsed time from PCDTC relative to EXSTDTC before",
          "calling opnca() - this package does not perform that derivation."
        )
      ),
      concentration = list(column = "PCSTRESN", required = TRUE, unit_column = "PCSTRESU"),
      dose = list(column = "EXDOSE", required = FALSE, unit_column = "EXDOSU"),
      route = list(
        column = "EXROUTE",
        required = TRUE,
        note = paste(
          "EXROUTE holds controlled-terminology terms (for example ORAL,",
          "INTRAVENOUS); recode them to a route opnca() accepts before",
          "calling it - see the \"Route\" section of ?opnca."
        )
      ),
      nominal_time = list(column = "PCTPTNUM", required = FALSE),
      infusion_duration = list(column = NA_character_, required = FALSE),
      lloq = list(column = "PCLLOQ", required = FALSE),
      blq = list(
        column = NA_character_,
        required = FALSE,
        note = paste(
          "ADaM has no boolean BLQ column; below-quantification status is",
          "usually carried in PCSTRESC (e.g. \"BLQ\") or PCSTAT. Derive an",
          "explicit BLQ column from one of those before calling opnca()."
        )
      ),
      missing = list(column = "PCSTAT", required = FALSE),
      excluded = list(column = "PCREASND", required = FALSE)
    )
  )
}

# Column-role -> real-column-name(s) mapping for a common NONMEM-style
# dataset. NONMEM has no standard route column and records dose on
# EVID==1 event rows rather than repeated per observation, both flagged
# via `note`.
.nonmem_spec <- function() {
  list(
    standard = "nonmem",
    label = "NONMEM-style",
    roles = list(
      id = list(column = "ID", required = TRUE),
      time = list(column = "TIME", required = TRUE),
      concentration = list(column = "DV", required = TRUE),
      dose = list(
        column = "AMT",
        required = FALSE,
        note = paste(
          "NONMEM records AMT on EVID==1 dosing-event rows, not repeated on",
          "every observation row; opnca expects a dose value present on",
          "every observation row for a subject. If EVID is present, exclude",
          "EVID==1 rows and forward-fill AMT before calling opnca()."
        )
      ),
      route = list(
        column = NA_character_,
        required = TRUE,
        note = paste(
          "NONMEM-style datasets have no standard route column, but opnca()",
          "needs one: add a column holding \"iv-bolus\", \"iv-infusion\" or",
          "\"extravascular\" (derived from CMT or the protocol), then pass its",
          "name as `route`. See the \"Route\" section of ?opnca."
        )
      ),
      nominal_time = list(column = NA_character_, required = FALSE),
      # NONMEM's duration data item is DUR (time). RATE is an infusion *rate*
      # (amount/time), which opnca() cannot use as a duration; `misleading_columns`
      # makes check_data_format() say so when only RATE is present.
      infusion_duration = list(
        column = "DUR",
        required = FALSE,
        misleading_columns = list(
          RATE = paste(
            "found NONMEM 'RATE' but no 'DUR'. RATE is an infusion rate",
            "(amount/time), not a duration, so it is not used for this role; derive",
            "a duration column yourself (DUR = AMT / RATE on the dosing record,",
            "for RATE > 0) and pass its name as `infusion_duration`."
          )
        )
      ),
      lloq = list(column = NA_character_, required = FALSE),
      blq = list(
        column = "BLQ",
        required = FALSE,
        note = paste(
          "BLQ is a common but non-standard addition to NONMEM datasets,",
          "not part of the NONMEM format itself; confirm its meaning before",
          "trusting it."
        )
      ),
      missing = list(column = "MDV", required = FALSE),
      excluded = list(column = NA_character_, required = FALSE)
    )
  )
}

.opnca_format_specs <- function() {
  list(opnca = .opnca_native_spec(), adam = .adam_pc_ex_spec(), nonmem = .nonmem_spec())
}

# Weighted column-name-overlap score for one spec against a data frame's
# column names: required roles count double, optional roles count once.
# A role's candidate column(s) may include NA entries (no real column
# exists under that convention) - those never count as present.
.spec_score <- function(spec, data_names) {
  matched_roles <- character(0)
  weight_matched <- 0
  weight_total <- 0
  for (role in names(spec$roles)) {
    def <- spec$roles[[role]]
    candidate_cols <- def$column[!is.na(def$column)]
    weight <- if (isTRUE(def$required)) 2 else 1
    weight_total <- weight_total + weight
    if (length(candidate_cols) > 0 && any(candidate_cols %in% data_names)) {
      matched_roles <- c(matched_roles, role)
      weight_matched <- weight_matched + weight
    }
  }
  list(score = if (weight_total > 0) weight_matched / weight_total else 0, matched_roles = matched_roles)
}

## `role` is always one of the 11 keys enumerated by a spec's own `roles`
## list (see `.opnca_native_spec()` et al.) - never arbitrary user input -
## so these two helpers trust that invariant rather than guarding against a
## role name or `NULL` column that can't actually occur.
.expected_type <- function(role) {
  switch(role,
    id = "any",
    time = "numeric",
    nominal_time = "numeric",
    concentration = "numeric",
    dose = "numeric",
    infusion_duration = "numeric",
    lloq = "numeric",
    route = "character",
    blq = "logical_or_numeric",
    missing = "logical_or_numeric",
    excluded = "logical_or_numeric"
  )
}

.dtype_ok <- function(role, col) {
  switch(.expected_type(role),
    numeric = is.numeric(col),
    character = is.character(col) || is.factor(col),
    logical_or_numeric = is.logical(col) || is.numeric(col),
    TRUE
  )
}

.format_sample_value <- function(col) {
  if (is.null(col) || length(col) == 0) {
    return(NA_character_)
  }
  non_na <- col[!is.na(col)]
  if (length(non_na) == 0) {
    return(NA_character_)
  }
  value <- as.character(non_na[[1]])
  if (nchar(value) > 40) {
    value <- paste0(substr(value, 1, 37), "...")
  }
  value
}

# Build the `columns`/`units`/`issues` detail tables for one spec against a
# real data frame, once a standard has been selected (detected or explicit).
.format_report_details <- function(spec, data) {
  data_names <- names(data)
  roles <- names(spec$roles)

  columns <- data.frame(
    role = roles,
    expected_opnca_arg = roles,
    found_column = NA_character_,
    present = FALSE,
    dtype_ok = NA,
    sample_value = NA_character_,
    required = vapply(spec$roles, function(def) isTRUE(def$required), logical(1)),
    stringsAsFactors = FALSE
  )

  issues <- character(0)

  for (i in seq_along(roles)) {
    role <- roles[i]
    def <- spec$roles[[role]]
    candidate_cols <- def$column[!is.na(def$column)]
    found <- candidate_cols[candidate_cols %in% data_names]

    if (length(found) > 0) {
      found_column <- found[[1]]
      columns$found_column[i] <- found_column
      columns$present[i] <- TRUE
      columns$dtype_ok[i] <- .dtype_ok(role, data[[found_column]])
      columns$sample_value[i] <- .format_sample_value(data[[found_column]])
      if (isFALSE(columns$dtype_ok[i])) {
        issues <- c(issues, sprintf(
          "Role '%s' (opnca argument '%s'): found column '%s' but its type does not look like the expected %s type.",
          role, role, found_column, .expected_type(role)
        ))
      }
    } else if (isTRUE(def$required)) {
      # A required role may have no standard column in a convention (route in
      # NONMEM-style data) and gets its own wording.
      if (length(candidate_cols) > 0L) {
        candidates_desc <- paste(candidate_cols, collapse = "' or '")
        issues <- c(issues, sprintf(
          "Role '%s' (opnca argument '%s') is required but no matching column was found (expected '%s').",
          role, role, candidates_desc
        ))
      } else {
        issues <- c(issues, sprintf(
          "Role '%s' (opnca argument '%s') is required but this convention has no standard column for it.",
          role, role
        ))
      }
    }

    # A column that looks like it fills this role but means something else (NONMEM
    # RATE vs DUR): never matched, but worth saying so rather than staying silent.
    if (length(found) == 0 && !is.null(def$misleading_columns)) {
      for (misleading in intersect(names(def$misleading_columns), data_names)) {
        issues <- c(issues, sprintf(
          "Role '%s' (opnca argument '%s'): %s",
          role, role, def$misleading_columns[[misleading]]
        ))
      }
    }

    if (!is.null(def$note)) {
      issues <- c(issues, sprintf("Role '%s' (opnca argument '%s'): %s", role, role, def$note))
    }
  }

  units_rows <- lapply(roles, function(role) {
    def <- spec$roles[[role]]
    unit_column <- def$unit_column
    if (is.null(unit_column) || !(unit_column %in% data_names)) {
      return(NULL)
    }
    data.frame(
      role = role,
      unit_column = unit_column,
      unit_value_found = .format_sample_value(data[[unit_column]]),
      stringsAsFactors = FALSE
    )
  })
  units_rows <- units_rows[!vapply(units_rows, is.null, logical(1))]
  units <- if (length(units_rows) > 0) {
    do.call(rbind, units_rows)
  } else {
    data.frame(role = character(0), unit_column = character(0), unit_value_found = character(0), stringsAsFactors = FALSE)
  }

  list(columns = columns, units = units, issues = issues)
}

#' Check whether input data follows a recognized column-naming convention
#'
#' Inspects a data frame's column names, basic types, and any concentration/
#' dose unit labels found against opnca's own native convention
#' (`USUBJID`/`ACTUAL_TIME`/`CONC`/...; see [the data format conventions article](https://mantra-opnca.github.io/opnca-r/articles/data-format-conventions.html)
#' and the monorepo's `docs/guide/03_data_formats.md`), CDISC ADaM PC/EX, and a
#' common NONMEM-style layout - and reports which one the data looks like,
#' what's missing or mismatched, and what unit labels (if any) were found.
#'
#' This function never transforms `data` and never calls into the Rust
#' engine: it inspects `names()`/`class()`/sampled values only, and unit
#' labels are echoed verbatim, never converted. Use [suggest_opnca_args()] to
#' turn a report into arguments for [opnca()].
#'
#' @param data A data frame to inspect.
#' @param standard One of `"auto"` (default, detect the best-matching
#'   convention), `"opnca"`, `"adam"`, or `"nonmem"` to check against a
#'   specific convention explicitly.
#' @return An `opnca_format_report` object: a list with `standard_detected`
#'   (a string, or `NA` when detection is ambiguous or nothing matches),
#'   `candidates` (a data frame of standard/score/matched_roles),
#'   `columns` (a data frame of role/expected_opnca_arg/found_column/present/
#'   dtype_ok/sample_value/required), `units` (a data frame of unit labels
#'   found, verbatim), and `issues` (a character vector of human-readable
#'   gaps).
#' @examples
#' theoph <- read.csv(system.file("extdata", "theoph_sample.csv", package = "opnca"))
#' report <- check_data_format(theoph)
#' report
#' @export
check_data_format <- function(data, standard = c("auto", "opnca", "adam", "nonmem")) {
  standard <- match.arg(standard)
  stopifnot(is.data.frame(data))

  specs <- .opnca_format_specs()
  data_names <- names(data)

  scored <- lapply(specs, .spec_score, data_names = data_names)
  candidates <- data.frame(
    standard = names(specs),
    score = vapply(scored, function(x) x$score, numeric(1)),
    matched_roles = vapply(scored, function(x) paste(x$matched_roles, collapse = ", "), character(1)),
    stringsAsFactors = FALSE
  )
  candidates <- candidates[order(-candidates$score), , drop = FALSE]
  rownames(candidates) <- NULL

  if (identical(standard, "auto")) {
    top_score <- candidates$score[1]
    if (top_score <= 0) {
      standard_detected <- NA_character_
      effective_standard <- "opnca"
    } else {
      top <- candidates$standard[candidates$score == top_score]
      if (length(top) > 1) {
        standard_detected <- NA_character_
        effective_standard <- top[1]
      } else {
        standard_detected <- top
        effective_standard <- top
      }
    }
  } else {
    standard_detected <- standard
    effective_standard <- standard
  }

  details <- .format_report_details(specs[[effective_standard]], data)

  structure(
    list(
      standard_detected = standard_detected,
      candidates = candidates,
      columns = details$columns,
      units = details$units,
      issues = details$issues
    ),
    class = "opnca_format_report"
  )
}

#' Suggest `opnca()` column-mapping arguments from a format report
#'
#' Turns a [check_data_format()] report into a named list of arguments ready
#' to splice into [opnca()] (e.g. via `do.call(opnca, c(list(data = x),
#' suggest_opnca_args(report)))`). A role with no confident column match is
#' omitted, with a warning when that role is required.
#'
#' This is a starting point, not a guarantee of correctness: it maps column
#' *names*, not semantics. For example, a NONMEM `AMT` column is suggested
#' for `dose` even though NONMEM's per-dosing-event-row convention generally
#' needs to be reshaped into opnca's per-observation-row convention first
#' (see the issues reported by [check_data_format()] and
#' [the data format conventions article](https://mantra-opnca.github.io/opnca-r/articles/data-format-conventions.html)).
#'
#' @param report An `opnca_format_report` from [check_data_format()].
#' @return A named list of arguments suitable for [opnca()].
#' @examples
#' theoph <- read.csv(system.file("extdata", "theoph_sample.csv", package = "opnca"))
#' report <- check_data_format(theoph)
#' args <- suggest_opnca_args(report)
#' fit <- do.call(opnca, c(list(data = theoph), args))
#' @export
suggest_opnca_args <- function(report) {
  stopifnot(inherits(report, "opnca_format_report"))
  cols <- report$columns
  args <- list()
  for (i in seq_len(nrow(cols))) {
    role <- cols$role[i]
    arg <- cols$expected_opnca_arg[i]
    found <- cols$found_column[i]
    if (is.na(found) || !nzchar(found)) {
      if (isTRUE(cols$required[i])) {
        warning(sprintf(
          "suggest_opnca_args: no confident match found for required role '%s' (opnca argument '%s').",
          role, arg
        ), call. = FALSE)
      }
      next
    }
    args[[arg]] <- found
  }
  args
}

#' @rdname check_data_format
#' @param x An `opnca_format_report` object.
#' @param ... Passed to `print()`; currently unused.
#' @export
#' @method print opnca_format_report
print.opnca_format_report <- function(x, ...) {
  cat("<opnca_format_report>\n")
  cat("Detected standard: ", if (is.na(x$standard_detected)) "ambiguous/unknown" else x$standard_detected, "\n\n", sep = "")

  cat("Candidates:\n")
  print(x$candidates, row.names = FALSE)

  cat("\nColumns:\n")
  print(x$columns[, c("role", "expected_opnca_arg", "found_column", "present", "dtype_ok", "sample_value")], row.names = FALSE)

  if (nrow(x$units) > 0) {
    cat("\nUnits found (echoed, not converted):\n")
    print(x$units, row.names = FALSE)
  }

  if (length(x$issues) > 0) {
    cat("\nIssues:\n")
    for (msg in x$issues) {
      cat(" - ", msg, "\n", sep = "")
    }
  } else {
    cat("\nNo issues found.\n")
  }

  invisible(x)
}
