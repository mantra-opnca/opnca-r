# The app's bioequivalence view (opnca-r#33): POST /api/v1/analysis/bioequivalence
# runs opnca_bioequivalence() on the loaded concentration-time table, once, with the
# mapped columns and the form's arguments, and returns the tables of its result.
# Nothing is refitted or decided here, and no AUC is computed here: the exposure comes
# from the same path as opnca(), inside the function. The checks below only turn inputs
# the function would reject (or would analyse as something else) into a clear 4xx
# response, and the post step marks the values the core does not compute as missing,
# with the reason, instead of passing a placeholder on as a result.
#
# POST /api/v1/analysis/bioequivalence/design reads the study layout of the loaded data
# (which treatments each subject received in which period) and drafts a custom design
# from it. That is an inspection of the table, not an analysis: it makes no call into an
# estimating function, and every estimate of a run still comes from
# opnca_bioequivalence().

# Exactly the defaults of opnca_bioequivalence().
.opnca_app_bioequivalence_defaults <- function() {
  defaults <- formals(opnca_bioequivalence)
  defaults$data <- NULL
  # Evaluated in the package, not wherever lapply() happens to run: the `units` default is a
  # call (opnca_units()), which only resolves when the package is attached, and a launcher runs
  # opnca::opnca_serve() without attaching it (the bioequivalence route answered 500).
  lapply(defaults, eval, envir = environment(opnca_bioequivalence))
}

# The values a choice argument accepts; "custom" is the app's name for a design file.
.opnca_app_bioequivalence_choices <- function() {
  defaults <- .opnca_app_bioequivalence_defaults()
  list(
    design = c(defaults$design, "custom"),
    missingness = defaults$missingness,
    integration = defaults$integration,
    iv_bolus_c0 = defaults$iv_bolus_c0,
    engine = defaults$engine
  )
}

.opnca_app_bioequivalence_metrics <- function() c("auclast", "cmax")

# The upper bound of the bootstrap replicate count the app accepts. The run is
# synchronous, so a mistyped count must not be able to occupy the server for long
# (20,000 replicates take about 20 ms on 200 subjects).
.opnca_app_bioequivalence_max_replicates <- function() 100000L

# Treatment labels as the built-in designs read them (opnca-io `normalize_treatment`):
# trimmed, upper case, REFERENCE/REF to R and TEST/TST to T.
.opnca_app_bioequivalence_normalize <- function(label) {
  t <- toupper(trimws(as.character(label)))
  t[t %in% c("REFERENCE", "REF")] <- "R"
  t[t %in% c("TEST", "TST")] <- "T"
  t
}

# ---- Study layout ---------------------------------------------------------------

# What the data say about the study design: for each subject, the treatments in period
# order. A subject is the `subject` column when given, else the `id` column, as in
# opnca_bioequivalence(). Rows with a missing subject, period or treatment are counted
# and left out. A subject-period with two different treatments is reported as a problem,
# never resolved.
.opnca_app_bioequivalence_layout <- function(data, id, period, treatment, subject = NULL) {
  subject_values <- as.character(data[[subject %||% id]])
  period_values <- suppressWarnings(as.double(data[[period]]))
  labels <- as.character(data[[treatment]])
  usable <- !is.na(subject_values) & nzchar(trimws(subject_values)) & is.finite(period_values) &
    !is.na(labels) & nzchar(trimws(labels))
  profiles <- unique(data.frame(
    subject = subject_values[usable], period = period_values[usable], label = labels[usable],
    stringsAsFactors = FALSE
  ))
  key <- paste(profiles$subject, profiles$period, sep = "\r")
  ambiguous <- profiles$subject[key %in% key[duplicated(key)]]
  problems <- lapply(unique(ambiguous), function(s) {
    list(subject = s, reason = "Receives more than one treatment in the same period.")
  })

  subjects <- unique(profiles$subject)
  order_of <- function(s) {
    rows <- profiles[profiles$subject == s, , drop = FALSE]
    rows$label[order(rows$period)]
  }
  by_subject <- lapply(subjects, order_of)
  names(by_subject) <- subjects
  count <- vapply(by_subject, length, 1L)
  max_periods <- if (length(count)) max(count) else 0L

  pattern_key <- vapply(by_subject, function(x) paste(x, collapse = "\r"), "")
  keys <- unique(pattern_key)
  n_per <- vapply(keys, function(k) sum(pattern_key == k), 1L)
  keys <- keys[order(-n_per, match(keys, pattern_key))]
  patterns <- lapply(keys, function(k) {
    members <- names(by_subject)[pattern_key == k]
    labs <- by_subject[[members[[1L]]]]
    list(
      pattern = paste(labs, collapse = " > "),
      treatments = I(labs),
      n_subjects = length(members),
      example_subjects = I(utils::head(members, 5L))
    )
  })

  label_levels <- unique(profiles$label)
  per_label <- vapply(label_levels, function(l) length(unique(profiles$subject[profiles$label == l])), 1L)
  normalized <- .opnca_app_bioequivalence_normalize(label_levels)
  treatments <- lapply(seq_along(label_levels), function(i) {
    list(label = label_levels[[i]], normalized = normalized[[i]], n_subjects = per_label[[i]])
  })

  incomplete <- names(count)[count < max_periods]
  built_in <- .opnca_app_bioequivalence_built_in(normalized, max_periods, length(patterns), label_levels)
  list(
    n_subjects = length(subjects),
    n_profiles = nrow(profiles),
    n_rows_ignored = sum(!usable),
    periods = I(sort(unique(profiles$period))),
    max_periods_per_subject = max_periods,
    treatments = treatments,
    patterns = patterns,
    incomplete_subjects = I(utils::head(incomplete, 20L)),
    n_incomplete_subjects = length(incomplete),
    problems = problems,
    built_in = built_in,
    draft = .opnca_app_bioequivalence_draft(patterns, label_levels, normalized)
  )
}

# Which of the four built-in designs fit this layout, and the reason for each answer.
# `suggested` is advisory: the function applies its own rules to whatever is chosen.
.opnca_app_bioequivalence_built_in <- function(normalized, max_periods, n_patterns, labels) {
  two_treatments <- setequal(unique(normalized), c("R", "T"))
  expected <- c("2x2" = 2L, "2x4" = 4L, "parallel" = 1L, "williams" = 4L)
  fits <- lapply(names(expected), function(design) {
    reason <- if (!two_treatments) {
      paste0(
        "The built-in designs compare treatments R and T (REFERENCE and TEST are read as R and T, case is ignored). ",
        "These data have: ", paste(labels, collapse = ", "), "."
      )
    } else if (max_periods != expected[[design]]) {
      paste0("Subjects have up to ", max_periods, " period", if (max_periods == 1L) "" else "s", "; this design has ", expected[[design]], ".")
    } else {
      ""
    }
    list(design = design, fits = !nzchar(reason), reason = reason)
  })
  names(fits) <- names(expected)
  suggested <- if (!two_treatments) {
    NULL
  } else if (max_periods == 1L) {
    "parallel"
  } else if (max_periods == 2L) {
    "2x2"
  } else if (max_periods == 4L) {
    if (n_patterns >= 3L) "williams" else "2x4"
  } else {
    NULL
  }
  list(fits = unname(fits), suggested = suggested, treatments_are_r_t = two_treatments)
}

# A design the data suggest: every pattern of treatments seen becomes a sequence, the
# reference is the treatment that reads as R when there is one, else the first seen.
.opnca_app_bioequivalence_draft <- function(patterns, labels, normalized) {
  if (length(labels) == 0L) {
    return(NULL)
  }
  reference <- if ("R" %in% normalized) labels[[match("R", normalized)]] else labels[[1L]]
  treatments <- c(reference, setdiff(labels, reference))
  single <- all(nchar(labels) == 1L)
  names_used <- character()
  sequences <- lapply(patterns, function(p) {
    labs <- as.character(unclass(p$treatments))
    base <- if (single) paste(labs, collapse = "") else paste(labs, collapse = "-")
    nm <- base
    k <- 1L
    while (nm %in% names_used) {
      k <- k + 1L
      nm <- paste0(base, "_", k)
    }
    names_used <<- c(names_used, nm)
    list(name = nm, treatments = I(labs))
  })
  list(
    name = "Inferred design",
    treatments = I(treatments),
    reference_treatment = reference,
    test_treatments = I(setdiff(treatments, reference)),
    sequences = sequences
  )
}

# ---- Custom design ----------------------------------------------------------------

# The sequences of a request body, whether the JSON parser gave a data frame (an array of
# objects) or a list of lists.
.opnca_app_bioequivalence_sequences <- function(x) {
  if (is.data.frame(x)) {
    return(lapply(seq_len(nrow(x)), function(i) {
      list(name = as.character(x$name[[i]]), treatments = as.character(unlist(x$treatments[[i]])))
    }))
  }
  if (is.list(x)) {
    return(lapply(x, function(s) list(name = as.character(s$name %||% ""), treatments = as.character(unlist(s$treatments)))))
  }
  list()
}

# Validates a custom design from a request. Returns list(design = ) or list(error = ).
# The rules are those of the design file reader (opnca-io `design.rs`), so a file this
# writes is never refused for its structure; whether the data fit the sequences is
# decided by the function.
.opnca_app_bioequivalence_custom_design <- function(x) {
  fail <- function(message) list(error = message)
  if (!is.list(x)) {
    return(fail("A custom design needs a name, treatments, a reference treatment and sequences."))
  }
  name <- as.character(unlist(x$name))
  treatments <- as.character(unlist(x$treatments))
  reference <- as.character(unlist(x$reference_treatment))
  tests <- if (is.null(x$test_treatments)) character() else as.character(unlist(x$test_treatments))
  sequences <- .opnca_app_bioequivalence_sequences(x$sequences)
  bad_text <- function(v) any(is.na(v) | !nzchar(trimws(v)) | grepl("[[:cntrl:]]", v))
  if (length(name) != 1L || bad_text(name)) {
    return(fail("The design needs a name."))
  }
  if (length(treatments) < 2L || bad_text(treatments)) {
    return(fail("List at least two treatments, each with a code."))
  }
  if (anyDuplicated(treatments)) {
    return(fail(paste0("Duplicate treatment code: ", treatments[anyDuplicated(treatments)], ".")))
  }
  if (length(reference) != 1L || !(reference %in% treatments)) {
    return(fail("Choose the reference treatment from the listed treatments."))
  }
  if (length(tests) && (!all(tests %in% treatments) || reference %in% tests)) {
    return(fail("Test treatments must be listed treatments other than the reference."))
  }
  if (length(sequences) == 0L) {
    return(fail("Declare at least one sequence."))
  }
  seq_names <- vapply(sequences, function(s) s$name, "")
  if (bad_text(seq_names)) {
    return(fail("Every sequence needs a name."))
  }
  if (anyDuplicated(seq_names)) {
    return(fail(paste0("Duplicate sequence name: ", seq_names[anyDuplicated(seq_names)], ".")))
  }
  for (s in sequences) {
    if (length(s$treatments) == 0L) {
      return(fail(paste0("Sequence ", s$name, " has no treatments.")))
    }
    unknown <- setdiff(s$treatments, treatments)
    if (length(unknown)) {
      return(fail(paste0("Sequence ", s$name, " uses ", paste(unknown, collapse = ", "), ", which is not a listed treatment.")))
    }
  }
  list(design = list(
    name = name, treatments = treatments, reference_treatment = reference, test_treatments = tests,
    sequences = lapply(sequences, function(s) list(name = s$name, treatments = s$treatments))
  ))
}

# The design file the function reads (the schema of opnca-io `design.rs`). Double-quoted
# scalars, one line per fact, so the app's R code can print the same lines.
.opnca_app_bioequivalence_design_yaml <- function(design) {
  q <- function(x) encodeString(as.character(x), quote = "\"")
  items <- function(x) paste0("[", paste(q(x), collapse = ", "), "]")
  c(
    paste0("name: ", q(design$name)),
    paste0("treatments: ", items(design$treatments)),
    paste0("reference_treatment: ", q(design$reference_treatment)),
    "sequences:",
    unlist(lapply(design$sequences, function(s) {
      paste0("  - {name: ", q(s$name), ", treatments: ", items(s$treatments), "}")
    }))
  )
}

# ---- What the core does not compute ------------------------------------------------

.opnca_app_bioequivalence_no_p_value <- paste(
  "The core does not compute a TOST p-value for this design and engine (it reports a fixed placeholder).",
  "The decision uses the confidence interval against the limits."
)

# Names the values of a result that are placeholders or not applicable, with the reason,
# so the page can show them as unavailable. Returns list(summaries = <data frame>,
# unavailable = <named list of reasons by column>, notes = <character>).
.opnca_app_bioequivalence_mark_unavailable <- function(result, design, engine, custom) {
  summaries <- result$summaries
  unavailable <- list()
  notes <- character()
  stub <- !custom && (design %in% c("parallel", "2x4") || (design == "2x2" && identical(engine, "reference")))
  if (stub && nrow(summaries)) {
    summaries$p_value_tost <- NA_real_
    unavailable$p_value_tost <- .opnca_app_bioequivalence_no_p_value
  }
  if (nrow(summaries) && "rsabe_applicable" %in% names(summaries) && any(!summaries$rsabe_applicable)) {
    summaries$rsabe_passed[!summaries$rsabe_applicable] <- NA
    unavailable$rsabe_passed <- paste(
      "Reference-scaled bioequivalence applies only to the 2x4 replicate design when the within-reference",
      "variability is high; it was not applicable here."
    )
  }
  if (!is.null(result$joint)) {
    notes <- c(notes, "The joint test always evaluates AUClast and Cmax together, whichever metrics are listed.")
  }
  if (!is.null(result$bootstrap)) {
    notes <- c(notes, paste(
      "The bootstrap interval is a studentized pivotal interval at the chosen alpha, compared with the limits.",
      "Its mean and median columns repeat the point estimate of the ratio; they are not resampled summaries."
    ))
  }
  if (!is.null(result$joint) || !is.null(result$bootstrap) || !is.null(result$sensitivity)) {
    if (identical(engine, "reference")) {
      notes <- c(notes, "The joint, bootstrap and sensitivity results are always computed by the tensor engine.")
    }
  }
  list(summaries = summaries, unavailable = unavailable, notes = notes)
}

# The tables a saved run holds for the view (opnca-r#54), from the held result.
.opnca_app_bioequivalence_tables <- function(result, summaries, design) {
  out <- list(summaries = summaries)
  if (!is.null(result$joint)) {
    out$joint <- as.data.frame(result$joint, stringsAsFactors = FALSE)
  }
  if (!is.null(result$bootstrap)) out$bootstrap <- result$bootstrap
  if (!is.null(result$sensitivity)) out$sensitivity <- result$sensitivity
  if (!is.null(design$custom)) {
    out$design <- do.call(rbind, lapply(design$custom$sequences, function(s) {
      data.frame(sequence = s$name, period = seq_along(s$treatments), treatment = s$treatments, stringsAsFactors = FALSE)
    }))
  }
  out
}

# The held result, when it still describes the data a save would write (else NULL).
.opnca_app_bioequivalence_current <- function(ctx) {
  held <- ctx$dataset_env$last_bioequivalence
  if (is.null(held) || !identical(held$data_md5, ctx$data_md5)) NULL else held
}

# Registers the view with the export registry (R/app-export-registry.R calls this). The
# tables are saved as the app showed them. analysis.R does not rebuild them: a run can
# depend on the app's exclusions and on a design file, so the record holds the settings
# and the table list says so.
.opnca_app_register_bioequivalence_export <- function() {
  reason <- paste(
    "The bioequivalence run is saved as the app showed it; analysis-record.json holds the settings, and the R code",
    "in the app's Bioequivalence view repeats it."
  )
  .opnca_app_register_export_view(
    "bioequivalence", order = 35,
    tables = function(ctx) {
      held <- .opnca_app_bioequivalence_current(ctx)
      if (is.null(held)) {
        return(NULL)
      }
      tables <- .opnca_app_bioequivalence_tables(held$result, held$summaries, held$design)
      # The sensitivity table lists the samples with the most leverage by profile_id; the other
      # tables are estimates, intervals and the design (sequences of treatments), with no subject.
      one <- function(name, id, title, subject_level, ...) {
        .opnca_app_export_table(id, title, tables[[name]], "bioequivalence", subject_level, list(reason = reason),
                                identifies_subjects = identical(name, "sensitivity"),
                                settings = "/bioequivalence", ...)
      }
      unavailable <- unlist(held$unavailable, use.names = FALSE)
      out <- list(one("summaries", "bioequivalence-summary", "Bioequivalence: ratio, interval and decision by metric", FALSE,
        footnote = if (length(unavailable)) paste(unique(unavailable), collapse = " ")))
      if (!is.null(tables$joint)) out[[length(out) + 1L]] <- one("joint", "bioequivalence-joint", "Bioequivalence: joint test of AUClast and Cmax", FALSE)
      if (!is.null(tables$bootstrap)) out[[length(out) + 1L]] <- one("bootstrap", "bioequivalence-bootstrap", "Bioequivalence: wild bootstrap interval", FALSE)
      if (!is.null(tables$sensitivity)) {
        out[[length(out) + 1L]] <- one("sensitivity", "bioequivalence-sensitivity", "Bioequivalence: samples with the most leverage on the decision", TRUE)
      }
      if (!is.null(tables$design)) out[[length(out) + 1L]] <- one("design", "bioequivalence-design", "Bioequivalence: the custom design analysed", FALSE)
      out
    },
    record = function(ctx) {
      held <- .opnca_app_bioequivalence_current(ctx)
      if (is.null(held)) {
        return(NULL)
      }
      list(bioequivalence = list(
        ran_at = held$ran_at,
        settings = held$settings,
        design = held$design[c("kind", "name")],
        design_file = held$design$yaml,
        data_md5 = held$data_md5,
        files = I(c(
          "results/bioequivalence-summary.csv",
          if (!is.null(held$result$joint)) "results/bioequivalence-joint.csv",
          if (!is.null(held$result$bootstrap)) "results/bioequivalence-bootstrap.csv",
          if (!is.null(held$result$sensitivity)) "results/bioequivalence-sensitivity.csv",
          if (!is.null(held$design$custom)) "results/bioequivalence-design.csv"
        ))
      ))
    },
    notes = function(ctx) {
      held <- ctx$dataset_env$last_bioequivalence
      if (!is.null(held) && is.null(.opnca_app_bioequivalence_current(ctx))) {
        "The bioequivalence result is out of date (the data changed after it ran), so it was not saved. Run it again to include it."
      }
    }
  )
}

# ---- Request handling ------------------------------------------------------------

.opnca_prepare_bioequivalence <- function(body, dataset_env) {
  fail <- function(status, code, message) {
    list(failed = TRUE, status = status, envelope = .opnca_error_envelope(code, message))
  }
  missing_dataset <- .opnca_app_require_dataset(dataset_env)
  if (!is.null(missing_dataset)) {
    return(list(failed = TRUE, status = 404L, envelope = missing_dataset))
  }
  body <- body %||% list()

  # A session that does not guess roles gets no default column: every role is named.
  roles <- .opnca_app_missing_roles(
    dataset_env$config, body, c("id", "time", "concentration", "dose", "route", "period", "treatment")
  )
  if (length(roles) > 0L) {
    return(list(failed = TRUE, status = 400L, envelope = .opnca_app_role_required_envelope(roles)))
  }

  # Where the session requires the BLQ rules to be chosen, the run uses the ones chosen
  # on the Analyze view and refuses to run before they are (the BLQ method is not an
  # argument of this function).
  unset <- .opnca_app_unset_settings(dataset_env$config, body, method = FALSE)
  if (length(unset) > 0L) {
    return(list(failed = TRUE, status = 400L, envelope = .opnca_app_settings_required_envelope(dataset_env$config, unset)))
  }

  data <- dataset_env$data
  defaults <- .opnca_app_bioequivalence_defaults()
  choices <- .opnca_app_bioequivalence_choices()

  text <- function(key) {
    v <- body[[key]]
    if (is.null(v) || (is.character(v) && !nzchar(trimws(v[[1L]])))) NULL else as.character(v[[1L]])
  }
  # Columns the function cannot run without, and the optional ones.
  required <- c("id", "time", "concentration", "dose", "route", "period", "treatment")
  cols <- list()
  for (key in required) {
    if (!(key %in% names(body))) {
      cols[[key]] <- defaults[[key]]
      next
    }
    value <- text(key)
    if (is.null(value)) {
      return(fail(400L, "MISSING_COLUMN", paste0("Choose the ", key, " column.")))
    }
    cols[[key]] <- value
  }
  optional <- list(sequence = text("sequence"), subject = text("subject"), excluded = text("excluded"))
  missing_cols <- .opnca_app_missing_columns(data, c(unlist(cols, use.names = FALSE), unlist(optional, use.names = FALSE)))
  if (length(missing_cols) > 0L) {
    return(fail(400L, "UNKNOWN_COLUMN", paste0(
      "Column(s) not found in the loaded dataset: ", paste(missing_cols, collapse = ", ")
    )))
  }

  observation <- tryCatch(
    .opnca_app_observation_args(data, body[intersect(names(body), c("lloq", "blq", "missing", "blq_predose", "blq_postdose", "blq_terminal"))]),
    error = function(e) e
  )
  if (inherits(observation, "error")) {
    return(fail(400L, "INVALID_OBSERVATION_COLUMNS", conditionMessage(observation)))
  }
  resolved <- .opnca_app_resolve_units(dataset_env$config, body)
  if (!is.null(resolved$error)) {
    return(fail(400L, resolved$error$code, resolved$error$message))
  }
  units <- resolved$units

  # Choices.
  picked <- list()
  for (key in names(choices)) {
    v <- text(key) %||% choices[[key]][[1L]]
    if (key == "missingness" && identical(v, "multiple-imputation")) {
      return(fail(400L, "MULTIPLE_IMPUTATION_UNSUPPORTED", paste(
        "Multiple imputation is a model-assisted estimand available only in opnca(); bioequivalence uses the observed data."
      )))
    }
    if (!(v %in% choices[[key]])) {
      return(fail(400L, "INVALID_CHOICE", paste0("`", key, "` must be one of ", paste(choices[[key]], collapse = ", "), ".")))
    }
    picked[[key]] <- v
  }
  custom <- identical(picked$design, "custom")

  # Numbers and flags.
  number <- function(key) {
    v <- body[[key]]
    if (is.null(v) || (is.character(v) && !nzchar(trimws(v)))) defaults[[key]] else suppressWarnings(as.double(v[[1L]]))
  }
  alpha <- number("alpha")
  rba_alpha <- number("rba_alpha")
  lower <- number("lower_limit")
  upper <- number("upper_limit")
  replicates <- number("bootstrap_replicates")
  seed <- number("bootstrap_seed")
  finite1 <- function(x) is.numeric(x) && length(x) == 1L && is.finite(x)
  if (!finite1(alpha) || alpha <= 0 || alpha >= 0.5) {
    return(fail(400L, "INVALID_ALPHA", "alpha must be above 0 and below 0.5: the interval is a (1 - 2 x alpha) confidence interval."))
  }
  if (!finite1(rba_alpha) || rba_alpha <= 0 || rba_alpha >= 1) {
    return(fail(400L, "INVALID_ALPHA", "The difference-from-zero alpha must be above 0 and below 1."))
  }
  if (!finite1(lower) || !finite1(upper) || lower <= 0 || upper <= lower) {
    return(fail(400L, "INVALID_LIMITS", "The limits are ratios: the lower limit must be above 0 and the upper limit above the lower limit."))
  }
  if (!finite1(replicates) || replicates < 1 || replicates > .opnca_app_bioequivalence_max_replicates() ||
      replicates != round(replicates)) {
    return(fail(400L, "INVALID_REPLICATES", paste0(
      "The number of bootstrap replicates must be a whole number from 1 to ", .opnca_app_bioequivalence_max_replicates(), "."
    )))
  }
  if (!finite1(seed)) {
    return(fail(400L, "INVALID_SEED", "The bootstrap seed must be a number."))
  }
  flag <- function(key) {
    v <- body[[key]]
    if (is.null(v)) FALSE else if (is.logical(v) && length(v) == 1L && !is.na(v)) v else NA
  }
  joint <- flag("joint")
  bootstrap <- flag("bootstrap")
  sensitivity <- flag("sensitivity")
  if (anyNA(c(joint, bootstrap, sensitivity))) {
    return(fail(400L, "INVALID_CHOICE", "joint, bootstrap and sensitivity must each be true or false."))
  }
  metrics <- as.character(unlist(body$metrics %||% defaults$metrics))
  if (length(metrics) == 0L || !all(metrics %in% .opnca_app_bioequivalence_metrics()) || anyDuplicated(metrics)) {
    return(fail(400L, "INVALID_METRICS", paste0(
      "Choose at least one of ", paste(.opnca_app_bioequivalence_metrics(), collapse = " and "),
      ": bioequivalence is defined for these two metrics."
    )))
  }

  # Design-specific restrictions of the function, stated before the call.
  if (custom && (joint || bootstrap || sensitivity)) {
    return(fail(400L, "CUSTOM_DESIGN_RESTRICTION", paste(
      "The joint test, the bootstrap and the sensitivity analysis are not available for a custom design;",
      "turn them off or choose one of the built-in designs."
    )))
  }
  if (!custom && picked$design != "2x2" && (bootstrap || sensitivity)) {
    return(fail(400L, "DESIGN_RESTRICTION", paste0(
      "The ", if (sensitivity) "sensitivity analysis" else "bootstrap", " is defined for the 2x2 crossover design only."
    )))
  }

  # The layout the data have, against the design chosen. A subject missing a period is
  # allowed (the function analyses what is there); the largest number of periods must be
  # the design's, and the built-in designs need treatments that read as R and T.
  raw_period <- data[[cols$period]]
  bad_period <- is.na(suppressWarnings(as.double(raw_period))) & !is.na(raw_period) & nzchar(trimws(as.character(raw_period)))
  if (any(bad_period)) {
    return(fail(400L, "NOT_NUMERIC", paste0(
      "The period column '", cols$period, "' has ", sum(bad_period), " value(s) that are not numbers (e.g. '",
      as.character(raw_period[which(bad_period)[1L]]), "')."
    )))
  }
  layout <- .opnca_app_bioequivalence_layout(data, cols$id, cols$period, cols$treatment, optional$subject)
  if (layout$n_subjects == 0L) {
    return(fail(400L, "NO_DESIGN", "No row has a subject, a period and a treatment."))
  }
  if (length(layout$problems)) {
    return(fail(400L, "AMBIGUOUS_DESIGN", paste0(
      length(layout$problems), " subject(s) receive more than one treatment in the same period (e.g. ", layout$problems[[1L]]$subject,
      "). Check the period and treatment columns."
    )))
  }
  design_info <- list(kind = if (custom) "custom" else "built-in", name = if (custom) NULL else picked$design)
  design_file <- NULL
  test_treatments <- NULL
  if (!custom) {
    expected <- c("2x2" = 2L, "2x4" = 4L, "parallel" = 1L, "williams" = 4L)[[picked$design]]
    fit <- layout$built_in$fits[[match(picked$design, vapply(layout$built_in$fits, function(f) f$design, ""))]]
    if (!isTRUE(layout$built_in$treatments_are_r_t)) {
      return(fail(400L, "DESIGN_MISMATCH", paste0(fit$reason, " Use a custom design to analyse other treatment codes.")))
    }
    if (layout$max_periods_per_subject != expected) {
      return(fail(400L, "DESIGN_MISMATCH", paste0(
        "The ", picked$design, " design does not match these data. ", fit$reason,
        if (!is.null(layout$built_in$suggested)) paste0(" The layout looks like ", layout$built_in$suggested, ".") else
          " No built-in design fits this layout; use a custom design."
      )))
    }
  } else {
    parsed <- .opnca_app_bioequivalence_custom_design(body$design_custom)
    if (!is.null(parsed$error)) {
      return(fail(400L, "INVALID_DESIGN", parsed$error))
    }
    design_info$name <- parsed$design$name
    design_info$custom <- parsed$design
    design_info$yaml <- .opnca_app_bioequivalence_design_yaml(parsed$design)
    design_file <- tempfile("opnca-design-", fileext = ".yaml")
    writeLines(design_info$yaml, design_file, useBytes = FALSE)
    test_treatments <- if (length(parsed$design$test_treatments)) parsed$design$test_treatments else NULL
  }

  call_args <- c(
    list(data = data),
    cols,
    Filter(Negate(is.null), optional[c("sequence", "subject")]),
    list(
      design = if (custom) defaults$design[[1L]] else picked$design,
      design_file = design_file, test_treatments = test_treatments,
      metrics = metrics, alpha = alpha, lower_limit = lower, upper_limit = upper, rba_alpha = rba_alpha,
      joint = joint, bootstrap = bootstrap, bootstrap_replicates = as.integer(replicates), bootstrap_seed = seed,
      sensitivity = sensitivity
    ),
    Filter(Negate(is.null), c(
      observation[intersect(names(observation), c("lloq", "blq", "missing"))],
      list(excluded = optional$excluded)
    )),
    observation[c("blq_predose", "blq_postdose", "blq_terminal")],
    list(
      missingness = picked$missingness, integration = picked$integration, iv_bolus_c0 = picked$iv_bolus_c0,
      engine = picked$engine, units = units
    )
  )
  call_args <- call_args[!vapply(call_args, is.null, NA)]

  settings <- call_args[setdiff(names(call_args), c("data", "design_file", "units"))]
  settings$design <- if (custom) "custom" else picked$design
  settings$units <- unclass(units)
  settings$metrics <- I(metrics)
  settings <- lapply(settings, function(x) if (is.character(x) && length(x) > 1L) I(x) else x)

  post <- function(result) {
    if (custom) unlink(design_file)
    marked <- .opnca_app_bioequivalence_mark_unavailable(result, picked$design, picked$engine, custom)
    if (!is.null(dataset_env$config$output_dir)) {
      dataset_env$last_bioequivalence <- list(
        settings = settings, result = result, summaries = marked$summaries, unavailable = marked$unavailable,
        design = design_info, data_md5 = .opnca_app_fingerprint(data)$md5,
        ran_at = format(Sys.time(), "%Y-%m-%dT%H:%M:%SZ", tz = "UTC")
      )
    }
    list(
      kind = "bioequivalence",
      summaries = marked$summaries,
      joint = result$joint,
      bootstrap = result$bootstrap,
      sensitivity = result$sensitivity,
      unavailable = marked$unavailable,
      notes = I(marked$notes),
      design = list(
        kind = design_info$kind, name = design_info$name,
        yaml = if (custom) I(design_info$yaml) else NULL
      ),
      layout = layout[c("n_subjects", "n_profiles", "n_incomplete_subjects")],
      settings = settings
    )
  }
  list(fn_name = "opnca_bioequivalence", args = call_args, post = post)
}

.opnca_route_analysis_bioequivalence <- function(request, response, body, port, dataset_env) {
  .opnca_route_validate_host(request, port)
  .opnca_run_prepared(.opnca_prepare_bioequivalence(body, dataset_env), response)
}

# The layout of the loaded data for the design section of the view.
.opnca_route_analysis_bioequivalence_design <- function(request, response, body, port, dataset_env) {
  .opnca_route_validate_host(request, port)
  fail <- function(status, code, message) {
    response$status <- status
    .opnca_error_envelope(code, message)
  }
  missing_dataset <- .opnca_app_require_dataset(dataset_env)
  if (!is.null(missing_dataset)) {
    response$status <- 404L
    return(missing_dataset)
  }
  body <- body %||% list()
  roles <- .opnca_app_missing_roles(dataset_env$config, body, c("id", "period", "treatment"))
  if (length(roles) > 0L) {
    return(fail(400L, "ROLE_REQUIRED", .opnca_app_role_required_envelope(roles)$error$message))
  }
  # The layout takes no unit labels, but a launcher's declared labels are refused-if-different
  # on every route (opnca-r#56).
  if (!is.null(body[["units"]])) {
    resolved <- .opnca_app_resolve_units(dataset_env$config, body)
    if (!is.null(resolved$error)) {
      return(fail(400L, resolved$error$code, resolved$error$message))
    }
  }
  data <- dataset_env$data
  text <- function(key) {
    v <- body[[key]]
    if (is.null(v) || (is.character(v) && !nzchar(trimws(v[[1L]])))) NULL else as.character(v[[1L]])
  }
  id <- text("id")
  period <- text("period")
  treatment <- text("treatment")
  subject <- text("subject")
  for (key in c("id", "period", "treatment")) {
    if (is.null(text(key))) {
      return(fail(400L, "MISSING_COLUMN", paste0("Choose the ", key, " column.")))
    }
  }
  missing_cols <- .opnca_app_missing_columns(data, c(id, period, treatment, subject))
  if (length(missing_cols) > 0L) {
    return(fail(400L, "UNKNOWN_COLUMN", paste0("Column(s) not found in the loaded dataset: ", paste(missing_cols, collapse = ", "))))
  }
  .opnca_ok_envelope(.opnca_app_bioequivalence_layout(data, id, period, treatment, subject))
}
