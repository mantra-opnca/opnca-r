# The export registry (opnca-r#54). One place where an analysis view declares what a
# saved run holds for it: its tables (with the data, a title, whether rows are per
# subject, the settings that made them and how analysis.R reproduces them) and the
# block it adds to analysis-record.json. The save route, the generated analysis.R and
# artifacts.json (schema_version 2) are all built from what is registered here, so a new
# view gets saving, describing and replay by registering, not by editing the export code.
#
# Every table and figure says two different things about subjects (opnca-r#58):
#   subject_level       its rows or marks are per subject or profile
#   identifies_subjects the saved file itself shows who they are (an ID column, rows labelled
#                       by ID, a legend, label or title that names one)
# A boxplot is subject-level (one mark per profile) and identifies nobody; the wide parameter
# table is both. A publisher decides from identifies_subjects alone whether a file can go into
# a report. Hover text that exists only in the browser is not in a saved image and does not count.
#
# A registered view is
#   list(id, order, tables = function(ctx), preamble = function(ctx),
#        record = function(ctx), notes = function(ctx))
# where `ctx` is .opnca_app_export_context(). Every function may return NULL.
#   tables(ctx)   a list of table descriptors, see .opnca_app_export_table()
#   preamble(ctx) lines of analysis.R that build what the replay lines write
#   record(ctx)   a named list of blocks merged into analysis-record.json
#   notes(ctx)    messages for the save response (for example a result left out)
# A view with no tables and no record contributes nothing.

.opnca_app_export_registry <- new.env(parent = emptyenv())

.opnca_app_register_export_view <- function(id, tables = NULL, preamble = NULL, record = NULL, notes = NULL, order = 100) {
  stopifnot(is.character(id), length(id) == 1L, grepl("^[a-z][a-z0-9_.]*$", id))
  assign(id, list(id = id, order = order, tables = tables, preamble = preamble, record = record, notes = notes),
         envir = .opnca_app_export_registry)
  invisible(id)
}

.opnca_app_unregister_export_view <- function(id) {
  if (exists(id, envir = .opnca_app_export_registry, inherits = FALSE)) {
    rm(list = id, envir = .opnca_app_export_registry)
  }
  invisible(id)
}

.opnca_app_registered_export_views <- function() {
  views <- mget(ls(.opnca_app_export_registry), envir = .opnca_app_export_registry)
  views[order(vapply(views, function(v) v$order, 0), names(views))]
}

# What a view hands the registry for one table. `data` is the data.frame saved as the CSV
# (the authority). `replay` is list(lines = <analysis.R code that writes it to replay/>) or
# list(reason = "why analysis.R does not reproduce it"); a table is never left out of
# replay/ without a reason. `settings` is a JSON pointer into analysis-record.json.
# `column_units` is an optional named character vector (column -> unit); units written in
# a column name as "name (unit)" are picked up without it. `identifies_subjects` has no
# default: the view says whether the CSV has an ID column or rows labelled by ID (opnca-r#58).
.opnca_app_export_table <- function(id, title, data, analysis, subject_level, replay, identifies_subjects,
                                    settings = NULL, grouping_view = NULL, caption = NULL, footnote = NULL,
                                    column_units = NULL, label_columns = NULL, merge_columns = NULL) {
  if (is.null(replay$lines) && !nzchar(replay$reason %||% "")) {
    stop("A table must be replayed by analysis.R or say why it is not (`", id, "`).", call. = FALSE)
  }
  stopifnot(grepl("^[a-z0-9][a-z0-9_-]{0,80}$", id), is.data.frame(data), is.logical(subject_level), length(subject_level) == 1L,
            is.logical(identifies_subjects), length(identifies_subjects) == 1L, !is.na(identifies_subjects))
  list(
    id = id, title = title, data = data, analysis = analysis, subject_level = subject_level,
    identifies_subjects = identifies_subjects, replay = replay,
    settings = settings, grouping_view = grouping_view, caption = caption, footnote = footnote,
    column_units = column_units, label_columns = label_columns, merge_columns = merge_columns,
    path = paste0("results/", id, ".csv")
  )
}

# Name, label and unit of each column. A trailing " (unit)" in the name is the unit;
# otherwise `column_units` says it (or it is unknown, NULL).
.opnca_app_export_columns <- function(desc) {
  nm <- names(desc$data)
  lapply(nm, function(name) {
    m <- regmatches(name, regexec("^(.*) \\((.+)\\)$", name))[[1L]]
    unit <- if (length(m)) m[[3L]] else if (!is.null(desc$column_units) && name %in% names(desc$column_units)) desc$column_units[[name]] else NULL
    base <- if (length(m)) m[[2L]] else name
    label <- if (!is.null(desc$label_columns) && name %in% names(desc$label_columns)) desc$label_columns[[name]] else gsub("_", " ", base)
    list(name = name, label = label, unit = unit)
  })
}

# What every registered view contributes to one save.
.opnca_app_export_collect <- function(ctx) {
  views <- list()
  record <- list()
  notes <- character()
  for (v in .opnca_app_registered_export_views()) {
    tables <- if (is.function(v$tables)) v$tables(ctx) else NULL
    block <- if (is.function(v$record)) v$record(ctx) else NULL
    note <- if (is.function(v$notes)) v$notes(ctx) else NULL
    notes <- c(notes, as.character(note))
    if (length(block)) record <- c(record, block)
    if (length(tables) == 0L) next
    views[[v$id]] <- list(
      id = v$id,
      preamble = if (is.function(v$preamble)) v$preamble(ctx) else NULL,
      tables = tables
    )
  }
  tables <- unlist(lapply(views, function(v) v$tables), recursive = FALSE, use.names = FALSE)
  ids <- vapply(tables, function(t) t$id, "")
  if (anyDuplicated(ids)) {
    stop("Two registered tables have the id `", ids[anyDuplicated(ids)], "`.", call. = FALSE)
  }
  list(views = views, tables = tables, record = record, notes = notes)
}

# The generic part of ctx: everything a view may need about the held run.
.opnca_app_export_context <- function(held, dataset_env, selected, group_by, views, mean = NULL, mean_options = NULL,
                                      data_md5 = NULL) {
  effective <- .opnca_app_effective_settings(held$fit)
  list(
    held = held, dataset_env = dataset_env, selected = selected, group_by = group_by, views = views,
    plan = held$plan, mean = mean, mean_options = mean_options, units = effective[["units"]],
    data_md5 = data_md5 %||% .opnca_app_fingerprint(dataset_env$data)$md5
  )
}

# analysis.R's line that writes one replayed table to replay/.
.opnca_app_replay_write_line <- function(expr, file) {
  paste0("write.csv(", expr, ", file.path(\"replay\", ", .opnca_app_r_string(file), "), row.names = FALSE, na = \"\")")
}

# ---- Built-in views ----------------------------------------------------------

# The NCA parameter tables and the grouped summaries (what a save always held).
.opnca_app_register_nca_export <- function() {
  .opnca_app_register_export_view(
    "nca", order = 10,
    tables = function(ctx) {
      held <- ctx$held
      tables <- .opnca_app_export_tables(held$fit, held$metrics, ctx$group_by, ctx$views, ctx$selected$slug)
      view_id <- function(slug) {
        ids <- vapply(ctx$plan$views, function(v) v$slug, "")
        if (!length(ids) || !(slug %in% ids)) NULL else ctx$plan$views[[match(slug, ids)]]$id
      }
      line <- function(expr, file) list(lines = .opnca_app_replay_write_line(expr, file))
      out <- list(
        .opnca_app_export_table(
          "opnca-parameters-wide", "Parameters, one row per profile", tables$wide, "nca", TRUE,
          line("tables$wide", "opnca-parameters-wide.csv"), identifies_subjects = TRUE, settings = "/effective_settings",
          footnote = "Observed-only estimates; each column is named with its unit."
        ),
        .opnca_app_export_table(
          "opnca-parameters-long", "Parameters, one row per profile and parameter", tables$long, "nca", TRUE,
          line("tables$long", "opnca-parameters-long.csv"), identifies_subjects = TRUE, settings = "/effective_settings"
        ),
        .opnca_app_export_table(
          "opnca-summary", "Summary of the parameters (selected grouping view)", tables$summary, "nca.summary", FALSE,
          line("tables$summary", "opnca-summary.csv"), identifies_subjects = FALSE, settings = "/grouping", grouping_view = ctx$selected$id,
          footnote = "Statistics use results with status ok; each estimand is summarised separately.",
          merge_columns = intersect(c("grouping", ctx$group_by), names(tables$summary))
        )
      )
      for (slug in names(tables$summaries)) {
        out[[length(out) + 1L]] <- .opnca_app_export_table(
          paste0("opnca-summary-by-", slug), paste0("Summary of the parameters by ", slug), tables$summaries[[slug]],
          "nca.summary", FALSE, line(paste0("tables$summaries[[", .opnca_app_r_string(slug), "]]"), paste0("opnca-summary-by-", slug, ".csv")),
          identifies_subjects = FALSE, settings = "/grouping", grouping_view = view_id(slug),
          footnote = "Statistics use results with status ok; each estimand is summarised separately.",
          merge_columns = intersect(c("grouping", ctx$group_by), names(tables$summaries[[slug]]))
        )
      }
      out
    },
    preamble = function(ctx) {
      held <- ctx$held
      views <- ctx$views
      group_by <- ctx$group_by
      tables_fn <- paste(deparse(.opnca_app_export_tables), collapse = "\n")
      view_lines <- if (length(views)) {
        c(
          "# The grouping views declared for this run. Each is summary(fit, by = <columns>) on the",
          "# one fit above; changing the view never recalculates the parameters.",
          "views <- list(",
          paste0(
            "  list(label = ", vapply(views, function(v) .opnca_app_r_string(v$label), ""),
            ", slug = ", vapply(views, function(v) .opnca_app_r_string(v$slug), ""),
            ", columns = ", vapply(views, function(v) if (length(v$columns)) .opnca_app_r_strings(v$columns) else "character()", ""),
            ")", c(rep(",", length(views) - 1L), "")
          ),
          ")",
          ""
        )
      }
      views_arg <- if (length(views)) {
        paste0(", views = views, selected = ", .opnca_app_r_string(ctx$selected$slug))
      } else {
        ""
      }
      c(
        view_lines,
        "# The tables, built exactly as the app saved them in results/. They are",
        "# written to replay/ so a replay never overwrites the saved run.",
        paste0("export_tables <- ", tables_fn),
        paste0("tables <- export_tables(fit, metrics = ", .opnca_app_r_strings(held$metrics), ", group_by = ",
               if (length(group_by)) .opnca_app_r_strings(group_by) else "character()", views_arg, ")")
      )
    }
  )
}

# The mean concentration-time table (opnca-r#50), when the save asked for mean figures.
.opnca_app_register_mean_export <- function() {
  .opnca_app_register_export_view(
    "mean_profiles", order = 20,
    tables = function(ctx) {
      mean <- ctx$mean
      if (is.null(mean)) {
        return(NULL)
      }
      lines <- .opnca_app_render_mean_lines(mean)
      units <- ctx$units
      list(.opnca_app_export_table(
        "opnca-mean-profiles", "Mean concentration-time profile", mean$table, "mean_profiles", FALSE,
        list(lines = lines[length(lines)]), identifies_subjects = FALSE, settings = "/mean_profiles", grouping_view = mean$view$id,
        footnote = "Observed-only summary of the prepared concentrations; the record states the time basis, statistic, error measure and BLQ treatment.",
        column_units = if (!is.null(units)) c(
          time = units$time, mean = units$concentration, spread = units$concentration,
          lower = units$concentration, upper = units$concentration
        ),
        merge_columns = intersect(c("grouping", "group"), names(mean$table))
      ))
    },
    preamble = function(ctx) {
      lines <- .opnca_app_render_mean_lines(ctx$mean)
      lines[-c(1L, length(lines))] # the leading blank line and the write line (the table's replay)
    },
    record = function(ctx) {
      if (is.null(ctx$mean)) NULL else list(mean_profiles = .opnca_app_mean_record(ctx$mean))
    }
  )
}

.opnca_app_register_nca_export()
.opnca_app_register_mean_export()
.opnca_app_register_dose_proportionality_export()
.opnca_app_register_bioequivalence_export()

# ---- Figures -----------------------------------------------------------------

# What the manifest says about a figure the browser drew. Ids and titles mirror the
# catalog in inst/www/figure-export.js (a test keeps them in step); a figure the page
# adds that is not listed here is still described, from its name.
.opnca_app_export_figure_catalog <- function() {
  # `identifies_subjects`: whether the saved image shows who a subject is. The profile figures
  # label their lines (a legend or a panel title per profile); the boxplots, the dose-proportionality
  # scatter and the other cohort figures draw one mark per profile with no label, because the
  # subject names they carry are hover text, which is not in a saved file.
  f <- function(id, title, analysis, subject_level, identifies_subjects, table = NULL, settings = NULL) {
    list(id = id, title = title, analysis = analysis, subject_level = subject_level,
         identifies_subjects = identifies_subjects, table = table, settings = settings)
  }
  list(
    f("profiles-overview", "Profiles view: all profiles", "nca", TRUE, TRUE, settings = "/effective_settings"),
    f("profile-detail", "Profiles view: one profile with its terminal fit", "nca", TRUE, TRUE, settings = "/effective_settings"),
    f("results-overlay", "Results: profile overlay", "nca", TRUE, TRUE, settings = "/effective_settings"),
    f("results-mean", "Results: mean concentration-time", "mean_profiles", FALSE, FALSE, "opnca-mean-profiles", "/mean_profiles"),
    f("results-grid", "Results: profile grid (current page)", "nca", TRUE, TRUE, settings = "/effective_settings"),
    f("results-boxplots", "Results: boxplots of the chosen parameters", "nca", TRUE, FALSE, "opnca-parameters-wide", "/effective_settings"),
    f("outliers-review", "Outliers: review chart", "outliers", TRUE, TRUE),
    f("morphometry-profile", "Morphometry: fitted and observed profile", "morphometry", TRUE, TRUE),
    f("fim-cohort", "Fisher information: cohort candidates", "fim", FALSE, FALSE),
    f("fim-profile", "Fisher information: fitted profile", "fim", TRUE, TRUE),
    f("fim-winners", "Fisher information: subject winners", "fim", TRUE, TRUE),
    f("fim-compare-bars", "Compare models: difference from best", "fim", FALSE, FALSE),
    f("fim-compare-scatter", "Compare models: condition number against criterion", "fim", FALSE, FALSE),
    f("dose-power", "Dose proportionality: power model", "dose_proportionality", TRUE, FALSE,
      "dose-proportionality-observations", "/dose_proportionality"),
    f("dose-normalized", "Dose proportionality: dose-normalised exposure", "dose_proportionality", TRUE, FALSE,
      "dose-proportionality-observations", "/dose_proportionality"),
    f("dose-elasticity", "Dose proportionality: local elasticity", "dose_proportionality", FALSE, FALSE,
      "dose-proportionality-elasticity-segments", "/dose_proportionality"),
    f("be-forest", "Bioequivalence: ratio and interval against the limits", "bioequivalence", FALSE, FALSE,
      "bioequivalence-summary", "/bioequivalence")
  )
}

# The descriptor of the figure file `name` (as saved: profiles-linear, boxplot-<metric>,
# mean-log, fig-<id>). `saved_tables` are the ids of the tables this save holds: a figure
# points to its data table only when that table is there.
.opnca_app_export_figure_info <- function(name, saved_tables) {
  catalog <- .opnca_app_export_figure_catalog()
  known <- function(id) catalog[[match(id, vapply(catalog, function(f) f$id, ""))]]
  info <- if (grepl("^profiles-(linear|log)$", name)) {
    list(title = paste0("Concentration-time profiles (", sub("^profiles-", "", name), " axis)"), analysis = "nca",
         subject_level = TRUE, identifies_subjects = TRUE, table = NULL, settings = "/effective_settings")
  } else if (grepl("^boxplot-", name)) {
    # one mark per profile, but nothing in the image says whose it is
    list(title = paste0("Boxplot of ", sub("^boxplot-", "", name), " by profile"), analysis = "nca",
         subject_level = TRUE, identifies_subjects = FALSE, table = "opnca-parameters-wide", settings = "/effective_settings")
  } else if (grepl("^mean-(linear|log)$", name)) {
    list(title = paste0("Mean concentration-time profile (", sub("^mean-", "", name), " axis)"), analysis = "mean_profiles",
         subject_level = FALSE, identifies_subjects = FALSE, table = "opnca-mean-profiles", settings = "/mean_profiles")
  } else if (grepl("^fig-", name) && sub("^fig-", "", name) %in% vapply(catalog, function(f) f$id, "")) {
    known(sub("^fig-", "", name))
  } else {
    # slug of an id the page added: a readable title from the name, nothing assumed
    # about its data, and treated as subject-level and as naming subjects because that is
    # the cautious reading
    list(title = paste0(toupper(substring(gsub("[-_]+", " ", sub("^fig-", "", name)), 1L, 1L)),
                        substring(gsub("[-_]+", " ", sub("^fig-", "", name)), 2L)),
         analysis = "other", subject_level = TRUE, identifies_subjects = TRUE, table = NULL, settings = NULL)
  }
  if (!is.null(info$table) && !(info$table %in% saved_tables)) info$table <- NULL
  info
}

# ---- artifacts.json (schema_version 2) ----------------------------------------

.opnca_app_artifacts_schema_version <- 2L

.opnca_app_export_not_replayed <- function(reason) list(reproduced = FALSE, reason = reason)

# The manifest descriptors of every file of a save, keyed by saved path.
# `collected` is .opnca_app_export_collect(); `figures` are the validated figures;
# `flextables` is list(files = named list of raw, tables = descriptors they were built from).
# `record` is the analysis record being saved: a settings pointer into a block the record
# does not hold (a figure's analysis that was not saved with this run) is written as null,
# so every pointer in the manifest resolves.
.opnca_app_export_descriptors <- function(collected, figures, flextables = NULL, record = NULL) {
  resolvable <- function(pointer) {
    if (is.null(pointer) || is.null(record)) {
      return(pointer)
    }
    key <- strsplit(sub("^/", "", pointer), "/", fixed = TRUE)[[1L]][[1L]]
    if (is.null(record[[key]])) NULL else pointer
  }
  # The script and the record carry no ID column, but both list the profiles whose observations
  # were excluded (analysis.R writes them into the code that re-applies the exclusions), so
  # they name subjects exactly when the run has exclusions.
  names_excluded_profiles <- !is.null(record) && NROW(record$exclusions$observations) > 0L
  out <- list()
  out[["analysis.R"]] <- list(
    id = "analysis-script", title = "Script that reproduces the saved tables", kind = "script", format = "r",
    analysis = "run", grouping_view = NULL, subject_level = FALSE, identifies_subjects = names_excluded_profiles,
    settings = "/effective_settings",
    replay = .opnca_app_export_not_replayed("this is the script that reproduces the tables")
  )
  out[["analysis-record.json"]] <- list(
    id = "analysis-record", title = "Record of the data, settings and choices of the run", kind = "record",
    format = "json", analysis = "run", grouping_view = NULL, subject_level = FALSE,
    identifies_subjects = names_excluded_profiles, settings = NULL,
    replay = .opnca_app_export_not_replayed("this is the record of the run")
  )
  for (t in collected$tables) {
    out[[t$path]] <- list(
      id = t$id, title = t$title, kind = "table", format = "csv", analysis = t$analysis,
      grouping_view = t$grouping_view, subject_level = t$subject_level, identifies_subjects = t$identifies_subjects,
      settings = resolvable(t$settings),
      replay = if (!is.null(t$replay$lines)) {
        list(reproduced = TRUE, file = paste0("replay/", t$id, ".csv"))
      } else {
        .opnca_app_export_not_replayed(t$replay$reason)
      },
      columns = .opnca_app_export_columns(t), caption = t$caption, footnote = t$footnote
    )
  }
  for (t in flextables$tables) {
    out[[paste0("results/tables/", t$id, ".rds")]] <- list(
      id = paste0(t$id, "-flextable"), title = paste0(t$title, " (formatted)"), kind = "table", format = "rds",
      analysis = t$analysis, grouping_view = t$grouping_view, subject_level = t$subject_level,
      identifies_subjects = t$identifies_subjects, settings = resolvable(t$settings),
      replay = .opnca_app_export_not_replayed(paste0("formatted view of ", t$id, ".csv; the CSV is the replayed table")),
      columns = .opnca_app_export_columns(t), caption = t$caption, footnote = t$footnote,
      derived_from = t$id
    )
  }
  saved_tables <- vapply(collected$tables, function(t) t$id, "")
  for (f in figures) {
    info <- .opnca_app_export_figure_info(f$name, saved_tables)
    out[[paste0("results/figures/", f$name, ".", f$format)]] <- list(
      id = paste0("figure-", f$name), title = info$title, kind = "figure", format = f$format,
      analysis = info$analysis, grouping_view = NULL, subject_level = info$subject_level,
      identifies_subjects = info$identifies_subjects, settings = resolvable(info$settings),
      replay = .opnca_app_export_not_replayed(if (is.null(info$table)) {
        "browser-drawn image; no data table is saved for it"
      } else {
        "browser-drawn image; its data table is replayed"
      }),
      table = info$table
    )
  }
  out
}

# One entry of artifacts.json: the v1 fields first, then the description.
.opnca_app_export_artifact_entry <- function(rel, path, desc) {
  entry <- list(path = rel, media_type = .opnca_app_media_type(rel), bytes = file.size(path), sha256 = .opnca_app_sha256_file(path))
  if (is.null(desc)) {
    return(entry)
  }
  for (key in c("id", "title", "kind", "format", "analysis", "grouping_view", "subject_level", "identifies_subjects",
                "settings", "replay")) {
    entry[key] <- list(desc[[key]])
  }
  if (identical(desc$kind, "table")) {
    entry$columns <- desc$columns
    entry["caption"] <- list(desc$caption)
    entry["footnote"] <- list(desc$footnote)
    if (!is.null(desc$derived_from)) entry$derived_from <- desc$derived_from
  }
  if (identical(desc$kind, "figure")) {
    entry["table"] <- list(desc$table)
  }
  entry
}

# ---- flextable ----------------------------------------------------------------

.opnca_app_flextable_available <- function() requireNamespace("flextable", quietly = TRUE)

# A formatted flextable of a registered table. Formatting only: the body values are the
# data.frame that was written as the CSV (digits are display, not rounding); header
# labels carry units, group columns are merged, and the footnote is text. The table
# carries no caption: a report supplies its own through its caption shortcode, and a
# caption paragraph between a reportifyr `{rpfy}:<file>.rds` placeholder and the table
# keeps the placeholder from being filled. The title and caption stay in `artifacts.json`.
.opnca_app_export_flextable <- function(desc) {
  ft <- flextable::flextable(desc$data)
  cols <- .opnca_app_export_columns(desc)
  header <- stats::setNames(
    vapply(cols, function(c) if (is.null(c$unit)) c$label else paste0(c$label, " (", c$unit, ")"), ""),
    vapply(cols, function(c) c$name, "")
  )
  ft <- flextable::set_header_labels(ft, values = as.list(header))
  numeric <- names(desc$data)[vapply(desc$data, is.double, logical(1))]
  if (length(numeric)) ft <- flextable::colformat_double(ft, j = numeric, digits = 4)
  if (length(desc$merge_columns)) ft <- flextable::merge_v(ft, j = desc$merge_columns)
  if (!is.null(desc$footnote)) ft <- flextable::add_footer_lines(ft, values = desc$footnote)
  flextable::autofit(ft)
}

# flextable .rds files for every registered table, or why there are none.
.opnca_app_export_flextables <- function(tables) {
  if (!.opnca_app_flextable_available()) {
    return(list(files = list(), tables = list(), written = FALSE, reason = "the flextable package is not installed"))
  }
  built <- tryCatch({
    files <- list()
    for (t in tables) {
      tmp <- tempfile(fileext = ".rds")
      saveRDS(.opnca_app_export_flextable(t), tmp, compress = "gzip")
      files[[paste0("results/tables/", t$id, ".rds")]] <- readBin(tmp, "raw", file.size(tmp))
      unlink(tmp)
    }
    files
  }, error = function(e) e)
  if (inherits(built, "error")) {
    return(list(files = list(), tables = list(), written = FALSE,
                reason = paste("the flextable files could not be built:", conditionMessage(built))))
  }
  list(files = built, tables = tables, written = length(built) > 0L, reason = if (length(built) == 0L) "no table was saved" else NULL)
}
