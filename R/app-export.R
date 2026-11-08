# Server-side run export (opnca-r#26). When opnca_serve() was given an
# output_dir, POST /api/v1/export/save writes one complete, replayable run
# into it: analysis.R, analysis-record.json, the result tables, the figures
# the browser rendered, and artifacts.json with every file's SHA-256. Every
# number comes from the last /analysis/calculate result held on the server;
# the browser contributes only the figures, which exist only there.
#
# The write is staged: everything goes to output_dir/.staging-<random>/, is
# synced and checked against its hashes, and is then moved into place with
# results/ renamed in one step and the COMPLETE marker renamed last. A run
# folder therefore either has a COMPLETE marker and the full file set, or no
# marker and (from this save) no results/ directory.

.opnca_app_export_figure_max_bytes <- function() 2 * 1024 * 1024
.opnca_app_export_figure_max_count <- function() 32L

# The notice every generated script carries in its header (opnca-r#53), so a copied
# script keeps the package's own statement that results are not validated for decisions.
# inst/www/export-view.js writes the same line into the script it builds in the browser;
# a test keeps the two identical.
.opnca_app_research_notice <- function() {
  "# Research use only. This script has not been validated for clinical or regulatory decisions."
}

.opnca_app_sha256_file <- function(path) rust_sha256_file(path)
.opnca_app_sha256_text <- function(text) rust_sha256_text(enc2utf8(text))

# The result tables, written by the server and by the generated analysis.R
# alike (the script carries this function's source), so a replay produces the
# same files. Observed-only values; the wide table has one row per profile
# and one column per metric, named with its unit.
#
# `views` (opnca-r#37) is a list of list(label, slug, columns): the grouping views the
# run declared. Each gets its own `summary(fit, by = columns)` with a leading `grouping`
# column naming the view, and a missing group value is the explicit "(missing)" group.
# `summary` is the `selected` view's table (the first one when it is NULL); without views
# it is the full-combination summary(fit), as before.
.opnca_app_export_tables <- function(fit, metrics = character(), group_by = character(),
                                     views = NULL, selected = NULL) {
  res <- as.data.frame(fit)
  res <- res[res$estimand == "observed_only", , drop = FALSE]
  key_cols <- c("profile_id", group_by)
  long <- res[, c(key_cols, "metric", "value", "unit", "status"), drop = FALSE]
  rownames(long) <- NULL
  profiles <- unique(res$profile_id)
  wide <- res[match(profiles, res$profile_id), key_cols, drop = FALSE]
  present <- unique(res$metric)
  for (m in c(intersect(metrics, present), setdiff(present, metrics))) {
    rows <- res[res$metric == m, , drop = FALSE]
    unit <- rows$unit[!is.na(rows$unit) & nzchar(rows$unit)][1]
    name <- if (is.na(unit)) m else paste0(m, " (", unit, ")")
    wide[[name]] <- rows$value[match(profiles, rows$profile_id)]
  }
  rownames(wide) <- NULL
  if (length(views) == 0L) {
    groups <- summary(fit)
    class(groups) <- "data.frame"
    return(list(wide = wide, long = long, summary = groups))
  }
  summaries <- list()
  for (v in views) {
    by <- as.character(unlist(v$columns))
    s <- summary(fit, by = by)
    class(s) <- "data.frame"
    for (col in by) {
      x <- as.character(s[[col]])
      x[is.na(x) | !nzchar(trimws(x))] <- "(missing)"
      s[[col]] <- x
    }
    summaries[[v$slug]] <- cbind(grouping = v$label, s, stringsAsFactors = FALSE)
  }
  chosen <- if (!is.null(selected) && selected %in% names(summaries)) selected else names(summaries)[[1L]]
  list(wide = wide, long = long, summary = summaries[[chosen]], summaries = summaries)
}

.opnca_app_export_csv_text <- function(df) {
  con <- textConnection("out", "w", local = TRUE)
  on.exit(close(con))
  utils::write.csv(df, con, row.names = FALSE, na = "")
  paste0(paste(textConnectionValue(con), collapse = "\n"), "\n")
}

# ---- Generated analysis.R ---------------------------------------------------

.opnca_app_r_string <- function(x) {
  paste0('"', gsub('(["\\\\])', "\\\\\\1", x), '"')
}

.opnca_app_r_strings <- function(x) {
  paste0("c(", paste(vapply(x, .opnca_app_r_string, ""), collapse = ", "), ")")
}

# ---- Every effective option ---------------------------------------------------

# Every opnca() argument the run used, as the fit recorded it (`fit$call_args`):
# defaults filled in and match.arg() choices resolved, so a methods section can be
# written from the record and a later change to a default of opnca() cannot change
# what an old record says (opnca-r#46). Only the data is left out; the column roles
# are in `mapping` as well.
.opnca_app_effective_settings <- function(fit, units_source = NULL) {
  args <- fit$call_args
  args <- args[setdiff(names(args), "data")]
  # model, imputation and terminal are classed lists (opnca_blq_model, ...): plain lists
  # serialise, and are what the saved call's constructors take back
  args <- lapply(args, function(x) if (is.list(x)) unclass(x) else x)
  # jsonlite would unbox a single metric or group column into a scalar
  for (key in intersect(c("metrics", "group_by"), names(args))) {
    if (!is.null(args[[key]])) args[[key]] <- I(args[[key]])
  }
  # Where the unit labels came from: "preset" (declared by the launcher), "page" (named by the
  # request) or "default" (opnca()'s own), next to the labels (opnca-r#56).
  if (!is.null(units_source)) {
    args <- append(args, list(units_source = units_source), after = match("units", names(args), nomatch = length(args)))
  }
  args
}

# One value as R source, exactly: integers keep their L, doubles use 15 significant digits.
.opnca_app_r_value <- function(x) {
  if (is.null(x)) {
    return("NULL")
  }
  if (is.character(x)) {
    return(if (length(x) == 1L) .opnca_app_r_string(x) else .opnca_app_r_strings(x))
  }
  one <- function(v) {
    if (is.logical(v)) toupper(as.character(v)) else if (is.integer(v)) paste0(v, "L") else as.character(as.double(v))
  }
  if (length(x) == 1L) one(x) else paste0("c(", paste(vapply(x, one, ""), collapse = ", "), ")")
}

# `fn(a = 1, b = "x")` from a named list of values.
.opnca_app_r_constructor <- function(fn, fields) {
  paste0(fn, "(", paste(names(fields), vapply(fields, .opnca_app_r_value, ""), sep = " = ", collapse = ", "), ")")
}

# The opnca() call of the saved analysis.R: every option the run used, written out
# whether or not it differs from today's default (opnca-r#46). `effective` is
# .opnca_app_effective_settings(). The Analyze view's own code (inst/www/codegen.js)
# still shows only what differs, as the page always has.
.opnca_app_render_call_effective <- function(effective, data_name = "df", has_exclusions = FALSE, group_by = NULL) {
  arg <- function(name, value) paste0(name, " = ", value)
  text <- function(key) .opnca_app_r_value(effective[[key]])
  lines <- data_name
  for (key in c("id", "time", "concentration", "dose", "route")) {
    lines <- c(lines, arg(key, text(key)))
  }
  for (key in c("nominal_time", "infusion_duration", "lloq", "blq", "missing")) {
    if (!is.null(effective[[key]])) lines <- c(lines, arg(key, text(key)))
  }
  excluded <- effective[["excluded"]]
  if (is.character(excluded) && length(excluded) == 1L && nzchar(excluded) &&
      (!identical(excluded, .opnca_app_exclusion_column_name()) || has_exclusions)) {
    lines <- c(lines, arg("excluded", .opnca_app_r_string(excluded)))
  }
  for (key in c("tau", "blq_predose", "blq_postdose", "blq_terminal", "missingness")) {
    lines <- c(lines, arg(key, text(key)))
  }
  lines <- c(lines, arg("model", .opnca_app_r_constructor("blq_model", effective[["model"]])))
  lines <- c(lines, arg("imputation", .opnca_app_r_constructor("imputation_model", effective[["imputation"]])))
  for (key in c("engine", "reference_terminal", "exposure_engine", "integration", "aumc_linear_rule",
                "iv_bolus_c0", "metrics")) {
    lines <- c(lines, arg(key, text(key)))
  }
  lines <- c(lines, arg("terminal", .opnca_app_r_constructor("terminal_rules", effective[["terminal"]])))
  for (key in c("route_require_identifiable_systemic_volume", "max_memory_mb", "chunk_size")) {
    lines <- c(lines, arg(key, text(key)))
  }
  # Unit labels (opnca-r#32), written out like every other option, so a later change to the
  # defaults cannot relabel an old run. (The Analyze view's code shows them only when they
  # differ from the defaults.) Labels only; nothing is converted.
  units <- effective[["units"]]
  if (!is.null(units)) {
    lines <- c(lines, arg("units", .opnca_app_r_constructor(
      "opnca_units", units[c("concentration", "time", "dose")]
    )))
  }
  # the union of columns every declared view needs (one opnca() call), else what the run grouped by
  if (is.null(group_by)) group_by <- effective[["group_by"]]
  if (length(group_by)) lines <- c(lines, arg("group_by", .opnca_app_r_strings(group_by)))
  c("fit <- opnca(", paste0("  ", lines, c(rep(",", length(lines) - 1L), "")), ")")
}

# The lines that read a file-backed session's input (as opncaRCode.loadLines()
# writes them for the same source).
.opnca_app_render_load_lines <- function(source) {
  path <- .opnca_app_r_string(source$relpath)
  top <- sub("/.*$", "/", source$relpath)
  where <- if (grepl("/", source$relpath, fixed = TRUE)) top else source$relpath
  read <- if (identical(source$format, "rds")) {
    paste0("df <- readRDS(", path, ")")
  } else {
    paste0("df <- read.csv(", path, ", stringsAsFactors = FALSE)")
  }
  c(
    paste0("# Run from the folder that holds ", where, ": this reads the file the app analysed"),
    read,
    "# Stop if that file has changed since",
    paste0("stopifnot(unname(tools::md5sum(", path, ")) == ", .opnca_app_r_string(source$md5), ")")
  )
}

# Recreate the app's own OPNCA_EXCLUDED column, which the input file does not
# have. The app's own exclusions are written as (subject, time) pairs; rows the
# session's mapped `excluded` column flagged (source "mapping", `mapped_column`)
# are read from that column of the input file instead, so a replay matches the
# session even when two rows share a (subject, time) key (opnca-r#49).
.opnca_app_render_exclusion_code <- function(data, config, mapped_column = NULL) {
  col <- .opnca_app_exclusion_column_name()
  if (!identical(config[["excluded"]], col) || is.null(data[[col]])) {
    return(character())
  }
  flagged <- as.logical(data[[col]]) %in% TRUE
  if (!any(flagged)) {
    return(character())
  }
  by_col <- .opnca_app_exclusion_source_column_name()
  reasons <- if (is.null(data[[by_col]])) rep("unspecified", nrow(data)) else as.character(data[[by_col]])
  reasons[is.na(reasons) | !nzchar(reasons)] <- "unspecified"
  from_mapping <- if (is.null(mapped_column)) rep(FALSE, nrow(data)) else reasons == .opnca_app_exclusion_mapping_source()
  pairs <- flagged & !from_mapping
  ids <- as.character(data[[config$id]])[pairs]
  times <- as.double(data[[config$time]])[pairs]
  key <- paste0("paste(df[[", .opnca_app_r_string(config$id), "]], df[[",
                .opnca_app_r_string(config$time), "]]) %in%")
  head <- character()
  if (any(pairs)) {
    head <- c(
      paste0("# Observations excluded in the app (", sum(pairs), ")"),
      "excluded_points <- data.frame(",
      paste0("  id     = ", .opnca_app_r_strings(ids), ","),
      # as.character(), as paste() below writes the data's own times.
      paste0("  time   = c(", paste(as.character(times), collapse = ", "), "),"),
      paste0("  reason = ", .opnca_app_r_strings(reasons[pairs])),
      ")"
    )
  }
  target <- paste0("df[[\"", col, "\"]] <- ")
  if (is.null(mapped_column)) {
    return(c(head, paste0(target, key), "  paste(excluded_points$id, excluded_points$time)"))
  }
  from_column <- paste0("as.logical(df[[", .opnca_app_r_string(mapped_column), "]]) %in% TRUE")
  c(
    head,
    paste0("# Rows the ", mapped_column, " column excluded before the session stay excluded (", sum(flagged & from_mapping), ")"),
    if (any(pairs)) {
      c(paste0(target, "(", from_column, ") |"), paste0("  (", key), "    paste(excluded_points$id, excluded_points$time))")
    } else {
      paste0(target, from_column)
    }
  )
}

# `collected` is .opnca_app_export_collect(): the registered views' preambles and the
# replay lines of every table, so the script is built from the registry, not a fixed list.
.opnca_app_render_script <- function(held, source, data, saved_at, collected, mapped_column = NULL) {
  exclusion <- .opnca_app_render_exclusion_code(data, held$config, mapped_column)
  group_by <- held$plan$union %||% .opnca_app_group_by(held$config[["group_by"]])
  sections <- unlist(lapply(collected$views, function(v) {
    replay <- unlist(lapply(v$tables, function(t) {
      if (!is.null(t$replay$lines)) {
        t$replay$lines
      } else {
        paste0("# ", t$path, " is not reproduced by this script: ", t$replay$reason)
      }
    }), use.names = FALSE)
    c("", v$preamble, replay)
  }), use.names = FALSE)
  c(
    "# opnca analysis script, saved by the app's \"Save to run folder\"",
    paste0("# opnca ", as.character(utils::packageVersion("opnca")), ", saved ", saved_at),
    .opnca_app_research_notice(),
    "# Run it with this folder as the working directory, e.g. Rscript analysis.R",
    "",
    "library(opnca)",
    "",
    .opnca_app_render_load_lines(source),
    if (length(exclusion)) c("", exclusion),
    "",
    .opnca_app_render_call_effective(.opnca_app_effective_settings(held$fit), "df", has_exclusions = length(exclusion) > 0L,
      group_by = if (!is.null(held$plan)) group_by),
    "",
    "dir.create(\"replay\", showWarnings = FALSE)",
    sections
  )
}

# analysis.R's part for the mean concentration-time table: the function that built it
# (carried as source, as export_tables is) and the call with the run's own settings.
.opnca_app_render_mean_lines <- function(mean) {
  if (is.null(mean)) {
    return(NULL)
  }
  settings <- mean$settings
  fields <- vapply(names(settings), function(k) paste0(k, " = ", .opnca_app_r_string(settings[[k]])), "")
  c(
    "",
    "# The mean concentration-time table behind results/figures/mean-*.{png,svg}: the prepared",
    "# concentrations (the run's BLQ rules and exclusions) summarised per group and time.",
    paste0("mean_profiles_fn <- ", paste(deparse(.opnca_app_mean_profiles), collapse = "\n")),
    paste0("mean_profiles <- mean_profiles_fn(df, settings = list(", paste(fields, collapse = ", "), "),"),
    paste0("  groups = ", if (length(mean$view$columns)) .opnca_app_r_strings(as.character(unlist(mean$view$columns))) else "character()",
           ", grouping = ", .opnca_app_r_string(mean$view$label), ","),
    paste0("  time_basis = ", .opnca_app_r_string(mean$options$time_basis), ", statistic = ", .opnca_app_r_string(mean$options$statistic),
           ", error = ", .opnca_app_r_string(mean$options$error), ")"),
    "write.csv(mean_profiles, file.path(\"replay\", \"opnca-mean-profiles.csv\"), row.names = FALSE, na = \"\")"
  )
}

# The usable grouping views of a held run as export_tables() takes them, or NULL for a
# legacy single-tuple request (whose file set is unchanged).
.opnca_app_export_views <- function(plan) {
  if (is.null(plan) || isTRUE(plan$legacy)) {
    return(NULL)
  }
  ok <- Filter(function(v) identical(v$status, "ok"), plan$views)
  lapply(ok, function(v) list(label = v$label, slug = v$slug, columns = v$columns))
}

# The slug of the view a save should call the selected one: the request's `grouping_view`
# (a declared view id), else the run's default.
.opnca_app_selected_view <- function(plan, requested = NULL) {
  ids <- vapply(plan$views, function(v) v$id, "")
  ok <- vapply(plan$views, function(v) identical(v$status, "ok"), logical(1))
  id <- if (is.character(requested) && length(requested) == 1L && requested %in% ids[ok]) requested else plan$default
  plan$views[[match(id, ids)]]
}

.opnca_app_selected_slug <- function(plan, requested = NULL) {
  .opnca_app_selected_view(plan, requested)$slug
}

# ---- The held result --------------------------------------------------------

# Called by the calculate route when exporting is enabled: keep what the save
# needs, and an id the browser echoes back so a save can tell that the result
# it holds is the one on screen.
.opnca_app_hold_result <- function(dataset_env, body, fit, metrics, plan = NULL, units_source = NULL) {
  data_md5 <- .opnca_app_fingerprint(dataset_env$data)$md5
  id_source <- jsonlite::toJSON(
    list(config = body, load_id = dataset_env$load_id %||% 0L, data_md5 = data_md5),
    auto_unbox = TRUE, null = "null", digits = NA
  )
  held <- list(
    config_id = .opnca_app_sha256_text(as.character(id_source)),
    config = body,
    fit = fit,
    metrics = metrics,
    plan = plan,
    units_source = units_source,
    load_id = dataset_env$load_id %||% 0L,
    data_md5 = data_md5,
    ran_at = format(Sys.time(), "%Y-%m-%dT%H:%M:%SZ", tz = "UTC")
  )
  dataset_env$last_result <- held
  held$config_id
}

# ---- Figures ----------------------------------------------------------------

# Figures arrive as parallel arrays (figure_names, figure_formats,
# figure_data as base64), not an array of objects: plumber2's JSON parser
# turns an array of objects into a data frame. Names come from a fixed
# pattern, never a path; each is checked by content and size.
.opnca_app_validate_figures <- function(body) {
  names <- as.character(unlist(body$figure_names %||% list()))
  formats <- as.character(unlist(body$figure_formats %||% list()))
  data <- as.character(unlist(body$figure_data %||% list()))
  if (length(names) != length(formats) || length(names) != length(data)) {
    stop("figure_names, figure_formats and figure_data must have the same length.", call. = FALSE)
  }
  if (length(names) > .opnca_app_export_figure_max_count()) {
    stop("At most ", .opnca_app_export_figure_max_count(), " figures can be saved.", call. = FALSE)
  }
  if (anyDuplicated(names)) {
    stop("Figure names must be unique.", call. = FALSE)
  }
  out <- list()
  for (i in seq_along(names)) {
    if (!grepl("^[a-z0-9][a-z0-9_-]{0,63}$", names[i])) {
      stop("Invalid figure name '", names[i], "'.", call. = FALSE)
    }
    if (!(formats[i] %in% c("png", "svg"))) {
      stop("Figure '", names[i], "' must be png or svg.", call. = FALSE)
    }
    if (nchar(data[i]) > ceiling(.opnca_app_export_figure_max_bytes() * 4 / 3) + 4L) {
      stop("Figure '", names[i], "' is larger than the size limit.", call. = FALSE)
    }
    bytes <- tryCatch(jsonlite::base64_dec(data[i]), error = function(e) raw())
    if (length(bytes) == 0L || length(bytes) > .opnca_app_export_figure_max_bytes()) {
      stop("Figure '", names[i], "' is empty or larger than the size limit.", call. = FALSE)
    }
    if (identical(formats[i], "png")) {
      if (length(bytes) < 8L || !identical(bytes[1:8], as.raw(c(0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a)))) {
        stop("Figure '", names[i], "' is not a PNG image.", call. = FALSE)
      }
    } else {
      text <- tryCatch(rawToChar(bytes), error = function(e) "")
      head <- sub("^\ufeff", "", text)
      if (!grepl("^\\s*(<\\?xml[^>]*>\\s*)?(<!--.*?-->\\s*)*(<!DOCTYPE[^>]*>\\s*)?<svg[\\s>]", head, perl = TRUE)) {
        stop("Figure '", names[i], "' is not an SVG image.", call. = FALSE)
      }
      if (grepl("<script|javascript:|<foreignObject", text, ignore.case = TRUE)) {
        stop("Figure '", names[i], "' contains active content.", call. = FALSE)
      }
    }
    out[[length(out) + 1L]] <- list(name = names[i], format = formats[i], bytes = bytes)
  }
  out
}

# ---- Record and artifact index ---------------------------------------------

# `blocks` are the named lists the registered views add (mean_profiles, dose_proportionality, ...).
.opnca_app_export_record <- function(held, dataset_env, config, saved_at, figures, input_sha256, selected = NULL, blocks = NULL) {
  data <- dataset_env$data
  source <- dataset_env$source
  body <- held$config
  res <- as.data.frame(held$fit)
  role <- function(name) {
    v <- body[[name]]
    if (is.character(v) && length(v) == 1L && nzchar(v)) v else NULL
  }
  plan <- held$plan
  group_by <- plan$union %||% .opnca_app_group_by(body[["group_by"]])
  chosen <- if (is.null(plan)) NULL else .opnca_app_selected_view(plan, selected)
  counts <- .opnca_app_exclusion_counts(data)
  # The column the session mapped to `excluded` before the first in-app exclusion;
  # the calculation reads OPNCA_EXCLUDED, which holds that column's rows too.
  mapped_column <- .opnca_app_exclusion_seed_column(dataset_env)
  col <- .opnca_app_exclusion_column_name()
  flagged <- if (is.null(data[[col]])) logical(nrow(data)) else as.logical(data[[col]]) %in% TRUE
  by_col <- .opnca_app_exclusion_source_column_name()
  rules <- formals(opnca)[c("blq_predose", "blq_postdose", "blq_terminal")]
  blq_rules <- lapply(names(rules), function(r) body[[r]] %||% rules[[r]])
  names(blq_rules) <- names(rules)
  tau <- suppressWarnings(as.numeric(body[["tau"]] %||% NA))
  out <- list(
    opnca_version = as.character(utils::packageVersion("opnca")),
    r_version = R.version.string,
    run_at = held$ran_at,
    saved_at = saved_at,
    data = list(
      label = dataset_env$source_label,
      file = source$file,
      path = source$relpath,
      format = source$format,
      sha256 = input_sha256,
      file_md5 = source$md5,
      n_rows = nrow(data),
      n_columns = ncol(data),
      md5 = held$data_md5
    ),
    context = source$context,
    mapping = list(
      id = role("id"), time = role("time"), concentration = role("concentration"), dose = role("dose"),
      route = role("route"), excluded = mapped_column %||% role("excluded"), nominal_time = role("nominal_time"),
      infusion_duration = role("infusion_duration"), lloq = role("lloq"), blq = role("blq"),
      missing = role("missing"), tau = role("tau_column"), group_by = I(group_by)
    ),
    settings = list(
      engine = body[["engine"]] %||% "tensor",
      blq_method = body[["blq_method"]] %||% "conventional",
      metrics = I(held$metrics),
      tau = if (is.null(role("tau_column")) && length(tau) == 1L && is.finite(tau)) tau else NULL,
      blq_rules = blq_rules
    ),
    # Every option opnca() used, defaults included (the `settings` above is the short form)
    effective_settings = .opnca_app_effective_settings(held$fit, held$units_source),
    terminal_rules = body[["terminal"]],
    exclusions = list(
      count = counts$excluded_count,
      by_source = counts$by_source,
      mapped_column = mapped_column,
      observations = data.frame(
        id = as.character(data[[body[["id"]]]])[flagged],
        time = as.double(data[[body[["time"]]]])[flagged],
        source = if (is.null(data[[by_col]])) rep("unspecified", sum(flagged)) else as.character(data[[by_col]])[flagged],
        stringsAsFactors = FALSE
      )
    ),
    results = list(
      n_profiles = length(unique(res$profile_id)),
      n_metrics = length(unique(res$metric)),
      n_groups = if (!is.null(chosen)) chosen$n_groups else if (length(group_by)) nrow(unique(res[, group_by, drop = FALSE])) else NULL,
      plan_hash = unique(res$plan_hash)[1],
      input_hash = unique(res$input_hash)[1]
    ),
    grouping = .opnca_app_export_grouping_record(plan, chosen),
    script = "analysis.R",
    figures = I(vapply(figures, function(f) paste0("results/figures/", f$name, ".", f$format), ""))
  )
  for (key in names(blocks)) {
    out[[key]] <- blocks[[key]]
  }
  out
}

# What a mean concentration-time table states about itself (opnca-r#50): the choices
# that made it, so a reader never has to guess the time basis, statistic, error
# measure or BLQ treatment from the figure.
.opnca_app_mean_record <- function(mean) {
  opts <- mean$options
  list(
    file = "results/opnca-mean-profiles.csv",
    estimand = "observed_only",
    time_basis = opts$time_basis,
    time_column = if (identical(opts$time_basis, "nominal")) mean$settings[["nominal_time"]] else mean$settings[["time"]],
    statistic = opts$statistic,
    error_measure = opts$error,
    error_definition = .opnca_app_mean_error_definition(opts),
    grouping_view = mean$view$id,
    grouping = mean$view$label,
    blq_treatment = list(
      source = "the run's conventional BLQ rules, applied by opnca_tensors(stage = \"prepared\"); independent of the BLQ method used for the parameters",
      blq_predose = mean$settings[["blq_predose"]],
      blq_postdose = mean$settings[["blq_postdose"]],
      blq_terminal = mean$settings[["blq_terminal"]],
      n_substituted = sum(mean$table$n_blq_substituted)
    ),
    exclusions = "rows flagged in the excluded column are left out",
    n_rows = nrow(mean$table),
    n_per_time_point = "n, n_blq_substituted and n_stat columns of the file"
  )
}

.opnca_app_mean_error_definition <- function(opts) {
  geometric <- identical(opts$statistic, "geometric")
  switch(opts$error,
    none = "no error measure",
    sd = if (geometric) "geometric SD: bounds are the geometric mean divided and multiplied by exp(SD of log concentrations); positive values only"
         else "sample standard deviation: bounds are mean -/+ SD",
    se = if (geometric) "bounds are the geometric mean divided and multiplied by exp(SE of mean log concentration); positive values only"
         else "standard error of the mean: bounds are mean -/+ SE"
  )
}

# The grouping declaration of a run, for the analysis record: the available columns, the
# explicitly defined combinations, every view with whether the data supported it and the
# file its summary was written to, and the default and selected views. The union of columns
# is what opnca() grouped by; it is not a requested combination.
.opnca_app_export_grouping_record <- function(plan, chosen) {
  if (is.null(plan)) {
    return(NULL)
  }
  views <- lapply(plan$views, function(v) {
    out <- list(
      id = v$id, label = v$label, kind = v$kind, columns = I(v$columns), status = v$status,
      slug = v$slug
    )
    if (!is.null(v$reason)) out$reason <- v$reason
    if (!is.null(v$n_groups)) out$n_groups <- v$n_groups
    if (!isTRUE(plan$legacy) && identical(v$status, "ok")) {
      out$file <- paste0("results/opnca-summary-by-", v$slug, ".csv")
    }
    out
  })
  combos <- Filter(function(v) v$kind == "combination", plan$views)
  list(
    schema_version = .opnca_app_grouping_schema_version,
    available_columns = I(plan$extras),
    union = I(plan$union),
    combinations = lapply(combos, function(v) list(id = v$id, label = v$label, columns = I(v$columns))),
    views = views,
    default_view = plan$default,
    selected_view = chosen$id
  )
}

.opnca_app_media_type <- function(path) {
  switch(tolower(tools::file_ext(path)),
    r = "text/x-r", json = "application/json", csv = "text/csv", png = "image/png",
    svg = "image/svg+xml", "application/octet-stream"
  )
}

# ---- Atomic commit ----------------------------------------------------------

.opnca_app_export_top_files <- function() c("analysis.R", "analysis-record.json", "artifacts.json")

.opnca_app_is_symlink <- function(path) {
  file.exists(path) && nzchar(Sys.readlink(path))
}

.opnca_app_export_error <- function(message, code, status = 409L) {
  structure(class = c("opnca_export_error", "error", "condition"), list(
    message = message, code = code, status = status, call = NULL
  ))
}

# How long a save lock, or a staging folder another process left, is trusted
# before it counts as abandoned. A save takes seconds; ten minutes is a crash.
.opnca_app_export_stale_secs <- 600

.opnca_app_export_lock_path <- function(root) file.path(root, ".opnca-save.lock")

# One save at a time per run folder (opnca-r#46). Two opnca_serve() processes
# writing to the same --output-dir used to both pass the "already saved?" check,
# and one could delete the other's staging folder or move its files in between
# the other's renames. dir.create() either creates the directory or fails, on
# every platform, so it is the lock: whoever creates it is the only saver. A lock
# older than .opnca_app_export_stale_secs belongs to a save that was killed and
# is taken over; it is moved aside with file.rename() first, which only one
# taker can win.
.opnca_app_export_acquire_lock <- function(root) {
  if (!dir.exists(root)) {
    stop("The run folder does not exist: ", root, call. = FALSE)
  }
  lock <- .opnca_app_export_lock_path(root)
  for (attempt in 1:2) {
    if (suppressWarnings(dir.create(lock, showWarnings = FALSE))) {
      writeLines(c(Sys.getpid(), format(Sys.time(), "%Y-%m-%dT%H:%M:%SZ", tz = "UTC")), file.path(lock, "owner"))
      return(lock)
    }
    age <- as.numeric(difftime(Sys.time(), file.mtime(lock), units = "secs"))
    if (is.na(age)) {
      next # released between the two calls: try again
    }
    if (age > .opnca_app_export_stale_secs) {
      aside <- paste0(lock, ".stale-", Sys.getpid(), "-", paste(sample(c(0:9, letters[1:6]), 8, TRUE), collapse = ""))
      if (suppressWarnings(file.rename(lock, aside))) {
        unlink(aside, recursive = TRUE)
      }
      next
    }
    break
  }
  stop(.opnca_app_export_error(
    "Another save into this run folder is in progress. Wait for it to finish, then try again.",
    "SAVE_IN_PROGRESS"
  ))
}

.opnca_app_export_release_lock <- function(lock) {
  unlink(lock, recursive = TRUE)
}

# Staging folders a killed save left behind. Ours (this process) are always
# swept; another process's only once they are old, because a process that is
# not holding the lock (an older opnca, say) may still be filling one.
.opnca_app_export_sweep_staging <- function(root, now = Sys.time()) {
  found <- list.files(root, pattern = "^\\.staging-", all.files = TRUE, full.names = TRUE)
  mine <- startsWith(basename(found), paste0(".staging-", Sys.getpid(), "-"))
  age <- as.numeric(difftime(now, file.mtime(found), units = "secs"))
  old <- !is.na(age) & age > .opnca_app_export_stale_secs
  unlink(found[mine | old], recursive = TRUE)
  invisible(found[mine | old])
}

# What a run folder already holds of a run: the top-level export files, the
# COMPLETE marker and results/, by name.
.opnca_app_export_occupied <- function(root) {
  names <- c(.opnca_app_export_top_files(), "COMPLETE", "results")
  names[file.exists(file.path(root, names))]
}

# Write `files` (a named list: relative path -> raw vector) into `root` as
# one run. `before_commit` (tests) runs after staging, before anything moves.
#
# `descriptors` (opnca-r#54) is a named list, saved path -> description, and makes
# artifacts.json schema_version 2: every file must have one, so a file that nothing
# describes is an error and never ships. `manifest` is list(flextable = list(written, reason)).
# Without `descriptors` the index is the original v1 list of path, type, size and hash.
.opnca_app_commit_run <- function(root, files, overwrite = FALSE, before_commit = NULL,
                                  can_overwrite = TRUE, descriptors = NULL, manifest = NULL) {
  if (!is.null(descriptors)) {
    undescribed <- setdiff(names(files), names(descriptors))
    if (length(undescribed) > 0L) {
      stop("These files are not described in the manifest, so nothing was saved: ",
           paste(undescribed, collapse = ", "), call. = FALSE)
    }
  }
  complete <- file.path(root, "COMPLETE")
  results <- file.path(root, "results")
  targets <- c(file.path(root, c(.opnca_app_export_top_files(), "COMPLETE")), results, .opnca_app_export_lock_path(root))
  if (any(vapply(targets, .opnca_app_is_symlink, logical(1)))) {
    stop(.opnca_app_export_error(
      "The run folder holds a symbolic link where the export writes; nothing was saved.", "UNSAFE_PATH"
    ))
  }

  # From here to the last rename this process is the only one saving into `root`.
  lock <- .opnca_app_export_acquire_lock(root)
  on.exit(.opnca_app_export_release_lock(lock), add = TRUE)

  if (!isTRUE(overwrite)) {
    occupied <- .opnca_app_export_occupied(root)
    if ("COMPLETE" %in% occupied) {
      stop(.opnca_app_export_error(
        if (!isTRUE(can_overwrite)) {
          "This run is already saved; start a new run to change it."
        } else {
          "This run folder already holds a saved run. Saved runs are kept as they are unless you choose to replace them."
        },
        "ALREADY_SAVED"
      ))
    }
    # No COMPLETE marker, yet something is there: a save that did not finish, or
    # files this session did not write. Neither is replaced unasked, and a folder
    # with results/ in it is not "saved" either (opnca-r#46).
    if (length(occupied) > 0L) {
      stop(.opnca_app_export_error(
        paste0(
          "This run folder holds ", paste(occupied, collapse = ", "), " but no COMPLETE marker: ",
          "an earlier save did not finish, or these files were put there by something else. Nothing was changed. ",
          if (!isTRUE(can_overwrite)) {
            "This session never replaces files it finds, so remove them, or save into an empty folder."
          } else {
            "Choose to replace the run to save again, or remove those files first."
          }
        ),
        "INCOMPLETE_SAVE"
      ))
    }
  }
  .opnca_app_export_sweep_staging(root)

  staging <- file.path(root, paste0(".staging-", Sys.getpid(), "-", paste(sample(c(0:9, letters[1:6]), 16, TRUE), collapse = "")))
  dir.create(staging)
  committed <- FALSE
  on.exit(if (!committed) unlink(staging, recursive = TRUE), add = TRUE)

  for (rel in names(files)) {
    path <- file.path(staging, rel)
    dir.create(dirname(path), recursive = TRUE, showWarnings = FALSE)
    writeBin(files[[rel]], path)
    rust_sync_path(path)
  }
  artifacts <- lapply(names(files), function(rel) {
    .opnca_app_export_artifact_entry(rel, file.path(staging, rel), descriptors[[rel]])
  })
  index <- if (is.null(descriptors)) {
    list(artifacts = artifacts)
  } else {
    list(
      schema_version = .opnca_app_artifacts_schema_version,
      opnca_version = as.character(utils::packageVersion("opnca")),
      record = "analysis-record.json",
      flextable = manifest$flextable %||% list(written = FALSE, reason = NULL),
      artifacts = artifacts
    )
  }
  index <- jsonlite::toJSON(index, auto_unbox = TRUE, pretty = TRUE, null = "null")
  writeLines(as.character(index), file.path(staging, "artifacts.json"), useBytes = TRUE)
  rust_sync_path(file.path(staging, "artifacts.json"))

  # Check what is staged against what was meant to be written.
  staged <- sort(list.files(staging, recursive = TRUE, all.files = TRUE))
  if (!identical(staged, sort(c(names(files), "artifacts.json")))) {
    stop("The staged run does not hold the expected files.", call. = FALSE)
  }
  for (a in artifacts) {
    if (!identical(.opnca_app_sha256_file(file.path(staging, a$path)), a$sha256)) {
      stop("A staged file does not match its hash: ", a$path, call. = FALSE)
    }
  }
  if (is.function(before_commit)) before_commit(staging)

  if (isTRUE(overwrite)) {
    unlink(complete)
    unlink(file.path(root, .opnca_app_export_top_files()))
    unlink(results, recursive = TRUE)
  }
  for (f in .opnca_app_export_top_files()) {
    if (!file.rename(file.path(staging, f), file.path(root, f))) stop("Could not move ", f, " into place.", call. = FALSE)
  }
  if (!file.rename(file.path(staging, "results"), results)) {
    stop("Could not move results/ into place.", call. = FALSE)
  }
  marker <- jsonlite::toJSON(list(
    saved_at = format(Sys.time(), "%Y-%m-%dT%H:%M:%SZ", tz = "UTC"),
    artifacts_sha256 = .opnca_app_sha256_file(file.path(root, "artifacts.json"))
  ), auto_unbox = TRUE)
  writeLines(as.character(marker), file.path(staging, "COMPLETE"))
  rust_sync_path(file.path(staging, "COMPLETE"))
  rust_sync_path(root)
  if (!file.rename(file.path(staging, "COMPLETE"), complete)) stop("Could not write the COMPLETE marker.", call. = FALSE)
  rust_sync_path(root)
  committed <- TRUE
  unlink(staging, recursive = TRUE)
  invisible(artifacts)
}

# ---- Route ------------------------------------------------------------------

.opnca_route_export_save <- function(request, response, body, port, dataset_env) {
  .opnca_route_validate_host(request, port)
  fail <- function(status, code, message) {
    response$status <- status
    .opnca_error_envelope(code, message)
  }
  config <- dataset_env$config
  body <- body %||% list()
  held <- dataset_env$last_result
  source <- dataset_env$source
  if (is.null(source) || !identical(source$kind, "file")) {
    return(fail(409L, "NOT_FILE_DATASET", "Only the dataset this session was started with can be saved to the run folder."))
  }
  if (is.null(held)) {
    return(fail(409L, "NO_RESULT", "Run the analysis before saving it."))
  }
  # A session that requires the unit labels to be declared or typed never saves a run on the
  # implicit defaults (opnca-r#56).
  if (isTRUE(config$require_explicit_units) && !identical(held$units_source, "preset") &&
      !identical(held$units_source, "page")) {
    return(fail(400L, "UNITS_REQUIRED", paste0(
      "This session needs the unit labels chosen explicitly (units: concentration, time and dose); ",
      "this run used the default labels. Choose them, run the analysis again, then save."
    )))
  }
  current_md5 <- .opnca_app_fingerprint(dataset_env$data)$md5
  if (!identical(body$config_id, held$config_id) || !identical(held$load_id, dataset_env$load_id %||% 0L) ||
      !identical(held$data_md5, current_md5)) {
    return(fail(409L, "STALE_RESULT", "The results on screen are not the latest analysis of this data. Run the analysis again, then save."))
  }
  if (!identical(unname(tools::md5sum(config$data_path)), source$md5)) {
    return(fail(409L, "INPUT_CHANGED", "The input file has changed since the session started; it no longer matches the analysis."))
  }
  figures <- tryCatch(.opnca_app_validate_figures(body), error = function(e) e)
  if (inherits(figures, "error")) {
    return(fail(400L, "INVALID_FIGURE", conditionMessage(figures)))
  }

  mean_options <- tryCatch(.opnca_app_mean_options(body), error = function(e) e)
  if (inherits(mean_options, "error")) {
    return(fail(400L, "INVALID_MEAN_SETTINGS", conditionMessage(mean_options)))
  }
  wants_mean <- any(startsWith(vapply(figures, function(f) f$name, ""), "mean-"))
  if (wants_mean && is.null(mean_options)) {
    return(fail(400L, "MEAN_SETTINGS_REQUIRED", paste0(
      "The mean concentration-time figures need the time the mean is taken over (time_basis: ",
      paste(.opnca_app_mean_time_bases(), collapse = " or "), ")."
    )))
  }

  saved_at <- format(Sys.time(), "%Y-%m-%dT%H:%M:%SZ", tz = "UTC")
  group_by <- held$plan$union %||% .opnca_app_group_by(held$config[["group_by"]])
  views <- .opnca_app_export_views(held$plan)
  selected <- if (is.null(held$plan)) NULL else .opnca_app_selected_view(held$plan, body$grouping_view)
  # The table behind the mean figures, built by the same function analysis.R replays.
  mean <- NULL
  if (!is.null(mean_options)) {
    mean <- tryCatch(
      .opnca_app_mean_for_request(dataset_env$data, c(held$config, list(grouping_view = selected$id)), mean_options, held$plan),
      error = function(e) e
    )
    if (inherits(mean, "error")) {
      return(fail(422L, "MEAN_PROFILES_FAILED", conditionMessage(mean)))
    }
  }
  # What every registered view saves for this run (opnca-r#54): its tables, replay code and record blocks.
  ctx <- .opnca_app_export_context(held, dataset_env, selected, group_by, views, mean, mean_options, data_md5 = current_md5)
  collected <- tryCatch(.opnca_app_export_collect(ctx), error = function(e) e)
  if (inherits(collected, "error")) {
    return(fail(422L, "EXPORT_TABLES_FAILED", conditionMessage(collected)))
  }
  input_sha256 <- .opnca_app_sha256_file(config$data_path)
  record <- .opnca_app_export_record(held, dataset_env, config, saved_at, figures, input_sha256, selected$id, collected$record)
  script <- .opnca_app_render_script(held, source, dataset_env$data, saved_at, collected,
    mapped_column = .opnca_app_exclusion_seed_column(dataset_env))
  text <- function(x) charToRaw(enc2utf8(x))
  files <- list(
    "analysis.R" = text(paste0(paste(script, collapse = "\n"), "\n")),
    "analysis-record.json" = text(paste0(as.character(jsonlite::toJSON(
      record, auto_unbox = TRUE, pretty = TRUE, null = "null", na = "null", digits = NA
    )), "\n"))
  )
  for (t in collected$tables) {
    files[[t$path]] <- text(.opnca_app_export_csv_text(t$data))
  }
  # A formatted flextable of each table next to its CSV, when flextable is installed.
  flextables <- .opnca_app_export_flextables(collected$tables)
  for (rel in names(flextables$files)) {
    files[[rel]] <- flextables$files[[rel]]
  }
  for (f in figures) {
    files[[paste0("results/figures/", f$name, ".", f$format)]] <- f$bytes
  }
  descriptors <- .opnca_app_export_descriptors(collected, figures, flextables, record)

  result <- tryCatch(
    .opnca_app_commit_run(
      config$output_dir, files,
      # A session launched with allow_overwrite = FALSE never replaces a saved
      # run, whatever the request says (opnca-r#41).
      overwrite = isTRUE(body$overwrite) && !identical(config$allow_overwrite, FALSE),
      can_overwrite = !identical(config$allow_overwrite, FALSE),
      descriptors = descriptors,
      manifest = list(flextable = list(written = flextables$written, reason = flextables$reason))
    ),
    opnca_export_error = function(e) e,
    error = function(e) e
  )
  if (inherits(result, "opnca_export_error")) {
    return(fail(result$status, result$code, conditionMessage(result)))
  }
  if (inherits(result, "error")) {
    return(fail(500L, "EXPORT_FAILED", paste("The run could not be saved:", conditionMessage(result))))
  }
  .opnca_ok_envelope(list(
    saved = TRUE,
    effective_settings = list(units = unclass(held$fit$call_args$units)[c("concentration", "time", "dose")],
                              units_source = held$units_source),
    files = I(vapply(result, function(a) a$path, "")),
    artifacts = "artifacts.json",
    notes = I(as.character(collected$notes))
  ))
}
