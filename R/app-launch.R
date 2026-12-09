# opnca_serve(): a file-backed, foreground way to run the app for a program
# that supervises it (opnca-r#25). opnca_app() stays the interactive entry
# point: it copies an in-memory data frame to a temporary file and runs the
# server in a background child process. opnca_serve() instead runs the server
# in the calling process until it is stopped, reads its dataset from a CSV or
# RDS file that the caller names, and takes its whole configuration as
# arguments, so a supervisor never has to build R code as a string.

# Roles a preset mapping may set (the app's column roles, every observation
# role opnca() accepts, tau and the BLQ rules).
.opnca_app_column_roles <- function() {
  c("id", "time", "concentration", "dose", "route", "excluded",
    "nominal_time", "infusion_duration", "lloq", "blq", "missing")
}

.opnca_app_blq_rules <- function() {
  c("exclude", "zero", "half-lloq", "lloq-over-sqrt2")
}

# The values of `blq_model(method = )`.
.opnca_app_blq_methods <- function() {
  c("conventional", "censored_lognormal")
}

# The study-design columns of the Bioequivalence view (opnca-r#57). They are column names a
# preset can supply so that a session that does not guess roles has them chosen; they are not
# role columns of the Data view (a grouping column may be one of them).
.opnca_app_design_roles <- function() {
  c("period", "treatment", "sequence")
}

.opnca_app_mapping_roles <- function() {
  c(.opnca_app_column_roles(), .opnca_app_design_roles(), "group_by", "grouping", "tau", "blq_method",
    "blq_predose", "blq_postdose", "blq_terminal", "units")
}

# A preset `units` (opnca-r#56): the three unit labels the launcher declares for the
# session, as opnca_units() takes them. Exactly `concentration`, `time` and `dose`, with
# the same label rules; labels only, nothing is converted. Returns a plain named list.
.opnca_app_read_preset_units <- function(value) {
  checked <- tryCatch(.opnca_check_units(value), error = function(e) e)
  if (inherits(checked, "error")) {
    stop("`mapping$units` is not valid: ", conditionMessage(checked), call. = FALSE)
  }
  unclass(checked)[c("concentration", "time", "dose")]
}

# A preset `grouping` (opnca-r#37): additional grouping `columns`, explicit
# `combinations` (each a `label` and two or more `columns`, in display order) and an
# optional `default_view` - "none", "dose", "route", an additional column, or a combination
# label. Returns list(columns, combinations, default_view) with the default as a view id.
.opnca_app_read_preset_grouping <- function(value, data, mapping) {
  columns <- names(data)
  if (!is.list(value) || is.data.frame(value) || (length(value) > 0L && is.null(names(value)))) {
    stop("`mapping$grouping` must be a named list with columns, combinations and default_view.", call. = FALSE)
  }
  unknown <- setdiff(names(value), c("columns", "combinations", "default_view"))
  if (length(unknown) > 0L) {
    stop("Unknown `mapping$grouping` field(s): ", paste(unknown, collapse = ", "), ".", call. = FALSE)
  }
  extras <- unique(as.character(unlist(value$columns, use.names = FALSE)))
  absent <- setdiff(extras, columns)
  if (length(absent) > 0L) {
    stop("`mapping$grouping$columns` names column(s) not in the data: ", paste(absent, collapse = ", "), call. = FALSE)
  }
  roles <- unlist(mapping[.opnca_app_column_roles()], use.names = FALSE)
  taken <- intersect(extras, c(roles, .opnca_app_grouping_reserved))
  if (length(taken) > 0L) {
    stop(
      "`mapping$grouping$columns` cannot include a mapped role column or a reserved name (Dose and Route are built-in views): ",
      paste(taken, collapse = ", "), call. = FALSE
    )
  }
  dose <- mapping$dose %||% "DOSE"
  route <- mapping$route %||% "ROUTE"
  allowed <- unique(c(extras, intersect(c(dose, route), columns)))
  raw <- .opnca_app_rows(value$combinations)
  combos <- list()
  labels <- c(tolower(.opnca_app_grouping_builtin_labels), tolower(extras))
  for (cmb in raw %||% list()) {
    cols <- as.character(unlist(cmb$columns, use.names = FALSE))
    label <- trimws(as.character(cmb$label %||% paste(cols, collapse = " \u00d7 ")))
    if (length(cols) < 2L || anyDuplicated(cols)) {
      stop("A `mapping$grouping$combinations` entry needs two or more different columns (", label, ").", call. = FALSE)
    }
    if (length(setdiff(cols, allowed)) > 0L) {
      stop(
        "Combination '", label, "' uses column(s) that are not the Dose, Route or an additional grouping column: ",
        paste(setdiff(cols, allowed), collapse = ", "), call. = FALSE
      )
    }
    if (length(label) != 1L || !nzchar(label) || tolower(label) %in% labels) {
      stop("Combination labels must be non-empty and different from each other and from the built-in views ('", label, "').", call. = FALSE)
    }
    if (any(vapply(combos, function(k) identical(k$columns, cols), logical(1)))) {
      stop("Combination '", label, "' repeats another combination's columns in the same order.", call. = FALSE)
    }
    labels <- c(labels, tolower(label))
    combos[[length(combos) + 1L]] <- list(label = label, columns = cols)
  }
  default <- value$default_view
  default_id <- NULL
  if (!is.null(default)) {
    default <- as.character(default)
    default_id <- if (length(default) != 1L) {
      NULL
    } else if (default %in% c("none", "dose", "route")) {
      default
    } else if (default %in% extras) {
      .opnca_app_view_id("column", default)
    } else {
      hit <- Filter(function(k) identical(k$label, default), combos)
      if (length(hit)) .opnca_app_view_id("combination", hit[[1L]]$columns) else NULL
    }
    if (is.null(default_id)) {
      stop(
        "`mapping$grouping$default_view` must be \"none\", \"dose\", \"route\", one of the additional columns or a combination label.",
        call. = FALSE
      )
    }
  }
  list(columns = extras, combinations = combos, default_view = default_id)
}

# Validate a preset mapping against the loaded data. `mapping` is a named
# list (or a path to a JSON file holding one object) using the app's role
# names; a column role names one column of `data`, `group_by` names any
# number, `tau` is a positive number or a column, and the BLQ rules take
# opnca()'s values. Returns the normalised list, or NULL.
.opnca_app_read_preset_mapping <- function(mapping, data) {
  if (is.null(mapping)) {
    return(NULL)
  }
  if (is.character(mapping) && length(mapping) == 1L) {
    if (!file.exists(mapping) || dir.exists(mapping)) {
      stop("`mapping` file not found: ", mapping, call. = FALSE)
    }
    mapping <- tryCatch(
      jsonlite::fromJSON(mapping, simplifyVector = TRUE),
      error = function(e) stop("`mapping` is not valid JSON: ", conditionMessage(e), call. = FALSE)
    )
  }
  if (!is.list(mapping) || (length(mapping) > 0L && (is.null(names(mapping)) || any(!nzchar(names(mapping)))))) {
    stop("`mapping` must be a named list (or a JSON object) of role = column.", call. = FALSE)
  }
  unknown <- setdiff(names(mapping), .opnca_app_mapping_roles())
  if (length(unknown) > 0L) {
    stop(
      "Unknown `mapping` role(s): ", paste(unknown, collapse = ", "), ". Known roles: ",
      paste(.opnca_app_mapping_roles(), collapse = ", "), ".",
      call. = FALSE
    )
  }
  columns <- names(data)
  out <- list()
  for (role in names(mapping)) {
    value <- mapping[[role]]
    if (is.null(value) || (length(value) == 1L && is.na(value))) {
      next
    }
    if (role %in% c(.opnca_app_column_roles(), .opnca_app_design_roles())) {
      if (!is.character(value) || length(value) != 1L) {
        stop("`mapping$", role, "` must be a single column name.", call. = FALSE)
      }
      if (nzchar(value) && !(value %in% columns)) {
        stop("`mapping$", role, "` names a column that is not in the data: ", value, call. = FALSE)
      }
      out[[role]] <- value
    } else if (identical(role, "units")) {
      out$units <- .opnca_app_read_preset_units(value)
    } else if (identical(role, "group_by")) {
      value <- as.character(unlist(value, use.names = FALSE))
      missing_cols <- setdiff(value, columns)
      if (length(missing_cols) > 0L) {
        stop("`mapping$group_by` names column(s) not in the data: ", paste(missing_cols, collapse = ", "), call. = FALSE)
      }
      out$group_by <- unique(value)
    } else if (identical(role, "grouping")) {
      if (!is.null(mapping$group_by)) {
        stop("Set either `mapping$group_by` or `mapping$grouping`, not both.", call. = FALSE)
      }
      out$grouping <- .opnca_app_read_preset_grouping(value, data, mapping)
    } else if (identical(role, "tau")) {
      if (is.character(value) && length(value) == 1L && value %in% columns) {
        out$tau <- value
      } else if (is.numeric(value) && length(value) == 1L && is.finite(value) && value > 0) {
        out$tau <- value
      } else {
        stop("`mapping$tau` must be a positive number or the name of a column in the data.", call. = FALSE)
      }
    } else if (identical(role, "blq_method")) {
      if (!is.character(value) || length(value) != 1L || !(value %in% .opnca_app_blq_methods())) {
        stop(
          "`mapping$blq_method` must be one of ", paste0('"', .opnca_app_blq_methods(), '"', collapse = ", "), ".",
          call. = FALSE
        )
      }
      out$blq_method <- value
    } else {
      if (!is.character(value) || length(value) != 1L || !(value %in% .opnca_app_blq_rules())) {
        stop(
          "`mapping$", role, "` must be one of ", paste0('"', .opnca_app_blq_rules(), '"', collapse = ", "), ".",
          call. = FALSE
        )
      }
      out[[role]] <- value
    }
  }
  out
}

# Read the dataset a supervisor hands over: a CSV, read exactly as the upload
# route reads an uploaded file so column types match, or an RDS file holding
# a data frame.
.opnca_app_read_data_file <- function(data_path) {
  if (!is.character(data_path) || length(data_path) != 1L || is.na(data_path) || !nzchar(data_path)) {
    stop("`data_path` must be the path of a CSV or RDS file.", call. = FALSE)
  }
  if (!file.exists(data_path) || dir.exists(data_path)) {
    stop("`data_path` not found: ", data_path, call. = FALSE)
  }
  ext <- tolower(tools::file_ext(data_path))
  data <- if (identical(ext, "csv")) {
    tryCatch(
      .opnca_app_read_csv_file(data_path),
      error = function(e) stop("Could not read `data_path` as CSV: ", conditionMessage(e), call. = FALSE)
    )
  } else if (identical(ext, "rds")) {
    readRDS(data_path)
  } else {
    stop("`data_path` must end in .csv or .rds, not '", basename(data_path), "'.", call. = FALSE)
  }
  if (!is.data.frame(data)) {
    stop("`data_path` must hold a data frame.", call. = FALSE)
  }
  if (nrow(data) == 0L) {
    stop("`data_path` holds no rows.", call. = FALSE)
  }
  data
}

# The reader shared by the upload route and file-backed sessions (and named in
# the generated code), so a CSV gives the same column types whichever way it
# reaches the app.
.opnca_app_read_csv_file <- function(path) {
  utils::read.csv(path, stringsAsFactors = FALSE)
}

# Where generated code should find the input: its path relative to
# `output_dir` when the file is inside it, else its base name. Never absolute.
.opnca_app_relpath <- function(path, output_dir = NULL) {
  path <- normalizePath(path, winslash = "/", mustWork = TRUE)
  if (!is.null(output_dir)) {
    root <- sub("/+$", "", normalizePath(output_dir, winslash = "/", mustWork = TRUE))
    if (startsWith(path, paste0(root, "/"))) {
      return(substring(path, nchar(root) + 2L))
    }
  }
  basename(path)
}

# `context` is a flat set of labels (analyte, run id, ...) shown with the
# dataset and copied into the analysis record.
.opnca_app_check_context <- function(context) {
  if (is.null(context)) {
    return(NULL)
  }
  if (!is.list(context) && !is.atomic(context)) {
    stop("`context` must be a named list of single values.", call. = FALSE)
  }
  context <- as.list(context)
  ok_names <- !is.null(names(context)) && all(nzchar(names(context)))
  ok_values <- all(vapply(context, function(v) is.atomic(v) && length(v) == 1L, logical(1)))
  if (!ok_names || !ok_values) {
    stop("`context` must be a named list of single values, such as list(analyte = \"parent\").", call. = FALSE)
  }
  lapply(context, function(v) if (is.na(v)) NULL else v)
}

.opnca_app_check_flag <- function(x, name) {
  if (!is.logical(x) || length(x) != 1L || is.na(x)) {
    stop("`", name, "` must be TRUE or FALSE.", call. = FALSE)
  }
  x
}

#' Serve the opnca app from a file, in the foreground
#'
#' Runs the same local app as [opnca_app()], but in the calling R process
#' until it is stopped, with its dataset read from a file. It is meant for a
#' program that supervises the app (a launcher, a workflow tool, a test
#' harness): that program starts `Rscript`, waits for the ready line, opens
#' the URL it names and stops the process when it is done. For interactive
#' use, [opnca_app()] is simpler.
#'
#' @section Starting from Rscript:
#' The script shipped with the package takes the same settings as command
#' line options, so a supervisor never has to write R code into a string:
#'
#' ```sh
#' Rscript "$(Rscript -e 'cat(system.file("scripts", "serve.R", package = "opnca"))')" \
#'   --data-path input/analysis.csv --output-dir . --port 0 \
#'   --mapping mapping.json --context analyte=parent --lock-dataset
#' ```
#'
#' Run it with `--help` for the full list. Calling
#' `Rscript -e 'opnca::opnca_serve(data_path = "input/analysis.csv")'` works
#' too.
#'
#' @section Readiness and stopping:
#' Once the server is listening it writes one line to standard output:
#' `OPNCA_READY {"url": ..., "host": ..., "port": ..., "pid": ...}`. After that,
#' `GET <url>api/v1/health` answers `{"ok": true, ...}` and can be used as a
#' probe. On macOS and Linux the `pid` is the process `Rscript` started.
#'
#' On macOS and Linux the server stops in an orderly way, and `opnca_serve()`
#' returns `0` (so `Rscript` exits with status 0), on SIGINT or SIGTERM. When
#' `shutdown_token` is given, `POST <url>api/v1/shutdown` with the header
#' `X-Opnca-Shutdown-Token: <token>` also stops it in an orderly way, and it
#' is the stop to use on Windows. The route answers `202` with
#' `{"ok": true, "data": {"stopping": true}}` first and stops the server a
#' fraction of a second later, so a client always receives the whole response.
#'
#' Windows differs, and was measured with R 4.4 and `Rscript.exe`:
#' * `Rscript.exe` is only a launcher. The R process that holds the port is
#'   its descendant and has a different process id, which is the `pid` of the
#'   ready line. Terminating `Rscript.exe` alone (what `TerminateProcess` on
#'   the id of the process you started does) leaves the server running. To end
#'   it without the token route, terminate the `pid` of the ready line, or the
#'   whole process tree. That ends it at once, with no orderly stop, and
#'   releases the port.
#' * There is no SIGTERM. A console CTRL_BREAK event ended the process, but R
#'   does not handle it: the exit status was 3221225786 (0xC000013A,
#'   `STATUS_CONTROL_C_EXIT`) and not 0. A console CTRL_C event did not stop
#'   the server in the tests made. Do not rely on either.
#'
#' @section Requests from other sites:
#' A web page open in another tab can make the browser send a request to the
#' loopback port (a form POST, or `fetch(mode = "no-cors")`) that carries a
#' correct `Host` header and needs no CORS preflight. The server therefore
#' answers 403 (`"code": "FORBIDDEN"`) to any request that is not a `GET`,
#' `HEAD` or `OPTIONS` and that the browser labelled `Sec-Fetch-Site:
#' cross-site`, whether or not a token is set. The Viewer pane and same-origin
#' proxies send `same-origin` or `none`, so ordinary use is not affected.
#'
#' A launcher that proxies the session cannot protect the port alone, because
#' the browser can still reach it directly. Give it an `api_token` (or
#' `--api-token-env` with `serve.R`, which keeps the secret out of the command
#' line), and have the proxy add `X-Opnca-Api-Token: <token>` to every request
#' it forwards. Every `api/v1/*` route except `GET api/v1/health` (so the
#' readiness probe works) then refuses a request without it, including
#' `POST api/v1/shutdown`. `allowed_hosts`, when given, is the whole list:
#' proxy variables in the environment (`RSTUDIO_PROXY_PATH`, `VSCODE_PROXY_URI`)
#' do not widen it.
#'
#' @param data_path Path of the dataset: a CSV file (read with
#'   `read.csv(stringsAsFactors = FALSE)`, as the app reads an uploaded file)
#'   or an RDS file holding a data frame.
#' @param label Name shown for the dataset in the app and recorded in the
#'   analysis record. Defaults to `"file: <base name>"`.
#' @param context Optional named list of single values (for example
#'   `list(analyte = "parent", run_id = "r-0042")`) shown with the dataset and
#'   copied into the analysis record.
#' @param mapping Optional column mapping, as a named list or the path of a
#'   JSON file holding one object, with the app's role names: `id`, `time`,
#'   `concentration`, `dose`, `route`, `excluded`, `nominal_time`,
#'   `infusion_duration`, `lloq`, `blq`, `missing` (each one column name),
#'   `period`, `treatment` and `sequence` (the study-design columns the
#'   Bioequivalence view opens with; each one column name),
#'   `group_by` (column names; opens as extra grouping columns plus one explicit
#'   combination of them all, the default view), `grouping` (a list with
#'   `columns`, the additional grouping columns; `combinations`, each a `label`
#'   and two or more `columns`; and `default_view`: `"none"`, `"dose"`,
#'   `"route"`, an additional column or a combination label; set it instead of
#'   `group_by`), `tau` (a positive number or a column name) and
#'   `blq_method` (`"conventional"` or `"censored_lognormal"`, as in
#'   [blq_model()]) and `blq_predose`, `blq_postdose`, `blq_terminal` (as in
#'   [opnca()]). Every
#'   column must exist in the data. The Data view opens with this mapping, and
#'   it takes priority over a mapping remembered in the browser and over the
#'   app's guesses.
#'
#'   `units` declares the session's unit labels, as
#'   `list(concentration = "ug/L", time = "min", dose = "ug")`: exactly those
#'   three names, with the label rules of [opnca_units()]. Labels only; nothing
#'   is converted. The Data view shows them filled and read-only ("set by the
#'   launcher"), every analysis route uses them, and a request whose `units`
#'   differ is refused with 400 `UNITS_LOCKED`. A missing, extra or invalid
#'   key stops the launch. The record states `effective_settings.units_source`
#'   as `"preset"`. Without `units`, the labels are the page's, as before.
#' @param host Loopback host to bind to (`"127.0.0.1"` or `"localhost"`).
#' @param port Port to bind to, or `0L` (default) to pick a free one.
#' @param base_path,allowed_hosts As in [opnca_app()]: the path a reverse
#'   proxy exposes the app under, and extra `Host` header values to accept.
#' @param output_dir Optional run folder. It must already exist. The input's
#'   path in generated code is given relative to it when the input is inside
#'   it, and the Export view's *Save to run folder* writes the run into it:
#'   `analysis.R`, `analysis-record.json`, `results/` (tables and figures),
#'   `artifacts.json` (each file's SHA-256, with a description of what it is and whether
#'   `analysis.R` reproduces it) and, last, `COMPLETE`. See
#'   `vignette("a09-interactive-app")`. Only one save writes into a folder at a
#'   time, also across processes: a second `opnca_serve()` saving into the same
#'   `output_dir` meanwhile is refused with 409 `SAVE_IN_PROGRESS` and can try
#'   again. A folder that holds some of the export's files (or `results/`) but no
#'   `COMPLETE` marker, from a save that did not finish or put there by something
#'   else, is not written over unasked: 409 `INCOMPLETE_SAVE`, which names what
#'   is there. Remove those files, or, where replacing is allowed, choose to
#'   replace the run.
#' @param allow_overwrite If `FALSE`, a run that has been saved to `output_dir`
#'   (its `COMPLETE` file exists) is immutable for this session: the Export
#'   view does not offer *Replace a run already saved in this folder*, and a
#'   request with `overwrite: true` is refused with 409 `ALREADY_SAVED`, as an
#'   unticked save is. After a successful save the Export view stays in a
#'   saved state for that run; changing anything means starting a new run.
#'   Meant for a launcher whose publications pin a run's file hashes.
#'   Default `TRUE`.
#' @param require_blq_rules If `TRUE`, the session never picks a BLQ rule for
#'   the user: the three rule selects (`blq_predose`, `blq_postdose`,
#'   `blq_terminal`) start empty unless the preset `mapping` supplies them,
#'   Calculate stays disabled until all three are set, and
#'   `POST api/v1/analysis/calculate` (and the profile viewer's terminal fit)
#'   answers 400 `BLQ_RULES_REQUIRED` until they are. The generated code always
#'   states all three. [opnca()]'s own defaults are unchanged. Default `FALSE`.
#'   Only the page fills the rules in from the preset `mapping`: an API client
#'   that calls `POST api/v1/analysis/calculate` without them gets the 400
#'   even when the preset names them, so it must send the rules it wants.
#' @param require_explicit_settings If `TRUE`, the session never picks the
#'   analysis settings for the user: everything `require_blq_rules` requires,
#'   and also the BLQ method (`blq_method`, as in [blq_model()]). The BLQ
#'   method select starts on "choose..." unless the preset `mapping` supplies
#'   it, Calculate stays disabled until it is set, and
#'   `POST api/v1/analysis/calculate` (and the profile viewer's terminal fit)
#'   answers 400 `SETTINGS_REQUIRED`, naming what is not set, until it is.
#'   Implies `require_blq_rules = TRUE`, which on its own is unchanged and
#'   still lets `blq_method` default to `"conventional"`. The saved record and
#'   script state the method. Default `FALSE`.
#'
#'   Also implies `require_explicit_units = TRUE`.
#'
#'   Requiring settings reaches the outlier screening too: it takes the three
#'   BLQ rules, so it answers 400 until they are chosen (on the Analyze view) and
#'   it runs with the ones chosen. Fisher information, morphometry and dose
#'   proportionality are not gated, because none of them has a BLQ rule or
#'   method to choose: [opnca_fim()] and [opnca_morphometry()] read the LLOQ and
#'   BLQ columns themselves and have no rule arguments, and the dose
#'   proportionality analysis takes metric values already computed, not
#'   concentrations.
#' @param require_explicit_units If `TRUE`, the session never falls back to the
#'   default unit labels (`ng/mL`, `h`, `mg`) without saying so: the labels
#'   must be declared by the preset `mapping` (its `units` key) or typed by the
#'   user. Without a preset `units`, the three label fields on the Data view
#'   start empty, Calculate stays disabled until all three are filled, and
#'   `POST api/v1/analysis/calculate`, the profile viewer's terminal fit, the
#'   outlier screening, morphometry and bioequivalence answer 400
#'   `SETTINGS_REQUIRED` (or `UNITS_REQUIRED` when only the labels are missing)
#'   for a request that carries no `units`. A save is refused while the run's
#'   labels are the implicit defaults. Labels the request names explicitly
#'   count as chosen, including the default words. Implied by
#'   `require_explicit_settings`. Default `FALSE`.
#' @param guess_roles If `FALSE`, the Data view does not guess any column role
#'   from column names: a role the preset `mapping` (or a choice made in the
#'   page) does not supply starts empty, including the LLOQ, BLQ and missing
#'   flag columns, and the required roles have to be chosen before an analysis
#'   can run. The Bioequivalence view's period, treatment, sequence and
#'   subject columns start unselected too. The server enforces it as well: the
#'   analysis routes (calculate, the terminal fit, outliers, Fisher
#'   information, morphometry, dose proportionality, bioequivalence and its
#'   design) refuse a request that omits a column role with 400
#'   `ROLE_REQUIRED`, naming it, instead of defaulting to `USUBJID` and the
#'   like. A blank `dose` is the page's explicit "no dose column" and is
#'   accepted. Default `TRUE`.
#' @param lock_dataset If `TRUE`, the dataset cannot be replaced: the upload
#'   and demo routes answer 403 and the app shows no upload or demo controls.
#'   Excluding observations still works.
#' @param max_upload_bytes Largest accepted request body, and so the largest
#'   uploadable CSV, in bytes. Default 5 MiB.
#' @param shutdown_token Optional secret that enables `POST api/v1/shutdown`
#'   (see above). `NULL` (default) leaves that route out.
#' @param api_token Optional secret (at least 16 characters) for a supervising
#'   launcher. When set, every `api/v1/*` route except `GET api/v1/health`
#'   needs the header `X-Opnca-Api-Token` with this value, and answers 403
#'   (`"code": "FORBIDDEN"`) without it. Static files stay open. The page
#'   itself never holds the token: the proxy that forwards the browser's
#'   requests adds the header. Requiring a custom header also means a
#'   cross-origin request needs a CORS preflight, which the app never
#'   answers. `NULL` (default) asks for no token. See "Requests from other
#'   sites" above.
#' @param persist_mapping If `FALSE`, the browser neither remembers the column
#'   mapping nor applies a remembered one; the preset `mapping` (or the app's
#'   guesses) is the only source. Default `TRUE`.
#' @param storage_namespace Optional name (letters, digits, `.`, `_`, `-`)
#'   that keeps this session's remembered mapping apart from other sessions
#'   served from the same browser origin, such as a run id. A remembered
#'   mapping is always specific to the dataset's columns and label; the
#'   namespace separates it further.
#' @return Invisibly `0L`, once the server has stopped.
#' @seealso [opnca_app()] for interactive use; `vignette("a09-interactive-app")`.
#' @examplesIf interactive()
#' # Blocks until the server is stopped (Ctrl+C or SIGTERM).
#' path <- system.file("extdata", "cohort_sample.csv", package = "opnca")
#' opnca_serve(
#'   data_path = path,
#'   label = "Cohort sample",
#'   context = list(analyte = "parent"),
#'   mapping = list(id = "USUBJID", time = "ACTUAL_TIME", concentration = "CONC"),
#'   lock_dataset = TRUE
#' )
#' @export
opnca_serve <- function(data_path,
                        label = NULL,
                        context = NULL,
                        mapping = NULL,
                        host = "127.0.0.1",
                        port = 0L,
                        base_path = NULL,
                        allowed_hosts = NULL,
                        output_dir = NULL,
                        allow_overwrite = TRUE,
                        require_blq_rules = FALSE,
                        require_explicit_settings = FALSE,
                        require_explicit_units = FALSE,
                        guess_roles = TRUE,
                        lock_dataset = FALSE,
                        max_upload_bytes = 5 * 1024^2,
                        shutdown_token = NULL,
                        api_token = NULL,
                        persist_mapping = TRUE,
                        storage_namespace = NULL) {
  .opnca_app_check_packages_installed(c("plumber2", "httpuv", "jsonlite", "reqres"))
  .opnca_assert_loopback_host(host)
  session <- .opnca_serve_prepare(
    data_path = data_path, label = label, context = context, mapping = mapping, port = port,
    base_path = base_path, allowed_hosts = allowed_hosts, output_dir = output_dir,
    allow_overwrite = allow_overwrite, require_blq_rules = require_blq_rules,
    require_explicit_settings = require_explicit_settings,
    require_explicit_units = require_explicit_units, guess_roles = guess_roles,
    lock_dataset = lock_dataset, max_upload_bytes = max_upload_bytes,
    shutdown_token = shutdown_token, api_token = api_token, persist_mapping = persist_mapping,
    storage_namespace = storage_namespace
  )
  if (.opnca_app_port_is_open(host, session$port)) {
    stop("opnca_serve: port ", session$port, " on ", host, " is already in use.", call. = FALSE)
  }
  .opnca_serve_run(session$api, host, session$port, session$config, session$control)
}

# Everything opnca_serve() does before binding: validate the arguments, read
# the dataset and build the API. Split out so it can be tested without a
# server.
.opnca_serve_prepare <- function(data_path, label = NULL, context = NULL, mapping = NULL, port = 0L,
                                 base_path = NULL, allowed_hosts = NULL, output_dir = NULL,
                                 allow_overwrite = TRUE, require_blq_rules = FALSE,
                                 require_explicit_settings = FALSE, require_explicit_units = FALSE,
                                 guess_roles = TRUE,
                                 lock_dataset = FALSE, max_upload_bytes = 5 * 1024^2,
                                 shutdown_token = NULL, api_token = NULL, persist_mapping = TRUE,
                                 storage_namespace = NULL) {
  lock_dataset <- .opnca_app_check_flag(lock_dataset, "lock_dataset")
  allow_overwrite <- .opnca_app_check_flag(allow_overwrite, "allow_overwrite")
  require_blq_rules <- .opnca_app_check_flag(require_blq_rules, "require_blq_rules")
  require_explicit_settings <- .opnca_app_check_flag(require_explicit_settings, "require_explicit_settings")
  require_explicit_units <- .opnca_app_check_flag(require_explicit_units, "require_explicit_units")
  guess_roles <- .opnca_app_check_flag(guess_roles, "guess_roles")
  persist_mapping <- .opnca_app_check_flag(persist_mapping, "persist_mapping")
  if (!is.null(storage_namespace) &&
      (!is.character(storage_namespace) || length(storage_namespace) != 1L ||
         !grepl("^[A-Za-z0-9._-]{1,64}$", storage_namespace))) {
    stop("`storage_namespace` must be 1-64 letters, digits, '.', '_' or '-'.", call. = FALSE)
  }
  if (!is.numeric(max_upload_bytes) || length(max_upload_bytes) != 1L || !is.finite(max_upload_bytes) ||
      max_upload_bytes < 1) {
    stop("`max_upload_bytes` must be a positive number of bytes.", call. = FALSE)
  }
  if (!is.null(label) && (!is.character(label) || length(label) != 1L || is.na(label) || !nzchar(label))) {
    stop("`label` must be a single non-empty string.", call. = FALSE)
  }
  for (token in c("shutdown_token", "api_token")) {
    value <- get(token)
    if (!is.null(value) &&
        (!is.character(value) || length(value) != 1L || is.na(value) || nchar(value) < 16L)) {
      stop("`", token, "` must be a single string of at least 16 characters.", call. = FALSE)
    }
  }
  if (!is.null(output_dir)) {
    if (!is.character(output_dir) || length(output_dir) != 1L || !dir.exists(output_dir)) {
      stop("`output_dir` must be an existing directory.", call. = FALSE)
    }
    output_dir <- normalizePath(output_dir, winslash = "/", mustWork = TRUE)
  }
  context <- .opnca_app_check_context(context)
  data <- .opnca_app_read_data_file(data_path)
  preset <- .opnca_app_read_preset_mapping(mapping, data)
  # The declared unit labels are session metadata, not a column role: they live on the
  # config (`preset_units`), and the page gets them from the public config.
  preset_units <- preset$units
  if (!is.null(preset_units)) {
    preset$units <- NULL
    if (length(preset) == 0L) preset <- NULL
  }

  port <- as.integer(port)
  if (length(port) != 1L || is.na(port) || port < 0L) {
    stop("`port` must be a port number, or 0 to pick a free one.", call. = FALSE)
  }
  if (identical(port, 0L)) {
    port <- .opnca_app_find_free_port()
  }

  config <- list(
    base_path = .opnca_app_normalize_base_path(base_path),
    allowed_hosts = .opnca_app_allowed_hosts(allowed_hosts),
    lock_dataset = lock_dataset,
    max_upload_bytes = max_upload_bytes,
    preset_mapping = preset,
    output_dir = output_dir,
    allow_overwrite = allow_overwrite,
    # Requiring every setting includes the BLQ rules, so everything that asks
    # whether the rules are required (the gate, the page, the saved script) sees it.
    require_blq_rules = require_blq_rules || require_explicit_settings,
    require_explicit_settings = require_explicit_settings,
    # Requiring every setting includes the unit labels (opnca-r#56).
    require_explicit_units = require_explicit_units || require_explicit_settings,
    preset_units = preset_units,
    guess_roles = guess_roles,
    data_path = normalizePath(data_path, winslash = "/", mustWork = TRUE),
    shutdown_token = shutdown_token,
    api_token = api_token,
    persist_mapping = persist_mapping,
    storage_namespace = storage_namespace
  )
  file <- basename(data_path)
  source <- .opnca_app_source_info(
    "file", file,
    relpath = .opnca_app_relpath(data_path, output_dir),
    format = tolower(tools::file_ext(data_path)),
    md5 = unname(tools::md5sum(data_path)),
    context = context
  )
  dataset_env <- new.env(parent = emptyenv())
  .opnca_app_set_dataset(dataset_env, data, label %||% paste0("file: ", file), source)

  control <- new.env(parent = emptyenv())
  control$stop_requested <- FALSE
  config$control <- control
  api <- .opnca_build_api(dataset_env, port = port, config = config)
  list(api = api, port = port, config = config, control = control, dataset_env = dataset_env)
}

# The line a supervisor waits for, written once the socket is bound.
.opnca_serve_ready_line <- function(host, port, base_path) {
  info <- list(
    url = paste0("http://", host, ":", port, base_path),
    host = host,
    port = port,
    pid = Sys.getpid()
  )
  paste("OPNCA_READY", jsonlite::toJSON(info, auto_unbox = TRUE))
}

# Run the API until SIGINT/SIGTERM or the token-protected shutdown route asks
# it to stop (see the "Readiness and stopping" section of ?opnca_serve for what
# does and does not work on Windows). fiery checks for a stop at
# the end of every service cycle, so the server always closes its socket
# through its own on.exit() before this returns.
.opnca_serve_run <- function(api, host, port, config, control) {
  ready <- FALSE
  api <- plumber2::api_on(api, "cycle-start", function(...) {
    if (!ready) {
      ready <<- TRUE
      cat(.opnca_serve_ready_line(host, port, config$base_path), "\n", sep = "")
      flush(stdout())
    }
  })
  api <- plumber2::api_on(api, "cycle-end", function(...) {
    if (.opnca_serve_should_stop(control, Sys.time()) || isTRUE(.opnca_serve_sigterm("pending"))) {
      plumber2::api_stop(api)
    }
  })

  installed <- isTRUE(.opnca_serve_sigterm("install"))
  if (installed) {
    on.exit(.opnca_serve_sigterm("restore"), add = TRUE)
  }
  tryCatch(
    plumber2::api_run(api, host = host, port = port, block = TRUE, showcase = FALSE, silent = TRUE),
    interrupt = function(e) invisible(NULL)
  )
  invisible(0L)
}

# SIGTERM ends R immediately and base R cannot trap it, so a small handler in
# the package's compiled code only records that the signal arrived; the
# server loop above polls it. A no-op (returning FALSE) where there is no
# SIGTERM (Windows).
.opnca_serve_sigterm <- function(action = c("install", "pending", "restore")) {
  action <- match.arg(action)
  rust_serve_sigterm(action)
}

# How long the server keeps running after the shutdown route has answered. The
# response is written by httpuv during the next service() pass; stopping at the
# end of the cycle that ran the handler closed the socket first and a client
# could get the status line and then a closed connection (opnca-r#47). Every
# cycle between the request and the stop runs service() again, so the response
# is on the wire before the socket closes.
.opnca_serve_stop_grace <- 0.3

# Whether the cycle that just ended should stop the server: the shutdown route
# asked for it and the grace period has passed. SIGTERM is checked separately
# and has no response to deliver.
.opnca_serve_should_stop <- function(control, now) {
  if (!isTRUE(control$stop_requested)) {
    return(FALSE)
  }
  at <- control$stop_requested_at
  if (is.null(at)) {
    return(TRUE)
  }
  as.numeric(difftime(now, at, units = "secs")) >= .opnca_serve_stop_grace
}

# POST api/v1/shutdown, registered only when a token was given at launch.
.opnca_route_shutdown <- function(request, response, port, config) {
  .opnca_route_validate_host(request, port)
  given <- request$get_header("X-Opnca-Shutdown-Token")
  if (!.opnca_constant_time_equal(given, config$shutdown_token)) {
    response$status <- 403L
    return(.opnca_error_envelope("FORBIDDEN", "Missing or wrong shutdown token."))
  }
  # The server stops a moment later, after this response has been sent.
  config$control$stop_requested_at <- Sys.time()
  config$control$stop_requested <- TRUE
  response$status <- 202L
  .opnca_ok_envelope(list(stopping = TRUE))
}

# Compare two strings in time that does not depend on where they first differ.
.opnca_constant_time_equal <- function(a, b) {
  if (!is.character(a) || !is.character(b) || length(a) != 1L || length(b) != 1L || is.na(a) || is.na(b)) {
    return(FALSE)
  }
  ra <- charToRaw(enc2utf8(a))
  rb <- charToRaw(enc2utf8(b))
  if (length(ra) != length(rb)) {
    return(FALSE)
  }
  !any(as.logical(xor(ra, rb)))
}
