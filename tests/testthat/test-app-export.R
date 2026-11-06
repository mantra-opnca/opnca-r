# Server-side run export to an approved output directory (opnca-r#26).
for (pkg in c("plumber2", "httpuv", "jsonlite", "reqres")) {
  skip_if_not_installed(pkg)
}

req <- function(headers = list()) {
  headers <- utils::modifyList(list(Host = "127.0.0.1:4242"), headers)
  list(get_header = function(name) headers[[name]], query = list())
}
resp <- function() new.env(parent = emptyenv())

PNG_1PX <- "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg=="
SVG_TINY <- jsonlite::base64_enc(charToRaw('<?xml version="1.0"?><svg xmlns="http://www.w3.org/2000/svg" width="1" height="1"></svg>'))

# A run folder holding input/analysis.csv (the grouped example), an
# opnca_serve() session over it with output_dir, one excluded point and a
# grouped calculation. Returns the session pieces and the calculate response.
run_session <- function(output = TRUE, ...) {
  run <- tempfile("opnca-run-")
  dir.create(file.path(run, "input"), recursive = TRUE)
  csv <- file.path(run, "input", "analysis.csv")
  file.copy(system.file("extdata", "grouped_sample.csv", package = "opnca"), csv)
  s <- .opnca_serve_prepare(csv, port = 4242L, output_dir = if (output) run else NULL,
                            context = list(analyte = "parent", run_id = "r-1"), ...)
  env <- s$dataset_env
  ex <- .opnca_route_dataset_exclude(req(), resp(), list(
    id = "USUBJID", time = "ACTUAL_TIME", point_ids = "S01", point_times = 0.5, source = "manual"
  ), 4242L, env)
  stopifnot(isTRUE(ex$ok))
  body <- list(
    id = "USUBJID", time = "ACTUAL_TIME", concentration = "CONC", dose = "DOSE", route = "ROUTE",
    excluded = "OPNCA_EXCLUDED", group_by = list("COHORT", "ARM"),
    metrics = list("cmax", "tmax", "auclast", "lambda_z", "half_life", "aucinf_obs")
  )
  calc <- .opnca_route_analysis_calculate(req(), resp(), body, 4242L, env)
  list(run = run, csv = csv, env = env, calc = calc$data, body = body)
}

save_body <- function(config_id, ...) {
  c(list(config_id = config_id, figure_names = list("profiles-linear", "profiles-log"),
         figure_formats = list("png", "svg"), figure_data = list(PNG_1PX, SVG_TINY)), list(...))
}

test_that("a calculate result is held, with an id, only when exporting is enabled", {
  s <- run_session()
  expect_match(s$calc$config_id, "^[0-9a-f]{64}$")
  expect_identical(s$env$last_result$config_id, s$calc$config_id)
  plain <- run_session(output = FALSE)
  expect_null(plain$calc$config_id)
  expect_null(plain$env$last_result)
})

test_that("a save writes the documented file set, every hash checks out, and the record is complete", {
  s <- run_session()
  response <- resp()
  out <- .opnca_route_export_save(req(), response, save_body(s$calc$config_id), 4242L, s$env)
  expect_true(out$ok)
  expect_null(response$status)

  expected <- c(
    "analysis.R", "analysis-record.json", "artifacts.json", "COMPLETE",
    "results/opnca-parameters-wide.csv", "results/opnca-parameters-long.csv", "results/opnca-summary.csv",
    "results/figures/profiles-linear.png", "results/figures/profiles-log.svg", "input/analysis.csv"
  )
  expect_setequal(list.files(s$run, recursive = TRUE), expected)
  expect_length(list.files(s$run, pattern = "^\\.staging-", all.files = TRUE), 0L)

  artifacts <- jsonlite::fromJSON(file.path(s$run, "artifacts.json"))$artifacts
  expect_setequal(artifacts$path, setdiff(expected, c("artifacts.json", "COMPLETE", "input/analysis.csv")))
  for (i in seq_len(nrow(artifacts))) {
    path <- file.path(s$run, artifacts$path[i])
    expect_identical(artifacts$bytes[i], as.integer(file.size(path)), info = artifacts$path[i])
    expect_identical(artifacts$sha256[i], .opnca_app_sha256_file(path), info = artifacts$path[i])
    if (exists("sha256sum", asNamespace("tools"))) {
      expect_identical(artifacts$sha256[i], unname(tools::sha256sum(path)), info = artifacts$path[i])
    }
  }
  expect_identical(artifacts$media_type[artifacts$path == "results/figures/profiles-log.svg"], "image/svg+xml")
  marker <- jsonlite::fromJSON(file.path(s$run, "COMPLETE"))
  expect_identical(marker$artifacts_sha256, .opnca_app_sha256_file(file.path(s$run, "artifacts.json")))

  rec <- jsonlite::fromJSON(file.path(s$run, "analysis-record.json"))
  expect_identical(rec$data$path, "input/analysis.csv")
  expect_identical(rec$data$sha256, .opnca_app_sha256_file(s$csv))
  expect_identical(rec$context, list(analyte = "parent", run_id = "r-1"))
  expect_identical(rec$opnca_version, as.character(utils::packageVersion("opnca")))
  expect_identical(rec$r_version, R.version.string)
  expect_identical(rec$mapping$group_by, c("COHORT", "ARM"))
  expect_identical(rec$mapping$excluded, "OPNCA_EXCLUDED")
  expect_identical(rec$exclusions$count, 1L)
  expect_identical(rec$settings$blq_rules$blq_postdose, "exclude")
  expect_match(rec$results$plan_hash, "^[0-9a-f]{64}$")
  expect_false(grepl(normalizePath(s$run, winslash = "/"), paste(readLines(file.path(s$run, "analysis-record.json")), collapse = ""), fixed = TRUE))
})

test_that("analysis.R replays from the run folder and reproduces the saved tables", {
  skip_on_cran()
  s <- run_session()
  .opnca_route_export_save(req(), resp(), save_body(s$calc$config_id), 4242L, s$env)
  script <- readLines(file.path(s$run, "analysis.R"))
  expect_true(any(grepl('read.csv("input/analysis.csv", stringsAsFactors = FALSE)', script, fixed = TRUE)))
  expect_true(any(grepl("excluded_points", script, fixed = TRUE)))
  expect_true(any(grepl('group_by = c("COHORT", "ARM")', script, fixed = TRUE)))

  ran <- withr::with_dir(s$run, system2(file.path(R.home("bin"), "Rscript"), c("--vanilla", "analysis.R"), stdout = TRUE, stderr = TRUE))
  expect_null(attr(ran, "status"), info = paste(ran, collapse = "\n"))
  for (f in c("opnca-parameters-wide.csv", "opnca-parameters-long.csv", "opnca-summary.csv")) {
    saved <- utils::read.csv(file.path(s$run, "results", f), check.names = FALSE)
    replay <- utils::read.csv(file.path(s$run, "replay", f), check.names = FALSE)
    expect_equal(replay, saved, tolerance = 1e-10, info = f)
  }
  # The saved values are the app's own (UI) values.
  wide <- utils::read.csv(file.path(s$run, "results", "opnca-parameters-wide.csv"), check.names = FALSE)
  ui <- s$calc$results[s$calc$results$estimand == "observed_only" & s$calc$results$metric == "cmax", ]
  expect_equal(wide[match(ui$profile_id, wide$profile_id), grep("^cmax", names(wide))], ui$value, tolerance = 1e-10)
})

test_that("a second save is refused unless it asks to replace the run", {
  s <- run_session()
  expect_true(.opnca_route_export_save(req(), resp(), save_body(s$calc$config_id), 4242L, s$env)$ok)
  first <- readLines(file.path(s$run, "COMPLETE"))
  response <- resp()
  again <- .opnca_route_export_save(req(), response, save_body(s$calc$config_id), 4242L, s$env)
  expect_identical(response$status, 409L)
  expect_identical(again$error$code, "ALREADY_SAVED")
  Sys.sleep(1.1)
  replaced <- .opnca_route_export_save(req(), resp(), save_body(s$calc$config_id, overwrite = TRUE), 4242L, s$env)
  expect_true(replaced$ok)
  expect_false(identical(readLines(file.path(s$run, "COMPLETE")), first))
})

test_that("allow_overwrite = FALSE makes a saved run immutable, whatever the request says (#41)", {
  s <- run_session(allow_overwrite = FALSE)
  # A first save works as usual, even when the request asks to replace.
  expect_true(.opnca_route_export_save(req(), resp(), save_body(s$calc$config_id, overwrite = TRUE), 4242L, s$env)$ok)
  files <- list.files(s$run, recursive = TRUE, all.files = FALSE)
  files <- files[!startsWith(files, "input/")]
  before <- tools::md5sum(file.path(s$run, files))
  complete <- readLines(file.path(s$run, "COMPLETE"))

  Sys.sleep(1.1)
  for (overwrite in list(FALSE, TRUE)) {
    response <- resp()
    again <- .opnca_route_export_save(
      req(), response, save_body(s$calc$config_id, overwrite = overwrite), 4242L, s$env
    )
    expect_identical(response$status, 409L)
    expect_identical(again$error$code, "ALREADY_SAVED")
    expect_match(again$error$message, "start a new run")
  }
  expect_identical(tools::md5sum(file.path(s$run, files)), before)
  expect_identical(readLines(file.path(s$run, "COMPLETE")), complete)
  expect_length(list.files(s$run, pattern = "^\\.staging-", all.files = TRUE), 0L)
})

test_that("an unfinished results/ folder cannot be replaced either when overwrite is off (#41)", {
  s <- run_session(allow_overwrite = FALSE)
  dir.create(file.path(s$run, "results"))
  response <- resp()
  out <- .opnca_route_export_save(req(), response, save_body(s$calc$config_id, overwrite = TRUE), 4242L, s$env)
  expect_identical(response$status, 409L)
  expect_identical(out$error$code, "ALREADY_SAVED")
  expect_false(file.exists(file.path(s$run, "COMPLETE")))
})

test_that("overwrite still replaces a saved run by default (#41)", {
  s <- run_session()
  expect_true(.opnca_route_export_save(req(), resp(), save_body(s$calc$config_id), 4242L, s$env)$ok)
  Sys.sleep(1.1)
  expect_true(.opnca_route_export_save(req(), resp(), save_body(s$calc$config_id, overwrite = TRUE), 4242L, s$env)$ok)
})

test_that("a stale or missing result is refused", {
  s <- run_session()
  response <- resp()
  out <- .opnca_route_export_save(req(), response, save_body("not-the-id"), 4242L, s$env)
  expect_identical(response$status, 409L)
  expect_identical(out$error$code, "STALE_RESULT")

  # An exclusion made after the analysis.
  .opnca_route_dataset_exclude(req(), resp(), list(
    id = "USUBJID", time = "ACTUAL_TIME", point_ids = "S02", point_times = 0.5, source = "manual"
  ), 4242L, s$env)
  response <- resp()
  out <- .opnca_route_export_save(req(), response, save_body(s$calc$config_id), 4242L, s$env)
  expect_identical(out$error$code, "STALE_RESULT")
  expect_false(file.exists(file.path(s$run, "COMPLETE")))

  fresh <- run_session()
  fresh$env$last_result <- NULL
  expect_identical(.opnca_route_export_save(req(), resp(), save_body("x"), 4242L, fresh$env)$error$code, "NO_RESULT")
})

test_that("a changed input file or a replaced dataset is refused", {
  s <- run_session()
  cat("\n", file = s$csv, append = TRUE)
  out <- .opnca_route_export_save(req(), resp(), save_body(s$calc$config_id), 4242L, s$env)
  expect_identical(out$error$code, "INPUT_CHANGED")

  other <- run_session()
  .opnca_route_datasets_demo_load(req(), resp(), "theoph_sample.csv", 4242L, other$env)
  out <- .opnca_route_export_save(req(), resp(), save_body(other$calc$config_id), 4242L, other$env)
  expect_identical(out$error$code, "NOT_FILE_DATASET")
})

test_that("oversized, mislabelled and active-content figures are rejected", {
  s <- run_session()
  bad <- function(...) {
    response <- resp()
    out <- .opnca_route_export_save(req(), response, c(list(config_id = s$calc$config_id), list(...)), 4242L, s$env)
    expect_identical(response$status, 400L)
    expect_identical(out$error$code, "INVALID_FIGURE")
    out$error$message
  }
  expect_match(bad(figure_names = list("a"), figure_formats = list("png"), figure_data = list(SVG_TINY)), "not a PNG")
  expect_match(bad(figure_names = list("a"), figure_formats = list("svg"), figure_data = list(PNG_1PX)), "not an SVG")
  scripted <- jsonlite::base64_enc(charToRaw('<svg xmlns="http://www.w3.org/2000/svg"><script>alert(1)</script></svg>'))
  expect_match(bad(figure_names = list("a"), figure_formats = list("svg"), figure_data = list(scripted)), "active content")
  big <- jsonlite::base64_enc(c(as.raw(c(0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a)), raw(.opnca_app_export_figure_max_bytes())))
  expect_match(bad(figure_names = list("a"), figure_formats = list("png"), figure_data = list(big)), "size limit")
  expect_match(bad(figure_names = list("../x"), figure_formats = list("png"), figure_data = list(PNG_1PX)), "Invalid figure name")
  expect_match(bad(figure_names = list("a"), figure_formats = list("gif"), figure_data = list(PNG_1PX)), "png or svg")
  expect_match(bad(figure_names = list("a", "a"), figure_formats = list("png", "png"), figure_data = list(PNG_1PX, PNG_1PX)), "unique")
  expect_match(bad(figure_names = as.list(letters[1:9]), figure_formats = as.list(rep("png", 9)), figure_data = as.list(rep(PNG_1PX, 9))), "At most")
  expect_false(file.exists(file.path(s$run, "COMPLETE")))
})

test_that("an interrupted save leaves no results/ and no COMPLETE marker", {
  root <- tempfile("opnca-commit-")
  dir.create(root)
  files <- list("analysis.R" = charToRaw("1\n"), "analysis-record.json" = charToRaw("{}\n"),
                "results/opnca-parameters-wide.csv" = charToRaw("a\n1\n"))
  expect_error(
    .opnca_app_commit_run(root, files, before_commit = function(staging) stop("simulated crash")),
    "simulated crash"
  )
  expect_false(dir.exists(file.path(root, "results")))
  expect_false(file.exists(file.path(root, "COMPLETE")))
  expect_length(list.files(root, all.files = TRUE, no.. = TRUE), 0L)

  # A save that was killed leaves its staging folder behind; the next save
  # removes it and is not confused by it.
  dir.create(file.path(root, ".staging-deadbeef", "results"), recursive = TRUE)
  .opnca_app_commit_run(root, files)
  expect_true(file.exists(file.path(root, "COMPLETE")))
  expect_false(dir.exists(file.path(root, ".staging-deadbeef")))
})

test_that("a symbolic link where the export writes is refused", {
  skip_on_os("windows")
  root <- tempfile("opnca-link-")
  elsewhere <- tempfile("opnca-elsewhere-")
  dir.create(root)
  dir.create(elsewhere)
  file.symlink(elsewhere, file.path(root, "results"))
  err <- tryCatch(.opnca_app_commit_run(root, list("analysis.R" = charToRaw("1\n"))), error = function(e) e)
  expect_s3_class(err, "opnca_export_error")
  expect_identical(err$code, "UNSAFE_PATH")
  expect_length(list.files(elsewhere), 0L)
})

test_that("the save route exists only when the session has an output directory", {
  with_dir <- .opnca_serve_prepare(run_session()$csv, port = 4242L, output_dir = tempdir())
  without <- .opnca_serve_prepare(run_session()$csv, port = 4242L)
  meta_with <- .opnca_route_meta(req(), with_dir$port, with_dir$dataset_env)$data$config
  meta_without <- .opnca_route_meta(req(), without$port, without$dataset_env)$data$config
  expect_true(meta_with$export_enabled)
  expect_false(meta_without$export_enabled)
})

test_that("the meta config tells the page whether a saved run may be replaced (#41)", {
  csv <- run_session()$csv
  meta <- function(...) {
    s <- .opnca_serve_prepare(csv, port = 4242L, output_dir = tempdir(), ...)
    .opnca_route_meta(req(), s$port, s$dataset_env)$data$config
  }
  expect_true(meta()$allow_overwrite)
  expect_false(meta(allow_overwrite = FALSE)$allow_overwrite)
  expect_true(.opnca_app_public_config(list())$allow_overwrite)
})

test_that("the generated opnca() call states only what differs from the defaults", {
  call <- .opnca_app_render_call(list(
    id = "USUBJID", time = "ACTUAL_TIME", concentration = "CONC", dose = "", route = "ROUTE",
    metrics = list("cmax"), engine = "tensor", blq_method = "conventional", tau = "",
    terminal = list(min_points = 3L, adjusted_r2_tolerance = 1e-4, exclude_tmax = FALSE,
                    require_positive_lambda = TRUE, compatibility = "pknca")
  ))
  expect_identical(call, c(
    "fit <- opnca(", "  df,", '  id = "USUBJID",', '  time = "ACTUAL_TIME",', '  concentration = "CONC",',
    '  route = "ROUTE",', '  metrics = c("cmax")', ")"
  ))
  full <- paste(.opnca_app_render_call(list(
    id = "A", time = "T", concentration = "C", route = "R", lloq = "LLOQ", blq = "BLQ", tau = "12",
    metrics = list("cmax"), engine = "reference", blq_method = "censored_lognormal",
    blq_terminal = "zero", terminal = list(min_points = 4L, exclude_tmax = TRUE, min_adjusted_r2 = 0.9)
  )), collapse = "\n")
  for (part in c('lloq = "LLOQ"', 'blq = "BLQ"', "tau = 12", 'blq_predose = "zero"', 'blq_terminal = "zero"',
                 'engine = "reference"', 'model = blq_model("censored_lognormal")',
                 "terminal = terminal_rules(min_points = 4L, exclude_tmax = TRUE, min_adjusted_r2 = 0.9)")) {
    expect_true(grepl(part, full, fixed = TRUE), info = part)
  }
  expect_true(grepl('tau = "TAU"', paste(.opnca_app_render_call(list(tau_column = "TAU", metrics = list("cmax"))), collapse = ""), fixed = TRUE))
})

# --- Grouping views (opnca-r#37) ---------------------------------------------

run_views_session <- function() {
  run <- tempfile("opnca-run-")
  dir.create(file.path(run, "input"), recursive = TRUE)
  csv <- file.path(run, "input", "analysis.csv")
  file.copy(system.file("extdata", "grouped_sample.csv", package = "opnca"), csv)
  s <- .opnca_serve_prepare(csv, port = 4242L, output_dir = run)
  view <- function(kind, columns = character(0), label, id) list(id = id, label = label, kind = kind, columns = as.list(columns))
  body <- list(
    id = "USUBJID", time = "ACTUAL_TIME", concentration = "CONC", dose = "DOSE", route = "ROUTE",
    grouping = list(
      schema_version = 1L, columns = list("ARM"), default_view = "dose",
      views = list(
        view("none", label = "None", id = "none"),
        view("dose", "DOSE", "Dose", "dose"),
        view("column", "ARM", "ARM", "col:ARM"),
        view("combination", c("ARM", "DOSE"), "ARM x DOSE", "combo:ARM+DOSE")
      )
    ),
    metrics = list("cmax", "auclast")
  )
  calc <- .opnca_route_analysis_calculate(req(), resp(), body, 4242L, s$dataset_env)
  list(run = run, env = s$dataset_env, calc = calc$data)
}

test_that("a save writes one summary per declared view, the selected one as opnca-summary.csv", {
  s <- run_views_session()
  out <- .opnca_route_export_save(req(), resp(), save_body(s$calc$config_id, grouping_view = "combo:ARM+DOSE"), 4242L, s$env)
  expect_true(out$ok)
  files <- list.files(file.path(s$run, "results"))
  expect_true(all(c(
    "opnca-summary.csv", "opnca-summary-by-all-profiles.csv", "opnca-summary-by-dose.csv",
    "opnca-summary-by-arm.csv", "opnca-summary-by-arm-by-dose.csv"
  ) %in% files))
  selected <- utils::read.csv(file.path(s$run, "results", "opnca-summary.csv"), check.names = FALSE)
  expect_identical(unique(selected$grouping), "ARM x DOSE")
  expect_identical(names(selected)[1:3], c("grouping", "ARM", "DOSE"))
  by_dose <- utils::read.csv(file.path(s$run, "results", "opnca-summary-by-dose.csv"), check.names = FALSE)
  expect_identical(unique(by_dose$grouping), "Dose")
  expect_false("ARM" %in% names(by_dose))

  # The long/wide tables keep every available group label, whichever view is selected.
  long <- utils::read.csv(file.path(s$run, "results", "opnca-parameters-long.csv"), check.names = FALSE)
  expect_identical(names(long)[1:3], c("profile_id", "DOSE", "ARM"))

  rec <- jsonlite::fromJSON(file.path(s$run, "analysis-record.json"), simplifyVector = FALSE)
  expect_identical(unlist(rec$mapping$group_by), c("DOSE", "ARM"))
  g <- rec$grouping
  expect_identical(g$schema_version, 1L)
  expect_identical(unlist(g$available_columns), "ARM")
  expect_identical(unlist(g$union), c("DOSE", "ARM"))
  expect_identical(g$default_view, "dose")
  expect_identical(g$selected_view, "combo:ARM+DOSE")
  expect_identical(vapply(g$combinations, function(v) v$label, ""), "ARM x DOSE")
  expect_identical(
    vapply(g$views, function(v) v$file %||% "", "")[vapply(g$views, function(v) v$id, "") == "dose"],
    "results/opnca-summary-by-dose.csv"
  )
  expect_identical(rec$results$n_groups, 6L)
})

test_that("an unknown or disabled grouping_view falls back to the default", {
  s <- run_views_session()
  .opnca_route_export_save(req(), resp(), save_body(s$calc$config_id, grouping_view = "nope"), 4242L, s$env)
  selected <- utils::read.csv(file.path(s$run, "results", "opnca-summary.csv"), check.names = FALSE)
  expect_identical(unique(selected$grouping), "Dose")
})

test_that("analysis.R replays the same per-view summaries from one opnca() call", {
  skip_on_cran()
  s <- run_views_session()
  .opnca_route_export_save(req(), resp(), save_body(s$calc$config_id, grouping_view = "col:ARM"), 4242L, s$env)
  script <- readLines(file.path(s$run, "analysis.R"))
  expect_equal(sum(grepl("opnca(", script, fixed = TRUE)), 1L)
  expect_true(any(grepl('group_by = c("DOSE", "ARM")', script, fixed = TRUE)))
  ran <- withr::with_dir(s$run, system2(file.path(R.home("bin"), "Rscript"), c("--vanilla", "analysis.R"), stdout = TRUE, stderr = TRUE))
  expect_null(attr(ran, "status"), info = paste(ran, collapse = "\n"))
  for (f in list.files(file.path(s$run, "results"), pattern = "^opnca-summary.*csv$")) {
    saved <- utils::read.csv(file.path(s$run, "results", f), check.names = FALSE)
    replay <- utils::read.csv(file.path(s$run, "replay", f), check.names = FALSE)
    expect_equal(replay, saved, tolerance = 1e-10, info = f)
  }
})
