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
  # a formatted flextable beside each CSV table when flextable is installed (opnca-r#54)
  if (requireNamespace("flextable", quietly = TRUE)) {
    expected <- c(expected, paste0("results/tables/", c("opnca-parameters-wide", "opnca-parameters-long", "opnca-summary"), ".rds"))
  }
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

test_that("a saved analysis.R states research use only in its header, and the line changes no result (#53)", {
  skip_on_cran()
  s <- run_session()
  .opnca_route_export_save(req(), resp(), save_body(s$calc$config_id), 4242L, s$env)
  script <- readLines(file.path(s$run, "analysis.R"))
  notice <- .opnca_app_research_notice()
  expect_match(notice, "^# Research use only\\.")
  # in the leading comment block, after the version line
  header <- script[seq_len(which(script == "")[1L] - 1L)]
  expect_true(notice %in% header)
  expect_true(startsWith(header[2L], "# opnca "))
  expect_identical(which(header == notice), 3L)

  # The browser-built script (a session without a run folder) carries the identical line.
  js <- paste(readLines(system.file("www", "export-view.js", package = "opnca")), collapse = "\n")
  expect_true(grepl(notice, js, fixed = TRUE))

  # A script saved before the notice existed is the same code without that one comment:
  # both replay to the same tables.
  old <- tempfile("opnca-old-run-")
  dir.create(old)
  file.copy(list.files(s$run, full.names = TRUE), old, recursive = TRUE)
  writeLines(script[script != notice], file.path(old, "analysis.R"))
  rscript <- file.path(R.home("bin"), "Rscript")
  for (dir in c(s$run, old)) {
    ran <- withr::with_dir(dir, system2(rscript, c("--vanilla", "analysis.R"), stdout = TRUE, stderr = TRUE))
    expect_null(attr(ran, "status"), info = paste(ran, collapse = "\n"))
  }
  for (f in list.files(file.path(s$run, "replay"))) {
    expect_equal(
      utils::read.csv(file.path(old, "replay", f), check.names = FALSE),
      utils::read.csv(file.path(s$run, "replay", f), check.names = FALSE),
      info = f
    )
  }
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
  # not "already saved": nothing was saved. Its own code says how to recover (#46)
  expect_identical(out$error$code, "INCOMPLETE_SAVE")
  expect_match(out$error$message, "results")
  expect_match(out$error$message, "remove")
  expect_false(file.exists(file.path(s$run, "COMPLETE")))
})

test_that("a crashed save is INCOMPLETE_SAVE, and replacing it works only where replacing is allowed (#46)", {
  s <- run_session()
  dir.create(file.path(s$run, "results"))
  writeLines("half a result", file.path(s$run, "results", "opnca-summary.csv"))
  response <- resp()
  out <- .opnca_route_export_save(req(), response, save_body(s$calc$config_id), 4242L, s$env)
  expect_identical(response$status, 409L)
  expect_identical(out$error$code, "INCOMPLETE_SAVE")
  expect_match(out$error$message, "Choose to replace")
  expect_identical(readLines(file.path(s$run, "results", "opnca-summary.csv")), "half a result")
  expect_false(file.exists(file.path(s$run, "COMPLETE")))

  replaced <- .opnca_route_export_save(req(), resp(), save_body(s$calc$config_id, overwrite = TRUE), 4242L, s$env)
  expect_true(replaced$ok)
  expect_true(file.exists(file.path(s$run, "COMPLETE")))
})

test_that("any existing export file counts as occupied: a stray analysis.R is not replaced (#46)", {
  for (stray in c("analysis.R", "analysis-record.json", "artifacts.json")) {
    s <- run_session(allow_overwrite = FALSE)
    writeLines("mine", file.path(s$run, stray))
    response <- resp()
    out <- .opnca_route_export_save(req(), response, save_body(s$calc$config_id), 4242L, s$env)
    expect_identical(response$status, 409L, info = stray)
    expect_identical(out$error$code, "INCOMPLETE_SAVE", info = stray)
    expect_match(out$error$message, stray, fixed = TRUE)
    expect_identical(readLines(file.path(s$run, stray)), "mine", info = stray)
    expect_false(dir.exists(file.path(s$run, "results")), info = stray)
    expect_false(file.exists(file.path(s$run, "COMPLETE")), info = stray)
  }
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
  expect_match(bad(figure_names = as.list(sprintf("f%02d", 1:33)), figure_formats = as.list(rep("png", 33)), figure_data = as.list(rep(PNG_1PX, 33))), "At most")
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
  Sys.setFileTime(file.path(root, ".staging-deadbeef"), Sys.time() - 2 * .opnca_app_export_stale_secs)
  .opnca_app_commit_run(root, files)
  expect_true(file.exists(file.path(root, "COMPLETE")))
  expect_false(dir.exists(file.path(root, ".staging-deadbeef")))
})

test_that("a save sweeps its own and old staging folders, never another live save's (#46)", {
  root <- tempfile("opnca-sweep-")
  dir.create(root)
  files <- list("analysis.R" = charToRaw("1\n"), "analysis-record.json" = charToRaw("{}\n"),
                "results/a.csv" = charToRaw("a\n1\n"))
  mine <- file.path(root, paste0(".staging-", Sys.getpid(), "-0000"))
  other_fresh <- file.path(root, ".staging-1-aaaa")
  other_old <- file.path(root, ".staging-2-bbbb")
  for (d in c(mine, other_fresh, other_old)) dir.create(file.path(d, "results"), recursive = TRUE)
  Sys.setFileTime(other_old, Sys.time() - 2 * .opnca_app_export_stale_secs)

  .opnca_app_commit_run(root, files)
  expect_false(dir.exists(mine))
  expect_false(dir.exists(other_old))
  # another process's recent staging folder may be a save in progress
  expect_true(dir.exists(other_fresh))
  expect_true(file.exists(file.path(root, "COMPLETE")))
})

# Is `artifacts.json` the one `COMPLETE` vouches for? The state two interleaved
# saves used to leave wrong: COMPLETE present, but a mix of two saves' files.
run_folder_is_consistent <- function(root) {
  marker <- jsonlite::fromJSON(file.path(root, "COMPLETE"))
  index <- jsonlite::fromJSON(file.path(root, "artifacts.json"))
  files_ok <- vapply(seq_len(nrow(index$artifacts)), function(i) {
    path <- file.path(root, index$artifacts$path[[i]])
    file.exists(path) && identical(.opnca_app_sha256_file(path), index$artifacts$sha256[[i]])
  }, logical(1))
  identical(marker$artifacts_sha256, .opnca_app_sha256_file(file.path(root, "artifacts.json"))) && all(files_ok)
}

test_that("a second save during a save gets SAVE_IN_PROGRESS and the folder stays consistent (#46)", {
  root <- tempfile("opnca-lock-")
  dir.create(root)
  files_a <- list("analysis.R" = charToRaw("# a\n"), "analysis-record.json" = charToRaw("{}\n"),
                  "results/a.csv" = charToRaw("a\n1\n"))
  files_b <- list("analysis.R" = charToRaw("# b\n"), "analysis-record.json" = charToRaw("{}\n"),
                  "results/b.csv" = charToRaw("b\n2\n"))
  inner <- NULL
  # B arrives while A is between "checked" and "renamed": the interleaving that
  # left COMPLETE beside a mix of both saves' files.
  .opnca_app_commit_run(root, files_a, before_commit = function(staging) {
    inner <<- tryCatch(.opnca_app_commit_run(root, files_b), error = function(e) e)
  })
  expect_s3_class(inner, "opnca_export_error")
  expect_identical(inner$code, "SAVE_IN_PROGRESS")
  expect_identical(inner$status, 409L)
  expect_true(run_folder_is_consistent(root))
  expect_true(file.exists(file.path(root, "results", "a.csv")))
  expect_false(file.exists(file.path(root, "results", "b.csv")))
  expect_identical(readLines(file.path(root, "analysis.R")), "# a")
  # nothing is left behind: not the lock, not a staging folder
  expect_length(list.files(root, all.files = TRUE, no.. = TRUE, pattern = "^\\."), 0L)
})

test_that("the lock is released after a failed save, so the next one can run (#46)", {
  root <- tempfile("opnca-lock-")
  dir.create(root)
  files <- list("analysis.R" = charToRaw("1\n"), "analysis-record.json" = charToRaw("{}\n"),
                "results/a.csv" = charToRaw("a\n1\n"))
  expect_error(.opnca_app_commit_run(root, files, before_commit = function(staging) stop("boom")), "boom")
  expect_false(dir.exists(.opnca_app_export_lock_path(root)))
  expect_silent(.opnca_app_commit_run(root, files))
})

test_that("a lock left by a killed save is taken over once it is old, never while it is fresh (#46)", {
  root <- tempfile("opnca-lock-")
  dir.create(root)
  files <- list("analysis.R" = charToRaw("1\n"), "analysis-record.json" = charToRaw("{}\n"),
                "results/a.csv" = charToRaw("a\n1\n"))
  lock <- .opnca_app_export_lock_path(root)
  dir.create(lock)
  writeLines("99999", file.path(lock, "owner"))

  err <- tryCatch(.opnca_app_commit_run(root, files), error = function(e) e)
  expect_identical(err$code, "SAVE_IN_PROGRESS")
  expect_false(file.exists(file.path(root, "COMPLETE")))
  expect_true(dir.exists(lock))

  Sys.setFileTime(lock, Sys.time() - 2 * .opnca_app_export_stale_secs)
  .opnca_app_commit_run(root, files)
  expect_true(run_folder_is_consistent(root))
  expect_false(dir.exists(lock))
  expect_length(list.files(root, all.files = TRUE, no.. = TRUE, pattern = "stale"), 0L)
})

test_that("a symbolic link as the lock is refused rather than followed (#46)", {
  skip_on_os("windows")
  root <- tempfile("opnca-lock-")
  elsewhere <- tempfile("opnca-elsewhere-")
  dir.create(root)
  dir.create(elsewhere)
  file.symlink(elsewhere, .opnca_app_export_lock_path(root))
  err <- tryCatch(.opnca_app_commit_run(root, list("analysis.R" = charToRaw("1\n"))), error = function(e) e)
  expect_identical(err$code, "UNSAFE_PATH")
  expect_length(list.files(elsewhere, all.files = TRUE, no.. = TRUE), 0L)
})

# Two real processes, as two opnca_serve() sessions pointed at one --output-dir
# are. The children run the installed package, so this needs the build under test
# to be installed; it is skipped when the installed one predates the lock.
test_that("two processes saving into one folder at once: one saves, the other is refused (#46)", {
  skip_on_cran()
  skip_if_not_installed("processx")
  probe <- processx::run(file.path(R.home("bin"), "Rscript"), c("--vanilla", "-e",
    "cat(exists('.opnca_app_export_acquire_lock', envir = asNamespace('opnca')))"), error_on_status = FALSE)
  skip_if_not(identical(trimws(probe$stdout), "TRUE"), "the installed opnca has no save lock yet")

  root <- tempfile("opnca-race-")
  dir.create(root)
  child_code <- sprintf(paste(
    "root <- %s",
    "bytes <- function(x) charToRaw(x)",
    "who <- commandArgs(TRUE)[1]",
    "files <- list('analysis.R' = bytes(paste0('# ', who, '\\n')),",
    "              'analysis-record.json' = bytes('{}\\n'),",
    "              'results/out.csv' = bytes(paste0('who\\n', who, '\\n')))",
    "res <- tryCatch({",
    "  opnca:::.opnca_app_commit_run(root, files, before_commit = function(s) Sys.sleep(2))",
    "  'OK'",
    "}, opnca_export_error = function(e) e$code, error = function(e) paste('ERROR', conditionMessage(e)))",
    "cat(res)",
    sep = "\n"), deparse(root))
  script <- tempfile(fileext = ".R")
  writeLines(child_code, script)
  procs <- lapply(c("A", "B"), function(who) {
    processx::process$new(file.path(R.home("bin"), "Rscript"), c("--vanilla", script, who),
                          stdout = "|", stderr = "|", cleanup = TRUE)
  })
  withr::defer(for (p in procs) if (p$is_alive()) p$kill())
  for (p in procs) p$wait(60000)
  out <- vapply(procs, function(p) trimws(p$read_all_output()), "")

  expect_identical(sum(out == "OK"), 1L, info = paste(out, collapse = " / "))
  expect_true(all(out[out != "OK"] %in% c("SAVE_IN_PROGRESS", "ALREADY_SAVED")), info = paste(out, collapse = " / "))
  expect_true(run_folder_is_consistent(root))
  winner <- c("A", "B")[out == "OK"]
  expect_identical(readLines(file.path(root, "analysis.R")), paste("#", winner))
  expect_identical(readLines(file.path(root, "results", "out.csv")), c("who", winner))
  expect_length(list.files(root, all.files = TRUE, no.. = TRUE, pattern = "^\\."), 0L)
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

# Every opnca() argument that is neither the data nor a column role: what a run
# "used", and what a methods section is written from (opnca-r#46).
setting_names <- function() setdiff(names(formals(opnca)), c(
  "data", "id", "time", "nominal_time", "concentration", "dose", "route", "infusion_duration",
  "lloq", "blq", "missing", "excluded", "group_by"
))

test_that("analysis-record.json lists every option opnca() used, defaults included (#46)", {
  s <- run_session()
  expect_true(.opnca_route_export_save(req(), resp(), save_body(s$calc$config_id), 4242L, s$env)$ok)
  rec <- jsonlite::fromJSON(file.path(s$run, "analysis-record.json"), simplifyVector = FALSE)
  eff <- rec$effective_settings
  expect_false(is.null(eff))
  # none of opnca()'s arguments is missing, so a new one fails here until it is recorded
  expect_identical(setdiff(setting_names(), names(eff)), character())
  expect_false("data" %in% names(eff))
  # the ones the issue found missing, at the values the run actually used
  expect_identical(eff$integration, "linear-up-log-down")
  expect_identical(eff$missingness, "exclude-and-bridge")
  expect_identical(eff$iv_bolus_c0, "back-extrapolate")
  expect_identical(eff$aumc_linear_rule, "trapezoid-on-moment")
  expect_identical(eff$exposure_engine, "fused")
  expect_identical(eff$reference_terminal, "rolling")
  expect_identical(eff$imputation$method, "none")
  expect_identical(eff$model$method, "conventional")
  expect_identical(eff$terminal$min_points, 3L)
  expect_identical(eff$terminal$compatibility, "pknca")
  expect_identical(eff$blq_predose, "zero")
  # and it agrees with what the fit itself recorded
  held <- s$env$last_result$fit$call_args
  expect_identical(eff$metrics, as.list(held$metrics))
  # the short form is still there
  expect_identical(rec$settings$engine, "tensor")
})

test_that("analysis.R passes every option explicitly, and re-running that call gives the same arguments (#46)", {
  s <- run_session()
  expect_true(.opnca_route_export_save(req(), resp(), save_body(s$calc$config_id), 4242L, s$env)$ok)
  script <- readLines(file.path(s$run, "analysis.R"))
  text <- paste(script, collapse = "\n")
  for (name in setting_names()) {
    expect_true(grepl(paste0("\n  ", name, " = "), text, fixed = TRUE), info = name)
  }
  for (part in c('integration = "linear-up-log-down"', 'missingness = "exclude-and-bridge"',
                 'iv_bolus_c0 = "back-extrapolate"', 'aumc_linear_rule = "trapezoid-on-moment"',
                 'imputation = imputation_model(method = "none"', 'terminal = terminal_rules(min_points = 3L',
                 'compatibility = "pknca")', "chunk_size = NULL")) {
    expect_true(grepl(part, text, fixed = TRUE), info = part)
  }
  # run the script as saved, up to and including the opnca() call: the call as written
  # must rebuild the very arguments the run used
  start <- grep("^fit <- opnca\\(", script)
  stop_at <- start - 1L + which(script[start:length(script)] == ")")[1]
  rerun <- new.env()
  withr::with_dir(s$run, eval(parse(text = script[seq_len(stop_at)]), envir = rerun))
  used <- s$env$last_result$fit$call_args
  again <- rerun$fit$call_args
  for (name in setdiff(names(used), "data")) {
    expect_identical(again[[name]], used[[name]], info = name)
  }
})

test_that("the effective call renders values exactly: integers, doubles, NULL, vectors", {
  expect_identical(.opnca_app_r_value(3L), "3L")
  expect_identical(.opnca_app_r_value(0.0001), "1e-04")
  expect_identical(.opnca_app_r_value(512), "512")
  expect_identical(.opnca_app_r_value(20260824), "20260824")
  expect_identical(.opnca_app_r_value(NULL), "NULL")
  expect_identical(.opnca_app_r_value(FALSE), "FALSE")
  expect_identical(.opnca_app_r_value(c("a", "b")), 'c("a", "b")')
  expect_identical(.opnca_app_r_value('a"b'), '"a\\"b"')
  expect_identical(
    .opnca_app_r_constructor("terminal_rules", list(min_points = 4L, min_adjusted_r2 = NULL, exclude_tmax = TRUE)),
    "terminal_rules(min_points = 4L, min_adjusted_r2 = NULL, exclude_tmax = TRUE)"
  )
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

# A run whose input has a column of rows excluded before the session, named by the
# launcher's preset as the `excluded` role (opnca-r#49).
run_preset_exclusion_session <- function() {
  run <- tempfile("opnca-run-")
  dir.create(file.path(run, "input"), recursive = TRUE)
  csv <- file.path(run, "input", "analysis.csv")
  d <- utils::read.csv(system.file("extdata", "grouped_sample.csv", package = "opnca"))
  d$PRE_EXCL <- d$USUBJID == "S02" & d$ACTUAL_TIME == 24
  utils::write.csv(d, csv, row.names = FALSE)
  s <- .opnca_serve_prepare(csv, port = 4242L, output_dir = run,
    mapping = list(id = "USUBJID", time = "ACTUAL_TIME", concentration = "CONC", excluded = "PRE_EXCL"))
  env <- s$dataset_env
  ex <- .opnca_route_dataset_exclude(req(), resp(), list(
    id = "USUBJID", time = "ACTUAL_TIME", point_ids = "S01", point_times = 0.5, source = "manual",
    excluded = "PRE_EXCL"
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

test_that("a run keeps the preset's exclusions beside an in-app one, in the record and the replay (opnca-r#49)", {
  skip_on_cran()
  s <- run_preset_exclusion_session()
  expect_equal(sum(s$env$data$OPNCA_EXCLUDED), 2)
  saved <- .opnca_route_export_save(req(), resp(), save_body(s$calc$config_id), 4242L, s$env)
  expect_true(saved$ok)

  rec <- jsonlite::fromJSON(file.path(s$run, "analysis-record.json"), simplifyVector = FALSE)
  expect_identical(rec$mapping$excluded, "PRE_EXCL")
  expect_identical(rec$exclusions$mapped_column, "PRE_EXCL")
  expect_identical(rec$exclusions$count, 2L)
  expect_identical(unlist(rec$exclusions$by_source), c(manual = 1L, mapping = 1L))
  sources <- vapply(rec$exclusions$observations, function(o) o$source, "")
  expect_setequal(sources, c("manual", "mapping"))

  script <- readLines(file.path(s$run, "analysis.R"))
  expect_true(any(grepl('as.logical(df[["PRE_EXCL"]]) %in% TRUE', script, fixed = TRUE)))
  # Only the app's own exclusion is written out by subject and time.
  expect_true(any(grepl('id     = c("S01")', script, fixed = TRUE)))
  expect_false(any(grepl("S02", script, fixed = TRUE)))
  ran <- withr::with_dir(s$run, system2(file.path(R.home("bin"), "Rscript"), c("--vanilla", "analysis.R"), stdout = TRUE, stderr = TRUE))
  expect_null(attr(ran, "status"), info = paste(ran, collapse = "\n"))
  for (f in c("opnca-parameters-wide.csv", "opnca-parameters-long.csv", "opnca-summary.csv")) {
    expect_equal(
      utils::read.csv(file.path(s$run, "replay", f), check.names = FALSE),
      utils::read.csv(file.path(s$run, "results", f), check.names = FALSE),
      tolerance = 1e-10, info = f
    )
  }
  # The preset's exclusion really is in the result: S02's AUClast equals one computed without its 24 h sample.
  d <- utils::read.csv(s$csv)
  kept <- d[!(d$USUBJID == "S02" & d$ACTUAL_TIME == 24), ]
  ref <- as.data.frame(opnca(kept, id = "USUBJID", time = "ACTUAL_TIME", concentration = "CONC", dose = "DOSE",
                             route = "ROUTE", metrics = "auclast"))
  long <- utils::read.csv(file.path(s$run, "results", "opnca-parameters-long.csv"), check.names = FALSE)
  got <- long$value[long$profile_id == "S02" & long$metric == "auclast"]
  expect_equal(got, ref$value[ref$profile_id == "S02" & ref$metric == "auclast" & ref$estimand == "observed_only"], tolerance = 1e-8)
})

mean_save_body <- function(config_id, ...) {
  body <- save_body(config_id)
  body$figure_names <- list("mean-linear", "mean-log", "fig-results-fim-profile")
  body$figure_formats <- list("png", "svg", "png")
  body$figure_data <- list(PNG_1PX, SVG_TINY, PNG_1PX)
  extra <- list(...)
  for (k in names(extra)) body[[k]] <- extra[[k]]
  body
}

test_that("mean figures are refused until the time basis is chosen (opnca-r#50)", {
  s <- run_session()
  r <- resp()
  out <- .opnca_route_export_save(req(), r, mean_save_body(s$calc$config_id), 4242L, s$env)
  expect_false(out$ok)
  expect_identical(r$status, 400L)
  expect_identical(out$error$code, "MEAN_SETTINGS_REQUIRED")
  expect_false(file.exists(file.path(s$run, "COMPLETE")))
  r <- resp()
  out <- .opnca_route_export_save(req(), r, mean_save_body(s$calc$config_id, time_basis = "binned"), 4242L, s$env)
  expect_identical(out$error$code, "INVALID_MEAN_SETTINGS")
})

test_that("a run saves the mean table, states its choices and replays it, with more than eight figures (opnca-r#50)", {
  skip_on_cran()
  s <- run_session()
  names <- c("mean-linear", "mean-log", paste0("fig-extra-", 1:10))
  body <- mean_save_body(s$calc$config_id, time_basis = "actual", statistic = "geometric", error = "se",
                         figure_names = as.list(names), figure_formats = as.list(rep("png", length(names))),
                         figure_data = as.list(rep(PNG_1PX, length(names))))
  out <- .opnca_route_export_save(req(), resp(), body, 4242L, s$env)
  expect_true(out$ok, info = out$error$message)
  expect_true(file.exists(file.path(s$run, "results", "opnca-mean-profiles.csv")))
  expect_true(all(file.exists(file.path(s$run, "results", "figures", paste0(names, ".png")))))

  rec <- jsonlite::fromJSON(file.path(s$run, "analysis-record.json"), simplifyVector = FALSE)
  m <- rec$mean_profiles
  expect_identical(m$file, "results/opnca-mean-profiles.csv")
  expect_identical(c(m$time_basis, m$statistic, m$error_measure), c("actual", "geometric", "se"))
  expect_identical(m$time_column, "ACTUAL_TIME")
  expect_identical(m$estimand, "observed_only")
  expect_identical(m$blq_treatment$blq_postdose, "exclude")
  expect_match(m$error_definition, "geometric")
  artifacts <- jsonlite::fromJSON(file.path(s$run, "artifacts.json"), simplifyVector = FALSE)
  paths <- vapply(artifacts$artifacts %||% artifacts, function(a) a$path, "")
  expect_true("results/opnca-mean-profiles.csv" %in% paths)

  ran <- withr::with_dir(s$run, system2(file.path(R.home("bin"), "Rscript"), c("--vanilla", "analysis.R"), stdout = TRUE, stderr = TRUE))
  expect_null(attr(ran, "status"), info = paste(ran, collapse = "\n"))
  expect_equal(
    utils::read.csv(file.path(s$run, "replay", "opnca-mean-profiles.csv"), check.names = FALSE),
    utils::read.csv(file.path(s$run, "results", "opnca-mean-profiles.csv"), check.names = FALSE),
    tolerance = 1e-10
  )
})

test_that("without mean choices the save contract is unchanged: no mean table, file or record entry", {
  s <- run_session()
  out <- .opnca_route_export_save(req(), resp(), save_body(s$calc$config_id), 4242L, s$env)
  expect_true(out$ok)
  expect_false(file.exists(file.path(s$run, "results", "opnca-mean-profiles.csv")))
  rec <- jsonlite::fromJSON(file.path(s$run, "analysis-record.json"), simplifyVector = FALSE)
  expect_null(rec$mean_profiles)
})
