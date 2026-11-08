# The self-describing export manifest (opnca-r#54): artifacts.json schema_version 2,
# the export registry, dose proportionality in a saved run, flextable tables and replay.
for (pkg in c("plumber2", "httpuv", "jsonlite", "reqres")) {
  skip_if_not_installed(pkg)
}

req <- function(headers = list()) {
  headers <- utils::modifyList(list(Host = "127.0.0.1:4242"), headers)
  list(get_header = function(name) headers[[name]], query = list())
}
resp <- function() new.env(parent = emptyenv())

PNG_1PX <- "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg=="

# The grouped example with an exposure column, so one dataset serves a calculation and a
# dose-proportionality analysis (three dose levels, positive exposure on every row).
manifest_session <- function(...) {
  run <- tempfile("opnca-run-")
  dir.create(file.path(run, "input"), recursive = TRUE)
  csv <- file.path(run, "input", "analysis.csv")
  d <- utils::read.csv(system.file("extdata", "grouped_sample.csv", package = "opnca"), stringsAsFactors = FALSE)
  set.seed(1)
  d$METRIC_VALUE <- round(d$DOSE^0.9 * 10 * exp(stats::rnorm(nrow(d), sd = 0.05)), 3)
  utils::write.csv(d, csv, row.names = FALSE)
  s <- .opnca_serve_prepare(csv, port = 4242L, output_dir = run, context = list(analyte = "parent", run_id = "r-1"), ...)
  env <- s$dataset_env
  list(run = run, csv = csv, env = env)
}

calculate <- function(s) {
  body <- list(
    id = "USUBJID", time = "ACTUAL_TIME", concentration = "CONC", dose = "DOSE", route = "ROUTE",
    group_by = list("COHORT", "ARM"), metrics = list("cmax", "tmax", "auclast", "lambda_z", "half_life", "aucinf_obs")
  )
  out <- .opnca_route_analysis_calculate(req(), resp(), body, 4242L, s$env)
  stopifnot(isTRUE(out$ok))
  out$data
}

dose_prop <- function(s, ...) {
  body <- list(subject = "USUBJID", dose = "DOSE", metric_value = "METRIC_VALUE", ...)
  out <- .opnca_route_analysis_dose_proportionality(req(), resp(), body, 4242L, s$env)
  stopifnot(isTRUE(out$ok))
  out$data
}

save_run <- function(s, calc, names = c("profiles-linear", "boxplot-cmax"), ...) {
  body <- list(
    config_id = calc$config_id, figure_names = as.list(names), figure_formats = as.list(rep("png", length(names))),
    figure_data = as.list(rep(PNG_1PX, length(names)))
  )
  extra <- list(...)
  for (k in names(extra)) body[[k]] <- extra[[k]]
  out <- .opnca_route_export_save(req(), resp(), body, 4242L, s$env)
  expect_true(out$ok, info = out$error$message)
  out
}

read_manifest <- function(s) jsonlite::fromJSON(file.path(s$run, "artifacts.json"), simplifyVector = FALSE)
read_record <- function(s) jsonlite::fromJSON(file.path(s$run, "analysis-record.json"), simplifyVector = FALSE)
by_path <- function(manifest) stats::setNames(manifest$artifacts, vapply(manifest$artifacts, function(a) a$path, ""))

# Follow a JSON pointer ("/mean_profiles") into a parsed record.
resolve_pointer <- function(record, pointer) {
  node <- record
  for (key in strsplit(sub("^/", "", pointer), "/", fixed = TRUE)[[1L]]) {
    if (is.null(node[[key]])) return(NULL)
    node <- node[[key]]
  }
  node
}

replay_run <- function(s) {
  ran <- withr::with_dir(s$run, system2(file.path(R.home("bin"), "Rscript"), c("--vanilla", "analysis.R"), stdout = TRUE, stderr = TRUE))
  expect_null(attr(ran, "status"), info = paste(ran, collapse = "\n"))
}

csv_of <- function(path) utils::read.csv(path, check.names = FALSE, na.strings = "")

test_that("artifacts.json v2 validates against the shipped schema and describes every file (#54)", {
  skip_on_cran()
  skip_if_not_installed("jsonvalidate")
  skip_if_not_installed("V8")
  s <- manifest_session()
  calc <- calculate(s)
  save_run(s, calc, names = c("profiles-linear", "boxplot-cmax", "mean-linear", "fig-dose-power", "fig-something-new"),
           time_basis = "actual")
  schema <- system.file("schemas", "opnca-artifacts-v2.schema.json", package = "opnca")
  expect_true(nzchar(schema))
  text <- paste(readLines(file.path(s$run, "artifacts.json")), collapse = "\n")
  ok <- jsonvalidate::json_validate(text, schema, engine = "ajv", verbose = TRUE)
  expect_true(ok, info = paste(utils::capture.output(print(attr(ok, "errors"))), collapse = "\n"))

  m <- read_manifest(s)
  expect_identical(m$schema_version, 2L)
  expect_identical(m$opnca_version, as.character(utils::packageVersion("opnca")))
  expect_identical(m$record, "analysis-record.json")

  # every file of the run except the index and the marker is described
  files <- setdiff(list.files(s$run, recursive = TRUE), c("artifacts.json", "COMPLETE", "input/analysis.csv"))
  expect_setequal(vapply(m$artifacts, function(a) a$path, ""), files)

  # the version 1 fields are unchanged and still check out
  for (a in m$artifacts) {
    path <- file.path(s$run, a$path)
    expect_identical(a$bytes, as.integer(file.size(path)), info = a$path)
    expect_identical(a$sha256, .opnca_app_sha256_file(path), info = a$path)
    expect_true(nzchar(a$media_type), info = a$path)
  }

  # every settings pointer resolves in the record
  record <- read_record(s)
  for (a in m$artifacts) {
    if (!is.null(a$settings)) {
      expect_false(is.null(resolve_pointer(record, a$settings)), info = paste(a$path, a$settings))
    }
  }

  a <- by_path(m)
  expect_identical(a[["results/opnca-parameters-wide.csv"]]$kind, "table")
  expect_true(a[["results/opnca-parameters-wide.csv"]]$subject_level)
  expect_false(a[["results/opnca-summary.csv"]]$subject_level)
  expect_identical(a[["results/opnca-summary.csv"]]$analysis, "nca.summary")
  expect_identical(a[["analysis.R"]]$kind, "script")
  expect_identical(a[["analysis-record.json"]]$kind, "record")
  wide_cols <- a[["results/opnca-parameters-wide.csv"]]$columns
  expect_identical(wide_cols[[1L]]$name, "profile_id")
  cmax <- Filter(function(cl) grepl("^cmax", cl$name), wide_cols)[[1L]]
  expect_identical(cmax$unit, "ng/mL")
  expect_identical(cmax$label, "cmax")

  # figures: a readable title, the data table that holds their data, an honest replay reason
  box <- a[["results/figures/boxplot-cmax.png"]]
  expect_identical(c(box$kind, box$table, box$analysis), c("figure", "opnca-parameters-wide", "nca"))
  expect_true(box$subject_level)
  mean_fig <- a[["results/figures/mean-linear.png"]]
  expect_identical(mean_fig$table, "opnca-mean-profiles")
  expect_false(mean_fig$subject_level)
  expect_false(mean_fig$replay$reproduced)
  expect_match(mean_fig$replay$reason, "data table is replayed")
  # no dose-proportionality result was held, so its figure has no table to point to
  expect_null(a[["results/figures/fig-dose-power.png"]]$table)
  expect_identical(a[["results/figures/fig-dose-power.png"]]$title, "Dose proportionality: power model")
  unknown <- a[["results/figures/fig-something-new.png"]]
  expect_identical(unknown$title, "Something new")
  expect_true(unknown$subject_level) # unknown figures are treated as identifiable
  expect_null(unknown$table)
})

test_that("a replayed table says where its replay is, and analysis.R writes that file (#54)", {
  skip_on_cran()
  s <- manifest_session()
  calc <- calculate(s)
  save_run(s, calc, time_basis = "actual", names = c("mean-linear"))
  replay_run(s)
  m <- read_manifest(s)
  tables <- Filter(function(a) identical(a$kind, "table") && identical(a$format, "csv"), m$artifacts)
  expect_gte(length(tables), 4L)
  for (a in tables) {
    expect_true(a$replay$reproduced, info = a$path)
    expect_true(file.exists(file.path(s$run, a$replay$file)), info = a$replay$file)
    expect_equal(csv_of(file.path(s$run, a$replay$file)), csv_of(file.path(s$run, a$path)), tolerance = 1e-10, info = a$path)
  }
})

test_that("dose proportionality is saved with its settings, described, and replayed (#54)", {
  skip_on_cran()
  s <- manifest_session()
  dp <- dose_prop(s, alpha = 0.1)
  calc <- calculate(s)
  expect_true(is.list(s$env$last_dose_proportionality))
  out <- save_run(s, calc, names = c("fig-dose-power", "fig-dose-elasticity"))
  expect_length(out$data$notes, 0L)

  for (f in c("estimates", "cohorts", "elasticity-segments", "observations")) {
    expect_true(file.exists(file.path(s$run, "results", paste0("dose-proportionality-", f, ".csv"))), info = f)
  }
  est <- csv_of(file.path(s$run, "results", "dose-proportionality-estimates.csv"))
  direct <- opnca_dose_proportionality(s$env$data, subject = "USUBJID", dose = "DOSE", metric_value = "METRIC_VALUE", alpha = 0.1)
  expect_equal(est$value[est$estimate == "beta_slope"], direct$beta_slope, tolerance = 1e-10)
  expect_equal(est$value[est$estimate == "beta_slope"], dp$beta_slope, tolerance = 1e-10)
  expect_identical(est$text[est$estimate == "strict_classification"], direct$strict_classification)
  # an estimate that is not a number carries its reason, not a bare 0 or NaN
  expect_true(all(is.na(est$value[!is.na(est$note)])))

  rec <- read_record(s)
  expect_equal(rec$dose_proportionality$settings$alpha, 0.1)
  expect_identical(rec$dose_proportionality$settings$metric_value, "METRIC_VALUE")
  expect_identical(rec$dose_proportionality$n_observations, direct$n_observations)

  a <- by_path(read_manifest(s))
  e <- a[["results/dose-proportionality-estimates.csv"]]
  expect_identical(c(e$analysis, e$settings, e$subject_level), c("dose_proportionality", "/dose_proportionality", FALSE))
  expect_true(a[["results/dose-proportionality-observations.csv"]]$subject_level)
  power <- a[["results/figures/fig-dose-power.png"]]
  expect_identical(power$table, "dose-proportionality-observations")
  expect_identical(power$title, "Dose proportionality: power model")
  expect_identical(a[["results/figures/fig-dose-elasticity.png"]]$table, "dose-proportionality-elasticity-segments")

  replay_run(s)
  for (f in c("estimates", "cohorts", "elasticity-segments", "observations")) {
    name <- paste0("dose-proportionality-", f, ".csv")
    expect_true(a[[paste0("results/", name)]]$replay$reproduced, info = name)
    expect_equal(csv_of(file.path(s$run, "replay", name)), csv_of(file.path(s$run, "results", name)), tolerance = 1e-10, info = name)
  }
})

# The bioequivalence example as a saving session: one crossover table serves a calculation
# and a bioequivalence analysis.
be_manifest_session <- function() {
  run <- tempfile("opnca-run-")
  dir.create(file.path(run, "input"), recursive = TRUE)
  csv <- file.path(run, "input", "analysis.csv")
  file.copy(system.file("extdata", "be_2x2_sample.csv", package = "opnca"), csv)
  s <- .opnca_serve_prepare(csv, port = 4242L, output_dir = run, context = list(analyte = "parent", run_id = "r-1"))
  list(run = run, csv = csv, env = s$dataset_env)
}

test_that("a bioequivalence run is saved with its settings, described and shown as not replayed by analysis.R (#33)", {
  skip_on_cran()
  s <- be_manifest_session()
  body <- list(joint = TRUE, integration = "linear", alpha = 0.1)
  be <- .opnca_route_analysis_bioequivalence(req(), resp(), body, 4242L, s$env)
  expect_true(be$ok, info = be$error$message)
  calc <- .opnca_route_analysis_calculate(req(), resp(), list(
    id = "USUBJID", time = "ACTUAL_TIME", concentration = "CONC", dose = "DOSE", route = "ROUTE", metrics = list("cmax", "auclast")
  ), 4242L, s$env)$data
  out <- save_run(s, calc, names = c("fig-be-forest"))
  expect_length(out$data$notes, 0L)

  for (f in c("summary", "joint")) {
    expect_true(file.exists(file.path(s$run, "results", paste0("bioequivalence-", f, ".csv"))), info = f)
  }
  expect_false(file.exists(file.path(s$run, "results", "bioequivalence-bootstrap.csv")))
  summary <- csv_of(file.path(s$run, "results", "bioequivalence-summary.csv"))
  direct <- opnca_bioequivalence(s$env$data, joint = TRUE, integration = "linear", alpha = 0.1)
  expect_equal(summary$gmr, direct$summaries$gmr, tolerance = 1e-10)
  expect_equal(summary$ci_lower, direct$summaries$ci_lower, tolerance = 1e-10)

  rec <- read_record(s)
  expect_equal(rec$bioequivalence$settings$alpha, 0.1)
  expect_identical(rec$bioequivalence$settings$integration, "linear")
  expect_identical(rec$bioequivalence$design$name, "2x2")

  a <- by_path(read_manifest(s))
  e <- a[["results/bioequivalence-summary.csv"]]
  expect_identical(c(e$analysis, e$settings, e$subject_level), c("bioequivalence", "/bioequivalence", FALSE))
  expect_false(isTRUE(e$replay$reproduced))
  expect_true(nzchar(e$replay$reason))
  forest <- a[["results/figures/fig-be-forest.png"]]
  expect_identical(forest$title, "Bioequivalence: ratio and interval against the limits")
  expect_identical(forest$table, "bioequivalence-summary")
  replay_run(s)
})

test_that("a bioequivalence result from before the data changed is left out, with a note (#33)", {
  skip_on_cran()
  s <- be_manifest_session()
  expect_true(.opnca_route_analysis_bioequivalence(req(), resp(), list(), 4242L, s$env)$ok)
  ex <- .opnca_route_dataset_exclude(req(), resp(), list(
    id = "USUBJID", time = "ACTUAL_TIME", point_ids = "be-01", point_times = 4, source = "manual"
  ), 4242L, s$env)
  expect_true(ex$ok)
  calc <- .opnca_route_analysis_calculate(req(), resp(), list(
    id = "USUBJID", time = "ACTUAL_TIME", concentration = "CONC", dose = "DOSE", route = "ROUTE", metrics = list("cmax")
  ), 4242L, s$env)$data
  out <- save_run(s, calc)
  expect_match(out$data$notes[[1L]], "bioequivalence result is out of date")
  expect_false(any(grepl("bioequivalence", list.files(file.path(s$run, "results")))))
  expect_null(read_record(s)$bioequivalence)
})

test_that("a dose-proportionality result from before the data changed is left out, with a note (#54)", {
  skip_on_cran()
  s <- manifest_session()
  dose_prop(s)
  ex <- .opnca_route_dataset_exclude(req(), resp(), list(
    id = "USUBJID", time = "ACTUAL_TIME", point_ids = "S01", point_times = 0.5, source = "manual"
  ), 4242L, s$env)
  expect_true(ex$ok)
  calc <- calculate(s) # a fresh calculation on the changed data; dose proportionality was not re-run
  out <- save_run(s, calc)
  expect_length(out$data$notes, 1L)
  expect_match(out$data$notes[[1L]], "out of date")
  expect_false(any(grepl("dose-proportionality", list.files(file.path(s$run, "results")))))
  expect_null(read_record(s)$dose_proportionality)
  expect_false(any(grepl("dose_proportionality", vapply(read_manifest(s)$artifacts, function(a) a$analysis, ""))))
})

test_that("without a dose-proportionality run the save holds none (#54)", {
  skip_on_cran()
  s <- manifest_session()
  save_run(s, calculate(s))
  expect_false(any(grepl("dose-proportionality", list.files(file.path(s$run, "results")))))
  expect_null(s$env$last_dose_proportionality)
})

test_that("each table has a flextable that round-trips to its CSV, or the manifest says there is none (#54)", {
  skip_on_cran()
  skip_if_not_installed("flextable")
  s <- manifest_session()
  save_run(s, calculate(s), time_basis = "actual", names = "mean-linear")
  m <- read_manifest(s)
  expect_true(m$flextable$written)
  expect_null(m$flextable$reason)
  a <- by_path(m)
  csvs <- Filter(function(x) identical(x$format, "csv") && identical(x$kind, "table"), m$artifacts)
  for (t in csvs) {
    rds <- a[[paste0("results/tables/", t$id, ".rds")]]
    expect_false(is.null(rds), info = t$id)
    expect_identical(rds$derived_from, t$id)
    expect_identical(rds$format, "rds")
    expect_false(rds$replay$reproduced)
    ft <- readRDS(file.path(s$run, rds$path))
    expect_s3_class(ft, "flextable")
    body <- as.data.frame(ft$body$dataset)
    csv <- csv_of(file.path(s$run, t$path))
    expect_identical(names(body), names(csv), info = t$id)
    for (j in names(csv)) {
      # numbers equal to rounding, anything else as text (read.csv infers "1" as an integer)
      if (is.numeric(body[[j]]) && (is.numeric(csv[[j]]) || all(is.na(csv[[j]])))) {
        expect_equal(as.numeric(body[[j]]), as.numeric(csv[[j]]), tolerance = 1e-10, info = paste(t$id, j))
      } else {
        expect_identical(as.character(body[[j]]), as.character(csv[[j]]), info = paste(t$id, j))
      }
    }
  }
  # header labels carry the units (the label text is in the header content, not its dataset)
  ft <- readRDS(file.path(s$run, "results", "tables", "opnca-mean-profiles.rds"))
  cells <- ft$header$content$data
  header <- vapply(seq_len(ncol(cells)), function(j) paste(cells[1L, j][[1L]]$txt, collapse = ""), "")
  expect_true(any(grepl("\\(ng/mL\\)$", header)))
  expect_true(any(grepl("\\(h\\)$", header)))
})

test_that("without flextable only CSVs are written and the manifest says so (#54)", {
  skip_on_cran()
  testthat::local_mocked_bindings(.opnca_app_flextable_available = function() FALSE)
  s <- manifest_session()
  save_run(s, calculate(s))
  m <- read_manifest(s)
  expect_false(m$flextable$written)
  expect_match(m$flextable$reason, "not installed")
  expect_length(list.files(file.path(s$run, "results", "tables")), 0L)
  expect_false(any(vapply(m$artifacts, function(a) identical(a$format, "rds"), logical(1))))
})

test_that("a view needs only to register to be saved, described and replayed (#54)", {
  skip_on_cran()
  .opnca_app_register_export_view(
    "testview", order = 90,
    tables = function(ctx) {
      list(
        .opnca_app_export_table(
          "testview-numbers", "Test view numbers", data.frame(x = 1:3, y = c(0.5, 1.5, 2.5)), "testview", FALSE,
          list(lines = .opnca_app_replay_write_line("testview_numbers", "testview-numbers.csv")),
          settings = "/testview", column_units = c(y = "mg")
        ),
        .opnca_app_export_table(
          "testview-unreplayed", "Test view, not replayed", data.frame(z = "a"), "testview", TRUE,
          list(reason = "needs a model fit that analysis.R cannot repeat yet")
        )
      )
    },
    preamble = function(ctx) "testview_numbers <- data.frame(x = 1:3, y = c(0.5, 1.5, 2.5))",
    record = function(ctx) list(testview = list(note = "registered in a test"))
  )
  withr::defer(.opnca_app_unregister_export_view("testview"))
  s <- manifest_session()
  save_run(s, calculate(s))
  a <- by_path(read_manifest(s))
  one <- a[["results/testview-numbers.csv"]]
  expect_identical(c(one$kind, one$analysis, one$settings), c("table", "testview", "/testview"))
  expect_identical(one$columns[[2L]]$unit, "mg")
  expect_true(one$replay$reproduced)
  two <- a[["results/testview-unreplayed.csv"]]
  expect_false(two$replay$reproduced)
  expect_match(two$replay$reason, "cannot repeat")
  expect_true(two$subject_level)
  expect_identical(read_record(s)$testview$note, "registered in a test")

  script <- readLines(file.path(s$run, "analysis.R"))
  expect_true(any(grepl("results/testview-unreplayed.csv is not reproduced by this script", script, fixed = TRUE)))
  replay_run(s)
  expect_equal(csv_of(file.path(s$run, "replay", "testview-numbers.csv")), csv_of(file.path(s$run, "results", "testview-numbers.csv")))
  expect_false(file.exists(file.path(s$run, "replay", "testview-unreplayed.csv")))
})

test_that("a table without a replay line or a reason cannot be registered (#54)", {
  expect_error(
    .opnca_app_export_table("bad-table", "Bad", data.frame(x = 1), "x", FALSE, list()),
    "replayed by analysis.R or say why"
  )
})

test_that("a file nothing describes stops the commit and saves nothing (#54)", {
  root <- tempfile("opnca-run-")
  dir.create(root)
  files <- list("analysis.R" = charToRaw("1\n"), "results/mystery.csv" = charToRaw("a\n1\n"))
  err <- tryCatch(.opnca_app_commit_run(root, files, descriptors = list("analysis.R" = list())), error = function(e) e)
  expect_s3_class(err, "error")
  expect_match(conditionMessage(err), "results/mystery.csv")
  expect_length(list.files(root, all.files = TRUE, no.. = TRUE), 0L)
})

test_that("the server's figure catalog matches the one the page draws from (#54)", {
  js <- paste(readLines(system.file("www", "figure-export.js", package = "opnca")), collapse = "\n")
  hits <- regmatches(js, gregexec('\\{ id: "([^"]+)", label: "([^"]+)"', js))[[1L]]
  expect_gt(ncol(hits), 10L)
  ours <- .opnca_app_export_figure_catalog()
  expect_identical(vapply(ours, function(f) f$id, ""), unname(hits[2L, ]))
  expect_identical(vapply(ours, function(f) f$title, ""), unname(hits[3L, ]))
})
