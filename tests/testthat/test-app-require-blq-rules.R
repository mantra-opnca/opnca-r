# Launcher sessions that must not choose what changes the science (opnca-r#42):
# required BLQ rules, a preset blq_method, and flag columns that are never guessed
# or converted.
for (pkg in c("plumber2", "httpuv", "jsonlite", "reqres")) {
  skip_if_not_installed(pkg)
}

req_ok <- function() list(get_header = function(name) if (name == "Host") "127.0.0.1:4242" else NULL, query = list())
resp_new <- function() new.env(parent = emptyenv())

fixture <- function() {
  d <- utils::read.csv(system.file("extdata", "cohort_sample.csv", package = "opnca"), stringsAsFactors = FALSE)
  d$LLOQ <- 3
  d$BLQ <- d$CONC < 3
  d
}

# A run folder with the fixture as input, and an opnca_serve() session over it.
blq_session <- function(...) {
  run <- tempfile("opnca-blq-")
  dir.create(file.path(run, "input"), recursive = TRUE)
  csv <- file.path(run, "input", "analysis.csv")
  utils::write.csv(fixture(), csv, row.names = FALSE)
  s <- .opnca_serve_prepare(csv, port = 4242L, output_dir = run, ...)
  list(run = run, csv = csv, env = s$dataset_env, session = s)
}

body_without_rules <- list(
  id = "USUBJID", time = "ACTUAL_TIME", concentration = "CONC", dose = "DOSE", route = "ROUTE",
  metrics = list("cmax", "auclast")
)
all_rules <- list(blq_predose = "zero", blq_postdose = "exclude", blq_terminal = "exclude")

test_that("require_blq_rules is validated and shown to the page; the default is off", {
  d <- blq_session()
  expect_error(.opnca_serve_prepare(d$csv, require_blq_rules = NA), "require_blq_rules.*TRUE or FALSE")
  expect_false(.opnca_app_public_config(d$session$config)$require_blq_rules)
  on <- blq_session(require_blq_rules = TRUE)
  expect_true(.opnca_app_public_config(on$session$config)$require_blq_rules)
})

test_that("calculate and the terminal fit answer 400 BLQ_RULES_REQUIRED until all three rules are set", {
  s <- blq_session(require_blq_rules = TRUE)
  for (call in list(.opnca_route_analysis_calculate, .opnca_route_analysis_terminal)) {
    for (partial in list(
      list(),
      list(blq_predose = "zero"),
      list(blq_predose = "zero", blq_postdose = "exclude"),
      list(blq_predose = "zero", blq_postdose = "exclude", blq_terminal = ""),
      list(blq_predose = "zero", blq_postdose = "exclude", blq_terminal = "drop")
    )) {
      response <- resp_new()
      out <- call(req_ok(), response, c(body_without_rules, partial), 4242L, s$env)
      expect_identical(response$status, 400L)
      expect_identical(out$error$code, "BLQ_RULES_REQUIRED")
      expect_false(out$ok)
    }
  }
  # The message names what is missing.
  response <- resp_new()
  out <- .opnca_route_analysis_calculate(
    req_ok(), response, c(body_without_rules, list(blq_predose = "zero")), 4242L, s$env
  )
  expect_match(out$error$message, "blq_postdose, blq_terminal")
  expect_null(s$env$last_result)

  response <- resp_new()
  done <- .opnca_route_analysis_calculate(req_ok(), response, c(body_without_rules, all_rules), 4242L, s$env)
  expect_true(done$ok)
  expect_null(response$status)
  terminal <- .opnca_route_analysis_terminal(req_ok(), resp_new(), c(body_without_rules, all_rules), 4242L, s$env)
  expect_true(terminal$ok)
})

test_that("without the requirement a missing rule still means opnca()'s default", {
  s <- blq_session()
  response <- resp_new()
  out <- .opnca_route_analysis_calculate(req_ok(), response, body_without_rules, 4242L, s$env)
  expect_true(out$ok)
  expect_null(response$status)
  expect_true(.opnca_route_analysis_terminal(req_ok(), resp_new(), body_without_rules, 4242L, s$env)$ok)
})

test_that("preset rules run, the record holds them and the saved script states all three", {
  s <- blq_session(require_blq_rules = TRUE, mapping = list(
    blq_predose = "half-lloq", blq_postdose = "zero", blq_terminal = "lloq-over-sqrt2"
  ))
  preset <- s$session$config$preset_mapping
  body <- c(body_without_rules, preset[c("blq_predose", "blq_postdose", "blq_terminal")])
  out <- .opnca_route_analysis_calculate(req_ok(), resp_new(), body, 4242L, s$env)
  expect_true(out$ok)
  saved <- .opnca_route_export_save(
    req_ok(), resp_new(),
    list(config_id = out$data$config_id, figure_names = list(), figure_formats = list(), figure_data = list()),
    4242L, s$env
  )
  expect_true(saved$ok)
  rec <- jsonlite::fromJSON(file.path(s$run, "analysis-record.json"))
  expect_identical(rec$settings$blq_rules$blq_predose, "half-lloq")
  expect_identical(rec$settings$blq_rules$blq_postdose, "zero")
  expect_identical(rec$settings$blq_rules$blq_terminal, "lloq-over-sqrt2")
  script <- paste(readLines(file.path(s$run, "analysis.R")), collapse = "\n")
  # No BLQ or LLOQ column is mapped, yet all three rules are written.
  expect_match(script, 'blq_predose = "half-lloq"', fixed = TRUE)
  expect_match(script, 'blq_postdose = "zero"', fixed = TRUE)
  expect_match(script, 'blq_terminal = "lloq-over-sqrt2"', fixed = TRUE)
})

test_that("without the requirement the call states the rules only when BLQ data are mapped", {
  config <- c(body_without_rules, all_rules)
  expect_false(any(grepl("blq_predose", .opnca_app_render_call(config))))
  expect_true(any(grepl("blq_predose", .opnca_app_render_call(config, require_rules = TRUE))))
  expect_true(any(grepl("blq_predose", .opnca_app_render_call(c(config, list(blq = "BLQ"))))))
})

test_that("blq_method is a preset key: validated, in the meta, in the calculation and the record", {
  expect_error(blq_session(mapping = list(blq_method = "tobit")), "blq_method.*conventional.*censored_lognormal")
  expect_error(blq_session(mapping = list(blq_method = "censored")), "blq_method")
  expect_error(blq_session(mapping = list(blq_method = c("conventional", "censored_lognormal"))), "blq_method")

  s <- blq_session(mapping = list(blq_method = "censored_lognormal", lloq = "LLOQ", blq = "BLQ"))
  preset <- s$session$config$preset_mapping
  expect_identical(preset$blq_method, "censored_lognormal")
  meta <- .opnca_route_meta(req_ok(), s$session$port, s$env)$data$config
  expect_identical(meta$preset_mapping$blq_method, "censored_lognormal")

  body <- c(body_without_rules, list(blq_method = preset$blq_method, lloq = "LLOQ", blq = "BLQ"))
  body$metrics <- list("cmax", "auclast", "half_life")
  out <- .opnca_route_analysis_calculate(req_ok(), resp_new(), body, 4242L, s$env)
  expect_true(out$ok)
  direct <- as.data.frame(opnca(
    fixture(), lloq = "LLOQ", blq = "BLQ", metrics = c("cmax", "auclast", "half_life"),
    model = blq_model("censored_lognormal")
  ))
  # The calculation used the censored model: every estimate, including the
  # model-assisted ones, is what opnca() gives with that model.
  key <- function(df) {
    o <- df[order(df$profile_id, df$metric, df$estimand), ]
    paste(o$profile_id, o$metric, o$estimand, signif(o$value, 10))
  }
  expect_gt(length(unique(direct$estimand)), 1L)
  expect_identical(key(out$data$results), key(direct))

  saved <- .opnca_route_export_save(
    req_ok(), resp_new(),
    list(config_id = out$data$config_id, figure_names = list(), figure_formats = list(), figure_data = list()),
    4242L, s$env
  )
  expect_true(saved$ok)
  rec <- jsonlite::fromJSON(file.path(s$run, "analysis-record.json"))
  expect_identical(rec$settings$blq_method, "censored_lognormal")
  expect_match(paste(readLines(file.path(s$run, "analysis.R")), collapse = "\n"),
               'model = blq_model("censored_lognormal")', fixed = TRUE)
})

# ---- BLQ and missing flag columns -------------------------------------------

qc_finding <- function(d, col, role = "blq", code = paste0(role, "_not_logical")) {
  args <- list(d, "USUBJID", "ACTUAL_TIME", "CONC", "DOSE", "ROUTE")
  args[[role]] <- col
  qc <- do.call(.opnca_app_qc, args)
  hit <- Filter(function(f) identical(f$code, code), qc$findings)
  if (length(hit)) hit[[1]] else NULL
}

test_that("an ADaM 'Y'/'' flag is refused with a message that names the column and the fix", {
  d <- fixture()
  d$BLQFL <- ifelse(d$CONC < 3, "Y", "")
  finding <- qc_finding(d, "BLQFL")
  expect_false(is.null(finding))
  expect_identical(finding$severity, "error")
  expect_match(finding$message, "'BLQFL'", fixed = TRUE)
  expect_match(finding$message, "TRUE/FALSE (or 1/0)", fixed = TRUE)
  expect_match(finding$message, "e.g. 'Y'", fixed = TRUE)
  expect_match(finding$message, "blank", fixed = TRUE)
  expect_match(finding$message, 'df$BLQFL == "Y"', fixed = TRUE)
  expect_match(finding$message, "does not convert", fixed = TRUE)
  # It points at the profiles holding such rows.
  expect_gt(length(finding$profiles), 0L)
})

test_that("blank and missing flag values are refused too, as opnca() refuses them", {
  d <- fixture()
  d$BLQFL <- ifelse(d$CONC < 3, "TRUE", "")
  expect_false(is.null(qc_finding(d, "BLQFL")))
  d$BLQFL <- ifelse(d$CONC < 3, TRUE, NA)
  finding <- qc_finding(d, "BLQFL")
  expect_false(is.null(finding))
  expect_match(finding$message, "all blank or missing", fixed = TRUE)
  # The same for the missing flag.
  d$MISSFL <- ifelse(d$CONC < 3, "yes", "no")
  expect_false(is.null(qc_finding(d, "MISSFL", role = "missing")))
  # What opnca() itself does with such a column: it stops, so QC must too.
  d$BLQ <- d$CONC < 3
  d$BLQ[1] <- NA
  expect_error(opnca(d, lloq = "LLOQ", blq = "BLQ", metrics = "cmax"), "NA")
  expect_false(is.null(qc_finding(d, "BLQ")))
})

test_that("logical and 0/1 flag columns pass, as before", {
  d <- fixture()
  expect_null(qc_finding(d, "BLQ"))
  d$BLQ <- as.integer(d$BLQ)
  expect_null(qc_finding(d, "BLQ"))
  d$BLQ <- ifelse(d$BLQ == 1L, "TRUE", "FALSE")
  expect_null(qc_finding(d, "BLQ"))
})
