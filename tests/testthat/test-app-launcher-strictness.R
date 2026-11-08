# Launcher sessions that choose nothing for the user, continued (opnca-r#46):
# require_explicit_settings (the BLQ method as well as the rules), gating the
# outlier screening, guess_roles = FALSE, and numeric flag columns that are not 0/1.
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

strict_session <- function(...) {
  run <- tempfile("opnca-strict-")
  dir.create(file.path(run, "input"), recursive = TRUE)
  csv <- file.path(run, "input", "analysis.csv")
  utils::write.csv(fixture(), csv, row.names = FALSE)
  s <- .opnca_serve_prepare(csv, port = 4242L, output_dir = run, ...)
  list(run = run, csv = csv, env = s$dataset_env, session = s)
}

base_body <- list(
  id = "USUBJID", time = "ACTUAL_TIME", concentration = "CONC", dose = "DOSE", route = "ROUTE",
  metrics = list("cmax", "auclast")
)
all_rules <- list(blq_predose = "zero", blq_postdose = "exclude", blq_terminal = "exclude")
# require_explicit_settings also requires the unit labels to be named (opnca-r#56).
units_named <- list(units = list(concentration = "ng/mL", time = "h", dose = "mg"))

# ---- require_explicit_settings (item 3) ------------------------------------

test_that("require_explicit_settings is validated, shown to the page, and implies the BLQ rules", {
  d <- strict_session()
  expect_error(.opnca_serve_prepare(d$csv, require_explicit_settings = "yes"), "require_explicit_settings.*TRUE or FALSE")
  off <- .opnca_app_public_config(d$session$config)
  expect_false(off$require_explicit_settings)
  expect_false(off$require_blq_rules)

  on <- .opnca_app_public_config(strict_session(require_explicit_settings = TRUE)$session$config)
  expect_true(on$require_explicit_settings)
  expect_true(on$require_blq_rules)

  # require_blq_rules alone is exactly what it was: it does not require the method
  rules_only <- .opnca_app_public_config(strict_session(require_blq_rules = TRUE)$session$config)
  expect_true(rules_only$require_blq_rules)
  expect_false(rules_only$require_explicit_settings)
})

test_that("with require_explicit_settings, calculate and the terminal fit need blq_method as well (#46)", {
  s <- strict_session(require_explicit_settings = TRUE)
  for (call in list(.opnca_route_analysis_calculate, .opnca_route_analysis_terminal)) {
    for (body in list(
      c(base_body, all_rules, units_named),
      c(base_body, all_rules, units_named, list(blq_method = "")),
      c(base_body, all_rules, units_named, list(blq_method = "tobit")),
      c(base_body, all_rules, units_named, list(blq_method = c("conventional", "censored_lognormal")))
    )) {
      response <- resp_new()
      out <- call(req_ok(), response, body, 4242L, s$env)
      expect_identical(response$status, 400L)
      expect_identical(out$error$code, "SETTINGS_REQUIRED")
      expect_match(out$error$message, "Not set: blq_method\\.")
    }
  }
  # everything unset is named in one message
  response <- resp_new()
  out <- .opnca_route_analysis_calculate(req_ok(), response, base_body, 4242L, s$env)
  expect_identical(out$error$code, "SETTINGS_REQUIRED")
  expect_match(out$error$message, "blq_predose, blq_postdose, blq_terminal, blq_method, units")
  expect_null(s$env$last_result)

  for (method in c("conventional", "censored_lognormal")) {
    response <- resp_new()
    # the censored method needs the LLOQ and BLQ columns and a terminal metric
    body <- c(base_body, all_rules, units_named, list(blq_method = method, lloq = "LLOQ", blq = "BLQ"))
    body$metrics <- list("cmax", "lambda_z")
    done <- .opnca_route_analysis_calculate(req_ok(), response, body, 4242L, s$env)
    expect_true(done$ok, info = method)
    expect_null(response$status)
  }
  expect_true(.opnca_route_analysis_terminal(
    req_ok(), resp_new(), c(base_body, all_rules, units_named, list(blq_method = "conventional")), 4242L, s$env
  )$ok)
})

test_that("require_blq_rules alone still lets blq_method default, and keeps its own error code", {
  s <- strict_session(require_blq_rules = TRUE)
  expect_true(.opnca_route_analysis_calculate(req_ok(), resp_new(), c(base_body, all_rules), 4242L, s$env)$ok)
  response <- resp_new()
  out <- .opnca_route_analysis_calculate(req_ok(), response, base_body, 4242L, s$env)
  expect_identical(out$error$code, "BLQ_RULES_REQUIRED")
})

test_that("a preset blq_method satisfies the requirement and the saved record and script state it", {
  s <- strict_session(require_explicit_settings = TRUE, mapping = list(
    blq_method = "conventional", blq_predose = "zero", blq_postdose = "exclude", blq_terminal = "exclude"
  ))
  preset <- s$session$config$preset_mapping
  body <- c(base_body, units_named, preset[c("blq_method", "blq_predose", "blq_postdose", "blq_terminal")])
  out <- .opnca_route_analysis_calculate(req_ok(), resp_new(), body, 4242L, s$env)
  expect_true(out$ok)
  saved <- .opnca_route_export_save(
    req_ok(), resp_new(),
    list(config_id = out$data$config_id, figure_names = list(), figure_formats = list(), figure_data = list()),
    4242L, s$env
  )
  expect_true(saved$ok)
  rec <- jsonlite::fromJSON(file.path(s$run, "analysis-record.json"))
  expect_identical(rec$settings$blq_method, "conventional")
  script <- paste(readLines(file.path(s$run, "analysis.R")), collapse = "\n")
  # stated even though it is the default: nothing is left to a default
  expect_match(script, 'model = blq_model(method = "conventional"', fixed = TRUE)
})

# ---- outlier screening (item 7) ---------------------------------------------

test_that("the outlier screening needs the BLQ rules where the session requires them, and uses the ones sent (#46)", {
  s <- strict_session(require_blq_rules = TRUE)
  for (partial in list(list(), list(blq_predose = "zero"), c(all_rules[1:2], list(blq_terminal = "drop")))) {
    prep <- .opnca_prepare_outliers(c(base_body, partial), s$env)
    expect_true(isTRUE(prep$failed))
    expect_identical(prep$status, 400L)
    expect_identical(prep$envelope$error$code, "BLQ_RULES_REQUIRED")
  }
  response <- resp_new()
  out <- .opnca_route_analysis_outliers(req_ok(), response, base_body, 4242L, s$env)
  expect_identical(response$status, 400L)
  expect_false(out$ok)

  chosen <- list(blq_predose = "half-lloq", blq_postdose = "zero", blq_terminal = "lloq-over-sqrt2")
  prep <- .opnca_prepare_outliers(c(base_body, chosen), s$env)
  expect_false(isTRUE(prep$failed))
  expect_identical(prep$args$blq_predose, "half-lloq")
  expect_identical(prep$args$blq_postdose, "zero")
  expect_identical(prep$args$blq_terminal, "lloq-over-sqrt2")
  ran <- .opnca_route_analysis_outliers(req_ok(), resp_new(), c(base_body, all_rules), 4242L, s$env)
  expect_true(ran$ok)
})

test_that("with require_explicit_settings the screening still needs only the rules: it has no BLQ method", {
  s <- strict_session(require_explicit_settings = TRUE)
  prep <- .opnca_prepare_outliers(c(base_body, all_rules, units_named), s$env)
  expect_false(isTRUE(prep$failed))
  refused <- .opnca_prepare_outliers(base_body, s$env)
  expect_identical(refused$envelope$error$code, "SETTINGS_REQUIRED")
  expect_false(grepl("blq_method", refused$envelope$error$message))
})

test_that("the screening runs on screen_outliers()'s defaults in a session without the requirement", {
  s <- strict_session()
  prep <- .opnca_prepare_outliers(base_body, s$env)
  expect_false(isTRUE(prep$failed))
  defaults <- lapply(formals(screen_outliers)[c("blq_predose", "blq_postdose", "blq_terminal")], eval)
  expect_identical(prep$args[names(defaults)], defaults)
})

test_that("the analyses with no BLQ rule or method to choose are not gated (documented in ?opnca_serve)", {
  s <- strict_session(require_explicit_settings = TRUE)
  fim <- .opnca_prepare_fim(list(id = "USUBJID", time = "ACTUAL_TIME", concentration = "CONC", dose = "DOSE", route = "ROUTE"), s$env)
  expect_false(isTRUE(fim$failed))
  # none of these three takes a BLQ rule or method argument
  for (f in list(opnca_fim, opnca_morphometry, opnca_dose_proportionality)) {
    expect_false(any(c("blq_predose", "blq_postdose", "blq_terminal", "model", "blq_method") %in% names(formals(f))))
  }
})

# ---- numeric flags (item 5) --------------------------------------------------

qc_finding <- function(data, col, role = "blq") {
  args <- list(
    data = data, id = "USUBJID", time = "ACTUAL_TIME", concentration = "CONC", dose = "DOSE", route = "ROUTE",
    nominal_time = NULL, infusion_duration = NULL, lloq = NULL, blq = NULL, missing = NULL, excluded = NULL
  )
  args[[role]] <- col
  qc <- do.call(.opnca_app_qc, args)
  Filter(function(f) identical(f$code, paste0(role, "_not_logical")), qc$findings)
}

test_that("a numeric flag other than 0 or 1 is an error, because as.logical(2) is TRUE (#46)", {
  expect_true(as.logical(2))
  d <- fixture()
  d$BLQ <- as.integer(d$BLQ)
  expect_length(qc_finding(d, "BLQ"), 0L)
  d$BLQ[2] <- 2L
  finding <- qc_finding(d, "BLQ")
  expect_length(finding, 1L)
  expect_identical(finding[[1]]$severity, "error")
  expect_match(finding[[1]]$message, "'BLQ'", fixed = TRUE)
  expect_match(finding[[1]]$message, "e.g. '2'", fixed = TRUE)
  for (odd in list(-1, 0.5, 11)) {
    d$BLQ <- as.numeric(d$CONC < 3)
    d$BLQ[2] <- odd
    expect_length(qc_finding(d, "BLQ"), 1L)
  }
  d$MISSING <- as.numeric(d$CONC < 3)
  expect_length(qc_finding(d, "MISSING", role = "missing"), 0L)
  d$MISSING[3] <- 5
  expect_length(qc_finding(d, "MISSING", role = "missing"), 1L)
})

test_that("0/1 numbers and logicals still pass, as does the calculation", {
  d <- fixture()
  d$BLQ <- as.numeric(d$BLQ)
  expect_length(qc_finding(d, "BLQ"), 0L)
  d$BLQ <- d$CONC < 3
  expect_length(qc_finding(d, "BLQ"), 0L)
})

test_that("the calculate route refuses a numeric flag that is not 0/1 instead of reading it as TRUE", {
  s <- strict_session()
  d <- s$env$data
  d$BLQ <- as.integer(d$BLQ)
  d$BLQ[2] <- 2L
  .opnca_app_set_dataset(s$env, d, "odd flags", s$env$source)
  response <- resp_new()
  out <- .opnca_route_analysis_calculate(
    req_ok(), response, c(base_body, list(lloq = "LLOQ", blq = "BLQ")), 4242L, s$env
  )
  expect_identical(response$status, 422L)
  expect_false(out$ok)
  expect_match(out$error$message, "BLQ")
  expect_match(out$error$message, "not 0 or 1")
})

# ---- guess_roles (item 4) -----------------------------------------------------

test_that("guess_roles is validated and shown to the page; guessing is on by default", {
  d <- strict_session()
  expect_error(.opnca_serve_prepare(d$csv, guess_roles = NA), "guess_roles.*TRUE or FALSE")
  expect_true(.opnca_app_public_config(d$session$config)$guess_roles)
  off <- strict_session(guess_roles = FALSE)
  expect_false(.opnca_app_public_config(off$session$config)$guess_roles)
})

test_that("the page does not guess a role when the session turned guessing off", {
  js <- readLines(system.file("www", "data-view.js", package = "opnca"), warn = FALSE)
  # the guess branch is guarded by config.guess_roles, and the alternative leaves the role empty
  at <- grep("config.guess_roles === false", js, fixed = TRUE)
  expect_gt(length(at), 0L)
  expect_true(any(grepl('from[role] = "none"', js[at[1] + 0:5], fixed = TRUE)))
})
