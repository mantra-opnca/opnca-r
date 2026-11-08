# The app's bioequivalence view (opnca-r#33): the route runs opnca_bioequivalence() once and
# returns what it returns, marks the values the core does not compute as unavailable, refuses
# inputs the function would reject or analyse as something else, and reads the study layout
# of the loaded table for the design section.
be_data <- function() utils::read.csv(system.file("extdata", "be_2x2_sample.csv", package = "opnca"))
be_env <- function(data = be_data(), config = list()) {
  env <- new.env(parent = emptyenv())
  .opnca_app_set_dataset(env, data, "demo", .opnca_app_source_info("demo", "be_2x2_sample.csv"))
  env$config <- config
  env
}
be_req <- function() list(get_header = function(name) if (name == "Host") "127.0.0.1:4242" else NULL)
be_resp <- function() new.env(parent = emptyenv())
be_run <- function(body = list(), env = be_env()) {
  response <- be_resp()
  out <- .opnca_route_analysis_bioequivalence(be_req(), response, body, 4242L, env)
  list(out = out, status = response$status)
}
be_code <- function(body = list(), data = NULL, config = list()) {
  env <- if (is.null(data)) be_env(config = config) else be_env(data, config)
  res <- be_run(body, env)
  expect_identical(res$status, 400L)
  res$out$error$code
}

# A parallel-group table: the first period of each subject, which gives three subjects per
# treatment.
be_parallel <- function() {
  d <- be_data()
  d[d$PERIOD == 1, ]
}
# A four-period replicate: the two periods repeated, so the sequences are RTRT and TRTR.
be_replicate <- function() {
  d <- be_data()
  more <- d
  more$PERIOD <- more$PERIOD + 2L
  rbind(d, more)
}
# A three-sequence, three-period table (a partial replicate) with positive profiles that
# differ between subjects and treatments.
be_partial <- function() {
  base <- be_data()
  base <- base[base$USUBJID == "be-01" & base$PERIOD == 1, c("ACTUAL_TIME", "CONC")]
  sequences <- c("TRR", "RTR", "RRT")
  rows <- list()
  for (s in 1:9) {
    pattern <- strsplit(sequences[(s - 1L) %% 3L + 1L], "")[[1L]]
    for (p in 1:3) {
      factor <- exp(0.08 * sin(s * 1.7 + p) + if (pattern[p] == "T") 0.03 else 0)
      rows[[length(rows) + 1L]] <- data.frame(
        USUBJID = sprintf("pr-%02d", s), ACTUAL_TIME = base$ACTUAL_TIME, CONC = round(base$CONC * factor, 4),
        DOSE = 50, ROUTE = "extravascular", PERIOD = p, TREATMENT = pattern[p], stringsAsFactors = FALSE
      )
    }
  }
  do.call(rbind, rows)
}

test_that("the defaults are exactly opnca_bioequivalence()'s", {
  f <- formals(opnca_bioequivalence)
  f$data <- NULL
  expect_identical(.opnca_app_bioequivalence_defaults(), lapply(f, eval))
  expect_identical(names(.opnca_app_bioequivalence_defaults()), setdiff(names(formals(opnca_bioequivalence)), "data"))
  # The choices the page offers are the function's own, plus the app's name for a design file.
  choices <- .opnca_app_bioequivalence_choices()
  expect_identical(choices$design, c(eval(formals(opnca_bioequivalence)$design), "custom"))
  expect_identical(choices$integration, eval(formals(opnca_bioequivalence)$integration))
  expect_identical(choices$missingness, eval(formals(opnca_bioequivalence)$missingness))
})

test_that("the page's own defaults are the function's", {
  js <- paste(readLines(system.file("www", "bioequivalence.js", package = "opnca")), collapse = "\n")
  d <- .opnca_app_bioequivalence_defaults()
  for (key in c("alpha", "lower_limit", "upper_limit", "rba_alpha", "bootstrap_replicates", "bootstrap_seed")) {
    expect_match(js, paste0(key, ": ", format(d[[key]], scientific = FALSE)), fixed = TRUE, info = key)
  }
})

test_that("the route calls the exported function once and keeps what it returns", {
  env <- be_env()
  counter <- new.env(parent = emptyenv())
  counter$n <- 0L
  real <- opnca_bioequivalence
  counted <- real
  body(counted) <- bquote({
    assign("n", get("n", envir = .(counter)) + 1L, envir = .(counter))
    .(body(real))
  })
  testthat::local_mocked_bindings(opnca_bioequivalence = counted)
  res <- be_run(list(), env)
  out <- res$out
  expect_true(out$ok)
  expect_identical(counter$n, 1L)
  direct <- real(env$data)
  r <- out$data
  expect_identical(r$kind, "bioequivalence")
  expect_identical(r$design$kind, "built-in")
  expect_identical(r$design$name, "2x2")
  # Every column of the summary table is the function's, except a reference-scaled result that
  # does not apply, which is missing rather than FALSE.
  for (col in setdiff(names(direct$summaries), "rsabe_passed")) {
    expect_identical(r$summaries[[col]], direct$summaries[[col]], info = col)
  }
  expect_true(all(is.na(r$summaries$rsabe_passed)))
  expect_true(nzchar(r$unavailable$rsabe_passed))
  expect_null(r$unavailable$p_value_tost)
  expect_equal(r$summaries$gmr, c(0.966104, 0.96955), tolerance = 1e-5)
  expect_true(all(r$summaries$is_be_regulatory))
  expect_null(r$joint)
  expect_null(r$bootstrap)
  expect_null(r$sensitivity)
  expect_identical(r$layout$n_subjects, 6L)
})

test_that("non-default arguments reach the function", {
  env <- be_env()
  body <- list(
    lower_limit = 0.9, upper_limit = 1.11, alpha = 0.1, rba_alpha = 0.1, integration = "linear", metrics = list("cmax"),
    joint = TRUE, bootstrap = TRUE, bootstrap_replicates = 200, bootstrap_seed = 7, sensitivity = TRUE
  )
  out <- be_run(body, env)$out
  expect_true(out$ok, info = out$error$message)
  direct <- opnca_bioequivalence(
    env$data, lower_limit = 0.9, upper_limit = 1.11, alpha = 0.1, rba_alpha = 0.1, integration = "linear", metrics = "cmax",
    joint = TRUE, bootstrap = TRUE, bootstrap_replicates = 200L, bootstrap_seed = 7, sensitivity = TRUE
  )
  r <- out$data
  expect_identical(r$summaries$metric, "cmax")
  expect_identical(r$summaries$ci_lower, direct$summaries$ci_lower)
  expect_identical(r$summaries$is_be_regulatory, direct$summaries$is_be_regulatory)
  expect_identical(r$joint, direct$joint)
  expect_identical(r$bootstrap, direct$bootstrap)
  expect_identical(r$sensitivity, direct$sensitivity)
  expect_identical(r$settings$integration, "linear")
  expect_identical(r$settings$bootstrap_replicates, 200L)
  expect_identical(r$settings$metrics, I("cmax"))
  expect_true(any(grepl("always evaluates AUClast and Cmax", r$notes)))
  expect_true(any(grepl("studentized", r$notes)))
  # the reference engine changes the table of ratios only
  ref <- be_run(list(engine = "reference", joint = TRUE), env)$out$data
  expect_true(any(grepl("always computed by the tensor engine", ref$notes)))
})

test_that("the exposure rules of NCA reach the function: BLQ columns and rules, exclusions, units", {
  d <- be_data()
  d$LLOQ <- 0.5
  d$BLQ <- d$CONC < 0.5 & d$ACTUAL_TIME > 0
  d$EXCL <- FALSE
  d$EXCL[d$USUBJID == "be-03" & d$ACTUAL_TIME == 4] <- TRUE
  env <- be_env(d)
  body <- list(lloq = "LLOQ", blq = "BLQ", excluded = "EXCL", blq_postdose = "half-lloq", blq_terminal = "zero", missingness = "exclude-no-bridge",
               iv_bolus_c0 = "none", units = list(concentration = "ug/L", time = "min", dose = "mg"))
  out <- be_run(body, env)$out
  expect_true(out$ok, info = out$error$message)
  direct <- opnca_bioequivalence(d, lloq = "LLOQ", blq = "BLQ", excluded = "EXCL", blq_postdose = "half-lloq", blq_terminal = "zero",
                                 missingness = "exclude-no-bridge", iv_bolus_c0 = "none",
                                 units = opnca_units(concentration = "ug/L", time = "min", dose = "mg"))
  expect_identical(out$data$summaries$gmr, direct$summaries$gmr)
  expect_identical(out$data$settings$excluded, "EXCL")
  expect_identical(out$data$settings$units$concentration, "ug/L")
  # the exclusion changes the answer, so it was applied
  plain <- be_run(list(), be_env(d))$out$data
  expect_false(identical(plain$summaries$ci_upper, out$data$summaries$ci_upper))
})

test_that("a value the core does not compute is missing, with the reason", {
  stub <- function(data, body) {
    r <- be_run(body, be_env(data))$out
    expect_true(r$ok, info = r$error$message)
    r$data
  }
  parallel <- stub(be_parallel(), list(design = "parallel"))
  expect_true(all(is.na(parallel$summaries$p_value_tost)))
  expect_match(parallel$unavailable$p_value_tost, "does not compute a TOST p-value")
  expect_identical(parallel$summaries$is_be_regulatory, opnca_bioequivalence(be_parallel(), design = "parallel")$summaries$is_be_regulatory)
  replicate <- stub(be_replicate(), list(design = "2x4"))
  expect_true(all(is.na(replicate$summaries$p_value_tost)))
  expect_true(all(is.na(replicate$summaries$rsabe_passed)))
  reference <- stub(be_data(), list(engine = "reference"))
  expect_true(all(is.na(reference$summaries$p_value_tost)))
  # a real p-value is passed on as it is
  tensor <- stub(be_data(), list())
  expect_true(all(is.finite(tensor$summaries$p_value_tost)))
  expect_identical(tensor$summaries$p_value_tost, opnca_bioequivalence(be_data())$summaries$p_value_tost)
})

test_that("invalid inputs give stable 4xx codes", {
  expect_identical(be_code(list(alpha = 0.7)), "INVALID_ALPHA")
  expect_identical(be_code(list(alpha = "x")), "INVALID_ALPHA")
  expect_identical(be_code(list(rba_alpha = 1)), "INVALID_ALPHA")
  expect_identical(be_code(list(lower_limit = 1.3, upper_limit = 1.1)), "INVALID_LIMITS")
  expect_identical(be_code(list(lower_limit = 0)), "INVALID_LIMITS")
  expect_identical(be_code(list(metrics = list())), "INVALID_METRICS")
  expect_identical(be_code(list(metrics = list("tmax"))), "INVALID_METRICS")
  expect_identical(be_code(list(bootstrap_replicates = 0)), "INVALID_REPLICATES")
  expect_identical(be_code(list(bootstrap_replicates = 1e6)), "INVALID_REPLICATES")
  expect_identical(be_code(list(bootstrap_replicates = 10.5)), "INVALID_REPLICATES")
  expect_identical(be_code(list(bootstrap_seed = "x")), "INVALID_SEED")
  expect_identical(be_code(list(joint = "yes")), "INVALID_CHOICE")
  expect_identical(be_code(list(integration = "cubic")), "INVALID_CHOICE")
  expect_identical(be_code(list(engine = "gpu")), "INVALID_CHOICE")
  expect_identical(be_code(list(missingness = "multiple-imputation")), "MULTIPLE_IMPUTATION_UNSUPPORTED")
  expect_identical(be_code(list(period = "NOPE")), "UNKNOWN_COLUMN")
  expect_identical(be_code(list(treatment = "")), "MISSING_COLUMN")
  expect_identical(be_code(list(period = "")), "MISSING_COLUMN")
  expect_identical(be_code(list(lloq = "NOPE")), "INVALID_OBSERVATION_COLUMNS")
  expect_identical(be_code(list(blq_postdose = "drop")), "INVALID_OBSERVATION_COLUMNS")
  expect_identical(be_code(list(excluded = "NOPE")), "UNKNOWN_COLUMN")
  expect_identical(be_code(list(units = list(concentration = "", time = "h", dose = "mg"))), "INVALID_UNITS")
  text <- be_data()
  text$PERIOD <- as.character(text$PERIOD)
  text$PERIOD[2] <- "second"
  expect_identical(be_code(data = text), "NOT_NUMERIC")
  # restrictions of the function, stated before the call
  expect_identical(be_code(list(design = "parallel", bootstrap = TRUE), be_parallel()), "DESIGN_RESTRICTION")
  expect_identical(be_code(list(design = "williams", sensitivity = TRUE)), "DESIGN_RESTRICTION")
  expect_identical(be_code(list(design = "2x4", sensitivity = TRUE), be_replicate()), "DESIGN_RESTRICTION")
  # the design must fit the data, and the built-in designs need R and T
  expect_identical(be_code(list(design = "parallel")), "DESIGN_MISMATCH")
  expect_identical(be_code(list(design = "2x4")), "DESIGN_MISMATCH")
  other <- be_data()
  other$TREATMENT <- ifelse(other$TREATMENT == "R", "Brand", "Generic")
  expect_identical(be_code(data = other), "DESIGN_MISMATCH")
  twice <- be_data()
  twice$TREATMENT[twice$USUBJID == "be-01" & twice$PERIOD == 1 & twice$ACTUAL_TIME > 4] <- "T"
  expect_identical(be_code(data = twice), "AMBIGUOUS_DESIGN")
  # a session that requires the BLQ rules does not run on defaults
  expect_identical(be_code(list(), config = list(require_blq_rules = TRUE)), "BLQ_RULES_REQUIRED")
  ok <- be_run(list(blq_predose = "zero", blq_postdose = "exclude", blq_terminal = "exclude"), be_env(config = list(require_blq_rules = TRUE)))
  expect_true(ok$out$ok)
  missing <- be_resp()
  .opnca_route_analysis_bioequivalence(be_req(), missing, list(), 4242L, new.env(parent = emptyenv()))
  expect_identical(missing$status, 404L)
})

test_that("an incomplete subject is analysed with the periods it has, and the response says so", {
  d <- be_data()
  d <- d[!(d$USUBJID == "be-06" & d$PERIOD == 2), ]
  res <- be_run(list(), be_env(d))
  expect_true(res$out$ok, info = res$out$error$message)
  expect_identical(res$out$data$layout$n_incomplete_subjects, 1L)
})

test_that("the study layout is read from the data", {
  layout <- function(data, ...) {
    response <- be_resp()
    out <- .opnca_route_analysis_bioequivalence_design(
      be_req(), response, utils::modifyList(list(id = "USUBJID", period = "PERIOD", treatment = "TREATMENT"), list(...)), 4242L, be_env(data)
    )
    expect_true(out$ok, info = out$error$message)
    out$data
  }
  l <- layout(be_data())
  expect_identical(l$n_subjects, 6L)
  expect_identical(l$n_profiles, 12L)
  expect_identical(l$max_periods_per_subject, 2L)
  expect_identical(vapply(l$patterns, function(p) p$pattern, ""), c("R > T", "T > R"))
  expect_identical(vapply(l$patterns, function(p) p$n_subjects, 1L), c(3L, 3L))
  expect_identical(l$built_in$suggested, "2x2")
  expect_true(l$built_in$treatments_are_r_t)
  expect_identical(l$draft$reference_treatment, "R")
  expect_identical(unclass(l$draft$treatments), c("R", "T"))
  expect_identical(vapply(l$draft$sequences, function(s) s$name, ""), c("RT", "TR"))

  expect_identical(layout(be_parallel())$built_in$suggested, "parallel")
  expect_identical(layout(be_replicate())$built_in$suggested, "2x4")
  partial <- layout(be_partial())
  expect_null(partial$built_in$suggested)
  expect_identical(partial$max_periods_per_subject, 3L)
  expect_identical(vapply(partial$draft$sequences, function(s) s$name, ""), c("TRR", "RTR", "RRT"))
  fits <- vapply(partial$built_in$fits, function(f) f$fits, NA)
  expect_false(any(fits))

  odd <- be_data()
  odd$TREATMENT <- ifelse(odd$TREATMENT == "R", "Brand", "Generic")
  l <- layout(odd)
  expect_null(l$built_in$suggested)
  expect_false(l$built_in$treatments_are_r_t)
  expect_identical(l$draft$reference_treatment, "Brand")
  # REFERENCE and TEST are read as R and T, as the built-in designs read them
  named <- be_data()
  named$TREATMENT <- ifelse(named$TREATMENT == "R", "Reference", "Test")
  l <- layout(named)
  expect_identical(l$built_in$suggested, "2x2")
  expect_identical(l$draft$reference_treatment, "Reference")

  # a subject column given separately from a composite profile ID
  composite <- be_data()
  composite$PID <- paste0(composite$USUBJID, "_P", composite$PERIOD)
  expect_identical(layout(composite, id = "PID")$max_periods_per_subject, 1L)
  expect_identical(layout(composite, id = "PID", subject = "USUBJID")$max_periods_per_subject, 2L)

  # problems are listed, not resolved
  twice <- be_data()
  twice$TREATMENT[twice$USUBJID == "be-01" & twice$PERIOD == 1 & twice$ACTUAL_TIME > 4] <- "T"
  expect_identical(layout(twice)$problems[[1L]]$subject, "be-01")
  blank <- be_data()
  blank$TREATMENT[1:3] <- ""
  expect_identical(layout(blank)$n_rows_ignored, 3L)

  response <- be_resp()
  out <- .opnca_route_analysis_bioequivalence_design(be_req(), response, list(id = "USUBJID", period = "NOPE", treatment = "TREATMENT"), 4242L, be_env())
  expect_identical(response$status, 400L)
  expect_identical(out$error$code, "UNKNOWN_COLUMN")
  response <- be_resp()
  out <- .opnca_route_analysis_bioequivalence_design(be_req(), response, list(id = "USUBJID", treatment = "TREATMENT"), 4242L, be_env())
  expect_identical(out$error$code, "MISSING_COLUMN")
  response <- be_resp()
  .opnca_route_analysis_bioequivalence_design(be_req(), response, list(), 4242L, new.env(parent = emptyenv()))
  expect_identical(response$status, 404L)
})

test_that("a custom design is written as a design file and analysed by the function", {
  env <- be_env(be_partial())
  draft <- .opnca_app_bioequivalence_layout(env$data, "USUBJID", "PERIOD", "TREATMENT")$draft
  design <- list(
    name = draft$name, treatments = as.character(draft$treatments), reference_treatment = draft$reference_treatment,
    test_treatments = as.character(draft$test_treatments),
    sequences = lapply(draft$sequences, function(s) list(name = s$name, treatments = as.character(s$treatments)))
  )
  seen <- new.env(parent = emptyenv())
  real <- opnca_bioequivalence
  spy <- real
  body(spy) <- bquote({
    assign("file", design_file, envir = .(seen))
    assign("text", readLines(design_file), envir = .(seen))
    assign("tests", test_treatments, envir = .(seen))
    .(body(real))
  })
  testthat::local_mocked_bindings(opnca_bioequivalence = spy)
  res <- be_run(list(design = "custom", design_custom = design), env)
  expect_true(res$out$ok, info = res$out$error$message)
  r <- res$out$data
  expect_identical(r$design$kind, "custom")
  expect_identical(r$design$name, "Inferred design")
  expect_identical(
    seen$text,
    c(
      "name: \"Inferred design\"", "treatments: [\"R\", \"T\"]", "reference_treatment: \"R\"", "sequences:",
      "  - {name: \"TRR\", treatments: [\"T\", \"R\", \"R\"]}",
      "  - {name: \"RTR\", treatments: [\"R\", \"T\", \"R\"]}",
      "  - {name: \"RRT\", treatments: [\"R\", \"R\", \"T\"]}"
    )
  )
  expect_identical(unclass(r$design$yaml), seen$text)
  expect_identical(seen$tests, "T")
  # the file the page's R code writes gives the same result
  file <- tempfile(fileext = ".yaml")
  writeLines(seen$text, file)
  direct <- real(env$data, design_file = file, test_treatments = "T")
  expect_identical(r$summaries$gmr, direct$summaries$gmr)
  expect_identical(r$summaries$ci_lower, direct$summaries$ci_lower)
  expect_true(all(is.finite(r$summaries$p_value_tost)))
  expect_false(file.exists(seen$file))
  expect_identical(r$settings$design, "custom")

  # the JSON parser gives an array of objects as a data frame, with the treatments as a list
  parsed <- reqres::parse_json()(charToRaw(jsonlite::toJSON(design, auto_unbox = TRUE)))
  expect_true(is.data.frame(parsed$sequences))
  again <- be_run(list(design = "custom", design_custom = parsed), env)$out
  expect_true(again$ok, info = again$error$message)
  expect_identical(again$data$summaries$gmr, r$summaries$gmr)
})

test_that("a custom design that cannot work is refused before the call, or by the function", {
  env <- be_env(be_partial())
  good <- function() {
    d <- .opnca_app_bioequivalence_layout(env$data, "USUBJID", "PERIOD", "TREATMENT")$draft
    list(
      name = "d", treatments = as.character(d$treatments), reference_treatment = d$reference_treatment,
      sequences = lapply(d$sequences, function(s) list(name = s$name, treatments = as.character(s$treatments)))
    )
  }
  refused <- function(design, extra = list(), expected = "INVALID_DESIGN") {
    res <- be_run(c(list(design = "custom", design_custom = design), extra), env)
    expect_identical(res$status, 400L)
    expect_identical(res$out$error$code, expected)
  }
  bad <- good(); bad$name <- ""; refused(bad)
  bad <- good(); bad$treatments <- "R"; refused(bad)
  bad <- good(); bad$treatments <- c("R", "R"); refused(bad)
  bad <- good(); bad$reference_treatment <- "X"; refused(bad)
  bad <- good(); bad$test_treatments <- "R"; refused(bad)
  bad <- good(); bad$sequences <- list(); refused(bad)
  bad <- good(); bad$sequences[[2L]]$name <- bad$sequences[[1L]]$name; refused(bad)
  bad <- good(); bad$sequences[[1L]]$treatments <- c("T", "Q", "R"); refused(bad)
  bad <- good(); bad$sequences[[1L]]$treatments <- character(); refused(bad)
  refused(NULL)
  for (flag in c("joint", "bootstrap", "sensitivity")) {
    refused(good(), stats::setNames(list(TRUE), flag), expected = "CUSTOM_DESIGN_RESTRICTION")
  }
  # a layout the data do not have is the function's own error, passed on unchanged
  short <- good(); short$sequences <- short$sequences[1:2]
  res <- be_run(list(design = "custom", design_custom = short), env)
  expect_identical(res$status, 422L)
  expect_match(res$out$error$message, "matches no declared sequence")
})

test_that("the bioequivalence demo is offered and opens its view", {
  demos <- .opnca_route_datasets_demo_list(be_req(), 4242L)$data$datasets
  expect_true("be_2x2_sample.csv" %in% demos$name)
  expect_identical(demos$view[demos$name == "be_2x2_sample.csv"], "bioequivalence")
})

test_that("the run is held for a save, and only while it still describes the data", {
  out <- tempfile("opnca-run-")
  env <- be_env(config = list(output_dir = out))
  expect_null(env$last_bioequivalence)
  expect_true(be_run(list(joint = TRUE), env)$out$ok)
  held <- env$last_bioequivalence
  expect_identical(held$settings$design, "2x2")
  expect_identical(held$design$name, "2x2")
  ctx <- list(dataset_env = env, data_md5 = .opnca_app_fingerprint(env$data)$md5)
  view <- get("bioequivalence", envir = .opnca_app_export_registry)
  tables <- view$tables(ctx)
  expect_identical(vapply(tables, function(t) t$id, ""), c("bioequivalence-summary", "bioequivalence-joint"))
  expect_true(all(vapply(tables, function(t) nzchar(t$replay$reason), NA)))
  expect_identical(view$record(ctx)$bioequivalence$files, I(c("results/bioequivalence-summary.csv", "results/bioequivalence-joint.csv")))
  stale <- list(dataset_env = env, data_md5 = "something else")
  expect_null(view$tables(stale))
  expect_match(view$notes(stale), "out of date")
  # no output directory, nothing held
  plain <- be_env()
  expect_true(be_run(list(), plain)$out$ok)
  expect_null(plain$last_bioequivalence)
})
