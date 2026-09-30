test_that("every registered demo dataset resolves in the installed package and loads", {
  demos <- .opnca_app_demo_datasets()
  for (file in names(demos)) {
    # The generated code loads each demo with exactly this system.file() call.
    path <- system.file("extdata", file, package = "opnca")
    expect_true(nzchar(path), info = file)
    data <- .opnca_app_load_demo_dataset(file)
    expect_true(is.data.frame(data) && nrow(data) > 0L, info = file)
    info <- .opnca_app_source_info("demo", file)
    expect_identical(info$r_name, make.names(tools::file_path_sans_ext(file)))
    expect_false(identical(info$r_name, "data"))
    expect_identical(info$package, "opnca")
  }
})

test_that("uploaded and supplied data are called df in generated code", {
  expect_identical(.opnca_app_source_info("upload")$r_name, "df")
  expect_identical(.opnca_app_source_info("provided")$r_name, "df")
})

test_that("the ascending-dose demo has several dose cohorts and the multi-dose demo a dosing interval", {
  sad <- .opnca_app_load_demo_dataset("ascending_dose_sample.csv")
  expect_gte(length(unique(sad$DOSE)), 4L)
  expect_identical(.opnca_app_demo_tau("multidose_sample.csv"), 12)
  expect_null(.opnca_app_demo_tau("theoph_sample.csv"))
  fit <- opnca(sad, metrics = c("cmax", "auclast"))
  res <- as.data.frame(fit)
  expect_true(all(is.finite(res$value[res$estimand == "observed_only"])))
})

test_that("tau gives the multi-dose demo finite steady-state parameters, and is validated", {
  md <- .opnca_app_load_demo_dataset("multidose_sample.csv")
  metrics <- c("auctau", "cavgss", "fluctuation_pct")
  by_column <- as.data.frame(opnca(md, tau = "TAU", metrics = metrics))
  by_number <- as.data.frame(opnca(md, tau = 12, metrics = metrics))
  expect_equal(by_column$value, by_number$value)
  expect_true(all(is.finite(by_number$value[by_number$estimand == "observed_only"])))

  without <- as.data.frame(opnca(md, metrics = "auctau"))
  expect_false(any(is.finite(without$value)))

  expect_error(opnca(md, tau = -1), "positive")
  expect_error(opnca(md, tau = "NOPE"), "not found")
  expect_error(opnca(md, tau = c(1, 2)), "single positive number")
})

test_that("the calculate route accepts tau as a number or a column name", {
  md <- .opnca_app_load_demo_dataset("multidose_sample.csv")
  as_number <- .opnca_app_run_calculate(md, list(metrics = list("auctau"), tau = "12"))
  as_column <- .opnca_app_run_calculate(md, list(metrics = list("auctau"), tau = "TAU"))
  expect_equal(as_number$value, as_column$value)
  expect_true(all(is.finite(as_number$value[as_number$estimand == "observed_only"])))
  blank <- .opnca_app_run_calculate(md, list(metrics = list("auctau"), tau = ""))
  expect_false(any(is.finite(blank$value)))
  expect_error(.opnca_app_run_calculate(md, list(metrics = list("auctau"), tau = "soon")), "dosing interval")
})

test_that("every metric checkbox in the Analyze view is a metric opnca() accepts", {
  html <- readLines(system.file("www", "index.html", package = "opnca"), warn = FALSE)
  form_start <- grep('id="codegen-form"', html, fixed = TRUE)
  tokens <- regmatches(html, regexpr('name="metric_[a-z0-9_]+"', html))
  tokens <- unique(sub('name="metric_([a-z0-9_]+)"', "\\1", tokens))
  expect_gt(length(tokens), 25L)
  md <- .opnca_app_load_demo_dataset("theoph_sample.csv")
  for (token in tokens) {
    expect_no_error(opnca(md, metrics = token))
  }
})
