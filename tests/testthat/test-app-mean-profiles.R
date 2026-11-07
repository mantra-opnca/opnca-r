# Mean concentration-time tables for the app's figures and saved runs (opnca-r#50).
testthat::skip_if_not_installed("plumber2")
testthat::skip_if_not_installed("reqres")

mean_data <- function() {
  data.frame(
    USUBJID = rep(c("S1", "S2", "S3"), each = 3),
    ACTUAL_TIME = c(0, 1, 2, 0, 1.1, 2.1, 0, 1, 2),
    NOMINAL = rep(c(0, 1, 2), 3),
    CONC = c(0, 10, 5, 0, 20, 10, 0, 30, 0.5),
    LLOQ = 1,
    BLQ = c(FALSE, FALSE, FALSE, FALSE, FALSE, FALSE, FALSE, FALSE, TRUE),
    ARM = rep(c("A", "A", "B"), each = 3),
    EXCL = c(FALSE, FALSE, FALSE, FALSE, TRUE, FALSE, FALSE, FALSE, FALSE),
    DOSE = 100, ROUTE = "extravascular",
    stringsAsFactors = FALSE
  )
}

mean_settings <- function(...) {
  utils::modifyList(list(
    id = "USUBJID", time = "ACTUAL_TIME", concentration = "CONC", dose = "DOSE", route = "ROUTE",
    nominal_time = "NOMINAL", lloq = "LLOQ", blq = "BLQ",
    blq_predose = "zero", blq_postdose = "exclude", blq_terminal = "exclude"
  ), list(...))
}

row_at <- function(tab, time, group = NULL) {
  if (!is.null(group)) tab <- tab[tab$group == group, , drop = FALSE]
  r <- tab[abs(tab$time - time) < 1e-9, , drop = FALSE]
  expect_identical(nrow(r), 1L)
  r
}

test_that("the arithmetic mean pools equal actual times and leaves BLQ values out under 'exclude'", {
  tab <- .opnca_app_mean_profiles(mean_data(), mean_settings(), time_basis = "actual")
  expect_identical(unique(tab$group), "(all profiles)")
  expect_identical(unique(tab$grouping), "None")
  # S2 was sampled at 1.1 and 2.1 h, so it is its own time point on the actual basis.
  expect_equal(tab$time, c(0, 1, 1.1, 2, 2.1))
  one <- row_at(tab, 1)
  expect_equal(c(one$n, one$mean, one$spread), c(2, 20, sd(c(10, 30))))
  expect_equal(c(one$lower, one$upper), 20 + c(-1, 1) * sd(c(10, 30)))
  # S3's BLQ value at 2 h is excluded by the run's postdose rule: only S1's 5 remains.
  two <- row_at(tab, 2)
  expect_equal(c(two$n, two$mean, two$n_blq_substituted), c(1, 5, 0))
  expect_true(is.na(two$spread))
})

test_that("the nominal basis pools on the nominal time column", {
  tab <- .opnca_app_mean_profiles(mean_data(), mean_settings(), time_basis = "nominal")
  expect_equal(tab$time, c(0, 1, 2))
  one <- row_at(tab, 1)
  expect_equal(c(one$n, one$mean), c(3, 20))
  expect_error(
    .opnca_app_mean_profiles(mean_data(), mean_settings(nominal_time = NULL), time_basis = "nominal"),
    "nominal time column"
  )
})

test_that("the run's BLQ rules decide which values count, and substitutions are counted apart", {
  # S3's value at 2 h is BLQ (0.5, LLOQ 1); it is the last observation, so the terminal rule applies.
  zero <- .opnca_app_mean_profiles(mean_data(), mean_settings(blq_terminal = "zero"), time_basis = "nominal")
  two <- row_at(zero, 2)
  expect_equal(c(two$n, two$n_blq_substituted, two$mean), c(3, 1, mean(c(5, 10, 0))))
  half <- .opnca_app_mean_profiles(mean_data(), mean_settings(blq_terminal = "half-lloq"), time_basis = "nominal")
  expect_equal(row_at(half, 2)$mean, mean(c(5, 10, 0.5)))
  expect_equal(row_at(half, 2)$n_blq_substituted, 1)
  # The geometric mean can use only positive values: the zero substitution is left out.
  geo <- .opnca_app_mean_profiles(mean_data(), mean_settings(blq_terminal = "zero"), time_basis = "nominal",
                                  statistic = "geometric", error = "sd")
  g2 <- row_at(geo, 2)
  expect_equal(c(g2$n, g2$n_stat), c(3, 2))
  expect_equal(g2$mean, exp(mean(log(c(5, 10)))))
  expect_equal(c(g2$lower, g2$upper), g2$mean * c(1 / g2$spread, g2$spread))
  expect_equal(g2$spread, exp(sd(log(c(5, 10)))))
})

test_that("SE and 'none' error measures, exclusions and grouping", {
  se <- .opnca_app_mean_profiles(mean_data(), mean_settings(), time_basis = "nominal", error = "se")
  expect_equal(row_at(se, 1)$spread, sd(c(10, 20, 30)) / sqrt(3))
  none <- .opnca_app_mean_profiles(mean_data(), mean_settings(), time_basis = "nominal", error = "none")
  expect_true(all(is.na(none$spread) & is.na(none$lower) & is.na(none$upper)))

  excluded <- .opnca_app_mean_profiles(mean_data(), mean_settings(excluded = "EXCL"), time_basis = "nominal")
  one <- row_at(excluded, 1)
  expect_equal(c(one$n, one$mean), c(2, 20))

  grouped <- .opnca_app_mean_profiles(mean_data(), mean_settings(), groups = "ARM", grouping = "ARM", time_basis = "nominal")
  expect_identical(unique(grouped$group), c("A", "B"))
  expect_identical(unique(grouped$grouping), "ARM")
  expect_equal(row_at(grouped, 1, "A")$mean, 15)
  expect_equal(row_at(grouped, 1, "B")$mean, 30)
})

test_that("a request names its choices: the time basis has no default, the others do", {
  expect_null(.opnca_app_mean_options(list()))
  expect_null(.opnca_app_mean_options(list(time_basis = "", statistic = "geometric")))
  expect_identical(.opnca_app_mean_options(list(time_basis = "actual")),
                   list(time_basis = "actual", statistic = "arithmetic", error = "sd"))
  expect_error(.opnca_app_mean_options(list(time_basis = "binned")), "time_basis")
  expect_error(.opnca_app_mean_options(list(time_basis = "actual", error = "ci")), "error")
})

test_that("the mean-profiles route refuses an unset time basis and answers with the table", {
  env <- new.env(parent = emptyenv())
  env$data <- mean_data()
  env$config <- list()
  request <- list(get_header = function(name) list(Host = "127.0.0.1:4242")[[name]], query = list())
  body <- list(id = "USUBJID", time = "ACTUAL_TIME", concentration = "CONC", dose = "DOSE", route = "ROUTE",
               nominal_time = "NOMINAL", lloq = "LLOQ", blq = "BLQ",
               grouping = list(
                 schema_version = 1L, columns = list("ARM"), default_view = "col:ARM",
                 views = list(
                   list(id = "none", label = "None", kind = "none", columns = list()),
                   list(id = "col:ARM", label = "ARM", kind = "column", columns = list("ARM"))
                 )
               ))
  res <- new.env(parent = emptyenv())
  refused <- .opnca_route_dataset_mean_profiles(request, res, body, 4242L, env)
  expect_false(refused$ok)
  expect_identical(res$status, 400L)
  expect_identical(refused$error$code, "MEAN_SETTINGS_REQUIRED")

  res <- new.env(parent = emptyenv())
  bad <- .opnca_route_dataset_mean_profiles(request, res, c(body, list(time_basis = "x")), 4242L, env)
  expect_identical(bad$error$code, "INVALID_MEAN_SETTINGS")

  res <- new.env(parent = emptyenv())
  ok <- .opnca_route_dataset_mean_profiles(
    request, res, c(body, list(time_basis = "nominal", grouping_view = "col:ARM")), 4242L, env
  )
  expect_true(ok$ok)
  expect_identical(ok$data$grouping, "ARM")
  expect_identical(sort(unique(ok$data$table$group)), c("A", "B"))
  expect_identical(ok$data$blq_rules$blq_postdose, "exclude")
})
