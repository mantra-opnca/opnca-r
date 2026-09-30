# .opnca_app_terminal_fit() backs the profile viewer's terminal-phase overlay.
# These call it directly (in-process, so covr sees it); the route wrapper is
# covered in test-app-server-routes.R.

cohort <- function() .opnca_app_load_demo_dataset("cohort_sample.csv")

test_that("the drawn line agrees with the engine's lambda_z and an independent lm() fit", {
  data <- cohort()
  fit <- opnca(data, metrics = "lambda_z")
  engine <- as.data.frame(fit)
  engine <- engine[engine$metric == "lambda_z" & engine$estimand == "observed_only", ]

  result <- .opnca_app_terminal_fit(data, list())
  expect_length(result$profiles, length(unique(data$USUBJID)))

  for (p in result$profiles) {
    expected <- engine$value[engine$profile_id == p$profile_id]
    if (is.null(p$n)) {
      expect_false(is.finite(expected))
      next
    }
    expect_equal(p$lambda_z, expected, tolerance = 1e-8)
  }

  one <- .opnca_app_terminal_fit(data, list(profile_id = "cohort-01"))$profiles[[1]]
  expect_false(is.null(one$selected))
  used <- one$points[one$points$used, ]
  expect_equal(nrow(used), one$selected$n)
  ref <- stats::lm(log(concentration) ~ time, data = used)
  expect_equal(one$selected$slope, unname(stats::coef(ref)[["time"]]), tolerance = 1e-8)
  expect_equal(one$selected$intercept, unname(stats::coef(ref)[["(Intercept)"]]), tolerance = 1e-8)
  expect_equal(-one$selected$slope, one$lambda_z, tolerance = 1e-6)
  expect_identical(sum(one$candidates$selected), 1L)
  expect_true(all(used$eligible))
  expect_true(all(used$time >= one$selected$start_time - 1e-9))
})

test_that("summaries (no profile_id) omit the heavy detail", {
  result <- .opnca_app_terminal_fit(cohort(), list())
  p <- result$profiles[[1]]
  expect_null(p$points)
  expect_null(p$candidates)
  expect_true(all(c("profile_id", "status", "lambda_z", "half_life", "reason") %in% names(p)))
})

test_that("changing a terminal rule changes the selection and explains rejections", {
  data <- cohort()
  base <- .opnca_app_terminal_fit(data, list(profile_id = "cohort-01"))$profiles[[1]]
  expect_false(is.null(base$selected))

  strict <- .opnca_app_terminal_fit(
    data,
    list(profile_id = "cohort-01", terminal = list(min_points = 50L))
  )$profiles[[1]]
  expect_null(strict$selected)
  expect_match(strict$reason, "min_points")
  expect_true(all(grepl("min_points", strict$candidates$rejected_by)))
  expect_false(any(strict$candidates$selected))
  expect_false(any(strict$points$used))

  no_tmax <- .opnca_app_terminal_fit(
    data,
    list(profile_id = "cohort-01", terminal = list(exclude_tmax = TRUE))
  )$profiles[[1]]
  tmax <- base$points$time[which.max(base$points$concentration)]
  expect_true(all(no_tmax$points$time[no_tmax$points$used] > tmax))
})

test_that("excluded rows stay visible but take no part in the fit", {
  data <- cohort()
  data$OPNCA_EXCLUDED <- FALSE
  last <- which(data$USUBJID == "cohort-01")
  last <- last[length(last)]
  data$OPNCA_EXCLUDED[last] <- TRUE

  with_all <- .opnca_app_terminal_fit(cohort(), list(profile_id = "cohort-01"))$profiles[[1]]
  dropped <- .opnca_app_terminal_fit(
    data, list(profile_id = "cohort-01", excluded = "OPNCA_EXCLUDED")
  )$profiles[[1]]

  # Same number of plotted points; the excluded one is flagged and inert.
  expect_identical(nrow(dropped$points), nrow(with_all$points))
  flagged <- dropped$points[dropped$points$excluded, ]
  expect_identical(nrow(flagged), 1L)
  expect_false(flagged$eligible)
  expect_false(flagged$used)
  # The regression really was refit without it.
  expect_true(all(dropped$points$time[dropped$points$used] < max(dropped$points$time)))
  expect_false(isTRUE(all.equal(with_all$lambda_z, dropped$lambda_z)))
})

test_that("a fully excluded profile reports why it has no terminal phase", {
  data <- cohort()
  data$OPNCA_EXCLUDED <- data$USUBJID == "cohort-02"
  result <- .opnca_app_terminal_fit(data, list(excluded = "OPNCA_EXCLUDED"))
  p2 <- Filter(function(p) identical(p$profile_id, "cohort-02"), result$profiles)[[1]]
  expect_null(p2$n)
  expect_match(p2$reason, "excluded")
  p1 <- Filter(function(p) identical(p$profile_id, "cohort-01"), result$profiles)[[1]]
  expect_false(is.null(p1$n))
})

test_that("bad input is reported, not swallowed", {
  data <- cohort()
  expect_error(
    .opnca_app_terminal_fit(data, list(id = "NOPE")),
    "^Column\\(s\\) not found"
  )
  expect_error(
    .opnca_app_terminal_fit(data, list(profile_id = "no-such-profile")),
    "no rows to fit"
  )
})
