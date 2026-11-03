# Grouping columns and composite identity (opnca-r#21, opnca#68).

grouped <- function() {
  read.csv(system.file("extdata", "grouped_sample.csv", package = "opnca"), stringsAsFactors = FALSE)
}
metrics <- c("cmax", "auclast", "lambda_z")

# The monorepo root (for its validation fixtures), or NULL outside it.
grouping_repo_root <- function() {
  dir <- getwd()
  repeat {
    if (file.exists(file.path(dir, "validation", "censoring", "terminal_blq.csv"))) {
      return(dir)
    }
    parent <- dirname(dir)
    if (identical(parent, dir)) {
      return(NULL)
    }
    dir <- parent
  }
}

test_that("group_by labels follow profile_id and leave every estimate unchanged", {
  d <- grouped()
  fit <- opnca(d, group_by = c("COHORT", "ARM", "DOSE"), metrics = metrics)
  res <- as.data.frame(fit)
  expect_identical(names(res)[1:5], c("profile_id", "COHORT", "ARM", "DOSE", "metric"))
  expect_type(res$DOSE, "character")
  s07 <- res[res$profile_id == "S07", ][1, ]
  expect_identical(c(s07$COHORT, s07$ARM, s07$DOSE), c("2", "A", "20"))

  plain <- as.data.frame(opnca(d, metrics = metrics))
  expect_identical(res[, setdiff(names(res), c("COHORT", "ARM", "DOSE"))], plain)
  expect_identical(unique(res$input_hash), unique(plain$input_hash))
  expect_identical(fit$call_args$group_by, c("COHORT", "ARM", "DOSE"))
})

test_that("summary() groups by the full tuple or a subset and counts every status", {
  fit <- opnca(grouped(), group_by = c("COHORT", "ARM", "DOSE"), metrics = metrics)
  s <- summary(fit)
  expect_s3_class(s, "opnca_group_summary")
  expect_identical(names(s)[1:5], c("COHORT", "ARM", "DOSE", "metric", "estimand"))
  cmax <- s[s$metric == "cmax", ]
  expect_equal(nrow(cmax), 6L)
  expect_equal(sum(cmax$n_profiles), 12L)
  expect_equal(cmax$n_profiles[cmax$COHORT == "1" & cmax$ARM == "A"], 3L)
  expect_true(all(s$estimand == "observed_only"))
  expect_true(all(c("n_not_identifiable", "n_insufficient_data", "n_failed", "n_flagged") %in% names(s)))

  # Statistics equal plain arithmetic on the per-profile values.
  res <- as.data.frame(fit)
  v <- res$value[res$metric == "cmax" & res$COHORT == "1"]
  by_cohort <- summary(fit, by = "COHORT")
  row <- by_cohort[by_cohort$metric == "cmax" & by_cohort$COHORT == "1", ]
  expect_equal(row$n_contributing, length(v))
  expect_equal(row$mean, mean(v), tolerance = 1e-12)
  expect_equal(row$sd, sd(v), tolerance = 1e-12)
  expect_equal(row$median, median(v), tolerance = 1e-12)
  expect_equal(row$geomean, exp(mean(log(v))), tolerance = 1e-12)
  expect_equal(row$geocv_pct, sqrt(exp(sd(log(v))^2) - 1) * 100, tolerance = 1e-12)
  expect_equal(row$cv_pct, sd(v) / mean(v) * 100, tolerance = 1e-12)

  # A reordered subset; undeclared columns are refused.
  sub <- summary(fit, by = c("DOSE", "ARM"))
  expect_identical(names(sub)[1:3], c("DOSE", "ARM", "metric"))
  expect_error(summary(fit, by = "SITE"), "not a declared grouping column")
  expect_output(print(s), "by COHORT x ARM x DOSE")
})

test_that("without group_by, summary() has one overall group", {
  fit <- opnca(grouped(), metrics = metrics)
  s <- summary(fit)
  expect_identical(names(s)[1], "metric")
  expect_equal(s$n_profiles, rep(12L, 3))
  expect_error(summary(fit, by = "ARM"), "declared: none")
  expect_null(fit$groups)
})

test_that("a grouping value that changes within a profile is an error", {
  d <- grouped()
  d$ARM[2] <- "B" # S01's second row
  expect_error(
    opnca(d, group_by = "ARM", metrics = "cmax"),
    "\"ARM\" is not constant within profile \"S01\""
  )
  expect_s3_class(opnca(d, metrics = "cmax"), "opnca_fit")
})

test_that("missing grouping values are reported as NA and form their own group", {
  d <- grouped()
  d$ARM[d$USUBJID == "S12"] <- NA
  d$ARM[d$USUBJID == "S11"] <- ""
  expect_message(
    fit <- opnca(d, group_by = c("COHORT", "ARM"), metrics = "cmax"),
    "\"ARM\" is missing for 2 profile"
  )
  res <- as.data.frame(fit)
  expect_true(all(is.na(res$ARM[res$profile_id %in% c("S11", "S12")])))
  s <- summary(fit)
  missing <- s[is.na(s$ARM), ]
  expect_equal(nrow(missing), 1L)
  expect_equal(missing$n_profiles, 2L)
  expect_identical(missing$COHORT, "2")
})

test_that("numeric and text spellings of one value are one group", {
  d <- grouped()
  d$DOSE_TEXT <- ifelse(d$DOSE == 10, "10.0", as.character(d$DOSE))
  fit <- opnca(d, group_by = c("DOSE", "DOSE_TEXT"), metrics = "cmax")
  res <- as.data.frame(fit)
  expect_identical(res$DOSE, res$DOSE_TEXT)
  expect_identical(sort(unique(res$DOSE)), c("10", "20", "40"))
})

test_that("group_by is validated and can relabel columns", {
  d <- grouped()
  expect_error(opnca(d, group_by = "SITE", metrics = "cmax"), "group_by column\\(s\\) not found")
  expect_error(opnca(d, group_by = c("ARM", "ARM"), metrics = "cmax"), "more than once")
  d$metric <- d$ARM
  expect_error(opnca(d, group_by = "metric", metrics = "cmax"), "reserved")
  fit <- opnca(d, group_by = c(Arm = "ARM"), metrics = "cmax")
  expect_true("Arm" %in% names(as.data.frame(fit)))
  expect_identical(names(summary(fit))[1], "Arm")
})

test_that("several id columns build the composite key without a hand-made ID", {
  d <- grouped()
  panel <- rbind(transform(d, SIM = 1), transform(d, SIM = 2))
  panel$ARM[panel$SIM == 2] <- ifelse(panel$ARM[panel$SIM == 2] == "A", "B", "A")
  # ARM changes within USUBJID across SIM, so a one-column id is an error ...
  expect_error(opnca(panel, group_by = "ARM", metrics = "cmax"), "not constant within profile")
  # ... and the composite identity separates the profiles.
  fit <- opnca(panel, id = c("SIM", "USUBJID"), group_by = "ARM", metrics = "cmax")
  res <- as.data.frame(fit)
  expect_identical(names(res)[1:4], c("profile_id", "SIM", "USUBJID", "ARM"))
  expect_equal(length(unique(res$profile_id)), 24L)
  expect_identical(res$profile_id[1], "1|S01")
  expect_equal(summary(fit)$n_profiles, c(12L, 12L))
  # The identity columns can also be grouping columns (one column each).
  fit <- opnca(panel, id = c("SIM", "USUBJID"), group_by = c("SIM", "ARM"), metrics = "cmax")
  expect_identical(names(as.data.frame(fit))[1:4], c("profile_id", "SIM", "USUBJID", "ARM"))
  expect_equal(nrow(summary(fit)), 4L)
  # terminal_candidates() rebuilds the same keys.
  tc <- terminal_candidates(opnca(panel, id = c("SIM", "USUBJID"), metrics = "lambda_z"))
  expect_true("1|S01" %in% tc$profile_id)

  bad <- panel
  bad$SIM[3] <- NA
  expect_error(opnca(bad, id = c("SIM", "USUBJID"), metrics = "cmax"), "complete profile identity")
  expect_error(opnca(panel, id = c("SIM", "NOPE"), metrics = "cmax"), "not found")
})

test_that("composite keys escape the separator like the MCP PROFILE_KEY", {
  expect_identical(rust_composite_key(list(c("a|b", "x"), c("c\\d", "y"))), c("a\\|b|c\\\\d", "x|y"))
})

test_that("model-assisted estimates are summarised separately from observed-only ones", {
  root <- grouping_repo_root()
  skip_if(is.null(root), "Repo root with validation files not found")
  df <- read.csv(file.path(root, "validation", "censoring", "terminal_blq.csv"), stringsAsFactors = FALSE)
  df$CONC[is.na(df$CONC)] <- 0.0
  df$BLQ <- as.logical(df$BLQ)
  df$GROUP <- ifelse(as.integer(factor(df$USUBJID)) %% 2 == 0, "even", "odd")
  fit <- opnca(df, lloq = "LLOQ", blq = "BLQ", model = blq_model("censored_lognormal"),
               group_by = "GROUP", metrics = "lambda_z")
  s <- summary(fit)
  expect_true(all(c("observed_only", "model_assisted") %in% s$estimand))
  res <- as.data.frame(fit)
  for (e in unique(s$estimand)) {
    expect_equal(sum(s$n_profiles[s$estimand == e]), length(unique(res$profile_id[res$estimand == e])))
  }
})
