test_that("opnca handles infusion_duration for iv-infusion route", {
  infusion_data <- data.frame(
    USUBJID = rep("P1", 6),
    ACTUAL_TIME = c(0, 0.5, 1.0, 2.0, 4.0, 8.0),
    CONC = c(0, 50, 100, 60, 30, 7.5),
    DOSE = rep(500, 6),
    ROUTE = rep("iv-infusion", 6),
    INF_DUR = rep(1.0, 6),
    stringsAsFactors = FALSE
  )

  fit <- opnca(
    infusion_data,
    infusion_duration = "INF_DUR",
    engine = "tensor",
    metrics = c("cmax", "tmax", "auclast", "lambda_z", "half_life")
  )
  df <- as.data.frame(fit)

  expect_s3_class(fit, "opnca_fit")
  expect_equal(df$value[df$metric == "cmax"], 100.0)
  expect_equal(df$value[df$metric == "tmax"], 1.0)
})
