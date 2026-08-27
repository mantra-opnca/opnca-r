# Test script for R bioequivalence and outlier detection capabilities
library(opnca)

cat("=== Testing R Bioequivalence Capabilities ===\n")
csv_path <- "/Users/jprybylski/.gemini/antigravity-cli/brain/de722054-1094-47bd-850e-115872974797/scratch/test_study.csv"
data <- read.csv(csv_path)

be_fit <- opnca_bioequivalence(
  data = data,
  design = "2x2",
  period = "PERIOD",
  treatment = "TREATMENT",
  sequence = "SEQUENCE",
  subject = "USUBJID",
  metrics = c("auclast", "cmax"),
  joint = TRUE,
  bootstrap = TRUE,
  bootstrap_replicates = 500L,
  sensitivity = TRUE,
  engine = "tensor"
)

cat("Print opnca_be object:\n")
print(be_fit)

df_be <- as.data.frame(be_fit)
stopifnot(nrow(df_be) == 2)
stopifnot(all(df_be$is_be_regulatory == TRUE))
stopifnot(!is.null(be_fit$joint))
stopifnot(isTRUE(be_fit$joint$joint_passed))
stopifnot(!is.null(be_fit$bootstrap))
stopifnot(nrow(be_fit$bootstrap) == 2)
stopifnot(!is.null(be_fit$sensitivity))
stopifnot(nrow(be_fit$sensitivity) > 0)
cat("Bioequivalence tests PASSED cleanly!\n\n")

cat("=== Testing R Outlier Screening Capabilities ===\n")
rules <- point_outlier_rules(
  zscore = 3.0,
  mad = 3.0,
  iqr = 1.5,
  dixon_alpha = 0.05,
  grubbs_alpha = 0.05,
  max_curvature = 50.0
)

outliers <- screen_outliers(
  data = data,
  rules = rules,
  trajectory_quantile = 0.90,
  metrics = c("auclast", "cmax"),
  loto_sensitivity = TRUE,
  engine = "tensor"
)

cat("Print opnca_outliers object:\n")
print(outliers)

stopifnot(is.data.frame(outliers$observation_outliers))
stopifnot(is.data.frame(outliers$trajectory_outliers))
stopifnot(is.data.frame(outliers$metric_outliers))
stopifnot(is.data.frame(outliers$sensitivity_leverage))
cat("Outlier screening tests PASSED cleanly!\n")
