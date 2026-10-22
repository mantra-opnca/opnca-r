pk_hash_data <- function() {
  data.frame(
    USUBJID = c(rep("P1", 5), rep("P2", 5)),
    ACTUAL_TIME = c(0, 1, 2, 4, 8, 0, 1, 2, 4, 8),
    CONC = c(0, 10, 5, 2.5, 0.625, 0, 20, 10, 5, 1.25),
    DOSE = rep(100, 10),
    ROUTE = rep("extravascular", 10),
    stringsAsFactors = FALSE
  )
}

hashes <- function(data, ...) {
  df <- as.data.frame(opnca(data, metrics = c("cmax", "auclast"), ...))
  list(plan = unique(df$plan_hash), input = unique(df$input_hash))
}

test_that("results carry a plan hash and an input hash", {
  h <- hashes(pk_hash_data())
  expect_length(h$plan, 1)
  expect_length(h$input, 1)
  expect_match(h$plan, "^[0-9a-f]{64}$")
  expect_match(h$input, "^[0-9a-f]{64}$")
})

test_that("both engines report the same plan hash and input hash", {
  tensor <- hashes(pk_hash_data(), engine = "tensor")
  reference <- hashes(pk_hash_data(), engine = "reference")
  expect_identical(tensor, reference)
})

test_that("the input hash follows the data and the plan hash follows the specification", {
  base <- hashes(pk_hash_data())

  changed <- pk_hash_data()
  changed$CONC[3] <- changed$CONC[3] * 1.1
  data_changed <- hashes(changed)
  expect_false(identical(data_changed$input, base$input))
  expect_identical(data_changed$plan, base$plan)

  policy_changed <- hashes(pk_hash_data(), integration = "linear")
  expect_false(identical(policy_changed$plan, base$plan))
  expect_identical(policy_changed$input, base$input)
})
