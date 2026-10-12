opnca_native_frame <- function() {
  data.frame(
    USUBJID = c("S1", "S1", "S2"),
    ACTUAL_TIME = c(0, 1, 0),
    CONC = c(0, 5.1, 0),
    DOSE = c(100, 100, 100),
    ROUTE = c("extravascular", "extravascular", "iv_bolus"),
    NOMINAL_TIME = c(0, 1, 0),
    INF_DUR = c(NA_real_, NA_real_, NA_real_),
    LLOQ = c(0.05, 0.05, 0.05),
    BLQ = c(0, 0, 0),
    MISSING = c(0, 0, 0),
    EXCLUDED = c(0, 0, 0),
    stringsAsFactors = FALSE
  )
}

adam_pc_ex_frame <- function() {
  data.frame(
    USUBJID = c("S1", "S1"),
    PCELTM = c(0, 1),
    PCSTRESN = c(0, 5.1),
    PCSTRESU = c("ng/mL", "ng/mL"),
    EXDOSE = c(100, 100),
    EXDOSU = c("mg", "mg"),
    EXROUTE = c("ORAL", "ORAL"),
    stringsAsFactors = FALSE
  )
}

nonmem_frame <- function() {
  data.frame(
    ID = c(1, 1),
    TIME = c(0, 1),
    DV = c(0, 5.1),
    AMT = c(100, NA),
    EVID = c(1, 0),
    CMT = c(1, 2),
    MDV = c(1, 0),
    stringsAsFactors = FALSE
  )
}

test_that("check_data_format detects an opnca-native frame with no issues", {
  report <- check_data_format(opnca_native_frame())

  expect_s3_class(report, "opnca_format_report")
  expect_identical(report$standard_detected, "opnca")
  expect_equal(report$candidates$score[report$candidates$standard == "opnca"], 1)
  expect_true(all(report$columns$present))
  expect_true(all(report$columns$dtype_ok))
  expect_identical(report$issues, character(0))
  expect_equal(nrow(report$units), 0)
})

test_that("check_data_format detects an ADaM PC/EX frame and echoes units verbatim", {
  report <- check_data_format(adam_pc_ex_frame())

  expect_identical(report$standard_detected, "adam")
  expect_true(report$candidates$score[report$candidates$standard == "adam"] > report$candidates$score[report$candidates$standard == "opnca"])

  conc_units <- report$units$unit_value_found[report$units$role == "concentration"]
  dose_units <- report$units$unit_value_found[report$units$role == "dose"]
  expect_identical(conc_units, "ng/mL")
  expect_identical(dose_units, "mg")

  expect_true(any(grepl("no single required elapsed-time column", report$issues)))
  expect_true(any(grepl("no boolean BLQ column", report$issues)))
})

test_that("check_data_format detects a NONMEM-style frame and flags structural gaps", {
  report <- check_data_format(nonmem_frame())

  expect_identical(report$standard_detected, "nonmem")
  expect_true(any(grepl("EVID==1 dosing-event rows", report$issues)))
  expect_true(any(grepl("no standard route column", report$issues)))
})

test_that("NONMEM infusion duration maps to DUR, never to RATE (opnca-r#14)", {
  with_dur <- nonmem_frame()
  with_dur$DUR <- c(1, NA)
  report <- check_data_format(with_dur, standard = "nonmem")
  row <- report$columns[report$columns$role == "infusion_duration", ]
  expect_identical(row$found_column, "DUR")
  expect_true(row$present)
  # NONMEM has no route column, so suggest_opnca_args() warns about it (expected).
  suppressWarnings(args <- suggest_opnca_args(report))
  expect_identical(args$infusion_duration, "DUR")
  expect_false(any(grepl("RATE", report$issues)))

  # RATE is an amount/time infusion rate, not a duration: it must not be picked up as
  # one, and the report should say why instead of staying silent.
  with_rate <- nonmem_frame()
  with_rate$RATE <- c(50, NA)
  report <- check_data_format(with_rate, standard = "nonmem")
  row <- report$columns[report$columns$role == "infusion_duration", ]
  expect_true(is.na(row$found_column))
  expect_false(row$present)
  suppressWarnings(args <- suggest_opnca_args(report))
  expect_null(args$infusion_duration)
  expect_true(any(grepl("'RATE' but no 'DUR'.*not a duration", report$issues)))
  expect_true(any(grepl("AMT / RATE", report$issues)))

  # With both present DUR wins and there is nothing to warn about.
  both <- with_rate
  both$DUR <- c(2, NA)
  report <- check_data_format(both, standard = "nonmem")
  expect_identical(
    report$columns$found_column[report$columns$role == "infusion_duration"], "DUR"
  )
  expect_false(any(grepl("RATE", report$issues)))
})

test_that("check_data_format falls back to a role's second candidate column", {
  frame <- data.frame(
    USUBJID = "S1", PCDTC = "2024-01-01T08:00", PCSTRESN = 1.2,
    stringsAsFactors = FALSE
  )
  report <- check_data_format(frame, standard = "adam")
  time_row <- report$columns[report$columns$role == "time", ]
  expect_identical(time_row$found_column, "PCDTC")
})

test_that("check_data_format reports unknown for a completely unmatched frame", {
  report <- check_data_format(data.frame())

  expect_true(is.na(report$standard_detected))
  expect_equal(nrow(report$candidates), 3)
  expect_true(all(report$candidates$score == 0))
})

test_that("check_data_format reports ambiguity, not a silent tie-break, when standards tie", {
  report <- check_data_format(data.frame(USUBJID = character(0)))

  expect_true(is.na(report$standard_detected))
  top_score <- report$candidates$score[1]
  expect_true(top_score > 0)
  tied <- report$candidates$standard[report$candidates$score == top_score]
  expect_gte(length(tied), 2)
  expect_true(all(c("opnca", "adam") %in% tied))
})

test_that("check_data_format accepts an explicit standard argument", {
  report <- check_data_format(opnca_native_frame(), standard = "adam")

  expect_identical(report$standard_detected, "adam")
  expect_error(check_data_format(opnca_native_frame(), standard = "bogus"))
})

test_that("check_data_format flags a dtype mismatch on a present column", {
  bad <- data.frame(
    USUBJID = "S1",
    ACTUAL_TIME = "not-numeric",
    CONC = 1.0,
    stringsAsFactors = FALSE
  )
  report <- check_data_format(bad, standard = "opnca")

  time_row <- report$columns[report$columns$role == "time", ]
  expect_false(time_row$dtype_ok)
  expect_true(any(grepl("does not look like the expected numeric type", report$issues)))
})

test_that("check_data_format truncates long sample values", {
  long_route <- paste(rep("x", 60), collapse = "")
  frame <- data.frame(
    USUBJID = "S1", ACTUAL_TIME = 0, CONC = 0, DOSE = 1, ROUTE = long_route,
    stringsAsFactors = FALSE
  )
  report <- check_data_format(frame, standard = "opnca")
  route_sample <- report$columns$sample_value[report$columns$role == "route"]
  expect_true(nchar(route_sample) <= 40)
  expect_true(grepl("\\.\\.\\.$", route_sample))
})

test_that("check_data_format rejects non-data-frame input", {
  expect_error(check_data_format(list(a = 1)))
})

test_that("check_data_format is opt-in and opnca() never calls it", {
  expect_false("check_data_format" %in% all.names(body(opnca)))
})

test_that("suggest_opnca_args round-trips theoph_sample.csv through opnca()", {
  theoph <- read.csv(system.file("extdata", "theoph_sample.csv", package = "opnca"))
  report <- check_data_format(theoph)

  expect_silent(args <- suggest_opnca_args(report))
  expect_identical(
    args[order(names(args))],
    list(concentration = "CONC", dose = "DOSE", id = "USUBJID", route = "ROUTE", time = "ACTUAL_TIME")
  )

  fit_direct <- opnca(theoph, metrics = c("cmax", "auclast"))
  fit_suggested <- do.call(opnca, c(list(data = theoph, metrics = c("cmax", "auclast")), args))

  expect_equal(as.data.frame(fit_direct), as.data.frame(fit_suggested))
})

test_that("suggest_opnca_args warns once per missing required role and omits optional gaps silently", {
  frame <- data.frame(ACTUAL_TIME = 0, CONC = 1, stringsAsFactors = FALSE)
  report <- check_data_format(frame, standard = "opnca")

  # id and route are both required and both absent from `frame`.
  expect_warning(
    expect_warning(args <- suggest_opnca_args(report), "id"),
    "route"
  )
  expect_false("id" %in% names(args))
  expect_false("route" %in% names(args))
  expect_false("dose" %in% names(args))
  expect_identical(args$time, "ACTUAL_TIME")
  expect_identical(args$concentration, "CONC")
})

test_that("suggest_opnca_args rejects a non-report input", {
  expect_error(suggest_opnca_args(list(columns = data.frame())))
})

test_that("print.opnca_format_report renders without error for both empty and non-empty units/issues", {
  native_report <- check_data_format(opnca_native_frame())
  expect_invisible(print(native_report))
  native_output <- capture.output(print(native_report))
  expect_true(any(grepl("No issues found", native_output)))
  expect_false(any(grepl("Units found", native_output)))

  adam_report <- check_data_format(adam_pc_ex_frame())
  adam_output <- capture.output(print(adam_report))
  expect_true(any(grepl("Units found", adam_output)))
  expect_true(any(grepl("Issues:", adam_output)))

  ambiguous_report <- check_data_format(data.frame())
  ambiguous_output <- capture.output(print(ambiguous_report))
  expect_true(any(grepl("ambiguous/unknown", ambiguous_output)))
})
