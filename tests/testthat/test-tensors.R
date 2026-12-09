# opnca_tensors(): the R surface of the core analysis-tensor snapshot API
# (mantra-opnca/opnca#55, mantra-opnca/opnca-r#11). The tensorization and the BLQ /
# missingness policy live in the core; these tests check the contract R exposes.

# Profiles in non-sorted order (Z, A, M) with unsorted rows and uneven lengths:
# Z has predose / mid / terminal BLQ, A has a missing and an excluded interior row,
# M is short. Columns after sorting by time: Z = 0,1,2,4,8; A = 0,1,2,4; M = 1,2.
tensor_data <- function() {
  data.frame(
    USUBJID = c("Z", "Z", "Z", "Z", "Z", "A", "A", "A", "A", "M", "M"),
    ACTUAL_TIME = c(8, 0, 1, 2, 4, 0, 1, 2, 4, 1, 2),
    CONC = c(0, 0, 15.5, 0, 6.25, 0, 0, 9.75, 5.5, 12.5, 8.25),
    DOSE = 100,
    ROUTE = "oral",
    NOMINAL = c(8, 0, 1, 2, 4, 0, 1, 2, 4, 1, 2),
    LLOQ = c(rep(1, 5), rep(2, 4), 3, 3),
    BLQ = c(TRUE, TRUE, FALSE, TRUE, FALSE, rep(FALSE, 6)),
    MS = c(rep(FALSE, 6), TRUE, rep(FALSE, 4)),
    EX = c(rep(FALSE, 7), TRUE, rep(FALSE, 3)),
    stringsAsFactors = FALSE
  )
}

tens <- function(..., data = tensor_data()) {
  opnca_tensors(data, lloq = "LLOQ", blq = "BLQ", missing = "MS", excluded = "EX", ...)
}

test_that("a snapshot has explicit axes, coordinates, double tensors and logical masks", {
  x <- tens(stage = "input")
  expect_s3_class(x, "opnca_analysis_tensors")
  expect_identical(x$schema_version, "opnca-analysis-tensors/v1")
  expect_identical(x$stage, "input")
  expect_identical(x$axes, data.frame(name = c("profile", "time"), size = c(3L, 5L)))
  # Profile order is the order of first appearance, not sorted; time index is 1-based.
  expect_identical(x$coordinates$profile_id, c("Z", "A", "M"))
  expect_identical(x$coordinates$time_index, 1:5)
  expect_named(x$tensors, c("concentration", "actual_time", "lloq"))
  expect_named(x$masks, c("structural", "observed", "blq", "missing", "excluded"))
  for (m in x$tensors) {
    expect_type(m, "double")
    expect_identical(dim(m), c(3L, 5L))
    expect_identical(dimnames(m), list(c("Z", "A", "M"), paste0("t", 1:5)))
  }
  for (m in x$masks) {
    expect_type(m, "logical")
    expect_identical(dim(m), c(3L, 5L))
  }
  expect_identical(x$metadata$units$concentration, "ng/mL")
  expect_identical(x$metadata$layout, "DenseRectangular")
  expect_null(x$metadata$policies)
})

test_that("cells are aligned: unsorted rows land in time order and padding stays flagged", {
  x <- tens(stage = "input")
  conc <- unname(x$tensors$concentration)
  time <- unname(x$tensors$actual_time)
  expect_equal(conc[1, ], c(0, 15.5, 0, 6.25, 0))       # Z at 0, 1, 2, 4, 8
  expect_equal(time[1, ], c(0, 1, 2, 4, 8))
  expect_equal(time[2, 1:4], c(0, 1, 2, 4))
  expect_equal(conc[3, 1:2], c(12.5, 8.25))
  structural <- unname(x$masks$structural)
  expect_equal(rowSums(structural), c(0, 1, 3))          # uneven lengths: 5, 4, 2 observations
  expect_true(all(structural[3, 3:5]) && structural[2, 5] && !any(structural[1, ]))
  # Padding is not NA and is distinct from real missing / BLQ / excluded cells.
  expect_false(anyNA(conc))
  expect_equal(unname(x$masks$blq)[1, ], c(TRUE, FALSE, TRUE, FALSE, TRUE))
  expect_true(unname(x$masks$missing)[2, 2] && unname(x$masks$excluded)[2, 3])
  expect_false(any(unname(x$masks$missing)[structural]))
  expect_equal(unname(x$tensors$lloq)[3, 1:2], c(3, 3))
})

test_that("the prepared stage adds usable, barrier and blq_substituted and keeps the input intact", {
  both <- tens()
  expect_identical(both$stage, "both")
  expect_named(both$prepared$masks, c("structural", "observed", "blq", "missing", "excluded",
                                      "usable", "barrier", "blq_substituted"))
  expect_identical(both$prepared$metadata$policies$missingness, "exclude-and-bridge")
  expect_identical(both$prepared$metadata$policies$blq_predose, "zero")
  # The input state is never overwritten: Z's predose BLQ is still BLQ there ...
  expect_true(both$input$masks$blq["Z", "t1"])
  # ... but the prepared stage substituted it (default predose rule is zero) and says so.
  expect_false(both$prepared$masks$blq["Z", "t1"])
  expect_true(both$prepared$masks$blq_substituted["Z", "t1"])
  expect_true(both$prepared$masks$usable["Z", "t1"])
  # Default postdose / terminal rules exclude: neither is usable nor "substituted".
  expect_false(both$prepared$masks$usable["Z", "t3"] || both$prepared$masks$usable["Z", "t5"])
  expect_false(both$prepared$masks$blq_substituted["Z", "t3"])
  expect_identical(both$input$tensors, tens(stage = "input")$tensors)
  prov <- both$prepared$metadata$observation_provenance
  expect_identical(prov$profile_id, c("Z", "A", "M"))
  expect_equal(prov$structural_cells, c(0, 1, 3))
  expect_equal(prov$blq_cells[1], 3)
})

test_that("each deterministic BLQ substitution is visible in concentration and masks", {
  value_at_postdose <- function(rule) {
    p <- tens(stage = "prepared", blq_postdose = rule)$tensors$concentration["Z", "t3"]
    unname(p)
  }
  expect_equal(value_at_postdose("zero"), 0)
  expect_equal(value_at_postdose("half-lloq"), 0.5)
  expect_equal(value_at_postdose("lloq-over-sqrt2"), 1 / sqrt(2))
  excl <- tens(stage = "prepared", blq_postdose = "exclude")
  expect_true(excl$masks$excluded["Z", "t3"])
  expect_false(excl$masks$usable["Z", "t3"])
  sub <- tens(stage = "prepared", blq_postdose = "half-lloq")
  expect_true(sub$masks$blq_substituted["Z", "t3"] && sub$masks$usable["Z", "t3"])
  # A genuinely quantified cell is never marked as substituted.
  expect_false(sub$masks$blq_substituted["Z", "t2"])
})

test_that("bridge versus no-bridge changes only the barrier mask", {
  bridge <- tens(stage = "prepared", missingness = "exclude-and-bridge")
  nobridge <- tens(stage = "prepared", missingness = "exclude-no-bridge")
  # A's interior missing (t2) and excluded (t3) cells bridge by default ...
  expect_false(any(bridge$masks$barrier["A", c("t2", "t3")]))
  # ... and are barriers without bridging.
  expect_true(all(nobridge$masks$barrier["A", c("t2", "t3")]))
  # Structural padding is a barrier and never usable under both policies.
  for (p in list(bridge, nobridge)) {
    expect_true(all(p$masks$barrier["A", "t5"], p$masks$barrier["M", c("t3", "t4", "t5")]))
    expect_false(any(p$masks$usable[p$masks$structural]))
  }
  expect_identical(bridge$masks$usable, nobridge$masks$usable)
  expect_identical(nobridge$metadata$policies$missingness, "exclude-no-bridge")
})

test_that("optional tensors and field selection behave", {
  d <- tensor_data()
  x <- opnca_tensors(d, nominal_time = "NOMINAL", stage = "input", fields = c("nominal_time", "blq"))
  expect_named(x$tensors, "nominal_time")
  expect_named(x$masks, "blq")
  expect_equal(unname(x$tensors$nominal_time)[1, ], c(0, 1, 2, 4, 8))

  # A prepared-only field with stage = "both" appears only in the prepared snapshot.
  b <- tens(fields = c("usable", "concentration"))
  expect_named(b$input$tensors, "concentration")
  expect_length(b$input$masks, 0L)
  expect_named(b$prepared$masks, "usable")
  expect_identical(b$prepared$tensors$concentration, tens(stage = "prepared")$tensors$concentration)
})

test_that("tensor and reference engines return identical snapshots", {
  strip <- function(x) {
    for (s in c("input", "prepared")) x[[s]]$metadata$engine <- NULL
    x$call_args <- NULL
    x
  }
  a <- strip(tens(engine = "tensor", blq_postdose = "half-lloq", missingness = "exclude-no-bridge"))
  b <- strip(tens(engine = "reference", blq_postdose = "half-lloq", missingness = "exclude-no-bridge"))
  expect_identical(a, b)
})

test_that("bad requests fail with clear errors", {
  d <- tensor_data()
  expect_error(tens(fields = "bogus"), "unknown tensor field")
  expect_error(opnca_tensors(d, stage = "input", fields = "nominal_time"), "does not carry it")
  expect_error(opnca_tensors(d, stage = "input", fields = "usable"), "unknown tensor field")
  expect_error(opnca_tensors(d, missingness = "multiple-imputation"), "should be one of")
  expect_error(opnca_tensors(d[0, ]), "at least one row")
  expect_error(opnca_tensors(d, concentration = "NOPE"), "not found in data")
  expect_error(opnca_tensors(d, route = "NOPE"), "route column 'NOPE' not found")
  d$ROUTE <- "intravascular"
  expect_error(opnca_tensors(d), "unrecognised value")
  expect_error(opnca_tensors(tensor_data(), output = c("a", "b")), "single file path")
  expect_error(opnca_tensors(tensor_data(), blq_predose = "nonsense"), "expected exclude")
  expect_error(write_opnca_tensors(list(), tempfile()), "opnca_analysis_tensors")
})

test_that("print() summarises and as.data.frame() is a lossless, aligned long form", {
  x <- tens()
  expect_output(print(x), "opnca-analysis-tensors/v1 \\| stage: prepared")
  expect_output(print(x), "axes: profile = 3, time = 5")
  expect_output(print(x), "policies: BLQ predose = zero")
  df <- as.data.frame(tens(stage = "prepared"))
  expect_identical(nrow(df), 15L)
  expect_identical(df$profile_id, rep(c("Z", "A", "M"), times = 5))
  expect_identical(df$time_index, rep(1:5, each = 3))
  expect_type(df$structural, "logical")
  expect_type(df$concentration, "double")
  # Every row's cell equals the matrix cell it names.
  p <- tens(stage = "prepared")
  for (r in seq_len(nrow(df))) {
    expect_identical(df$concentration[r], unname(p$tensors$concentration[df$profile_id[r], df$time_index[r]]))
    expect_identical(df$usable[r], unname(p$masks$usable[df$profile_id[r], df$time_index[r]]))
  }
  both <- as.data.frame(tens())
  expect_true(all(c("input_blq", "prepared_blq", "prepared_usable") %in% names(both)))
  expect_false("input_usable" %in% names(both))
  expect_identical(nrow(both), 15L)
})

test_that("output writes the core's .npz + manifest, and write_opnca_tensors() reproduces it", {
  skip_if_not_installed("jsonlite")
  f <- tempfile(fileext = ".npz")
  x <- tens(output = f)
  expect_true(file.exists(f))
  expect_identical(x$export$npz, f)
  m <- jsonlite::fromJSON(x$export$manifest, simplifyVector = FALSE)
  expect_identical(m$schema_version, "opnca-analysis-tensors/v1")
  expect_identical(m$data_basis, "conventional")
  expect_identical(m$engine, "tensor")
  expect_identical(vapply(m$snapshots, `[[`, "", "stage"), c("input", "prepared"))
  expect_identical(unlist(m$snapshots[[1]]$coordinates$profile_id), c("Z", "A", "M"))
  members <- utils::unzip(f, list = TRUE)$Name
  expect_true(all(c("input__concentration.npy", "prepared__usable.npy",
                    "prepared__blq_substituted.npy") %in% members))
  listed <- unlist(lapply(m$snapshots, function(s) vapply(s$arrays, `[[`, "", "name")))
  expect_setequal(sub("\\.npy$", "", members), listed)
  # The export is deterministic, so re-running it through write_opnca_tensors() matches.
  g <- tempfile(fileext = ".npz")
  paths <- write_opnca_tensors(tens(), g)
  expect_identical(unname(unlist(paths)), c(g, sub("\\.npz$", ".manifest.json", g)))
  expect_identical(readBin(f, "raw", 1e6), readBin(g, "raw", 1e6))
})

test_that("NumPy sees the same [profile, time] cells with the same dtypes and order", {
  # reticulate may find, or offer to download, a Python: not on CRAN (opnca-r#12)
  skip_on_cran()
  skip_if_not_installed("reticulate")
  skip_if_not(reticulate::py_module_available("numpy"), "numpy is not available")
  x <- tens(stage = "prepared")
  np <- as_numpy(x)
  expect_identical(np$profile_id, c("Z", "A", "M"))
  expect_identical(np$time_index, 0:4)
  expect_identical(np$stage, "prepared")
  conc <- np$arrays$concentration
  usable <- np$arrays$usable
  expect_identical(unlist(reticulate::py_to_r(conc$shape)), c(3L, 5L))
  expect_identical(reticulate::py_to_r(conc$dtype$name), "float64")
  expect_identical(reticulate::py_to_r(usable$dtype$name), "bool")
  expect_true(reticulate::py_to_r(conc$flags$c_contiguous))
  reticulate::py_run_string("def opnca_cell(a, i, j): return a[i, j].item()")
  cell <- reticulate::py$opnca_cell
  # Indexed cells agree on both sides (0-based in Python, 1-based in R), so a transpose
  # or a row/column mix-up would fail here rather than only changing the shape.
  for (i in 0:2) for (j in 0:4) {
    expect_identical(cell(conc, i, j), unname(x$tensors$concentration[i + 1L, j + 1L]))
    expect_identical(cell(usable, i, j), unname(x$masks$usable[i + 1L, j + 1L]))
  }
  f <- as_numpy(x, order = "F")$arrays$concentration
  expect_true(reticulate::py_to_r(f$flags$f_contiguous))
  expect_identical(cell(f, 1L, 2L), unname(x$tensors$concentration[2, 3]))
  expect_identical(reticulate::py_to_r(as_numpy(x, dtype = "float32")$arrays$concentration$dtype$name), "float32")
  expect_named(as_numpy(tens()), c("input", "prepared"))
  expect_error(as_numpy(list()), "opnca_analysis_tensors")
})

test_that("the exported .npz loads in NumPy with matching names, dtypes and values", {
  # reticulate may find, or offer to download, a Python: not on CRAN (opnca-r#12)
  skip_on_cran()
  skip_if_not_installed("reticulate")
  skip_if_not(reticulate::py_module_available("numpy"), "numpy is not available")
  f <- tempfile(fileext = ".npz")
  x <- tens(output = f)
  np <- reticulate::import("numpy", convert = FALSE)
  z <- np$load(f, allow_pickle = FALSE)
  on.exit(z$close(), add = TRUE)
  files <- sort(unlist(reticulate::py_to_r(z$files)))
  expect_true("prepared__concentration" %in% files)
  for (stg in c("input", "prepared")) {
    for (nm in names(x[[stg]]$tensors)) {
      arr <- reticulate::py_to_r(z$get(paste0(stg, "__", nm)))
      expect_identical(dim(arr), dim(x[[stg]]$tensors[[nm]]))
      expect_equal(unname(arr), unname(x[[stg]]$tensors[[nm]]))
    }
    for (nm in names(x[[stg]]$masks)) {
      arr <- reticulate::py_to_r(z$get(paste0(stg, "__", nm)))
      expect_identical(unname(arr), unname(x[[stg]]$masks[[nm]]))
    }
  }
  expect_identical(reticulate::py_to_r(z$get("input__concentration")$dtype$name), "float64")
  expect_identical(reticulate::py_to_r(z$get("prepared__usable")$dtype$name), "bool")
})
