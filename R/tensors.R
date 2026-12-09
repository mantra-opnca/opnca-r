#' Retrieve the aligned analysis tensors
#'
#' Returns the exact `[profile, time]` tensors an analysis consumes: concentration,
#' actual time, optional nominal time and LLOQ, and the orthogonal observation-state
#' masks. Use it to inspect what entered a calculation, to build QC or plots without
#' re-deriving the alignment, or to hand the same aligned data to NumPy, PyTorch or
#' TensorFlow (see [as_numpy()]).
#'
#' The function makes one batch-level Rust call into the core's analysis-tensor
#' snapshot API (schema `opnca-analysis-tensors/v1`, the same one behind
#' `opnca tensors`); R neither builds the padded tensors nor reimplements the BLQ and
#' missingness policies. It computes no NCA metrics.
#'
#' @section Stages:
#' * `"input"`: the batch as parsed and aligned, before any BLQ or missingness policy.
#' * `"prepared"`: the exact batch after the requested policies, plus the derived masks
#'   `usable` (cells reductions may read), `barrier` (cells that break an integration or
#'   terminal segment: structural padding always, `excluded`/`missing` cells only under
#'   `"exclude-no-bridge"`) and `blq_substituted` (BLQ cells that received a deterministic
#'   substitution value in `concentration`, so a substituted value cannot be mistaken
#'   for an originally quantified one).
#' * `"both"` (default): a list with `input` and `prepared` snapshots. The input state
#'   is never overwritten by the prepared one.
#'
#' @section What is in a snapshot:
#' Numeric tensors (`concentration`, `actual_time`, and when supplied `nominal_time`
#' and `lloq`) are double matrices; masks (`structural`, `observed`, `blq`, `missing`,
#' `excluded`, and at the prepared stage `usable`, `barrier`, `blq_substituted`) are
#' logical matrices. Rows follow the order in which profile ids first appear in `data`;
#' columns are the padded time position of each profile's observations sorted by
#' actual time. Structural padding is kept and flagged by `structural` - it is not
#' compacted away and not replaced by `NA`, so it stays distinguishable from genuinely
#' `missing`, `blq` and `excluded` cells. `dimnames` carry the profile ids and
#' `t1`, `t2`, ... position labels; `coordinates` and `axes` carry the same
#' information explicitly (`time_index` is 1-based here and 0-based in the exported
#' manifest).
#'
#' Only conventional, observed-only data are represented. Censored-likelihood and
#' multiple-imputation tensors are a different estimand and are not part of this
#' schema, so `missingness = "multiple-imputation"` is an error.
#'
#' @section Memory:
#' Each requested field is copied once from the Rust batch into an R matrix (8 bytes
#' per cell for doubles, 4 bytes for logicals in R). Fields you do not request in
#' `fields` are never copied, so select only what you need for large batches. The
#' export is one batch; it does not use `opnca()`'s profile chunking.
#'
#' @inheritParams opnca
#' @param id Name of the column in `data` that identifies a profile.
#' @param stage `"both"` (default), `"input"` or `"prepared"`; see the Stages section.
#' @param fields Optional character vector of field names to return (for example
#'   `c("concentration", "usable")`). `NULL` (default) returns every field available at
#'   the stage. A prepared-only field requested with `stage = "both"` appears only in
#'   the prepared snapshot; an unknown field, or an optional field the data do not carry
#'   (e.g. `nominal_time` without a `nominal_time` column), is an error.
#' @param missingness `"exclude-and-bridge"` (default) or `"exclude-no-bridge"`.
#' @param engine `"tensor"` (default) or `"reference"`; the engine that prepares the
#'   `prepared` stage. The two are implemented independently and return identical
#'   snapshots.
#' @param output Optional path of an `.npz` file. When given, the core writes the
#'   portable export - the same uncompressed `.npz` (named `f64`/`bool` arrays such as
#'   `prepared__concentration`, no pickled arrays) and `<stem>.manifest.json` that
#'   `opnca tensors` writes - in addition to returning the R object. The manifest from R
#'   has no input-file path or checksum, since R passes a data frame rather than a file.
#' @return An `opnca_analysis_tensors` object. With `stage = "input"` or `"prepared"`
#'   it is one snapshot: a list with `schema_version`, `stage`, `axes` (a data frame of
#'   axis names and sizes), `coordinates` (`profile_id`, `time_index`), `tensors`
#'   (double matrices), `masks` (logical matrices) and `metadata` (`units`, `layout`,
#'   `route`, `dose`, and for the prepared stage `policies` and per-profile
#'   `observation_provenance` counts). With `stage = "both"` it is a list with `input`
#'   and `prepared` snapshots. If `output` was given, `export` holds the written paths.
#' @seealso [as_numpy()] for NumPy arrays, [write_opnca_tensors()] for the portable
#'   export, and the "Analysis tensors" article.
#' @examples
#' cohort <- read.csv(system.file("extdata", "cohort_sample.csv", package = "opnca"))
#' x <- opnca_tensors(cohort, stage = "prepared", fields = c("concentration", "usable"))
#' x
#' x$tensors$concentration[1:3, 1:5]
#' head(as.data.frame(x))
#' @export
opnca_tensors <- function(data,
                          id = "USUBJID",
                          time = "ACTUAL_TIME",
                          nominal_time = NULL,
                          concentration = "CONC",
                          dose = "DOSE",
                          route = "ROUTE",
                          lloq = NULL,
                          blq = NULL,
                          missing = NULL,
                          excluded = NULL,
                          blq_predose = "zero",
                          blq_postdose = "exclude",
                          blq_terminal = "exclude",
                          missingness = c("exclude-and-bridge", "exclude-no-bridge"),
                          engine = c("tensor", "reference"),
                          stage = c("both", "input", "prepared"),
                          fields = NULL,
                          output = NULL,
                          units = opnca_units()) {
  units <- .opnca_check_units(units)
  missingness <- match.arg(missingness)
  engine <- match.arg(engine)
  stage <- match.arg(stage)
  if (!is.null(fields) && (!is.character(fields) || anyNA(fields))) {
    stop("`fields` must be NULL or a character vector of field names", call. = FALSE)
  }
  if (!is.null(output) && (!is.character(output) || length(output) != 1L || is.na(output) || !nzchar(output))) {
    stop("`output` must be NULL or a single file path (ending in .npz)", call. = FALSE)
  }
  if (!is.data.frame(data) || nrow(data) == 0L) {
    stop("`data` must be a data frame with at least one row", call. = FALSE)
  }
  wanted <- c(id, time, concentration, dose, lloq, nominal_time, blq, missing, excluded)
  absent <- setdiff(wanted, names(data))
  if (length(absent) > 0L) {
    stop("column(s) not found in data: ", paste0("'", absent, "'", collapse = ", "), call. = FALSE)
  }
  .opnca_check_route(data, route, id, time, excluded)
  optional <- .opnca_optional_columns(
    data,
    lloq = lloq, nominal_time = nominal_time, blq = blq, missing = missing, excluded = excluded
  )
  stages <- if (identical(stage, "both")) c("input", "prepared") else stage
  output_path <- if (is.null(output)) NULL else path.expand(output)

  raw <- rust_tensors(
    ids = as.character(data[[id]]),
    actual_time = as.double(data[[time]]),
    concentration = as.double(data[[concentration]]),
    dose = as.double(data[[dose]]),
    route = as.character(data[[route]]),
    lloq = optional$lloq,
    nominal_time = optional$nominal_time,
    blq = optional$blq,
    missing = optional$missing,
    excluded = optional$excluded,
    blq_predose = blq_predose,
    blq_postdose = blq_postdose,
    blq_terminal = blq_terminal,
    missingness = missingness,
    stages = stages,
    fields = fields,
    engine = engine,
    output = output_path,
    concentration_unit = units$concentration,
    time_unit = units$time,
    dose_unit = units$dose
  )

  snapshots <- lapply(raw, .opnca_tensors_snapshot, engine = engine)
  manifest <- attr(raw, "manifest_path")
  result <- if (identical(stage, "both")) {
    structure(
      list(schema_version = snapshots$input$schema_version, stage = "both",
           input = snapshots$input, prepared = snapshots$prepared),
      class = "opnca_analysis_tensors"
    )
  } else {
    snapshots[[1L]]
  }
  if (!is.null(output_path)) {
    result$export <- list(npz = output_path, manifest = manifest)
  }
  result$call_args <- list(
    data = data, id = id, time = time, nominal_time = nominal_time,
    concentration = concentration, dose = dose, route = route, lloq = lloq,
    blq = blq, missing = missing, excluded = excluded,
    blq_predose = blq_predose, blq_postdose = blq_postdose,
    blq_terminal = blq_terminal, missingness = missingness, engine = engine,
    stage = stage, fields = fields, units = units
  )
  result
}

# Turn the Rust half's flat per-stage list into the documented snapshot: matrices with
# dimnames, split into numeric tensors and logical masks by their core dtype.
.opnca_tensors_snapshot <- function(raw, engine) {
  n_time <- raw$n_time
  profile_id <- raw$profile_id
  labels <- paste0("t", seq_len(n_time))
  with_dimnames <- function(m) {
    dimnames(m) <- list(profile_id, labels)
    m
  }
  tensors <- lapply(raw$tensors, with_dimnames)
  is_mask <- vapply(raw$dtypes, identical, logical(1), "bool")
  provenance <- if (is.null(raw$observation_provenance)) {
    NULL
  } else {
    as.data.frame(c(list(profile_id = profile_id), raw$observation_provenance),
                  stringsAsFactors = FALSE)
  }
  structure(
    list(
      schema_version = raw$schema_version,
      stage = raw$stage,
      axes = data.frame(name = c("profile", "time"),
                        size = c(length(profile_id), n_time),
                        stringsAsFactors = FALSE),
      coordinates = list(profile_id = profile_id, time_index = seq_len(n_time)),
      tensors = tensors[!is_mask],
      masks = tensors[is_mask],
      metadata = list(
        units = raw$units,
        layout = raw$layout,
        route = raw$route,
        dose = raw$dose,
        policies = raw$policies,
        observation_provenance = provenance,
        engine = engine
      )
    ),
    class = "opnca_analysis_tensors"
  )
}

.opnca_tensors_snapshots <- function(x) {
  if (identical(x$stage, "both")) list(input = x$input, prepared = x$prepared) else stats::setNames(list(x), x$stage)
}

#' @rdname opnca_tensors
#' @param x An `opnca_analysis_tensors` object.
#' @param ... Passed to `print()`/`as.data.frame()` methods; currently unused.
#' @export
#' @method print opnca_analysis_tensors
print.opnca_analysis_tensors <- function(x, ...) {
  for (snap in .opnca_tensors_snapshots(x)) {
    cat("<opnca_analysis_tensors> ", snap$schema_version, " | stage: ", snap$stage, "\n", sep = "")
    cat("axes: profile = ", snap$axes$size[1L], ", time = ", snap$axes$size[2L], "  (matrices are [profile, time])\n", sep = "")
    if (length(snap$tensors)) {
      cat("tensors (double): ", paste(names(snap$tensors), collapse = ", "), "\n", sep = "")
    }
    if (length(snap$masks)) {
      counts <- vapply(snap$masks, function(m) sum(m), numeric(1))
      cat("masks (logical, TRUE cells): ",
          paste0(names(counts), " = ", format(counts, trim = TRUE), collapse = ", "), "\n", sep = "")
    }
    u <- snap$metadata$units
    cat("units: concentration = ", u$concentration, ", time = ", u$time, ", dose = ", u$dose,
        " | layout: ", snap$metadata$layout, "\n", sep = "")
    p <- snap$metadata$policies
    if (!is.null(p)) {
      cat("policies: BLQ predose = ", p$blq_predose, ", postdose = ", p$blq_postdose,
          ", terminal = ", p$blq_terminal, "; missingness = ", p$missingness, "\n", sep = "")
    }
    cat("profiles: ", paste(utils::head(snap$coordinates$profile_id, 5L), collapse = ", "),
        if (length(snap$coordinates$profile_id) > 5L) ", ..." else "", "\n\n", sep = "")
  }
  invisible(x)
}

#' @rdname opnca_tensors
#' @details `as.data.frame()` gives a lossless long form for inspection: one row per
#'   `profile x time` position with `profile_id`, `time_index` and one column per
#'   tensor and mask (masks stay logical; nothing is turned into `NA`). With
#'   `stage = "both"` the columns are prefixed `input_` and `prepared_`. The matrix
#'   form remains canonical for machine-learning use, because it keeps the shape and
#'   the mask alignment.
#' @export
#' @method as.data.frame opnca_analysis_tensors
as.data.frame.opnca_analysis_tensors <- function(x, ...) {
  long <- function(snap, prefix = "") {
    n <- snap$axes$size[1L]
    t <- snap$axes$size[2L]
    out <- data.frame(
      profile_id = rep(snap$coordinates$profile_id, times = t),
      time_index = rep(snap$coordinates$time_index, each = n),
      stringsAsFactors = FALSE
    )
    # as.vector() on a matrix is column-major: all profiles at time 1, then time 2, ...
    cells <- c(snap$tensors, snap$masks)
    for (name in names(cells)) {
      out[[paste0(prefix, name)]] <- as.vector(cells[[name]])
    }
    out
  }
  if (identical(x$stage, "both")) {
    a <- long(x$input, "input_")
    b <- long(x$prepared, "prepared_")
    cbind(a, b[setdiff(names(b), c("profile_id", "time_index"))])
  } else {
    long(x)
  }
}

#' Convert analysis tensors to NumPy arrays
#'
#' Converts the matrices of an [opnca_tensors()] result to named NumPy arrays through
#' \pkg{reticulate}, keeping the `[profile, time]` axes in place: nothing is silently
#' transposed, and `float64`/`bool` are retained unless you cast deliberately.
#'
#' R matrices are column-major and 1-based; NumPy arrays can be row-major (`"C"`, the
#' default here) or column-major (`"F"`) and are 0-based. With `order = "C"` the array
#' element `a[i, j]` (0-based) is the R element `m[i + 1, j + 1]`, and the array has
#' shape `(profiles, time)`. Row `i` is the `i`-th profile in
#' `coordinates$profile_id`; the 0-based `time_index` returned for Python is the column
#' index. The "Analysis tensors" article shows PyTorch and TensorFlow tensors built from
#' these arrays.
#'
#' Neither Python, PyTorch nor TensorFlow is a dependency of this package;
#' \pkg{reticulate} (and a Python with NumPy) is needed only for this helper.
#'
#' @param x An `opnca_analysis_tensors` object from [opnca_tensors()].
#' @param order Memory order of the NumPy arrays, `"C"` (default) or `"F"`.
#' @param dtype Dtype for the numeric tensors, `"float64"` (default). Masks are always
#'   `bool`. Casting to `"float32"` for model training is your decision, not made
#'   implicitly.
#' @return For one snapshot, a list with `arrays` (named NumPy arrays), `profile_id`,
#'   `time_index` (0-based), `stage`, and `schema_version`; for `stage = "both"`, a list
#'   of two such lists named `input` and `prepared`.
#' @examplesIf interactive() && requireNamespace("reticulate", quietly = TRUE)
#' # Needs a Python with NumPy, which reticulate may offer to install.
#' cohort <- read.csv(system.file("extdata", "cohort_sample.csv", package = "opnca"))
#' x <- opnca_tensors(cohort, stage = "prepared")
#' np <- as_numpy(x)
#' np$arrays$concentration$shape
#' @seealso [opnca_tensors()]
#' @export
as_numpy <- function(x, order = c("C", "F"), dtype = "float64") {
  if (!inherits(x, "opnca_analysis_tensors")) {
    stop("`x` must be an opnca_analysis_tensors object from opnca_tensors()", call. = FALSE)
  }
  if (!requireNamespace("reticulate", quietly = TRUE)) {
    stop("as_numpy() needs the 'reticulate' package (and a Python with NumPy); ",
         "install it with install.packages(\"reticulate\")", call. = FALSE)
  }
  order <- match.arg(order)
  one <- function(snap) {
    plain <- function(m) {
      dimnames(m) <- NULL
      m
    }
    arrays <- c(
      lapply(snap$tensors, function(m) reticulate::np_array(plain(m), dtype = dtype, order = order)),
      lapply(snap$masks, function(m) reticulate::np_array(plain(m), dtype = "bool", order = order))
    )
    list(
      arrays = arrays,
      profile_id = snap$coordinates$profile_id,
      time_index = snap$coordinates$time_index - 1L,
      stage = snap$stage,
      schema_version = snap$schema_version
    )
  }
  if (identical(x$stage, "both")) {
    list(input = one(x$input), prepared = one(x$prepared))
  } else {
    one(x)
  }
}

#' Write analysis tensors to the portable `.npz` + manifest export
#'
#' Writes the same uncompressed `.npz` (named, non-pickled `f64`/`bool` arrays) and
#' `<stem>.manifest.json` that the `opnca tensors` command line produces. The file is
#' written by the Rust core, not by R: the call re-runs [opnca_tensors()] with the
#' arguments stored in `x` and asks the core to write the export, so there is no
#' R-only file schema that could diverge from the core's. The manifest records axes,
#' coordinates, units, layout, policies and per-profile provenance; array names are
#' `<stage>__<field>`, for example `prepared__concentration`.
#'
#' @param x An `opnca_analysis_tensors` object returned by [opnca_tensors()].
#' @param path Output path ending in `.npz`; the manifest is written beside it.
#' @return Invisibly, a list with the `npz` and `manifest` paths.
#' @examples
#' cohort <- read.csv(system.file("extdata", "cohort_sample.csv", package = "opnca"))
#' x <- opnca_tensors(cohort, stage = "prepared", fields = "concentration")
#' paths <- write_opnca_tensors(x, tempfile(fileext = ".npz"))
#' file.exists(unlist(paths))
#' @seealso [opnca_tensors()]
#' @export
write_opnca_tensors <- function(x, path) {
  if (!inherits(x, "opnca_analysis_tensors") || is.null(x$call_args)) {
    stop("`x` must be an opnca_analysis_tensors object returned by opnca_tensors()", call. = FALSE)
  }
  redone <- do.call(opnca_tensors, c(x$call_args, list(output = path)))
  invisible(redone$export)
}
