#' Declare the unit labels of a calculation
#'
#' Declares the labels printed next to results when your data are not in the
#' default `ng/mL`, `h` and `mg`. The labels are display and provenance metadata
#' only: opnca does not parse them, convert any value, rescale a column, or check
#' that the three are dimensionally compatible, and it never infers a unit from a
#' column name, a value, or a unit column such as ADaM `PCSTRESU` or `EXDOSU`.
#'
#' Pass the result as the `units` argument of [opnca()], [opnca_tensors()],
#' [opnca_bioequivalence()], [screen_outliers()], [validate_engines()],
#' [opnca_morphometry()] and [terminal_candidates()] (which reuses the fit's
#' labels).
#'
#' @section Labels only, no conversion:
#' You are responsible for supplying every value of a role in one consistent unit.
#' If a source has a unit column with more than one value, convert or normalise the
#' data before calling opnca; the first value is never selected for you.
#'
#' Derived labels are composed from the three you declare. With concentration `C`,
#' time `T` and dose `D`: concentration metrics are labelled `C`, time metrics `T`,
#' AUC `C*T`, AUMC `C*T^2`, the terminal rate constant `1/T`, clearance
#' `D/(C*T)`, volume `D/C`, dose-normalised Cmax `C/D` and dose-normalised AUC
#' `C*T/D`. Percentages are labelled `%` and dimensionless ratios have an empty
#' label. Clearance, volume, renal and dose-normalised values have a meaningful
#' dimension only when your dose and concentration conventions are physically
#' compatible. A mixed mass and molar pairing may be intentional, and opnca labels
#' the resulting ratio faithfully instead of correcting it. Urine metrics keep
#' their existing treatment (the amount excreted carries the dose label), and the
#' three labels do not validate urine concentration or volume dimensions.
#'
#' Changing only the labels leaves every estimate and `plan_hash` unchanged and
#' changes the `input_hash` of the results, since the labels are part of the input
#' batch's provenance.
#'
#' @section Validation:
#' Each label must be a single, non-missing string. Leading and trailing
#' whitespace is removed. A label must not be empty, must not contain control
#' characters or newlines, and may have at most 64 characters. Case and Unicode
#' (for example `"µg/kg"`) are kept exactly as given, and the spelling is
#' never canonicalised.
#'
#' @param concentration,time,dose A single string: the label for the concentration,
#'   time and dose values. Defaults are `"ng/mL"`, `"h"` and `"mg"`.
#' @return An `opnca_units` object: a named list with elements `concentration`,
#'   `time` and `dose`.
#' @examples
#' opnca_units()
#'
#' # Labels only: the values below are used exactly as they are.
#' units <- opnca_units(concentration = "nmol/L", time = "day", dose = "µg/kg")
#' theoph <- read.csv(system.file("extdata", "theoph_sample.csv", package = "opnca"))
#' fit <- opnca(theoph, metrics = c("cmax", "auclast", "cl_f"), units = units)
#' unique(as.data.frame(fit)[, c("metric", "unit")])
#' @export
opnca_units <- function(concentration = "ng/mL", time = "h", dose = "mg") {
  structure(
    list(
      concentration = .opnca_unit_label(concentration, "concentration"),
      time = .opnca_unit_label(time, "time"),
      dose = .opnca_unit_label(dose, "dose")
    ),
    class = "opnca_units"
  )
}

# The longest accepted label, in characters. Matches `MAX_UNIT_LABEL_CHARS` in the Rust
# core (`opnca_types`), which validates again at the boundary.
.opnca_max_unit_label_chars <- 64L

.opnca_default_units <- list(concentration = "ng/mL", time = "h", dose = "mg")

# One label, validated with the core's rule: scalar string, not NA, trimmed, non-empty, no
# control characters (C0, DEL and C1, as Rust's `char::is_control`), at most 64 characters.
.opnca_unit_label <- function(x, role) {
  what <- sprintf("units$%s", role)
  if (!is.character(x) || length(x) != 1L) {
    stop(
      sprintf("%s must be a single string, for example %s", what,
              dQuote(.opnca_default_units[[role]], FALSE)),
      call. = FALSE
    )
  }
  if (is.na(x)) {
    stop(sprintf("%s must not be NA", what), call. = FALSE)
  }
  x <- enc2utf8(x)
  x <- trimws(x, whitespace = "[\\h\\v]")
  if (!nzchar(x)) {
    stop(sprintf("%s must not be empty or whitespace-only", what), call. = FALSE)
  }
  code_points <- utf8ToInt(x)
  if (anyNA(code_points)) {
    stop(sprintf("%s is not valid UTF-8", what), call. = FALSE)
  }
  if (any(code_points %in% c(0:31, 127:159))) {
    stop(sprintf("%s must not contain control characters or newlines", what), call. = FALSE)
  }
  if (length(code_points) > .opnca_max_unit_label_chars) {
    stop(
      sprintf(
        "%s is %d characters long; the limit is %d",
        what, length(code_points), .opnca_max_unit_label_chars
      ),
      call. = FALSE
    )
  }
  x
}

# The one entry point every `units =` argument goes through. Accepts an `opnca_units`
# object, or a plain list naming exactly `concentration`, `time` and `dose` (normalised
# through `opnca_units()`). Positional, partially named, extra or missing elements are
# rejected rather than guessed.
.opnca_check_units <- function(units) {
  if (inherits(units, "opnca_units")) {
    units <- unclass(units)
  } else if (!is.list(units)) {
    stop(
      "units must be created with opnca_units(), for example ",
      "opnca_units(concentration = \"nmol/L\", time = \"day\", dose = \"mg\")",
      call. = FALSE
    )
  }
  nms <- names(units)
  expected <- c("concentration", "time", "dose")
  if (is.null(nms) || anyNA(nms) || any(!nzchar(nms)) ||
        anyDuplicated(nms) || !setequal(nms, expected) || length(units) != 3L) {
    stop(
      "units must name exactly concentration, time and dose; use opnca_units(). ",
      "Positional, partially named or extra elements are not accepted.",
      call. = FALSE
    )
  }
  opnca_units(
    concentration = units[["concentration"]],
    time = units[["time"]],
    dose = units[["dose"]]
  )
}

# TRUE when the labels are the package defaults (`ng/mL`, `h`, `mg`).
.opnca_units_are_default <- function(units) {
  identical(unclass(units)[c("concentration", "time", "dose")], .opnca_default_units)
}

#' @rdname opnca_units
#' @param x An `opnca_units` object.
#' @param ... Unused.
#' @export
#' @method print opnca_units
print.opnca_units <- function(x, ...) {
  cat(sprintf(
    "<opnca_units> concentration = %s, time = %s, dose = %s (labels only; no conversion)\n",
    x$concentration, x$time, x$dose
  ))
  invisible(x)
}
