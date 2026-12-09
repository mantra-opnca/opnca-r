# Public entry points for opnca_app() (opnca-r issue #3). Most of the app's
# dependencies (plumber2, httpuv, processx, jsonlite, reqres) are
# Suggests-only - the app is an opt-in feature, matching how knitr/rmarkdown
# are already Suggests-only for vignette building. R6 is the one exception,
# promoted to a hard Imports dependency (see DESCRIPTION) - it has zero
# dependencies of its own and is already present in virtually any R
# environment (testthat and devtools both pull it in transitively), and
# unlike the other packages here, OpncaAppSession's construction below is
# *top-level* package code, not something deferred inside a function body.
# R's lazy-loading database evaluates and freezes top-level bindings once,
# at `R CMD INSTALL` time - a `requireNamespace("R6")` guard here would only
# reflect whatever was true in that one install subprocess, not whatever is
# actually true in a user's later session, so an unconditional dependency is
# the only way to make this genuinely reliable rather than sometimes
# silently frozen as NULL.

.opnca_app_required_packages <- function() {
  c("plumber2", "httpuv", "processx", "jsonlite", "reqres")
}

.opnca_app_check_packages_installed <- function(packages = .opnca_app_required_packages()) {
  missing <- Filter(function(pkg) !requireNamespace(pkg, quietly = TRUE), packages)
  if (length(missing) > 0) {
    stop(
      "opnca_app() requires the following package(s): ", paste(missing, collapse = ", "),
      ". Install them with install.packages(c(", paste0('"', missing, '"', collapse = ", "), ")).",
      call. = FALSE
    )
  }
  invisible(TRUE)
}

#' A running opnca_app() session
#'
#' Wraps the background `processx` server process.
#'
#' @examplesIf interactive()
#' session <- opnca_app(browse = FALSE)
#' session$is_alive()
#' session$url()
#' session$stop()
#' @importFrom R6 R6Class
#' @importFrom utils browseURL tail
#' @export
OpncaAppSession <- R6::R6Class(
  "opnca_app_session",
  public = list(
    #' @description Create a session. Not normally called directly; use
    #'   [opnca_app()].
    #' @param process A live `processx::process`.
    #' @param host,port Where the server is bound.
    #' @param base_path The path the app is served under (default `"/"`).
    #' @return A new `OpncaAppSession` object.
    initialize = function(process, host, port, base_path = "/") {
      private$process_ <- process
      private$host_ <- host
      private$port_ <- port
      private$base_path_ <- base_path
    },

    #' @description Is the server process still running?
    #' @return `TRUE` or `FALSE`.
    is_alive = function() {
      private$process_$is_alive()
    },

    #' @description The session URL, including the base path when one was
    #'   given to [opnca_app()].
    #' @return A character string.
    url = function() {
      paste0("http://", private$host_, ":", private$port_, private$base_path_)
    },

    #' @description Open the session, preferring the RStudio/Positron Viewer
    #'   pane (via `getOption("viewer")`) and falling back to the default
    #'   system browser everywhere else.
    #' @return The session, invisibly.
    browse = function() {
      if (!self$is_alive()) {
        stop("opnca_app: session is no longer running.", call. = FALSE)
      }
      url <- self$url()
      viewer <- getOption("viewer")
      if (is.function(viewer)) {
        viewer(url)
      } else {
        utils::browseURL(url)
      }
      invisible(self)
    },

    #' @description The most recent stdout/stderr lines from the server process.
    #' @param n Number of trailing lines to return.
    #' @return A character vector of up to `n` log lines.
    logs = function(n = 100L) {
      out <- tryCatch(private$process_$read_all_output(), error = function(e) "")
      err <- tryCatch(private$process_$read_all_error(), error = function(e) "")
      lines <- c(strsplit(out, "\n", fixed = TRUE)[[1]], strsplit(err, "\n", fixed = TRUE)[[1]])
      utils::tail(lines, n)
    },

    #' @description Stop the server process.
    #' @return The session, invisibly.
    stop = function() {
      if (self$is_alive()) {
        private$process_$kill_tree()
      }
      invisible(self)
    },

    #' @description Print the session.
    #' @param ... Unused; present for S3/R6 print-method compatibility.
    #' @return The session, invisibly.
    print = function(...) {
      cat("<opnca_app_session>\n")
      cat("  url:  ", self$url(), "\n", sep = "")
      cat("  alive:", self$is_alive(), "\n")
      invisible(self)
    }
  ),
  private = list(
    process_ = NULL,
    host_ = NULL,
    port_ = NULL,
    base_path_ = "/"
  )
)

#' Launch the local opnca interactive app
#'
#' Starts a local, loopback-only web app (a plumber2 API plus a static
#' vanilla-JS/HTML frontend) for browsing concentration-time profiles,
#' generating an [opnca()] call from a form, screening for outliers
#' ([screen_outliers()]), and visualizing cohort morphometry
#' ([opnca_morphometry()]), FIM compartmental-analysis ([opnca_fim()]) and
#' dose-proportionality ([opnca_dose_proportionality()]) results, and for
#' assessing bioequivalence ([opnca_bioequivalence()]) with a built-in or a
#' custom design drawn from the data. Each view calls the exported function it
#' names and displays what it returns; the app is a local convenience over the
#' package, not a different analysis engine. Concentration-QTc, metabolite and
#' sampling-design analyses have no view yet. See
#' `vignette("a09-interactive-app")`.
#'
#' This is a personal, single-user visualization helper, not a hosted
#' multi-user service - so it deliberately has no login/token/session
#' model to fight with when opened in the RStudio/Positron Viewer pane. It
#' binds to loopback only and validates the `Host` header of every request
#' (DNS-rebinding protection: a malicious page open in another tab cannot
#' address this server by any hostname other than the exact loopback
#' authority it is bound to). It is not intended to be reachable from other
#' machines, and is not meant to be run anywhere a genuinely untrusted
#' party could reach `127.0.0.1` on the same machine. A request that changes
#' state and that the browser labels `Sec-Fetch-Site: cross-site` (a form
#' or `no-cors` fetch from a page on another site) is refused with 403; the
#' Viewer pane, a plain browser tab and same-origin proxies are unaffected.
#' [opnca_serve()] adds an optional launcher token (`api_token`).
#'
#' @section Behind a reverse proxy:
#' Posit Workbench, code-server and similar tools open a local port through
#' a proxy URL such as `https://host/proxy/<port>/`. The app's own requests
#' are relative to the page, so they keep that prefix. The proxy forwards
#' its own `Host`, which the Host-header check accepts when it is listed in
#' `allowed_hosts` (or the `OPNCA_APP_ALLOWED_HOSTS` environment variable,
#' comma-separated). Inside Workbench or code-server the host named by
#' `RS_SERVER_URL` or `VSCODE_PROXY_URI` is accepted automatically; if the
#' platform is detected but names no host, any `Host` is accepted. The
#' server stays bound to loopback in every case. `base_path` is for a proxy
#' that exposes the app under a fixed path you choose (see
#' `vignette("a09-interactive-app")`).
#'
#' @param data An optional data frame to open the app with. Defaults to the
#'   bundled `theoph_sample.csv` demo dataset when `NULL`.
#' @param host Loopback host to bind to (`"127.0.0.1"` or `"localhost"`).
#' @param port Port to bind to, or `0L` (default) to pick a free ephemeral port.
#' @param browse Whether to open the app (in the RStudio/Positron Viewer
#'   pane if available, else the default system browser) once it is ready.
#'   Defaults to `interactive()`.
#' @param base_path The URL path a reverse proxy exposes the app under, such
#'   as `"/apps/opnca/"`. The app then answers both at `/` and under this
#'   path, and the session URL includes it. `NULL` (default) means none.
#' @param allowed_hosts Extra `Host` header values to accept besides the
#'   loopback authority: a character vector of `"host"` (any port) or
#'   `"host:port"` entries. `NULL` (default) uses `OPNCA_APP_ALLOWED_HOSTS`,
#'   then the Workbench/code-server detection described below.
#' @return An [OpncaAppSession] object.
#' @examplesIf interactive()
#' # With no `data`, the app opens with the bundled theoph_sample.csv demo -
#' # the same dataset used throughout vignette("a01-getting-started"), so
#' # there is always something to click through right away:
#' session <- opnca_app()
#' session$url()
#' stop_opnca_app(session)
#'
#' # Or point it at your own dataset, or one of the other bundled examples
#' # under system.file("extdata", package = "opnca") (e.g. cohort_sample.csv,
#' # which has multiple subjects and is a better fit for the Morphometry and
#' # FIM tabs than the single-subject theoph_sample.csv default):
#' cohort <- read.csv(system.file("extdata", "cohort_sample.csv", package = "opnca"))
#' session <- opnca_app(data = cohort)
#' stop_opnca_app(session)
#' @export
opnca_app <- function(data = NULL, host = "127.0.0.1", port = 0L, browse = interactive(),
                      base_path = NULL, allowed_hosts = NULL) {
  .opnca_app_check_packages_installed()
  .opnca_assert_loopback_host(host)
  base_path <- .opnca_app_normalize_base_path(base_path)
  allowed_hosts <- .opnca_app_allowed_hosts(allowed_hosts)

  if (!is.null(data) && !is.data.frame(data)) {
    stop("`data` must be a data frame or NULL.", call. = FALSE)
  }

  if (identical(port, 0L)) {
    port <- .opnca_app_find_free_port()
  }
  if (.opnca_app_port_is_open(host, port)) {
    stop("opnca_app: port ", port, " on ", host, " is already in use.", call. = FALSE)
  }

  pkg_root <- .opnca_app_package_root()

  data_path <- ""
  if (!is.null(data)) {
    data_path <- tempfile(fileext = ".rds")
    saveRDS(data, data_path)
  }

  process <- .opnca_launch_app_process(
    pkg_root,
    env_vars = c(
      "current",
      OPNCA_APP_HOST = unname(host),
      OPNCA_APP_PORT = as.character(port),
      OPNCA_APP_DATA_PATH = unname(data_path),
      OPNCA_APP_BASE_PATH = base_path,
      OPNCA_APP_ALLOWED_HOSTS = paste(allowed_hosts, collapse = ",")
    )
  )

  .opnca_wait_for_app_server(host, port, process)

  session <- OpncaAppSession$new(process = process, host = host, port = port, base_path = base_path)
  if (isTRUE(browse)) {
    session$browse()
  }
  session
}

#' Stop a running opnca_app() session
#'
#' @param session_or_port Either an [OpncaAppSession] (as returned by
#'   [opnca_app()]), or a bare port number - useful when the session handle
#'   has been lost (e.g. after restarting R). Stopping by port verifies the
#'   process actually looks like an opnca_app server before killing it.
#' @return Invisibly `TRUE`.
#' @examplesIf interactive()
#' session <- opnca_app(browse = FALSE)
#' stop_opnca_app(session)
#' @export
stop_opnca_app <- function(session_or_port) {
  if (inherits(session_or_port, "opnca_app_session")) {
    session_or_port$stop()
    return(invisible(TRUE))
  }
  port <- as.integer(session_or_port)
  .opnca_stop_app_on_port("127.0.0.1", port)
  invisible(TRUE)
}

# Entry point for the spawned child process (see .opnca_launch_app_process()).
# Deliberately kept thin - all real logic lives in .opnca_build_api() and its
# route handlers, which are directly unit-testable; this wrapper only reads
# its env-var configuration and blocks on plumber2::api_run(), so it can
# itself be unit-tested by mocking api_run() rather than depending on
# subprocess coverage instrumentation.
.run_app_server <- function() {
  host <- Sys.getenv("OPNCA_APP_HOST", "127.0.0.1")
  port <- as.integer(Sys.getenv("OPNCA_APP_PORT"))
  data_path <- Sys.getenv("OPNCA_APP_DATA_PATH", "")

  data <- if (nzchar(data_path)) {
    readRDS(data_path)
  } else {
    utils::read.csv(system.file("extdata", "theoph_sample.csv", package = "opnca"), stringsAsFactors = FALSE)
  }

  dataset_env <- new.env(parent = emptyenv())
  if (nzchar(data_path)) {
    .opnca_app_set_dataset(dataset_env, data, "provided data frame", .opnca_app_source_info("provided"))
  } else {
    .opnca_app_set_dataset(
      dataset_env, data, "demo: theoph_sample.csv",
      .opnca_app_source_info("demo", "theoph_sample.csv")
    )
  }

  config <- list(
    base_path = .opnca_app_normalize_base_path(Sys.getenv("OPNCA_APP_BASE_PATH", "/")),
    allowed_hosts = .opnca_app_normalize_allowed_hosts(Sys.getenv("OPNCA_APP_ALLOWED_HOSTS", ""))
  )
  api <- .opnca_build_api(dataset_env, port = port, config = config)
  plumber2::api_run(api, host = host, port = port, block = TRUE, showcase = FALSE)
}
