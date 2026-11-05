# Process lifecycle for opnca_app() (opnca-r issue #3), adapted from
# ~/gitneighbr's R/serve.R pattern: the server runs as an independent OS
# process via `processx` (not `later`/`httpuv` in-process), so killing the
# parent R session's console doesn't orphan it, and it can be found and
# stopped later purely from its port with no live R object required.

.opnca_app_port_is_open <- function(host, port) {
  con <- tryCatch(
    suppressWarnings(socketConnection(host = host, port = port, timeout = 1, open = "r+")),
    error = function(e) NULL
  )
  if (is.null(con)) {
    return(FALSE)
  }
  close(con)
  TRUE
}

# Base R has no direct way to ask the OS for an ephemeral port and read
# back what it picked, so this samples candidate ports in the dynamic/
# private range and confirms one is bindable. There is an unavoidable,
# small TOCTOU race between this check and the child process actually
# binding the port; acceptable for a local, single-user dev tool.
.opnca_app_find_free_port <- function(tries = 30L) {
  for (i in seq_len(tries)) {
    port <- sample(49152:65535, 1L)
    ok <- tryCatch(
      {
        con <- serverSocket(port)
        close(con)
        TRUE
      },
      error = function(e) FALSE
    )
    if (ok) {
      return(port)
    }
  }
  stop("opnca_app: could not find a free port after ", tries, " attempts.", call. = FALSE)
}

.opnca_app_package_root <- function() {
  path <- tryCatch(find.package("opnca"), error = function(e) NULL)
  if (is.null(path)) {
    stop(
      "opnca_app: package not found on the search path. Install it, or run ",
      "devtools::load_all() first.",
      call. = FALSE
    )
  }
  path
}

# Spawns the server as a background OS process, isolated into its own
# function so it is easy to mock in tests.
.opnca_launch_app_process <- function(pkg_root, env_vars) {
  child_expr <- paste0(
    "if (requireNamespace('opnca', quietly = TRUE)) { library(opnca) } ",
    "else { pkgload::load_all(", shQuote(pkg_root), ", quiet = TRUE) }; ",
    "opnca:::.run_app_server()"
  )
  processx::process$new(
    command = file.path(R.home("bin"), "Rscript"),
    args = c("--vanilla", "-e", child_expr),
    env = env_vars,
    stdout = "|",
    stderr = "|",
    cleanup = TRUE,
    cleanup_tree = TRUE
  )
}

.opnca_wait_for_app_server <- function(host, port, process, timeout = 10) {
  deadline <- Sys.time() + timeout
  while (Sys.time() < deadline) {
    if (!process$is_alive()) {
      process$wait()
      stderr <- tryCatch(process$read_all_error(), error = function(e) "")
      stop("opnca_app: server process exited during startup.\n", stderr, call. = FALSE)
    }
    if (.opnca_app_port_is_open(host, port)) {
      return(invisible(TRUE))
    }
    Sys.sleep(0.2)
  }
  process$kill_tree()
  stop("opnca_app: server did not become ready within ", timeout, " seconds.", call. = FALSE)
}

.opnca_app_pids_listening_on_port <- function(port) {
  result <- tryCatch(
    processx::run("lsof", c("-ti", paste0("TCP:", port), "-sTCP:LISTEN"), error_on_status = FALSE, timeout = 5),
    error = function(e) NULL
  )
  if (is.null(result) || !nzchar(trimws(result$stdout))) {
    return(integer())
  }
  as.integer(strsplit(trimws(result$stdout), "\n")[[1]])
}

.opnca_app_pid_looks_like_app_server <- function(pid) {
  result <- tryCatch(
    processx::run("ps", c("-o", "command=", "-p", as.character(pid)), error_on_status = FALSE, timeout = 5),
    error = function(e) NULL
  )
  if (is.null(result)) {
    return(FALSE)
  }
  cmd <- result$stdout
  # opnca_app()'s child runs .run_app_server(); opnca_serve() runs in the
  # caller's Rscript, started either by name or through inst/scripts/serve.R.
  grepl("opnca", cmd, fixed = TRUE) &&
    (grepl(".run_app_server", cmd, fixed = TRUE) || grepl("opnca_serve", cmd, fixed = TRUE) ||
       grepl("scripts/serve.R", cmd, fixed = TRUE))
}

.opnca_app_kill_pid <- function(pid) {
  if (!.opnca_app_pid_looks_like_app_server(pid)) {
    stop(
      "opnca_app: refusing to kill PID ", pid, " because it does not look like ",
      "an opnca_app server process.",
      call. = FALSE
    )
  }
  tools::pskill(pid, signal = tools::SIGKILL)
  invisible(TRUE)
}

# Recovery path for when the `OpncaAppSession` handle has been lost (e.g.
# the R session that started it was restarted). Never silently no-ops on an
# unrelated process occupying the port.
.opnca_stop_app_on_port <- function(host, port) {
  if (!.opnca_app_port_is_open(host, port)) {
    return(invisible(FALSE))
  }
  pids <- .opnca_app_pids_listening_on_port(port)
  if (length(pids) == 0L) {
    stop(
      "opnca_app: port ", port, " is open but no listening PID could be found ",
      "(unsupported platform for stop-by-port, or a permissions issue).",
      call. = FALSE
    )
  }
  for (pid in pids) {
    .opnca_app_kill_pid(pid)
  }
  invisible(TRUE)
}
