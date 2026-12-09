# Background analysis jobs for opnca_app().
#
# opnca_fim() and screen_outliers() can take minutes on a cohort, and the
# plumber2 server is a single R process: run in-process they block every other
# request (health, schema, the other tabs) and cannot be interrupted, because
# the compute is native code. So the app runs them in a short-lived worker
# `Rscript` instead. The server stays responsive, the browser polls for the
# outcome, and cancelling is just killing the worker. Only one job runs at a
# time (the loaded dataset is a single shared object). The synchronous
# /api/v1/analysis/{fim,outliers} routes remain for scripted use.

# The analyses the worker can run (opnca-r#31): the label the job banner
# shows, how a request becomes a call to an exported function (`prepare`
# returns `fn_name`, `args` and an optional `post`), and whether the app runs
# it in the background. This is orchestration only: the worker always calls
# an exported opnca function by name, and cancelling is killing the worker.
# An analysis cheap enough to answer at once (dose proportionality) has its
# own synchronous route instead of an entry here.
.opnca_job_registry <- function() {
  list(
    fim = list(label = "Running FIM analysis", prepare = .opnca_prepare_fim, background = TRUE),
    outliers = list(label = "Screening for outliers", prepare = .opnca_prepare_outliers, background = TRUE)
  )
}

.opnca_job_kinds <- function() {
  registry <- .opnca_job_registry()
  names(registry)[vapply(registry, function(d) isTRUE(d$background), logical(1))]
}

.opnca_new_job_env <- function() {
  env <- new.env(parent = emptyenv())
  env$jobs <- list()
  env$active <- NULL
  env$dir <- NULL
  env
}

.opnca_job_dir <- function(job_env) {
  if (is.null(job_env$dir) || !dir.exists(job_env$dir)) {
    job_env$dir <- tempfile("opnca-jobs-")
    dir.create(job_env$dir, recursive = TRUE)
  }
  job_env$dir
}

# Spawns the worker; isolated so tests can mock it.
.opnca_launch_job_process <- function(pkg_root, env_vars, stderr_path) {
  child_expr <- paste0(
    "if (requireNamespace('opnca', quietly = TRUE)) { library(opnca) } ",
    "else { pkgload::load_all(", shQuote(pkg_root), ", quiet = TRUE) }; ",
    "opnca:::.opnca_job_worker(Sys.getenv('OPNCA_JOB_IN'), Sys.getenv('OPNCA_JOB_OUT'))"
  )
  processx::process$new(
    command = file.path(R.home("bin"), "Rscript"),
    args = c("--vanilla", "-e", child_expr),
    env = env_vars,
    stdout = NULL,
    stderr = stderr_path,
    cleanup = TRUE,
    cleanup_tree = TRUE
  )
}

# Entry point of the worker process.
.opnca_job_worker <- function(in_path, out_path) {
  job <- readRDS(in_path)
  outcome <- tryCatch(
    list(ok = TRUE, result = do.call(getExportedValue("opnca", job$fn_name), job$args)),
    error = function(e) list(ok = FALSE, message = conditionMessage(e))
  )
  tmp <- paste0(out_path, ".tmp")
  saveRDS(outcome, tmp)
  file.rename(tmp, out_path)
  invisible(NULL)
}

.opnca_job_progress_label <- function(job) {
  .opnca_job_registry()[[job$kind]]$label %||% "Running the analysis"
}

.opnca_job_remove_files <- function(job) {
  unlink(c(job$in_path, job$out_path, paste0(job$out_path, ".tmp"), job$err_path))
}

# Brings a job's recorded state up to date from its process, once.
.opnca_job_refresh <- function(job_env, id) {
  job <- job_env$jobs[[id]]
  if (is.null(job) || !identical(job$state, "running")) {
    return(job)
  }
  if (job$process$is_alive()) {
    return(job)
  }
  if (file.exists(job$out_path)) {
    outcome <- tryCatch(readRDS(job$out_path), error = function(e) {
      list(ok = FALSE, message = paste0("The worker's result could not be read: ", conditionMessage(e)))
    })
    if (isTRUE(outcome$ok)) {
      post <- tryCatch(job$post(outcome$result), error = function(e) e)
      if (inherits(post, "error")) {
        job$state <- "failed"
        job$error <- conditionMessage(post)
      } else {
        job$state <- "done"
        job$result <- post
      }
    } else {
      job$state <- "failed"
      job$error <- outcome$message
    }
  } else {
    stderr_tail <- tryCatch(utils::tail(readLines(job$err_path, warn = FALSE), 5L), error = function(e) character())
    job$state <- "failed"
    job$error <- paste0(
      "The analysis worker stopped unexpectedly (exit status ", job$process$get_exit_status(), ").",
      if (length(stderr_tail)) paste0(" ", paste(stderr_tail, collapse = " ")) else ""
    )
  }
  job$finished <- Sys.time()
  .opnca_job_remove_files(job)
  job_env$jobs[[id]] <- job
  if (identical(job_env$active, id)) {
    job_env$active <- NULL
  }
  job
}

.opnca_job_public <- function(job, include_result = FALSE) {
  end <- if (is.null(job$finished)) Sys.time() else job$finished
  out <- list(
    job_id = job$id,
    kind = job$kind,
    state = job$state,
    label = .opnca_job_progress_label(job),
    n_profiles = job$n_profiles,
    elapsed_s = round(as.numeric(difftime(end, job$started, units = "secs")), 1)
  )
  if (identical(job$state, "failed")) {
    out$error <- job$error
  }
  if (include_result && identical(job$state, "done")) {
    out$result <- job$result
  }
  out
}

.opnca_route_job_start <- function(request, response, body, port, dataset_env, job_env) {
  .opnca_route_validate_host(request, port)
  kind <- (body %||% list())$kind
  kinds <- .opnca_job_kinds()
  if (!is.character(kind) || length(kind) != 1L || !kind %in% kinds) {
    response$status <- 400L
    return(.opnca_error_envelope(
      "UNKNOWN_JOB_KIND", paste0("kind must be one of ", paste0("\"", kinds, "\"", collapse = ", "), ".")
    ))
  }

  if (!is.null(job_env$active)) {
    current <- .opnca_job_refresh(job_env, job_env$active)
    if (!is.null(current) && identical(current$state, "running")) {
      response$status <- 409L
      return(.opnca_error_envelope(
        "JOB_RUNNING",
        paste0(.opnca_job_progress_label(current), " is already running. Cancel it or wait for it to finish.")
      ))
    }
  }

  params <- (body %||% list())$params %||% list()
  prep <- .opnca_job_registry()[[kind]]$prepare(params, dataset_env)
  if (isTRUE(prep$failed)) {
    response$status <- prep$status
    return(prep$envelope)
  }

  dir <- .opnca_job_dir(job_env)
  id <- paste0("job-", format(Sys.time(), "%H%M%S"), "-", paste(sample(c(letters, 0:9), 6L, TRUE), collapse = ""))
  in_path <- file.path(dir, paste0(id, ".in.rds"))
  out_path <- file.path(dir, paste0(id, ".out.rds"))
  err_path <- file.path(dir, paste0(id, ".err.txt"))
  saveRDS(list(fn_name = prep$fn_name, args = prep$args), in_path)

  n_profiles <- tryCatch(
    length(unique(prep$args$data[[prep$args$id]])), error = function(e) NA_integer_
  )
  process <- tryCatch(
    .opnca_launch_job_process(
      .opnca_app_package_root(),
      c("current", OPNCA_JOB_IN = in_path, OPNCA_JOB_OUT = out_path),
      err_path
    ),
    error = function(e) e
  )
  if (inherits(process, "error")) {
    unlink(c(in_path, err_path))
    response$status <- 500L
    return(.opnca_error_envelope("JOB_START_FAILED", conditionMessage(process)))
  }

  job_env$jobs[[id]] <- list(
    id = id, kind = kind, state = "running", process = process, post = prep$post,
    in_path = in_path, out_path = out_path, err_path = err_path,
    started = Sys.time(), finished = NULL, n_profiles = n_profiles
  )
  job_env$active <- id
  response$status <- 202L
  .opnca_ok_envelope(.opnca_job_public(job_env$jobs[[id]]))
}

.opnca_route_job_status <- function(request, response, id, port, job_env) {
  .opnca_route_validate_host(request, port)
  job <- .opnca_job_refresh(job_env, id)
  if (is.null(job)) {
    response$status <- 404L
    return(.opnca_error_envelope("UNKNOWN_JOB", paste0("No such job: ", id)))
  }
  .opnca_ok_envelope(.opnca_job_public(job, include_result = TRUE))
}

.opnca_route_job_cancel <- function(request, response, id, port, job_env) {
  .opnca_route_validate_host(request, port)
  job <- .opnca_job_refresh(job_env, id)
  if (is.null(job)) {
    response$status <- 404L
    return(.opnca_error_envelope("UNKNOWN_JOB", paste0("No such job: ", id)))
  }
  if (identical(job$state, "running")) {
    # kill_tree() finds the worker's processes by an environment marker that
    # exists only once the worker has exec'd, so a cancel right after the start
    # can find nothing. kill() ends the worker itself by its pid in any case.
    try(job$process$kill_tree(), silent = TRUE)
    try(job$process$kill(), silent = TRUE)
    job$state <- "cancelled"
    job$finished <- Sys.time()
    .opnca_job_remove_files(job)
    job_env$jobs[[id]] <- job
    if (identical(job_env$active, id)) {
      job_env$active <- NULL
    }
  }
  .opnca_ok_envelope(.opnca_job_public(job))
}
