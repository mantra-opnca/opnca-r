# opnca_serve(): the file-backed, foreground launcher (opnca-r#25).
for (pkg in c("plumber2", "httpuv", "jsonlite", "reqres")) {
  skip_if_not_installed(pkg)
}

fake_request <- function(headers = list(Host = "127.0.0.1:4242")) {
  list(get_header = function(name) headers[[name]], query = list())
}
fake_response <- function() new.env(parent = emptyenv())

cohort_csv <- function(dir = tempfile("opnca-launch-")) {
  dir.create(file.path(dir, "input"), recursive = TRUE, showWarnings = FALSE)
  path <- file.path(dir, "input", "analysis.csv")
  file.copy(system.file("extdata", "cohort_sample.csv", package = "opnca"), path)
  path
}

test_that(".opnca_app_read_data_file reads CSV and RDS and rejects anything else", {
  csv <- cohort_csv()
  from_csv <- .opnca_app_read_data_file(csv)
  expect_equal(from_csv, utils::read.csv(csv, stringsAsFactors = FALSE))

  rds <- tempfile(fileext = ".rds")
  saveRDS(from_csv, rds)
  expect_equal(.opnca_app_read_data_file(rds), from_csv)

  expect_error(.opnca_app_read_data_file(tempfile(fileext = ".csv")), "not found")
  expect_error(.opnca_app_read_data_file(dirname(csv)), "not found")
  txt <- tempfile(fileext = ".txt")
  writeLines("a", txt)
  expect_error(.opnca_app_read_data_file(txt), "must end in .csv or .rds")
  bad_rds <- tempfile(fileext = ".rds")
  saveRDS(list(a = 1), bad_rds)
  expect_error(.opnca_app_read_data_file(bad_rds), "data frame")
  expect_error(.opnca_app_read_data_file(NA_character_), "CSV or RDS")
})

test_that(".opnca_app_read_preset_mapping validates roles, columns, tau and BLQ rules", {
  data <- utils::read.csv(system.file("extdata", "cohort_sample.csv", package = "opnca"))
  ok <- .opnca_app_read_preset_mapping(
    list(id = "USUBJID", time = "ACTUAL_TIME", concentration = "CONC", dose = "",
         group_by = "ROUTE", tau = 12, blq_postdose = "zero"),
    data
  )
  expect_identical(ok$id, "USUBJID")
  expect_identical(ok$dose, "")
  expect_identical(ok$group_by, "ROUTE")
  expect_identical(ok$tau, 12)
  expect_identical(ok$blq_postdose, "zero")
  expect_null(.opnca_app_read_preset_mapping(NULL, data))

  json <- tempfile(fileext = ".json")
  writeLines('{"id": "USUBJID", "time": "ACTUAL_TIME", "group_by": ["ROUTE", "DOSE"]}', json)
  from_json <- .opnca_app_read_preset_mapping(json, data)
  expect_identical(from_json$group_by, c("ROUTE", "DOSE"))

  expect_error(.opnca_app_read_preset_mapping(list(subject = "USUBJID"), data), "Unknown `mapping` role")
  expect_error(.opnca_app_read_preset_mapping(list(time = "NOPE"), data), "not in the data: NOPE")
  expect_error(.opnca_app_read_preset_mapping(list(group_by = c("ROUTE", "NOPE")), data), "NOPE")
  expect_error(.opnca_app_read_preset_mapping(list(tau = -1), data), "positive number")
  expect_error(.opnca_app_read_preset_mapping(list(blq_terminal = "drop"), data), "must be one of")
  expect_error(.opnca_app_read_preset_mapping(list("USUBJID"), data), "named list")
  expect_error(.opnca_app_read_preset_mapping(tempfile(fileext = ".json"), data), "file not found")
  bad_json <- tempfile(fileext = ".json")
  writeLines("{not json", bad_json)
  expect_error(.opnca_app_read_preset_mapping(bad_json, data), "not valid JSON")
})

test_that(".opnca_app_relpath is relative to the output directory, else the base name", {
  csv <- cohort_csv()
  run_dir <- dirname(dirname(csv))
  expect_identical(.opnca_app_relpath(csv, run_dir), "input/analysis.csv")
  expect_identical(.opnca_app_relpath(csv, NULL), "analysis.csv")
  other <- tempfile("opnca-other-")
  dir.create(other)
  expect_identical(.opnca_app_relpath(csv, other), "analysis.csv")
})

test_that(".opnca_serve_prepare builds a file-backed session without exposing absolute paths", {
  csv <- cohort_csv()
  run_dir <- dirname(dirname(csv))
  session <- .opnca_serve_prepare(
    data_path = csv, label = "Parent, run 42", context = list(analyte = "parent", run_id = "r-42"),
    mapping = list(id = "USUBJID", time = "ACTUAL_TIME", concentration = "CONC"),
    port = 4242L, output_dir = run_dir, lock_dataset = TRUE, max_upload_bytes = 1000
  )
  env <- session$dataset_env
  expect_identical(env$source$kind, "file")
  expect_identical(env$source$file, "analysis.csv")
  expect_identical(env$source$relpath, "input/analysis.csv")
  expect_identical(env$source$md5, unname(tools::md5sum(csv)))
  expect_identical(env$source_label, "Parent, run 42")

  meta <- .opnca_route_meta(fake_request(), session$port, env)$data
  expect_identical(meta$source_label, "Parent, run 42")
  expect_identical(meta$context, list(analyte = "parent", run_id = "r-42"))
  expect_true(meta$config$lock_dataset)
  expect_equal(meta$config$max_upload_bytes, 1000)
  expect_identical(meta$config$preset_mapping$time, "ACTUAL_TIME")
  # Nothing the browser sees names the run directory.
  json <- jsonlite::toJSON(meta, auto_unbox = TRUE, null = "null")
  expect_false(grepl(normalizePath(run_dir, winslash = "/"), json, fixed = TRUE))
  expect_false(grepl("output_dir|data_path|shutdown_token|api_token", json))

  expect_identical(.opnca_serve_prepare(data_path = csv, port = 4242L)$dataset_env$source_label, "file: analysis.csv")
})

test_that(".opnca_serve_prepare and opnca_serve() reject bad arguments", {
  csv <- cohort_csv()
  expect_error(opnca_serve(csv, host = "0.0.0.0"), "only supports binding")
  expect_error(.opnca_serve_prepare(csv, lock_dataset = NA), "TRUE or FALSE")
  expect_error(.opnca_serve_prepare(csv, allow_overwrite = NA), "allow_overwrite.*TRUE or FALSE")
  expect_error(.opnca_serve_prepare(csv, allow_overwrite = "no"), "allow_overwrite")
  expect_error(.opnca_serve_prepare(csv, max_upload_bytes = 0), "positive number")
  expect_error(.opnca_serve_prepare(csv, label = ""), "non-empty string")
  expect_error(.opnca_serve_prepare(csv, output_dir = tempfile()), "existing directory")
  expect_error(.opnca_serve_prepare(csv, context = list("a")), "named list")
  expect_error(.opnca_serve_prepare(csv, shutdown_token = "short"), "16 characters")
  expect_error(.opnca_serve_prepare(csv, port = -1), "port number")
  expect_error(.opnca_serve_prepare(tempfile(fileext = ".csv")), "not found")
})

test_that("persist_mapping and storage_namespace reach the browser config (#30)", {
  csv <- cohort_csv()
  meta <- function(...) {
    s <- .opnca_serve_prepare(csv, port = 4242L, ...)
    .opnca_route_meta(fake_request(), s$port, s$dataset_env)$data$config
  }
  default <- meta()
  expect_true(default$persist_mapping)
  expect_null(default$storage_namespace)
  off <- meta(persist_mapping = FALSE, storage_namespace = "run-7")
  expect_false(off$persist_mapping)
  expect_identical(off$storage_namespace, "run-7")
  expect_error(.opnca_serve_prepare(csv, persist_mapping = "no"), "TRUE or FALSE")
  expect_error(.opnca_serve_prepare(csv, storage_namespace = "a b"), "storage_namespace")
  expect_error(.opnca_serve_prepare(csv, storage_namespace = strrep("a", 65)), "storage_namespace")
})

test_that("a locked dataset refuses uploads and demo loads with 403", {
  csv <- cohort_csv()
  env <- .opnca_serve_prepare(csv, port = 4242L, lock_dataset = TRUE)$dataset_env
  before <- env$load_id

  response <- fake_response()
  res <- .opnca_route_datasets_upload(fake_request(), response, "a,b\n1,2\n", 4242L, env)
  expect_identical(response$status, 403L)
  expect_identical(res$error$code, "DATASET_LOCKED")

  response <- fake_response()
  res <- .opnca_route_datasets_demo_load(fake_request(), response, "theoph_sample.csv", 4242L, env)
  expect_identical(response$status, 403L)
  expect_identical(env$load_id, before)

  unlocked <- .opnca_serve_prepare(csv, port = 4242L)$dataset_env
  res <- .opnca_route_datasets_demo_load(fake_request(), fake_response(), "theoph_sample.csv", 4242L, unlocked)
  expect_true(res$ok)
})

test_that("the upload limit follows max_upload_bytes", {
  csv <- cohort_csv()
  env <- .opnca_serve_prepare(csv, port = 4242L, max_upload_bytes = 100)$dataset_env
  response <- fake_response()
  res <- .opnca_route_datasets_upload(
    fake_request(list(Host = "127.0.0.1:4242", `Content-Length` = "101")), response, "x", 4242L, env
  )
  expect_identical(response$status, 413L)
  expect_identical(res$error$code, "UPLOAD_TOO_LARGE")
})

test_that("the shutdown route needs the launch token", {
  control <- new.env(parent = emptyenv())
  control$stop_requested <- FALSE
  config <- list(shutdown_token = "0123456789abcdef-token", control = control)

  response <- fake_response()
  res <- .opnca_route_shutdown(fake_request(), response, 4242L, config)
  expect_identical(response$status, 403L)
  expect_false(control$stop_requested)

  response <- fake_response()
  .opnca_route_shutdown(
    fake_request(list(Host = "127.0.0.1:4242", `X-Opnca-Shutdown-Token` = "wrong")), response, 4242L, config
  )
  expect_identical(response$status, 403L)

  response <- fake_response()
  res <- .opnca_route_shutdown(
    fake_request(list(Host = "127.0.0.1:4242", `X-Opnca-Shutdown-Token` = "0123456789abcdef-token")),
    response, 4242L, config
  )
  expect_identical(response$status, 202L)
  expect_true(control$stop_requested)
  expect_s3_class(control$stop_requested_at, "POSIXct")
  expect_error(.opnca_route_shutdown(fake_request(list(Host = "evil.example")), fake_response(), 4242L, config),
               class = "reqres_problem")
})

test_that("the server stops only after the shutdown response has had time to be sent (#47)", {
  control <- new.env(parent = emptyenv())
  now <- Sys.time()
  expect_false(.opnca_serve_should_stop(control, now))

  control$stop_requested <- FALSE
  expect_false(.opnca_serve_should_stop(control, now))

  control$stop_requested <- TRUE
  control$stop_requested_at <- now
  # the cycle that ran the handler ends at once: the response is not on the wire yet
  expect_false(.opnca_serve_should_stop(control, now))
  expect_false(.opnca_serve_should_stop(control, now + .opnca_serve_stop_grace / 2))
  # just past the grace period (not exactly on it: now + 0.3 - now is not 0.3 in floating point)
  expect_true(.opnca_serve_should_stop(control, now + .opnca_serve_stop_grace + 0.01))
  expect_true(.opnca_serve_should_stop(control, now + 5))

  # a stop requested without a time (older callers) is not delayed
  control$stop_requested_at <- NULL
  expect_true(.opnca_serve_should_stop(control, now))
})

test_that("api_token is validated like the shutdown token and never reaches the browser", {
  csv <- cohort_csv()
  expect_error(.opnca_serve_prepare(csv, port = 4242L, api_token = "short"), "api_token.*16 characters")
  expect_error(.opnca_serve_prepare(csv, port = 4242L, api_token = c("a", "b")), "api_token")
  expect_error(.opnca_serve_prepare(csv, port = 4242L, shutdown_token = "short"), "shutdown_token.*16 characters")
  session <- .opnca_serve_prepare(csv, port = 4242L, api_token = "0123456789abcdef-token")
  expect_identical(session$config$api_token, "0123456789abcdef-token")
  public <- .opnca_app_public_config(session$config)
  expect_false("api_token" %in% names(public))
})

test_that(".opnca_constant_time_equal compares exactly", {
  expect_true(.opnca_constant_time_equal("abc", "abc"))
  expect_false(.opnca_constant_time_equal("abc", "abd"))
  expect_false(.opnca_constant_time_equal("abc", "abcd"))
  expect_false(.opnca_constant_time_equal(NULL, "abc"))
  expect_false(.opnca_constant_time_equal(NA_character_, "abc"))
})

test_that("the ready line names the URL, port and process", {
  line <- .opnca_serve_ready_line("127.0.0.1", 4242L, "/apps/opnca/")
  expect_match(line, "^OPNCA_READY \\{")
  info <- jsonlite::fromJSON(sub("^OPNCA_READY ", "", line))
  expect_identical(info$url, "http://127.0.0.1:4242/apps/opnca/")
  expect_identical(info$port, 4242L)
  expect_identical(info$pid, Sys.getpid())
})

# ---- A real foreground server in a child Rscript ---------------------------

skip_on_cran()
skip_if_not_installed("processx")
skip_if_not_installed("httr2")

start_serve <- function(command_args, env = character(), parent = parent.frame()) {
  proc <- processx::process$new(
    file.path(R.home("bin"), "Rscript"), c("--vanilla", command_args),
    stdout = "|", stderr = "|", env = c("current", env), cleanup = TRUE
  )
  withr::defer(if (proc$is_alive()) proc$kill(), envir = parent)
  out <- ""
  deadline <- Sys.time() + 30
  while (!grepl("OPNCA_READY [^\n]*\n", out)) {
    if (!proc$is_alive()) stop("opnca_serve exited: ", out, proc$read_all_error(), call. = FALSE)
    if (Sys.time() > deadline) stop("opnca_serve did not report ready: ", out, call. = FALSE)
    proc$poll_io(200)
    out <- paste0(out, proc$read_output())
  }
  line <- regmatches(out, regexpr("OPNCA_READY [^\n]*", out))
  list(process = proc, info = jsonlite::fromJSON(sub("^OPNCA_READY ", "", line)))
}

serve_call <- function(...) {
  args <- list(...)
  inner <- paste(names(args), vapply(args, function(a) paste(deparse(a), collapse = ""), ""), sep = " = ", collapse = ", ")
  c("-e", paste0("opnca::opnca_serve(", inner, ")"))
}

wait_exit <- function(proc, timeout = 15000) {
  proc$wait(timeout)
  expect_false(proc$is_alive())
  proc$get_exit_status()
}

health <- function(url) {
  httr2::request(paste0(url, "api/v1/health")) |> httr2::req_perform() |> httr2::resp_body_json()
}

test_that("opnca_serve() is one process that reports ready, serves health and stops on SIGINT", {
  skip_on_os("windows")
  csv <- cohort_csv()
  server <- start_serve(serve_call(data_path = csv, port = 0L, label = "Cohort"))
  expect_identical(server$info$pid, server$process$get_pid())
  expect_true(health(server$info$url)$ok)
  meta <- httr2::request(paste0(server$info$url, "api/v1/meta")) |> httr2::req_perform() |> httr2::resp_body_json()
  expect_identical(meta$data$source_label, "Cohort")
  expect_identical(meta$data$source$kind, "file")

  server$process$signal(2L) # SIGINT
  expect_identical(wait_exit(server$process), 0L)
})

test_that("opnca_serve() stops in an orderly way on SIGTERM", {
  skip_on_os("windows")
  server <- start_serve(serve_call(data_path = cohort_csv(), port = 0L))
  expect_true(health(server$info$url)$ok)
  server$process$signal(15L) # SIGTERM
  expect_identical(wait_exit(server$process), 0L)
  expect_false(.opnca_app_port_is_open("127.0.0.1", server$info$port))
})

# These run on every platform, Windows included, where the signal tests above are
# skipped: the token route and killing the process are how a supervisor stops a
# server there (opnca-r#43).
test_that("opnca_serve(shutdown_token =) stops through the token route on every platform", {
  token <- "0123456789abcdef-token"
  server <- start_serve(serve_call(data_path = cohort_csv(), port = 0L, shutdown_token = token))
  url <- server$info$url
  call <- function(...) {
    httr2::request(paste0(url, "api/v1/shutdown")) |> httr2::req_method("POST") |>
      httr2::req_headers(...) |> httr2::req_error(is_error = function(x) FALSE) |> httr2::req_perform()
  }
  expect_identical(httr2::resp_status(call()), 403L)
  expect_identical(httr2::resp_status(call(`X-Opnca-Shutdown-Token` = "wrong-token-0123456789")), 403L)
  expect_true(health(url)$ok)
  stopped <- call(`X-Opnca-Shutdown-Token` = token)
  expect_identical(httr2::resp_status(stopped), 202L)
  expect_true(httr2::resp_body_json(stopped)$data$stopping)
  expect_identical(wait_exit(server$process), 0L)
  expect_false(.opnca_app_port_is_open("127.0.0.1", server$info$port))
})

# opnca-r#47: the response used to be cut off after the status line on some
# macOS runners (curl exit 18, body unread) because the server closed its socket
# in the cycle that handled the request. Several launches here; set
# OPNCA_SHUTDOWN_LOOPS=100 for the full acceptance run on each platform.
test_that("every shutdown returns its whole JSON body before the server exits (#47)", {
  loops <- suppressWarnings(as.integer(Sys.getenv("OPNCA_SHUTDOWN_LOOPS", "3")))
  if (is.na(loops) || loops < 1L) loops <- 3L
  token <- "0123456789abcdef-token"
  csv <- cohort_csv()
  for (i in seq_len(loops)) {
    server <- start_serve(serve_call(data_path = csv, port = 0L, shutdown_token = token))
    resp <- httr2::request(paste0(server$info$url, "api/v1/shutdown")) |> httr2::req_method("POST") |>
      httr2::req_headers(`X-Opnca-Shutdown-Token` = token) |> httr2::req_perform()
    expect_identical(httr2::resp_status(resp), 202L, info = paste("launch", i))
    body <- httr2::resp_body_json(resp)
    expect_true(body$ok, info = paste("launch", i))
    expect_true(body$data$stopping, info = paste("launch", i))
    expect_identical(wait_exit(server$process), 0L)
  }
})

test_that("killing the server through processx releases its port (the whole process tree on Windows)", {
  server <- start_serve(serve_call(data_path = cohort_csv(), port = 0L))
  expect_true(health(server$info$url)$ok)
  expect_true(.opnca_app_port_is_open("127.0.0.1", server$info$port))
  server$process$kill()
  server$process$wait(15000)
  expect_false(server$process$is_alive())
  deadline <- Sys.time() + 10
  while (.opnca_app_port_is_open("127.0.0.1", server$info$port) && Sys.time() < deadline) {
    Sys.sleep(0.2)
  }
  expect_false(.opnca_app_port_is_open("127.0.0.1", server$info$port))
})

# On Windows `Rscript.exe` is only a launcher and the R process that holds the port is
# its descendant, so ending the process a supervisor started does not end the server
# (measured, not assumed: see "Readiness and stopping" in ?opnca_serve). The pid of the
# ready line is the R process, and terminating it is the documented way to stop the
# server without the token route.
test_that("terminating the pid in the ready line stops the server, on Windows as well", {
  server <- start_serve(serve_call(data_path = cohort_csv(), port = 0L))
  expect_true(health(server$info$url)$ok)
  expect_true(.opnca_app_port_is_open("127.0.0.1", server$info$port))
  tools::pskill(server$info$pid) # TerminateProcess on Windows, SIGTERM elsewhere
  deadline <- Sys.time() + 15
  while (.opnca_app_port_is_open("127.0.0.1", server$info$port) && Sys.time() < deadline) {
    Sys.sleep(0.2)
  }
  expect_false(.opnca_app_port_is_open("127.0.0.1", server$info$port))
  server$process$wait(15000)
  expect_false(server$process$is_alive())
})

test_that("serve.R takes the settings as options and stops through the token route", {
  script <- system.file("scripts", "serve.R", package = "opnca")
  skip_if(!nzchar(script), "serve.R is not installed")
  csv <- cohort_csv()
  token <- "test-token-0123456789"
  server <- start_serve(
    c(script, "--data-path", csv, "--port", "0", "--lock-dataset", "--no-overwrite", "--context", "analyte=parent",
      "--max-upload-bytes", "2048", "--shutdown-token-env", "OPNCA_TEST_TOKEN"),
    env = c(OPNCA_TEST_TOKEN = token)
  )
  url <- server$info$url
  meta <- httr2::request(paste0(url, "api/v1/meta")) |> httr2::req_perform() |> httr2::resp_body_json()
  expect_true(meta$data$config$lock_dataset)
  expect_false(meta$data$config$allow_overwrite)
  expect_identical(meta$data$context$analyte, "parent")

  locked <- httr2::request(paste0(url, "api/v1/datasets/demo/theoph_sample.csv")) |>
    httr2::req_method("POST") |> httr2::req_error(is_error = function(x) FALSE) |> httr2::req_perform()
  expect_identical(httr2::resp_status(locked), 403L)

  too_big <- httr2::request(paste0(url, "api/v1/datasets/upload")) |>
    httr2::req_body_raw(strrep("a,b\n", 2000), type = "text/plain") |>
    httr2::req_error(is_error = function(x) FALSE) |> httr2::req_perform()
  expect_true(httr2::resp_status(too_big) %in% c(403L, 413L))

  refused <- httr2::request(paste0(url, "api/v1/shutdown")) |> httr2::req_method("POST") |>
    httr2::req_error(is_error = function(x) FALSE) |> httr2::req_perform()
  expect_identical(httr2::resp_status(refused), 403L)
  stop_resp <- httr2::request(paste0(url, "api/v1/shutdown")) |> httr2::req_method("POST") |>
    httr2::req_headers(`X-Opnca-Shutdown-Token` = token) |> httr2::req_perform()
  expect_identical(httr2::resp_status(stop_resp), 202L)
  expect_identical(wait_exit(server$process), 0L)
})

test_that("serve.R --api-token-env protects every route but health and static files", {
  script <- system.file("scripts", "serve.R", package = "opnca")
  skip_if(!nzchar(script), "serve.R is not installed")
  token <- "api-token-0123456789"
  server <- start_serve(
    c(script, "--data-path", cohort_csv(), "--port", "0", "--api-token-env", "OPNCA_TEST_API_TOKEN",
      "--shutdown-token-env", "OPNCA_TEST_SHUTDOWN"),
    env = c(OPNCA_TEST_API_TOKEN = token, OPNCA_TEST_SHUTDOWN = "shutdown-token-0123456789")
  )
  url <- server$info$url
  call <- function(path, method = "GET", ...) {
    httr2::request(paste0(url, path)) |> httr2::req_method(method) |> httr2::req_headers(...) |>
      httr2::req_error(is_error = function(x) FALSE) |> httr2::req_perform()
  }
  expect_identical(httr2::resp_status(call("api/v1/health")), 200L)
  expect_identical(httr2::resp_status(call("")), 200L)
  expect_identical(httr2::resp_status(call("style.css")), 200L)
  missing <- call("api/v1/meta")
  expect_identical(httr2::resp_status(missing), 403L)
  expect_identical(httr2::resp_body_json(missing)$error$code, "FORBIDDEN")
  expect_identical(httr2::resp_status(call("api/v1/meta", `X-Opnca-Api-Token` = "wrong")), 403L)
  expect_identical(httr2::resp_status(call("api/v1/meta", `X-Opnca-Api-Token` = token)), 200L)
  expect_identical(httr2::resp_status(call("api/v1/dataset/exclusions", `X-Opnca-Api-Token` = token)), 200L)

  # A cross-site form POST is refused even with the right token, and changes nothing.
  attack <- httr2::request(paste0(url, "api/v1/dataset/exclude")) |>
    httr2::req_headers(`X-Opnca-Api-Token` = token, `Sec-Fetch-Site` = "cross-site", Origin = "https://evil.example") |>
    httr2::req_body_form(id = "USUBJID", time = "ACTUAL_TIME", profiles = "cohort-01", source = "attacker") |>
    httr2::req_error(is_error = function(x) FALSE) |> httr2::req_perform()
  expect_identical(httr2::resp_status(attack), 403L)
  listing <- call("api/v1/dataset/exclusions?id=USUBJID&time=ACTUAL_TIME&concentration=CONC",
                  `X-Opnca-Api-Token` = token)
  expect_identical(httr2::resp_body_json(listing)$data$excluded_count, 0L)

  # The shutdown route needs both tokens.
  expect_identical(httr2::resp_status(call("api/v1/shutdown", "POST", `X-Opnca-Shutdown-Token` = "shutdown-token-0123456789")), 403L)
  stop_resp <- call("api/v1/shutdown", "POST", `X-Opnca-Shutdown-Token` = "shutdown-token-0123456789",
                    `X-Opnca-Api-Token` = token)
  expect_identical(httr2::resp_status(stop_resp), 202L)
  expect_identical(wait_exit(server$process), 0L)
})

test_that("serve.R --require-blq-rules blocks calculation until the rules are set or preset (#42)", {
  script <- system.file("scripts", "serve.R", package = "opnca")
  skip_if(!nzchar(script), "serve.R is not installed")
  csv <- cohort_csv()
  mapping <- tempfile(fileext = ".json")
  writeLines(jsonlite::toJSON(list(
    blq_method = "censored_lognormal", blq_predose = "zero", blq_postdose = "exclude", blq_terminal = "exclude"
  ), auto_unbox = TRUE), mapping)
  server <- start_serve(c(script, "--data-path", csv, "--port", "0", "--require-blq-rules", "--mapping", mapping))
  url <- server$info$url
  meta <- httr2::request(paste0(url, "api/v1/meta")) |> httr2::req_perform() |> httr2::resp_body_json()
  expect_true(meta$data$config$require_blq_rules)
  expect_identical(meta$data$config$preset_mapping$blq_method, "censored_lognormal")
  expect_identical(meta$data$config$preset_mapping$blq_terminal, "exclude")

  calculate <- function(body) {
    httr2::request(paste0(url, "api/v1/analysis/calculate")) |> httr2::req_body_json(body) |>
      httr2::req_error(is_error = function(x) FALSE) |> httr2::req_perform()
  }
  base <- list(id = "USUBJID", time = "ACTUAL_TIME", concentration = "CONC", dose = "DOSE", route = "ROUTE",
               metrics = list("cmax"))
  refused <- calculate(base)
  expect_identical(httr2::resp_status(refused), 400L)
  expect_identical(httr2::resp_body_json(refused)$error$code, "BLQ_RULES_REQUIRED")
  ok <- calculate(c(base, list(blq_predose = "zero", blq_postdose = "exclude", blq_terminal = "exclude")))
  expect_identical(httr2::resp_status(ok), 200L)
})

test_that("serve.R --require-explicit-settings and --no-guess-roles reach the session (#46)", {
  script <- system.file("scripts", "serve.R", package = "opnca")
  skip_if(!nzchar(script), "serve.R is not installed")
  csv <- cohort_csv()
  server <- start_serve(c(script, "--data-path", csv, "--port", "0", "--require-explicit-settings", "--no-guess-roles"))
  url <- server$info$url
  meta <- httr2::request(paste0(url, "api/v1/meta")) |> httr2::req_perform() |> httr2::resp_body_json()
  expect_true(meta$data$config$require_explicit_settings)
  expect_true(meta$data$config$require_blq_rules)
  expect_false(meta$data$config$guess_roles)

  calculate <- function(body) {
    httr2::request(paste0(url, "api/v1/analysis/calculate")) |> httr2::req_body_json(body) |>
      httr2::req_error(is_error = function(x) FALSE) |> httr2::req_perform()
  }
  base <- list(id = "USUBJID", time = "ACTUAL_TIME", concentration = "CONC", dose = "DOSE", route = "ROUTE",
               metrics = list("cmax"))
  rules <- list(blq_predose = "zero", blq_postdose = "exclude", blq_terminal = "exclude")
  refused <- calculate(c(base, rules))
  expect_identical(httr2::resp_status(refused), 400L)
  expect_identical(httr2::resp_body_json(refused)$error$code, "SETTINGS_REQUIRED")
  # the unit labels are required too (opnca-r#56): naming them, with the method, is what passes
  still <- calculate(c(base, rules, list(blq_method = "conventional")))
  expect_identical(httr2::resp_status(still), 400L)
  expect_match(httr2::resp_body_json(still)$error$message, "Not set: units")
  expect_identical(httr2::resp_status(calculate(c(
    base, rules, list(blq_method = "conventional", units = list(concentration = "ng/mL", time = "h", dose = "mg"))
  ))), 200L)

  plain <- start_serve(c(script, "--data-path", csv, "--port", "0"))
  meta <- httr2::request(paste0(plain$info$url, "api/v1/meta")) |> httr2::req_perform() |> httr2::resp_body_json()
  expect_false(meta$data$config$require_explicit_settings)
  expect_true(meta$data$config$guess_roles)
})

test_that("serve.R --require-explicit-units and a preset units key reach the session (#56)", {
  script <- system.file("scripts", "serve.R", package = "opnca")
  skip_if(!nzchar(script), "serve.R is not installed")
  csv <- cohort_csv()
  body <- list(id = "USUBJID", time = "ACTUAL_TIME", concentration = "CONC", dose = "DOSE", route = "ROUTE",
               metrics = list("cmax", "auclast"))
  post <- function(url, body) {
    httr2::request(paste0(url, "api/v1/analysis/calculate")) |> httr2::req_body_json(body) |>
      httr2::req_error(is_error = function(x) FALSE) |> httr2::req_perform()
  }

  required <- start_serve(c(script, "--data-path", csv, "--port", "0", "--require-explicit-units"))
  meta <- httr2::request(paste0(required$info$url, "api/v1/meta")) |> httr2::req_perform() |> httr2::resp_body_json()
  expect_true(meta$data$config$require_explicit_units)
  expect_null(meta$data$config$units)
  refused <- post(required$info$url, body)
  expect_identical(httr2::resp_status(refused), 400L)
  expect_identical(httr2::resp_body_json(refused)$error$code, "UNITS_REQUIRED")

  mapping <- tempfile(fileext = ".json")
  writeLines('{"units": {"concentration": "ug/L", "time": "min", "dose": "ug"}}', mapping)
  declared <- start_serve(c(script, "--data-path", csv, "--port", "0", "--require-explicit-units", "--mapping", mapping))
  meta <- httr2::request(paste0(declared$info$url, "api/v1/meta")) |> httr2::req_perform() |> httr2::resp_body_json()
  expect_identical(meta$data$config$units$concentration, "ug/L")
  expect_identical(meta$data$config$units_source, "preset")
  ok <- post(declared$info$url, body)
  expect_identical(httr2::resp_status(ok), 200L)
  rows <- httr2::resp_body_json(ok)$data$results
  expect_true(any(vapply(rows, function(r) identical(r$unit, "ug/L*min"), logical(1))))
  locked <- post(declared$info$url, c(body, list(units = list(concentration = "ng/mL", time = "min", dose = "ug"))))
  expect_identical(httr2::resp_status(locked), 400L)
  expect_identical(httr2::resp_body_json(locked)$error$code, "UNITS_LOCKED")

  bad_mapping <- tempfile(fileext = ".json")
  writeLines('{"units": {"concentration": "ug/L"}}', bad_mapping)
  out <- suppressWarnings(system2(file.path(R.home("bin"), "Rscript"), c("--vanilla", script, "--data-path", csv, "--mapping", bad_mapping),
                                  stdout = TRUE, stderr = TRUE))
  expect_match(paste(out, collapse = "\n"), "mapping\\$units")
})

test_that("serve.R reports a usage error with status 2", {
  script <- system.file("scripts", "serve.R", package = "opnca")
  skip_if(!nzchar(script), "serve.R is not installed")
  res <- processx::run(file.path(R.home("bin"), "Rscript"), c("--vanilla", script, "--bogus"), error_on_status = FALSE)
  expect_identical(res$status, 2L)
  expect_match(res$stderr, "unknown option --bogus")
  res <- processx::run(file.path(R.home("bin"), "Rscript"), c("--vanilla", script, "--data-path", tempfile(fileext = ".csv")),
                       error_on_status = FALSE)
  expect_identical(res$status, 1L)
  expect_match(res$stderr, "not found")
})

test_that("a preset grouping declares extra columns, combinations and a default view (opnca-r#37)", {
  data <- utils::read.csv(system.file("extdata", "grouped_sample.csv", package = "opnca"))
  ok <- .opnca_app_read_preset_mapping(list(
    dose = "DOSE", route = "ROUTE",
    grouping = list(
      columns = c("ARM", "COHORT"),
      combinations = list(list(label = "ARM x DOSE", columns = c("ARM", "DOSE")), list(label = "COHORT x ROUTE", columns = c("COHORT", "ROUTE"))),
      default_view = "ARM x DOSE"
    )
  ), data)
  expect_identical(ok$grouping$columns, c("ARM", "COHORT"))
  expect_identical(vapply(ok$grouping$combinations, function(k) k$label, ""), c("ARM x DOSE", "COHORT x ROUTE"))
  expect_identical(ok$grouping$combinations[[1]]$columns, c("ARM", "DOSE"))
  expect_identical(ok$grouping$default_view, "combo:ARM+DOSE")
  expect_null(ok$group_by)

  by_name <- .opnca_app_read_preset_mapping(list(grouping = list(columns = "ARM", default_view = "ARM")), data)
  expect_identical(by_name$grouping$default_view, "col:ARM")
  expect_identical(.opnca_app_read_preset_mapping(list(grouping = list(default_view = "dose")), data)$grouping$default_view, "dose")

  # From a JSON file, where combinations arrive as a data frame.
  json <- tempfile(fileext = ".json")
  writeLines('{"grouping": {"columns": ["ARM"], "combinations": [{"label": "ARM x DOSE", "columns": ["ARM", "DOSE"]}]}}', json)
  expect_identical(.opnca_app_read_preset_mapping(json, data)$grouping$combinations[[1]]$columns, c("ARM", "DOSE"))

  bad <- function(grouping, pattern) expect_error(.opnca_app_read_preset_mapping(list(grouping = grouping), data), pattern)
  bad(list(columns = "NOPE"), "not in the data")
  expect_error(
    .opnca_app_read_preset_mapping(list(id = "USUBJID", grouping = list(columns = "USUBJID")), data), "mapped role"
  )
  bad(list(columns = "ARM", combinations = list(list(label = "x", columns = "ARM"))), "two or more")
  bad(list(columns = "ARM", combinations = list(list(label = "x", columns = c("ARM", "COHORT")))), "not the Dose")
  bad(list(columns = "ARM", combinations = list(list(label = "Dose", columns = c("ARM", "DOSE")))), "built-in")
  bad(list(columns = "ARM", default_view = "COHORT"), "default_view")
  bad(list(extra = 1), "Unknown")
  expect_error(
    .opnca_app_read_preset_mapping(list(group_by = "ARM", grouping = list(columns = "ARM")), data),
    "not both"
  )
})
