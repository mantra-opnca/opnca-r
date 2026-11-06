# opnca_app() behind a prefix-stripping reverse proxy that forwards a
# non-loopback Host header, as Posit Workbench and code-server do
# (opnca-r#24). The proxy runs in its own Rscript (tests/testthat/proxy/).
skip_on_cran()
skip_if_not_installed("httr2")
skip_if_not_installed("curl")
for (pkg in .opnca_app_required_packages()) {
  skip_if_not_installed(pkg)
}

PREFIX <- "/some/prefix/"
PROXY_HOST <- "proxy.example"

local_app_with <- function(..., tries = 5L, env = parent.frame()) {
  for (i in seq_len(tries)) {
    session <- tryCatch(opnca_app(browse = FALSE, ...), error = function(e) e)
    if (!inherits(session, "error")) {
      withr::defer(session$stop(), envir = env)
      return(session)
    }
    if (!grepl("already in use", conditionMessage(session))) stop(session)
  }
  stop("could not start opnca_app()", call. = FALSE)
}

local_proxy <- function(upstream_port, inject = character(), env = parent.frame()) {
  port <- .opnca_app_find_free_port()
  proc <- processx::process$new(
    file.path(R.home("bin"), "Rscript"),
    c("--vanilla", test_path("proxy", "prefix-proxy.R"), port, upstream_port, PREFIX, PROXY_HOST,
      paste0(names(inject), "=", inject)),
    stdout = "|", stderr = "|", cleanup = TRUE
  )
  withr::defer(proc$kill(), envir = env)
  deadline <- Sys.time() + 20
  out <- ""
  while (!grepl("PROXY_READY", out, fixed = TRUE)) {
    if (!proc$is_alive()) stop("proxy exited: ", proc$read_all_error(), call. = FALSE)
    if (Sys.time() > deadline) stop("proxy did not start", call. = FALSE)
    proc$poll_io(200)
    out <- paste0(out, proc$read_output())
  }
  paste0("http://127.0.0.1:", port, PREFIX)
}

through <- function(base, path, method = "GET", body = NULL, headers = list()) {
  r <- httr2::request(paste0(base, path)) |>
    httr2::req_method(method) |>
    httr2::req_error(is_error = function(x) FALSE)
  if (length(headers)) r <- httr2::req_headers(r, !!!headers)
  if (!is.null(body)) r <- httr2::req_body_json(r, body)
  httr2::req_perform(r)
}

clear_platform_env <- c(
  OPNCA_APP_ALLOWED_HOSTS = "", VSCODE_PROXY_URI = "", RS_SERVER_URL = "", RSTUDIO_PROXY_PATH = ""
)

test_that("the app works end to end through a prefix-stripping proxy with an allowed Host", {
  withr::local_envvar(clear_platform_env)
  session <- local_app_with(data = read.csv(system.file("extdata", "cohort_sample.csv", package = "opnca")),
                            allowed_hosts = PROXY_HOST)
  base <- local_proxy(as.integer(sub(".*:([0-9]+)/.*", "\\1", session$url())))

  index <- through(base, "")
  expect_equal(httr2::resp_status(index), 200L)
  expect_match(httr2::resp_body_string(index), "<title>opnca</title>", fixed = TRUE)
  for (asset in c("style.css", "api.js", "data-view.js", "vendor/plotly-cartesian.min.js")) {
    expect_equal(httr2::resp_status(through(base, asset)), 200L, info = asset)
  }

  for (path in c("api/v1/health", "api/v1/meta", "api/v1/datasets/demo", "api/v1/dataset/preview",
                 "api/v1/dataset/schema", "api/v1/dataset/fingerprint", "api/v1/dataset/exclusions",
                 "api/v1/dataset/profiles?id=USUBJID&time=ACTUAL_TIME&concentration=CONC",
                 "api/v1/dataset/qc?id=USUBJID&time=ACTUAL_TIME&concentration=CONC&dose=DOSE&route=ROUTE")) {
    resp <- through(base, path)
    expect_equal(httr2::resp_status(resp), 200L, info = path)
    expect_true(httr2::resp_body_json(resp)$ok, info = path)
  }

  calc <- through(base, "api/v1/analysis/calculate", "POST", list(
    id = "USUBJID", time = "ACTUAL_TIME", concentration = "CONC", dose = "DOSE", route = "ROUTE",
    metrics = list("cmax", "auclast")
  ))
  expect_equal(httr2::resp_status(calc), 200L)
  expect_gt(length(httr2::resp_body_json(calc)$data$results), 0L)

  # A background job, polled through the proxy until it settles.
  started <- through(base, "api/v1/jobs", "POST", list(kind = "outliers", params = list()))
  expect_equal(httr2::resp_status(started), 202L)
  job_id <- httr2::resp_body_json(started)$data$job_id
  deadline <- Sys.time() + 60
  repeat {
    job <- httr2::resp_body_json(through(base, paste0("api/v1/jobs/", job_id)))$data
    if (job$state %in% c("done", "failed", "cancelled") || Sys.time() > deadline) break
    Sys.sleep(0.5)
  }
  expect_identical(job$state, "done")
})

test_that("the proxy's Host is rejected when it is not allowed", {
  withr::local_envvar(clear_platform_env)
  session <- local_app_with()
  base <- local_proxy(as.integer(sub(".*:([0-9]+)/.*", "\\1", session$url())))
  resp <- through(base, "api/v1/health")
  expect_equal(httr2::resp_status(resp), 400L)
})

test_that("a base-path session answers under its path and points the page at it", {
  withr::local_envvar(clear_platform_env)
  session <- local_app_with(base_path = PREFIX, allowed_hosts = PROXY_HOST)
  expect_match(session$url(), paste0(PREFIX, "$"))

  # Directly, at the session URL (no proxy).
  direct <- httr2::request(paste0(session$url(), "api/v1/health")) |> httr2::req_perform()
  expect_equal(httr2::resp_status(direct), 200L)
  meta <- httr2::request(paste0(session$url(), "api/v1/meta")) |> httr2::req_perform()
  expect_identical(httr2::resp_body_json(meta)$data$config$base_path, PREFIX)

  # Through the proxy, opened without the trailing slash: the page carries
  # <base href> so its relative URLs still resolve under the prefix.
  base <- local_proxy(as.integer(sub(".*:([0-9]+)/.*", "\\1", session$url())))
  index <- through(sub("/$", "", base), "")
  expect_equal(httr2::resp_status(index), 200L)
  expect_match(httr2::resp_body_string(index), paste0('<base href="', PREFIX, '" />'), fixed = TRUE)
  expect_equal(httr2::resp_status(through(base, "api/v1/health")), 200L)
})

test_that("an opnca_serve() session with an api_token works through a token-injecting proxy only", {
  skip_if_not_installed("processx")
  script <- system.file("scripts", "serve.R", package = "opnca")
  skip_if(!nzchar(script), "serve.R is not installed")
  withr::local_envvar(clear_platform_env)
  token <- "proxy-token-0123456789"
  csv <- tempfile(fileext = ".csv")
  file.copy(system.file("extdata", "cohort_sample.csv", package = "opnca"), csv)
  proc <- processx::process$new(
    file.path(R.home("bin"), "Rscript"),
    c("--vanilla", script, "--data-path", csv, "--port", "0", "--allowed-host", PROXY_HOST,
      "--api-token-env", "OPNCA_TEST_API_TOKEN"),
    stdout = "|", stderr = "|", env = c("current", OPNCA_TEST_API_TOKEN = token), cleanup = TRUE
  )
  withr::defer(if (proc$is_alive()) proc$kill())
  out <- ""
  deadline <- Sys.time() + 30
  while (!grepl("OPNCA_READY [^\n]*\n", out)) {
    if (!proc$is_alive()) stop("opnca_serve exited: ", out, proc$read_all_error(), call. = FALSE)
    if (Sys.time() > deadline) stop("opnca_serve did not report ready", call. = FALSE)
    proc$poll_io(200)
    out <- paste0(out, proc$read_output())
  }
  upstream <- jsonlite::fromJSON(sub("^OPNCA_READY ", "", regmatches(out, regexpr("OPNCA_READY [^\n]*", out))))$port

  open_proxy <- local_proxy(upstream)
  injecting <- local_proxy(upstream, inject = c(`X-Opnca-Api-Token` = token))

  # Without the token, the proxied API is refused; health and the page stay open.
  expect_equal(httr2::resp_status(through(open_proxy, "api/v1/health")), 200L)
  expect_equal(httr2::resp_status(through(open_proxy, "")), 200L)
  expect_equal(httr2::resp_status(through(open_proxy, "api/v1/meta")), 403L)
  expect_equal(httr2::resp_status(through(open_proxy, "api/v1/dataset/exclusions")), 403L)

  # With the proxy injecting it, the calls the app makes work.
  for (path in c("api/v1/health", "api/v1/meta", "api/v1/datasets/demo", "api/v1/dataset/preview",
                 "api/v1/dataset/schema", "api/v1/dataset/exclusions",
                 "api/v1/dataset/qc?id=USUBJID&time=ACTUAL_TIME&concentration=CONC&dose=DOSE&route=ROUTE")) {
    resp <- through(injecting, path)
    expect_equal(httr2::resp_status(resp), 200L, info = path)
  }
  calc <- through(injecting, "api/v1/analysis/calculate", "POST", list(
    id = "USUBJID", time = "ACTUAL_TIME", concentration = "CONC", dose = "DOSE", route = "ROUTE",
    metrics = list("cmax", "auclast")
  ))
  expect_equal(httr2::resp_status(calc), 200L)
  started <- through(injecting, "api/v1/jobs", "POST", list(kind = "outliers", params = list()))
  expect_equal(httr2::resp_status(started), 202L)
  job_id <- httr2::resp_body_json(started)$data$job_id
  job_deadline <- Sys.time() + 60
  repeat {
    job <- httr2::resp_body_json(through(injecting, paste0("api/v1/jobs/", job_id)))$data
    if (job$state %in% c("done", "failed", "cancelled") || Sys.time() > job_deadline) break
    Sys.sleep(0.5)
  }
  expect_identical(job$state, "done")

  # A cross-site write that reaches the server through the injecting proxy is still refused.
  attack <- through(
    injecting, "api/v1/dataset/exclude", "POST",
    list(id = "USUBJID", time = "ACTUAL_TIME", profiles = list("cohort-01"), source = "attacker"),
    headers = list(`Sec-Fetch-Site` = "cross-site", Origin = "https://evil.example")
  )
  expect_equal(httr2::resp_status(attack), 403L)
  listing <- through(injecting, "api/v1/dataset/exclusions?id=USUBJID&time=ACTUAL_TIME&concentration=CONC")
  expect_identical(httr2::resp_body_json(listing)$data$excluded_count, 0L)
})

test_that("a cross-site write through the proxy is refused by an ordinary opnca_app() session too", {
  withr::local_envvar(clear_platform_env)
  session <- local_app_with(data = read.csv(system.file("extdata", "cohort_sample.csv", package = "opnca")),
                            allowed_hosts = PROXY_HOST)
  base <- local_proxy(as.integer(sub(".*:([0-9]+)/.*", "\\1", session$url())))
  body <- list(id = "USUBJID", time = "ACTUAL_TIME", profiles = list("cohort-01"), source = "attacker")
  attack <- through(base, "api/v1/dataset/exclude", "POST", body,
                    headers = list(`Sec-Fetch-Site` = "cross-site"))
  expect_equal(httr2::resp_status(attack), 403L)
  listing <- through(base, "api/v1/dataset/exclusions?id=USUBJID&time=ACTUAL_TIME&concentration=CONC")
  expect_identical(httr2::resp_body_json(listing)$data$excluded_count, 0L)
  # The page's own writes (same-origin) and reads are not affected.
  own <- through(base, "api/v1/dataset/exclude", "POST", body, headers = list(`Sec-Fetch-Site` = "same-origin"))
  expect_equal(httr2::resp_status(own), 200L)
})
