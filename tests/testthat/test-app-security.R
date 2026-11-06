test_that(".opnca_assert_loopback_host accepts loopback and rejects everything else", {
  expect_identical(.opnca_assert_loopback_host("127.0.0.1"), "127.0.0.1")
  expect_identical(.opnca_assert_loopback_host("localhost"), "localhost")
  expect_error(.opnca_assert_loopback_host("0.0.0.0"), "only supports binding")
})

test_that(".opnca_loopback_authorities lists both loopback spellings", {
  expect_setequal(.opnca_loopback_authorities(8080), c("127.0.0.1:8080", "localhost:8080"))
})

test_that(".opnca_valid_host_header accepts only the bound loopback authority", {
  expect_true(.opnca_valid_host_header("127.0.0.1:8080", 8080))
  expect_true(.opnca_valid_host_header("localhost:8080", 8080))
  expect_false(.opnca_valid_host_header("evil.example.com", 8080))
  expect_false(.opnca_valid_host_header("127.0.0.1:9999", 8080))
  expect_false(.opnca_valid_host_header(NULL, 8080))
})

test_that(".opnca_valid_host_header accepts allowed proxy hosts carried on the port (#24)", {
  port <- .opnca_app_port(8080, c("proxy.example", "wb.example:8443"))
  expect_true(.opnca_valid_host_header("127.0.0.1:8080", port))
  expect_true(.opnca_valid_host_header("proxy.example", port))
  expect_true(.opnca_valid_host_header("PROXY.example:443", port))
  expect_true(.opnca_valid_host_header("wb.example:8443", port))
  expect_false(.opnca_valid_host_header("wb.example:9999", port))
  expect_false(.opnca_valid_host_header("evil.example.com", port))
  expect_false(.opnca_valid_host_header("", port))
  expect_true(.opnca_valid_host_header("anything.example", .opnca_app_port(8080, "*")))
  # A bare port keeps the strict loopback-only check.
  expect_false(.opnca_valid_host_header("proxy.example", 8080L))
})

test_that(".opnca_app_normalize_allowed_hosts splits, trims and validates", {
  expect_identical(.opnca_app_normalize_allowed_hosts(NULL), character())
  expect_identical(
    .opnca_app_normalize_allowed_hosts(c("a.example, b.example:80", "[::1]:8080", "a.example")),
    c("a.example", "b.example:80", "[::1]:8080")
  )
  expect_error(.opnca_app_normalize_allowed_hosts("https://a.example/"), "host:port")
  expect_error(.opnca_app_normalize_allowed_hosts("a.example/path"), "host:port")
  expect_error(.opnca_app_normalize_allowed_hosts(1), "character vector")
})

test_that(".opnca_app_allowed_hosts prefers the argument, then the env var, then platform detection", {
  clear <- c(OPNCA_APP_ALLOWED_HOSTS = "", VSCODE_PROXY_URI = "", RS_SERVER_URL = "", RSTUDIO_PROXY_PATH = "")
  withr::local_envvar(clear)
  expect_identical(.opnca_app_allowed_hosts(), character())
  expect_identical(.opnca_app_allowed_hosts("given.example"), "given.example")

  withr::with_envvar(c(OPNCA_APP_ALLOWED_HOSTS = "env.example,other:81"), {
    expect_identical(.opnca_app_allowed_hosts(), c("env.example", "other:81"))
    expect_identical(.opnca_app_allowed_hosts("given.example"), "given.example")
  })
  withr::with_envvar(c(VSCODE_PROXY_URI = "https://code.example:8443/proxy/{{port}}/"), {
    expect_identical(.opnca_app_allowed_hosts(), "code.example")
  })
  withr::with_envvar(c(RS_SERVER_URL = "https://wb.example.com/", RSTUDIO_PROXY_PATH = "/p/abc"), {
    expect_identical(.opnca_app_allowed_hosts(), "wb.example.com")
  })
  # Detected platform, but no absolute URL to take a host from.
  withr::with_envvar(c(VSCODE_PROXY_URI = "./proxy/{{port}}/"), {
    expect_identical(.opnca_app_allowed_hosts(), "*")
  })
})

test_that("an explicit allowed_hosts is never widened by inherited proxy variables (#40)", {
  proxy_env <- c(
    OPNCA_APP_ALLOWED_HOSTS = "env.example", VSCODE_PROXY_URI = "./proxy/{{port}}/",
    RS_SERVER_URL = "https://wb.example.com/", RSTUDIO_PROXY_PATH = "/p/abc"
  )
  withr::with_envvar(proxy_env, {
    expect_identical(.opnca_app_allowed_hosts("given.example"), "given.example")
    port <- .opnca_app_port(8080, .opnca_app_allowed_hosts("given.example"))
    expect_true(.opnca_valid_host_header("given.example", port))
    expect_false(.opnca_valid_host_header("wb.example.com", port))
    expect_false(.opnca_valid_host_header("anything.example", port))
    # A value that was given but names nothing must not fall back to detection.
    for (empty in list("", ",", " , ", character(0))) {
      expect_error(.opnca_app_allowed_hosts(empty), "names no host")
    }
    # Unset still means "detect".
    expect_identical(.opnca_app_allowed_hosts(NULL), "env.example")
  })
})

# ---- Cross-site rejection and the launcher token (#40) ---------------------

guard_request <- function(headers = list(), method = "POST") {
  list(method = method, get_header = function(name) headers[[name]])
}
guard_response <- function() new.env(parent = emptyenv())

test_that("a cross-site write is refused whether or not a token is set", {
  for (config in list(list(), list(api_token = "0123456789abcdef-token"))) {
    response <- guard_response()
    blocked <- .opnca_guard_route(
      guard_request(list(`Sec-Fetch-Site` = "cross-site", `X-Opnca-Api-Token` = "0123456789abcdef-token")),
      response, config
    )
    expect_identical(response$status, 403L)
    expect_identical(blocked$error$code, "FORBIDDEN")
    expect_false(blocked$ok)
  }
})

test_that("same-origin, none, same-site and missing Sec-Fetch-Site pass; reads are never blocked", {
  for (site in list("same-origin", "none", "same-site", NULL)) {
    headers <- if (is.null(site)) list() else list(`Sec-Fetch-Site` = site)
    expect_null(.opnca_guard_route(guard_request(headers), guard_response(), list()))
  }
  response <- guard_response()
  expect_null(.opnca_guard_route(
    guard_request(list(`Sec-Fetch-Site` = "cross-site"), method = "GET"), response, list()
  ))
  expect_null(response$status)
})

test_that("with an api_token every route but health needs the header", {
  config <- list(api_token = "0123456789abcdef-token")
  for (headers in list(list(), list(`X-Opnca-Api-Token` = "wrong"), list(`X-Opnca-Api-Token` = ""))) {
    response <- guard_response()
    blocked <- .opnca_guard_route(guard_request(headers, "GET"), response, config)
    expect_identical(response$status, 403L)
    expect_identical(blocked$error$code, "FORBIDDEN")
  }
  expect_null(.opnca_guard_route(
    guard_request(list(`X-Opnca-Api-Token` = "0123456789abcdef-token"), "GET"), guard_response(), config
  ))
  # The health probe stays open.
  expect_null(.opnca_guard_route(guard_request(list(), "GET"), guard_response(), config, public = TRUE))
  # But a cross-site write is refused even there.
  response <- guard_response()
  .opnca_guard_route(guard_request(list(`Sec-Fetch-Site` = "cross-site")), response, config, public = TRUE)
  expect_identical(response$status, 403L)
})

test_that("the guard wrapper keeps a handler's arguments and stops it from running when refused", {
  seen <- NULL
  handler <- function(request, response, body, name) {
    seen <<- list(body = body, name = name)
    list(ok = TRUE)
  }
  guarded <- .opnca_guard_handler(handler, list(api_token = "0123456789abcdef-token"))
  expect_named(formals(guarded), c("request", "response", "body", "name"))

  response <- guard_response()
  refused <- guarded(guard_request(list()), response, list(a = 1), "x")
  expect_identical(response$status, 403L)
  expect_null(seen)

  response <- guard_response()
  ok <- guarded(guard_request(list(`X-Opnca-Api-Token` = "0123456789abcdef-token")), response, list(a = 1), "x")
  expect_true(ok$ok)
  expect_identical(seen, list(body = list(a = 1), name = "x"))

  # A handler that declares neither request nor response still gets guarded.
  bare <- .opnca_guard_handler(function() list(ok = TRUE), list())
  expect_named(formals(bare), c("request", "response"))
  expect_true(bare(guard_request(list()), guard_response())$ok)
  refused <- bare(guard_request(list(`Sec-Fetch-Site` = "cross-site")), guard_response())
  expect_false(refused$ok)
})

test_that("the wrapper adds only the formals a handler lacks, whichever one it has", {
  # response only: `request` is added, and the handler still gets its own `response`
  seen <- NULL
  response_only <- .opnca_guard_handler(function(response) {
    seen <<- response
    list(ok = TRUE)
  }, list(api_token = "0123456789abcdef-token"))
  expect_named(formals(response_only), c("response", "request"))
  response <- guard_response()
  ok <- response_only(
    request = guard_request(list(`X-Opnca-Api-Token` = "0123456789abcdef-token")), response = response
  )
  expect_true(ok$ok)
  expect_identical(seen, response)
  seen <- NULL
  response <- guard_response()
  refused <- response_only(request = guard_request(list()), response = response)
  expect_false(refused$ok)
  expect_identical(response$status, 403L)
  expect_null(seen)
})

test_that("wrappers built in a loop each keep their own handler and public flag", {
  config <- list(api_token = "0123456789abcdef-token")
  make <- function(name) {
    force(name)
    function(request) list(name = name)
  }
  guarded <- list()
  # A for loop, as the route registration uses: arguments are lazy promises.
  for (route in list(list("health", TRUE), list("meta", FALSE))) {
    guarded[[route[[1]]]] <- .opnca_guard_handler(make(route[[1]]), config, public = route[[2]])
  }
  anonymous <- guard_request(list(), "GET")
  expect_identical(guarded$health(anonymous, guard_response())$name, "health")
  response <- guard_response()
  expect_false(guarded$meta(anonymous, response)$ok)
  expect_identical(response$status, 403L)
})

test_that("a cross-site form POST to dataset/exclude is refused and changes nothing", {
  env <- new.env(parent = emptyenv())
  env$data <- .opnca_app_load_demo_dataset("cohort_sample.csv")
  port <- 4242L
  exclude <- .opnca_guard_handler(
    function(request, response, body) .opnca_route_dataset_exclude(request, response, body, port, env),
    list()
  )
  attack <- list(id = "USUBJID", time = "ACTUAL_TIME", profiles = list("cohort-01"), source = "attacker")
  for (config in list(list(), list(api_token = "0123456789abcdef-token"))) {
    guarded <- .opnca_guard_handler(
      function(request, response, body) .opnca_route_dataset_exclude(request, response, body, port, env),
      config
    )
    request <- guard_request(list(
      Host = "127.0.0.1:4242", `Sec-Fetch-Site` = "cross-site", Origin = "https://evil.example",
      `X-Opnca-Api-Token` = "0123456789abcdef-token"
    ))
    response <- guard_response()
    res <- guarded(request, response, attack)
    expect_identical(response$status, 403L)
    expect_false(res$ok)
    expect_null(env$data$OPNCA_EXCLUDED)
  }
  # The same request from the app's own page goes through.
  allowed <- exclude(guard_request(list(Host = "127.0.0.1:4242", `Sec-Fetch-Site` = "same-origin")),
                     guard_response(), attack)
  expect_true(allowed$ok)
  expect_gt(allowed$data$excluded_count, 0L)
})

test_that("the api_token is kept by the session but is not in the meta the browser reads", {
  skip_if_not_installed("plumber2")
  csv <- tempfile(fileext = ".csv")
  file.copy(system.file("extdata", "cohort_sample.csv", package = "opnca"), csv)
  session <- .opnca_serve_prepare(csv, port = 4242L, api_token = "0123456789abcdef-token")
  expect_identical(session$config$api_token, "0123456789abcdef-token")
  meta <- .opnca_route_meta(
    list(get_header = function(name) list(Host = "127.0.0.1:4242")[[name]]), 4242L, session$dataset_env
  )
  expect_false(grepl("api_token|0123456789abcdef", jsonlite::toJSON(meta, auto_unbox = TRUE)))
})

test_that(".opnca_app_normalize_base_path adds slashes and rejects non-paths", {
  expect_identical(.opnca_app_normalize_base_path(NULL), "/")
  expect_identical(.opnca_app_normalize_base_path(""), "/")
  expect_identical(.opnca_app_normalize_base_path("apps/opnca"), "/apps/opnca/")
  expect_identical(.opnca_app_normalize_base_path("//apps//opnca/"), "/apps/opnca/")
  expect_error(.opnca_app_normalize_base_path("https://x/apps/"), "URL path")
  expect_error(.opnca_app_normalize_base_path("/apps/../etc/"), "URL path")
  expect_error(.opnca_app_normalize_base_path('/a"b/'), "URL path")
  expect_error(.opnca_app_normalize_base_path(c("/a/", "/b/")), "single string")
})
