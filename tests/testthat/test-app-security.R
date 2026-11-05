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
