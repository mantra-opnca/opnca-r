# httpuv/processx are opnca_app()'s Suggests-only, opt-in dependencies - skip
# cleanly rather than error on a check environment that doesn't have them.
testthat::skip_if_not_installed("httpuv")
testthat::skip_if_not_installed("processx")

# .opnca_app_find_free_port() has a documented, accepted small TOCTOU race
# (see its own comment in R/app-serve.R): the port it returns is confirmed
# free at check time, but nothing stops another process - including a
# nearby test in this same suite - from grabbing it before httpuv actually
# binds. Retrying with a fresh port on a bind failure keeps these tests
# from being flaky without touching that documented, accepted product
# behavior itself.
start_test_server <- function(tries = 5L) {
  # binds a real localhost socket; not on CRAN's shared machines (opnca-r#12)
  testthat::skip_on_cran()
  for (i in seq_len(tries)) {
    port <- .opnca_app_find_free_port()
    srv <- tryCatch(
      httpuv::startServer("127.0.0.1", port, list(call = function(req) list(status = 200L, body = "ok"))),
      error = function(e) NULL
    )
    if (!is.null(srv)) {
      return(list(server = srv, port = port))
    }
  }
  stop("start_test_server: could not bind a test server after ", tries, " attempts.", call. = FALSE)
}

test_that(".opnca_app_find_free_port returns a bindable port", {
  port <- .opnca_app_find_free_port()
  expect_true(is.numeric(port))
  expect_false(.opnca_app_port_is_open("127.0.0.1", port))
})

test_that(".opnca_app_port_is_open reflects whether something is listening", {
  expect_false(.opnca_app_port_is_open("127.0.0.1", .opnca_app_find_free_port()))

  # httpuv's own getPort() just echoes back the requested port (0 = "let the
  # OS choose"), it does not resolve to the actual bound port - so bind an
  # explicit, pre-confirmed-free port instead of asking for an ephemeral one.
  started <- start_test_server()
  on.exit(httpuv::stopServer(started$server), add = TRUE)
  expect_true(.opnca_app_port_is_open("127.0.0.1", started$port))
})

test_that(".opnca_app_package_root finds the installed/loaded package", {
  expect_true(nzchar(.opnca_app_package_root()))
})

fake_process <- function(alive = TRUE, port_never_opens = TRUE) {
  list(
    is_alive = function() alive,
    wait = function() invisible(NULL),
    read_all_error = function() "boom",
    kill_tree = function() invisible(NULL)
  )
}

test_that(".opnca_wait_for_app_server errors when the process exits during startup", {
  proc <- fake_process(alive = FALSE)
  expect_error(
    .opnca_wait_for_app_server("127.0.0.1", .opnca_app_find_free_port(), proc, timeout = 1),
    "exited during startup"
  )
})

test_that(".opnca_wait_for_app_server times out and kills the tree if the port never opens", {
  proc <- fake_process(alive = TRUE)
  expect_error(
    .opnca_wait_for_app_server("127.0.0.1", .opnca_app_find_free_port(), proc, timeout = 0.3),
    "did not become ready"
  )
})

test_that(".opnca_wait_for_app_server returns once the port opens", {
  started <- start_test_server()
  on.exit(httpuv::stopServer(started$server), add = TRUE)
  proc <- fake_process(alive = TRUE)
  expect_true(isTRUE(.opnca_wait_for_app_server("127.0.0.1", started$port, proc, timeout = 3)))
})

test_that(".opnca_app_pids_listening_on_port returns integers from lsof output", {
  testthat::local_mocked_bindings(
    run = function(...) list(stdout = "111\n222\n"),
    .package = "processx"
  )
  expect_identical(.opnca_app_pids_listening_on_port(1234), c(111L, 222L))
})

test_that(".opnca_app_pids_listening_on_port returns an empty vector when nothing is listening", {
  testthat::local_mocked_bindings(
    run = function(...) list(stdout = ""),
    .package = "processx"
  )
  expect_identical(.opnca_app_pids_listening_on_port(1234), integer())
})

test_that(".opnca_app_pids_listening_on_port returns an empty vector when lsof itself errors", {
  testthat::local_mocked_bindings(
    run = function(...) stop("no such tool"),
    .package = "processx"
  )
  expect_identical(.opnca_app_pids_listening_on_port(1234), integer())
})

test_that(".opnca_app_pid_looks_like_app_server matches on command line content", {
  testthat::local_mocked_bindings(
    run = function(...) list(stdout = "R --vanilla -e opnca:::.run_app_server()"),
    .package = "processx"
  )
  expect_true(.opnca_app_pid_looks_like_app_server(123))

  for (cmd in c("R --no-echo -e opnca::opnca_serve(data_path='a.csv')",
                "R --no-echo --file=/lib/R/library/opnca/scripts/serve.R --args --data-path a.csv")) {
    testthat::local_mocked_bindings(run = function(...) list(stdout = cmd), .package = "processx")
    expect_true(.opnca_app_pid_looks_like_app_server(123), info = cmd)
  }

  testthat::local_mocked_bindings(
    run = function(...) list(stdout = "some-unrelated-process"),
    .package = "processx"
  )
  expect_false(.opnca_app_pid_looks_like_app_server(123))

  testthat::local_mocked_bindings(
    run = function(...) stop("ps failed"),
    .package = "processx"
  )
  expect_false(.opnca_app_pid_looks_like_app_server(123))
})

test_that(".opnca_app_kill_pid refuses to kill a PID that doesn't look like an app server", {
  testthat::local_mocked_bindings(
    run = function(...) list(stdout = "unrelated"),
    .package = "processx"
  )
  expect_error(.opnca_app_kill_pid(999), "refusing to kill")
})

test_that(".opnca_app_kill_pid kills a PID confirmed to look like an app server", {
  testthat::local_mocked_bindings(
    run = function(...) list(stdout = "opnca:::.run_app_server()"),
    .package = "processx"
  )
  killed <- FALSE
  testthat::local_mocked_bindings(
    pskill = function(...) {
      killed <<- TRUE
      TRUE
    },
    .package = "tools"
  )
  expect_true(.opnca_app_kill_pid(999))
  expect_true(killed)
})

test_that(".opnca_stop_app_on_port no-ops when the port isn't open", {
  expect_false(isTRUE(.opnca_stop_app_on_port("127.0.0.1", .opnca_app_find_free_port())))
})

test_that(".opnca_stop_app_on_port errors when the port is open but no PID can be found", {
  started <- start_test_server()
  on.exit(httpuv::stopServer(started$server), add = TRUE)

  testthat::local_mocked_bindings(
    .opnca_app_pids_listening_on_port = function(port) integer()
  )
  expect_error(.opnca_stop_app_on_port("127.0.0.1", started$port), "no listening PID")
})

test_that(".opnca_stop_app_on_port kills every PID listening on an open port", {
  started <- start_test_server()
  on.exit(httpuv::stopServer(started$server), add = TRUE)

  killed_pids <- integer()
  testthat::local_mocked_bindings(
    .opnca_app_pids_listening_on_port = function(port) c(111L, 222L),
    .opnca_app_kill_pid = function(pid) {
      killed_pids <<- c(killed_pids, pid)
      invisible(TRUE)
    }
  )
  expect_true(isTRUE(.opnca_stop_app_on_port("127.0.0.1", started$port)))
  expect_identical(killed_pids, c(111L, 222L))
})
