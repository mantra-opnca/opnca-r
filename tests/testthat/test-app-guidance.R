# Guidance hook for an embedding launcher (opnca-r#63): the ids health lists
# (test-app-server.R) match embed.js and the data-target markup in index.html.

www_text <- function(file) {
  paste(readLines(system.file("www", file, package = "opnca"), warn = FALSE), collapse = "\n")
}

js_list <- function(js, name) {
  m <- regmatches(js, regexpr(paste0("var ", name, " = \\[[^]]*\\]"), js))
  regmatches(m, gregexpr("opnca\\.[a-z0-9.-]+", m))[[1]]
}

test_that("health, embed.js and the markup name the same guidance ids", {
  g <- .opnca_app_guidance()
  js <- www_text("embed.js")
  html <- www_text("index.html")
  marked <- regmatches(html, gregexpr('data-target="[^"]+"', html))[[1]]
  marked <- sub('^data-target="([^"]+)"$', "\\1", marked)

  expect_setequal(js_list(js, "TARGETS"), as.character(g$targets))
  expect_setequal(marked, as.character(g$targets))
  for (id in as.character(g$conditions)) {
    expect_match(js, paste0('"', id, '": function'), fixed = TRUE)
  }
  expect_match(html, '<script src="embed.js"></script>', fixed = TRUE)
})

test_that("embed.js reads only its parent on its own origin and replies only there", {
  js <- www_text("embed.js")
  expect_match(js, "event.origin !== window.location.origin || event.source !== window.parent", fixed = TRUE)
  posts <- regmatches(js, gregexpr("postMessage\\(", js))[[1]]
  expect_length(posts, 1L)
  expect_match(js, "window.location.origin\n    );", fixed = TRUE)
  # It never acts on the page: no clicks, submits, focus moves or view changes.
  for (bad in c(".click(", ".submit(", ".focus(", "opncaShowView", "location.hash", "dispatchEvent", "innerHTML")) {
    expect_false(grepl(bad, js, fixed = TRUE), info = bad)
  }
})
