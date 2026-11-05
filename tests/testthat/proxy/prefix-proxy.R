# A minimal reverse proxy for tests (opnca-r#24): it listens on loopback,
# serves an upstream opnca app under a path prefix, strips that prefix before
# forwarding (as Posit Workbench and code-server do), and forwards its own
# Host header instead of the upstream's, so the app's Host check sees a
# non-loopback authority.
#
# Usage: Rscript prefix-proxy.R <listen-port> <upstream-port> <prefix> <host>
args <- commandArgs(trailingOnly = TRUE)
listen <- as.integer(args[[1]])
upstream <- as.integer(args[[2]])
prefix <- args[[3]] # "/some/prefix/"
host_header <- args[[4]]
`%||%` <- function(x, y) if (is.null(x)) y else x
bare_prefix <- sub("/$", "", prefix)

forward <- function(req) {
  path <- req$PATH_INFO
  if (identical(path, bare_prefix)) {
    rest <- "/"
  } else if (startsWith(path, prefix)) {
    rest <- substring(path, nchar(prefix))
  } else {
    return(list(status = 404L, headers = list("Content-Type" = "text/plain"), body = "not under the prefix"))
  }
  query <- req$QUERY_STRING
  if (nzchar(query) && !startsWith(query, "?")) query <- paste0("?", query)

  handle <- curl::new_handle()
  headers <- list(Host = host_header)
  if (!is.null(req$CONTENT_TYPE) && nzchar(req$CONTENT_TYPE)) headers[["Content-Type"]] <- req$CONTENT_TYPE
  do.call(curl::handle_setheaders, c(list(handle), headers))
  if (identical(req$REQUEST_METHOD, "POST")) {
    body <- req$rook.input$read()
    curl::handle_setopt(handle, customrequest = "POST", postfields = body, postfieldsize = length(body))
  }
  res <- curl::curl_fetch_memory(paste0("http://127.0.0.1:", upstream, rest, query), handle = handle)
  list(
    status = res$status_code,
    headers = list("Content-Type" = res$type %||% "application/octet-stream"),
    body = res$content
  )
}

server <- httpuv::startServer("127.0.0.1", listen, list(call = forward))
cat("PROXY_READY\n")
flush(stdout())
repeat httpuv::service(100)
