# Local-app security helpers for opnca_app() (opnca-r issue #3).
#
# This is a personal, single-user local visualization helper - not a
# multi-user service and not meant to run on a shared or remote host - so
# the security surface is kept correspondingly small: loopback-only
# binding, plus a Host-header check that costs nothing and needs no secret
# a client has to carry around (DNS-rebinding mitigation: a malicious page
# a user has open in another tab cannot make a request whose Host header
# names this exact loopback authority, no matter what hostname it
# resolves to).
#
# An earlier version of this file also carried a bearer-token scheme
# (adapted from ~/gitneighbr's own local-tool pattern) plus Origin-header
# validation, and both were removed: in practice the token broke opening
# the app in the RStudio/Positron Viewer pane (the exact way this helper is
# meant to be used day to day), because the page itself would have had to
# carry the secret. That decision stands for opnca_app(): there is no
# session/party to authenticate, and the browser front end never holds a
# secret.
#
# Two things were added back later (opnca-r#40), neither of which needs the
# page to know anything:
#
# * Cross-site rejection. The Host check does not stop a cross-site *simple*
#   request: a page on another site can send a form POST or a no-cors fetch
#   (urlencoded, multipart or text/plain body, so no CORS preflight) to
#   http://127.0.0.1:<port>/..., and the browser sends a Host header that
#   passes. Every current browser labels such a request `Sec-Fetch-Site:
#   cross-site`, and the Viewer pane and same-origin proxies send
#   `same-origin` or `none`, so a non-GET request labelled cross-site is
#   refused on every server. An `Origin` check was left out on purpose: a
#   proxy that rewrites Host would make legitimate same-origin requests
#   fail it.
# * An opt-in launcher token (`api_token` of opnca_serve()). A supervising
#   launcher that proxies the session sets it and has the proxy inject the
#   `X-Opnca-Api-Token` header; the child's loopback port is still reachable
#   directly from the browser, so the proxy cannot protect it alone. The
#   header is a custom one, so any cross-origin request needs a CORS
#   preflight, which fails because the app sends no CORS headers.

# opnca_app() never binds to a non-loopback address: it has no
# authentication and no business being reachable from other machines on
# the network.
.opnca_assert_loopback_host <- function(host) {
  if (!identical(host, "127.0.0.1") && !identical(host, "localhost")) {
    stop(
      "opnca_app() only supports binding to '127.0.0.1' or 'localhost', not '",
      host, "'.",
      call. = FALSE
    )
  }
  invisible(host)
}

# The `Host` values a loopback-bound server on `port` may legitimately see.
# Both spellings of loopback are always accepted regardless of which one
# the session was actually opened with - either is safe (both stay
# on-machine), and a DNS-rebinding attacker's hostname can never equal
# either literal string, no matter what it resolves to.
.opnca_loopback_authorities <- function(port) {
  c(paste0("127.0.0.1:", port), paste0("localhost:", port))
}

# DNS-rebinding mitigation: a request whose `Host` header doesn't name this
# exact loopback authority, or an authority the person who launched the app
# allowed explicitly (opnca-r#24), is rejected.
#
# `allowed` defaults to the list carried on `port` (see .opnca_app_port()),
# so the many route handlers that only receive `port` need no other change.
# An entry without a port ("proxy.example") matches that host on any port;
# "proxy.example:8443" matches that authority exactly; "*" accepts any Host.
# The server stays bound to loopback whatever this list says, so an allowed
# authority can only be reached through something already on this machine
# (a reverse proxy such as Posit Workbench, code-server or a launcher).
.opnca_valid_host_header <- function(host_header, port, allowed = attr(port, "allowed_hosts")) {
  if (is.null(host_header) || length(host_header) != 1L || !nzchar(host_header)) {
    return(FALSE)
  }
  if (host_header %in% .opnca_loopback_authorities(as.integer(port))) {
    return(TRUE)
  }
  if (length(allowed) == 0L) {
    return(FALSE)
  }
  if ("*" %in% allowed) {
    return(TRUE)
  }
  header <- tolower(host_header)
  header_host <- sub(":[0-9]+$", "", header)
  allowed <- tolower(allowed)
  with_port <- grepl(":[0-9]+$", allowed)
  header %in% allowed[with_port] || header_host %in% allowed[!with_port]
}

# Attach the allowed-host list to the port every route handler receives.
.opnca_app_port <- function(port, allowed_hosts = character()) {
  port <- as.integer(port)
  if (length(allowed_hosts) > 0L) {
    attr(port, "allowed_hosts") <- allowed_hosts
  }
  port
}

# Normalise an `allowed_hosts` value: a character vector or one
# comma-separated string of host or host:port entries (no scheme, no path).
.opnca_app_normalize_allowed_hosts <- function(allowed_hosts) {
  if (is.null(allowed_hosts)) {
    return(character())
  }
  if (!is.character(allowed_hosts)) {
    stop("`allowed_hosts` must be a character vector.", call. = FALSE)
  }
  hosts <- trimws(unlist(strsplit(allowed_hosts, ",", fixed = TRUE), use.names = FALSE))
  hosts <- hosts[nzchar(hosts)]
  ok <- hosts == "*" | grepl("^[A-Za-z0-9._-]+(:[0-9]+)?$", hosts) |
    grepl("^\\[[0-9A-Fa-f:]+\\](:[0-9]+)?$", hosts)
  bad <- hosts[!ok]
  if (length(bad) > 0L) {
    stop(
      "`allowed_hosts` entries must be a host or host:port (no scheme or path): ",
      paste(bad, collapse = ", "), call. = FALSE
    )
  }
  unique(hosts)
}

# The authority (host[:port]) of an absolute http(s) URL, or NULL.
.opnca_url_authority <- function(url) {
  if (!nzchar(url) || !grepl("^https?://", url, ignore.case = TRUE)) {
    return(NULL)
  }
  authority <- sub("^https?://([^/?#]+).*$", "\\1", url, ignore.case = TRUE)
  authority <- sub("^.*@", "", authority)
  # Templates such as code-server's "{{port}}" never belong to the authority.
  if (!nzchar(authority) || grepl("[{}]", authority)) NULL else authority
}

# Resolve the allowed hosts for a session, in order of precedence:
# 1. the `allowed_hosts` argument;
# 2. the OPNCA_APP_ALLOWED_HOSTS environment variable (comma-separated);
# 3. when the session runs inside Posit Workbench or code-server (they set
#    RSTUDIO_PROXY_PATH, RS_SERVER_URL or VSCODE_PROXY_URI), the host named
#    by those platforms' own URLs, so their proxy's forwarded Host passes;
#    if the platform is detected but names no absolute URL, any Host is
#    accepted - the server is still bound to loopback, so only the platform's
#    own proxy can reach it (opnca-r#24's original proposal).
# Otherwise the list is empty and only loopback authorities pass.
.opnca_app_allowed_hosts <- function(allowed_hosts = NULL) {
  explicit <- .opnca_app_normalize_allowed_hosts(allowed_hosts)
  if (length(explicit) > 0L) {
    return(explicit)
  }
  # A value that was given but names no host ("", ",", character(0)) must not
  # fall back to auto-detection, which can widen the check to any Host.
  if (!is.null(allowed_hosts)) {
    stop(
      "`allowed_hosts` was given but names no host; use NULL to leave it unset.",
      call. = FALSE
    )
  }
  from_env <- .opnca_app_normalize_allowed_hosts(Sys.getenv("OPNCA_APP_ALLOWED_HOSTS", ""))
  if (length(from_env) > 0L) {
    return(from_env)
  }
  markers <- Sys.getenv(c("VSCODE_PROXY_URI", "RS_SERVER_URL", "RSTUDIO_PROXY_PATH"), "")
  if (!any(nzchar(markers))) {
    return(character())
  }
  derived <- unlist(lapply(markers[c("VSCODE_PROXY_URI", "RS_SERVER_URL")], .opnca_url_authority))
  derived <- unique(sub(":[0-9]+$", "", derived))
  if (length(derived) > 0L) derived else "*"
}

# A base path is where a reverse proxy exposes the app ("/apps/opnca/").
# Normalised to start and end with "/"; NULL or "" or "/" means none.
.opnca_app_normalize_base_path <- function(base_path) {
  if (is.null(base_path)) {
    return("/")
  }
  if (!is.character(base_path) || length(base_path) != 1L || is.na(base_path)) {
    stop("`base_path` must be a single string such as \"/apps/opnca/\".", call. = FALSE)
  }
  path <- trimws(base_path)
  if (!nzchar(path) || identical(path, "/")) {
    return("/")
  }
  if (grepl("^[a-z]+://", path, ignore.case = TRUE) || grepl("[?#\\\\]|\\.\\.", path) ||
      !grepl("^/?[A-Za-z0-9._~@:%+/-]+$", path)) {
    stop("`base_path` must be a URL path such as \"/apps/opnca/\", not '", base_path, "'.", call. = FALSE)
  }
  path <- gsub("/+", "/", paste0("/", path, "/"))
  path
}

# TRUE for a state-changing request that the browser labelled cross-site.
.opnca_cross_site_request <- function(request) {
  method <- toupper(as.character(request$method %||% "GET"))
  if (method %in% c("GET", "HEAD", "OPTIONS")) {
    return(FALSE)
  }
  site <- request$get_header("Sec-Fetch-Site")
  is.character(site) && length(site) == 1L && identical(tolower(trimws(site)), "cross-site")
}

# What runs before every API handler (opnca-r#40): refuse cross-site writes
# and, when the session was launched with an `api_token`, require it in the
# `X-Opnca-Api-Token` header. `public` routes (the health probe) skip the
# token only. Returns NULL to let the request through, otherwise the 403
# envelope (and sets the status).
.opnca_guard_route <- function(request, response, config, public = FALSE) {
  if (.opnca_cross_site_request(request)) {
    response$status <- 403L
    return(.opnca_error_envelope("FORBIDDEN", "Cross-site requests are not accepted."))
  }
  token <- config$api_token
  if (!public && !is.null(token) &&
      !.opnca_constant_time_equal(request$get_header("X-Opnca-Api-Token"), token)) {
    response$status <- 403L
    return(.opnca_error_envelope("FORBIDDEN", "Missing or wrong API token."))
  }
  NULL
}

# Wrap a route handler so .opnca_guard_route() runs first. plumber2 hands a
# handler the arguments named in its formals, so the wrapper keeps the
# handler's formals and adds `request` and `response` when it lacks them.
.opnca_guard_handler <- function(handler, config, public = FALSE) {
  # Called in a loop over routes: force the promises now, or every wrapper
  # would see the last iteration's values.
  force(handler)
  force(config)
  force(public)
  inner <- names(formals(handler))
  fm <- formals(handler)
  extra <- setdiff(c("request", "response"), inner)
  fm <- c(fm, stats::setNames(rep(list(quote(expr = )), length(extra)), extra))
  guarded <- function() {
    # `request` and `response` are formals added below when the handler lacks
    # them, so read them from the frame instead of naming them as variables.
    frame <- mget(c("request", "response"))
    blocked <- .opnca_guard_route(frame$request, frame$response, config, public)
    if (!is.null(blocked)) {
      return(blocked)
    }
    call <- as.call(c(list(handler), stats::setNames(lapply(inner, as.name), inner)))
    eval(call, environment())
  }
  formals(guarded) <- fm
  guarded
}
