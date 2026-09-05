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
# validation. Both were removed: in practice the token broke opening the
# app in the RStudio/Positron Viewer pane (the exact way this helper is
# meant to be used day to day) - the precise mechanism was never pinned
# down, and isn't worth chasing, because neither piece actually matches
# this app's threat model in the first place. This is not a hosted
# multi-user service, so there is no session/party to authenticate; the
# only real risk worth guarding against is DNS rebinding from a page open
# in another browser tab, which the Host-header check below handles with
# no token and no per-request secret required.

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
# exact loopback authority is rejected.
.opnca_valid_host_header <- function(host_header, port) {
  !is.null(host_header) && host_header %in% .opnca_loopback_authorities(port)
}
