// Collects everything that should never happen silently while a page is
// driven: uncaught exceptions, console errors, failed requests and HTTP
// error responses. `flush()` returns and clears what accumulated since the
// last call, so an invariant check can attribute problems to one action.
function attachMonitor(page) {
  const seen = { pageErrors: [], consoleErrors: [], serverErrors: [], clientErrors: [], requestFailures: [] };
  page.on("pageerror", (e) => seen.pageErrors.push(String(e && e.message ? e.message : e)));
  page.on("console", (m) => {
    // The browser also logs every 4xx/5xx as "Failed to load resource": those
    // are tracked (with URL and status) through the response listener instead.
    if (m.type() === "error" && !/Failed to load resource/.test(m.text())) {
      seen.consoleErrors.push(m.text());
    }
  });
  page.on("response", (r) => {
    const status = r.status();
    const url = r.url();
    if (/favicon\.ico/.test(url)) {
      return;
    }
    if (status >= 500) {
      seen.serverErrors.push(status + " " + r.request().method() + " " + url);
    } else if (status >= 400) {
      seen.clientErrors.push(status + " " + r.request().method() + " " + url);
    }
  });
  page.on("requestfailed", (r) => {
    // Navigations aborted by a reload/goto are expected in the fuzz runs.
    const reason = (r.failure() && r.failure().errorText) || "";
    if (!/ERR_ABORTED|NS_BINDING_ABORTED/.test(reason)) {
      seen.requestFailures.push(r.method() + " " + r.url() + " " + reason);
    }
  });
  return {
    flush() {
      const copy = {};
      Object.keys(seen).forEach((k) => { copy[k] = seen[k].splice(0); });
      return copy;
    }
  };
}

module.exports = { attachMonitor };
