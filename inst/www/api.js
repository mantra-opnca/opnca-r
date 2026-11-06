// Thin fetch() wrapper: unwraps the {ok, data, error} envelope every route
// returns. opnca_app() is a personal, single-user local helper (see
// vignette("a09-interactive-app")) - the page holds no login or token, so
// there is nothing to attach here beyond a plain same-origin fetch. A
// launcher that set `api_token` adds its X-Opnca-Api-Token header in the
// proxy that forwards these requests, never here.
window.opncaApi = (function () {
  // Callers name routes as "/api/v1/...". Resolve them against the page's
  // base URL (the <base href> a base-path session injects, else the page's
  // own directory) rather than the host root, so they keep a reverse
  // proxy's prefix such as Workbench's /p/<id>/ or code-server's
  // /proxy/<port>/ (opnca-r#24).
  function url(path) {
    return new URL(String(path).replace(/^\/+/, ""), document.baseURI).toString();
  }

  async function request(path, options) {
    var response = await fetch(url(path), options || {});
    var envelope;
    try {
      envelope = await response.json();
    } catch (e) {
      throw new Error("Server returned an unreadable response (HTTP " + response.status + ").");
    }
    if (!response.ok || envelope.ok === false) {
      var message = (envelope.error && envelope.error.message) || "HTTP " + response.status;
      throw new Error(message);
    }
    return envelope.data;
  }

  function getJson(path) {
    return request(path, { method: "GET" });
  }

  function postJson(path, body) {
    return request(path, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body || {})
    });
  }

  function postText(path, text) {
    return request(path, {
      method: "POST",
      headers: { "Content-Type": "text/plain" },
      body: text
    });
  }

  // Long analyses run as server-side jobs: start one, poll until it settles,
  // and resolve with its result. `onTick(job)` fires on every poll (elapsed
  // time etc.); `onStart(jobId)` once the job exists, so the caller can cancel.
  // A cancelled job rejects with err.cancelled = true.
  async function runJob(kind, params, hooks) {
    hooks = hooks || {};
    var job = await postJson("/api/v1/jobs", { kind: kind, params: params || {} });
    if (hooks.onStart) { hooks.onStart(job.job_id); }
    if (hooks.onTick) { hooks.onTick(job); }
    var failures = 0;
    while (true) {
      await new Promise(function (resolve) { window.setTimeout(resolve, 500); });
      try {
        job = await getJson("/api/v1/jobs/" + encodeURIComponent(job.job_id));
        failures = 0;
      } catch (e) {
        // A single dropped poll is not the end of the job; give up after a few.
        failures += 1;
        if (failures >= 6) {
          throw new Error("Lost contact with the analysis server: " + e.message);
        }
        continue;
      }
      if (hooks.onTick) { hooks.onTick(job); }
      if (job.state === "done") { return job.result; }
      if (job.state === "failed") { throw new Error(job.error || "The analysis failed."); }
      if (job.state === "cancelled") {
        var cancelled = new Error("cancelled");
        cancelled.cancelled = true;
        throw cancelled;
      }
    }
  }

  function cancelJob(jobId) {
    return postJson("/api/v1/jobs/" + encodeURIComponent(jobId) + "/cancel", {});
  }

  return { url: url, getJson: getJson, postJson: postJson, postText: postText, runJob: runJob, cancelJob: cancelJob };
})();
