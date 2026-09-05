// Thin fetch() wrapper: unwraps the {ok, data, error} envelope every route
// returns. opnca_app() is a personal, single-user local helper (see
// vignette("a09-interactive-app")) - it has no login/token model, so there
// is nothing to attach here beyond a plain same-origin fetch.
window.opncaApi = (function () {
  async function request(path, options) {
    var response = await fetch(path, options || {});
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

  return { getJson: getJson, postJson: postJson, postText: postText };
})();
