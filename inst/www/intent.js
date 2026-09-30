// What the current analysis is *for*. The terminal phase (the log-linear
// regression behind lambda_z) is only an estimand when a selected parameter
// depends on it, and it can only be estimated when profiles have enough
// points. Everything terminal-related in the UI - the regression overlay, the
// rules panel, per-profile half-life badges, the rule inputs on Analyze, the
// "too few points" warning - follows this one signal, so an analysis of
// Cmax / AUClast on sparse data isn't cluttered with machinery it won't use.
window.opncaIntent = (function () {
  // Parameters whose value comes from (or is extrapolated with) lambda_z.
  var TERMINAL_METRICS = [
    "lambda_z", "half_life", "aucinf_obs", "aucinf_pred", "pct_auc_extrapolated", "terminal_span",
    "number_terminal_half_lives", "cl", "vz", "cl_f", "vz_f", "mrt_inf", "vss", "mrt_system"
  ];
  var form = document.getElementById("codegen-form");
  var lastMode = null;

  function selectedMetrics() {
    return Array.prototype.filter.call(form.elements, function (el) {
      return el.type === "checkbox" && el.name.indexOf("metric_") === 0 && el.checked;
    }).map(function (el) { return el.name.replace("metric_", ""); });
  }

  function needsTerminal() {
    return selectedMetrics().some(function (m) { return TERMINAL_METRICS.indexOf(m) !== -1; });
  }

  function capable() {
    var qc = window.opncaQc;
    return !(qc && qc.summary && qc.summary.n_terminal_capable === 0);
  }

  // "on": estimated and shown. "not-requested": no selected parameter needs
  // it. "sparse": requested, but no profile has enough points to fit one.
  function terminalMode() {
    if (!needsTerminal()) { return "not-requested"; }
    return capable() ? "on" : "sparse";
  }

  function announce() {
    var mode = terminalMode();
    if (mode !== lastMode) {
      lastMode = mode;
      document.dispatchEvent(new CustomEvent("opnca:intent", { detail: { terminal: mode } }));
    }
  }

  form.addEventListener("input", announce);
  document.addEventListener("opnca:qc", announce);
  lastMode = terminalMode();

  return { terminalMode: terminalMode, needsTerminal: needsTerminal, terminalMetrics: TERMINAL_METRICS };
})();
