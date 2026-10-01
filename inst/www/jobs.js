// The one visible home for a long-running analysis: a banner under the status
// line with a spinner, elapsed time and a Cancel button. It lives in the shell,
// so it stays on screen when the user switches tabs. While a job runs, every
// button marked data-runs-job is disabled (only one analysis runs at a time on
// the server). Progress is indeterminate by design: the compute is native code
// with no progress hooks, so the banner shows liveness (elapsed time, polled
// from the server), not a percentage.
window.opncaJobs = (function () {
  var banner = document.getElementById("job-banner");
  var labelEl = document.getElementById("job-label");
  var timeEl = document.getElementById("job-elapsed");
  var cancelButton = document.getElementById("job-cancel");
  var current = null;

  function runButtons() {
    return Array.prototype.slice.call(document.querySelectorAll("[data-runs-job]"));
  }

  function formatElapsed(seconds) {
    seconds = Math.max(0, Math.floor(seconds));
    var m = Math.floor(seconds / 60);
    var s = seconds % 60;
    return m + ":" + (s < 10 ? "0" : "") + s;
  }

  function setLocked(locked, label) {
    runButtons().forEach(function (button) {
      if (locked) {
        button.disabled = true;
        button.setAttribute("data-job-locked", "true");
        button.title = label + " is running - cancel it or wait for it to finish.";
      } else if (button.getAttribute("data-job-locked")) {
        button.disabled = false;
        button.removeAttribute("data-job-locked");
        button.removeAttribute("title");
      }
    });
  }

  function finish() {
    var label = current ? current.label : "";
    current = null;
    banner.hidden = true;
    cancelButton.disabled = false;
    setLocked(false, label);
  }

  cancelButton.addEventListener("click", async function () {
    if (!current || !current.id) { return; }
    cancelButton.disabled = true;
    labelEl.textContent = "Cancelling...";
    try {
      await window.opncaApi.cancelJob(current.id);
    } catch (e) {
      cancelButton.disabled = false;
      window.opncaSetStatus("Could not cancel: " + e.message, true);
    }
  });

  // Runs a job; resolves with its result. Rejects with err.cancelled = true if
  // the user cancelled, or with the server's error message if it failed.
  async function run(kind, params, label) {
    if (current) {
      throw new Error(current.label + " is already running. Cancel it or wait for it to finish.");
    }
    current = { id: null, label: label };
    labelEl.textContent = label + "...";
    timeEl.textContent = "0:00";
    banner.hidden = false;
    setLocked(true, label);
    try {
      return await window.opncaApi.runJob(kind, params, {
        onStart: function (id) { current.id = id; },
        onTick: function (job) {
          timeEl.textContent = formatElapsed(job.elapsed_s);
          if (job.n_profiles > 1 && kind === "fim" && params && params.mode === "cohort") {
            labelEl.textContent = label + " (" + job.n_profiles + " profiles)...";
          }
        }
      });
    } finally {
      finish();
    }
  }

  return { run: run, isRunning: function () { return !!current; } };
})();
