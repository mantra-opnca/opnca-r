// Cohort morphometry visualization: one call to POST
// /api/v1/analysis/morphometry (which itself makes exactly one call to
// opnca_morphometry()), rendered as a reconstructed mean +/- interval curve
// per subject plus the exposures/attributions tables. Reuses the shared
// profile selector (opnca-r issue #5 item 4) to isolate one subject's curve
// instead of only the all-subjects overlay. Every opnca_morphometry()
// tuning parameter is exposed and reflected in the generated, copyable
// call - a prior version of this tab only exposed 4 of its 13 tunable
// parameters.
(function () {
  var form = document.getElementById("morphometry-form");
  var chartDiv = document.getElementById("morphometry-chart");
  var tablesDiv = document.getElementById("morphometry-tables");
  var selectorContainer = document.getElementById("morphometry-profile-selector");
  var codeOutput = document.getElementById("morphometry-code-output");
  var codeCopyButton = document.getElementById("morphometry-code-copy");

  var lastBySubject = null;
  var selector = null;

  var DEFAULTS = {
    base_smoothing_penalty: 16.0, cohort_feature_relaxation: 0.85, correlation_length_scale: 0.20,
    prior_smoothing_scale: 0.10, mcmc_step_size: 0.12, mcmc_draws: 20, assay_cv: 0.10,
    spike_z_threshold: 3.5, cohort_evidence_threshold: 0.20, blq_penalty_weight: 1.0, dense_points: 100
  };

  function groupCurvesBySubject(curves) {
    var bySubject = {};
    curves.forEach(function (row) {
      var key = row.subject;
      if (!bySubject[key]) {
        bySubject[key] = { time: [], mean: [], lower: [], upper: [] };
      }
      bySubject[key].time.push(row.actual_time);
      bySubject[key].mean.push(row.reconstructed_mean);
      bySubject[key].lower.push(row.reconstructed_interval_lower);
      bySubject[key].upper.push(row.reconstructed_interval_upper);
    });
    return bySubject;
  }

  function renderChart(selectedSubject) {
    var subjects = selectedSubject ? [selectedSubject] : Object.keys(lastBySubject);
    var traces = [];
    subjects.forEach(function (subject) {
      var s = lastBySubject[subject];
      if (!s) {
        return;
      }
      traces.push({ x: s.time, y: s.mean, mode: "lines", name: subject + " (mean)" });
      traces.push({ x: s.time, y: s.upper, mode: "lines", line: { dash: "dot" }, name: subject + " (upper)", showlegend: false });
      traces.push({ x: s.time, y: s.lower, mode: "lines", line: { dash: "dot" }, name: subject + " (lower)", showlegend: false });
    });
    Plotly.newPlot(
      chartDiv,
      traces,
      { xaxis: { title: "Time" }, yaxis: { title: "Concentration" }, margin: { t: 20 } },
      { responsive: true }
    );
  }

  function renderTables(exposures, attributions) {
    tablesDiv.innerHTML =
      '<h3>Exposures</h3><div class="table-scroll" id="morphometry-exposures-table"></div>' +
      '<h3>Attributions</h3><div class="table-scroll" id="morphometry-attributions-table"></div>';
    window.opncaTableRender.render(document.getElementById("morphometry-exposures-table"), exposures, { emptyMessage: "No exposures." });
    window.opncaTableRender.render(document.getElementById("morphometry-attributions-table"), attributions, { emptyMessage: "No attributions." });
  }

  function buildConfig() {
    var formData = new FormData(form);
    var config = {};
    ["id", "time", "concentration", "dose", "route", "nominal_time", "infusion_duration", "lloq", "blq", "missing", "excluded"].forEach(function (key) {
      var value = formData.get(key);
      if (value) {
        config[key] = value;
      }
    });
    Object.keys(DEFAULTS).forEach(function (key) {
      config[key] = Number(formData.get(key));
    });
    return config;
  }

  function renderCode() {
    var config = buildConfig();
    var R = window.opncaRCode;
    var args = [
      { name: "id", value: config.id, raw: R.quote(config.id) },
      { name: "time", value: config.time, raw: R.quote(config.time) },
      { name: "nominal_time", value: config.nominal_time, raw: R.quote(config.nominal_time) },
      { name: "concentration", value: config.concentration, raw: R.quote(config.concentration) },
      { name: "dose", value: config.dose, raw: R.quote(config.dose) },
      { name: "route", value: config.route, raw: R.quote(config.route) },
      { name: "infusion_duration", value: config.infusion_duration, raw: R.quote(config.infusion_duration) },
      { name: "lloq", value: config.lloq, raw: R.quote(config.lloq) },
      { name: "blq", value: config.blq, raw: R.quote(config.blq) },
      { name: "missing", value: config.missing, raw: R.quote(config.missing) },
      { name: "excluded", value: config.excluded, raw: R.quote(config.excluded) }
    ];
    Object.keys(DEFAULTS).forEach(function (key) {
      var raw = (key === "mcmc_draws" || key === "dense_points") ? config[key] + "L" : String(config[key]);
      args.push({ name: key, value: config[key], default: DEFAULTS[key], raw: raw });
    });
    codeOutput.textContent = R.render("morphometry_fit", "opnca_morphometry", "data", args);
  }

  form.addEventListener("input", renderCode);
  document.addEventListener("opnca:schema", renderCode);
  renderCode();

  codeCopyButton.addEventListener("click", async function () {
    try {
      await navigator.clipboard.writeText(codeOutput.textContent);
      window.opncaSetStatus("Copied to clipboard.");
    } catch (err) {
      window.opncaSetStatus("Could not copy to clipboard: " + err.message, true);
    }
  });

  form.addEventListener("submit", async function (event) {
    event.preventDefault();
    var body = buildConfig();

    var submitButton = form.querySelector('button[type="submit"]');
    try {
      window.opncaSetBusy(submitButton, true);
      window.opncaSetStatus("Running morphometry (this can take a few seconds)...");
      var result = await window.opncaApi.postJson("/api/v1/analysis/morphometry", body);
      lastBySubject = groupCurvesBySubject(result.curves || []);

      var subjects = Object.keys(lastBySubject);
      selectorContainer.hidden = false;
      if (!selector) {
        selector = window.opncaProfileSelector.mount(selectorContainer, {
          ids: subjects,
          includeAll: true,
          allLabel: "All subjects",
          onChange: function (selected) {
            renderChart(selected);
          }
        });
      } else {
        selector.setIds(subjects);
      }
      renderChart(selector.getSelected());

      renderTables(result.exposures, result.attributions);
      window.opncaSetStatus("Morphometry complete.");
    } catch (err) {
      window.opncaSetStatus("Morphometry failed: " + err.message, true);
    } finally {
      window.opncaSetBusy(submitButton, false);
    }
  });
})();
