// Cohort morphometry visualization: one call to POST
// /api/v1/analysis/morphometry (which itself makes exactly one call to
// opnca_morphometry()), rendered as observed points plus a reconstructed
// mean +/- interval curve per subject, alongside the exposures/
// attributions tables (each a collapsed-by-default <details> section,
// matching the FIM tab's own convention). Reuses the shared profile
// selector (opnca-r issue #5 item 4) to isolate one subject's curve
// instead of only the all-subjects overlay. Every opnca_morphometry()
// tuning parameter is exposed and reflected in the generated, copyable
// call - a prior version of this tab only exposed 4 of its 13 tunable
// parameters.
(function () {
  var form = document.getElementById("morphometry-form");
  // Field-level validation and the error summary (form-kit.js).
  window.opncaForm.init(form);
  var chartDiv = document.getElementById("morphometry-chart");
  var tablesDiv = document.getElementById("morphometry-tables");
  var selectorContainer = document.getElementById("morphometry-profile-selector");
  var codeOutput = document.getElementById("morphometry-code-output");
  var codeCopyButton = document.getElementById("morphometry-code-copy");
  var runButton = document.getElementById("morphometry-run");
  var emptyCard = document.getElementById("morphometry-empty");
  var resultDiv = document.getElementById("morphometry-result");
  var summaryDiv = document.getElementById("morphometry-summary");
  var theme = window.opncaPlotTheme;
  var staleBanner = document.getElementById("morphometry-stale");
  var chartNote = document.getElementById("morphometry-chart-note");
  var excludedBySubject = {};
  var ranVersion = null;
  var ranSig = null;
  var exclusionNote = window.opncaExclusionNote.mount(document.getElementById("morphometry-exclusions"), {
    view: "morphometry",
    column: function () { return form.elements.excluded ? form.elements.excluded.value : ""; }
  });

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
        bySubject[key] = { time: [], mean: [], lower: [], upper: [], observedTime: [], observedConcentration: [] };
      }
      bySubject[key].time.push(row.actual_time);
      bySubject[key].mean.push(row.reconstructed_mean);
      bySubject[key].lower.push(row.reconstructed_interval_lower);
      bySubject[key].upper.push(row.reconstructed_interval_upper);
      // `curves` is opnca_morphometry()'s dense reconstruction grid, but
      // each row still carries observed_concentration when that exact
      // time is one of the subject's real samples (null otherwise) - no
      // second request needed to overlay the actual data, consistent with
      // FIM's profile-mode chart also showing Observed alongside Fitted.
      if (row.observed_concentration !== null && row.observed_concentration !== undefined) {
        bySubject[key].observedTime.push(row.actual_time);
        bySubject[key].observedConcentration.push(row.observed_concentration);
      }
    });
    return bySubject;
  }

  // One subject: observed points, the reconstructed mean and a shaded
  // interval. Several: a thin mean line and the observed points per subject,
  // with no bands so the overlay stays readable.
  var lastSelectedSubject = null;
  var logScale = theme.logToggle(chartDiv, function () { renderChart(lastSelectedSubject); });

  function renderChart(selectedSubject) {
    lastSelectedSubject = selectedSubject;
    var subjects = selectedSubject ? [selectedSubject] : Object.keys(lastBySubject);
    var traces = [];
    var c = theme.colors();
    subjects.forEach(function (subject, i) {
      var s = lastBySubject[subject];
      if (!s) {
        return;
      }
      var color = selectedSubject ? c.accent : theme.palette[i % theme.palette.length];
      if (selectedSubject) {
        traces.push({ x: s.time, y: s.upper, mode: "lines", line: { width: 0 }, hoverinfo: "skip", showlegend: false });
        traces.push({
          x: s.time, y: s.lower, mode: "lines", line: { width: 0 }, fill: "tonexty", fillcolor: "rgba(37,99,235,0.16)",
          name: "Interval", hoverinfo: "skip"
        });
      }
      traces.push({
        x: s.time, y: s.mean, mode: "lines", name: subject + (selectedSubject ? " reconstructed" : ""),
        line: { color: color, width: selectedSubject ? 2.5 : 1.4 }, showlegend: !!selectedSubject || subjects.length <= 12
      });
      traces.push({
        x: s.observedTime, y: s.observedConcentration, mode: "markers", name: selectedSubject ? "Observed" : subject + " (observed)",
        marker: { color: color, size: selectedSubject ? 8 : 5, line: { color: c.surface || "#fff", width: 1 } },
        showlegend: !!selectedSubject
      });
      var gone = excludedBySubject[subject];
      if (gone && gone.t.length) {
        traces.push({
          x: gone.t, y: gone.c, mode: "markers", name: selectedSubject ? "Excluded (not used)" : subject + " (excluded)",
          marker: { color: c.muted, size: selectedSubject ? 10 : 7, symbol: "x-thin", line: { width: 2, color: c.muted } },
          showlegend: !!selectedSubject
        });
      }
    });
    theme.draw(chartDiv, traces, theme.layout({ xaxis: { title: theme.axisTitle("Time", "time") }, yaxis: logScale.axis(), showlegend: true, legend: { orientation: "h", y: -0.25 }, margin: { t: 24, r: 16, b: 90, l: 64 } }), { figure: "morphometry-profile" });
  }

  function renderSummary(exposures, attributions) {
    summaryDiv.innerHTML = "";
    var attr = attributions || [];
    var withSecondary = attr.filter(function (r) { return r.secondary_peaks_count > 0; }).length;
    var spikes = attr.reduce(function (n, r) { return n + (r.spikes_rejected_count || 0); }, 0);
    var worst = 0;
    (exposures || []).forEach(function (r) {
      if (typeof r.ratio === "number" && isFinite(r.ratio)) { worst = Math.max(worst, Math.abs(r.ratio - 1)); }
    });
    var card = document.createElement("div");
    card.className = "card";
    window.opncaTableRender.stats(card, [
      { label: "Subjects", value: String(Object.keys(lastBySubject).length) },
      { label: "With a secondary peak", value: String(withSecondary), tone: withSecondary ? "warn" : null },
      { label: "Spikes rejected", value: String(spikes), tone: spikes ? "warn" : null },
      { label: "Largest exposure gap", value: (worst * 100).toFixed(1) + "%" }
    ]);
    var note = document.createElement("p");
    note.className = "muted small";
    note.textContent = "The largest exposure gap is the biggest difference between a reconstructed exposure " +
      "(Cmax, AUC, ...) and the value measured from the observed samples; a large one means the smooth curve " +
      "does not follow the data closely for that subject.";
    card.appendChild(note);
    summaryDiv.appendChild(card);
  }

  var lastExposures = [];
  var lastAttributions = [];
  var tableSeq = 0;

  // With one subject selected the tables follow it; with all subjects they list everyone.
  function renderTables(exposures, attributions) {
    if (exposures !== undefined) {
      lastExposures = exposures || [];
      lastAttributions = attributions || [];
      window.opncaPublishAdvanced("morphometry", { label: "Morphometry", tables: [
        { name: "Exposures", rows: lastExposures }, { name: "Cohort features", rows: lastAttributions }
      ] });
    }
    var subject = selector ? selector.getSelected() : null;
    function pick(rows) {
      return subject ? rows.filter(function (r) { return r.subject === subject; }) : rows;
    }
    var exp = pick(lastExposures);
    var attr = pick(lastAttributions);
    var keep = tableSeq;
    var active = tablesDiv.querySelector('[role="tab"][aria-selected="true"]');
    var which = active ? Array.prototype.indexOf.call(tablesDiv.querySelectorAll('[role="tab"]'), active) : 0;
    tableSeq += 1;
    tablesDiv.innerHTML = "";
    var R = window.opncaTableRender;
    function tableTab(rows, empty) {
      return function (body) {
        var wrapper = document.createElement("div");
        wrapper.className = "table-scroll";
        body.appendChild(wrapper);
        R.render(wrapper, rows, { emptyMessage: empty, maxRows: 50 });
      };
    }
    R.tabs(tablesDiv, [
      { label: "Exposures", count: exp.length, build: tableTab(exp, "No exposures.") },
      { label: "Cohort features", count: attr.length, build: tableTab(attr, "No attributions.") }
    ], { label: "Morphometry tables" + (subject ? " for " + subject : ""), selected: which < 0 ? 0 : which });
  }

  // Which observations the reconstruction left out, for the chart and the badges.
  async function loadExcluded(config) {
    excludedBySubject = {};
    var total = 0;
    if (config.excluded) {
      try {
        var params = new URLSearchParams({ id: config.id, time: config.time, concentration: config.concentration, excluded: config.excluded });
        var data = await window.opncaApi.getJson("/api/v1/dataset/profiles?" + params.toString());
        data.profiles.forEach(function (row) {
          if (row.excluded === true) {
            var g = excludedBySubject[row.id] || (excludedBySubject[row.id] = { t: [], c: [] });
            g.t.push(row.time);
            g.c.push(row.concentration);
            total += 1;
          }
        });
      } catch (err) {
        excludedBySubject = {};
      }
    }
    chartNote.textContent = total
      ? total + " excluded observation" + (total === 1 ? " is" : "s are") + " left out of the reconstruction (grey crosses)."
      : config.excluded ? "No observations are excluded." : "The Excluded column is (none), so every observation was used.";
    ranVersion = window.opncaDataVersion;
    ranSig = window.opncaSchemaSig;
    staleBanner.hidden = true;
  }

  function checkStale() {
    if (lastBySubject && ranVersion !== null && ranVersion !== window.opncaDataVersion) {
      staleBanner.hidden = false;
      staleBanner.textContent = "The data, column mapping or exclusions changed after this run. Run morphometry again to update it.";
    }
  }
  document.addEventListener("opnca:dataversion", checkStale);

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
    R.setCode(codeOutput, config.excluded, function (exclusionCode) {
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
        { name: "excluded", value: exclusionCode === null ? null : config.excluded, raw: R.quote(config.excluded) }
      ];
      Object.keys(DEFAULTS).forEach(function (key) {
        var raw = (key === "mcmc_draws" || key === "dense_points") ? config[key] + "L" : String(config[key]);
        args.push({ name: key, value: config[key], default: DEFAULTS[key], raw: raw });
      });
      args.push(window.opncaUnitsArg());
          var head = R.loadLines();
      if (exclusionCode) { head.push("", exclusionCode); }
      return head.join("\n") + "\n\n" + R.render("morphometry_fit", "opnca_morphometry", R.dataName(), args);
    });
  }

  document.addEventListener("opnca:schema", function () {
    // New data: the old curves no longer describe it. (An exclusion change
    // keeps the signature and only marks the run stale.)
    if (window.opncaSchemaSig === ranSig) { return; }
    lastBySubject = null;
    window.opncaPublishAdvanced("morphometry", null);
    resultDiv.hidden = true;
    emptyCard.hidden = false;
  });
  document.addEventListener("opnca:theme", function () {
    if (lastBySubject && !document.getElementById("panel-morphometry").hidden) {
      renderChart(selector ? selector.getSelected() : null);
    }
  });
  form.addEventListener("input", function () { renderCode(); exclusionNote.refresh(); });
  exclusionNote.refresh();
  document.addEventListener("opnca:schema", renderCode);
  document.addEventListener("opnca:units", renderCode);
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
    // Nothing is sent, and nothing typed is changed, while a setting is not valid.
    if (!window.opncaForm.validate(form)) {
      window.opncaSetStatus("Fix the highlighted settings, then run again.", true);
      return;
    }
    // The unit labels travel with the request: none to send while they are not valid, and a
    // session that requires them has none until they are typed (opnca-r#56).
    var unitsProblem = window.opncaUnitsProblem ? window.opncaUnitsProblem() : "";
    if (unitsProblem) {
      window.opncaSetStatus(unitsProblem + " Set the unit labels on the Data view first.", true);
      return;
    }
    var body = buildConfig();
    body.units = window.opncaUnits ? window.opncaUnits() : undefined;

    var submitButton = runButton;
    try {
      window.opncaSetBusy(submitButton, true);
      window.opncaSetStatus("Running morphometry (this can take a few seconds)...");
      var result = await window.opncaApi.postJson("/api/v1/analysis/morphometry", body);
      lastBySubject = groupCurvesBySubject(result.curves || []);

      var subjects = Object.keys(lastBySubject);
      selectorContainer.hidden = false;
      await loadExcluded(body);
      if (!selector) {
        selector = window.opncaSubjectStrip.mount(selectorContainer, {
          ids: subjects,
          allLabel: "All subjects",
          label: "Subjects",
          badge: function (id) {
            var n = excludedBySubject[id] ? excludedBySubject[id].t.length : 0;
            return n ? { text: "✕" + n, tone: "gone", label: n + " excluded" } : null;
          },
          onChange: function (selected) {
            renderChart(selected);
            renderTables();
          }
        });
      } else {
        selector.setIds(subjects);
      }
      renderChart(selector.getSelected());

      emptyCard.hidden = true;
      resultDiv.hidden = false;
      renderSummary(result.exposures, result.attributions);
      renderTables(result.exposures, result.attributions);
      renderChart(selector.getSelected());
      window.opncaSetStatus("Morphometry complete.");
    } catch (err) {
      window.opncaSetStatus("Morphometry failed: " + err.message, true);
    } finally {
      window.opncaSetBusy(submitButton, false);
    }
  });
})();
