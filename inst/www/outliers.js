// Outlier screening (opnca-r issue #5, and its "let me tune each tier"
// follow-up): one call to POST /api/v1/analysis/outliers (itself exactly
// one call to screen_outliers()). Each of Tiers 1/2/3 can be switched off
// independently (screen_outliers()'s own run_observation/run_trajectory/
// run_metric flags - a real skip, not just a display filter, so a cohort
// too small for Tier 2's 3-profile minimum can still run Tier 1/3 alone
// without erroring). Settings are grouped by what actually reads them, not
// 1:1 with a tier checkbox - point_outlier_rules()'s six thresholds are
// read by both Tier 1 and Tier 3, and the metrics list by Tiers 3/4/5, so
// those live in their own always-enabled fieldsets rather than nested
// under (and disabled by) just one tier's toggle. Renders a
// concentration-time chart with observation-level triggers highlighted,
// plus every table screen_outliers() returns, and a copyable
// screen_outliers() call.
//
// opnca-r#55: the checks are a labelled list (flagging checks apart from the two
// informational analyses); every statistical rule has an explicit On/Off switch (off is the
// NULL rule of point_outlier_rules(), never a huge threshold) built with form-kit.js;
// "Compare within" passes the Data view's grouping view to screen_outliers(group_by = ), so
// the cohort-relative checks are fitted within each group; the headline counts are distinct
// points and profiles, with rule hits stated separately; and a context strip says what was
// compared, what ran and what was not screened.
(function () {
  var form = document.getElementById("outliers-form");
  var chartDiv = document.getElementById("outliers-chart");
  var selectorContainer = document.getElementById("outliers-profile-selector");
  var tablesDiv = document.getElementById("outliers-tables");
  var codeOutput = document.getElementById("outliers-code-output");
  var codeCopyButton = document.getElementById("outliers-code-copy");
  var applyObservationButton = document.getElementById("outliers-apply-observation");
  var applyTrajectoryButton = document.getElementById("outliers-apply-trajectory");
  var applyMetricButton = document.getElementById("outliers-apply-metric");
  var clearExclusionsButton = document.getElementById("outliers-clear-exclusions");
  var runButton = document.getElementById("outliers-run");
  var emptyCard = document.getElementById("outliers-empty");
  var resultDiv = document.getElementById("outliers-result");
  var theme = window.opncaPlotTheme;
  var exclusionNote = window.opncaExclusionNote.mount(document.getElementById("outliers-exclusions"), {
    view: "outliers",
    column: function () { return form.elements.excluded_col ? form.elements.excluded_col.value : ""; }
  });

  // Optional numbers, conditional settings and field errors (form-kit.js). Initialised before
  // this view's own input listener so the state is current when the code is rebuilt.
  var kit = window.opncaForm.init(form);
  var compareSelect = document.getElementById("ol-compare-within");
  var compareHelp = document.getElementById("ol-compare-help");
  var contextDiv = document.getElementById("ol-context");
  var COMPARE_HELP = compareHelp ? compareHelp.textContent : "";

  var lastProfiles = null;
  var lastTriggerKeys = null;
  var lastResult = null;
  var selector = null;
  var lastProfileQuery = null;
  var ownSchemaChange = false;
  var ranSig = null;

  var RULE_DEFAULTS = { zscore: 3.0, mad: 3.0, iqr: 1.5, dixon_alpha: 0.05, grubbs_alpha: 0.05, max_curvature: 50.0 };

  function triggerKey(id, time) {
    return id + "|" + Number(time).toFixed(6);
  }

  function groupById(profiles) {
    var byId = {};
    profiles.forEach(function (row) {
      if (!byId[row.id]) {
        byId[row.id] = { x: [], y: [], excluded: [] };
      }
      byId[row.id].excluded.push(row.excluded === true);
      byId[row.id].x.push(row.time);
      byId[row.id].y.push(row.concentration);
    });
    return byId;
  }

  // ---- review by profile ------------------------------------------------
  //
  // Every point has a desired state (excluded or kept). It starts as "what is
  // excluded now, plus whatever the screening flagged"; ticking or unticking a
  // point (in the table or by clicking the chart) overrides that, and "Apply
  // changes" sends only the difference to the dataset.

  var olPoints = document.getElementById("ol-points");
  var olFlags = document.getElementById("ol-profile-flags");
  var olPending = document.getElementById("ol-pending");
  var olApply = document.getElementById("ol-apply-selection");
  var olReset = document.getElementById("ol-reset-selection");
  var review = { override: {}, flagRules: {}, profileFlags: {}, pointsByKey: {}, clickBound: false };

  function ruleName(rule) {
    return String(rule || "").replace(/\(.*$/, "");
  }

  function addTo(map, key, value) {
    var list = map[key] || (map[key] = []);
    if (list.indexOf(value) === -1) { list.push(value); }
  }

  function buildReviewIndex() {
    review.flagRules = {};
    review.profileFlags = {};
    ((lastResult && lastResult.observation_outliers) || []).forEach(function (r) {
      addTo(review.flagRules, triggerKey(r.profile_id, r.actual_time), ruleName(r.rule));
    });
    ((lastResult && lastResult.trajectory_outliers) || []).forEach(function (r) {
      if (r.flagged_trajectory) { addTo(review.profileFlags, r.profile_id, "whole-profile shape differs from the cohort"); }
    });
    ((lastResult && lastResult.metric_outliers) || []).forEach(function (r) {
      addTo(review.profileFlags, r.profile_id, "extreme " + (r.metric || "value"));
    });
  }

  function reviewPoints() {
    review.pointsByKey = {};
    var list = (lastProfiles || []).map(function (row) {
      var p = {
        id: row.id, time: row.time, conc: row.concentration, key: triggerKey(row.id, row.time),
        excludedNow: row.excluded === true
      };
      review.pointsByKey[p.key] = p;
      return p;
    });
    return list;
  }

  function desired(p) {
    if (Object.prototype.hasOwnProperty.call(review.override, p.key)) { return review.override[p.key]; }
    return p.excludedNow || !!review.flagRules[p.key];
  }

  function pendingChanges() {
    var exclude = [];
    var restore = [];
    Object.keys(review.pointsByKey).forEach(function (k) {
      var p = review.pointsByKey[k];
      var want = desired(p);
      if (want && !p.excludedNow) { exclude.push(p); }
      if (!want && p.excludedNow) { restore.push(p); }
    });
    return { exclude: exclude, restore: restore };
  }

  function subjectBadge(id) {
    var flagged = 0;
    var gone = 0;
    var total = 0;
    Object.keys(review.pointsByKey).forEach(function (k) {
      var p = review.pointsByKey[k];
      if (p.id !== id) { return; }
      total += 1;
      if (review.flagRules[k]) { flagged += 1; }
      if (p.excludedNow) { gone += 1; }
    });
    var whole = !!review.profileFlags[id];
    if (total > 0 && gone === total) { return { text: "✕", tone: "gone", label: "all points excluded" }; }
    if (flagged === 0 && !whole) { return gone ? { text: "✕" + gone, tone: "gone", label: gone + " excluded" } : null; }
    return {
      text: (whole ? "⚑ " : "") + (flagged || ""), tone: "warn",
      label: (flagged ? flagged + " flagged point" + (flagged === 1 ? "" : "s") : "") + (whole ? (flagged ? ", " : "") + "profile flagged" : "")
    };
  }

  var lastReviewChart = null;
  var logScale = theme.logToggle(chartDiv, function () {
    if (lastReviewChart) { drawReviewChart(lastReviewChart.points, lastReviewChart.selectedId); }
  });

  function drawReviewChart(points, selectedId) {
    lastReviewChart = { points: points, selectedId: selectedId };
    var c = theme.colors();
    var ids = selectedId ? [selectedId] : Array.from(new Set(points.map(function (p) { return p.id; })));
    var traces = [];
    ids.forEach(function (id, i) {
      var mine = points.filter(function (p) { return p.id === id; });
      var color = theme.palette[i % theme.palette.length];
      var kept = mine.filter(function (p) { return !desired(p); });
      var pending = mine.filter(function (p) { return desired(p) && !p.excludedNow; });
      var gone = mine.filter(function (p) { return desired(p) && p.excludedNow; });
      var rings = mine.filter(function (p) { return !desired(p) && (review.flagRules[p.key] || p.excludedNow); });
      function xs(list) { return list.map(function (p) { return p.time; }); }
      function ys(list) { return list.map(function (p) { return p.conc; }); }
      function keys(list) { return list.map(function (p) { return p.key; }); }
      function label(list) {
        return list.map(function (p) {
          var r = review.flagRules[p.key];
          return id + " at " + p.time + (r ? "<br>flagged by " + r.join(", ") : "") + (p.excludedNow ? "<br>currently excluded" : "");
        });
      }
      traces.push({
        x: xs(kept), y: ys(kept), customdata: keys(kept), text: label(kept), hoverinfo: "text+y",
        mode: "lines+markers", name: id, type: "scatter", line: { color: color, width: 1.4 },
        marker: { color: color, size: 6 }, showlegend: ids.length <= 12
      });
      if (rings.length) {
        traces.push({
          x: xs(rings), y: ys(rings), customdata: keys(rings), text: label(rings), hoverinfo: "text+y", mode: "markers", showlegend: false,
          name: id + " (kept)", marker: { symbol: "circle-open", size: 15, color: c.danger, line: { width: 2, color: c.danger } }, type: "scatter"
        });
      }
      if (pending.length) {
        traces.push({
          x: xs(pending), y: ys(pending), customdata: keys(pending), text: label(pending), hoverinfo: "text+y", mode: "markers", showlegend: false,
          name: id + " (to exclude)", marker: { symbol: "x", size: 12, color: c.danger, line: { width: 2, color: c.danger } }, type: "scatter"
        });
      }
      if (gone.length) {
        traces.push({
          x: xs(gone), y: ys(gone), customdata: keys(gone), text: label(gone), hoverinfo: "text+y", mode: "markers", showlegend: false,
          name: id + " (excluded)", marker: { symbol: "x-thin", size: 10, color: c.muted, line: { width: 2, color: c.muted } }, type: "scatter"
        });
      }
    });
    theme.draw(chartDiv, traces, theme.layout({
      xaxis: { title: theme.axisTitle("Time", "time") }, yaxis: logScale.axis(),
      legend: { orientation: "h", y: -0.25 }, margin: { t: 24, r: 16, b: 90, l: 64 }
    }), { figure: "outliers-review" }).then(function () {
      if (!review.clickBound && chartDiv.on) {
        review.clickBound = true;
        chartDiv.on("plotly_click", function (event) {
          var point = event && event.points && event.points[0];
          var key = point && point.customdata;
          if (key && review.pointsByKey[key]) { toggleKey(key); }
        });
      }
    });
  }

  function toggleKey(key) {
    var p = review.pointsByKey[key];
    if (!p) { return; }
    review.override[key] = !desired(p);
    renderReview(false);
  }

  function renderReviewTable(points, selectedId) {
    olPoints.innerHTML = "";
    var rows = selectedId
      ? points.filter(function (p) { return p.id === selectedId; })
      : points.filter(function (p) { return review.flagRules[p.key] || p.excludedNow || Object.prototype.hasOwnProperty.call(review.override, p.key); });
    if (rows.length === 0) {
      var none = document.createElement("p");
      none.className = "muted";
      none.textContent = selectedId ? "This profile has no points." : "No flagged or excluded points. Pick a profile to tick points by hand.";
      olPoints.appendChild(none);
      return;
    }
    var table = document.createElement("table");
    var head = document.createElement("tr");
    ["Exclude"].concat(selectedId ? [] : ["Profile"]).concat(["Time", "Conc.", "Flagged by"]).forEach(function (h) {
      var th = document.createElement("th");
      th.textContent = h;
      head.appendChild(th);
    });
    var thead = document.createElement("thead");
    thead.appendChild(head);
    table.appendChild(thead);
    var tbody = document.createElement("tbody");
    rows.forEach(function (p) {
      var want = desired(p);
      var tr = document.createElement("tr");
      if (review.flagRules[p.key]) { tr.className = "row-flagged"; }
      if (p.excludedNow) { tr.className += " row-excluded"; }
      if (want !== p.excludedNow) { tr.className += " row-pending"; }
      var box = document.createElement("input");
      box.type = "checkbox";
      box.checked = want;
      box.setAttribute("aria-label", "Exclude " + (p.id || "(blank)") + " at time " + p.time);
      box.addEventListener("change", function () { toggleKey(p.key); });
      var td = document.createElement("td");
      td.appendChild(box);
      tr.appendChild(td);
      function cell(text, numeric) {
        var c = document.createElement("td");
        c.textContent = text;
        if (numeric) { c.className = "cell-numeric"; }
        tr.appendChild(c);
      }
      if (!selectedId) { cell(p.id === "" ? "(blank)" : p.id); }
      cell(String(p.time), true);
      cell(String(p.conc), true);
      cell((review.flagRules[p.key] || []).join(", ") || "—");
      tbody.appendChild(tr);
    });
    table.appendChild(tbody);
    olPoints.appendChild(table);
  }

  function renderProfileFlags(points, selectedId) {
    olFlags.innerHTML = "";
    if (!selectedId) { return; }
    (review.profileFlags[selectedId] || []).forEach(function (text) {
      var chip = document.createElement("span");
      chip.className = "subject-badge subject-badge-warn";
      chip.textContent = "⚑ " + text;
      olFlags.appendChild(chip);
    });
    [["Tick all points", true], ["Untick all points", false]].forEach(function (pair) {
      var b = document.createElement("button");
      b.type = "button";
      b.className = "ghost small-button";
      b.textContent = pair[0];
      b.addEventListener("click", function () {
        points.filter(function (p) { return p.id === selectedId; }).forEach(function (p) { review.override[p.key] = pair[1]; });
        renderReview(false);
      });
      olFlags.appendChild(b);
    });
  }

  function renderPending() {
    var ch = pendingChanges();
    var n = ch.exclude.length + ch.restore.length;
    olApply.disabled = n === 0;
    olReset.disabled = Object.keys(review.override).length === 0;
    olPending.textContent = n === 0
      ? "No changes to apply."
      : ch.exclude.length + " to exclude, " + ch.restore.length + " to restore.";
  }

  function renderReview(refreshStrip) {
    if (!lastProfiles) { return; }
    var points = reviewPoints();
    var selectedId = selector ? selector.getSelected() : null;
    drawReviewChart(points, selectedId);
    renderReviewTable(points, selectedId);
    renderProfileFlags(points, selectedId);
    renderPending();
    if (refreshStrip && selector) { selector.refreshBadges(); }
  }

  async function applyReview() {
    var ch = pendingChanges();
    if (ch.exclude.length + ch.restore.length === 0) { return; }
    try {
      window.opncaSetBusy(olApply, true);
      window.opncaSetStatus("Applying changes...");
      var bySource = {};
      ch.exclude.forEach(function (p) {
        // Points the screening flagged keep their rule as the source; points ticked by hand are manual.
        var source = review.flagRules[p.key] ? "rule: tier 1 (observation)" : "manual";
        (bySource[source] || (bySource[source] = [])).push(p);
      });
      var calls = Object.keys(bySource).map(function (source) { return { points: bySource[source], source: source, value: true }; });
      if (ch.restore.length) { calls.push({ points: ch.restore, source: "manual", value: false }); }
      ownSchemaChange = true;
      for (var i = 0; i < calls.length; i++) {
        await window.opncaApi.postJson("/api/v1/dataset/exclude", {
          id: lastResult.idColumn, time: lastResult.timeColumn, excluded: mappedExcluded(),
          point_ids: calls[i].points.map(function (p) { return p.id; }),
          point_times: calls[i].points.map(function (p) { return p.time; }),
          value: calls[i].value, source: calls[i].source
        });
      }
      try { await window.opncaRefreshSchema(); } finally { ownSchemaChange = false; }
      await refreshExclusionState();
      window.opncaSetStatus("Applied: " + ch.exclude.length + " excluded, " + ch.restore.length + " restored.");
    } catch (err) {
      ownSchemaChange = false;
      window.opncaSetStatus("Could not apply the changes: " + err.message, true);
    } finally {
      window.opncaSetBusy(olApply, false);
      renderPending();
    }
  }

  olApply.addEventListener("click", applyReview);
  olReset.addEventListener("click", function () { review.override = {}; renderReview(false); });

  function selectedMetrics() {
    var metrics = [];
    form.querySelectorAll('input[name^="metric_"]:checked').forEach(function (el) {
      metrics.push(el.value);
    });
    return metrics;
  }

  // A rule that is switched Off is null (the NULL rule of point_outlier_rules()); an On rule
  // is its number. Validation has already refused an empty or invalid On value.
  function ruleValues() {
    var values = {};
    Object.keys(RULE_DEFAULTS).forEach(function (key) {
      values[key] = window.opncaForm.optionalValue(form, key);
    });
    return values;
  }

  var RULE_LABELS = {
    zscore: "Z-score", mad: "Median-based (MAD)", iqr: "Box-plot fences (IQR)",
    dixon_alpha: "Dixon's Q test", grubbs_alpha: "Grubbs' test", max_curvature: "Sharp bend within a profile"
  };
  var CHECK_LABELS = {
    run_observation: "Unusual points", run_trajectory: "Unusual profile shapes", run_metric: "Extreme parameters",
    loto_sensitivity: "Leave-one-time-out influence", bias_sensitivity: "Cohort influence"
  };

  // ---- Compare within --------------------------------------------------------------------
  //
  // The Data view declares the grouping views (None, Dose, Route, extra columns, explicit
  // combinations). Each usable one is offered here; an unusable one (a column that varies
  // within a profile) stays listed but disabled, with the Data view's reason. None is the
  // default and the pooled analysis, as before.
  function groupingViews() {
    var g = window.opncaGrouping ? window.opncaGrouping() : null;
    return g ? g.views.filter(function (v) { return v.kind !== "none"; }) : [];
  }

  function selectedView() {
    var id = compareSelect ? compareSelect.value : "none";
    var found = groupingViews().filter(function (v) { return v.id === id && v.status === "ok"; })[0];
    return found || null;
  }

  function populateCompare() {
    if (!compareSelect) { return; }
    var previous = compareSelect.value;
    compareSelect.textContent = "";
    var none = document.createElement("option");
    none.value = "none";
    none.textContent = "None (all profiles together)";
    compareSelect.appendChild(none);
    var reasons = [];
    groupingViews().forEach(function (v) {
      var opt = document.createElement("option");
      opt.value = v.id;
      if (v.status === "ok") {
        opt.textContent = v.label;
      } else {
        opt.textContent = v.label + " (unavailable)";
        opt.disabled = true;
        reasons.push(v.label + ": " + (v.reason || "unavailable."));
      }
      compareSelect.appendChild(opt);
    });
    var usable = Array.prototype.some.call(compareSelect.options, function (o) { return o.value === previous && !o.disabled; });
    compareSelect.value = usable ? previous : "none";
    if (compareHelp) {
      compareHelp.textContent = COMPARE_HELP + (reasons.length ? " Unavailable: " + reasons.join(" ") : "");
    }
  }

  // Where the launcher requires the BLQ rules to be chosen (opnca_serve(require_blq_rules = TRUE)),
  // the screening runs with the ones chosen on the Analyze view and refuses to run
  // before they are: it takes the same three rules and none is assumed (opnca-r#46).
  var BLQ_RULES = ["blq_predose", "blq_postdose", "blq_terminal"];
  var blqNote = document.getElementById("outliers-blq-note");
  function blqRulesRequired() {
    return !!(window.opncaConfig && window.opncaConfig.require_blq_rules);
  }
  function chosenBlqRules() {
    var analysis = window.opncaAnalysisConfig ? window.opncaAnalysisConfig() : {};
    var chosen = {};
    BLQ_RULES.forEach(function (rule) {
      if (analysis[rule]) { chosen[rule] = analysis[rule]; }
    });
    return chosen;
  }
  function unsetBlqRules() {
    if (!blqRulesRequired()) { return []; }
    var chosen = chosenBlqRules();
    return BLQ_RULES.filter(function (rule) { return !chosen[rule]; });
  }
  function showBlqNote() {
    var unset = unsetBlqRules();
    blqNote.hidden = unset.length === 0;
    blqNote.textContent = unset.length === 0 ? "" :
      "Choose the BLQ rules on the Analyze view first: " + unset.join(", ") + " not set.";
    return unset;
  }

  function buildConfig() {
    var formData = new FormData(form);
    var config = {};
    ["id", "time", "concentration", "dose", "route", "lloq_col", "blq_col", "missing_col", "excluded_col", "scale", "engine"].forEach(function (key) {
      var value = formData.get(key);
      if (value) {
        config[key] = value;
      }
    });
    var trajectoryQuantileRaw = formData.get("trajectory_quantile");
    config.trajectory_quantile = trajectoryQuantileRaw !== null ? Number(trajectoryQuantileRaw) : 0.90;
    config.metrics = selectedMetrics();
    config.run_observation = formData.get("run_observation") === "on";
    config.run_trajectory = formData.get("run_trajectory") === "on";
    config.run_metric = formData.get("run_metric") === "on";
    config.loto_sensitivity = formData.get("loto_sensitivity") === "on";
    config.bias_sensitivity = formData.get("bias_sensitivity") === "on";
    config.rules = ruleValues();
    var view = selectedView();
    config.group_by = view ? view.columns.slice() : [];
    config.group_label = view ? view.label : "None";
    return config;
  }

  function renderCode() {
    var config = buildConfig();
    var R = window.opncaRCode;
    // point_outlier_rules() is read by both Tier 1 and Tier 3 - only skip
    // building a `rules =` argument when neither reads it, so toggling just
    // one of the two off never misrepresents the other's thresholds.
    var ruleArgs = [];
    if (config.run_observation || config.run_metric) {
      Object.keys(RULE_DEFAULTS).forEach(function (key) {
        var value = config.rules[key];
        if (value === null) {
          ruleArgs.push(key + " = NULL");
        } else if (value !== RULE_DEFAULTS[key]) {
          ruleArgs.push(key + " = " + value);
        }
      });
    }

    var blqRules = blqRulesRequired() ? chosenBlqRules() : {};
    R.setCode(codeOutput, config.excluded_col, function (exclusionCode) {
      var args = [
        { name: "id", value: config.id, raw: R.quote(config.id) },
        { name: "time", value: config.time, raw: R.quote(config.time) },
        { name: "concentration", value: config.concentration, raw: R.quote(config.concentration) },
        { name: "dose", value: config.dose, raw: R.quote(config.dose) },
        { name: "route", value: config.route, raw: R.quote(config.route) },
        { name: "lloq_col", value: config.lloq_col, raw: R.quote(config.lloq_col) },
        { name: "blq_col", value: config.blq_col, raw: R.quote(config.blq_col) },
        { name: "missing_col", value: config.missing_col, raw: R.quote(config.missing_col) },
        { name: "blq_predose", value: blqRules.blq_predose || null, raw: R.quote(blqRules.blq_predose) },
        { name: "blq_postdose", value: blqRules.blq_postdose || null, raw: R.quote(blqRules.blq_postdose) },
        { name: "blq_terminal", value: blqRules.blq_terminal || null, raw: R.quote(blqRules.blq_terminal) },
        { name: "excluded_col", value: exclusionCode === null ? null : config.excluded_col, raw: R.quote(config.excluded_col) },
        {
          name: "group_by", value: config.group_by.length ? config.group_by : null,
          raw: config.group_by.length === 1 ? R.quote(config.group_by[0]) : R.rVector(config.group_by, true)
        },
        { name: "scale", value: config.scale, default: "identity", raw: R.quote(config.scale) },
        {
          name: "rules", value: ruleArgs.length > 0 ? ruleArgs : null,
          raw: "point_outlier_rules(" + ruleArgs.join(", ") + ")"
        },
        {
          name: "trajectory_quantile", value: config.run_trajectory ? config.trajectory_quantile : null,
          default: 0.90, raw: String(config.trajectory_quantile)
        },
        { name: "metrics", value: config.metrics, default: ["auclast", "cmax"], raw: R.rVector(config.metrics, true) },
        { name: "run_observation", value: !config.run_observation ? true : null, raw: "FALSE" },
        { name: "run_trajectory", value: !config.run_trajectory ? true : null, raw: "FALSE" },
        { name: "run_metric", value: !config.run_metric ? true : null, raw: "FALSE" },
        { name: "loto_sensitivity", value: !config.loto_sensitivity ? true : null, raw: "FALSE" },
        { name: "bias_sensitivity", value: !config.bias_sensitivity ? true : null, raw: "FALSE" },
        { name: "engine", value: config.engine, default: "tensor", raw: R.quote(config.engine) },
        window.opncaUnitsArg()
      ];
          var head = R.loadLines();
      if (exclusionCode) { head.push("", exclusionCode); }
      return head.join("\n") + "\n\n" + R.render("outliers", "screen_outliers", R.dataName(), args);
    });
  }

  form.addEventListener("input", function () {
    exclusionNote.refresh();
    renderCode();
  });
  form.addEventListener("change", renderCode);
  document.addEventListener("opnca:schema", function () { populateCompare(); renderCode(); });
  document.addEventListener("opnca:grouping", function () { populateCompare(); renderCode(); });
  document.addEventListener("opnca:schema", renderCode);
  document.addEventListener("opnca:units", renderCode);
  // Data changed under a finished screening (for example after applying
  // exclusions): redraw the chart from the new data so excluded points show as
  // excluded; if the data no longer fits, drop the stale result.
  document.addEventListener("opnca:schema", async function () {
    if (!lastResult || !lastProfileQuery) { return; }
    if (window.opncaSchemaSig !== ranSig) {
      // A different dataset: the old flags say nothing about it.
      lastResult = null;
      resultDiv.hidden = true;
      emptyCard.hidden = false;
      return;
    }
    try {
      // The exclusion column may not have existed when the screening ran.
      var query = new URLSearchParams(lastProfileQuery);
      var mapped = window.opncaMapping ? window.opncaMapping() : {};
      if (mapped.excluded) { query.set("excluded", mapped.excluded); } else { query.delete("excluded"); }
      lastProfileQuery = query.toString();
      var refreshed = await window.opncaApi.getJson("/api/v1/dataset/profiles?" + lastProfileQuery);
      lastProfiles = refreshed.profiles;
      reviewPoints();
      renderReview(true);
    } catch (err) {
      lastResult = null;
      resultDiv.hidden = true;
      emptyCard.hidden = false;
    }
  });
  document.addEventListener("opnca:theme", function () {
    if (lastResult && !document.getElementById("panel-outliers").hidden) {
      renderReview(false);
    }
  });
  populateCompare();
  kit.refresh();
  renderCode();
  exclusionNote.refresh();

  codeCopyButton.addEventListener("click", async function () {
    try {
      await navigator.clipboard.writeText(codeOutput.textContent);
      window.opncaSetStatus("Copied to clipboard.");
    } catch (err) {
      window.opncaSetStatus("Could not copy to clipboard: " + err.message, true);
    }
  });

  // Rules that need more than one control (the single-control constraints are native).
  function extraRules() {
    var errors = [];
    var anyCheck = ["run_observation", "run_trajectory", "run_metric", "loto_sensitivity", "bias_sensitivity"]
      .some(function (n) { return form.elements[n] && form.elements[n].checked; });
    if (!anyCheck) {
      errors.push({ el: form.elements.run_observation, message: "Turn on at least one check." });
    }
    var needsMetrics = ["run_metric", "loto_sensitivity", "bias_sensitivity"]
      .some(function (n) { return form.elements[n] && form.elements[n].checked; });
    if (needsMetrics && selectedMetrics().length === 0) {
      errors.push({ el: form.elements.metric_auclast, message: "Choose at least one parameter for Levels 3 to 5." });
    }
    var pointRules = form.elements.run_observation.checked || form.elements.run_metric.checked;
    if (pointRules) {
      var anyRule = Object.keys(RULE_DEFAULTS).some(function (k) {
        return window.opncaForm.optionalValue(form, k) !== null;
      });
      if (!anyRule) {
        errors.push({ el: form.querySelector('[data-opt-number="zscore"] [data-opt-switch]'), message: "Every rule is off, so Levels 1 and 3 cannot flag anything. Turn a rule on or switch those checks off." });
      }
    }
    return errors;
  }

  function distinctPoints(rows) {
    var seen = {};
    rows.forEach(function (r) { seen[triggerKey(r.profile_id, r.actual_time)] = true; });
    return Object.keys(seen).length;
  }

  function plural(n, one, many) { return n + " " + (n === 1 ? one : many); }

  function setSub(n, text) {
    var el = document.getElementById("ol-sub-" + n);
    if (el) { el.textContent = text; }
  }

  // What this screening compared, which checks ran, which rules were on, and what was not
  // screened. Set as text, never HTML.
  function renderContext(config, result) {
    if (!contextDiv) { return; }
    contextDiv.textContent = "";
    function line(text, cls) {
      var p = document.createElement("p");
      if (cls) { p.className = cls; }
      p.textContent = text;
      contextDiv.appendChild(p);
    }
    var strata = result.strata || [];
    if (config.group_by.length && strata.length) {
      line("Compared within " + config.group_label + ": " + plural(strata.length, "group", "groups") + " (" +
        strata.map(function (s) { return s.stratum + ", " + plural(Number(s.n_profiles), "profile", "profiles"); }).join("; ") +
        "). Each profile is compared only with the others in its group.");
    } else {
      line("Compared within: all profiles together (no grouping).");
    }
    var ran = Object.keys(CHECK_LABELS).filter(function (k) { return config[k]; }).map(function (k) { return CHECK_LABELS[k]; });
    var off = Object.keys(CHECK_LABELS).filter(function (k) { return !config[k]; }).map(function (k) { return CHECK_LABELS[k]; });
    line("Checks run: " + (ran.join(", ") || "none") + (off.length ? ". Switched off: " + off.join(", ") : "") + ".");
    if (config.run_observation || config.run_metric) {
      var on = [];
      var offRules = [];
      Object.keys(RULE_DEFAULTS).forEach(function (k) {
        if (config.rules[k] === null) { offRules.push(RULE_LABELS[k]); } else { on.push(RULE_LABELS[k] + " " + config.rules[k]); }
      });
      line("Rules on: " + (on.join(", ") || "none") + (offRules.length ? ". Off: " + offRules.join(", ") : "") + ".");
      if (config.rules.max_curvature !== null && config.group_by.length) {
        line("The bend check looks at one profile at a time with a fixed threshold in concentration units, so comparing within groups does not change it.");
      }
    }
    var skipped = (result.strata_status || []).filter(function (r) { return r.status !== "computed"; });
    if (skipped.length) {
      var seen = {};
      var items = [];
      skipped.forEach(function (r) {
        var key = [r.tier, r.stratum].join("|");
        if (seen[key]) { return; }
        seen[key] = true;
        var why = r.status === "insufficient_profiles" ? plural(Number(r.n_profiles), "profile", "profiles") + " is too few" : "a profile has no positive exposure";
        items.push((r.tier === "trajectory" ? "profile shapes" : "cohort influence") + " in " + r.stratum + " (" + why + ")");
      });
      line("Not screened: " + items.join("; ") + ". A group that was not screened is not a clean group, and it is never pooled into another.", "ol-context-warn");
    }
    line("Flags are not exclusions: nothing is excluded until you apply it below.");
  }

  form.addEventListener("submit", async function (event) {
    event.preventDefault();
    var unsetRules = showBlqNote();
    if (unsetRules.length > 0) {
      window.opncaSetStatus("Choose the BLQ rules on the Analyze view first: " + unsetRules.join(", ") + " not set.", true);
      return;
    }
    // Field-level checks first: nothing is sent, and nothing the user typed is changed, when a
    // setting is not valid.
    var valid = window.opncaForm.validate(form, { extra: extraRules });
    if (!valid) {
      window.opncaSetStatus("Fix the highlighted settings, then screen again.", true);
      return;
    }
    // The unit labels travel with the request: none to send while they are not valid, and a
    // session that requires them has none until they are typed (opnca-r#56).
    var unitsProblem = window.opncaUnitsProblem ? window.opncaUnitsProblem() : "";
    if (unitsProblem) {
      window.opncaSetStatus(unitsProblem + " Set the unit labels on the Data view first.", true);
      return;
    }
    var config = buildConfig();
    var body = {
      id: config.id, time: config.time, concentration: config.concentration,
      dose: config.dose, route: config.route,
      lloq_col: config.lloq_col, blq_col: config.blq_col,
      missing_col: config.missing_col, excluded_col: config.excluded_col,
      scale: config.scale, trajectory_quantile: config.trajectory_quantile,
      metrics: config.metrics,
      run_observation: config.run_observation, run_trajectory: config.run_trajectory, run_metric: config.run_metric,
      loto_sensitivity: config.loto_sensitivity, bias_sensitivity: config.bias_sensitivity,
      engine: config.engine,
      units: window.opncaUnits ? window.opncaUnits() : undefined
    };
    // An Off rule is sent as an empty value, which the server turns into the NULL rule.
    Object.keys(config.rules).forEach(function (key) {
      body[key] = config.rules[key] === null ? "" : config.rules[key];
    });
    if (config.group_by.length) { body.group_by = config.group_by; }
    if (blqRulesRequired()) {
      Object.assign(body, chosenBlqRules());
    }

    var submitButton = runButton;
    try {
      window.opncaSetBusy(submitButton, true);
      window.opncaSetStatus("Screening for outliers...");

      var profileParams = new URLSearchParams();
      ["id", "time", "concentration", "dose", "route"].forEach(function (key) {
        if (body[key]) {
          profileParams.set(key, body[key]);
        }
      });
      if (body.excluded_col) {
        profileParams.set("excluded", body.excluded_col);
      }
      lastProfileQuery = profileParams.toString();
      var profilesResponse = await window.opncaApi.getJson("/api/v1/dataset/profiles?" + lastProfileQuery);
      lastProfiles = profilesResponse.profiles;

      var result = await window.opncaJobs.run("outliers", body, "Screening for outliers");
      lastResult = result;
      ranSig = window.opncaSchemaSig;
      lastResult.idColumn = body.id;
      lastResult.timeColumn = body.time;

      lastTriggerKeys = new Set(
        (result.observation_outliers || []).map(function (row) {
          return triggerKey(row.profile_id, row.actual_time);
        })
      );

      var ids = Object.keys(groupById(lastProfiles));
      review.override = {};
      buildReviewIndex();
      reviewPoints();
      if (!selector) {
        selector = window.opncaSubjectStrip.mount(selectorContainer, {
          ids: ids,
          allLabel: "All profiles",
          label: "Profiles",
          badge: subjectBadge,
          onChange: function () { renderReview(false); }
        });
      } else {
        selector.setIds(ids);
      }
      emptyCard.hidden = true;
      resultDiv.hidden = false;
      renderReview(true);

      var flaggedTrajectories = (result.trajectory_outliers || []).filter(function (row) {
        return row.flagged_trajectory;
      });
      var flaggedMetricProfiles = Array.from(new Set((result.metric_outliers || []).map(function (row) { return row.profile_id; })));
      var observation = result.observation_outliers || [];
      var loto = result.sensitivity_leverage || [];
      var bias = result.bias_sensitivity || [];
      emptyCard.hidden = true;
      resultDiv.hidden = false;

      function tier(n, count, tone) {
        document.getElementById("ol-count-" + n).textContent = String(count);
        var card = document.getElementById("ol-tier-" + n);
        card.classList.toggle("ol-hit", tone === "hit" && count > 0);
        card.classList.toggle("ol-off", tone === "off");
      }
      // Headline counts are distinct points and distinct profiles; rule hits (one row per rule
      // that fired on a point) are stated beside them and stay in the detail table.
      var flaggedPoints = distinctPoints(observation);
      tier(1, flaggedPoints, config.run_observation ? "hit" : "off");
      setSub(1, config.run_observation ? plural(observation.length, "rule hit", "rule hits") + " in all (a point can trip several rules)" : "Switched off.");
      tier(2, flaggedTrajectories.length, config.run_trajectory ? "hit" : "off");
      var skippedShape = (result.strata_status || []).filter(function (r) { return r.tier === "trajectory" && r.status !== "computed"; });
      setSub(2, !config.run_trajectory ? "Switched off." :
        (skippedShape.length ? plural(skippedShape.length, "group", "groups") + " not screened (too few profiles)" : "Distinct profiles"));
      tier(3, flaggedMetricProfiles.length, config.run_metric ? "hit" : "off");
      setSub(3, config.run_metric ? plural((result.metric_outliers || []).length, "rule hit", "rule hits") + " across the chosen parameters" : "Switched off.");
      var lotoPoints = distinctPoints(loto);
      tier(4, lotoPoints, config.loto_sensitivity ? "info" : "off");
      setSub(4, config.loto_sensitivity ? "Distinct points, with the effect of dropping each on every chosen parameter. Informational." : "Switched off.");
      var influential = bias.filter(function (r) { return r.profile_id; });
      tier(5, influential.length, config.bias_sensitivity ? "info" : "off");
      var skippedBias = (result.strata_status || []).filter(function (r) { return r.tier === "bias_sensitivity" && r.status !== "computed"; });
      setSub(5, !config.bias_sensitivity ? "Switched off." :
        (skippedBias.length ? plural(new Set(skippedBias.map(function (r) { return r.stratum; })).size, "group", "groups") + " not computed. Informational." : "Largest effects on each cohort mean. Informational."));
      renderContext(config, result);

      applyObservationButton.disabled = observation.length === 0;
      applyTrajectoryButton.disabled = flaggedTrajectories.length === 0;
      applyMetricButton.disabled = flaggedMetricProfiles.length === 0;
      lastResult.flaggedTrajectoryProfiles = flaggedTrajectories.map(function (row) { return row.profile_id; });
      lastResult.flaggedMetricProfiles = flaggedMetricProfiles;

      tablesDiv.innerHTML = "";
      function tableTab(rows, empty) {
        return function (body) {
          var wrapper = document.createElement("div");
          wrapper.className = "table-scroll";
          body.appendChild(wrapper);
          window.opncaTableRender.render(wrapper, rows, { emptyMessage: empty, maxRows: 100 });
        };
      }
      window.opncaTableRender.tabs(tablesDiv, [
        { label: "Point rule hits", count: observation.length, build: tableTab(observation, config.run_observation ? "No observation-level triggers." : "Tier 1 was switched off.") },
        { label: "Profiles", count: flaggedTrajectories.length, build: tableTab(flaggedTrajectories, config.run_trajectory ? "No flagged profiles." : "Tier 2 was switched off.") },
        { label: "Parameters", count: (result.metric_outliers || []).length, build: tableTab(result.metric_outliers, config.run_metric ? "No scalar metric outliers." : "Tier 3 was switched off.") },
        { label: "Leave one time out", count: loto.length, build: tableTab(loto, "Not requested or unavailable.") },
        { label: "Cohort bias", count: bias.length, build: tableTab(bias, "Not requested, or unavailable (needs 2 or more profiles).") }
      ].concat(config.group_by.length ? [
        { label: "Groups", count: (result.strata_status || []).length, build: tableTab(result.strata_status || [], "No group information.") }
      ] : []), { label: "Screening details" });
      refreshExclusionState();

      window.opncaSetStatus("Outlier screening complete.");
    } catch (err) {
      if (err.cancelled) {
        window.opncaSetStatus("Outlier screening cancelled.");
      } else {
        window.opncaSetStatus("Outlier screening failed: " + err.message, true);
      }
    } finally {
      window.opncaSetBusy(submitButton, false);
    }
  });

  async function refreshExclusionState() {
    await exclusionNote.refresh();
  }
  document.addEventListener("opnca:view", function (event) {
    if (event.detail.view === "outliers") {
      populateCompare();
      refreshExclusionState();
      showBlqNote();
      renderCode();
    }
  });

  // The column the session maps to `excluded`, so the server adds the first in-app
  // exclusion to it instead of replacing it (opnca-r#49). Undefined when unmapped.
  function mappedExcluded() {
    var m = window.opncaMapping ? window.opncaMapping() : {};
    return m.excluded || undefined;
  }

  async function applyExclusions(payload, button) {
    try {
      window.opncaSetBusy(button, true);
      window.opncaSetStatus("Applying exclusions...");
      var response = await window.opncaApi.postJson("/api/v1/dataset/exclude", Object.assign({ excluded: mappedExcluded() }, payload));
      // The synthetic column may be new (or newly created) - refresh the
      // shared schema so every tab's "Excluded" column selector, which
      // already auto-guesses this exact column name, actually offers it.
      ownSchemaChange = true;
      try { await window.opncaRefreshSchema(); } finally { ownSchemaChange = false; }
      window.opncaSetStatus("Exclusions applied.");
    } catch (err) {
      window.opncaSetStatus("Could not apply exclusions: " + err.message, true);
    } finally {
      window.opncaSetBusy(button, false);
    }
  }

  applyObservationButton.addEventListener("click", function () {
    if (!lastResult) {
      return;
    }
    var rows = lastResult.observation_outliers || [];
    applyExclusions({
      id: lastResult.idColumn, time: lastResult.timeColumn,
      point_ids: rows.map(function (row) { return row.profile_id; }),
      point_times: rows.map(function (row) { return row.actual_time; }),
      source: "rule: tier 1 (observation)"
    }, applyObservationButton);
  });

  applyTrajectoryButton.addEventListener("click", function () {
    if (!lastResult) {
      return;
    }
    applyExclusions({ id: lastResult.idColumn, profiles: lastResult.flaggedTrajectoryProfiles || [], source: "rule: tier 2 (trajectory)" }, applyTrajectoryButton);
  });

  applyMetricButton.addEventListener("click", function () {
    if (!lastResult) {
      return;
    }
    applyExclusions({ id: lastResult.idColumn, profiles: lastResult.flaggedMetricProfiles || [], source: "rule: tier 3 (metric)" }, applyMetricButton);
  });

  clearExclusionsButton.addEventListener("click", function () {
    applyExclusions({ clear: true }, clearExclusionsButton);
  });
})();
