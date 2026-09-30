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
(function () {
  var form = document.getElementById("outliers-form");
  var chartDiv = document.getElementById("outliers-chart");
  var summaryDiv = document.getElementById("outliers-summary");
  var selectorContainer = document.getElementById("outliers-profile-selector");
  var tablesDiv = document.getElementById("outliers-tables");
  var codeOutput = document.getElementById("outliers-code-output");
  var codeCopyButton = document.getElementById("outliers-code-copy");
  var applySection = document.getElementById("outliers-apply-section");
  var applyObservationButton = document.getElementById("outliers-apply-observation");
  var applyTrajectoryButton = document.getElementById("outliers-apply-trajectory");
  var applyMetricButton = document.getElementById("outliers-apply-metric");
  var clearExclusionsButton = document.getElementById("outliers-clear-exclusions");
  var applyStatusDiv = document.getElementById("outliers-apply-status");
  var runButton = document.getElementById("outliers-run");
  var emptyCard = document.getElementById("outliers-empty");
  var resultDiv = document.getElementById("outliers-result");
  var theme = window.opncaPlotTheme;

  var lastProfiles = null;
  var lastTriggerKeys = null;
  var lastResult = null;
  var selector = null;
  var lastProfileQuery = null;
  var ownSchemaChange = false;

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

  function renderChart(selectedId) {
    if (!lastProfiles) {
      return;
    }
    var c = theme.colors();
    var byId = groupById(lastProfiles);
    var ids = selectedId ? [selectedId] : Object.keys(byId);
    var traces = [];
    ids.forEach(function (id, i) {
      var series = byId[id];
      if (!series) {
        return;
      }
      var color = theme.palette[i % theme.palette.length];
      var normalX = [], normalY = [], flagX = [], flagY = [], goneX = [], goneY = [];
      for (var k = 0; k < series.x.length; k++) {
        if (series.excluded && series.excluded[k]) {
          goneX.push(series.x[k]);
          goneY.push(series.y[k]);
        } else if (lastTriggerKeys.has(triggerKey(id, series.x[k]))) {
          flagX.push(series.x[k]);
          flagY.push(series.y[k]);
          normalX.push(series.x[k]);
          normalY.push(series.y[k]);
        } else {
          normalX.push(series.x[k]);
          normalY.push(series.y[k]);
        }
      }
      traces.push({
        x: normalX, y: normalY, mode: "lines+markers", name: id, type: "scatter",
        line: { color: color, width: 1.4 }, marker: { color: color, size: 5 }, showlegend: ids.length <= 12
      });
      if (flagX.length > 0) {
        traces.push({
          x: flagX, y: flagY, mode: "markers", name: id + " (flagged)", showlegend: false,
          marker: { color: c.danger, size: 12, symbol: "x", line: { width: 2, color: c.danger } }, type: "scatter"
        });
      }
      if (goneX.length > 0) {
        traces.push({
          x: goneX, y: goneY, mode: "markers", name: id + " (excluded)", showlegend: false,
          marker: { color: c.muted, size: 9, symbol: "x-thin", line: { width: 2, color: c.muted } }, type: "scatter"
        });
      }
    });
    theme.draw(chartDiv, traces, theme.layout({ xaxis: { title: "Time" }, yaxis: { title: "Concentration" }, legend: { orientation: "h", y: -0.25 }, margin: { t: 24, r: 16, b: 90, l: 64 } }));
  }

  function selectedMetrics() {
    var metrics = [];
    form.querySelectorAll('input[name^="metric_"]:checked').forEach(function (el) {
      metrics.push(el.value);
    });
    return metrics;
  }

  function ruleValues(formData) {
    var values = {};
    Object.keys(RULE_DEFAULTS).forEach(function (key) {
      var raw = formData.get(key);
      values[key] = raw === null || raw === "" ? null : Number(raw);
    });
    return values;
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
    config.rules = ruleValues(formData);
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

    var args = [
      { name: "id", value: config.id, raw: R.quote(config.id) },
      { name: "time", value: config.time, raw: R.quote(config.time) },
      { name: "concentration", value: config.concentration, raw: R.quote(config.concentration) },
      { name: "dose", value: config.dose, raw: R.quote(config.dose) },
      { name: "route", value: config.route, raw: R.quote(config.route) },
      { name: "lloq_col", value: config.lloq_col, raw: R.quote(config.lloq_col) },
      { name: "blq_col", value: config.blq_col, raw: R.quote(config.blq_col) },
      { name: "missing_col", value: config.missing_col, raw: R.quote(config.missing_col) },
      { name: "excluded_col", value: config.excluded_col, raw: R.quote(config.excluded_col) },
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
      { name: "engine", value: config.engine, default: "tensor", raw: R.quote(config.engine) }
    ];
    window.opncaCode.set(codeOutput, R.render("outliers", "screen_outliers", "data", args));
  }

  // Only Tier 2's own trajectory_quantile is tier-exclusive - the point-rule
  // thresholds and metrics fieldsets are deliberately never auto-disabled
  // here, since screen_outliers() itself reads the point rules from both
  // Tier 1 and Tier 3, and the metrics list from Tiers 3/4/5; disabling them
  // based on any single tier's checkbox would silently mutate a different,
  // still-enabled tier's inputs too.
  function updateTierEnabledState() {
    form.querySelectorAll(".tier-fieldset[data-tier-toggle]").forEach(function (fieldset) {
      var toggleName = fieldset.getAttribute("data-tier-toggle");
      var toggle = form.querySelector('input[name="' + toggleName + '"]');
      if (!toggle) {
        return;
      }
      fieldset.querySelectorAll("input, select").forEach(function (el) {
        el.disabled = !toggle.checked;
      });
      fieldset.classList.toggle("tier-disabled", !toggle.checked);
    });
  }

  form.addEventListener("input", function () {
    updateTierEnabledState();
    renderCode();
  });
  document.addEventListener("opnca:schema", renderCode);
  // Data changed under a finished screening (for example after applying
  // exclusions): redraw the chart from the new data so excluded points show as
  // excluded; if the data no longer fits, drop the stale result.
  document.addEventListener("opnca:schema", async function () {
    if (!lastResult || !lastProfileQuery) { return; }
    if (!ownSchemaChange) {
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
      renderChart(selector ? selector.getSelected() : null);
    } catch (err) {
      lastResult = null;
      resultDiv.hidden = true;
      emptyCard.hidden = false;
    }
  });
  document.addEventListener("opnca:theme", function () {
    if (lastResult && !document.getElementById("panel-outliers").hidden) {
      renderChart(selector ? selector.getSelected() : null);
    }
  });
  updateTierEnabledState();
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
      engine: config.engine
    };
    Object.keys(config.rules).forEach(function (key) {
      body[key] = config.rules[key] === null ? "" : config.rules[key];
    });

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

      var result = await window.opncaApi.postJson("/api/v1/analysis/outliers", body);
      lastResult = result;
      lastResult.idColumn = body.id;
      lastResult.timeColumn = body.time;

      lastTriggerKeys = new Set(
        (result.observation_outliers || []).map(function (row) {
          return triggerKey(row.profile_id, row.actual_time);
        })
      );

      var ids = Object.keys(groupById(lastProfiles));
      if (!selector) {
        selector = window.opncaProfileSelector.mount(selectorContainer, {
          ids: ids,
          includeAll: true,
          allLabel: "All profiles",
          onChange: function (selected) {
            renderChart(selected);
          }
        });
      } else {
        selector.setIds(ids);
      }
      renderChart(selector.getSelected());

      var flaggedTrajectories = (result.trajectory_outliers || []).filter(function (row) {
        return row.flagged_trajectory;
      });
      var flaggedMetricProfiles = Array.from(new Set((result.metric_outliers || []).map(function (row) { return row.profile_id; })));
      var observation = result.observation_outliers || [];
      var loto = result.sensitivity_leverage || [];
      var bias = result.bias_sensitivity || [];
      emptyCard.hidden = true;
      resultDiv.hidden = false;
      renderChart(selector.getSelected());

      function tier(n, count, tone) {
        document.getElementById("ol-count-" + n).textContent = String(count);
        var card = document.getElementById("ol-tier-" + n);
        card.classList.toggle("ol-hit", tone === "hit" && count > 0);
        card.classList.toggle("ol-off", tone === "off");
      }
      tier(1, observation.length, config.run_observation ? "hit" : "off");
      tier(2, flaggedTrajectories.length, config.run_trajectory ? "hit" : "off");
      tier(3, flaggedMetricProfiles.length, config.run_metric ? "hit" : "off");
      tier(4, loto.length, config.loto_sensitivity ? "info" : "off");
      tier(5, bias.length, config.bias_sensitivity ? "info" : "off");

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
        { label: "Points", count: observation.length, build: tableTab(observation, config.run_observation ? "No observation-level triggers." : "Tier 1 was switched off.") },
        { label: "Profiles", count: flaggedTrajectories.length, build: tableTab(flaggedTrajectories, config.run_trajectory ? "No flagged profiles." : "Tier 2 was switched off.") },
        { label: "Parameters", count: (result.metric_outliers || []).length, build: tableTab(result.metric_outliers, config.run_metric ? "No scalar metric outliers." : "Tier 3 was switched off.") },
        { label: "Leave one time out", count: loto.length, build: tableTab(loto, "Not requested or unavailable.") },
        { label: "Cohort bias", count: bias.length, build: tableTab(bias, "Not requested, or unavailable (needs 2 or more profiles).") }
      ], { label: "Screening details" });
      refreshExclusionState();

      window.opncaSetStatus("Outlier screening complete.");
    } catch (err) {
      window.opncaSetStatus("Outlier screening failed: " + err.message, true);
    } finally {
      window.opncaSetBusy(submitButton, false);
    }
  });

  function sourceSummary(by) {
    return Object.keys(by || {}).map(function (k) { return by[k] + " " + k; }).join(", ");
  }

  // Say what is excluded *now* (all sources), and where to review it.
  function showExclusionState(response) {
    applyStatusDiv.innerHTML = "";
    var n = response.excluded_count;
    applyStatusDiv.appendChild(document.createTextNode(
      n === 0
        ? "No observations are excluded."
        : n + " observation" + (n === 1 ? " is" : "s are") + " excluded (" + sourceSummary(response.by_source) + "). "
    ));
    if (n > 0) {
      var link = document.createElement("button");
      link.type = "button";
      link.className = "ghost small-button";
      link.textContent = "Review on Profiles";
      link.addEventListener("click", function () { window.opncaShowView("profiles"); });
      applyStatusDiv.appendChild(link);
    }
  }

  async function refreshExclusionState() {
    var m = window.opncaMapping ? window.opncaMapping() : {};
    if (!m.id || !m.time || !m.concentration) { return; }
    try {
      var params = new URLSearchParams({ id: m.id, time: m.time, concentration: m.concentration });
      showExclusionState(await window.opncaApi.getJson("/api/v1/dataset/exclusions?" + params.toString()));
    } catch (err) {
      // Informational only.
    }
  }
  document.addEventListener("opnca:view", function (event) {
    if (event.detail.view === "outliers") { refreshExclusionState(); }
  });

  async function applyExclusions(payload, button) {
    try {
      window.opncaSetBusy(button, true);
      window.opncaSetStatus("Applying exclusions...");
      var response = await window.opncaApi.postJson("/api/v1/dataset/exclude", payload);
      showExclusionState(response);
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
