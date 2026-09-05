// Pure client-side string templating - builds a copy-pasteable opnca() call
// from the shared column-mapping form, the full metrics checklist, and the
// complete terminal-phase (lambda_z/kel) selection rule set (not just Tmax
// exclusion - every terminal_rules() argument is surfaced here since it is
// already available server-side). Generating the code never calls the
// server; "Preview results" is the one action that does, running a real
// opnca() call with these exact options via POST /api/v1/analysis/calculate.
(function () {
  var form = document.getElementById("codegen-form");
  var output = document.getElementById("codegen-output");
  var copyButton = document.getElementById("codegen-copy");
  var previewButton = document.getElementById("codegen-preview");
  var previewWrapper = document.getElementById("codegen-preview-wrapper");
  var selectorContainer = document.getElementById("codegen-preview-profile-selector");
  var lastPreviewRows = null;
  var previewSelector = null;

  var TERMINAL_DEFAULTS = {
    min_points: 3,
    adjusted_r2_tolerance: 0.0001,
    exclude_tmax: false,
    require_positive_lambda: true,
    compatibility: "pknca"
  };

  function selectedMetrics(formData) {
    var metrics = [];
    Array.from(form.elements).forEach(function (el) {
      if (el.type === "checkbox" && el.name.indexOf("metric_") === 0 && el.checked) {
        metrics.push(el.name.replace("metric_", ""));
      }
    });
    return metrics;
  }

  function terminalOptions(formData) {
    var opts = {
      min_points: Number(formData.get("terminal_min_points")),
      adjusted_r2_tolerance: Number(formData.get("terminal_adjusted_r2_tolerance")),
      exclude_tmax: formData.get("terminal_exclude_tmax") === "on",
      require_positive_lambda: formData.get("terminal_require_positive_lambda") === "on",
      compatibility: formData.get("terminal_compatibility")
    };
    ["min_adjusted_r2", "min_half_life_span", "max_auc_extrapolated_pct"].forEach(function (key) {
      var value = formData.get("terminal_" + key);
      opts[key] = value !== null && value !== "" ? Number(value) : null;
    });
    return opts;
  }

  function buildConfig() {
    var formData = new FormData(form);
    return {
      id: formData.get("id"),
      time: formData.get("time"),
      concentration: formData.get("concentration"),
      dose: formData.get("dose"),
      route: formData.get("route"),
      excluded: formData.get("excluded"),
      engine: formData.get("engine"),
      blq_method: formData.get("blq_method"),
      metrics: selectedMetrics(formData),
      terminal: terminalOptions(formData)
    };
  }

  function rVector(values) {
    return "c(" + values.map(function (v) { return '"' + v + '"'; }).join(", ") + ")";
  }

  function render() {
    var config = buildConfig();
    // Collected without trailing commas, then joined with ",\n" - R's parser
    // actually accepts a trailing comma before a closing paren (unlike a
    // syntax error in most C-like languages), but it's parsed as a real
    // extra empty argument, not simply ignored: calling a function with no
    // `...` in its signature (true of every function this app generates
    // code for) then fails at call time with "unused argument (alist())".
    // Verified directly against a real R session before fixing this.
    var argLines = ["data"];
    if (config.id) argLines.push('id = "' + config.id + '"');
    if (config.time) argLines.push('time = "' + config.time + '"');
    if (config.concentration) argLines.push('concentration = "' + config.concentration + '"');
    if (config.dose) argLines.push('dose = "' + config.dose + '"');
    if (config.route) argLines.push('route = "' + config.route + '"');
    if (config.excluded) argLines.push('excluded = "' + config.excluded + '"');
    if (config.metrics.length > 0) {
      argLines.push("metrics = " + rVector(config.metrics));
    }
    if (config.engine && config.engine !== "tensor") argLines.push('engine = "' + config.engine + '"');
    if (config.blq_method && config.blq_method !== "conventional") {
      argLines.push('model = blq_model("' + config.blq_method + '")');
    }

    var t = config.terminal;
    var terminalArgs = [];
    if (t.min_points !== TERMINAL_DEFAULTS.min_points) terminalArgs.push("min_points = " + t.min_points + "L");
    if (t.adjusted_r2_tolerance !== TERMINAL_DEFAULTS.adjusted_r2_tolerance) {
      terminalArgs.push("adjusted_r2_tolerance = " + t.adjusted_r2_tolerance);
    }
    if (t.exclude_tmax !== TERMINAL_DEFAULTS.exclude_tmax) terminalArgs.push("exclude_tmax = " + t.exclude_tmax.toString().toUpperCase());
    if (t.require_positive_lambda !== TERMINAL_DEFAULTS.require_positive_lambda) {
      terminalArgs.push("require_positive_lambda = " + t.require_positive_lambda.toString().toUpperCase());
    }
    if (t.min_adjusted_r2 !== null) terminalArgs.push("min_adjusted_r2 = " + t.min_adjusted_r2);
    if (t.min_half_life_span !== null) terminalArgs.push("min_half_life_span = " + t.min_half_life_span);
    if (t.max_auc_extrapolated_pct !== null) terminalArgs.push("max_auc_extrapolated_pct = " + t.max_auc_extrapolated_pct);
    if (t.compatibility !== TERMINAL_DEFAULTS.compatibility) terminalArgs.push('compatibility = "' + t.compatibility + '"');

    if (terminalArgs.length > 0) {
      argLines.push("terminal = terminal_rules(" + terminalArgs.join(", ") + ")");
    }
    output.textContent = "fit <- opnca(\n" + argLines.map(function (line) { return "  " + line; }).join(",\n") + "\n)";
  }

  function renderPreviewTable(selectedProfileId) {
    var rows = lastPreviewRows;
    if (selectedProfileId && rows) {
      rows = rows.filter(function (row) { return row.profile_id === selectedProfileId; });
    }
    window.opncaTableRender.render(previewWrapper, rows, { emptyMessage: "No results." });
  }

  form.addEventListener("input", render);
  document.addEventListener("opnca:schema", render);
  render();

  copyButton.addEventListener("click", async function () {
    try {
      await navigator.clipboard.writeText(output.textContent);
      window.opncaSetStatus("Copied to clipboard.");
    } catch (err) {
      window.opncaSetStatus("Could not copy to clipboard: " + err.message, true);
    }
  });

  previewButton.addEventListener("click", async function () {
    try {
      window.opncaSetBusy(previewButton, true);
      window.opncaSetStatus("Running opnca() with these options...");
      var config = buildConfig();
      var data = await window.opncaApi.postJson("/api/v1/analysis/calculate", config);
      lastPreviewRows = data.results;

      var ids = Array.from(new Set((lastPreviewRows || []).map(function (row) { return row.profile_id; })));
      selectorContainer.hidden = false;
      if (!previewSelector) {
        previewSelector = window.opncaProfileSelector.mount(selectorContainer, {
          ids: ids,
          includeAll: true,
          allLabel: "All profiles",
          onChange: function (selected) {
            renderPreviewTable(selected);
          }
        });
      } else {
        previewSelector.setIds(ids);
      }
      renderPreviewTable(previewSelector.getSelected());
      window.opncaSetStatus("Preview complete.");
    } catch (err) {
      window.opncaSetStatus("Preview failed: " + err.message, true);
    } finally {
      window.opncaSetBusy(previewButton, false);
    }
  });
})();
