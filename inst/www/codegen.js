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
    var lines = ["fit <- opnca(", "  data,"];
    if (config.id) lines.push('  id = "' + config.id + '",');
    if (config.time) lines.push('  time = "' + config.time + '",');
    if (config.concentration) lines.push('  concentration = "' + config.concentration + '",');
    if (config.dose) lines.push('  dose = "' + config.dose + '",');
    if (config.route) lines.push('  route = "' + config.route + '",');
    if (config.metrics.length > 0) {
      lines.push("  metrics = " + rVector(config.metrics) + ",");
    }
    if (config.engine && config.engine !== "tensor") lines.push('  engine = "' + config.engine + '",');
    if (config.blq_method && config.blq_method !== "conventional") {
      lines.push('  model = blq_model("' + config.blq_method + '"),');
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
      lines.push("  terminal = terminal_rules(" + terminalArgs.join(", ") + "),");
    }
    lines.push(")");
    output.textContent = lines.join("\n");
  }

  function renderPreviewTable(rows) {
    if (!rows || rows.length === 0) {
      previewWrapper.innerHTML = '<p class="muted">No results.</p>';
      return;
    }
    var columns = Object.keys(rows[0]);
    var head = "<tr>" + columns.map(function (c) { return "<th>" + c + "</th>"; }).join("") + "</tr>";
    var body = rows
      .map(function (row) {
        return "<tr>" + columns.map(function (c) { return "<td>" + row[c] + "</td>"; }).join("") + "</tr>";
      })
      .join("");
    previewWrapper.innerHTML = "<table><thead>" + head + "</thead><tbody>" + body + "</tbody></table>";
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
      window.opncaSetStatus("Running opnca() with these options...");
      var config = buildConfig();
      var data = await window.opncaApi.postJson("/api/v1/analysis/calculate", config);
      renderPreviewTable(data.results);
      window.opncaSetStatus("Preview complete.");
    } catch (err) {
      window.opncaSetStatus("Preview failed: " + err.message, true);
    }
  });
})();
