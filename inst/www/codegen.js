// Pure client-side string templating - builds a copy-pasteable opnca() call
// from the shared column-mapping form, the full metrics checklist, and the
// complete terminal-phase (lambda_z/kel) selection rule set (not just Tmax
// exclusion - every terminal_rules() argument is surfaced here since it is
// already available server-side). Generating the code never calls the
// server; "Run analysis" is the one action that does, running a real
// opnca() call with these exact options via POST /api/v1/analysis/calculate
// and handing the rows to the Results view.
(function () {
  var form = document.getElementById("codegen-form");
  var output = document.getElementById("codegen-output");
  var copyButton = document.getElementById("codegen-copy");
  var previewButton = document.getElementById("codegen-preview");
  var blockedBanner = document.getElementById("an-blocked");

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
    var config = {
      id: formData.get("id"),
      time: formData.get("time"),
      concentration: formData.get("concentration"),
      dose: formData.get("dose"),
      route: formData.get("route"),
      excluded: formData.get("excluded"),
      tau: String(formData.get("tau") || "").trim(),
      // A dosing-interval column mapped on the Data view replaces the constant.
      tau_column: (window.opncaMapping ? window.opncaMapping().tau : "") || "",
      engine: formData.get("engine"),
      blq_method: formData.get("blq_method"),
      blq_predose: formData.get("blq_predose") || "zero",
      blq_postdose: formData.get("blq_postdose") || "exclude",
      blq_terminal: formData.get("blq_terminal") || "exclude",
      metrics: selectedMetrics(formData),
      terminal: terminalOptions(formData),
      // Grouping columns are chosen on the Data view (shared mapping).
      group_by: (window.opncaMapping ? window.opncaMapping().group_by : null) || []
    };
    // Optional observation roles (nominal time, LLOQ, BLQ, missing, infusion
    // duration), also chosen on the Data view.
    return Object.assign(config, window.opncaObservationRoles ? window.opncaObservationRoles() : {});
  }

  // The BLQ rules matter only when the data say which observations are BLQ.
  function blqRulesApply(config) {
    return !!(config.blq || config.lloq);
  }

  var blqFieldset = document.getElementById("an-blq-rules");
  var tauColumnNote = document.getElementById("an-tau-column");
  function applyRoleControls(config) {
    if (blqFieldset) {
      blqFieldset.hidden = !blqRulesApply(config);
    }
    if (form.elements.tau) {
      form.elements.tau.disabled = !!config.tau_column;
    }
    if (tauColumnNote) {
      tauColumnNote.hidden = !config.tau_column;
      tauColumnNote.textContent = config.tau_column
        ? "\u03c4 is read from the column " + config.tau_column + " (chosen on the Data view)."
        : "";
    }
  }

  function rVector(values) {
    return "c(" + values.map(function (v) { return '"' + v + '"'; }).join(", ") + ")";
  }

  var lastCall = "";
  var codeReady = Promise.resolve();

  var groupNote = document.getElementById("an-group-by");

  function render() {
    var config = buildConfig();
    applyRoleControls(config);
    if (groupNote) {
      groupNote.textContent = config.group_by.length
        ? "Grouping: " + config.group_by.join(" × ") + " (chosen on the Data view)"
        : "Grouping: none (choose grouping columns on the Data view)";
    }
    var R = window.opncaRCode;
    // Built as a function of the exclusion setup because the app's own
    // OPNCA_EXCLUDED column does not exist in the reader's copy of the data:
    // R.setCode splices in the code that recreates it (or drops the argument
    // when nothing is excluded), so the snippet runs as shown.
    codeReady = R.setCode(output, config.excluded, function (exclusionCode) {
      // Collected without trailing commas, then joined with ",\n" - R's parser
      // actually accepts a trailing comma before a closing paren (unlike a
      // syntax error in most C-like languages), but it's parsed as a real
      // extra empty argument, not simply ignored: calling a function with no
      // `...` in its signature (true of every function this app generates
      // code for) then fails at call time with "unused argument (alist())".
      // Verified directly against a real R session before fixing this.
      var argLines = [R.dataName()];
      if (config.id) argLines.push('id = "' + config.id + '"');
      if (config.time) argLines.push('time = "' + config.time + '"');
      if (config.concentration) argLines.push('concentration = "' + config.concentration + '"');
      if (config.dose) argLines.push('dose = "' + config.dose + '"');
      if (config.route) argLines.push('route = "' + config.route + '"');
      ["nominal_time", "infusion_duration", "lloq", "blq", "missing"].forEach(function (role) {
        if (config[role]) argLines.push(role + " = " + R.quote(config[role]));
      });
      if (config.excluded && exclusionCode !== null) argLines.push('excluded = "' + config.excluded + '"');
      if (config.tau_column) {
        argLines.push("tau = " + R.quote(config.tau_column));
      } else if (config.tau !== "" && isFinite(Number(config.tau)) && Number(config.tau) > 0) {
        argLines.push("tau = " + Number(config.tau));
      }
      if (blqRulesApply(config)) {
        // Stated even at their defaults, so the rules used are explicit.
        ["blq_predose", "blq_postdose", "blq_terminal"].forEach(function (rule) {
          argLines.push(rule + " = " + R.quote(config[rule]));
        });
      }
      if (config.metrics.length > 0) {
        argLines.push("metrics = " + rVector(config.metrics));
      }
      if (config.group_by.length > 0) {
        argLines.push("group_by = " + rVector(config.group_by));
      }
      if (config.engine && config.engine !== "tensor") argLines.push('engine = "' + config.engine + '"');
      if (config.blq_method && config.blq_method !== "conventional") {
        argLines.push('model = blq_model("' + config.blq_method + '")');
      }

      var t = config.terminal;
      var terminalArgs = [];
      var terminalOn = !window.opncaIntent || window.opncaIntent.terminalMode() === "on";
      if (terminalOn && t.min_points !== TERMINAL_DEFAULTS.min_points) terminalArgs.push("min_points = " + t.min_points + "L");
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

      if (terminalOn && terminalArgs.length > 0) {
        argLines.push("terminal = terminal_rules(" + terminalArgs.join(", ") + ")");
      }
      lastCall = "fit <- opnca(\n" + argLines.map(function (line) { return "  " + line; }).join(",\n") + "\n)";
      var head = R.loadLines();
      if (exclusionCode) { head.push("", exclusionCode); }
      var tail = config.group_by.length
        ? "\n\n# Statistics by " + config.group_by.join(" x ") + ", per parameter and estimand\nsummary(fit)"
        : "";
      return head.join("\n") + "\n\n" + lastCall + tail;
    });
  }

  var PRESETS = {
    standard: ["cmax", "tmax", "clast", "tlast", "auclast", "lambda_z", "half_life", "aucinf_obs", "pct_auc_extrapolated"],
    steady_state: ["cmax", "cmin", "tmax", "auctau", "cavgss", "fluctuation_pct", "swing_pct", "peak_trough_ratio"]
  };

  function applyPreset(name) {
    if (name === "steady_state" && form.elements.tau && !form.elements.tau.value) {
      window.opncaSetStatus("Steady-state parameters need the dosing interval: enter \u03c4 below the presets.");
      form.elements.tau.focus();
    }
    Array.from(form.elements).forEach(function (el) {
      if (el.type === "checkbox" && el.name.indexOf("metric_") === 0) {
        var metric = el.name.replace("metric_", "");
        el.checked = name === "all" ? true : name === "none" ? false : PRESETS[name].indexOf(metric) !== -1;
      }
    });
    form.dispatchEvent(new Event("input", { bubbles: true }));
  }

  form.querySelectorAll("[data-preset]").forEach(function (button) {
    button.addEventListener("click", function () { applyPreset(button.getAttribute("data-preset")); });
  });

  // Errors from the Data checks block running: opnca() would return
  // meaningless or failing results for data flagged as unusable.
  function applyQcGate(qc) {
    var blocked = !!(qc && qc.blocking);
    previewButton.disabled = blocked;
    blockedBanner.hidden = !blocked;
    blockedBanner.textContent = blocked ? "Fix the data first: " + qc.reason : "";
  }
  document.addEventListener("opnca:qc", function (event) { applyQcGate(event.detail); });
  if (window.opncaQc) {
    applyQcGate(window.opncaQc);
  }
  window.opncaAnalysisConfig = buildConfig;

  // The terminal-phase rules only matter when a selected parameter depends on
  // the terminal phase and the data can support one; otherwise fold them away
  // and leave them out of the generated call.
  var terminalDetails = document.getElementById("an-terminal");
  var terminalStatus = document.getElementById("an-terminal-status");
  function applyIntent() {
    var mode = window.opncaIntent ? window.opncaIntent.terminalMode() : "on";
    terminalDetails.open = mode === "on";
    terminalStatus.hidden = mode === "on";
    terminalStatus.textContent = mode === "sparse" ? "not estimable - sparse sampling" : "not used by the selected parameters";
    terminalDetails.classList.toggle("is-inactive", mode !== "on");
    render();
  }
  document.addEventListener("opnca:intent", applyIntent);

  form.addEventListener("input", render);
  document.addEventListener("opnca:mapping", render);
  // A newly loaded dataset starts from its own interval: a steady-state demo
  // carries one, anything else clears the last dataset's.
  var tauLoadId = null;
  document.addEventListener("opnca:schema", function () {
    var ds = window.opncaDataset;
    if (ds && ds.loadId !== tauLoadId && form.elements.tau) {
      tauLoadId = ds.loadId;
      form.elements.tau.value = ds.source && ds.source.tau ? ds.source.tau : "";
      // A launcher's preset may fix a constant tau and the BLQ rules too.
      var preset = ds.source && ds.source.kind === "file" && window.opncaConfig ? window.opncaConfig.preset_mapping : null;
      if (preset) {
        if (typeof preset.tau === "number") {
          form.elements.tau.value = preset.tau;
        }
        ["blq_predose", "blq_postdose", "blq_terminal"].forEach(function (rule) {
          if (preset[rule] && form.elements[rule]) {
            form.elements[rule].value = preset[rule];
          }
        });
      }
    }
    render();
  });
  applyIntent();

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
      await codeReady;
      var data = await window.opncaApi.postJson("/api/v1/analysis/calculate", config);
      window.opncaResults = {
        rows: data.results || [], summary: data.summary || [], groupBy: [].concat(data.group_by || []),
        config: config, configId: data.config_id || null, code: output.textContent, call: lastCall, ranAt: new Date(),
        dataVersion: window.opncaDataVersion, dataset: window.opncaDataset
      };
      document.dispatchEvent(new CustomEvent("opnca:results", { detail: window.opncaResults }));
      window.opncaSetStatus("Analysis complete.");
      window.opncaShowView("results");
    } catch (err) {
      window.opncaSetStatus("Analysis failed: " + err.message, true);
    } finally {
      window.opncaSetBusy(previewButton, false);
      // busy(false) re-enables the button; re-apply the data-check gate.
      applyQcGate(window.opncaQc);
    }
  });
})();
