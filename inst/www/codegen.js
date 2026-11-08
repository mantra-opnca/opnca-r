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

  function groupingRequest() {
    var g = window.opncaGrouping ? window.opncaGrouping() : null;
    if (!g) {
      return { schema_version: 1, columns: [], views: [], default_view: null };
    }
    return {
      schema_version: 1,
      columns: g.columns,
      // Every declared view is sent, including ones the data checks found unusable: the server
      // checks the data itself and reports each unusable view with its reason.
      views: g.views.map(function (v) {
        return { id: v.id, label: v.label, kind: v.kind, columns: v.columns };
      }),
      default_view: g.default_view
    };
  }

  // A launcher can require the three BLQ rules to be chosen, not defaulted
  // (opnca_serve(require_blq_rules = TRUE), opnca-r#42).
  var BLQ_RULES = ["blq_predose", "blq_postdose", "blq_terminal"];
  function requireBlqRules() {
    return !!(window.opncaConfig && window.opncaConfig.require_blq_rules);
  }
  // opnca_serve(require_explicit_settings = TRUE) also leaves the BLQ method to be
  // chosen (opnca-r#46). It implies the rules.
  function requireExplicitSettings() {
    return !!(window.opncaConfig && window.opncaConfig.require_explicit_settings);
  }
  function unsetSettings() {
    var unset = [];
    if (requireBlqRules()) {
      unset = BLQ_RULES.filter(function (rule) { return !(form.elements[rule] && form.elements[rule].value); });
    }
    if (requireExplicitSettings() && !(form.elements.blq_method && form.elements.blq_method.value)) {
      unset.push("blq_method");
    }
    // The unit labels, where the launcher requires them to be typed (opnca-r#56).
    if (window.opncaUnitsUnset && window.opncaUnitsUnset()) {
      unset.push("units");
    }
    return unset;
  }
  // True when nothing the session requires is still unchosen (the name predates the method).
  window.opncaBlqRulesReady = function () { return unsetSettings().length === 0; };

  // In a session that requires the rules, each select starts on "choose..." and the
  // launcher's preset, when it has one, fills it. Idempotent.
  function applyRequireMode(preset) {
    if (requireExplicitSettings() && form.elements.blq_method) {
      var method = form.elements.blq_method;
      if (!method.querySelector('option[value=""]')) {
        var pick = document.createElement("option");
        pick.value = "";
        pick.textContent = "choose\u2026";
        method.insertBefore(pick, method.firstChild);
      }
      method.value = preset && preset.blq_method ? preset.blq_method : "";
    }
    if (!requireBlqRules()) {
      return;
    }
    // The fieldset is shown whether or not a BLQ or LLOQ column is mapped, so say why.
    var why = document.getElementById("an-blq-rules-why");
    if (why) {
      why.textContent = "(this session needs you to choose them; none is assumed)";
    }
    BLQ_RULES.forEach(function (rule) {
      var select = form.elements[rule];
      if (!select) { return; }
      if (!select.querySelector('option[value=""]')) {
        var choose = document.createElement("option");
        choose.value = "";
        choose.textContent = "choose\u2026";
        select.insertBefore(choose, select.firstChild);
      }
      select.value = preset && preset[rule] ? preset[rule] : "";
    });
  }

  function buildConfig() {
    var formData = new FormData(form);
    var required = requireBlqRules();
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
      // Never defaulted in a session that requires an explicit choice.
      blq_predose: formData.get("blq_predose") || (required ? "" : "zero"),
      blq_postdose: formData.get("blq_postdose") || (required ? "" : "exclude"),
      blq_terminal: formData.get("blq_terminal") || (required ? "" : "exclude"),
      metrics: selectedMetrics(formData),
      terminal: terminalOptions(formData),
      // Grouping is declared on the Data view (shared mapping). `grouping` is the request:
      // the usable views and the default. `group_by` is the union of columns one opnca()
      // call needs for them, kept for the generated code; the server groups by `grouping`.
      grouping: groupingRequest(),
      group_by: (window.opncaMapping ? window.opncaMapping().group_by : null) || [],
      // Unit labels (opnca-r#32): labels only, chosen on the Data view; the server validates them.
      units: window.opncaUnits ? window.opncaUnits() : { concentration: "ng/mL", time: "h", dose: "mg" }
    };
    // Optional observation roles (nominal time, LLOQ, BLQ, missing, infusion
    // duration), also chosen on the Data view.
    return Object.assign(config, window.opncaObservationRoles ? window.opncaObservationRoles() : {});
  }

  // The BLQ rules matter only when the data say which observations are BLQ.
  function blqRulesApply(config) {
    return requireBlqRules() || !!(config.blq || config.lloq);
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

  function byArg(columns) {
    return columns.length === 0 ? "character(0)" : columns.length === 1 ? '"' + columns[0] + '"' : rVector(columns);
  }

  // The statistics lines after the call: the default view's summary(fit, by = ), and, when
  // more than one view is declared, one summary per view from the same fit.
  function summaryTail(grouping, usable) {
    var views = grouping.views.filter(function (v) { return usable.indexOf(v.id) !== -1; });
    if (views.length <= 1) {
      return "";
    }
    var def = views.filter(function (v) { return v.id === grouping.default_view; })[0] || views[0];
    var tail = "\n\n# Statistics by " + def.label + " (the default view), per parameter and estimand\n" +
      "summary(fit, by = " + byArg(def.columns) + ")";
    if (views.length > 2) {
      tail += "\n\n# One summary per grouping view; the parameters are calculated once above\nsummaries <- list(\n" +
        views.map(function (v) {
          return "  " + window.opncaRCode.quote(v.label) + " = summary(fit, by = " + byArg(v.columns) + ")";
        }).join(",\n") + "\n)";
    }
    return tail;
  }

  function render() {
    var config = buildConfig();
    applyRoleControls(config);
    if (groupNote) {
      var g = window.opncaGrouping ? window.opncaGrouping() : null;
      var names = g ? g.views.filter(function (v) { return v.kind !== "none" && v.status === "ok"; }).map(function (v) { return v.label; }) : [];
      groupNote.textContent = names.length
        ? "Grouping views: " + names.join(", ") + " (default " + (g.views.filter(function (v) { return v.id === g.default_view; })[0] || { label: "None" }).label +
          "). Calculated once with group_by = " + config.group_by.join(", ") + " (chosen on the Data view)."
        : "Grouping: none (choose grouping views on the Data view)";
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
          if (config[rule]) argLines.push(rule + " = " + R.quote(config[rule]));
        });
      }
      if (config.metrics.length > 0) {
        argLines.push("metrics = " + rVector(config.metrics));
      }
      if (config.group_by.length > 0) {
        argLines.push("group_by = " + rVector(config.group_by));
      }
      // Stated only when the labels differ from opnca()'s defaults (ng/mL, h, mg), or when the
      // launcher declared them or requires them to be typed (opnca-r#56).
      var unitsStated = !!((window.opncaUnitsLocked && window.opncaUnitsLocked()) ||
        (window.opncaUnitsRequired && window.opncaUnitsRequired()));
      if (window.opncaUnitsAreDefault && (unitsStated || !window.opncaUnitsAreDefault()) && !window.opncaUnitsProblem()) {
        argLines.push("units = opnca_units(concentration = " + R.quote(config.units.concentration) +
          ", time = " + R.quote(config.units.time) + ", dose = " + R.quote(config.units.dose) + ")");
      }
      if (config.engine && config.engine !== "tensor") argLines.push('engine = "' + config.engine + '"');
      // Stated even when conventional where the session requires every setting.
      if (config.blq_method && (config.blq_method !== "conventional" || requireExplicitSettings())) {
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
      var usableIds = (window.opncaGrouping ? window.opncaGrouping().views : []).filter(function (v) { return v.status === "ok"; })
        .map(function (v) { return v.id; });
      var tail = config.group_by.length ? summaryTail(config.grouping, usableIds) : "";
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
    var unset = unsetSettings();
    var settingsUnset = unset.filter(function (name) { return name !== "units"; });
    var what = settingsUnset.length > 0 ? (requireExplicitSettings() ? "BLQ method and rules" : "BLQ rules") : "";
    if (unset.indexOf("units") !== -1) {
      what = what ? what + " and unit labels" : "unit labels";
    }
    previewButton.disabled = blocked || unset.length > 0;
    blockedBanner.hidden = !blocked && unset.length === 0;
    blockedBanner.textContent = blocked
      ? "Fix the data first: " + qc.reason
      : (unset.length > 0
        ? "Choose the " + what + " first: " + unset.join(", ") + " not set."
        : "");
  }
  document.addEventListener("opnca:qc", function (event) { applyQcGate(event.detail); });
  // Typing the unit labels lifts the gate of a session that requires them.
  document.addEventListener("opnca:units", function () { applyQcGate(window.opncaQc); });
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

  form.addEventListener("input", function () {
    render();
    applyQcGate(window.opncaQc);
  });
  document.addEventListener("opnca:mapping", render);
  document.addEventListener("opnca:units", render);
  // A different default or view definition changes the generated summary lines.
  document.addEventListener("opnca:grouping", render);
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
      applyRequireMode(preset);
      if (preset) {
        if (preset.blq_method && form.elements.blq_method) {
          form.elements.blq_method.value = preset.blq_method;
        }
        if (typeof preset.tau === "number") {
          form.elements.tau.value = preset.tau;
        }
        ["blq_predose", "blq_postdose", "blq_terminal"].forEach(function (rule) {
          if (preset[rule] && form.elements[rule]) {
            form.elements[rule].value = preset[rule];
          }
        });
      }
      applyQcGate(window.opncaQc);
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
      var unitsProblem = window.opncaUnitsProblem ? window.opncaUnitsProblem() : "";
      if (unitsProblem) {
        window.opncaSetStatus(unitsProblem, true);
        return;
      }
      window.opncaSetBusy(previewButton, true);
      window.opncaSetStatus("Running opnca() with these options...");
      var config = buildConfig();
      await codeReady;
      var data = await window.opncaApi.postJson("/api/v1/analysis/calculate", config);
      window.opncaResults = {
        rows: data.results || [], summary: data.summary || [], groupBy: [].concat(data.group_by || []),
        // One summary per usable grouping view, each the package's summary(fit, by = ); the
        // views, their labels and every profile's group label come with them, so switching
        // the view needs no new calculation.
        groupingSchemaVersion: data.grouping_schema_version || 1,
        views: (data.views || []).map(function (v) { return Object.assign({}, v, { columns: [].concat(v.columns || []) }); }),
        defaultView: data.default_view || "none", defaultFallback: data.default_fallback || null,
        summaries: data.summaries || {}, profileGroups: data.profile_groups || {},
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
