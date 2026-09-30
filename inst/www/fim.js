// FIM compartmental-analysis visualization: one call to POST
// /api/v1/analysis/fim (itself exactly one call to opnca_fim()). Which
// tables/plots render depends on the selected mode, mirroring opnca_fim()'s
// own mode-dependent output shape (cohort/profile/initial_estimates).
// `profile` mode reveals a secondary profile selector (opnca-r issue #5) -
// picking which subject becomes the one profile opnca_fim() actually
// analyzes, since opnca_fim() itself has no "which profile" argument. Every
// opnca_fim() argument (error model, candidate search, IIV screening
// thresholds) is exposed here and reflected in the generated, copyable
// opnca_fim() call - a prior version of this tab only exposed the columns
// and mode, silently running everything else at its hardcoded default.
(function () {
  var form = document.getElementById("fim-form");
  var modeSelect = document.getElementById("fim-mode-select");
  var selectorContainer = document.getElementById("fim-profile-selector");
  var chartDiv = document.getElementById("fim-chart");
  var tablesDiv = document.getElementById("fim-tables");
  var codeOutput = document.getElementById("fim-code-output");
  var codeCopyButton = document.getElementById("fim-code-copy");

  var profileSelector = null;
  var hasRunOnce = false;
  // Unlike Morphometry (one call already covers every subject, so cycling
  // is a pure client-side filter of data already in hand), opnca_fim(mode
  // = "profile") only ever fits one profile per call - there is no "fit
  // every subject at once" request to make instead. This cache is the
  // compromise: the first visit to a given profile still costs a real fit,
  // but revisiting one already computed under the current settings is
  // instant, matching Morphometry's own re-visit behavior without
  // pretending FIM can do a single all-subjects call it can't.
  var profileResultCache = {};

  function invalidateProfileCache() {
    profileResultCache = {};
  }

  var DEFAULTS = {
    error_model: "lognormal", sigma: 0.10, sigma_add: 0.0, sigma_prop: 0.0,
    max_iterations: 25, tolerance: 0.0001, min_coverage: 0.80, delta_gic: 2.0,
    iiv_min_subjects: 6, iiv_alpha: 0.05, iiv_min_i_squared: 25.0, iiv_min_variability: 10.0
  };

  function currentColumnMapping() {
    var formData = new FormData(form);
    var mapping = {};
    ["id", "time", "concentration"].forEach(function (key) {
      var value = formData.get(key);
      if (value) {
        mapping[key] = value;
      }
    });
    return mapping;
  }

  async function refreshProfileIds() {
    var mapping = currentColumnMapping();
    if (!mapping.id || !mapping.time || !mapping.concentration) {
      return;
    }
    var params = new URLSearchParams(mapping);
    try {
      var data = await window.opncaApi.getJson("/api/v1/dataset/profiles?" + params.toString());
      var ids = Array.from(new Set(data.profiles.map(function (row) { return row.id; })));
      if (!profileSelector) {
        profileSelector = window.opncaProfileSelector.mount(selectorContainer, {
          ids: ids,
          includeAll: false,
          // Cycling through profiles re-runs the analysis for whichever one
          // is newly selected, once the user has already run it at least
          // once - unless that profile's result (under the current
          // settings) is already cached, in which case it's rendered
          // instantly with no network call. The very first selection
          // (right after the dropdown is populated) must not auto-run -
          // that would fire a fit before the user has even seen/confirmed
          // the rest of the form.
          onChange: function (selected) {
            if (!hasRunOnce) {
              return;
            }
            if (selected && profileResultCache[selected]) {
              renderFimResult(profileResultCache[selected]);
              window.opncaSetStatus("Showing the already-computed FIM result for " + selected + ".");
              return;
            }
            runFimAnalysis();
          }
        });
      } else {
        profileSelector.setIds(ids);
      }
    } catch (err) {
      window.opncaSetStatus("Could not load profile list: " + err.message, true);
    }
  }

  function updateModeVisibility() {
    var isProfileMode = modeSelect.value === "profile";
    selectorContainer.hidden = !isProfileMode;
    if (isProfileMode) {
      refreshProfileIds();
    }
  }

  modeSelect.addEventListener("change", function () {
    updateModeVisibility();
    renderCode();
  });
  document.addEventListener("opnca:schema", function () {
    // A different dataset (new upload, or switching the demo picker) makes
    // every cached profile result meaningless - the same profile_id could
    // now refer to entirely different observations, or not exist at all.
    invalidateProfileCache();
    hasRunOnce = false;
    if (modeSelect.value === "profile") {
      refreshProfileIds();
    }
    renderCode();
  });
  updateModeVisibility();

  function buildConfig() {
    var formData = new FormData(form);
    var config = {};
    ["id", "time", "concentration", "dose", "route", "infusion_duration", "lloq", "excluded_col", "mode", "error_model", "target_model"].forEach(function (key) {
      var value = formData.get(key);
      if (value) {
        config[key] = value;
      }
    });
    ["sigma", "sigma_add", "sigma_prop", "max_iterations", "tolerance", "min_coverage", "delta_gic",
      "iiv_min_subjects", "iiv_alpha", "iiv_min_i_squared", "iiv_min_variability"].forEach(function (key) {
      config[key] = Number(formData.get(key));
    });
    config.export_ie = formData.get("export_ie") === "on";
    if (config.mode === "profile" && profileSelector) {
      var selectedProfile = profileSelector.getSelected();
      if (selectedProfile) {
        config.profile_id = selectedProfile;
      }
    }
    return config;
  }

  function renderCode() {
    var config = buildConfig();
    var R = window.opncaRCode;
    var args = [
      { name: "id", value: config.id, raw: R.quote(config.id) },
      { name: "time", value: config.time, raw: R.quote(config.time) },
      { name: "concentration", value: config.concentration, raw: R.quote(config.concentration) },
      { name: "dose", value: config.dose, raw: R.quote(config.dose) },
      { name: "route", value: config.route, raw: R.quote(config.route) },
      { name: "infusion_duration", value: config.infusion_duration, raw: R.quote(config.infusion_duration) },
      { name: "lloq", value: config.lloq, raw: R.quote(config.lloq) },
      { name: "mode", value: config.mode, default: "cohort", raw: R.quote(config.mode) },
      { name: "error_model", value: config.error_model, default: DEFAULTS.error_model, raw: R.quote(config.error_model) },
      { name: "sigma", value: config.sigma, default: DEFAULTS.sigma, raw: String(config.sigma) },
      { name: "sigma_add", value: config.sigma_add, default: DEFAULTS.sigma_add, raw: String(config.sigma_add) },
      { name: "sigma_prop", value: config.sigma_prop, default: DEFAULTS.sigma_prop, raw: String(config.sigma_prop) },
      { name: "target_model", value: config.target_model, raw: R.quote(config.target_model) },
      { name: "max_iterations", value: config.max_iterations, default: DEFAULTS.max_iterations, raw: config.max_iterations + "L" },
      { name: "tolerance", value: config.tolerance, default: DEFAULTS.tolerance, raw: String(config.tolerance) },
      { name: "min_coverage", value: config.min_coverage, default: DEFAULTS.min_coverage, raw: String(config.min_coverage) },
      { name: "delta_gic", value: config.delta_gic, default: DEFAULTS.delta_gic, raw: String(config.delta_gic) },
      { name: "iiv_min_subjects", value: config.iiv_min_subjects, default: DEFAULTS.iiv_min_subjects, raw: config.iiv_min_subjects + "L" },
      { name: "iiv_alpha", value: config.iiv_alpha, default: DEFAULTS.iiv_alpha, raw: String(config.iiv_alpha) },
      { name: "iiv_min_i_squared", value: config.iiv_min_i_squared, default: DEFAULTS.iiv_min_i_squared, raw: String(config.iiv_min_i_squared) },
      { name: "iiv_min_variability", value: config.iiv_min_variability, default: DEFAULTS.iiv_min_variability, raw: String(config.iiv_min_variability) },
      { name: "export_ie", value: !config.export_ie ? true : null, raw: "FALSE" }
    ];
    var code = R.render("fim_fit", "opnca_fim", "data", args);
    if (config.excluded_col) {
      // opnca_fim() has no `excluded`/`excluded_col` argument of its own
      // (unlike opnca()/opnca_morphometry()) - this app drops excluded rows
      // from `data` itself before calling it (see the FIM route), so the
      // generated code does the same as a plain data-filtering line rather
      // than a fabricated opnca_fim() argument that doesn't really exist.
      code = "data <- data[!(data$" + config.excluded_col + " %in% TRUE), ]\n" + code;
    }
    window.opncaCode.set(codeOutput, code);
  }

  form.addEventListener("input", function (event) {
    renderCode();
    // Any real opnca_fim() argument changing invalidates every cached
    // profile result (they were fit under the old settings). The profile
    // selector's own control and the mode select are the two exceptions:
    // neither changes what a given profile's fit would produce.
    var fromProfileSelector = selectorContainer.contains(event.target);
    var fromModeSelect = event.target === modeSelect;
    if (!fromProfileSelector && !fromModeSelect) {
      invalidateProfileCache();
    }
  });
  renderCode();

  codeCopyButton.addEventListener("click", async function () {
    try {
      await navigator.clipboard.writeText(codeOutput.textContent);
      window.opncaSetStatus("Copied to clipboard.");
    } catch (err) {
      window.opncaSetStatus("Could not copy to clipboard: " + err.message, true);
    }
  });

  // Every results section is a collapsed-by-default <details>, via the
  // shared table-render.js helper (also used by Morphometry) - a FIM
  // cohort-mode run alone can produce seven sections at once, and
  // collapsing them keeps the page scannable without hiding anything.
  var appendSection = window.opncaTableRender.renderSection;
  var appendTableSection = window.opncaTableRender.renderTableSection;

  function renderNamedValues(container, obj, emptyMessage) {
    var rows = obj ? Object.keys(obj).map(function (key) { return { parameter: key, value: obj[key] }; }) : [];
    var wrapper = document.createElement("div");
    wrapper.className = "table-scroll";
    container.appendChild(wrapper);
    window.opncaTableRender.render(wrapper, rows, { emptyMessage: emptyMessage });
  }

  function appendCodeSection(container, title, text) {
    if (!text) {
      return;
    }
    appendSection(container, title, function (body) {
      var pre = document.createElement("pre");
      pre.textContent = text;
      body.appendChild(pre);
    });
  }

  function appendNote(container, text) {
    var note = document.createElement("p");
    note.className = "muted fieldset-note";
    note.textContent = text;
    container.appendChild(note);
  }

  function renderCohortChart(result) {
    var rows = result.candidate_support || [];
    if (rows.length === 0) {
      chartDiv.innerHTML = "";
      return;
    }
    var top = rows.slice(0, 10);
    Plotly.newPlot(
      chartDiv,
      [
        { x: top.map(function (r) { return r.structure; }), y: top.map(function (r) { return r.coverage; }), type: "bar", name: "Coverage" },
        {
          x: top.map(function (r) { return r.structure; }), y: top.map(function (r) { return r.mean_delta_gic; }),
          type: "scatter", mode: "lines+markers", name: "Mean delta-GIC", yaxis: "y2",
          line: { color: "#c0392b" }, marker: { color: "#c0392b" }
        }
      ],
      {
        xaxis: { title: "Candidate structure" },
        yaxis: { title: "Coverage", range: [0, 1] },
        yaxis2: { title: "Mean delta-GIC", overlaying: "y", side: "right" },
        margin: { t: 20, b: 130 },
        legend: { orientation: "h", y: 1.15 }
      },
      { responsive: true }
    );
  }

  function renderProfileChart(result) {
    var observed = result.observed || [];
    var fitted = result.fitted_curve || [];
    Plotly.newPlot(
      chartDiv,
      [
        {
          x: observed.map(function (r) { return r.time; }),
          y: observed.map(function (r) { return r.concentration; }),
          mode: "markers", name: "Observed", marker: { size: 9 }
        },
        {
          x: fitted.map(function (r) { return r.time; }),
          y: fitted.map(function (r) { return r.concentration; }),
          mode: "lines", name: "Fitted (" + (result.recommended_structure || "recommended") + ")"
        }
      ],
      { xaxis: { title: "Time" }, yaxis: { title: "Concentration" }, margin: { t: 20 } },
      { responsive: true }
    );
  }

  function renderFimResult(result) {
    tablesDiv.innerHTML = "";
    chartDiv.innerHTML = "";

    if (result.mode === "cohort") {
      renderCohortChart(result);
      appendTableSection(tablesDiv, "Candidate support", result.candidate_support, "No candidates.");
      appendSection(tablesDiv, "Cohort parameters", function (body) {
        appendNote(body, "Typical values and IIV recommendations for the recommended cohort structure: " + result.recommended_structure);
        var wrapper = document.createElement("div");
        wrapper.className = "table-scroll";
        body.appendChild(wrapper);
        window.opncaTableRender.render(wrapper, result.cohort_parameters, { emptyMessage: "No parameters." });
      });
      appendTableSection(tablesDiv, "Subject winners", result.subject_winners, "No subjects.");
      if (result.initial_estimates) {
        appendCodeSection(tablesDiv, "NONMEM", result.initial_estimates.nonmem);
        appendCodeSection(tablesDiv, "Monolix", result.initial_estimates.monolix);
        appendCodeSection(tablesDiv, "Pumas", result.initial_estimates.pumas);
        appendCodeSection(tablesDiv, "nlmixr2", result.initial_estimates.nlmixr2);
      }
    } else if (result.mode === "profile") {
      renderProfileChart(result);
      appendTableSection(tablesDiv, "Ranked candidates", result.ranked_candidates, "No candidates.");
      appendTableSection(tablesDiv, "Parameter estimates", result.parameter_estimates, "No parameters.");
    } else {
      appendSection(tablesDiv, "NCA anchors", function (body) {
        renderNamedValues(body, result.nca_anchors, "No anchors.");
      });
      appendTableSection(tablesDiv, "Refined parameters", result.refined_parameters, "No parameters.");
      appendCodeSection(tablesDiv, "NONMEM", result.nonmem_theta_block);
      appendCodeSection(tablesDiv, "Monolix", result.monolix_block);
      appendCodeSection(tablesDiv, "Pumas", result.pumas_block);
      appendCodeSection(tablesDiv, "nlmixr2", result.nlmixr2_block);
    }

    if (tablesDiv.children.length === 0 && !chartDiv.hasChildNodes()) {
      tablesDiv.innerHTML = '<p class="muted">No results to show.</p>';
    }
  }

  async function runFimAnalysis(busyTarget) {
    var config = buildConfig();
    var submitButton = form.querySelector('button[type="submit"]');
    var busyButton = busyTarget || submitButton;
    try {
      window.opncaSetBusy(busyButton, true);
      window.opncaSetStatus("Running FIM analysis...");
      var result = await window.opncaApi.postJson("/api/v1/analysis/fim", config);
      renderFimResult(result);
      if (result.mode === "profile" && result.profile_id) {
        profileResultCache[result.profile_id] = result;
      }
      hasRunOnce = true;
      window.opncaSetStatus("FIM analysis complete.");
    } catch (err) {
      window.opncaSetStatus("FIM analysis failed: " + err.message, true);
    } finally {
      window.opncaSetBusy(busyButton, false);
    }
  }

  form.addEventListener("submit", function (event) {
    event.preventDefault();
    runFimAnalysis();
  });
})();
