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
  // Conditional sigma fields, field-level validation and the error summary (form-kit.js).
  // Initialised first so its state is current when this view's own handlers run.
  window.opncaForm.init(form);
  var modeSelect = document.getElementById("fim-mode-select");
  var selectorContainer = document.getElementById("fim-profile-selector");
  var chartDiv = document.getElementById("fim-chart");
  var tablesDiv = document.getElementById("fim-tables");
  var codeOutput = document.getElementById("fim-code-output");
  var codeCopyButton = document.getElementById("fim-code-copy");

  var profileSelector = null;
  var hasRunOnce = false;
  var TOP_K = 10;
  var lastResult = null;
  var ranSig = null;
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

  // Why a profile's badge shows "!": mirrors the thresholds in
  // opnca-ml's fim_analysis (condition number and relative standard error).
  var IDENTIFIABILITY_NOTE = {
    WeaklyIdentified: "Weakly identified: the information matrix is ill-conditioned (condition number above 1e4) or a parameter's relative standard error exceeds 50%.",
    Overparameterized: "Overparameterized: the information matrix is very ill-conditioned (condition number above 1e7) or a parameter's relative standard error exceeds 100%.",
    RankDeficient: "Rank deficient: the information matrix is singular, so some parameters cannot be estimated separately from this profile's sampling."
  };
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
        profileSelector = window.opncaSubjectStrip.mount(selectorContainer, {
          ids: ids,
          includeAll: false,
          label: "Subjects",
          // A warning badge where the top-ranked structure is not well identified,
          // once that subject has been fitted.
          badge: function (id) {
            var cached = profileResultCache[id];
            var top = cached && cached.ranked_candidates && cached.ranked_candidates[0];
            if (top && top.identifiability_status && top.identifiability_status !== "WellIdentified") {
              var status = top.identifiability_status;
              return {
                text: "!", tone: "warn",
                label: "top structure is " + String(status).replace(/([a-z])([A-Z])/g, "$1 $2").toLowerCase(),
                title: (IDENTIFIABILITY_NOTE[status] || "The best-ranked structure is not well identified for this profile.") +
                  " Its parameter estimates are uncertain; treat the ranking with caution."
              };
            }
            return null;
          },
          // Cycling through profiles re-runs the analysis for whichever one
          // is newly selected, once the user has already run it at least
          // once - unless that profile's result (under the current
          // settings) is already cached, in which case it's rendered
          // instantly with no network call. The very first selection
          // (right after the list is populated) must not auto-run -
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
    document.getElementById("fim-badge-legend").hidden = !isProfileMode;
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
    if (window.opncaSchemaSig !== ranSig) {
      resetResults();
    } else if (lastResult) {
      // Same dataset, different exclusions: keep what is on screen but say so.
      staleBanner.hidden = false;
      staleBanner.textContent = "Exclusions changed after this run. Run FIM again to update it.";
    }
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
      // A sigma that does not belong to the chosen error model is disabled in the form, so it
      // is absent from FormData; it keeps its default rather than becoming 0.
      var raw = formData.get(key);
      config[key] = raw === null ? DEFAULTS[key] : Number(raw);
    });
    config.export_ie = formData.get("export_ie") === "on";
    if (config.mode === "profile") {
      // Fitted curves and parameters for the ten best candidates, so Compare models can overlay them.
      config.top_k = TOP_K;
      if (profileSelector) {
        var selectedProfile = profileSelector.getSelected();
        if (selectedProfile) {
          config.profile_id = selectedProfile;
        }
      }
    }
    return config;
  }

  function renderCode() {
    var config = buildConfig();
    var R = window.opncaRCode;
    R.setCode(codeOutput, config.excluded_col, function (exclusionCode) {
      var args = [
        { name: "id", value: config.id, raw: R.quote(config.id) },
        { name: "time", value: config.time, raw: R.quote(config.time) },
        { name: "concentration", value: config.concentration, raw: R.quote(config.concentration) },
        { name: "dose", value: config.dose, raw: R.quote(config.dose) },
        { name: "route", value: config.route, raw: R.quote(config.route) },
        { name: "infusion_duration", value: config.infusion_duration, raw: R.quote(config.infusion_duration) },
        { name: "lloq", value: config.lloq, raw: R.quote(config.lloq) },
        // exclusionCode is null while nothing is excluded: leave the argument out
        { name: "excluded", value: exclusionCode === null ? null : config.excluded_col, raw: R.quote(config.excluded_col) },
        { name: "profile_id", value: config.mode === "cohort" ? null : config.profile_id, raw: R.quote(config.profile_id) },
        { name: "mode", value: config.mode, default: "cohort", raw: R.quote(config.mode) },
        { name: "error_model", value: config.error_model, default: DEFAULTS.error_model, raw: R.quote(config.error_model) },
        { name: "sigma", value: config.sigma, default: DEFAULTS.sigma, raw: String(config.sigma) },
        { name: "sigma_add", value: config.sigma_add, default: DEFAULTS.sigma_add, raw: String(config.sigma_add) },
        { name: "sigma_prop", value: config.sigma_prop, default: DEFAULTS.sigma_prop, raw: String(config.sigma_prop) },
        { name: "target_model", value: config.target_model, raw: R.quote(config.target_model) },
        { name: "top_k", value: config.top_k, default: 0, raw: config.top_k + "L" },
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
      var source = R.dataName();
      var prelude = R.loadLines();
      if (exclusionCode) { prelude.push("", exclusionCode); }
      return prelude.join("\n") + "\n\n" + R.render("fim_fit", "opnca_fim", source, args);
    });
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

  var R = window.opncaTableRender;
  var theme = window.opncaPlotTheme;
  var emptyCard = document.getElementById("fim-empty");
  var resultDiv = document.getElementById("fim-result");
  var summaryDiv = document.getElementById("fim-summary");
  var chartCard = document.getElementById("fim-chart-card");
  var runButton = document.getElementById("fim-run");
  var chartNote = document.getElementById("fim-chart-note");
  var modeHelp = document.getElementById("fim-mode-help");
  var staleBanner = document.getElementById("fim-stale");
  var exclusionNote = window.opncaExclusionNote.mount(document.getElementById("fim-exclusions"), {
    view: "fim",
    column: function () { return form.elements.excluded_col ? form.elements.excluded_col.value : ""; }
  });
  form.addEventListener("input", function () { exclusionNote.refresh(); });
  exclusionNote.refresh();
  var MODE_HELP = {
    cohort: "Fits every candidate structure to every subject, then recommends one structure for the whole study and says which parameters need between-subject variability.",
    profile: "Ranks the candidate structures for the single subject chosen below. Useful for looking at one odd profile.",
    initial_estimates: "Skips the structure search: takes the non-compartmental results as anchors and refines them into starting values."
  };
  function updateModeHelp() {
    modeHelp.textContent = MODE_HELP[modeSelect.value] || "";
  }
  modeSelect.addEventListener("change", updateModeHelp);
  updateModeHelp();

  // A different dataset makes the last result meaningless: go back to the empty state.
  function resetResults() {
    lastResult = null;
    window.opncaPublishAdvanced("fim", null);
    resultDiv.hidden = true;
    emptyCard.hidden = false;
  }

  function tableTab(rows, empty) {
    return function (body) {
      var wrapper = document.createElement("div");
      wrapper.className = "table-scroll";
      body.appendChild(wrapper);
      R.render(wrapper, rows, { emptyMessage: empty, maxRows: 200 });
    };
  }

  function namedValues(obj) {
    return obj ? Object.keys(obj).map(function (key) { return { parameter: key, value: obj[key] }; }) : [];
  }

  function noteCard(text) {
    var p = document.createElement("p");
    p.className = "muted small";
    p.textContent = text;
    return p;
  }

  function codeBlocks(result) {
    var ie = result.initial_estimates || {};
    return [
      { label: "NONMEM", text: ie.nonmem || result.nonmem_theta_block },
      { label: "Monolix", text: ie.monolix || result.monolix_block },
      { label: "Pumas", text: ie.pumas || result.pumas_block },
      { label: "nlmixr2", text: ie.nlmixr2 || result.nlmixr2_block }
    ];
  }

  function initialEstimatesTab(result) {
    var blocks = codeBlocks(result);
    return {
      label: "Initial estimates",
      build: function (body) {
        if (!blocks.some(function (b) { return b.text; })) {
          body.appendChild(noteCard("Initial-estimate blocks were not requested. Tick \u201cExport NONMEM/Monolix/Pumas/nlmixr2 blocks\u201d under Initial estimates and run again."));
          return;
        }
        body.appendChild(noteCard("Starting values for a population model in the tool of your choice. Copy the block and paste it into your control file or script."));
        R.codeTabs(body, blocks, { label: "Target software" });
      }
    };
  }

  function renderCohortChart(result) {
    var rows = result.candidate_support || [];
    chartCard.hidden = rows.length === 0;
    chartNote.textContent = "";
    if (rows.length === 0) {
      return;
    }
    var c = theme.colors();
    var top = rows.slice(0, 8);
    var names = top.map(function (r) { return r.structure; });
    theme.draw(chartDiv, [
      { x: names, y: top.map(function (r) { return r.coverage; }), type: "bar", name: "Coverage", marker: { color: c.accent } },
      {
        x: names, y: top.map(function (r) { return r.mean_delta_gic; }),
        type: "scatter", mode: "lines+markers", name: "Mean delta-GIC", yaxis: "y2",
        line: { color: c.danger }, marker: { color: c.danger }
      }
    ], theme.layout({
      xaxis: { title: "Candidate structure" },
      yaxis: { title: "Coverage", range: [0, 1.05] },
      yaxis2: { title: "Mean delta-GIC", overlaying: "y", side: "right", showgrid: false },
      margin: { t: 50, r: 70, b: 170, l: 64 },
      legend: { orientation: "h", x: 0, y: 1.14 }
    }), { figure: "fim-cohort" });
  }

  // Fitted curve and parameters of a structure other than the winner: from the
  // top-k the engine returned with the result, else fitted on demand.
  function extraCurve(result, structure) {
    var rows = (result.fitted_curves || []).filter(function (r) { return r.structure === structure; });
    if (rows.length) { return rows; }
    return result._extra && result._extra[structure] ? result._extra[structure].curve : null;
  }

  function extraParameters(result, structure) {
    if (structure === result.recommended_structure) { return result.parameter_estimates || []; }
    var rows = (result.candidate_parameters || []).filter(function (r) { return r.structure === structure; });
    if (rows.length) { return rows; }
    return result._extra && result._extra[structure] ? result._extra[structure].parameters : null;
  }

  var fetching = {};
  // Fit one named structure (exact selection, opnca#49) for the subject on screen.
  async function fetchCandidate(result, structure) {
    var key = (result.profile_id || "") + "|" + structure;
    if (fetching[key] || extraCurve(result, structure) || structure === result.recommended_structure) { return; }
    fetching[key] = true;
    try {
      window.opncaSetStatus("Fitting " + structure + "...");
      var config = buildConfig();
      config.target_model = structure;
      config.top_k = 0;
      var one = await window.opncaApi.postJson("/api/v1/analysis/fim", config);
      result._extra = result._extra || {};
      result._extra[structure] = {
        curve: (one.fitted_curve || []).map(function (r) { return { structure: structure, time: r.time, concentration: r.concentration }; }),
        parameters: one.parameter_estimates || []
      };
      window.opncaSetStatus("Fitted " + structure + ".");
    } catch (err) {
      window.opncaSetStatus("Could not fit " + structure + ": " + err.message, true);
    } finally {
      delete fetching[key];
    }
  }

  var lastProfileChart = null;
  var logScale = theme.logToggle(chartDiv, function () {
    if (lastProfileChart) { renderProfileChart(lastProfileChart.result, lastProfileChart.picked); }
  });

  function renderProfileChart(result, picked) {
    lastProfileChart = { result: result, picked: picked };
    chartCard.hidden = false;
    var c = theme.colors();
    var observed = result.observed || [];
    var fitted = result.fitted_curve || [];
    var traces = [
      { x: fitted.map(function (r) { return r.time; }), y: fitted.map(function (r) { return r.concentration; }),
        mode: "lines", name: "Fitted (" + (result.recommended_structure || "recommended") + ")", line: { color: c.accent, width: 2.5 } }
    ];
    var overlaid = 0;
    (picked || []).forEach(function (structure, i) {
      if (structure === result.recommended_structure) { return; }
      var mine = extraCurve(result, structure);
      if (mine && mine.length) {
        overlaid += 1;
        traces.push({
          x: mine.map(function (r) { return r.time; }), y: mine.map(function (r) { return r.concentration; }),
          mode: "lines", name: structure, line: { color: theme.palette[(i + 1) % theme.palette.length], width: 2, dash: "dot" }
        });
      }
    });
    traces.push({ x: observed.map(function (r) { return r.time; }), y: observed.map(function (r) { return r.concentration; }),
      mode: "markers", name: "Observed", marker: { color: c.fg, size: 8 } });
    var predose = result.omitted_predose_observations || [];
    if (predose.length) {
      traces.push({ x: predose.map(function (r) { return r.time; }), y: predose.map(function (r) { return r.concentration; }),
        mode: "markers", name: "Predose (omitted from the fit)",
        marker: { symbol: "diamond-open", color: c.muted, size: 9, line: { width: 2, color: c.muted } } });
    }
    var dropped = result.excluded_observations || [];
    if (dropped.length) {
      traces.push({ x: dropped.map(function (r) { return r.time; }), y: dropped.map(function (r) { return r.concentration; }),
        mode: "markers", name: "Excluded (not fitted)",
        marker: { symbol: "x-thin", color: c.muted, size: 9, line: { width: 2, color: c.muted } } });
    }
    theme.draw(chartDiv, traces, theme.layout({
      xaxis: { title: "Time" }, yaxis: logScale.axis(),
      legend: { orientation: "h", y: -0.3 }, margin: { t: 24, r: 16, b: 90, l: 64 }
    }), { figure: "fim-profile" });
    var top = (result.ranked_candidates || [])[0];
    chartNote.textContent = "The solid line is the engine's top structure" +
      (result.recommended_structure ? " (" + result.recommended_structure + ")" : "") +
      (overlaid ? "; dotted lines are the models you marked in Compare models." : ". Mark models in Compare models to overlay their fitted curves.") +
      (top && top.identifiability_status && top.identifiability_status !== "WellIdentified"
        ? " Note: the top structure is flagged " + String(top.identifiability_status).replace(/([a-z])([A-Z])/g, "$1 $2").toLowerCase() + "." : "");
  }

  function summaryStats(result) {
    summaryDiv.innerHTML = "";
    var card = document.createElement("div");
    card.className = "card";
    var pairs;
    if (result.mode === "cohort") {
      var winners = result.subject_winners || [];
      pairs = [
        { label: "Recommended structure", value: String(result.recommended_structure || "none") },
        { label: "Subjects", value: String(winners.length) },
        { label: "Candidates compared", value: String((result.candidate_support || []).length) }
      ];
    } else if (result.mode === "profile") {
      pairs = [
        { label: "Subject", value: String(result.profile_id || "") },
        { label: "Best structure", value: String(result.recommended_structure || "none") },
        { label: "Candidates ranked", value: String((result.ranked_candidates || []).length) }
      ];
    } else {
      pairs = [
        { label: "Anchors", value: String(Object.keys(result.nca_anchors || {}).length) },
        { label: "Refined parameters", value: String((result.refined_parameters || []).length) }
      ];
    }
    R.stats(card, pairs);
    var accounting = [].concat(result.observation_accounting || []);
    if (accounting.length) {
      var total = function (key) {
        return accounting.reduce(function (sum, row) { return sum + (Number(row[key]) || 0); }, 0);
      };
      var skipped = accounting.filter(function (row) { return row.status === "skipped"; });
      var left = [];
      if (total("excluded")) { left.push(total("excluded") + " excluded"); }
      if (total("predose")) { left.push(total("predose") + " predose (omitted: the model starts at the dose)"); }
      if (total("missing")) { left.push(total("missing") + " missing"); }
      var note = document.createElement("p");
      note.className = "muted small";
      note.textContent = "Rows left out of the fit: " + (left.length ? left.join(", ") : "none") +
        (total("blq") ? "; " + total("blq") + " BLQ kept as censored observations" : "") + ".";
      card.appendChild(note);
      if (skipped.length) {
        var list = document.createElement("p");
        list.className = "muted small";
        list.textContent = "Skipped (not in the fit or any cohort count): " + skipped.map(function (row) {
          return row.profile_id + " (" + String(row.reason).split(":")[0].toLowerCase().replace("_", " ") + ")";
        }).join(", ") + ".";
        list.title = skipped.map(function (row) { return row.profile_id + ": " + row.reason; }).join("\n");
        card.appendChild(list);
      }
    }
    if (result.mode === "cohort") {
      var hint = document.createElement("p");
      hint.className = "muted small";
      hint.appendChild(document.createTextNode("Want to see one subject's fit? "));
      var go = document.createElement("button");
      go.type = "button";
      go.className = "ghost small-button";
      go.textContent = "Switch to profile mode";
      go.addEventListener("click", function () {
        modeSelect.value = "profile";
        modeSelect.dispatchEvent(new Event("change", { bubbles: true }));
        modeSelect.scrollIntoView({ block: "center" });
        modeSelect.focus();
      });
      hint.appendChild(go);
      card.appendChild(hint);
    }
    summaryDiv.appendChild(card);
  }

  function publishTables(result) {
    var tables;
    if (result.mode === "cohort") {
      tables = [{ name: "Candidate support", rows: result.candidate_support }, { name: "Cohort parameters", rows: result.cohort_parameters },
        { name: "Subject winners", rows: result.subject_winners }];
    } else if (result.mode === "profile") {
      tables = [{ name: "Ranked candidates", rows: result.ranked_candidates }, { name: "Parameter estimates", rows: result.parameter_estimates }];
    } else {
      tables = [{ name: "NCA anchors", rows: namedValues(result.nca_anchors) }, { name: "Refined parameters", rows: result.refined_parameters }];
    }
    window.opncaPublishAdvanced("fim", { label: "FIM (" + result.mode.replace("_", " ") + (result.profile_id ? ", " + result.profile_id : "") + ")", tables: tables });
  }

  function renderFimResult(result) {
    lastResult = result;
    publishTables(result);
    ranSig = window.opncaSchemaSig;
    staleBanner.hidden = true;
    tablesDiv.innerHTML = "";
    // purge, not just emptying the div: Plotly.react would otherwise believe the old figure is still drawn.
    if (window.Plotly && chartDiv.data) { window.Plotly.purge(chartDiv); }
    chartDiv.innerHTML = "";
    emptyCard.hidden = true;
    resultDiv.hidden = false;
    summaryStats(result);
    var items;
    if (result.mode === "cohort") {
      items = [
        { label: "Candidate support", count: (result.candidate_support || []).length, build: tableTab(result.candidate_support, "No candidates.") },
        {
          label: "Cohort parameters", count: (result.cohort_parameters || []).length,
          build: function (body) {
            body.appendChild(noteCard("Typical values and between-subject-variability recommendations for the recommended structure: " + result.recommended_structure));
            tableTab(result.cohort_parameters, "No parameters.")(body);
          }
        },
        {
          label: "Subject winners", count: (result.subject_winners || []).length,
          build: function (body) {
            var winners = result.subject_winners || [];
            if (winners.length) {
              var counts = {};
              winners.forEach(function (w) { counts[w.recommended_model] = (counts[w.recommended_model] || 0) + 1; });
              var names = Object.keys(counts).sort(function (a, b) { return counts[b] - counts[a]; });
              var host = document.createElement("div");
              host.className = "rs-chart fim-mini-chart";
              body.appendChild(host);
              var c = theme.colors();
              theme.draw(host, [{
                type: "bar", orientation: "h", y: names, x: names.map(function (n) { return counts[n]; }),
                marker: { color: c.accent }, hovertemplate: "%{y}<br>%{x} subject(s)<extra></extra>"
              }], theme.layout({
                title: { text: "Subjects whose best structure is...", font: { size: 13 } },
                xaxis: { title: "Subjects", dtick: 1 }, yaxis: { title: { text: "" }, autorange: "reversed", automargin: true },
                margin: { t: 40, r: 16, b: 50, l: 16 }, showlegend: false, height: Math.max(200, 60 + names.length * 38)
              }), { figure: "fim-winners" });
            }
            tableTab(result.subject_winners, "No subjects.")(body);
          }
        }
      ];
      renderCohortChart(result);
    } else if (result.mode === "profile") {
      items = [
        {
          label: "Compare models", count: (result.ranked_candidates || []).length,
          build: function (body) {
            var compare = window.opncaFimCompare.build(body, result, {
              parametersFor: function (structure) { return extraParameters(result, structure); },
              onSelectionChange: async function (picked) {
                renderProfileChart(result, picked);
                // Models beyond the top k are fitted when they are first marked.
                for (var i = 0; i < picked.length; i++) {
                  if (!extraCurve(result, picked[i]) && picked[i] !== result.recommended_structure) {
                    await fetchCandidate(result, picked[i]);
                    compare.redraw();
                    renderProfileChart(result, compare.getSelected());
                  }
                }
              }
            });
          }
        },
        { label: "All candidates", build: tableTab(result.ranked_candidates, "No candidates.") },
        { label: "Parameter estimates", count: (result.parameter_estimates || []).length, build: tableTab(result.parameter_estimates, "No parameters.") }
      ];
      renderProfileChart(result, []);
    } else {
      chartCard.hidden = true;
      items = [
        { label: "NCA anchors", build: tableTab(namedValues(result.nca_anchors), "No anchors.") },
        { label: "Refined parameters", count: (result.refined_parameters || []).length, build: tableTab(result.refined_parameters, "No parameters.") }
      ];
    }
    items.push(initialEstimatesTab(result));
    R.tabs(tablesDiv, items, { label: "FIM results" });
  }

  async function runFimAnalysis(busyTarget) {
    // Nothing is sent, and nothing typed is changed, while a setting is not valid.
    if (!window.opncaForm.validate(form)) {
      window.opncaSetStatus("Fix the highlighted settings, then run again.", true);
      return;
    }
    var config = buildConfig();
    var busyButton = busyTarget || runButton;
    try {
      window.opncaSetBusy(busyButton, true);
      window.opncaSetStatus("Running FIM analysis...");
      var result = await window.opncaJobs.run("fim", config, "Running FIM analysis");
      renderFimResult(result);
      if (result.mode === "profile" && result.profile_id) {
        profileResultCache[result.profile_id] = result;
        if (profileSelector) { profileSelector.refreshBadges(); }
      }
      hasRunOnce = true;
      window.opncaSetStatus("FIM analysis complete.");
    } catch (err) {
      if (err.cancelled) {
        window.opncaSetStatus("FIM analysis cancelled.");
      } else {
        window.opncaSetStatus("FIM analysis failed: " + err.message, true);
      }
    } finally {
      window.opncaSetBusy(busyButton, false);
    }
  }

  document.addEventListener("opnca:theme", function () {
    if (!resultDiv.hidden && chartDiv.data && !document.getElementById("panel-fim").hidden) {
      // Redraw with the new colours by re-rendering the last result.
      if (lastResult) { renderFimResult(lastResult); }
    }
  });

  form.addEventListener("submit", function (event) {
    event.preventDefault();
    runFimAnalysis();
  });
})();
