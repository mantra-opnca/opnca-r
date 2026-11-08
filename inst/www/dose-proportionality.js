// Dose proportionality (opnca-r#31): one call to POST
// /api/v1/analysis/dose-proportionality, which runs
// opnca_dose_proportionality() once on the loaded table (one row per subject
// and dose, with an exposure value). Every inferential value shown here comes
// from that result; this file only formats it and positions marks (the
// fitted line is drawn from the returned intercept and slope, never refitted).
(function () {
  var form = document.getElementById("dp-form");
  var runButton = document.getElementById("dp-run");
  var codeOutput = document.getElementById("dp-code-output");
  var codeCopyButton = document.getElementById("dp-code-copy");
  var emptyCard = document.getElementById("dp-empty");
  var resultDiv = document.getElementById("dp-result");
  var staleBanner = document.getElementById("dp-stale");
  var decisionsDiv = document.getElementById("dp-decisions");
  var cardsDiv = document.getElementById("dp-cards");
  var tablesDiv = document.getElementById("dp-tables");
  var charts = {
    power: document.getElementById("dp-chart-power"),
    normalized: document.getElementById("dp-chart-normalized"),
    elasticity: document.getElementById("dp-chart-elasticity")
  };
  var theme = window.opncaPlotTheme;
  var R = window.opncaRCode;

  // opnca_dose_proportionality()'s own defaults (checked against formals()
  // in tests/testthat/test-app-dose-proportionality.R).
  var DEFAULTS = {
    lower_limit: 0.8, upper_limit: 1.25, alpha: 0.05, liberal_lower_limit: 0.5, liberal_upper_limit: 2,
    curvature_tolerance: 0.08, lack_of_fit_alpha: 0.05
  };
  var COLUMN_DEFAULTS = { subject: "SUBJECT_ID", dose: "DOSE", metric_value: "METRIC_VALUE" };
  // Other names the columns commonly carry, tried in order after the defaults.
  var COLUMN_GUESSES = {
    subject: ["SUBJECT_ID", "USUBJID", "SUBJECT", "ID", "SUBJID"],
    dose: ["DOSE", "AMT", "EXDOSE"],
    metric_value: ["METRIC_VALUE", "AUCLAST", "AUC", "AUCINF", "CMAX", "VALUE"]
  };

  // The form's field for the exposure column is "exposure"; the argument it
  // sets is metric_value (a field named metric_* would read as a metric
  // checkbox to the Analyze view's tooling).
  var FIELD = { subject: "subject", dose: "dose", metric_value: "exposure" };

  var last = null;
  var ranVersion = null;
  var ranSig = null;
  var ranConfig = null;

  function el(tag, className, text) {
    var node = document.createElement(tag);
    if (className) { node.className = className; }
    if (text !== undefined) { node.textContent = text; }
    return node;
  }

  function isNum(x) { return typeof x === "number" && isFinite(x); }
  function fmt(x, digits) { return isNum(x) ? Number(x.toPrecision(digits || 4)).toString() : "not available"; }
  function pct(x) { return isNum(x) ? (x * 100).toFixed(1) + "%" : "not available"; }

  // Column pickers follow the loaded data; a recognised name is preselected, unless the
  // launcher turned guessing off (opnca_serve(guess_roles = FALSE), opnca-r#57): then each
  // starts on "choose a column..." and has to be chosen before the analysis can run.
  function fillColumns() {
    var columns = (window.opncaColumns || []).filter(function (c) { return !/^OPNCA_/.test(c); });
    var guessing = !(window.opncaConfig && window.opncaConfig.guess_roles === false);
    ["subject", "dose", "metric_value"].forEach(function (role) {
      var select = form.elements[FIELD[role]];
      var keep = select.value;
      select.innerHTML = "";
      select.required = !guessing;
      if (!guessing) {
        var choose = el("option", null, "(choose the column)");
        choose.value = "";
        select.appendChild(choose);
      }
      columns.forEach(function (c) {
        var option = el("option", null, c);
        option.value = c;
        select.appendChild(option);
      });
      var upper = columns.map(function (c) { return c.toUpperCase(); });
      var pick = columns.indexOf(keep) !== -1 ? keep : "";
      if (!pick && guessing) {
        COLUMN_GUESSES[role].some(function (name) {
          var at = upper.indexOf(name);
          if (at !== -1) { pick = columns[at]; }
          return at !== -1;
        });
      }
      select.value = pick || (guessing ? columns[0] : "") || "";
    });
  }

  // The relationships between the limits and alpha, stated at the fields and checked together.
  function num(name) {
    var raw = String(form.elements[name].value).trim();
    return raw === "" ? NaN : Number(raw);
  }

  function updateRelations() {
    var lo = num("lower_limit"), hi = num("upper_limit"), alpha = num("alpha");
    var llo = num("liberal_lower_limit"), lhi = num("liberal_upper_limit");
    var level = isFinite(alpha) ? Math.round((1 - 2 * alpha) * 1000) / 10 : NaN;
    var strict = document.getElementById("dp-help-strict");
    var liberal = document.getElementById("dp-help-liberal");
    if (strict) {
      strict.textContent = isFinite(level) && isFinite(lo) && isFinite(hi)
        ? "Strict: the " + level + "% confidence interval of the exposure ratio must lie within " + lo + " to " + hi +
          " (alpha " + alpha + " gives a " + level + "% interval, as in an equivalence test). The limits are ratios, so both are above 0 and the upper is above the lower."
        : "The strict criterion needs a lower limit, an upper limit and an alpha.";
    }
    if (liberal) {
      liberal.textContent = isFinite(llo) && isFinite(lhi)
        ? "Liberal: the same interval must lie within " + llo + " to " + lhi + ". The liberal limits must enclose the strict ones, because this is the wider tolerance."
        : "The liberal criterion needs a lower and an upper limit.";
    }
  }

  // Rules that need more than one field (single-field ranges are native constraints).
  function extraRules() {
    var f = form.elements;
    var errors = [];
    var lo = num("lower_limit"), hi = num("upper_limit"), alpha = num("alpha");
    var llo = num("liberal_lower_limit"), lhi = num("liberal_upper_limit");
    if (isFinite(lo) && lo <= 0) { errors.push({ el: f.lower_limit, message: "Limits are ratios, so the lower limit must be above 0." }); }
    if (isFinite(lo) && isFinite(hi) && lo > 0 && hi <= lo) {
      errors.push({ el: f.upper_limit, message: "The upper limit must be above the lower limit (" + lo + ")." });
    }
    if (isFinite(alpha) && (alpha <= 0 || alpha >= 0.5)) {
      errors.push({ el: f.alpha, message: "Alpha must be above 0 and below 0.5, because the interval is a (1 - 2 x alpha) confidence interval." });
    }
    if (isFinite(llo) && llo <= 0) { errors.push({ el: f.liberal_lower_limit, message: "Limits are ratios, so the liberal lower limit must be above 0." }); }
    if (isFinite(llo) && isFinite(lhi) && llo > 0 && lhi <= llo) {
      errors.push({ el: f.liberal_upper_limit, message: "The liberal upper limit must be above the liberal lower limit (" + llo + ")." });
    }
    if (isFinite(llo) && isFinite(lo) && llo > lo) {
      errors.push({ el: f.liberal_lower_limit, message: "The liberal lower limit must not be above the strict lower limit (" + lo + "): the liberal criterion is the wider one." });
    }
    if (isFinite(lhi) && isFinite(hi) && lhi < hi) {
      errors.push({ el: f.liberal_upper_limit, message: "The liberal upper limit must not be below the strict upper limit (" + hi + "): the liberal criterion is the wider one." });
    }
    var minDose = String(f.min_dose.value).trim(), maxDose = String(f.max_dose.value).trim();
    if (minDose !== "" && maxDose !== "" && Number(minDose) >= Number(maxDose)) {
      errors.push({ el: f.max_dose, message: "The decision maximum dose must be above the minimum (" + minDose + ")." });
    }
    return errors;
  }

  function buildConfig() {
    var formData = new FormData(form);
    var config = { subject: formData.get("subject"), dose: formData.get("dose"), metric_value: formData.get("exposure") };
    Object.keys(DEFAULTS).forEach(function (key) {
      var value = formData.get(key);
      config[key] = value === null || value === "" ? DEFAULTS[key] : Number(value);
    });
    ["min_dose", "max_dose"].forEach(function (key) {
      var value = String(formData.get(key) || "").trim();
      config[key] = value === "" ? null : Number(value);
    });
    return config;
  }

  function renderCode() {
    var config = buildConfig();
    var args = ["subject", "dose", "metric_value"].map(function (key) {
      return { name: key, value: config[key], default: COLUMN_DEFAULTS[key], raw: R.quote(config[key]) };
    });
    Object.keys(DEFAULTS).forEach(function (key) {
      args.push({ name: key, value: config[key], default: DEFAULTS[key], raw: String(config[key]) });
    });
    ["min_dose", "max_dose"].forEach(function (key) {
      args.push({ name: key, value: config[key], raw: String(config[key]) });
    });
    var text = R.loadLines().join("\n") + "\n\n" + R.render("dp_fit", "opnca_dose_proportionality", R.dataName(), args) + "\ndp_fit";
    window.opncaCode.set(codeOutput, text);
    checkStale();
  }

  function checkStale() {
    if (!last) { return; }
    var changedData = ranVersion !== null && ranVersion !== window.opncaDataVersion;
    var changedSettings = ranConfig !== JSON.stringify(buildConfig());
    staleBanner.hidden = !(changedData || changedSettings);
    staleBanner.textContent = changedData
      ? "The data, column mapping or exclusions changed after this run. Run the assessment again to update it."
      : "The settings changed after this run. Run the assessment again to update it.";
  }

  // ---- results -------------------------------------------------------------

  function decisionCard(title, criterion, bounds, passed, classification, explanation) {
    var card = el("div", "card dp-decision " + (passed ? "dp-pass" : "dp-fail"));
    card.appendChild(el("h4", null, title));
    card.appendChild(el("p", "muted small", criterion + " Bounds " + bounds + "."));
    var verdict = el("p", "dp-verdict");
    verdict.appendChild(el("span", "badge " + (passed ? "badge-ok" : "badge-warn"), passed ? "Dose proportional" : "Not dose proportional"));
    verdict.appendChild(document.createTextNode(" under this criterion"));
    card.appendChild(verdict);
    card.appendChild(el("p", "muted small", "Classification returned: " + classification + ". " + explanation));
    return card;
  }

  function renderDecisions(r) {
    decisionsDiv.innerHTML = "";
    var s = r.settings;
    var range = (s.min_dose === null || s.min_dose === undefined ? "the lowest observed dose" : fmt(s.min_dose)) + " to " +
      (s.max_dose === null || s.max_dose === undefined ? "the highest observed dose" : fmt(s.max_dose));
    decisionsDiv.appendChild(decisionCard(
      "Strict criterion",
      "Hummel et al.: the " + Math.round((1 - 2 * s.alpha) * 100) + "% confidence interval of the exposure ratio across the dose range (" + range + ") must lie within the limits.",
      fmt(s.lower_limit, 3) + " to " + fmt(s.upper_limit, 3),
      r.strict_is_dose_proportional === true, r.strict_classification,
      "A narrow, equivalence-style test: a small departure from proportionality can fail it."
    ));
    decisionsDiv.appendChild(decisionCard(
      "Liberal criterion",
      "The same confidence interval against wider limits.",
      fmt(s.liberal_lower_limit, 3) + " to " + fmt(s.liberal_upper_limit, 3),
      r.liberal_is_dose_proportional === true, r.liberal_classification,
      "A wider tolerance for exploratory use; passing it does not mean the strict criterion is met."
    ));
  }

  function statCard(title, rows, note) {
    var card = el("div", "card");
    card.appendChild(el("h4", null, title));
    window.opncaTableRender.stats(card, rows);
    if (note) { card.appendChild(el("p", "muted small", note)); }
    return card;
  }

  function unavailableNote(r, keys) {
    var reasons = keys.map(function (k) { return r.unavailable && r.unavailable[k]; }).filter(Boolean);
    return reasons.length ? reasons.filter(function (x, i) { return reasons.indexOf(x) === i; }).join(" ") : "";
  }

  function renderCards(r) {
    cardsDiv.innerHTML = "";
    cardsDiv.appendChild(statCard("Power model", [
      { label: "Slope", value: fmt(r.beta_slope) },
      { label: "SE of slope", value: fmt(r.se_beta) },
      { label: "CI of slope", value: fmt(r.ci_beta_lower) + " to " + fmt(r.ci_beta_upper) },
      { label: "p (slope = 1)", value: fmt(r.p_value_slope_one, 3) },
      { label: "R²", value: fmt(r.r_squared) },
      { label: "Residual df", value: String(r.residual_df) },
      { label: "Residual SD", value: fmt(r.sigma_residual) },
      { label: "SE method", value: String(r.se_method) }
    ], "log(exposure) = intercept + slope × log(dose), fitted to " + r.n_observations + " observations from " + r.n_subjects +
      " subjects. " + (r.n_observations > r.n_subjects
      ? "Subjects contribute more than one observation, so the observations are not independent; the SE method above states how that is handled."
      : "One observation per subject.")));
    cardsDiv.appendChild(statCard("Across the dose range", [
      { label: "Dose ratio", value: fmt(r.dose_ratio) },
      { label: "Exposure ratio (GMR)", value: fmt(r.gmr_at_dose_ratio) },
      { label: "CI of the GMR", value: fmt(r.gmr_ci_lower) + " to " + fmt(r.gmr_ci_upper) }
    ], "The ratio of dose-normalised exposure between the ends of the decision range, as the model predicts it; 1 means proportional. Both criteria compare its confidence interval with their limits."));
    var lof = r.lack_of_fit_adequate_fit;
    cardsDiv.appendChild(statCard("Model adequacy", [
      { label: "Lack of fit F", value: fmt(r.lack_of_fit_f_statistic) },
      { label: "Lack of fit p", value: fmt(r.lack_of_fit_p_value, 3) },
      { label: "Adequate fit", value: lof === true ? "yes" : lof === false ? "no" : "not available", tone: lof === false ? "warn" : null },
      { label: "Curvature F", value: fmt(r.curvature_anova_f_stat) },
      { label: "Curvature p", value: fmt(r.curvature_anova_p_value, 3) },
      { label: "Curvature onset dose", value: isNum(r.onset_dose_tier) ? fmt(r.onset_dose_tier) : "none found" }
    ], "Whether a straight line on log-log axes describes the data is a separate question from whether the slope is 1. " +
      unavailableNote(r, ["lack_of_fit_p_value", "curvature_anova_p_value", "onset_dose_tier"])));
  }

  function layout(extra) {
    return theme.layout(Object.assign({ margin: { t: 24, r: 16, b: 64, l: 72 }, showlegend: true, legend: { orientation: "h", y: -0.3 } }, extra));
  }

  function renderCharts(r) {
    var c = theme.colors();
    var obs = r.observations || [];
    var doses = obs.map(function (o) { return o.dose; });
    var dmin = Math.min.apply(null, doses);
    var dmax = Math.max.apply(null, doses);
    var grid = [];
    for (var i = 0; i <= 40; i++) { grid.push(dmin * Math.pow(dmax / dmin, i / 40)); }
    // The fitted line, evaluated from the returned alpha and beta.
    var fitted = grid.map(function (d) { return Math.exp(r.alpha_intercept + r.beta_slope * Math.log(d)); });
    // The beta = 1 reference passes through the fitted value at the geometric mean dose.
    var gm = Math.sqrt(dmin * dmax);
    var atGm = Math.exp(r.alpha_intercept + r.beta_slope * Math.log(gm));
    var reference = grid.map(function (d) { return atGm * d / gm; });
    theme.draw(charts.power, [
      { x: doses, y: obs.map(function (o) { return o.value; }), text: obs.map(function (o) { return o.subject; }), mode: "markers", type: "scatter", name: "Observed", marker: { color: c.accent, size: 7 } },
      { x: grid, y: fitted, mode: "lines", name: "Fitted power model (β = " + fmt(r.beta_slope, 3) + ")", line: { color: c.text || c.accent, width: 2 } },
      { x: grid, y: reference, mode: "lines", name: "Reference: β = 1 (not fitted)", line: { color: c.muted, width: 1.5, dash: "dash" } }
    ], layout({ xaxis: { title: "Dose", type: "log" }, yaxis: { title: "Exposure", type: "log" } }), { figure: "dose-power" });

    var cohorts = r.cohorts || [];
    theme.draw(charts.normalized, [{
      x: cohorts.map(function (k) { return k.dose; }), y: cohorts.map(function (k) { return k.mean_dose_normalized; }),
      error_y: { type: "data", array: cohorts.map(function (k) { return isNum(k.sd_dose_normalized) ? k.sd_dose_normalized : 0; }), visible: true, color: c.muted },
      mode: "lines+markers", name: "Mean dose-normalised exposure ± SD", marker: { color: c.accent, size: 8 }, line: { color: c.accent }
    }], layout({ xaxis: { title: "Dose", type: "log" }, yaxis: { title: "Exposure / dose" } }), { figure: "dose-normalized" });

    var segs = r.elasticity_segments || [];
    var tol = r.settings.curvature_tolerance;
    var labels = segs.map(function (s) { return fmt(s.dose_start) + "–" + fmt(s.dose_end); });
    theme.draw(charts.elasticity, [{
      x: labels, y: segs.map(function (s) { return s.local_beta; }), type: "bar", name: "Local β per dose interval",
      marker: { color: segs.map(function (s) { return s.is_locally_proportional ? c.accent : c.muted; }) }
    }], layout({
      xaxis: { title: "Dose interval", type: "category" }, yaxis: { title: "Local β" },
      shapes: labels.length ? [{ type: "rect", xref: "paper", x0: 0, x1: 1, y0: 1 - tol, y1: 1 + tol, fillcolor: "rgba(34,139,34,0.12)", line: { width: 0 } },
        { type: "line", xref: "paper", x0: 0, x1: 1, y0: 1, y1: 1, line: { color: c.muted, dash: "dot" } }] : []
    }), { figure: "dose-elasticity" });
  }

  function scalarRows(r) {
    var skip = { cohorts: 1, elasticity_segments: 1, observations: 1, settings: 1, unavailable: 1, kind: 1 };
    return Object.keys(r).filter(function (k) { return !skip[k]; }).map(function (k) {
      var v = r[k];
      // Logical results are shown as TRUE/FALSE, not as 1/0.
      return { quantity: k, value: v === null ? "not available" : typeof v === "boolean" ? (v ? "TRUE" : "FALSE") : v, note: (r.unavailable && r.unavailable[k]) || "" };
    });
  }

  function renderTables(r) {
    var T = window.opncaTableRender;
    var scalars = scalarRows(r);
    window.opncaPublishAdvanced("dose_proportionality", { label: "Dose proportionality", tables: [
      { name: "Model and decisions", rows: scalars }, { name: "Cohorts", rows: r.cohorts || [] },
      { name: "Elasticity segments", rows: r.elasticity_segments || [] }
    ] });
    function tab(rows, empty) {
      return function (body) {
        var wrapper = el("div", "table-scroll");
        body.appendChild(wrapper);
        T.render(wrapper, rows, { emptyMessage: empty, maxRows: 200 });
      };
    }
    tablesDiv.innerHTML = "";
    T.tabs(tablesDiv, [
      { label: "Model and decisions", count: scalars.length, build: tab(scalars, "No values.") },
      { label: "Cohorts", count: (r.cohorts || []).length, build: tab(r.cohorts || [], "No cohorts.") },
      { label: "Elasticity segments", count: (r.elasticity_segments || []).length, build: tab(r.elasticity_segments || [], "Fewer than two dose levels.") }
    ], { label: "Dose-proportionality tables", selected: 0 });
  }

  function renderAll() {
    renderDecisions(last);
    renderCards(last);
    renderCharts(last);
    renderTables(last);
  }

  // ---- events --------------------------------------------------------------

  document.addEventListener("opnca:schema", function () {
    fillColumns();
    renderCode();
    if (last && window.opncaSchemaSig !== ranSig) {
      // New data: the old result no longer describes it.
      last = null;
      window.opncaPublishAdvanced("dose_proportionality", null);
      resultDiv.hidden = true;
      emptyCard.hidden = false;
    }
  });
  document.addEventListener("opnca:dataversion", checkStale);
  document.addEventListener("opnca:theme", function () {
    if (last && !document.getElementById("panel-dose-proportionality").hidden) { renderCharts(last); }
  });
  document.addEventListener("opnca:view", function (event) {
    if (last && event.detail.view === "dose-proportionality") { renderCharts(last); }
  });
  form.addEventListener("input", renderCode);
  form.addEventListener("change", renderCode);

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
    if (!window.opncaForm.validate(form, { extra: extraRules })) {
      window.opncaSetStatus("Fix the highlighted settings, then assess again.", true);
      return;
    }
    var config = buildConfig();
    try {
      window.opncaSetBusy(runButton, true);
      window.opncaSetStatus("Assessing dose proportionality...");
      last = await window.opncaApi.postJson("/api/v1/analysis/dose-proportionality", config);
      ranVersion = window.opncaDataVersion;
      ranSig = window.opncaSchemaSig;
      ranConfig = JSON.stringify(config);
      staleBanner.hidden = true;
      emptyCard.hidden = true;
      resultDiv.hidden = false;
      renderAll();
      window.opncaSetStatus("Dose-proportionality assessment complete.");
    } catch (err) {
      window.opncaSetStatus("Dose-proportionality assessment failed: " + err.message, true);
    } finally {
      window.opncaSetBusy(runButton, false);
    }
  });

  window.opncaForm.init(form);
  form.addEventListener("input", updateRelations);
  updateRelations();
  fillColumns();
  renderCode();
})();
