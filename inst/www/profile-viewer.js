// Profile viewer: one subject at a time (or all overlaid), with the terminal
// phase the engine will use under the current rules drawn on top - the points
// in the fit, the regression line, and the numbers behind half-life. Users do
// not pick points: opnca has no such contract. They change the *rules* and the
// view re-runs the engine so the effect on every profile is visible.
(function () {
  var api = window.opncaApi;
  var theme = window.opncaPlotTheme;
  var els = {
    empty: document.getElementById("pv-empty"),
    body: document.getElementById("pv-body"),
    strip: document.getElementById("pv-strip"),
    selector: document.getElementById("pv-selector"),
    logToggle: document.getElementById("pv-log"),
    lineToggle: document.getElementById("pv-line"),
    chart: document.getElementById("pv-chart"),
    summary: document.getElementById("pv-summary"),
    counts: document.getElementById("pv-counts"),
    points: document.getElementById("pv-points"),
    candidates: document.getElementById("pv-candidates"),
    rules: document.getElementById("pv-rules"),
    reset: document.getElementById("pv-rules-reset")
  };
  var codeForm = document.getElementById("codegen-form");
  var RULE_KEYS = [
    "min_points", "adjusted_r2_tolerance", "exclude_tmax", "require_positive_lambda",
    "min_adjusted_r2", "min_half_life_span", "max_auc_extrapolated_pct", "compatibility"
  ];

  var state = {
    raw: null,          // {id: {t: [], c: []}} for sparklines and the overview
    ids: [],
    summaries: {},      // id -> compact terminal summary
    selected: null,     // null = all profiles
    log: false,
    line: true,
    detail: null,
    dirty: true,
    visible: false,
    seq: 0,
    timer: null
  };
  var selector = null;

  function isNum(x) {
    return typeof x === "number" && isFinite(x);
  }

  function fmt(x, digits) {
    if (!isNum(x)) {
      return "—";
    }
    var text = Number(x).toPrecision(digits || 4);
    return text.indexOf("e") === -1 && text.indexOf(".") !== -1 ? text.replace(/\.?0+$/, "") : text;
  }

  function el(tag, className, text) {
    var node = document.createElement(tag);
    if (className) {
      node.className = className;
    }
    if (text !== undefined) {
      node.textContent = text;
    }
    return node;
  }

  // ---- rules <-> Analyze view sync ------------------------------------

  function ruleInput(key) {
    return els.rules.querySelector('[data-rule="' + key + '"]');
  }

  function codeInput(key) {
    return codeForm.elements["terminal_" + key];
  }

  function readValue(input) {
    return input.type === "checkbox" ? input.checked : input.value;
  }

  function writeValue(input, value) {
    if (input.type === "checkbox") {
      input.checked = !!value;
    } else {
      input.value = value;
    }
  }

  var syncing = false;

  function copyRules(fromCode) {
    syncing = true;
    RULE_KEYS.forEach(function (key) {
      var mine = ruleInput(key);
      var theirs = codeInput(key);
      if (!mine || !theirs) {
        return;
      }
      if (fromCode) {
        writeValue(mine, readValue(theirs));
      } else {
        writeValue(theirs, readValue(mine));
      }
    });
    syncing = false;
  }

  function currentRules() {
    var rules = {};
    RULE_KEYS.forEach(function (key) {
      var input = ruleInput(key);
      var value = readValue(input);
      if (input.type === "checkbox" || input.tagName === "SELECT") {
        rules[key] = value;
      } else if (value !== "" && isFinite(Number(value))) {
        rules[key] = Number(value);
      } else if (key.indexOf("min_adjusted") === 0 || key.indexOf("min_half") === 0 || key.indexOf("max_auc") === 0) {
        rules[key] = "";
      }
    });
    return rules;
  }

  // ---- data -----------------------------------------------------------

  function mapping() {
    return window.opncaMapping ? window.opncaMapping() : {};
  }

  function missingRoles(m) {
    return ["id", "time", "concentration"].filter(function (role) { return !m[role]; });
  }

  function requestBody(extra) {
    var m = mapping();
    var body = {
      id: m.id, time: m.time, concentration: m.concentration, dose: m.dose, route: m.route,
      terminal: currentRules()
    };
    if (m.excluded) {
      body.excluded = m.excluded;
    }
    if (codeForm.elements.engine) {
      body.engine = codeForm.elements.engine.value;
    }
    if (codeForm.elements.blq_method) {
      body.blq_method = codeForm.elements.blq_method.value;
    }
    return Object.assign(body, extra || {});
  }

  function canFit() {
    var m = mapping();
    return !!(m.dose && m.route);
  }

  async function loadRaw() {
    var m = mapping();
    var params = new URLSearchParams({ id: m.id, time: m.time, concentration: m.concentration });
    var data = await api.getJson("/api/v1/dataset/profiles?" + params.toString());
    var raw = {};
    var ids = [];
    data.profiles.forEach(function (row) {
      if (!raw[row.id]) {
        raw[row.id] = { t: [], c: [] };
        ids.push(row.id);
      }
      raw[row.id].t.push(row.time);
      raw[row.id].c.push(row.concentration);
    });
    state.raw = raw;
    state.ids = ids;
  }

  async function loadSummaries(seq) {
    state.summaries = {};
    if (!canFit()) {
      return;
    }
    var result = await api.postJson("/api/v1/analysis/terminal", requestBody());
    if (seq !== state.seq) {
      return;
    }
    result.profiles.forEach(function (p) { state.summaries[p.profile_id] = p; });
  }

  async function loadDetail(seq) {
    state.detail = null;
    if (state.selected === null || !canFit()) {
      return;
    }
    var result = await api.postJson("/api/v1/analysis/terminal", requestBody({ profile_id: state.selected }));
    if (seq !== state.seq) {
      return;
    }
    state.detail = result.profiles[0] || null;
  }

  // ---- rendering ------------------------------------------------------

  function sparkline(series) {
    var svgNs = "http://www.w3.org/2000/svg";
    var svg = document.createElementNS(svgNs, "svg");
    svg.setAttribute("viewBox", "0 0 100 36");
    svg.setAttribute("aria-hidden", "true");
    var tMin = Math.min.apply(null, series.t);
    var tMax = Math.max.apply(null, series.t);
    var cMax = Math.max.apply(null, series.c.filter(isNum).concat([0]));
    if (!(tMax > tMin) || !(cMax > 0)) {
      return svg;
    }
    var pts = series.t.map(function (t, i) {
      var x = 3 + ((t - tMin) / (tMax - tMin)) * 94;
      var y = 33 - (Math.max(series.c[i], 0) / cMax) * 30;
      return x.toFixed(1) + "," + y.toFixed(1);
    });
    var line = document.createElementNS(svgNs, "polyline");
    line.setAttribute("points", pts.join(" "));
    svg.appendChild(line);
    return svg;
  }

  function statusBadge(summary) {
    if (!summary) {
      return el("span", "badge", "—");
    }
    if (isNum(summary.n)) {
      return el("span", "badge badge-ok", "t½ " + fmt(summary.half_life, 3));
    }
    return el("span", "badge badge-warn", "no terminal");
  }

  function renderStrip() {
    els.strip.innerHTML = "";
    var all = el("button", "pv-thumb pv-thumb-all");
    all.type = "button";
    all.setAttribute("data-id", "");
    all.setAttribute("aria-pressed", String(state.selected === null));
    all.appendChild(el("span", "pv-thumb-id", "All"));
    all.appendChild(el("span", "muted small", state.ids.length + " profiles"));
    all.addEventListener("click", function () { choose(null); });
    els.strip.appendChild(all);

    state.ids.forEach(function (id) {
      var button = el("button", "pv-thumb");
      button.type = "button";
      button.setAttribute("data-id", id);
      button.setAttribute("aria-pressed", String(state.selected === id));
      button.appendChild(el("span", "pv-thumb-id", id));
      button.appendChild(sparkline(state.raw[id]));
      var badgeHost = el("span", "pv-thumb-badge");
      badgeHost.appendChild(statusBadge(state.summaries[id]));
      button.appendChild(badgeHost);
      button.addEventListener("click", function () { choose(id); });
      els.strip.appendChild(button);
    });
  }

  function renderStripBadges() {
    Array.prototype.forEach.call(els.strip.querySelectorAll(".pv-thumb[data-id]"), function (button) {
      var id = button.getAttribute("data-id");
      var host = button.querySelector(".pv-thumb-badge");
      if (!id || !host) {
        return;
      }
      host.innerHTML = "";
      host.appendChild(statusBadge(state.summaries[id]));
    });
  }

  function markSelected() {
    Array.prototype.forEach.call(els.strip.querySelectorAll(".pv-thumb"), function (button) {
      var id = button.getAttribute("data-id");
      var on = state.selected === null ? id === "" : id === state.selected;
      button.setAttribute("aria-pressed", String(on));
      if (on && button.scrollIntoView) {
        button.scrollIntoView({ block: "nearest", inline: "nearest" });
      }
    });
  }

  function renderCounts() {
    var total = state.ids.length;
    if (!canFit()) {
      els.counts.textContent = "Map the dose and route columns on the Data view to see terminal phases.";
      return;
    }
    var withTerminal = state.ids.filter(function (id) {
      return state.summaries[id] && isNum(state.summaries[id].n);
    }).length;
    els.counts.textContent = withTerminal + " of " + total + " profiles have a terminal phase under these rules.";
  }

  function stat(dl, name, value, badge) {
    var wrap = el("div", "stat");
    wrap.appendChild(el("dt", null, name));
    var dd = el("dd");
    dd.textContent = value;
    if (badge) {
      dd.appendChild(document.createTextNode(" "));
      dd.appendChild(badge);
    }
    wrap.appendChild(dd);
    dl.appendChild(wrap);
  }

  function renderSummary() {
    els.summary.innerHTML = "";
    if (state.selected === null) {
      els.summary.appendChild(el("h3", null, "All profiles"));
      els.summary.appendChild(el("p", "muted", "Select a profile to see its terminal phase, or step through with the arrow keys."));
      return;
    }
    var d = state.detail;
    var head = el("div", "card-head");
    head.appendChild(el("h3", null, "Terminal phase · " + state.selected));
    els.summary.appendChild(head);
    if (!d) {
      els.summary.appendChild(el("p", "muted", canFit() ? "Loading…" : "Map the dose and route columns to see the terminal phase."));
      return;
    }
    if (!d.selected) {
      head.appendChild(el("span", "badge badge-warn", "No terminal phase"));
      els.summary.appendChild(el("p", null, d.reason || "No terminal phase was selected."));
      return;
    }
    var dl = el("dl", "stats stats-compact");
    stat(dl, "Half-life", fmt(d.half_life));
    stat(dl, "λz", fmt(d.lambda_z));
    stat(dl, "Adj. R²", fmt(d.selected.adjusted_r2, 5));
    stat(dl, "Points", String(d.selected.n));
    stat(dl, "Window", fmt(d.selected.start_time, 3) + "–" + fmt(d.selected.end_time, 3));
    stat(dl, "Span (t½)", fmt(d.terminal_span, 3));
    var extra = null;
    if (isNum(d.pct_auc_extrapolated) && d.pct_auc_extrapolated > 20) {
      extra = el("span", "badge badge-warn", "review");
    }
    stat(dl, "% AUC extrap.", fmt(d.pct_auc_extrapolated, 3), extra);
    els.summary.appendChild(dl);
  }

  function renderTables() {
    var d = state.detail;
    if (!d || state.selected === null) {
      els.points.innerHTML = "";
      els.candidates.innerHTML = "";
      return;
    }
    window.opncaTableRender.render(
      els.points,
      d.points.map(function (p) {
        return { time: p.time, concentration: p.concentration, eligible: p.eligible ? "yes" : "no", in_fit: p.used ? "yes" : "" };
      }),
      { emptyMessage: "No points." }
    );
    window.opncaTableRender.render(
      els.candidates,
      d.candidates.map(function (c) {
        return {
          start_time: c.start_time, n: c.n, lambda_z: c.lambda_z, half_life: c.half_life,
          adjusted_r2: c.adjusted_r2, selected: c.selected ? "✓" : "", rejected_by: c.rejected_by
        };
      }),
      { emptyMessage: "No candidate windows (fewer than three eligible points)." }
    );
  }

  function drawOverview() {
    var traces = state.ids.map(function (id, i) {
      var s = state.raw[id];
      return {
        x: s.t, y: s.c, mode: "lines+markers", type: "scatter", name: id,
        line: { color: theme.palette[i % theme.palette.length], width: 1.5 },
        marker: { size: 6 },
        hovertemplate: id + "<br>t=%{x}, C=%{y}<extra></extra>"
      };
    });
    Plotly.react(els.chart, traces, theme.layout({ yaxis: { type: state.log ? "log" : "linear" }, showlegend: state.ids.length <= 12 }), theme.config);
  }

  function drawProfile() {
    var c = theme.colors();
    var d = state.detail;
    var raw = state.raw[state.selected];
    if (!d) {
      // Detail not available (no dose/route mapping, or still loading): plot the raw points.
      Plotly.react(els.chart, [{
        x: raw.t, y: raw.c, mode: "lines+markers", type: "scatter", name: "Observed",
        line: { color: c.muted, width: 1 }, marker: { color: c.muted, size: 8 }
      }], theme.layout({ yaxis: { type: state.log ? "log" : "linear" } }), theme.config);
      return;
    }
    var pts = d.points;
    function pick(filter) {
      var rows = pts.filter(filter);
      return { x: rows.map(function (p) { return p.time; }), y: rows.map(function (p) { return p.concentration; }) };
    }
    var traces = [{
      x: pts.map(function (p) { return p.time; }), y: pts.map(function (p) { return p.concentration; }),
      mode: "lines", type: "scatter", hoverinfo: "skip", showlegend: false,
      line: { color: c.border, width: 1.5 }
    }];
    var other = pick(function (p) { return !p.used; });
    traces.push(Object.assign({
      mode: "markers", type: "scatter", name: "Observed",
      marker: { color: c.surface, line: { color: c.muted, width: 1.5 }, size: 8 },
      hovertemplate: "t=%{x}, C=%{y}<extra>Observed</extra>"
    }, other));
    var used = pick(function (p) { return p.used; });
    traces.push(Object.assign({
      mode: "markers", type: "scatter", name: "Used in terminal fit",
      marker: { color: c.accent, size: 10, line: { color: c.surface, width: 1 } },
      hovertemplate: "t=%{x}, C=%{y}<extra>Terminal fit</extra>"
    }, used));

    var annotations = [];
    if (state.line && d.selected) {
      var tEnd = Math.max.apply(null, pts.map(function (p) { return p.time; }));
      var x0 = d.selected.start_time;
      // Sampled densely: a straight line in log space is a curve on linear axes.
      var xs = [];
      for (var k = 0; k <= 60; k++) {
        xs.push(x0 + ((tEnd - x0) * k) / 60);
      }
      var ys = xs.map(function (t) { return Math.exp(d.selected.intercept + d.selected.slope * t); });
      traces.push({
        x: xs, y: ys, mode: "lines", type: "scatter", name: "Terminal regression",
        line: { color: c.accent, width: 2, dash: "dash" }, hoverinfo: "skip"
      });
      annotations.push({
        xref: "paper", yref: "paper", x: 0.99, y: 0.99, xanchor: "right", yanchor: "top", showarrow: false,
        align: "right", bgcolor: c.surface, bordercolor: c.border, borderpad: 6,
        text: "t½ " + fmt(d.half_life, 3) + " · λz " + fmt(d.lambda_z, 3) +
          "<br>adj. R² " + fmt(d.selected.adjusted_r2, 4) + " · n = " + d.selected.n
      });
    }
    Plotly.react(els.chart, traces, theme.layout({ yaxis: { type: state.log ? "log" : "linear" }, annotations: annotations }), theme.config);
  }

  function renderChart() {
    if (!state.raw) {
      return;
    }
    if (state.selected === null || !state.raw[state.selected]) {
      drawOverview();
    } else {
      drawProfile();
    }
  }

  function renderAll() {
    renderStrip();
    renderCounts();
    renderSummary();
    renderTables();
    renderChart();
  }

  // ---- control flow ---------------------------------------------------

  function setBusy(isBusy) {
    els.body.classList.toggle("pv-loading", isBusy);
  }

  async function refresh(options) {
    var opts = options || {};
    var seq = ++state.seq;
    setBusy(true);
    try {
      if (opts.reload) {
        await loadRaw();
        if (!state.inited) {
          state.inited = true;
          state.selected = state.ids[0] || null;
        }
        if (state.selected !== null && state.ids.indexOf(state.selected) === -1) {
          state.selected = null;
        }
        if (selector) {
          selector.setIds(state.ids);
          selector.setSelected(state.selected === null ? "" : state.selected);
        }
      }
      if (opts.summaries !== false) {
        await loadSummaries(seq);
      }
      await loadDetail(seq);
      if (seq !== state.seq) {
        return;
      }
      state.dirty = false;
      renderAll();
      markSelected();
    } catch (err) {
      if (seq === state.seq) {
        window.opncaSetStatus("Could not compute terminal phases: " + err.message, true);
        renderAll();
      }
    } finally {
      if (seq === state.seq) {
        setBusy(false);
      }
    }
  }

  function choose(id) {
    state.selected = id;
    if (selector) {
      selector.setSelected(id === null ? "" : id);
    }
    markSelected();
    state.detail = null;
    renderSummary();
    renderChart();
    refresh({ summaries: false });
  }

  function scheduleRefresh() {
    window.clearTimeout(state.timer);
    state.timer = window.setTimeout(function () { refresh(); }, 350);
  }

  function showOrEmpty() {
    var missing = missingRoles(mapping());
    els.empty.hidden = missing.length === 0;
    els.body.hidden = missing.length !== 0;
    return missing.length === 0;
  }

  function ensureLoaded() {
    if (!showOrEmpty()) {
      return;
    }
    if (!selector) {
      selector = window.opncaProfileSelector.mount(els.selector, {
        ids: state.ids, includeAll: true, allLabel: "All profiles",
        onChange: function (id) { choose(id); }
      });
    }
    if (state.dirty) {
      refresh({ reload: true });
    } else {
      renderChart();
    }
  }

  document.addEventListener("opnca:view", function (event) {
    state.visible = event.detail.view === "profiles";
    if (state.visible) {
      ensureLoaded();
    }
  });
  function dataChanged() {
    state.dirty = true;
    if (state.visible) {
      ensureLoaded();
    }
  }
  document.addEventListener("opnca:schema", dataChanged);
  document.addEventListener("opnca:mapping", dataChanged);
  document.addEventListener("opnca:theme", function () { if (state.visible) { renderChart(); } });
  if (window.matchMedia) {
    window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", function () {
      if (state.visible) {
        renderChart();
      }
    });
  }

  els.logToggle.addEventListener("click", function () {
    state.log = !state.log;
    els.logToggle.setAttribute("aria-pressed", String(state.log));
    renderChart();
  });
  els.lineToggle.addEventListener("click", function () {
    state.line = !state.line;
    els.lineToggle.setAttribute("aria-pressed", String(state.line));
    renderChart();
  });

  // Rules: local edits copy to the Analyze form (so its generated code stays
  // in step) and re-run; edits made in the Analyze form copy back.
  els.rules.addEventListener("input", function () {
    if (syncing) {
      return;
    }
    copyRules(false);
    Array.prototype.forEach.call(RULE_KEYS, function (key) {
      var target = codeInput(key);
      if (target) {
        target.dispatchEvent(new Event("input", { bubbles: true }));
      }
    });
    scheduleRefresh();
  });
  codeForm.addEventListener("input", function (event) {
    if (syncing || !event.target.name) {
      return;
    }
    var isRule = event.target.name.indexOf("terminal_") === 0;
    var isEngine = event.target.name === "engine" || event.target.name === "blq_method";
    if (!isRule && !isEngine) {
      return;
    }
    if (isRule) {
      copyRules(true);
    }
    if (state.visible) {
      scheduleRefresh();
    } else {
      state.dirty = true;
    }
  });
  els.reset.addEventListener("click", function () {
    var defaults = {
      min_points: "3", adjusted_r2_tolerance: "0.0001", exclude_tmax: false, require_positive_lambda: true,
      min_adjusted_r2: "", min_half_life_span: "", max_auc_extrapolated_pct: "", compatibility: "pknca"
    };
    RULE_KEYS.forEach(function (key) { writeValue(ruleInput(key), defaults[key]); });
    els.rules.dispatchEvent(new Event("input", { bubbles: true }));
  });

  document.addEventListener("keydown", function (event) {
    if (!state.visible || event.metaKey || event.ctrlKey || event.altKey) {
      return;
    }
    var tag = (event.target.tagName || "").toLowerCase();
    if (tag === "input" || tag === "select" || tag === "textarea") {
      return;
    }
    var stepButtons = els.selector.querySelectorAll(".profile-selector-step");
    if (event.key === "ArrowLeft" && stepButtons[0]) {
      event.preventDefault();
      stepButtons[0].click();
    } else if (event.key === "ArrowRight" && stepButtons[1]) {
      event.preventDefault();
      stepButtons[1].click();
    } else if (event.key === "l" || event.key === "L") {
      els.logToggle.click();
    } else if (event.key === "t" || event.key === "T") {
      els.lineToggle.click();
    }
  });

  copyRules(true);
})();
