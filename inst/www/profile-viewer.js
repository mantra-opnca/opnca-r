// Profile viewer: one subject at a time (or all overlaid). When the analysis
// estimates a terminal phase it draws the one the engine will use under the
// current rules - the points in the fit, the regression line, the numbers
// behind half-life. Users do not pick terminal points: opnca has no such
// contract. They change the *rules* and the view re-runs the engine so the
// effect on every profile is visible. When no terminal phase is in play (no
// half-life-dependent parameter selected, or data too sparse to fit one) all
// of that stays out of the way and the view is a plain profile browser.
//
// Observations can be excluded here by hand (click a point, or use the Points
// table); excluded points are drawn struck out, left out of the connecting
// line and of every fit, and recorded with their source so they can be
// reviewed and restored.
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
    reset: document.getElementById("pv-rules-reset"),
    rulesCard: document.getElementById("pv-rules-card"),
    termNote: document.getElementById("pv-terminal-note"),
    termNoteText: document.getElementById("pv-terminal-note-text"),
    termNoteAction: document.getElementById("pv-terminal-note-action"),
    candidatesWrap: document.getElementById("pv-candidates-wrap"),
    hint: document.getElementById("pv-hint"),
    ledger: document.getElementById("pv-exclusions"),
    ledgerSummary: document.getElementById("pv-exclusions-summary"),
    ledgerBody: document.getElementById("pv-exclusions-body"),
    code: document.getElementById("pv-code")
  };
  var viewCode = window.opncaCode.block(els.code);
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
    mutating: false,
    exclusions: { excluded_count: 0, by_source: {}, rows: [] },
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
      terminal: currentRules(),
      units: window.opncaUnits ? window.opncaUnits() : undefined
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
    // The same observation roles and BLQ rules as the analysis (opnca-r#29).
    Object.assign(body, window.opncaObservationRoles ? window.opncaObservationRoles() : {});
    ["blq_predose", "blq_postdose", "blq_terminal"].forEach(function (rule) {
      if (codeForm.elements[rule]) {
        body[rule] = codeForm.elements[rule].value;
      }
    });
    return Object.assign(body, extra || {});
  }

  function canFit() {
    var m = mapping();
    return !!(m.dose && m.route);
  }

  // A launcher can require the BLQ rules to be chosen on Analyze (opnca-r#42); until they
  // are, no terminal fit is requested (the server would answer BLQ_RULES_REQUIRED).
  function blqRulesReady() {
    return !window.opncaBlqRulesReady || window.opncaBlqRulesReady();
  }

  function terminalMode() {
    return window.opncaIntent ? window.opncaIntent.terminalMode() : "on";
  }

  // The regression machinery is shown only when a terminal phase is both
  // wanted by the analysis and estimable from the data (and the columns the
  // engine needs are mapped).
  function showTerminal() {
    return terminalMode() === "on" && canFit() && blqRulesReady();
  }

  async function loadRaw() {
    var m = mapping();
    var params = new URLSearchParams({ id: m.id, time: m.time, concentration: m.concentration });
    if (m.excluded) {
      params.set("excluded", m.excluded);
    }
    var data = await api.getJson("/api/v1/dataset/profiles?" + params.toString());
    var raw = {};
    var ids = [];
    data.profiles.forEach(function (row) {
      if (!raw[row.id]) {
        raw[row.id] = { t: [], c: [], x: [] };
        ids.push(row.id);
      }
      raw[row.id].t.push(row.time);
      raw[row.id].c.push(row.concentration);
      raw[row.id].x.push(row.excluded === true);
    });
    state.raw = raw;
    state.ids = ids;
  }

  async function loadSummaries(seq) {
    state.summaries = {};
    if (!showTerminal()) {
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
    if (state.selected === null || !showTerminal()) {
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

  function excludedCount(id) {
    var s = state.raw[id];
    return s ? s.x.filter(Boolean).length : 0;
  }

  function statusBadge(id) {
    var summary = state.summaries[id];
    if (showTerminal()) {
      if (!summary) {
        return el("span", "badge", "\u2014");
      }
      if (isNum(summary.n)) {
        return el("span", "badge badge-ok", "t\u00bd " + fmt(summary.half_life, 3));
      }
      return el("span", "badge badge-warn", "no terminal");
    }
    return null;
  }

  function fillThumbBadges(host, id) {
    host.innerHTML = "";
    var badge = statusBadge(id);
    if (badge) {
      host.appendChild(badge);
    }
    var n = excludedCount(id);
    if (n > 0) {
      host.appendChild(el("span", "badge badge-warn", n === state.raw[id].t.length ? "excluded" : n + " excl."));
    }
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
      // A blank identifier still needs a readable, nameable button.
      var shown = id === "" ? "(blank)" : id;
      button.setAttribute("aria-label", "Profile " + shown);
      button.appendChild(el("span", "pv-thumb-id", shown));
      button.appendChild(sparkline(state.raw[id]));
      var badgeHost = el("span", "pv-thumb-badge");
      fillThumbBadges(badgeHost, id);
      button.appendChild(badgeHost);
      button.addEventListener("click", function () { choose(id); });
      els.strip.appendChild(button);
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
    if (!showTerminal()) {
      els.counts.textContent = total + " profile" + (total === 1 ? "" : "s");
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

  // Layout that depends on whether a terminal phase is in play.
  function applyMode() {
    var mode = terminalMode();
    var on = showTerminal();
    els.rulesCard.hidden = !on;
    els.lineToggle.hidden = !on;
    els.candidatesWrap.hidden = !on;
    els.termNote.hidden = mode === "on" && canFit() && blqRulesReady() ? true : false;
    if (mode === "not-requested") {
      els.termNoteText.textContent = "No terminal phase is being estimated: none of the selected parameters " +
        "(for example half-life, AUCinf, clearance) depends on it. The regression, its rules and per-profile half-lives are hidden.";
      els.termNoteAction.hidden = false;
      els.termNoteAction.textContent = "Include half-life and AUCinf";
    } else if (mode === "sparse") {
      els.termNoteText.textContent = "Not enough points to estimate a terminal phase: no profile has three positive concentrations, " +
        "so half-life, AUCinf and the parameters built on them will not be available. Exposure parameters are unaffected.";
      els.termNoteAction.hidden = true;
    } else if (!canFit()) {
      els.termNoteText.textContent = "Map the dose and route columns on the Data view to see terminal phases.";
      els.termNoteAction.hidden = true;
    } else if (!blqRulesReady()) {
      els.termNoteText.textContent = "Choose the three BLQ rules on the Analyze view to see terminal phases.";
      els.termNoteAction.hidden = true;
    }
    els.hint.textContent = state.selected === null
      ? "Choose a profile to exclude individual points."
      : "Click a point to exclude it (click a struck-out point to restore it). Excluded points are left out of the line and every fit." +
        (on ? " Filled points are in the terminal regression; the dashed line is that regression." : "") +
        " Shortcuts: \u2190 \u2192 change profile, L log scale" + (on ? ", T terminal line" : "") + ".";
  }

  function exclusionActions(container, id) {
    var s = state.raw[id];
    var n = excludedCount(id);
    var all = n === s.t.length;
    var row = el("div", "pv-actions");
    var button = el("button", "ghost", all ? "Restore this profile" : "Exclude this profile");
    button.type = "button";
    button.setAttribute("data-action", all ? "restore-profile" : "exclude-profile");
    button.addEventListener("click", function () { mutateProfile(id, all); });
    row.appendChild(button);
    if (n > 0 && !all) {
      row.appendChild(el("span", "muted small", n + " of " + s.t.length + " points excluded"));
    }
    container.appendChild(row);
  }

  function renderSummary() {
    els.summary.innerHTML = "";
    if (state.selected === null) {
      els.summary.appendChild(el("h3", null, "All profiles"));
      els.summary.appendChild(el("p", "muted", "Select a profile to inspect it, exclude points, or step through with the arrow keys."));
      return;
    }
    var d = state.detail;
    var s = state.raw[state.selected];
    var head = el("div", "card-head");
    head.appendChild(el("h3", null, (showTerminal() ? "Terminal phase \u00b7 " : "Profile \u00b7 ") + state.selected));
    els.summary.appendChild(head);

    if (!showTerminal()) {
      var live = s.t.map(function (t, i) { return { t: t, c: s.c[i], x: s.x[i] }; }).filter(function (p) { return !p.x && isNum(p.c); });
      var dl0 = el("dl", "stats stats-compact");
      stat(dl0, "Points", String(live.length));
      var top = live.reduce(function (best, p) { return !best || p.c > best.c ? p : best; }, null);
      stat(dl0, "Cmax", top ? fmt(top.c) : "\u2014");
      stat(dl0, "Tmax", top ? fmt(top.t) : "\u2014");
      stat(dl0, "Excluded", String(excludedCount(state.selected)));
      els.summary.appendChild(dl0);
      exclusionActions(els.summary, state.selected);
      return;
    }
    if (!d) {
      els.summary.appendChild(el("p", "muted", "Loading\u2026"));
      return;
    }
    if (!d.selected) {
      head.appendChild(el("span", "badge badge-warn", "No terminal phase"));
      els.summary.appendChild(el("p", null, d.reason || "No terminal phase was selected."));
      exclusionActions(els.summary, state.selected);
      return;
    }
    var dl = el("dl", "stats stats-compact");
    stat(dl, "Half-life", fmt(d.half_life));
    stat(dl, "\u03bbz", fmt(d.lambda_z));
    stat(dl, "Adj. R\u00b2", fmt(d.selected.adjusted_r2, 5));
    stat(dl, "Points", String(d.selected.n));
    stat(dl, "Window", fmt(d.selected.start_time, 3) + "\u2013" + fmt(d.selected.end_time, 3));
    stat(dl, "Span (t\u00bd)", fmt(d.terminal_span, 3));
    var extra = null;
    if (isNum(d.pct_auc_extrapolated) && d.pct_auc_extrapolated > 20) {
      extra = el("span", "badge badge-warn", "review");
    }
    stat(dl, "% AUC extrap.", fmt(d.pct_auc_extrapolated, 3), extra);
    els.summary.appendChild(dl);
    exclusionActions(els.summary, state.selected);
  }

  // The Points table doubles as the keyboard-accessible way to exclude or
  // restore an observation (the plot's click does the same thing).
  function renderTables() {
    els.points.innerHTML = "";
    els.candidates.innerHTML = "";
    if (state.selected === null || !state.raw[state.selected]) {
      return;
    }
    var s = state.raw[state.selected];
    var d = state.detail;
    var table = el("table");
    var head = el("tr");
    ["time", "concentration", showTerminal() ? "in fit" : null, "status", ""].forEach(function (h) {
      if (h !== null) { head.appendChild(el("th", null, h)); }
    });
    var thead = el("thead");
    thead.appendChild(head);
    table.appendChild(thead);
    var tbody = el("tbody");
    var used = {};
    if (d) {
      d.points.forEach(function (p) { if (p.used) { used[String(p.time)] = true; } });
    }
    s.t.map(function (t, i) { return { t: t, c: s.c[i], x: s.x[i] }; })
      .sort(function (a, b) { return a.t - b.t; })
      .forEach(function (p) {
        var tr = el("tr");
        if (p.x) { tr.className = "row-excluded"; }
        tr.appendChild(el("td", "cell-numeric", fmt(p.t, 6)));
        tr.appendChild(el("td", "cell-numeric", fmt(p.c, 6)));
        if (showTerminal()) {
          tr.appendChild(el("td", null, used[String(p.t)] ? "yes" : ""));
        }
        tr.appendChild(el("td", null, p.x ? "excluded" : "included"));
        var action = el("td");
        var button = el("button", "ghost small-button", p.x ? "Restore" : "Exclude");
        button.type = "button";
        button.setAttribute("data-time", String(p.t));
        button.setAttribute("aria-label", (p.x ? "Restore" : "Exclude") + " the point at time " + fmt(p.t, 6));
        button.addEventListener("click", function () { mutatePoint(state.selected, p.t, p.x); });
        action.appendChild(button);
        tr.appendChild(action);
        tbody.appendChild(tr);
      });
    table.appendChild(tbody);
    els.points.appendChild(table);

    if (showTerminal() && d && d.candidates) {
      window.opncaTableRender.render(
        els.candidates,
        d.candidates.map(function (c) {
          return {
            start_time: c.start_time, n: c.n, lambda_z: c.lambda_z, half_life: c.half_life,
            adjusted_r2: c.adjusted_r2, selected: c.selected ? "\u2713" : "", rejected_by: c.rejected_by
          };
        }),
        { emptyMessage: "No candidate windows (fewer than three eligible points)." }
      );
    }
  }

  // ---- exclusions ------------------------------------------------------

  async function loadExclusions() {
    var m = mapping();
    if (!m.id || !m.time || !m.concentration) {
      state.exclusions = { excluded_count: 0, by_source: {}, rows: [] };
      return;
    }
    var params = new URLSearchParams({ id: m.id, time: m.time, concentration: m.concentration });
    var data = await api.getJson("/api/v1/dataset/exclusions?" + params.toString());
    data.rows = [].concat(data.rows || []);
    state.exclusions = data;
  }

  // The source of rows the mapped `excluded` column flagged before the session
  // (opnca-r#49): the app never restores these.
  var MAPPING_SOURCE = "mapping";

  function sourceText(by) {
    var parts = Object.keys(by || {}).map(function (k) { return by[k] + " " + k; });
    return parts.join(", ");
  }

  // R that recreates the app's exclusions in a script: the flagged
  // observations by subject and time, and the logical column `opnca()` reads
  // through its `excluded` argument (the Analyze code already passes it).
  function exclusionCode(givenMapping, givenExclusions) {
    var m = givenMapping || mapping();
    var exclusions = givenExclusions || state.exclusions;
    // Rows the mapped `excluded` column flagged before the session are read from
    // that column; only the app's own exclusions are listed by subject and time.
    var rows = exclusions.rows.filter(function (r) { return r.source !== MAPPING_SOURCE; });
    var shown = rows.slice(0, 200);
    var q = function (v) { return JSON.stringify(String(v)); };
    var dn = window.opncaRCode.dataName();
    var lines = [
      "# Observations excluded in the app (" + sourceText(exclusions.by_source) + ")",
      "excluded_points <- data.frame(",
      "  id     = c(" + shown.map(function (r) { return q(r.id); }).join(", ") + "),",
      "  time   = c(" + shown.map(function (r) { return String(r.time); }).join(", ") + "),",
      "  reason = c(" + shown.map(function (r) { return q(r.source); }).join(", ") + ")",
      ")"
    ];
    if (rows.length > shown.length) {
      lines.push("# ... " + (rows.length - shown.length) + " more exclusions are listed in the table above");
    }
    var inApp = dn + "[[" + q(m.id) + "]], " + dn + "[[" + q(m.time) + "]]";
    if (exclusions.mapped_column) {
      lines.push(
        "",
        "# Rows the " + exclusions.mapped_column + " column excluded before the session stay excluded",
        dn + "[[\"OPNCA_EXCLUDED\"]] <- (as.logical(" + dn + "[[" + q(exclusions.mapped_column) + "]]) %in% TRUE) |",
        "  (paste(" + inApp + ") %in% paste(excluded_points$id, excluded_points$time))"
      );
    } else {
      lines.push(
        "",
        dn + "[[\"OPNCA_EXCLUDED\"]] <- paste(" + inApp + ") %in%",
        "  paste(excluded_points$id, excluded_points$time)"
      );
    }
    return lines.join("\n");
  }

  window.opncaExclusionCode = exclusionCode;

  function renderViewCode() {
    var base = document.getElementById("codegen-output").textContent;
    var text = base;
    if (showTerminal()) {
      text += "\n\n# Every terminal window considered for each profile, and the fit diagnostics\nterminal_candidates(fit)\ndiagnostics(fit)";
    }
    viewCode.set(text);
  }

  function renderLedger() {
    var ex = state.exclusions;
    els.ledgerSummary.textContent = "Exclusions (" + ex.excluded_count + ")";
    els.ledger.classList.toggle("is-empty", ex.excluded_count === 0);
    els.ledgerBody.innerHTML = "";
    if (ex.excluded_count === 0) {
      els.ledgerBody.appendChild(el("p", "muted", "No observations are excluded. Click a point on the plot, or apply a screening result from the Outliers view."));
      return;
    }
    els.ledgerBody.appendChild(el("p", null, ex.excluded_count + " observation" + (ex.excluded_count === 1 ? "" : "s") +
      " excluded (" + sourceText(ex.by_source) + "). They are left out of the plots' lines, every fit and the analysis."));
    var table = el("table");
    var thead = el("thead");
    var hr = el("tr");
    ["profile", "time", "concentration", "source", ""].forEach(function (h) { hr.appendChild(el("th", null, h)); });
    thead.appendChild(hr);
    table.appendChild(thead);
    var tbody = el("tbody");
    ex.rows.slice(0, 200).forEach(function (r) {
      var tr = el("tr");
      [r.id, fmt(r.time, 6), fmt(r.concentration, 6), r.source].forEach(function (v) { tr.appendChild(el("td", null, v)); });
      var td = el("td");
      if (r.source === MAPPING_SOURCE) {
        td.appendChild(el("span", "muted small", "set before the session"));
      } else {
        var b = el("button", "ghost small-button", "Restore");
        b.type = "button";
        b.setAttribute("aria-label", "Restore " + r.id + " at time " + fmt(r.time, 6));
        b.addEventListener("click", function () { mutatePoint(r.id, r.time, true); });
        td.appendChild(b);
      }
      tr.appendChild(td);
      tbody.appendChild(tr);
    });
    table.appendChild(tbody);
    var wrap = el("div", "table-scroll");
    wrap.appendChild(table);
    els.ledgerBody.appendChild(wrap);
    if (ex.rows.length > 200) {
      els.ledgerBody.appendChild(el("p", "muted small", "Showing the first 200 of " + ex.rows.length + "."));
    }
    var clear = el("button", "ghost", "Restore all");
    clear.type = "button";
    clear.setAttribute("data-action", "restore-all");
    clear.addEventListener("click", function () { mutate({ clear: true }, "All exclusions restored."); });
    els.ledgerBody.appendChild(clear);
    var codeHost = el("div", "pv-ledger-code");
    els.ledgerBody.appendChild(el("h4", null, "R code for these exclusions"));
    els.ledgerBody.appendChild(codeHost);
    window.opncaCode.block(codeHost).set(exclusionCode());
  }

  // One write at a time; the server holds a single shared dataset.
  async function mutate(payload, message) {
    if (state.mutating) {
      return;
    }
    var m = mapping();
    state.mutating = true;
    setBusy(true);
    try {
      var sent = Object.assign({ id: m.id, time: m.time }, m.excluded ? { excluded: m.excluded } : {}, payload);
      var res = await api.postJson("/api/v1/dataset/exclude", sent);
      var pinned = res && res.not_restorable ? res.not_restorable : 0;
      window.opncaSetStatus(pinned > 0
        ? message + " " + pinned + " observation" + (pinned === 1 ? " was" : "s were") + " excluded before the session and cannot be restored here."
        : message);
      // Adopt the exclusion column into the mapping and reload every view.
      await window.opncaRefreshSchema();
    } catch (err) {
      window.opncaSetStatus("Could not change exclusions: " + err.message, true);
    } finally {
      state.mutating = false;
      setBusy(false);
    }
  }

  function mutatePoint(id, time, currentlyExcluded) {
    return mutate(
      { point_ids: [id], point_times: [time], value: !currentlyExcluded, source: "manual" },
      (currentlyExcluded ? "Restored" : "Excluded") + " the point at time " + fmt(time, 6) + " in " + id + "."
    );
  }

  function mutateProfile(id, currentlyExcluded) {
    return mutate(
      { profiles: [id], value: !currentlyExcluded, source: "manual" },
      (currentlyExcluded ? "Restored " : "Excluded ") + id + "."
    );
  }

  function drawOverview() {
    var traces = state.ids.map(function (id, i) {
      var s = state.raw[id];
      var keep = s.t.map(function (t, k) { return k; }).filter(function (k) { return !s.x[k]; });
      return {
        x: keep.map(function (k) { return s.t[k]; }), y: keep.map(function (k) { return s.c[k]; }),
        mode: "lines+markers", type: "scatter", name: id,
        line: { color: theme.palette[i % theme.palette.length], width: 1.5 },
        marker: { size: 6 },
        hovertemplate: id + "<br>t=%{x}, C=%{y}<extra></extra>"
      };
    });
    theme.draw(els.chart, traces, theme.layout({ yaxis: { type: state.log ? "log" : "linear" }, showlegend: state.ids.length <= 12 }), { figure: "profiles-overview" });
  }

  function drawProfile() {
    var c = theme.colors();
    var d = state.detail;
    var raw = state.raw[state.selected];
    // Points come from the engine's answer when there is one (it knows which
    // are in the fit); otherwise from the raw data.
    var pts = d && d.points ? d.points : raw.t.map(function (t, i) {
      return { time: t, concentration: raw.c[i], excluded: raw.x[i], eligible: false, used: false };
    });
    var active = pts.filter(function (p) { return !p.excluded; });
    function col(rows, key) { return rows.map(function (p) { return p[key]; }); }

    // The connecting line runs through included points only: an excluded
    // observation is not part of the profile any more.
    var traces = [{
      x: col(active, "time"), y: col(active, "concentration"),
      mode: "lines", type: "scatter", hoverinfo: "skip", showlegend: false,
      line: { color: c.border, width: 1.5 }
    }];
    var plain = active.filter(function (p) { return !p.used; });
    traces.push({
      x: col(plain, "time"), y: col(plain, "concentration"), mode: "markers", type: "scatter", name: "Observed",
      meta: { clickable: true, excluded: false },
      marker: { color: c.surface, line: { color: showTerminal() ? c.muted : c.accent, width: 1.5 }, size: 8 },
      hovertemplate: "t=%{x}, C=%{y}<extra>Observed \u2013 click to exclude</extra>"
    });
    var used = active.filter(function (p) { return p.used; });
    if (used.length) {
      traces.push({
        x: col(used, "time"), y: col(used, "concentration"), mode: "markers", type: "scatter", name: "Used in terminal fit",
        meta: { clickable: true, excluded: false },
        marker: { color: c.accent, size: 10, line: { color: c.surface, width: 1 } },
        hovertemplate: "t=%{x}, C=%{y}<extra>Terminal fit \u2013 click to exclude</extra>"
      });
    }
    var out = pts.filter(function (p) { return p.excluded; });
    if (out.length) {
      traces.push({
        x: col(out, "time"), y: col(out, "concentration"), mode: "markers", type: "scatter", name: "Excluded",
        meta: { clickable: true, excluded: true },
        marker: { symbol: "x", color: c.danger, size: 10, line: { color: c.danger, width: 2 } },
        hovertemplate: "t=%{x}, C=%{y}<extra>Excluded \u2013 click to restore</extra>"
      });
    }

    var annotations = [];
    if (state.line && showTerminal() && d && d.selected) {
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
        text: "t\u00bd " + fmt(d.half_life, 3) + " \u00b7 \u03bbz " + fmt(d.lambda_z, 3) +
          "<br>adj. R\u00b2 " + fmt(d.selected.adjusted_r2, 4) + " \u00b7 n = " + d.selected.n
      });
    }
    theme.draw(els.chart, traces, theme.layout({ yaxis: { type: state.log ? "log" : "linear" }, annotations: annotations }), { figure: "profile-detail" })
      .then(bindPointClicks);
  }

  // Click a marker to exclude it, click a struck-out one to restore it.
  function bindPointClicks() {
    if (els.chart.removeAllListeners) {
      els.chart.removeAllListeners("plotly_click");
    }
    if (!els.chart.on) {
      return;
    }
    els.chart.on("plotly_click", function (event) {
      var point = event.points && event.points[0];
      if (!point || !point.data.meta || !point.data.meta.clickable || state.selected === null) {
        return;
      }
      mutatePoint(state.selected, point.x, point.data.meta.excluded);
    });
  }

  function renderChart() {
    if (!state.raw) {
      return;
    }
    var overview = state.selected === null || !state.raw[state.selected];
    // The terminal line belongs to one profile's regression; the all-profiles
    // overview has none, so the toggle is only offered with a profile selected.
    els.lineToggle.hidden = !showTerminal() || overview;
    if (overview) {
      drawOverview();
    } else {
      drawProfile();
    }
  }

  function renderAll() {
    applyMode();
    renderStrip();
    renderCounts();
    renderSummary();
    renderTables();
    renderLedger();
    renderViewCode();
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
      await loadExclusions();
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
    applyMode();
    renderSummary();
    renderTables();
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

  // The analysis's parameters (or the data) changed what needs estimating.
  document.addEventListener("opnca:intent", function () {
    state.dirty = true;
    if (state.visible) {
      ensureLoaded();
    }
  });
  els.termNoteAction.addEventListener("click", function () {
    var preset = document.querySelector('#codegen-form [data-preset="standard"]');
    if (preset) {
      preset.click();
    }
  });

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
    // The BLQ rules change which observations the fit sees, and in a session that requires
    // them the terminal fit only starts once all three are chosen (opnca-r#42).
    var isEngine = event.target.name === "engine" || event.target.name === "blq_method" ||
      event.target.name.indexOf("blq_") === 0;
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
  codeForm.addEventListener("input", function () { renderViewCode(); });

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
      if (!els.lineToggle.hidden) { els.lineToggle.click(); }
    }
  });

  copyRules(true);
})();
