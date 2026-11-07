// Results view: the analysis output as a per-subject parameter table, summary
// statistics, profile plots (overlay, mean, small-multiples grid) and
// boxplots, all built client-side from the long-format rows opnca() returned
// (one row per profile x metric) plus the raw concentration-time points. Every
// grouped display (parameter table, summary, plots, boxplots) follows ONE selected
// grouping view (opnca-r#37); the group statistics are the package's own
// summary(fit, by = <view columns>), returned with the run for every view, so
// switching the view never calls opnca() again.
(function () {
  var GL = window.opncaGroupingLib;
  var theme = window.opncaPlotTheme;
  var F = window.opncaFigures;
  var els = {
    empty: document.getElementById("rs-empty"),
    body: document.getElementById("rs-body"),
    meta: document.getElementById("rs-meta"),
    notes: document.getElementById("rs-notes"),
    tabs: Array.prototype.slice.call(document.querySelectorAll('#panel-results [role="tab"]')),
    group: document.getElementById("rs-group"),
    groupNote: document.getElementById("rs-group-note"),
    summaryNote: document.getElementById("rs-summary-note"),
    filter: document.getElementById("rs-filter"),
    params: document.getElementById("rs-params"),
    paramsNote: document.getElementById("rs-params-note"),
    summary: document.getElementById("rs-summary"),
    plotButtons: Array.prototype.slice.call(document.querySelectorAll("#rs-pane-profiles [data-plot]")),
    meanControls: document.getElementById("rs-mean-controls"),
    log: document.getElementById("rs-log"),
    pager: document.getElementById("rs-grid-pager"),
    pagerLabel: document.getElementById("rs-grid-page"),
    prev: document.getElementById("rs-grid-prev"),
    next: document.getElementById("rs-grid-next"),
    profileChart: document.getElementById("rs-profile-chart"),
    profileNote: document.getElementById("rs-profile-note"),
    boxPicker: document.getElementById("rs-box-picker"),
    boxLog: document.getElementById("rs-box-log"),
    boxNote: document.getElementById("rs-box-note"),
    boxChart: document.getElementById("rs-box-chart"),
    code: document.getElementById("rs-code")
  };
  var codeBlock = window.opncaCode.block(els.code);
  var LABELS = {
    cmax: "Cmax", tmax: "Tmax", cmin: "Cmin", tmin: "Tmin", clast: "Clast", tlast: "Tlast",
    auclast: "AUClast", auctau: "AUCtau", aumclast: "AUMClast", lambda_z: "λz", half_life: "t½",
    aucinf_obs: "AUCinf (obs)", aucinf_pred: "AUCinf (pred)", pct_auc_extrapolated: "% AUC extrap.",
    terminal_span: "Terminal span", number_terminal_half_lives: "N terminal t½", cl: "CL", vz: "Vz",
    cl_f: "CL/F", vz_f: "Vz/F", mrt_inf: "MRTinf", vss: "Vss", mrt_system: "MRT (system)",
    cavgss: "Cavg,ss", fluctuation_pct: "Fluctuation %", swing_pct: "Swing %",
    peak_trough_ratio: "Peak/trough", racc_auc: "Racc (AUC)",
    cmax_dn: "Cmax / dose", auclast_dn: "AUClast / dose"
  };
  var PREFERRED_BOX = ["cmax", "auclast", "aucinf_obs", "half_life", "tmax", "clast", "cl_f", "vz_f"];
  var GRID_PER_PAGE = 12;

  var state = {
    results: null, metrics: [], profiles: [], wide: {}, units: {}, raw: null,
    // The selected grouping view (an id from results.views), the groups it has, in the
    // order of its summary, and each profile's value of every column the run grouped by.
    view: "none", views: [], groups: [], rowGroups: {},
    pane: "params", plot: "overlay", log: false, boxLog: false, gridPage: 0,
    boxSel: null, sortCol: null, asc: true, filter: ""
  };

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

  function label(metric) {
    return LABELS[metric] || metric.replace(/_/g, " ");
  }

  function heading(metric) {
    var unit = state.units[metric];
    return label(metric) + (unit ? " (" + unit + ")" : "");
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

  // Excluded observations are not part of a profile: they are left out of
  // every line, mean and fit (the grid shows them as faint crosses).
  function included(series) {
    var t = [];
    var c = [];
    series.t.forEach(function (v, i) {
      if (!series.x[i]) { t.push(v); c.push(series.c[i]); }
    });
    return { t: t, c: c };
  }

  function excludedTotal() {
    var n = 0;
    Object.keys(state.raw || {}).forEach(function (id) { n += state.raw[id].x.filter(Boolean).length; });
    return n;
  }

  var MISSING = GL.MISSING;

  function viewDef() {
    return state.views.filter(function (v) { return v.id === state.view; })[0] || null;
  }

  // The dataset columns the selected view groups by (none for the None view).
  function viewCols() {
    var v = viewDef();
    return v ? v.columns : [];
  }

  function grouped() {
    return viewCols().length > 0;
  }

  // A profile's group in the selected view: the run's own label for it (the same text as
  // the view's summary rows), or "All" for the None view.
  function groupOfProfile(id) {
    if (!grouped()) {
      return "All";
    }
    var map = ((state.results && state.results.profileGroups) || {})[state.view] || {};
    return map[id] !== undefined ? map[id] : "(unknown)";
  }

  function groupName(g) {
    return g;
  }

  function groupColor(group) {
    var i = Math.max(0, state.groups.indexOf(group));
    return theme.palette[i % theme.palette.length];
  }

  // ---- data preparation -------------------------------------------------

  function prepare(results) {
    var rows = results.rows || [];
    var observed = rows.filter(function (r) { return !r.estimand || r.estimand === "observed_only"; });
    var requested = (results.config && results.config.metrics) || [];
    var seenMetrics = [];
    var profiles = [];
    var wide = {};
    var units = {};
    observed.forEach(function (r) {
      if (seenMetrics.indexOf(r.metric) === -1) {
        seenMetrics.push(r.metric);
      }
      if (!wide[r.profile_id]) {
        wide[r.profile_id] = {};
        profiles.push(r.profile_id);
      }
      wide[r.profile_id][r.metric] = { value: isNum(r.value) ? r.value : null, status: r.status };
      if (r.unit && !units[r.metric]) {
        units[r.metric] = r.unit;
      }
    });
    var ordered = requested.filter(function (m) { return seenMetrics.indexOf(m) !== -1; });
    seenMetrics.forEach(function (m) { if (ordered.indexOf(m) === -1) { ordered.push(m); } });
    state.results = results;
    state.metrics = ordered;
    state.profiles = profiles;
    state.wide = wide;
    state.units = units;
    state.hiddenEstimands = rows.length - observed.length;
    // Every column the run grouped by comes with each result row (the full metadata, whichever
    // view is shown); a missing value is its own group, shown as "(missing)".
    var union = [].concat(results.groupBy || []);
    state.rowGroups = {};
    rows.forEach(function (r) {
      if (state.rowGroups[r.profile_id]) { return; }
      var values = {};
      union.forEach(function (c) { values[c] = GL.groupLabel(r[c]); });
      state.rowGroups[r.profile_id] = values;
    });
    state.views = results.views || [];
    var wanted = results.defaultView;
    var usable = state.views.filter(function (v) { return v.id === wanted && v.status === "ok"; })[0];
    state.view = usable ? usable.id : "none";
    state.boxSel = null;
    state.gridPage = 0;
  }

  async function fetchRaw() {
    var m = window.opncaMapping ? window.opncaMapping() : {};
    if (!m.id || !m.time || !m.concentration) {
      state.raw = null;
      return;
    }
    var params = new URLSearchParams({ id: m.id, time: m.time, concentration: m.concentration });
    if (m.excluded) {
      params.set("excluded", m.excluded);
    }
    var data = await window.opncaApi.getJson("/api/v1/dataset/profiles?" + params.toString());
    var raw = {};
    data.profiles.forEach(function (row) {
      if (!raw[row.id]) {
        raw[row.id] = { t: [], c: [], x: [] };
      }
      raw[row.id].t.push(row.time);
      raw[row.id].c.push(row.concentration);
      raw[row.id].x.push(row.excluded === true);
    });
    state.raw = raw;
  }

  // The selector offers every view the run supports (None, Dose, Route, each additional
  // column and each defined combination); a view the data cannot support is listed as
  // unavailable, with the reason. Nothing here depends on which columns were ticked.
  function renderGroupPicker() {
    els.group.innerHTML = "";
    state.views.forEach(function (v) {
      var option = el("option", null, v.label + (v.status === "ok" ? "" : " (unavailable)"));
      option.value = v.id;
      option.disabled = v.status !== "ok";
      if (v.reason) { option.title = v.reason; }
      els.group.appendChild(option);
    });
    els.group.value = state.view;
    var v = viewDef();
    if (els.groupNote) {
      var off = state.views.filter(function (x) { return x.status !== "ok"; });
      els.groupNote.textContent = off.length ? off.map(function (x) { return x.label + ": " + x.reason; }).join(" ") : "";
    }
    window.opncaSelectedView = function () { return state.view; };
    return v;
  }

  // The selected view's summary rows (observed-only, as on the rest of this page).
  function summaryRows() {
    var rows = ((state.results && state.results.summaries) || {})[state.view] || [];
    return [].concat(rows).filter(function (r) { return !r.estimand || r.estimand === "observed_only"; });
  }

  // The groups of the selected view in the order of its summary (first appearance among
  // the profiles), then any group only a profile shows.
  function updateGroups() {
    if (!grouped()) {
      state.groups = ["All"];
      return;
    }
    var seen = [];
    function add(g) { if (seen.indexOf(g) === -1) { seen.push(g); } }
    var cols = viewCols();
    summaryRows().forEach(function (r) {
      add(cols.map(function (c) { return GL.groupLabel(r[c]); }).join(GL.SEP));
    });
    state.profiles.forEach(function (id) { add(groupOfProfile(id)); });
    state.groups = seen;
  }

  // ---- parameters table -------------------------------------------------

  function renderParams() {
    var needle = state.filter.trim().toLowerCase();
    var ids = state.profiles.filter(function (id) { return !needle || id.toLowerCase().indexOf(needle) !== -1; });
    if (state.sortCol) {
      var col = state.sortCol;
      ids = ids.slice().sort(function (a, b) {
        var va = col === "__id" ? a : (state.wide[a][col] || {}).value;
        var vb = col === "__id" ? b : (state.wide[b][col] || {}).value;
        if (va === null || va === undefined) { return 1; }
        if (vb === null || vb === undefined) { return -1; }
        return (va < vb ? -1 : va > vb ? 1 : 0) * (state.asc ? 1 : -1);
      });
    }
    var cols = viewCols();
    var table = el("table");
    var thead = el("thead");
    var tr = el("tr");
    function th(text, col, numeric) {
      var cell = el("th", numeric ? "cell-numeric" : null, text + (state.sortCol === col ? (state.asc ? " ▲" : " ▼") : ""));
      cell.tabIndex = 0;
      cell.setAttribute("role", "button");
      cell.setAttribute("aria-label", "Sort by " + text);
      function sort() {
        state.asc = state.sortCol === col ? !state.asc : true;
        state.sortCol = col;
        renderParams();
      }
      cell.addEventListener("click", sort);
      cell.addEventListener("keydown", function (e) { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); sort(); } });
      tr.appendChild(cell);
    }
    th("Profile", "__id", false);
    cols.forEach(function (h) { tr.appendChild(el("th", null, h)); });
    state.metrics.forEach(function (m) { th(heading(m), m, true); });
    thead.appendChild(tr);
    table.appendChild(thead);

    var tbody = el("tbody");
    ids.forEach(function (id) {
      var row = el("tr");
      row.appendChild(el("td", null, id));
      cols.forEach(function (c) {
        var v = (state.rowGroups[id] || {})[c];
        v = v === undefined ? "(unknown)" : v;
        row.appendChild(el("td", v === MISSING ? "cell-na" : null, v));
      });
      state.metrics.forEach(function (m) {
        var cell = state.wide[id][m];
        var td = el("td", "cell-numeric");
        if (!cell || cell.value === null) {
          td.textContent = "—";
          td.className += " cell-na";
          td.title = cell && cell.status ? "Not available: " + cell.status.replace(/_/g, " ") : "Not calculated";
        } else {
          td.textContent = fmt(cell.value);
          if (m === "pct_auc_extrapolated" && cell.value > 20) {
            td.className += " cell-warn";
            td.title = "More than 20% of AUCinf is extrapolated - review the terminal phase";
          } else if (cell.status && cell.status !== "ok") {
            td.className += " cell-warn";
            td.title = cell.status.replace(/_/g, " ");
          }
        }
        row.appendChild(td);
      });
      tbody.appendChild(row);
    });
    table.appendChild(tbody);
    els.params.innerHTML = "";
    if (ids.length === 0) {
      els.params.appendChild(el("p", "muted", "No profiles match the filter."));
    } else {
      els.params.appendChild(table);
    }
    els.paramsNote.textContent = ids.length + " of " + state.profiles.length + " profiles";
  }

  // ---- summary table ----------------------------------------------------

  // The package's grouped summary for the selected view: summary(fit, by = <view columns>),
  // the same statistics as the CLI and the MCP server, observed-only estimand as on the
  // rest of this page: one row per parameter and group, with the profile counts. The None
  // view is one row per parameter over all profiles. No statistic is computed here.
  function renderSummary() {
    var cols = viewCols();
    var rows = summaryRows();
    var table = el("table");
    var head = ["Parameter"].concat(cols).concat(["Profiles", "n", "Not available", "Mean", "SD", "CV %", "Median", "Min", "Max", "Geo. mean", "Geo. CV %"]);
    var tr = el("tr");
    head.forEach(function (h, i) { tr.appendChild(el("th", i <= cols.length ? null : "cell-numeric", h)); });
    var thead = el("thead");
    thead.appendChild(tr);
    table.appendChild(thead);
    var tbody = el("tbody");
    state.metrics.forEach(function (m) {
      rows.filter(function (r) { return r.metric === m; }).forEach(function (r) {
        var row = el("tr");
        row.appendChild(el("td", null, heading(m)));
        cols.forEach(function (c) {
          var v = GL.groupLabel(r[c]);
          row.appendChild(el("td", v === MISSING ? "cell-na" : null, v));
        });
        var unavailable = (r.n_profiles || 0) - (r.n_contributing || 0);
        [r.n_profiles, r.n_contributing, unavailable].forEach(function (v) {
          row.appendChild(el("td", "cell-numeric", String(v === undefined || v === null ? 0 : v)));
        });
        [r.mean, r.sd, r.cv_pct, r.median, r.min, r.max, r.geomean, r.geocv_pct].forEach(function (v) {
          var td = el("td", "cell-numeric", fmt(v));
          if (!isNum(v)) { td.className += " cell-na"; }
          row.appendChild(td);
        });
        tbody.appendChild(row);
      });
    });
    table.appendChild(tbody);
    els.summary.innerHTML = "";
    els.summary.appendChild(table);
    var v = viewDef();
    els.summaryNote.textContent = v ? "Grouped by " + v.label + (v.columns.length > 1 ? " (" + v.columns.join(GL.SEP) + ")" : "") + "." : "";
  }

  // ---- profile plots ----------------------------------------------------

  function yType() {
    return state.log ? "log" : "linear";
  }

  // The legend of a grouped plot is titled with the selected view.
  function legendTitled(layout) {
    var v = viewDef();
    if (grouped() && v) {
      layout.legend = Object.assign({}, layout.legend || {}, { title: { text: v.label } });
    }
    return layout;
  }

  function drawOverview() {
    var seen = {};
    var traces = state.profiles.filter(function (id) { return state.raw[id]; }).map(function (id) {
      var g = groupOfProfile(id);
      var first = !seen[g];
      seen[g] = true;
      var s = included(state.raw[id]);
      return {
        x: s.t, y: s.c, mode: "lines+markers", type: "scatter", name: grouped() ? groupName(g) : id,
        legendgroup: g, showlegend: grouped() ? first : state.profiles.length <= 12,
        line: { color: groupColor(g), width: 1.3 }, marker: { size: 5 },
        hovertemplate: id + "<br>t=%{x}, C=%{y}<extra></extra>"
      };
    });
    theme.draw(els.profileChart, traces, legendTitled(theme.layout({ yaxis: { type: yType() } })), { figure: "results-overlay" });
    els.profileNote.textContent = exclusionNote();
  }

  function exclusionNote() {
    var n = excludedTotal();
    return n > 0 ? n + " excluded observation" + (n === 1 ? " is" : "s are") + " left out of these plots (manage them on the Profiles view)." : "";
  }

  // The mean chart is drawn from the table R computes (opnca-r#50): the run's BLQ rules and
  // exclusions, the time basis, statistic and error measure are R's to apply, and the same
  // choices (shared with the Export view) make the file a saved run carries.
  var meanSeq = 0;
  async function drawMean() {
    var seq = ++meanSeq;
    var problem = F.meanProblem();
    if (problem) {
      theme.clear(els.profileChart);
      els.profileNote.textContent = problem;
      return;
    }
    els.profileNote.textContent = "Calculating the mean...";
    var response;
    try {
      response = await F.fetchMean(state.results, state.view);
    } catch (err) {
      if (seq !== meanSeq) { return; }
      theme.clear(els.profileChart);
      els.profileNote.textContent = "Could not compute the mean: " + err.message;
      return;
    }
    if (seq !== meanSeq || state.plot !== "mean" || state.pane !== "profiles") { return; }
    var v = viewDef();
    var spec = F.meanSpec(response, function (g) { return groupColor(grouped() ? g : "All"); }, grouped(), yType() === "log", grouped() && v ? v.label : null);
    if (!spec) {
      theme.clear(els.profileChart);
      els.profileNote.textContent = "No concentrations are left to average (check the BLQ rules and the exclusions).";
      return;
    }
    theme.draw(els.profileChart, spec.traces, legendTitled(theme.layout(spec.layout)), { figure: "results-mean" });
    els.profileNote.textContent = F.meanSettingsText() + ". Concentrations follow the run's BLQ rules and exclusions; the hover text gives n. " +
      "Bars are absent where fewer than two values exist. " + exclusionNote();
  }

  // Small multiples on manually laid-out axes (a fixed grid of independent
  // panels), so each profile keeps its own y scale.
  // Gaps and margins are in pixels (converted to paper fractions), so a
  // two-line panel title always has room above its panel, in the top margin
  // for the first row and in the gap between rows below that.
  function panelLayout(count, cols, rowHeight, titleLines) {
    var rows = Math.ceil(count / cols);
    var lines = titleLines || 1;
    var titlePx = 16 * lines + 8;
    var area = rows * rowHeight;
    var layout = { margin: { t: titlePx + 10, r: 10, b: 40, l: 50 }, showlegend: false, annotations: [] };
    var c = theme.colors();
    for (var i = 0; i < count; i++) {
      var r = Math.floor(i / cols);
      var col = i % cols;
      var xGap = 0.05;
      var yGap = (titlePx + 40) / area;
      var w = (1 - xGap * (cols - 1)) / cols;
      var h = (1 - yGap * (rows - 1)) / rows;
      var x0 = col * (w + xGap);
      var y1 = 1 - r * (h + yGap);
      var n = i === 0 ? "" : String(i + 1);
      layout["xaxis" + n] = { domain: [x0, x0 + w], anchor: "y" + n, gridcolor: c.border, linecolor: c.border, tickfont: { size: 10 }, automargin: true };
      layout["yaxis" + n] = { domain: [y1 - h, y1], anchor: "x" + n, gridcolor: c.border, linecolor: c.border, tickfont: { size: 10 }, automargin: true };
      layout.annotations.push({
        xref: "paper", yref: "paper", x: x0 + w / 2, y: y1 + 4 / area, xanchor: "center", yanchor: "bottom",
        showarrow: false, font: { size: 12, color: c.fg }, text: ""
      });
    }
    layout.height = area + layout.margin.t + layout.margin.b;
    return { layout: layout, rows: rows };
  }

  function drawGrid() {
    if (!state.raw) { renderProfiles(); return; }
    var ids = state.profiles.filter(function (id) { return state.raw[id]; });
    var pages = Math.max(1, Math.ceil(ids.length / GRID_PER_PAGE));
    state.gridPage = Math.min(state.gridPage, pages - 1);
    var pageIds = ids.slice(state.gridPage * GRID_PER_PAGE, (state.gridPage + 1) * GRID_PER_PAGE);
    var panel = panelLayout(pageIds.length, 4, 190);
    var c = theme.colors();
    var traces = [];
    pageIds.forEach(function (id, i) {
      var n = i === 0 ? "" : String(i + 1);
      var s = included(state.raw[id]);
      var full = state.raw[id];
      var hl = (state.wide[id].half_life || {}).value;
      panel.layout.annotations[i].text = id + (isNum(hl) ? " · t½ " + fmt(hl, 3) : "");
      panel.layout["yaxis" + n].type = yType();
      traces.push({
        x: s.t, y: s.c, mode: "lines+markers", type: "scatter", xaxis: "x" + n, yaxis: "y" + n,
        line: { color: groupColor(groupOfProfile(id)), width: 1.5 }, marker: { size: 5 },
        hovertemplate: id + "<br>t=%{x}, C=%{y}<extra></extra>"
      });
      var gone = full.t.map(function (t, k) { return k; }).filter(function (k) { return full.x[k]; });
      if (gone.length) {
        traces.push({
          x: gone.map(function (k) { return full.t[k]; }), y: gone.map(function (k) { return full.c[k]; }),
          mode: "markers", type: "scatter", xaxis: "x" + n, yaxis: "y" + n, hoverinfo: "skip",
          marker: { symbol: "x", size: 7, color: c.danger, opacity: 0.55 }
        });
      }
    });
    var layout = theme.layout({});
    Object.keys(panel.layout).forEach(function (k) {
      layout[k] = panel.layout[k];
    });
    delete layout.legend;
    layout.font = { family: layout.font.family, color: c.fg, size: 11 };
    theme.draw(els.profileChart, traces, layout, { figure: "results-grid" });
    els.pager.hidden = pages <= 1;
    els.pagerLabel.textContent = "Page " + (state.gridPage + 1) + " of " + pages;
    els.prev.disabled = state.gridPage === 0;
    els.next.disabled = state.gridPage >= pages - 1;
    els.profileNote.textContent = ids.length + " profiles, each on its own y scale. " + exclusionNote().replace("left out of these plots", "drawn as crosses and left out of the lines");
  }

  function renderProfiles() {
    els.pager.hidden = true;
    els.meanControls.hidden = state.plot !== "mean";
    var plottable = state.raw ? state.profiles.filter(function (id) { return state.raw[id]; }) : [];
    if (plottable.length === 0) {
      // No raw points for any profile of this analysis (columns unmapped, or
      // the loaded data no longer contains them): say so, don't draw nothing.
      theme.clear(els.profileChart);
      els.profileNote.textContent = state.raw
        ? "None of this analysis's profiles are in the loaded data any more. Run the analysis again."
        : "Map the subject, time and concentration columns to plot profiles.";
      return;
    }
    if (state.plot === "mean") {
      drawMean();
    } else if (state.plot === "grid") {
      drawGrid();
    } else {
      drawOverview();
    }
  }

  // ---- boxplots ---------------------------------------------------------

  function renderBoxes() {
    if (state.boxSel === null) {
      var preferred = PREFERRED_BOX.filter(function (m) { return state.metrics.indexOf(m) !== -1; });
      state.boxSel = (preferred.length ? preferred : state.metrics).slice(0, 6);
    }
    els.boxPicker.innerHTML = "";
    state.metrics.forEach(function (m) {
      var on = state.boxSel.indexOf(m) !== -1;
      var chip = el("button", "chip ghost", label(m));
      chip.type = "button";
      chip.setAttribute("aria-pressed", String(on));
      chip.addEventListener("click", function () {
        state.boxSel = on ? state.boxSel.filter(function (x) { return x !== m; }) : state.boxSel.concat([m]);
        renderBoxes();
      });
      els.boxPicker.appendChild(chip);
    });
    var sel = state.boxSel;
    if (sel.length === 0) {
      theme.clear(els.boxChart);
      els.boxChart.innerHTML = '<p class="muted">Choose one or more parameters above.</p>';
      return;
    }
    // Titles are the parameter name over its unit, on two lines; fewer
    // columns when a name is long, so none is cut off at the panel edge.
    var longest = Math.max.apply(null, sel.map(function (m) {
      return Math.max(label(m).length, (state.units[m] || "").length + 2);
    }));
    var cols = Math.min(longest > 26 ? 2 : 3, sel.length);
    var panel = panelLayout(sel.length, cols, 260, 2);
    var c = theme.colors();
    var traces = [];
    sel.forEach(function (m, i) {
      var n = i === 0 ? "" : String(i + 1);
      panel.layout.annotations[i].text = label(m) + (state.units[m] ? "<br>(" + state.units[m] + ")" : "");
      panel.layout["yaxis" + n].type = state.boxLog ? "log" : "linear";
      var anyValues = false;
      state.groups.forEach(function (g) {
        var ids = state.profiles.filter(function (id) {
          var cell = state.wide[id][m];
          return groupOfProfile(id) === g && cell && cell.value !== null;
        });
        if (ids.length === 0) {
          return;
        }
        anyValues = true;
        traces.push({
          type: "box", y: ids.map(function (id) { return state.wide[id][m].value; }), text: ids,
          name: grouped() ? groupName(g) : "All", xaxis: "x" + n, yaxis: "y" + n,
          marker: { color: groupColor(g), size: 5 }, line: { color: groupColor(g) },
          boxpoints: "all", jitter: 0.4, pointpos: 0, boxmean: false,
          showlegend: i === 0 && grouped(), legendgroup: g,
          hovertemplate: "%{text}: %{y}<extra></extra>"
        });
      });
      if (!anyValues) {
        // A box of nothing renders as NaN paths; say so instead.
        var a = panel.layout.annotations[i];
        panel.layout.annotations.push({
          xref: "paper", yref: "paper", x: a.x, y: a.y - 80 / panel.layout.height, xanchor: "center", showarrow: false,
          text: "No values available", font: { size: 12, color: c.muted }
        });
        traces.push({ type: "scatter", x: [0], y: [0], xaxis: "x" + n, yaxis: "y" + n, mode: "markers", marker: { opacity: 0 }, hoverinfo: "skip", showlegend: false });
      }
    });
    var layout = theme.layout({});
    Object.keys(panel.layout).forEach(function (k) { layout[k] = panel.layout[k]; });
    layout.showlegend = grouped();
    layout.legend = { orientation: "h", y: -0.08, title: { text: (viewDef() || {}).label || "" } };
    var dropped = 0;
    if (state.boxLog) {
      sel.forEach(function (m) {
        state.profiles.forEach(function (id) {
          var cell = state.wide[id][m];
          if (cell && cell.value !== null && cell.value <= 0) { dropped += 1; }
        });
      });
    }
    els.boxNote.textContent = dropped
      ? dropped + " zero or negative value" + (dropped === 1 ? " is" : "s are") + " not shown on the log scale."
      : "";
    layout.font = { family: layout.font.family, color: c.fg, size: 12 };
    theme.draw(els.boxChart, traces, layout, { figure: "results-boxplots" });
  }

  // ---- shell ------------------------------------------------------------

  // The analysis call exactly as it ran, then the tables on screen in base R.
  function renderCode() {
    var base = (state.results && state.results.code) || "# run the analysis to generate code";
    var cols = [].concat((state.results && state.results.groupBy) || []);
    var keys = ["profile_id"].concat(cols).map(function (c) { return '"' + c + '"'; });
    var idvar = cols.length ? "c(" + keys.join(", ") + ")" : '"profile_id"';
    var lines = [
      "",
      "",
      "# One row per profile and parameter (long format), observed-only estimand",
      "res <- as.data.frame(fit)",
      "res <- res[res$estimand == \"observed_only\", ]",
      "",
      "# Wide table: one row per profile, one column per parameter",
      "wide <- reshape(res[, c(" + keys.join(", ") + ", \"metric\", \"value\")],",
      "                idvar = " + idvar + ", timevar = \"metric\", direction = \"wide\")",
      "names(wide) <- sub(\"^value\\\\.\", \"\", names(wide))",
      ""
    ];
    if (cols.length) {
      var view = viewDef();
      var by = viewCols();
      var byText = by.length === 0 ? "character(0)" : by.length === 1 ? '"' + by[0] + '"' : "c(" + by.map(function (c) { return '"' + c + '"'; }).join(", ") + ")";
      lines = lines.concat([
        "# Summary statistics by " + (view ? view.label : "all profiles") + " (the Summary tab): one row per",
        "# group, parameter and estimand, from the same code as the CLI and MCP server.",
        "# The parameters above are calculated once; the view only chooses the grouping.",
        "summary(fit, by = " + byText + ")"
      ]);
    } else {
      lines = lines.concat([
        "# Summary statistics per parameter",
        "summary_stats <- t(sapply(wide[-1], function(x) {",
        "  x <- x[is.finite(x)]",
        "  c(n = length(x), mean = mean(x), sd = sd(x), cv_pct = 100 * sd(x) / mean(x),",
        "    median = median(x), min = min(x), max = max(x),",
        "    geo_mean = exp(mean(log(x[x > 0]))))",
        "}))",
        "summary_stats"
      ]);
    }
    codeBlock.set(base + lines.join("\n"));
  }

  function renderNotes() {
    els.notes.innerHTML = "";
    if (state.results && state.results.dataVersion !== undefined && state.results.dataVersion !== window.opncaDataVersion) {
      var stale = el("div", "banner banner-warn");
      stale.appendChild(document.createTextNode("The data, column mapping or exclusions changed after this analysis ran, so these results may be out of date. "));
      var again = el("button", "ghost small-button", "Run it again");
      again.type = "button";
      again.addEventListener("click", function () { window.opncaShowView("codegen"); });
      stale.appendChild(again);
      els.notes.appendChild(stale);
    }
    var missing = [];
    state.metrics.forEach(function (m) {
      var n = state.profiles.filter(function (id) {
        var cell = state.wide[id][m];
        return !cell || cell.value === null;
      }).length;
      if (n > 0) {
        missing.push(n + " profile" + (n === 1 ? "" : "s") + " without " + label(m));
      }
    });
    if (missing.length) {
      els.notes.appendChild(el("div", "banner banner-warn", "Some values are not available: " + missing.slice(0, 4).join("; ").replace(/\.$/, "") +
        (missing.length > 4 ? "; and more" : "") + ". Hover a dash in the table for the reason."));
    }
    if (state.hiddenEstimands > 0) {
      els.notes.appendChild(el("div", "banner", "Showing the observed-only estimand; " + state.hiddenEstimands + " model-assisted or imputed rows are not shown here."));
    }
  }

  function renderPane() {
    if (!state.results) {
      return;
    }
    if (state.pane === "params") { renderParams(); }
    else if (state.pane === "summary") { renderSummary(); }
    else if (state.pane === "profiles") { renderProfiles(); }
    else { renderBoxes(); }
  }

  function showPane(name) {
    state.pane = name;
    els.tabs.forEach(function (tab) {
      var on = tab.getAttribute("data-pane") === name;
      tab.setAttribute("aria-selected", String(on));
      document.getElementById("rs-pane-" + tab.getAttribute("data-pane")).hidden = !on;
    });
    renderPane();
  }

  function render() {
    var has = !!state.results;
    els.empty.hidden = has;
    els.body.hidden = !has;
    if (!has) {
      return;
    }
    var ran = state.results.ranAt ? new Date(state.results.ranAt) : null;
    els.meta.textContent = state.profiles.length + " profiles · " + state.metrics.length + " parameters" +
      (ran ? " · run at " + ran.toLocaleTimeString() : "");
    renderNotes();
    renderCode();
    showPane(state.pane);
  }

  function clearResults() {
    state.results = null;
    state.metrics = [];
    state.profiles = [];
    state.wide = {};
    state.units = {};
    state.raw = null;
    state.groups = [];
    state.view = "none";
    state.views = [];
    state.rowGroups = {};
    render();
  }

  async function setResults(results) {
    if (!results) {
      clearResults();
      return;
    }
    prepare(results);
    try {
      await fetchRaw();
    } catch (err) {
      state.raw = null;
      window.opncaSetStatus("Could not load profiles for the plots: " + err.message, true);
    }
    renderGroupPicker();
    updateGroups();
    render();
  }

  els.tabs.forEach(function (tab) {
    tab.addEventListener("click", function () { showPane(tab.getAttribute("data-pane")); });
    tab.addEventListener("keydown", function (e) {
      var i = els.tabs.indexOf(tab);
      var move = e.key === "ArrowRight" ? 1 : e.key === "ArrowLeft" ? -1 : 0;
      if (move) {
        e.preventDefault();
        var nextTab = els.tabs[(i + move + els.tabs.length) % els.tabs.length];
        nextTab.focus();
        showPane(nextTab.getAttribute("data-pane"));
      }
    });
  });
  // Switching the view re-draws everything from the run already held: no calculation, and
  // the results do not become out of date.
  els.group.addEventListener("change", function () {
    state.view = els.group.value;
    updateGroups();
    renderCode();
    renderPane();
    document.dispatchEvent(new CustomEvent("opnca:groupview", { detail: { view: state.view } }));
  });
  els.filter.addEventListener("input", function () {
    state.filter = els.filter.value;
    renderParams();
  });
  els.plotButtons.forEach(function (button) {
    button.addEventListener("click", function () {
      state.plot = button.getAttribute("data-plot");
      els.plotButtons.forEach(function (b) { b.setAttribute("aria-pressed", String(b === button)); });
      renderProfiles();
    });
  });
  els.boxLog.addEventListener("click", function () {
    state.boxLog = !state.boxLog;
    els.boxLog.setAttribute("aria-pressed", String(state.boxLog));
    renderBoxes();
  });
  els.log.addEventListener("click", function () {
    state.log = !state.log;
    els.log.setAttribute("aria-pressed", String(state.log));
    renderProfiles();
  });
  // Through renderProfiles, which also handles "the points are not there (any more)".
  els.prev.addEventListener("click", function () { state.gridPage -= 1; renderProfiles(); });
  els.next.addEventListener("click", function () { state.gridPage += 1; renderProfiles(); });

  F.meanControls(els.meanControls, "rs-mean");
  document.addEventListener("opnca:mean-settings", function () {
    if (state.plot === "mean" && state.pane === "profiles" && state.results) { renderProfiles(); }
  });

  document.addEventListener("opnca:results", function (event) { setResults(event.detail); });
  // Exclusions, mapping or data moved: refresh the plotted points and say so.
  document.addEventListener("opnca:dataversion", async function () {
    if (!state.results) { return; }
    try { await fetchRaw(); } catch (err) { state.raw = null; }
    updateGroups();
    renderNotes();
    renderPane();
  });
  document.addEventListener("opnca:view", function (event) {
    if (event.detail.view === "results") {
      renderPane();
    }
  });
  document.addEventListener("opnca:theme", function () {
    if (state.results && !document.getElementById("panel-results").hidden) {
      renderPane();
    }
  });
  if (window.opncaResults) {
    setResults(window.opncaResults);
  }
})();
