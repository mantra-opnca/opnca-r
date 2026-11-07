// "Compare models" for FIM profile mode: the ranked candidates as a decision,
// not a wall of numbers. Built only from what opnca_fim() returns per
// candidate (criteria, condition number, RSE, identifiability, convergence);
// the engine returns a fitted curve for the winning structure alone, so this
// view never draws a curve for any other structure.
window.opncaFimCompare = (function () {
  var MAX_SELECTED = 4;
  var CRITERIA = [
    { key: "aic", label: "AIC" },
    { key: "bic", label: "BIC" },
    { key: "gic", label: "GIC" },
    { key: "deviance", label: "Deviance" }
  ];
  var STATUS_TONE = { WellIdentified: "ok", WeaklyIdentified: "warn", Overparameterized: "danger", RankDeficient: "danger" };

  function num(x) {
    return typeof x === "number" && isFinite(x) ? x : null;
  }

  function statusLabel(status) {
    return String(status || "unknown").replace(/([a-z])([A-Z])/g, "$1 $2").toLowerCase().replace(/^./, function (c) { return c.toUpperCase(); });
  }

  function tone(status) {
    return STATUS_TONE[status] || "muted";
  }

  function fmt(x, digits) {
    if (x === null || x === undefined || !isFinite(x)) { return "—"; }
    var ax = Math.abs(x);
    if (ax !== 0 && (ax >= 1e5 || ax < 1e-3)) { return x.toExponential(1); }
    var text = Number(x).toPrecision(digits || 4);
    return text.indexOf("e") === -1 && text.indexOf(".") !== -1 ? text.replace(/\.?0+$/, "") : text;
  }

  function el(tag, className, text) {
    var node = document.createElement(tag);
    if (className) { node.className = className; }
    if (text !== undefined) { node.textContent = text; }
    return node;
  }

  function prepare(rows) {
    return (rows || []).map(function (r, i) {
      return {
        rank: num(r.rank) === null ? i + 1 : r.rank,
        structure: String(r.structure),
        deviance: num(r.deviance), residual_se: num(r.residual_se),
        aic: num(r.aic), bic: num(r.bic), gic: num(r.gic),
        cond: num(r.condition_number), rse: num(r.max_rse_pct),
        status: r.identifiability_status, converged: r.converged !== false
      };
    });
  }

  // Sentence that says what a reader should take away, computed from the rows.
  function insight(rows, criterion) {
    var label = CRITERIA.filter(function (c) { return c.key === criterion; })[0].label;
    var usable = rows.filter(function (r) { return r.converged && r[criterion] !== null; });
    if (usable.length === 0) { return "No candidate converged, so there is nothing to compare."; }
    usable.sort(function (a, b) { return a[criterion] - b[criterion]; });
    var best = usable[0];
    var detail = best.cond !== null && best.rse !== null
      ? " (condition number " + fmt(best.cond, 2) + ", largest RSE " + fmt(best.rse, 3) + "%)" : "";
    if (best.status === "WellIdentified") {
      return "The best structure by " + label + " is " + best.structure + ", and it is well identified" + detail + ".";
    }
    var sound = usable.filter(function (r) { return r.status === "WellIdentified"; })[0];
    var head = "The best structure by " + label + " is " + best.structure + ", which is flagged " +
      statusLabel(best.status).toLowerCase() + detail + ". ";
    if (!sound) { return head + "No converged candidate is well identified."; }
    return head + "The best well-identified structure is " + sound.structure + " (rank " + sound.rank + "), " +
      fmt(sound[criterion] - best[criterion], 4) + " higher on " + label + ".";
  }

  function build(body, result, options) {
    var opts = options || {};
    var all = prepare(result.ranked_candidates);
    var state = { criterion: "aic", convergedOnly: true, wellOnly: false, group: true, selected: [], sortKey: null, asc: true, open: {}, showAll: false };
    var TABLE_ROWS = 15;
    var theme = window.opncaPlotTheme;
    var root = el("div", "fim-compare");
    body.appendChild(root);

    var insightEl = el("p", "fim-insight");
    insightEl.setAttribute("aria-live", "polite");
    root.appendChild(insightEl);

    // Controls
    var controls = el("div", "fim-controls");
    var critLabel = el("label", null, "Compare by ");
    var critSelect = el("select");
    CRITERIA.forEach(function (c) {
      var o = el("option", null, c.label);
      o.value = c.key;
      critSelect.appendChild(o);
    });
    critLabel.appendChild(critSelect);
    controls.appendChild(critLabel);
    function toggle(text, key, checked) {
      var label = el("label", "chip-toggle");
      var box = document.createElement("input");
      box.type = "checkbox";
      box.checked = checked;
      label.appendChild(box);
      label.appendChild(el("span", null, text));
      box.addEventListener("change", function () { state[key] = box.checked; render(); });
      controls.appendChild(label);
    }
    toggle("Converged only", "convergedOnly", state.convergedOnly);
    toggle("Well identified only", "wellOnly", state.wellOnly);
    toggle("Group equivalent fits", "group", state.group);
    root.appendChild(controls);
    critSelect.addEventListener("change", function () { state.criterion = critSelect.value; state.sortKey = null; render(); });

    var chips = el("div", "fim-selected");
    chips.setAttribute("aria-live", "polite");
    root.appendChild(chips);
    var capNote = el("p", "fim-cap-note");
    capNote.setAttribute("role", "status");
    capNote.hidden = true;
    root.appendChild(capNote);

    var paramHost = el("div", "table-scroll fim-params");
    root.appendChild(paramHost);

    var grid = el("div", "fim-compare-grid");
    var barHost = el("div", "rs-chart fim-mini-chart");
    var scatterHost = el("div", "rs-chart fim-mini-chart");
    grid.appendChild(barHost);
    grid.appendChild(scatterHost);
    root.appendChild(grid);
    root.appendChild(el("p", "muted small",
      "Lower is better. Colour and the label show how well the parameters are identified; a structure can win on " +
      "fit and still be unreliable. Marked models are drawn as dotted curves on the plot above."));
    var tableHost = el("div", "table-scroll fim-compare-table");
    root.appendChild(tableHost);

    function visibleRows() {
      var rows = all.filter(function (r) {
        if (state.convergedOnly && !r.converged) { return false; }
        if (state.wellOnly && r.status !== "WellIdentified") { return false; }
        return r[state.criterion] !== null;
      });
      rows.sort(function (a, b) { return a[state.criterion] - b[state.criterion] || a.rank - b.rank; });
      return rows;
    }

    // Structures that fit identically (same deviance and AIC) are one model as far as the data can tell.
    function groups(rows) {
      if (!state.group) {
        return rows.map(function (r) { return { rep: r, members: [r] }; });
      }
      var seen = {};
      var out = [];
      rows.forEach(function (r) {
        var key = (r.deviance === null ? "x" : r.deviance.toFixed(6)) + "|" + (r.aic === null ? "x" : r.aic.toFixed(6));
        if (seen[key]) { seen[key].members.push(r); } else { seen[key] = { rep: r, members: [r] }; out.push(seen[key]); }
      });
      return out;
    }

    function isSelected(structure) {
      return state.selected.indexOf(structure) !== -1;
    }

    function select(structure) {
      var at = state.selected.indexOf(structure);
      capNote.hidden = true;
      if (at !== -1) {
        state.selected.splice(at, 1);
      } else if (state.selected.length >= MAX_SELECTED) {
        var capMessage = "You can compare up to " + MAX_SELECTED + " models at a time. Remove one first.";
        capNote.textContent = capMessage;
        capNote.hidden = false;
        window.opncaSetStatus(capMessage);
        return;
      } else {
        state.selected.push(structure);
      }
      if (typeof opts.onSelectionChange === "function") { opts.onSelectionChange(state.selected.slice()); }
      render();
    }

    function shortName(s) {
      return s.length > 44 ? s.slice(0, 41) + "…" : s;
    }

    function colorFor(status, c) {
      var t = tone(status);
      return t === "ok" ? c.ok : t === "warn" ? c.warn : t === "danger" ? c.danger : c.muted;
    }

    function drawBars(gs, best) {
      var c = theme.colors();
      var top = gs.slice(0, 10);
      var crit = state.criterion;
      theme.draw(barHost, [{
        type: "bar", orientation: "h",
        y: top.map(function (g) { return shortName(g.rep.structure) + "  ·  " + statusLabel(g.rep.status); }),
        x: top.map(function (g) { return g.rep[crit] - best; }),
        customdata: top.map(function (g) { return g.rep.structure; }),
        marker: {
          color: top.map(function (g) { return colorFor(g.rep.status, c); }),
          line: { width: top.map(function (g) { return isSelected(g.rep.structure) ? 3 : 0; }), color: c.fg }
        },
        hovertemplate: "%{customdata}<br>difference from best: %{x:.3g}<extra></extra>"
      }], theme.layout({
        title: { text: "Difference from the best (top " + top.length + ")", font: { size: 13 } },
        xaxis: { title: "Δ " + CRITERIA.filter(function (k) { return k.key === crit; })[0].label },
        yaxis: { title: { text: "" }, autorange: "reversed", automargin: true },
        margin: { t: 40, r: 16, b: 50, l: 16 }, showlegend: false, height: 340
      }), { figure: "fim-compare-bars" });
      bindClick(barHost, "bar");
    }

    function drawScatter(gs) {
      var c = theme.colors();
      // The best 25 groups: a handful of hopeless fits (AIC in the hundreds of thousands) would flatten everything else.
      var pts = gs.slice(0, 25).filter(function (g) { return g.rep.cond !== null && g.rep.cond > 0; });
      var crit = state.criterion;
      var statuses = [];
      pts.forEach(function (g) { if (statuses.indexOf(g.rep.status) === -1) { statuses.push(g.rep.status); } });
      var traces = statuses.map(function (s) {
        var mine = pts.filter(function (g) { return g.rep.status === s; });
        return {
          type: "scatter", mode: "markers", name: statusLabel(s),
          x: mine.map(function (g) { return g.rep.cond; }),
          y: mine.map(function (g) { return g.rep[crit]; }),
          customdata: mine.map(function (g) { return g.rep.structure; }),
          text: mine.map(function (g) { return g.rep.structure; }),
          marker: {
            color: colorFor(s, c),
            size: mine.map(function (g) { return g.rep.rse === null ? 8 : Math.max(7, Math.min(22, 4 + Math.sqrt(g.rep.rse) * 2)); }),
            line: { width: mine.map(function (g) { return isSelected(g.rep.structure) ? 3 : 1; }), color: c.fg }
          },
          hovertemplate: "%{text}<br>condition number %{x:.3g}<br>" + crit.toUpperCase() + " %{y:.4g}<extra></extra>"
        };
      });
      theme.draw(scatterHost, traces, theme.layout({
        title: { text: "Fit against identifiability, best 25 (marker size: largest RSE)", font: { size: 13 } },
        xaxis: { title: "Condition number (log)", type: "log" },
        yaxis: { title: CRITERIA.filter(function (k) { return k.key === crit; })[0].label },
        margin: { t: 40, r: 16, b: 50, l: 64 }, legend: { orientation: "h", y: -0.3 }, height: 340
      }), { figure: "fim-compare-scatter" });
      bindClick(scatterHost, "scatter");
    }

    function bindClick(host, kind) {
      if (host._fimBound || !host.on) { return; }
      host._fimBound = true;
      host.on("plotly_click", function (event) {
        var p = event && event.points && event.points[0];
        if (p && p.customdata) { select(p.customdata); }
      });
    }

    // Parameter estimates of the marked models side by side (estimate and its RSE%).
    function renderParams() {
      paramHost.innerHTML = "";
      if (state.selected.length === 0 || typeof opts.parametersFor !== "function") { return; }
      var per = state.selected.map(function (s) { return { name: s, rows: opts.parametersFor(s) }; });
      var names = [];
      per.forEach(function (p) { (p.rows || []).forEach(function (r) { if (names.indexOf(r.parameter) === -1) { names.push(r.parameter); } }); });
      var table = el("table");
      var head = el("tr");
      head.appendChild(el("th", null, "Parameter"));
      per.forEach(function (p) { head.appendChild(el("th", null, shortName(p.name))); });
      var thead = el("thead");
      thead.appendChild(head);
      table.appendChild(thead);
      var tbody = el("tbody");
      names.forEach(function (name) {
        var tr = el("tr");
        tr.appendChild(el("td", null, name));
        per.forEach(function (p) {
          var hit = (p.rows || []).filter(function (r) { return r.parameter === name; })[0];
          var text = !p.rows ? "fitting…" : hit ? fmt(num(hit.estimate), 4) + (num(hit.rse_pct) !== null ? " (" + fmt(hit.rse_pct, 3) + "%)" : "") : "—";
          tr.appendChild(el("td", "cell-numeric", text));
        });
        tbody.appendChild(tr);
      });
      table.appendChild(tbody);
      paramHost.appendChild(el("p", "muted small", "Parameter estimates of the marked models (RSE % in brackets)."));
      paramHost.appendChild(table);
    }

    function renderChips() {
      chips.innerHTML = "";
      if (state.selected.length === 0) {
        chips.appendChild(el("span", "muted small", "Tick up to " + MAX_SELECTED + " models in the table, or click a bar or point, to mark them in both charts."));
        return;
      }
      state.selected.forEach(function (s) {
        var chip = el("span", "subject-chip selected-chip");
        chip.appendChild(el("span", null, shortName(s)));
        var x = el("button", "ghost small-button", "Remove");
        x.type = "button";
        x.setAttribute("aria-label", "Remove " + s + " from the comparison");
        x.addEventListener("click", function () { select(s); });
        chip.appendChild(x);
        chips.appendChild(chip);
      });
    }

    var COLS = [
      { key: "select", label: "Compare" },
      { key: "rank", label: "Rank", numeric: true },
      { key: "structure", label: "Structure" },
      { key: "delta", label: "Δ criterion", numeric: true },
      { key: "aic", label: "AIC", numeric: true },
      { key: "bic", label: "BIC", numeric: true },
      { key: "gic", label: "GIC", numeric: true },
      { key: "residual_se", label: "Residual SE", numeric: true },
      { key: "cond", label: "Condition no.", numeric: true },
      { key: "rse", label: "Max RSE %", numeric: true },
      { key: "status", label: "Identifiability" },
      { key: "converged", label: "Converged" }
    ];

    function renderTable(gs, best) {
      tableHost.innerHTML = "";
      if (gs.length === 0) {
        tableHost.appendChild(el("p", "muted", "No candidates match these filters."));
        return;
      }
      var rows = gs.slice();
      if (state.sortKey) {
        var k = state.sortKey;
        var value = function (g) { return k === "delta" ? g.rep[state.criterion] - best : g.rep[k]; };
        rows.sort(function (a, b) {
          var va = value(a);
          var vb = value(b);
          if (va === null || va === undefined) { return 1; }
          if (vb === null || vb === undefined) { return -1; }
          return (va < vb ? -1 : va > vb ? 1 : 0) * (state.asc ? 1 : -1);
        });
      }
      var total = rows.length;
      if (!state.showAll && total > TABLE_ROWS) { rows = rows.slice(0, TABLE_ROWS); }
      var table = el("table");
      var head = el("tr");
      COLS.forEach(function (col) {
        var th = el("th", col.numeric ? "cell-numeric" : null, col.label + (state.sortKey === col.key ? (state.asc ? " ▲" : " ▼") : ""));
        if (col.key !== "select") {
          th.tabIndex = 0;
          th.setAttribute("role", "button");
          th.setAttribute("aria-label", "Sort by " + col.label);
          var sort = function () {
            state.asc = state.sortKey === col.key ? !state.asc : true;
            state.sortKey = col.key;
            render();
          };
          th.addEventListener("click", sort);
          th.addEventListener("keydown", function (e) { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); sort(); } });
        }
        head.appendChild(th);
      });
      var thead = el("thead");
      thead.appendChild(head);
      table.appendChild(thead);
      var tbody = el("tbody");
      rows.forEach(function (g) {
        var r = g.rep;
        var tr = el("tr");
        if (isSelected(r.structure)) { tr.className = "row-picked"; }
        if (!r.converged) { tr.className += " row-muted"; }
        var cellBox = el("td");
        var box = document.createElement("input");
        box.type = "checkbox";
        box.checked = isSelected(r.structure);
        box.setAttribute("aria-label", "Compare " + r.structure);
        box.addEventListener("change", function () { select(r.structure); });
        cellBox.appendChild(box);
        tr.appendChild(cellBox);
        tr.appendChild(el("td", "cell-numeric", String(r.rank)));
        var nameCell = el("td");
        nameCell.appendChild(document.createTextNode(r.structure));
        if (g.members.length > 1) {
          var open = !!state.open[r.structure];
          var more = el("button", "ghost small-button", "×" + g.members.length);
          more.type = "button";
          more.setAttribute("aria-expanded", String(open));
          more.setAttribute("aria-label", g.members.length + " equivalent fits, " + (open ? "hide" : "show") + " names");
          more.addEventListener("click", function () { state.open[r.structure] = !open; render(); });
          nameCell.appendChild(more);
          if (open) {
            var list = el("ul", "fim-equivalents");
            g.members.forEach(function (m) { list.appendChild(el("li", null, "rank " + m.rank + ": " + m.structure)); });
            nameCell.appendChild(list);
          }
        }
        tr.appendChild(nameCell);
        [r[state.criterion] - best, r.aic, r.bic, r.gic, r.residual_se, r.cond, r.rse].forEach(function (v) {
          tr.appendChild(el("td", "cell-numeric", fmt(v)));
        });
        var statusCell = el("td");
        var t = tone(r.status);
        statusCell.appendChild(el("span", "badge " + (t === "ok" ? "badge-ok" : t === "warn" ? "badge-warn" : t === "danger" ? "badge-error" : ""), statusLabel(r.status)));
        tr.appendChild(statusCell);
        tr.appendChild(el("td", null, r.converged ? "yes" : "no"));
        tbody.appendChild(tr);
      });
      table.appendChild(tbody);
      tableHost.appendChild(table);
      var foot = el("p", "muted small table-cap");
      var filtered = all.length - gs.reduce(function (n, g) { return n + g.members.length; }, 0);
      foot.appendChild(document.createTextNode(
        (total > TABLE_ROWS && !state.showAll ? "Showing the first " + rows.length + " of " + total + " rows. " : "") +
        (filtered > 0 ? filtered + " candidate" + (filtered === 1 ? "" : "s") + " hidden by the filters. " : "")));
      if (total > TABLE_ROWS) {
        var all_ = el("button", "ghost small-button", state.showAll ? "Show fewer" : "Show all " + total);
        all_.type = "button";
        all_.addEventListener("click", function () { state.showAll = !state.showAll; render(); });
        foot.appendChild(all_);
      }
      tableHost.appendChild(foot);
    }

    function render() {
      insightEl.textContent = insight(all, state.criterion);
      var rows = visibleRows();
      var gs = groups(rows);
      var best = rows.length ? rows[0][state.criterion] : 0;
      renderChips();
      renderParams();
      if (gs.length) {
        drawBars(gs, best);
        drawScatter(gs);
      } else {
        theme.clear(barHost);
        theme.clear(scatterHost);
      }
      renderTable(gs, best);
    }

    render();
    return { getSelected: function () { return state.selected.slice(); }, redraw: render };
  }

  return { build: build, insight: insight, prepare: prepare };
})();
