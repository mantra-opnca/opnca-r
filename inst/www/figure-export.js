// Figure export, shared by every view that draws a chart (opnca-r#50).
//
// Every chart drawn through opncaPlotTheme.draw(el, traces, layout, { figure: id }) is
// cached here as a figure (its traces and layout, as they are on screen) and gets an
// "Export figure" control beside it. The Export view lists the same figures, so a
// figure can be taken away from where it is drawn or chosen there, and written into a
// saved run. Files are always dark-on-white at a fixed size, whatever the app theme.
//
// The mean concentration-time figure is different: its table is computed in R (the
// authority for the time basis, statistic and BLQ treatment), and the choices live
// here so Results and Export share one set (meanSettings).
window.opncaFigures = (function () {
  var theme = window.opncaPlotTheme;
  // The unit labels of the run on screen (not the live inputs), for chart axis titles.
  function runUnits() {
    var r = window.opncaResults;
    return r && r.config && r.config.units ? r.config.units : null;
  }

  // The figures the app can draw, whether or not they have been drawn yet: the Export
  // view lists the others as "not drawn yet" and says where to draw them. `listed: false`
  // keeps a figure out of the Export list when the Export view builds its own version.
  var CATALOG = [
    { id: "profiles-overview", label: "Profiles view: all profiles", where: "Profiles" },
    { id: "profile-detail", label: "Profiles view: one profile with its terminal fit", where: "Profiles (select one profile)" },
    { id: "results-overlay", label: "Results: profile overlay", where: "Results > Profiles > Overlay" },
    { id: "results-mean", label: "Results: mean concentration-time", where: "Results > Profiles", listed: false },
    { id: "results-grid", label: "Results: profile grid (current page)", where: "Results > Profiles > Grid" },
    { id: "results-boxplots", label: "Results: boxplots of the chosen parameters", where: "Results > Boxplots" },
    { id: "outliers-review", label: "Outliers: review chart", where: "Outliers" },
    { id: "morphometry-profile", label: "Morphometry: fitted and observed profile", where: "Morphometry" },
    { id: "fim-cohort", label: "Fisher information: cohort candidates", where: "Fisher information" },
    { id: "fim-profile", label: "Fisher information: fitted profile", where: "Fisher information (one profile)" },
    { id: "fim-winners", label: "Fisher information: subject winners", where: "Fisher information" },
    { id: "fim-compare-bars", label: "Compare models: difference from best", where: "Fisher information > Compare models" },
    { id: "fim-compare-scatter", label: "Compare models: condition number against criterion", where: "Fisher information > Compare models" },
    { id: "dose-power", label: "Dose proportionality: power model", where: "Dose proportionality" },
    { id: "dose-normalized", label: "Dose proportionality: dose-normalised exposure", where: "Dose proportionality" },
    { id: "dose-elasticity", label: "Dose proportionality: local elasticity", where: "Dose proportionality" },
    { id: "be-forest", label: "Bioequivalence: ratio and interval against the limits", where: "Bioequivalence" }
  ];
  var figures = {};
  CATALOG.forEach(function (f) { figures[f.id] = { id: f.id, label: f.label, where: f.where, listed: f.listed !== false, spec: null }; });

  var INK = "#1b2433";

  function clone(x) {
    return JSON.parse(JSON.stringify(x));
  }

  function slug(text) {
    return String(text).toLowerCase().replace(/[^a-z0-9_-]+/g, "-").replace(/^-+|-+$/g, "").slice(0, 60) || "figure";
  }

  function stamp() {
    var d = new Date();
    var p = function (n) { return (n < 10 ? "0" : "") + n; };
    return d.getFullYear() + p(d.getMonth() + 1) + p(d.getDate());
  }

  function changed() {
    document.dispatchEvent(new CustomEvent("opnca:figures"));
  }

  // ---- publication render -----------------------------------------------

  function inkAxis(axis) {
    var title = typeof (axis || {}).title === "string" ? { text: axis.title } : ((axis || {}).title || {});
    return Object.assign({}, axis, {
      gridcolor: "#e3e8ef", linecolor: INK, zerolinecolor: "#c9d1dc", tickcolor: INK,
      tickfont: Object.assign({}, (axis || {}).tickfont, { color: INK }),
      title: Object.assign({}, title, { font: Object.assign({}, title.font, { color: INK }) })
    });
  }

  // A figure drawn in the dark theme names light text, grid and border colours: swap the
  // theme's own colours for their dark-on-white counterparts, wherever they occur in the spec.
  function forPaper(spec) {
    if (!spec.colors) { return { traces: spec.traces, layout: spec.layout || {} }; }
    var swaps = [[spec.colors.fg, INK], [spec.colors.muted, "#5b6577"], [spec.colors.border, "#c9d1dc"], [spec.colors.surface, "#ffffff"]];
    var text = JSON.stringify({ traces: spec.traces, layout: spec.layout || {} });
    swaps.forEach(function (pair) {
      if (pair[0] && pair[0] !== pair[1]) { text = text.split(JSON.stringify(pair[0])).join(JSON.stringify(pair[1])); }
    });
    return JSON.parse(text);
  }

  // Draw a figure off-screen at a fixed size (so the file does not depend on the
  // window), hand the plot to `use`, and clean up.
  async function render(given, use) {
    var host = null;
    var spec = forPaper(given);
    try {
      host = document.createElement("div");
      host.style.cssText = "position:fixed;left:-10000px;top:0;width:1000px;height:600px";
      document.body.appendChild(host);
      var layout = theme.layout(Object.assign({ width: 1000, height: 600 }, clone(spec.layout || {})));
      layout.width = 1000;
      layout.height = 600;
      layout.margin = { l: 80, r: 30, t: 30, b: 90 };
      // Files are for documents and slides: always dark-on-white, whatever the app theme.
      layout.paper_bgcolor = "#ffffff";
      layout.plot_bgcolor = "#ffffff";
      layout.font = Object.assign({}, layout.font, { color: INK });
      layout.legend = Object.assign({}, layout.legend, { font: Object.assign({}, (layout.legend || {}).font, { color: INK }) });
      Object.keys(layout).forEach(function (key) {
        if (/^[xy]axis\d*$/.test(key)) { layout[key] = inkAxis(layout[key]); }
      });
      ["xaxis", "yaxis"].forEach(function (axis) { layout[axis] = inkAxis(layout[axis]); });
      (layout.annotations || []).forEach(function (a) { a.font = Object.assign({}, a.font, { color: INK }); });
      await window.Plotly.newPlot(host, clone(spec.traces), layout, { staticPlot: true });
      return await use(host);
    } finally {
      if (host && host.parentNode) {
        try { window.Plotly.purge(host); } catch (e) { /* already gone */ }
        host.parentNode.removeChild(host);
      }
    }
  }

  function options(format) {
    return { format: format, width: 1000, height: 600, scale: format === "png" ? 2 : 1 };
  }

  // The base64 body of the figure as a PNG or SVG file (what a saved run carries).
  async function toBase64(spec, format) {
    var url = await render(spec, function (host) { return window.Plotly.toImage(host, options(format)); });
    return url.indexOf("base64,") !== -1
      ? url.slice(url.indexOf("base64,") + 7)
      : btoa(unescape(encodeURIComponent(decodeURIComponent(url.slice(url.indexOf(",") + 1)))));
  }

  function download(spec, format, name) {
    return render(spec, function (host) {
      return window.Plotly.downloadImage(host, Object.assign(options(format), { filename: name }));
    });
  }

  // ---- registry ---------------------------------------------------------

  // Called by plotTheme.draw: remember what the chart shows now, and give its element
  // an export control (once per element; the control follows whatever figure the
  // element currently holds).
  function observe(el, traces, layout, id) {
    var figure = figures[id];
    if (!figure) {
      figure = figures[id] = { id: id, label: id, where: "", listed: true, spec: null };
    }
    try {
      figure.spec = { traces: clone(traces), layout: clone(layout || {}), colors: theme.colors() };
    } catch (e) {
      figure.spec = null;
    }
    figure.el = el;
    el._opncaFigure = id;
    ensureBar(el);
    el._opncaFigureBar.hidden = false;
    var button = el._opncaFigureBar.querySelector("button");
    button.title = "Download " + figure.label + " as a publication-size image (white background)";
    button.setAttribute("aria-label", "Export figure: " + figure.label);
    changed();
  }

  // The chart was emptied (plotTheme.clear): nothing to export from this element now.
  function cleared(el) {
    var id = el._opncaFigure;
    el._opncaFigure = null;
    if (el._opncaFigureBar) { el._opncaFigureBar.hidden = true; }
    if (id && figures[id]) { figures[id].spec = null; changed(); }
  }

  function ensureBar(el) {
    if (el._opncaFigureBar || !el.parentNode) { return; }
    var bar = document.createElement("div");
    bar.className = "fig-export-bar";
    var button = document.createElement("button");
    button.type = "button";
    button.className = "ghost small-button";
    button.textContent = "Export figure";
    var select = document.createElement("select");
    select.className = "small-select";
    select.setAttribute("aria-label", "Image format for this figure");
    [["png", "PNG"], ["svg", "SVG"]].forEach(function (f) {
      var o = document.createElement("option");
      o.value = f[0];
      o.textContent = f[1];
      select.appendChild(o);
    });
    var note = document.createElement("span");
    note.className = "muted small";
    note.setAttribute("aria-live", "polite");
    button.addEventListener("click", async function () {
      var figure = figures[el._opncaFigure];
      if (!figure || !figure.spec) { return; }
      button.disabled = true;
      note.textContent = "";
      try {
        await download(figure.spec, select.value, "opnca-" + slug(figure.id) + "-" + stamp());
        note.textContent = "Downloaded.";
      } catch (err) {
        note.textContent = "Could not create the figure: " + err.message;
      } finally {
        button.disabled = false;
      }
    });
    bar.appendChild(button);
    bar.appendChild(select);
    bar.appendChild(note);
    el.parentNode.insertBefore(bar, el.nextSibling);
    el._opncaFigureBar = bar;
  }

  // A figure can be exported while its chart is still on the page and drawn (a view that
  // empties or purges a chart without theme.clear() leaves no `data` on the element).
  function live(f) {
    return !!(f.spec && f.el && f.el.isConnected && f.el.data);
  }

  function list() {
    return Object.keys(figures).map(function (id) { return figures[id]; })
      .filter(function (f) { return f.listed; })
      .map(function (f) { return { id: f.id, label: f.label, where: f.where, available: live(f) }; });
  }

  function spec(id) {
    return figures[id] && live(figures[id]) ? figures[id].spec : null;
  }

  // ---- mean concentration-time ------------------------------------------

  // The choices of a mean figure. The time basis starts unset: R refuses to compute a
  // mean without it, and a saved run states it. Shared by Results and Export.
  var mean = { time_basis: "", statistic: "arithmetic", error: "sd" };
  var TIME_BASIS = [["", "choose..."], ["actual", "Actual time"], ["nominal", "Nominal time"]];
  var STATISTIC = [["arithmetic", "Arithmetic mean"], ["geometric", "Geometric mean"]];
  var ERROR = [["sd", "SD"], ["se", "SE"], ["none", "None"]];

  function meanSettings() {
    return Object.assign({}, mean);
  }

  function meanReady() {
    return mean.time_basis !== "";
  }

  function meanProblem() {
    return meanReady() ? "" : "Choose the time the mean is taken over (actual or nominal time) before the mean concentration-time figure can be drawn.";
  }

  function nominalMapped() {
    var m = window.opncaMapping ? window.opncaMapping() : {};
    return !!m.nominal_time;
  }

  // Three selects bound to the shared settings. Every instance follows the others.
  function meanControls(container, idPrefix) {
    container.innerHTML = "";
    var selects = {};
    [["time_basis", "Time basis", TIME_BASIS], ["statistic", "Statistic", STATISTIC], ["error", "Error", ERROR]].forEach(function (def) {
      var wrap = document.createElement("label");
      wrap.className = "mean-control";
      wrap.appendChild(document.createTextNode(def[1] + " "));
      var select = document.createElement("select");
      select.id = idPrefix + "-" + def[0].replace("_", "-");
      def[2].forEach(function (o) {
        var option = document.createElement("option");
        option.value = o[0];
        option.textContent = o[1];
        select.appendChild(option);
      });
      select.addEventListener("change", function () {
        mean[def[0]] = select.value;
        document.dispatchEvent(new CustomEvent("opnca:mean-settings"));
      });
      wrap.appendChild(select);
      container.appendChild(wrap);
      selects[def[0]] = select;
    });
    function sync() {
      Object.keys(selects).forEach(function (k) { selects[k].value = mean[k]; });
      var nominal = Array.prototype.filter.call(selects.time_basis.options, function (o) { return o.value === "nominal"; })[0];
      nominal.disabled = !nominalMapped();
      nominal.title = nominal.disabled ? "Map a nominal time column on the Data view to use it" : "";
      if (nominal.disabled && mean.time_basis === "nominal") {
        mean.time_basis = "";
        selects.time_basis.value = "";
      }
    }
    document.addEventListener("opnca:mean-settings", sync);
    document.addEventListener("opnca:mapping", sync);
    document.addEventListener("opnca:schema", sync);
    sync();
    return { sync: sync };
  }

  // The mean table of a run: POST /api/v1/dataset/mean-profiles with the run's own
  // request (columns, BLQ rules, grouping) plus the three choices and the view.
  async function fetchMean(results, viewId) {
    var body = Object.assign({}, results.config || {}, mean, { grouping_view: viewId });
    return await window.opncaApi.postJson("/api/v1/dataset/mean-profiles", body);
  }

  function meanSettingsText(table) {
    var s = meanSettings();
    var basis = s.time_basis === "nominal" ? "nominal time" : "actual time";
    var stat = s.statistic === "geometric" ? "geometric mean" : "mean";
    var err = { sd: s.statistic === "geometric" ? "geometric SD" : "SD", se: "SE", none: "no error bars" }[s.error];
    return stat + ", " + err + ", pooled on " + basis;
  }

  // Traces and layout for the table R returned: one line per group with error bars
  // from `lower` and `upper` (asymmetric for the geometric mean). `colorOf(group)` and
  // `grouped` come from the calling view so colours match its other charts.
  function meanSpec(response, colorOf, grouped, log, legendTitle) {
    var rows = [].concat(response.table || []);
    var groups = [];
    rows.forEach(function (r) { if (groups.indexOf(r.group) === -1) { groups.push(r.group); } });
    if (groups.length === 0) { return null; }
    var traces = groups.map(function (g) {
      var pts = rows.filter(function (r) { return r.group === g && typeof r.mean === "number" && isFinite(r.mean); })
        .sort(function (a, b) { return a.time - b.time; });
      var up = pts.map(function (p) { return typeof p.upper === "number" ? p.upper - p.mean : 0; });
      var down = pts.map(function (p) { return typeof p.lower === "number" ? p.mean - p.lower : 0; });
      var color = colorOf(g);
      return {
        x: pts.map(function (p) { return p.time; }), y: pts.map(function (p) { return p.mean; }),
        error_y: { type: "data", symmetric: false, array: up, arrayminus: down, visible: response.error !== "none", color: color, thickness: 1.2 },
        customdata: pts.map(function (p) { return p.n; }),
        mode: "lines+markers", type: "scatter", name: grouped ? g : "Mean",
        line: { color: color, width: 2 }, marker: { size: 7, color: color },
        hovertemplate: "t=%{x}<br>mean=%{y}<br>n=%{customdata}<extra></extra>"
      };
    });
    var xTitle = theme.axisTitle(response.time_basis === "nominal" ? "Nominal time" : "Time", "time", runUnits());
    return {
      traces: traces,
      layout: {
        xaxis: { title: xTitle }, yaxis: { title: theme.axisTitle("Concentration", "concentration", runUnits()), type: log ? "log" : "linear" },
        showlegend: grouped, legend: legendTitle ? { title: { text: legendTitle } } : {}
      }
    };
  }

  return {
    observe: observe, cleared: cleared, list: list, spec: spec, render: render, toBase64: toBase64,
    download: download, slug: slug, stamp: stamp,
    meanSettings: meanSettings, meanReady: meanReady, meanProblem: meanProblem, meanControls: meanControls,
    fetchMean: fetchMean, meanSpec: meanSpec, meanSettingsText: meanSettingsText
  };
})();
