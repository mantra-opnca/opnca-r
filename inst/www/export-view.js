// Export view: takes the last analysis away as files. Tables (wide, long and
// summary CSV), a publication-size figure (PNG or SVG) and an "analysis
// record" - a JSON description of the run plus an R script that repeats it.
// Everything is built in the browser from the results the engine returned, so
// nothing new is computed here beyond arithmetic already shown on Results.
// A session with a run folder can also save the run on the server, which
// builds those files from the result it holds (R/app-export.R).
(function () {
  var GL = window.opncaGroupingLib;
  var api = window.opncaApi;
  var stats = window.opncaStats;
  var theme = window.opncaPlotTheme;
  // The unit labels of the run on screen (not the live inputs), for chart axis titles.
  function runUnits() {
    var r = window.opncaResults;
    return r && r.config && r.config.units ? r.config.units : null;
  }
  var F = window.opncaFigures;
  var els = {
    empty: document.getElementById("ex-empty"),
    body: document.getElementById("ex-body"),
    stale: document.getElementById("ex-stale"),
    wideInfo: document.getElementById("ex-wide-info"),
    longInfo: document.getElementById("ex-long-info"),
    summaryInfo: document.getElementById("ex-summary-info"),
    fig: document.getElementById("ex-fig"),
    figMetric: document.getElementById("ex-fig-metric"),
    figMetricWrap: document.getElementById("ex-fig-metric-wrap"),
    figScale: document.getElementById("ex-fig-scale"),
    figScaleWrap: document.getElementById("ex-fig-scale-wrap"),
    figFormat: document.getElementById("ex-fig-format"),
    figDrawn: document.getElementById("ex-fig-drawn"),
    figNote: document.getElementById("ex-fig-note"),
    meanControls: document.getElementById("ex-mean-controls"),
    saveMean: document.getElementById("ex-save-mean"),
    saveMeanControls: document.getElementById("ex-save-mean-controls"),
    saveExtra: document.getElementById("ex-save-extra"),
    facts: document.getElementById("ex-facts"),
    code: document.getElementById("ex-code")
  };
  var codeBlock = window.opncaCode.block(els.code, { label: "R script" });
  var record = null;
  var state = { results: null, wide: null, metrics: [], units: {}, profiles: [], extra: {} };
  // The config_id this session saved when it may not replace a saved run (opnca-r#41).
  var savedConfigId = null;
  // The config_id of the last run this session saved, whatever the overwrite setting. Read
  // by the embedding host's "opnca.run.saved" condition (embed.js, opnca-r#63).
  var lastSavedConfigId = null;
  window.opncaRunSaved = function () {
    var r = window.opncaResults;
    return !!(r && r.configId && r.configId === lastSavedConfigId);
  };

  function overwriteAllowed() {
    return !(window.opncaConfig && window.opncaConfig.allow_overwrite === false);
  }

  function isNum(x) {
    return typeof x === "number" && isFinite(x);
  }

  // RFC 4180 quoting. Text cells a spreadsheet would read as a formula
  // (leading = + @) get a leading single quote; numbers, which can be
  // negative, are written as they are.
  function csvCell(value) {
    if (value === null || value === undefined) {
      return "";
    }
    var text = String(value);
    if (typeof value === "string" && /^[=+@\t\r]/.test(text)) {
      text = "'" + text;
    }
    return /[",\r\n]/.test(text) ? '"' + text.replace(/"/g, '""') + '"' : text;
  }

  function toCsv(header, rows) {
    return [header].concat(rows).map(function (row) { return row.map(csvCell).join(","); }).join("\r\n") + "\r\n";
  }

  function download(name, text, type) {
    var blob = new Blob([text], { type: type || "text/csv;charset=utf-8" });
    var url = URL.createObjectURL(blob);
    var a = document.createElement("a");
    a.href = url;
    a.download = name;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    window.setTimeout(function () { URL.revokeObjectURL(url); }, 2000);
  }

  function stamp() {
    var d = new Date();
    var p = function (n) { return (n < 10 ? "0" : "") + n; };
    return d.getFullYear() + p(d.getMonth() + 1) + p(d.getDate());
  }

  function prepare(results) {
    var observed = (results.rows || []).filter(function (r) { return !r.estimand || r.estimand === "observed_only"; });
    var requested = (results.config && results.config.metrics) || [];
    var wide = {};
    var profiles = [];
    var seen = [];
    var units = {};
    var groupCols = [].concat(results.groupBy || []);
    var groupOf = {};
    (results.rows || []).forEach(function (r) {
      if (!groupOf[r.profile_id]) {
        groupOf[r.profile_id] = groupCols.map(function (c) { return r[c] === undefined || r[c] === "" ? null : r[c]; });
      }
    });
    observed.forEach(function (r) {
      if (seen.indexOf(r.metric) === -1) { seen.push(r.metric); }
      if (!wide[r.profile_id]) { wide[r.profile_id] = {}; profiles.push(r.profile_id); }
      wide[r.profile_id][r.metric] = isNum(r.value) ? r.value : null;
      if (r.unit && !units[r.metric]) { units[r.metric] = r.unit; }
    });
    var metrics = requested.filter(function (m) { return seen.indexOf(m) !== -1; });
    seen.forEach(function (m) { if (metrics.indexOf(m) === -1) { metrics.push(m); } });
    state = { results: results, observed: observed, wide: wide, metrics: metrics, units: units, profiles: profiles, groupCols: groupCols, groupOf: groupOf, extra: state.extra || {} };
  }

  // Grouping columns sit after profile_id in every table (empty when missing).
  function wideCsv() {
    var header = ["profile_id"].concat(state.groupCols).concat(state.metrics.map(function (m) {
      return state.units[m] ? m + " (" + state.units[m] + ")" : m;
    }));
    var rows = state.profiles.map(function (id) {
      return [id].concat(state.groupOf[id] || []).concat(state.metrics.map(function (m) { return state.wide[id][m]; }));
    });
    return toCsv(header, rows);
  }

  function longCsv() {
    var rows = state.observed.map(function (r) {
      return [r.profile_id].concat(state.groupOf[r.profile_id] || [])
        .concat([r.metric, isNum(r.value) ? r.value : null, r.unit || "", r.status || ""]);
    });
    return toCsv(["profile_id"].concat(state.groupCols).concat(["metric", "value", "unit", "status"]), rows);
  }

  // ---- grouping view (opnca-r#37) -------------------------------------------

  // The view the Results tab shows (else the run's default): the one the summary download and
  // the figures follow, so every file says what it is grouped by.
  function selectedView() {
    var results = state.results || {};
    var views = results.views || [];
    var id = window.opncaSelectedView ? window.opncaSelectedView() : results.defaultView;
    return views.filter(function (v) { return v.id === id && v.status === "ok"; })[0] ||
      views.filter(function (v) { return v.id === results.defaultView; })[0] ||
      { id: "none", label: "None", kind: "none", columns: [], slug: "all-profiles", status: "ok" };
  }

  function groupOfId(view, id) {
    var map = ((state.results && state.results.profileGroups) || {})[view.id] || {};
    return view.columns.length ? (map[id] !== undefined ? map[id] : "(unknown)") : "All";
  }

  // Groups of a view in the order of its summary, so colours match the Results tab.
  function groupOrder(view) {
    var seen = [];
    var rows = ((state.results && state.results.summaries) || {})[view.id] || [];
    rows.forEach(function (r) {
      var g = view.columns.map(function (c) { return GL.groupLabel(r[c]); }).join(GL.SEP);
      if (seen.indexOf(g) === -1) { seen.push(g); }
    });
    return seen;
  }

  // The package's grouped summary for the selected view (summary(fit, by = <columns>)), every
  // estimand, with the profile and status counts beside the statistics. A leading `grouping`
  // column names the view, so the file stays unambiguous away from its name.
  var GROUP_SUMMARY_COLUMNS = ["metric", "estimand", "sensitivity_index", "sensitivity_shift_log", "unit",
    "n_profiles", "n_contributing", "n_not_identifiable", "n_insufficient_data", "n_failed", "n_flagged",
    "n_positive", "mean", "sd", "cv_pct", "geomean", "geocv_pct", "median", "min", "max"];

  function summaryCsv() {
    var view = selectedView();
    var header = ["grouping"].concat(view.columns).concat(GROUP_SUMMARY_COLUMNS);
    var rows = [].concat(((state.results.summaries || {})[view.id]) || []).map(function (r) {
      return header.map(function (k) { return k === "grouping" ? view.label : (r[k] === undefined ? null : r[k]); });
    });
    return toCsv(header, rows);
  }

  // ---- figure -------------------------------------------------------------

  async function fetchProfiles() {
    var m = window.opncaMapping ? window.opncaMapping() : {};
    if (!m.id || !m.time || !m.concentration) {
      return null;
    }
    var params = new URLSearchParams({ id: m.id, time: m.time, concentration: m.concentration });
    if (m.excluded) { params.set("excluded", m.excluded); }
    var data = await api.getJson("/api/v1/dataset/profiles?" + params.toString());
    var raw = {};
    data.profiles.forEach(function (row) {
      if (row.excluded === true) { return; }
      if (!raw[row.id]) { raw[row.id] = { t: [], c: [] }; }
      raw[row.id].t.push(row.time);
      raw[row.id].c.push(row.concentration);
    });
    return raw;
  }

  // Colours and legend of the selected grouping view: one colour per group, in the order of
  // its summary so they match the Results tab.
  function viewColors() {
    var view = selectedView();
    var grouped = view.columns.length > 0;
    var order = grouped ? groupOrder(view) : [];
    state.profiles.forEach(function (id) {
      var g = groupOfId(view, id);
      if (grouped && order.indexOf(g) === -1) { order.push(g); }
    });
    return {
      view: view, grouped: grouped, order: order,
      colorOf: function (g) { return theme.palette[Math.max(0, order.indexOf(g)) % theme.palette.length]; },
      legendTitle: grouped ? { title: { text: view.label } } : {}
    };
  }

  // Figures follow the selected grouping view: one colour and legend entry per group (the
  // None view keeps one trace per profile and a single box).
  function figureTraces(kind, raw, log, boxMetric) {
    var c = theme.colors();
    var vc = viewColors();
    var view = vc.view;
    var grouped = vc.grouped;
    var order = vc.order;
    var colorOf = vc.colorOf;
    var legendTitle = vc.legendTitle;
    if (kind === "box") {
      var metric = boxMetric || els.figMetric.value;
      var anyValue = state.profiles.some(function (id) { return isNum(state.wide[id][metric]); });
      if (!anyValue) { return null; }
      var traces = grouped ? order.map(function (g) {
        var ids = state.profiles.filter(function (id) { return groupOfId(view, id) === g && isNum(state.wide[id][metric]); });
        return {
          type: "box", y: ids.map(function (id) { return state.wide[id][metric]; }), boxpoints: "all", jitter: 0.4, pointpos: 0,
          name: g, marker: { color: colorOf(g) }, line: { color: colorOf(g) }
        };
      }).filter(function (t) { return t.y.length > 0; }) : [{
        type: "box", y: state.profiles.map(function (id) { return state.wide[id][metric]; }).filter(isNum),
        boxpoints: "all", jitter: 0.4, pointpos: 0, name: metric, marker: { color: c.accent }
      }];
      return {
        traces: traces,
        layout: { yaxis: { title: metric + (state.units[metric] ? " (" + state.units[metric] + ")" : ""), type: log ? "log" : "linear" }, showlegend: grouped, legend: legendTitle }
      };
    }
    var ids = Object.keys(raw || {});
    if (ids.length === 0) { return null; }
    var shown = {};
    return {
      traces: ids.map(function (id, i) {
        var g = groupOfId(view, id);
        var color = grouped ? colorOf(g) : theme.palette[i % theme.palette.length];
        var first = !shown[g];
        shown[g] = true;
        return {
          x: raw[id].t, y: raw[id].c, mode: "lines+markers", type: "scatter", name: grouped ? g : id,
          legendgroup: grouped ? g : id, showlegend: grouped ? first : ids.length <= 12,
          line: { color: color, width: 1.2 }, marker: { color: color, size: 5 }
        };
      }),
      layout: { xaxis: { title: theme.axisTitle("Time", "time", runUnits()) }, yaxis: { title: theme.axisTitle("Concentration", "concentration", runUnits()), type: log ? "log" : "linear" }, showlegend: grouped || ids.length <= 12, legend: legendTitle }
    };
  }

  // The mean concentration-time figure: R computes the table (the run's BLQ rules and
  // exclusions, the chosen time basis, statistic and error measure); this only draws it.
  async function meanFigure(log) {
    var vc = viewColors();
    var response = await F.fetchMean(state.results, vc.view.id);
    return F.meanSpec(response, vc.colorOf, vc.grouped, log, vc.grouped ? vc.view.label : null);
  }

  async function downloadFigure() {
    var button = document.getElementById("ex-fig-go");
    try {
      window.opncaSetBusy(button, true);
      var kind = els.fig.value;
      var log = els.figScale.value === "log";
      var spec;
      var name;
      if (kind === "profiles") {
        spec = figureTraces("profiles", await fetchProfiles(), log);
        name = "opnca-profiles";
      } else if (kind === "box") {
        spec = figureTraces("box", null, false);
        name = "opnca-box-" + els.figMetric.value;
      } else if (kind === "mean") {
        if (!F.meanReady()) {
          window.opncaSetStatus(F.meanProblem(), true);
          return;
        }
        spec = await meanFigure(log);
        name = "opnca-mean-" + (log ? "log" : "linear");
      } else {
        spec = F.spec(kind);
        name = "opnca-" + F.slug(kind);
        if (!spec) {
          window.opncaSetStatus("That figure is not drawn at the moment - open its view first.", true);
          return;
        }
      }
      if (!spec) {
        window.opncaSetStatus("There is nothing to draw for that figure - check the exclusions and the selected parameter.", true);
        return;
      }
      var view = selectedView();
      var byView = (kind === "profiles" || kind === "box" || kind === "mean") && view.columns.length ? "-by-" + view.slug : "";
      await F.download(spec, els.figFormat.value, name + byView + "-" + stamp());
      window.opncaSetStatus("Figure downloaded.");
    } catch (err) {
      window.opncaSetStatus("Could not create the figure: " + err.message, true);
    } finally {
      window.opncaSetBusy(button, false);
    }
  }

  // ---- save to the run folder (opnca_serve(output_dir =), opnca-r#26) -------

  // The figures a saved run carries: the profiles on linear and log axes, a boxplot of each
  // of the first six parameters, the mean concentration-time figures (linear and log) unless
  // they are switched off, and any other figure ticked in the Save box, in the chosen
  // format. Only the images come from the browser; the server builds everything else from
  // the result it holds.
  async function runFigures(format, includeMean, extraIds) {
    var raw = await fetchProfiles();
    var wanted = [
      { name: "profiles-linear", spec: figureTraces("profiles", raw, false) },
      { name: "profiles-log", spec: figureTraces("profiles", raw, true) }
    ];
    state.metrics.slice(0, 6).forEach(function (m) {
      wanted.push({ name: "boxplot-" + m.toLowerCase().replace(/[^a-z0-9_-]+/g, "-"), spec: figureTraces("box", null, false, m) });
    });
    if (includeMean) {
      wanted.push({ name: "mean-linear", spec: await meanFigure(false) });
      wanted.push({ name: "mean-log", spec: await meanFigure(true) });
    }
    extraIds.forEach(function (id) {
      wanted.push({ name: "fig-" + F.slug(id), spec: F.spec(id) });
    });
    var out = { figure_names: [], figure_formats: [], figure_data: [] };
    for (var i = 0; i < wanted.length; i++) {
      if (!wanted[i].spec) { continue; }
      out.figure_names.push(wanted[i].name);
      out.figure_formats.push(format);
      out.figure_data.push(await F.toBase64(wanted[i].spec, format));
    }
    return out;
  }

  async function saveRun() {
    var button = document.getElementById("ex-save");
    var status = document.getElementById("ex-save-status");
    var results = state.results;
    if (!results || !results.configId) {
      status.textContent = "Run the analysis in this session first.";
      return;
    }
    try {
      window.opncaSetBusy(button, true);
      status.textContent = "Saving...";
      var includeMean = els.saveMean.checked;
      if (includeMean && !F.meanReady()) {
        status.textContent = "Not saved: " + F.meanProblem() + " Or untick the mean figures below.";
        window.opncaSetStatus("Choose the time basis of the mean figures, or leave them out of the saved run.", true);
        return;
      }
      var extra = F.list().filter(function (f) { return f.available && state.extra[f.id]; }).map(function (f) { return f.id; });
      var body = await runFigures(els.figFormat.value, includeMean, extra);
      if (includeMean) { Object.assign(body, F.meanSettings()); }
      body.config_id = results.configId;
      // The view the figures follow; the server writes every declared view's summary and
      // marks this one as the selected view in the record.
      body.grouping_view = selectedView().id;
      // Never read a hidden checkbox as consent to replace a saved run.
      body.overwrite = overwriteAllowed() && document.getElementById("ex-save-overwrite").checked;
      var saved = await api.postJson("/api/v1/export/save", body);
      lastSavedConfigId = results.configId;
      status.textContent = "Saved " + saved.files.length + " files and artifacts.json to the run folder." +
        (saved.notes && saved.notes.length ? " " + saved.notes.join(" ") : "");
      if (!overwriteAllowed()) {
        savedConfigId = results.configId;
        renderSaveBox();
        status.textContent += " This run is saved; start a new run to change it.";
      }
      window.opncaSetStatus("Run saved to the run folder.");
    } catch (err) {
      status.textContent = "Not saved: " + err.message;
      window.opncaSetStatus("Could not save the run: " + err.message, true);
    } finally {
      window.opncaSetBusy(button, false);
      renderSaveBox();
    }
  }

  // The Save box follows the launch settings: without overwrite there is no
  // replace option, and a run this session saved stays in a read-only saved state.
  function renderSaveBox() {
    var allowed = overwriteAllowed();
    document.getElementById("ex-save-overwrite-label").hidden = !allowed;
    document.getElementById("ex-save-replace-note").hidden = !allowed;
    document.getElementById("ex-save-fixed-note").hidden = allowed;
    var saved = !allowed && savedConfigId !== null && state.results && state.results.configId === savedConfigId;
    document.getElementById("ex-save").disabled = !!saved;
    var status = document.getElementById("ex-save-status");
    if (saved && !/^Saved /.test(status.textContent)) {
      status.textContent = "This run is saved; start a new run to change it.";
    }
  }

  // ---- analysis record ----------------------------------------------------

  function terminalRules(config) {
    var mode = window.opncaIntent ? window.opncaIntent.terminalMode() : "on";
    return mode === "on" ? config.terminal || null : null;
  }

  function buildScript(rec, exclusionCode) {
    var lines = [
      "# opnca analysis script",
      "# Generated by opnca_app() " + rec.opnca_version + " on " + rec.created,
      // Same line as .opnca_app_research_notice() in R/app-export.R (a test keeps them identical)
      "# Research use only. This script has not been validated for clinical or regulatory decisions.",
      "# Data fingerprint (MD5 of the app's CSV form): " + (rec.data.md5 || "unknown"),
      "",
      "library(opnca)",
      "",
    ];
    var results = state.results;
    window.opncaRCode.loadLines(results.dataset).forEach(function (line) { lines.push(line); });
    if (exclusionCode) {
      lines.push("", exclusionCode);
    }
    lines.push("", results.call || results.code || "# (no analysis call recorded)", "", "# Long-format results, the parameter table and a CSV copy");
    var cols = rec.mapping.group_by || [];
    var keys = ["profile_id"].concat(cols).map(function (c) { return '"' + c + '"'; });
    lines.push(
      "res <- as.data.frame(fit)",
      "res <- res[res$estimand == \"observed_only\", ]",
      "wide <- reshape(res[, c(" + keys.join(", ") + ", \"metric\", \"value\")],",
      "                idvar = " + (cols.length ? "c(" + keys.join(", ") + ")" : '"profile_id"') + ", timevar = \"metric\", direction = \"wide\")",
      "names(wide) <- sub(\"^value\\\\.\", \"\", names(wide))",
      "write.csv(wide, \"opnca-parameters.csv\", row.names = FALSE)"
    );
    if (cols.length) {
      var view = rec.grouping.views.filter(function (v) { return v.id === rec.grouping.selected_view; })[0];
      var by = function (v) {
        return v.columns.length === 0 ? "character(0)" : v.columns.length === 1 ? '"' + v.columns[0] + '"' :
          "c(" + v.columns.map(function (c) { return '"' + c + '"'; }).join(", ") + ")";
      };
      lines.push(
        "",
        "# Summary statistics by " + view.label + " (the selected view), every estimand. The parameters",
        "# above are calculated once; each view is summary(fit, by = <columns>) on the same fit.",
        "groups <- as.data.frame(summary(fit, by = " + by(view) + "))",
        "write.csv(groups, \"opnca-summary-by-" + view.slug + ".csv\", row.names = FALSE, na = \"\")"
      );
      var others = rec.grouping.views.filter(function (v) { return v.status === "ok" && v.id !== view.id; });
      others.forEach(function (v) {
        lines.push(
          "write.csv(as.data.frame(summary(fit, by = " + by(v) + ")), \"opnca-summary-by-" + v.slug + ".csv\", row.names = FALSE, na = \"\")"
        );
      });
    }
    return lines.join("\n") + "\n";
  }

  function sourceRecord(source) {
    if (!source || !source.kind) {
      return null;
    }
    var out = { kind: source.kind };
    ["file", "relpath", "format", "md5"].forEach(function (k) {
      if (source[k] !== undefined && source[k] !== null) {
        out[k] = source[k];
      }
    });
    return out;
  }

  async function buildRecord() {
    var results = state.results;
    var config = results.config || {};
    var mapping = window.opncaMapping ? window.opncaMapping() : {};
    var fingerprint = {};
    var exclusions = { excluded_count: 0, by_source: {}, rows: [] };
    var version = "";
    var meta = {};
    try {
      fingerprint = await api.getJson("/api/v1/dataset/fingerprint");
      meta = await api.getJson("/api/v1/meta");
      version = meta.package_version || "";
      if (mapping.id && mapping.time && mapping.concentration) {
        exclusions = await api.getJson("/api/v1/dataset/exclusions?" + new URLSearchParams({
          id: mapping.id, time: mapping.time, concentration: mapping.concentration
        }).toString());
      }
    } catch (err) {
      window.opncaSetStatus("Could not read the dataset details for the record: " + err.message, true);
    }
    var rec = {
      opnca_version: version,
      created: new Date().toISOString(),
      run_at: results.ranAt ? new Date(results.ranAt).toISOString() : null,
      data: {
        label: (results.dataset && results.dataset.label) || fingerprint.source_label || null,
        n_rows: fingerprint.n_rows === undefined ? null : fingerprint.n_rows,
        n_columns: fingerprint.n_columns === undefined ? null : fingerprint.n_columns,
        md5: fingerprint.md5 || null
      },
      // A file-backed session (opnca_serve()) names its input file and the
      // launch context it was given; neither carries an absolute path.
      source: sourceRecord(meta.source),
      context: meta.context || null,
      mapping: {
        id: config.id || null, time: config.time || null, concentration: config.concentration || null,
        dose: config.dose || null, route: config.route || null, excluded: config.excluded || null,
        nominal_time: config.nominal_time || null, infusion_duration: config.infusion_duration || null,
        lloq: config.lloq || null, blq: config.blq || null, missing: config.missing || null,
        tau: config.tau_column || null,
        // The union of columns opnca() grouped by; not a requested combination.
        group_by: [].concat(results.groupBy || [])
      },
      settings: {
        engine: config.engine || null, blq_method: config.blq_method || null, metrics: config.metrics || [],
        tau: config.tau_column ? null : (config.tau !== "" && isFinite(Number(config.tau)) ? Number(config.tau) : null),
        blq_rules: { blq_predose: config.blq_predose || null, blq_postdose: config.blq_postdose || null, blq_terminal: config.blq_terminal || null }
      },
      terminal_rules: terminalRules(config),
      exclusions: {
        count: exclusions.excluded_count || 0,
        by_source: exclusions.by_source || {},
        observations: (exclusions.rows || []).map(function (r) {
          return { id: r.id, time: r.time, concentration: r.concentration, source: r.source };
        })
      },
      results: { n_profiles: state.profiles.length, n_metrics: state.metrics.length, n_groups: countGroups() },
      grouping: groupingRecord()
    };
    var code = window.opncaExclusionCode && exclusions.rows && exclusions.rows.length
      ? window.opncaExclusionCode(mapping, exclusions) : "";
    rec.script = buildScript(rec, code);
    return rec;
  }

  // The groups of the selected view (a missing value is a group of its own), or null for None.
  function countGroups() {
    var view = selectedView();
    if (!view.columns.length) { return null; }
    return view.n_groups !== undefined ? view.n_groups : groupOrder(view).length;
  }

  // The grouping declaration of the run: available columns, explicit combinations, every view
  // and whether it was usable, and the default and selected views. Mirrors the server's
  // analysis-record.json block.
  function groupingRecord() {
    var results = state.results;
    var declared = (results.config && results.config.grouping) || {};
    var views = results.views || [];
    return {
      schema_version: results.groupingSchemaVersion || 1,
      available_columns: [].concat(declared.columns || []),
      union: [].concat(results.groupBy || []),
      combinations: views.filter(function (v) { return v.kind === "combination"; }).map(function (v) {
        return { id: v.id, label: v.label, columns: v.columns };
      }),
      views: views.map(function (v) {
        var out = { id: v.id, label: v.label, kind: v.kind, columns: v.columns, status: v.status, slug: v.slug };
        if (v.reason) { out.reason = v.reason; }
        if (v.n_groups !== undefined) { out.n_groups = v.n_groups; }
        return out;
      }),
      default_view: results.defaultView || "none",
      selected_view: selectedView().id
    };
  }

  function fact(term, value) {
    var dt = document.createElement("dt");
    dt.textContent = term;
    var dd = document.createElement("dd");
    dd.textContent = value;
    els.facts.appendChild(dt);
    els.facts.appendChild(dd);
  }

  function describeRules(rules) {
    if (!rules) { return "not used (no half-life-dependent parameter, or sparse data)"; }
    return "min " + rules.min_points + " points, adj-R² tolerance " + rules.adjusted_r2_tolerance +
      (rules.exclude_tmax ? ", Tmax excluded" : ", Tmax allowed") + ", " + rules.compatibility;
  }

  function renderFacts() {
    els.facts.innerHTML = "";
    if (!record) { return; }
    fact("opnca", record.opnca_version ? "v" + record.opnca_version : "unknown");
    fact("Dataset", (record.data.label || "unnamed") + (record.data.n_rows !== null ? " — " + record.data.n_rows + " rows" : ""));
    fact("Data fingerprint", record.data.md5 || "unavailable");
    fact("Profiles", record.results.n_profiles + " profiles, " + record.results.n_metrics + " parameters");
    if (record.mapping.group_by.length) {
      var gv = record.grouping.views.filter(function (v) { return v.id === record.grouping.selected_view; })[0];
      fact("Grouping", (gv ? gv.label : "None") + (record.results.n_groups ? " (" + record.results.n_groups + " groups)" : "") +
        "; calculated by " + record.mapping.group_by.join(", "));
    }
    fact("Engine / BLQ", (record.settings.engine || "?") + " / " + (record.settings.blq_method || "?"));
    fact("Terminal rules", describeRules(record.terminal_rules));
    var by = Object.keys(record.exclusions.by_source).map(function (k) { return record.exclusions.by_source[k] + " " + k; });
    fact("Exclusions", record.exclusions.count ? record.exclusions.count + " (" + by.join(", ") + ")" : "none");
  }

  function renderStale() {
    var stale = state.results && state.results.dataVersion !== window.opncaDataVersion;
    els.stale.hidden = !stale;
    els.stale.textContent = stale
      ? "The data, column mapping or exclusions changed after this analysis ran. Re-run it on the Analyze view before exporting."
      : "";
  }

  function renderAdvanced() {
    var list = document.getElementById("ex-adv-list");
    var tools = Object.keys(window.opncaAdvanced || {});
    document.getElementById("ex-adv").hidden = !tools.length;
    list.innerHTML = "";
    tools.forEach(function (tool) {
      var entry = window.opncaAdvanced[tool];
      var stale = entry.version !== window.opncaDataVersion;
      entry.tables.forEach(function (table) {
        if (!table.rows || !table.rows.length) { return; }
        var li = document.createElement("li");
        var text = document.createElement("div");
        var title = document.createElement("strong");
        title.textContent = entry.label + ": " + table.name;
        var info = document.createElement("span");
        info.className = "muted small";
        info.textContent = table.rows.length + " rows" + (stale ? " · out of date, re-run the tool" : "");
        text.appendChild(title);
        text.appendChild(info);
        var button = document.createElement("button");
        button.type = "button";
        button.className = "ghost";
        button.textContent = "Download CSV";
        button.addEventListener("click", function () {
          var header = Object.keys(table.rows[0]);
          var body = table.rows.map(function (row) {
            return header.map(function (k) {
              var v = row[k];
              return v !== null && typeof v === "object" ? JSON.stringify(v) : v;
            });
          });
          download("opnca-" + tool + "-" + table.name.toLowerCase().replace(/[^a-z0-9]+/g, "-") + "-" + stamp() + ".csv", toCsv(header, body));
        });
        li.appendChild(text);
        li.appendChild(button);
        list.appendChild(li);
      });
    });
  }

  async function render() {
    var results = window.opncaResults;
    renderAdvanced();
    els.empty.hidden = !!results || !!Object.keys(window.opncaAdvanced || {}).length;
    els.body.hidden = !results;
    if (!results) {
      state.results = null;
      record = null;
      return;
    }
    if (state.results !== results) {
      prepare(results);
      els.wideInfo.textContent = state.profiles.length + " profiles × " + state.metrics.length + " parameters";
      els.longInfo.textContent = state.observed.length + " rows";
      els.figMetric.innerHTML = "";
      state.metrics.forEach(function (m) {
        var option = document.createElement("option");
        option.value = m;
        option.textContent = m + (state.units[m] ? " (" + state.units[m] + ")" : "");
        els.figMetric.appendChild(option);
      });
    }
    var shown = selectedView();
    els.summaryInfo.textContent = state.metrics.length + " parameters" +
      (shown.columns.length ? " by " + shown.label : " over all profiles") + ", every estimand";
    renderStale();
    var saveBox = document.getElementById("ex-save-box");
    saveBox.hidden = !(window.opncaConfig && window.opncaConfig.export_enabled);
    renderSaveBox();
    renderDrawn();
    record = await buildRecord();
    renderFacts();
    codeBlock.set(record.script);
  }

  // Every figure the app can draw, beside the three the Export view builds itself: one that
  // is not on screen at the moment is listed but cannot be chosen, with where to draw it.
  function renderDrawn() {
    var kept = els.fig.value;
    els.figDrawn.innerHTML = "";
    var figs = F.list();
    figs.forEach(function (f) {
      var option = document.createElement("option");
      option.value = f.id;
      option.textContent = f.label + (f.available ? "" : " (not drawn yet)");
      option.disabled = !f.available;
      if (!f.available) { option.title = "Draw it first: " + f.where; }
      els.figDrawn.appendChild(option);
    });
    var again = els.fig.querySelector('option[value="' + kept + '"]');
    els.fig.value = again && !again.disabled ? kept : "profiles";
    els.saveExtra.innerHTML = "";
    var available = figs.filter(function (f) { return f.available; });
    document.getElementById("ex-save-extra-wrap").hidden = available.length === 0;
    available.forEach(function (f) {
      var label = document.createElement("label");
      label.className = "inline-check";
      var box = document.createElement("input");
      box.type = "checkbox";
      box.checked = !!state.extra[f.id];
      box.addEventListener("change", function () { state.extra[f.id] = box.checked; });
      label.appendChild(box);
      label.appendChild(document.createTextNode(" " + f.label));
      els.saveExtra.appendChild(label);
    });
    updateFigureFields();
  }

  function updateFigureFields() {
    var kind = els.fig.value;
    var builtin = kind === "profiles" || kind === "box" || kind === "mean";
    els.figMetricWrap.hidden = kind !== "box";
    els.figScaleWrap.hidden = !(kind === "profiles" || kind === "mean");
    els.meanControls.hidden = kind !== "mean";
    els.figNote.textContent = builtin ? "" : "This figure is exported as it is drawn now: the same grouping, axis and selection as on screen.";
  }

  document.getElementById("ex-wide").addEventListener("click", function () {
    download("opnca-parameters-wide-" + stamp() + ".csv", wideCsv());
  });
  document.getElementById("ex-long").addEventListener("click", function () {
    download("opnca-parameters-long-" + stamp() + ".csv", longCsv());
  });
  document.getElementById("ex-summary").addEventListener("click", function () {
    var view = selectedView();
    download("opnca-summary-by-" + view.slug + "-" + stamp() + ".csv", summaryCsv());
  });
  document.getElementById("ex-fig-go").addEventListener("click", downloadFigure);
  document.getElementById("ex-save").addEventListener("click", saveRun);
  els.fig.addEventListener("change", updateFigureFields);
  F.meanControls(els.meanControls, "ex-mean");
  F.meanControls(els.saveMeanControls, "ex-save-mean");
  // The Export view lists whatever is drawn; keep it current while it is on screen.
  document.addEventListener("opnca:figures", function () { if (!els.body.hidden) { renderDrawn(); } });
  document.getElementById("ex-record").addEventListener("click", function () {
    if (!record) { return; }
    var copy = Object.assign({}, record);
    delete copy.script;
    copy.script_file = "opnca-analysis-" + stamp() + ".R";
    download("opnca-record-" + stamp() + ".json", JSON.stringify(copy, null, 2) + "\n", "application/json");
  });
  document.getElementById("ex-script").addEventListener("click", function () {
    if (record) { download("opnca-analysis-" + stamp() + ".R", record.script, "text/plain;charset=utf-8"); }
  });

  document.addEventListener("opnca:results", render);
  // Another grouping view was picked on Results: the summary and figures follow it.
  document.addEventListener("opnca:groupview", function () { if (state.results) { render(); } });
  document.addEventListener("opnca:advancedresults", render);
  document.addEventListener("opnca:dataversion", function () { if (state.results) { renderStale(); } });
  document.addEventListener("opnca:view", function (event) {
    if (event.detail.view === "export") { render(); }
  });
  renderDrawn();
})();
