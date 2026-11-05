// Data view: demo cards, drag-and-drop CSV upload, the dataset summary and
// format-check card, the shared column mapping, and a preview table. Owns
// the schema -> data-role <select> population every other view's form relies
// on, and announces a finished (re)load with the "opnca:schema" event.
(function () {
  var api = window.opncaApi;
  var els = {
    label: document.getElementById("dataset-label"),
    chip: document.getElementById("dataset-chip"),
    demoCards: document.getElementById("demo-cards"),
    upload: document.getElementById("upload-input"),
    dropzone: document.getElementById("dropzone"),
    summaryCard: document.getElementById("data-summary-card"),
    stats: document.getElementById("data-stats"),
    formatBadge: document.getElementById("data-format-badge"),
    issues: document.getElementById("data-issues"),
    qcCard: document.getElementById("qc-card"),
    qcTitle: document.getElementById("qc-title"),
    qcBadges: document.getElementById("qc-badges"),
    qcList: document.getElementById("qc-list"),
    mappingCard: document.getElementById("mapping-card"),
    mappingForm: document.getElementById("mapping-form"),
    previewCard: document.getElementById("preview-card"),
    preview: document.getElementById("data-preview"),
    previewNote: document.getElementById("preview-note"),
    version: document.getElementById("app-version")
  };
  var GUESSES = {
    id: ["USUBJID", "ID", "SUBJECT", "SUBJID"],
    time: ["ACTUAL_TIME", "TIME", "NTIM", "NRRLT", "ARRLT"],
    concentration: ["CONC", "DV", "AVAL", "PCSTRESN"],
    dose: ["DOSE", "AMT", "EXDOSE"],
    route: ["ROUTE", "EXROUTE"],
    // OPNCA_EXCLUDED is the synthetic column the Outliers view's "apply
    // exclusions" writes (see outliers.js) - guessing it means every view's
    // own Excluded picker adopts it after the next schema refresh.
    excluded: ["OPNCA_EXCLUDED", "EXCLUDED"],
    // Optional observation roles opnca() accepts (opnca-r#29). Names follow
    // R/data_conventions.R (opnca-native, ADaM, NONMEM). These are adopted only
    // when exactly one listed name is present and it is not already used by
    // another role: a BLQ or LLOQ column changes the results, so an ambiguous
    // match is left for the user to choose.
    nominal_time: ["NOMINAL_TIME", "NTIM", "NOMTIME", "PCTPTNUM", "NFRLT"],
    infusion_duration: ["INF_DUR", "DUR"],
    lloq: ["LLOQ", "PCLLOQ"],
    blq: ["BLQ", "BLQFL"],
    missing: ["MISSING"],
    // The dosing interval as a column (a constant is entered on Analyze); never guessed.
    tau: []
  };
  var STRICT = ["nominal_time", "infusion_duration", "lloq", "blq", "missing"];
  var OBSERVATION_ROLES = ["nominal_time", "infusion_duration", "lloq", "blq", "missing"];
  var REQUIRED = ["id", "time", "concentration", "route"];
  var currentSchema = null;
  var mapping = {};
  // The session's launch settings from /api/v1/meta (opnca_serve(): preset
  // mapping, locked dataset, upload limit).
  var config = {};
  // Choices made on the Data view for the dataset now loaded. They outlive a
  // schema refresh (an exclusion edit keeps the load id), so a preset or a
  // remembered mapping never undoes them.
  var sessionChoice = { loadId: null, mapping: null };
  // Where each role's column came from in the last resolveMapping().
  var mappingFrom = {};

  function guess(role, columns, taken) {
    var upper = columns.map(function (c) { return c.toUpperCase(); });
    var wanted = GUESSES[role] || [];
    if (STRICT.indexOf(role) !== -1) {
      var found = wanted.map(function (w) { return upper.indexOf(w); })
        .filter(function (at) { return at !== -1 && (taken || []).indexOf(columns[at]) === -1; });
      return found.length === 1 ? columns[found[0]] : "";
    }
    for (var i = 0; i < wanted.length; i++) {
      var at = upper.indexOf(wanted[i]);
      if (at !== -1) {
        return columns[at];
      }
    }
    return "";
  }

  // A remembered mapping is stored per dataset (opnca-r#30): several sessions
  // served from one origin (behind Workbench, code-server or a launcher) share
  // localStorage, and a mapping confirmed for one dataset must not be applied
  // to another. The key hashes the dataset's column names (without the app's
  // own OPNCA_* columns, so exclusions do not change it) and its label, under
  // an optional namespace given at launch. With persist_mapping = FALSE
  // nothing is read or written.
  function fnv1a(text) {
    var hash = 0x811c9dc5;
    for (var i = 0; i < text.length; i++) {
      hash ^= text.charCodeAt(i);
      hash = Math.imul(hash, 0x01000193) >>> 0;
    }
    return ("0000000" + hash.toString(16)).slice(-8);
  }

  function persistMapping() {
    return config.persist_mapping !== false;
  }

  function mappingKey(schema) {
    var columns = (schema.columns || []).filter(function (c) { return !/^OPNCA_/.test(c); }).slice().sort();
    var ns = config.storage_namespace ? config.storage_namespace + "." : "";
    return "opnca." + ns + "mapping." + fnv1a(columns.join("\u0001") + "\u0002" + (schema.source_label || ""));
  }

  function loadSavedMapping(schema) {
    if (!persistMapping()) {
      return {};
    }
    try {
      return JSON.parse(window.opncaStorage.get(mappingKey(schema)) || "{}") || {};
    } catch (e) {
      return {};
    }
  }

  function saveMapping() {
    if (persistMapping() && currentSchema) {
      window.opncaStorage.set(mappingKey(currentSchema), JSON.stringify(mapping));
    }
  }

  // The storage key for the dataset now loaded (null before one is).
  window.opncaMappingStorageKey = function () {
    return currentSchema ? mappingKey(currentSchema) : null;
  };

  // The unscoped key of earlier versions leaked between datasets: drop it.
  window.opncaStorage.remove("opnca.mapping");

  // The launcher's preset mapping applies to the file it launched with, not
  // to a dataset uploaded later in the same session.
  function presetFor(schema) {
    var preset = config.preset_mapping;
    return preset && schema.source && schema.source.kind === "file" ? preset : null;
  }

  // Each role comes from, in order: the synthetic OPNCA_EXCLUDED column (the
  // app's own exclusions, always adopted), a choice made in this session, the
  // launcher's preset, a mapping remembered in this browser, and a guess from
  // the column names. A preset replaces the remembered mapping entirely.
  function resolveMapping(schema) {
    var columns = schema.columns;
    var own = sessionChoice.loadId === schema.load_id ? sessionChoice.mapping : null;
    var preset = presetFor(schema);
    var saved = preset ? {} : loadSavedMapping(schema);
    function usable(role, pick) {
      return typeof pick === "string" && (pick === "" ? REQUIRED.indexOf(role) === -1 : columns.indexOf(pick) !== -1);
    }
    var out = {};
    var from = {};
    Object.keys(GUESSES).forEach(function (role) {
      var taken = ["id", "time", "concentration", "dose", "route", "excluded"].map(function (r) { return out[r]; });
      var guessed = guess(role, columns, taken);
      if (role === "excluded" && columns.indexOf("OPNCA_EXCLUDED") !== -1) {
        out[role] = "OPNCA_EXCLUDED";
        from[role] = "app";
      } else if (own && usable(role, own[role])) {
        out[role] = own[role];
        from[role] = "session";
      } else if (preset && usable(role, preset[role])) {
        out[role] = preset[role];
        from[role] = "preset";
      } else if (usable(role, saved[role])) {
        // A remembered choice, including an explicit "(none)" for optional roles.
        out[role] = saved[role];
        from[role] = "saved";
      } else {
        out[role] = guessed;
        from[role] = "guess";
      }
    });
    mappingFrom = from;
    // Grouping columns are never guessed: only a choice that still names
    // columns of this dataset.
    var groups = own ? own.group_by : preset && preset.group_by !== undefined ? preset.group_by : saved.group_by;
    out.group_by = asArray(groups).filter(function (c) {
      return columns.indexOf(c) !== -1;
    });
    return out;
  }

  function rememberChoice() {
    sessionChoice = { loadId: currentSchema.load_id, mapping: window.opncaMapping() };
  }

  // The identity, time and concentration columns cannot be grouping columns.
  function groupCandidates(schema) {
    return schema.columns.filter(function (c) {
      return c !== mapping.id && c !== mapping.time && c !== mapping.concentration;
    });
  }

  function renderGroupBy(schema) {
    var box = document.getElementById("group-by-options");
    var order = document.getElementById("group-by-order");
    var candidates = groupCandidates(schema);
    mapping.group_by = (mapping.group_by || []).filter(function (c) { return candidates.indexOf(c) !== -1; });
    box.innerHTML = "";
    candidates.forEach(function (col) {
      var chip = document.createElement("label");
      chip.className = "chip-toggle";
      var input = document.createElement("input");
      input.type = "checkbox";
      input.value = col;
      input.checked = mapping.group_by.indexOf(col) !== -1;
      input.setAttribute("data-group-col", col);
      var text = document.createElement("span");
      text.textContent = col;
      chip.appendChild(input);
      chip.appendChild(text);
      box.appendChild(chip);
    });
    order.textContent = mapping.group_by.length
      ? "Grouped by " + mapping.group_by.join(" × ") + "."
      : "No grouping: results are summarised over all profiles.";
  }

  function fillSelect(select, schema, value) {
    var keepEmpty = select.querySelector('option[value=""]');
    select.innerHTML = "";
    if (keepEmpty) {
      select.appendChild(keepEmpty);
    }
    schema.columns.forEach(function (col) {
      var option = document.createElement("option");
      option.value = col;
      option.textContent = col + " (" + schema.types[col] + ")";
      select.appendChild(option);
    });
    select.value = value || (keepEmpty ? "" : schema.columns[0]);
  }

  // Push the shared mapping into every other view's role selects and let
  // their forms re-render (codegen etc. listen for bubbling input events).
  function propagate(schema) {
    document.querySelectorAll("select[data-role]").forEach(function (select) {
      fillSelect(select, schema, mapping[select.getAttribute("data-role")]);
      select.dispatchEvent(new Event("input", { bubbles: true }));
    });
  }

  var ROLE_LABELS = {
    id: "subject ID", time: "time", concentration: "concentration", dose: "dose", route: "route",
    excluded: "excluded flag", nominal_time: "nominal time", infusion_duration: "infusion duration",
    lloq: "LLOQ", blq: "BLQ flag", missing: "missing flag", tau: "dosing interval"
  };

  // Say where the mapping came from: the launcher's preset, or a mapping
  // remembered in this browser for this dataset (with a way to forget it).
  function renderMappingNote() {
    var note = document.getElementById("mapping-source-note");
    if (!note) {
      return;
    }
    note.innerHTML = "";
    var persistText = persistMapping()
      ? "Choices are remembered in this browser for this dataset and applied to every analysis screen."
      : "Choices apply to every analysis screen for this session and are not remembered in the browser.";
    note.appendChild(document.createTextNode(persistText));
    ["preset", "saved"].forEach(function (kind) {
      var roles = Object.keys(mappingFrom).filter(function (r) { return mappingFrom[r] === kind && mapping[r]; });
      if (!roles.length) {
        return;
      }
      var line = el("span", "mapping-from mapping-from-" + kind,
        (kind === "preset" ? " Set by the launcher's mapping: " : " Filled from a mapping remembered in this browser: ") +
        roles.map(function (r) { return ROLE_LABELS[r] || r; }).join(", ") + ".");
      note.appendChild(line);
      if (kind === "saved") {
        var forget = el("button", "link-button", "Forget it");
        forget.type = "button";
        forget.id = "mapping-forget";
        forget.addEventListener("click", function () {
          window.opncaStorage.remove(mappingKey(currentSchema));
          sessionChoice = { loadId: null, mapping: null };
          mapping = resolveMapping(currentSchema);
          renderMapping(currentSchema);
          renderStats();
          propagate(currentSchema);
          refreshQc();
          document.dispatchEvent(new CustomEvent("opnca:mapping", { detail: mapping }));
        });
        note.appendChild(document.createTextNode(" "));
        note.appendChild(forget);
      }
    });
  }

  function renderMapping(schema) {
    els.mappingForm.querySelectorAll("select[data-mapping-role]").forEach(function (select) {
      var role = select.getAttribute("data-mapping-role");
      fillSelect(select, schema, mapping[role]);
      select.classList.toggle("needs-attention", REQUIRED.indexOf(role) !== -1 && !mapping[role]);
    });
    renderGroupBy(schema);
    renderMappingNote();
  }

  // Grouping columns, in the order they were ticked.
  document.getElementById("group-by-options").addEventListener("change", function (event) {
    var col = event.target.getAttribute("data-group-col");
    if (!col || !currentSchema) {
      return;
    }
    var picked = (mapping.group_by || []).filter(function (c) { return c !== col; });
    if (event.target.checked) {
      picked.push(col);
    }
    mapping.group_by = picked;
    rememberChoice();
    saveMapping();
    lastQc = null;
    renderGroupBy(currentSchema);
    propagate(currentSchema);
    refreshQc();
    document.dispatchEvent(new CustomEvent("opnca:mapping", { detail: mapping }));
  });

  els.mappingForm.addEventListener("change", function (event) {
    var select = event.target;
    var role = select.getAttribute("data-mapping-role");
    if (!role || !currentSchema) {
      return;
    }
    mapping[role] = select.value;
    mappingFrom[role] = "session";
    renderGroupBy(currentSchema);
    rememberChoice();
    saveMapping();
    renderMappingNote();
    lastQc = null;
    renderStats();
    propagate(currentSchema);
    refreshQc();
    document.dispatchEvent(new CustomEvent("opnca:mapping", { detail: mapping }));
  });

  // The optional observation roles as opnca() arguments ({lloq: "LLOQ", ...}),
  // only those that are mapped.
  window.opncaObservationRoles = function () {
    var out = {};
    OBSERVATION_ROLES.forEach(function (role) {
      if (mapping[role]) {
        out[role] = mapping[role];
      }
    });
    return out;
  };

  window.opncaMapping = function () {
    var copy = Object.assign({}, mapping);
    copy.group_by = (mapping.group_by || []).slice();
    return copy;
  };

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

  var lastPayload = null;
  var lastQc = null;

  // The launch context of a file-backed session (analyte, run id, ...).
  function contextText(source) {
    var context = source && source.context;
    if (!context || typeof context !== "object") {
      return "";
    }
    return Object.keys(context).filter(function (k) { return context[k] !== null && context[k] !== ""; })
      .map(function (k) { return " \u00b7 " + k + ": " + context[k]; }).join("");
  }

  function renderStats() {
    if (!lastPayload) {
      return;
    }
    var schema = lastPayload.schema;
    els.stats.innerHTML = "";
    function stat(name, value) {
      var wrap = el("div", "stat");
      wrap.appendChild(el("dt", null, name));
      wrap.appendChild(el("dd", null, String(value)));
      els.stats.appendChild(wrap);
    }
    stat("Rows", schema.n_rows);
    stat("Columns", schema.columns.length);
    if (lastQc) {
      var s = lastQc.summary;
      stat("Subjects", s.n_subjects);
      if (s.obs_min !== null) {
        stat("Obs / subject", s.obs_min === s.obs_max ? s.obs_min : s.obs_min + "\u2013" + s.obs_max);
      }
      if (s.time_min !== null && s.time_max !== null) {
        stat("Time range", s.time_min + "\u2013" + s.time_max);
      }
    }
  }

  function severityFor(message) {
    return /missing|not found|no column|absent|required/i.test(message) ? "warn" : "info";
  }

  function renderIssues(report) {
    els.issues.innerHTML = "";
    var issues = report.issues;
    if (typeof issues === "string") {
      issues = [issues];
    }
    issues = issues || [];
    if (!issues.length) {
      var ok = el("li", "issue issue-ok");
      ok.appendChild(el("span", "badge badge-ok", "OK"));
      ok.appendChild(el("span", null, "Column names match a recognised convention."));
      els.issues.appendChild(ok);
      return;
    }
    issues.forEach(function (message) {
      var li = el("li", "issue");
      li.appendChild(el("span", "badge badge-" + severityFor(message), severityFor(message) === "warn" ? "Check" : "Note"));
      li.appendChild(el("span", null, message));
      els.issues.appendChild(li);
    });
  }

  function renderPayload(payload) {
    // Defensive: a single value may arrive unwrapped from JSON.
    payload.schema.columns = asArray(payload.schema.columns);
    lastPayload = payload;
    currentSchema = payload.schema;
    currentSchema.source_label = payload.source_label;
    currentSchema.source = payload.source;
    currentSchema.load_id = payload.load_id;
    mapping = resolveMapping(currentSchema);
    var rows = payload.schema.n_rows;
    els.label.textContent = payload.source_label + " (" + rows + " rows)" + contextText(payload.source);
    els.chip.classList.add("loaded");

    var standard = payload.report && payload.report.standard_detected;
    els.formatBadge.textContent = standard ? "Detected: " + standard : "Format not recognised";
    els.formatBadge.className = "badge " + (standard ? "badge-ok" : "badge-warn");
    renderIssues(payload.report || {});

    els.summaryCard.hidden = false;
    els.qcCard.hidden = false;
    els.mappingCard.hidden = false;
    els.previewCard.hidden = false;
    renderMapping(currentSchema);
    renderStats();
    window.opncaTableRender.render(els.preview, payload.preview || []);
    els.previewNote.textContent = "· first " + (payload.preview || []).length + " of " + rows + " rows";

    propagate(currentSchema);
    document.dispatchEvent(new CustomEvent("opnca:schema", { detail: currentSchema }));
    refreshQc();
  }

  // Data checks: severity-graded findings from the server. Errors block the
  // analysis (the Analyze view listens for "opnca:qc"), warnings do not.
  function asArray(x) {
    return x === null || x === undefined ? [] : [].concat(x);
  }

  // Findings about the terminal phase only matter when it is being estimated:
  // an analysis of Cmax / AUClast on sparse data should not be warned that
  // half-lives are impossible. Downgrade or drop them accordingly.
  function adaptFindings(findings) {
    var mode = window.opncaIntent ? window.opncaIntent.terminalMode() : "on";
    return asArray(findings).filter(function (f) {
      return !(f.code === "sparse_sampling" && mode === "not-requested");
    }).map(function (f) {
      if (f.code === "too_few_points" && mode === "not-requested") {
        return Object.assign({}, f, { severity: "info", message: f.message.replace(/, so no terminal phase \(half-life\) is possible/, " (not needed: no half-life parameter is selected)") });
      }
      return f;
    });
  }

  function renderQc(qc) {
    els.qcList.innerHTML = "";
    var findings = adaptFindings(qc.findings);
    var counts = { error: 0, warning: 0, info: 0 };
    findings.forEach(function (f) { counts[f.severity] = (counts[f.severity] || 0) + 1; });
    els.qcBadges.innerHTML = "";
    [["error", "badge-error", "error"], ["warning", "badge-warn", "warning"], ["info", "", "note"]].forEach(function (spec) {
      if (counts[spec[0]]) {
        els.qcBadges.appendChild(el("span", "badge " + spec[1], counts[spec[0]] + " " + spec[2] + (counts[spec[0]] === 1 ? "" : "s")));
      }
    });
    var state = counts.error ? "error" : counts.warning ? "warn" : "ok";
    els.qcCard.className = "card qc-" + state;
    els.qcTitle.textContent = counts.error ? "Fix before analysing" : counts.warning ? "Review before analysing" : "No problems found";
    if (!counts.error && !counts.warning && !counts.info) {
      var ok = el("li", "issue issue-ok");
      ok.appendChild(el("span", "badge badge-ok", "OK"));
      ok.appendChild(el("span", null, "Times and concentrations are numeric, every profile has enough points, and doses are consistent."));
      els.qcList.appendChild(ok);
    }
    ["error", "warning", "info"].forEach(function (severity) {
      findings.filter(function (f) { return f.severity === severity; }).forEach(function (f) {
        var li = el("li", "issue");
        li.appendChild(el("span", "badge " + (severity === "error" ? "badge-error" : severity === "warning" ? "badge-warn" : ""),
          severity === "info" ? "Note" : severity === "error" ? "Error" : "Check"));
        li.appendChild(el("span", null, f.message));
        els.qcList.appendChild(li);
      });
    });
  }

  document.addEventListener("opnca:intent", function () {
    if (lastQc) {
      renderQc(lastQc);
    }
  });

  var qcSeq = 0;
  async function refreshQc() {
    if (!mapping.id || !mapping.time || !mapping.concentration) {
      lastQc = null;
      window.opncaQc = { blocking: true, reason: "Choose the subject, time and concentration columns on the Data view." };
      document.dispatchEvent(new CustomEvent("opnca:qc", { detail: window.opncaQc }));
      return;
    }
    var seq = ++qcSeq;
    var params = new URLSearchParams({ id: mapping.id, time: mapping.time, concentration: mapping.concentration });
    ["dose", "route", "excluded"].concat(OBSERVATION_ROLES).forEach(function (role) {
      if (mapping[role]) {
        params.set(role, mapping[role]);
      }
    });
    if (mapping.group_by && mapping.group_by.length) {
      params.set("group_by", mapping.group_by.join(","));
    }
    try {
      var qc = await api.getJson("/api/v1/dataset/qc?" + params.toString());
      if (seq !== qcSeq) {
        return;
      }
      lastQc = qc;
      renderStats();
      renderQc(qc);
      var errors = asArray(qc.findings).filter(function (f) { return f.severity === "error"; });
      window.opncaQc = {
        blocking: errors.length > 0,
        reason: errors.length ? errors[0].message : "",
        summary: qc.summary
      };
      document.dispatchEvent(new CustomEvent("opnca:qc", { detail: window.opncaQc }));
    } catch (err) {
      window.opncaSetStatus("Could not check the data: " + err.message, true);
    }
  }

  // Every load (startup refresh, demo click, upload, refresh after exclusions)
  // takes a ticket; only the newest one may draw. Otherwise a slow startup
  // request could land after a demo click and show the old dataset while the
  // server already holds the new one.
  var loadSeq = 0;

  async function refreshSchema() {
    var ticket = ++loadSeq;
    try {
      var meta = await api.getJson("/api/v1/meta");
      if (ticket !== loadSeq) { return; }
      if (meta.package_version) {
        els.version.textContent = "v" + meta.package_version;
      }
      applyConfig(meta.config || {});
      if (!meta.loaded) {
        els.label.textContent = "No dataset loaded.";
        return;
      }
      var preview = await api.getJson("/api/v1/dataset/preview");
      if (ticket !== loadSeq) { return; }
      renderPayload(preview);
    } catch (err) {
      window.opncaSetStatus("Could not load dataset: " + err.message, true);
    }
  }
  window.opncaRefreshSchema = refreshSchema;

  function applyConfig(next) {
    config = next;
    window.opncaConfig = next;
    var loadOptions = document.getElementById("load-options");
    if (loadOptions) {
      loadOptions.hidden = !!next.lock_dataset;
    }
    var limit = document.getElementById("upload-limit");
    if (limit && next.max_upload_bytes) {
      var mb = next.max_upload_bytes / (1024 * 1024);
      limit.textContent = (mb >= 1 ? +mb.toFixed(1) + "\u00a0MB" : Math.round(next.max_upload_bytes / 1024) + "\u00a0KB");
    }
  }

  async function loadDemo(name, button, view) {
    window.opncaSetStatus("Loading " + name + "...");
    window.opncaSetBusy(button, true);
    var ticket = ++loadSeq;
    try {
      var payload = await api.postJson("/api/v1/datasets/demo/" + encodeURIComponent(name), {});
      if (ticket !== loadSeq) { return; }
      renderPayload(payload);
      window.opncaSetStatus("Loaded " + name + ".");
      // A demo that is not a concentration-time dataset has its own view.
      if (view) { window.opncaShowView(view); }
    } catch (err) {
      window.opncaSetStatus("Could not load demo dataset: " + err.message, true);
    } finally {
      window.opncaSetBusy(button, false);
    }
  }

  async function loadDemoList() {
    try {
      var data = await api.getJson("/api/v1/datasets/demo");
      els.demoCards.innerHTML = "";
      data.datasets.forEach(function (row) {
        var button = el("button", "demo-item ghost");
        button.type = "button";
        button.setAttribute("data-demo", row.name);
        button.appendChild(el("span", "demo-title", row.label));
        button.appendChild(el("span", "muted small", row.name));
        button.addEventListener("click", function () { loadDemo(row.name, button, row.view); });
        els.demoCards.appendChild(button);
      });
    } catch (err) {
      window.opncaSetStatus("Could not list demo datasets: " + err.message, true);
    }
  }

  async function uploadFile(file) {
    if (!file) {
      return;
    }
    window.opncaSetStatus("Uploading " + file.name + "...");
    var ticket = ++loadSeq;
    try {
      var text = await file.text();
      var payload = await api.postText("/api/v1/datasets/upload", text);
      if (ticket !== loadSeq) { return; }
      renderPayload(payload);
      window.opncaSetStatus("Uploaded " + file.name + ".");
    } catch (err) {
      window.opncaSetStatus("Could not upload file: " + err.message, true);
    }
  }

  els.upload.addEventListener("change", function () {
    uploadFile(els.upload.files[0]);
  });
  ["dragenter", "dragover"].forEach(function (type) {
    els.dropzone.addEventListener(type, function (event) {
      event.preventDefault();
      els.dropzone.classList.add("dragging");
    });
  });
  ["dragleave", "drop"].forEach(function (type) {
    els.dropzone.addEventListener(type, function (event) {
      event.preventDefault();
      els.dropzone.classList.remove("dragging");
    });
  });
  els.dropzone.addEventListener("drop", function (event) {
    uploadFile(event.dataTransfer.files[0]);
  });

  // The launch settings decide whether demos are offered at all, so read them
  // (through the first schema load) before listing them.
  refreshSchema().then(function () {
    if (!config.lock_dataset) {
      loadDemoList();
    }
  });
})();
