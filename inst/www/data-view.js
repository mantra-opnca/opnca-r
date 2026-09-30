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
    excluded: ["OPNCA_EXCLUDED", "EXCLUDED"]
  };
  var REQUIRED = ["id", "time", "concentration"];
  var currentSchema = null;
  var mapping = {};

  function guess(role, columns) {
    var upper = columns.map(function (c) { return c.toUpperCase(); });
    var wanted = GUESSES[role] || [];
    for (var i = 0; i < wanted.length; i++) {
      var at = upper.indexOf(wanted[i]);
      if (at !== -1) {
        return columns[at];
      }
    }
    return "";
  }

  function loadSavedMapping() {
    try {
      return JSON.parse(window.opncaStorage.get("opnca.mapping") || "{}") || {};
    } catch (e) {
      return {};
    }
  }

  function resolveMapping(columns) {
    var saved = loadSavedMapping();
    var out = {};
    Object.keys(GUESSES).forEach(function (role) {
      var pick = saved[role];
      out[role] = pick && columns.indexOf(pick) !== -1 ? pick : guess(role, columns);
    });
    return out;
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

  function renderMapping(schema) {
    els.mappingForm.querySelectorAll("select[data-mapping-role]").forEach(function (select) {
      var role = select.getAttribute("data-mapping-role");
      fillSelect(select, schema, mapping[role]);
      select.classList.toggle("needs-attention", REQUIRED.indexOf(role) !== -1 && !mapping[role]);
    });
  }

  els.mappingForm.addEventListener("change", function (event) {
    var select = event.target;
    var role = select.getAttribute("data-mapping-role");
    if (!role || !currentSchema) {
      return;
    }
    mapping[role] = select.value;
    window.opncaStorage.set("opnca.mapping", JSON.stringify(mapping));
    renderStats();
    propagate(currentSchema);
    document.dispatchEvent(new CustomEvent("opnca:mapping", { detail: mapping }));
  });

  window.opncaMapping = function () {
    return Object.assign({}, mapping);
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
    var idCol = mapping.id;
    if (idCol) {
      var ids = {};
      (lastPayload.subjectIds || []).forEach(function (v) { ids[v] = true; });
      stat("Subjects", Object.keys(ids).length || "—");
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
    lastPayload = payload;
    currentSchema = payload.schema;
    mapping = resolveMapping(currentSchema.columns);
    var rows = payload.schema.n_rows;
    els.label.textContent = payload.source_label + " (" + rows + " rows)";
    els.chip.classList.add("loaded");

    var standard = payload.report && payload.report.standard_detected;
    els.formatBadge.textContent = standard ? "Detected: " + standard : "Format not recognised";
    els.formatBadge.className = "badge " + (standard ? "badge-ok" : "badge-warn");
    renderIssues(payload.report || {});

    els.summaryCard.hidden = false;
    els.mappingCard.hidden = false;
    els.previewCard.hidden = false;
    renderMapping(currentSchema);
    renderStats();
    window.opncaTableRender.render(els.preview, payload.preview || []);
    els.previewNote.textContent = "· first " + (payload.preview || []).length + " of " + rows + " rows";

    propagate(currentSchema);
    document.dispatchEvent(new CustomEvent("opnca:schema", { detail: currentSchema }));
    refreshSubjectCount();
  }

  // Subject count needs the id column's distinct values: reuse the tidy
  // profiles route rather than adding a dedicated one.
  async function refreshSubjectCount() {
    if (!mapping.id || !mapping.time || !mapping.concentration) {
      return;
    }
    try {
      var qs = "?id=" + encodeURIComponent(mapping.id) + "&time=" + encodeURIComponent(mapping.time) +
        "&concentration=" + encodeURIComponent(mapping.concentration);
      var profiles = await api.getJson("/api/v1/dataset/profiles" + qs);
      lastPayload.subjectIds = profiles.profiles.map(function (r) { return r.id; });
      renderStats();
    } catch (err) {
      // Non-fatal: the summary just omits the subject count.
    }
  }

  async function refreshSchema() {
    try {
      var meta = await api.getJson("/api/v1/meta");
      if (meta.package_version) {
        els.version.textContent = "v" + meta.package_version;
      }
      if (!meta.loaded) {
        els.label.textContent = "No dataset loaded.";
        return;
      }
      renderPayload(await api.getJson("/api/v1/dataset/preview"));
    } catch (err) {
      window.opncaSetStatus("Could not load dataset: " + err.message, true);
    }
  }
  window.opncaRefreshSchema = refreshSchema;

  async function loadDemo(name, button) {
    window.opncaSetStatus("Loading " + name + "...");
    window.opncaSetBusy(button, true);
    try {
      renderPayload(await api.postJson("/api/v1/datasets/demo/" + encodeURIComponent(name), {}));
      window.opncaSetStatus("Loaded " + name + ".");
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
        button.addEventListener("click", function () { loadDemo(row.name, button); });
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
    try {
      var text = await file.text();
      var payload = await api.postText("/api/v1/datasets/upload", text);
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

  loadDemoList();
  refreshSchema();
})();
