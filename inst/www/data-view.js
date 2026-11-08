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
    // Actual time only. NTIM and NRRLT are nominal times: guessing one as the actual time
    // would run the analysis on scheduled rather than observed times (opnca-r#42).
    time: ["ACTUAL_TIME", "TIME", "ARRLT"],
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
    nominal_time: ["NOMINAL_TIME", "NTIM", "NOMTIME", "PCTPTNUM", "NFRLT", "NRRLT"],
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

  // Only what the user chose is remembered. A guess is made again from the column names, so
  // storing it would make it read as "remembered" on the next load, and the Data view could
  // no longer say it was a guess (opnca-r#42).
  function saveMapping() {
    if (persistMapping() && currentSchema) {
      var keep = {};
      Object.keys(mapping).forEach(function (role) {
        if (mappingFrom[role] !== "guess" && mappingFrom[role] !== "app") {
          keep[role] = mapping[role];
        }
      });
      window.opncaStorage.set(mappingKey(currentSchema), JSON.stringify(keep));
    }
  }

  // The storage key for the dataset now loaded (null before one is).
  window.opncaMappingStorageKey = function () {
    return currentSchema ? mappingKey(currentSchema) : null;
  };

  // Whether this session remembers choices (persist_mapping); the unit labels follow it.
  window.opncaPersistsMapping = function () {
    return persistMapping();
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
  // the column names (unless the launcher turned guessing off, then nothing).
  // A preset replaces the remembered mapping entirely.
  function resolveMapping(schema) {
    var columns = schema.columns;
    loadNotices = [];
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
      } else if (config.guess_roles === false) {
        // The launcher asked that no role be guessed from column names
        // (opnca_serve(guess_roles = FALSE), opnca-r#46): it starts empty.
        out[role] = "";
        from[role] = "none";
      } else {
        out[role] = guessed;
        from[role] = "guess";
      }
    });
    mappingFrom = from;
    // Grouping is never guessed: only a declaration that still names columns of this
    // dataset. An older single-tuple `group_by` (saved, preset or session) becomes extra
    // columns plus one explicit combination of the whole tuple, once, with a notice.
    var raw = own || (preset ? preset : saved) || {};
    var declared = null;
    if (raw.grouping && typeof raw.grouping === "object") {
      declared = normaliseGrouping(raw.grouping);
    } else if (raw.group_by !== undefined && asArray(raw.group_by).length) {
      declared = GL.migrateLegacy(raw.group_by, out, columns);
      if (declared) {
        loadNotices.push("The grouping columns you chose earlier (" + asArray(raw.group_by).join(", ") +
          ") were converted: " + (declared.combinations.length
            ? "each column is available as its own view, and their full combination is kept as one explicit combination, shown by default. Remove it if you do not want it."
            : "they are available as views."));
      }
    }
    out.grouping = declared || emptyGrouping();
    return out;
  }

  function rememberChoice() {
    sessionChoice = { loadId: currentSchema.load_id, mapping: window.opncaMapping() };
  }

  // ---- Grouping views (opnca-r#37) ------------------------------------------
  //
  // The declaration lives in mapping.grouping: `columns` (additional grouping columns),
  // `combinations` ([{label, columns}], opt-in) and `default_view` (a view id, or null for
  // automatic). Dose and Route are views of the mapped role columns, not additional
  // columns. Which views exist, the union of columns a run needs and the effective
  // default are derived below; none of it changes a parameter.
  var GL = window.opncaGroupingLib;
  var RESERVED = ["metric", "profile_id"];
  var ROLE_COLUMN_ROLES = ["id", "time", "concentration", "dose", "route", "excluded", "nominal_time",
    "infusion_duration", "lloq", "blq", "missing", "tau"];
  // Why a role column cannot group the data and how many levels it has, from the data checks.
  var ineligible = {};
  var levelCount = {};
  // Explanations of what was dropped or converted; kept until the next grouping edit.
  var loadNotices = [];
  var notices = [];
  var pendingCombo = [];
  var lastGroupingSig = "";

  function emptyGrouping() {
    return { v: 1, columns: [], combinations: [], default_view: null };
  }

  function normaliseGrouping(g) {
    return {
      v: 1,
      columns: asArray(g.columns).filter(function (c) { return typeof c === "string"; }),
      combinations: asArray(g.combinations).map(function (k) {
        var cols = asArray(k && k.columns);
        return { label: (k && k.label) || GL.defaultLabel(cols), columns: cols };
      }),
      default_view: typeof g.default_view === "string" && g.default_view ? g.default_view : null
    };
  }

  function roleColumns() {
    return ROLE_COLUMN_ROLES.map(function (r) { return mapping[r]; }).filter(function (c) { return c; });
  }

  // Columns that may be added as additional grouping columns: not an analysis role (Dose
  // and Route are built-in views) and not a name the results reserve.
  function groupCandidates(schema) {
    var roles = roleColumns();
    var chosen = (mapping.grouping && mapping.grouping.columns) || [];
    return schema.columns.filter(function (c) {
      return roles.indexOf(c) === -1 && RESERVED.indexOf(c) === -1 && !/^OPNCA_/.test(c) && chosen.indexOf(c) === -1;
    });
  }

  function currentViews() {
    return GL.buildViews(mapping.grouping, { dose: mapping.dose, route: mapping.route }, ineligible);
  }

  // The default view in effect: the explicit choice when it can be used, else Dose when
  // the dataset has several dose levels, else None (the documented initial default).
  function effectiveDefault(views) {
    var requested = (mapping.grouping || {}).default_view;
    var chosen = requested && views.filter(function (v) { return v.id === requested && v.status === "ok"; })[0];
    if (chosen) {
      return { id: chosen.id, fallback: null };
    }
    var dose = views.filter(function (v) { return v.id === "dose" && v.status === "ok"; })[0];
    var auto = dose && (levelCount[mapping.dose] || 0) > 1 ? "dose" : "none";
    var fallback = null;
    if (requested) {
      var missing = views.filter(function (v) { return v.id === requested; })[0];
      fallback = missing
        ? "The default view " + missing.label + " is unavailable (" + (missing.reason || "").replace(/; this view is unavailable\.$/, "") + "); showing " +
          (auto === "dose" ? "Dose" : "None") + " instead."
        : "The saved default view is no longer defined; showing " + (auto === "dose" ? "Dose" : "None") + " instead.";
    }
    return { id: auto, fallback: fallback };
  }

  // Drop whatever no longer fits the dataset or the mapping, saying why.
  function reconcileGrouping(schema) {
    var g = mapping.grouping || emptyGrouping();
    var dropped = [];
    var roles = roleColumns();
    var seen = {};
    g.columns = g.columns.filter(function (c) {
      if (schema.columns.indexOf(c) === -1) {
        dropped.push("The grouping column " + c + " is not in this dataset, so it was removed.");
        return false;
      }
      if (roles.indexOf(c) !== -1) {
        dropped.push(c + " is now mapped to an analysis role, so it was removed from the additional grouping columns" +
          (c === mapping.dose || c === mapping.route ? " (it is available as the " + (c === mapping.dose ? "Dose" : "Route") + " view)." : "."));
        return false;
      }
      if (RESERVED.indexOf(c) !== -1 || seen[c]) {
        return false;
      }
      seen[c] = true;
      return true;
    });
    var allowed = g.columns.slice();
    [mapping.dose, mapping.route].forEach(function (c) { if (c && allowed.indexOf(c) === -1) { allowed.push(c); } });
    var ids = {};
    g.combinations = g.combinations.filter(function (k) {
      var cols = asArray(k.columns);
      var lost = cols.filter(function (c) { return allowed.indexOf(c) === -1; });
      if (lost.length) {
        dropped.push("The combination " + k.label + " was removed: " + lost.join(", ") + (lost.length === 1 ? " is" : " are") + " no longer available.");
        return false;
      }
      var id = GL.viewId("combination", cols);
      if (cols.length < 2 || ids[id]) {
        return false;
      }
      ids[id] = true;
      return true;
    });
    var views = currentViews();
    if (g.default_view && !views.some(function (v) { return v.id === g.default_view; })) {
      dropped.push("The default view you chose is no longer defined; the default is automatic again.");
      g.default_view = null;
    }
    mapping.grouping = g;
    dropped.forEach(function (text) { if (notices.indexOf(text) === -1) { notices.push(text); } });
    return dropped.length > 0;
  }

  // The declaration, its views and the effective default, for the other views.
  window.opncaGrouping = function () {
    var views = currentViews();
    var def = effectiveDefault(views);
    var g = mapping.grouping || emptyGrouping();
    return {
      columns: g.columns.slice(),
      combinations: g.combinations.map(function (k) { return { label: k.label, columns: k.columns.slice() }; }),
      requested_default: g.default_view,
      default_view: def.id,
      default_fallback: def.fallback,
      views: views,
      union: GL.unionColumns(views),
      notices: notices.slice()
    };
  };

  // A change to this signature changes what a run calculates or summarises, so results
  // shown for the old one are out of date. Switching only the default view does not.
  function groupingSignature() {
    var views = currentViews();
    return JSON.stringify([GL.unionColumns(views), views.map(function (v) { return [v.id, v.label, v.status]; })]);
  }

  function groupingChanged(options) {
    options = options || {};
    var schema = currentSchema;
    if (!schema) {
      return;
    }
    reconcileGrouping(schema);
    rememberChoice();
    saveMapping();
    renderGrouping(schema);
    var sig = groupingSignature();
    var moved = sig !== lastGroupingSig;
    lastGroupingSig = sig;
    document.dispatchEvent(new CustomEvent("opnca:grouping", { detail: window.opncaGrouping() }));
    if (moved && !options.quiet) {
      document.dispatchEvent(new CustomEvent("opnca:mapping", { detail: mapping }));
    }
    return moved;
  }

  function clearNotices() {
    notices = [];
  }

  function chip(text, removeAttr, removeValue) {
    var node = el("span", "chip-removable");
    node.setAttribute("data-group-chip", removeValue);
    node.appendChild(el("span", null, text));
    var button = el("button", null, "×");
    button.type = "button";
    button.setAttribute(removeAttr, removeValue);
    button.setAttribute("aria-label", "Remove " + text);
    node.appendChild(button);
    return node;
  }

  var comboMatches = [];
  var comboActive = -1;

  function renderCombo(schema) {
    var input = document.getElementById("group-extra-search");
    var list = document.getElementById("group-extra-list");
    var needle = input.value.trim().toLowerCase();
    comboMatches = groupCandidates(schema).filter(function (c) {
      return !needle || c.toLowerCase().indexOf(needle) !== -1;
    }).slice(0, 50);
    list.innerHTML = "";
    comboMatches.forEach(function (col, i) {
      var li = el("li", null, col);
      li.setAttribute("role", "option");
      li.id = "group-extra-opt-" + i;
      li.setAttribute("data-col", col);
      li.setAttribute("aria-selected", i === comboActive ? "true" : "false");
      list.appendChild(li);
    });
    if (!comboMatches.length) {
      var none = el("li", "muted", needle ? "No matching column" : "No other columns available");
      none.setAttribute("aria-disabled", "true");
      list.appendChild(none);
    }
    var open = document.activeElement === input || list.matches(":hover");
    list.hidden = !open;
    input.setAttribute("aria-expanded", open ? "true" : "false");
    if (comboActive >= 0 && comboMatches[comboActive]) {
      input.setAttribute("aria-activedescendant", "group-extra-opt-" + comboActive);
    } else {
      input.removeAttribute("aria-activedescendant");
    }
  }

  function renderGrouping(schema) {
    var g = mapping.grouping;
    var views = currentViews();
    var def = effectiveDefault(views);

    var chips = document.getElementById("group-extra-chips");
    chips.innerHTML = "";
    g.columns.forEach(function (col) { chips.appendChild(chip(col, "data-group-remove", col)); });
    renderCombo(schema);

    var list = document.getElementById("group-views-list");
    list.innerHTML = "";
    views.forEach(function (v) {
      var li = el("li", null, v.label + (v.id === def.id ? " (default)" : ""));
      li.setAttribute("data-view", v.id);
      li.setAttribute("data-status", v.status);
      if (v.status === "disabled") {
        li.title = v.reason;
        li.appendChild(el("span", "muted small", " unavailable: " + v.reason.replace(/; this view is unavailable\.$/, "")));
      }
      if (v.kind === "combination") {
        var remove = el("button", "link-button", "Remove");
        remove.type = "button";
        remove.setAttribute("data-combo-remove", v.id);
        remove.setAttribute("aria-label", "Remove combination " + v.label);
        li.appendChild(remove);
      }
      list.appendChild(li);
    });

    var pick = document.getElementById("group-combo-pick");
    var options = [];
    [mapping.dose, mapping.route].concat(g.columns).forEach(function (c) {
      if (c && options.indexOf(c) === -1 && pendingCombo.indexOf(c) === -1) {
        options.push(c);
      }
    });
    // A redraw (for instance when the data checks return) must not discard the column the
    // user has just chosen in the list.
    var chosenColumn = pick.value;
    pick.innerHTML = "";
    options.forEach(function (c) {
      var option = el("option", null, c === mapping.dose ? c + " (Dose)" : c === mapping.route ? c + " (Route)" : c);
      option.value = c;
      pick.appendChild(option);
    });
    if (chosenColumn && options.indexOf(chosenColumn) !== -1) {
      pick.value = chosenColumn;
    }
    var pendingChips = document.getElementById("group-combo-chips");
    pendingChips.innerHTML = "";
    pendingCombo.forEach(function (c) { pendingChips.appendChild(chip(c, "data-combo-unpick", c)); });
    document.getElementById("group-combo-add-column").disabled = !options.length;
    document.getElementById("group-combo-add").disabled = pendingCombo.length < 2;

    var select = document.getElementById("group-default");
    select.innerHTML = "";
    var auto = el("option", null, "(automatic: " + (def.id === "dose" ? "Dose" : "None") + " unless chosen)");
    auto.value = "";
    select.appendChild(auto);
    views.forEach(function (v) {
      var option = el("option", null, v.label + (v.status === "disabled" ? " (unavailable)" : ""));
      option.value = v.id;
      option.disabled = v.status === "disabled";
      select.appendChild(option);
    });
    select.value = g.default_view || "";

    document.getElementById("group-preview").textContent = GL.previewLine(views, def.id) +
      " Combinations are opt-in; changing the display grouping does not recalculate.";
    var box = document.getElementById("group-notices");
    box.innerHTML = "";
    notices.concat(def.fallback ? [def.fallback] : []).forEach(function (text) {
      var li = el("li", "issue");
      li.appendChild(el("span", "badge badge-warn", "Note"));
      li.appendChild(el("span", null, text));
      box.appendChild(li);
    });
  }

  function addExtra(col) {
    if (!col || !currentSchema || groupCandidates(currentSchema).indexOf(col) === -1) {
      return;
    }
    clearNotices();
    mapping.grouping.columns.push(col);
    lastQc = null;
    groupingChanged();
    propagate(currentSchema);
    refreshQc();
  }

  function removeExtra(col) {
    clearNotices();
    var g = mapping.grouping;
    g.columns = g.columns.filter(function (c) { return c !== col; });
    // A combination that used the column goes with it, and the user is told.
    g.combinations = g.combinations.filter(function (k) {
      if (k.columns.indexOf(col) === -1) {
        return true;
      }
      notices.push("The combination " + k.label + " was removed because it used " + col + ".");
      return false;
    });
    lastQc = null;
    groupingChanged();
    propagate(currentSchema);
    refreshQc();
  }

  function comboError(text) {
    var box = document.getElementById("group-combo-error");
    box.textContent = text || "";
    box.hidden = !text;
  }

  (function wireGrouping() {
    var input = document.getElementById("group-extra-search");
    var list = document.getElementById("group-extra-list");
    input.addEventListener("input", function () { comboActive = -1; if (currentSchema) { renderCombo(currentSchema); } });
    input.addEventListener("focus", function () { if (currentSchema) { renderCombo(currentSchema); } });
    input.addEventListener("blur", function () {
      window.setTimeout(function () { list.hidden = true; input.setAttribute("aria-expanded", "false"); }, 120);
    });
    input.addEventListener("keydown", function (event) {
      if (event.key === "ArrowDown" || event.key === "ArrowUp") {
        event.preventDefault();
        comboActive = Math.max(0, Math.min(comboMatches.length - 1, comboActive + (event.key === "ArrowDown" ? 1 : -1)));
        renderCombo(currentSchema);
      } else if (event.key === "Enter") {
        event.preventDefault();
        var typed = input.value.trim().toLowerCase();
        var exact = comboMatches.filter(function (c) { return c.toLowerCase() === typed; })[0];
        var chosen = comboActive >= 0 ? comboMatches[comboActive] : exact || (typed && comboMatches.length === 1 ? comboMatches[0] : null);
        if (chosen) {
          input.value = "";
          comboActive = -1;
          addExtra(chosen);
        }
      } else if (event.key === "Escape") {
        list.hidden = true;
        input.setAttribute("aria-expanded", "false");
      }
    });
    list.addEventListener("mousedown", function (event) {
      var li = event.target.closest("li[data-col]");
      if (li) {
        event.preventDefault();
        input.value = "";
        comboActive = -1;
        addExtra(li.getAttribute("data-col"));
        input.focus();
      }
    });
    document.getElementById("group-extra-chips").addEventListener("click", function (event) {
      var col = event.target.getAttribute("data-group-remove");
      if (col && currentSchema) {
        removeExtra(col);
      }
    });
    document.getElementById("group-views-list").addEventListener("click", function (event) {
      var id = event.target.getAttribute("data-combo-remove");
      if (!id || !currentSchema) {
        return;
      }
      clearNotices();
      var g = mapping.grouping;
      g.combinations = g.combinations.filter(function (k) { return GL.viewId("combination", k.columns) !== id; });
      groupingChanged();
    });
    document.getElementById("group-combo-add-column").addEventListener("click", function () {
      var pick = document.getElementById("group-combo-pick");
      if (pick.value && pendingCombo.indexOf(pick.value) === -1) {
        pendingCombo.push(pick.value);
        comboError("");
        renderGrouping(currentSchema);
      }
    });
    document.getElementById("group-combo-chips").addEventListener("click", function (event) {
      var col = event.target.getAttribute("data-combo-unpick");
      if (col) {
        pendingCombo = pendingCombo.filter(function (c) { return c !== col; });
        comboError("");
        renderGrouping(currentSchema);
      }
    });
    document.getElementById("group-combo-add").addEventListener("click", function () {
      if (!currentSchema) {
        return;
      }
      var label = document.getElementById("group-combo-label").value.trim() || GL.defaultLabel(pendingCombo);
      var g = mapping.grouping;
      var id = GL.viewId("combination", pendingCombo);
      var views = currentViews();
      if (pendingCombo.length === 0) {
        comboError("Choose at least two columns for a combination.");
      } else if (pendingCombo.length === 1) {
        comboError("A combination needs two or more columns; one column already has its own view.");
      } else if (views.some(function (v) { return v.id === id; })) {
        comboError("That combination, in that order, is already defined.");
      } else if (views.some(function (v) { return v.label.toLowerCase() === label.toLowerCase(); })) {
        comboError("A view is already named " + label + "; choose a different name.");
      } else {
        comboError("");
        clearNotices();
        g.combinations.push({ label: label, columns: pendingCombo.slice() });
        pendingCombo = [];
        document.getElementById("group-combo-label").value = "";
        groupingChanged();
      }
    });
    document.getElementById("group-default").addEventListener("change", function (event) {
      clearNotices();
      mapping.grouping.default_view = event.target.value || null;
      groupingChanged();
    });
  })();

  // The data checks say which role columns can group the data and how many levels Dose
  // has, so a view can be disabled with its reason and the initial default chosen.
  function applyEligibility(qc) {
    var before = JSON.stringify([ineligible, levelCount]);
    ineligible = {};
    levelCount = {};
    asArray(qc && qc.grouping && qc.grouping.eligibility).forEach(function (e) {
      levelCount[e.column] = e.n_levels;
      if (!e.eligible && (e.role === "dose" || e.role === "route")) {
        ineligible[e.column] = (e.reason || e.column + " cannot be used").replace(/\.$/, "");
      }
    });
    return before !== JSON.stringify([ineligible, levelCount]);
  }

  function fillSelect(select, schema, value) {
    var keepEmpty = select.querySelector('option[value=""]');
    // Where the launcher turned guessing off, a role with no column yet shows that
    // instead of falling back to the first column in the data, which every other view
    // would then read as the mapping (opnca-r#46).
    if (!keepEmpty && !value && config.guess_roles === false) {
      keepEmpty = document.createElement("option");
      keepEmpty.value = "";
      keepEmpty.textContent = "choose a column\u2026";
    }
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

  // Say where the mapping came from: the launcher's preset, a mapping
  // remembered in this browser for this dataset (with a way to forget it), or a
  // guess from the column names, which the user is asked to check.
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
    if (config.guess_roles === false) {
      note.appendChild(el("span", "mapping-from mapping-from-none",
        " This session does not guess columns from their names: choose each role."));
    }
    var NOTES = {
      preset: " Set by the launcher's mapping: ",
      saved: " Filled from a mapping remembered in this browser: ",
      guess: " Guessed from column names (check them): "
    };
    ["preset", "saved", "guess"].forEach(function (kind) {
      var roles = Object.keys(mappingFrom).filter(function (r) { return mappingFrom[r] === kind && mapping[r]; });
      if (!roles.length) {
        return;
      }
      var line = el("span", "mapping-from mapping-from-" + kind,
        NOTES[kind] + roles.map(function (r) { return ROLE_LABELS[r] || r; }).join(", ") + ".");
      note.appendChild(line);
      if (kind === "saved") {
        var forget = el("button", "link-button", "Forget it");
        forget.type = "button";
        forget.id = "mapping-forget";
        forget.addEventListener("click", function () {
          window.opncaStorage.remove(mappingKey(currentSchema));
          sessionChoice = { loadId: null, mapping: null };
          mapping = resolveMapping(currentSchema);
          notices = loadNotices.slice();
          reconcileGrouping(currentSchema);
          lastGroupingSig = groupingSignature();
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
    renderGrouping(schema);
    renderMappingNote();
  }

  els.mappingForm.addEventListener("change", function (event) {
    var select = event.target;
    var role = select.getAttribute("data-mapping-role");
    if (!role || !currentSchema) {
      return;
    }
    mapping[role] = select.value;
    mappingFrom[role] = "session";
    // A changed role can take a column out of (or into) the grouping candidates.
    reconcileGrouping(currentSchema);
    lastGroupingSig = groupingSignature();
    renderGrouping(currentSchema);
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
    var g = mapping.grouping || emptyGrouping();
    copy.grouping = {
      v: 1, columns: g.columns.slice(), default_view: g.default_view,
      combinations: g.combinations.map(function (k) { return { label: k.label, columns: k.columns.slice() }; })
    };
    // The union of columns a run groups by: derived, never a requested combination.
    copy.group_by = GL.unionColumns(currentViews());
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
  var previousLoad = null;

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
    var sameLoad = previousLoad === payload.load_id;
    previousLoad = payload.load_id;
    if (!sameLoad) {
      ineligible = {};
      levelCount = {};
      pendingCombo = [];
    }
    mapping = resolveMapping(currentSchema);
    notices = loadNotices.slice();
    reconcileGrouping(currentSchema);
    lastGroupingSig = groupingSignature();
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
    // Additional columns must be constant within a profile; Dose and Route are checked
    // per view (qc.grouping.eligibility) and only disable their own views.
    if (mapping.grouping && mapping.grouping.columns.length) {
      params.set("group_by", mapping.grouping.columns.join(","));
    }
    try {
      var qc = await api.getJson("/api/v1/dataset/qc?" + params.toString());
      if (seq !== qcSeq) {
        return;
      }
      lastQc = qc;
      var eligibilityMoved = applyEligibility(qc);
      renderStats();
      renderQc(qc);
      if (eligibilityMoved) {
        // The usable views changed: re-reconcile, redraw, and tell the other views.
        groupingChanged();
      }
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
