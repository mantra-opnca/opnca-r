// Bioequivalence (opnca-r#33): one call to POST /api/v1/analysis/bioequivalence, which runs
// opnca_bioequivalence() once on the loaded concentration-time table. Every decision,
// ratio, interval and p-value shown here comes from that result; this file only formats it
// and positions marks (the forest plot draws the returned ratios and intervals). A value the
// core does not compute arrives as null with a reason and is shown as not available.
//
// The Design section reads the study layout from POST /api/v1/analysis/bioequivalence/design
// (which treatments each subject received, in which period) and, for a custom design, edits a
// draft built from it. The layout is an inspection of the table and the draft is a starting
// point; the design that is analysed is whatever the form holds when the run is sent.
(function () {
  var form = document.getElementById("be-form");
  var runButton = document.getElementById("be-run");
  var codeOutput = document.getElementById("be-code-output");
  var codeCopyButton = document.getElementById("be-code-copy");
  var emptyCard = document.getElementById("be-empty");
  var resultDiv = document.getElementById("be-result");
  var staleBanner = document.getElementById("be-stale");
  var summaryLine = document.getElementById("be-summary-line");
  var decisionsDiv = document.getElementById("be-decisions");
  var extraDiv = document.getElementById("be-extra");
  var notesList = document.getElementById("be-notes");
  var chartDiv = document.getElementById("be-chart-forest");
  var tablesDiv = document.getElementById("be-tables");
  var layoutDiv = document.getElementById("be-layout");
  var blqNote = document.getElementById("be-blq-note");
  var sequencesDiv = document.getElementById("be-sequences");
  var testsDiv = document.getElementById("be-test-treatments");
  var designCheck = document.getElementById("be-design-check");
  var theme = window.opncaPlotTheme;
  var R = window.opncaRCode;
  var kit = null;

  // opnca_bioequivalence()'s own defaults (checked against formals() in
  // tests/testthat/test-app-bioequivalence.R).
  var DEFAULTS = {
    alpha: 0.05, lower_limit: 0.8, upper_limit: 1.25, rba_alpha: 0.05,
    bootstrap_replicates: 1000, bootstrap_seed: 20260824
  };
  var CHOICES = { design: "2x2", integration: "linear-up-log-down", missingness: "exclude-and-bridge", iv_bolus_c0: "back-extrapolate", engine: "tensor" };
  var COLUMN_DEFAULTS = { id: "USUBJID", time: "ACTUAL_TIME", concentration: "CONC", dose: "DOSE", route: "ROUTE", period: "PERIOD", treatment: "TREATMENT" };
  var BLQ_DEFAULTS = { blq_predose: "zero", blq_postdose: "exclude", blq_terminal: "exclude" };
  var METRIC_LABELS = { auclast: "AUClast", cmax: "Cmax" };
  // Other names the study design columns commonly carry, tried in order.
  var COLUMN_GUESSES = {
    period: ["PERIOD", "APERIOD", "PERIODN", "PER", "VISIT"],
    treatment: ["TREATMENT", "TRT", "TRTA", "TRT01A", "ACTTRT", "FORMULATION", "TRTP"],
    sequence: ["SEQUENCE", "SEQ", "TRTSEQ", "TRTSEQP", "TRTSEQA"],
    subject: ["SUBJECT", "SUBJID", "SUBJECT_ID"]
  };

  var last = null;
  var ranVersion = null;
  var ranSig = null;
  var ranConfig = null;
  var layout = null;
  var layoutSeq = 0;
  var layoutTimer = null;
  var designTouched = false;
  var customDirty = false;
  var settingDesign = false;

  function el(tag, className, text) {
    var node = document.createElement(tag);
    if (className) { node.className = className; }
    if (text !== undefined) { node.textContent = text; }
    return node;
  }

  function isNum(x) { return typeof x === "number" && isFinite(x); }
  function fmt(x, digits) { return isNum(x) ? Number(x.toPrecision(digits || 4)).toString() : "not available"; }
  function list(x) { return x === null || x === undefined ? [] : [].concat(x); }
  function value(name) { return form.elements[name] ? String(form.elements[name].value) : ""; }
  function num(name) {
    var raw = value(name).trim();
    return raw === "" ? NaN : Number(raw);
  }
  function metricLabel(m) { return METRIC_LABELS[m] || m; }
  function plural(n, one, many) { return n + " " + (n === 1 ? one : many); }

  // ---- columns --------------------------------------------------------------------

  // The role selects (id, time, ...) are filled by the Data view's mapping. These four are
  // specific to a study design and follow the loaded data: a recognised name is preselected, a
  // choice is kept while the data stay the same, and a new dataset starts from its own names
  // (a column left over from the previous dataset is not carried over).
  // A launcher that turned guessing off (opnca_serve(guess_roles = FALSE), opnca-r#57) leaves
  // these four unselected; its preset mapping can still name period, treatment and sequence.
  function guessing() { return !(window.opncaConfig && window.opncaConfig.guess_roles === false); }
  function presetColumn(role, columns) {
    var cfg = window.opncaConfig || {};
    var ds = window.opncaDataset;
    var preset = ds && ds.source && ds.source.kind === "file" ? cfg.preset_mapping : null;
    var name = preset && typeof preset[role] === "string" ? preset[role] : "";
    return columns.indexOf(name) !== -1 ? name : "";
  }

  var filledSig;
  function fillColumns() {
    var fresh = window.opncaSchemaSig !== filledSig;
    filledSig = window.opncaSchemaSig;
    var columns = (window.opncaColumns || []).filter(function (c) { return !/^OPNCA_/.test(c); });
    var upper = columns.map(function (c) { return c.toUpperCase(); });
    ["period", "treatment", "sequence", "subject"].forEach(function (role) {
      var select = form.elements[role];
      var keep = fresh ? "" : select.value;
      var first = select.querySelector('option[value=""]');
      select.innerHTML = "";
      if (first) { select.appendChild(first); }
      columns.forEach(function (c) {
        var option = el("option", null, c);
        option.value = c;
        select.appendChild(option);
      });
      var pick = columns.indexOf(keep) !== -1 ? keep : "";
      if (!pick) { pick = presetColumn(role, columns); }
      if (!pick && guessing() && COLUMN_GUESSES[role] && role !== "subject") {
        COLUMN_GUESSES[role].some(function (name) {
          var at = upper.indexOf(name);
          if (at !== -1) { pick = columns[at]; }
          return at !== -1;
        });
      }
      select.value = pick;
    });
  }

  // The relationship between the limits and alpha, stated at the fields and checked together.
  function updateRelations() {
    var lo = num("lower_limit"), hi = num("upper_limit"), alpha = num("alpha");
    var help = document.getElementById("be-help-limits");
    var level = isFinite(alpha) ? Math.round((1 - 2 * alpha) * 1000) / 10 : NaN;
    help.textContent = isFinite(level) && isFinite(lo) && isFinite(hi)
      ? "Equivalence is concluded when the " + level + "% confidence interval of the geometric mean ratio lies within " + lo + " to " + hi +
        ". Alpha " + alpha + " gives a " + level + "% interval, as in a two one-sided test. The limits are ratios, so both are above 0 and the upper is above the lower."
      : "The equivalence test needs a lower limit, an upper limit and an alpha.";
  }

  // ---- study layout ---------------------------------------------------------------

  function patternText(treatments) { return list(treatments).join(" > "); }

  function renderLayout(message) {
    layoutDiv.innerHTML = "";
    if (message) {
      layoutDiv.appendChild(el("p", "muted small", message));
      return;
    }
    if (!layout) { return; }
    var l = layout;
    var lines = [];
    lines.push(plural(l.n_subjects, "subject", "subjects") + ", " + plural(l.n_profiles, "profile", "profiles") +
      ", periods " + list(l.periods).join(", ") + ".");
    var orders = list(l.patterns).map(function (p) { return patternText(p.treatments) + " (" + plural(p.n_subjects, "subject", "subjects") + ")"; });
    lines.push("Orders of treatments: " + orders.join("; ") + ".");
    var labels = list(l.treatments).map(function (t) {
      return t.label + (t.normalized !== t.label ? " (read as " + t.normalized + ")" : "");
    });
    lines.push("Treatment codes: " + labels.join(", ") + ".");
    var suggested = l.built_in && l.built_in.suggested;
    if (suggested) {
      lines.push("This layout fits the " + suggested + " design.");
    } else if (l.built_in && l.built_in.treatments_are_r_t === false) {
      lines.push("The built-in designs need treatments that read as R and T, so use a custom design for these codes.");
    } else {
      lines.push("No built-in design has this many periods per subject; a custom design can describe it.");
    }
    if (l.n_incomplete_subjects > 0) {
      lines.push(plural(l.n_incomplete_subjects, "subject lacks", "subjects lack") + " some periods (for example " +
        list(l.incomplete_subjects).slice(0, 3).join(", ") + "). They are analysed with the periods they have.");
    }
    if (l.n_rows_ignored > 0) {
      lines.push(plural(l.n_rows_ignored, "row has", "rows have") + " no subject, period or treatment and cannot be placed in a design.");
    }
    if (list(l.problems).length) {
      lines.push(plural(l.problems.length, "subject receives", "subjects receive") + " more than one treatment in a period (for example " +
        l.problems[0].subject + "): check the period and treatment columns.");
    }
    lines.forEach(function (line) { layoutDiv.appendChild(el("p", "small", line)); });
  }

  function layoutBody() {
    var body = { id: value("id"), period: value("period"), treatment: value("treatment") };
    if (value("subject")) { body.subject = value("subject"); }
    return body;
  }

  async function loadLayout() {
    var mine = ++layoutSeq;
    var body = layoutBody();
    if (!window.opncaColumns || !window.opncaColumns.length || !body.id || !body.period || !body.treatment) {
      layout = null;
      renderLayout("Choose the subject, period and treatment columns to see the study design.");
      return;
    }
    try {
      var result = await window.opncaApi.postJson("/api/v1/analysis/bioequivalence/design", body);
      if (mine !== layoutSeq) { return; }
      layout = result;
      renderLayout();
      var suggested = layout.built_in && layout.built_in.suggested;
      if (!designTouched) {
        // Until the design is chosen by hand, it follows what the data look like.
        setDesign(suggested || "custom");
      }
      if (!customDirty) { renderCustom(layout.draft); }
      checkCustom();
    } catch (err) {
      if (mine !== layoutSeq) { return; }
      layout = null;
      renderLayout("The study design could not be read: " + err.message);
    }
  }

  function scheduleLayout() {
    clearTimeout(layoutTimer);
    layoutTimer = setTimeout(loadLayout, 120);
  }

  function setDesign(design) {
    settingDesign = true;
    form.elements.design.value = design;
    settingDesign = false;
    if (kit) { kit.refresh(); }
    renderCode();
  }

  // ---- custom design editor -------------------------------------------------------

  function parseList(text) {
    return String(text || "").split(",").map(function (s) { return s.trim(); }).filter(function (s) { return s !== ""; });
  }

  function readCustom() {
    var treatments = parseList(value("design_treatments"));
    var tests = Array.prototype.slice.call(testsDiv.querySelectorAll("input[type=checkbox]:checked:not(:disabled)")).map(function (c) { return c.value; });
    var rows = Array.prototype.slice.call(sequencesDiv.querySelectorAll(".be-seq-row")).map(function (row) {
      return {
        name: row.querySelector("[name=seq_name]").value.trim(),
        treatments: parseList(row.querySelector("[name=seq_treatments]").value)
      };
    });
    return {
      name: value("design_name").trim(),
      treatments: treatments,
      reference_treatment: value("design_reference"),
      test_treatments: tests,
      sequences: rows
    };
  }

  function sequenceRow(seq) {
    var row = el("div", "be-seq-row");
    var name = el("label", null, "Sequence name ");
    var nameInput = el("input");
    nameInput.type = "text";
    nameInput.name = "seq_name";
    nameInput.value = seq.name;
    name.appendChild(nameInput);
    var order = el("label", null, "Treatments in period order ");
    var orderInput = el("input");
    orderInput.type = "text";
    orderInput.name = "seq_treatments";
    orderInput.value = list(seq.treatments).join(", ");
    order.appendChild(orderInput);
    var count = el("span", "muted small be-seq-count");
    var remove = el("button", "ghost", "Remove");
    remove.type = "button";
    remove.setAttribute("aria-label", "Remove the sequence " + seq.name);
    remove.addEventListener("click", function () {
      row.remove();
      customDirty = true;
      checkCustom();
      renderCode();
    });
    row.appendChild(name);
    row.appendChild(order);
    row.appendChild(count);
    row.appendChild(remove);
    return row;
  }

  function renderTests(treatments, reference, tests) {
    testsDiv.innerHTML = "";
    var others = treatments.filter(function (t) { return t !== reference; });
    if (!others.length) { return; }
    testsDiv.appendChild(el("span", "muted small", "Test treatments: "));
    others.forEach(function (t) {
      var label = el("label", "check-row");
      var box = el("input");
      box.type = "checkbox";
      box.value = t;
      box.checked = tests === null || tests.indexOf(t) !== -1;
      label.appendChild(box);
      label.appendChild(document.createTextNode(" " + t));
      testsDiv.appendChild(label);
    });
  }

  function renderReference(treatments, reference) {
    var select = form.elements.design_reference;
    select.innerHTML = "";
    treatments.forEach(function (t) {
      var option = el("option", null, t);
      option.value = t;
      select.appendChild(option);
    });
    select.value = treatments.indexOf(reference) !== -1 ? reference : (treatments[0] || "");
  }

  function renderCustom(draft) {
    if (!draft) {
      form.elements.design_treatments.value = "";
      renderReference([], "");
      renderTests([], "", null);
      sequencesDiv.innerHTML = "";
      return;
    }
    form.elements.design_name.value = draft.name;
    form.elements.design_treatments.value = list(draft.treatments).join(", ");
    renderReference(list(draft.treatments), draft.reference_treatment);
    renderTests(list(draft.treatments), draft.reference_treatment, list(draft.test_treatments));
    sequencesDiv.innerHTML = "";
    list(draft.sequences).forEach(function (s) { sequencesDiv.appendChild(sequenceRow(s)); });
    customDirty = false;
    if (kit) { kit.refresh(); }
    checkCustom();
    renderCode();
  }

  // The treatments list was edited: keep the reference and the ticked tests where they
  // are still listed.
  function treatmentsEdited() {
    var treatments = parseList(value("design_treatments"));
    var tests = readCustom().test_treatments;
    renderReference(treatments, value("design_reference"));
    renderTests(treatments, value("design_reference"), tests.length ? tests : null);
  }

  // Which sequence each order found in the data follows, and the problems of the design as
  // typed. Returns the errors; also states the matches beside each sequence.
  function checkCustom() {
    var errors = [];
    if (value("design") !== "custom") {
      designCheck.textContent = "";
      return errors;
    }
    var c = readCustom();
    var f = form.elements;
    var notes = [];
    var seen = {};
    if (c.treatments.length < 2) {
      errors.push({ el: f.design_treatments, message: "List at least two treatment codes, separated by commas." });
    }
    var dup = c.treatments.filter(function (t, i) { return c.treatments.indexOf(t) !== i; })[0];
    if (dup !== undefined) { errors.push({ el: f.design_treatments, message: "The treatment " + dup + " is listed twice." }); }
    if (!c.name) { errors.push({ el: f.design_name, message: "Give the design a name." }); }
    if (c.treatments.length >= 2 && c.treatments.indexOf(c.reference_treatment) === -1) {
      errors.push({ el: f.design_reference, message: "Choose the reference from the listed treatments." });
    }
    if (c.treatments.length >= 2 && c.test_treatments.length === 0) {
      errors.push({ el: f.design_treatments, message: "Choose at least one test treatment to compare with the reference." });
    }
    if (c.sequences.length === 0) {
      errors.push({ el: document.getElementById("be-add-sequence"), message: "Declare at least one sequence." });
    }
    var counts = {};
    Array.prototype.slice.call(sequencesDiv.querySelectorAll(".be-seq-row")).forEach(function (row, i) {
      var s = c.sequences[i];
      var nameInput = row.querySelector("[name=seq_name]");
      var orderInput = row.querySelector("[name=seq_treatments]");
      if (!s.name) {
        errors.push({ el: nameInput, message: "Give the sequence a name." });
      } else if (seen[s.name]) {
        errors.push({ el: nameInput, message: "Two sequences are named " + s.name + "." });
      }
      seen[s.name] = true;
      var unknown = s.treatments.filter(function (t) { return c.treatments.indexOf(t) === -1; });
      if (!s.treatments.length) {
        errors.push({ el: orderInput, message: "List the treatments of sequence " + (s.name || "this sequence") + " in period order." });
      } else if (unknown.length) {
        errors.push({ el: orderInput, message: "Sequence " + (s.name || "") + " uses " + unknown.join(", ") + ", which is not a listed treatment." });
      }
      var n = 0;
      if (layout) {
        list(layout.patterns).forEach(function (p) {
          if (patternText(p.treatments) === patternText(s.treatments)) { n += p.n_subjects; }
        });
      }
      counts[patternText(s.treatments)] = true;
      row.querySelector(".be-seq-count").textContent = layout ? plural(n, "subject follows", "subjects follow") + " this order" : "";
    });
    if (layout) {
      var uncovered = list(layout.patterns).filter(function (p) { return !counts[patternText(p.treatments)]; });
      uncovered.forEach(function (p) {
        errors.push({
          el: document.getElementById("be-add-sequence"),
          message: plural(p.n_subjects, "subject follows", "subjects follow") + " the order " + patternText(p.treatments) +
            ", which matches no sequence. Add it as a sequence or reset to the draft."
        });
      });
      if (!uncovered.length && !errors.length) {
        notes.push("Every subject's order of treatments matches a sequence.");
      }
    }
    designCheck.textContent = notes.join(" ");
    return errors;
  }

  // ---- request ----------------------------------------------------------------------

  function blqRulesRequired() { return !!(window.opncaConfig && window.opncaConfig.require_blq_rules); }
  function chosenBlqRules() {
    var analysis = window.opncaAnalysisConfig ? window.opncaAnalysisConfig() : {};
    var chosen = {};
    Object.keys(BLQ_DEFAULTS).forEach(function (rule) { if (analysis[rule]) { chosen[rule] = analysis[rule]; } });
    return chosen;
  }
  function unsetBlqRules() {
    if (!blqRulesRequired()) { return []; }
    var chosen = chosenBlqRules();
    return Object.keys(BLQ_DEFAULTS).filter(function (rule) { return !chosen[rule]; });
  }
  function showBlqNote() {
    var unset = unsetBlqRules();
    blqNote.hidden = unset.length === 0;
    blqNote.textContent = unset.length === 0 ? "" : "Choose the BLQ rules on the Analyze view first: " + unset.join(", ") + " not set.";
    return unset;
  }

  function buildConfig() {
    var data = new FormData(form);
    var config = {};
    ["id", "time", "concentration", "dose", "route", "period", "treatment"].forEach(function (key) { config[key] = data.get(key) || ""; });
    ["sequence", "subject", "lloq", "blq", "missing", "excluded"].forEach(function (key) {
      var v = data.get(key);
      config[key] = v ? v : null;
    });
    Object.keys(CHOICES).forEach(function (key) { config[key] = data.get(key) || CHOICES[key]; });
    config.metrics = data.getAll("be_metric");
    ["alpha", "lower_limit", "upper_limit", "rba_alpha"].forEach(function (key) {
      var v = data.get(key);
      config[key] = v === null || v === "" ? DEFAULTS[key] : Number(v);
    });
    config.joint = !!data.get("joint");
    config.bootstrap = !!data.get("bootstrap");
    config.sensitivity = !!data.get("sensitivity");
    if (config.bootstrap) {
      ["bootstrap_replicates", "bootstrap_seed"].forEach(function (key) {
        var v = data.get(key);
        config[key] = v === null || v === "" ? DEFAULTS[key] : Number(v);
      });
    }
    if (config.design === "custom") { config.design_custom = readCustom(); }
    return config;
  }

  function requestBody(config) {
    var body = Object.assign({}, config);
    body.units = window.opncaUnits ? window.opncaUnits() : undefined;
    Object.assign(body, chosenBlqRules());
    return body;
  }

  // The design file as the lines of its YAML (the same lines the server writes).
  function designYamlLines(d) {
    var q = JSON.stringify;
    var items = function (x) { return "[" + x.map(q).join(", ") + "]"; };
    return ["name: " + q(d.name), "treatments: " + items(d.treatments), "reference_treatment: " + q(d.reference_treatment), "sequences:"]
      .concat(d.sequences.map(function (s) { return "  - {name: " + q(s.name) + ", treatments: " + items(s.treatments) + "}"; }));
  }

  function renderCode() {
    var config = buildConfig();
    var blq = blqRulesRequired() ? chosenBlqRules() : Object.assign({}, BLQ_DEFAULTS, chosenBlqRules());
    R.setCode(codeOutput, config.excluded, function (exclusionCode) {
      var custom = config.design === "custom" && config.design_custom;
      var head = R.loadLines();
      if (exclusionCode) { head.push("", exclusionCode); }
      var setup = [];
      if (custom) {
        var d = config.design_custom;
        setup.push("# The custom design, written to the file that opnca_bioequivalence() reads");
        setup.push("design_file <- tempfile(fileext = \".yaml\")");
        setup.push("writeLines(c(");
        setup.push(designYamlLines(d).map(function (line) { return "  " + R.quote(line); }).join(",\n"));
        setup.push("), design_file)");
      }
      var othersTests = custom ? config.design_custom.treatments.filter(function (t) { return t !== config.design_custom.reference_treatment; }) : [];
      var testsDiffer = custom && (config.design_custom.test_treatments.length !== othersTests.length);
      var args = [
        { name: "id", value: config.id, default: COLUMN_DEFAULTS.id, raw: R.quote(config.id) },
        { name: "time", value: config.time, default: COLUMN_DEFAULTS.time, raw: R.quote(config.time) },
        { name: "concentration", value: config.concentration, default: COLUMN_DEFAULTS.concentration, raw: R.quote(config.concentration) },
        { name: "dose", value: config.dose, default: COLUMN_DEFAULTS.dose, raw: R.quote(config.dose) },
        { name: "route", value: config.route, default: COLUMN_DEFAULTS.route, raw: R.quote(config.route) },
        { name: "period", value: config.period, default: COLUMN_DEFAULTS.period, raw: R.quote(config.period) },
        { name: "treatment", value: config.treatment, default: COLUMN_DEFAULTS.treatment, raw: R.quote(config.treatment) },
        { name: "sequence", value: config.sequence, raw: R.quote(config.sequence) },
        { name: "subject", value: config.subject, raw: R.quote(config.subject) },
        { name: "design", value: custom ? null : config.design, default: CHOICES.design, raw: R.quote(config.design) },
        { name: "design_file", value: custom ? "design_file" : null, raw: "design_file" },
        { name: "test_treatments", value: testsDiffer ? config.design_custom.test_treatments : null,
          raw: R.rVector(testsDiffer ? config.design_custom.test_treatments : [], true) },
        { name: "metrics", value: config.metrics, default: ["auclast", "cmax"], raw: R.rVector(config.metrics, true) },
        { name: "alpha", value: config.alpha, default: DEFAULTS.alpha, raw: String(config.alpha) },
        { name: "lower_limit", value: config.lower_limit, default: DEFAULTS.lower_limit, raw: String(config.lower_limit) },
        { name: "upper_limit", value: config.upper_limit, default: DEFAULTS.upper_limit, raw: String(config.upper_limit) },
        { name: "rba_alpha", value: config.rba_alpha, default: DEFAULTS.rba_alpha, raw: String(config.rba_alpha) },
        { name: "joint", value: config.joint ? true : null, raw: "TRUE" },
        { name: "bootstrap", value: config.bootstrap ? true : null, raw: "TRUE" },
        { name: "bootstrap_replicates", value: config.bootstrap ? config.bootstrap_replicates : null, default: DEFAULTS.bootstrap_replicates, raw: String(config.bootstrap_replicates) + "L" },
        { name: "bootstrap_seed", value: config.bootstrap ? config.bootstrap_seed : null, default: DEFAULTS.bootstrap_seed, raw: String(config.bootstrap_seed) },
        { name: "sensitivity", value: config.sensitivity ? true : null, raw: "TRUE" },
        { name: "lloq", value: config.lloq, raw: R.quote(config.lloq) },
        { name: "blq", value: config.blq, raw: R.quote(config.blq) },
        { name: "missing", value: config.missing, raw: R.quote(config.missing) },
        { name: "excluded", value: exclusionCode === null ? null : config.excluded, raw: R.quote(config.excluded) },
        { name: "blq_predose", value: blq.blq_predose || null, default: BLQ_DEFAULTS.blq_predose, raw: R.quote(blq.blq_predose) },
        { name: "blq_postdose", value: blq.blq_postdose || null, default: BLQ_DEFAULTS.blq_postdose, raw: R.quote(blq.blq_postdose) },
        { name: "blq_terminal", value: blq.blq_terminal || null, default: BLQ_DEFAULTS.blq_terminal, raw: R.quote(blq.blq_terminal) },
        { name: "missingness", value: config.missingness, default: CHOICES.missingness, raw: R.quote(config.missingness) },
        { name: "integration", value: config.integration, default: CHOICES.integration, raw: R.quote(config.integration) },
        { name: "iv_bolus_c0", value: config.iv_bolus_c0, default: CHOICES.iv_bolus_c0, raw: R.quote(config.iv_bolus_c0) },
        { name: "engine", value: config.engine, default: CHOICES.engine, raw: R.quote(config.engine) },
        window.opncaUnitsArg()
      ];
      return head.join("\n") + "\n\n" + (setup.length ? setup.join("\n") + "\n\n" : "") +
        R.render("be", "opnca_bioequivalence", R.dataName(), args) + "\nbe";
    }).then(checkStale);
  }

  function checkStale() {
    if (!last) { return; }
    var changedData = ranVersion !== null && ranVersion !== window.opncaDataVersion;
    var changedSettings = ranConfig !== JSON.stringify(requestBody(buildConfig()));
    staleBanner.hidden = !(changedData || changedSettings);
    staleBanner.textContent = changedData
      ? "The data, column mapping or exclusions changed after this run. Assess again to update it."
      : "The settings changed after this run. Assess again to update it.";
  }

  // ---- validation ---------------------------------------------------------------------

  function extraRules() {
    var f = form.elements;
    var errors = [];
    var lo = num("lower_limit"), hi = num("upper_limit"), alpha = num("alpha"), rba = num("rba_alpha");
    if (isFinite(lo) && lo <= 0) { errors.push({ el: f.lower_limit, message: "Limits are ratios, so the lower limit must be above 0." }); }
    if (isFinite(lo) && isFinite(hi) && lo > 0 && hi <= lo) {
      errors.push({ el: f.upper_limit, message: "The upper limit must be above the lower limit (" + lo + ")." });
    }
    if (isFinite(alpha) && (alpha <= 0 || alpha >= 0.5)) {
      errors.push({ el: f.alpha, message: "Alpha must be above 0 and below 0.5, because the interval is a (1 - 2 x alpha) confidence interval." });
    }
    if (isFinite(rba) && (rba <= 0 || rba >= 1)) {
      errors.push({ el: f.rba_alpha, message: "The difference-from-zero alpha must be above 0 and below 1." });
    }
    if (!new FormData(form).getAll("be_metric").length) {
      errors.push({ el: form.querySelector("[name=be_metric]"), message: "Choose at least one metric." });
    }
    var design = value("design");
    if (design !== "custom" && layout && layout.built_in) {
      var fit = list(layout.built_in.fits).filter(function (d) { return d.design === design; })[0];
      if (fit && !fit.fits) {
        errors.push({
          el: f.design,
          message: fit.reason + (layout.built_in.suggested ? " The layout fits the " + layout.built_in.suggested + " design." : " Use a custom design.")
        });
      }
    }
    if (design === "custom") { errors = errors.concat(checkCustom()); }
    return errors;
  }

  // ---- results ------------------------------------------------------------------------

  function statCard(card, rows, note) {
    window.opncaTableRender.stats(card, rows);
    if (note) { card.appendChild(el("p", "muted small", note)); }
    return card;
  }

  function unavailable(r, key) { return r.unavailable && r.unavailable[key] ? r.unavailable[key] : ""; }

  function decisionCard(r, row, s) {
    var passed = row.is_be_regulatory === true;
    var card = el("div", "card dp-decision " + (passed ? "dp-pass" : "dp-fail"));
    var level = Math.round((1 - 2 * s.alpha) * 1000) / 10;
    card.appendChild(el("h4", null, metricLabel(row.metric) + ": " + row.test_treatment + " versus " + row.reference_treatment));
    card.appendChild(el("p", "muted small", "Equivalence test: the " + level + "% confidence interval of the geometric mean ratio must lie within " +
      fmt(s.lower_limit, 3) + " to " + fmt(s.upper_limit, 3) + "."));
    var verdict = el("p", "dp-verdict");
    verdict.appendChild(el("span", "badge " + (passed ? "badge-ok" : "badge-warn"), passed ? "Bioequivalent" : "Bioequivalence not shown"));
    verdict.appendChild(document.createTextNode(" under this criterion"));
    card.appendChild(verdict);
    var rows = [
      { label: "Geometric mean ratio", value: fmt(row.gmr) },
      { label: level + "% interval", value: fmt(row.ci_lower) + " to " + fmt(row.ci_upper) },
      { label: "TOST p-value", value: fmt(row.p_value_tost, 3) },
      { label: "Intra-subject CV", value: isNum(row.intra_subject_cv) ? (row.intra_subject_cv * 100).toFixed(1) + "%" : "not available" },
      { label: "Degrees of freedom", value: fmt(row.df) },
      { label: "SE of log difference", value: fmt(row.se_log_diff) }
    ];
    if (row.rsabe_applicable === true) {
      rows.push({ label: "Reference-scaled (RSABE)", value: row.rsabe_passed === true ? "passed" : "not passed", tone: row.rsabe_passed === true ? null : "warn" });
    }
    var notes = [unavailable(r, "p_value_tost")].filter(Boolean);
    statCard(card, rows, notes.join(" "));
    var rba = el("p", "muted small", "Difference from zero (a different question, not an equivalence test): ratio " +
      fmt(row.rba_ci_lower) + " to " + fmt(row.rba_ci_upper) + " at " + Math.round((1 - row.rba_alpha) * 1000) / 10 + "%, p = " +
      fmt(row.p_value_difference, 3) + "; " + (row.is_significantly_different === true ? "significantly different from 1." : "not significantly different from 1."));
    card.appendChild(rba);
    return card;
  }

  function renderDecisions(r) {
    decisionsDiv.innerHTML = "";
    list(r.summaries).forEach(function (row) { decisionsDiv.appendChild(decisionCard(r, row, r.settings)); });
  }

  function renderExtra(r) {
    extraDiv.innerHTML = "";
    if (r.joint) {
      var card = el("div", "card");
      card.appendChild(el("h4", null, "Joint test of AUClast and Cmax"));
      statCard(card, [
        { label: "Result", value: r.joint.joint_passed === true ? "passed" : "not passed", tone: r.joint.joint_passed === true ? null : "warn" },
        { label: "Hotelling F", value: fmt(r.joint.hotelling_f_stat) },
        { label: "p-value", value: fmt(r.joint.joint_p_value, 3) },
        { label: "Correlation of the two contrasts", value: fmt(r.joint.correlation_auc_cmax) }
      ], "Both metrics are evaluated together, whichever metrics are ticked.");
      extraDiv.appendChild(card);
    }
    if (r.bootstrap && list(r.bootstrap).length) {
      var boot = el("div", "card");
      boot.appendChild(el("h4", null, "Wild bootstrap interval"));
      statCard(boot, list(r.bootstrap).map(function (b) {
        return {
          label: metricLabel(b.metric), value: fmt(b.ci_lower) + " to " + fmt(b.ci_upper) + (b.bootstrap_passed === true ? ", within the limits" : ", not within the limits"),
          tone: b.bootstrap_passed === true ? null : "warn"
        };
      }), "Replicates: " + r.settings.bootstrap_replicates + ", seed " + r.settings.bootstrap_seed + ".");
      extraDiv.appendChild(boot);
    }
  }

  function renderNotes(r) {
    notesList.innerHTML = "";
    list(r.notes).forEach(function (n) { notesList.appendChild(el("li", null, n)); });
    var gone = Object.keys(r.unavailable || {}).map(function (k) { return k + ": " + r.unavailable[k]; });
    gone.forEach(function (n) { notesList.appendChild(el("li", null, "Not available, " + n)); });
  }

  function renderSummaryLine(r) {
    var s = r.settings;
    var d = r.design.kind === "custom" ? "custom design \"" + r.design.name + "\"" : "the " + r.design.name + " design";
    summaryLine.textContent = "Analysed " + plural(r.layout.n_subjects, "subject", "subjects") + " (" + plural(r.layout.n_profiles, "profile", "profiles") +
      ") with " + d + ", AUC integration " + s.integration + ", " + s.engine + " engine." +
      (r.layout.n_incomplete_subjects > 0 ? " " + plural(r.layout.n_incomplete_subjects, "subject lacks", "subjects lack") + " some periods and contribute the periods they have." : "");
  }

  function renderChart(r) {
    var c = theme.colors();
    var s = r.settings;
    var rows = list(r.summaries);
    var labels = rows.map(function (row) { return metricLabel(row.metric) + ", " + row.test_treatment + "/" + row.reference_treatment; });
    var traces = [{
      x: rows.map(function (row) { return row.gmr; }), y: labels, mode: "markers", type: "scatter", name: "Ratio and equivalence interval",
      marker: { color: c.accent, size: 9 },
      error_x: {
        type: "data", symmetric: false, color: c.accent, thickness: 2, width: 6,
        array: rows.map(function (row) { return row.ci_upper - row.gmr; }),
        arrayminus: rows.map(function (row) { return row.gmr - row.ci_lower; })
      }
    }];
    var lows = rows.map(function (row) { return row.ci_lower; }).concat([s.lower_limit]);
    var highs = rows.map(function (row) { return row.ci_upper; }).concat([s.upper_limit]);
    var boot = list(r.bootstrap);
    if (boot.length) {
      var bootLabels = boot.map(function (b) { return metricLabel(b.metric) + ", bootstrap"; });
      traces.push({
        x: boot.map(function (b) { return b.gmr_mean; }), y: bootLabels, mode: "markers", type: "scatter", name: "Bootstrap interval",
        marker: { color: c.muted, size: 8, symbol: "diamond" },
        error_x: {
          type: "data", symmetric: false, color: c.muted, thickness: 2, width: 6,
          array: boot.map(function (b) { return b.ci_upper - b.gmr_mean; }),
          arrayminus: boot.map(function (b) { return b.gmr_mean - b.ci_lower; })
        }
      });
      lows = lows.concat(boot.map(function (b) { return b.ci_lower; }));
      highs = highs.concat(boot.map(function (b) { return b.ci_upper; }));
    }
    var lo = Math.min.apply(null, lows), hi = Math.max.apply(null, highs);
    var pad = (hi - lo) * 0.06 || 0.05;
    var line = function (x, dash) { return { type: "line", xref: "x", yref: "paper", x0: x, x1: x, y0: 0, y1: 1, line: { color: c.muted, dash: dash, width: 1.5 } }; };
    theme.draw(chartDiv, traces, theme.layout({
      margin: { t: 24, r: 16, b: 56, l: 150 }, showlegend: boot.length > 0, legend: { orientation: "h", y: -0.25 },
      xaxis: { title: "Geometric mean ratio (test / reference)", range: [lo - pad, hi + pad] },
      yaxis: { autorange: "reversed", type: "category" },
      shapes: [line(s.lower_limit, "dash"), line(s.upper_limit, "dash"), line(1, "dot")]
    }), { figure: "be-forest" });
  }

  function shown(rows, r) {
    // A value the core does not compute is shown as not available, never as blank or zero.
    var gone = Object.keys(r.unavailable || {});
    return rows.map(function (row) {
      var copy = {};
      Object.keys(row).forEach(function (k) { copy[k] = row[k] === null && gone.indexOf(k) !== -1 ? "not available" : row[k]; });
      return copy;
    });
  }

  function renderTables(r) {
    var T = window.opncaTableRender;
    var summary = list(r.summaries);
    var joint = r.joint ? [r.joint] : [];
    var bootstrap = list(r.bootstrap);
    var sensitivity = list(r.sensitivity);
    var tables = [{ name: "Summary", rows: summary }];
    if (joint.length) { tables.push({ name: "Joint test", rows: joint }); }
    if (bootstrap.length) { tables.push({ name: "Bootstrap", rows: bootstrap }); }
    if (sensitivity.length) { tables.push({ name: "Sensitivity", rows: sensitivity }); }
    window.opncaPublishAdvanced("bioequivalence", { label: "Bioequivalence", tables: tables });
    function tab(rows, empty) {
      return function (body) {
        var wrapper = el("div", "table-scroll");
        body.appendChild(wrapper);
        T.render(wrapper, rows, { emptyMessage: empty, maxRows: 200 });
      };
    }
    var tabs = [{ label: "Summary", count: summary.length, build: tab(shown(summary, r), "No rows.") }];
    if (joint.length) { tabs.push({ label: "Joint test", count: 1, build: tab(joint, "") }); }
    if (bootstrap.length) { tabs.push({ label: "Bootstrap", count: bootstrap.length, build: tab(bootstrap, "") }); }
    if (sensitivity.length) {
      tabs.push({
        label: "Sensitivity", count: sensitivity.length, build: function (body) {
          body.appendChild(el("p", "muted small", "The samples with the most leverage on the ratio and its interval, per metric. A sample flagged as below the limit of quantification has no sensitivity."));
          tab(sensitivity, "")(body);
        }
      });
    }
    if (r.design.yaml) {
      tabs.push({
        label: "Design file", count: list(r.design.yaml).length, build: function (body) {
          body.appendChild(el("p", "muted small", "The design file written for this run."));
          body.appendChild(el("pre", null, list(r.design.yaml).join("\n")));
        }
      });
    }
    tablesDiv.innerHTML = "";
    T.tabs(tablesDiv, tabs, { label: "Bioequivalence tables", selected: 0 });
  }

  function renderAll() {
    renderSummaryLine(last);
    renderDecisions(last);
    renderExtra(last);
    renderNotes(last);
    renderChart(last);
    renderTables(last);
  }

  // ---- events --------------------------------------------------------------------------

  document.addEventListener("opnca:schema", function () {
    fillColumns();
    designTouched = false;
    customDirty = false;
    scheduleLayout();
    renderCode();
    if (last && window.opncaSchemaSig !== ranSig) {
      // New data: the old result no longer describes it.
      last = null;
      window.opncaPublishAdvanced("bioequivalence", null);
      resultDiv.hidden = true;
      emptyCard.hidden = false;
    }
  });
  document.addEventListener("opnca:mapping", scheduleLayout);
  document.addEventListener("opnca:dataversion", function () { scheduleLayout(); checkStale(); });
  document.addEventListener("opnca:units", renderCode);
  document.addEventListener("opnca:theme", function () {
    if (last && !document.getElementById("panel-bioequivalence").hidden) { renderChart(last); }
  });
  document.addEventListener("opnca:view", function (event) {
    if (event.detail.view === "bioequivalence") {
      scheduleLayout();
      showBlqNote();
      if (last) { renderChart(last); }
    }
  });

  form.addEventListener("input", function (event) {
    updateRelations();
    var name = event.target && event.target.name;
    if (["id", "period", "treatment", "subject"].indexOf(name) !== -1) { scheduleLayout(); }
    if (name === "design_treatments") { treatmentsEdited(); }
    if (event.target && event.target.closest && event.target.closest("#be-custom")) { customDirty = true; }
    if (value("design") === "custom") { checkCustom(); }
    showBlqNote();
    renderCode();
  });
  form.addEventListener("change", function (event) {
    if (event.target && event.target.name === "design" && !settingDesign) {
      designTouched = true;
      if (value("design") === "custom" && !customDirty && layout) { renderCustom(layout.draft); }
    }
    if (value("design") === "custom") { checkCustom(); }
    renderCode();
  });

  document.getElementById("be-add-sequence").addEventListener("click", function () {
    var row = sequenceRow({ name: "Sequence " + (sequencesDiv.children.length + 1), treatments: [] });
    sequencesDiv.appendChild(row);
    customDirty = true;
    if (kit) { kit.refresh(); }
    row.querySelector("input").focus();
    checkCustom();
    renderCode();
  });
  document.getElementById("be-reset-design").addEventListener("click", function () {
    customDirty = false;
    renderCustom(layout ? layout.draft : null);
    window.opncaSetStatus("The custom design is reset to the draft read from the data.");
  });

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
    var valid = window.opncaForm.validate(form, { extra: extraRules });
    if (showBlqNote().length) { valid = false; }
    if (!valid) {
      window.opncaSetStatus("Fix the highlighted settings, then assess again.", true);
      return;
    }
    // The unit labels travel with the request: none to send while they are not valid, and a
    // session that requires them has none until they are typed (opnca-r#56).
    var unitsProblem = window.opncaUnitsProblem ? window.opncaUnitsProblem() : "";
    if (unitsProblem) {
      window.opncaSetStatus(unitsProblem + " Set the unit labels on the Data view first.", true);
      return;
    }
    var body = requestBody(buildConfig());
    try {
      window.opncaSetBusy(runButton, true);
      window.opncaSetStatus("Assessing bioequivalence...");
      last = await window.opncaApi.postJson("/api/v1/analysis/bioequivalence", body);
      ranVersion = window.opncaDataVersion;
      ranSig = window.opncaSchemaSig;
      ranConfig = JSON.stringify(body);
      staleBanner.hidden = true;
      emptyCard.hidden = true;
      resultDiv.hidden = false;
      renderAll();
      window.opncaSetStatus("Bioequivalence assessment complete.");
    } catch (err) {
      window.opncaSetStatus("Bioequivalence assessment failed: " + err.message, true);
    } finally {
      window.opncaSetBusy(runButton, false);
    }
  });

  var exclusionNote = window.opncaExclusionNote.mount(document.getElementById("be-exclusions"), {
    view: "bioequivalence",
    column: function () { return form.elements.excluded ? form.elements.excluded.value : ""; }
  });
  form.addEventListener("input", function () { exclusionNote.refresh(); });

  kit = window.opncaForm.init(form);
  updateRelations();
  fillColumns();
  renderCode();
  showBlqNote();
  scheduleLayout();
})();
