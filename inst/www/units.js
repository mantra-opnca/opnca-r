// Unit labels (opnca-r#32): the three words (concentration, time, dose) printed beside
// results. They are labels only. Nothing is converted or rescaled, and no unit is read from
// a column or a value. The server (and the Rust core behind it) validates every label; the
// checks here only give an early message and mirror the same rules: trimmed, not empty, no
// control characters, at most 64 characters, case and Unicode kept.
//
// Exposes window.opncaUnits() (the request/record shape), window.opncaUnitsAreDefault(),
// window.opncaUnitsProblem() and window.opncaUnitSuffix(role) (" (label)" when the label was
// changed, so a default session's axis titles read as they always did). Fires "opnca:units".
//
// A launcher can declare the labels (opnca_serve(mapping = list(units = ...)), opnca-r#56):
// the three fields then open filled and read-only ("set by the launcher"), nothing from this
// browser is applied, and "Restore the defaults" is hidden. With require_explicit_units and no
// declared labels the fields open empty, so the default labels are never assumed: the Analyze
// view stays unavailable until all three are typed. window.opncaUnitsLocked() and
// window.opncaUnitsRequired() say which mode the session is in; window.opncaUnitsUnset() is
// true while a session that requires the labels has none.
(function () {
  var DEFAULTS = { concentration: "ng/mL", time: "h", dose: "mg" };
  var ROLES = ["concentration", "time", "dose"];
  var MAX_CHARS = 64;
  var form = document.getElementById("unit-labels");
  var note = document.getElementById("unit-labels-note");
  var reset = document.getElementById("unit-labels-reset");
  var inputs = {};
  ROLES.forEach(function (role) {
    inputs[role] = document.getElementById("unit-" + role);
  });
  if (!form || !ROLES.every(function (role) { return inputs[role]; })) {
    window.opncaUnits = function () { return Object.assign({}, DEFAULTS); };
    window.opncaUnitsAreDefault = function () { return true; };
    window.opncaUnitsProblem = function () { return ""; };
    window.opncaUnitSuffix = function () { return ""; };
    window.opncaUnitsArg = function () { return { name: "units", value: null, raw: "" }; };
    window.opncaUnitsLocked = function () { return false; };
    window.opncaUnitsRequired = function () { return false; };
    window.opncaUnitsUnset = function () { return false; };
    return;
  }

  function value(role) {
    return String(inputs[role].value || "").trim();
  }

  function labelProblem(role, label) {
    if (label === "") {
      return "The " + role + " unit label must not be empty.";
    }
    // C0 and C1 control characters and DEL, as the core rejects them.
    if (/[\u0000-\u001f\u007f-\u009f]/.test(label)) {
      return "The " + role + " unit label must not contain control characters or newlines.";
    }
    var chars = Array.from(label).length;
    if (chars > MAX_CHARS) {
      return "The " + role + " unit label is " + chars + " characters long; the limit is " + MAX_CHARS + ".";
    }
    return "";
  }

  window.opncaUnits = function () {
    var out = {};
    ROLES.forEach(function (role) { out[role] = value(role); });
    return out;
  };

  window.opncaUnitsAreDefault = function () {
    return ROLES.every(function (role) { return value(role) === DEFAULTS[role]; });
  };

  function sessionConfig() { return window.opncaConfig || {}; }
  // The labels the launcher declared, or null.
  function declared() {
    var u = sessionConfig().units;
    return u && ROLES.every(function (role) { return typeof u[role] === "string"; }) ? u : null;
  }
  window.opncaUnitsLocked = function () { return !!declared(); };
  window.opncaUnitsRequired = function () { return !declared() && !!sessionConfig().require_explicit_units; };
  // A session that requires the labels has none until all three are valid.
  window.opncaUnitsUnset = function () {
    return window.opncaUnitsRequired() && !!window.opncaUnitsProblem();
  };

  // "" when the three labels are valid, else the first problem in plain words.
  window.opncaUnitsProblem = function () {
    for (var i = 0; i < ROLES.length; i++) {
      var problem = labelProblem(ROLES[i], value(ROLES[i]));
      if (problem) { return problem; }
    }
    return "";
  };

  // " (nmol/L)" for an axis title once the label was changed; "" otherwise or when invalid.
  // A chart of a finished run passes that run's own `units` (its results.config.units), so a
  // later edit of the inputs never relabels it; without them the live inputs are used.
  window.opncaUnitSuffix = function (role, units) {
    if (units) {
      var same = ROLES.every(function (r) { return String(units[r] || "").trim() === DEFAULTS[r]; });
      var label = String(units[role] || "").trim();
      return same || !label ? "" : " (" + label + ")";
    }
    if (window.opncaUnitsAreDefault() || window.opncaUnitsProblem()) { return ""; }
    return " (" + value(role) + ")";
  };

  function rQuote(text) {
    return '"' + String(text).replace(/\\/g, "\\\\").replace(/"/g, '\\"') + '"';
  }

  // The `units = opnca_units(...)` argument for a generated call, in the {name, value, raw}
  // shape opncaRCode.render() takes: omitted at the defaults, and while a label is invalid.
  window.opncaUnitsArg = function () {
    // Stated even when they are the defaults where the launcher declared them or requires them.
    var stated = window.opncaUnitsLocked() || window.opncaUnitsRequired();
    var show = (stated || !window.opncaUnitsAreDefault()) && !window.opncaUnitsProblem();
    var u = window.opncaUnits();
    return {
      name: "units", value: show ? u : null,
      raw: "opnca_units(concentration = " + rQuote(u.concentration) + ", time = " + rQuote(u.time) +
        ", dose = " + rQuote(u.dose) + ")"
    };
  };

  function storageKey() {
    var base = window.opncaMappingStorageKey ? window.opncaMappingStorageKey() : null;
    var persists = window.opncaPersistsMapping ? window.opncaPersistsMapping() : true;
    // The launcher's labels are never remembered or replaced by a remembered choice.
    return base && persists && !declared() ? base + ".units" : null;
  }

  function save() {
    var key = storageKey();
    if (!key) { return; }
    if (window.opncaUnitsAreDefault()) {
      window.opncaStorage.remove(key);
    } else {
      window.opncaStorage.set(key, JSON.stringify(window.opncaUnits()));
    }
  }

  // The load the fields were last filled for: an exclusion edit refreshes the schema of the same
  // load and must not discard what was typed (a required session starts empty, so that would
  // un-choose the labels).
  var filledFor = null;
  var wasLocked = false;

  function restore() {
    var lock = declared();
    var load = window.opncaDataset ? window.opncaDataset.loadId : null;
    if (!lock && !wasLocked && load !== null && load === filledFor) {
      render();
      return;
    }
    filledFor = load;
    wasLocked = !!lock;
    var key = storageKey();
    var saved = {};
    if (key) {
      try { saved = JSON.parse(window.opncaStorage.get(key) || "{}") || {}; } catch (e) { saved = {}; }
    }
    var required = window.opncaUnitsRequired();
    ROLES.forEach(function (role) {
      if (lock) {
        inputs[role].value = lock[role];
      } else if (typeof saved[role] === "string") {
        inputs[role].value = saved[role];
      } else {
        // The default words are filled in unless the session requires a choice.
        inputs[role].value = required ? "" : DEFAULTS[role];
      }
      inputs[role].readOnly = !!lock;
    });
    render();
  }

  // "set by the launcher" at each field (opnca-r#56), created once.
  var tags = {};
  function lockTag(role, on) {
    if (!tags[role] && !on) { return; }
    if (!tags[role]) {
      var label = inputs[role].closest("label");
      if (!label) { return; }
      tags[role] = document.createElement("span");
      tags[role].className = "unit-locked-tag muted small";
      tags[role].textContent = " set by the launcher";
      label.appendChild(tags[role]);
    }
    tags[role].hidden = !on;
  }

  function render() {
    var problem = window.opncaUnitsProblem();
    var locked = window.opncaUnitsLocked();
    ROLES.forEach(function (role) { lockTag(role, locked); });
    if (note) {
      if (locked) {
        var l = window.opncaUnits();
        note.textContent = "Set by the launcher: " + l.concentration + ", " + l.time + " and " + l.dose +
          ". They cannot be changed in this session. No value is converted; the numbers are used exactly as they are.";
      } else if (window.opncaUnitsUnset() && ROLES.every(function (role) { return value(role) === ""; })) {
        note.textContent = "This session needs you to type the three unit labels; none is assumed. " +
          "No value is converted; the numbers are used exactly as they are.";
      } else if (problem) {
        note.textContent = problem;
      } else if (window.opncaUnitsAreDefault()) {
        note.textContent = "Default labels (ng/mL, h, mg). Change them only if your data are in other units.";
      } else {
        var u = window.opncaUnits();
        note.textContent = "Results will be labelled " + u.concentration + ", " + u.time + " and " + u.dose +
          ". No value is converted; the numbers are used exactly as they are.";
      }
      note.classList.toggle("error", !locked && !!problem && !window.opncaUnitsUnset());
    }
    ROLES.forEach(function (role) {
      inputs[role].setAttribute("aria-invalid", labelProblem(role, value(role)) ? "true" : "false");
    });
    if (reset) { reset.hidden = locked || window.opncaUnitsAreDefault() || window.opncaUnitsRequired(); }
  }

  function changed() {
    render();
    save();
    document.dispatchEvent(new CustomEvent("opnca:units", { detail: window.opncaUnits() }));
  }

  ROLES.forEach(function (role) {
    inputs[role].addEventListener("input", changed);
  });
  if (reset) {
    reset.addEventListener("click", function () {
      ROLES.forEach(function (role) { inputs[role].value = DEFAULTS[role]; });
      changed();
    });
  }
  // A new dataset has its own remembered labels (or the defaults).
  document.addEventListener("opnca:schema", function () {
    restore();
    document.dispatchEvent(new CustomEvent("opnca:units", { detail: window.opncaUnits() }));
  });
  render();
})();
