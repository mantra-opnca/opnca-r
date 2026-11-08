// Shared form controls for the tool views (opnca-r#55): optional numeric fields with an
// explicit On/Off switch, settings that apply only to one choice, and field-level
// validation with an error summary. Each tool form used to repeat its own markup and
// handlers; this is the one place that owns them, driven by data attributes so a view opts
// in with markup rather than script. Nothing here computes a statistic or builds a request:
// a view still reads its own controls and sends its own body.
//
// Markup conventions
//
//   Optional number (a value that can be turned off; off means "no rule", never a huge value):
//     <div class="opt-number" data-opt-number="zscore">
//       <label class="opt-switch"><input type="checkbox" data-opt-switch checked />
//         <span class="opt-name">Z-score</span> <span class="opt-state"></span></label>
//       <p class="field-help" id="help-zscore">One sentence on what it does.</p>
//       <label class="opt-value">Threshold <input type="number" data-opt-input name="zscore" value="3" /></label>
//     </div>
//   The threshold is shown only while the switch is on; its value is kept while off, so
//   switching back on restores it without retyping.
//
//   Conditional settings (apply only to some value of another control of the same form):
//     <fieldset data-active-when="error_model" data-active-values="proportional,combined"
//               data-inactive-note="Not used with this error model."> ... </fieldset>
//   While inactive the controls are disabled and visibly marked, and say why.
//
//   Validation: native constraints (required, min, max, step) plus `extra(form)` rules;
//     <div class="form-error-summary" data-error-summary hidden></div>   inside the form.
//
// Where it is used, and how the remaining forms should follow
//
//   Migrated (opnca-r#55): Outliers (On/Off rules, Compare within, checks list), FIM (the
//   sigma fields follow the error model), Morphometry (units and meaning at each field) and
//   Dose proportionality (limits and alpha explained and checked together). Each one has
//   `novalidate` on its form, a `[data-error-summary]` inside it, calls `opncaForm.init(form)`
//   once, and calls `opncaForm.validate(form, { extra })` at the top of its run handler, so a
//   failed check sends nothing and leaves what was typed untouched.
//
//   Next, the same way:
//   - Analyze (codegen.js): mark each optional rule (the terminal-phase and BLQ choices) with
//     an `opt-number` or a `data-active-when` group instead of an empty-value convention, put
//     one `.field-help` sentence at each control, and validate in its calculate handler. It
//     keeps its own code generator until it is moved onto `r-code.js` (see that file).
//   - Data grouping (data-view.js): the combination builder's pending-column error already
//     has the right shape; give it `field-error`/`aria-invalid` and an error summary, and show
//     each view's eligibility reason through `.field-help` rather than a `title`.
//   A view should keep reading its own controls and building its own request: the kit owns
//   the controls and their checks, not the analysis.
(function () {
  function asList(nodes) {
    return Array.prototype.slice.call(nodes);
  }

  var seq = 0;
  function uid(prefix) {
    seq += 1;
    return prefix + "-" + seq;
  }

  // ---- optional numbers -----------------------------------------------------------------

  function groupParts(group) {
    return {
      toggle: group.querySelector("[data-opt-switch]"),
      input: group.querySelector("[data-opt-input]"),
      value: group.querySelector(".opt-value"),
      state: group.querySelector(".opt-state")
    };
  }

  function syncOptional(group) {
    var p = groupParts(group);
    if (!p.toggle || !p.input) { return; }
    var on = p.toggle.checked;
    if (p.value) { p.value.hidden = !on; }
    // A disabled input is left out of FormData, and keeps its value for when it is turned on.
    p.input.disabled = !on;
    group.classList.toggle("is-off", !on);
    if (p.state) { p.state.textContent = on ? "On" : "Off"; }
    if (!on) { clearFieldError(p.input); }
  }

  // The value of an optional number: null while it is off, else the number (NaN when empty
  // or not a number, which `validate` reports).
  function optionalValue(form, name) {
    var group = form.querySelector('[data-opt-number="' + name + '"]');
    if (!group) { return null; }
    var p = groupParts(group);
    if (!p.toggle || !p.toggle.checked) { return null; }
    var raw = p.input.value;
    return raw === "" ? NaN : Number(raw);
  }

  function setOptional(form, name, on, value) {
    var group = form.querySelector('[data-opt-number="' + name + '"]');
    if (!group) { return; }
    var p = groupParts(group);
    p.toggle.checked = !!on;
    if (value !== undefined && value !== null) { p.input.value = String(value); }
    syncOptional(group);
  }

  // ---- conditional settings -------------------------------------------------------------

  function controlValue(form, name) {
    var els = form.elements[name];
    if (!els) { return null; }
    if (els.length !== undefined && !els.tagName) {
      // A radio group: the checked one.
      var checked = asList(els).filter(function (el) { return el.checked; })[0];
      return checked ? checked.value : null;
    }
    return els.type === "checkbox" ? (els.checked ? "on" : "") : els.value;
  }

  function syncConditional(form, el) {
    var name = el.getAttribute("data-active-when");
    var allowed = (el.getAttribute("data-active-values") || "").split(",").map(function (s) { return s.trim(); });
    var current = controlValue(form, name);
    var active = allowed.indexOf(String(current)) !== -1;
    el.classList.toggle("is-inactive", !active);
    el.setAttribute("aria-disabled", active ? "false" : "true");
    asList(el.querySelectorAll("input, select, textarea, button")).forEach(function (c) {
      if (active) {
        if (c.hasAttribute("data-kit-disabled")) {
          c.disabled = false;
          c.removeAttribute("data-kit-disabled");
        }
      } else if (!c.disabled) {
        c.disabled = true;
        c.setAttribute("data-kit-disabled", "");
      }
    });
    var note = el.querySelector(":scope > .inactive-note");
    var text = el.getAttribute("data-inactive-note");
    if (!active && text) {
      if (!note) {
        note = document.createElement("p");
        note.className = "inactive-note muted small";
        el.appendChild(note);
      }
      note.textContent = text;
    } else if (note) {
      note.remove();
    }
  }

  // ---- validation -----------------------------------------------------------------------

  function messageFor(el) {
    var custom = el.getAttribute("data-error");
    var v = el.validity;
    if (v.valueMissing) { return custom || "Enter a value."; }
    if (v.badInput) { return custom || "Enter a number."; }
    if (v.rangeUnderflow) { return custom || "Enter a value of at least " + el.min + "."; }
    if (v.rangeOverflow) { return custom || "Enter a value of at most " + el.max + "."; }
    if (v.stepMismatch) { return custom || "Enter a value in steps of " + el.step + "."; }
    return custom || el.validationMessage || "This value is not valid.";
  }

  function labelText(el) {
    var group = el.closest("[data-opt-number]");
    if (group) {
      var nm = group.querySelector(".opt-name");
      if (nm) { return nm.textContent.trim(); }
    }
    var label = el.closest("label");
    if (label) {
      var clone = label.cloneNode(true);
      asList(clone.querySelectorAll("input, select, textarea, .field-error, .field-help, .muted")).forEach(function (n) { n.remove(); });
      var text = clone.textContent.replace(/\s+/g, " ").trim();
      if (text) { return text; }
    }
    return el.getAttribute("aria-label") || el.name || "This field";
  }

  function errorElement(el) {
    var id = el.getAttribute("data-error-id");
    return id ? document.getElementById(id) : null;
  }

  function clearFieldError(el) {
    if (!el || !el.removeAttribute) { return; }
    el.removeAttribute("aria-invalid");
    var node = errorElement(el);
    if (node) { node.remove(); }
    var described = (el.getAttribute("aria-describedby") || "").split(/\s+/).filter(function (s) {
      return s && s !== el.getAttribute("data-error-id");
    });
    if (described.length) { el.setAttribute("aria-describedby", described.join(" ")); } else { el.removeAttribute("aria-describedby"); }
    el.removeAttribute("data-error-id");
  }

  function setFieldError(el, message) {
    clearFieldError(el);
    var node = document.createElement("p");
    node.className = "field-error";
    node.id = uid("err");
    node.textContent = message;
    var host = el.closest("label") || el.parentNode;
    host.appendChild(node);
    el.setAttribute("aria-invalid", "true");
    el.setAttribute("data-error-id", node.id);
    var described = (el.getAttribute("aria-describedby") || "").split(/\s+/).filter(Boolean);
    described.push(node.id);
    el.setAttribute("aria-describedby", described.join(" "));
  }

  function summaryElement(form) {
    return form.querySelector("[data-error-summary]");
  }

  function clearErrors(form) {
    asList(form.querySelectorAll("[aria-invalid]")).forEach(clearFieldError);
    var summary = summaryElement(form);
    if (summary) {
      summary.hidden = true;
      summary.textContent = "";
    }
  }

  function renderSummary(form, errors) {
    var summary = summaryElement(form);
    if (!summary) { return; }
    summary.textContent = "";
    if (errors.length === 0) {
      summary.hidden = true;
      return;
    }
    var head = document.createElement("p");
    head.className = "form-error-title";
    head.textContent = errors.length === 1 ? "1 setting needs attention" : errors.length + " settings need attention";
    summary.appendChild(head);
    var list = document.createElement("ul");
    errors.forEach(function (err) {
      var li = document.createElement("li");
      var a = document.createElement("a");
      a.href = "#";
      a.textContent = err.label + ": " + err.message;
      a.addEventListener("click", function (event) {
        event.preventDefault();
        err.el.focus();
      });
      li.appendChild(a);
      list.appendChild(li);
    });
    summary.appendChild(list);
    summary.hidden = false;
  }

  // Check every enabled, visible control against its own constraints, then the view's
  // `extra(form)` rules (each returning {el, message}); mark the fields, fill the summary,
  // and focus the first problem. Returns true when nothing is wrong. The entered values are
  // never touched, so a failed run leaves the form as the user left it.
  function validate(form, options) {
    options = options || {};
    clearErrors(form);
    var errors = [];
    asList(form.querySelectorAll("input, select, textarea")).forEach(function (el) {
      if (el.disabled || el.type === "hidden" || el.type === "button" || el.type === "submit") { return; }
      if (el.closest("[hidden]")) { return; }
      if (!el.checkValidity()) { errors.push({ el: el, message: messageFor(el) }); }
    });
    if (typeof options.extra === "function") {
      (options.extra(form) || []).forEach(function (e) { if (e && e.el) { errors.push(e); } });
    }
    errors.forEach(function (e) {
      e.label = labelText(e.el);
      setFieldError(e.el, e.message);
    });
    renderSummary(form, errors);
    if (errors.length) { errors[0].el.focus(); }
    return errors.length === 0;
  }

  // ---- wiring ---------------------------------------------------------------------------

  // Initialise a form: optional numbers, conditional settings, and clearing a field's error
  // once the user edits it. Safe to call once per form; `refresh` re-applies the state.
  function init(form) {
    function refresh() {
      asList(form.querySelectorAll("[data-opt-number]")).forEach(syncOptional);
      asList(form.querySelectorAll("[data-active-when]")).forEach(function (el) { syncConditional(form, el); });
    }
    form.addEventListener("input", function (event) {
      if (event.target && event.target.getAttribute && event.target.getAttribute("aria-invalid")) {
        clearFieldError(event.target);
        // Keep the summary true: list only the fields that are still wrong.
        var remaining = asList(form.querySelectorAll("[aria-invalid]")).map(function (el) {
          var node = errorElement(el);
          return { el: el, label: labelText(el), message: node ? node.textContent.replace(/^⚠\s*/, "") : "This value is not valid." };
        });
        renderSummary(form, remaining);
      }
      refresh();
    });
    form.addEventListener("change", refresh);
    refresh();
    return { refresh: refresh };
  }

  window.opncaForm = {
    init: init,
    validate: validate,
    clearErrors: clearErrors,
    setFieldError: setFieldError,
    clearFieldError: clearFieldError,
    optionalValue: optionalValue,
    setOptional: setOptional
  };
})();
