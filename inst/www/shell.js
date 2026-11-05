// App shell: view routing (hash-based, so a view is linkable and the browser
// Back button works), the aria-live status region, error toasts, the shared
// "button in flight" state, and the light/dark/auto theme switch. Every other
// script talks to the shell only through the window.opnca* helpers below.
(function () {
  var statusEl = document.getElementById("status");
  var titleEl = document.getElementById("view-title");
  var buttons = Array.prototype.slice.call(document.querySelectorAll(".tab-button"));
  var panels = Array.prototype.slice.call(document.querySelectorAll(".tab-panel"));
  var toastHost = null;

  function storageGet(key) {
    try {
      return window.localStorage.getItem(key);
    } catch (e) {
      return null;
    }
  }

  function storageSet(key, value) {
    try {
      window.localStorage.setItem(key, value);
    } catch (e) {
      // Private windows / blocked storage: the app just doesn't remember.
    }
  }
  function storageRemove(key) {
    try {
      window.localStorage.removeItem(key);
    } catch (e) {
      // As above.
    }
  }
  // The theme ("opnca.theme") is shared by every session served from one
  // origin, which is harmless; the column mapping is scoped per dataset (see
  // data-view.js).
  window.opncaStorage = { get: storageGet, set: storageSet, remove: storageRemove };

  function toast(message, kind) {
    if (!toastHost) {
      toastHost = document.createElement("div");
      toastHost.className = "toast-host";
      document.body.appendChild(toastHost);
    }
    var el = document.createElement("div");
    el.className = "toast toast-" + (kind || "info");
    el.textContent = message;
    toastHost.appendChild(el);
    window.setTimeout(function () {
      el.classList.add("toast-out");
      window.setTimeout(function () {
        if (el.parentNode) {
          el.parentNode.removeChild(el);
        }
      }, 250);
    }, kind === "error" ? 9000 : 3500);
  }
  window.opncaToast = toast;

  // The status region stays the single aria-live channel (screen readers and
  // the e2e specs read it); errors are additionally raised as a toast so a
  // failure is visible even when the user has scrolled away from the top.
  function setStatus(message, isError) {
    statusEl.textContent = message;
    statusEl.classList.toggle("status-error", !!isError);
    if (isError) {
      toast(message, "error");
    }
  }
  window.opncaSetStatus = setStatus;

  // Disables the button and shows a small inline spinner (CSS, via the "busy"
  // class) while its request is pending, so a multi-second Morphometry/FIM
  // call doesn't look like nothing happened. The button's content is left
  // untouched, so buttons with child elements (the demo cards) keep their layout.
  function setBusy(button, isBusy) {
    if (!button) {
      return;
    }
    button.disabled = !!isBusy;
    button.classList.toggle("busy", !!isBusy);
  }
  window.opncaSetBusy = setBusy;

  function viewFromHash() {
    var name = (window.location.hash || "").replace(/^#\/?/, "");
    return panels.some(function (p) { return p.id === "panel-" + name; }) ? name : "data";
  }

  var currentView = null;
  // Set by programmatic navigation (e.g. "Analysis complete." then jump to
  // Results): that message is about the destination, so it must survive.
  var keepStatusOnce = false;

  function show(name, moveFocus, quiet) {
    // A status message belongs to the view it was written in: a hint like
    // "You can compare up to 4 models" must not follow the user to another
    // tab. Errors stay until replaced; long-running work is shown by the job
    // banner (jobs.js), not the status line.
    if (!keepStatusOnce && currentView !== null && currentView !== name && !statusEl.classList.contains("status-error")) {
      statusEl.textContent = "";
    }
    keepStatusOnce = false;
    currentView = name;
    buttons.forEach(function (b) {
      var selected = b.getAttribute("data-tab") === name;
      b.setAttribute("aria-selected", String(selected));
      if (selected) {
        b.setAttribute("aria-current", "page");
        titleEl.textContent = b.textContent.replace(/^\s*[\d·]\s*/, "");
      } else {
        b.removeAttribute("aria-current");
      }
    });
    panels.forEach(function (panel) {
      var isTarget = panel.id === "panel-" + name;
      panel.hidden = !isTarget;
      if (isTarget && window.Plotly) {
        // Charts drawn while this view was hidden, or before the window
        // changed size, must be re-measured now that it is visible.
        Array.prototype.forEach.call(panel.querySelectorAll(".js-plotly-plot"), function (gd) {
          window.Plotly.Plots.resize(gd);
        });
      }
      if (isTarget && moveFocus) {
        var heading = panel.querySelector("h2");
        if (heading) {
          heading.focus({ preventScroll: true });
        }
      }
    });
    if (!quiet) {
      document.dispatchEvent(new CustomEvent("opnca:view", { detail: { view: name } }));
    }
    window.scrollTo(0, 0);
  }
  window.opncaShowView = function (name) {
    keepStatusOnce = true;
    window.location.hash = "#/" + name;
  };

  buttons.forEach(function (button) {
    button.addEventListener("click", function () {
      window.location.hash = "#/" + button.getAttribute("data-tab");
    });
  });
  window.addEventListener("hashchange", function () {
    show(viewFromHash(), true);
  });

  // Theme: "auto" follows the OS (the CSS media query); light/dark pin it.
  var themeButton = document.getElementById("theme-toggle");
  var themes = ["auto", "light", "dark"];
  function applyTheme(theme) {
    if (theme === "auto") {
      document.documentElement.removeAttribute("data-theme");
    } else {
      document.documentElement.setAttribute("data-theme", theme);
    }
    themeButton.textContent = "Theme: " + theme;
    document.dispatchEvent(new CustomEvent("opnca:theme", { detail: { theme: theme } }));
  }
  var savedTheme = storageGet("opnca.theme");
  var theme = themes.indexOf(savedTheme) === -1 ? "auto" : savedTheme;
  applyTheme(theme);
  themeButton.addEventListener("click", function () {
    theme = themes[(themes.indexOf(theme) + 1) % themes.length];
    storageSet("opnca.theme", theme);
    applyTheme(theme);
  });

  // A signature of "which dataset is loaded": the server's load id (it moves on
  // every demo or upload, even of a same-shaped file) plus rows and columns,
  // ignoring the app's own OPNCA_* bookkeeping columns. It moves on a new load
  // but not when observations are merely excluded, so a tool can tell "this is
  // new data, start over" from "an exclusion changed, mark my result stale".
  window.opncaSchemaSig = "";
  window.opncaColumns = [];
  // What is loaded, for labelling results and generating code: the load id,
  // the source label and {kind, file, r_name, package} (see R/app-server.R).
  window.opncaDataset = null;
  document.addEventListener("opnca:schema", function (event) {
    var schema = event.detail || {};
    var columns = (schema.columns || []).filter(function (c) { return !/^OPNCA_/.test(c); });
    var previous = window.opncaDataset;
    // opnca_app(data = ...) or opnca_serve(): the user brought their own data,
    // so the demo and upload pickers start minimized (still one click away,
    // and the section stays user-controlled after that).
    var loadOptions = document.getElementById("load-options");
    if (loadOptions && !previous && schema.source && (schema.source.kind === "provided" || schema.source.kind === "file")) {
      loadOptions.open = false;
    }
    window.opncaDataset = {
      loadId: schema.load_id === undefined ? null : schema.load_id,
      label: schema.source_label || "",
      source: schema.source || { kind: "upload", file: null, r_name: "df", package: "opnca" }
    };
    window.opncaSchemaSig = (schema.load_id === undefined ? "" : schema.load_id) + "|" + schema.n_rows + "|" + columns.join(",");
    window.opncaColumns = schema.columns || [];
    // A different dataset: results describing the old one must not be shown
    // (or exported) as if they were about this one.
    if (previous && previous.loadId !== window.opncaDataset.loadId && window.opncaResults) {
      window.opncaResults = null;
      document.dispatchEvent(new CustomEvent("opnca:results", { detail: null }));
    }
  });

  // A counter that moves whenever the loaded data, the column mapping or the
  // exclusions change, so a view holding derived results can tell they are stale.
  window.opncaDataVersion = 0;
  ["opnca:schema", "opnca:mapping"].forEach(function (name) {
    document.addEventListener(name, function () {
      window.opncaDataVersion += 1;
      document.dispatchEvent(new CustomEvent("opnca:dataversion"));
    });
  });

  // Advanced tools (Morphometry, FIM) publish their latest tables here so the
  // Export view can offer them without knowing how each tool works.
  window.opncaAdvanced = {};
  window.opncaPublishAdvanced = function (tool, entry) {
    if (entry) {
      window.opncaAdvanced[tool] = Object.assign({ version: window.opncaDataVersion }, entry);
    } else {
      delete window.opncaAdvanced[tool];
    }
    document.dispatchEvent(new CustomEvent("opnca:advancedresults"));
  };

  // The first view is shown now (so the page never flashes the wrong panel),
  // but announced only once every script has registered its opnca:view
  // listener - otherwise a reload or deep link to a view would leave that
  // view believing it is hidden, and it would never load or react.
  show(viewFromHash(), false, true);
  function announceFirstView() {
    document.dispatchEvent(new CustomEvent("opnca:view", { detail: { view: viewFromHash() } }));
  }
  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", announceFirstView);
  } else {
    announceFirstView();
  }
})();
