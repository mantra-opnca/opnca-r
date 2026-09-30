// One line that says whether observations are excluded right now, so nobody has
// to guess whether a tool's result already leaves them out. Shown in every
// advanced tool's run bar. `options.column()` returns the tool's own "Excluded"
// column choice: if observations are excluded but the tool is not using the
// flag column, the line says so in a warning tone.
window.opncaExclusionNote = (function () {
  function mount(el, options) {
    var opts = options || {};
    var api = window.opncaApi;
    var seq = 0;

    function sources(by) {
      return Object.keys(by || {}).map(function (k) { return by[k] + " " + k; }).join(", ");
    }

    async function refresh() {
      var mine = ++seq;
      var m = window.opncaMapping ? window.opncaMapping() : {};
      var have = window.opncaColumns || [];
      if (!m.id || !m.time || !m.concentration ||
          [m.id, m.time, m.concentration].some(function (c) { return have.indexOf(c) === -1; })) {
        // Unmapped, or mapped to columns the loaded data does not have: nothing to report.
        el.textContent = "";
        return;
      }
      var data;
      try {
        data = await api.getJson("/api/v1/dataset/exclusions?" + new URLSearchParams({ id: m.id, time: m.time, concentration: m.concentration }).toString());
      } catch (err) {
        el.textContent = "";
        return;
      }
      if (mine !== seq) { return; }
      el.innerHTML = "";
      el.classList.remove("exclusion-note-warn");
      var n = data.excluded_count || 0;
      if (n === 0) {
        el.textContent = "No observations are excluded.";
        return;
      }
      var column = typeof opts.column === "function" ? opts.column() : "OPNCA_EXCLUDED";
      var using = !!column;
      el.classList.toggle("exclusion-note-warn", !using);
      el.appendChild(document.createTextNode(
        n + " observation" + (n === 1 ? " is" : "s are") + " excluded (" + sources(data.by_source) + ")" +
        (using ? " and left out of this analysis. " : ", but the Excluded column in Settings is (none), so they are still used. ")
      ));
      var link = document.createElement("button");
      link.type = "button";
      link.className = "ghost small-button";
      link.textContent = "Review on Profiles";
      link.addEventListener("click", function () { window.opncaShowView("profiles"); });
      el.appendChild(link);
    }

    document.addEventListener("opnca:schema", refresh);
    document.addEventListener("opnca:mapping", refresh);
    document.addEventListener("opnca:view", function (event) {
      if (event.detail.view === opts.view) { refresh(); }
    });
    return { refresh: refresh };
  }
  return { mount: mount };
})();
