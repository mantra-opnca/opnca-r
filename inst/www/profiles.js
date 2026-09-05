// Concentration-time profile plot. Pure passthrough of already-loaded data
// (no live compute) via GET /api/v1/dataset/profiles - matching this app's
// framing that profile plots need no analysis to view. Uses the shared
// profile selector (opnca-r issue #5 item 1/4) to step through individual
// profiles in addition to the existing all-profiles overlay.
(function () {
  var form = document.getElementById("profiles-column-form");
  var chartDiv = document.getElementById("profiles-chart");
  var tableToggle = document.getElementById("profiles-table-toggle");
  var tableWrapper = document.getElementById("profiles-table-wrapper");
  var tableContainer = document.getElementById("profiles-table");
  var logToggle = document.getElementById("profiles-log-toggle");
  var selectorContainer = document.getElementById("profiles-profile-selector");
  var lastProfiles = null;
  var logScale = false;
  var selector = null;

  function groupById(profiles) {
    var byId = {};
    profiles.forEach(function (row) {
      if (!byId[row.id]) {
        byId[row.id] = { x: [], y: [] };
      }
      byId[row.id].x.push(row.time);
      byId[row.id].y.push(row.concentration);
    });
    return byId;
  }

  function filteredProfiles(selectedId) {
    if (!selectedId) {
      return lastProfiles;
    }
    return lastProfiles.filter(function (row) { return row.id === selectedId; });
  }

  function renderChart(selectedId) {
    var byId = groupById(filteredProfiles(selectedId));
    var traces = Object.keys(byId).map(function (id) {
      return { x: byId[id].x, y: byId[id].y, mode: "lines+markers", name: id, type: "scatter" };
    });
    Plotly.newPlot(
      chartDiv,
      traces,
      {
        xaxis: { title: "Time" },
        yaxis: { title: "Concentration", type: logScale ? "log" : "linear" },
        margin: { t: 20 }
      },
      { responsive: true }
    );
  }

  function renderTable(selectedId) {
    window.opncaTableRender.render(tableContainer, filteredProfiles(selectedId), { emptyMessage: "No points." });
  }

  function renderAll(selectedId) {
    renderChart(selectedId);
    renderTable(selectedId);
  }

  form.addEventListener("submit", async function (event) {
    event.preventDefault();
    var formData = new FormData(form);
    var params = new URLSearchParams();
    ["id", "time", "concentration", "dose", "route"].forEach(function (key) {
      var value = formData.get(key);
      if (value) {
        params.set(key, value);
      }
    });
    var submitButton = form.querySelector('button[type="submit"]');
    try {
      window.opncaSetBusy(submitButton, true);
      window.opncaSetStatus("Loading profiles...");
      var data = await window.opncaApi.getJson("/api/v1/dataset/profiles?" + params.toString());
      lastProfiles = data.profiles;

      var ids = Object.keys(groupById(lastProfiles));
      selectorContainer.hidden = false;
      if (!selector) {
        selector = window.opncaProfileSelector.mount(selectorContainer, {
          ids: ids,
          includeAll: true,
          allLabel: "All profiles",
          onChange: function (selected) {
            renderAll(selected);
          }
        });
      } else {
        selector.setIds(ids);
      }

      renderAll(selector.getSelected());
      window.opncaSetStatus("Loaded " + lastProfiles.length + " points.");
    } catch (err) {
      window.opncaSetStatus("Could not load profiles: " + err.message, true);
    } finally {
      window.opncaSetBusy(submitButton, false);
    }
  });

  logToggle.addEventListener("click", function () {
    logScale = !logScale;
    logToggle.setAttribute("aria-pressed", String(logScale));
    if (lastProfiles) {
      Plotly.relayout(chartDiv, { "yaxis.type": logScale ? "log" : "linear" });
    }
  });

  tableToggle.addEventListener("click", function () {
    var showing = tableToggle.getAttribute("aria-pressed") === "true";
    showing = !showing;
    tableToggle.setAttribute("aria-pressed", String(showing));
    tableWrapper.hidden = !showing;
    chartDiv.hidden = showing;
  });
})();
