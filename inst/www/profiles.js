// Concentration-time profile plot. Pure passthrough of already-loaded data
// (no live compute) via GET /api/v1/dataset/profiles - matching this app's
// framing that profile plots need no analysis to view.
(function () {
  var form = document.getElementById("profiles-column-form");
  var chartDiv = document.getElementById("profiles-chart");
  var tableToggle = document.getElementById("profiles-table-toggle");
  var tableWrapper = document.getElementById("profiles-table-wrapper");
  var logToggle = document.getElementById("profiles-log-toggle");
  var lastProfiles = null;
  var logScale = false;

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

  function renderChart(profiles) {
    var byId = groupById(profiles);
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

  function renderTable(profiles) {
    var thead = document.querySelector("#profiles-table thead");
    var tbody = document.querySelector("#profiles-table tbody");
    var columns = profiles.length > 0 ? Object.keys(profiles[0]) : [];
    thead.innerHTML = "<tr>" + columns.map(function (c) { return "<th>" + c + "</th>"; }).join("") + "</tr>";
    tbody.innerHTML = profiles
      .map(function (row) {
        return "<tr>" + columns.map(function (c) { return "<td>" + row[c] + "</td>"; }).join("") + "</tr>";
      })
      .join("");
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
    try {
      window.opncaSetStatus("Loading profiles...");
      var data = await window.opncaApi.getJson("/api/v1/dataset/profiles?" + params.toString());
      lastProfiles = data.profiles;
      renderChart(lastProfiles);
      renderTable(lastProfiles);
      window.opncaSetStatus("Loaded " + lastProfiles.length + " points.");
    } catch (err) {
      window.opncaSetStatus("Could not load profiles: " + err.message, true);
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
