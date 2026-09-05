// Cohort morphometry visualization: one call to POST
// /api/v1/analysis/morphometry (which itself makes exactly one call to
// opnca_morphometry()), rendered as a reconstructed mean +/- interval curve
// per subject plus the exposures/attributions tables.
(function () {
  var form = document.getElementById("morphometry-form");
  var chartDiv = document.getElementById("morphometry-chart");
  var tablesDiv = document.getElementById("morphometry-tables");

  function renderTable(name, rows) {
    if (!rows || rows.length === 0) {
      return "<h3>" + name + "</h3><p class=\"muted\">No rows.</p>";
    }
    var columns = Object.keys(rows[0]);
    var head = "<tr>" + columns.map(function (c) { return "<th>" + c + "</th>"; }).join("") + "</tr>";
    var body = rows
      .map(function (row) {
        return "<tr>" + columns.map(function (c) { return "<td>" + row[c] + "</td>"; }).join("") + "</tr>";
      })
      .join("");
    return "<h3>" + name + "</h3><table><thead>" + head + "</thead><tbody>" + body + "</tbody></table>";
  }

  function groupCurvesBySubject(curves) {
    var bySubject = {};
    curves.forEach(function (row) {
      var key = row.subject;
      if (!bySubject[key]) {
        bySubject[key] = { time: [], mean: [], lower: [], upper: [] };
      }
      bySubject[key].time.push(row.actual_time);
      bySubject[key].mean.push(row.reconstructed_mean);
      bySubject[key].lower.push(row.reconstructed_interval_lower);
      bySubject[key].upper.push(row.reconstructed_interval_upper);
    });
    return bySubject;
  }

  form.addEventListener("submit", async function (event) {
    event.preventDefault();
    var formData = new FormData(form);
    var body = {};
    ["id", "time", "concentration", "dose", "route"].forEach(function (key) {
      var value = formData.get(key);
      if (value) {
        body[key] = value;
      }
    });
    ["base_smoothing_penalty", "mcmc_draws", "dense_points", "assay_cv"].forEach(function (key) {
      var value = formData.get(key);
      if (value !== null && value !== "") {
        body[key] = Number(value);
      }
    });

    try {
      window.opncaSetStatus("Running morphometry (this can take a few seconds)...");
      var result = await window.opncaApi.postJson("/api/v1/analysis/morphometry", body);
      var bySubject = groupCurvesBySubject(result.curves || []);
      var traces = [];
      Object.keys(bySubject).forEach(function (subject) {
        var s = bySubject[subject];
        traces.push({ x: s.time, y: s.mean, mode: "lines", name: subject + " (mean)" });
        traces.push({ x: s.time, y: s.upper, mode: "lines", line: { dash: "dot" }, name: subject + " (upper)", showlegend: false });
        traces.push({ x: s.time, y: s.lower, mode: "lines", line: { dash: "dot" }, name: subject + " (lower)", showlegend: false });
      });
      Plotly.newPlot(
        chartDiv,
        traces,
        { xaxis: { title: "Time" }, yaxis: { title: "Concentration" }, margin: { t: 20 } },
        { responsive: true }
      );

      tablesDiv.innerHTML = renderTable("Exposures", result.exposures) + renderTable("Attributions", result.attributions);
      window.opncaSetStatus("Morphometry complete.");
    } catch (err) {
      window.opncaSetStatus("Morphometry failed: " + err.message, true);
    }
  });
})();
