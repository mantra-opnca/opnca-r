// FIM compartmental-analysis visualization: one call to POST
// /api/v1/analysis/fim (itself exactly one call to opnca_fim()). Which
// tables render depends on the selected mode, mirroring opnca_fim()'s own
// mode-dependent output shape (cohort/profile/initial_estimates).
(function () {
  var form = document.getElementById("fim-form");
  var tablesDiv = document.getElementById("fim-tables");

  function escapeHtml(text) {
    return String(text).replace(/&/g, "&amp;").replace(/</g, "&lt;");
  }

  function renderTable(name, rows) {
    if (!rows || rows.length === 0) {
      return "";
    }
    var columns = Object.keys(rows[0]);
    var head = "<tr>" + columns.map(function (c) { return "<th>" + c + "</th>"; }).join("") + "</tr>";
    var body = rows
      .map(function (row) {
        return "<tr>" + columns.map(function (c) { return "<td>" + escapeHtml(row[c]) + "</td>"; }).join("") + "</tr>";
      })
      .join("");
    return "<h3>" + name + "</h3><table><thead>" + head + "</thead><tbody>" + body + "</tbody></table>";
  }

  function renderCode(name, text) {
    if (!text) {
      return "";
    }
    return "<h3>" + name + "</h3><pre>" + escapeHtml(text) + "</pre>";
  }

  form.addEventListener("submit", async function (event) {
    event.preventDefault();
    var formData = new FormData(form);
    var body = {};
    ["id", "time", "concentration", "dose", "route", "mode"].forEach(function (key) {
      var value = formData.get(key);
      if (value) {
        body[key] = value;
      }
    });

    try {
      window.opncaSetStatus("Running FIM analysis...");
      var result = await window.opncaApi.postJson("/api/v1/analysis/fim", body);
      var html = "";
      html += renderTable("Candidate support", result.candidate_support);
      html += renderTable("Cohort parameters", result.cohort_parameters);
      html += renderTable("Subject winners", result.subject_winners);
      html += renderTable("Ranked candidates", result.ranked_candidates);
      html += renderTable("Parameter estimates", result.parameter_estimates);
      html += renderTable("Refined parameters", result.refined_parameters);
      if (result.initial_estimates) {
        html += renderCode("NONMEM", result.initial_estimates.nonmem);
        html += renderCode("Monolix", result.initial_estimates.monolix);
        html += renderCode("Pumas", result.initial_estimates.pumas);
        html += renderCode("nlmixr2", result.initial_estimates.nlmixr2);
      }
      html += renderCode("nlmixr2 block", result.nlmixr2_block);
      tablesDiv.innerHTML = html || '<p class="muted">No results to show.</p>';
      window.opncaSetStatus("FIM analysis complete.");
    } catch (err) {
      window.opncaSetStatus("FIM analysis failed: " + err.message, true);
    }
  });
})();
