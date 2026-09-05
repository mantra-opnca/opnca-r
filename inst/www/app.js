// Central orchestrator: dataset loading (demo picker + upload), the shared
// column-select population every other panel's form relies on
// (data-role="id"/"time"/... attributes), and the aria-live status region.
(function () {
  var statusEl = document.getElementById("status");
  var datasetLabelEl = document.getElementById("dataset-label");
  var demoSelect = document.getElementById("demo-select");
  var uploadInput = document.getElementById("upload-input");

  function setStatus(message, isError) {
    statusEl.textContent = message;
    statusEl.classList.toggle("status-error", !!isError);
  }
  window.opncaSetStatus = setStatus;

  // Shared button "in flight" state (opnca-r issue #5 aesthetics pass):
  // disables the button and shows a small inline spinner while its request
  // is pending, so a multi-second Morphometry/FIM call doesn't look like
  // nothing happened. Restores the button's original label when done.
  function setBusy(button, isBusy) {
    if (!button) {
      return;
    }
    if (isBusy) {
      if (!button.dataset.opncaLabel) {
        button.dataset.opncaLabel = button.textContent;
      }
      button.disabled = true;
      button.classList.add("busy");
      button.textContent = button.dataset.opncaLabel;
    } else {
      button.disabled = false;
      button.classList.remove("busy");
      if (button.dataset.opncaLabel) {
        button.textContent = button.dataset.opncaLabel;
      }
    }
  }
  window.opncaSetBusy = setBusy;

  function guessColumnForRole(role, columns) {
    var candidates = {
      id: ["USUBJID", "ID"],
      time: ["ACTUAL_TIME", "TIME"],
      concentration: ["CONC", "DV"],
      dose: ["DOSE", "AMT"],
      route: ["ROUTE"],
      // OPNCA_EXCLUDED is the synthetic column the Outliers tab's "Apply
      // exclusions" writes into (see outliers.js) - guessing it here means
      // every other tab's own "Excluded" column selector picks it up
      // automatically the next time the schema refreshes, with no need to
      // re-pick it by hand in each tab.
      excluded: ["OPNCA_EXCLUDED", "EXCLUDED"]
    }[role] || [];
    for (var i = 0; i < candidates.length; i++) {
      if (columns.indexOf(candidates[i]) !== -1) {
        return candidates[i];
      }
    }
    return null;
  }

  function populateColumnSelects(schema) {
    document.querySelectorAll("select[data-role]").forEach(function (select) {
      var role = select.getAttribute("data-role");
      var keepEmpty = select.querySelector('option[value=""]');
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
      var guess = guessColumnForRole(role, schema.columns);
      if (guess) {
        select.value = guess;
      }
    });
  }

  async function refreshSchema() {
    try {
      var meta = await window.opncaApi.getJson("/api/v1/meta");
      datasetLabelEl.textContent = meta.loaded
        ? meta.source_label + " (" + meta.n_rows + " rows)"
        : "No dataset loaded.";
      if (!meta.loaded) {
        return;
      }
      var schema = await window.opncaApi.getJson("/api/v1/dataset/schema");
      populateColumnSelects(schema);
      document.dispatchEvent(new CustomEvent("opnca:schema", { detail: schema }));
    } catch (err) {
      setStatus("Could not load dataset schema: " + err.message, true);
    }
  }
  window.opncaRefreshSchema = refreshSchema;

  async function loadDemoDatasetOptions() {
    try {
      var data = await window.opncaApi.getJson("/api/v1/datasets/demo");
      data.datasets.forEach(function (row) {
        var option = document.createElement("option");
        option.value = row.name;
        option.textContent = row.label;
        demoSelect.appendChild(option);
      });
    } catch (err) {
      setStatus("Could not list demo datasets: " + err.message, true);
    }
  }

  demoSelect.addEventListener("change", async function () {
    if (!demoSelect.value) {
      return;
    }
    setStatus("Loading " + demoSelect.value + "...");
    try {
      await window.opncaApi.postJson("/api/v1/datasets/demo/" + encodeURIComponent(demoSelect.value), {});
      setStatus("Loaded " + demoSelect.value + ".");
      await refreshSchema();
    } catch (err) {
      setStatus("Could not load demo dataset: " + err.message, true);
    }
  });

  uploadInput.addEventListener("change", async function () {
    var file = uploadInput.files[0];
    if (!file) {
      return;
    }
    setStatus("Uploading " + file.name + "...");
    try {
      var text = await file.text();
      await window.opncaApi.postText("/api/v1/datasets/upload", text);
      setStatus("Uploaded " + file.name + ".");
      await refreshSchema();
    } catch (err) {
      setStatus("Could not upload file: " + err.message, true);
    }
  });

  loadDemoDatasetOptions();
  refreshSchema();
})();
