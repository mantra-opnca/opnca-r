// Shared results-table renderer (opnca-r issue #5 item 2): HTML-escapes
// every cell (profiles.js/codegen.js/morphometry.js used to interpolate raw
// CSV-cell values straight into innerHTML unescaped; only fim.js's
// hand-rolled copy escaped - this closes that gap everywhere at once),
// right-aligns/formats numeric-looking values, and adds click-to-sort
// column headers. Used by every tab that renders a plain results table.
window.opncaTableRender = (function () {
  function escapeHtml(text) {
    return String(text).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
  }

  function isNumeric(value) {
    if (value === null || value === undefined || value === "") {
      return false;
    }
    return typeof value === "number" ? isFinite(value) : isFinite(Number(value));
  }

  function formatCell(value) {
    if (value === null || value === undefined) {
      return "";
    }
    if (isNumeric(value)) {
      var num = Number(value);
      var display = Math.abs(num) !== 0 && (Math.abs(num) < 1e-3 || Math.abs(num) >= 1e6)
        ? num.toExponential(4)
        : num.toLocaleString(undefined, { maximumFractionDigits: 4 });
      return '<span title="' + escapeHtml(String(num)) + '">' + escapeHtml(display) + "</span>";
    }
    return escapeHtml(String(value));
  }

  function compareValues(a, b, numeric) {
    if (numeric) {
      return Number(a) - Number(b);
    }
    return String(a).localeCompare(String(b));
  }

  function render(container, rows, options) {
    var opts = options || {};
    if (!rows || rows.length === 0) {
      container.innerHTML = '<p class="muted">' + escapeHtml(opts.emptyMessage || "No rows.") + "</p>";
      return;
    }

    var columns = Object.keys(rows[0]);
    var sortState = { column: null, ascending: true };
    var data = rows.slice();

    function draw() {
      var head = columns
        .map(function (c) {
          var indicator = sortState.column === c ? (sortState.ascending ? " ▲" : " ▼") : "";
          return '<th data-column="' + escapeHtml(c) + '" tabindex="0" role="button" aria-label="Sort by ' +
            escapeHtml(c) + '">' + escapeHtml(c) + indicator + "</th>";
        })
        .join("");
      var body = data
        .map(function (row) {
          return "<tr>" + columns.map(function (c) {
            var cls = isNumeric(row[c]) ? ' class="cell-numeric"' : "";
            return "<td" + cls + ">" + formatCell(row[c]) + "</td>";
          }).join("") + "</tr>";
        })
        .join("");
      container.innerHTML = "<table><thead><tr>" + head + "</tr></thead><tbody>" + body + "</tbody></table>";

      container.querySelectorAll("th[data-column]").forEach(function (th) {
        function toggleSort() {
          var column = th.getAttribute("data-column");
          var numeric = data.every(function (row) { return !row[column] || isNumeric(row[column]); });
          if (sortState.column === column) {
            sortState.ascending = !sortState.ascending;
          } else {
            sortState.column = column;
            sortState.ascending = true;
          }
          var direction = sortState.ascending ? 1 : -1;
          data.sort(function (a, b) { return direction * compareValues(a[column], b[column], numeric); });
          draw();
        }
        th.addEventListener("click", toggleSort);
        th.addEventListener("keydown", function (event) {
          if (event.key === "Enter" || event.key === " ") {
            event.preventDefault();
            toggleSort();
          }
        });
      });
    }

    draw();
  }

  // Collapsed-by-default <details> section, shared so a multi-section
  // results view (FIM, Morphometry) always looks and behaves the same way
  // rather than each tab growing its own slightly different convention.
  function renderSection(container, title, buildContent) {
    var details = document.createElement("details");
    var summary = document.createElement("summary");
    summary.textContent = title;
    details.appendChild(summary);
    var body = document.createElement("div");
    details.appendChild(body);
    container.appendChild(details);
    buildContent(body);
    return details;
  }

  function renderTableSection(container, title, rows, emptyMessage) {
    return renderSection(container, title, function (body) {
      var wrapper = document.createElement("div");
      wrapper.className = "table-scroll";
      body.appendChild(wrapper);
      render(wrapper, rows, { emptyMessage: emptyMessage });
    });
  }

  return { render: render, escapeHtml: escapeHtml, renderSection: renderSection, renderTableSection: renderTableSection };
})();
