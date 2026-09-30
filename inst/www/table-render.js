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
      var shown = opts.maxRows && data.length > opts.maxRows ? data.slice(0, opts.maxRows) : data;
      var body = shown
        .map(function (row) {
          return "<tr>" + columns.map(function (c) {
            var cls = isNumeric(row[c]) ? ' class="cell-numeric"' : "";
            return "<td" + cls + ">" + formatCell(row[c]) + "</td>";
          }).join("") + "</tr>";
        })
        .join("");
      container.innerHTML = "<table><thead><tr>" + head + "</tr></thead><tbody>" + body + "</tbody></table>" +
        (shown.length < data.length
          ? '<p class="muted small table-cap">Showing the first ' + shown.length + " of " + data.length +
            " rows (sort a column to bring others up).</p>"
          : "");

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

  // An accessible tab set: [{label, count?, build(body)}]. Panels are built
  // lazily on first view so a long table is not laid out until it is wanted.
  var tabSeq = 0;
  function tabs(container, items, options) {
    var opts = options || {};
    var id = "tabs" + (tabSeq += 1);
    var bar = document.createElement("div");
    bar.className = "tab-strip";
    bar.setAttribute("role", "tablist");
    if (opts.label) { bar.setAttribute("aria-label", opts.label); }
    var panels = [];
    var buttons = [];
    function select(index, focus) {
      buttons.forEach(function (b, i) {
        b.setAttribute("aria-selected", String(i === index));
        b.tabIndex = i === index ? 0 : -1;
        panels[i].hidden = i !== index;
      });
      if (!panels[index].built) {
        panels[index].built = true;
        items[index].build(panels[index]);
      }
      if (focus) { buttons[index].focus(); }
    }
    items.forEach(function (item, i) {
      var button = document.createElement("button");
      button.type = "button";
      button.setAttribute("role", "tab");
      button.id = id + "-tab-" + i;
      button.setAttribute("aria-controls", id + "-panel-" + i);
      button.textContent = item.label;
      if (item.count !== undefined && item.count !== null) {
        var badge = document.createElement("span");
        badge.className = "tab-count";
        badge.textContent = String(item.count);
        button.appendChild(badge);
      }
      button.addEventListener("click", function () { select(i, false); });
      button.addEventListener("keydown", function (event) {
        var next = event.key === "ArrowRight" ? (i + 1) % items.length : event.key === "ArrowLeft" ? (i + items.length - 1) % items.length : -1;
        if (next >= 0) { event.preventDefault(); select(next, true); }
      });
      bar.appendChild(button);
      buttons.push(button);
      var panel = document.createElement("div");
      panel.setAttribute("role", "tabpanel");
      panel.id = id + "-panel-" + i;
      panel.setAttribute("aria-labelledby", button.id);
      panel.className = "tab-body";
      panel.hidden = true;
      panels.push(panel);
    });
    container.appendChild(bar);
    panels.forEach(function (p) { container.appendChild(p); });
    if (items.length) { select(Math.min(opts.selected || 0, items.length - 1), false); }
    return { select: select };
  }

  // A row of small labelled figures ("Subjects 6", "Flagged 2").
  function stats(container, pairs) {
    var dl = document.createElement("dl");
    dl.className = "stats";
    pairs.forEach(function (pair) {
      var wrap = document.createElement("div");
      wrap.className = "stat" + (pair.tone ? " stat-" + pair.tone : "");
      var dt = document.createElement("dt");
      dt.textContent = pair.label;
      var dd = document.createElement("dd");
      dd.textContent = pair.value;
      wrap.appendChild(dt);
      wrap.appendChild(dd);
      dl.appendChild(wrap);
    });
    container.appendChild(dl);
    return dl;
  }

  // Code shown as tabs (NONMEM / Monolix / ...), each highlighted with a Copy button.
  function codeTabs(container, blocks, options) {
    var present = blocks.filter(function (b) { return b.text; });
    if (present.length === 0) { return null; }
    return tabs(container, present.map(function (b) {
      return {
        label: b.label,
        build: function (body) {
          window.opncaCode.block(body, { label: b.language || b.label }).set(b.text);
        }
      };
    }), options);
  }

  return { tabs: tabs, stats: stats, codeTabs: codeTabs, render: render, escapeHtml: escapeHtml, renderSection: renderSection, renderTableSection: renderTableSection };
})();
