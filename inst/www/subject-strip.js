// A horizontally scrollable strip of subjects ("All" plus one button per id)
// with an optional badge per subject - the quick way to see and pick a
// profile in the advanced tools. Same contract as opncaProfileSelector
// (setIds / setSelected / getSelected), plus refreshBadges() for when the
// thing the badges describe changes.
window.opncaSubjectStrip = (function () {
  function mount(container, options) {
    var opts = options || {};
    var ids = (opts.ids || []).slice();
    var includeAll = opts.includeAll !== false;
    var selected = includeAll ? null : ids[0] || null;
    var onChange = typeof opts.onChange === "function" ? opts.onChange : function () {};
    var badgeFor = typeof opts.badge === "function" ? opts.badge : function () { return null; };

    container.innerHTML = "";
    container.classList.add("subject-strip");
    container.setAttribute("role", "group");
    container.setAttribute("aria-label", opts.label || "Subjects");

    function button(id, text) {
      var b = document.createElement("button");
      b.type = "button";
      b.className = "subject-chip";
      b.setAttribute("data-id", id === null ? "" : id);
      var name = document.createElement("span");
      name.textContent = text;
      b.appendChild(name);
      var badge = id === null ? null : badgeFor(id);
      if (badge && badge.text) {
        var tag = document.createElement("span");
        tag.className = "subject-badge" + (badge.tone ? " subject-badge-" + badge.tone : "");
        tag.textContent = badge.text;
        // Sighted readers get the same explanation on hover as the aria-label gives others.
        tag.title = badge.title || badge.label || "";
        b.title = badge.title || badge.label || "";
        b.appendChild(tag);
        b.setAttribute("aria-label", text + ", " + (badge.label || badge.text));
      }
      b.addEventListener("click", function () { choose(id); });
      return b;
    }

    function render() {
      container.innerHTML = "";
      if (includeAll) {
        container.appendChild(button(null, opts.allLabel || "All subjects"));
      }
      ids.forEach(function (id) { container.appendChild(button(id, id === "" ? "(blank)" : id)); });
      mark();
    }

    function mark() {
      Array.prototype.forEach.call(container.querySelectorAll(".subject-chip"), function (b) {
        var id = b.getAttribute("data-id");
        var on = (selected === null && id === "") || (selected !== null && id === selected);
        b.setAttribute("aria-pressed", String(on));
        if (on && b.scrollIntoView && container.scrollWidth > container.clientWidth) {
          b.scrollIntoView({ block: "nearest", inline: "nearest" });
        }
      });
    }

    function choose(id) {
      selected = id;
      mark();
      onChange(selected);
    }

    render();
    return {
      setIds: function (next) {
        ids = (next || []).slice();
        if (selected !== null && ids.indexOf(selected) === -1) { selected = includeAll ? null : ids[0] || null; }
        render();
      },
      setSelected: function (id) { selected = id === "" ? null : id; mark(); },
      getSelected: function () { return selected; },
      refreshBadges: render
    };
  }
  return { mount: mount };
})();
