// Shared "which profile am I looking at" control (opnca-r issue #5 item 4):
// a dropdown plus Prev/Next stepper bound to one selection state, reused by
// the Profiles chart, the FIM `profile`-mode analysis, the Morphometry
// per-subject curve view, and the NCA tab's preview table. Callers
// fetch/derive the list of ids however makes sense for that tab and pass it
// in; this module owns only the selection UI and state, never a network call.
window.opncaProfileSelector = (function () {
  function mount(container, options) {
    var opts = options || {};
    var includeAll = !!opts.includeAll;
    var allLabel = opts.allLabel || "All profiles";
    var onChange = typeof opts.onChange === "function" ? opts.onChange : function () {};
    var ids = (opts.ids || []).slice();
    var selected = includeAll ? null : ids[0] || null;

    container.innerHTML = "";
    container.classList.add("profile-selector");

    var label = document.createElement("label");
    label.className = "profile-selector-label";
    label.textContent = "Profile";
    var select = document.createElement("select");
    label.appendChild(select);

    var prevButton = document.createElement("button");
    prevButton.type = "button";
    prevButton.textContent = "← Prev";
    prevButton.className = "profile-selector-step";

    var nextButton = document.createElement("button");
    nextButton.type = "button";
    nextButton.textContent = "Next →";
    nextButton.className = "profile-selector-step";

    container.appendChild(label);
    container.appendChild(prevButton);
    container.appendChild(nextButton);

    function renderOptions() {
      select.innerHTML = "";
      if (includeAll) {
        var allOption = document.createElement("option");
        allOption.value = "";
        allOption.textContent = allLabel;
        select.appendChild(allOption);
      }
      ids.forEach(function (id) {
        var option = document.createElement("option");
        option.value = id;
        option.textContent = id === "" ? "(blank)" : id;
        select.appendChild(option);
      });
      select.value = selected === null ? "" : selected;
      updateStepperState();
    }

    function updateStepperState() {
      var hasIds = ids.length > 0;
      prevButton.disabled = !hasIds;
      nextButton.disabled = !hasIds;
    }

    function setSelected(value, notify) {
      selected = value === "" || value === null || value === undefined ? null : value;
      select.value = selected === null ? "" : selected;
      if (notify !== false) {
        onChange(selected);
      }
    }

    select.addEventListener("change", function () {
      setSelected(select.value);
    });

    function step(delta) {
      if (ids.length === 0) {
        return;
      }
      var currentIndex = selected === null ? -1 : ids.indexOf(selected);
      var nextIndex = currentIndex + delta;
      if (nextIndex < 0) {
        nextIndex = includeAll ? -1 : ids.length - 1;
      } else if (nextIndex >= ids.length) {
        nextIndex = includeAll ? -1 : 0;
      }
      setSelected(nextIndex === -1 ? null : ids[nextIndex]);
    }

    prevButton.addEventListener("click", function () {
      step(-1);
    });
    nextButton.addEventListener("click", function () {
      step(1);
    });

    renderOptions();

    return {
      setIds: function (newIds) {
        ids = (newIds || []).slice();
        if (selected !== null && ids.indexOf(selected) === -1) {
          selected = includeAll ? null : ids[0] || null;
        } else if (selected === null && !includeAll) {
          selected = ids[0] || null;
        }
        renderOptions();
      },
      getSelected: function () {
        return selected;
      },
      setSelected: function (value) {
        setSelected(value, false);
        renderOptions();
      }
    };
  }

  return { mount: mount };
})();
