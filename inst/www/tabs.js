// Tab switching. Native <button> elements throughout, so no custom ARIA
// widget keyboard handling is needed beyond aria-selected bookkeeping; focus
// moves to the newly shown panel's heading, matching this app's
// accessibility baseline of never leaving focus stranded after a UI change.
(function () {
  var buttons = document.querySelectorAll(".tab-button");
  buttons.forEach(function (button) {
    button.addEventListener("click", function () {
      var target = button.getAttribute("data-tab");
      buttons.forEach(function (b) {
        b.setAttribute("aria-selected", String(b === button));
      });
      document.querySelectorAll(".tab-panel").forEach(function (panel) {
        var isTarget = panel.id === "panel-" + target;
        panel.hidden = !isTarget;
        if (isTarget) {
          var heading = panel.querySelector("h2");
          if (heading) {
            heading.focus();
          }
        }
      });
    });
  });
})();
