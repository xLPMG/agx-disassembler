// Sidebar rule filter and current-page scrolling for the generated ISA reference.
(function () {
  "use strict";

  var sidebar = document.querySelector(".sidebar");
  var input = document.getElementById("rule-filter");
  if (!sidebar || !input) {
    return;
  }

  var current = sidebar.querySelector('.rule-list a[aria-current="page"]');
  if (current) {
    sidebar.scrollTop = current.offsetTop - sidebar.clientHeight / 2;
  }

  var items = sidebar.querySelectorAll(".rule-list li");
  var groups = sidebar.querySelectorAll(".rule-group");

  input.addEventListener("input", function () {
    var query = input.value.trim().toLowerCase();
    for (var i = 0; i < items.length; i++) {
      items[i].hidden = query !== "" && items[i].getAttribute("data-search").indexOf(query) === -1;
    }
    for (var g = 0; g < groups.length; g++) {
      groups[g].hidden = groups[g].querySelector(".rule-list li:not([hidden])") === null;
    }
  });

  input.addEventListener("keydown", function (event) {
    if (event.key === "Enter") {
      var first = sidebar.querySelector(".rule-list li:not([hidden]) a");
      if (first) {
        window.location.href = first.href;
      }
    } else if (event.key === "Escape") {
      input.value = "";
      input.dispatchEvent(new Event("input"));
      input.blur();
    }
  });

  document.addEventListener("keydown", function (event) {
    var tag = document.activeElement ? document.activeElement.tagName : "";
    if (event.key === "/" && tag !== "INPUT" && tag !== "TEXTAREA") {
      event.preventDefault();
      input.focus();
    }
  });
})();
