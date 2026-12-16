(function () {
  var links = document.querySelectorAll('link[data-async-fonts="true"]');
  for (var i = 0; i < links.length; i++) {
    links[i].setAttribute("media", "all");
  }
})();
