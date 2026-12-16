(function () {
  if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;
  var el = document.querySelector("[data-count-target]");
  if (!el) return;
  var targetAttr = el.getAttribute("data-count-target") || "";
  var target = Number.parseFloat(targetAttr);
  if (!Number.isFinite(target)) return;
  var dur = 420;
  var start = performance.now();
  function step(now) {
    var t = Math.min(1, (now - start) / dur);
    var eased = 1 - Math.pow(1 - t, 3);
    el.textContent = (target * eased).toFixed(4);
    if (t < 1) {
      requestAnimationFrame(step);
    } else {
      el.textContent = targetAttr;
    }
  }
  requestAnimationFrame(step);
})();
