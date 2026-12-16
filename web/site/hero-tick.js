(function () {
  if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;
  var el = document.querySelector("[data-count-target]");
  if (!el) return;
  var targetAttr = el.getAttribute("data-count-target") || "";
  var target = Number.parseFloat(targetAttr);
  if (!Number.isFinite(target)) return;
  var dur = 920;
  var start = performance.now() + 850;
  function step(now) {
    var t = Math.max(0, Math.min(1, (now - start) / dur));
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

(() => {
  if (!("IntersectionObserver" in window) || matchMedia("(prefers-reduced-motion: reduce)").matches) return;
  const observer = new IntersectionObserver(entries => {
    let index = 0;
    for (const entry of entries) {
      if (!entry.isIntersecting) continue;
      const el = entry.target;
      el.style.animationDelay = Math.min(index++ * 85, 260) + "ms";
      el.classList.replace("waiting", "arrived");
      observer.unobserve(el);
    }
  }, { rootMargin: "0px 0px 40px" });
  document.querySelectorAll(".feature-grid a, .workflow-stage, .section-head, .diagram-scroll, .evidence-grid > *, .workbench-frame, .faq details, .footer-brand").forEach(el => {
    el.classList.add("waiting");
    observer.observe(el);
  });
})();
