// Run before first paint on both entry points. Only the display preference persists.
(() => {
  const root = document.documentElement;
  const key = "creditwise.theme";
  let preference;
  try { preference = localStorage.getItem(key); } catch { /* Restricted storage */ }
  function apply() {
    root.dataset.theme = preference === "dark" || preference === "light"
      ? preference : "dark";
  }
  apply();

  window.addEventListener("storage", event => {
    if (event.key === key || event.key === null) {
      preference = event.newValue;
      apply();
    }
  });
  document.addEventListener("click", event => {
    if (!event.target.closest(".theme-switch")) return;
    preference = root.dataset.theme === "light" ? "dark" : "light";
    try { localStorage.setItem(key, preference); } catch { /* Stay in memory */ }
    if (document.startViewTransition && !matchMedia("(prefers-reduced-motion: reduce)").matches) {
      document.startViewTransition(apply);
    } else apply();
  });
})();
