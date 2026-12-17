(function () {
  "use strict";
  const store = FeedbackDemo.create();
  const element = id => document.getElementById(id);
  const reason = element("reason"), preview = element("preview"), consent = element("consent");
  const save = element("save"), status = element("status");
  function sync() {
    const saved = store.read();
    reason.disabled = Boolean(saved);
    consent.disabled = Boolean(saved) || !preview.textContent;
    save.disabled = consent.disabled || !consent.checked;
    status.textContent = saved ? "Reporte sintético guardado temporalmente." : "No hay reporte guardado.";
  }
  function clear() {
    store.clear();
    reason.value = "";
    consent.checked = false;
    preview.textContent = "";
    sync();
  }
  reason.addEventListener("change", () => {
    consent.checked = false;
    try { preview.textContent = store.preview(reason.value); }
    catch (error) {
      if (!(error instanceof TypeError)) throw error;
      preview.textContent = "";
    }
    sync();
  });
  consent.addEventListener("change", sync);
  save.addEventListener("click", () => {
    if (save.disabled) return;
    store.confirm(consent.checked);
    reason.value = "";
    consent.checked = false;
    preview.textContent = "";
    sync();
  });
  element("erase").addEventListener("click", clear);
  window.addEventListener("pagehide", clear);
  window.setInterval(sync, 500);
  clear();
})();
