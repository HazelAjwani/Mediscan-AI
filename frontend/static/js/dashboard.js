/* MediScan AI — dashboard.js
   Handles: X-ray upload preview, form submit spinner, drag-and-drop */

document.addEventListener("DOMContentLoaded", () => {

  // ── X-Ray drag-and-drop + preview ────────────────────────────────────────
  const dropZone    = document.getElementById("xrayDropZone");
  const fileInput   = document.getElementById("xrayInput");
  const uploadPrompt = document.getElementById("uploadPrompt");
  const previewEl   = document.getElementById("uploadPreview");
  const previewImg  = document.getElementById("previewImg");
  const previewName = document.getElementById("previewName");
  const removeBtn   = document.getElementById("removeXray");

  function showPreview(file) {
    if (!file || !file.type.startsWith("image/")) return;
    const reader = new FileReader();
    reader.onload = e => {
      previewImg.src     = e.target.result;
      previewName.textContent = file.name + " — " + (file.size / 1024).toFixed(1) + " KB";
      uploadPrompt.classList.add("hidden");
      previewEl.classList.remove("hidden");
    };
    reader.readAsDataURL(file);
  }

  function clearUpload() {
    fileInput.value    = "";
    previewImg.src     = "";
    previewName.textContent = "";
    uploadPrompt.classList.remove("hidden");
    previewEl.classList.add("hidden");
  }

  if (fileInput) {
    fileInput.addEventListener("change", () => {
      if (fileInput.files[0]) showPreview(fileInput.files[0]);
    });
  }

  if (dropZone) {
    dropZone.addEventListener("dragover", e => {
      e.preventDefault();
      dropZone.classList.add("drag-over");
    });
    dropZone.addEventListener("dragleave", () => {
      dropZone.classList.remove("drag-over");
    });
    dropZone.addEventListener("drop", e => {
      e.preventDefault();
      dropZone.classList.remove("drag-over");
      const dt   = e.dataTransfer;
      const file = dt.files[0];
      if (file) {
        // Transfer dropped file into the input element
        const dataTransfer = new DataTransfer();
        dataTransfer.items.add(file);
        fileInput.files = dataTransfer.files;
        showPreview(file);
      }
    });
  }

  if (removeBtn) {
    removeBtn.addEventListener("click", clearUpload);
  }

  // ── Loading overlay on form submit ────────────────────────────────────────
  const form       = document.getElementById("patientForm");
  const submitBtn  = document.getElementById("submitBtn");
  const submitLabel   = document.getElementById("submitLabel");
  const submitSpinner = document.getElementById("submitSpinner");

  if (form) {
    form.addEventListener("submit", e => {
      if (!form.checkValidity()) return;   // let browser handle native validation
      if (submitLabel)  submitLabel.classList.add("hidden");
      if (submitSpinner) submitSpinner.classList.remove("hidden");
      if (submitBtn)    submitBtn.disabled = true;
      showLoadingOverlay();
    });
  }

  function showLoadingOverlay() {
    const overlay = document.createElement("div");
    overlay.className = "loading-overlay";
    overlay.innerHTML = `
      <div class="loading-spinner"></div>
      <div class="loading-title">Running MediScan Analysis…</div>
      <div class="loading-sub">Preprocessing · Ensemble prediction · SHAP · LIME · Risk scoring</div>
    `;
    document.body.appendChild(overlay);
  }

  // ── Gauge entrance animation ──────────────────────────────────────────────
  // Reset dash-offset to full (invisible) then let CSS transition animate in
  const gaugeFills = document.querySelectorAll(".gauge-fill");
  if (gaugeFills.length > 0) {
    // The inline SVG already has the correct final stroke-dashoffset value.
    // We momentarily set it to 283 (hidden), then remove the override so
    // CSS transition takes over.
    gaugeFills.forEach(el => {
      const target = el.getAttribute("stroke-dashoffset");
      el.style.strokeDashoffset = "283";
      requestAnimationFrame(() => {
        requestAnimationFrame(() => {
          el.style.strokeDashoffset = target;
        });
      });
    });
  }

  // ── Confidence bar entrance ───────────────────────────────────────────────
  const confFills = document.querySelectorAll(".conf-fill");
  confFills.forEach(el => {
    const target = el.style.width;
    el.style.width = "0%";
    setTimeout(() => { el.style.width = target; }, 200);
  });
});
