/**
 * script.js
 * ---------
 * Handles image upload (click + drag-and-drop), calls the Flask
 * backend's /api/predict endpoint, and renders the diagnosis result.
 * Also loads /api/history to populate the "Recent scans" section.
 */

const API_BASE_URL = window.API_BASE_URL || window.location.origin;

const dropzone = document.getElementById("dropzone");
const fileInput = document.getElementById("file-input");
const dropzoneEmpty = document.getElementById("dropzone-empty");
const previewImg = document.getElementById("preview-img");
const analyzeBtn = document.getElementById("analyze-btn");
const scanForm = document.getElementById("scan-form");
const cropTypeSelect = document.getElementById("crop-type");

const resultPanel = document.getElementById("result-panel");
const loadingState = document.getElementById("loading-state");
const errorState = document.getElementById("error-state");

let selectedFile = null;

/* ---------- Upload interactions ---------- */

dropzone.addEventListener("click", () => fileInput.click());
dropzone.addEventListener("keydown", (e) => {
  if (e.key === "Enter" || e.key === " ") {
    e.preventDefault();
    fileInput.click();
  }
});

["dragenter", "dragover"].forEach((evt) =>
  dropzone.addEventListener(evt, (e) => {
    e.preventDefault();
    dropzone.classList.add("dragover");
  })
);
["dragleave", "drop"].forEach((evt) =>
  dropzone.addEventListener(evt, (e) => {
    e.preventDefault();
    dropzone.classList.remove("dragover");
  })
);
dropzone.addEventListener("drop", (e) => {
  const file = e.dataTransfer.files[0];
  if (file) handleFileSelect(file);
});
fileInput.addEventListener("change", (e) => {
  const file = e.target.files[0];
  if (file) handleFileSelect(file);
});

function handleFileSelect(file) {
  if (!file.type.startsWith("image/")) {
    showError("Please select an image file (JPG, PNG, or WEBP).");
    return;
  }
  selectedFile = file;
  const reader = new FileReader();
  reader.onload = (e) => {
    previewImg.src = e.target.result;
    previewImg.hidden = false;
    dropzoneEmpty.hidden = true;
  };
  reader.readAsDataURL(file);
  analyzeBtn.disabled = false;
  hideError();
}

/* ---------- Submit / analyze ---------- */

scanForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  if (!selectedFile) return;

  hideError();
  resultPanel.hidden = true;
  loadingState.hidden = false;
  analyzeBtn.disabled = true;

  const formData = new FormData();
  formData.append("image", selectedFile);
  formData.append("crop_type", cropTypeSelect.value);

  try {
    const res = await fetch(`${API_BASE_URL}/api/predict`, {
      method: "POST",
      body: formData,
    });

    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.error || `Request failed (${res.status})`);
    }

    const data = await res.json();
    renderResult(data);
    loadHistory();
  } catch (err) {
    showError(
      err.message === "Failed to fetch"
        ? "Could not reach the backend API. Is app.py running on port 5000?"
        : err.message
    );
  } finally {
    loadingState.hidden = true;
    analyzeBtn.disabled = false;
  }
});

/* ---------- Render result ---------- */

function renderResult(data) {
  const { diagnosis, confidence, heuristic_signals, mode } = data;

  document.getElementById("result-title").textContent = diagnosis.display_name;

  const badge = document.getElementById("severity-badge");
  badge.textContent = diagnosis.severity;
  badge.className = `badge ${diagnosis.severity}`;

  document.getElementById("confidence-value").textContent = `${confidence}%`;
  document.getElementById("confidence-fill").style.width = `${Math.min(confidence, 100)}%`;

  const signalsList = document.getElementById("signals-list");
  signalsList.innerHTML = "";
  const signalLabels = {
    green_percent: "Green tissue",
    yellow_brown_percent: "Yellow/brown tissue",
    dark_necrotic_percent: "Dark/necrotic tissue",
    heuristic_health_score: "Heuristic health score",
  };
  Object.entries(heuristic_signals).forEach(([key, val]) => {
    const li = document.createElement("li");
    li.innerHTML = `<span>${signalLabels[key] || key}</span><span>${val}%</span>`;
    signalsList.appendChild(li);
  });

  document.getElementById("result-cause").textContent = diagnosis.cause;
  document.getElementById("result-treatment").textContent = diagnosis.treatment;

  const preventionList = document.getElementById("result-prevention");
  preventionList.innerHTML = "";
  (diagnosis.prevention || []).forEach((tip) => {
    const li = document.createElement("li");
    li.textContent = tip;
    preventionList.appendChild(li);
  });

  const modeNote = document.getElementById("mode-note");
  modeNote.textContent =
    mode === "heuristic_fallback"
      ? "Note: running in fallback heuristic mode — train and add a model file for full CNN classification."
      : "";

  resultPanel.hidden = false;
}

function showError(message) {
  errorState.textContent = message;
  errorState.hidden = false;
}
function hideError() {
  errorState.hidden = true;
}

/* ---------- History ---------- */

async function loadHistory() {
  const list = document.getElementById("history-list");
  try {
    const res = await fetch(`${API_BASE_URL}/api/history`);
    if (!res.ok) return;
    const items = await res.json();

    if (!items.length) {
      list.innerHTML = `<p class="history-empty">No scans yet — analyzed leaves will appear here.</p>`;
      return;
    }

    list.innerHTML = "";
    items.slice(0, 8).forEach((item) => {
      const row = document.createElement("div");
      row.className = "history-item";
      row.innerHTML = `
        <img src="${API_BASE_URL}${item.image_url}" alt="" />
        <div class="history-meta">
          <div class="history-class">${item.predicted_class}</div>
          <div class="history-time">${new Date(item.timestamp).toLocaleString()}</div>
        </div>
        <span class="badge ${item.severity}">${item.severity}</span>
      `;
      list.appendChild(row);
    });
  } catch {
    /* silently ignore — history is a nice-to-have */
  }
}

loadHistory();