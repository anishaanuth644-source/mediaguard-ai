/* MediaGuard AI Frontend Controller */

const ALLOWED_EXTENSIONS = ["png", "jpg", "jpeg", "webp", "bmp", "tiff"];
const MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024; // 10 MB

const dropZone = document.getElementById("drop-zone");
const imageInput = document.getElementById("image-input");
const browseBtn = document.getElementById("browse-btn");
const validationBanner = document.getElementById("validation-banner");
const previewCard = document.getElementById("preview-card");
const previewImage = document.getElementById("preview-image");
const analyzeBtn = document.getElementById("analyze-btn");
const resetBtn = document.getElementById("reset-btn");
const pipelineTracker = document.getElementById("pipeline-tracker");
const resultsSection = document.getElementById("results-section");
const apiStatusPill = document.getElementById("api-status-pill");
const downloadJsonBtn = document.getElementById("download-json-btn");

let selectedFile = null;
let latestResultPayload = null;

async function checkApiHealth() {
  try {
    const response = await fetch("/api/health");
    if (response.ok) {
      apiStatusPill.textContent = "Flask API Online";
      apiStatusPill.classList.add("online");
      return;
    }
  } catch (_err) {
    // Handled below
  }
  apiStatusPill.textContent = "API Offline";
}

function showValidationMessage(message, type) {
  validationBanner.textContent = message;
  validationBanner.className = `alert ${type}`;
}

function clearValidationMessage() {
  validationBanner.textContent = "";
  validationBanner.className = "alert hidden";
}

function validateClientFile(file) {
  if (!file) {
    return "No file selected.";
  }
  const parts = file.name.split(".");
  const ext = parts.length > 1 ? parts.pop().toLowerCase() : "";
  if (!ALLOWED_EXTENSIONS.includes(ext)) {
    return `Validation Failed: Unsupported file format '.${ext || "unknown"}'. Allowed formats: ${ALLOWED_EXTENSIONS.join(", ").toUpperCase()}.`;
  }
  if (file.size === 0) {
    return "Validation Failed: Uploaded file is empty (0 bytes).";
  }
  if (file.size > MAX_FILE_SIZE_BYTES) {
    const mb = (file.size / (1024 * 1024)).toFixed(2);
    return `Validation Failed: File size (${mb} MB) exceeds the 10 MB limit.`;
  }
  return null;
}

function handleFileSelection(file) {
  clearValidationMessage();
  resultsSection.classList.add("hidden");
  pipelineTracker.classList.add("hidden");

  const validationError = validateClientFile(file);
  if (validationError) {
    selectedFile = null;
    previewCard.classList.add("hidden");
    showValidationMessage(validationError, "error");
    return;
  }

  selectedFile = file;
  showValidationMessage(
    `Validation Passed: '${file.name}' (${(file.size / 1024).toFixed(1)} KB) is ready for forensic processing.`,
    "success"
  );

  document.getElementById("meta-filename").textContent = file.name;
  document.getElementById("meta-type").textContent = file.type || "image/*";
  document.getElementById("meta-size").textContent = `${(file.size / 1024).toFixed(2)} KB`;

  const reader = new FileReader();
  reader.onload = (event) => {
    previewImage.src = event.target.result;
    previewImage.onload = () => {
      document.getElementById("meta-resolution").textContent =
        `${previewImage.naturalWidth} x ${previewImage.naturalHeight} px`;
    };
    previewCard.classList.remove("hidden");
  };
  reader.readAsDataURL(file);
}

function setPipelineStep(activeKey, markAllDone = false) {
  pipelineTracker.classList.remove("hidden");
  const steps = Array.from(document.querySelectorAll(".p-step"));
  let passedActive = false;

  steps.forEach((stepEl) => {
    stepEl.classList.remove("active", "done");
    if (markAllDone) {
      stepEl.classList.add("done");
      return;
    }
    const key = stepEl.dataset.step;
    if (key === activeKey) {
      stepEl.classList.add("active");
      passedActive = true;
    } else if (!passedActive) {
      stepEl.classList.add("done");
    }
  });
}

function renderResults(data) {
  latestResultPayload = data;
  resultsSection.classList.remove("hidden");
  document.getElementById("result-timestamp").textContent = `Analyzed at ${data.analyzed_at}`;

  const badge = document.getElementById("verdict-badge");
  badge.textContent = `${data.verdict} (${data.risk_level})`;
  badge.className = `verdict-badge ${data.badge_class}`;

  document.getElementById("verdict-title").textContent =
    `MediaGuard AI Verdict: ${data.verdict}`;
  document.getElementById("verdict-subtitle").textContent =
    `File '${data.file_info.filename}' (${data.file_info.dimensions}, ${data.file_info.file_size_kb} KB)`;

  document.getElementById("overall-score").textContent = `${data.manipulation_score}%`;
  document.getElementById("confidence-score").textContent = `${data.confidence}%`;

  const scoreBar = document.getElementById("overall-score-bar");
  scoreBar.style.width = `${data.manipulation_score}%`;
  scoreBar.style.background =
    data.badge_class === "danger"
      ? "var(--danger)"
      : data.badge_class === "warning"
      ? "var(--warning)"
      : "var(--safe)";

  // Visualizations
  document.getElementById("vis-dims").textContent = data.file_info.analysis_dimensions;
  document.getElementById("vis-original").src = data.visualizations.original_b64;
  document.getElementById("vis-ela").src = data.visualizations.ela_heatmap_b64;
  document.getElementById("vis-noise").src = data.visualizations.noise_map_b64;
  document.getElementById("vis-fft").src = data.visualizations.fft_spectrum_b64;

  // Indicator cards
  const indicatorGrid = document.getElementById("indicator-grid");
  indicatorGrid.innerHTML = "";
  Object.values(data.indicators).forEach((ind) => {
    const card = document.createElement("div");
    card.className = "indicator-card";
    const detailsText = Object.entries(ind.details)
      .map(([k, v]) => `${k}: ${Array.isArray(v) ? (v.length ? v.join(", ") : "None") : v}`)
      .join(" | ");
    card.innerHTML = `
      <h5>${ind.label} (${ind.weight})</h5>
      <div class="indicator-score">${ind.score}%</div>
      <div class="indicator-detail">${detailsText}</div>
    `;
    indicatorGrid.appendChild(card);
  });

  // Findings list
  const findingsList = document.getElementById("findings-list");
  findingsList.innerHTML = "";
  data.findings.forEach((text) => {
    const li = document.createElement("li");
    li.textContent = text;
    findingsList.appendChild(li);
  });

  // EXIF & File Metadata Table
  const exifTbody = document.getElementById("exif-tbody");
  exifTbody.innerHTML = "";
  const baseRows = [
    ["File Name", data.file_info.filename],
    ["Format / Mode", `${data.file_info.format} (${data.file_info.mode})`],
    ["Dimensions", data.file_info.dimensions],
    ["SHA-256 Digest", data.file_info.sha256.slice(0, 28) + "..."],
  ];
  const exifEntries = Object.entries(data.exif_tags || {});
  const allRows = exifEntries.length
    ? [...baseRows, ...exifEntries]
    : [...baseRows, ["EXIF Headers", "None detected"]];

  allRows.forEach(([key, val]) => {
    const tr = document.createElement("tr");
    tr.innerHTML = `<td>${key}</td><td>${val}</td>`;
    exifTbody.appendChild(tr);
  });

  resultsSection.scrollIntoView({ behavior: "smooth", block: "start" });
}

async function runAnalysis() {
  if (!selectedFile) {
    showValidationMessage("Please select a valid image before running analysis.", "error");
    return;
  }

  analyzeBtn.disabled = true;
  clearValidationMessage();
  setPipelineStep("upload");

  const formData = new FormData();
  formData.append("image", selectedFile);

  try {
    setPipelineStep("validate");
    const response = await fetch("/api/analyze", {
      method: "POST",
      body: formData,
    });
    setPipelineStep("forensics");

    const data = await response.json();
    if (!response.ok || !data.success) {
      pipelineTracker.classList.add("hidden");
      showValidationMessage(data.error || "Server rejected the uploaded file.", "error");
      return;
    }

    setPipelineStep("report", true);
    renderResults(data);
  } catch (err) {
    pipelineTracker.classList.add("hidden");
    showValidationMessage(`Request failed: ${err.message}`, "error");
  } finally {
    analyzeBtn.disabled = false;
  }
}

function resetPortal() {
  selectedFile = null;
  latestResultPayload = null;
  imageInput.value = "";
  previewCard.classList.add("hidden");
  pipelineTracker.classList.add("hidden");
  resultsSection.classList.add("hidden");
  clearValidationMessage();
}

// Event Listeners
browseBtn.addEventListener("click", (e) => {
  e.stopPropagation();
  imageInput.click();
});

dropZone.addEventListener("click", () => imageInput.click());

dropZone.addEventListener("dragover", (e) => {
  e.preventDefault();
  dropZone.classList.add("drag-over");
});

dropZone.addEventListener("dragleave", () => {
  dropZone.classList.remove("drag-over");
});

dropZone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropZone.classList.remove("drag-over");
  if (e.dataTransfer.files.length > 0) {
    handleFileSelection(e.dataTransfer.files[0]);
  }
});

imageInput.addEventListener("change", (e) => {
  if (e.target.files.length > 0) {
    handleFileSelection(e.target.files[0]);
  }
});

analyzeBtn.addEventListener("click", runAnalysis);
resetBtn.addEventListener("click", resetPortal);

downloadJsonBtn.addEventListener("click", () => {
  if (!latestResultPayload) return;
  const blob = new Blob([JSON.stringify(latestResultPayload, null, 2)], {
    type: "application/json",
  });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = `mediaguard_report_${latestResultPayload.file_info.filename}.json`;
  link.click();
  URL.revokeObjectURL(url);
});

checkApiHealth();
