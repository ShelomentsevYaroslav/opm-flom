/**
 * OPM-Synth Studio Frontend Application.
 * Interactive Reservoir Explorer & Deck Inspector.
 */

const STATE = {
  activeTab: "tab-files",
  activeProperty: "PORO",
  activeLayer: 1,
  nz: 6,
  activeEnsemble: null,
  activeModel: null,
  activeFileRelPath: null,
  filesList: [],
  ensembles: [],
  system: null
};

const CONTROLLERS = {
  ensemble: null,
  filesList: null,
  fileContent: null,
  reservoir: null,
  mesh3d: null,
  qc: null,
  flow: null
};

let layerDebounceTimer = null;
let isPollingGeneration = false;

function apiUrl(path, params = {}) {
  const qs = new URLSearchParams();
  for (const [k, v] of Object.entries(params)) {
    if (v !== undefined && v !== null) qs.set(k, String(v));
  }
  const query = qs.toString();
  return query ? `${path}?${query}` : path;
}

function nextSignal(domain) {
  if (CONTROLLERS[domain]) {
    CONTROLLERS[domain].abort();
  }
  CONTROLLERS[domain] = new AbortController();
  return CONTROLLERS[domain].signal;
}

async function fetchJson(url, options = {}) {
  const res = await fetch(url, options);
  const contentType = res.headers.get("content-type") || "";
  const body = contentType.includes("application/json")
    ? await res.json().catch(() => null)
    : null;

  if (!res.ok) {
    let msg = `Ошибка сервера (${res.status})`;
    if (res.status === 429) msg = "Слишком много запросов. Подождите несколько секунд.";
    else if (res.status === 409) msg = "Генерация уже выполняется.";
    else if (res.status === 404) msg = "Запрошенные данные не найдены.";
    else if (res.status === 400 || res.status === 422) msg = "Некорректные параметры запроса.";
    const err = new Error(msg);
    err.status = res.status;
    err.detail = body && typeof body === "object" ? body.detail : null;
    throw err;
  }
  return body;
}

async function downloadFromApi(url, fallbackFilename) {
  const res = await fetch(url);
  if (!res.ok) {
    const msg = res.status === 429
      ? "Слишком много запросов на скачивание. Подождите немного."
      : `Не удалось скачать файл (${res.status})`;
    throw new Error(msg);
  }
  const blob = await res.blob();
  let filename = fallbackFilename;
  const cd = res.headers.get("content-disposition") || "";
  const m = cd.match(/filename\*?=(?:UTF-8''|")?([^";\r\n]+)"?/i);
  if (m && m[1]) {
    filename = decodeURIComponent(m[1]).replace(/[/\\]/g, "_");
  }
  const blobUrl = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = blobUrl;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(blobUrl), 1000);
}

function isDarkMode() {
  return document.documentElement.classList.contains("dark");
}

function getPlotTheme() {
  const dark = isDarkMode();
  const gridCol = dark ? "#18181c" : "#f0f0f3";
  const zeroCol = dark ? "#27272a" : "#e4e4e7";
  return {
    paper_bgcolor: "rgba(0,0,0,0)",
    plot_bgcolor: "rgba(0,0,0,0)",
    font: { color: "#71717a", family: "Inter, -apple-system, sans-serif", size: 11 },
    margin: { l: 64, r: 24, t: 38, b: 48 },
    xaxis: { automargin: true, gridcolor: gridCol, zerolinecolor: zeroCol },
    yaxis: { automargin: true, gridcolor: gridCol, zerolinecolor: zeroCol }
  };
}

function resizeVisiblePlots() {
  const plotIds = ["plot-base-heatmap", "plot-synth-heatmap", "plot-3d-reservoir", "plot-variogram", "plot-crossplot", "plot-fopr", "plot-fwct"];
  plotIds.forEach(id => {
    const el = document.getElementById(id);
    if (el && el.offsetParent !== null && window.Plotly?.Plots?.resize) {
      try {
        Plotly.Plots.resize(el);
      } catch (_) {}
    }
  });
}

document.addEventListener("DOMContentLoaded", () => {
  initTheme();
  initUIEventListeners();
  loadSystemStatus();
  loadEnsemblesList();
});

function initTheme() {
  const saved = localStorage.getItem("theme");
  if (saved === "light") {
    document.documentElement.classList.remove("dark");
    document.getElementById("theme-btn-label").innerText = "Темная тема";
  } else {
    document.documentElement.classList.add("dark");
    document.getElementById("theme-btn-label").innerText = "Светлая тема";
  }
}

function toggleTheme() {
  const isDark = document.documentElement.classList.toggle("dark");
  localStorage.setItem("theme", isDark ? "dark" : "light");
  document.getElementById("theme-btn-label").innerText = isDark ? "Светлая тема" : "Темная тема";

  if (STATE.activeTab === "tab-reservoir") renderReservoirViews();
  else if (STATE.activeTab === "tab-3d") render3DMesh();
  else if (STATE.activeTab === "tab-qc") renderQcDiagnostic();
  else if (STATE.activeTab === "tab-flow") renderFlowCurves();
}

function initUIEventListeners() {
  document.getElementById("btn-toggle-theme").addEventListener("click", toggleTheme);

  document.querySelectorAll(".tab-btn").forEach(btn => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab-btn").forEach(b => b.classList.remove("active"));
      document.querySelectorAll(".tab-content").forEach(tc => tc.classList.add("hidden"));

      btn.classList.add("active");
      const tabId = btn.getAttribute("data-tab");
      document.getElementById(tabId).classList.remove("hidden");
      STATE.activeTab = tabId;

      if (tabId === "tab-files") {
        loadFileContent();
      } else if (tabId === "tab-reservoir") {
        renderReservoirViews().then(resizeVisiblePlots);
      } else if (tabId === "tab-3d") {
        render3DMesh().then(resizeVisiblePlots);
      } else if (tabId === "tab-qc") {
        renderQcDiagnostic().then(resizeVisiblePlots);
      } else if (tabId === "tab-flow") {
        renderFlowCurves().then(resizeVisiblePlots);
      }
    });
  });

  window.addEventListener("resize", resizeVisiblePlots);

  bindSlider("param-n-models", "val-n-models", v => `${v}`);
  bindSlider("param-rx", "val-rx", v => `${parseFloat(v).toFixed(1)} ячеек`);
  bindSlider("param-rz", "val-rz", v => `${parseFloat(v).toFixed(1)} слоев`);
  bindSlider("param-perturb", "val-perturb", v => `${Math.round(v * 100)}%`);
  bindSlider("param-corr", "val-corr", v => `${parseFloat(v).toFixed(2)}`);
  bindSlider("param-aniso", "val-aniso", v => `${parseFloat(v).toFixed(2)}`);

  document.getElementById("preset-selector").addEventListener("change", e => {
    applyPreset(e.target.value);
  });

  document.getElementById("active-property").addEventListener("change", e => {
    STATE.activeProperty = e.target.value;
    if (STATE.activeTab === "tab-reservoir") renderReservoirViews();
    else if (STATE.activeTab === "tab-3d") render3DMesh();
  });

  const layerInput = document.getElementById("active-layer");
  layerInput.addEventListener("input", e => {
    STATE.activeLayer = parseInt(e.target.value, 10) || 1;
    document.getElementById("active-layer-text").innerText = `${STATE.activeLayer} / ${STATE.nz}`;
    if (STATE.activeTab === "tab-reservoir") {
      clearTimeout(layerDebounceTimer);
      layerDebounceTimer = setTimeout(() => renderReservoirViews(), 90);
    }
  });

  document.getElementById("active-model-select").addEventListener("change", e => {
    STATE.activeModel = e.target.value || null;
    loadModelFilesList();
    if (STATE.activeTab === "tab-reservoir") renderReservoirViews();
    if (STATE.activeTab === "tab-3d") render3DMesh();
    if (STATE.activeTab === "tab-qc") renderQcDiagnostic();
    if (STATE.activeTab === "tab-flow") renderFlowCurves();
  });

  document.getElementById("ensemble-selector").addEventListener("change", e => {
    STATE.activeEnsemble = e.target.value || null;
    loadEnsembleModels(STATE.activeEnsemble);
  });

  document.getElementById("btn-generate").addEventListener("click", startBatchGeneration);

  document.getElementById("btn-export-zip-top").addEventListener("click", async () => {
    if (!STATE.activeEnsemble) return;
    try {
      const url = apiUrl("api/export-zip", { ensemble_id: STATE.activeEnsemble });
      await downloadFromApi(url, `${STATE.activeEnsemble}.zip`);
    } catch (err) {
      alert(err.message);
    }
  });

  document.getElementById("btn-download-active-model-zip").addEventListener("click", async () => {
    if (!STATE.activeEnsemble || !STATE.activeModel) return;
    try {
      const url = apiUrl("api/export-zip", {
        ensemble_id: STATE.activeEnsemble,
        model_id: STATE.activeModel
      });
      await downloadFromApi(url, `${STATE.activeModel}.zip`);
    } catch (err) {
      alert(err.message);
    }
  });

  document.getElementById("btn-download-single-file").addEventListener("click", async () => {
    if (!STATE.activeEnsemble || !STATE.activeModel || !STATE.activeFileRelPath) return;
    try {
      const url = apiUrl("api/download-single-file", {
        ensemble_id: STATE.activeEnsemble,
        model_id: STATE.activeModel,
        rel_path: STATE.activeFileRelPath
      });
      const fallback = STATE.activeFileRelPath.split("/").pop() || "deck.txt";
      await downloadFromApi(url, fallback);
    } catch (err) {
      alert(err.message);
    }
  });

  document.getElementById("btn-copy-code").addEventListener("click", async () => {
    const code = document.getElementById("code-content").innerText;
    const btnText = document.getElementById("copy-btn-text");
    try {
      if (navigator.clipboard && navigator.clipboard.writeText) {
        await navigator.clipboard.writeText(code);
      } else {
        const ta = document.createElement("textarea");
        ta.value = code;
        ta.style.position = "fixed";
        ta.style.opacity = "0";
        document.body.appendChild(ta);
        ta.select();
        document.execCommand("copy");
        ta.remove();
      }
      btnText.innerText = "Скопировано!";
      setTimeout(() => { btnText.innerText = "Копировать"; }, 1500);
    } catch (_) {
      btnText.innerText = "Ошибка";
      setTimeout(() => { btnText.innerText = "Копировать"; }, 1500);
    }
  });
}

function bindSlider(sliderId, textId, formatFn) {
  const slider = document.getElementById(sliderId);
  const text = document.getElementById(textId);
  slider.addEventListener("input", () => {
    text.innerText = formatFn(slider.value);
  });
}

function applyPreset(presetKey) {
  const presets = {
    balanced: { rx: 4.0, rz: 2.5, perturb: 0.25, corr: 0.90, aniso: 0.20 },
    layering: { rx: 6.0, rz: 1.0, perturb: 0.35, corr: 0.88, aniso: 0.05 },
    channels: { rx: 8.0, rz: 3.0, perturb: 0.30, corr: 0.92, aniso: 0.15 },
    high_hetero: { rx: 3.0, rz: 1.5, perturb: 0.45, corr: 0.80, aniso: 0.25 }
  };

  const p = presets[presetKey];
  if (!p) return;

  setSlider("param-rx", "val-rx", p.rx, `${p.rx.toFixed(1)} ячеек`);
  setSlider("param-rz", "val-rz", p.rz, `${p.rz.toFixed(1)} слоев`);
  setSlider("param-perturb", "val-perturb", p.perturb, `${Math.round(p.perturb * 100)}%`);
  setSlider("param-corr", "val-corr", p.corr, `${p.corr.toFixed(2)}`);
  setSlider("param-aniso", "val-aniso", p.aniso, `${p.aniso.toFixed(2)}`);
}

function setSlider(sliderId, textId, val, textVal) {
  const s = document.getElementById(sliderId);
  const t = document.getElementById(textId);
  s.value = val;
  t.innerText = textVal;
}

async function loadSystemStatus() {
  try {
    const data = await fetchJson(apiUrl("api/system"));
    STATE.system = data;

    if (data.base_model && Array.isArray(data.base_model.dimens)) {
      const [nx, ny, nz] = data.base_model.dimens;
      document.getElementById("dimens-text").innerText = `${nx}×${ny}×${nz}`;
      if (nz > 0) {
        STATE.nz = nz;
        const layerInput = document.getElementById("active-layer");
        layerInput.max = String(nz);
        if (STATE.activeLayer > nz) {
          STATE.activeLayer = nz;
          layerInput.value = String(nz);
        }
        document.getElementById("active-layer-text").innerText = `${STATE.activeLayer} / ${STATE.nz}`;
      }
    }

    if (data.opm_flow) {
      const badge = document.getElementById("opm-status-text");
      badge.innerText = data.opm_flow.available ? String(data.opm_flow.engine).toUpperCase() : "Прокси 3D";
    }
  } catch (err) {
    console.error("Error loading system status:", err);
  }
}

async function loadEnsemblesList() {
  const select = document.getElementById("ensemble-selector");
  try {
    const ensembles = await fetchJson(apiUrl("api/ensembles"));
    STATE.ensembles = Array.isArray(ensembles) ? ensembles : [];
    select.innerHTML = "";

    if (STATE.ensembles.length === 0) {
      STATE.activeEnsemble = null;
      STATE.activeModel = null;
      select.innerHTML = `<option value="">Нет сохраненных ансамблей</option>`;
      document.getElementById("active-model-select").innerHTML = `<option value="">-</option>`;
      document.getElementById("file-tree-container").textContent = "Файлы отсутствуют";
      return;
    }

    STATE.ensembles.forEach((ens, idx) => {
      const opt = document.createElement("option");
      opt.value = ens.id;
      opt.textContent = `${ens.id} (${ens.n_models} мод.)`;
      if (idx === 0) opt.selected = true;
      select.appendChild(opt);
    });

    STATE.activeEnsemble = STATE.ensembles[0].id;
    await loadEnsembleModels(STATE.activeEnsemble);
  } catch (err) {
    console.error("Error loading ensembles:", err);
    select.innerHTML = `<option value="">Ошибка загрузки</option>`;
  }
}

async function loadEnsembleModels(ensembleId) {
  if (!ensembleId) return;
  const signal = nextSignal("ensemble");
  const modelSelect = document.getElementById("active-model-select");
  try {
    const data = await fetchJson(apiUrl("api/ensemble-details", { ensemble_id: ensembleId }), { signal });
    modelSelect.innerHTML = "";

    if (data && Array.isArray(data.models) && data.models.length > 0) {
      data.models.forEach((m, idx) => {
        const opt = document.createElement("option");
        opt.value = m.model_id;
        opt.textContent = m.model_id;
        if (idx === 0) opt.selected = true;
        modelSelect.appendChild(opt);
      });
      STATE.activeModel = data.models[0].model_id;
    } else {
      STATE.activeModel = null;
      modelSelect.innerHTML = `<option value="">-</option>`;
      return;
    }

    await loadModelFilesList();
    if (STATE.activeTab === "tab-reservoir") renderReservoirViews();
    if (STATE.activeTab === "tab-3d") render3DMesh();
    if (STATE.activeTab === "tab-qc") renderQcDiagnostic();
    if (STATE.activeTab === "tab-flow") renderFlowCurves();
  } catch (err) {
    if (err.name === "AbortError") return;
    console.error("Error loading ensemble details:", err);
    STATE.activeModel = null;
    modelSelect.innerHTML = `<option value="">Ошибка</option>`;
  }
}

// ==========================================
// File Tree & Code Viewer Logic
// ==========================================

async function loadModelFilesList() {
  if (!STATE.activeEnsemble || !STATE.activeModel) return;
  const signal = nextSignal("filesList");
  const container = document.getElementById("file-tree-container");
  try {
    const files = await fetchJson(
      apiUrl("api/file-list", { ensemble_id: STATE.activeEnsemble, model_id: STATE.activeModel }),
      { signal }
    );
    STATE.filesList = Array.isArray(files) ? files : [];

    container.textContent = "";
    document.getElementById("file-count-badge").innerText = `${STATE.filesList.length} файлов`;

    if (STATE.filesList.length === 0) {
      const emptyEl = document.createElement("div");
      emptyEl.className = "p-3 text-xs";
      emptyEl.style.color = "var(--text-muted)";
      emptyEl.textContent = "Файлы отсутствуют";
      container.appendChild(emptyEl);
      STATE.activeFileRelPath = null;
      return;
    }

    const prevPath = STATE.activeFileRelPath;
    let initialIdx = 0;
    if (prevPath) {
      const foundIdx = STATE.filesList.findIndex(f => f.rel_path === prevPath);
      if (foundIdx >= 0) initialIdx = foundIdx;
    }

    STATE.filesList.forEach((file, idx) => {
      const isSelected = idx === initialIdx;
      const row = document.createElement("div");
      row.className = "flex items-center justify-between px-2.5 py-1.5 rounded cursor-pointer transition-colors hover:opacity-80 " +
                      (isSelected ? "font-semibold" : "");
      row.style.background = isSelected ? "var(--surface-hover)" : "transparent";
      row.style.color = isSelected ? "var(--text-primary)" : "var(--text-secondary)";

      const sizeKb = ((Number(file.size_bytes) || 0) / 1024).toFixed(1);
      let badgeStyle = "color: var(--text-muted); border-color: var(--border);";
      if (file.type === "data") badgeStyle = "color: #d97706; border-color: #f59e0b;";
      else if (file.type === "inc" || file.type === "sch") badgeStyle = "color: #0284c7; border-color: #38bdf8;";
      else if (file.type === "csv") badgeStyle = "color: #059669; border-color: #34d399;";

      const left = document.createElement("div");
      left.className = "flex items-center gap-2 truncate";

      const badge = document.createElement("span");
      badge.className = "text-[9px] uppercase px-1 py-0.2 rounded border font-mono font-medium";
      badge.style.cssText = badgeStyle;
      badge.textContent = String(file.type ?? "");

      const nameSpan = document.createElement("span");
      nameSpan.className = "truncate";
      nameSpan.textContent = String(file.name ?? "");

      const sizeSpan = document.createElement("span");
      sizeSpan.className = "text-[10px] shrink-0";
      sizeSpan.style.color = "var(--text-muted)";
      sizeSpan.textContent = `${sizeKb}K`;

      left.append(badge, nameSpan);
      row.append(left, sizeSpan);

      row.addEventListener("click", () => {
        Array.from(container.children).forEach(d => {
          d.style.background = "transparent";
          d.style.color = "var(--text-secondary)";
          d.classList.remove("font-semibold");
        });
        row.style.background = "var(--surface-hover)";
        row.style.color = "var(--text-primary)";
        row.classList.add("font-semibold");
        STATE.activeFileRelPath = file.rel_path;
        loadFileContent();
      });

      container.appendChild(row);
    });

    STATE.activeFileRelPath = STATE.filesList[initialIdx].rel_path;
    await loadFileContent();
  } catch (err) {
    if (err.name === "AbortError") return;
    console.error("Error loading model files list:", err);
    container.textContent = "";
    document.getElementById("file-count-badge").innerText = "0 файлов";
  }
}

async function loadFileContent() {
  if (!STATE.activeEnsemble || !STATE.activeModel || !STATE.activeFileRelPath) return;
  const signal = nextSignal("fileContent");
  try {
    const data = await fetchJson(
      apiUrl("api/file-content", {
        ensemble_id: STATE.activeEnsemble,
        model_id: STATE.activeModel,
        rel_path: STATE.activeFileRelPath
      }),
      { signal }
    );

    document.getElementById("active-filename").innerText = data.filename || "-";
    const sizeKb = ((Number(data.size_bytes) || 0) / 1024).toFixed(1);
    document.getElementById("active-file-stats").innerText = `${data.line_count ?? 0} строк · ${sizeKb} KB`;

    const lineCount = Number(data.line_count) || 0;
    const lineNumbers = Array.from({ length: lineCount }, (_, i) => i + 1).join("\n");
    document.getElementById("code-line-numbers").innerText = lineNumbers;
    document.getElementById("code-content").innerText = data.content || "";
  } catch (err) {
    if (err.name === "AbortError") return;
    console.error("Error loading file content:", err);
    document.getElementById("active-filename").innerText = "-";
    document.getElementById("active-file-stats").innerText = "- строк · - KB";
    document.getElementById("code-line-numbers").innerText = "";
    document.getElementById("code-content").innerText = err.message || "Не удалось загрузить файл.";
  }
}

// ==========================================
// Plotly Visualizations
// ==========================================

async function renderReservoirViews() {
  const signal = nextSignal("reservoir");
  await Promise.all([
    renderBaseHeatmap(signal),
    renderSynthHeatmap(signal)
  ]);
}

async function renderBaseHeatmap(signal) {
  try {
    const data = await fetchJson(
      apiUrl("api/base-slice", { property_name: STATE.activeProperty, layer_k: STATE.activeLayer }),
      { signal }
    );

    document.getElementById("base-stats-label").innerText = `min: ${data.min.toFixed(3)} | max: ${data.max.toFixed(3)}`;

    const plotData = [{
      z: data.data,
      type: "heatmap",
      colorscale: "Viridis",
      zmin: data.min,
      zmax: data.max,
      colorbar: { len: 0.9, thickness: 8, tickfont: { color: "#71717a" } }
    }];

    const theme = getPlotTheme();
    const layout = {
      ...theme,
      xaxis: { title: "X (Колонки I)", ...theme.xaxis },
      yaxis: { title: "Y (Ряды J)", ...theme.yaxis }
    };

    Plotly.react("plot-base-heatmap", plotData, layout, { responsive: true, displayModeBar: false });
  } catch (err) {
    if (err.name === "AbortError") return;
    console.error("Error rendering base heatmap:", err);
    document.getElementById("base-stats-label").innerText = "min: - | max: -";
  }
}

async function renderSynthHeatmap(signal) {
  if (!STATE.activeEnsemble || !STATE.activeModel) return;
  try {
    const data = await fetchJson(
      apiUrl("api/model-slice", {
        ensemble_id: STATE.activeEnsemble,
        model_id: STATE.activeModel,
        property_name: STATE.activeProperty,
        layer_k: STATE.activeLayer
      }),
      { signal }
    );

    document.getElementById("synth-stats-label").innerText = `min: ${data.min.toFixed(3)} | max: ${data.max.toFixed(3)}`;

    const plotData = [{
      z: data.data,
      type: "heatmap",
      colorscale: "Viridis",
      zmin: data.min,
      zmax: data.max,
      colorbar: { len: 0.9, thickness: 8, tickfont: { color: "#71717a" } }
    }];

    const theme = getPlotTheme();
    const layout = {
      ...theme,
      xaxis: { title: "X (Колонки I)", ...theme.xaxis },
      yaxis: { title: "Y (Ряды J)", ...theme.yaxis }
    };

    Plotly.react("plot-synth-heatmap", plotData, layout, { responsive: true, displayModeBar: false });
  } catch (err) {
    if (err.name === "AbortError") return;
    console.error("Error rendering synth heatmap:", err);
    document.getElementById("synth-stats-label").innerText = "min: - | max: -";
  }
}

async function render3DMesh() {
  const signal = nextSignal("mesh3d");
  const statsEl = document.getElementById("mesh3d-stats-label");
  try {
    const url = (STATE.activeEnsemble && STATE.activeModel)
      ? apiUrl("api/model-3d", {
          ensemble_id: STATE.activeEnsemble,
          model_id: STATE.activeModel,
          property_name: STATE.activeProperty
        })
      : apiUrl("api/base-3d", { property_name: STATE.activeProperty });
    const data = await fetchJson(url, { signal });

    const vals = Array.isArray(data.values) ? data.values : [];
    let minVal = 0;
    let maxVal = 0;
    if (vals.length > 0) {
      minVal = vals[0];
      maxVal = vals[0];
      for (let i = 1; i < vals.length; i++) {
        if (vals[i] < minVal) minVal = vals[i];
        if (vals[i] > maxVal) maxVal = vals[i];
      }
    }
    if (statsEl) {
      const mLabel = (STATE.activeEnsemble && STATE.activeModel) ? STATE.activeModel : "EX1 (База)";
      statsEl.innerText = vals.length
        ? `${mLabel} · ${STATE.activeProperty} · min: ${minVal.toFixed(3)} | max: ${maxVal.toFixed(3)}`
        : `${mLabel} · нет данных`;
    }

    const plotData = [{
      type: "scatter3d",
      mode: "markers",
      x: data.x,
      y: data.y,
      z: data.z,
      marker: {
        size: 6.5,
        symbol: "square",
        color: vals,
        colorscale: "Viridis",
        opacity: 0.92,
        colorbar: { len: 0.65, thickness: 10, tickfont: { color: "#71717a" } }
      }
    }];

    const dark = isDarkMode();
    const layout = {
      paper_bgcolor: "rgba(0,0,0,0)",
      uirevision: "mesh3d",
      scene: {
        xaxis: { title: "X", gridcolor: dark ? "#18181c" : "#e4e4e7", backgroundcolor: "rgba(0,0,0,0)" },
        yaxis: { title: "Y", gridcolor: dark ? "#18181c" : "#e4e4e7", backgroundcolor: "rgba(0,0,0,0)" },
        zaxis: { title: "Z", gridcolor: dark ? "#18181c" : "#e4e4e7", backgroundcolor: "rgba(0,0,0,0)", autorange: "reversed" },
        camera: { eye: { x: 1.5, y: 1.5, z: 1.2 } }
      },
      margin: { l: 0, r: 0, t: 0, b: 0 }
    };

    Plotly.react("plot-3d-reservoir", plotData, layout, { responsive: true });
  } catch (err) {
    if (err.name === "AbortError") return;
    console.error("Error rendering 3D mesh:", err);
    if (statsEl) statsEl.innerText = "Ошибка загрузки 3D";
  }
}

async function renderQcDiagnostic() {
  const signal = nextSignal("qc");
  try {
    const url = apiUrl("api/qc-diagnostic", {
      ensemble_id: STATE.activeEnsemble || "",
      model_id: STATE.activeModel || ""
    });
    const data = await fetchJson(url, { signal });

    if (data.summary_metrics) {
      const m = data.summary_metrics;
      document.getElementById("qc-score-val").innerText = `${m.score} / 100`;
      document.getElementById("qc-z-val").innerText =
        m.vertical_continuity === "PRESERVED" ? `Норма (${m.z_lag1_ratio})` : `Слабая (${m.z_lag1_ratio})`;
      document.getElementById("qc-petro-val").innerText = m.petro_corr_r !== undefined ? m.petro_corr_r.toFixed(2) : "-";
      document.getElementById("qc-aniso-val").innerText = m.anisotropy_kz_kx !== undefined ? m.anisotropy_kz_kx.toFixed(2) : "-";
    } else {
      document.getElementById("qc-score-val").innerText = "-";
      document.getElementById("qc-z-val").innerText = "-";
      document.getElementById("qc-petro-val").innerText = "-";
      document.getElementById("qc-aniso-val").innerText = "-";
    }

    const dark = isDarkMode();
    const theme = getPlotTheme();
    const varData = [
      {
        x: data.lags_z,
        y: data.variogram_z_base,
        name: "Базовая (Z)",
        mode: "lines",
        line: { color: dark ? "#e4e4e7" : "#18181b", width: 1.5 }
      },
      {
        x: data.lags_x,
        y: data.variogram_x_base,
        name: "Базовая (X)",
        mode: "lines",
        line: { color: dark ? "#52525b" : "#a1a1aa", dash: "dot", width: 1.2 }
      }
    ];

    if (data.variogram_z_synth && data.variogram_z_synth.length > 0) {
      varData.push({
        x: data.lags_z,
        y: data.variogram_z_synth,
        name: "Синтетика (Z)",
        mode: "lines",
        line: { color: "#0284c7", width: 1.8 }
      });
    }

    const legendTop = {
      orientation: "h",
      x: 0,
      y: 1.02,
      yanchor: "bottom",
      bgcolor: "rgba(0,0,0,0)",
      font: { color: dark ? "#a1a1aa" : "#52525b", size: 10 }
    };

    const varLayout = {
      ...theme,
      xaxis: { title: "Лаг расстояния h", ...theme.xaxis },
      yaxis: { title: "Полудисперсия γ(h)", ...theme.yaxis },
      legend: legendTop
    };

    Plotly.react("plot-variogram", varData, varLayout, { responsive: true });

    const scatterData = [{
      x: data.base_scatter.poro,
      y: data.base_scatter.permx,
      mode: "markers",
      name: "Базовая",
      marker: { color: dark ? "#3f3f46" : "#cbd5e1", size: 4, opacity: 0.6 }
    }];

    if (data.synth_scatter) {
      scatterData.push({
        x: data.synth_scatter.poro,
        y: data.synth_scatter.permx,
        mode: "markers",
        name: STATE.activeModel || "Синтетика",
        marker: { color: dark ? "#e4e4e7" : "#0f172a", size: 5, opacity: 0.85 }
      });
    }

    const crossLayout = {
      ...theme,
      xaxis: { title: "Пористость (PORO)", ...theme.xaxis },
      yaxis: { title: "Проницаемость, мД", type: "log", ...theme.yaxis },
      legend: legendTop
    };

    Plotly.react("plot-crossplot", scatterData, crossLayout, { responsive: true });
  } catch (err) {
    if (err.name === "AbortError") return;
    console.error("Error rendering QC diagnostics:", err);
  }
}

async function renderFlowCurves() {
  if (!STATE.activeEnsemble) return;
  const signal = nextSignal("flow");
  try {
    const data = await fetchJson(
      apiUrl("api/flow-curves", {
        ensemble_id: STATE.activeEnsemble,
        model_id: STATE.activeModel || ""
      }),
      { signal }
    );
    const dark = isDarkMode();
    const theme = getPlotTheme();
    const timeDays = data.time_days || [];

    const foprData = [];
    const fwctData = [];

    if (data.ensemble) {
      Object.entries(data.ensemble).forEach(([mid, curves]) => {
        if (mid === STATE.activeModel) return;
        foprData.push({
          x: curves.time_days,
          y: curves.FOPR,
          name: mid,
          showlegend: false,
          mode: "lines",
          hoverinfo: "skip",
          line: { color: dark ? "rgba(161,161,170,0.18)" : "rgba(100,116,139,0.22)", width: 1 }
        });
        fwctData.push({
          x: curves.time_days,
          y: curves.FWCT,
          name: mid,
          showlegend: false,
          mode: "lines",
          hoverinfo: "skip",
          line: { color: dark ? "rgba(56,189,248,0.18)" : "rgba(2,132,199,0.22)", width: 1 }
        });
      });
    }

    if (data.base && data.base.FOPR && data.base.FOPR.length > 0) {
      foprData.push({
        x: timeDays,
        y: data.base.FOPR,
        name: "Базовая (EX1)",
        mode: "lines",
        line: { color: dark ? "#71717a" : "#64748b", width: 1.5, dash: "dot" }
      });
      fwctData.push({
        x: timeDays,
        y: data.base.FWCT,
        name: "Базовая (EX1)",
        mode: "lines",
        line: { color: dark ? "#71717a" : "#64748b", width: 1.5, dash: "dot" }
      });
    }

    if (data.selected) {
      foprData.push({
        x: data.selected.time_days,
        y: data.selected.FOPR,
        name: STATE.activeModel || "Синтетика",
        mode: "lines",
        line: { color: dark ? "#f4f4f5" : "#0f172a", width: 2.2 }
      });
      fwctData.push({
        x: data.selected.time_days,
        y: data.selected.FWCT,
        name: STATE.activeModel || "Синтетика",
        mode: "lines",
        line: { color: "#0284c7", width: 2.2 }
      });
    }

    const legendTop = {
      orientation: "h",
      x: 0,
      y: 1.02,
      yanchor: "bottom",
      bgcolor: "rgba(0,0,0,0)",
      font: { color: dark ? "#a1a1aa" : "#52525b", size: 10 }
    };

    const foprLayout = {
      ...theme,
      xaxis: { title: "Дни разработки", ...theme.xaxis },
      yaxis: { title: "Дебит нефти, м³/сут", ...theme.yaxis },
      legend: legendTop
    };

    const fwctLayout = {
      ...theme,
      xaxis: { title: "Дни разработки", ...theme.xaxis },
      yaxis: { title: "Обводненность", range: [0, 1], ...theme.yaxis },
      legend: legendTop
    };

    Plotly.react("plot-fopr", foprData, foprLayout, { responsive: true });
    Plotly.react("plot-fwct", fwctData, fwctLayout, { responsive: true });
  } catch (err) {
    if (err.name === "AbortError") return;
    console.error("Error rendering flow curves:", err);
  }
}

async function pollGenerationStatus() {
  if (isPollingGeneration) return;
  isPollingGeneration = true;

  const btn = document.getElementById("btn-generate");
  const progressMsg = document.getElementById("progress-msg");
  const progressPct = document.getElementById("progress-pct");
  const progressBar = document.getElementById("progress-bar");
  let consecutiveFailures = 0;

  const stepPoll = async () => {
    try {
      const status = await fetchJson(apiUrl("api/generation-status"));
      consecutiveFailures = 0;

      const msg = typeof status.message === "string" ? status.message : "Выполняется...";
      progressMsg.innerText = msg;
      const pct = status.total_steps > 0 ? Math.round((status.current_step / status.total_steps) * 100) : 0;
      progressPct.innerText = `${pct}%`;
      progressBar.style.width = `${pct}%`;

      if (!status.is_running) {
        isPollingGeneration = false;
        btn.disabled = false;
        btn.classList.remove("opacity-50");

        if (msg.startsWith("Error:")) {
          progressMsg.innerText = "Ошибка генерации на сервере";
          progressMsg.classList.add("text-red-500");
        } else {
          await loadEnsemblesList();
          if (STATE.activeTab === "tab-files") loadModelFilesList();
          if (STATE.activeTab === "tab-reservoir") renderReservoirViews();
          if (STATE.activeTab === "tab-3d") render3DMesh();
          if (STATE.activeTab === "tab-qc") renderQcDiagnostic();
          if (STATE.activeTab === "tab-flow") renderFlowCurves();
          progressMsg.innerText = "Готово";
          progressMsg.classList.remove("text-red-500");
        }
        return;
      }
      setTimeout(stepPoll, 600);
    } catch (err) {
      consecutiveFailures += 1;
      if (consecutiveFailures < 3) {
        setTimeout(stepPoll, 1200);
        return;
      }
      isPollingGeneration = false;
      btn.disabled = false;
      btn.classList.remove("opacity-50");
      progressMsg.innerText = err.message || "Потеряна связь с сервером";
      progressMsg.classList.add("text-red-500");
    }
  };

  setTimeout(stepPoll, 500);
}

async function startBatchGeneration() {
  const btn = document.getElementById("btn-generate");
  const progressBox = document.getElementById("progress-container");
  const progressMsg = document.getElementById("progress-msg");
  const progressPct = document.getElementById("progress-pct");
  const progressBar = document.getElementById("progress-bar");

  btn.disabled = true;
  btn.classList.add("opacity-50");
  progressBox.classList.remove("hidden");
  progressMsg.classList.remove("text-red-500");
  progressMsg.innerText = "Запуск...";
  progressPct.innerText = "0%";
  progressBar.style.width = "0%";

  const payload = {
    n_models: parseInt(document.getElementById("param-n-models").value, 10),
    rx: parseFloat(document.getElementById("param-rx").value),
    ry: parseFloat(document.getElementById("param-rx").value),
    rz: parseFloat(document.getElementById("param-rz").value),
    perturbation_fraction: parseFloat(document.getElementById("param-perturb").value),
    corr_factor: parseFloat(document.getElementById("param-corr").value),
    aniso_z: parseFloat(document.getElementById("param-aniso").value),
    sim_engine: document.getElementById("sim-engine").value,
    run_simulation: true,
    base_seed: Math.floor(Math.random() * 100000)
  };

  try {
    await fetchJson(apiUrl("api/generate"), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload)
    });
    pollGenerationStatus();
  } catch (err) {
    if (err.status === 409) {
      progressMsg.innerText = "Генерация уже запущена, подключаюсь...";
      pollGenerationStatus();
      return;
    }
    btn.disabled = false;
    btn.classList.remove("opacity-50");
    progressMsg.innerText = err.message || "Ошибка запуска";
    progressMsg.classList.add("text-red-500");
  }
}
