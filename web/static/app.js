/**
 * SynthFlowGen Frontend Application
 * - Landing view with dynamic animated 3D reservoir preview
 * - Light theme by default with safe localStorage access
 * - Submodule 1 (Educational Cartesian Builder) + Submodule 2 (EX1 / .ZIP Deck Upload)
 * - Contextual toolbar selectors, 5-tab workspace (3D -> 2D -> QC -> Flow -> Files)
 */

const THEME_KEY = 'synthflowgen_theme';
const BASE_PATH = (() => {
  const p = window.location.pathname || '/';
  if (p.endsWith('/')) return p;
  const lastSeg = p.split('/').pop() || '';
  if (lastSeg.includes('.')) return p.replace(/\/[^/]*$/, '/');
  return p + '/';
})();

function apiUrl(path) {
  return BASE_PATH + path.replace(/^\//, '');
}

const state = {
  theme: 'light',
  mode: 'builder', // 'builder' | 'deck'
  deckSource: 'ex1', // 'ex1' | 'upload'
  uploadedDeck: null,
  maxWebCells: 20000,
  ensembles: [],
  activeEnsemble: null,
  activeEnsembleMeta: null,
  activeModel: 'SYNTH_001',
  activeProperty: 'PORO',
  layerK: 1,
  maxLayers: 10,
  activeTab: 'tab-3d',
  activeFileRelPath: null,
  isGenerating: false,
  isUpscaling: false,
  upscaleResult: null,
  pollTimer: null,
  pollFailures: 0,
  systemInfo: null,
};

const controllers = {};
function nextSignal(key) {
  if (controllers[key]) controllers[key].abort();
  controllers[key] = new AbortController();
  return controllers[key].signal;
}

function abortTabRequests(exceptKey = null) {
  ['mesh3d', 'slices2d', 'qc', 'flow', 'upscale', 'fileList', 'fileContent'].forEach((k) => {
    if (k !== exceptKey && controllers[k]) {
      controllers[k].abort();
    }
  });
}

function formatErrorDetail(detail, fallback) {
  if (!detail) return fallback;
  if (typeof detail === 'string') return detail;
  if (Array.isArray(detail)) {
    return detail
      .map((item) => {
        if (typeof item === 'string') return item;
        if (item && typeof item === 'object') {
          const loc = Array.isArray(item.loc) ? item.loc[item.loc.length - 1] : '';
          return loc ? `${loc}: ${item.msg || JSON.stringify(item)}` : (item.msg || JSON.stringify(item));
        }
        return String(item);
      })
      .join('; ');
  }
  if (typeof detail === 'object') return detail.message || JSON.stringify(detail);
  return String(detail);
}

async function fetchJson(path, options = {}) {
  const res = await fetch(apiUrl(path), options);
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const errData = await res.json();
      if (errData && errData.detail !== undefined) {
        detail = formatErrorDetail(errData.detail, detail);
      }
    } catch (_) {
      // ignore non-json responses
    }
    throw new Error(detail);
  }
  return res.json();
}

function isDarkTheme() {
  return document.documentElement.classList.contains('dark');
}

function getPlotlyColors() {
  const dark = isDarkTheme();
  return {
    fontFamily: '"PT Serif", Georgia, "Times New Roman", serif',
    text: dark ? '#f4f4f5' : '#09090b',
    muted: dark ? '#a1a1aa' : '#52525b',
    grid: dark ? '#27272a' : '#e4e4e7',
    zero: dark ? '#3f3f46' : '#d4d4d8',
    paper: 'rgba(0,0,0,0)',
    plot: 'rgba(0,0,0,0)',
    colorscale: 'Viridis',
  };
}

function safeMinMax(arr) {
  if (!arr || arr.length === 0) return [0, 1];
  let min = Infinity;
  let max = -Infinity;
  for (let i = 0; i < arr.length; i++) {
    const v = Number(arr[i]);
    if (!Number.isFinite(v)) continue;
    if (v < min) min = v;
    if (v > max) max = v;
  }
  if (!Number.isFinite(min) || !Number.isFinite(max)) return [0, 1];
  return [min, max];
}

function safePurge(plotId) {
  const el = document.getElementById(plotId);
  if (el && typeof Plotly !== 'undefined') {
    try {
      Plotly.purge(el);
    } catch (_) {
      // ignore
    }
  }
}

function escapePlotlyHtml(str) {
  return String(str ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;');
}

function showPlotError(plotIds, message) {
  const colors = getPlotlyColors();
  const safeMsg = escapePlotlyHtml(message);
  plotIds.forEach((pid) => {
    const el = document.getElementById(pid);
    if (!el) return;
    safePurge(pid);
    Plotly.newPlot(
      el,
      [],
      {
        paper_bgcolor: colors.paper,
        plot_bgcolor: colors.plot,
        font: { family: colors.fontFamily, color: colors.text },
        xaxis: { visible: false },
        yaxis: { visible: false },
        annotations: [
          {
            text: `Ошибка загрузки: ${safeMsg}`,
            xref: 'paper',
            yref: 'paper',
            x: 0.5,
            y: 0.5,
            showarrow: false,
            font: { family: colors.fontFamily, size: 12, color: '#dc2626' },
          },
        ],
      },
      { responsive: true, displayModeBar: false }
    );
  });
}

function getWellPatternLabel(code) {
  const map = {
    five_spot: 'Пятиточечная',
    inverted_five_spot: 'Обращённая пятиточечная',
    line_drive: 'Линейно-рядная',
    peripheral: 'Периметральная',
    deck_wells: 'Скважины из модели',
  };
  return map[code] || code || '-';
}

function translateContinuity(code) {
  const map = {
    PRESERVED: 'Сохранена',
    WEAK_OR_INDEPENDENT: 'Слабая',
    SINGLE_LAYER: 'Однопластовая',
    UNIFORM: 'Однородная',
  };
  return map[code] || code || '-';
}

// ==========================================
// Initialization
// ==========================================

document.addEventListener('DOMContentLoaded', async () => {
  initTheme();
  initLandingCanvas();
  bindEvents();
  updateDeckSourceUI();
  updateGridCalculation();
  updateContextualToolbar();
  updateLayerLabel();
  await loadSystemInfo();
  await loadEnsembles();
});

// ==========================================
// Theme Management (Light by default)
// ==========================================

function readStorage(key) {
  try {
    return window.localStorage.getItem(key);
  } catch (_) {
    return null;
  }
}

function writeStorage(key, val) {
  try {
    window.localStorage.setItem(key, val);
  } catch (_) {
    // ignore storage errors in restricted contexts
  }
}

function initTheme() {
  const saved = readStorage(THEME_KEY);
  applyTheme(saved === 'dark');
}

function applyTheme(dark) {
  state.theme = dark ? 'dark' : 'light';
  document.documentElement.classList.toggle('dark', dark);
  writeStorage(THEME_KEY, state.theme);
  const label = dark ? 'Светлая тема' : 'Тёмная тема';
  const btn1 = document.getElementById('btn-toggle-theme');
  const btn2 = document.getElementById('btn-landing-theme');
  if (btn1) btn1.textContent = label;
  if (btn2) btn2.textContent = label;
}

function toggleTheme() {
  applyTheme(!isDarkTheme());
  const workspace = document.getElementById('workspace-view');
  if (workspace && !workspace.classList.contains('hidden')) {
    refreshActiveTabView({ themeOnly: true });
  }
}

// ==========================================
// Landing Screen Animated Reservoir Canvas
// ==========================================

let landingAnimRaf = null;
function initLandingCanvas() {
  const canvas = document.getElementById('landing-canvas');
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  if (!ctx) return;

  const NX = 12;
  const NY = 12;
  const NZ = 3;
  let t = 0;

  function valToColor(v) {
    const c = Math.max(0, Math.min(1, v));
    const r = Math.round(68 + c * (253 - 68) * (c > 0.45 ? 1 : 0.35));
    const g = Math.round(1 + c * 220);
    const b = Math.round(110 + (1 - c) * 115 - c * 40);
    return `rgb(${r},${g},${b})`;
  }

  function isoProject(gx, gy, gz, cx, cy, tileW, tileH, layerGap) {
    const sx = cx + (gx - gy) * (tileW * 0.5);
    const sy = cy + (gx + gy) * (tileH * 0.5) - gz * layerGap;
    return [sx, sy];
  }

  function drawFrame() {
    const landing = document.getElementById('landing-view');
    if (landing && landing.classList.contains('hidden')) {
      landingAnimRaf = null;
      return;
    }

    const dpr = window.devicePixelRatio || 1;
    const rect = canvas.getBoundingClientRect();
    const w = Math.max(200, Math.floor(rect.width));
    const h = Math.max(180, Math.floor(rect.height));
    if (canvas.width !== w * dpr || canvas.height !== h * dpr) {
      canvas.width = w * dpr;
      canvas.height = h * dpr;
    }

    ctx.save();
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, w, h);

    const dark = isDarkTheme();
    const cx = w * 0.5;
    const cy = h * 0.34;
    const tileW = Math.min(w / (NX * 1.45), 26);
    const tileH = tileW * 0.52;
    const cellDepth = tileH * 0.85;
    const layerGap = cellDepth * 1.05;

    t += 0.022;
    const seedPhase = Math.floor(t / 3.2) % 3;
    const labelEl = document.getElementById('landing-anim-label');
    if (labelEl) {
      const titles = [
        'Реализация #1 · Пористость (PORO)',
        'Реализация #2 · Проницаемость (PERMX)',
        'Реализация #3 · Обводнённость (SW)',
      ];
      labelEl.textContent = titles[seedPhase];
    }

    for (let k = 0; k < NZ; k++) {
      for (let j = 0; j < NY; j++) {
        for (let i = 0; i < NX; i++) {
          const wave =
            0.5 +
            0.25 * Math.sin(i * 0.45 + t + seedPhase * 1.1) +
            0.2 * Math.cos(j * 0.42 - t * 0.7 + k * 0.6) +
            0.12 * Math.sin((i + j) * 0.3 + t * 0.5);
          const v = Math.max(0.05, Math.min(0.98, wave));

          const [x0, y0] = isoProject(i, j, k, cx, cy, tileW, tileH, layerGap);
          const [x1, y1] = isoProject(i + 1, j, k, cx, cy, tileW, tileH, layerGap);
          const [x2, y2] = isoProject(i + 1, j + 1, k, cx, cy, tileW, tileH, layerGap);
          const [x3, y3] = isoProject(i, j + 1, k, cx, cy, tileW, tileH, layerGap);

          if (k === NZ - 1 || i === NX - 1 || j === NY - 1) {
            ctx.beginPath();
            ctx.moveTo(x0, y0);
            ctx.lineTo(x1, y1);
            ctx.lineTo(x2, y2);
            ctx.lineTo(x3, y3);
            ctx.closePath();
            ctx.fillStyle = valToColor(v);
            ctx.fill();
            ctx.strokeStyle = dark ? 'rgba(9,9,11,0.35)' : 'rgba(255,255,255,0.35)';
            ctx.lineWidth = 0.6;
            ctx.stroke();
          }

          if (i === NX - 1) {
            ctx.beginPath();
            ctx.moveTo(x1, y1);
            ctx.lineTo(x2, y2);
            ctx.lineTo(x2, y2 + cellDepth);
            ctx.lineTo(x1, y1 + cellDepth);
            ctx.closePath();
            ctx.fillStyle = valToColor(v * 0.85);
            ctx.fill();
            ctx.strokeStyle = dark ? 'rgba(9,9,11,0.4)' : 'rgba(0,0,0,0.12)';
            ctx.lineWidth = 0.5;
            ctx.stroke();
          }

          if (j === NY - 1) {
            ctx.beginPath();
            ctx.moveTo(x3, y3);
            ctx.lineTo(x2, y2);
            ctx.lineTo(x2, y2 + cellDepth);
            ctx.lineTo(x3, y3 + cellDepth);
            ctx.closePath();
            ctx.fillStyle = valToColor(v * 0.72);
            ctx.fill();
            ctx.strokeStyle = dark ? 'rgba(9,9,11,0.4)' : 'rgba(0,0,0,0.12)';
            ctx.lineWidth = 0.5;
            ctx.stroke();
          }
        }
      }
    }

    const wells = [
      { gx: NX / 2, gy: NY / 2, color: '#dc2626', label: 'P1' },
      { gx: 1.5, gy: 1.5, color: '#2563eb', label: 'I1' },
      { gx: NX - 1.5, gy: 1.5, color: '#2563eb', label: 'I2' },
      { gx: 1.5, gy: NY - 1.5, color: '#2563eb', label: 'I3' },
      { gx: NX - 1.5, gy: NY - 1.5, color: '#2563eb', label: 'I4' },
    ];
    for (const well of wells) {
      const [wx, wy] = isoProject(well.gx, well.gy, NZ - 1, cx, cy, tileW, tileH, layerGap);
      ctx.beginPath();
      ctx.moveTo(wx, wy);
      ctx.lineTo(wx, wy - 36);
      ctx.strokeStyle = well.color;
      ctx.lineWidth = 2.2;
      ctx.stroke();

      ctx.beginPath();
      ctx.arc(wx, wy - 38, 4.5, 0, Math.PI * 2);
      ctx.fillStyle = well.color;
      ctx.fill();

      ctx.font = '600 10px ui-monospace, monospace';
      ctx.fillStyle = dark ? '#f4f4f5' : '#18181b';
      ctx.fillText(well.label, wx + 7, wy - 35);
    }

    ctx.restore();
    landingAnimRaf = requestAnimationFrame(drawFrame);
  }

  if (!landingAnimRaf) {
    landingAnimRaf = requestAnimationFrame(drawFrame);
  }
}

function enterWorkspace() {
  document.getElementById('landing-view').classList.add('hidden');
  document.getElementById('workspace-view').classList.remove('hidden');
  if (landingAnimRaf) {
    cancelAnimationFrame(landingAnimRaf);
    landingAnimRaf = null;
  }
  setTimeout(() => refreshActiveTabView(), 30);
}

function returnToLanding() {
  abortTabRequests();
  document.getElementById('workspace-view').classList.add('hidden');
  document.getElementById('landing-view').classList.remove('hidden');
  initLandingCanvas();
}

// ==========================================
// Help Modal
// ==========================================

let lastHelpOpener = null;
function openHelpModal(openerEl = null) {
  lastHelpOpener = openerEl || document.activeElement;
  document.getElementById('help-modal').classList.remove('hidden');
  const closeBtn = document.getElementById('btn-help-close');
  if (closeBtn) closeBtn.focus();
}

function closeHelpModal() {
  document.getElementById('help-modal').classList.add('hidden');
  if (lastHelpOpener && typeof lastHelpOpener.focus === 'function') {
    lastHelpOpener.focus();
  }
  lastHelpOpener = null;
}

// ==========================================
// Events & Submodule Controls
// ==========================================

function bindEvents() {
  document.getElementById('btn-enter-workspace').addEventListener('click', enterWorkspace);
  document.getElementById('btn-enter-top').addEventListener('click', enterWorkspace);
  document.getElementById('btn-back-landing').addEventListener('click', returnToLanding);
  document.getElementById('btn-toggle-theme').addEventListener('click', toggleTheme);
  document.getElementById('btn-landing-theme').addEventListener('click', toggleTheme);

  document.getElementById('btn-help').addEventListener('click', (e) => openHelpModal(e.currentTarget));
  document.getElementById('btn-landing-help').addEventListener('click', (e) => openHelpModal(e.currentTarget));
  document.getElementById('btn-landing-help-cta').addEventListener('click', (e) => openHelpModal(e.currentTarget));
  document.getElementById('btn-help-close').addEventListener('click', closeHelpModal);
  document.getElementById('btn-help-ok').addEventListener('click', closeHelpModal);
  document.getElementById('help-modal').addEventListener('click', (e) => {
    if (e.target.id === 'help-modal') closeHelpModal();
  });
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') closeHelpModal();
  });

  document.getElementById('btn-mode-builder').addEventListener('click', () => setGenerationMode('builder'));
  document.getElementById('btn-mode-deck').addEventListener('click', () => setGenerationMode('deck'));

  ['builder-area', 'builder-thickness', 'builder-dxy', 'builder-dz'].forEach((id) => {
    document.getElementById(id).addEventListener('change', updateGridCalculation);
  });

  document.querySelectorAll('input[name="deck_source"]').forEach((el) => {
    el.addEventListener('change', updateDeckSourceUI);
  });
  document.getElementById('btn-pick-zip').addEventListener('click', () => {
    document.getElementById('input-deck-zip').click();
  });
  document.getElementById('input-deck-zip').addEventListener('change', handleZipUpload);
  document.getElementById('btn-apply-upload-upscale').addEventListener('click', handleUploadUpscale);
  document.getElementById('btn-run-upscale').addEventListener('click', runModelUpscaling);
  document.getElementById('btn-export-upscaled-zip').addEventListener('click', exportUpscaledZip);

  document.getElementById('input-n-models').addEventListener('input', (e) => {
    document.getElementById('val-n-models').textContent = e.target.value;
  });
  document.getElementById('input-rx').addEventListener('input', (e) => {
    document.getElementById('val-rx').textContent = `${parseFloat(e.target.value).toFixed(1)} яч.`;
  });
  document.getElementById('input-rz').addEventListener('input', (e) => {
    document.getElementById('val-rz').textContent = `${parseFloat(e.target.value).toFixed(1)} слоёв`;
  });
  document.getElementById('input-perturb').addEventListener('input', (e) => {
    document.getElementById('val-perturb').textContent = `${e.target.value}%`;
  });
  document.getElementById('input-corr').addEventListener('input', (e) => {
    document.getElementById('val-corr').textContent = parseFloat(e.target.value).toFixed(2);
  });
  document.getElementById('input-aniso').addEventListener('input', (e) => {
    document.getElementById('val-aniso').textContent = parseFloat(e.target.value).toFixed(2);
  });

  document.getElementById('preset-selector').addEventListener('change', (e) => {
    const val = e.target.value;
    if (val === 'layered') {
      document.getElementById('input-rx').value = 6.5;
      document.getElementById('input-rz').value = 1.5;
      document.getElementById('input-perturb').value = 25;
      document.getElementById('input-aniso').value = 0.08;
    } else if (val === 'channel') {
      document.getElementById('input-rx').value = 7.0;
      document.getElementById('input-rz').value = 2.0;
      document.getElementById('input-perturb').value = 35;
      document.getElementById('input-aniso').value = 0.20;
    } else if (val === 'uniform') {
      document.getElementById('input-rx').value = 5.0;
      document.getElementById('input-rz').value = 3.0;
      document.getElementById('input-perturb').value = 15;
      document.getElementById('input-aniso').value = 0.35;
    } else {
      document.getElementById('input-rx').value = 4.0;
      document.getElementById('input-rz').value = 2.5;
      document.getElementById('input-perturb').value = 25;
      document.getElementById('input-aniso').value = 0.25;
    }
    document.getElementById('val-rx').textContent = `${parseFloat(document.getElementById('input-rx').value).toFixed(1)} яч.`;
    document.getElementById('val-perturb').textContent = `${document.getElementById('input-perturb').value}%`;
    document.getElementById('val-aniso').textContent = parseFloat(document.getElementById('input-aniso').value).toFixed(2);
    updateGridCalculation();
  });

  ['upscale-fx', 'upscale-fy', 'upscale-fz', 'upscale-method'].forEach((id) => {
    const el = document.getElementById(id);
    if (el) {
      el.addEventListener('change', () => {
        const exportBtn = document.getElementById('btn-export-upscaled-zip');
        if (exportBtn) {
          exportBtn.disabled = true;
          exportBtn.classList.add('opacity-50');
        }
      });
    }
  });

  document.querySelectorAll('.tab-btn').forEach((btn) => {
    btn.addEventListener('click', () => switchTab(btn.dataset.tab));
    btn.addEventListener('keydown', (e) => {
      if (e.key !== 'ArrowLeft' && e.key !== 'ArrowRight') return;
      const tabs = Array.from(document.querySelectorAll('.tab-btn'));
      const curIdx = tabs.indexOf(btn);
      if (curIdx < 0) return;
      const nextIdx = e.key === 'ArrowRight' ? (curIdx + 1) % tabs.length : (curIdx - 1 + tabs.length) % tabs.length;
      tabs[nextIdx].focus();
      switchTab(tabs[nextIdx].dataset.tab);
    });
  });

  document.getElementById('ensemble-selector').addEventListener('change', (e) => {
    if (e.target.value) selectEnsemble(e.target.value);
  });
  document.getElementById('active-model-select').addEventListener('change', (e) => {
    abortTabRequests();
    state.activeModel = e.target.value;
    resetUpscaleState();
    resetFileViewerState();
    refreshActiveTabView();
  });
  document.getElementById('active-property').addEventListener('change', (e) => {
    state.activeProperty = e.target.value;
    if (state.activeTab === 'tab-reservoir' || state.activeTab === 'tab-3d') {
      refreshActiveTabView();
    }
  });
  document.getElementById('btn-layer-prev').addEventListener('click', () => {
    if (state.layerK > 1) {
      state.layerK--;
      updateLayerLabel();
      if (state.activeTab === 'tab-reservoir') renderReservoirViews();
      else if (state.activeTab === 'tab-3d') render3DMesh();
    }
  });
  document.getElementById('btn-layer-next').addEventListener('click', () => {
    if (state.layerK < state.maxLayers) {
      state.layerK++;
      updateLayerLabel();
      if (state.activeTab === 'tab-reservoir') renderReservoirViews();
      else if (state.activeTab === 'tab-3d') render3DMesh();
    }
  });

  document.getElementById('btn-generate').addEventListener('click', startBatchGeneration);
  document.getElementById('btn-download-ensemble').addEventListener('click', () => {
    if (!state.activeEnsemble) return;
    const qs = new URLSearchParams({ ensemble_id: state.activeEnsemble });
    downloadFromApi(`api/export-zip?${qs.toString()}`);
  });
  document.getElementById('btn-download-model').addEventListener('click', () => {
    if (!state.activeEnsemble || !state.activeModel) return;
    const qs = new URLSearchParams({
      ensemble_id: state.activeEnsemble,
      model_id: state.activeModel,
    });
    downloadFromApi(`api/export-zip?${qs.toString()}`);
  });

  document.getElementById('btn-copy-code').addEventListener('click', async () => {
    if (!state.activeFileRelPath) return;
    const code = document.getElementById('code-content').textContent;
    const btn = document.getElementById('btn-copy-code');
    let copied = false;
    if (navigator.clipboard && navigator.clipboard.writeText) {
      try {
        await navigator.clipboard.writeText(code);
        copied = true;
      } catch (_) {
        copied = false;
      }
    }
    if (!copied) {
      const ta = document.createElement('textarea');
      ta.value = code;
      ta.style.position = 'fixed';
      ta.style.opacity = '0';
      document.body.appendChild(ta);
      ta.select();
      try {
        copied = document.execCommand('copy');
      } catch (_) {
        copied = false;
      }
      document.body.removeChild(ta);
    }
    btn.textContent = copied ? 'Скопировано' : 'Не удалось';
    setTimeout(() => { btn.textContent = 'Копировать'; }, 1400);
  });

  document.getElementById('btn-download-single-file').addEventListener('click', () => {
    if (!state.activeEnsemble || !state.activeModel || !state.activeFileRelPath) return;
    const qs = new URLSearchParams({
      ensemble_id: state.activeEnsemble,
      model_id: state.activeModel,
      rel_path: state.activeFileRelPath,
    });
    downloadFromApi(`api/download-single-file?${qs.toString()}`);
  });
}

function downloadFromApi(pathWithQuery) {
  const link = document.createElement('a');
  link.href = apiUrl(pathWithQuery);
  link.style.display = 'none';
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
}

function resetFileViewerState() {
  state.activeFileRelPath = null;
  document.getElementById('active-filename').textContent = '-';
  document.getElementById('active-filesize').textContent = '0 KB';
  document.getElementById('active-file-trunc').classList.add('hidden');
  const gutter = document.getElementById('code-gutter');
  gutter.textContent = '';
  gutter.classList.add('hidden');
  document.getElementById('code-content').textContent = 'Выберите файл слева для предпросмотра';
}

function setGenerationMode(mode) {
  state.mode = mode;
  document.getElementById('btn-mode-builder').classList.toggle('active', mode === 'builder');
  document.getElementById('btn-mode-deck').classList.toggle('active', mode === 'deck');
  document.getElementById('panel-builder-settings').classList.toggle('hidden', mode !== 'builder');
  document.getElementById('panel-deck-settings').classList.toggle('hidden', mode !== 'deck');
  document.getElementById('sidebar-mode-badge').textContent = mode === 'builder' ? 'Конструктор' : 'Готовая модель';
  updateGridCalculation();
}

function updateDeckSourceUI() {
  const checked = document.querySelector('input[name="deck_source"]:checked');
  const src = checked ? checked.value : 'ex1';
  state.deckSource = src;
  document.getElementById('deck-upload-box').classList.toggle('hidden', src !== 'upload');
  const noteEl = document.getElementById('deck-source-note');
  if (noteEl) {
    if (src === 'spe9') {
      noteEl.textContent = 'OPM Data SPE9 (24×25×15): единицы FIELD→METRIC, 26 скв.; расчёт в браузере — двухфазный IMPES (нефть–вода).';
    } else if (src === 'spe10_model1') {
      noteEl.textContent = 'OPM Data SPE10 Model 1 (100×1×20): 2D-разрез для апскейлинга, FIELD→METRIC, 2 скважины.';
    } else if (src === 'upload') {
      noteEl.textContent = 'Загрузка архива Eclipse/tNavigator (.DATA + .INC/.GRDECL, FIELD и METRIC, EQUALS/COPY/MULTIPLY).';
    } else {
      noteEl.textContent = 'Базовая учебная модель EX1 (15×15×6, METRIC, 12 скважин).';
    }
  }
  updateGridCalculation();
}

function getBuilderGridValues() {
  const areaVal = document.getElementById('builder-area').value;
  const [domX, domY] = areaVal.split('x').map(Number);
  const domZ = parseFloat(document.getElementById('builder-thickness').value);
  const dxy = parseFloat(document.getElementById('builder-dxy').value);
  const dzMode = document.getElementById('builder-dz').value;

  const nx = Math.max(4, Math.round(domX / dxy));
  const ny = Math.max(4, Math.round(domY / dxy));
  const nz = dzMode === 'single' ? 1 : Math.max(1, Math.round(domZ / parseFloat(dzMode)));
  return {
    domain_x_m: domX,
    domain_y_m: domY,
    domain_z_m: domZ,
    dxy_m: dxy,
    dz_mode: dzMode,
    nx,
    ny,
    nz,
    totalCells: nx * ny * nz,
  };
}

function updateGridCalculation() {
  const rzInput = document.getElementById('input-rz');
  const rzLabel = document.getElementById('val-rz');
  const genBtn = document.getElementById('btn-generate');
  const badge = document.getElementById('grid-calc-badge');

  if (state.mode === 'builder') {
    const g = getBuilderGridValues();
    const isSingle = g.nz === 1;
    rzInput.disabled = isSingle;
    rzLabel.textContent = isSingle ? 'Однопластовая (Nz=1)' : `${parseFloat(rzInput.value).toFixed(1)} слоёв`;

    const overLimit = g.totalCells > state.maxWebCells;
    badge.textContent = overLimit
      ? `Сетка ${g.nx}×${g.ny}×${g.nz} = ${g.totalCells.toLocaleString('ru-RU')} ячеек (превышен лимит ${state.maxWebCells.toLocaleString('ru-RU')}! Увеличьте шаг)`
      : `Сетка: ${g.nx} × ${g.ny} × ${g.nz} = ${g.totalCells.toLocaleString('ru-RU')} ячеек`;
    badge.style.color = overLimit ? '#dc2626' : 'var(--text-secondary)';
    badge.style.borderColor = overLimit ? '#dc2626' : 'var(--badge-border)';
    if (!state.isGenerating) {
      genBtn.disabled = overLimit;
      genBtn.style.opacity = overLimit ? '0.5' : '1';
    }
  } else {
    const isUpload = state.deckSource === 'upload';
    const isSingleUpload =
      isUpload &&
      state.uploadedDeck &&
      Array.isArray(state.uploadedDeck.dimens) &&
      state.uploadedDeck.dimens[2] === 1;
    const blockedByUpscale = Boolean(isUpload && state.uploadedDeck && state.uploadedDeck.requires_upscaling);
    rzInput.disabled = Boolean(isSingleUpload);
    rzLabel.textContent = isSingleUpload ? 'Однопластовая (Nz=1)' : `${parseFloat(rzInput.value).toFixed(1)} слоёв`;
    if (!state.isGenerating) {
      genBtn.disabled = blockedByUpscale;
      genBtn.style.opacity = blockedByUpscale ? '0.5' : '1';
    }
  }
}

async function handleZipUpload(event) {
  const file = event.target.files?.[0];
  if (!file) return;
  if (controllers.uploadUpscale) controllers.uploadUpscale.abort();
  const statusEl = document.getElementById('upload-status-card');
  const upBox = document.getElementById('upload-upscale-box');
  const pickBtn = document.getElementById('btn-pick-zip');
  pickBtn.disabled = true;
  if (upBox) upBox.classList.add('hidden');
  statusEl.textContent = `Загрузка и разбор ${file.name}...`;
  statusEl.style.color = 'var(--text-secondary)';

  const signal = nextSignal('zipUpload');
  const form = new FormData();
  form.append('file', file);
  try {
    const res = await fetch(apiUrl('api/upload-model'), { method: 'POST', body: form, signal });
    let payload = null;
    try {
      payload = await res.json();
    } catch (_) {
      payload = null;
    }
    if (!res.ok) {
      const msg = payload && payload.detail !== undefined
        ? formatErrorDetail(payload.detail, `HTTP ${res.status}`)
        : `HTTP ${res.status}`;
      throw new Error(msg);
    }
    state.uploadedDeck = payload;
    const d = payload.dimens;
    const unitTag = payload.units ? ` · ${payload.units}` : '';
    const gasTag = payload.has_gas ? ' (3-фазн., прокси 2-фазн.)' : '';
    if (payload.requires_upscaling) {
      const sf = payload.suggested_factors || [2, 2, 2];
      const sd = payload.suggested_dimens || d;
      const total = d[0] * d[1] * d[2];
      statusEl.textContent =
        `${payload.filename}: ${d[0]}×${d[1]}×${d[2]} (${total.toLocaleString('ru-RU')} яч.)${unitTag}${gasTag}. Превышен лимит ${state.maxWebCells.toLocaleString('ru-RU')} — выполните апскейлинг ниже (реком. ${sf[0]}×${sf[1]}×${sf[2]} → ${sd[0]}×${sd[1]}×${sd[2]}).`;
      statusEl.style.color = '#d97706';
      if (upBox) {
        document.getElementById('upload-up-fx').value = sf[0];
        document.getElementById('upload-up-fy').value = sf[1];
        document.getElementById('upload-up-fz').value = sf[2];
        upBox.classList.remove('hidden');
      }
    } else {
      statusEl.textContent =
        `Готово: ${payload.filename} | Сетка ${d[0]}×${d[1]}×${d[2]}${unitTag}${gasTag} | Скв.: ${payload.n_wells} | μ=${payload.fluid.oil_viscosity} сП`;
      statusEl.style.color = '#059669';
    }
    updateGridCalculation();
  } catch (err) {
    if (err.name !== 'AbortError') {
      state.uploadedDeck = null;
      if (upBox) upBox.classList.add('hidden');
      statusEl.textContent = `Ошибка загрузки: ${err.message}`;
      statusEl.style.color = '#dc2626';
      updateGridCalculation();
    }
  } finally {
    pickBtn.disabled = false;
    event.target.value = '';
  }
}

async function handleUploadUpscale() {
  if (!state.uploadedDeck || !state.uploadedDeck.upload_id) return;
  const reqUploadId = state.uploadedDeck.upload_id;
  const statusEl = document.getElementById('upload-status-card');
  const upBox = document.getElementById('upload-upscale-box');
  const btn = document.getElementById('btn-apply-upload-upscale');
  const pickBtn = document.getElementById('btn-pick-zip');

  const fxInput = document.getElementById('upload-up-fx');
  const fyInput = document.getElementById('upload-up-fy');
  const fzInput = document.getElementById('upload-up-fz');
  const fx = Math.max(1, Math.min(8, parseInt(fxInput.value, 10) || 1));
  const fy = Math.max(1, Math.min(8, parseInt(fyInput.value, 10) || 1));
  const fz = Math.max(1, Math.min(8, parseInt(fzInput.value, 10) || 1));
  fxInput.value = fx;
  fyInput.value = fy;
  fzInput.value = fz;
  const method = document.getElementById('upload-up-method').value;

  const signal = nextSignal('uploadUpscale');
  btn.disabled = true;
  if (pickBtn) pickBtn.disabled = true;
  btn.textContent = 'Укрупнение...';
  statusEl.textContent = `Выполняется апскейлинг (${fx}×${fy}×${fz})...`;
  statusEl.style.color = 'var(--text-secondary)';

  try {
    const payload = await fetchJson('api/upscale-upload', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        upload_id: reqUploadId,
        fx,
        fy,
        fz,
        method,
      }),
      signal,
    });
    if (signal.aborted || !state.uploadedDeck || state.uploadedDeck.upload_id !== reqUploadId) return;
    state.uploadedDeck = payload;
    const d = payload.dimens;
    const info = payload.upscaled_from || {};
    const fd = info.fine_dimens || d;
    const pvErr = info.metrics ? info.metrics.pv_rel_error_pct : 0;
    statusEl.textContent =
      `Готово: ${fd[0]}×${fd[1]}×${fd[2]} → ${d[0]}×${d[1]}×${d[2]} (ΔVp=${pvErr.toFixed(3)}%, скв. ${payload.n_wells}). Можно генерировать ансамбль.`;
    statusEl.style.color = '#059669';
    if (upBox) upBox.classList.add('hidden');
    updateGridCalculation();
  } catch (err) {
    if (err.name !== 'AbortError') {
      statusEl.textContent = `Ошибка апскейлинга: ${err.message}`;
      statusEl.style.color = '#dc2626';
    }
  } finally {
    if (controllers.uploadUpscale?.signal === signal) {
      btn.disabled = false;
      btn.textContent = 'Укрупнить модель';
      if (pickBtn) pickBtn.disabled = false;
    }
  }
}

// ==========================================
// Contextual Selectors & Tabs
// ==========================================

function updateContextualToolbar() {
  const showSpatial = state.activeTab === 'tab-3d' || state.activeTab === 'tab-reservoir';
  document.getElementById('control-group-property').classList.toggle('hidden', !showSpatial);
  document.getElementById('control-group-layer').classList.toggle('hidden', !showSpatial);
}

function switchTab(tabId) {
  state.activeTab = tabId;
  abortTabRequests();
  document.querySelectorAll('.tab-btn').forEach((b) => {
    const active = b.dataset.tab === tabId;
    b.classList.toggle('active', active);
    b.setAttribute('aria-selected', active ? 'true' : 'false');
  });
  document.querySelectorAll('.tab-content').forEach((pane) => {
    pane.classList.toggle('hidden', pane.id !== tabId);
  });
  updateContextualToolbar();
  refreshActiveTabView();
}

function updateLayerLabel() {
  const suffix = state.maxLayers === 1 ? ' (1 слой)' : '';
  document.getElementById('active-layer-text').textContent = `${state.layerK} / ${state.maxLayers}${suffix}`;
  document.getElementById('btn-layer-prev').disabled = state.layerK <= 1;
  document.getElementById('btn-layer-next').disabled = state.layerK >= state.maxLayers;
}

function isWorkspaceVisible() {
  const ws = document.getElementById('workspace-view');
  return Boolean(ws && !ws.classList.contains('hidden'));
}

function refreshActiveTabView(opts = {}) {
  const { themeOnly = false } = opts;
  if (!state.activeEnsemble || !isWorkspaceVisible()) return;
  if (state.activeTab === 'tab-3d') {
    render3DMesh();
  } else if (state.activeTab === 'tab-reservoir') {
    renderReservoirViews();
  } else if (state.activeTab === 'tab-qc') {
    renderQcDiagnostic();
  } else if (state.activeTab === 'tab-flow') {
    renderFlowCurves();
  } else if (state.activeTab === 'tab-upscale') {
    if (
      state.upscaleResult &&
      state.upscaleResult.ensemble_id === state.activeEnsemble &&
      state.upscaleResult.model_id === state.activeModel
    ) {
      renderUpscaleResult(state.upscaleResult);
    } else if (!themeOnly) {
      runModelUpscaling();
    }
  } else if (state.activeTab === 'tab-files') {
    if (!themeOnly) loadFileList();
  }
}

// ==========================================
// API Data Loading
// ==========================================

async function loadSystemInfo() {
  try {
    const data = await fetchJson('api/system');
    state.systemInfo = data;
    if (data.max_web_cells) state.maxWebCells = data.max_web_cells;
    updateGridCalculation();
  } catch (err) {
    console.warn('Failed loading system info', err);
  }
}

function resetUpscaleState() {
  state.upscaleResult = null;
  const exportBtn = document.getElementById('btn-export-upscaled-zip');
  if (exportBtn) {
    exportBtn.disabled = true;
    exportBtn.classList.add('opacity-50');
  }
  ['upscale-kpi-grid', 'upscale-kpi-ratio', 'upscale-kpi-pv', 'upscale-kpi-time', 'upscale-kpi-mean', 'upscale-kpi-mape'].forEach((id) => {
    const el = document.getElementById(id);
    if (el) el.textContent = '-';
  });
}

function clearWorkspaceForEmptyEnsembles() {
  state.activeEnsemble = null;
  state.activeEnsembleMeta = null;
  state.activeModel = '';
  document.getElementById('header-grid-badge').textContent = 'Сетка: -';
  const modSel = document.getElementById('active-model-select');
  modSel.innerHTML = '';
  resetFileViewerState();
  resetUpscaleState();
  ['plot-base-3d', 'plot-synth-3d', 'plot-base-2d', 'plot-synth-2d', 'plot-variograms', 'plot-crossplot', 'plot-flow-fopr', 'plot-flow-fwct', 'plot-upscale-fine', 'plot-upscale-coarse', 'plot-upscale-fopr', 'plot-upscale-fwct'].forEach(safePurge);
  ['btn-download-model', 'btn-download-ensemble', 'btn-run-upscale', 'btn-copy-code', 'btn-download-single-file'].forEach((id) => {
    const b = document.getElementById(id);
    if (b) {
      b.disabled = true;
      b.classList.add('opacity-50');
    }
  });
}

async function loadEnsembles() {
  try {
    const ensembles = await fetchJson('api/ensembles');
    state.ensembles = ensembles;

    const sel = document.getElementById('ensemble-selector');
    sel.innerHTML = '';

    if (ensembles.length === 0) {
      const opt = document.createElement('option');
      opt.value = '';
      opt.textContent = 'Нет ансамблей — нажмите «Сгенерировать»';
      sel.appendChild(opt);
      clearWorkspaceForEmptyEnsembles();
      return;
    }

    ensembles.forEach((ens) => {
      const opt = document.createElement('option');
      opt.value = ens.ensemble_id;
      const dt = ens.created_at ? ens.created_at.substring(5, 16).replace('T', ' ') : '';
      const dims = ens.dimens ? `${ens.dimens[0]}×${ens.dimens[1]}×${ens.dimens[2]}` : '';
      opt.textContent = `${ens.ensemble_id} (${ens.n_models} мод., ${dims}, ${dt})`;
      sel.appendChild(opt);
    });

    const target = state.activeEnsemble && ensembles.some((e) => e.ensemble_id === state.activeEnsemble)
      ? state.activeEnsemble
      : ensembles[0].ensemble_id;
    sel.value = target;
    await selectEnsemble(target);
  } catch (err) {
    console.error('Failed loading ensembles', err);
  }
}

async function selectEnsemble(ensembleId) {
  abortTabRequests();
  const signal = nextSignal('ensembleDetails');
  const prevEnsemble = state.activeEnsemble;
  try {
    const details = await fetchJson(`api/ensemble-details?${new URLSearchParams({ ensemble_id: ensembleId })}`, { signal });
    state.activeEnsemble = ensembleId;
    state.activeEnsembleMeta = details;
    resetFileViewerState();
    resetUpscaleState();

    ['btn-download-model', 'btn-download-ensemble', 'btn-run-upscale', 'btn-copy-code', 'btn-download-single-file'].forEach((id) => {
      const b = document.getElementById(id);
      if (b) {
        b.disabled = false;
        b.classList.remove('opacity-50');
      }
    });

    const dims = details.dimens || [15, 15, 6];
    state.maxLayers = Math.max(1, parseInt(dims[2], 10) || 1);
    if (state.layerK > state.maxLayers) state.layerK = 1;
    updateLayerLabel();
    const upLayerInput = document.getElementById('upscale-layer');
    if (upLayerInput) {
      upLayerInput.max = state.maxLayers;
      if (parseInt(upLayerInput.value, 10) > state.maxLayers) upLayerInput.value = 1;
    }
    const isXzSection = parseInt(dims[1], 10) === 1 && parseInt(dims[2], 10) > 1;
    const fySel = document.getElementById('upscale-fy');
    const fzSel = document.getElementById('upscale-fz');
    if (isXzSection && fySel && fzSel) {
      fySel.value = '1';
      if (fzSel.value === '1') fzSel.value = '2';
    }

    const dom = details.domain_m;
    const domStr = dom ? ` | ${Math.round(dom.x)}×${Math.round(dom.y)}×${dom.z} м` : '';
    document.getElementById('header-grid-badge').textContent = `Сетка: ${dims[0]}×${dims[1]}×${dims[2]}${domStr}`;

    const modSel = document.getElementById('active-model-select');
    modSel.innerHTML = '';
    const models = details.models || [];
    models.forEach((m) => {
      const opt = document.createElement('option');
      opt.value = m.model_id;
      const qcStatus = m.qc ? m.qc.status : '';
      opt.textContent = qcStatus ? `${m.model_id} [${qcStatus}]` : m.model_id;
      modSel.appendChild(opt);
    });

    if (models.length > 0) {
      state.activeModel = models[0].model_id;
      modSel.value = state.activeModel;
    }

    refreshActiveTabView();
  } catch (err) {
    if (err.name !== 'AbortError') {
      console.error('Error loading ensemble details', err);
      const sel = document.getElementById('ensemble-selector');
      if (prevEnsemble && sel) sel.value = prevEnsemble;
      showPlotError(['plot-synth-3d', 'plot-synth-2d'], err.message);
    }
  }
}

// ==========================================
// 3D Visualization (Tab 1)
// ==========================================

function isEx1BaselineMode() {
  const m = state.activeEnsembleMeta;
  return Boolean(m && (m.is_ex1_baseline || (m.mode === 'deck' && m.source_label === 'HEAD_OF_MODEL_1.DATA')));
}

async function render3DMesh() {
  const ensId = state.activeEnsemble;
  const modId = state.activeModel;
  if (!ensId || !modId) return;

  const prop = state.activeProperty;
  const themeColors = getPlotlyColors();
  const signal = nextSignal('mesh3d');
  const showBase = isEx1BaselineMode();

  const wrapper = document.getElementById('grid-3d-wrapper');
  const baseCard = document.getElementById('card-base-3d');
  baseCard.classList.toggle('hidden', !showBase);
  wrapper.classList.toggle('lg:grid-cols-2', showBase);
  wrapper.classList.toggle('lg:grid-cols-1', !showBase);
  if (!showBase) safePurge('plot-base-3d');

  const reqs = [
    fetchJson(`api/model-3d?${new URLSearchParams({ ensemble_id: ensId, model_id: modId, property_name: prop })}`, { signal }),
  ];
  if (showBase) {
    reqs.push(fetchJson(`api/base-3d?${new URLSearchParams({ property_name: prop })}`, { signal }));
  }

  try {
    const [synthData, baseData] = await Promise.all(reqs);

    if (showBase && baseData) {
      document.getElementById('base-3d-stats').textContent = `${baseData.nx}×${baseData.ny}×${baseData.nz} | ${prop}`;
      Plotly.newPlot('plot-base-3d', [
        {
          type: 'scatter3d',
          mode: 'markers',
          x: baseData.x,
          y: baseData.y,
          z: baseData.z,
          marker: {
            size: 5,
            color: baseData.values,
            colorscale: themeColors.colorscale,
            opacity: 0.88,
            colorbar: {
              title: { text: prop, font: { color: themeColors.muted, size: 11 } },
              thickness: 12,
              len: 0.72,
              tickfont: { color: themeColors.muted, size: 10 },
            },
          },
          hovertemplate: 'X:%{x} Y:%{y} Z:%{z}<br>Значение: %{marker.color:.3f}<extra></extra>',
        },
      ], {
        paper_bgcolor: themeColors.paper,
        font: { family: themeColors.fontFamily, color: themeColors.text },
        margin: { t: 10, b: 10, l: 10, r: 10 },
        scene: {
          aspectmode: 'manual',
          aspectratio: { x: 1.2, y: 1.2, z: 0.6 },
          xaxis: { title: { text: 'I (X)', font: { color: themeColors.muted, size: 10 } }, gridcolor: themeColors.grid, tickfont: { color: themeColors.muted, size: 9 } },
          yaxis: { title: { text: 'J (Y)', font: { color: themeColors.muted, size: 10 } }, gridcolor: themeColors.grid, tickfont: { color: themeColors.muted, size: 9 } },
          zaxis: { title: { text: 'K (Слой)', font: { color: themeColors.muted, size: 10 } }, autorange: 'reversed', gridcolor: themeColors.grid, tickfont: { color: themeColors.muted, size: 9 } },
        },
      }, { responsive: true, displayModeBar: false });
    }

    const dx = synthData.dx || 50;
    const dy = synthData.dy || 50;
    const dz = synthData.dz || 5;
    const [minVal, maxVal] = safeMinMax(synthData.values);
    const wells = synthData.wells || [];
    const activeK0 = Math.min(Math.max(0, state.layerK - 1), Math.max(0, synthData.nz - 1));

    const layerSuffix = synthData.nz > 1 ? ` | Слой ${activeK0 + 1}/${synthData.nz}` : '';
    document.getElementById('mesh3d-stats-label').textContent =
      `${modId} | ${synthData.nx}×${synthData.ny}×${synthData.nz}${layerSuffix} | min: ${minVal.toFixed(3)} | max: ${maxVal.toFixed(3)}`;

    const traces = [
      {
        type: 'scatter3d',
        mode: 'markers',
        name: prop,
        x: synthData.x.map((xi) => (xi + 0.5) * dx),
        y: synthData.y.map((yi) => (yi + 0.5) * dy),
        z: synthData.z.map((zi) => (zi + 0.5) * dz),
        marker: {
          size: synthData.nz === 1 ? 6 : synthData.z.map((zi) => (zi === activeK0 ? 6 : 3.5)),
          color: synthData.values,
          cmin: minVal,
          cmax: maxVal > minVal ? maxVal : minVal + 1e-6,
          colorscale: themeColors.colorscale,
          opacity: synthData.nz === 1 ? 0.9 : 0.82,
          colorbar: {
            title: { text: prop, font: { color: themeColors.muted, size: 11 } },
            thickness: 12,
            len: 0.72,
            tickfont: { color: themeColors.muted, size: 10 },
          },
        },
        hovertemplate: 'X:%{x:.0f}м Y:%{y:.0f}м Z:%{z:.1f}м<br>Значение: %{marker.color:.3f}<extra></extra>',
      },
    ];

    if (wells.length > 0) {
      const inj = wells.filter((w) => w.type === 'INJ');
      const prod = wells.filter((w) => w.type !== 'INJ');
      if (inj.length > 0) {
        traces.push({
          type: 'scatter3d',
          mode: 'markers+text',
          name: 'Нагнетательные',
          x: inj.map((w) => (w.i + 0.5) * dx),
          y: inj.map((w) => (w.j + 0.5) * dy),
          z: inj.map(() => 0),
          text: inj.map((w) => w.name),
          textposition: 'top center',
          textfont: { size: 10, color: '#2563eb' },
          marker: { size: 7, symbol: 'diamond', color: '#2563eb' },
        });
      }
      if (prod.length > 0) {
        traces.push({
          type: 'scatter3d',
          mode: 'markers+text',
          name: 'Добывающие',
          x: prod.map((w) => (w.i + 0.5) * dx),
          y: prod.map((w) => (w.j + 0.5) * dy),
          z: prod.map(() => 0),
          text: prod.map((w) => w.name),
          textposition: 'top center',
          textfont: { size: 10, color: '#dc2626' },
          marker: { size: 7, symbol: 'circle', color: '#dc2626' },
        });
      }
    }

    const zAspect = synthData.nz === 1 ? 0.28 : 0.6;
    const yAspect = synthData.ny === 1 ? 0.18 : 1.25;
    Plotly.newPlot('plot-synth-3d', traces, {
      paper_bgcolor: themeColors.paper,
      font: { family: themeColors.fontFamily, color: themeColors.text },
      margin: { t: 10, b: 10, l: 10, r: 10 },
      legend: { x: 0.01, y: 0.99, font: { family: themeColors.fontFamily, color: themeColors.text, size: 10 } },
      scene: {
        aspectmode: 'manual',
        aspectratio: { x: 1.25, y: yAspect, z: zAspect },
        xaxis: { title: { text: 'X (м)', font: { color: themeColors.muted, size: 10 } }, gridcolor: themeColors.grid, tickfont: { color: themeColors.muted, size: 9 } },
        yaxis: { title: { text: 'Y (м)', font: { color: themeColors.muted, size: 10 } }, gridcolor: themeColors.grid, tickfont: { color: themeColors.muted, size: 9 } },
        zaxis: { title: { text: 'Глубина (м)', font: { color: themeColors.muted, size: 10 } }, autorange: 'reversed', gridcolor: themeColors.grid, tickfont: { color: themeColors.muted, size: 9 } },
      },
    }, { responsive: true, displayModeBar: false });
  } catch (err) {
    if (err.name !== 'AbortError') {
      console.error('Failed rendering 3D mesh', err);
      document.getElementById('mesh3d-stats-label').textContent = `Ошибка: ${err.message}`;
      showPlotError(['plot-synth-3d'], err.message);
    }
  }
}

// ==========================================
// 2D Slices Visualization (Tab 2)
// ==========================================

async function renderReservoirViews() {
  const ensId = state.activeEnsemble;
  const modId = state.activeModel;
  if (!ensId || !modId) return;

  const prop = state.activeProperty;
  const k = state.layerK;
  const themeColors = getPlotlyColors();
  const signal = nextSignal('slices2d');
  const showBase = isEx1BaselineMode();

  const wrapper = document.getElementById('grid-2d-wrapper');
  document.getElementById('card-base-2d').classList.toggle('hidden', !showBase);
  wrapper.classList.toggle('lg:grid-cols-2', showBase);
  wrapper.classList.toggle('lg:grid-cols-1', !showBase);
  if (!showBase) safePurge('plot-base-2d');

  const reqs = [
    fetchJson(`api/model-slice?${new URLSearchParams({ ensemble_id: ensId, model_id: modId, property_name: prop, layer_k: String(k) })}`, { signal }),
  ];
  if (showBase) {
    reqs.push(fetchJson(`api/base-slice?${new URLSearchParams({ property_name: prop, layer_k: String(k) })}`, { signal }));
  }

  try {
    const [synthData, baseData] = await Promise.all(reqs);

    if (showBase && baseData) {
      document.getElementById('base-stats-label').textContent =
        `min: ${baseData.min.toFixed(3)} | max: ${baseData.max.toFixed(3)}`;
      Plotly.newPlot('plot-base-2d', [
        {
          z: baseData.data,
          type: 'heatmap',
          colorscale: themeColors.colorscale,
          zmin: baseData.min,
          zmax: baseData.max,
          colorbar: { thickness: 12, len: 0.85, tickfont: { color: themeColors.muted, size: 10 } },
        },
      ], {
        paper_bgcolor: themeColors.paper,
        plot_bgcolor: themeColors.plot,
        font: { family: themeColors.fontFamily, color: themeColors.text },
        margin: { t: 22, b: 40, l: 46, r: 12 },
        xaxis: { title: 'X (I)', gridcolor: themeColors.grid, tickfont: { color: themeColors.muted, size: 10 }, titlefont: { color: themeColors.muted, size: 10 } },
        yaxis: { title: 'Y (J)', gridcolor: themeColors.grid, tickfont: { color: themeColors.muted, size: 10 }, titlefont: { color: themeColors.muted, size: 10 }, scaleanchor: 'x' },
      }, { responsive: true, displayModeBar: false });
    }

    const dx = (synthData.cell_size_m && synthData.cell_size_m.dx) || 50;
    const dy = (synthData.cell_size_m && synthData.cell_size_m.dy) || 50;
    const dz = (synthData.cell_size_m && synthData.cell_size_m.dz) || 5;
    const isXz = synthData.plane === 'xz';
    const xMeters = Array.from({ length: synthData.nx }, (_, i) => (i + 0.5) * dx);
    const yVals = isXz
      ? Array.from({ length: synthData.nz }, (_, kIdx) => kIdx + 1)
      : Array.from({ length: synthData.ny }, (_, j) => (j + 0.5) * dy);

    document.getElementById('synth-stats-label').textContent = isXz
      ? `Разрез X–Z (J=1, слои 1..${synthData.nz}) | min: ${synthData.min.toFixed(3)} | max: ${synthData.max.toFixed(3)}`
      : `Слой ${synthData.layer_k}/${synthData.nz} | min: ${synthData.min.toFixed(3)} | max: ${synthData.max.toFixed(3)}`;

    const traces = [
      {
        x: xMeters,
        y: yVals,
        z: synthData.data,
        type: 'heatmap',
        colorscale: themeColors.colorscale,
        zmin: synthData.min,
        zmax: synthData.max > synthData.min ? synthData.max : synthData.min + 1e-6,
        colorbar: { thickness: 12, len: 0.85, tickfont: { color: themeColors.muted, size: 10 } },
        hovertemplate: isXz
          ? 'X:%{x:.0f}м Слой K:%{y}<br>Значение: %{z:.4f}<extra></extra>'
          : 'X:%{x:.0f}м Y:%{y:.0f}м<br>Значение: %{z:.4f}<extra></extra>',
      },
    ];

    const wells = synthData.wells || [];
    const wellAnnotations = [];
    const wellY = (w) => (isXz ? ((w.k1 + w.k2) * 0.5 + 1) : ((w.j + 0.5) * dy));
    const inj = wells.filter((w) => w.type === 'INJ');
    const prod = wells.filter((w) => w.type !== 'INJ');
    if (inj.length > 0) {
      traces.push({
        type: 'scatter',
        mode: 'markers',
        name: 'Нагнетательные',
        x: inj.map((w) => (w.i + 0.5) * dx),
        y: inj.map(wellY),
        text: inj.map((w) => escapePlotlyHtml(w.name)),
        hovertemplate: isXz ? 'Нагнетательная %{text}<br>X:%{x:.0f}м K:%{y:.1f}<extra></extra>' : 'Нагнетательная %{text}<br>X:%{x:.0f}м Y:%{y:.0f}м<extra></extra>',
        marker: { size: 10, symbol: 'triangle-up', color: '#2563eb', line: { color: '#ffffff', width: 1.5 } },
      });
    }
    if (prod.length > 0) {
      traces.push({
        type: 'scatter',
        mode: 'markers',
        name: 'Добывающие',
        x: prod.map((w) => (w.i + 0.5) * dx),
        y: prod.map(wellY),
        text: prod.map((w) => escapePlotlyHtml(w.name)),
        hovertemplate: isXz ? 'Добывающая %{text}<br>X:%{x:.0f}м K:%{y:.1f}<extra></extra>' : 'Добывающая %{text}<br>X:%{x:.0f}м Y:%{y:.0f}м<extra></extra>',
        marker: { size: 10, symbol: 'circle', color: '#dc2626', line: { color: '#ffffff', width: 1.5 } },
      });
    }

    wells.forEach((w) => {
      wellAnnotations.push({
        x: (w.i + 0.5) * dx,
        y: wellY(w),
        yshift: 14,
        text: escapePlotlyHtml(w.name),
        showarrow: false,
        font: { family: themeColors.fontFamily, size: 10, color: '#ffffff' },
        bgcolor: w.type === 'INJ' ? 'rgba(37, 99, 235, 0.86)' : 'rgba(220, 38, 38, 0.86)',
        borderpad: 2,
      });
    });

    const yAxisCfg = isXz
      ? { title: `Слой K (dz≈${dz.toFixed(1)} м)`, autorange: 'reversed', gridcolor: themeColors.grid, tickfont: { color: themeColors.muted, size: 10 }, titlefont: { color: themeColors.muted, size: 10 } }
      : { title: 'Y (м)', gridcolor: themeColors.grid, tickfont: { color: themeColors.muted, size: 10 }, titlefont: { color: themeColors.muted, size: 10 }, scaleanchor: 'x' };

    Plotly.newPlot('plot-synth-2d', traces, {
      paper_bgcolor: themeColors.paper,
      plot_bgcolor: themeColors.plot,
      font: { family: themeColors.fontFamily, color: themeColors.text },
      margin: { t: 44, b: 42, l: 52, r: 12 },
      legend: { orientation: 'h', y: 1.02, yanchor: 'bottom', x: 0, font: { family: themeColors.fontFamily, color: themeColors.text, size: 10 } },
      annotations: wellAnnotations,
      xaxis: { title: 'X (м)', gridcolor: themeColors.grid, tickfont: { color: themeColors.muted, size: 10 }, titlefont: { color: themeColors.muted, size: 10 } },
      yaxis: yAxisCfg,
    }, { responsive: true, displayModeBar: false });
  } catch (err) {
    if (err.name !== 'AbortError') {
      console.error('Failed rendering 2D slices', err);
      document.getElementById('synth-stats-label').textContent = `Ошибка: ${err.message}`;
      showPlotError(['plot-synth-2d'], err.message);
    }
  }
}

// ==========================================
// Quality Control & Variograms (Tab 3)
// ==========================================

async function renderQcDiagnostic() {
  if (!state.activeEnsemble || !state.activeModel) return;
  const themeColors = getPlotlyColors();
  const signal = nextSignal('qc');

  try {
    const qs = new URLSearchParams({
      ensemble_id: state.activeEnsemble,
      model_id: state.activeModel,
    });
    const data = await fetchJson(`api/qc-diagnostic?${qs.toString()}`, { signal });

    if (data.summary_metrics) {
      const m = data.summary_metrics;
      document.getElementById('qc-score-val').textContent = `${m.score} / 100 (${m.status})`;
      if (m.single_layer) {
        document.getElementById('qc-z-val').textContent = `Однопластовая (X: ${m.x_lag1_ratio ?? '-'})`;
      } else {
        const ruCont = translateContinuity(m.vertical_continuity);
        document.getElementById('qc-z-val').textContent = `${ruCont} (${m.z_lag1_ratio ?? '-'})`;
      }
      document.getElementById('qc-petro-val').textContent = `R = ${m.petro_corr_r}`;
      document.getElementById('qc-aniso-val').textContent = `Kz/Kx = ${m.anisotropy_kz_kx}`;
    }

    const varTraces = [];
    if (data.variogram_x_synth && data.variogram_x_synth.length) {
      varTraces.push({
        x: data.lags_x,
        y: data.variogram_x_synth,
        name: 'Латеральная X',
        mode: 'lines+markers',
        line: { color: '#2563eb', width: 2 },
        marker: { size: 5 },
      });
    }
    if (data.single_layer && data.variogram_y_synth && data.variogram_y_synth.length) {
      varTraces.push({
        x: data.lags_y,
        y: data.variogram_y_synth,
        name: 'Латеральная Y',
        mode: 'lines+markers',
        line: { color: '#10b981', width: 2 },
        marker: { size: 5 },
      });
    } else if (!data.single_layer && data.variogram_z_synth && data.variogram_z_synth.length) {
      varTraces.push({
        x: data.lags_z,
        y: data.variogram_z_synth,
        name: 'Вертикальная Z',
        mode: 'lines+markers',
        line: { color: '#10b981', width: 2 },
        marker: { size: 5 },
      });
    }

    if (data.variogram_x_base && data.variogram_x_base.length) {
      varTraces.push({
        x: data.lags_x,
        y: data.variogram_x_base,
        name: 'EX1 X (Эталон)',
        mode: 'lines',
        line: { color: themeColors.muted, width: 1.5, dash: 'dash' },
      });
    }
    if (!data.single_layer && data.variogram_z_base && data.variogram_z_base.length) {
      varTraces.push({
        x: data.lags_z,
        y: data.variogram_z_base,
        name: 'EX1 Z (Эталон)',
        mode: 'lines',
        line: { color: '#71717a', width: 1.5, dash: 'dot' },
      });
    }

    Plotly.newPlot('plot-variograms', varTraces, {
      paper_bgcolor: themeColors.paper,
      plot_bgcolor: themeColors.plot,
      font: { family: themeColors.fontFamily, color: themeColors.text },
      margin: { t: 46, b: 42, l: 55, r: 15 },
      legend: { orientation: 'h', y: 1.02, yanchor: 'bottom', x: 0, font: { family: themeColors.fontFamily, color: themeColors.text, size: 10 } },
      xaxis: { title: 'Лаг (h, ячеек)', gridcolor: themeColors.grid, zerolinecolor: themeColors.zero, tickfont: { color: themeColors.muted, size: 10 }, titlefont: { color: themeColors.muted, size: 10 } },
      yaxis: { title: 'Полудисперсия γ(h)', gridcolor: themeColors.grid, zerolinecolor: themeColors.zero, tickfont: { color: themeColors.muted, size: 10 }, titlefont: { color: themeColors.muted, size: 10 } },
    }, { responsive: true, displayModeBar: false });

    const crossTraces = [];
    if (data.base_scatter) {
      const bx = [];
      const by = [];
      for (let i = 0; i < data.base_scatter.poro.length; i++) {
        const kVal = data.base_scatter.permx[i];
        if (kVal > 0) {
          bx.push(data.base_scatter.poro[i]);
          by.push(kVal);
        }
      }
      if (bx.length > 0) {
        crossTraces.push({
          x: bx,
          y: by,
          mode: 'markers',
          name: 'Эталон (EX1)',
          marker: { color: themeColors.muted, size: 5, opacity: 0.4 },
        });
      }
    }
    if (data.synth_scatter) {
      const sx = [];
      const sy = [];
      for (let i = 0; i < data.synth_scatter.poro.length; i++) {
        const kVal = data.synth_scatter.permx[i];
        sx.push(data.synth_scatter.poro[i]);
        sy.push(Math.max(1e-3, kVal));
      }
      crossTraces.push({
        x: sx,
        y: sy,
        mode: 'markers',
        name: state.activeModel,
        marker: { color: '#2563eb', size: 5.5, opacity: 0.72 },
      });
    }

    Plotly.newPlot('plot-crossplot', crossTraces, {
      paper_bgcolor: themeColors.paper,
      plot_bgcolor: themeColors.plot,
      font: { family: themeColors.fontFamily, color: themeColors.text },
      margin: { t: 46, b: 42, l: 58, r: 15 },
      legend: { orientation: 'h', y: 1.02, yanchor: 'bottom', x: 0, font: { family: themeColors.fontFamily, color: themeColors.text, size: 10 } },
      xaxis: { title: 'Пористость PORO (д.ед.)', gridcolor: themeColors.grid, zerolinecolor: themeColors.zero, tickfont: { color: themeColors.muted, size: 10 }, titlefont: { color: themeColors.muted, size: 10 } },
      yaxis: { title: 'Проницаемость PERMX (мД)', type: 'log', gridcolor: themeColors.grid, tickfont: { color: themeColors.muted, size: 10 }, titlefont: { color: themeColors.muted, size: 10 } },
    }, { responsive: true, displayModeBar: false });
  } catch (err) {
    if (err.name !== 'AbortError') {
      console.error('Failed rendering QC diagnostic', err);
      document.getElementById('qc-score-val').textContent = 'Ошибка';
      document.getElementById('qc-z-val').textContent = '-';
      document.getElementById('qc-petro-val').textContent = '-';
      document.getElementById('qc-aniso-val').textContent = '-';
      showPlotError(['plot-variograms', 'plot-crossplot'], err.message);
    }
  }
}

// ==========================================
// Production Flow Curves (Tab 4)
// ==========================================

async function renderFlowCurves() {
  const ensId = state.activeEnsemble;
  const modId = state.activeModel;
  if (!ensId || !modId) return;

  const themeColors = getPlotlyColors();
  const signal = nextSignal('flow');

  try {
    const qs = new URLSearchParams({ ensemble_id: ensId, model_id: modId });
    const data = await fetchJson(`api/flow-curves?${qs.toString()}`, { signal });

    const fl = data.fluid || {};
    const wp = getWellPatternLabel(data.well_pattern);
    document.getElementById('flow-params-banner').textContent =
      `Вязкость нефти: ${fl.oil_viscosity ?? '-'} сП  ·  Плотность: ${fl.oil_density ?? '-'} кг/м³  ·  P нач.: ${fl.initial_pressure ?? '-'} бар  ·  Система: ${wp}`;

    const foprTraces = [];
    const fwctTraces = [];

    if (data.ensemble) {
      Object.entries(data.ensemble).forEach(([mName, curves]) => {
        if (mName === modId) return;
        foprTraces.push({
          x: curves.time_days,
          y: curves.FOPR,
          name: mName,
          mode: 'lines',
          line: { color: 'rgba(113, 113, 122, 0.35)', width: 1.2 },
          showlegend: false,
        });
        fwctTraces.push({
          x: curves.time_days,
          y: curves.FWCT.map((v) => v * 100),
          name: mName,
          mode: 'lines',
          line: { color: 'rgba(113, 113, 122, 0.35)', width: 1.2 },
          showlegend: false,
        });
      });
    }

    if (data.base && data.base.FOPR && data.base.FOPR.length) {
      foprTraces.push({
        x: data.time_days,
        y: data.base.FOPR,
        name: 'Исходная (EX1)',
        mode: 'lines',
        line: { color: themeColors.muted, width: 2, dash: 'dash' },
      });
      fwctTraces.push({
        x: data.time_days,
        y: data.base.FWCT.map((v) => v * 100),
        name: 'Исходная (EX1)',
        mode: 'lines',
        line: { color: themeColors.muted, width: 2, dash: 'dash' },
      });
    }

    if (data.selected) {
      foprTraces.push({
        x: data.selected.time_days,
        y: data.selected.FOPR,
        name: `Модель ${modId}`,
        mode: 'lines+markers',
        line: { color: '#2563eb', width: 2.5 },
        marker: { size: 5 },
      });
      fwctTraces.push({
        x: data.selected.time_days,
        y: data.selected.FWCT.map((v) => v * 100),
        name: `Модель ${modId}`,
        mode: 'lines+markers',
        line: { color: '#10b981', width: 2.5 },
        marker: { size: 5 },
      });
    }

    const emptyAnnotation = foprTraces.length === 0
      ? [{
          text: 'Данные гидродинамического расчёта отсутствуют',
          xref: 'paper',
          yref: 'paper',
          x: 0.5,
          y: 0.5,
          showarrow: false,
          font: { family: themeColors.fontFamily, size: 12, color: themeColors.muted },
        }]
      : [];

    Plotly.newPlot('plot-flow-fopr', foprTraces, {
      paper_bgcolor: themeColors.paper,
      plot_bgcolor: themeColors.plot,
      font: { family: themeColors.fontFamily, color: themeColors.text },
      margin: { t: 46, b: 42, l: 58, r: 15 },
      legend: { orientation: 'h', y: 1.02, yanchor: 'bottom', x: 0, font: { family: themeColors.fontFamily, color: themeColors.text, size: 10 } },
      annotations: emptyAnnotation,
      xaxis: { title: 'Время разработки (сутки)', gridcolor: themeColors.grid, zerolinecolor: themeColors.zero, tickfont: { color: themeColors.muted, size: 10 }, titlefont: { color: themeColors.muted, size: 10 } },
      yaxis: { title: 'Дебит нефти (м³/сут)', gridcolor: themeColors.grid, zerolinecolor: themeColors.zero, tickfont: { color: themeColors.muted, size: 10 }, titlefont: { color: themeColors.muted, size: 10 } },
    }, { responsive: true, displayModeBar: false });

    Plotly.newPlot('plot-flow-fwct', fwctTraces, {
      paper_bgcolor: themeColors.paper,
      plot_bgcolor: themeColors.plot,
      font: { family: themeColors.fontFamily, color: themeColors.text },
      margin: { t: 46, b: 42, l: 58, r: 15 },
      legend: { orientation: 'h', y: 1.02, yanchor: 'bottom', x: 0, font: { family: themeColors.fontFamily, color: themeColors.text, size: 10 } },
      annotations: emptyAnnotation,
      xaxis: { title: 'Время разработки (сутки)', gridcolor: themeColors.grid, zerolinecolor: themeColors.zero, tickfont: { color: themeColors.muted, size: 10 }, titlefont: { color: themeColors.muted, size: 10 } },
      yaxis: { title: 'Обводнённость (%)', range: [0, 100], gridcolor: themeColors.grid, zerolinecolor: themeColors.zero, tickfont: { color: themeColors.muted, size: 10 }, titlefont: { color: themeColors.muted, size: 10 } },
    }, { responsive: true, displayModeBar: false });
  } catch (err) {
    if (err.name !== 'AbortError') {
      console.error('Failed rendering flow curves', err);
      document.getElementById('flow-params-banner').textContent = `Ошибка загрузки кривых добычи: ${err.message}`;
      showPlotError(['plot-flow-fopr', 'plot-flow-fwct'], err.message);
    }
  }
}

// ==========================================
// Upscaling Lab (Tab 5)
// ==========================================

async function runModelUpscaling() {
  const ensId = state.activeEnsemble;
  const modId = state.activeModel;
  if (!ensId || !modId) return;

  const fx = parseInt(document.getElementById('upscale-fx').value, 10) || 2;
  const fy = parseInt(document.getElementById('upscale-fy').value, 10) || 2;
  const fz = parseInt(document.getElementById('upscale-fz').value, 10) || 1;
  const method = document.getElementById('upscale-method').value;
  const propertyName = document.getElementById('upscale-prop').value;
  const layerK = Math.max(1, Math.min(state.maxLayers || 200, parseInt(document.getElementById('upscale-layer').value, 10) || 1));
  document.getElementById('upscale-layer').value = layerK;

  const runBtn = document.getElementById('btn-run-upscale');
  const exportBtn = document.getElementById('btn-export-upscaled-zip');
  const signal = nextSignal('upscale');
  state.isUpscaling = true;
  runBtn.disabled = true;
  runBtn.textContent = 'Расчёт...';
  if (exportBtn) {
    exportBtn.disabled = true;
    exportBtn.classList.add('opacity-50');
  }

  try {
    const data = await fetchJson('api/upscale-model', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        ensemble_id: ensId,
        model_id: modId,
        fx,
        fy,
        fz,
        method,
        property_name: propertyName,
        layer_k: layerK,
        compare_flow: true,
      }),
      signal,
    });
    if (
      signal.aborted ||
      controllers.upscale?.signal !== signal ||
      state.activeEnsemble !== ensId ||
      state.activeModel !== modId
    ) {
      return;
    }
    data.requested_factors = { fx, fy, fz };
    state.upscaleResult = data;
    renderUpscaleResult(data);
    if (exportBtn) {
      exportBtn.disabled = false;
      exportBtn.classList.remove('opacity-50');
    }
  } catch (err) {
    if (err.name !== 'AbortError' && controllers.upscale?.signal === signal) {
      console.error('Upscaling failed', err);
      resetUpscaleState();
      showPlotError(['plot-upscale-fine', 'plot-upscale-coarse', 'plot-upscale-fopr', 'plot-upscale-fwct'], err.message);
    }
  } finally {
    if (controllers.upscale?.signal === signal) {
      state.isUpscaling = false;
      runBtn.disabled = false;
      runBtn.textContent = 'Выполнить апскейлинг';
    }
  }
}

function renderUpscaleResult(data) {
  const themeColors = getPlotlyColors();
  const fd = data.fine_dimens;
  const cd = data.coarse_dimens;
  const m = data.metrics || {};
  const isXz = data.plane === 'xz';

  document.getElementById('upscale-kpi-grid').textContent =
    `${fd[0]}×${fd[1]}×${fd[2]} → ${cd[0]}×${cd[1]}×${cd[2]}`;
  document.getElementById('upscale-kpi-ratio').textContent =
    `Сжатие в ${m.reduction_ratio || 1}× (${m.fine_cells || 0} → ${m.coarse_cells || 0} яч.)`;

  const pvErr = m.pv_rel_error_pct ?? 0;
  document.getElementById('upscale-kpi-pv').textContent = `ΔVp = ${pvErr.toFixed(4)}%`;
  document.getElementById('upscale-kpi-time').textContent = `Время апскейлинга: ${m.elapsed_ms ?? 0} мс`;

  const pStats = (m.property_stats || {})[data.property_name];
  document.getElementById('upscale-kpi-mean').textContent = pStats
    ? `${pStats.fine_mean} → ${pStats.coarse_mean}`
    : '-';

  const fc = data.flow_comparison;
  document.getElementById('upscale-kpi-mape').textContent = fc
    ? `${fc.fopr_mape_pct}% (FWCT Δ=${fc.fwct_mae_pct} п.п.)`
    : '-';

  document.getElementById('upscale-title-fine').textContent = isXz
    ? `Исходный разрез X–Z (${fd[0]}×${fd[1]}×${fd[2]}, ${data.property_name})`
    : `Исходная (${fd[0]}×${fd[1]}×${fd[2]}, слой K=${data.layer_k_fine}, ${data.property_name})`;
  document.getElementById('upscale-title-coarse').textContent = isXz
    ? `Укрупнённый разрез X–Z (${cd[0]}×${cd[1]}×${cd[2]}, ${data.method_label})`
    : `Укрупнённая (${cd[0]}×${cd[1]}×${cd[2]}, слой K=${data.layer_k_coarse}, ${data.method_label})`;

  const fineVals = (data.fine_slice || []).flat();
  const coarseVals = (data.coarse_slice || []).flat();
  const allVals = fineVals.concat(coarseVals).filter((v) => Number.isFinite(v));
  const [zMin, zMaxRaw] = safeMinMax(allVals);
  const zMax = zMaxRaw > zMin ? zMaxRaw : zMin + 1e-6;
  const colorscale = (data.property_name === 'PORO' || data.property_name === 'NTG') ? 'Viridis' : 'YlGnBu';

  const makeHmLayout = () => ({
    paper_bgcolor: themeColors.paper,
    plot_bgcolor: themeColors.plot,
    font: { family: themeColors.fontFamily, color: themeColors.text },
    margin: { t: 10, b: 36, l: 42, r: 14 },
    xaxis: { title: 'I', gridcolor: themeColors.grid, tickfont: { color: themeColors.muted, size: 10 }, titlefont: { color: themeColors.muted, size: 10 } },
    yaxis: { title: isXz ? 'Слой K' : 'J', gridcolor: themeColors.grid, autorange: 'reversed', tickfont: { color: themeColors.muted, size: 10 }, titlefont: { color: themeColors.muted, size: 10 } },
  });

  Plotly.newPlot('plot-upscale-fine', [{
    z: data.fine_slice,
    type: 'heatmap',
    colorscale,
    zmin: zMin,
    zmax: zMax,
    colorbar: { thickness: 12, tickfont: { color: themeColors.muted, size: 10 } },
  }], makeHmLayout(), { responsive: true, displayModeBar: false });

  Plotly.newPlot('plot-upscale-coarse', [{
    z: data.coarse_slice,
    type: 'heatmap',
    colorscale,
    zmin: zMin,
    zmax: zMax,
    colorbar: { thickness: 12, tickfont: { color: themeColors.muted, size: 10 } },
  }], makeHmLayout(), { responsive: true, displayModeBar: false });

  if (fc) {
    const methodCaption = data.method_label || data.method;
    Plotly.newPlot('plot-upscale-fopr', [
      {
        x: fc.time_days,
        y: fc.fine.FOPR,
        name: 'Исходная',
        mode: 'lines+markers',
        line: { color: themeColors.muted, width: 2, dash: 'dash' },
        marker: { size: 4 },
      },
      {
        x: fc.time_days,
        y: fc.coarse.FOPR,
        name: `Укрупнённая (${methodCaption})`,
        mode: 'lines+markers',
        line: { color: '#2563eb', width: 2.5 },
        marker: { size: 5 },
      },
    ], {
      paper_bgcolor: themeColors.paper,
      plot_bgcolor: themeColors.plot,
      font: { family: themeColors.fontFamily, color: themeColors.text },
      margin: { t: 40, b: 40, l: 55, r: 15 },
      legend: { orientation: 'h', y: 1.02, yanchor: 'bottom', x: 0, font: { family: themeColors.fontFamily, color: themeColors.text, size: 10 } },
      xaxis: { title: 'Время (сутки)', gridcolor: themeColors.grid, zerolinecolor: themeColors.zero, tickfont: { color: themeColors.muted, size: 10 }, titlefont: { color: themeColors.muted, size: 10 } },
      yaxis: { title: 'FOPR (м³/сут)', gridcolor: themeColors.grid, zerolinecolor: themeColors.zero, tickfont: { color: themeColors.muted, size: 10 }, titlefont: { color: themeColors.muted, size: 10 } },
    }, { responsive: true, displayModeBar: false });

    Plotly.newPlot('plot-upscale-fwct', [
      {
        x: fc.time_days,
        y: fc.fine.FWCT.map((v) => v * 100),
        name: 'Исходная',
        mode: 'lines+markers',
        line: { color: themeColors.muted, width: 2, dash: 'dash' },
        marker: { size: 4 },
      },
      {
        x: fc.time_days,
        y: fc.coarse.FWCT.map((v) => v * 100),
        name: `Укрупнённая (${methodCaption})`,
        mode: 'lines+markers',
        line: { color: '#10b981', width: 2.5 },
        marker: { size: 5 },
      },
    ], {
      paper_bgcolor: themeColors.paper,
      plot_bgcolor: themeColors.plot,
      font: { family: themeColors.fontFamily, color: themeColors.text },
      margin: { t: 40, b: 40, l: 55, r: 15 },
      legend: { orientation: 'h', y: 1.02, yanchor: 'bottom', x: 0, font: { family: themeColors.fontFamily, color: themeColors.text, size: 10 } },
      xaxis: { title: 'Время (сутки)', gridcolor: themeColors.grid, zerolinecolor: themeColors.zero, tickfont: { color: themeColors.muted, size: 10 }, titlefont: { color: themeColors.muted, size: 10 } },
      yaxis: { title: 'FWCT (%)', range: [0, 100], gridcolor: themeColors.grid, zerolinecolor: themeColors.zero, tickfont: { color: themeColors.muted, size: 10 }, titlefont: { color: themeColors.muted, size: 10 } },
    }, { responsive: true, displayModeBar: false });
  }
}

function exportUpscaledZip() {
  if (!state.upscaleResult) return;
  const r = state.upscaleResult;
  const rf = r.requested_factors || {};
  const qs = new URLSearchParams({
    ensemble_id: r.ensemble_id,
    model_id: r.model_id,
    fx: String(rf.fx || 2),
    fy: String(rf.fy || 2),
    fz: String(rf.fz || 1),
    method: r.method || 'cardwell_parsons',
  });
  downloadFromApi(`api/export-upscaled-zip?${qs.toString()}`);
}

// ==========================================
// Text Files Inspector (Tab 6)
// ==========================================

async function loadFileList() {
  const ensId = state.activeEnsemble;
  const modId = state.activeModel;
  if (!ensId || !modId) return;

  if (controllers.fileContent) controllers.fileContent.abort();
  resetFileViewerState();

  const container = document.getElementById('file-tree-container');
  const signal = nextSignal('fileList');

  try {
    const qs = new URLSearchParams({ ensemble_id: ensId, model_id: modId });
    const files = await fetchJson(`api/file-list?${qs.toString()}`, { signal });

    document.getElementById('file-count-badge').textContent = `${files.length} файлов`;
    container.innerHTML = '';

    if (files.length === 0) {
      const emptyEl = document.createElement('div');
      emptyEl.className = 'p-4 text-center';
      emptyEl.style.color = 'var(--text-muted)';
      emptyEl.textContent = 'Файлы не найдены';
      container.appendChild(emptyEl);
      return;
    }

    let firstButton = null;
    files.forEach((f) => {
      const item = document.createElement('button');
      item.type = 'button';
      item.className = 'file-tree-item w-full text-left px-2.5 py-1.5 rounded flex items-center justify-between text-xs transition-colors';
      item.dataset.relPath = f.rel_path;

      const nameSpan = document.createElement('span');
      nameSpan.className = 'truncate font-medium';
      nameSpan.style.color = 'var(--text-primary)';
      nameSpan.textContent = f.name;

      const sizeSpan = document.createElement('span');
      sizeSpan.className = 'text-[10px] shrink-0 ml-2';
      sizeSpan.style.color = 'var(--text-muted)';
      sizeSpan.textContent = `${(f.size_bytes / 1024).toFixed(1)}K`;

      item.appendChild(nameSpan);
      item.appendChild(sizeSpan);
      item.addEventListener('click', () => loadFileContent(f.rel_path, item));
      container.appendChild(item);

      if (!firstButton) firstButton = { relPath: f.rel_path, el: item };
    });

    if (firstButton) {
      await loadFileContent(firstButton.relPath, firstButton.el);
    }
  } catch (err) {
    if (err.name !== 'AbortError') {
      console.error('Failed loading file list', err);
      container.innerHTML = '';
      const errEl = document.createElement('div');
      errEl.className = 'p-4 text-center text-red-600';
      errEl.textContent = `Ошибка загрузки: ${err.message}`;
      container.appendChild(errEl);
    }
  }
}

async function loadFileContent(relPath, btnElement) {
  document.querySelectorAll('.file-tree-item').forEach((b) => {
    b.style.background = 'transparent';
    b.style.borderLeft = '2px solid transparent';
  });
  if (btnElement) {
    btnElement.style.background = 'var(--surface-hover)';
    btnElement.style.borderLeft = '2px solid var(--text-primary)';
  }

  const signal = nextSignal('fileContent');
  try {
    const qs = new URLSearchParams({
      ensemble_id: state.activeEnsemble,
      model_id: state.activeModel,
      rel_path: relPath,
    });
    const data = await fetchJson(`api/file-content?${qs.toString()}`, { signal });

    state.activeFileRelPath = relPath;
    document.getElementById('active-filename').textContent = data.filename;
    document.getElementById('active-filesize').textContent = `${(data.size_bytes / 1024).toFixed(1)} KB`;
    document.getElementById('active-file-trunc').classList.toggle('hidden', !data.truncated);

    const lines = data.content.split('\n');
    const gutter = document.getElementById('code-gutter');
    const codeEl = document.getElementById('code-content');
    gutter.textContent = lines.map((_, idx) => String(idx + 1)).join('\n');
    gutter.classList.remove('hidden');
    codeEl.textContent = data.content;
  } catch (err) {
    if (err.name !== 'AbortError') {
      console.error('Failed loading file content', err);
      resetFileViewerState();
      document.getElementById('code-content').textContent = `Ошибка чтения файла: ${err.message}`;
    }
  }
}

// ==========================================
// Generation Workflow
// ==========================================

function clampFloat(val, min, max, fallback) {
  const num = parseFloat(val);
  if (!Number.isFinite(num)) return fallback;
  return Math.min(max, Math.max(min, num));
}

async function startBatchGeneration() {
  if (state.isGenerating) return;

  const payload = {
    mode: state.mode,
    n_models: parseInt(document.getElementById('input-n-models').value, 10),
    variogram_type: document.getElementById('input-variogram').value,
    rx: parseFloat(document.getElementById('input-rx').value),
    ry: parseFloat(document.getElementById('input-rx').value),
    rz: parseFloat(document.getElementById('input-rz').value),
    perturbation_fraction: parseFloat(document.getElementById('input-perturb').value) / 100.0,
    corr_factor: parseFloat(document.getElementById('input-corr').value),
    aniso_z: parseFloat(document.getElementById('input-aniso').value),
    sim_engine: 'proxy',
    run_simulation: true,
    base_seed: Math.floor(Math.random() * 10000) + 1,
  };

  if (state.mode === 'builder') {
    const g = getBuilderGridValues();
    if (g.totalCells > state.maxWebCells) return;

    const viscInput = document.getElementById('input-oil-viscosity');
    const densInput = document.getElementById('input-oil-density');
    const pressInput = document.getElementById('input-initial-pressure');

    const oilVisc = clampFloat(viscInput.value, 0.2, 200.0, 2.5);
    const oilDens = clampFloat(densInput.value, 600.0, 980.0, 840.0);
    const initPress = clampFloat(pressInput.value, 30.0, 700.0, 250.0);
    viscInput.value = oilVisc;
    densInput.value = oilDens;
    pressInput.value = initPress;

    payload.domain_x_m = g.domain_x_m;
    payload.domain_y_m = g.domain_y_m;
    payload.domain_z_m = g.domain_z_m;
    payload.dxy_m = g.dxy_m;
    payload.dz_mode = g.dz_mode;
    payload.collector_preset = document.getElementById('preset-selector').value;
    payload.oil_viscosity = oilVisc;
    payload.oil_density = oilDens;
    payload.initial_pressure = initPress;
    payload.well_pattern = document.getElementById('builder-well-pattern').value;
  } else {
    payload.deck_source = state.deckSource;
    if (state.deckSource === 'upload') {
      if (!state.uploadedDeck || !state.uploadedDeck.upload_id) {
        const statusEl = document.getElementById('upload-status-card');
        statusEl.textContent = 'Сначала выберите и загрузите ZIP-архив модели (.DATA + .INC)';
        statusEl.style.color = '#dc2626';
        return;
      }
      payload.upload_id = state.uploadedDeck.upload_id;
    }
  }

  state.isGenerating = true;
  state.pollFailures = 0;
  const btn = document.getElementById('btn-generate');
  btn.disabled = true;
  btn.textContent = 'Генерация...';

  const progContainer = document.getElementById('gen-progress-container');
  const progBar = document.getElementById('gen-progress-bar');
  const progPct = document.getElementById('gen-progress-pct');
  const progText = document.getElementById('gen-progress-text');

  progContainer.classList.remove('hidden');
  progBar.style.background = 'var(--text-primary)';
  progBar.style.width = '5%';
  progPct.textContent = '5%';
  progText.style.color = 'var(--text-secondary)';
  progText.textContent = 'Запуск...';

  try {
    const data = await fetchJson('api/generate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    if (data.status === 'started') {
      scheduleStatusPoll(data.ensemble_id);
    }
  } catch (err) {
    console.error('Generation start error:', err);
    progBar.style.background = '#dc2626';
    progText.style.color = '#dc2626';
    progText.textContent = `Ошибка: ${err.message}`;
    resetGenerateBtn();
  }
}

function scheduleStatusPoll(expectedEnsembleId) {
  if (state.pollTimer) clearTimeout(state.pollTimer);
  state.pollTimer = setTimeout(() => pollGenerationStatus(expectedEnsembleId), 500);
}

async function pollGenerationStatus(expectedEnsembleId) {
  const progContainer = document.getElementById('gen-progress-container');
  const progBar = document.getElementById('gen-progress-bar');
  const progPct = document.getElementById('gen-progress-pct');
  const progText = document.getElementById('gen-progress-text');

  try {
    const st = await fetchJson('api/generation-status');
    state.pollFailures = 0;
    const pct = st.total_steps > 0 ? Math.round((st.current_step / st.total_steps) * 100) : 0;

    if (st.is_running) {
      progBar.style.width = `${Math.max(pct, 10)}%`;
      progPct.textContent = `${pct}%`;
      progText.textContent = st.message;
      scheduleStatusPoll(expectedEnsembleId);
      return;
    }

    state.pollTimer = null;
    if (st.last_result && st.last_result.success && st.last_result.ensemble_id === expectedEnsembleId) {
      progBar.style.width = '100%';
      progPct.textContent = '100%';
      progText.textContent = 'Готово!';
      state.activeEnsemble = expectedEnsembleId;
      await loadEnsembles();
      setTimeout(() => {
        progContainer.classList.add('hidden');
      }, 1200);
    } else {
      progBar.style.background = '#dc2626';
      progText.style.color = '#dc2626';
      progText.textContent = st.message || 'Ошибка генерации';
    }
    resetGenerateBtn();
  } catch (err) {
    state.pollFailures += 1;
    if (state.pollFailures <= 3) {
      scheduleStatusPoll(expectedEnsembleId);
      return;
    }
    console.error('Status polling failed', err);
    state.pollTimer = null;
    progBar.style.background = '#dc2626';
    progText.style.color = '#dc2626';
    progText.textContent = `Потеряна связь с сервером: ${err.message}`;
    resetGenerateBtn();
  }
}

function resetGenerateBtn() {
  state.isGenerating = false;
  const btn = document.getElementById('btn-generate');
  btn.disabled = false;
  btn.style.opacity = '1';
  btn.textContent = 'Сгенерировать ансамбль';
  updateGridCalculation();
}
