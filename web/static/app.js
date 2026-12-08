/**
 * SynthFlowGen Frontend Application
 * - Landing view with dynamic animated 3D reservoir preview
 * - Light theme by default
 * - Submodule 1 (Educational Cartesian Builder) + Submodule 2 (EX1 / .ZIP Deck Upload)
 * - Contextual toolbar selectors, 5-tab workspace (3D -> 2D -> QC -> Flow -> Files)
 */

const THEME_KEY = 'synthflowgen_theme';
const BASE_PATH = window.location.pathname.endsWith('/')
  ? window.location.pathname
  : window.location.pathname.replace(/\/[^/]*$/, '/');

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
  pollTimer: null,
  systemInfo: null,
};

const controllers = {};
function nextSignal(key) {
  if (controllers[key]) controllers[key].abort();
  controllers[key] = new AbortController();
  return controllers[key].signal;
}

async function fetchJson(path, options = {}) {
  const res = await fetch(apiUrl(path), options);
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const errData = await res.json();
      if (errData && errData.detail) detail = errData.detail;
    } catch (_) {
      // ignore non-json errors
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
    text: dark ? '#f4f4f5' : '#09090b',
    muted: dark ? '#a1a1aa' : '#52525b',
    grid: dark ? '#27272a' : '#e4e4e7',
    zero: dark ? '#3f3f46' : '#d4d4d8',
    paper: 'rgba(0,0,0,0)',
    plot: 'rgba(0,0,0,0)',
    colorscale: 'Viridis',
  };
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

// ==========================================
// Initialization
// ==========================================

document.addEventListener('DOMContentLoaded', async () => {
  initTheme();
  initLandingCanvas();
  bindEvents();
  updateGridCalculation();
  updateContextualToolbar();
  await loadSystemInfo();
  await loadEnsembles();
});

// ==========================================
// Theme Management (Light by default)
// ==========================================

function initTheme() {
  const saved = localStorage.getItem(THEME_KEY);
  const dark = saved === 'dark';
  applyTheme(dark);
}

function applyTheme(dark) {
  state.theme = dark ? 'dark' : 'light';
  document.documentElement.classList.toggle('dark', dark);
  localStorage.setItem(THEME_KEY, state.theme);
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
    refreshActiveTabView();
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
    // Clean Viridis-inspired ramp (0..1)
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
    const w = Math.max(320, Math.floor(rect.width));
    const h = Math.max(240, Math.floor(rect.height));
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

    // Draw cells back-to-front (painter's algorithm)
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

          // Top face (draw top layer or exposed border)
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

          // Right side wall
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

          // Left side wall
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

    // Draw 5-spot wells on top surface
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
  setTimeout(() => refreshActiveTabView(), 30);
}

function returnToLanding() {
  document.getElementById('workspace-view').classList.add('hidden');
  document.getElementById('landing-view').classList.remove('hidden');
  initLandingCanvas();
}

// ==========================================
// Help Modal
// ==========================================

function openHelpModal() {
  document.getElementById('help-modal').classList.remove('hidden');
}

function closeHelpModal() {
  document.getElementById('help-modal').classList.add('hidden');
}

// ==========================================
// Events & Submodule Controls
// ==========================================

function bindEvents() {
  // Landing & Header navigation
  document.getElementById('btn-enter-workspace').addEventListener('click', enterWorkspace);
  document.getElementById('btn-enter-top').addEventListener('click', enterWorkspace);
  document.getElementById('btn-back-landing').addEventListener('click', returnToLanding);
  document.getElementById('btn-toggle-theme').addEventListener('click', toggleTheme);
  document.getElementById('btn-landing-theme').addEventListener('click', toggleTheme);

  // Help Modal
  document.getElementById('btn-help').addEventListener('click', openHelpModal);
  document.getElementById('btn-landing-help').addEventListener('click', openHelpModal);
  document.getElementById('btn-landing-help-cta').addEventListener('click', openHelpModal);
  document.getElementById('btn-help-close').addEventListener('click', closeHelpModal);
  document.getElementById('btn-help-ok').addEventListener('click', closeHelpModal);
  document.getElementById('help-modal').addEventListener('click', (e) => {
    if (e.target.id === 'help-modal') closeHelpModal();
  });
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') closeHelpModal();
  });

  // Submodule switcher
  document.getElementById('btn-mode-builder').addEventListener('click', () => setGenerationMode('builder'));
  document.getElementById('btn-mode-deck').addEventListener('click', () => setGenerationMode('deck'));

  // Builder grid inputs
  ['builder-area', 'builder-thickness', 'builder-dxy', 'builder-dz'].forEach((id) => {
    document.getElementById(id).addEventListener('change', updateGridCalculation);
  });

  // Deck source switch & ZIP upload
  document.getElementById('deck-source-ex1').addEventListener('change', updateDeckSourceUI);
  document.getElementById('deck-source-upload').addEventListener('change', updateDeckSourceUI);
  document.getElementById('btn-pick-zip').addEventListener('click', () => {
    document.getElementById('input-deck-zip').click();
  });
  document.getElementById('input-deck-zip').addEventListener('change', handleZipUpload);

  // Geostatistic sliders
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

  // Collector preset adjusts perturbation & anisotropy softly
  document.getElementById('preset-selector').addEventListener('change', (e) => {
    const val = e.target.value;
    if (val === 'carbonate') {
      document.getElementById('input-perturb').value = 35;
      document.getElementById('input-aniso').value = 0.15;
    } else if (val === 'sandstone') {
      document.getElementById('input-perturb').value = 25;
      document.getElementById('input-aniso').value = 0.25;
    } else {
      document.getElementById('input-perturb').value = 20;
      document.getElementById('input-aniso').value = 0.08;
    }
    document.getElementById('val-perturb').textContent = `${document.getElementById('input-perturb').value}%`;
    document.getElementById('val-aniso').textContent = parseFloat(document.getElementById('input-aniso').value).toFixed(2);
  });

  // Tabs
  document.querySelectorAll('.tab-btn').forEach((btn) => {
    btn.addEventListener('click', () => switchTab(btn.dataset.tab));
  });

  // Toolbar selectors
  document.getElementById('ensemble-selector').addEventListener('change', (e) => {
    if (e.target.value) selectEnsemble(e.target.value);
  });
  document.getElementById('active-model-select').addEventListener('change', (e) => {
    state.activeModel = e.target.value;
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
    }
  });
  document.getElementById('btn-layer-next').addEventListener('click', () => {
    if (state.layerK < state.maxLayers) {
      state.layerK++;
      updateLayerLabel();
      if (state.activeTab === 'tab-reservoir') renderReservoirViews();
    }
  });

  // Actions: Generate & Export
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

  document.getElementById('btn-copy-code').addEventListener('click', () => {
    const code = document.getElementById('code-content').textContent;
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(code).catch(() => {});
    }
    const btn = document.getElementById('btn-copy-code');
    btn.textContent = 'Скопировано';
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
  const isUpload = document.getElementById('deck-source-upload').checked;
  state.deckSource = isUpload ? 'upload' : 'ex1';
  document.getElementById('deck-upload-box').classList.toggle('hidden', !isUpload);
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
    rzInput.disabled = false;
    rzLabel.textContent = `${parseFloat(rzInput.value).toFixed(1)} слоёв`;
    if (!state.isGenerating) {
      genBtn.disabled = false;
      genBtn.style.opacity = '1';
    }
  }
}

async function handleZipUpload(event) {
  const file = event.target.files?.[0];
  if (!file) return;
  const statusEl = document.getElementById('upload-status-card');
  statusEl.textContent = `Загрузка и разбор ${file.name}...`;
  statusEl.style.color = 'var(--text-secondary)';

  const form = new FormData();
  form.append('file', file);
  try {
    const res = await fetch(apiUrl('api/upload-model'), { method: 'POST', body: form });
    const payload = await res.json();
    if (!res.ok) {
      throw new Error(payload?.detail || `HTTP ${res.status}`);
    }
    state.uploadedDeck = payload;
    const d = payload.dimens;
    statusEl.textContent =
      `Готово: ${payload.filename} | Сетка ${d[0]}×${d[1]}×${d[2]} | Скважин: ${payload.n_wells} | μ=${payload.fluid.oil_viscosity} сП`;
    statusEl.style.color = '#059669';
  } catch (err) {
    state.uploadedDeck = null;
    statusEl.textContent = `Ошибка загрузки: ${err.message}`;
    statusEl.style.color = '#dc2626';
  } finally {
    event.target.value = '';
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
  document.querySelectorAll('.tab-btn').forEach((b) => {
    b.classList.toggle('active', b.dataset.tab === tabId);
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
}

function refreshActiveTabView() {
  if (!state.activeEnsemble) return;
  if (state.activeTab === 'tab-3d') {
    render3DMesh();
  } else if (state.activeTab === 'tab-reservoir') {
    renderReservoirViews();
  } else if (state.activeTab === 'tab-qc') {
    renderQcDiagnostic();
  } else if (state.activeTab === 'tab-flow') {
    renderFlowCurves();
  } else if (state.activeTab === 'tab-files') {
    loadFileList();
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
  } catch (err) {
    console.warn('Failed loading system info', err);
  }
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
  state.activeEnsemble = ensembleId;
  try {
    const details = await fetchJson(`api/ensemble-details?${new URLSearchParams({ ensemble_id: ensembleId })}`);
    state.activeEnsembleMeta = details;

    const dims = details.dimens || [15, 15, 6];
    state.maxLayers = Math.max(1, parseInt(dims[2], 10) || 1);
    if (state.layerK > state.maxLayers) state.layerK = 1;
    updateLayerLabel();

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
    console.error('Error loading ensemble details', err);
  }
}

// ==========================================
// 3D Visualization (Tab 1)
// ==========================================

function isEx1BaselineMode() {
  const m = state.activeEnsembleMeta;
  return Boolean(m && m.mode === 'deck' && m.source_label === 'HEAD_OF_MODEL_1.DATA');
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

  const reqs = [
    fetchJson(`api/model-3d?${new URLSearchParams({ ensemble_id: ensId, model_id: modId, property_name: prop })}`, { signal }),
  ];
  if (showBase) {
    reqs.push(fetchJson(`api/base-3d?${new URLSearchParams({ property_name: prop })}`, { signal }));
  }

  try {
    const [synthData, baseData] = await Promise.all(reqs);

    if (showBase && baseData) {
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
            colorbar: { title: prop, thickness: 12, len: 0.72, tickfont: { color: themeColors.muted, size: 10 } },
          },
          hovertemplate: 'X:%{x} Y:%{y} Z:%{z}<br>Значение: %{marker.color:.3f}<extra></extra>',
        },
      ], {
        paper_bgcolor: themeColors.paper,
        margin: { t: 10, b: 10, l: 10, r: 10 },
        scene: {
          aspectmode: 'manual',
          aspectratio: { x: 1.2, y: 1.2, z: 0.6 },
          xaxis: { title: 'I (X)', gridcolor: themeColors.grid, tickfont: { color: themeColors.muted, size: 9 } },
          yaxis: { title: 'J (Y)', gridcolor: themeColors.grid, tickfont: { color: themeColors.muted, size: 9 } },
          zaxis: { title: 'K (Слой)', autorange: 'reversed', gridcolor: themeColors.grid, tickfont: { color: themeColors.muted, size: 9 } },
        },
      }, { responsive: true, displayModeBar: false });
    }

    const dx = synthData.dx || 50;
    const dy = synthData.dy || 50;
    const dz = synthData.dz || 5;
    const minVal = Math.min(...synthData.values);
    const maxVal = Math.max(...synthData.values);
    const wells = synthData.wells || [];

    document.getElementById('mesh3d-stats-label').textContent =
      `${modId} | ${synthData.nx}×${synthData.ny}×${synthData.nz} | min: ${minVal.toFixed(3)} | max: ${maxVal.toFixed(3)}`;

    const traces = [
      {
        type: 'scatter3d',
        mode: 'markers',
        name: prop,
        x: synthData.x.map((xi) => (xi + 0.5) * dx),
        y: synthData.y.map((yi) => (yi + 0.5) * dy),
        z: synthData.z.map((zi) => (zi + 0.5) * dz),
        marker: {
          size: synthData.nz === 1 ? 6 : 4.5,
          color: synthData.values,
          colorscale: themeColors.colorscale,
          opacity: 0.88,
          colorbar: { title: prop, thickness: 12, len: 0.72, tickfont: { color: themeColors.muted, size: 10 } },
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
    Plotly.newPlot('plot-synth-3d', traces, {
      paper_bgcolor: themeColors.paper,
      margin: { t: 10, b: 10, l: 10, r: 10 },
      legend: { x: 0.01, y: 0.99, font: { color: themeColors.text, size: 10 } },
      scene: {
        aspectmode: 'manual',
        aspectratio: { x: 1.25, y: 1.25, z: zAspect },
        xaxis: { title: 'X (м)', gridcolor: themeColors.grid, tickfont: { color: themeColors.muted, size: 9 } },
        yaxis: { title: 'Y (м)', gridcolor: themeColors.grid, tickfont: { color: themeColors.muted, size: 9 } },
        zaxis: { title: 'Глубина (м)', autorange: 'reversed', gridcolor: themeColors.grid, tickfont: { color: themeColors.muted, size: 9 } },
      },
    }, { responsive: true, displayModeBar: false });
  } catch (err) {
    if (err.name !== 'AbortError') console.error('Failed rendering 3D mesh', err);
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
        margin: { t: 18, b: 36, l: 42, r: 12 },
        xaxis: { title: 'X (I)', gridcolor: themeColors.grid, tickfont: { color: themeColors.muted, size: 10 }, titlefont: { color: themeColors.muted, size: 10 } },
        yaxis: { title: 'Y (J)', gridcolor: themeColors.grid, tickfont: { color: themeColors.muted, size: 10 }, titlefont: { color: themeColors.muted, size: 10 }, scaleanchor: 'x' },
      }, { responsive: true, displayModeBar: false });
    }

    const dx = (synthData.cell_size_m && synthData.cell_size_m.dx) || 50;
    const dy = (synthData.cell_size_m && synthData.cell_size_m.dy) || 50;
    const xMeters = Array.from({ length: synthData.nx }, (_, i) => (i + 0.5) * dx);
    const yMeters = Array.from({ length: synthData.ny }, (_, j) => (j + 0.5) * dy);

    document.getElementById('synth-stats-label').textContent =
      `Слой ${synthData.layer_k}/${synthData.nz} | min: ${synthData.min.toFixed(3)} | max: ${synthData.max.toFixed(3)}`;

    const traces = [
      {
        x: xMeters,
        y: yMeters,
        z: synthData.data,
        type: 'heatmap',
        colorscale: themeColors.colorscale,
        zmin: synthData.min,
        zmax: synthData.max,
        colorbar: { thickness: 12, len: 0.85, tickfont: { color: themeColors.muted, size: 10 } },
        hovertemplate: 'X:%{x:.0f}м Y:%{y:.0f}м<br>Значение: %{z:.4f}<extra></extra>',
      },
    ];

    const wells = synthData.wells || [];
    const inj = wells.filter((w) => w.type === 'INJ');
    const prod = wells.filter((w) => w.type !== 'INJ');
    if (inj.length > 0) {
      traces.push({
        type: 'scatter',
        mode: 'markers+text',
        name: 'Нагнетательные',
        x: inj.map((w) => (w.i + 0.5) * dx),
        y: inj.map((w) => (w.j + 0.5) * dy),
        text: inj.map((w) => w.name),
        textposition: 'top center',
        textfont: { size: 10, color: '#ffffff' },
        marker: { size: 9, symbol: 'triangle-up', color: '#2563eb', line: { color: '#ffffff', width: 1.5 } },
      });
    }
    if (prod.length > 0) {
      traces.push({
        type: 'scatter',
        mode: 'markers+text',
        name: 'Добывающие',
        x: prod.map((w) => (w.i + 0.5) * dx),
        y: prod.map((w) => (w.j + 0.5) * dy),
        text: prod.map((w) => w.name),
        textposition: 'top center',
        textfont: { size: 10, color: '#ffffff' },
        marker: { size: 9, symbol: 'circle', color: '#dc2626', line: { color: '#ffffff', width: 1.5 } },
      });
    }

    Plotly.newPlot('plot-synth-2d', traces, {
      paper_bgcolor: themeColors.paper,
      plot_bgcolor: themeColors.plot,
      margin: { t: 18, b: 40, l: 50, r: 12 },
      legend: { orientation: 'h', y: 1.07, font: { color: themeColors.text, size: 10 } },
      xaxis: { title: 'X (м)', gridcolor: themeColors.grid, tickfont: { color: themeColors.muted, size: 10 }, titlefont: { color: themeColors.muted, size: 10 } },
      yaxis: { title: 'Y (м)', gridcolor: themeColors.grid, tickfont: { color: themeColors.muted, size: 10 }, titlefont: { color: themeColors.muted, size: 10 }, scaleanchor: 'x' },
    }, { responsive: true, displayModeBar: false });
  } catch (err) {
    if (err.name !== 'AbortError') console.error('Failed rendering 2D slices', err);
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
        document.getElementById('qc-z-val').textContent = `${m.vertical_continuity} (${m.z_lag1_ratio ?? '-'})`;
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
      margin: { t: 18, b: 40, l: 52, r: 15 },
      legend: { orientation: 'h', y: 1.15, font: { color: themeColors.text, size: 10 } },
      xaxis: { title: 'Лаг (h, ячеек)', gridcolor: themeColors.grid, zerolinecolor: themeColors.zero, tickfont: { color: themeColors.muted, size: 10 }, titlefont: { color: themeColors.muted, size: 10 } },
      yaxis: { title: 'Полудисперсия γ(h)', gridcolor: themeColors.grid, zerolinecolor: themeColors.zero, tickfont: { color: themeColors.muted, size: 10 }, titlefont: { color: themeColors.muted, size: 10 } },
    }, { responsive: true, displayModeBar: false });

    const crossTraces = [];
    if (data.base_scatter) {
      crossTraces.push({
        x: data.base_scatter.poro,
        y: data.base_scatter.permx,
        mode: 'markers',
        name: 'Эталон (EX1)',
        marker: { color: themeColors.muted, size: 5, opacity: 0.4 },
      });
    }
    if (data.synth_scatter) {
      crossTraces.push({
        x: data.synth_scatter.poro,
        y: data.synth_scatter.permx,
        mode: 'markers',
        name: state.activeModel,
        marker: { color: '#2563eb', size: 5.5, opacity: 0.72 },
      });
    }

    Plotly.newPlot('plot-crossplot', crossTraces, {
      paper_bgcolor: themeColors.paper,
      plot_bgcolor: themeColors.plot,
      margin: { t: 18, b: 40, l: 55, r: 15 },
      legend: { orientation: 'h', y: 1.15, font: { color: themeColors.text, size: 10 } },
      xaxis: { title: 'Пористость PORO (д.ед.)', gridcolor: themeColors.grid, zerolinecolor: themeColors.zero, tickfont: { color: themeColors.muted, size: 10 }, titlefont: { color: themeColors.muted, size: 10 } },
      yaxis: { title: 'Проницаемость PERMX (мД)', type: 'log', gridcolor: themeColors.grid, tickfont: { color: themeColors.muted, size: 10 }, titlefont: { color: themeColors.muted, size: 10 } },
    }, { responsive: true, displayModeBar: false });
  } catch (err) {
    if (err.name !== 'AbortError') console.error('Failed rendering QC diagnostic', err);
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

    Plotly.newPlot('plot-flow-fopr', foprTraces, {
      paper_bgcolor: themeColors.paper,
      plot_bgcolor: themeColors.plot,
      margin: { t: 18, b: 42, l: 55, r: 15 },
      legend: { orientation: 'h', y: 1.15, font: { color: themeColors.text, size: 10 } },
      xaxis: { title: 'Время разработки (сутки)', gridcolor: themeColors.grid, zerolinecolor: themeColors.zero, tickfont: { color: themeColors.muted, size: 10 }, titlefont: { color: themeColors.muted, size: 10 } },
      yaxis: { title: 'Дебит нефти (м³/сут)', gridcolor: themeColors.grid, zerolinecolor: themeColors.zero, tickfont: { color: themeColors.muted, size: 10 }, titlefont: { color: themeColors.muted, size: 10 } },
    }, { responsive: true, displayModeBar: false });

    Plotly.newPlot('plot-flow-fwct', fwctTraces, {
      paper_bgcolor: themeColors.paper,
      plot_bgcolor: themeColors.plot,
      margin: { t: 18, b: 42, l: 55, r: 15 },
      legend: { orientation: 'h', y: 1.15, font: { color: themeColors.text, size: 10 } },
      xaxis: { title: 'Время разработки (сутки)', gridcolor: themeColors.grid, zerolinecolor: themeColors.zero, tickfont: { color: themeColors.muted, size: 10 }, titlefont: { color: themeColors.muted, size: 10 } },
      yaxis: { title: 'Обводнённость (%)', range: [0, 100], gridcolor: themeColors.grid, zerolinecolor: themeColors.zero, tickfont: { color: themeColors.muted, size: 10 }, titlefont: { color: themeColors.muted, size: 10 } },
    }, { responsive: true, displayModeBar: false });
  } catch (err) {
    if (err.name !== 'AbortError') console.error('Failed rendering flow curves', err);
  }
}

// ==========================================
// Text Files Inspector (Tab 5)
// ==========================================

async function loadFileList() {
  const ensId = state.activeEnsemble;
  const modId = state.activeModel;
  if (!ensId || !modId) return;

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
    }
  }
}

async function loadFileContent(relPath, btnElement) {
  state.activeFileRelPath = relPath;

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

    document.getElementById('active-filename').textContent = data.filename;
    document.getElementById('active-filesize').textContent = `${(data.size_bytes / 1024).toFixed(1)} KB`;
    document.getElementById('active-file-trunc').classList.toggle('hidden', !data.truncated);

    const lines = data.content.split('\n');
    const gutter = document.getElementById('code-gutter');
    const codeEl = document.getElementById('code-content');
    gutter.textContent = lines.map((_, idx) => String(idx + 1)).join('\n');
    codeEl.textContent = data.content;
  } catch (err) {
    if (err.name !== 'AbortError') {
      console.error('Failed loading file content', err);
    }
  }
}

// ==========================================
// Generation Workflow
// ==========================================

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
    sim_engine: document.getElementById('input-sim-engine').value,
    run_simulation: true,
    base_seed: Math.floor(Math.random() * 10000) + 1,
  };

  if (state.mode === 'builder') {
    const g = getBuilderGridValues();
    if (g.totalCells > state.maxWebCells) {
      return;
    }
    payload.domain_x_m = g.domain_x_m;
    payload.domain_y_m = g.domain_y_m;
    payload.domain_z_m = g.domain_z_m;
    payload.dxy_m = g.dxy_m;
    payload.dz_mode = g.dz_mode;
    payload.collector_preset = document.getElementById('preset-selector').value;
    payload.oil_viscosity = parseFloat(document.getElementById('input-oil-viscosity').value) || 2.5;
    payload.oil_density = parseFloat(document.getElementById('input-oil-density').value) || 840;
    payload.initial_pressure = parseFloat(document.getElementById('input-initial-pressure').value) || 250;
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
  const btn = document.getElementById('btn-generate');
  btn.disabled = true;
  btn.textContent = 'Генерация...';

  const progContainer = document.getElementById('gen-progress-container');
  progContainer.classList.remove('hidden');
  document.getElementById('gen-progress-bar').style.width = '5%';
  document.getElementById('gen-progress-pct').textContent = '5%';
  document.getElementById('gen-progress-text').textContent = 'Запуск...';

  try {
    const data = await fetchJson('api/generate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    if (data.status === 'started') {
      pollGenerationStatus(data.ensemble_id);
    }
  } catch (err) {
    console.error('Generation start error:', err);
    document.getElementById('gen-progress-text').textContent = `Ошибка: ${err.message}`;
    resetGenerateBtn();
  }
}

function pollGenerationStatus(expectedEnsembleId) {
  if (state.pollTimer) clearInterval(state.pollTimer);

  state.pollTimer = setInterval(async () => {
    try {
      const st = await fetchJson('api/generation-status');
      const pct = st.total_steps > 0 ? Math.round((st.current_step / st.total_steps) * 100) : 0;

      document.getElementById('gen-progress-bar').style.width = `${Math.max(pct, 10)}%`;
      document.getElementById('gen-progress-pct').textContent = `${pct}%`;
      document.getElementById('gen-progress-text').textContent = st.message;

      if (!st.is_running) {
        clearInterval(state.pollTimer);
        state.pollTimer = null;
        document.getElementById('gen-progress-bar').style.width = '100%';
        document.getElementById('gen-progress-pct').textContent = '100%';

        if (st.last_result && st.last_result.success) {
          state.activeEnsemble = expectedEnsembleId;
          await loadEnsembles();
        }
        setTimeout(() => {
          document.getElementById('gen-progress-container').classList.add('hidden');
        }, 1200);
        resetGenerateBtn();
      }
    } catch (err) {
      console.error('Status polling failed', err);
      clearInterval(state.pollTimer);
      state.pollTimer = null;
      resetGenerateBtn();
    }
  }, 500);
}

function resetGenerateBtn() {
  state.isGenerating = false;
  const btn = document.getElementById('btn-generate');
  btn.disabled = false;
  btn.style.opacity = '1';
  btn.textContent = 'Сгенерировать ансамбль';
  updateGridCalculation();
}
