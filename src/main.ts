import './style.css';
import {
  DEFAULT_SIGNAL_CONFIG,
  GazeSignalPipeline,
  type FilterType,
  type ProcessedGazeFrame,
} from './filters/signalPipeline';
import {
  AAC_CATEGORIES,
  AacInteractionEngine,
  speakPhrase,
  type AacSelectionMode,
} from './modules/aacBoard';
import {
  AccuracyBenchmarkController,
  clearSavedRuns,
  drawAccuracyMap,
  exportRunsCsv,
  loadSavedRuns,
  saveBenchmarkRun,
  type BenchmarkRun,
} from './modules/accuracyBench';
import { CALIB_POINTS_5, CALIB_POINTS_9, runGuidedCalibration } from './modules/calibrator';
import { SmoothPursuitEngine } from './modules/smoothPursuit';
import { MouseSimProvider } from './providers/mouseSimProvider';
import { ALL_PROVIDER_METAS, createProvider } from './providers/registry';
import type { GazeProvider, ProviderId } from './providers/types';

type TabId = 'benchmark' | 'aac' | 'pursuit' | 'lab';

interface TrailSample {
  rawX: number;
  rawY: number;
  x: number;
  y: number;
  t: number;
}

const app = document.querySelector<HTMLDivElement>('#app')!;

// Global runtime state
const pipeline = new GazeSignalPipeline(DEFAULT_SIGNAL_CONFIG);
const aacEngine = new AacInteractionEngine();
const pursuitEngine = new SmoothPursuitEngine();

let currentProvider: GazeProvider = createProvider('mouse-sim');
let currentTab: TabId = 'benchmark';
let isTracking = false;
let showCursor = true;
let showCameraPreview = false;
let statusMessage = 'Ready — select a provider and click Start Tracking (starts with Mouse Simulator so you can test immediately).';

let latestFrame: ProcessedGazeFrame | null = null;
let savedRuns: BenchmarkRun[] = loadSavedRuns();
let selectedRun: BenchmarkRun | null = savedRuns[0] ?? null;

// AAC state
let activeCategoryIdx = 0;
let aacSelectionMode: AacSelectionMode = 'hybrid';
let dwellMs = 700;
let gravityPx = 22;
let composedPhrases: string[] = [];
let aacSelectionCount = 0;
let aacUndoCount = 0;
let lastTileSelectMs = 0;
let aacSelectDurations: number[] = [];

// Signal Lab trail buffer
const trailBuffer: TrailSample[] = [];
let pursuitLastSelection = 'Follow any orbiting circle smoothly with your eyes to select it without calibration.';

// Render base shell
app.innerHTML = `
  <div class="shell">
    <header class="topbar">
      <div class="brand">
        <div class="brand-mark">GB</div>
        <div>
          <div class="brand-title-row">
            <h1>GazeBench AAC</h1>
            <span class="version-chip" id="app-version-badge" title="Compiled ${__BUILD_TIME__}">v${__APP_VERSION__} · ${__GIT_SHA__}</span>
          </div>
          <div class="brand-sub">Browser Eye-Gaze Evaluation & Nonverbal Communication Lab</div>
        </div>
      </div>

      <div class="toolbar">
        <div class="control-group">
          <label class="field-label" for="provider-select">Engine</label>
          <select id="provider-select">
            ${ALL_PROVIDER_METAS.map(
              (m) => `<option value="${m.id}">${m.name}</option>`,
            ).join('')}
          </select>
        </div>

        <button class="btn btn-primary" id="start-stop-btn">Start Tracking</button>
        <button class="btn btn-secondary" id="calib-9-btn" disabled>Calibrate (9-Pt)</button>
        <button class="btn btn-ghost" id="calib-5-btn" disabled>Quick (5-Pt)</button>
        <button class="btn btn-ghost btn-sm" id="toggle-cursor-btn">Cursor: On</button>
        <button class="btn btn-ghost btn-sm" id="toggle-cam-btn">Cam Preview: Off</button>
      </div>
    </header>

    <nav class="subbar" aria-label="Testbench modes">
      <div class="tabs">
        <button class="tab-btn active" data-tab="benchmark" id="tab-benchmark">1. Accuracy & Drift Benchmark</button>
        <button class="tab-btn" data-tab="aac" id="tab-aac">2. AAC Board (3×3)</button>
        <button class="tab-btn" data-tab="pursuit" id="tab-pursuit">3. Smooth Pursuit (Calib-Free)</button>
        <button class="tab-btn" data-tab="lab" id="tab-lab">4. Signal & Filter Lab</button>
      </div>

      <div class="telemetry-strip">
        <span class="proximity-badge prox-idle" id="proximity-badge" title="Green when face/eyes are close enough for reliable eye-movement detection; orange when too far or not detected">
          <span class="prox-dot"></span>
          <span id="proximity-label">Distance: Idle</span>
        </span>
        <span class="telemetry-pill">FPS <span class="telemetry-value" id="tel-fps">0</span></span>
        <span class="telemetry-pill">Gaze <span class="telemetry-value" id="tel-xy">0.50, 0.50</span></span>
        <span class="telemetry-pill">Filter <span class="telemetry-value" id="tel-filter">one-euro</span></span>
        <span class="telemetry-pill">State <span class="telemetry-value" id="tel-state">Idle</span></span>
      </div>
    </nav>

    <div class="status-banner">
      <span id="status-text"></span>
      <span id="provider-privacy"></span>
    </div>

    <main class="stage">
      <!-- TAB 1: BENCHMARK -->
      <section id="panel-benchmark">
        <div class="grid-2">
          <div class="panel">
            <div class="panel-header">
              <div>
                <h2 class="panel-title">9-Point Spatial Error & Dispersion Map</h2>
                <p class="panel-desc">Dashed lines show 3×3 AAC tile boundaries. Green vectors pass 3×3 tile usability (≤ 11.5% diagonal error).</p>
              </div>
              <div class="control-group">
                <input type="text" id="run-label-input" placeholder="Run label (e.g. Glasses / Dim)" style="width: 230px;" />
                <button class="btn btn-primary" id="run-bench-btn" disabled>Run 9-Pt Test</button>
              </div>
            </div>

            <div class="kpi-row">
              <div class="kpi-box">
                <div class="kpi-label">Mean Error</div>
                <div class="kpi-num" id="kpi-error">—</div>
              </div>
              <div class="kpi-box">
                <div class="kpi-label">RMS Jitter</div>
                <div class="kpi-num" id="kpi-jitter">—</div>
              </div>
              <div class="kpi-box">
                <div class="kpi-label">Bottom Row Err</div>
                <div class="kpi-num" id="kpi-bottom">—</div>
              </div>
              <div class="kpi-box">
                <div class="kpi-label">3×3 Tile Pass</div>
                <div class="kpi-num" id="kpi-pass">—</div>
              </div>
            </div>

            <div class="bench-canvas-wrap">
              <canvas id="bench-map-canvas"></canvas>
            </div>
            <div class="provider-note" id="provider-notes-box"></div>
          </div>

          <div class="panel">
            <div class="panel-header">
              <div>
                <h2 class="panel-title">Side-by-Side Library Scorecard</h2>
                <p class="panel-desc">Saved locally in browser storage. Click any row to inspect its vector map.</p>
              </div>
              <div class="control-group">
                <button class="btn btn-secondary btn-sm" id="export-csv-btn">Export CSV</button>
                <button class="btn btn-ghost btn-sm" id="clear-runs-btn">Clear</button>
              </div>
            </div>

            <div class="table-wrap">
              <table class="score-table">
                <thead>
                  <tr>
                    <th>Engine</th>
                    <th>Label</th>
                    <th>Mean Err</th>
                    <th>Bottom</th>
                    <th>Jitter</th>
                    <th>3×3 Pass</th>
                    <th>FPS</th>
                  </tr>
                </thead>
                <tbody id="scorecard-body"></tbody>
              </table>
            </div>
          </div>
        </div>
      </section>

      <!-- TAB 2: AAC BOARD -->
      <section id="panel-aac" hidden>
        <div class="aac-shell">
          <div class="aac-message-bar">
            <div class="aac-output-text" id="aac-output-display">
              <span class="aac-output-placeholder">Look at any tile to compose and speak a message...</span>
            </div>
            <div class="control-group">
              <button class="btn btn-primary" id="aac-speak-btn">Speak</button>
              <button class="btn btn-secondary" id="aac-undo-btn">Undo</button>
              <button class="btn btn-ghost" id="aac-clear-btn">Clear</button>
            </div>
          </div>

          <div class="aac-controls-row">
            <div class="cat-pills" id="aac-cat-pills"></div>
            <div class="control-group">
              <label class="field-label" for="aac-mode-select">Trigger</label>
              <select id="aac-mode-select">
                <option value="hybrid">Hybrid (Dwell OR Wink / Space)</option>
                <option value="dwell">Dwell Only</option>
                <option value="wink-confirm">Gaze + Wink / Long-Blink Only</option>
              </select>

              <label class="field-label" for="aac-dwell-select">Dwell</label>
              <select id="aac-dwell-select">
                <option value="450">450 ms</option>
                <option value="700" selected>700 ms</option>
                <option value="950">950 ms</option>
                <option value="1200">1200 ms</option>
              </select>

              <span class="telemetry-pill" style="margin-left: 8px; font-family: var(--font-mono); font-size: 12px;">
                Hits <strong id="aac-stat-hits">0</strong> · Undos <strong id="aac-stat-undos">0</strong> · Avg <strong id="aac-stat-avg">—</strong>
              </span>
            </div>
          </div>

          <div class="aac-grid" id="aac-grid"></div>
        </div>
      </section>

      <!-- TAB 3: SMOOTH PURSUIT -->
      <section id="panel-pursuit" hidden>
        <div class="panel">
          <div class="panel-header">
            <div>
              <h2 class="panel-title">Calibration-Free Smooth Pursuit Selector</h2>
              <p class="panel-desc">Track any moving orb with your eyes for ~1 second. Selection uses trajectory correlation (r), so it works even after calibration drift.</p>
            </div>
            <button class="btn btn-secondary btn-sm" id="pursuit-reset-btn">Reset History</button>
          </div>
          <div class="pursuit-wrap">
            <canvas id="pursuit-canvas"></canvas>
          </div>
          <div class="pursuit-log">
            <span id="pursuit-status"></span>
            <span style="font-family: var(--font-mono); font-size: 12px; color: var(--ink-muted);">Threshold: r ≥ 0.74 for 650 ms</span>
          </div>
        </div>
      </section>

      <!-- TAB 4: SIGNAL & FILTER LAB -->
      <section id="panel-lab" hidden>
        <div class="grid-2">
          <div class="panel">
            <div class="panel-header">
              <div>
                <h2 class="panel-title">Raw vs. Conditioned Gaze Trail</h2>
                <p class="panel-desc">Faded terracotta = raw tracker jitter. Solid teal = filtered output after blink freeze & smoothing.</p>
              </div>
              <button class="btn btn-ghost btn-sm" id="lab-clear-btn">Clear Trail</button>
            </div>
            <div class="lab-canvas-wrap">
              <canvas id="lab-canvas"></canvas>
            </div>
            <div class="meter-row">
              <div>
                <div class="slider-head"><span>Left Eye Closure / Wink</span><span id="meter-left-val">0%</span></div>
                <div class="meter-bar-bg"><div class="meter-bar-fill" id="meter-left-fill"></div></div>
              </div>
              <div>
                <div class="slider-head"><span>Right Eye Closure / Wink</span><span id="meter-right-val">0%</span></div>
                <div class="meter-bar-bg"><div class="meter-bar-fill" id="meter-right-fill"></div></div>
              </div>
            </div>
          </div>

          <div class="panel">
            <div class="panel-header">
              <div>
                <h2 class="panel-title">Signal Conditioning Controls</h2>
                <p class="panel-desc">Tune latency vs. smoothness live across any provider.</p>
              </div>
            </div>

            <div class="slider-list">
              <div class="control-group" style="justify-content: space-between;">
                <label class="field-label" for="eye-mode-select">Eye-Gaze Coupling</label>
                <select id="eye-mode-select">
                  <option value="eye-only" selected>Pure Eye-Only (Head Still)</option>
                  <option value="eye-head">Eye + Gentle Head Assist</option>
                </select>
              </div>

              <div class="slider-item">
                <div class="slider-head"><span>Eye-Gaze Reach Gain (Edge Sensitivity)</span><span id="val-eye-gain">1.05×</span></div>
                <input type="range" id="slider-eye-gain" min="0.7" max="1.8" step="0.05" value="1.05" />
              </div>

              <div class="control-group" style="justify-content: space-between;">
                <label class="field-label" for="filter-type-select">Smoothing Filter</label>
                <select id="filter-type-select">
                  <option value="one-euro" selected>One-Euro (Velocity-Adaptive)</option>
                  <option value="kalman">Kalman (Saccade-Gated)</option>
                  <option value="ema">Exponential Moving Average</option>
                  <option value="none">None (Raw Output)</option>
                </select>
              </div>

              <div class="slider-item">
                <div class="slider-head"><span>One-Euro Min Cutoff (Fixation Smoothness)</span><span id="val-min-cutoff">0.90 Hz</span></div>
                <input type="range" id="slider-min-cutoff" min="0.2" max="3.0" step="0.05" value="0.90" />
              </div>

              <div class="slider-item">
                <div class="slider-head"><span>One-Euro Beta (Saccade Responsiveness)</span><span id="val-beta">0.08</span></div>
                <input type="range" id="slider-beta" min="0.0" max="0.5" step="0.01" value="0.08" />
              </div>

              <div class="slider-item">
                <div class="slider-head"><span>Blink Gaze-Freeze Window</span><span id="val-blink-freeze">110 ms</span></div>
                <input type="range" id="slider-blink-freeze" min="0" max="250" step="10" value="110" />
              </div>

              <div class="slider-item">
                <div class="slider-head"><span>AAC Target Magnetic Margin</span><span id="val-gravity">22 px</span></div>
                <input type="range" id="slider-gravity" min="0" max="60" step="2" value="22" />
              </div>

              <div class="slider-item">
                <div class="slider-head"><span>Min Eye Span for Green Marker (Distance)</span><span id="val-eye-span">14.5%</span></div>
                <input type="range" id="slider-eye-span" min="9" max="24" step="0.5" value="14.5" />
              </div>

              <div class="slider-item" id="sim-noise-row">
                <div class="slider-head"><span>Simulator Webcam Jitter (Mouse Sim Only)</span><span id="val-sim-noise">0.8%</span></div>
                <input type="range" id="slider-sim-noise" min="0" max="3.5" step="0.1" value="0.8" />
              </div>
            </div>
          </div>
        </div>
      </section>
    </main>

    <!-- Fullscreen 9-Point Benchmark Overlay -->
    <div class="bench-overlay" id="bench-overlay">
      <div class="bench-overlay-hud">
        <strong id="bench-hud-step">Point 1 / 9</strong>
        <span>Fixate steadily on the target circle until it moves</span>
        <button class="btn btn-ghost btn-sm" id="bench-cancel-btn">Abort</button>
      </div>
      <div class="calib-target" id="bench-target-dot">
        <svg viewBox="0 0 64 64" class="calib-ring-svg">
          <circle cx="32" cy="32" r="26" class="calib-ring-bg"></circle>
          <circle cx="32" cy="32" r="26" class="calib-ring-fg" id="bench-ring-fg"></circle>
        </svg>
        <div class="calib-core"></div>
      </div>
    </div>

    <!-- Floating Gaze Cursor & Webcam Dock -->
    <div class="gaze-cursor" id="gaze-cursor"></div>
    <div class="video-dock minimized" id="video-dock">
      <div class="video-dock-media">
        <video id="tracker-video" autoplay playsinline muted></video>
        <span class="video-dock-badge" id="video-dock-badge">Idle</span>
      </div>
      <div class="video-dock-bar">
        <span id="video-dock-label">Webcam Preview</span>
        <span id="head-pose-readout">—</span>
      </div>
    </div>
  </div>
`;

// DOM references
const providerSelect = document.querySelector<HTMLSelectElement>('#provider-select')!;
const startStopBtn = document.querySelector<HTMLButtonElement>('#start-stop-btn')!;
const calib9Btn = document.querySelector<HTMLButtonElement>('#calib-9-btn')!;
const calib5Btn = document.querySelector<HTMLButtonElement>('#calib-5-btn')!;
const toggleCursorBtn = document.querySelector<HTMLButtonElement>('#toggle-cursor-btn')!;
const toggleCamBtn = document.querySelector<HTMLButtonElement>('#toggle-cam-btn')!;
const statusText = document.querySelector<HTMLElement>('#status-text')!;
const providerPrivacy = document.querySelector<HTMLElement>('#provider-privacy')!;
const providerNotesBox = document.querySelector<HTMLElement>('#provider-notes-box')!;
const gazeCursorEl = document.querySelector<HTMLElement>('#gaze-cursor')!;
const videoDockEl = document.querySelector<HTMLElement>('#video-dock')!;
const videoDockBadgeEl = document.querySelector<HTMLElement>('#video-dock-badge')!;
const videoEl = document.querySelector<HTMLVideoElement>('#tracker-video')!;
const headPoseReadout = document.querySelector<HTMLElement>('#head-pose-readout')!;

const proximityBadgeEl = document.querySelector<HTMLElement>('#proximity-badge')!;
const proximityLabelEl = document.querySelector<HTMLElement>('#proximity-label')!;
const telFps = document.querySelector<HTMLElement>('#tel-fps')!;
const telXy = document.querySelector<HTMLElement>('#tel-xy')!;
const telFilter = document.querySelector<HTMLElement>('#tel-filter')!;
const telState = document.querySelector<HTMLElement>('#tel-state')!;

const runBenchBtn = document.querySelector<HTMLButtonElement>('#run-bench-btn')!;
const runLabelInput = document.querySelector<HTMLInputElement>('#run-label-input')!;
const benchCanvas = document.querySelector<HTMLCanvasElement>('#bench-map-canvas')!;
const scorecardBody = document.querySelector<HTMLTableSectionElement>('#scorecard-body')!;
const exportCsvBtn = document.querySelector<HTMLButtonElement>('#export-csv-btn')!;
const clearRunsBtn = document.querySelector<HTMLButtonElement>('#clear-runs-btn')!;
const benchOverlay = document.querySelector<HTMLElement>('#bench-overlay')!;
const benchHudStep = document.querySelector<HTMLElement>('#bench-hud-step')!;
const benchTargetDot = document.querySelector<HTMLElement>('#bench-target-dot')!;
const benchRingFg = document.querySelector<SVGCircleElement>('#bench-ring-fg')!;
const benchCancelBtn = document.querySelector<HTMLButtonElement>('#bench-cancel-btn')!;

const aacOutputDisplay = document.querySelector<HTMLElement>('#aac-output-display')!;
const aacCatPills = document.querySelector<HTMLElement>('#aac-cat-pills')!;
const aacGrid = document.querySelector<HTMLElement>('#aac-grid')!;
const aacModeSelect = document.querySelector<HTMLSelectElement>('#aac-mode-select')!;
const aacDwellSelect = document.querySelector<HTMLSelectElement>('#aac-dwell-select')!;
const aacSpeakBtn = document.querySelector<HTMLButtonElement>('#aac-speak-btn')!;
const aacUndoBtn = document.querySelector<HTMLButtonElement>('#aac-undo-btn')!;
const aacClearBtn = document.querySelector<HTMLButtonElement>('#aac-clear-btn')!;
const aacStatHits = document.querySelector<HTMLElement>('#aac-stat-hits')!;
const aacStatUndos = document.querySelector<HTMLElement>('#aac-stat-undos')!;
const aacStatAvg = document.querySelector<HTMLElement>('#aac-stat-avg')!;

const pursuitCanvas = document.querySelector<HTMLCanvasElement>('#pursuit-canvas')!;
const pursuitStatus = document.querySelector<HTMLElement>('#pursuit-status')!;
const pursuitResetBtn = document.querySelector<HTMLButtonElement>('#pursuit-reset-btn')!;

const labCanvas = document.querySelector<HTMLCanvasElement>('#lab-canvas')!;
const labClearBtn = document.querySelector<HTMLButtonElement>('#lab-clear-btn')!;
const filterTypeSelect = document.querySelector<HTMLSelectElement>('#filter-type-select')!;
const sliderMinCutoff = document.querySelector<HTMLInputElement>('#slider-min-cutoff')!;
const sliderBeta = document.querySelector<HTMLInputElement>('#slider-beta')!;
const sliderBlinkFreeze = document.querySelector<HTMLInputElement>('#slider-blink-freeze')!;
const sliderGravity = document.querySelector<HTMLInputElement>('#slider-gravity')!;
const sliderEyeSpan = document.querySelector<HTMLInputElement>('#slider-eye-span')!;
const sliderSimNoise = document.querySelector<HTMLInputElement>('#slider-sim-noise')!;

const BENCH_CIRC = 2 * Math.PI * 26;
benchRingFg.style.strokeDasharray = `${BENCH_CIRC}`;
benchRingFg.style.strokeDashoffset = `${BENCH_CIRC}`;

function setStatus(msg: string) {
  statusMessage = msg;
  statusText.innerHTML = `<strong>${currentProvider.meta.shortName}:</strong> ${escapeHtml(statusMessage)}`;
}

function resetProximityMarkers() {
  proximityBadgeEl.className = 'proximity-badge prox-idle';
  proximityLabelEl.textContent = 'Distance: Idle';
  gazeCursorEl.classList.remove('prox-green', 'prox-orange');
  videoDockEl.classList.remove('prox-green', 'prox-orange');
  videoDockBadgeEl.className = 'video-dock-badge';
  videoDockBadgeEl.textContent = 'Idle';
}

function updateProximityMarkers(frame: ProcessedGazeFrame) {
  const isGreen = frame.isCloseEnough;
  const spanPct = frame.smoothedEyeSpanRatio > 0 ? Math.round(frame.smoothedEyeSpanRatio * 100) : 0;

  const badgeText = isGreen
    ? spanPct > 0
      ? `Close Enough (${spanPct}%)`
      : 'Close Enough'
    : frame.proximityStatus === 'no-face'
      ? 'Move Closer · No Face'
      : spanPct > 0
        ? `Move Closer (${spanPct}%)`
        : 'Move Closer';

  const shortDockText = isGreen ? 'Close Enough' : frame.proximityStatus === 'no-face' ? 'No Face' : 'Move Closer';
  const cls = isGreen ? 'prox-green' : 'prox-orange';

  proximityBadgeEl.className = `proximity-badge ${cls}`;
  proximityLabelEl.textContent = badgeText;

  gazeCursorEl.classList.toggle('prox-green', isGreen);
  gazeCursorEl.classList.toggle('prox-orange', !isGreen);

  videoDockEl.classList.toggle('prox-green', isGreen);
  videoDockEl.classList.toggle('prox-orange', !isGreen);
  videoDockBadgeEl.className = `video-dock-badge ${cls}`;
  videoDockBadgeEl.textContent = shortDockText;

  // Also mirror live green/orange marker inside the guided calibration HUD if open
  const calibBadge = document.getElementById('calib-proximity-badge');
  const calibLabel = document.getElementById('calib-proximity-label');
  if (calibBadge && calibLabel) {
    calibBadge.className = `proximity-badge ${cls}`;
    calibLabel.textContent = badgeText;
  }
}

function updateProviderMetaDisplay() {
  const m = currentProvider.meta;
  providerPrivacy.textContent = `${m.category} · ${m.privacy}`;
  providerNotesBox.textContent = m.notes;
  const simRow = document.querySelector<HTMLElement>('#sim-noise-row');
  if (simRow) simRow.style.display = m.id === 'mouse-sim' ? 'flex' : 'none';
  setStatus(statusMessage);
}

// Benchmark controller
const benchController = new AccuracyBenchmarkController(
  (target) => {
    if (!target) {
      benchOverlay.classList.remove('visible');
      return;
    }
    benchOverlay.classList.add('visible');
    benchHudStep.textContent = `Point ${target.index + 1} / ${target.total} (${target.label})`;
    benchTargetDot.style.left = `${target.x * 100}%`;
    benchTargetDot.style.top = `${target.y * 100}%`;
    benchRingFg.style.strokeDashoffset = `${BENCH_CIRC * (1 - target.progress)}`;
    benchTargetDot.classList.toggle('is-collecting', target.progress > 0);
  },
  (run) => {
    savedRuns = saveBenchmarkRun(run);
    selectedRun = run;
    renderBenchmarkResults();
    setStatus(
      `Benchmark complete — Mean Error ${run.meanErrorPct.toFixed(1)}%, Bottom Row ${run.bottomRowErrorPct.toFixed(1)}%, 3×3 Pass ${run.tile3x3PassRate.toFixed(0)}%`,
    );
  },
);

// Start / Stop Provider
async function startTracking() {
  startStopBtn.disabled = true;
  startStopBtn.textContent = 'Starting...';
  pipeline.resetFilters();
  aacEngine.reset();
  pursuitEngine.reset();
  trailBuffer.length = 0;

  try {
    await currentProvider.start(
      videoEl,
      (rawFrame) => {
        const frame = pipeline.process(rawFrame);
        latestFrame = frame;
        onProcessedFrame(frame);
      },
      (msg) => setStatus(msg),
    );
    isTracking = true;
    if (currentProvider.meta.id !== 'mouse-sim') {
      showCameraPreview = true;
      toggleCamBtn.textContent = 'Cam Preview: On';
      videoDockEl.classList.remove('minimized');
    }
    startStopBtn.textContent = 'Stop Tracking';
    startStopBtn.classList.remove('btn-primary');
    startStopBtn.classList.add('btn-danger');
    calib9Btn.disabled = !currentProvider.meta.supportsExternalCalibration;
    calib5Btn.disabled = !currentProvider.meta.supportsExternalCalibration;
    runBenchBtn.disabled = false;
    telState.textContent = 'Live';
  } catch (err) {
    isTracking = false;
    setStatus(`Failed to start: ${err instanceof Error ? err.message : String(err)}`);
    startStopBtn.textContent = 'Start Tracking';
    startStopBtn.classList.remove('btn-danger');
    startStopBtn.classList.add('btn-primary');
  } finally {
    startStopBtn.disabled = false;
  }
}

async function stopTracking() {
  benchController.stop();
  await currentProvider.stop();
  videoEl.srcObject = null;
  isTracking = false;
  latestFrame = null;
  startStopBtn.textContent = 'Start Tracking';
  startStopBtn.classList.remove('btn-danger');
  startStopBtn.classList.add('btn-primary');
  calib9Btn.disabled = true;
  calib5Btn.disabled = true;
  runBenchBtn.disabled = true;
  telState.textContent = 'Idle';
  telFps.textContent = '0';
  gazeCursorEl.style.transform = 'translate3d(-100px, -100px, 0)';
  resetProximityMarkers();
  setStatus('Tracking stopped.');
}

// Frame processing
let spaceTriggerPending = false;

function onProcessedFrame(frame: ProcessedGazeFrame) {
  updateProximityMarkers(frame);

  // Proximity-only heartbeat (e.g. no face detected or pre-calibration WebGazer)
  if (frame.hasGaze === false || frame.proximityStatus === 'no-face') {
    telState.textContent = frame.proximityStatus === 'no-face' ? 'No Face' : 'Calibrate';
    return;
  }

  const pxX = frame.x * window.innerWidth;
  const pxY = frame.y * window.innerHeight;

  // Floating gaze cursor
  if (showCursor) {
    gazeCursorEl.style.transform = `translate3d(${pxX.toFixed(1)}px, ${pxY.toFixed(1)}px, 0)`;
    gazeCursorEl.classList.toggle('is-frozen', frame.frozenByBlink);
  }

  // Telemetry strip
  telFps.textContent = `${frame.fps}`;
  telXy.textContent = `${frame.x.toFixed(2)}, ${frame.y.toFixed(2)}`;
  if (frame.headPose) {
    headPoseReadout.textContent = `Y:${frame.headPose.yaw.toFixed(0)}° P:${frame.headPose.pitch.toFixed(0)}°`;
  } else {
    headPoseReadout.textContent = '—';
  }
  telState.textContent = frame.frozenByBlink
    ? 'Blink Freeze'
    : frame.triggerSource
      ? `Trigger (${frame.triggerSource})`
      : !frame.isCloseEnough
        ? 'Too Far'
        : 'Live';

  // Feed active benchmark
  if (benchController.isRunning) {
    benchController.feedFrame(frame);
    return;
  }

  const triggerNow = frame.triggerPulse || spaceTriggerPending;
  spaceTriggerPending = false;

  // Mode-specific updates
  if (currentTab === 'aac') {
    updateAacInteraction(frame, pxX, pxY, triggerNow);
  } else if (currentTab === 'lab') {
    trailBuffer.push({
      rawX: frame.rawX,
      rawY: frame.rawY,
      x: frame.x,
      y: frame.y,
      t: frame.timestampMs,
    });
    if (trailBuffer.length > 90) trailBuffer.shift();
    updateLabMeters(frame);
  }
}

// Animation loop for smooth pursuit & signal lab canvas
function uiRenderLoop(now: number) {
  if (currentTab === 'pursuit') {
    const gx = latestFrame ? latestFrame.x : 0.5;
    const gy = latestFrame ? latestFrame.y : 0.5;
    const isBlink = latestFrame ? latestFrame.isBlink : false;
    pursuitEngine.step(pursuitCanvas, now, gx, gy, isBlink, (opt, score) => {
      pursuitLastSelection = `Selected "${opt.label}" (r = ${score.toFixed(2)}) — "${opt.spoken}"`;
      pursuitStatus.textContent = pursuitLastSelection;
      speakPhrase(opt.spoken);
    });
  } else if (currentTab === 'lab') {
    drawLabCanvas();
  }
  requestAnimationFrame(uiRenderLoop);
}

// AAC Board Rendering & Interaction
function renderAacBoard() {
  aacCatPills.innerHTML = AAC_CATEGORIES.map(
    (cat, idx) =>
      `<button class="cat-pill ${idx === activeCategoryIdx ? 'active' : ''}" data-cat="${idx}">${cat.name}</button>`,
  ).join('');

  const cat = AAC_CATEGORIES[activeCategoryIdx];
  aacGrid.innerHTML = cat.tiles
    .map(
      (tile) => `
      <button class="aac-tile tone-${tile.tone ?? 'default'}" data-tile-id="${tile.id}" id="aac-tile-${tile.id}">
        <span class="aac-tile-label">${escapeHtml(tile.label)}</span>
        ${tile.hint ? `<span class="aac-tile-hint">${escapeHtml(tile.hint)}</span>` : ''}
        <div class="aac-dwell-bar"></div>
      </button>
    `,
    )
    .join('');

  aacCatPills.querySelectorAll<HTMLButtonElement>('.cat-pill').forEach((btn) => {
    btn.addEventListener('click', () => {
      activeCategoryIdx = Number(btn.dataset.cat);
      aacEngine.reset();
      renderAacBoard();
    });
  });

  // Also allow direct click for switch-access / testing
  aacGrid.querySelectorAll<HTMLButtonElement>('.aac-tile').forEach((btn) => {
    btn.addEventListener('click', () => {
      const id = btn.dataset.tileId!;
      activateAacTile(id, btn);
    });
  });
}

function updateAacInteraction(frame: ProcessedGazeFrame, pxX: number, pxY: number, triggerPulse: boolean) {
  const tileEls = Array.from(aacGrid.querySelectorAll<HTMLButtonElement>('.aac-tile'));
  const tileRects = tileEls.map((el) => ({
    id: el.dataset.tileId!,
    rect: el.getBoundingClientRect(),
  }));

  const state = aacEngine.update({
    nowMs: frame.timestampMs,
    gazePxX: pxX,
    gazePxY: pxY,
    tileRects,
    dwellMs,
    mode: aacSelectionMode,
    triggerPulse,
    gravityPaddingPx: gravityPx,
  });

  for (const el of tileEls) {
    const id = el.dataset.tileId!;
    const bar = el.querySelector<HTMLElement>('.aac-dwell-bar')!;
    const isHovered = id === state.hoveredTileId;
    el.classList.toggle('gaze-hover', isHovered);
    bar.style.width = isHovered ? `${(state.progress * 100).toFixed(1)}%` : '0%';
  }

  if (state.activatedTileId) {
    const btn = tileEls.find((el) => el.dataset.tileId === state.activatedTileId);
    activateAacTile(state.activatedTileId, btn);
  }
}

function activateAacTile(tileId: string, tileEl?: HTMLButtonElement) {
  const cat = AAC_CATEGORIES[activeCategoryIdx];
  const tile = cat.tiles.find((t) => t.id === tileId);
  if (!tile) return;

  const now = performance.now();
  if (lastTileSelectMs > 0) {
    const dt = (now - lastTileSelectMs) / 1000;
    if (dt < 20) aacSelectDurations.push(dt);
  }
  lastTileSelectMs = now;
  aacSelectionCount += 1;

  composedPhrases.push(tile.spoken);
  renderComposedOutput();
  speakPhrase(tile.spoken);

  // Soft implicit recalibration anchor at the confirmed tile center
  if (tileEl && isTracking && currentProvider.addImplicitAnchor) {
    const r = tileEl.getBoundingClientRect();
    const cx = (r.left + r.width / 2) / Math.max(window.innerWidth, 1);
    const cy = (r.top + r.height / 2) / Math.max(window.innerHeight, 1);
    currentProvider.addImplicitAnchor(cx, cy);
  }

  if (tileEl) {
    tileEl.classList.add('gaze-flash');
    window.setTimeout(() => tileEl.classList.remove('gaze-flash'), 280);
  }

  updateAacStats();
}

function renderComposedOutput() {
  if (composedPhrases.length === 0) {
    aacOutputDisplay.innerHTML =
      '<span class="aac-output-placeholder">Look at any tile to compose and speak a message...</span>';
  } else {
    aacOutputDisplay.textContent = composedPhrases.join(' ');
  }
}

function updateAacStats() {
  aacStatHits.textContent = `${aacSelectionCount}`;
  aacStatUndos.textContent = `${aacUndoCount}`;
  if (aacSelectDurations.length > 0) {
    const avg = aacSelectDurations.reduce((a, b) => a + b, 0) / aacSelectDurations.length;
    aacStatAvg.textContent = `${avg.toFixed(1)}s`;
  } else {
    aacStatAvg.textContent = '—';
  }
}

// Benchmark Rendering
function renderBenchmarkResults() {
  const kpiErr = document.querySelector<HTMLElement>('#kpi-error')!;
  const kpiJitter = document.querySelector<HTMLElement>('#kpi-jitter')!;
  const kpiBottom = document.querySelector<HTMLElement>('#kpi-bottom')!;
  const kpiPass = document.querySelector<HTMLElement>('#kpi-pass')!;

  if (selectedRun) {
    kpiErr.textContent = `${selectedRun.meanErrorPct.toFixed(1)}%`;
    kpiErr.className = `kpi-num ${gradeError(selectedRun.meanErrorPct)}`;

    kpiJitter.textContent = `${selectedRun.rmsJitterPct.toFixed(2)}%`;
    kpiJitter.className = `kpi-num ${selectedRun.rmsJitterPct <= 1.2 ? 'good' : selectedRun.rmsJitterPct <= 2.4 ? 'warn' : 'bad'}`;

    kpiBottom.textContent = `${selectedRun.bottomRowErrorPct.toFixed(1)}%`;
    kpiBottom.className = `kpi-num ${gradeError(selectedRun.bottomRowErrorPct)}`;

    kpiPass.textContent = `${selectedRun.tile3x3PassRate.toFixed(0)}%`;
    kpiPass.className = `kpi-num ${selectedRun.tile3x3PassRate >= 78 ? 'good' : selectedRun.tile3x3PassRate >= 55 ? 'warn' : 'bad'}`;
  } else {
    kpiErr.textContent = '—';
    kpiErr.className = 'kpi-num';
    kpiJitter.textContent = '—';
    kpiJitter.className = 'kpi-num';
    kpiBottom.textContent = '—';
    kpiBottom.className = 'kpi-num';
    kpiPass.textContent = '—';
    kpiPass.className = 'kpi-num';
  }

  drawAccuracyMap(benchCanvas, selectedRun);

  if (savedRuns.length === 0) {
    scorecardBody.innerHTML = `<tr><td colspan="7" style="text-align:center; color: var(--ink-muted); padding: 20px;">No benchmark runs recorded yet. Start a tracker and run the 9-Pt Test.</td></tr>`;
    return;
  }

  scorecardBody.innerHTML = savedRuns
    .map(
      (r) => `
      <tr data-run-id="${r.id}" style="cursor:pointer; ${selectedRun?.id === r.id ? 'background: var(--teal-soft);' : ''}">
        <td><strong>${escapeHtml(r.providerName)}</strong></td>
        <td>${escapeHtml(r.runLabel || r.filterType)}</td>
        <td class="mono">${r.meanErrorPct.toFixed(1)}%</td>
        <td class="mono">${r.bottomRowErrorPct.toFixed(1)}%</td>
        <td class="mono">${r.rmsJitterPct.toFixed(2)}%</td>
        <td class="mono">${r.tile3x3PassRate.toFixed(0)}%</td>
        <td class="mono">${r.avgFps.toFixed(0)}</td>
      </tr>
    `,
    )
    .join('');

  scorecardBody.querySelectorAll<HTMLTableRowElement>('tr[data-run-id]').forEach((tr) => {
    tr.addEventListener('click', () => {
      const id = tr.dataset.runId;
      selectedRun = savedRuns.find((r) => r.id === id) ?? null;
      renderBenchmarkResults();
    });
  });
}

function gradeError(errPct: number): string {
  if (errPct <= 8.5) return 'good';
  if (errPct <= 13.5) return 'warn';
  return 'bad';
}

// Signal Lab Canvas & Blendshape Meters
function updateLabMeters(frame: ProcessedGazeFrame) {
  const l = Math.round((frame.leftBlinkScore ?? (frame.isBlink ? 1 : 0)) * 100);
  const r = Math.round((frame.rightBlinkScore ?? (frame.isBlink ? 1 : 0)) * 100);
  const lVal = document.querySelector<HTMLElement>('#meter-left-val');
  const rVal = document.querySelector<HTMLElement>('#meter-right-val');
  const lFill = document.querySelector<HTMLElement>('#meter-left-fill');
  const rFill = document.querySelector<HTMLElement>('#meter-right-fill');
  if (lVal) lVal.textContent = `${l}%`;
  if (rVal) rVal.textContent = `${r}%`;
  if (lFill) lFill.style.width = `${l}%`;
  if (rFill) rFill.style.width = `${r}%`;
}

function drawLabCanvas() {
  const ctx = labCanvas.getContext('2d');
  if (!ctx) return;

  const dpr = window.devicePixelRatio || 1;
  const rect = labCanvas.getBoundingClientRect();
  const w = Math.max(300, Math.floor(rect.width));
  const h = Math.max(200, Math.floor(rect.height));
  if (labCanvas.width !== w * dpr || labCanvas.height !== h * dpr) {
    labCanvas.width = w * dpr;
    labCanvas.height = h * dpr;
  }

  ctx.save();
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, w, h);

  // Reference crosshair
  ctx.strokeStyle = 'rgba(20, 24, 31, 0.08)';
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(w / 2, 0);
  ctx.lineTo(w / 2, h);
  ctx.moveTo(0, h / 2);
  ctx.lineTo(w, h / 2);
  ctx.stroke();

  if (trailBuffer.length < 2) {
    ctx.fillStyle = '#55606e';
    ctx.font = '500 13px "Plus Jakarta Sans", system-ui, sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText('Start tracking to compare raw jitter (terracotta) vs. filtered trajectory (teal)', w / 2, h / 2);
    ctx.restore();
    return;
  }

  // Raw path
  ctx.strokeStyle = 'rgba(194, 59, 43, 0.42)';
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  trailBuffer.forEach((pt, i) => {
    const x = pt.rawX * w;
    const y = pt.rawY * h;
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.stroke();

  // Filtered path
  ctx.strokeStyle = '#0d7a72';
  ctx.lineWidth = 2.6;
  ctx.beginPath();
  trailBuffer.forEach((pt, i) => {
    const x = pt.x * w;
    const y = pt.y * h;
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.stroke();

  // Latest dots
  const last = trailBuffer[trailBuffer.length - 1];
  ctx.fillStyle = 'rgba(194, 59, 43, 0.75)';
  ctx.beginPath();
  ctx.arc(last.rawX * w, last.rawY * h, 4, 0, Math.PI * 2);
  ctx.fill();

  ctx.fillStyle = '#0d7a72';
  ctx.beginPath();
  ctx.arc(last.x * w, last.y * h, 6, 0, Math.PI * 2);
  ctx.fill();

  ctx.restore();
}

// Event Listeners
const eyeModeSelect = document.querySelector<HTMLSelectElement>('#eye-mode-select')!;
const sliderEyeGain = document.querySelector<HTMLInputElement>('#slider-eye-gain')!;

function applyEyeTuningToProvider() {
  currentProvider.setEyeOnlyMode?.(eyeModeSelect.value === 'eye-only');
  currentProvider.setSensitivityGain?.(Number(sliderEyeGain.value));
}

providerSelect.addEventListener('change', async () => {
  const wasTracking = isTracking;
  if (wasTracking) await stopTracking();
  currentProvider = createProvider(providerSelect.value as ProviderId);
  applyEyeTuningToProvider();
  statusMessage = `Selected ${currentProvider.meta.name}. Click Start Tracking to test.`;
  updateProviderMetaDisplay();
});

eyeModeSelect.addEventListener('change', () => {
  applyEyeTuningToProvider();
  if (isTracking && currentProvider.meta.id === 'mediapipe-iris') {
    setStatus(
      eyeModeSelect.value === 'eye-only'
        ? 'Switched to Pure Eye-Only mode — run 9-pt calibration while holding your head still'
        : 'Switched to Eye + Gentle Head Assist — run 9-pt calibration to re-fit',
    );
  }
});

sliderEyeGain.addEventListener('input', () => {
  const gain = Number(sliderEyeGain.value);
  document.querySelector<HTMLElement>('#val-eye-gain')!.textContent = `${gain.toFixed(2)}×`;
  currentProvider.setSensitivityGain?.(gain);
});

startStopBtn.addEventListener('click', () => {
  if (isTracking) {
    void stopTracking();
  } else {
    applyEyeTuningToProvider();
    void startTracking();
  }
});

calib9Btn.addEventListener('click', async () => {
  if (!isTracking) return;
  const ok = await runGuidedCalibration(currentProvider, CALIB_POINTS_9, {
    onProgress: (m) => setStatus(m),
    getHeadPose: () => latestFrame?.headPose,
    coachHeadStillness: currentProvider.meta.id !== 'mediapipe-head',
  });
  if (ok) setStatus('9-point pure eye-gaze calibration complete. Test moving ONLY your eyes!');
});

calib5Btn.addEventListener('click', async () => {
  if (!isTracking) return;
  const ok = await runGuidedCalibration(currentProvider, CALIB_POINTS_5, {
    onProgress: (m) => setStatus(m),
    getHeadPose: () => latestFrame?.headPose,
    coachHeadStillness: currentProvider.meta.id !== 'mediapipe-head',
  });
  if (ok) setStatus('Quick 5-point calibration complete.');
});

toggleCursorBtn.addEventListener('click', () => {
  showCursor = !showCursor;
  toggleCursorBtn.textContent = `Cursor: ${showCursor ? 'On' : 'Off'}`;
  gazeCursorEl.classList.toggle('hidden', !showCursor);
});

toggleCamBtn.addEventListener('click', () => {
  showCameraPreview = !showCameraPreview;
  toggleCamBtn.textContent = `Cam Preview: ${showCameraPreview ? 'On' : 'Off'}`;
  videoDockEl.classList.toggle('minimized', !showCameraPreview);
});

// Tabs
document.querySelectorAll<HTMLButtonElement>('.tab-btn').forEach((btn) => {
  btn.addEventListener('click', () => {
    const nextTab = btn.dataset.tab as TabId;
    currentTab = nextTab;
    document.querySelectorAll('.tab-btn').forEach((b) => b.classList.toggle('active', b === btn));
    (['benchmark', 'aac', 'pursuit', 'lab'] as TabId[]).forEach((t) => {
      const el = document.querySelector<HTMLElement>(`#panel-${t}`);
      if (el) el.hidden = t !== nextTab;
    });
    if (nextTab === 'benchmark') renderBenchmarkResults();
    if (nextTab === 'pursuit') pursuitEngine.reset();
  });
});

// Benchmark controls
runBenchBtn.addEventListener('click', () => {
  if (!isTracking) return;
  benchController.start({
    providerId: currentProvider.meta.id,
    providerName: currentProvider.meta.shortName,
    filterType: pipeline.getConfig().filterType,
    runLabel: runLabelInput.value.trim() || pipeline.getConfig().filterType,
  });
});

benchCancelBtn.addEventListener('click', () => {
  benchController.stop();
  setStatus('Benchmark aborted.');
});

exportCsvBtn.addEventListener('click', () => {
  if (savedRuns.length === 0) return;
  const csv = exportRunsCsv(savedRuns);
  const blob = new Blob([csv], { type: 'text/csv;charset=utf-8;' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = `gazebench-results-${new Date().toISOString().slice(0, 10)}.csv`;
  a.click();
  URL.revokeObjectURL(url);
});

clearRunsBtn.addEventListener('click', () => {
  clearSavedRuns();
  savedRuns = [];
  selectedRun = null;
  renderBenchmarkResults();
});

// AAC controls
aacModeSelect.addEventListener('change', () => {
  aacSelectionMode = aacModeSelect.value as AacSelectionMode;
  aacEngine.reset();
});

aacDwellSelect.addEventListener('change', () => {
  dwellMs = Number(aacDwellSelect.value);
});

aacSpeakBtn.addEventListener('click', () => {
  if (composedPhrases.length > 0) speakPhrase(composedPhrases.join(' '));
});

aacUndoBtn.addEventListener('click', () => {
  if (composedPhrases.length > 0) {
    composedPhrases.pop();
    aacUndoCount += 1;
    renderComposedOutput();
    updateAacStats();
  }
});

aacClearBtn.addEventListener('click', () => {
  composedPhrases = [];
  renderComposedOutput();
});

// Spacebar switch trigger for AAC testing
window.addEventListener('keydown', (e) => {
  if (e.code === 'Space' && currentTab === 'aac' && !(e.target instanceof HTMLInputElement)) {
    e.preventDefault();
    spaceTriggerPending = true;
  }
});

// Smooth pursuit reset
pursuitResetBtn.addEventListener('click', () => {
  pursuitEngine.reset();
  pursuitStatus.textContent = 'Trajectory buffer cleared — track any moving orb smoothly.';
});

// Signal lab controls
labClearBtn.addEventListener('click', () => {
  trailBuffer.length = 0;
});

filterTypeSelect.addEventListener('change', () => {
  const ft = filterTypeSelect.value as FilterType;
  pipeline.updateConfig({ filterType: ft });
  telFilter.textContent = ft;
});

sliderMinCutoff.addEventListener('input', () => {
  const v = Number(sliderMinCutoff.value);
  pipeline.updateConfig({ minCutoff: v });
  document.querySelector<HTMLElement>('#val-min-cutoff')!.textContent = `${v.toFixed(2)} Hz`;
});

sliderBeta.addEventListener('input', () => {
  const v = Number(sliderBeta.value);
  pipeline.updateConfig({ beta: v });
  document.querySelector<HTMLElement>('#val-beta')!.textContent = `${v.toFixed(2)}`;
});

sliderBlinkFreeze.addEventListener('input', () => {
  const v = Number(sliderBlinkFreeze.value);
  pipeline.updateConfig({ blinkFreezeEnabled: v > 0, blinkFreezeMs: v });
  document.querySelector<HTMLElement>('#val-blink-freeze')!.textContent = v > 0 ? `${v} ms` : 'Off';
});

sliderGravity.addEventListener('input', () => {
  gravityPx = Number(sliderGravity.value);
  document.querySelector<HTMLElement>('#val-gravity')!.textContent = `${gravityPx} px`;
});

sliderEyeSpan.addEventListener('input', () => {
  const pct = Number(sliderEyeSpan.value);
  pipeline.updateConfig({ minEyeSpanRatio: pct / 100 });
  document.querySelector<HTMLElement>('#val-eye-span')!.textContent = `${pct.toFixed(1)}%`;
});

sliderSimNoise.addEventListener('input', () => {
  const pct = Number(sliderSimNoise.value);
  document.querySelector<HTMLElement>('#val-sim-noise')!.textContent = `${pct.toFixed(1)}%`;
  if (currentProvider instanceof MouseSimProvider) {
    currentProvider.setNoiseLevel(pct / 100);
  }
});

window.addEventListener('resize', () => {
  if (currentTab === 'benchmark') drawAccuracyMap(benchCanvas, selectedRun);
});

function escapeHtml(s: string): string {
  return s
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

// Initial paint
pursuitStatus.textContent = pursuitLastSelection;
updateProviderMetaDisplay();
renderAacBoard();
renderBenchmarkResults();
requestAnimationFrame(uiRenderLoop);
