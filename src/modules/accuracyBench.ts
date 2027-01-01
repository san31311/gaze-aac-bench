import type { ProcessedGazeFrame } from '../filters/signalPipeline';
import type { ProviderId } from '../providers/types';

export interface TargetMeasurement {
  label: string;
  region: 'center' | 'top' | 'middle' | 'bottom';
  targetX: number;
  targetY: number;
  meanX: number;
  meanY: number;
  errorPct: number;     // Euclidean error as % of screen diagonal
  rawErrorPct: number;
  rmsJitterPct: number; // Sample-to-sample dispersion (precision)
  sampleCount: number;
}

export interface BenchmarkRun {
  id: string;
  timestampIso: string;
  providerId: ProviderId;
  providerName: string;
  filterType: string;
  runLabel: string;
  meanErrorPct: number;
  rawErrorPct: number;
  rmsJitterPct: number;
  centerErrorPct: number;
  bottomRowErrorPct: number;
  avgFps: number;
  avgLatencyMs: number;
  tile3x3PassRate: number; // % of targets landing inside a 3x3 AAC tile tolerance (~16% screen)
  targets: TargetMeasurement[];
}

const BENCH_TARGETS: Array<{ x: number; y: number; label: string; region: TargetMeasurement['region'] }> = [
  { x: 0.14, y: 0.16, label: 'TL', region: 'top' },
  { x: 0.50, y: 0.16, label: 'TC', region: 'top' },
  { x: 0.86, y: 0.16, label: 'TR', region: 'top' },
  { x: 0.14, y: 0.50, label: 'ML', region: 'middle' },
  { x: 0.50, y: 0.50, label: 'C', region: 'center' },
  { x: 0.86, y: 0.50, label: 'MR', region: 'middle' },
  { x: 0.14, y: 0.84, label: 'BL', region: 'bottom' },
  { x: 0.50, y: 0.84, label: 'BC', region: 'bottom' },
  { x: 0.86, y: 0.84, label: 'BR', region: 'bottom' },
];

const STORAGE_KEY = 'gaze_aac_bench_runs_v1';

export function loadSavedRuns(): BenchmarkRun[] {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

export function saveBenchmarkRun(run: BenchmarkRun): BenchmarkRun[] {
  const existing = loadSavedRuns();
  const next = [run, ...existing].slice(0, 30);
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(next));
  } catch {
    // ignore quota errors
  }
  return next;
}

export function clearSavedRuns() {
  localStorage.removeItem(STORAGE_KEY);
}

export function exportRunsCsv(runs: BenchmarkRun[]): string {
  const headers = [
    'timestamp',
    'provider',
    'filter',
    'run_label',
    'mean_error_pct',
    'raw_error_pct',
    'rms_jitter_pct',
    'center_error_pct',
    'bottom_row_error_pct',
    'tile_3x3_pass_pct',
    'avg_fps',
    'avg_latency_ms',
  ];
  const rows = runs.map((r) =>
    [
      r.timestampIso,
      `"${r.providerName}"`,
      r.filterType,
      `"${r.runLabel}"`,
      r.meanErrorPct.toFixed(2),
      r.rawErrorPct.toFixed(2),
      r.rmsJitterPct.toFixed(2),
      r.centerErrorPct.toFixed(2),
      r.bottomRowErrorPct.toFixed(2),
      r.tile3x3PassRate.toFixed(0),
      r.avgFps.toFixed(1),
      r.avgLatencyMs.toFixed(1),
    ].join(','),
  );
  return [headers.join(','), ...rows].join('\n');
}

export class AccuracyBenchmarkController {
  private running = false;
  private currentIdx = 0;
  private phaseStartMs = 0;
  private samples: ProcessedGazeFrame[] = [];
  private results: TargetMeasurement[] = [];
  private rafId: number | null = null;
  private activeFrame: ProcessedGazeFrame | null = null;

  private readonly SETTLE_MS = 450;
  private readonly MEASURE_MS = 1150;

  private onUpdateTarget: (
    target: { x: number; y: number; label: string; index: number; total: number; progress: number } | null,
  ) => void;
  private onComplete: (run: BenchmarkRun) => void;

  private runMeta: {
    providerId: ProviderId;
    providerName: string;
    filterType: string;
    runLabel: string;
  } | null = null;

  constructor(
    onUpdateTarget: AccuracyBenchmarkController['onUpdateTarget'],
    onComplete: AccuracyBenchmarkController['onComplete'],
  ) {
    this.onUpdateTarget = onUpdateTarget;
    this.onComplete = onComplete;
  }

  get isRunning(): boolean {
    return this.running;
  }

  start(meta: { providerId: ProviderId; providerName: string; filterType: string; runLabel: string }) {
    this.stop();
    this.runMeta = meta;
    this.running = true;
    this.currentIdx = 0;
    this.samples = [];
    this.results = [];
    this.phaseStartMs = performance.now();

    const tick = (now: number) => {
      if (!this.running) return;
      const target = BENCH_TARGETS[this.currentIdx];
      const elapsed = now - this.phaseStartMs;

      let progress = 0;
      if (elapsed >= this.SETTLE_MS) {
        progress = Math.min(1, (elapsed - this.SETTLE_MS) / this.MEASURE_MS);
        if (this.activeFrame && !this.activeFrame.isBlink) {
          this.samples.push(this.activeFrame);
        }
      }

      this.onUpdateTarget({
        x: target.x,
        y: target.y,
        label: target.label,
        index: this.currentIdx,
        total: BENCH_TARGETS.length,
        progress,
      });

      if (elapsed >= this.SETTLE_MS + this.MEASURE_MS) {
        this.results.push(summarizeTarget(target, this.samples));
        this.samples = [];
        this.currentIdx += 1;
        this.phaseStartMs = now;

        if (this.currentIdx >= BENCH_TARGETS.length) {
          this.finalize();
          return;
        }
      }

      this.rafId = requestAnimationFrame(tick);
    };

    this.rafId = requestAnimationFrame(tick);
  }

  feedFrame(frame: ProcessedGazeFrame) {
    this.activeFrame = frame;
  }

  stop() {
    this.running = false;
    if (this.rafId !== null) {
      cancelAnimationFrame(this.rafId);
      this.rafId = null;
    }
    this.onUpdateTarget(null);
  }

  private finalize() {
    const meta = this.runMeta!;
    const targets = this.results;
    this.stop();

    const mean = (arr: number[]) => (arr.length ? arr.reduce((a, b) => a + b, 0) / arr.length : 0);

    const meanErrorPct = mean(targets.map((t) => t.errorPct));
    const rawErrorPct = mean(targets.map((t) => t.rawErrorPct));
    const rmsJitterPct = mean(targets.map((t) => t.rmsJitterPct));
    const centerTargets = targets.filter((t) => t.region === 'center');
    const bottomTargets = targets.filter((t) => t.region === 'bottom');
    const centerErrorPct = mean(centerTargets.map((t) => t.errorPct));
    const bottomRowErrorPct = mean(bottomTargets.map((t) => t.errorPct));

    // A 3x3 AAC tile has radius ~15% of width/height -> ~12% diagonal tolerance
    const passCount = targets.filter((t) => t.errorPct <= 11.5).length;
    const tile3x3PassRate = (passCount / Math.max(targets.length, 1)) * 100;

    const avgFps = this.activeFrame?.fps ?? 0;
    const avgLatencyMs = this.activeFrame?.latencyMs ?? 0;

    const run: BenchmarkRun = {
      id: `run_${Date.now()}`,
      timestampIso: new Date().toISOString(),
      providerId: meta.providerId,
      providerName: meta.providerName,
      filterType: meta.filterType,
      runLabel: meta.runLabel,
      meanErrorPct,
      rawErrorPct,
      rmsJitterPct,
      centerErrorPct,
      bottomRowErrorPct,
      avgFps,
      avgLatencyMs,
      tile3x3PassRate,
      targets,
    };

    this.onComplete(run);
  }
}

function summarizeTarget(
  target: { x: number; y: number; label: string; region: TargetMeasurement['region'] },
  samples: ProcessedGazeFrame[],
): TargetMeasurement {
  if (samples.length === 0) {
    return {
      label: target.label,
      region: target.region,
      targetX: target.x,
      targetY: target.y,
      meanX: 0.5,
      meanY: 0.5,
      errorPct: 50,
      rawErrorPct: 50,
      rmsJitterPct: 0,
      sampleCount: 0,
    };
  }

  const meanX = samples.reduce((s, f) => s + f.x, 0) / samples.length;
  const meanY = samples.reduce((s, f) => s + f.y, 0) / samples.length;
  const rawMeanX = samples.reduce((s, f) => s + f.rawX, 0) / samples.length;
  const rawMeanY = samples.reduce((s, f) => s + f.rawY, 0) / samples.length;

  // Normalized to viewport diagonal (sqrt(2)) so percentage is intuitive
  const diag = Math.SQRT2;
  const errorPct = (Math.hypot(meanX - target.x, meanY - target.y) / diag) * 100;
  const rawErrorPct = (Math.hypot(rawMeanX - target.x, rawMeanY - target.y) / diag) * 100;

  let sqDiffSum = 0;
  for (let i = 1; i < samples.length; i++) {
    const dx = samples[i].x - samples[i - 1].x;
    const dy = samples[i].y - samples[i - 1].y;
    sqDiffSum += dx * dx + dy * dy;
  }
  const rmsJitterPct =
    samples.length > 1 ? (Math.sqrt(sqDiffSum / (samples.length - 1)) / diag) * 100 : 0;

  return {
    label: target.label,
    region: target.region,
    targetX: target.x,
    targetY: target.y,
    meanX,
    meanY,
    errorPct,
    rawErrorPct,
    rmsJitterPct,
    sampleCount: samples.length,
  };
}

export function drawAccuracyMap(canvas: HTMLCanvasElement, run: BenchmarkRun | null) {
  const ctx = canvas.getContext('2d');
  if (!ctx) return;

  const dpr = window.devicePixelRatio || 1;
  const rect = canvas.getBoundingClientRect();
  const w = Math.max(300, Math.floor(rect.width));
  const h = Math.max(200, Math.floor(rect.height));
  if (canvas.width !== w * dpr || canvas.height !== h * dpr) {
    canvas.width = w * dpr;
    canvas.height = h * dpr;
  }

  ctx.save();
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, w, h);

  // Subtle 3x3 AAC tile boundary guides to visualize real-world usability
  ctx.strokeStyle = 'rgba(20, 24, 31, 0.08)';
  ctx.lineWidth = 1;
  ctx.setLineDash([4, 4]);
  for (const frac of [1 / 3, 2 / 3]) {
    ctx.beginPath();
    ctx.moveTo(w * frac, 0);
    ctx.lineTo(w * frac, h);
    ctx.stroke();

    ctx.beginPath();
    ctx.moveTo(0, h * frac);
    ctx.lineTo(w, h * frac);
    ctx.stroke();
  }
  ctx.setLineDash([]);

  if (!run) {
    ctx.fillStyle = '#5a6573';
    ctx.font = '500 13px "Plus Jakarta Sans", system-ui, sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText('Run the 9-Point Accuracy Test to plot error vectors & dispersion here', w / 2, h / 2);
    ctx.restore();
    return;
  }

  for (const t of run.targets) {
    const tx = t.targetX * w;
    const ty = t.targetY * h;
    const mx = t.meanX * w;
    const my = t.meanY * h;

    const pass = t.errorPct <= 11.5;
    const color = pass ? '#0d7a72' : t.errorPct <= 17 ? '#c77700' : '#c84630';

    // Dispersion halo (RMS jitter scaled for visibility)
    const jitterR = Math.max(6, (t.rmsJitterPct / 100) * Math.hypot(w, h) * 1.4);
    ctx.fillStyle = pass ? 'rgba(13, 122, 114, 0.13)' : 'rgba(200, 70, 48, 0.14)';
    ctx.beginPath();
    ctx.arc(mx, my, jitterR, 0, Math.PI * 2);
    ctx.fill();

    // Error vector arrow line
    ctx.strokeStyle = color;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(tx, ty);
    ctx.lineTo(mx, my);
    ctx.stroke();

    // Ground truth target ring
    ctx.strokeStyle = '#14181f';
    ctx.lineWidth = 1.8;
    ctx.fillStyle = '#ffffff';
    ctx.beginPath();
    ctx.arc(tx, ty, 5, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();

    // Measured mean gaze point
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.arc(mx, my, 4.5, 0, Math.PI * 2);
    ctx.fill();

    // Error % label
    ctx.fillStyle = '#14181f';
    ctx.font = '600 11px "JetBrains Mono", monospace';
    ctx.textAlign = 'center';
    ctx.fillText(`${t.label} ${t.errorPct.toFixed(1)}%`, tx, ty - 10);
  }

  ctx.restore();
}
