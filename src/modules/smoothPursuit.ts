export interface PursuitOption {
  id: string;
  label: string;
  spoken: string;
  color: string;
  /** Orbit center in normalized canvas coords [0..1] */
  cx: number;
  cy: number;
  /** Orbit radius in normalized canvas coords */
  radius: number;
  /** Angular speed (rad/sec); distinct direction/phase separates targets */
  speed: number;
  phase: number;
}

export const PURSUIT_OPTIONS: PursuitOption[] = [
  { id: 'yes', label: 'YES', spoken: 'Yes.', color: '#0d7a72', cx: 0.27, cy: 0.30, radius: 0.12, speed: 1.55, phase: 0 },
  { id: 'no', label: 'NO', spoken: 'No.', color: '#c84630', cx: 0.73, cy: 0.30, radius: 0.12, speed: -1.55, phase: Math.PI / 2 },
  { id: 'help', label: 'HELP', spoken: 'I need help, please.', color: '#c77700', cx: 0.27, cy: 0.72, radius: 0.12, speed: -1.85, phase: Math.PI },
  { id: 'wait', label: 'WAIT', spoken: 'Please wait a moment.', color: '#2b5b84', cx: 0.73, cy: 0.72, radius: 0.12, speed: 1.85, phase: (3 * Math.PI) / 2 },
];

interface TrajectorySample {
  tSec: number;
  gx: number;
  gy: number;
  targets: Record<string, { x: number; y: number }>;
}

/**
 * Calibration-Free Smooth Pursuit AAC Engine.
 * Matches rolling gaze trajectory against each orbiting option using
 * Pearson correlation on X and Y independently (invariant to offset & scale drift!).
 */
export class SmoothPursuitEngine {
  private history: TrajectorySample[] = [];
  private scores: Record<string, number> = {};
  private sustainMs: Record<string, number> = {};
  private lastTickMs = 0;
  private cooldownUntilMs = 0;
  private readonly WINDOW_SEC = 1.35;
  private readonly CORR_THRESHOLD = 0.74;
  private readonly SUSTAIN_REQUIRED_MS = 650;

  reset() {
    this.history = [];
    this.scores = {};
    this.sustainMs = {};
    this.lastTickMs = 0;
  }

  step(
    canvas: HTMLCanvasElement,
    nowMs: number,
    gazeNormX: number,
    gazeNormY: number,
    isBlink: boolean,
    onSelect: (opt: PursuitOption, correlation: number) => void,
  ): Record<string, number> {
    const dtMs = this.lastTickMs ? Math.min(80, nowMs - this.lastTickMs) : 16;
    this.lastTickMs = nowMs;
    const tSec = nowMs / 1000;

    // Convert global screen gaze [0..1] into canvas-local [0..1]
    const rect = canvas.getBoundingClientRect();
    const localGx = (gazeNormX * window.innerWidth - rect.left) / Math.max(rect.width, 1);
    const localGy = (gazeNormY * window.innerHeight - rect.top) / Math.max(rect.height, 1);

    const targetPositions: Record<string, { x: number; y: number }> = {};
    for (const opt of PURSUIT_OPTIONS) {
      const angle = tSec * opt.speed + opt.phase;
      targetPositions[opt.id] = {
        x: opt.cx + Math.cos(angle) * opt.radius,
        y: opt.cy + Math.sin(angle) * opt.radius * 1.15,
      };
    }

    if (!isBlink) {
      this.history.push({
        tSec,
        gx: localGx,
        gy: localGy,
        targets: targetPositions,
      });
    }

    while (this.history.length > 0 && tSec - this.history[0].tSec > this.WINDOW_SEC) {
      this.history.shift();
    }

    // Compute correlation per option
    let bestOpt: PursuitOption | null = null;
    let bestScore = -1;
    let secondScore = -1;

    if (this.history.length >= 14) {
      const gxArr = this.history.map((h) => h.gx);
      const gyArr = this.history.map((h) => h.gy);

      for (const opt of PURSUIT_OPTIONS) {
        const txArr = this.history.map((h) => h.targets[opt.id].x);
        const tyArr = this.history.map((h) => h.targets[opt.id].y);
        const rx = pearsonCorrelation(gxArr, txArr);
        const ry = pearsonCorrelation(gyArr, tyArr);
        const score = Math.max(0, (rx + ry) * 0.5);
        this.scores[opt.id] = score;

        if (score > bestScore) {
          secondScore = bestScore;
          bestScore = score;
          bestOpt = opt;
        } else if (score > secondScore) {
          secondScore = score;
        }
      }
    }

    // Sustain check & activation
    if (nowMs >= this.cooldownUntilMs && bestOpt) {
      for (const opt of PURSUIT_OPTIONS) {
        if (opt.id === bestOpt.id && bestScore >= this.CORR_THRESHOLD && bestScore - secondScore > 0.12) {
          this.sustainMs[opt.id] = (this.sustainMs[opt.id] ?? 0) + dtMs;
          if (this.sustainMs[opt.id] >= this.SUSTAIN_REQUIRED_MS) {
            this.cooldownUntilMs = nowMs + 1400;
            this.sustainMs = {};
            this.history = [];
            onSelect(opt, bestScore);
          }
        } else {
          this.sustainMs[opt.id] = Math.max(0, (this.sustainMs[opt.id] ?? 0) - dtMs * 1.5);
        }
      }
    }

    this.render(canvas, targetPositions, localGx, localGy);
    return { ...this.scores };
  }

  private render(
    canvas: HTMLCanvasElement,
    positions: Record<string, { x: number; y: number }>,
    localGx: number,
    localGy: number,
  ) {
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const dpr = window.devicePixelRatio || 1;
    const rect = canvas.getBoundingClientRect();
    const w = Math.max(320, Math.floor(rect.width));
    const h = Math.max(300, Math.floor(rect.height));
    if (canvas.width !== w * dpr || canvas.height !== h * dpr) {
      canvas.width = w * dpr;
      canvas.height = h * dpr;
    }

    ctx.save();
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, w, h);

    for (const opt of PURSUIT_OPTIONS) {
      const cx = opt.cx * w;
      const cy = opt.cy * h;
      const rx = opt.radius * w;
      const ry = opt.radius * 1.15 * h;
      const pos = positions[opt.id];
      const ox = pos.x * w;
      const oy = pos.y * h;
      const score = this.scores[opt.id] ?? 0;
      const progress = Math.min(1, (this.sustainMs[opt.id] ?? 0) / this.SUSTAIN_REQUIRED_MS);

      // Orbit path ring
      ctx.strokeStyle = 'rgba(20, 24, 31, 0.12)';
      ctx.lineWidth = 1.5;
      ctx.setLineDash([5, 5]);
      ctx.beginPath();
      ctx.ellipse(cx, cy, rx, ry, 0, 0, Math.PI * 2);
      ctx.stroke();
      ctx.setLineDash([]);

      // Orbit center correlation badge
      ctx.fillStyle = '#5a6573';
      ctx.font = '600 11px "JetBrains Mono", monospace';
      ctx.textAlign = 'center';
      ctx.fillText(`r = ${score.toFixed(2)}`, cx, cy + 4);

      // Moving orb
      const orbR = 34;
      ctx.fillStyle = '#ffffff';
      ctx.strokeStyle = opt.color;
      ctx.lineWidth = 3;
      ctx.beginPath();
      ctx.arc(ox, oy, orbR, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();

      // Sustain lock progress arc
      if (progress > 0.02) {
        ctx.strokeStyle = opt.color;
        ctx.lineWidth = 6;
        ctx.beginPath();
        ctx.arc(ox, oy, orbR + 6, -Math.PI / 2, -Math.PI / 2 + Math.PI * 2 * progress);
        ctx.stroke();
      }

      // Label inside orb
      ctx.fillStyle = '#14181f';
      ctx.font = '700 14px "Plus Jakarta Sans", system-ui, sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText(opt.label, ox, oy + 5);
    }

    // Subtle live gaze indicator inside canvas
    if (localGx >= 0 && localGx <= 1 && localGy >= 0 && localGy <= 1) {
      ctx.fillStyle = 'rgba(13, 122, 114, 0.35)';
      ctx.beginPath();
      ctx.arc(localGx * w, localGy * h, 8, 0, Math.PI * 2);
      ctx.fill();
    }

    ctx.restore();
  }
}

function pearsonCorrelation(a: number[], b: number[]): number {
  const n = Math.min(a.length, b.length);
  if (n < 4) return 0;
  let sumA = 0;
  let sumB = 0;
  for (let i = 0; i < n; i++) {
    sumA += a[i];
    sumB += b[i];
  }
  const meanA = sumA / n;
  const meanB = sumB / n;

  let num = 0;
  let denA = 0;
  let denB = 0;
  for (let i = 0; i < n; i++) {
    const da = a[i] - meanA;
    const db = b[i] - meanB;
    num += da * db;
    denA += da * da;
    denB += db * db;
  }
  const denom = Math.sqrt(denA * denB);
  if (denom < 1e-7) return 0;
  return num / denom;
}
