import type { GazeProvider, HeadPose } from '../providers/types';

export interface CalibPoint {
  x: number;
  y: number;
  label: string;
}

export const CALIB_POINTS_9: CalibPoint[] = [
  { x: 0.5, y: 0.5, label: 'Center' },
  { x: 0.1, y: 0.12, label: 'Top-Left' },
  { x: 0.5, y: 0.12, label: 'Top-Center' },
  { x: 0.9, y: 0.12, label: 'Top-Right' },
  { x: 0.9, y: 0.5, label: 'Mid-Right' },
  { x: 0.9, y: 0.88, label: 'Bottom-Right' },
  { x: 0.5, y: 0.88, label: 'Bottom-Center' },
  { x: 0.1, y: 0.88, label: 'Bottom-Left' },
  { x: 0.1, y: 0.5, label: 'Mid-Left' },
];

export const CALIB_POINTS_5: CalibPoint[] = [
  CALIB_POINTS_9[0],
  CALIB_POINTS_9[1],
  CALIB_POINTS_9[3],
  CALIB_POINTS_9[5],
  CALIB_POINTS_9[7],
];

export interface CalibrationOptions {
  onProgress?: (msg: string) => void;
  getHeadPose?: () => HeadPose | undefined;
  /** Warn when user turns their head >5 deg during eye-gaze calibration */
  coachHeadStillness?: boolean;
}

/**
 * Full-screen guided calibration overlay.
 * Waits 420 ms after each target appears (allowing natural saccade arrival),
 * then collects samples for 950 ms while shrinking the fixation ring.
 * Includes a Head-Stillness Coach so eye-gaze models learn pure eye motion.
 */
export function runGuidedCalibration(
  provider: GazeProvider,
  points: CalibPoint[],
  options: CalibrationOptions = {},
): Promise<boolean> {
  const { onProgress, getHeadPose, coachHeadStillness = true } = options;

  return new Promise((resolve) => {
    const overlay = document.createElement('div');
    overlay.className = 'calib-overlay';
    overlay.innerHTML = `
      <div class="calib-hud">
        <span class="proximity-badge prox-idle" id="calib-proximity-badge">
          <span class="prox-dot"></span>
          <span id="calib-proximity-label">Checking Distance</span>
        </span>
        <div>
          <div class="calib-title">Guided Calibration (${points.length} Points)</div>
          <div class="calib-sub" id="calib-step-text">Keep your head STILL and move ONLY your eyes to each dot.</div>
          <div class="calib-head-warn" id="calib-head-warn" hidden>Hold your head still — move ONLY your eyes!</div>
        </div>
        <button class="btn btn-ghost btn-sm" id="calib-cancel-btn">Cancel (Esc)</button>
      </div>
      <div class="calib-target" id="calib-target">
        <svg viewBox="0 0 64 64" class="calib-ring-svg">
          <circle cx="32" cy="32" r="26" class="calib-ring-bg"></circle>
          <circle cx="32" cy="32" r="26" class="calib-ring-fg" id="calib-ring-fg"></circle>
        </svg>
        <div class="calib-core"></div>
      </div>
    `;
    document.body.appendChild(overlay);

    const targetEl = overlay.querySelector<HTMLElement>('#calib-target')!;
    const ringFg = overlay.querySelector<SVGCircleElement>('#calib-ring-fg')!;
    const stepText = overlay.querySelector<HTMLElement>('#calib-step-text')!;
    const headWarnEl = overlay.querySelector<HTMLElement>('#calib-head-warn')!;
    const cancelBtn = overlay.querySelector<HTMLButtonElement>('#calib-cancel-btn')!;

    const circumference = 2 * Math.PI * 26;
    ringFg.style.strokeDasharray = `${circumference}`;
    ringFg.style.strokeDashoffset = `${circumference}`;

    let cancelled = false;
    let rafId = 0;
    let baseHead: HeadPose | null = null;

    const cleanup = () => {
      cancelAnimationFrame(rafId);
      window.removeEventListener('keydown', onKey);
      overlay.remove();
    };

    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        cancelled = true;
        cleanup();
        resolve(false);
      }
    };
    window.addEventListener('keydown', onKey);
    cancelBtn.addEventListener('click', () => {
      cancelled = true;
      cleanup();
      resolve(false);
    });

    provider.beginCalibration();

    const SETTLE_MS = 420;
    const COLLECT_MS = 950;
    let idx = 0;
    let pointStart = performance.now();
    let lastSampleMs = 0;

    const positionTarget = (pt: CalibPoint) => {
      targetEl.style.left = `${pt.x * 100}%`;
      targetEl.style.top = `${pt.y * 100}%`;
      const instruction = coachHeadStillness
        ? 'keep head STILL — move eyes only'
        : 'point gently toward the dot';
      stepText.textContent = `Point ${idx + 1} of ${points.length} (${pt.label}): ${instruction}`;
      onProgress?.(`Calibrating point ${idx + 1}/${points.length} (${pt.label})`);
    };

    positionTarget(points[0]);

    const step = async (now: number) => {
      if (cancelled) return;
      const pt = points[idx];
      const elapsed = now - pointStart;

      // Capture baseline neutral head pose during Center point (idx === 0)
      const hp = getHeadPose?.();
      if (coachHeadStillness && hp) {
        if (idx === 0 && elapsed > 200 && !baseHead) {
          baseHead = { ...hp };
        }
        if (baseHead && idx > 0) {
          const dYaw = Math.abs(hp.yaw - baseHead.yaw);
          const dPitch = Math.abs(hp.pitch - baseHead.pitch);
          const headMoved = dYaw > 5.5 || dPitch > 5.5;
          headWarnEl.hidden = !headMoved;
        } else {
          headWarnEl.hidden = true;
        }
      }

      if (elapsed >= SETTLE_MS && elapsed <= SETTLE_MS + COLLECT_MS) {
        const progress = (elapsed - SETTLE_MS) / COLLECT_MS;
        ringFg.style.strokeDashoffset = `${circumference * (1 - progress)}`;
        targetEl.classList.add('is-collecting');

        if (now - lastSampleMs >= 55) {
          lastSampleMs = now;
          provider.recordCalibrationSample(pt.x, pt.y);
        }
      } else if (elapsed > SETTLE_MS + COLLECT_MS) {
        targetEl.classList.remove('is-collecting');
        ringFg.style.strokeDashoffset = `${circumference}`;
        idx += 1;
        if (idx >= points.length) {
          stepText.textContent = 'Fitting personalized pure eye-gaze model...';
          headWarnEl.hidden = true;
          try {
            await provider.finishCalibration();
          } finally {
            cleanup();
          }
          resolve(true);
          return;
        }
        pointStart = now;
        lastSampleMs = 0;
        positionTarget(points[idx]);
      }

      rafId = requestAnimationFrame(step);
    };

    rafId = requestAnimationFrame(step);
  });
}
