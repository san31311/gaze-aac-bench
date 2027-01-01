import type { ProximityStatus } from '../providers/types';

// MediaPipe 468/478 landmark indices for outer eye corners
const LEFT_OUTER_EYE = 33;
const RIGHT_OUTER_EYE = 263;

/**
 * Default minimum outer-eye span (as a fraction of camera frame width)
 * needed to resolve subtle iris motion reliably on a standard 640x480 webcam.
 * 0.145 * 640px ~= 93px across both eyes (~30px per eye).
 */
export const DEFAULT_MIN_EYE_SPAN_RATIO = 0.145;

export interface Landmark2D {
  x: number;
  y: number;
}

/**
 * Compute outer-eye span ratio in [0..1] from normalized MediaPipe landmarks.
 */
export function computeEyeSpanFromNormalizedLandmarks(landmarks?: Landmark2D[] | null): number {
  if (!landmarks || landmarks.length <= RIGHT_OUTER_EYE) return 0;
  const l = landmarks[LEFT_OUTER_EYE];
  const r = landmarks[RIGHT_OUTER_EYE];
  if (!l || !r) return 0;
  return Math.hypot(r.x - l.x, r.y - l.y);
}

/**
 * Compute outer-eye span ratio in [0..1] from WebGazer's pixel-space FaceMesh positions ([x, y, z][]).
 */
export function computeEyeSpanFromPixelPositions(
  positions: number[][] | null | undefined,
  frameWidth: number,
  frameHeight: number,
): number {
  if (!positions || positions.length <= RIGHT_OUTER_EYE || frameWidth <= 0 || frameHeight <= 0) {
    return 0;
  }
  const l = positions[LEFT_OUTER_EYE];
  const r = positions[RIGHT_OUTER_EYE];
  if (!l || !r) return 0;
  const dx = (r[0] - l[0]) / frameWidth;
  const dy = (r[1] - l[1]) / frameHeight;
  return Math.hypot(dx, dy);
}

/**
 * Hysteresis-stabilized proximity evaluator so the green/orange marker
 * doesn't flicker rapidly when sitting right near the boundary distance.
 */
export class ProximityEvaluator {
  private current: ProximityStatus = 'no-face';
  private smoothedSpan = 0;
  private minEyeSpan = DEFAULT_MIN_EYE_SPAN_RATIO;

  setMinEyeSpan(ratio: number) {
    this.minEyeSpan = Math.max(0.08, Math.min(0.32, ratio));
  }

  getMinEyeSpan(): number {
    return this.minEyeSpan;
  }

  reset() {
    this.current = 'no-face';
    this.smoothedSpan = 0;
  }

  evaluate(eyeSpanRatio: number | undefined, explicitStatus?: ProximityStatus): {
    status: ProximityStatus;
    eyeSpanRatio: number;
  } {
    if (explicitStatus === 'no-face') {
      this.current = 'no-face';
      this.smoothedSpan = 0;
      return { status: 'no-face', eyeSpanRatio: 0 };
    }

    if (eyeSpanRatio === undefined) {
      if (explicitStatus) {
        this.current = explicitStatus;
      }
      return { status: this.current, eyeSpanRatio: this.smoothedSpan };
    }

    if (eyeSpanRatio <= 0.005) {
      this.current = 'no-face';
      this.smoothedSpan = 0;
      return { status: 'no-face', eyeSpanRatio: 0 };
    }

    // Light EMA smoothing on eye span so tiny landmark jitter doesn't cause flicker
    this.smoothedSpan =
      this.smoothedSpan === 0 ? eyeSpanRatio : 0.25 * eyeSpanRatio + 0.75 * this.smoothedSpan;

    const enterThreshold = this.minEyeSpan;
    const exitThreshold = Math.max(0.06, this.minEyeSpan - 0.015);

    if (this.current === 'optimal') {
      if (this.smoothedSpan < exitThreshold) {
        this.current = 'too-far';
      }
    } else if (this.smoothedSpan >= enterThreshold) {
      this.current = 'optimal';
    } else {
      this.current = 'too-far';
    }

    return {
      status: this.current,
      eyeSpanRatio: this.smoothedSpan,
    };
  }
}
