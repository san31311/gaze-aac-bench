import { DEFAULT_MIN_EYE_SPAN_RATIO, ProximityEvaluator } from './proximity';
import type { GazeFrame, ProximityStatus } from '../providers/types';

export type FilterType = 'one-euro' | 'kalman' | 'ema' | 'none';

export interface SignalConfig {
  filterType: FilterType;
  /** One-Euro minimum cutoff Hz (lower = smoother during fixations) */
  minCutoff: number;
  /** One-Euro speed coefficient (higher = less lag during fast saccades) */
  beta: number;
  /** EMA smoothing factor (0..1) */
  emaAlpha: number;
  /** Freeze gaze output during blinks + cooldown window (ms) */
  blinkFreezeEnabled: boolean;
  blinkFreezeMs: number;
  /** Threshold for intentional wink/long-blink trigger */
  longBlinkMs: number;
  /** Minimum outer-eye span ratio [0..1] to mark device as close enough (green vs orange) */
  minEyeSpanRatio: number;
}

export const DEFAULT_SIGNAL_CONFIG: SignalConfig = {
  filterType: 'one-euro',
  minCutoff: 0.9,
  beta: 0.08,
  emaAlpha: 0.22,
  blinkFreezeEnabled: true,
  blinkFreezeMs: 110,
  longBlinkMs: 360,
  minEyeSpanRatio: DEFAULT_MIN_EYE_SPAN_RATIO,
};

export interface ProcessedGazeFrame extends GazeFrame {
  rawX: number;
  rawY: number;
  /** True on the rising edge of an intentional wink or deliberate long blink */
  triggerPulse: boolean;
  triggerSource?: 'left-wink' | 'right-wink' | 'long-blink' | 'brow-raise';
  frozenByBlink: boolean;
  fps: number;
  proximityStatus: ProximityStatus;
  smoothedEyeSpanRatio: number;
  isCloseEnough: boolean;
}

class OneEuroScalar {
  private prevValue: number | null = null;
  private prevDeriv = 0;
  private prevTimeSec: number | null = null;

  reset() {
    this.prevValue = null;
    this.prevDeriv = 0;
    this.prevTimeSec = null;
  }

  private alpha(cutoff: number, dt: number): number {
    const tau = 1 / (2 * Math.PI * Math.max(cutoff, 0.001));
    return 1 / (1 + tau / Math.max(dt, 0.001));
  }

  filter(value: number, timeSec: number, minCutoff: number, beta: number, dCutoff = 1.0): number {
    if (this.prevValue === null || this.prevTimeSec === null) {
      this.prevValue = value;
      this.prevTimeSec = timeSec;
      this.prevDeriv = 0;
      return value;
    }

    const dt = Math.max(timeSec - this.prevTimeSec, 1 / 240);
    const rawDeriv = (value - this.prevValue) / dt;
    const edAlpha = this.alpha(dCutoff, dt);
    const filteredDeriv = edAlpha * rawDeriv + (1 - edAlpha) * this.prevDeriv;

    const cutoff = minCutoff + beta * Math.abs(filteredDeriv);
    const a = this.alpha(cutoff, dt);
    const filtered = a * value + (1 - a) * this.prevValue;

    this.prevValue = filtered;
    this.prevDeriv = filteredDeriv;
    this.prevTimeSec = timeSec;
    return filtered;
  }
}

class SimpleKalman1D {
  private x: number | null = null;
  private p = 1;
  private readonly q = 0.0025; // process noise
  private readonly r = 0.018;  // measurement noise

  reset() {
    this.x = null;
    this.p = 1;
  }

  filter(z: number): number {
    if (this.x === null) {
      this.x = z;
      return z;
    }
    this.p += this.q;
    const innovation = Math.abs(z - this.x);
    const dynamicR = innovation > 0.14 ? this.r * 0.15 : this.r;
    const k = this.p / (this.p + dynamicR);
    this.x = this.x + k * (z - this.x);
    this.p = (1 - k) * this.p;
    return this.x;
  }
}

export class GazeSignalPipeline {
  private config: SignalConfig;
  private euroX = new OneEuroScalar();
  private euroY = new OneEuroScalar();
  private kalmanX = new SimpleKalman1D();
  private kalmanY = new SimpleKalman1D();
  private emaX: number | null = null;
  private emaY: number | null = null;
  private proximityEval = new ProximityEvaluator();

  private lastStableX = 0.5;
  private lastStableY = 0.5;
  private lastBlinkEndMs = -1;
  private blinkStartMs: number | null = null;
  private blinkFired = false;
  private prevLeftWink = false;
  private prevRightWink = false;
  private prevBrowRaise = false;
  private lastTriggerMs = 0;

  private frameTimestamps: number[] = [];

  constructor(config: Partial<SignalConfig> = {}) {
    this.config = { ...DEFAULT_SIGNAL_CONFIG, ...config };
    this.proximityEval.setMinEyeSpan(this.config.minEyeSpanRatio);
  }

  updateConfig(partial: Partial<SignalConfig>) {
    const typeChanged = partial.filterType && partial.filterType !== this.config.filterType;
    this.config = { ...this.config, ...partial };
    if (partial.minEyeSpanRatio !== undefined) {
      this.proximityEval.setMinEyeSpan(partial.minEyeSpanRatio);
    }
    if (typeChanged) {
      this.resetFilters();
    }
  }

  getConfig(): SignalConfig {
    return { ...this.config };
  }

  resetFilters() {
    this.euroX.reset();
    this.euroY.reset();
    this.kalmanX.reset();
    this.kalmanY.reset();
    this.emaX = null;
    this.emaY = null;
    this.proximityEval.reset();
    this.frameTimestamps = [];
  }

  process(frame: GazeFrame): ProcessedGazeFrame {
    const now = frame.timestampMs || performance.now();
    const prox = this.proximityEval.evaluate(frame.eyeSpanRatio, frame.proximity);
    const isCloseEnough = prox.status === 'optimal';

    // Heartbeat / no-face frame (no valid gaze coordinates yet)
    if (frame.hasGaze === false || prox.status === 'no-face') {
      return {
        ...frame,
        rawX: this.lastStableX,
        rawY: this.lastStableY,
        x: this.lastStableX,
        y: this.lastStableY,
        triggerPulse: false,
        frozenByBlink: false,
        fps: this.frameTimestamps.length,
        proximityStatus: prox.status,
        smoothedEyeSpanRatio: prox.eyeSpanRatio,
        isCloseEnough,
      };
    }

    this.frameTimestamps.push(now);
    while (this.frameTimestamps.length > 0 && now - this.frameTimestamps[0] > 1000) {
      this.frameTimestamps.shift();
    }
    const fps = this.frameTimestamps.length;

    const rawX = clamp01(frame.x);
    const rawY = clamp01(frame.y);

    // 1. Detect deliberate blink / wink triggers
    let triggerPulse = false;
    let triggerSource: ProcessedGazeFrame['triggerSource'];
    const triggerCooldownOk = now - this.lastTriggerMs > 450;

    if (frame.isBlink) {
      if (this.blinkStartMs === null) {
        this.blinkStartMs = now;
        this.blinkFired = false;
      } else if (
        !this.blinkFired &&
        triggerCooldownOk &&
        now - this.blinkStartMs >= this.config.longBlinkMs
      ) {
        triggerPulse = true;
        triggerSource = 'long-blink';
        this.blinkFired = true;
        this.lastTriggerMs = now;
      }
      this.lastBlinkEndMs = now;
    } else {
      this.blinkStartMs = null;
      this.blinkFired = false;
    }

    if (!triggerPulse && triggerCooldownOk) {
      if (frame.leftWink && !this.prevLeftWink) {
        triggerPulse = true;
        triggerSource = 'left-wink';
        this.lastTriggerMs = now;
      } else if (frame.rightWink && !this.prevRightWink) {
        triggerPulse = true;
        triggerSource = 'right-wink';
        this.lastTriggerMs = now;
      } else if (frame.browRaise && !this.prevBrowRaise) {
        triggerPulse = true;
        triggerSource = 'brow-raise';
        this.lastTriggerMs = now;
      }
    }

    this.prevLeftWink = Boolean(frame.leftWink);
    this.prevRightWink = Boolean(frame.rightWink);
    this.prevBrowRaise = Boolean(frame.browRaise);

    // 2. Blink gaze freeze (prevents downward gaze spike as eyelids close)
    const inBlinkCooldown =
      this.config.blinkFreezeEnabled &&
      (frame.isBlink || (this.lastBlinkEndMs > 0 && now - this.lastBlinkEndMs < this.config.blinkFreezeMs));

    if (inBlinkCooldown) {
      return {
        ...frame,
        rawX,
        rawY,
        x: this.lastStableX,
        y: this.lastStableY,
        triggerPulse,
        triggerSource,
        frozenByBlink: true,
        fps,
        proximityStatus: prox.status,
        smoothedEyeSpanRatio: prox.eyeSpanRatio,
        isCloseEnough,
      };
    }

    // 3. Spatial smoothing filter
    let fx = rawX;
    let fy = rawY;
    const tSec = now / 1000;

    switch (this.config.filterType) {
      case 'one-euro':
        fx = this.euroX.filter(rawX, tSec, this.config.minCutoff, this.config.beta);
        fy = this.euroY.filter(rawY, tSec, this.config.minCutoff, this.config.beta);
        break;
      case 'kalman':
        fx = this.kalmanX.filter(rawX);
        fy = this.kalmanY.filter(rawY);
        break;
      case 'ema': {
        const a = this.config.emaAlpha;
        this.emaX = this.emaX === null ? rawX : a * rawX + (1 - a) * this.emaX;
        this.emaY = this.emaY === null ? rawY : a * rawY + (1 - a) * this.emaY;
        fx = this.emaX;
        fy = this.emaY;
        break;
      }
      case 'none':
      default:
        break;
    }

    fx = clamp01(fx);
    fy = clamp01(fy);
    this.lastStableX = fx;
    this.lastStableY = fy;

    return {
      ...frame,
      rawX,
      rawY,
      x: fx,
      y: fy,
      triggerPulse,
      triggerSource,
      frozenByBlink: false,
      fps,
      proximityStatus: prox.status,
      smoothedEyeSpanRatio: prox.eyeSpanRatio,
      isCloseEnough,
    };
  }
}

function clamp01(v: number): number {
  if (!Number.isFinite(v)) return 0.5;
  return Math.max(0, Math.min(1, v));
}
