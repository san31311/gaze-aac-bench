export type ProviderId =
  | 'mouse-sim'
  | 'webeyetrack'
  | 'mediapipe-iris'
  | 'mediapipe-head'
  | 'webgazer'
  | 'gazecloud';

/**
 * Indicates whether the user's face/eyes are close enough to the camera
 * for reliable eye-movement detection:
 * - 'optimal' -> Green marker (close enough)
 * - 'too-far' | 'no-face' -> Orange marker (move closer / face not detected)
 */
export type ProximityStatus = 'optimal' | 'too-far' | 'no-face';

export interface HeadPose {
  yaw: number;   // degrees, left/right
  pitch: number; // degrees, up/down
  roll: number;  // degrees, tilt
}

export interface GazeFrame {
  timestampMs: number;
  /** Raw normalized screen X [0..1] (0 = left, 1 = right) */
  x: number;
  /** Raw normalized screen Y [0..1] (0 = top, 1 = bottom) */
  y: number;
  /** Tracker confidence [0..1] */
  confidence: number;
  /** True when user is blinking / eyes closed (used to freeze gaze spikes) */
  isBlink: boolean;
  /** True if gaze (x, y) is a valid prediction vs a proximity-only heartbeat */
  hasGaze?: boolean;
  /** Distance readiness for eye-movement detection */
  proximity?: ProximityStatus;
  /** Outer-eye span as fraction of camera frame width [0..1] (typically >= 0.145 is close enough) */
  eyeSpanRatio?: number;
  /** Optional blendshape / eye closure scores [0..1] */
  leftBlinkScore?: number;
  rightBlinkScore?: number;
  /** Optional voluntary wink / gesture triggers */
  leftWink?: boolean;
  rightWink?: boolean;
  browRaise?: boolean;
  headPose?: HeadPose;
  /** Pure eye-movement signal estimate in [-1..+1] (head-independent) for live diagnostics */
  eyeSignal?: { h: number; v: number };
  /** Optional per-frame inference latency in milliseconds */
  latencyMs?: number;
}

export interface CalibrationPointSample {
  /** Normalized target screen coordinate [0..1] */
  targetX: number;
  targetY: number;
}

export interface ProviderMeta {
  id: ProviderId;
  name: string;
  shortName: string;
  category: 'Simulator' | 'Open-Source DL' | 'Open-Source CV' | 'Open-Source Baseline' | 'Cloud API';
  privacy: string;
  supportsExternalCalibration: boolean;
  supportsBlendshapes: boolean;
  notes: string;
}

export interface GazeProvider {
  readonly meta: ProviderMeta;
  start(
    videoElement: HTMLVideoElement,
    onFrame: (frame: GazeFrame) => void,
    onStatus?: (msg: string) => void,
  ): Promise<void>;
  stop(): Promise<void>;
  /** Begin a fresh calibration session (clears previous calibration buffers) */
  beginCalibration(): void;
  /** Record feature samples while the user fixates on (targetX, targetY) in [0..1] */
  recordCalibrationSample(targetX: number, targetY: number): void;
  /** Fit / adapt model using all collected calibration samples */
  finishCalibration(): Promise<void>;
  /** Optional soft implicit recalibration anchor when a user clicks/confirms a known tile */
  addImplicitAnchor?(targetX: number, targetY: number): void;
  /** Toggle Pure Eye-Only (head still) vs Eye + Head Assist when supported */
  setEyeOnlyMode?(enabled: boolean): void;
  /** Scale output reach around screen center (e.g. 1.0 - 1.6) to reduce eye strain at screen edges */
  setSensitivityGain?(gain: number): void;
}
