import { FaceLandmarker, FilesetResolver, type NormalizedLandmark } from '@mediapipe/tasks-vision';
import { computeEyeSpanFromNormalizedLandmarks } from '../filters/proximity';
import { RidgeRegressor } from '../filters/ridge';
import type { GazeFrame, GazeProvider, HeadPose, ProviderMeta } from './types';

const FACE_LANDMARKER_MODEL_URL =
  'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task';

// MediaPipe 478-landmark indices (5-point iris rings + rigid eye corners)
const LEFT_IRIS_POINTS = [468, 469, 470, 471, 472];
const RIGHT_IRIS_POINTS = [473, 474, 475, 476, 477];
const LEFT_EYE_OUTER = 33;
const LEFT_EYE_INNER = 133;
const RIGHT_EYE_INNER = 362;
const RIGHT_EYE_OUTER = 263;
const NOSE_BRIDGE = 168;

type MediaPipeMode = 'iris' | 'head';

export class MediaPipeProvider implements GazeProvider {
  readonly meta: ProviderMeta;

  private readonly mode: MediaPipeMode;
  private landmarker: FaceLandmarker | null = null;
  private stream: MediaStream | null = null;
  private rafId: number | null = null;
  private running = false;
  private lastVideoTime = -1;

  // Z-score standardized Ridge regressors so small-amplitude pure eye signals get full weight
  private regX = new RidgeRegressor(0.35);
  private regY = new RidgeRegressor(0.35);
  private calibFeatures: number[][] = [];
  private calibTargetsX: number[] = [];
  private calibTargetsY: number[] = [];
  private lastFeature: number[] | null = null;

  /** When true (default for iris mode), head yaw/pitch are excluded so tracking uses pure eye movement */
  private eyeOnlyMode = true;
  private sensitivityGain = 1.05;

  private headZeroYaw = 0;
  private headZeroPitch = 0;

  constructor(mode: MediaPipeMode) {
    this.mode = mode;
    this.meta =
      mode === 'iris'
        ? {
            id: 'mediapipe-iris',
            name: 'MediaPipe Pure Eye-Gaze (720p Iris + Blendshapes)',
            shortName: 'MediaPipe Eye',
            category: 'Open-Source CV',
            privacy: '100% on-device (WASM + WebGL)',
            supportsExternalCalibration: true,
            supportsBlendshapes: true,
            notes: 'Pure eye-gaze mode: 720p HD iris centroids projected onto rigid eye-corner axes + all 8 neural eyeLook blendshapes (immune to eyelid droop & head-pose takeover). Keep your head still during calibration.',
          }
        : {
            id: 'mediapipe-head',
            name: 'MediaPipe Head Pointer (Gameface-Style)',
            shortName: 'Head Pointer',
            category: 'Open-Source CV',
            privacy: '100% on-device (WASM + WebGL)',
            supportsExternalCalibration: true,
            supportsBlendshapes: true,
            notes: 'Uses subtle 3D head orientation + wink/brow blendshapes. Rock-solid baseline to compare against pure eye-gaze tracking.',
          };
  }

  setEyeOnlyMode(enabled: boolean): void {
    if (this.mode !== 'iris') return;
    if (this.eyeOnlyMode !== enabled) {
      this.eyeOnlyMode = enabled;
      // Feature dimensionality changes -> require fresh calibration
      this.beginCalibration();
    }
  }

  setSensitivityGain(gain: number): void {
    this.sensitivityGain = Math.max(0.6, Math.min(2.0, gain));
  }

  async start(
    videoElement: HTMLVideoElement,
    onFrame: (frame: GazeFrame) => void,
    onStatus?: (msg: string) => void,
  ): Promise<void> {
    await this.stop();
    this.running = true;

    onStatus?.('Requesting 720p HD webcam for high-resolution iris tracking...');
    this.stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: 'user' },
      audio: false,
    });
    videoElement.srcObject = this.stream;
    await videoElement.play();

    onStatus?.('Loading MediaPipe Face Landmarker (WASM + 478 landmarks)...');
    const vision = await FilesetResolver.forVisionTasks(`${window.location.origin}/mediapipe-wasm`);
    try {
      this.landmarker = await FaceLandmarker.createFromOptions(vision, {
        baseOptions: {
          modelAssetPath: FACE_LANDMARKER_MODEL_URL,
          delegate: 'GPU',
        },
        runningMode: 'VIDEO',
        numFaces: 1,
        outputFaceBlendshapes: true,
        outputFacialTransformationMatrixes: true,
      });
    } catch {
      this.landmarker = await FaceLandmarker.createFromOptions(vision, {
        baseOptions: {
          modelAssetPath: FACE_LANDMARKER_MODEL_URL,
          delegate: 'CPU',
        },
        runningMode: 'VIDEO',
        numFaces: 1,
        outputFaceBlendshapes: true,
        outputFacialTransformationMatrixes: true,
      });
    }

    const resLabel = `${videoElement.videoWidth}×${videoElement.videoHeight}`;
    onStatus?.(
      this.mode === 'iris'
        ? `MediaPipe Pure Eye-Gaze live (${resLabel}) — keep head STILL and run 9-pt calibration using eyes only`
        : `MediaPipe Head Pointer live (${resLabel}) — calibrate or move head gently`,
    );

    const loop = () => {
      if (!this.running || !this.landmarker) return;
      if (videoElement.readyState >= 2 && videoElement.currentTime !== this.lastVideoTime) {
        this.lastVideoTime = videoElement.currentTime;
        const t0 = performance.now();
        const res = this.landmarker.detectForVideo(videoElement, t0);
        const latencyMs = performance.now() - t0;

        const landmarks = res.faceLandmarks?.[0];
        if (landmarks && landmarks.length >= 478) {
          const eyeSpanRatio = computeEyeSpanFromNormalizedLandmarks(landmarks);

          const blendMap = new Map<string, number>();
          const cats = res.faceBlendshapes?.[0]?.categories;
          if (cats) {
            for (const c of cats) blendMap.set(c.categoryName, c.score);
          }

          const leftBlink = blendMap.get('eyeBlinkLeft') ?? 0;
          const rightBlink = blendMap.get('eyeBlinkRight') ?? 0;
          const browUp = blendMap.get('browInnerUp') ?? 0;
          const isBlink = leftBlink > 0.52 && rightBlink > 0.52;
          const leftWink = leftBlink > 0.6 && rightBlink < 0.28;
          const rightWink = rightBlink > 0.6 && leftBlink < 0.28;

          const headPose = extractHeadPose(res.facialTransformationMatrixes?.[0]?.data);
          const { feature, eyeSignal } = this.extractFeatures(landmarks, headPose, blendMap);
          this.lastFeature = feature;

          const { x, y, calibrated } = this.predictScreen(feature, headPose, eyeSignal);

          onFrame({
            timestampMs: performance.now(),
            x,
            y,
            confidence: isBlink ? 0.2 : calibrated ? 0.94 : 0.65,
            isBlink,
            hasGaze: true,
            eyeSpanRatio,
            leftBlinkScore: leftBlink,
            rightBlinkScore: rightBlink,
            leftWink,
            rightWink,
            browRaise: browUp > 0.55,
            headPose,
            eyeSignal,
            latencyMs,
          });
        } else {
          onFrame({
            timestampMs: performance.now(),
            x: 0.5,
            y: 0.5,
            confidence: 0,
            isBlink: false,
            hasGaze: false,
            eyeSpanRatio: 0,
            proximity: 'no-face',
            latencyMs,
          });
        }
      }
      this.rafId = requestAnimationFrame(loop);
    };

    this.rafId = requestAnimationFrame(loop);
  }

  async stop(): Promise<void> {
    this.running = false;
    if (this.rafId !== null) {
      cancelAnimationFrame(this.rafId);
      this.rafId = null;
    }
    if (this.landmarker) {
      try {
        this.landmarker.close();
      } catch {
        // ignore
      }
      this.landmarker = null;
    }
    if (this.stream) {
      for (const track of this.stream.getTracks()) track.stop();
      this.stream = null;
    }
    this.lastVideoTime = -1;
    this.lastFeature = null;
  }

  beginCalibration(): void {
    this.calibFeatures = [];
    this.calibTargetsX = [];
    this.calibTargetsY = [];
    this.regX.reset();
    this.regY.reset();
  }

  recordCalibrationSample(targetX: number, targetY: number): void {
    if (!this.lastFeature) return;
    this.calibFeatures.push([...this.lastFeature]);
    this.calibTargetsX.push(targetX);
    this.calibTargetsY.push(targetY);
  }

  async finishCalibration(): Promise<void> {
    if (this.calibFeatures.length < 5) return;
    // In Eye+Head Assist mode, penalize head features 4x more heavily so pure eye motion stays dominant
    const penalties =
      this.mode === 'iris' && !this.eyeOnlyMode
        ? this.calibFeatures[0].map((_, idx, arr) => (idx >= arr.length - 2 ? 1.8 : 0.35))
        : undefined;
    this.regX.fit(this.calibFeatures, this.calibTargetsX, penalties);
    this.regY.fit(this.calibFeatures, this.calibTargetsY, penalties);
  }

  addImplicitAnchor(targetX: number, targetY: number): void {
    if (!this.lastFeature || !this.regX.isFitted) return;
    this.calibFeatures.push([...this.lastFeature]);
    this.calibTargetsX.push(targetX);
    this.calibTargetsY.push(targetY);
    if (this.calibFeatures.length > 260) {
      this.calibFeatures.shift();
      this.calibTargetsX.shift();
      this.calibTargetsY.shift();
    }
    const penalties =
      this.mode === 'iris' && !this.eyeOnlyMode
        ? this.calibFeatures[0].map((_, idx, arr) => (idx >= arr.length - 2 ? 1.8 : 0.35))
        : undefined;
    this.regX.fit(this.calibFeatures, this.calibTargetsX, penalties);
    this.regY.fit(this.calibFeatures, this.calibTargetsY, penalties);
  }

  private extractFeatures(
    lm: NormalizedLandmark[],
    head: HeadPose,
    blend: Map<string, number>,
  ): { feature: number[]; eyeSignal: { h: number; v: number } } {
    const yaw = head.yaw / 30;
    const pitch = head.pitch / 25;
    const roll = head.roll / 30;

    // 5-point averaged iris centroids for sub-pixel stability
    const leftIris = averageLandmarks(lm, LEFT_IRIS_POINTS);
    const rightIris = averageLandmarks(lm, RIGHT_IRIS_POINTS);

    // Roll-corrected rigid eye-corner projections (immune to upper-eyelid droop!)
    const leftRigid = computeRigidEyeProjection(leftIris, lm[LEFT_EYE_OUTER], lm[LEFT_EYE_INNER]);
    const rightRigid = computeRigidEyeProjection(rightIris, lm[RIGHT_EYE_INNER], lm[RIGHT_EYE_OUTER]);

    // Rigid nose-bridge reference for vertical eye drop (also eyelid-independent)
    const interCanthal = Math.max(
      1e-4,
      Math.hypot(lm[RIGHT_EYE_INNER].x - lm[LEFT_EYE_INNER].x, lm[RIGHT_EYE_INNER].y - lm[LEFT_EYE_INNER].y),
    );
    const avgIrisYRelBridge =
      (((leftIris.y + rightIris.y) * 0.5) - lm[NOSE_BRIDGE].y) / interCanthal;

    // All 8 neural ARKit eye-look blendshapes
    const lookOutL = blend.get('eyeLookOutLeft') ?? 0;
    const lookInL = blend.get('eyeLookInLeft') ?? 0;
    const lookUpL = blend.get('eyeLookUpLeft') ?? 0;
    const lookDownL = blend.get('eyeLookDownLeft') ?? 0;

    const lookOutR = blend.get('eyeLookOutRight') ?? 0;
    const lookInR = blend.get('eyeLookInRight') ?? 0;
    const lookUpR = blend.get('eyeLookUpRight') ?? 0;
    const lookDownR = blend.get('eyeLookDownRight') ?? 0;

    // Mirrored webcam horizontal sign: looking toward screen right -> positive H
    const bsHorizL = lookInL - lookOutL;
    const bsHorizR = lookOutR - lookInR;
    const bsVertL = lookDownL - lookUpL;
    const bsVertR = lookDownR - lookUpR;

    const avgEx = (leftRigid.ex + rightRigid.ex) * 0.5;
    const avgEy = (leftRigid.ey + rightRigid.ey) * 0.5;
    const bsH = (bsHorizL + bsHorizR) * 0.5;
    const bsV = (bsVertL + bsVertR) * 0.5;

    // Combined pure eye-movement diagnostic readout in [-1..+1]
    const eyeSignal = {
      h: clampSigned(-avgEx * 4.5 + bsH * 1.15),
      v: clampSigned(avgEy * 5.0 + bsV * 1.25),
    };

    if (this.mode === 'head') {
      return {
        feature: [yaw, pitch, roll, yaw * yaw, pitch * pitch, yaw * pitch],
        eyeSignal,
      };
    }

    // Pure eye feature vector (13 head-independent eye measurements)
    const pureEyeFeatures = [
      leftRigid.ex,
      leftRigid.ey,
      rightRigid.ex,
      rightRigid.ey,
      avgEx,
      avgEy,
      avgIrisYRelBridge,
      bsHorizL,
      bsHorizR,
      bsVertL,
      bsVertR,
      avgEx * avgEx,
      avgEy * avgEy,
    ];

    if (this.eyeOnlyMode) {
      return { feature: pureEyeFeatures, eyeSignal };
    }

    // Optional Eye + Head Assist mode appends heavily regularized head pose at the end
    return {
      feature: [...pureEyeFeatures, yaw, pitch],
      eyeSignal,
    };
  }

  private predictScreen(
    feature: number[],
    head: HeadPose,
    eyeSignal: { h: number; v: number },
  ): { x: number; y: number; calibrated: boolean } {
    if (this.regX.isFitted && this.regY.isFitted) {
      const px = this.regX.predict(feature);
      const py = this.regY.predict(feature);
      if (px !== null && py !== null) {
        return {
          x: applyGain(px, this.sensitivityGain),
          y: applyGain(py, this.sensitivityGain),
          calibrated: true,
        };
      }
    }

    if (this.mode === 'head') {
      const x = clamp01(0.5 - (head.yaw - this.headZeroYaw) / 28);
      const y = clamp01(0.5 + (head.pitch - this.headZeroPitch) / 20);
      return { x, y, calibrated: false };
    }

    // Uncalibrated pure-eye response (zero head yaw/pitch!) so eyes immediately move the cursor
    const rawX = 0.5 + eyeSignal.h * 0.45;
    const rawY = 0.5 + eyeSignal.v * 0.45;
    return {
      x: applyGain(rawX, this.sensitivityGain),
      y: applyGain(rawY, this.sensitivityGain),
      calibrated: false,
    };
  }
}

function averageLandmarks(lm: NormalizedLandmark[], indices: number[]): { x: number; y: number } {
  let sx = 0;
  let sy = 0;
  for (const idx of indices) {
    sx += lm[idx].x;
    sy += lm[idx].y;
  }
  return { x: sx / indices.length, y: sy / indices.length };
}

/**
 * Projects iris center onto the rigid eye-corner axis (u = left->right corner,
 * v = perpendicular downward normal), normalized by rigid eye width W.
 * Completely immune to head roll and upper-eyelid droop when looking down.
 */
function computeRigidEyeProjection(
  iris: { x: number; y: number },
  leftCorner: NormalizedLandmark,
  rightCorner: NormalizedLandmark,
): { ex: number; ey: number } {
  const dx = rightCorner.x - leftCorner.x;
  const dy = rightCorner.y - leftCorner.y;
  const w = Math.max(1e-4, Math.hypot(dx, dy));

  // Unit basis along eye-corner axis (u) and perpendicular downward axis (v)
  const ux = dx / w;
  const uy = dy / w;
  const vx = -uy;
  const vy = ux;

  const mx = (leftCorner.x + rightCorner.x) * 0.5;
  const my = (leftCorner.y + rightCorner.y) * 0.5;

  const rx = iris.x - mx;
  const ry = iris.y - my;

  const ex = (rx * ux + ry * uy) / w;
  const ey = (rx * vx + ry * vy) / w;

  return {
    ex: Math.max(-0.5, Math.min(0.5, ex)),
    ey: Math.max(-0.5, Math.min(0.5, ey)),
  };
}

function extractHeadPose(matrix?: Float32Array | number[]): HeadPose {
  if (!matrix || matrix.length < 16) {
    return { yaw: 0, pitch: 0, roll: 0 };
  }
  const r00 = matrix[0];
  const r10 = matrix[1];
  const r20 = matrix[2];
  const r21 = matrix[6];
  const r22 = matrix[10];

  const sy = Math.sqrt(r00 * r00 + r10 * r10);
  const pitch = Math.atan2(r21, r22) * (180 / Math.PI);
  const yaw = Math.atan2(-r20, sy) * (180 / Math.PI);
  const roll = Math.atan2(r10, r00) * (180 / Math.PI);
  return { yaw, pitch, roll };
}

function applyGain(val: number, gain: number): number {
  return clamp01(0.5 + (val - 0.5) * gain);
}

function clamp01(v: number): number {
  if (!Number.isFinite(v)) return 0.5;
  return Math.max(0, Math.min(1, v));
}

function clampSigned(v: number): number {
  if (!Number.isFinite(v)) return 0;
  return Math.max(-1, Math.min(1, v));
}
