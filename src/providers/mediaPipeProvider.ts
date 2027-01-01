import { FaceLandmarker, FilesetResolver, type NormalizedLandmark } from '@mediapipe/tasks-vision';
import { computeEyeSpanFromNormalizedLandmarks } from '../filters/proximity';
import { RidgeRegressor } from '../filters/ridge';
import type { GazeFrame, GazeProvider, HeadPose, ProviderMeta } from './types';

const FACE_LANDMARKER_MODEL_URL =
  'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task';

// Key MediaPipe FaceMesh indices (478-landmark topology with iris)
const LEFT_IRIS_CENTER = 468;
const RIGHT_IRIS_CENTER = 473;
const LEFT_EYE_INNER = 133;
const LEFT_EYE_OUTER = 33;
const LEFT_EYE_TOP = 159;
const LEFT_EYE_BOTTOM = 145;
const RIGHT_EYE_INNER = 362;
const RIGHT_EYE_OUTER = 263;
const RIGHT_EYE_TOP = 386;
const RIGHT_EYE_BOTTOM = 374;

type MediaPipeMode = 'iris' | 'head';

export class MediaPipeProvider implements GazeProvider {
  readonly meta: ProviderMeta;

  private readonly mode: MediaPipeMode;
  private landmarker: FaceLandmarker | null = null;
  private stream: MediaStream | null = null;
  private rafId: number | null = null;
  private running = false;
  private lastVideoTime = -1;

  private regX = new RidgeRegressor(0.03);
  private regY = new RidgeRegressor(0.03);
  private calibFeatures: number[][] = [];
  private calibTargetsX: number[] = [];
  private calibTargetsY: number[] = [];
  private lastFeature: number[] | null = null;

  private headZeroYaw = 0;
  private headZeroPitch = 0;

  constructor(mode: MediaPipeMode) {
    this.mode = mode;
    this.meta =
      mode === 'iris'
        ? {
            id: 'mediapipe-iris',
            name: 'MediaPipe Iris + Head Pose (Ridge)',
            shortName: 'MediaPipe Iris',
            category: 'Open-Source CV',
            privacy: '100% on-device (WASM + WebGL)',
            supportsExternalCalibration: true,
            supportsBlendshapes: true,
            notes: '478 face/iris landmarks + 3D head pose mapped via quadratic Ridge regression, plus 52 ARKit blendshapes for wink/blink switches.',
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

  async start(
    videoElement: HTMLVideoElement,
    onFrame: (frame: GazeFrame) => void,
    onStatus?: (msg: string) => void,
  ): Promise<void> {
    await this.stop();
    this.running = true;

    onStatus?.('Requesting webcam access...');
    this.stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: 'user' },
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

    onStatus?.(
      this.mode === 'iris'
        ? 'MediaPipe Iris live — check green distance marker, then run 9-point calibration'
        : 'MediaPipe Head Pointer live — calibrate or move head gently',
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
          const feature = this.extractFeatures(landmarks, headPose, blendMap);
          this.lastFeature = feature;

          const { x, y, calibrated } = this.predictScreen(feature, headPose);

          onFrame({
            timestampMs: performance.now(),
            x,
            y,
            confidence: isBlink ? 0.2 : calibrated ? 0.92 : 0.6,
            isBlink,
            hasGaze: true,
            eyeSpanRatio,
            leftBlinkScore: leftBlink,
            rightBlinkScore: rightBlink,
            leftWink,
            rightWink,
            browRaise: browUp > 0.55,
            headPose,
            latencyMs,
          });
        } else {
          // No face in view -> immediately turn proximity marker orange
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
    this.regX.fit(this.calibFeatures, this.calibTargetsX);
    this.regY.fit(this.calibFeatures, this.calibTargetsY);
  }

  addImplicitAnchor(targetX: number, targetY: number): void {
    if (!this.lastFeature || !this.regX.isFitted) return;
    this.calibFeatures.push([...this.lastFeature]);
    this.calibTargetsX.push(targetX);
    this.calibTargetsY.push(targetY);
    if (this.calibFeatures.length > 220) {
      this.calibFeatures.shift();
      this.calibTargetsX.shift();
      this.calibTargetsY.shift();
    }
    this.regX.fit(this.calibFeatures, this.calibTargetsX);
    this.regY.fit(this.calibFeatures, this.calibTargetsY);
  }

  private extractFeatures(
    lm: NormalizedLandmark[],
    head: HeadPose,
    blend: Map<string, number>,
  ): number[] {
    const yaw = head.yaw / 30;
    const pitch = head.pitch / 25;
    const roll = head.roll / 30;

    if (this.mode === 'head') {
      return [yaw, pitch, roll, yaw * yaw, pitch * pitch, yaw * pitch];
    }

    const lRatio = computeIrisRatio(
      lm[LEFT_IRIS_CENTER],
      lm[LEFT_EYE_OUTER],
      lm[LEFT_EYE_INNER],
      lm[LEFT_EYE_TOP],
      lm[LEFT_EYE_BOTTOM],
    );
    const rRatio = computeIrisRatio(
      lm[RIGHT_IRIS_CENTER],
      lm[RIGHT_EYE_INNER],
      lm[RIGHT_EYE_OUTER],
      lm[RIGHT_EYE_TOP],
      lm[RIGHT_EYE_BOTTOM],
    );

    const avgIx = (lRatio.rx + rRatio.rx) * 0.5;
    const avgIy = (lRatio.ry + rRatio.ry) * 0.5;

    const lookHoriz =
      ((blend.get('eyeLookOutLeft') ?? 0) +
        (blend.get('eyeLookInRight') ?? 0) -
        (blend.get('eyeLookInLeft') ?? 0) -
        (blend.get('eyeLookOutRight') ?? 0)) *
      0.5;
    const lookVert =
      ((blend.get('eyeLookDownLeft') ?? 0) +
        (blend.get('eyeLookDownRight') ?? 0) -
        (blend.get('eyeLookUpLeft') ?? 0) -
        (blend.get('eyeLookUpRight') ?? 0)) *
      0.5;

    return [
      lRatio.rx,
      lRatio.ry,
      rRatio.rx,
      rRatio.ry,
      lookHoriz,
      lookVert,
      yaw,
      pitch,
      roll,
      avgIx * avgIx,
      avgIy * avgIy,
      avgIx * yaw,
      avgIy * pitch,
    ];
  }

  private predictScreen(
    feature: number[],
    head: HeadPose,
  ): { x: number; y: number; calibrated: boolean } {
    if (this.regX.isFitted && this.regY.isFitted) {
      const px = this.regX.predict(feature);
      const py = this.regY.predict(feature);
      if (px !== null && py !== null) {
        return {
          x: clamp01(px),
          y: clamp01(py),
          calibrated: true,
        };
      }
    }

    if (this.mode === 'head') {
      const x = clamp01(0.5 - (head.yaw - this.headZeroYaw) / 28);
      const y = clamp01(0.5 + (head.pitch - this.headZeroPitch) / 20);
      return { x, y, calibrated: false };
    }

    const avgIx = (feature[0] + feature[2]) * 0.5;
    const lookVert = feature[5];
    const yaw = feature[6];
    const pitch = feature[7];
    const x = clamp01(0.5 - (avgIx - 0.5) * 2.2 - yaw * 0.55);
    const y = clamp01(0.5 + lookVert * 0.65 + pitch * 0.55);
    return { x, y, calibrated: false };
  }
}

function computeIrisRatio(
  iris: NormalizedLandmark,
  leftCorner: NormalizedLandmark,
  rightCorner: NormalizedLandmark,
  topLid: NormalizedLandmark,
  bottomLid: NormalizedLandmark,
): { rx: number; ry: number } {
  const dx = rightCorner.x - leftCorner.x;
  const dy = bottomLid.y - topLid.y;
  const rx = Math.abs(dx) > 1e-5 ? (iris.x - leftCorner.x) / dx : 0.5;
  const ry = Math.abs(dy) > 1e-5 ? (iris.y - topLid.y) / dy : 0.5;
  return {
    rx: Math.max(-0.5, Math.min(1.5, rx)),
    ry: Math.max(-0.5, Math.min(1.5, ry)),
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

function clamp01(v: number): number {
  if (!Number.isFinite(v)) return 0.5;
  return Math.max(0, Math.min(1, v));
}
