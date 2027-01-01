import { WebcamClient, WebEyeTrackProxy, type GazeResult } from '@koyukan/webeyetrack';
import { computeEyeSpanFromNormalizedLandmarks } from '../filters/proximity';
import { RidgeRegressor } from '../filters/ridge';
import type { GazeFrame, GazeProvider, ProviderMeta } from './types';

interface CalibSample {
  eyePatch: ImageData;
  headVector: number[];
  faceOrigin3D: number[];
  normPog: [number, number]; // [-0.5, 0.5]
  postFeature: number[];
  targetX: number;
  targetY: number;
}

export class WebEyeTrackProvider implements GazeProvider {
  readonly meta: ProviderMeta = {
    id: 'webeyetrack',
    name: 'WebEyeTrack (BlazeGaze CNN + Eye Gain)',
    shortName: 'WebEyeTrack',
    category: 'Open-Source DL',
    privacy: '100% on-device (Web Worker + TF.js)',
    supportsExternalCalibration: true,
    supportsBlendshapes: true,
    notes: '670 KB BlazeGaze CNN + few-shot adaptation enhanced with a standardized pure-eye Ridge calibration layer so eyes span the full screen without head turns.',
  };

  private webcamClient: WebcamClient | null = null;
  private proxy: WebEyeTrackProxy | null = null;
  private lastResult: GazeResult | null = null;
  private lastPostFeature: number[] | null = null;
  private calibSamples: CalibSample[] = [];
  private postRegX = new RidgeRegressor(0.45);
  private postRegY = new RidgeRegressor(0.45);
  private sensitivityGain = 1.05;
  private onStatusCb?: (msg: string) => void;
  private lastResultMs = 0;
  private watchdogId: number | null = null;

  setSensitivityGain(gain: number): void {
    this.sensitivityGain = Math.max(0.6, Math.min(2.0, gain));
  }

  async start(
    videoElement: HTMLVideoElement,
    onFrame: (frame: GazeFrame) => void,
    onStatus?: (msg: string) => void,
  ): Promise<void> {
    this.onStatusCb = onStatus;
    await this.stop();

    if (!videoElement.id) {
      videoElement.id = 'tracker-video';
    }

    onStatus?.('Loading BlazeGaze CNN worker (first run downloads MediaPipe mesh)...');

    this.webcamClient = new WebcamClient(videoElement.id);
    this.proxy = new WebEyeTrackProxy(this.webcamClient, {
      workerUrl: `${window.location.origin}/webeyetrack.worker.js`,
      modelPath: `${window.location.origin}/web/model.json`,
    });

    let firstFrameReceived = false;
    this.lastResultMs = performance.now();

    this.watchdogId = window.setInterval(() => {
      if (firstFrameReceived && performance.now() - this.lastResultMs > 650) {
        onFrame({
          timestampMs: performance.now(),
          x: 0.5,
          y: 0.5,
          confidence: 0,
          isBlink: false,
          hasGaze: false,
          eyeSpanRatio: 0,
          proximity: 'no-face',
        });
      }
    }, 300);

    this.proxy.onGazeResults = (result: GazeResult) => {
      if (!result || !result.normPog || result.normPog.length < 2) return;
      this.lastResult = result;
      this.lastResultMs = performance.now();

      if (!firstFrameReceived) {
        firstFrameReceived = true;
        onStatus?.('WebEyeTrack live — keep head STILL and run 9-pt calibration using eyes only');
      }

      const rawX = Math.max(0, Math.min(1, result.normPog[0] + 0.5));
      const rawY = Math.max(0, Math.min(1, result.normPog[1] + 0.5));
      const eyeSpanRatio = computeEyeSpanFromNormalizedLandmarks(result.facialLandmarks);

      const bs = extractBlendshapes(result.faceBlendshapes);
      const isBlink = result.gazeState === 'closed' || (bs.leftBlink > 0.58 && bs.rightBlink > 0.58);
      const leftWink = bs.leftBlink > 0.62 && bs.rightBlink < 0.28;
      const rightWink = bs.rightBlink > 0.62 && bs.leftBlink < 0.28;

      const postFeature = [
        result.normPog[0],
        result.normPog[1],
        bs.horizL,
        bs.horizR,
        bs.vertL,
        bs.vertR,
      ];
      this.lastPostFeature = postFeature;

      let outX = rawX;
      let outY = rawY;
      if (this.postRegX.isFitted && this.postRegY.isFitted) {
        const px = this.postRegX.predict(postFeature);
        const py = this.postRegY.predict(postFeature);
        if (px !== null && py !== null) {
          outX = px;
          outY = py;
        }
      }

      outX = applyGain(outX, this.sensitivityGain);
      outY = applyGain(outY, this.sensitivityGain);

      const totalSec = result.durations
        ? Object.values(result.durations).reduce((a, b) => a + (Number.isFinite(b) ? b : 0), 0)
        : undefined;

      const headVec = result.headVector;
      const headPose =
        headVec && headVec.length >= 3
          ? {
              yaw: (Math.atan2(headVec[0], Math.max(Math.abs(headVec[2]), 1e-4)) * 180) / Math.PI,
              pitch: (Math.atan2(headVec[1], Math.max(Math.abs(headVec[2]), 1e-4)) * 180) / Math.PI,
              roll: 0,
            }
          : undefined;

      onFrame({
        timestampMs: this.lastResultMs,
        x: outX,
        y: outY,
        confidence: isBlink ? 0.2 : 0.9,
        isBlink,
        hasGaze: true,
        eyeSpanRatio: eyeSpanRatio > 0 ? eyeSpanRatio : undefined,
        proximity: eyeSpanRatio > 0 ? undefined : 'optimal',
        leftBlinkScore: bs.leftBlink,
        rightBlinkScore: bs.rightBlink,
        leftWink,
        rightWink,
        browRaise: bs.browUp > 0.55,
        headPose,
        eyeSignal: {
          h: Math.max(-1, Math.min(1, (bs.horizL + bs.horizR) * 0.7 + result.normPog[0])),
          v: Math.max(-1, Math.min(1, (bs.vertL + bs.vertR) * 0.8 + result.normPog[1])),
        },
        latencyMs: totalSec !== undefined ? totalSec * 1000 : undefined,
      });
    };
  }

  async stop(): Promise<void> {
    if (this.watchdogId !== null) {
      clearInterval(this.watchdogId);
      this.watchdogId = null;
    }
    this.lastResult = null;
    this.lastPostFeature = null;
    this.calibSamples = [];
    this.postRegX.reset();
    this.postRegY.reset();
    if (this.proxy) {
      try {
        this.proxy.dispose();
      } catch {
        // ignore disposal errors
      }
      this.proxy = null;
    }
    if (this.webcamClient) {
      try {
        this.webcamClient.dispose();
      } catch {
        // ignore disposal errors
      }
      this.webcamClient = null;
    }
  }

  beginCalibration(): void {
    this.calibSamples = [];
    this.postRegX.reset();
    this.postRegY.reset();
    this.proxy?.resetAllBuffers();
  }

  recordCalibrationSample(targetX: number, targetY: number): void {
    const r = this.lastResult;
    if (!r || !r.eyePatch || !r.headVector || !r.faceOrigin3D || !this.lastPostFeature) return;
    if (r.gazeState === 'closed') return;

    this.calibSamples.push({
      eyePatch: r.eyePatch,
      headVector: [...r.headVector],
      faceOrigin3D: [...r.faceOrigin3D],
      normPog: [targetX - 0.5, targetY - 0.5],
      postFeature: [...this.lastPostFeature],
      targetX,
      targetY,
    });
  }

  async finishCalibration(): Promise<void> {
    if (!this.proxy || this.calibSamples.length === 0) return;

    // 1. Fit standardized post-mapping Ridge regressor on pure eye-look + BlazeGaze PoG
    this.postRegX.fit(
      this.calibSamples.map((s) => s.postFeature),
      this.calibSamples.map((s) => s.targetX),
    );
    this.postRegY.fit(
      this.calibSamples.map((s) => s.postFeature),
      this.calibSamples.map((s) => s.targetY),
    );

    // 2. Also run BlazeGaze on-device few-shot personalization
    const maxSamples = 27;
    const step = Math.max(1, Math.floor(this.calibSamples.length / maxSamples));
    const selected = this.calibSamples.filter((_, idx) => idx % step === 0).slice(0, maxSamples);

    this.onStatusCb?.(`Personalizing BlazeGaze + Eye-Gain mapper on ${selected.length} samples...`);
    try {
      await this.proxy.adapt(
        selected.map((s) => s.eyePatch),
        selected.map((s) => s.headVector),
        selected.map((s) => s.faceOrigin3D),
        selected.map((s) => s.normPog),
        8,
        4e-4,
        'calib',
      );
      this.onStatusCb?.(`WebEyeTrack calibrated (${selected.length} samples + Eye-Gain mapper active)`);
    } catch (err) {
      this.onStatusCb?.(`WebEyeTrack Eye-Gain calibrated (CNN adapt note: ${err instanceof Error ? err.message : String(err)})`);
    }
  }

  addImplicitAnchor(targetX: number, targetY: number): void {
    const r = this.lastResult;
    if (!this.proxy || !r || !r.eyePatch || !r.headVector || !r.faceOrigin3D) return;
    if (r.gazeState === 'closed') return;
    void this.proxy
      .adapt(
        [r.eyePatch],
        [[...r.headVector]],
        [[...r.faceOrigin3D]],
        [[targetX - 0.5, targetY - 0.5]],
        1,
        1e-5,
        'click',
      )
      .catch(() => {});
  }
}

function extractBlendshapes(blendshapes: GazeResult['faceBlendshapes'] | undefined) {
  let leftBlink = 0;
  let rightBlink = 0;
  let browUp = 0;
  let lookOutL = 0;
  let lookInL = 0;
  let lookUpL = 0;
  let lookDownL = 0;
  let lookOutR = 0;
  let lookInR = 0;
  let lookUpR = 0;
  let lookDownR = 0;

  const cats = blendshapes?.[0]?.categories;
  if (cats) {
    for (const c of cats) {
      switch (c.categoryName) {
        case 'eyeBlinkLeft': leftBlink = c.score; break;
        case 'eyeBlinkRight': rightBlink = c.score; break;
        case 'browInnerUp': browUp = c.score; break;
        case 'eyeLookOutLeft': lookOutL = c.score; break;
        case 'eyeLookInLeft': lookInL = c.score; break;
        case 'eyeLookUpLeft': lookUpL = c.score; break;
        case 'eyeLookDownLeft': lookDownL = c.score; break;
        case 'eyeLookOutRight': lookOutR = c.score; break;
        case 'eyeLookInRight': lookInR = c.score; break;
        case 'eyeLookUpRight': lookUpR = c.score; break;
        case 'eyeLookDownRight': lookDownR = c.score; break;
      }
    }
  }

  return {
    leftBlink,
    rightBlink,
    browUp,
    horizL: lookInL - lookOutL,
    horizR: lookOutR - lookInR,
    vertL: lookDownL - lookUpL,
    vertR: lookDownR - lookUpR,
  };
}

function applyGain(val: number, gain: number): number {
  if (!Number.isFinite(val)) return 0.5;
  return Math.max(0, Math.min(1, 0.5 + (val - 0.5) * gain));
}
