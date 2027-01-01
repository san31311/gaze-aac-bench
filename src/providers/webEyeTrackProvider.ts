import { WebcamClient, WebEyeTrackProxy, type GazeResult } from '@koyukan/webeyetrack';
import { computeEyeSpanFromNormalizedLandmarks } from '../filters/proximity';
import type { GazeFrame, GazeProvider, ProviderMeta } from './types';

interface CalibSample {
  eyePatch: ImageData;
  headVector: number[];
  faceOrigin3D: number[];
  normPog: [number, number]; // [-0.5, 0.5]
}

export class WebEyeTrackProvider implements GazeProvider {
  readonly meta: ProviderMeta = {
    id: 'webeyetrack',
    name: 'WebEyeTrack (BlazeGaze CNN)',
    shortName: 'WebEyeTrack',
    category: 'Open-Source DL',
    privacy: '100% on-device (Web Worker + TF.js)',
    supportsExternalCalibration: true,
    supportsBlendshapes: true,
    notes: 'Lightweight 670 KB CNN with metric head pose, EAR blink suppression, and on-device few-shot personalization.',
  };

  private webcamClient: WebcamClient | null = null;
  private proxy: WebEyeTrackProxy | null = null;
  private lastResult: GazeResult | null = null;
  private calibSamples: CalibSample[] = [];
  private onStatusCb?: (msg: string) => void;
  private lastResultMs = 0;
  private watchdogId: number | null = null;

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

    // Watchdog: if no face result arrives for >650ms, turn proximity marker orange (no-face)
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
        onStatus?.('WebEyeTrack live — check green distance marker, then run 9-point calibration');
      }

      const x = Math.max(0, Math.min(1, result.normPog[0] + 0.5));
      const y = Math.max(0, Math.min(1, result.normPog[1] + 0.5));
      const eyeSpanRatio = computeEyeSpanFromNormalizedLandmarks(result.facialLandmarks);

      const { leftBlink, rightBlink, browUp } = extractBlendshapes(result.faceBlendshapes);
      const isBlink = result.gazeState === 'closed' || (leftBlink > 0.58 && rightBlink > 0.58);
      const leftWink = leftBlink > 0.62 && rightBlink < 0.28;
      const rightWink = rightBlink > 0.62 && leftBlink < 0.28;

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
        x,
        y,
        confidence: isBlink ? 0.2 : 0.9,
        isBlink,
        hasGaze: true,
        eyeSpanRatio: eyeSpanRatio > 0 ? eyeSpanRatio : undefined,
        proximity: eyeSpanRatio > 0 ? undefined : 'optimal',
        leftBlinkScore: leftBlink,
        rightBlinkScore: rightBlink,
        leftWink,
        rightWink,
        browRaise: browUp > 0.55,
        headPose,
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
    this.calibSamples = [];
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
    this.proxy?.resetAllBuffers();
  }

  recordCalibrationSample(targetX: number, targetY: number): void {
    const r = this.lastResult;
    if (!r || !r.eyePatch || !r.headVector || !r.faceOrigin3D) return;
    if (r.gazeState === 'closed') return;

    this.calibSamples.push({
      eyePatch: r.eyePatch,
      headVector: [...r.headVector],
      faceOrigin3D: [...r.faceOrigin3D],
      normPog: [targetX - 0.5, targetY - 0.5],
    });
  }

  async finishCalibration(): Promise<void> {
    if (!this.proxy || this.calibSamples.length === 0) return;

    const maxSamples = 18;
    const step = Math.max(1, Math.floor(this.calibSamples.length / maxSamples));
    const selected = this.calibSamples.filter((_, idx) => idx % step === 0).slice(0, maxSamples);

    this.onStatusCb?.(`Personalizing BlazeGaze on ${selected.length} calibration samples...`);
    try {
      await this.proxy.adapt(
        selected.map((s) => s.eyePatch),
        selected.map((s) => s.headVector),
        selected.map((s) => s.faceOrigin3D),
        selected.map((s) => s.normPog),
        3,
        1e-4,
        'calib',
      );
      this.onStatusCb?.(`WebEyeTrack calibrated (${selected.length} few-shot samples)`);
    } catch (err) {
      this.onStatusCb?.(`WebEyeTrack calibration warning: ${err instanceof Error ? err.message : String(err)}`);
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

function extractBlendshapes(
  blendshapes: GazeResult['faceBlendshapes'] | undefined,
): { leftBlink: number; rightBlink: number; browUp: number } {
  let leftBlink = 0;
  let rightBlink = 0;
  let browUp = 0;
  const cats = blendshapes?.[0]?.categories;
  if (!cats) return { leftBlink, rightBlink, browUp };
  for (const c of cats) {
    if (c.categoryName === 'eyeBlinkLeft') leftBlink = c.score;
    else if (c.categoryName === 'eyeBlinkRight') rightBlink = c.score;
    else if (c.categoryName === 'browInnerUp') browUp = c.score;
  }
  return { leftBlink, rightBlink, browUp };
}
