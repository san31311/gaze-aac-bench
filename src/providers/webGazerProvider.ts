import { computeEyeSpanFromPixelPositions } from '../filters/proximity';
import type { GazeFrame, GazeProvider, ProviderMeta } from './types';

interface WebGazerTracker {
  getPositions?: () => number[][] | null;
}

interface WebGazerGlobal {
  params: {
    faceMeshSolutionPath: string;
    videoContainerId: string;
    videoElementId: string;
    [key: string]: unknown;
  };
  setRegression(name: string): WebGazerGlobal;
  setTracker(name: string): WebGazerGlobal;
  getTracker(): WebGazerTracker | null;
  setGazeListener(cb: (data: { x: number; y: number } | null, elapsedTime: number) => void): WebGazerGlobal;
  begin(): Promise<WebGazerGlobal>;
  end(): void;
  pause(): WebGazerGlobal;
  resume(): WebGazerGlobal;
  clearData(): void;
  recordScreenPosition(x: number, y: number, eventType?: string): void;
  showVideoPreview(show: boolean): WebGazerGlobal;
  showVideo(show: boolean): WebGazerGlobal;
  showPredictionPoints(show: boolean): WebGazerGlobal;
  showFaceOverlay(show: boolean): WebGazerGlobal;
  showFaceFeedbackBox(show: boolean): WebGazerGlobal;
  applyKalmanFilter(enable: boolean): WebGazerGlobal;
  saveDataAcrossSessions(save: boolean): WebGazerGlobal;
}

declare global {
  interface Window {
    webgazer?: WebGazerGlobal;
  }
}

function loadScriptOnce(src: string): Promise<void> {
  return new Promise((resolve, reject) => {
    if (window.webgazer) {
      resolve();
      return;
    }
    const existing = document.querySelector<HTMLScriptElement>(`script[data-gaze-src="${src}"]`);
    if (existing) {
      existing.addEventListener('load', () => resolve(), { once: true });
      existing.addEventListener('error', () => reject(new Error(`Failed to load ${src}`)), { once: true });
      return;
    }
    const script = document.createElement('script');
    script.src = src;
    script.async = true;
    script.dataset.gazeSrc = src;
    script.onload = () => resolve();
    script.onerror = () => reject(new Error(`Failed to load ${src}`));
    document.head.appendChild(script);
  });
}

export class WebGazerProvider implements GazeProvider {
  readonly meta: ProviderMeta = {
    id: 'webgazer',
    name: 'WebGazer.js (Brown HCI Ridge)',
    shortName: 'WebGazer.js',
    category: 'Open-Source Baseline',
    privacy: '100% on-device (TF.js + FaceMesh)',
    supportsExternalCalibration: true,
    supportsBlendshapes: false,
    notes: 'Classic webcam eye-tracking reference library using FaceMesh eye patches + Ridge Regression. Requires 9-pt calibration (or a few clicks) before gaze predictions begin.',
  };

  private active = false;
  private proximityTimer: number | null = null;
  private lastGazeEmitMs = 0;
  private hasReceivedPrediction = false;

  async start(
    videoElement: HTMLVideoElement,
    onFrame: (frame: GazeFrame) => void,
    onStatus?: (msg: string) => void,
  ): Promise<void> {
    await this.stop();
    onStatus?.('Loading WebGazer.js & local FaceMesh WASM assets...');
    await loadScriptOnce('/webgazer.js');

    const wg = window.webgazer;
    if (!wg) {
      throw new Error('WebGazer global failed to initialize');
    }

    // Point WebGazer to the local /mediapipe/face_mesh directory copied by Vite
    if (wg.params) {
      wg.params.faceMeshSolutionPath = `${window.location.origin}/mediapipe/face_mesh`;
      wg.params.camConstraints = {
        video: { width: { min: 640, ideal: 1280, max: 1920 }, height: { min: 480, ideal: 720, max: 1080 }, facingMode: 'user' },
      };
    }

    this.active = true;
    this.hasReceivedPrediction = false;
    this.lastGazeEmitMs = 0;

    onStatus?.('Starting WebGazer.js (requesting 720p camera & initializing FaceMesh)...');

    // Keep WebGazer's internal video active (not display:none) so Chrome/Safari never throttle decoding;
    // we tuck #webgazerVideoContainer invisibly offscreen and mirror its stream into our own preview dock.
    wg.saveDataAcrossSessions(false)
      .applyKalmanFilter(false)
      .setTracker('TFFacemesh')
      .setRegression('weightedRidge')
      .showVideoPreview(true)
      .showPredictionPoints(false)
      .showFaceOverlay(false)
      .showFaceFeedbackBox(false)
      .setGazeListener((data) => {
        if (!this.active) return;

        const eyeSpan = this.sampleEyeSpan(wg);

        if (!data || !Number.isFinite(data.x) || !Number.isFinite(data.y)) {
          return;
        }

        if (!this.hasReceivedPrediction) {
          this.hasReceivedPrediction = true;
          onStatus?.('WebGazer.js streaming live gaze predictions');
        }

        this.lastGazeEmitMs = performance.now();
        const x = data.x / Math.max(window.innerWidth, 1);
        const y = data.y / Math.max(window.innerHeight, 1);
        onFrame({
          timestampMs: this.lastGazeEmitMs,
          x: Math.max(0, Math.min(1, x)),
          y: Math.max(0, Math.min(1, y)),
          confidence: eyeSpan > 0 ? 0.85 : 0.4,
          isBlink: false,
          hasGaze: true,
          eyeSpanRatio: eyeSpan,
          proximity: eyeSpan > 0 ? undefined : 'no-face',
        });
      });

    await wg.begin();

    // Visually hide WebGazer's built-in DOM container without using display:none (keeps video decoding alive)
    const wgContainer = document.getElementById('webgazerVideoContainer');
    if (wgContainer) {
      wgContainer.style.opacity = '0';
      wgContainer.style.pointerEvents = 'none';
      wgContainer.style.width = '2px';
      wgContainer.style.height = '2px';
      wgContainer.style.overflow = 'hidden';
      wgContainer.style.zIndex = '-1';
    }

    // Mirror WebGazer's live camera stream into our GazeBench Webcam Preview dock
    const wgVideo = document.getElementById('webgazerVideoFeed') as HTMLVideoElement | null;
    if (wgVideo && wgVideo.srcObject) {
      videoElement.srcObject = wgVideo.srcObject;
      void videoElement.play().catch(() => {});
    }

    // Poll FaceMesh positions for live Green/Orange proximity even BEFORE calibration starts producing gaze
    this.proximityTimer = window.setInterval(() => {
      if (!this.active) return;
      const now = performance.now();
      // If gaze listener already emitted recently, skip duplicate heartbeat
      if (now - this.lastGazeEmitMs < 180) return;

      const eyeSpan = this.sampleEyeSpan(wg);
      onFrame({
        timestampMs: now,
        x: 0.5,
        y: 0.5,
        confidence: eyeSpan > 0 ? 0.5 : 0,
        isBlink: false,
        hasGaze: false,
        eyeSpanRatio: eyeSpan,
        proximity: eyeSpan > 0 ? undefined : 'no-face',
      });
    }, 120);

    onStatus?.('WebGazer.js live — run Calibrate (9-Pt) to train its Ridge model and begin gaze tracking');
  }

  async stop(): Promise<void> {
    this.active = false;
    if (this.proximityTimer !== null) {
      clearInterval(this.proximityTimer);
      this.proximityTimer = null;
    }

    // WebGazer's own end() does not stop MediaStream tracks — explicitly stop them so camera LED turns off cleanly
    const wgVideo = document.getElementById('webgazerVideoFeed') as HTMLVideoElement | null;
    const stream = wgVideo?.srcObject as MediaStream | null;
    if (stream && typeof stream.getTracks === 'function') {
      for (const track of stream.getTracks()) {
        try {
          track.stop();
        } catch {
          // ignore
        }
      }
    }

    if (window.webgazer) {
      try {
        window.webgazer.end();
      } catch {
        // ignore cleanup error if not started
      }
    }
    for (const id of ['webgazerVideoContainer', 'webgazerGazeDot']) {
      document.getElementById(id)?.remove();
    }
  }

  beginCalibration(): void {
    window.webgazer?.clearData();
  }

  recordCalibrationSample(targetX: number, targetY: number): void {
    if (!window.webgazer) return;
    const px = targetX * window.innerWidth;
    const py = targetY * window.innerHeight;
    window.webgazer.recordScreenPosition(px, py, 'click');
  }

  async finishCalibration(): Promise<void> {
    // WebGazer updates its ridge regression incrementally on recordScreenPosition
  }

  addImplicitAnchor(targetX: number, targetY: number): void {
    this.recordCalibrationSample(targetX, targetY);
  }

  private sampleEyeSpan(wg: WebGazerGlobal): number {
    try {
      const positions = wg.getTracker()?.getPositions?.();
      const wgVideo = document.getElementById('webgazerVideoFeed') as HTMLVideoElement | null;
      const w = wgVideo?.videoWidth || 640;
      const h = wgVideo?.videoHeight || 480;
      return computeEyeSpanFromPixelPositions(positions, w, h);
    } catch {
      return 0;
    }
  }
}
