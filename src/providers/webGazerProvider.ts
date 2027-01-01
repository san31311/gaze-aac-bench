import type { GazeFrame, GazeProvider, ProviderMeta } from './types';

interface WebGazerGlobal {
  setRegression(name: string): WebGazerGlobal;
  setTracker(name: string): WebGazerGlobal;
  setGazeListener(cb: (data: { x: number; y: number } | null, elapsedTime: number) => void): WebGazerGlobal;
  begin(): Promise<WebGazerGlobal>;
  end(): void;
  pause(): WebGazerGlobal;
  resume(): WebGazerGlobal;
  clearData(): void;
  recordScreenPosition(x: number, y: number, eventType?: string): void;
  showVideoPreview(show: boolean): WebGazerGlobal;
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
    if (document.querySelector(`script[data-gaze-src="${src}"]`)) {
      resolve();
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
    privacy: '100% on-device (TF.js FaceMesh)',
    supportsExternalCalibration: true,
    supportsBlendshapes: false,
    notes: 'Classic webcam eye-tracking reference library using FaceMesh eye patches + Ridge Regression. Useful baseline for comparing drift.',
  };

  private active = false;

  async start(
    _videoElement: HTMLVideoElement,
    onFrame: (frame: GazeFrame) => void,
    onStatus?: (msg: string) => void,
  ): Promise<void> {
    await this.stop();
    onStatus?.('Loading WebGazer.js bundle...');
    await loadScriptOnce('/webgazer.js');

    const wg = window.webgazer;
    if (!wg) {
      throw new Error('WebGazer global failed to initialize');
    }

    this.active = true;
    onStatus?.('Starting WebGazer.js (requesting camera & loading FaceMesh)...');

    wg.saveDataAcrossSessions(false)
      .applyKalmanFilter(false) // Let our unified SignalPipeline compare filters fairly
      .showVideoPreview(false)
      .showPredictionPoints(false)
      .showFaceOverlay(false)
      .showFaceFeedbackBox(false)
      .setRegression('ridge')
      .setGazeListener((data) => {
        if (!this.active || !data) return;
        const x = data.x / Math.max(window.innerWidth, 1);
        const y = data.y / Math.max(window.innerHeight, 1);
        onFrame({
          timestampMs: performance.now(),
          x: Math.max(0, Math.min(1, x)),
          y: Math.max(0, Math.min(1, y)),
          confidence: 0.8,
          isBlink: false,
        });
      });

    await wg.begin();
    onStatus?.('WebGazer.js live — run 9-point calibration to train ridge regression');
  }

  async stop(): Promise<void> {
    this.active = false;
    if (window.webgazer) {
      try {
        window.webgazer.end();
      } catch {
        // ignore cleanup error if not started
      }
    }
    // Remove leftover DOM nodes WebGazer may have appended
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
}
