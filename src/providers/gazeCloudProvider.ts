import type { GazeFrame, GazeProvider, ProviderMeta } from './types';

interface GazeCloudData {
  state: number; // 0 = valid, -1 = tracking lost, 1 = uncalibrated
  docX: number;
  docY: number;
  time: number;
}

interface GazeCloudAPIGlobal {
  StartEyeTracking(): void;
  StopEyeTracking(): void;
  OnResult?: (data: GazeCloudData) => void;
  OnCalibrationComplete?: () => void;
  OnCamDenied?: () => void;
  OnError?: (msg: string) => void;
  UseClickRecalibration?: boolean;
}

declare global {
  interface Window {
    GazeCloudAPI?: GazeCloudAPIGlobal;
  }
}

function loadGazeCloud(): Promise<void> {
  const src = 'https://api.gazerecorder.com/GazeCloudAPI.js';
  return new Promise((resolve, reject) => {
    if (window.GazeCloudAPI) {
      resolve();
      return;
    }
    const script = document.createElement('script');
    script.src = src;
    script.async = true;
    script.onload = () => resolve();
    script.onerror = () =>
      reject(new Error('Could not load GazeCloudAPI.js (requires internet access to api.gazerecorder.com)'));
    document.head.appendChild(script);
  });
}

export class GazeCloudProvider implements GazeProvider {
  readonly meta: ProviderMeta = {
    id: 'gazecloud',
    name: 'GazeCloudAPI (GazeRecorder)',
    shortName: 'GazeCloudAPI',
    category: 'Cloud API',
    privacy: 'Proprietary external API (non-commercial free tier)',
    supportsExternalCalibration: false,
    supportsBlendshapes: false,
    notes: 'Uses GazeRecorder’s built-in calibration overlay & proprietary optical-flow engine. Requires internet access; good external accuracy reference.',
  };

  private active = false;

  async start(
    _videoElement: HTMLVideoElement,
    onFrame: (frame: GazeFrame) => void,
    onStatus?: (msg: string) => void,
  ): Promise<void> {
    await this.stop();
    onStatus?.('Loading GazeCloudAPI.js from api.gazerecorder.com...');
    await loadGazeCloud();

    const api = window.GazeCloudAPI;
    if (!api) throw new Error('GazeCloudAPI failed to load');

    this.active = true;
    api.UseClickRecalibration = true;

    api.OnCalibrationComplete = () => {
      onStatus?.('GazeCloudAPI calibration complete — streaming live gaze');
    };
    api.OnCamDenied = () => {
      onStatus?.('GazeCloudAPI: webcam access denied');
    };
    api.OnError = (msg: string) => {
      onStatus?.(`GazeCloudAPI error: ${msg}`);
    };
    api.OnResult = (data: GazeCloudData) => {
      if (!this.active) return;
      if (data.state !== 0) {
        onFrame({
          timestampMs: performance.now(),
          x: 0.5,
          y: 0.5,
          confidence: 0,
          isBlink: false,
          hasGaze: false,
          proximity: 'no-face',
        });
        return;
      }
      const x = data.docX / Math.max(window.innerWidth, 1);
      const y = data.docY / Math.max(window.innerHeight, 1);
      onFrame({
        timestampMs: performance.now(),
        x: Math.max(0, Math.min(1, x)),
        y: Math.max(0, Math.min(1, y)),
        confidence: 0.9,
        isBlink: false,
        hasGaze: true,
        proximity: 'optimal',
      });
    };

    onStatus?.('Launching GazeCloudAPI built-in calibration...');
    api.StartEyeTracking();
  }

  async stop(): Promise<void> {
    this.active = false;
    try {
      window.GazeCloudAPI?.StopEyeTracking();
    } catch {
      // ignore
    }
  }

  beginCalibration(): void {
    // GazeCloudAPI manages its own calibration flow via StartEyeTracking
  }

  recordCalibrationSample(_targetX: number, _targetY: number): void {
    // Managed internally by GazeCloudAPI
  }

  async finishCalibration(): Promise<void> {
    // Managed internally
  }
}
