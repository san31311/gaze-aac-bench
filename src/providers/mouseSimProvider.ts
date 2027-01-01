import type { GazeFrame, GazeProvider, ProviderMeta } from './types';

/**
 * Mouse simulator with optional realistic webcam noise + keyboard blink/wink simulation.
 * Hold 'B' to simulate a blink/long-blink; tap 'W' to simulate a wink trigger.
 */
export class MouseSimProvider implements GazeProvider {
  readonly meta: ProviderMeta = {
    id: 'mouse-sim',
    name: 'Mouse Simulator (No Camera)',
    shortName: 'Mouse Sim',
    category: 'Simulator',
    privacy: '100% local (no camera)',
    supportsExternalCalibration: true,
    supportsBlendshapes: true,
    notes: 'Move cursor to simulate gaze. Hold [B] to blink, tap [W] to wink. Includes optional webcam jitter.',
  };

  private running = false;
  private rafId: number | null = null;
  private mouseX = 0.5;
  private mouseY = 0.5;
  private isBlink = false;
  private leftWink = false;
  private noiseLevel = 0.008; // ~0.8% screen jitter (toggleable)
  private simulatedEyeSpan = 0.21; // >= 0.145 -> green (close enough); press [D] to toggle too-far (orange)
  private onMoveHandler: ((e: MouseEvent) => void) | null = null;
  private onKeyDownHandler: ((e: KeyboardEvent) => void) | null = null;
  private onKeyUpHandler: ((e: KeyboardEvent) => void) | null = null;

  setNoiseLevel(level: number) {
    this.noiseLevel = Math.max(0, Math.min(0.05, level));
  }

  setSimulatedEyeSpan(ratio: number) {
    this.simulatedEyeSpan = Math.max(0, Math.min(0.4, ratio));
  }

  async start(
    _videoElement: HTMLVideoElement,
    onFrame: (frame: GazeFrame) => void,
    onStatus?: (msg: string) => void,
  ): Promise<void> {
    if (this.running) return;
    this.running = true;

    this.onMoveHandler = (e: MouseEvent) => {
      this.mouseX = Math.max(0, Math.min(1, e.clientX / Math.max(window.innerWidth, 1)));
      this.mouseY = Math.max(0, Math.min(1, e.clientY / Math.max(window.innerHeight, 1)));
    };
    this.onKeyDownHandler = (e: KeyboardEvent) => {
      if (e.target instanceof HTMLInputElement || e.target instanceof HTMLTextAreaElement) return;
      const k = e.key.toLowerCase();
      if (k === 'b') this.isBlink = true;
      if (k === 'w') this.leftWink = true;
      if (k === 'd') {
        this.simulatedEyeSpan = this.simulatedEyeSpan >= 0.15 ? 0.10 : 0.21;
      }
    };
    this.onKeyUpHandler = (e: KeyboardEvent) => {
      if (e.key.toLowerCase() === 'b') this.isBlink = false;
      if (e.key.toLowerCase() === 'w') this.leftWink = false;
    };

    window.addEventListener('mousemove', this.onMoveHandler);
    window.addEventListener('keydown', this.onKeyDownHandler);
    window.addEventListener('keyup', this.onKeyUpHandler);

    onStatus?.('Simulator ready — move mouse, hold B to blink, tap W to wink, press D to toggle close/far');

    let lastEmit = 0;
    const tick = (now: number) => {
      if (!this.running) return;
      // Simulate realistic 30 FPS webcam cadence
      if (now - lastEmit >= 33) {
        lastEmit = now;
        const jx = (Math.random() - 0.5) * 2 * this.noiseLevel;
        const jy = (Math.random() - 0.5) * 2 * this.noiseLevel;
        const blinkDrop = this.isBlink ? 0.14 : 0;
        onFrame({
          timestampMs: now,
          x: Math.max(0, Math.min(1, this.mouseX + jx)),
          y: Math.max(0, Math.min(1, this.mouseY + jy + blinkDrop)),
          confidence: this.isBlink ? 0.25 : 0.98,
          isBlink: this.isBlink,
          hasGaze: true,
          eyeSpanRatio: this.simulatedEyeSpan,
          leftBlinkScore: this.isBlink || this.leftWink ? 0.92 : 0.05,
          rightBlinkScore: this.isBlink ? 0.92 : 0.05,
          leftWink: this.leftWink && !this.isBlink,
          rightWink: false,
          headPose: {
            yaw: (this.mouseX - 0.5) * 18,
            pitch: (0.5 - this.mouseY) * 12,
            roll: 0,
          },
          latencyMs: 1.2,
        });
      }
      this.rafId = requestAnimationFrame(tick);
    };

    this.rafId = requestAnimationFrame(tick);
  }

  async stop(): Promise<void> {
    this.running = false;
    if (this.rafId !== null) {
      cancelAnimationFrame(this.rafId);
      this.rafId = null;
    }
    if (this.onMoveHandler) window.removeEventListener('mousemove', this.onMoveHandler);
    if (this.onKeyDownHandler) window.removeEventListener('keydown', this.onKeyDownHandler);
    if (this.onKeyUpHandler) window.removeEventListener('keyup', this.onKeyUpHandler);
    this.onMoveHandler = null;
    this.onKeyDownHandler = null;
    this.onKeyUpHandler = null;
  }

  beginCalibration(): void {
    // No-op for mouse simulator
  }

  recordCalibrationSample(_targetX: number, _targetY: number): void {
    // No-op for mouse simulator
  }

  async finishCalibration(): Promise<void> {
    // Instant calibration
  }
}
