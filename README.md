# GazeBench AAC — Browser Eye-Gaze Testbench

A local, browser-based evaluation bench for testing and comparing standard-webcam eye-gaze tracking libraries for nonverbal AAC (Augmentative and Alternative Communication) software.

## Included Pluggable Providers (`src/providers/`)

All trackers emit a single normalized `GazeFrame` stream behind the `GazeProvider` interface:

1. **WebEyeTrack (`@koyukan/webeyetrack`)** — On-device 670 KB BlazeGaze CNN in a Web Worker with metric head pose, EAR blink suppression, 9-point few-shot personalization (`adapt()`), and implicit recalibration.
2. **MediaPipe Iris + Head Pose (`@mediapipe/tasks-vision`)** — 478 3D face/iris landmarks + 3D head yaw/pitch/roll mapped via regularized quadratic Ridge Regression, plus 52 ARKit blendshapes (`eyeBlinkLeft/Right`, `browInnerUp`) for wink/blink triggers.
3. **MediaPipe Head Pointer (Gameface-Style)** — 3D head-pose cursor + blendshape switches, included as a high-stability baseline against pure eye gaze.
4. **WebGazer.js (`webgazer` 3.5.3)** — Classic Brown HCI FaceMesh + Ridge Regression reference baseline.
5. **GazeCloudAPI (`api.gazerecorder.com`)** — Optional external optical-flow tracker with built-in calibration for accuracy comparison.
6. **Mouse Simulator** — Camera-free simulator with adjustable webcam jitter + `[B]` blink and `[W]` wink keys so you can test every benchmark, filter, and AAC interaction immediately.

## Quick Start (Run on Your Machine With Your Webcam)

```bash
npm install
npm run dev
```

Open the local URL shown by Vite (e.g. `http://localhost:5173`) in Chrome, Edge, or Safari and allow webcam access.

## Recommended Side-by-Side Testing Workflow

1. Select an engine from the **Engine** dropdown (start with **WebEyeTrack** or **MediaPipe Iris**).
2. Click **Start Tracking**, then run **Calibrate (9-Pt)**.
3. In **1. Accuracy & Drift Benchmark**, enter a label (e.g., `Normal Light` or `Glasses + 5m Drift`) and click **Run 9-Pt Test**.
4. Switch to **2. AAC Board (3×3)** to test real-world communication using Dwell, Wink/Long-Blink confirmation, and SpeakFaster-style abbreviation tiles with Web Speech TTS.
5. Switch to **3. Smooth Pursuit** to test calibration-free selection via rolling trajectory correlation.
6. Switch to **4. Signal & Filter Lab** to compare raw jitter vs. **One-Euro**, **Kalman**, and **EMA** filters and blink gaze-freeze tuning.
7. Repeat for each library and click **Export CSV** to compare your recorded scorecard.
