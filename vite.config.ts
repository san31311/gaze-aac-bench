import { defineConfig } from 'vite';
import { copyFileSync, mkdirSync, readdirSync, existsSync } from 'node:fs';
import { resolve } from 'node:path';

function copyAsset(src: string, dest: string) {
  if (existsSync(src)) {
    copyFileSync(src, dest);
  }
}

export default defineConfig({
  plugins: [
    {
      name: 'copy-gaze-sdk-assets',
      buildStart() {
        const rootDir = import.meta.dirname;
        const publicDir = resolve(rootDir, 'public');
        const wasmDir = resolve(publicDir, 'mediapipe-wasm');
        mkdirSync(publicDir, { recursive: true });
        mkdirSync(wasmDir, { recursive: true });

        // 1. WebEyeTrack Web Worker + license
        const wetDist = resolve(rootDir, 'node_modules/@koyukan/webeyetrack/dist');
        for (const file of ['webeyetrack.worker.js', 'webeyetrack.worker.js.LICENSE.txt']) {
          copyAsset(resolve(wetDist, file), resolve(publicDir, file));
        }

        // 2. WebGazer standalone bundle
        copyAsset(
          resolve(rootDir, 'node_modules/webgazer/dist/webgazer.js'),
          resolve(publicDir, 'webgazer.js'),
        );

        // 3. MediaPipe Vision WASM files
        const mpWasm = resolve(rootDir, 'node_modules/@mediapipe/tasks-vision/wasm');
        if (existsSync(mpWasm)) {
          for (const file of readdirSync(mpWasm)) {
            if (file.startsWith('vision_wasm')) {
              copyAsset(resolve(mpWasm, file), resolve(wasmDir, file));
            }
          }
        }
      },
    },
  ],
  optimizeDeps: {
    exclude: ['@koyukan/webeyetrack', 'webgazer'],
  },
  server: {
    port: 5173,
    host: true,
  },
});
