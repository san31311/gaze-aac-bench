import { defineConfig } from 'vite';
import { execSync } from 'node:child_process';
import { copyFileSync, mkdirSync, readdirSync, existsSync, readFileSync } from 'node:fs';
import { resolve } from 'node:path';

function copyAsset(src: string, dest: string) {
  if (existsSync(src)) {
    copyFileSync(src, dest);
  }
}

function getBuildMeta() {
  const pkgPath = resolve(import.meta.dirname, 'package.json');
  const pkg = JSON.parse(readFileSync(pkgPath, 'utf-8')) as { version?: string };
  const appVersion = pkg.version || '0.0.0';

  // Prefer Vercel's injected commit SHA during cloud builds, fall back to local git
  let gitSha = process.env.VERCEL_GIT_COMMIT_SHA?.slice(0, 7) || '';
  if (!gitSha) {
    try {
      gitSha = execSync('git rev-parse --short HEAD', { cwd: import.meta.dirname }).toString().trim();
    } catch {
      gitSha = 'local';
    }
  }

  const now = new Date();
  const buildTimeUtc = now.toISOString().replace('T', ' ').slice(0, 16) + ' UTC';
  return { appVersion, gitSha, buildTimeUtc };
}

const buildMeta = getBuildMeta();

export default defineConfig({
  define: {
    __APP_VERSION__: JSON.stringify(buildMeta.appVersion),
    __GIT_SHA__: JSON.stringify(buildMeta.gitSha),
    __BUILD_TIME__: JSON.stringify(buildMeta.buildTimeUtc),
  },
  plugins: [
    {
      name: 'copy-gaze-sdk-assets',
      buildStart() {
        const rootDir = import.meta.dirname;
        const publicDir = resolve(rootDir, 'public');
        const wasmDir = resolve(publicDir, 'mediapipe-wasm');
        const wgFaceMeshDir = resolve(publicDir, 'mediapipe', 'face_mesh');
        mkdirSync(publicDir, { recursive: true });
        mkdirSync(wasmDir, { recursive: true });
        mkdirSync(wgFaceMeshDir, { recursive: true });

        // 1. WebEyeTrack Web Worker + license
        const wetDist = resolve(rootDir, 'node_modules/@koyukan/webeyetrack/dist');
        for (const file of ['webeyetrack.worker.js', 'webeyetrack.worker.js.LICENSE.txt']) {
          copyAsset(resolve(wetDist, file), resolve(publicDir, file));
        }

        // 2. WebGazer standalone bundle + its required MediaPipe face_mesh WASM/model files
        copyAsset(
          resolve(rootDir, 'node_modules/webgazer/dist/webgazer.js'),
          resolve(publicDir, 'webgazer.js'),
        );
        const wgFaceMeshSrc = resolve(rootDir, 'node_modules/webgazer/dist/mediapipe/face_mesh');
        if (existsSync(wgFaceMeshSrc)) {
          for (const file of readdirSync(wgFaceMeshSrc)) {
            if (file.endsWith('.js') || file.endsWith('.wasm') || file.endsWith('.data') || file.endsWith('.binarypb')) {
              copyAsset(resolve(wgFaceMeshSrc, file), resolve(wgFaceMeshDir, file));
            }
          }
        }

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
