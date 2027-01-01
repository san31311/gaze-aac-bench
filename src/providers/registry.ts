import { GazeCloudProvider } from './gazeCloudProvider';
import { MediaPipeProvider } from './mediaPipeProvider';
import { MouseSimProvider } from './mouseSimProvider';
import type { GazeProvider, ProviderId, ProviderMeta } from './types';
import { WebEyeTrackProvider } from './webEyeTrackProvider';
import { WebGazerProvider } from './webGazerProvider';

export function createProvider(id: ProviderId): GazeProvider {
  switch (id) {
    case 'webeyetrack':
      return new WebEyeTrackProvider();
    case 'mediapipe-iris':
      return new MediaPipeProvider('iris');
    case 'mediapipe-head':
      return new MediaPipeProvider('head');
    case 'webgazer':
      return new WebGazerProvider();
    case 'gazecloud':
      return new GazeCloudProvider();
    case 'mouse-sim':
    default:
      return new MouseSimProvider();
  }
}

export const ALL_PROVIDER_METAS: ProviderMeta[] = [
  createProvider('mouse-sim').meta,
  createProvider('webeyetrack').meta,
  createProvider('mediapipe-iris').meta,
  createProvider('mediapipe-head').meta,
  createProvider('webgazer').meta,
  createProvider('gazecloud').meta,
];
