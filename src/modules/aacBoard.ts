export type AacSelectionMode = 'dwell' | 'wink-confirm' | 'hybrid';

export interface AacTile {
  id: string;
  label: string;
  spoken: string;
  hint?: string;
  tone?: 'default' | 'urgent' | 'positive' | 'negative';
}

export interface AacCategory {
  id: string;
  name: string;
  tiles: AacTile[];
}

export const AAC_CATEGORIES: AacCategory[] = [
  {
    id: 'core',
    name: 'Core Needs',
    tiles: [
      { id: 'yes', label: 'Yes', spoken: 'Yes.', tone: 'positive' },
      { id: 'no', label: 'No', spoken: 'No.', tone: 'negative' },
      { id: 'help', label: 'Need Help', spoken: 'I need help, please.', tone: 'urgent' },
      { id: 'water', label: 'Water', spoken: 'Could I have some water, please?' },
      { id: 'pain', label: 'Discomfort', spoken: 'I am uncomfortable right now.', tone: 'urgent' },
      { id: 'wait', label: 'Wait a Sec', spoken: 'Hold on, give me a moment.' },
      { id: 'thanks', label: 'Thank You', spoken: 'Thank you very much.', tone: 'positive' },
      { id: 'repeat', label: 'Repeat That', spoken: 'Could you please repeat that?' },
      { id: 'break', label: 'Rest Eyes', spoken: 'I need to rest my eyes for a few minutes.' },
    ],
  },
  {
    id: 'chat',
    name: 'Conversation',
    tiles: [
      { id: 'hello', label: 'Hello', spoken: 'Hello! Good to see you.', tone: 'positive' },
      { id: 'how', label: 'How Are You?', spoken: 'How are you doing today?' },
      { id: 'good', label: 'Doing Well', spoken: 'I am doing well, thanks.', tone: 'positive' },
      { id: 'typing', label: 'Still Typing', spoken: 'Please wait, I am still composing my reply.' },
      { id: 'more', label: 'Tell Me More', spoken: 'Tell me more about that.' },
      { id: 'agree', label: 'I Agree', spoken: 'I agree with you.', tone: 'positive' },
      { id: 'unsure', label: 'Not Sure', spoken: 'I am not sure about that yet.' },
      { id: 'change', label: 'New Topic', spoken: 'Can we talk about something else?' },
      { id: 'bye', label: 'Goodbye', spoken: 'Goodbye, talk to you soon.' },
    ],
  },
  {
    id: 'comfort',
    name: 'Environment',
    tiles: [
      { id: 'cold', label: 'Too Cold', spoken: 'I feel cold. Could we warm the room or add a blanket?' },
      { id: 'hot', label: 'Too Warm', spoken: 'I feel warm. Could we cool the room down?' },
      { id: 'light', label: 'Adjust Light', spoken: 'Could you adjust the lighting, please?' },
      { id: 'position', label: 'Adjust Seat', spoken: 'Could you help adjust my seating position?' },
      { id: 'volume', label: 'Too Loud', spoken: 'It is a bit too loud in here.' },
      { id: 'glasses', label: 'Clean Glasses', spoken: 'My glasses or screen need a quick adjustment.' },
      { id: 'music', label: 'Play Audio', spoken: 'Could we put on some music or a show?' },
      { id: 'quiet', label: 'Quiet Please', spoken: 'I would like some quiet time right now.' },
      { id: 'ok', label: 'All Good', spoken: 'Everything feels comfortable now, thank you.', tone: 'positive' },
    ],
  },
  {
    id: 'abbrev',
    name: 'SpeakFaster Cues',
    tiles: [
      { id: 'sf1', label: 'N G W', hint: 'Need glass of water', spoken: 'I need a glass of water please.' },
      { id: 'sf2', label: 'W T G O', hint: 'Want to go outside', spoken: 'I want to go outside for some fresh air.' },
      { id: 'sf3', label: 'C Y C S', hint: 'Can you check screen', spoken: 'Can you check the camera angle on my screen?' },
      { id: 'sf4', label: 'I L Y', hint: 'I love you', spoken: 'I love you.', tone: 'positive' },
      { id: 'sf5', label: 'N M M', hint: 'Need my medication', spoken: 'It is time for my medication.', tone: 'urgent' },
      { id: 'sf6', label: 'C F M', hint: 'Call family member', spoken: 'Could you please call a family member for me?' },
      { id: 'sf7', label: 'G M', hint: 'Good morning', spoken: 'Good morning! Hope you slept well.', tone: 'positive' },
      { id: 'sf8', label: 'T F Y H', hint: 'Thanks for your help', spoken: 'Thank you so much for your help today.', tone: 'positive' },
      { id: 'sf9', label: 'S G N', hint: 'Screen glare issue', spoken: 'There is glare on the screen affecting eye tracking.' },
    ],
  },
];

export function speakPhrase(text: string) {
  if (!text.trim() || typeof window === 'undefined' || !('speechSynthesis' in window)) return;
  try {
    window.speechSynthesis.cancel();
    const utter = new SpeechSynthesisUtterance(text);
    utter.rate = 0.98;
    utter.pitch = 1.0;
    window.speechSynthesis.speak(utter);
  } catch {
    // ignore speech synthesis restrictions
  }
}

export interface DwellState {
  hoveredTileId: string | null;
  progress: number; // 0..1
  activatedTileId: string | null;
}

/**
 * Tracks dwell accumulation + optional wink/trigger confirmation with
 * hysteresis / magnetic margin so webcam jitter near tile borders doesn't
 * constantly reset dwell progress.
 */
export class AacInteractionEngine {
  private hoveredId: string | null = null;
  private hoverStartMs = 0;
  private graceMissingSinceMs: number | null = null;
  private cooldownUntilMs = 0;

  private readonly GRACE_MS = 140; // tolerates brief jitter off tile edge

  reset() {
    this.hoveredId = null;
    this.hoverStartMs = 0;
    this.graceMissingSinceMs = null;
  }

  update(params: {
    nowMs: number;
    gazePxX: number;
    gazePxY: number;
    tileRects: Array<{ id: string; rect: DOMRect }>;
    dwellMs: number;
    mode: AacSelectionMode;
    triggerPulse: boolean;
    gravityPaddingPx: number;
  }): DwellState {
    const { nowMs, gazePxX, gazePxY, tileRects, dwellMs, mode, triggerPulse, gravityPaddingPx } = params;

    if (nowMs < this.cooldownUntilMs) {
      return { hoveredTileId: null, progress: 0, activatedTileId: null };
    }

    // Find closest matching tile (exact hit first, then magnetic gravity margin)
    let matchedId: string | null = null;
    let bestDist = Infinity;

    for (const item of tileRects) {
      const r = item.rect;
      if (gazePxX >= r.left && gazePxX <= r.right && gazePxY >= r.top && gazePxY <= r.bottom) {
        matchedId = item.id;
        break;
      }
      const cx = (r.left + r.right) / 2;
      const cy = (r.top + r.bottom) / 2;
      const expanded =
        gazePxX >= r.left - gravityPaddingPx &&
        gazePxX <= r.right + gravityPaddingPx &&
        gazePxY >= r.top - gravityPaddingPx &&
        gazePxY <= r.bottom + gravityPaddingPx;

      if (expanded) {
        const d = Math.hypot(gazePxX - cx, gazePxY - cy);
        if (d < bestDist) {
          bestDist = d;
          matchedId = item.id;
        }
      }
    }

    if (matchedId === null) {
      if (this.hoveredId !== null) {
        if (this.graceMissingSinceMs === null) {
          this.graceMissingSinceMs = nowMs;
        } else if (nowMs - this.graceMissingSinceMs > this.GRACE_MS) {
          this.hoveredId = null;
          this.graceMissingSinceMs = null;
        }
      }
      return { hoveredTileId: this.hoveredId, progress: 0, activatedTileId: null };
    }

    this.graceMissingSinceMs = null;

    if (matchedId !== this.hoveredId) {
      this.hoveredId = matchedId;
      this.hoverStartMs = nowMs;
    }

    // Trigger confirmation via wink / long-blink / Spacebar
    if (triggerPulse && (mode === 'wink-confirm' || mode === 'hybrid')) {
      const chosen = this.hoveredId;
      this.hoveredId = null;
      this.cooldownUntilMs = nowMs + 650;
      return { hoveredTileId: null, progress: 1, activatedTileId: chosen };
    }

    // Dwell accumulation
    if (mode === 'dwell' || mode === 'hybrid') {
      const elapsed = nowMs - this.hoverStartMs;
      const progress = Math.max(0, Math.min(1, elapsed / Math.max(200, dwellMs)));
      if (progress >= 1) {
        const chosen = this.hoveredId;
        this.hoveredId = null;
        this.cooldownUntilMs = nowMs + 750;
        return { hoveredTileId: null, progress: 1, activatedTileId: chosen };
      }
      return { hoveredTileId: this.hoveredId, progress, activatedTileId: null };
    }

    // wink-confirm mode highlights the gazed tile without auto-clicking
    return { hoveredTileId: this.hoveredId, progress: 0, activatedTileId: null };
  }
}
