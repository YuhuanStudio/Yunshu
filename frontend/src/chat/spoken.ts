/**
 * Spoken answers in the chat (`modalities: ["text", "audio"]`): which models give them, in which voice, and the
 * player that sounds the reply while it is written. The engine streams 24 kHz mono PCM16.
 */
import { getLocale } from "../i18n/index.ts";
import type { ModelRow, ModelSays } from "../model-takes.ts";
import { byPage, chosen, type Voice } from "../voice/voices.ts";

export const RATE = 24000;
const KEY = "yunshu.console.spoken";

/** A chat model that gives sound as well as words. */
export const speaks = (
  m: ModelRow | undefined,
  card: ModelSays | undefined,
): boolean =>
  !!m &&
  (m.output_modalities ?? card?.output)?.includes("audio") === true &&
  (card?.voices?.length ?? 0) > 0;

export interface SpokenChoice {
  on: boolean;
  voice: string;
}

export function readSpoken(): SpokenChoice {
  try {
    const v = JSON.parse(localStorage.getItem(KEY) ?? "{}");
    return {
      on: v.on === true,
      voice: typeof v.voice === "string" ? v.voice : "",
    };
  } catch {
    return { on: false, voice: "" };
  }
}

export function writeSpoken(choice: SpokenChoice): void {
  try {
    localStorage.setItem(KEY, JSON.stringify(choice));
  } catch {
    /* a per-viewer convenience */
  }
}

/**
 * The chosen voice when this model has it; where it has not, one of the page's language, else its first.
 */
export function voiceFor(
  voice: string,
  voices: readonly string[],
  facts: readonly Voice[] = [],
): string {
  if (voices.includes(voice)) return voice;
  const known = chosen(facts, voice)?.id;
  if (known && voices.includes(known)) return known;
  const first = byPage(facts, getLocale())[0]?.id;
  return first && voices.includes(first) ? first : (voices[0] ?? "");
}

const bytesOf = (b64: string): Uint8Array =>
  Uint8Array.from(atob(b64), (c) => c.charCodeAt(0));

/** A WAV file of the PCM16 pieces. */
export function wavOf(
  pieces: readonly Uint8Array[],
  rate = RATE,
): Uint8Array<ArrayBuffer> {
  const size = pieces.reduce((n, p) => n + p.length, 0);
  const out = new Uint8Array(44 + size);
  const view = new DataView(out.buffer);
  const word = (at: number, text: string) =>
    [...text].forEach((c, i) => (out[at + i] = c.charCodeAt(0)));
  word(0, "RIFF");
  view.setUint32(4, 36 + size, true);
  word(8, "WAVEfmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true); // PCM
  view.setUint16(22, 1, true); // mono
  view.setUint32(24, rate, true);
  view.setUint32(28, rate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  word(36, "data");
  view.setUint32(40, size, true);
  let at = 44;
  for (const p of pieces) {
    out.set(p, at);
    at += p.length;
  }
  return out;
}

const dataUrl = (bytes: Uint8Array): string => {
  let text = "";
  for (let i = 0; i < bytes.length; i += 0x8000)
    text += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
  return `data:audio/wav;base64,${btoa(text)}`;
};

export interface Speaker {
  /** A piece of the reply's sound, base64 PCM16: heard after the pieces before it. */
  push(b64: string): void;
  /** Silence now (the person's stop). What arrived is still kept. */
  stop(): void;
  /** The whole reply as a WAV data URL; "" when no sound came. */
  sound(): string;
}

export function createSpeaker(rate = RATE): Speaker {
  const pieces: Uint8Array[] = [];
  let ctx: AudioContext | null = null;
  let next = 0;
  let silent = false;
  try {
    ctx = new AudioContext({ sampleRate: rate });
    void ctx.resume();
  } catch {
    ctx = null; // no sound device: the reply is still kept to be played
  }
  return {
    push(b64) {
      const bytes = bytesOf(b64);
      pieces.push(bytes);
      if (!ctx || silent || bytes.length < 2) return;
      const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.length);
      const sound = ctx.createBuffer(1, bytes.length >> 1, rate);
      const samples = sound.getChannelData(0);
      for (let i = 0; i < samples.length; i++)
        samples[i] = view.getInt16(i * 2, true) / 32768;
      const source = ctx.createBufferSource();
      source.buffer = sound;
      source.connect(ctx.destination);
      next = Math.max(next, ctx.currentTime);
      source.start(next);
      next += sound.duration;
    },
    stop() {
      silent = true;
      void ctx?.close().catch(() => {});
      ctx = null;
    },
    sound: () => (pieces.length ? dataUrl(wavOf(pieces, rate)) : ""),
  };
}
