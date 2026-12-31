/** The one sample that sounds: starting another stops it. No React; the picker reads it as an external store. */
import { buildUrl, type Connection } from "../api.ts";

export interface SampleRequest {
  model: string;
  voice: string;
  language: string;
}

export type Sample =
  | { key: ""; status: "idle" }
  | { key: string; status: "loading" | "playing" }
  | {
      key: string;
      /** The model is not loaded and loading it is something to agree to. */
      status: "ask";
      bytes: number;
      unload: string[];
    }
  | { key: string; status: "failed"; code: string; reason: string };

const IDLE: Sample = { key: "", status: "idle" };
let now: Sample = IDLE;
let abort: AbortController | null = null;
let sound: { audio: HTMLAudioElement; url: string } | null = null;
const listeners = new Set<() => void>();
export const subscribeSample = (cb: () => void) => {
  listeners.add(cb);
  return () => void listeners.delete(cb);
};
export const currentSample = () => now;
const set = (next: Sample) => {
  now = next;
  listeners.forEach((l) => l());
};

export const sampleKey = (r: SampleRequest) =>
  `${r.model}|${r.voice}|${r.language}`;

export function stopSample(): void {
  abort?.abort();
  abort = null;
  if (sound) {
    sound.audio.pause();
    URL.revokeObjectURL(sound.url);
    sound = null;
  }
  if (now !== IDLE) set(IDLE);
}

/** Play the sample, or stop it when it is the one sounding. `load`: the person agreed to the load. */
export async function playSample(
  connection: Connection,
  request: SampleRequest,
  load = false,
): Promise<void> {
  const key = sampleKey(request);
  const again =
    now.key === key && (now.status === "loading" || now.status === "playing");
  stopSample();
  if (again) return;
  const control = new AbortController();
  abort = control;
  set({ key, status: "loading" });
  const fail = (code: string, reason: string) =>
    set({ key, status: "failed", code, reason });
  try {
    const headers = new Headers({ "Content-Type": "application/json" });
    if (connection.token.trim())
      headers.set("Authorization", `Bearer ${connection.token.trim()}`);
    const r = await fetch(buildUrl(connection, "/audio/voices/preview"), {
      method: "POST",
      headers,
      body: JSON.stringify({ ...request, load }),
      signal: control.signal,
    });
    if (abort !== control) return;
    if (!r.ok) {
      const { error } = (await r.json().catch(() => ({}))) as {
        error?: {
          code?: string;
          message?: string;
          x_yunshu?: { needed_bytes?: number; would_unload?: string[] };
        };
      };
      if (abort !== control) return;
      if (error?.code === "preview_needs_load")
        return set({
          key,
          status: "ask",
          bytes: error.x_yunshu?.needed_bytes ?? 0,
          unload: error.x_yunshu?.would_unload ?? [],
        });
      return fail(error?.code ?? "", error?.message ?? `HTTP ${r.status}`);
    }
    const url = URL.createObjectURL(await r.blob());
    if (abort !== control) return URL.revokeObjectURL(url);
    const audio = new Audio(url);
    sound = { audio, url };
    audio.onended = () => sound?.audio === audio && stopSample();
    await audio.play();
    if (abort === control) set({ key, status: "playing" });
  } catch (e) {
    if (!control.signal.aborted)
      fail("", e instanceof Error ? e.message : String(e));
  }
}
