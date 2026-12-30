/** Pure helpers behind the Studio page: wire parsing, formats and estimates. No DOM, no network. */

/** `1024x768` to numbers; null when it is not that shape. */
export function parseSize(size: string): { w: number; h: number } | null {
  const m = /^(\d{2,5})x(\d{2,5})$/.exec(size.trim());
  return m ? { w: Number(m[1]), h: Number(m[2]) } : null;
}

/** Sizes offered for images: multiples of 64 between 64 and 2048, the limits the route enforces. */
export const IMAGE_SIZES = [
  "512x512",
  "768x768",
  "1024x1024",
  "1024x768",
  "768x1024",
  "1344x768",
  "768x1344",
] as const;

/** One parsed `data:` line of a server-sent stream; `[DONE]` is its own marker. */
export type SseEvent = { done: true } | { done: false; data: unknown };

/** Split a buffer into complete events; the rest (an unfinished event) is returned for the next chunk. */
export function parseSse(buffer: string): { events: SseEvent[]; rest: string } {
  const parts = buffer.split("\n\n");
  const rest = parts.pop() ?? "";
  const events: SseEvent[] = [];
  for (const part of parts) {
    for (const line of part.split("\n")) {
      if (!line.startsWith("data:")) continue;
      const raw = line.slice(5).trim();
      if (raw === "[DONE]") events.push({ done: true });
      else {
        try {
          events.push({ done: false, data: JSON.parse(raw) });
        } catch {
          /* a keep-alive or partial line */
        }
      }
    }
  }
  return { events, rest };
}

const rec = (v: unknown): Record<string, unknown> =>
  v && typeof v === "object" && !Array.isArray(v)
    ? (v as Record<string, unknown>)
    : {};

/** What an image-stream event means for the UI. */
export type ImageStreamStep =
  | { kind: "progress"; step: number; total: number; preview: string | null }
  | { kind: "final"; image: string }
  | { kind: "cancelled" }
  | { kind: "error"; message: string }
  | { kind: "ignore" };

export function imageStreamStep(data: unknown): ImageStreamStep {
  const d = rec(data);
  if (d.type === "cancelled") return { kind: "cancelled" };
  if (d.error) {
    const m = rec(d.error).message;
    return { kind: "error", message: typeof m === "string" ? m : "" };
  }
  if (d.is_final === true && typeof d.image === "string")
    return { kind: "final", image: d.image };
  if (typeof d.step === "number")
    return {
      kind: "progress",
      step: d.step,
      total: typeof d.total_steps === "number" ? d.total_steps : 0,
      preview: typeof d.image === "string" ? d.image : null,
    };
  return { kind: "ignore" };
}

/** Base64 PCM16 little-endian to floats in [-1, 1]. */
export function pcm16ToFloat(b64: string): Float32Array {
  const bin = atob(b64);
  const n = bin.length >> 1;
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    let v = bin.charCodeAt(2 * i) | (bin.charCodeAt(2 * i + 1) << 8);
    if (v & 0x8000) v -= 0x10000;
    out[i] = v / 32768;
  }
  return out;
}

/** Floats to a mono 16-bit WAV file, for download after a streamed synthesis. */
export function floatToWav(chunks: Float32Array[], sampleRate: number): Blob {
  const total = chunks.reduce((n, c) => n + c.length, 0);
  const buf = new ArrayBuffer(44 + total * 2);
  const v = new DataView(buf);
  const str = (o: number, s: string) =>
    [...s].forEach((c, i) => v.setUint8(o + i, c.charCodeAt(0)));
  str(0, "RIFF");
  v.setUint32(4, 36 + total * 2, true);
  str(8, "WAVE");
  str(12, "fmt ");
  v.setUint32(16, 16, true);
  v.setUint16(20, 1, true);
  v.setUint16(22, 1, true);
  v.setUint32(24, sampleRate, true);
  v.setUint32(28, sampleRate * 2, true);
  v.setUint16(32, 2, true);
  v.setUint16(34, 16, true);
  str(36, "data");
  v.setUint32(40, total * 2, true);
  let o = 44;
  for (const c of chunks)
    for (let i = 0; i < c.length; i++, o += 2)
      v.setInt16(o, Math.max(-1, Math.min(1, c[i])) * 32767, true);
  return new Blob([buf], { type: "audio/wav" });
}

/** Peaks for a waveform strip: `bars` values in [0, 1] from raw samples. */
export function peaks(samples: Float32Array, bars: number): number[] {
  if (!samples.length || bars < 1) return [];
  const size = Math.max(1, Math.floor(samples.length / bars));
  const out: number[] = [];
  for (let b = 0; b < bars; b++) {
    let m = 0;
    for (let i = b * size; i < Math.min(samples.length, (b + 1) * size); i++)
      m = Math.max(m, Math.abs(samples[i]));
    out.push(m);
  }
  return out;
}

export interface Segment {
  start: number;
  end: number;
  text: string;
}

/** Segments from a `verbose_json` transcription; a plain `text` becomes one untimed segment. */
export function parseTranscript(payload: unknown): {
  text: string;
  language: string | null;
  duration: number | null;
  segments: Segment[];
  words: Segment[];
} {
  const r = rec(payload);
  const text = typeof r.text === "string" ? r.text : "";
  const segments = (Array.isArray(r.segments) ? r.segments : []).flatMap(
    (s): Segment[] => {
      const x = rec(s);
      if (typeof x.text !== "string") return [];
      return [
        {
          start: typeof x.start === "number" ? x.start : 0,
          end: typeof x.end === "number" ? x.end : 0,
          text: x.text.trim(),
        },
      ];
    },
  );
  const words = (Array.isArray(r.words) ? r.words : []).flatMap(
    (w): Segment[] => {
      const x = rec(w);
      const word =
        typeof x.word === "string"
          ? x.word
          : typeof x.text === "string"
            ? x.text
            : null;
      return word === null
        ? []
        : [
            {
              start: typeof x.start === "number" ? x.start : 0,
              end: typeof x.end === "number" ? x.end : 0,
              text: word.trim(),
            },
          ];
    },
  );
  return {
    text,
    language: typeof r.language === "string" ? r.language : null,
    duration: typeof r.duration === "number" ? r.duration : null,
    segments,
    words,
  };
}

const pad = (n: number, w = 2) => String(n).padStart(w, "0");

/** `00:01:02,500` (SRT) or `00:01:02.500` (VTT). */
export function timestamp(seconds: number, sep: "," | "." = ","): string {
  const ms = Math.round(Math.max(0, seconds) * 1000);
  return `${pad(Math.floor(ms / 3_600_000))}:${pad(Math.floor(ms / 60_000) % 60)}:${pad(Math.floor(ms / 1000) % 60)}${sep}${pad(ms % 1000, 3)}`;
}

export function toSrt(segments: readonly Segment[]): string {
  return segments
    .map(
      (s, i) =>
        `${i + 1}\n${timestamp(s.start)} --> ${timestamp(s.end)}\n${s.text}\n`,
    )
    .join("\n");
}

export function toVtt(segments: readonly Segment[]): string {
  return `WEBVTT\n\n${segments
    .map(
      (s) =>
        `${timestamp(s.start, ".")} --> ${timestamp(s.end, ".")}\n${s.text}\n`,
    )
    .join("\n")}`;
}

/** The segment playing at `time` (seconds), or -1. */
export function segmentAt(segments: readonly Segment[], time: number): number {
  return segments.findIndex((s) => time >= s.start && time < s.end);
}

/** A video job as `GET /v1/videos/{id}` reports it. */
export interface VideoJobView {
  id: string;
  status: "queued" | "in_progress" | "completed" | "failed" | string;
  progress: number;
  createdAt: number;
  completedAt: number | null;
  error: string | null;
}

export function parseVideoJob(payload: unknown): VideoJobView {
  const r = rec(payload);
  const err = rec(r.error);
  return {
    id: typeof r.id === "string" ? r.id : "",
    status: typeof r.status === "string" ? r.status : "queued",
    progress: typeof r.progress === "number" ? r.progress : 0,
    createdAt: typeof r.created_at === "number" ? r.created_at : 0,
    completedAt: typeof r.completed_at === "number" ? r.completed_at : null,
    error:
      typeof err.message === "string"
        ? err.message
        : typeof r.error === "string"
          ? r.error
          : null,
  };
}

/** Seconds left from the time spent and the fraction done; null until there is something to extrapolate from. */
export function etaSeconds(
  elapsedS: number,
  progressPct: number,
): number | null {
  if (progressPct <= 1 || progressPct >= 100 || elapsedS <= 0) return null;
  return (elapsedS * (100 - progressPct)) / progressPct;
}

/** `m:ss` for a duration in seconds. */
export function clock(seconds: number): string {
  const s = Math.max(0, Math.round(seconds));
  return `${Math.floor(s / 60)}:${pad(s % 60)}`;
}

/** Ranked rerank rows from `POST /v1/rerank`, best first, with the document text attached. */
export function parseRerank(
  payload: unknown,
  docs: readonly string[],
): { index: number; score: number; text: string }[] {
  const r = rec(payload);
  const rows = Array.isArray(r.results)
    ? r.results
    : Array.isArray(r.data)
      ? r.data
      : [];
  return rows
    .flatMap((row) => {
      const x = rec(row);
      const index = typeof x.index === "number" ? x.index : -1;
      const score =
        typeof x.relevance_score === "number"
          ? x.relevance_score
          : typeof x.score === "number"
            ? x.score
            : NaN;
      return index >= 0 && Number.isFinite(score)
        ? [{ index, score, text: docs[index] ?? "" }]
        : [];
    })
    .sort((a, b) => b.score - a.score);
}

/** Cosine similarity of two vectors, 0 when either is empty or zero. */
export function cosine(a: readonly number[], b: readonly number[]): number {
  let dot = 0,
    na = 0,
    nb = 0;
  for (let i = 0; i < Math.min(a.length, b.length); i++) {
    dot += a[i] * b[i];
    na += a[i] * a[i];
    nb += b[i] * b[i];
  }
  return na && nb ? dot / Math.sqrt(na * nb) : 0;
}

/** Image pixels with any transparent pixel, read from PNG colour type 6 (RGBA) in a base64 header. */
export function pngHasAlpha(b64: string): boolean {
  try {
    const head = atob(b64.slice(0, 48));
    return head.length > 25 && head.charCodeAt(25) === 6;
  } catch {
    return false;
  }
}

/** Where the next streamed chunk starts: right after the last one, or just ahead of "now" after a gap (an underrun). */
export function nextStart(now: number, cursor: number, lead = 0.05): number {
  return Math.max(cursor, now + lead);
}

/** What the voice list shows for one entry: a custom voice has a name, an engine voice only an id. */
export function voiceLabel(v: { id: string; name?: string }): string {
  return v.name?.trim() || v.id;
}

export function parseVoices(
  payload: unknown,
): { id: string; name?: string; custom: boolean }[] {
  const r = rec(payload);
  return (Array.isArray(r.data) ? r.data : []).flatMap((x) => {
    const v = rec(x);
    if (typeof v.id !== "string") return [];
    return [
      {
        id: v.id,
        name: typeof v.name === "string" ? v.name : undefined,
        custom: v.id.startsWith("voice_"),
      },
    ];
  });
}

/** Floats in [-1, 1] to base64 PCM16 little-endian (what `input_audio_buffer.append` carries). */
export function floatToPcm16B64(samples: Float32Array): string {
  const bytes = new Uint8Array(samples.length * 2);
  const view = new DataView(bytes.buffer);
  for (let i = 0; i < samples.length; i++)
    view.setInt16(
      2 * i,
      Math.round(Math.max(-1, Math.min(1, samples[i])) * 32767),
      true,
    );
  let bin = "";
  for (let i = 0; i < bytes.length; i += 0x8000)
    bin += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
  return btoa(bin);
}

/** One server event of a realtime session, reduced to what the Voice view shows. */
export type VoiceEvent =
  | { kind: "user"; text: string }
  | { kind: "assistantDelta"; text: string }
  | { kind: "audio"; b64: string }
  | { kind: "done" }
  | { kind: "error"; message: string }
  | { kind: "ready" }
  | { kind: "ignore" };

export function voiceEvent(raw: unknown): VoiceEvent {
  const e = rec(raw);
  const type = typeof e.type === "string" ? e.type : "";
  if (type === "session.updated") return { kind: "ready" };
  if (
    type === "conversation.item.input_audio_transcription.completed" &&
    typeof e.transcript === "string"
  )
    return { kind: "user", text: e.transcript };
  if (
    /^response\.(output_)?audio_transcript\.delta$/.test(type) &&
    typeof e.delta === "string"
  )
    return { kind: "assistantDelta", text: e.delta };
  if (
    /^response\.(output_)?audio\.delta$/.test(type) &&
    typeof e.delta === "string"
  )
    return { kind: "audio", b64: e.delta };
  if (type === "response.done") return { kind: "done" };
  if (type === "error") {
    const m = rec(e.error).message;
    return { kind: "error", message: typeof m === "string" ? m : "" };
  }
  return { kind: "ignore" };
}
