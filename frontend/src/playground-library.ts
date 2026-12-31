/**
 * Playground presets and local conversation history. Browser-only (no server copy), kept per
 * connection identity (the service address; the token is never stored), every storage call is
 * wrapped, and nothing depends on it: when storage is unavailable the lists are simply empty.
 */
import type { Attached, Mention } from "./chat/attached.ts";
import { parseSampling, type Sampling } from "./playground-sampling.ts";
import type { GeneratedImage } from "./chat/generated-image.ts";

/** How much a model thinks first: its own choice, not at all, or an effort; "on" for a model that has a switch and no efforts. */
export const THINKING = ["off", "auto", "low", "medium", "high"] as const;
/** The choices of a model that can think or not, and has no efforts. */
export const THINKING_SWITCH = ["off", "auto", "on"] as const;
export type Thinking = (typeof THINKING)[number] | "on";
export const thinkingOf = (v: unknown): Thinking =>
  v === "on" || (THINKING as readonly unknown[]).includes(v)
    ? (v as Thinking)
    : "auto";
/** The choice as this model has it: an effort is "on" where there is only a switch, and "on" is the middle effort. */
export function thinkingIn(v: Thinking, levels: readonly Thinking[]): Thinking {
  if (levels.includes(v)) return v;
  if (v === "on" && levels.includes("medium")) return "medium";
  return levels.includes("on") ? "on" : "auto";
}
/** The request's fields for it. */
export const thinkingFields = (
  v: Thinking,
  levels: readonly Thinking[] = THINKING,
) => {
  const as = v === "on" ? v : thinkingIn(v, levels);
  return as === "auto"
    ? {}
    : as === "on" || as === "off"
      ? { enable_thinking: as === "on" }
      : { reasoning_effort: as };
};

export interface Preset {
  id: string;
  name: string;
  system: string;
  temperature: number;
  /** null = the model's own limit (no max_tokens sent). */
  maxTokens: number | null;
  /** Sampling parameters that were set; absent = none. */
  sampling?: Sampling;
  thinking: Thinking;
  format: "text" | "json";
  /** The model it was saved with; applying it only switches when that model exists. */
  model: string;
}
export interface HistoryMessage {
  /** Keeps a stored version's place in the conversation (the key of a branch is the id before it). */
  id?: string;
  role: "user" | "assistant";
  content: string;
  /** A reply that was stopped or failed part way: kept, shown as such and sent on as it is. */
  incomplete?: boolean;
  /** Images and documents sent with a prompt (data URLs). */
  files?: HistoryFile[];
  /** What the person named with "@". */
  mentions?: Mention[];
  /** A reply that is sound, as a data URL. */
  sound?: string;
  /** Pictures a reply drew, kept with the conversation. */
  images?: GeneratedImage[];
  /** A prompt: when it was sent (epoch ms), for the day line. */
  at?: number;
  /** A reply: the model that wrote it, for the "model changed" line. */
  model?: string;
}
export type HistoryFile = Attached;
/** The system prompt and sampling a conversation was run with. */
export type HistorySettings = Pick<
  Preset,
  "system" | "temperature" | "maxTokens" | "sampling" | "thinking" | "format"
>;
/** The versions of one place in a conversation: every list entry is the conversation from that place on. */
export interface HistoryBranch {
  at: number;
  list: HistoryMessage[][];
}
export const MAX_BRANCHES = 20;
export interface HistoryEntry {
  id: string;
  title: string;
  /** Epoch ms of the last change. */
  at: number;
  model: string;
  messages: HistoryMessage[];
  settings?: HistorySettings;
  /** The title was typed by the user: it is no longer derived from the first prompt. */
  custom?: boolean;
  /** Kept at the top of the list. */
  pinned?: boolean;
  /** Other versions of replies and prompts, keyed by the id of the message before the place ("root" = the start). */
  branches?: Record<string, HistoryBranch>;
}
export interface Library {
  presets: Preset[];
  history: HistoryEntry[];
}

/** What one tab changed, so it can be written without touching anything else. */
export interface LibraryChanges {
  putHistory: HistoryEntry[];
  deleteHistory: string[];
  putPresets: Preset[];
  deletePresets: string[];
}
function changed<T extends { id: string }>(before: T[], after: T[]) {
  const old = new Map(before.map((x) => [x.id, x]));
  const kept = new Set(after.map((x) => x.id));
  return {
    put: after.filter((x) => old.get(x.id) !== x),
    del: before.filter((x) => !kept.has(x.id)).map((x) => x.id),
  };
}
export function diffLibrary(before: Library, after: Library): LibraryChanges {
  const h = changed(before.history, after.history),
    p = changed(before.presets, after.presets);
  return {
    putHistory: h.put,
    deleteHistory: h.del,
    putPresets: p.put,
    deletePresets: p.del,
  };
}

export const MAX_PRESETS = 30;
/** Nothing inside a conversation is ever cut; only whole old conversations go, past this count or size. */
export const MAX_HISTORY = 500;
export const MAX_HISTORY_CHARS = 200_000_000;

export const emptyLibrary = (): Library => ({ presets: [], history: [] });

const isRecord = (v: unknown): v is Record<string, unknown> =>
  typeof v === "object" && v !== null && !Array.isArray(v);
const str = (v: unknown, max = Infinity) =>
  typeof v === "string" ? v.slice(0, max) : "";

function parsePreset(v: unknown): Preset | null {
  if (!isRecord(v) || typeof v.id !== "string" || !str(v.name).trim())
    return null;
  const temperature = Number(v.temperature);
  const maxTokens = v.maxTokens == null ? NaN : Number(v.maxTokens);
  const sampling = parseSampling(v.sampling);
  return {
    id: v.id,
    name: str(v.name, 80),
    system: str(v.system),
    temperature: Number.isFinite(temperature)
      ? Math.max(0, Math.min(2, temperature))
      : 0.7,
    maxTokens: Number.isFinite(maxTokens)
      ? Math.max(1, Math.min(32768, Math.round(maxTokens)))
      : null,
    ...(Object.keys(sampling).length ? { sampling } : {}),
    thinking: thinkingOf(v.thinking),
    format: v.format === "json" ? "json" : "text",
    model: str(v.model, 200),
  };
}
/** What was made of a sound or a video when it was sent. */
function mediaOf(f: Record<string, unknown>): Partial<Attached> {
  const words = (k: "transcript" | "spoken" | "transcriber" | "noWords") =>
    typeof f[k] === "string" ? { [k]: f[k] } : {};
  return {
    ...words("transcript"),
    ...words("spoken"),
    ...words("transcriber"),
    ...words("noWords"),
    ...(Array.isArray(f.frames)
      ? {
          frames: f.frames.filter(
            (x): x is string =>
              typeof x === "string" && x.startsWith("data:image/"),
          ),
        }
      : {}),
    ...(Array.isArray(f.times)
      ? { times: f.times.filter((x): x is number => typeof x === "number") }
      : {}),
    ...(typeof f.seconds === "number" ? { seconds: f.seconds } : {}),
  };
}
function parseFiles(v: unknown): { files?: HistoryFile[] } {
  const files = (Array.isArray(v) ? v : []).flatMap((f): HistoryFile[] =>
    isRecord(f) &&
    (f.kind === "image" ||
      f.kind === "doc" ||
      f.kind === "audio" ||
      f.kind === "video") &&
    typeof f.url === "string" &&
    f.url.startsWith("data:")
      ? [
          {
            kind: f.kind,
            name: str(f.name, 200),
            url: f.url,
            ...(f.source === true ? { source: true } : {}),
            ...(f.kind === "audio" || f.kind === "video" ? mediaOf(f) : {}),
          },
        ]
      : [],
  );
  return files.length ? { files } : {};
}
export function parseSettings(v: unknown): HistorySettings | undefined {
  if (!isRecord(v)) return undefined;
  const p = parsePreset({ ...v, id: "-", name: "-" });
  return p
    ? {
        system: p.system,
        temperature: p.temperature,
        maxTokens: p.maxTokens,
        ...(p.sampling ? { sampling: p.sampling } : {}),
        thinking: p.thinking,
        format: p.format,
      }
    : undefined;
}
function parseImages(v: unknown): { images?: GeneratedImage[] } {
  const images = (Array.isArray(v) ? v : []).flatMap((i): GeneratedImage[] =>
    isRecord(i) &&
    typeof i.id === "string" &&
    (i.status === "failed" ||
      (typeof i.url === "string" && i.url.startsWith("data:image/")))
      ? [
          {
            id: str(i.id, 80),
            ...(typeof i.url === "string" && i.url.startsWith("data:image/")
              ? { status: "done" as const, url: i.url }
              : { status: "failed" as const }),
            ...(typeof i.reason === "string"
              ? { reason: str(i.reason, 500) }
              : {}),
            ...(i.by === "edit" || i.by === "retry" ? { by: i.by } : {}),
            ...(typeof i.prompt === "string" ? { prompt: i.prompt } : {}),
            ...(typeof i.size === "string" ? { size: str(i.size, 20) } : {}),
            ...(isRecord(i.offset) &&
            typeof i.offset.content === "number" &&
            typeof i.offset.reasoning === "number"
              ? {
                  offset: {
                    content: i.offset.content,
                    reasoning: i.offset.reasoning,
                  },
                }
              : {}),
          },
        ]
      : [],
  );
  return images.length ? { images } : {};
}
function parseNamed(m: Record<string, unknown>) {
  const mentions = (Array.isArray(m.mentions) ? m.mentions : []).flatMap(
    (x): Mention[] =>
      isRecord(x) &&
      typeof x.id === "string" &&
      typeof x.kind === "string" &&
      typeof x.ref === "string" &&
      typeof x.label === "string"
        ? [x as unknown as Mention]
        : [],
  );
  return {
    ...(mentions.length ? { mentions } : {}),
    ...(typeof m.sound === "string" && m.sound.startsWith("data:audio/")
      ? { sound: m.sound }
      : {}),
  };
}
function parseMessages(list: unknown): HistoryMessage[] {
  return (Array.isArray(list) ? list : []).flatMap((m): HistoryMessage[] =>
    isRecord(m) &&
    (m.role === "user" || m.role === "assistant") &&
    typeof m.content === "string"
      ? [
          {
            ...(typeof m.id === "string" ? { id: str(m.id, 40) } : {}),
            role: m.role,
            content: m.content,
            ...(m.incomplete === true ? { incomplete: true } : {}),
            ...parseFiles(m.files),
            ...parseNamed(m),
            ...parseImages(m.images),
            ...(typeof m.at === "number" ? { at: m.at } : {}),
            ...(typeof m.model === "string"
              ? { model: str(m.model, 200) }
              : {}),
          },
        ]
      : [],
  );
}
function parseBranches(v: unknown): Record<string, HistoryBranch> | undefined {
  if (!isRecord(v)) return undefined;
  const out: Record<string, HistoryBranch> = {};
  for (const [key, b] of Object.entries(v).slice(0, MAX_BRANCHES)) {
    if (!isRecord(b) || !Array.isArray(b.list)) continue;
    const list = b.list.map(parseMessages);
    const at = Number(b.at);
    if (list.length < 2 || !Number.isInteger(at) || !list[at]?.length) continue;
    out[key.slice(0, 40)] = { at, list };
  }
  return Object.keys(out).length ? out : undefined;
}
function parseEntry(v: unknown): HistoryEntry | null {
  if (!isRecord(v) || typeof v.id !== "string" || !Array.isArray(v.messages))
    return null;
  const messages = parseMessages(v.messages);
  if (!messages.length || typeof v.at !== "number") return null;
  const branches = parseBranches(v.branches);
  const settings = parseSettings(v.settings);
  return {
    id: v.id,
    title: str(v.title, 120),
    at: v.at,
    model: str(v.model, 200),
    messages,
    ...(settings ? { settings } : {}),
    ...(v.custom === true ? { custom: true } : {}),
    ...(v.pinned === true ? { pinned: true } : {}),
    ...(branches ? { branches } : {}),
  };
}

/** Anything unreadable is dropped, never thrown. */
export function parseLibrary(raw: string | null): Library {
  try {
    return parseLibraryData(raw ? JSON.parse(raw) : null);
  } catch {
    return emptyLibrary();
  }
}

export function parseLibraryData(data: unknown): Library {
  try {
    if (!isRecord(data)) return emptyLibrary();
    return {
      presets: (Array.isArray(data.presets) ? data.presets : [])
        .map(parsePreset)
        .filter((p): p is Preset => p !== null)
        .slice(0, MAX_PRESETS),
      history: (Array.isArray(data.history) ? data.history : [])
        .map(parseEntry)
        .filter((e): e is HistoryEntry => e !== null),
    };
  } catch {
    return emptyLibrary();
  }
}

/**
 * What the next request says happened: every message that has text (a partial reply included, or the
 * model would not know what "continue" means). A question that got no reply is kept and joined with the
 * next one, so nothing is lost and no template sees two user turns in a row.
 */
export function sentHistory<
  M extends {
    role: string;
    content: string;
    files?: readonly unknown[];
    images?: readonly unknown[];
  },
>(messages: readonly M[]): M[] {
  const out: M[] = [];
  for (const m of messages) {
    if (!m.content.trim() && !m.images?.length) continue;
    const last = out.at(-1);
    if (m.role === "user" && last?.role === "user") {
      const files = [...(last.files ?? []), ...(m.files ?? [])];
      out[out.length - 1] = {
        ...m,
        content: `${last.content}\n\n${m.content}`,
        ...(files.length ? { files } : {}),
      };
    } else out.push(m);
  }
  return out;
}

/** The first user line, one line, as the entry's title. */
export function titleOf(messages: readonly HistoryMessage[]): string {
  const first = messages.find((m) => m.role === "user")?.content ?? "";
  const line = first.replace(/\s+/g, " ").trim();
  return line.length > 60 ? `${line.slice(0, 59)}…` : line;
}

/** Insert or update one conversation (newest first); an empty conversation is not stored. */
export function upsertHistory(
  history: HistoryEntry[],
  entry: Omit<HistoryEntry, "title"> & { title?: string },
): HistoryEntry[] {
  const messages = entry.messages;
  if (!messages.length) return history.filter((h) => h.id !== entry.id);
  const stored: HistoryEntry = {
    ...entry,
    messages,
    title: entry.title ?? titleOf(messages),
  };
  return trimHistory([stored, ...history.filter((h) => h.id !== entry.id)]);
}

/** Characters a stored conversation takes (its text and attachments, versions included). */
const sizeOf = (e: HistoryEntry) => {
  const lists = [
    e.messages,
    ...Object.values(e.branches ?? {}).flatMap((b) => b.list),
  ];
  let n = 0;
  for (const list of lists)
    for (const m of list) {
      n += m.content.length;
      for (const f of m.files ?? []) n += f.url.length;
      for (const i of m.images ?? []) n += i.url?.length ?? 0;
    }
  return n;
};
/** Newest first: the oldest conversations go when there are too many or too much. The newest always stays. */
export function trimHistory(history: HistoryEntry[]): HistoryEntry[] {
  let total = 0;
  const out: HistoryEntry[] = [];
  for (const e of history.slice(0, MAX_HISTORY)) {
    total += sizeOf(e);
    if (out.length && total > MAX_HISTORY_CHARS) break;
    out.push(e);
  }
  return out;
}
export const newId = () =>
  `${Date.now().toString(36)}${Math.random().toString(36).slice(2, 7)}`;

/** The built-in presets: parameters only, the names come from the dictionary. */
export const BUILTIN_PRESETS: readonly {
  id: "precise" | "creative" | "json";
  temperature: number;
  format: "text" | "json";
}[] = [
  { id: "precise", temperature: 0.2, format: "text" },
  { id: "creative", temperature: 1.0, format: "text" },
  { id: "json", temperature: 0.2, format: "json" },
];
