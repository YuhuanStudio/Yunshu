/**
 * Playground presets and local conversation history. Browser-only (no server copy), kept per
 * connection identity (the service address; the token is never stored), every storage call is
 * wrapped, and nothing depends on it: when storage is unavailable the lists are simply empty.
 */
export interface Preset {
  id: string;
  name: string;
  system: string;
  temperature: number;
  /** null = the model's own limit (no max_tokens sent). */
  maxTokens: number | null;
  thinking: "auto" | "on" | "off";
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
}
export interface HistoryFile {
  kind: "image" | "doc";
  name: string;
  url: string;
}
/** The system prompt and sampling a conversation was run with. */
export type HistorySettings = Pick<
  Preset,
  "system" | "temperature" | "maxTokens" | "thinking" | "format"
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

/**
 * Take an import back: what it added goes, what it overwrote returns, and anything saved since stays.
 */
export function undoImport(
  now: Library,
  before: Library,
  imported: Library,
): Library {
  const undo = <T extends { id: string }>(
    current: T[],
    old: T[],
    added: T[],
  ) => {
    const was = new Map(old.map((x) => [x.id, x]));
    const theirs = new Set(added.map((x) => x.id));
    const out = current.flatMap((x) =>
      theirs.has(x.id) ? (was.has(x.id) ? [was.get(x.id)!] : []) : [x],
    );
    const have = new Set(out.map((x) => x.id));
    return [...out, ...old.filter((x) => !have.has(x.id))];
  };
  return {
    presets: undo(now.presets, before.presets, imported.presets),
    history: undo(now.history, before.history, imported.history).sort(
      (a, b) => b.at - a.at,
    ),
  };
}

export const MAX_PRESETS = 30;
/** Nothing inside a conversation is ever cut; only whole old conversations go, past this count or size. */
export const MAX_HISTORY = 500;
export const MAX_HISTORY_CHARS = 200_000_000;

export const emptyLibrary = (): Library => ({ presets: [], history: [] });
export const libraryKey = (baseUrl: string) =>
  `yunshu.console.playground:${baseUrl}`;

const isRecord = (v: unknown): v is Record<string, unknown> =>
  typeof v === "object" && v !== null && !Array.isArray(v);
const str = (v: unknown, max = Infinity) =>
  typeof v === "string" ? v.slice(0, max) : "";

function parsePreset(v: unknown): Preset | null {
  if (!isRecord(v) || typeof v.id !== "string" || !str(v.name).trim())
    return null;
  const temperature = Number(v.temperature);
  const maxTokens = v.maxTokens == null ? NaN : Number(v.maxTokens);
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
    thinking: v.thinking === "on" || v.thinking === "off" ? v.thinking : "auto",
    format: v.format === "json" ? "json" : "text",
    model: str(v.model, 200),
  };
}
function parseFiles(v: unknown): { files?: HistoryFile[] } {
  const files = (Array.isArray(v) ? v : []).flatMap((f): HistoryFile[] =>
    isRecord(f) &&
    (f.kind === "image" || f.kind === "doc") &&
    typeof f.url === "string" &&
    f.url.startsWith("data:")
      ? [{ kind: f.kind, name: str(f.name, 200), url: f.url }]
      : [],
  );
  return files.length ? { files } : {};
}
function parseSettings(v: unknown): HistorySettings | undefined {
  if (!isRecord(v)) return undefined;
  const p = parsePreset({ ...v, id: "-", name: "-" });
  return p
    ? {
        system: p.system,
        temperature: p.temperature,
        maxTokens: p.maxTokens,
        thinking: p.thinking,
        format: p.format,
      }
    : undefined;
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

export function loadLibrary(baseUrl: string): Library {
  try {
    return parseLibrary(localStorage.getItem(libraryKey(baseUrl)));
  } catch {
    return emptyLibrary();
  }
}
export function removeLocalLibrary(baseUrl: string) {
  try {
    localStorage.removeItem(libraryKey(baseUrl));
  } catch {
    /* nothing to remove */
  }
}
/** false when the browser refused (private window, quota): the caller keeps working in memory. */
export function saveLibrary(baseUrl: string, library: Library): boolean {
  try {
    localStorage.setItem(libraryKey(baseUrl), JSON.stringify(library));
    return true;
  } catch {
    return false;
  }
}

export function savePreset(presets: Preset[], preset: Preset): Preset[] {
  const without = presets.filter((p) => p.id !== preset.id);
  return [preset, ...without].slice(0, MAX_PRESETS);
}
export const deletePreset = (presets: Preset[], id: string) =>
  presets.filter((p) => p.id !== id);

/**
 * What the next request says happened: every message that has text (a partial reply included, or the
 * model would not know what "continue" means). A prompt that never got any answer is left out, so
 * the request does not carry two user turns in a row.
 */
export function sentHistory<M extends { role: string; content: string }>(
  messages: readonly M[],
): M[] {
  const said = messages.filter((m) => m.content.trim());
  return said.filter(
    (m, i) => !(m.role === "user" && said[i + 1]?.role === "user"),
  );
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
export const renameHistory = (
  history: HistoryEntry[],
  id: string,
  title: string,
): HistoryEntry[] =>
  history.map((h) =>
    h.id === id ? { ...h, title: title.slice(0, 120), custom: true } : h,
  );

/** Entries whose title or any message contains every word of the query (case-insensitive). */
export function searchHistory(
  history: readonly HistoryEntry[],
  query: string,
): HistoryEntry[] {
  const words = query.toLowerCase().split(/\s+/).filter(Boolean);
  if (!words.length) return [...history];
  return history.filter((h) => {
    const hay = `${h.title}\n${h.messages.map((m) => m.content).join("\n")}`.toLowerCase();
    return words.every((w) => hay.includes(w));
  });
}

/** One conversation as Markdown: a heading, then each turn under its speaker. */
export function conversationMarkdown(
  entry: HistoryEntry,
  labels: { you: string; assistant: string },
): string {
  const head = `# ${entry.title || "Conversation"}\n\n${entry.model ? `Model: ${entry.model}\n` : ""}Date: ${new Date(entry.at).toISOString()}\n`;
  const turns = entry.messages.map(
    (m) => `\n## ${m.role === "user" ? labels.you : labels.assistant}\n\n${m.content.trim()}\n`,
  );
  return head + turns.join("");
}
export const CONVERSATION_SCHEMA = 1;
/** One conversation as an export file (the versions are included). */
export function conversationExport(entry: HistoryEntry, nowMs = Date.now()) {
  return {
    schema: CONVERSATION_SCHEMA,
    kind: "yunshu.conversation",
    exported_at: new Date(nowMs).toISOString(),
    conversation: entry,
  };
}
export const deleteHistory = (history: HistoryEntry[], id: string) =>
  history.filter((h) => h.id !== id);

export const newId = () =>
  `${Date.now().toString(36)}${Math.random().toString(36).slice(2, 7)}`;

/** Version of the export file; an import of any other version is refused, not guessed at. */
export const EXPORT_SCHEMA = 1;

export function exportLibrary(library: Library, nowMs = Date.now()) {
  return {
    schema: EXPORT_SCHEMA,
    kind: "yunshu.playground",
    exported_at: new Date(nowMs).toISOString(),
    presets: library.presets,
    history: library.history,
  };
}

/** A parsed export, or null when it is not a Playground export of this schema. */
export function parseExport(raw: unknown): Library | null {
  if (isRecord(raw) && raw.kind === "yunshu.conversation") {
    if (raw.schema !== CONVERSATION_SCHEMA) return null;
    return parseLibraryData({ history: [raw.conversation] });
  }
  if (!isRecord(raw) || raw.kind !== "yunshu.playground") return null;
  if (raw.schema !== EXPORT_SCHEMA) return null;
  return parseLibraryData(raw);
}

/**
 * Merge an imported library into the current one. Same id: the imported copy wins. The caps
 * apply afterwards (newest history first), so an import can never push the list past them.
 */
export function mergeLibraries(current: Library, imported: Library): Library {
  const presetIds = new Set(imported.presets.map((p) => p.id));
  const historyIds = new Set(imported.history.map((h) => h.id));
  return {
    presets: [
      ...imported.presets,
      ...current.presets.filter((p) => !presetIds.has(p.id)),
    ].slice(0, MAX_PRESETS),
    history: trimHistory(
      [
        ...imported.history,
        ...current.history.filter((h) => !historyIds.has(h.id)),
      ].sort((a, b) => b.at - a.at),
    ),
  };
}

/**
 * A new conversation that shares the first `keep` messages of `entry`: the point to continue
 * from a different answer. `keep` is clamped to what exists and cut back to end on an
 * assistant reply (a branch point is a finished exchange).
 */
export function branchEntry(
  entry: HistoryEntry,
  keep: number,
  at = Date.now(),
): HistoryEntry {
  let n = Math.max(1, Math.min(keep, entry.messages.length));
  while (n > 1 && entry.messages[n - 1].role !== "assistant") n--;
  return {
    id: newId(),
    at,
    model: entry.model,
    title: entry.title,
    messages: entry.messages.slice(0, n).map((m) => ({ ...m })),
  };
}

/** Rename a preset or overwrite its parameters with the current ones, keeping id and name. */
export function updatePreset(
  presets: Preset[],
  id: string,
  change: Partial<Omit<Preset, "id">>,
): Preset[] {
  return presets.map((p) =>
    p.id === id
      ? {
          ...p,
          ...change,
          name: (change.name ?? p.name).trim().slice(0, 80) || p.name,
        }
      : p,
  );
}

/**
 * Which copy to trust after the async store answers: the store when it has anything,
 * else the synchronous one (a first run after upgrading), which then gets migrated.
 */
export function reconcile(
  sync: Library,
  stored: Library | null | undefined,
): { library: Library; migrate: boolean } {
  const has = (l: Library) => l.presets.length + l.history.length > 0;
  if (stored && has(stored)) return { library: stored, migrate: false };
  return { library: sync, migrate: stored !== undefined && has(sync) };
}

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
