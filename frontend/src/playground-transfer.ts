/**
 * What the library dialog does with conversations: export, import and its undo, branching. Loaded when
 * asked for, so none of it is in the Playground's first load.
 */
import { toast } from "@yuhuanowo/yunui";
import { t } from "./i18n/index.ts";
import { UNDO_WINDOW_MS } from "./playground-ui-state.ts";
import { saveBlob } from "./save-blob.ts";
import { allDefaults, mergeDefaults } from "./playground-defaults.ts";
import {
  MAX_PRESETS,
  newId,
  parseLibraryData,
  trimHistory,
  upsertHistory,
  type HistoryEntry,
  type Library,
  type Preset,
} from "./playground-library.ts";

const isRecord = (v: unknown): v is Record<string, unknown> =>
  typeof v === "object" && v !== null && !Array.isArray(v);

/**
 * Take an import back: what it added goes and what it overwrote returns, unless it was changed or added
 * to since; everything else saved since stays.
 */
export function undoImport(
  now: Library,
  before: Library,
  merged: Library,
): Library {
  const undo = <T extends { id: string }>(
    current: T[],
    old: T[],
    after: T[],
  ) => {
    const was = new Map(old.map((x) => [x.id, x]));
    const imported = new Map(
      after.filter((x) => was.get(x.id) !== x).map((x) => [x.id, x]),
    );
    const untouched = (x: T) => {
      const theirs = imported.get(x.id);
      return !!theirs && JSON.stringify(theirs) === JSON.stringify(x);
    };
    const kept = current.flatMap((x) =>
      untouched(x) ? (was.has(x.id) ? [was.get(x.id)!] : []) : [x],
    );
    // what the limit pushed out when the import came in returns too
    const have = new Set(kept.map((x) => x.id)),
      stayed = new Set(after.map((x) => x.id));
    return [
      ...kept,
      ...old.filter((x) => !have.has(x.id) && !stayed.has(x.id)),
    ];
  };
  return {
    presets: undo(now.presets, before.presets, merged.presets),
    history: undo(now.history, before.history, merged.history).sort(
      (a, b) => b.at - a.at,
    ),
  };
}

/** One conversation as Markdown: a heading, then each turn under its speaker. */
export function conversationMarkdown(
  entry: HistoryEntry,
  labels: { you: string; assistant: string },
): string {
  const head = `# ${entry.title || "Conversation"}\n\n${entry.model ? `Model: ${entry.model}\n` : ""}Date: ${new Date(entry.at).toISOString()}\n`;
  const turns = entry.messages.map(
    (m) =>
      `\n## ${m.role === "user" ? labels.you : labels.assistant}\n\n${[
        ...(m.images ?? []).map((i) => `*[image: ${i.prompt ?? i.id}]*`),
        m.content.trim(),
      ]
        .filter(Boolean)
        .join("\n\n")}\n`,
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
  const newer = new Map(current.history.map((h) => [h.id, h.at]));
  // of two copies of one conversation the newer is kept
  const incoming = imported.history.filter((h) => !(newer.get(h.id)! > h.at));
  const historyIds = new Set(incoming.map((h) => h.id));
  return {
    presets: [
      ...imported.presets,
      ...current.presets.filter((p) => !presetIds.has(p.id)),
    ].slice(0, MAX_PRESETS),
    history: trimHistory(
      [
        ...incoming,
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

export function savePreset(presets: Preset[], preset: Preset): Preset[] {
  const without = presets.filter((p) => p.id !== preset.id);
  return [preset, ...without].slice(0, MAX_PRESETS);
}

export const deletePreset = (presets: Preset[], id: string) =>
  presets.filter((p) => p.id !== id);

export const renameHistory = (
  history: HistoryEntry[],
  id: string,
  title: string,
): HistoryEntry[] =>
  history.map((h) =>
    h.id === id ? { ...h, title: title.slice(0, 120), custom: true } : h,
  );

export const deleteHistory = (history: HistoryEntry[], id: string) =>
  history.filter((h) => h.id !== id);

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

/** The library with a new conversation branched off `entry` after `keep` messages. */
export function branchInto(
  now: Library,
  entry: HistoryEntry,
  keep: number,
): Library {
  const history = upsertHistory(now.history, {
    ...branchEntry(entry, keep),
    title: t("playground.library.history.branchTitle", { title: entry.title }),
  });
  toast.success(t("playground.library.history.branched"));
  return { ...now, history };
}

// ── what the dialog's buttons do ────────────────────────────────────────

export function downloadConversation(
  entry: HistoryEntry,
  format: "md" | "json",
) {
  const base = `yunshu-chat-${new Date(entry.at).toISOString().slice(0, 10)}-${entry.id.slice(-4)}`;
  if (format === "md")
    saveBlob(
      `${base}.md`,
      new Blob(
        [
          conversationMarkdown(entry, {
            you: t("playground.export.you"),
            assistant: entry.model || t("playground.export.assistant"),
          }),
        ],
        { type: "text/markdown" },
      ),
    );
  else
    saveBlob(
      `${base}.json`,
      new Blob([JSON.stringify(conversationExport(entry), null, 2)], {
        type: "application/json",
      }),
    );
}
export const downloadLibrary = (library: Library, baseUrl: string) =>
  saveBlob(
    "yunshu-playground.json",
    new Blob(
      [
        JSON.stringify(
          { ...exportLibrary(library), modelDefaults: allDefaults(baseUrl) },
          null,
          2,
        ),
      ],
      { type: "application/json" },
    ),
  );
/** Import a file into the library `current()` returns, with an Undo that keeps later work. */
export async function importLibrary(
  file: File,
  current: () => Library,
  update: (next: Library) => void,
  baseUrl: string,
) {
  let defaults: unknown;
  const imported = await file
    .text()
    .then((text) => {
      const data = JSON.parse(text);
      defaults = data?.modelDefaults;
      return parseExport(data);
    })
    .catch(() => null);
  if (!imported) {
    toast.error(t("playground.library.transfer.rejected"));
    return;
  }
  mergeDefaults(baseUrl, defaults);
  const before = current();
  const merged = mergeLibraries(before, imported);
  update(merged);
  toast.info(
    t("playground.library.transfer.imported", {
      presets: imported.presets.length,
      history: imported.history.length,
    }),
    undefined,
    {
      duration: UNDO_WINDOW_MS,
      action: {
        label: t("playground.library.transfer.undo"),
        onClick: () => update(undoImport(current(), before, merged)),
      },
    },
  );
}

/** A conversation as a note: its words as Markdown under its own name. */
export async function saveAsNote(entry: HistoryEntry) {
  const { addNote, freeTitle, noteStore } = await import("./noteStore.ts");
  const name = freeTitle(
    noteStore.get().notes,
    entry.title || t("playground.library.history.untitled"),
  );
  addNote(name, {
    body: conversationMarkdown(entry, {
      you: t("playground.export.you"),
      assistant: entry.model || t("playground.export.assistant"),
    }),
  });
  toast.success(t("work.side.savedNote", { name }));
}
