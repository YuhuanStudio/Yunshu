/** A message's translation, kept by the message's id while the window is open. No React. */
import type { Connection } from "../api";
import { goneText } from "../default-gone.ts";
import { modelFor } from "../default-models.ts";
import { getLocale, t } from "../i18n/index.ts";
import { currentCards, type ModelRow } from "../model-takes.ts";
import { postStream } from "../studio/studio-net.ts";

/** What a translation can be into, with the name the model is told. */
export const LANGUAGES = {
  "zh-TW": "Traditional Chinese (Taiwan)",
  "zh-CN": "Simplified Chinese",
  en: "English",
  ja: "Japanese",
  ko: "Korean",
  fr: "French",
  de: "German",
  es: "Spanish",
} as const;
export type Language = keyof typeof LANGUAGES;

export interface Translation {
  lang: Language;
  text: string;
  state: "running" | "done" | "failed";
  error?: string;
}

export interface TranslateWith {
  connection: Connection;
  models: readonly ModelRow[];
}

type Entry = Translation & {
  run: AbortController;
  of: string;
  by: TranslateWith;
};

let entries: ReadonlyMap<string, Entry> = new Map();
const listeners = new Set<() => void>();
export const subscribe = (cb: () => void) => {
  listeners.add(cb);
  return () => void listeners.delete(cb);
};
export const translationOf = (id: string): Translation | undefined =>
  entries.get(id);
function put(id: string, entry: Entry | null) {
  const next = new Map(entries);
  if (entry) next.set(id, entry);
  else next.delete(id);
  entries = next;
  listeners.forEach((l) => l());
}

export function closeTranslation(id: string) {
  entries.get(id)?.run.abort();
  put(id, null);
}

/** The same words again, in another language or after a failure. */
export function retranslate(id: string, lang?: Language) {
  const was = entries.get(id);
  if (was) void translate(id, was.of, was.by, lang ?? was.lang);
}

export async function translate(
  id: string,
  text: string,
  by: TranslateWith,
  lang: Language = getLocale(),
) {
  entries.get(id)?.run.abort();
  const run = new AbortController();
  let entry: Entry = { lang, text: "", state: "running", run, of: text, by };
  const set = (change: Partial<Entry>) => {
    if (run.signal.aborted) return;
    entry = { ...entry, ...change };
    put(id, entry);
  };
  put(id, entry);
  const { model: preset, gone } = modelFor(
    by.connection.baseUrl,
    "translate",
    by.models,
    currentCards(),
  );
  const model = preset?.id;
  if (!model)
    return set({
      state: "failed",
      error: gone ? goneText(gone) : t("playground.translate.noModel"),
    });
  const name = LANGUAGES[lang];
  let words = "";
  try {
    await postStream(
      by.connection,
      "/chat/completions",
      {
        model,
        messages: [
          {
            role: "system",
            content: `Translate the user's text into ${name}. Keep its Markdown, code and names. Answer with the translation only.`,
          },
          { role: "user", content: text },
        ],
        temperature: 0.2,
        enable_thinking: false,
        stream: true,
      },
      (event) => {
        if (event.done) return;
        const piece = (
          event.data as { choices?: { delta?: { content?: string } }[] }
        ).choices?.[0]?.delta?.content;
        const error = (event.data as { error?: { message?: string } }).error;
        if (error) throw new Error(error.message);
        if (piece) set({ text: (words += piece) });
      },
      run.signal,
    );
    set(
      words.trim()
        ? { state: "done" }
        : { state: "failed", error: t("playground.translate.empty") },
    );
  } catch (e) {
    set({
      state: "failed",
      error: e instanceof Error ? e.message : String(e),
    });
  }
}
