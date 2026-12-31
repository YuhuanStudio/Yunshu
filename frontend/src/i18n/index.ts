import { useSyncExternalStore } from "react";
import zhTW from "./locales/zh-TW/core.ts";
import { interpolate } from "./plural.ts";
import {
  DEFAULT_LOCALE,
  HTML_LANG,
  LOCALES,
  type Key,
  type Locale,
  type Vars,
} from "./types.ts";

export { LOCALES, LOCALE_NAMES, type Key, type Locale } from "./types.ts";

const STORAGE_KEY = "yunshu.console.locale";

type Flat = Record<string, string>;
function flatten(dict: Record<string, Record<string, string>>): Flat {
  const out: Flat = {};
  for (const [ns, entries] of Object.entries(dict))
    for (const [k, v] of Object.entries(entries)) out[`${ns}.${k}`] = v;
  return out;
}

const flats = new Map<Locale, Flat>([["zh-TW", flatten(zhTW)]]);
const loaders: Record<
  Exclude<Locale, "zh-TW">,
  () => Promise<{ default: object }>
> = {
  "zh-CN": () => import("./locales/zh-CN/core.ts"),
  en: () => import("./locales/en/core.ts"),
};

export const isLocale = (v: unknown): v is Locale =>
  typeof v === "string" && (LOCALES as readonly string[]).includes(v);

/** Map one BCP 47 tag onto a supported locale; Hong Kong and Macau read Traditional. */
export function matchLocale(tag: string): Locale | null {
  const t = tag.toLowerCase();
  if (/^zh-(tw|hk|mo|hant)/.test(t)) return "zh-TW";
  if (/^zh-(cn|sg|hans)/.test(t)) return "zh-CN";
  if (t === "zh") return "zh-TW";
  if (t === "en" || t.startsWith("en-")) return "en";
  return null;
}

/** Resolution: ?lang= > saved choice > navigator.languages > zh-TW. */
export function detectLocale(): Locale {
  try {
    const q = new URLSearchParams(location.search).get("lang");
    const m = q ? matchLocale(q) : null;
    if (m) return m;
  } catch {}
  try {
    const saved = localStorage.getItem(STORAGE_KEY);
    if (isLocale(saved)) return saved;
  } catch {}
  try {
    const langs = navigator.languages?.length
      ? navigator.languages
      : [navigator.language];
    for (const tag of langs) {
      const m = tag ? matchLocale(tag) : null;
      if (m) return m;
    }
  } catch {}
  return DEFAULT_LOCALE;
}

let locale: Locale = DEFAULT_LOCALE;
const listeners = new Set<() => void>();

export const getLocale = () => locale;

async function load(next: Locale) {
  if (flats.has(next) || next === "zh-TW") return;
  const mod = (await loaders[next]()).default as Record<
    string,
    Record<string, string>
  >;
  flats.set(next, flatten(mod));
}

// Settings owns the generated `settingdesc` namespace and `service`, the Playground `playground` and the Studio `studio`; each loads before
// its route's first render and before an already-open page changes to another locale, so none sits in the entry chunk.
/** What only the engine's pages say. The few of these the shell needs are in overview-shell.ts and requests-shell.ts. */
const ENGINE_NAMESPACES = [
  "overview",
  "requests",
  "diagnostics",
  "cache",
  "keys",
  "api",
  "models",
] as const;
type LazyNamespace =
  | "parts"
  | "agent"
  | "logs"
  | "mcp"
  | "playground"
  | "qa"
  | "service"
  | "settingdesc"
  | "studio"
  | "work"
  | "projects"
  | "groups"
  | "notes"
  | "bench"
  | "providers"
  | "defaults"
  | "works"
  | (typeof ENGINE_NAMESPACES)[number];
const lazyUsed = new Set<LazyNamespace>();
const lazyLoads = new Map<string, Promise<void>>();
const lazyLoaders: Record<
  LazyNamespace,
  Record<Locale, () => Promise<{ default: object }>>
> = {
  overview: {
    "zh-TW": () => import("./locales/zh-TW/overview.ts"),
    "zh-CN": () => import("./locales/zh-CN/overview.ts"),
    en: () => import("./locales/en/overview.ts"),
  },
  requests: {
    "zh-TW": () => import("./locales/zh-TW/requests.ts"),
    "zh-CN": () => import("./locales/zh-CN/requests.ts"),
    en: () => import("./locales/en/requests.ts"),
  },
  diagnostics: {
    "zh-TW": () => import("./locales/zh-TW/diagnostics.ts"),
    "zh-CN": () => import("./locales/zh-CN/diagnostics.ts"),
    en: () => import("./locales/en/diagnostics.ts"),
  },
  cache: {
    "zh-TW": () => import("./locales/zh-TW/cache.ts"),
    "zh-CN": () => import("./locales/zh-CN/cache.ts"),
    en: () => import("./locales/en/cache.ts"),
  },
  keys: {
    "zh-TW": () => import("./locales/zh-TW/keys.ts"),
    "zh-CN": () => import("./locales/zh-CN/keys.ts"),
    en: () => import("./locales/en/keys.ts"),
  },
  api: {
    "zh-TW": () => import("./locales/zh-TW/api.ts"),
    "zh-CN": () => import("./locales/zh-CN/api.ts"),
    en: () => import("./locales/en/api.ts"),
  },
  models: {
    "zh-TW": () => import("./locales/zh-TW/models.ts"),
    "zh-CN": () => import("./locales/zh-CN/models.ts"),
    en: () => import("./locales/en/models.ts"),
  },
  parts: {
    "zh-TW": () => import("./locales/zh-TW/parts.ts"),
    "zh-CN": () => import("./locales/zh-CN/parts.ts"),
    en: () => import("./locales/en/parts.ts"),
  },
  agent: {
    "zh-TW": () => import("./locales/zh-TW/agent.ts"),
    "zh-CN": () => import("./locales/zh-CN/agent.ts"),
    en: () => import("./locales/en/agent.ts"),
  },
  logs: {
    "zh-TW": () => import("./locales/zh-TW/logs.ts"),
    "zh-CN": () => import("./locales/zh-CN/logs.ts"),
    en: () => import("./locales/en/logs.ts"),
  },
  mcp: {
    "zh-TW": () => import("./locales/zh-TW/mcp.ts"),
    "zh-CN": () => import("./locales/zh-CN/mcp.ts"),
    en: () => import("./locales/en/mcp.ts"),
  },
  playground: {
    "zh-TW": () => import("./locales/zh-TW/playground.ts"),
    "zh-CN": () => import("./locales/zh-CN/playground.ts"),
    en: () => import("./locales/en/playground.ts"),
  },
  qa: {
    "zh-TW": () => import("./locales/zh-TW/qa.ts"),
    "zh-CN": () => import("./locales/zh-CN/qa.ts"),
    en: () => import("./locales/en/qa.ts"),
  },
  service: {
    "zh-TW": () => import("./locales/zh-TW/service.ts"),
    "zh-CN": () => import("./locales/zh-CN/service.ts"),
    en: () => import("./locales/en/service.ts"),
  },
  settingdesc: {
    "zh-TW": () => import("./locales/zh-TW/settingdesc.ts"),
    "zh-CN": () => import("./locales/zh-CN/settingdesc.ts"),
    en: () => import("./locales/en/settingdesc.ts"),
  },
  studio: {
    "zh-TW": () => import("./locales/zh-TW/studio.ts"),
    "zh-CN": () => import("./locales/zh-CN/studio.ts"),
    en: () => import("./locales/en/studio.ts"),
  },
  projects: {
    "zh-TW": () => import("./locales/zh-TW/projects.ts"),
    "zh-CN": () => import("./locales/zh-CN/projects.ts"),
    en: () => import("./locales/en/projects.ts"),
  },
  groups: {
    "zh-TW": () => import("./locales/zh-TW/groups.ts"),
    "zh-CN": () => import("./locales/zh-CN/groups.ts"),
    en: () => import("./locales/en/groups.ts"),
  },
  notes: {
    "zh-TW": () => import("./locales/zh-TW/notes.ts"),
    "zh-CN": () => import("./locales/zh-CN/notes.ts"),
    en: () => import("./locales/en/notes.ts"),
  },
  bench: {
    "zh-TW": () => import("./locales/zh-TW/bench.ts"),
    "zh-CN": () => import("./locales/zh-CN/bench.ts"),
    en: () => import("./locales/en/bench.ts"),
  },
  defaults: {
    "zh-TW": () => import("./locales/zh-TW/defaults.ts"),
    "zh-CN": () => import("./locales/zh-CN/defaults.ts"),
    en: () => import("./locales/en/defaults.ts"),
  },
  providers: {
    "zh-TW": () => import("./locales/zh-TW/providers.ts"),
    "zh-CN": () => import("./locales/zh-CN/providers.ts"),
    en: () => import("./locales/en/providers.ts"),
  },
  works: {
    "zh-TW": () => import("./locales/zh-TW/works.ts"),
    "zh-CN": () => import("./locales/zh-CN/works.ts"),
    en: () => import("./locales/en/works.ts"),
  },
  work: {
    "zh-TW": () => import("./locales/zh-TW/work.ts"),
    "zh-CN": () => import("./locales/zh-CN/work.ts"),
    en: () => import("./locales/en/work.ts"),
  },
};
function loadLazyFor(ns: LazyNamespace, next: Locale): Promise<void> {
  const id = `${ns}:${next}`;
  let pending = lazyLoads.get(id);
  if (!pending) {
    pending = Promise.all([load(next), lazyLoaders[ns][next]()]).then(
      ([, mod]) => {
        flats.set(next, {
          ...flats.get(next),
          ...flatten({ [ns]: mod.default as Record<string, string> }),
        });
      },
    );
    lazyLoads.set(id, pending);
    pending.catch(() => lazyLoads.delete(id));
  }
  return pending;
}
async function loadLazy(ns: LazyNamespace): Promise<void> {
  lazyUsed.add(ns);
  await Promise.all([loadLazyFor(ns, locale), loadLazyFor(ns, DEFAULT_LOCALE)]);
}
export const loadSettingsMessages = async () => {
  await Promise.all([
    loadLazy("settingdesc"),
    loadLazy("service"),
    loadLazy("mcp"),
  ]);
};
/** What is said of a model: the engine's pages say it, and whatever has a model picker or says why a load failed. */
export const loadModelMessages = () => loadLazy("models");
/** The conversation's words, with the model picker's (the Studio and the agent say them too). */
export const loadPlaygroundMessages = async () => {
  await Promise.all([loadLazy("playground"), loadLazy("models")]);
};
export const loadStudioMessages = () => loadLazy("studio");
export const loadPartMessages = () => loadLazy("parts");
export const loadAgentMessages = () => loadLazy("agent");
export const loadLogsMessages = () => loadLazy("logs");
/** Projects, groups, notes, the workbench and the settings that go with them. */
export const loadWorkMessages = async (...more: LazyNamespace[]) => {
  await Promise.all([loadLazy("work"), ...more.map(loadLazy)]);
};
/** An engine page is shown once its words are there. */
export const loadEngineMessages = async () => {
  await Promise.all(ENGINE_NAMESPACES.map(loadLazy));
};
export const loadQaMessages = () => loadLazy("qa");

function apply(next: Locale) {
  locale = next;
  try {
    document.documentElement.lang = HTML_LANG[next];
  } catch {}
  listeners.forEach((l) => l());
}

/** Load the detected locale before the first render, so there is no flash of another language. */
export async function initI18n(): Promise<void> {
  const next = detectLocale();
  try {
    await load(next);
    // a page opened by its address asked for its texts before the language was known
    for (const ns of lazyUsed) await loadLazyFor(ns, next);
    apply(next);
  } catch {
    apply(DEFAULT_LOCALE);
  }
}

/** Switch language without a reload. Failing to load a chunk keeps the current language. */
export async function setLocale(next: Locale): Promise<void> {
  if (next === locale) return;
  try {
    await load(next);
    for (const ns of lazyUsed) await loadLazyFor(ns, next);
  } catch {
    return;
  }
  try {
    localStorage.setItem(STORAGE_KEY, next);
  } catch {}
  apply(next);
}

/** Subscribe a component to locale changes; returns the active locale. */
export function useLocale(): Locale {
  return useSyncExternalStore(
    (cb) => {
      listeners.add(cb);
      return () => listeners.delete(cb);
    },
    getLocale,
    getLocale,
  );
}

/** Untyped lookup for keys assembled at runtime; prefer {@link t}. */
export function tr(key: string, vars?: Vars): string {
  const msg = flats.get(locale)?.[key] ?? flats.get("zh-TW")![key];
  // A visible marker makes a missing key obvious in tests; production never sees one.
  if (msg == null) return `⟦${key}⟧`;
  return interpolate(msg, vars, locale);
}

/** Typed lookup: a misspelled key is a tsc error. */
export function t(key: Key, vars?: Vars): string {
  return tr(key, vars);
}

/** Whether a key exists in the active dictionary (used by YunUI's fallback logic). */
export function has(key: string): boolean {
  return flats.get(locale)?.[key] != null;
}
