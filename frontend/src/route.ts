/**
 * Hash routes: `#/<page>[/<id>][?key=value&...]`.
 * The query carries intent, never state worth keeping: `#/models?action=load`
 * asks the Models page to open its load dialog, `#/logs?from=..&to=..` sets
 * the Logs window. Pages read their own keys with `routeQuery()`.
 */
export const PAGES = [
  "overview",
  "requests",
  "logs",
  "qa",
  "diagnostics",
  "models",
  "downloads",
  "cache",
  "playground",
  "studio",
  "agent",
  "projects",
  "groups",
  "notes",
  "api",
  "docs",
  "keys",
  "settings",
] as const;
export type Page = (typeof PAGES)[number];

/** The sections of the Settings page; one shows at a time (`#/settings/<section>`, the first when absent). */
export const SETTINGS_SECTIONS = [
  "general",
  "appearance",
  "features",
  "connection",
  "models",
  "config",
  "service",
  "network",
  "cloud",
  "mcp",
  "connectors",
  "skills",
  "hosts",
  "shortcuts",
  "about",
] as const;
export type SettingsSection = (typeof SETTINGS_SECTIONS)[number];

/**
 * The app opens on the chat. Everything about the engine sits behind one entry (the overview and its tabs);
 * a tab keeps its own address, so `#/downloads`, `#/logs`, `#/keys` ... still open (the old links keep working) and show their
 * parent's tab strip with the right tab selected.
 */
export const TABS: Partial<Record<Page, readonly Page[]>> = {
  overview: [
    "overview",
    "models",
    "downloads",
    "requests",
    "diagnostics",
    "logs",
    "qa",
    "cache",
  ],
  settings: ["settings", "keys", "api"],
};
export const PARENT: Partial<Record<Page, Page>> = {
  models: "overview",
  downloads: "overview",
  requests: "overview",
  diagnostics: "overview",
  logs: "overview",
  qa: "overview",
  cache: "overview",
  keys: "settings",
  api: "settings",
};
/** Where the app opens, and where an unknown address leads. */
export const HOME: Page = "playground";
/** The sidebar entry a page belongs to. */
export const topPage = (page: Page): Page => PARENT[page] ?? page;

export interface Route {
  page: Page;
  /** The part after the page (`#/models/<id>`, `#/docs/api/audio`), decoded; Models, Docs, Settings and the Studio (its section) use it. */
  sub: string | null;
  query: URLSearchParams;
}

export function parseRoute(hash: string): Route {
  const body = hash.replace(/^#\/?/, "");
  const q = body.indexOf("?");
  const path = q === -1 ? body : body.slice(0, q);
  const query = new URLSearchParams(q === -1 ? "" : body.slice(q + 1));
  const [p = "", ...rest] = path.split("/");
  const page: Page = (PAGES as readonly string[]).includes(p)
    ? (p as Page)
    : HOME;
  let sub: string | null = null;
  try {
    sub =
      (page === "models" ||
        page === "docs" ||
        page === "settings" ||
        page === "studio") &&
      rest.length
        ? decodeURIComponent(rest.join("/"))
        : null;
  } catch {
    sub = null;
  }
  return { page, sub, query };
}

/** The current route's query, for pages that accept an intent such as `action=load`. */
export const routeQuery = (): URLSearchParams =>
  parseRoute(globalThis.location?.hash ?? "").query;

/** `#/<page>?k=v`, the link every palette verb and notification row uses. */
export function routeHref(
  page: Page,
  query?: Record<string, string>,
  sub?: string | null,
): string {
  const qs = query ? new URLSearchParams(query).toString() : "";
  return `#/${page}${sub ? "/" + encodeURIComponent(sub) : ""}${qs ? "?" + qs : ""}`;
}

/**
 * Palette verbs: each one is a deep link into the page that owns the action.
 * The page reads `action` (and `model`) from `routeQuery()` and opens its own
 * dialog; the shell never duplicates that logic.
 */
export const VERBS = [
  { id: "load", href: routeHref("models", { action: "load" }) },
  { id: "unload", href: routeHref("models", { action: "unload" }) },
  { id: "clearCache", href: routeHref("cache", { action: "clear" }) },
  { id: "download", href: routeHref("downloads", { action: "new" }) },
  { id: "createKey", href: routeHref("keys", { action: "create" }) },
  { id: "logs", href: routeHref("logs") },
] as const;
export type VerbId = (typeof VERBS)[number]["id"];

/** `g` then one key goes to a page (the Linear convention). */
export const CHORDS: Record<string, Page> = {
  o: "overview",
  r: "requests",
  l: "logs",
  d: "diagnostics",
  m: "models",
  w: "downloads",
  c: "cache",
  p: "playground",
  u: "studio",
  g: "agent",
  j: "projects",
  t: "groups",
  n: "notes",
  a: "api",
  f: "docs",
  k: "keys",
  s: "settings",
};

/** True when a key press belongs to a text field and must not trigger a shortcut. */
export function isTypingTarget(
  el: { tagName?: string; isContentEditable?: boolean } | null,
): boolean {
  if (!el) return false;
  const tag = (el.tagName ?? "").toLowerCase();
  return (
    el.isContentEditable === true ||
    tag === "input" ||
    tag === "textarea" ||
    tag === "select"
  );
}

/** The hash with the one-shot intent keys (`action`, `model`, `chat`) removed, so a reload does not repeat them. */
export function withoutIntent(hash: string): string {
  const { page, sub, query } = parseRoute(hash);
  const keep: Record<string, string> = {};
  for (const [k, v] of query)
    if (k !== "action" && k !== "model" && k !== "chat") keep[k] = v;
  return routeHref(page, keep, sub);
}

/** `#/logs/range/<from>/<to>` (epoch seconds), written by the request detail and Diagnostics links. */
export function logsRangeHash(from: number, to: number) {
  return `#/logs/range/${Math.floor(from)}/${Math.ceil(to)}`;
}
