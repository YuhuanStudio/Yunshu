/**
 * The console opened over plain HTTP from another device has no microphone, camera or notifications: browsers give them
 * to HTTPS only. The console process answers there too (`https_port`), but for the browser that is another site, with
 * none of the chats, notes and settings kept here. So the page that opens it hands them over: the new page asks the one
 * it was opened from, on the same host, and takes only what it does not have yet.
 */
import { useEffect, useState } from "react";
import type { Library } from "./playground-library.ts";

const ASK = "yunshu-bring",
  GIVE = "yunshu-brought",
  FROM = "from";
const PREFIX = "yunshu";
const EMPTY: Library = { presets: [], history: [] };

export interface Carried {
  settings: Record<string, string>;
  library: Library;
}

/** The same page over HTTPS. */
export function secureAddress(port: number, at: Location = location): string {
  const url = new URL(at.href);
  url.protocol = "https:";
  url.port = String(port);
  url.searchParams.set(FROM, at.origin);
  return url.href;
}

/** Only the plain-HTTP side of the very same host may hand anything over. */
export function trustedFrom(from: string | null, at: Location = location) {
  if (!from) return null;
  try {
    const url = new URL(from);
    return url.origin === from &&
      url.protocol === "http:" &&
      at.protocol === "https:" &&
      url.hostname === at.hostname
      ? url.origin
      : null;
  } catch {
    return null;
  }
}

/** What moves: every setting of the console under its new address; what is there already stays. */
export function settled(
  settings: Record<string, string>,
  from: string,
  to: string,
  has: (key: string) => boolean,
): [string, string][] {
  const address = (value: string) =>
    value === from || value.startsWith(`${from}/`)
      ? to + value.slice(from.length)
      : value;
  const setting = (key: string, value: string): string => {
    if (key === "yunshu.console.url") return address(value);
    if (key === "yunshu.console.rememberedToken") {
      try {
        const token = JSON.parse(value);
        if (typeof token?.baseUrl === "string")
          return JSON.stringify({ ...token, baseUrl: address(token.baseUrl) });
      } catch {
        /* Keep unreadable data as it was. */
      }
    }
    return value;
  };
  return Object.entries(settings)
    .filter(
      ([key, value]) => key.startsWith(PREFIX) && typeof value === "string",
    )
    .map(([key, value]): [string, string] => [
      key.replaceAll(from, (match, offset: number) => {
        const after = key[offset + match.length];
        return after === undefined || after === "/" || after === ":"
          ? to
          : match;
      }),
      setting(key, value),
    ])
    .filter(([key]) => !has(key));
}

/** A notebook already here keeps its edits, but not at the expense of unrelated incoming notes. */
function missingNotes(here: string | null, incoming: string): string {
  if (here === null) return incoming;
  try {
    const current = JSON.parse(here),
      other = JSON.parse(incoming);
    const book = (v: typeof current) =>
      Array.isArray(v?.notes) &&
      Array.isArray(v?.folders) &&
      v.notes.every(
        (n: Record<string, unknown>) =>
          n &&
          typeof n.id === "string" &&
          typeof n.title === "string" &&
          typeof n.body === "string" &&
          Array.isArray(n.tags) &&
          n.tags.every((t: unknown) => typeof t === "string"),
      ) &&
      v.folders.every(
        (f: Record<string, unknown>) =>
          f && typeof f.id === "string" && typeof f.name === "string",
      );
    if (!book(current) || !book(other)) return here;
    const append = (kept: { id: string }[], added: { id: string }[]) => {
      const ids = new Set(kept.map((x) => x.id));
      return [
        ...kept,
        ...added.filter((x) => !ids.has(x.id) && !!ids.add(x.id)),
      ];
    };
    return JSON.stringify({
      ...current,
      notes: append(current.notes, other.notes),
      folders: append(current.folders, other.folders),
    });
  } catch {
    return here;
  }
}

async function carried(): Promise<Carried> {
  const { readStoredLibrary } = await import("./library-store.ts");
  const settings: Record<string, string> = {};
  try {
    for (let i = 0; i < localStorage.length; i++) {
      const key = localStorage.key(i)!;
      if (key.startsWith(PREFIX)) settings[key] = localStorage.getItem(key)!;
    }
  } catch {
    /* IndexedDB may still be available when localStorage is refused. */
  }
  return {
    settings,
    library: (await readStoredLibrary(location.origin)) ?? EMPTY,
  };
}

/** Opens the console over HTTPS and answers its question for what this browser holds. */
export function openSecure(port: number): void {
  const address = secureAddress(port);
  const to = new URL(address).origin;
  let child: Window | null = null;
  const stop = () => {
    clearTimeout(timer);
    window.removeEventListener("message", answer);
  };
  const answer = (e: MessageEvent) => {
    if (e.origin !== to || e.source !== child || !child || e.data?.type !== ASK)
      return;
    stop();
    void carried()
      .then((data) => child?.postMessage({ type: GIVE, data }, to))
      .catch(() => {});
  };
  // A first visit stops at the certificate: that may take some minutes.
  const timer = setTimeout(stop, 600_000);
  window.addEventListener("message", answer);
  try {
    child = window.open(address, "_blank");
    if (!child) stop();
  } catch {
    stop();
  }
}

/** At the start of a page opened that way: take what the other page holds. Never longer than `waitMs`. */
export async function bringOver(waitMs = 4000): Promise<void> {
  const query = new URLSearchParams(location.search);
  const from = trustedFrom(query.get(FROM));
  if (!query.has(FROM)) return;
  query.delete(FROM);
  const rest = query.toString();
  history.replaceState(
    null,
    "",
    `${location.pathname}${rest ? `?${rest}` : ""}${location.hash}`,
  );
  const opener = window.opener as Window | null;
  if (!from || !opener) return;
  const data = await new Promise<Carried | null>((done) => {
    const finish = (data: Carried | null) => {
      clearTimeout(timer);
      window.removeEventListener("message", receive);
      done(data);
    };
    const receive = (e: MessageEvent) => {
      if (e.origin !== from || e.source !== opener || e.data?.type !== GIVE)
        return;
      finish(e.data.data as Carried);
    };
    const timer = setTimeout(() => finish(null), waitMs);
    window.addEventListener("message", receive);
    try {
      opener.postMessage({ type: ASK }, from);
    } catch {
      finish(null);
    }
  });
  if (!data) return;
  // Each store can fail independently; the source remains intact for a retry.
  for (const [key, value] of settled(
    data.settings ?? {},
    from,
    location.origin,
    (k) => {
      if (k === "yunshu.notes") return false;
      try {
        return localStorage.getItem(k) !== null;
      } catch {
        return true;
      }
    },
  )) {
    try {
      localStorage.setItem(
        key,
        key === "yunshu.notes"
          ? missingNotes(localStorage.getItem(key), value)
          : value,
      );
    } catch {
      /* Full or blocked. */
    }
  }
  const [{ copyMissingLibrary }, { parseLibraryData }] = await Promise.all([
    import("./library-store.ts"),
    import("./playground-library.ts"),
  ]);
  await copyMissingLibrary(location.origin, parseLibraryData(data.library));
}

/** The port on which this console also answers in HTTPS; null when it does not (or an older console is asked). */
export async function httpsPort(): Promise<number | null> {
  try {
    const answer = await fetch(new URL("https.json", document.baseURI));
    const port: unknown = answer.ok ? (await answer.json()).port : null;
    return typeof port === "number" ? port : null;
  } catch {
    return null;
  }
}

/** The same, for a page that shows it: undefined until it is known. */
export function useHttpsPort(wanted = true): number | null | undefined {
  const [port, setPort] = useState<number | null | undefined>(undefined);
  useEffect(() => {
    if (!wanted) return;
    let live = true;
    void httpsPort().then((p) => live && setPort(p));
    return () => {
      live = false;
    };
  }, [wanted]);
  return port;
}
