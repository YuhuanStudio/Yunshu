/**
 * A change on the server can need more than the connection's credential. When one is refused (401 / 403),
 * the console asks for an admin key and sends it again. The key is kept for this browser tab (sessionStorage,
 * so a reload does not ask again), for that address only, until it is refused or the connection changes.
 */
import { cleanKey } from "./key-text.ts";

type Conn = { baseUrl: string; token: string };
type Ask = {
  resolve: (key: string | null) => void;
  base: string;
  refusal: Refusal | null;
};

/** A refusal as the server worded it; `retry` when it answered a key typed here (see refusal-kind.ts). */
export interface Refusal {
  status: unknown;
  text: string;
  retry: boolean;
}

/** The server's sentence in a failed call, whichever client raised it. */
export function serverMessage(error: unknown): string {
  const detail = (error as { detail?: unknown } | null)?.detail;
  if (typeof detail === "string") return detail;
  const message = (detail as { message?: unknown } | null)?.message;
  return typeof message === "string" ? message : "";
}

const keys = new Map<string, string>();
const STORE = "yunshu.console.adminKey:";

/** Storage may be blocked or full: the key then lives in page memory only. */
function tab<T>(use: (s: Storage) => T): T | undefined {
  try {
    return use(globalThis.sessionStorage);
  } catch {
    return undefined;
  }
}
const kept = (base: string) =>
  keys.get(base) ?? tab((s) => s.getItem(STORE + base)) ?? undefined;
function keep(base: string, key: string) {
  keys.set(base, key);
  tab((s) => s.setItem(STORE + base, key));
}
function drop(base: string) {
  keys.delete(base);
  tab((s) => s.removeItem(STORE + base));
}

/** An admin key just made here is this tab's key: nobody pastes what they have just made. */
export function keepMadeKey(
  baseUrl: string,
  made: { key: { scopes: readonly string[] }; secret: string },
) {
  if (made.key.scopes.includes("admin")) keep(baseUrl.trim(), made.secret);
}

/** Signed out, or another connection: no kept key survives. */
export function signOutAdminKeys() {
  keys.clear();
  tab((s) => {
    for (let i = s.length - 1; i >= 0; i--) {
      const name = s.key(i);
      if (name?.startsWith(STORE)) s.removeItem(name);
    }
  });
}
const listeners = new Set<() => void>();
let asking: Ask | null = null;
let answer: Promise<string | null> | null = null;

export const pendingKeyRequest = () => asking;
export function subscribeKeyRequest(listener: () => void): () => void {
  listeners.add(listener);
  return () => listeners.delete(listener);
}
const emit = () => listeners.forEach((l) => l());

/** The dialog's answer; null means "leave it". */
export function answerKeyRequest(key: string | null) {
  const ask = asking;
  asking = null;
  emit();
  ask?.resolve(key === null ? null : cleanKey(key) || null);
}

/** One question at a time: writes refused together share the answer. */
function ask(base: string, refusal: Refusal | null): Promise<string | null> {
  answer ??= new Promise<string | null>((resolve) => {
    asking = { resolve, base, refusal };
    emit();
  }).finally(() => (answer = null));
  return answer;
}

/** Changes to the server itself; inference and reads are not asked about. */
export const isAdminWrite = (method: string, path: string) =>
  method !== "GET" &&
  /^\/(yunshu\/|models\/|requests\/|api\/(pull|copy|delete))/.test(path);

/** A refusal another credential could lift. A setting nobody may change from here has its own code. */
const refused = (error: unknown) => {
  const e = error as { status?: unknown; code?: unknown } | null;
  return (
    e?.status === 401 ||
    (e?.status === 403 && e.code !== "exec_setting_read_only")
  );
};

export async function withAdminKey<C extends Conn, T>(
  connection: C,
  write: boolean,
  send: (connection: C) => Promise<T>,
): Promise<T> {
  const base = connection.baseUrl.trim();
  const known = kept(base);
  const as = (key?: string) =>
    key ? { ...connection, token: key } : connection;
  try {
    return await send(as(known));
  } catch (error) {
    if (!refused(error)) throw error;
    // a kept key that is refused is a wrong, rotated or revoked one
    if (known) drop(base);
    if (!write) {
      // a read on this Mac may need no key at all
      if (known) return await send(connection);
      throw error;
    }
    let refusal = refusalFrom(error, false);
    for (;;) {
      const key = await ask(base, refusal);
      if (!key) throw error;
      try {
        const result = await send(as(key));
        keep(base, key);
        return result;
      } catch (again) {
        // a key that is only throttled has not been looked at: it is not this tab's key
        if (
          !refused(again) &&
          !/Too many failed authentication/.test(serverMessage(again))
        ) {
          keep(base, key);
          throw again;
        }
        refusal = refusalFrom(again, true);
      }
    }
  }
}

const refusalFrom = (error: unknown, retry: boolean): Refusal => ({
  status: (error as { status?: unknown } | null)?.status,
  text: serverMessage(error),
  retry,
});

let epoch = 0;
/** Changes when a panel's reader typed a key: panels that read with admin rights load again. */
export const adminKeyEpoch = () => epoch;

/** Ask for a key, naming the server it is for. */
export const askKey = (base: string, refusal: Refusal | null) =>
  ask(base, refusal);

/** A key the server accepted: it serves every panel, which load again. */
export function acceptKey(base: string, key: string) {
  keep(base, key);
  epoch++;
  emit();
}

/** For tests. */
export function forgetAdminKeys() {
  signOutAdminKeys();
  answerKeyRequest(null);
}
