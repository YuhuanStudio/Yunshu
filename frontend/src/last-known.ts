import type { EngineStatus } from "./api";

/**
 * The last status the engine answered, kept on this device so a page opened while the engine is away on purpose
 * (a measurement pause, a restart) still shows the model list it saw, marked as old instead of empty.
 * Every storage call is guarded, because storage may be blocked or full.
 */
const KEY = "yunshu.console.lastKnownStatus";
const WRITE_EVERY_MS = 5_000;

export interface LastKnown {
  at: number;
  status: EngineStatus;
}

let lastWrite = 0;

function store(): Storage | null {
  try {
    return globalThis.localStorage ?? null;
  } catch {
    return null;
  }
}

const normalise = (baseUrl: string) => baseUrl.trim().replace(/\/+$/, "");

/** Remember this answer for the server address it came from (written at most every few seconds). */
export function rememberStatus(
  baseUrl: string,
  status: EngineStatus,
  at: number,
): void {
  if (at - lastWrite < WRITE_EVERY_MS) return;
  lastWrite = at;
  try {
    const { console_live: _live, ...rest } = status as EngineStatus & {
      console_live?: unknown;
    };
    store()?.setItem(
      KEY,
      JSON.stringify({ baseUrl: normalise(baseUrl), at, status: rest }),
    );
  } catch {
    /* storage is only a convenience */
  }
}

/** What this address last answered, or null (nothing saved, another address, unreadable). */
export function lastKnownStatus(baseUrl: string): LastKnown | null {
  try {
    const raw = store()?.getItem(KEY);
    if (!raw) return null;
    const parsed = JSON.parse(raw) as {
      baseUrl?: unknown;
      at?: unknown;
      status?: EngineStatus;
    };
    return parsed.baseUrl === normalise(baseUrl) &&
      typeof parsed.at === "number" &&
      Array.isArray(parsed.status?.models)
      ? { at: parsed.at, status: parsed.status as EngineStatus }
      : null;
  } catch {
    return null;
  }
}
