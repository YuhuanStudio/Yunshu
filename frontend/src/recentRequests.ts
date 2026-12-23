import { pushLive, pushedPayload, subscribePush } from "./push.ts";
import { connectionScope, useScopedState } from "./scoped-state.ts";
import { useEffect, useRef, useState } from "react";
import { has, t, tr } from "./i18n/index.ts";
import { ApiError, type Connection } from "./api.ts";
import type { Offsets, Outcome, Row } from "./RequestTrace";
import { createSingleFlight, withTimeout } from "./single-flight.ts";
import { parseEnergy, parseLatency } from "./latency-api.ts";
import { requestUnits } from "./model-activity.ts";

/** One entry of `GET /v1/yunshu/requests/recent` (numbers and enums only, never prompt text). */
export type RecentEntry = {
  request_id: string;
  seq?: number;
  t?: number;
  model?: string | null;
  path?: string | null;
  status?: number | string | null;
  finish_reason?: string | null;
  stream?: boolean | null;
  t0_wall?: number | null;
  offsets_ms?: Offsets | null;
  queue_wait_ms?: number | null;
  /** Recorded by the console process: the total duration, kept when the stage offsets are not. */
  total_ms?: number | null;
  ttft_ms?: number | null;
  prompt_tokens?: number | null;
  cached_tokens?: number | null;
  completion_tokens?: number | null;
  prefill_tps?: number | null;
  decode_tps?: number | null;
  cache?: Row["cache"];
  reasons?: Row["reasons"];
  turn_stages_ms?: Row["turn_stages_ms"];
  itl_ms?: Row["itl_ms"];
  speculative?: Row["speculative"];
  cancelled?: boolean;
  class?: string | null;
  /** True (1 from the console log) for the engine's internal probes. */
  internal?: boolean | number | null;
  latency?: unknown;
  energy?: unknown;
  /** Non-text requests: the family and what it measured (see model-activity.ts UNIT_KEYS). */
  modality?: string | null;
  duration_s?: number | null;
  items?: number | null;
  chars?: number | null;
  audio_s?: number | null;
  steps?: number | null;
  images?: number | null;
  docs?: number | null;
  pages?: number | null;
};

/** The finish reason as words ("length limit"), from the OpenAI and Anthropic vocabularies and the engine's own. */
export function finishLabel(reason: string): string {
  const key = reason.toLowerCase().replace(/[^a-z_]/g, "_");
  // i18n-keys: requests.finish.
  return has(`requests.finish.${key}`) ? tr(`requests.finish.${key}`) : reason;
}

export const outcomeLabel = (o: Outcome): string =>
  o === "completed"
    ? t("requests.outcome.completed")
    : o === "cancelled"
      ? t("requests.outcome.cancelled")
      : t("requests.outcome.error");

/** `status` is the HTTP status the server answered with; a cancel or an error never counts as completed. */
export function outcomeOf(
  e: Pick<RecentEntry, "status" | "cancelled">,
): Outcome {
  if (e.cancelled) return "cancelled";
  const code = typeof e.status === "string" ? Number(e.status) : e.status;
  if (typeof e.status === "string" && !Number.isFinite(code)) {
    const word = e.status.toLowerCase();
    if (word.startsWith("cancel")) return "cancelled";
    return word === "completed" || word === "ok" ? "completed" : "error";
  }
  return code != null && code >= 400 ? "error" : "completed";
}

export function recentToRow(e: RecentEntry): Row {
  return {
    id: e.request_id,
    phase: "complete",
    model: e.model ?? undefined,
    class: e.class ?? undefined,
    ...(e.internal ? { internal: true } : {}),
    ...requestUnits(e),
    prompt_tokens: e.prompt_tokens ?? undefined,
    cached_tokens: e.cached_tokens ?? undefined,
    completion_tokens: e.completion_tokens ?? undefined,
    ttft_ms: e.ttft_ms,
    decode_tps: e.decode_tps,
    prefill_tps: e.prefill_tps,
    speculative: e.speculative,
    t: e.t,
    path: e.path ?? undefined,
    outcome: outcomeOf(e),
    status_code: typeof e.status === "number" ? e.status : null,
    finish_reason: e.finish_reason,
    offsets_ms: e.offsets_ms,
    cache: e.cache,
    reasons: e.reasons,
    turn_stages_ms: e.turn_stages_ms,
    itl_ms: e.itl_ms,
    queue_wait_ms: e.queue_wait_ms,
    stream: e.stream,
    t0_wall: e.t0_wall,
    latency: "latency" in e ? parseLatency(e.latency) : undefined,
    energy: "energy" in e ? parseEnergy(e.energy) : undefined,
    source: "ring",
  };
}

/** A row read back from the console process's recorded log: metadata only, older than the ring may reach. */
export const historyToRow = (e: RecentEntry): Row => {
  const row = recentToRow(e);
  return {
    ...row,
    // The log keeps only the total of the stages: it still fills the Total column.
    offsets_ms:
      row.offsets_ms ??
      (typeof e.total_ms === "number" ? { done: e.total_ms } : row.offsets_ms),
    source: "history",
  };
};

export type Recent = {
  /** null until the first answer; false when the endpoint is missing (older server). */
  supported: boolean | null;
  rows: Row[];
  capacity: number;
  missed: number;
  /** Rows were missed that this key cannot count (see `missedBetween`). */
  missedUncounted?: boolean;
  error: string | null;
};

export type RecentPage = {
  data?: RecentEntry[];
  capacity?: number;
  missed?: number | null;
  boot_id?: string;
  latest_seq?: number;
};

/**
 * Rows the ring dropped between two reads; null when some were dropped but this key cannot be told how many (a
 * restricted view holds only its own rows, so a gap in the sequence numbers says nothing).
 */
export function missedBetween(
  previous: RecentPage | null,
  current: RecentPage,
): number | null {
  if (
    !previous ||
    !previous.boot_id ||
    previous.boot_id !== current.boot_id ||
    typeof previous.latest_seq !== "number" ||
    !current.capacity
  )
    return 0;
  if (current.missed === null)
    return (current.latest_seq ?? 0) - previous.latest_seq > current.capacity
      ? null
      : 0;
  if ((current.data?.length ?? 0) < current.capacity) return 0;
  const seqs = (current.data ?? [])
    .map((row) => row.seq)
    .filter((n): n is number => typeof n === "number");
  return seqs.length
    ? Math.max(0, Math.min(...seqs) - previous.latest_seq - 1)
    : 0;
}

const POLL_MS = 5000;
/** One answer may take this long; a wedged engine must not leave the poller waiting for ever. */
export const FETCH_TIMEOUT_MS = 10_000;

/** `requestJson` rejects query strings, so this one GET builds its own URL (same base, same bearer). */
export async function getRecent(
  connection: Connection,
  signal: AbortSignal,
  timeoutMs = FETCH_TIMEOUT_MS,
) {
  const pushed = pushedPayload(connection, "/yunshu/requests/recent");
  if (pushed) return pushed.data as RecentPage;
  const url = new URL(connection.baseUrl.trim());
  const path = url.pathname.replace(/\/+$/, "");
  url.pathname = `${path.endsWith("/v1") ? path : `${path}/v1`}/yunshu/requests/recent`;
  url.search = "?limit=512";
  url.hash = "";
  const headers = new Headers({ Accept: "application/json" });
  if (connection.token.trim())
    headers.set("Authorization", `Bearer ${connection.token.trim()}`);
  const response = await fetch(url, {
    headers,
    signal: withTimeout(signal, timeoutMs),
  });
  if (!response.ok)
    throw new ApiError(`HTTP ${response.status}`, response.status);
  return (await response.json()) as RecentPage;
}

function shared<T>(initial: T) {
  let value = initial;
  const listeners = new Set<() => void>();
  return {
    get: () => value,
    set(next: T) {
      if (next === value) return;
      value = next;
      for (const listener of listeners) listener();
    },
    subscribe(listener: () => void) {
      listeners.add(listener);
      return () => {
        listeners.delete(listener);
      };
    },
  };
}

/** The console process says its recorded history is only part of what the engine served. */
export const historyLimited = shared(false);
/** Finished requests the console's recorder says it never read, since it started. */
export const historyMissed = shared(0);

/** Pages of `GET /v1/yunshu/requests/history` (the console process's recorded log), newest first. */
async function getHistory(
  connection: Connection,
  signal: AbortSignal,
  pages = 2,
): Promise<RecentEntry[]> {
  const out: RecentEntry[] = [];
  let before: string | null = null;
  for (let i = 0; i < pages; i++) {
    const url = new URL(connection.baseUrl.trim());
    const path = url.pathname.replace(/\/+$/, "");
    url.pathname = `${path.endsWith("/v1") ? path : `${path}/v1`}/yunshu/requests/history`;
    url.search = `?limit=512${before ? `&before=${encodeURIComponent(before)}` : ""}`;
    url.hash = "";
    const headers = new Headers({ Accept: "application/json" });
    if (connection.token.trim())
      headers.set("Authorization", `Bearer ${connection.token.trim()}`);
    const response = await fetch(url, {
      headers,
      signal: withTimeout(signal, FETCH_TIMEOUT_MS),
    });
    if (!response.ok)
      throw new ApiError(`HTTP ${response.status}`, response.status);
    const body = (await response.json()) as {
      data?: RecentEntry[];
      next_cursor?: string | null;
      limited?: boolean;
      missed?: number;
    };
    historyLimited.set(body.limited === true);
    historyMissed.set(body.missed ?? 0);
    if (Array.isArray(body.data)) out.push(...body.data);
    before = body.next_cursor ?? null;
    if (!before) break;
  }
  return out;
}

/**
 * The recorded history is a snapshot; it is read again when the engine may have restarted since:
 * the last poll failed (the engine was away), or the ring holds fewer rows than before (it was emptied).
 */
export const historyStale = (
  previous: { failed: boolean; ringRows: number } | null,
  ringRows: number,
) => previous !== null && (previous.failed || ringRows < previous.ringRows);

/**
 * When the recorded history must be read again. A poll that failed before the first history load
 * finished says nothing new (that load is still on its way and covers it), so only an outage that
 * began after a snapshot, a ring that shrank, or a load that itself failed asks for another one.
 */
export function createHistoryTracker() {
  let last: { failed: boolean; ringRows: number } | null = null;
  let load: "inflight" | "done" | "failed" = "inflight";
  return {
    /** A history load was started (the first one, or a re-read). */
    started() {
      load = "inflight";
    },
    /** The load finished: the snapshot covers any outage so far. */
    loaded() {
      load = "done";
      if (last) last = { ...last, failed: false };
    },
    loadFailed() {
      load = "failed";
    },
    pollFailed() {
      last = {
        failed: load === "done" ? true : (last?.failed ?? false),
        ringRows: last?.ringRows ?? 0,
      };
    },
    /** A poll answered: true when the history should be read again. */
    pollOk(ringRows: number): boolean {
      const stale = load === "failed" || historyStale(last, ringRows);
      last = { failed: false, ringRows };
      return stale;
    },
  };
}

/**
 * Finished requests from the server ring. Refetches every 5 s while the tab is visible and
 * whenever `signal` (the latest finished id seen in status) changes. A 404 means an older
 * server without the endpoint: report `supported: false` and stop asking.
 */
export function useRecentRequests(
  connection: Connection,
  signal: string | null | undefined,
  /** The answers come through the console process, which keeps the recorded request log. */
  recorded = false,
): Recent {
  const [state, setState] = useScopedState<Recent>(
    connectionScope(connection),
    {
      supported: null,
      rows: [],
      capacity: 512,
      missed: 0,
      error: null,
    },
  );
  const missing = useRef(false);
  const kick = useRef<(() => void) | null>(null);
  const historyRef = useRef<Row[]>([]);
  useEffect(() => {
    missing.current = false;
    const controller = new AbortController();
    let timer: ReturnType<typeof setTimeout> | undefined;
    const staleness = createHistoryTracker();
    let previous: RecentPage | null = null;
    let missed = 0,
      uncounted = false;
    const loadHistory = () => {
      staleness.started();
      return (
        recorded
          ? getHistory(connection, controller.signal)
          : Promise.resolve([])
      ).then(
        (entries) => {
          if (controller.signal.aborted) return;
          historyRef.current = entries
            .filter((e) => e?.request_id)
            .map(historyToRow);
          staleness.loaded();
          // `kick` re-reads the ring; with the engine away it fails and the recorded rows stand in.
          kick.current?.();
        },
        () => staleness.loadFailed(),
      );
    };
    const schedule = () => {
      if (timer) clearTimeout(timer);
      if (!controller.signal.aborted && !missing.current)
        timer = setTimeout(() => void load(), POLL_MS);
    };
    // A kick while a fetch is in flight queues one more fetch instead of being dropped.
    const fetchOnce = createSingleFlight(async () => {
      try {
        const body = await getRecent(connection, controller.signal);
        if (controller.signal.aborted) return;
        const gap = missedBetween(previous, body);
        if (gap === null) uncounted = true;
        else missed += gap;
        previous = body;
        const data = Array.isArray(body.data) ? body.data : [];
        const ring = data.filter((e) => e?.request_id).map(recentToRow);
        const ids = new Set(ring.map((r) => r.id));
        // after an engine restart the console process has recorded what the old ring held
        const stale = staleness.pollOk(ring.length);
        if (recorded && stale) void loadHistory();
        setState({
          supported: true,
          // the recorded log fills in what finished before the ring (or before this page opened)
          rows: [...ring, ...historyRef.current.filter((r) => !ids.has(r.id))],
          capacity: body.capacity ?? 512,
          missed,
          missedUncounted: uncounted,
          error: null,
        });
      } catch (e) {
        if (controller.signal.aborted) return;
        staleness.pollFailed();
        if (e instanceof ApiError && (e.status === 404 || e.status === 405)) {
          missing.current = true;
          setState((s) => ({ ...s, supported: false, rows: [], error: null }));
          return;
        }
        setState((s) => ({
          ...s,
          // The engine is away but the console's own record is not: the list stays what it was
          // (or, on a page opened during the outage, what the console recorded).
          ...(s.rows.length === 0 && historyRef.current.length > 0
            ? { supported: true, rows: [...historyRef.current] }
            : {}),
          error:
            e instanceof Error ? e.message : t("requests.recent.loadFailed"),
        }));
      }
    });
    // `wanted`: a kick or a push wake-up; the timer alone idles while the change feed is live.
    const load = async (wanted = false) => {
      if (missing.current || controller.signal.aborted) return;
      if (
        document.visibilityState === "hidden" ||
        (!wanted && pushLive(connection, "requests"))
      ) {
        schedule();
        return;
      }
      await fetchOnce();
      schedule();
    };
    kick.current = () => {
      if (timer) clearTimeout(timer);
      void load(true);
    };
    // At the start of a connection: what the console process recorded while nobody was looking.
    void loadHistory();
    void load();
    const off = subscribePush(connection, "requests", () => {
      if (timer) clearTimeout(timer);
      void load(true);
    });
    return () => {
      off();
      controller.abort();
      if (timer) clearTimeout(timer);
    };
  }, [connection.baseUrl, connection.token, recorded]);
  useEffect(() => {
    if (signal) kick.current?.();
  }, [signal]);
  return state;
}
