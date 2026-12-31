import { hasRestarted } from "./notifications.ts";
import { useAdminKeyEpoch } from "./admin-key-hook.ts";
import {
  identityFromStatus,
  identityOf,
  updateModelDirectory,
} from "./model-directory";
import { activity, type ActivityPhase } from "./engineView";
import { joinOrQueue } from "./single-flight.ts";
import {
  emaStep,
  initialStablePhase,
  nextStablePhase,
  type StablePhaseState,
} from "./phase-stability";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  ApiError,
  fetchStatus,
  type Connection,
  type EngineStatus,
} from "./api";
import type { ObservedRequest } from "./analytics";
import {
  fetchConsoleState,
  fetchMetricsHistory,
  fetchServerHistory,
  type RestartMark,
} from "./history-api";
import { retryDelayMs } from "./backoff";
import { lastKnownStatus, rememberStatus } from "./last-known";
import { pushEnabled, pushLive, subscribePush } from "./push";
import { useOutage, type OutageView } from "./outage";
import {
  gapPoint,
  mergeBackfill,
  mergeSeries,
  pointFromStatus,
  type SeriesPoint,
} from "./series";

export type EngineConnectionPhase =
  "connecting" | "online" | "offline" | "unauthorized";
export interface EngineHistoryPoint {
  at: number;
  status: EngineStatus;
}

export interface UseEngineResult {
  newConsoleBuild: boolean;
  staleConsoleBuild: boolean;
  status: EngineStatus | null;
  phase: EngineConnectionPhase;
  error: string | null;
  /** HTTP status of the failed poll, or null when the engine was unreachable. */
  errorStatus: number | null;
  updatedAt: number | null;
  history: readonly EngineHistoryPoint[];
  /** Slim chart samples: the engine's own history first, then live polls. */
  series: readonly SeriesPoint[];
  /** Finished requests seen since the page opened, oldest first, no repeats. */
  finished: readonly ObservedRequest[];
  /** Epoch ms of the oldest engine-side history row, or null when there is none. */
  historyFrom: number | null;
  /** Engine restarts and switches the console recorded (plus the ones seen live), oldest first. */
  restarts: readonly RestartMark[];
  /** One or two polls failed in a row: the page shows the last good numbers and says so. */
  retrying: boolean;
  /** Epoch ms of the first failed poll of the current outage, or null while the engine answers. */
  offlineSince: number | null;
  /** Epoch ms of the next scheduled attempt while the engine is unreachable (null otherwise). */
  nextRetryAt: number | null;
  /** Consecutive failed polls in the current outage. */
  failures: number;
  /** What an unreachable engine means: a calm restart / switch, or (sustained) a real outage. */
  outage: OutageView;
  /** The phase to show: forward moves at once, steps back (a brief prefill, a gap) must hold. */
  livePhase: ActivityPhase;
  /** Live decode tok/s smoothed over about a second; null when nothing is decoding. */
  liveDecodeTps: number | null;
  refresh: () => Promise<void>;
  polling: boolean;
  setPolling: (enabled: boolean) => void;
}

/** Idle: a calm poll. */
const POLL_INTERVAL_MS = 3_000;
/**
 * While a request runs (and for a moment after), the status is read at about 4 Hz so tok/s, phase and
 * prefill progress move smoothly. The engine builds /v1/yunshu/status from live counters on every call, so
 * there is no 1 Hz sampling step in the way; it is simply asked more often, and only while it is busy.
 */
export const BUSY_POLL_INTERVAL_MS = 250;
const BUSY_LINGER_MS = 2_000;
const ALERTS_MAX_AGE_MS = 3_000;
/** The recorder is read once per status only while polling (push off): the previous behaviour. */
const alertsMaxAgeMs = () => (pushEnabled() ? ALERTS_MAX_AGE_MS : 0);
/** The history and chart series keep their old density however often the status is read. */
const SAMPLE_EVERY_MS = 2_500;
/** Offline is shown only after this many consecutive failed polls. */
const OFFLINE_AFTER_FAILURES = 3;
const MAX_HISTORY_POINTS = 1_200;
const MAX_SERIES_POINTS = 2_400;
const MAX_FINISHED = 1_000;

interface EngineViewState {
  connectionKey: symbol;
  status: EngineStatus | null;
  phase: EngineConnectionPhase;
  error: string | null;
  /** HTTP status of the failed poll, or null when the engine was unreachable. */
  errorStatus: number | null;
  updatedAt: number | null;
  history: EngineHistoryPoint[];
  series: SeriesPoint[];
  finished: ObservedRequest[];
  historyFrom: number | null;
  restarts: RestartMark[];
  /** A poll failed but fewer than OFFLINE_AFTER_FAILURES in a row: the numbers are the last good ones. */
  retrying: boolean;
  offlineSince: number | null;
  failures: number;
}

/** Restart marks from two sources (live and recorded), oldest first, one per 30 s. */
export function mergeRestarts(
  a: readonly RestartMark[],
  b: readonly RestartMark[],
): RestartMark[] {
  const out: RestartMark[] = [];
  for (const m of [...a, ...b].sort((x, y) => x.at - y.at))
    if (!out.length || m.at - out[out.length - 1].at > 30_000) out.push(m);
  return out;
}

/** The series with an outage marker at its end, unless it already ends in one. */
function withGap(series: SeriesPoint[], at: number): SeriesPoint[] {
  const last = series[series.length - 1];
  return !last || last.gap ? series : [...series, gapPoint(at)];
}

function initialState(connectionKey: symbol): EngineViewState {
  return {
    connectionKey,
    status: null,
    phase: "connecting",
    error: null,
    errorStatus: null,
    updatedAt: null,
    history: [],
    series: [],
    finished: [],
    historyFrom: null,
    restarts: [],
    retrying: false,
    offlineSince: null,
    failures: 0,
  };
}

/**
 * Read-only engine status and bounded history. Operations such as load, warmup,
 * and cancellation remain explicit host actions through `api.ts`.
 */
export function useEngine(connection: Connection): UseEngineResult {
  // Use an opaque identity so bearer credentials aren't copied into state.
  const connectionKey = useMemo(
    () => Symbol("engine-connection"),
    [connection.baseUrl, connection.token],
  );
  const apiConnection = useMemo<Connection>(
    () => ({ baseUrl: connection.baseUrl, token: connection.token }),
    [connectionKey],
  );
  const connectionKeyRef = useRef(connectionKey);
  connectionKeyRef.current = connectionKey;

  const [state, setState] = useState<EngineViewState>(() =>
    initialState(connectionKey),
  );
  const stateForConnection =
    state.connectionKey === connectionKey ? state : initialState(connectionKey);
  const [polling, setPolling] = useState(true);
  const generationRef = useRef(0);
  const failuresRef = useRef(0);
  /** Start of the current outage (first failed poll); null while the engine answers. */
  const failStartRef = useRef<number | null>(null);
  /** The newest live sample the console holds, for the reconnect backfill. */
  const lastLiveRef = useRef(0);
  /** The engine's answers came through the console process (it can say when the engine went away). */
  const consoleSeenRef = useRef(false);
  const [newConsoleBuild, setNewConsoleBuild] = useState(false);
  const [staleConsoleBuild, setStaleConsoleBuild] = useState(false);
  const [nextRetryAt, setNextRetryAt] = useState<number | null>(null);
  /** The connection whose engine-side history was already requested. */
  const historyAskedRef = useRef<symbol | null>(null);
  const activeControllerRef = useRef<AbortController | null>(null);
  const stableRef = useRef<StablePhaseState>(initialStablePhase("idle"));
  const emaRef = useRef<{ v: number | null; at: number }>({ v: null, at: 0 });
  const lastBusyRef = useRef(0);
  const alertsRef = useRef<{
    at: number;
    value: Awaited<ReturnType<typeof fetchConsoleState>>;
  } | null>(null);
  const lastSampleRef = useRef(0);
  const memEmaRef = useRef<{ v: number | null; at: number }>({
    v: null,
    at: 0,
  });
  const [live, setLive] = useState<{
    phase: ActivityPhase;
    tps: number | null;
    /** Metal active memory as last sampled. */
    mem: number | null;
  }>({ phase: "idle", tps: null, mem: null });
  const inFlightRef = useRef<{
    connectionKey: symbol;
    promise: Promise<void>;
  } | null>(null);
  /** The one forced refresh waiting for the poll in flight; forced callers arriving meanwhile share it. */
  const queuedForcedRef = useRef<Promise<void> | null>(null);
  const refreshRef = useRef<(force?: boolean) => Promise<void>>(() =>
    Promise.resolve(),
  );

  useEffect(() => {
    const generation = ++generationRef.current;
    activeControllerRef.current?.abort();
    activeControllerRef.current = null;
    inFlightRef.current = null;
    queuedForcedRef.current = null;
    // Failures counted against the previous service say nothing about this one.
    failuresRef.current = 0;
    failStartRef.current = null;
    lastLiveRef.current = 0;
    alertsRef.current = null;
    setNextRetryAt(null);
    // Smoothing carries nothing over from another service.
    stableRef.current = initialStablePhase("idle");
    emaRef.current = { v: null, at: 0 };
    memEmaRef.current = { v: null, at: 0 };
    lastBusyRef.current = 0;
    setLive({ phase: "idle", tps: null, mem: null });
    setState(initialState(connectionKey));
    setPolling(true);
    return () => {
      if (generationRef.current === generation) generationRef.current += 1;
      activeControllerRef.current?.abort();
      activeControllerRef.current = null;
      inFlightRef.current = null;
    };
  }, [connectionKey]);

  const refresh = useCallback(
    (force = false): Promise<void> => {
      const existing = inFlightRef.current;
      if (existing?.connectionKey === connectionKey)
        return joinOrQueue(
          existing.promise,
          force,
          // The queued run starts later: it must be the latest refresh, and only for this connection
          // (an old closure would abort the new connection's request and register under the old key).
          () =>
            connectionKeyRef.current === connectionKey
              ? refreshRef.current(force)
              : Promise.resolve(),
          queuedForcedRef,
        );

      const generation = generationRef.current;
      const controller = new AbortController();
      activeControllerRef.current?.abort();
      activeControllerRef.current = controller;

      let promise: Promise<void> = Promise.resolve();
      promise = (async () => {
        try {
          const status = await fetchStatus(apiConnection, {
            signal: controller.signal,
          });
          if (
            controller.signal.aborted ||
            generation !== generationRef.current ||
            connectionKey !== connectionKeyRef.current
          )
            return;
          updateModelDirectory(status.models.map(identityFromStatus));
          if (status.console_process) {
            // The recorder's alerts change on the scale of seconds, not at the 4 Hz the status moves.
            const cached = alertsRef.current;
            const recorder =
              !force && cached && Date.now() - cached.at < alertsMaxAgeMs()
                ? cached.value
                : await fetchConsoleState(apiConnection, controller.signal);
            if (recorder) setStaleConsoleBuild(recorder.buildStale);
            if (recorder?.buildId) {
              const pageBuild = document.querySelector<HTMLMetaElement>(
                'meta[name="yunshu-build"]',
              )?.content;
              if (pageBuild && pageBuild !== recorder.buildId)
                setNewConsoleBuild(true);
            }
            if (recorder)
              alertsRef.current = { at: Date.now(), value: recorder };
            if (
              controller.signal.aborted ||
              generation !== generationRef.current ||
              connectionKey !== connectionKeyRef.current
            )
              return;
            status.deployment_alerts = recorder?.alerts ?? [];
          }
          const at = Date.now();
          if (status.console_process) consoleSeenRef.current = true;
          // The engine answers again after an outage: what happened meanwhile comes from its history.
          const recoveredFrom = failStartRef.current;
          const lastSeen = lastLiveRef.current;
          failuresRef.current = 0;
          failStartRef.current = null;
          lastLiveRef.current = at;
          setNextRetryAt(null);
          // Steady phase and smoothed speed, from the freshest sample (see phase-stability.ts).
          const raw = activity(status);
          if (raw.phase !== "idle") lastBusyRef.current = at;
          // The phase and the memory reading are facts: shown as sampled (no hold, no averaging). Only the
          // decode speed below is a rate, and it is smoothed.
          stableRef.current = nextStablePhase(
            stableRef.current,
            raw.phase,
            at,
            {
              back: 0,
              idle: 0,
            },
          );
          const prevEma = emaRef.current;
          emaRef.current = {
            v: emaStep(prevEma.v, raw.decodeNow, at - prevEma.at),
            at,
          };
          const rawMem =
            typeof status.memory.active_gb === "number"
              ? status.memory.active_gb
              : null;
          memEmaRef.current = { v: rawMem, at };
          setLive((cur) =>
            cur.phase === stableRef.current.phase &&
            cur.tps === emaRef.current.v &&
            cur.mem === memEmaRef.current.v
              ? cur
              : {
                  phase: stableRef.current.phase,
                  tps: emaRef.current.v,
                  mem: memEmaRef.current.v,
                },
          );
          // A reading the user asked for (the 更新 button) is always a sample; background polls keep the density.
          const sampleDue =
            force || at - lastSampleRef.current >= SAMPLE_EVERY_MS;
          if (sampleDue) lastSampleRef.current = at;
          rememberStatus(apiConnection.baseUrl, status, at);
          setState((current) => {
            const previous =
              current.connectionKey === connectionKey
                ? current
                : initialState(connectionKey);
            const restarted =
              previous.status !== null &&
              hasRestarted(
                previous.status.uptime_s,
                status.uptime_s,
                at - (previous.updatedAt ?? 0),
              );
            if (restarted) historyAskedRef.current = null;
            const samples = restarted ? [] : previous.history;
            // A restart keeps the chart history but marks the break, so the line
            // never runs straight through the time the engine was down.
            const series = restarted
              ? withGap(previous.series, at - 1)
              : previous.series;
            const known = restarted ? [] : previous.finished;
            const last = status.last;
            // The engine reports only its latest finished request; keep each once.
            const isNew =
              last != null &&
              !known.some((r) => r.request_id === last.request_id);
            return {
              connectionKey,
              status,
              phase: "online",
              error: null,
              errorStatus: null,
              updatedAt: at,
              // Between samples only the latest status moves; the history keeps its density.
              history: sampleDue
                ? [...samples, { at, status }].slice(-MAX_HISTORY_POINTS)
                : samples,
              series: sampleDue
                ? [...series, pointFromStatus(at, status)].slice(
                    -MAX_SERIES_POINTS,
                  )
                : series,
              finished: isNew
                ? [...known, { ...last, firstObservedAt: at }].slice(
                    -MAX_FINISHED,
                  )
                : known,
              historyFrom: restarted ? null : previous.historyFrom,
              restarts: restarted
                ? mergeRestarts(previous.restarts, [
                    { at: at, kind: "restarted" },
                  ])
                : previous.restarts,
              retrying: false,
              offlineSince: null,
              failures: 0,
            };
          });
          if (recoveredFrom != null && lastSeen > 0 && status.console_process) {
            // Reconnect: fill the stretch the console missed from the persistent history.
            void fetchMetricsHistory(apiConnection, {
              signal: controller.signal,
              since: Math.max(0, lastSeen - 5_000),
              step: 2.5,
            }).then(
              (loaded) => {
                if (!loaded || generation !== generationRef.current) return;
                setState((current) =>
                  current.connectionKey !== connectionKey
                    ? current
                    : {
                        ...current,
                        series: mergeBackfill(
                          current.series,
                          loaded.points,
                          loaded.gaps,
                        ).slice(-MAX_SERIES_POINTS),
                        restarts: mergeRestarts(
                          current.restarts,
                          loaded.restarts,
                        ),
                      },
                );
              },
              () => undefined,
            );
          }
          // Backfill the charts from the engine's own history, once per
          // connection (and again after an engine restart). A server without
          // the route just means the charts start from live polls.
          if (historyAskedRef.current !== connectionKey) {
            historyAskedRef.current = connectionKey;
            const asked = at;
            void (async () => {
              // The console process's recorded history first (it was recording while nobody was
              // looking); the in-memory ring of an engine without one is the fallback.
              const recorded = status.console_process
                ? await fetchMetricsHistory(apiConnection, {
                    signal: controller.signal,
                    since: asked - 3_600_000,
                    step: 2.5,
                  })
                : null;
              if (recorded) return recorded;
              return fetchServerHistory(apiConnection, {
                signal: controller.signal,
                // A newer engine sends exact bytes in /status and binary GB everywhere.
                binary:
                  (status.memory as { total_bytes?: unknown }).total_bytes !=
                  null,
              });
            })().then(
              (loaded) => {
                if (!loaded || generation !== generationRef.current) return;
                setState((current) =>
                  current.connectionKey !== connectionKey
                    ? current
                    : {
                        ...current,
                        series: mergeBackfill(
                          current.series.filter((p) => !p.backfilled),
                          loaded.points,
                          loaded.gaps,
                        ).slice(-MAX_SERIES_POINTS),
                        historyFrom: loaded.points[0].at,
                        restarts: mergeRestarts(
                          current.restarts,
                          loaded.restarts,
                        ),
                      },
                );
              },
              () => undefined,
            );
          }
        } catch (error) {
          if (
            controller.signal.aborted ||
            generation !== generationRef.current ||
            connectionKey !== connectionKeyRef.current
          )
            return;
          const apiError = error instanceof ApiError ? error : null;
          const refused = apiError?.status === 401 || apiError?.status === 403;
          if (refused) setPolling(false);
          failuresRef.current += 1;
          if (failStartRef.current == null) {
            failStartRef.current = Date.now();
            // The console process has watched the engine all along: it knows when it went away.
            void (
              consoleSeenRef.current
                ? fetchConsoleState(apiConnection)
                : Promise.resolve(null)
            ).then((c) => {
              if (c?.up === false && c.since != null && c.since < Date.now()) {
                failStartRef.current = Math.min(
                  failStartRef.current ?? c.since,
                  c.since,
                );
                setState((current) =>
                  current.connectionKey === connectionKey &&
                  current.phase === "offline"
                    ? { ...current, offlineSince: failStartRef.current }
                    : current,
                );
              }
            });
          }
          // A page opened while the engine is away has seen nothing yet; the console process still
          // answers its own recorded history, so the charts and lists are not left empty.
          if (
            !refused &&
            historyAskedRef.current !== connectionKey &&
            failuresRef.current >= 1
          ) {
            historyAskedRef.current = connectionKey;
            void fetchMetricsHistory(apiConnection, {
              signal: controller.signal,
              since: Date.now() - 3_600_000,
              step: 2.5,
            }).then(
              (loaded) => {
                if (!loaded || generation !== generationRef.current) return;
                setState((current) =>
                  current.connectionKey !== connectionKey
                    ? current
                    : {
                        ...current,
                        series: mergeBackfill(
                          current.series.filter((p) => !p.backfilled),
                          loaded.points,
                          loaded.gaps,
                        ).slice(-MAX_SERIES_POINTS),
                        historyFrom: loaded.points[0].at,
                        restarts: mergeRestarts(
                          current.restarts,
                          loaded.restarts,
                        ),
                      },
                );
              },
              () => {
                historyAskedRef.current = null;
              },
            );
          }
          // A restart or one slow poll must not flash the offline banner.
          if (!refused && failuresRef.current < OFFLINE_AFTER_FAILURES) {
            // Keep the last numbers, but say so: they are no longer live.
            setState((current) =>
              current.connectionKey === connectionKey
                ? { ...current, retrying: true }
                : current,
            );
            return;
          }
          // A page opened while the engine is away has seen nothing: show what this device last saw, marked old
          // (names and ids too, for the models the directory does not know yet).
          const keptStatus = refused
            ? null
            : lastKnownStatus(apiConnection.baseUrl);
          if (keptStatus)
            updateModelDirectory(
              keptStatus.status.models
                .filter((m) => !identityOf(m.id).named)
                .map(identityFromStatus),
            );
          setState((current) => {
            const previous =
              current.connectionKey === connectionKey
                ? current
                : initialState(connectionKey);
            const kept = previous.status === null ? keptStatus : null;
            return {
              ...previous,
              ...(kept ? { status: kept.status, updatedAt: kept.at } : {}),
              series: withGap(previous.series, Date.now()),
              connectionKey,
              offlineSince: failStartRef.current,
              failures: failuresRef.current,
              phase:
                apiError?.status === 401 || apiError?.status === 403
                  ? "unauthorized"
                  : "offline",
              error:
                apiError?.publicMessage ??
                "Could not reach the Yunshu service.",
              errorStatus: apiError?.status ?? null,
            };
          });
        } finally {
          if (activeControllerRef.current === controller)
            activeControllerRef.current = null;
          if (inFlightRef.current?.promise === promise)
            inFlightRef.current = null;
        }
      })();

      inFlightRef.current = { connectionKey, promise };
      return promise;
    },
    [apiConnection, connectionKey],
  );
  refreshRef.current = refresh;

  useEffect(() => {
    if (!polling) return;
    let disposed = false;
    let timer: ReturnType<typeof setTimeout> | undefined;

    const clearTimer = () => {
      if (timer !== undefined) clearTimeout(timer);
      timer = undefined;
    };
    const schedule = () => {
      clearTimer();
      if (!disposed && document.visibilityState === "visible") {
        const busy = Date.now() - lastBusyRef.current < BUSY_LINGER_MS;
        // While the engine is unreachable: exponential backoff with jitter, capped near 10 s.
        const down = failuresRef.current > 0;
        const delay = down
          ? retryDelayMs(failuresRef.current)
          : busy
            ? BUSY_POLL_INTERVAL_MS
            : POLL_INTERVAL_MS;
        setNextRetryAt(down ? Date.now() + delay : null);
        timer = setTimeout(() => {
          void poll();
        }, delay);
      }
    };
    const poll = async (fromPush = false) => {
      if (disposed || document.visibilityState !== "visible") return;
      // While the change feed is healthy it wakes this hook; the timer stays idle (no request).
      // After a failure it asks all the same: a feed that came back first would leave the page offline for good.
      if (
        fromPush ||
        failuresRef.current > 0 ||
        !pushLive(apiConnection, "status")
      )
        await refresh();
      schedule();
    };
    const offPush = subscribePush(apiConnection, "status", () => {
      if (failuresRef.current === 0) void poll(true);
    });
    const onVisibilityChange = () => {
      if (document.visibilityState === "visible") void poll();
      else clearTimer();
    };
    // Back on the network, or back in this tab: try at once instead of waiting out the backoff.
    const retryNow = () => {
      if (failuresRef.current > 0 && document.visibilityState === "visible") {
        clearTimer();
        void poll();
      }
    };

    document.addEventListener("visibilitychange", onVisibilityChange);
    addEventListener("online", retryNow);
    addEventListener("focus", retryNow);
    if (document.visibilityState === "visible") void poll();
    return () => {
      disposed = true;
      offPush();
      clearTimer();
      document.removeEventListener("visibilitychange", onVisibilityChange);
      removeEventListener("online", retryNow);
      removeEventListener("focus", retryNow);
    };
  }, [polling, refresh, apiConnection]);

  const manualRefresh = useCallback(() => refresh(true), [refresh]);
  // an admin key typed in the console: ask again with it, also after a refusal stopped the polling
  const keyEpoch = useAdminKeyEpoch();
  useEffect(() => {
    if (!keyEpoch) return;
    setPolling(true);
    void refresh(true);
  }, [keyEpoch]);
  // The status handed to the pages carries the steady phase and smoothed speed (see phase-stability.ts).
  const rawStatus = stateForConnection.status;
  const status = useMemo(
    () =>
      rawStatus
        ? {
            ...rawStatus,
            memory:
              live.mem != null
                ? { ...rawStatus.memory, active_gb: live.mem }
                : rawStatus.memory,
            console_live: { phase: live.phase, tps: live.tps },
          }
        : null,
    [rawStatus, live.phase, live.tps, live.mem],
  );
  const outage = useOutage(
    connection,
    stateForConnection.phase,
    stateForConnection.offlineSince,
    stateForConnection.updatedAt,
    rawStatus,
  );
  return {
    outage,
    newConsoleBuild,
    staleConsoleBuild,
    status,
    phase: stateForConnection.phase,
    error: stateForConnection.error,
    errorStatus: stateForConnection.errorStatus,
    updatedAt: stateForConnection.updatedAt,
    history: stateForConnection.history,
    series: stateForConnection.series,
    finished: stateForConnection.finished,
    historyFrom: stateForConnection.historyFrom,
    restarts: stateForConnection.restarts,
    livePhase: live.phase,
    liveDecodeTps: live.tps,
    retrying: stateForConnection.retrying,
    offlineSince: stateForConnection.offlineSince,
    nextRetryAt: stateForConnection.phase === "offline" ? nextRetryAt : null,
    failures: stateForConnection.failures,
    refresh: manualRefresh,
    polling,
    setPolling,
  };
}
