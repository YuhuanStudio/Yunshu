import { useAdminKeyEpoch } from "./admin-key-hook.ts";
import { isCalm } from "./outage-view.ts";
import { pushLive, subscribePush } from "./push.ts";
import { connectionScope, useScopedState } from "./scoped-state.ts";
import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import { toast } from "@yuhuanowo/yunui";
import { ApiError, requestJson, type Connection } from "./api.ts";
import { factsFromRows, healthVerdict, type Verdict } from "./health.ts";
import {
  useMemoryLedger,
  type LedgerState,
  type MemoryLedgerData,
} from "./memory-api.ts";
import {
  NOTIF_HREF,
  STORAGE_KEY,
  TOAST_TONES,
  addEvents,
  initialTracker,
  loadNotifications,
  groupKey,
  markAllRead,
  markGroupRead,
  removeGroup,
  observe,
  unreadCount,
  type DownloadFact,
  type NotifRecord,
} from "./notifications.ts";
import { describeNotification } from "./notification-text.ts";
import { t } from "./i18n/index.ts";
import { useRecentRequests, type Recent } from "./recentRequests.ts";
import type { Engine } from "./ui.tsx";

/**
 * What the shell derives from polling and shares with every page: the host
 * memory ledger, the health verdict and the notification list. One poller
 * each, here, so the status band, the overview and the bell cannot disagree.
 * Pages read the same ledger and finished-request polls from here instead of polling again.
 */
export interface Signals {
  ledger: MemoryLedgerData | null;
  /** The ledger poll itself (data, unsupported, error), shared with the pages that show it. */
  ledgerState: LedgerState;
  /** The connection's server address. */
  address: string;
  /** Finished requests (ring plus the console's recorded history), shared with Overview and Requests. */
  recent: Recent;
  verdict: Verdict;
  notifications: readonly NotifRecord[];
  unread: number;
  markRead: () => void;
  /** Marks one group (a kind about one subject) read. */
  markGroup: (key: string) => void;
  dismissGroup: (key: string) => void;
  clearAll: () => void;
}

const quiet: Signals = {
  ledger: null,
  ledgerState: { data: null, unsupported: false, error: "" },
  address: "",
  recent: { supported: null, rows: [], capacity: 512, missed: 0, error: null },
  verdict: { level: "ok", reasons: [] },
  notifications: [],
  unread: 0,
  markRead: () => undefined,
  markGroup: () => undefined,
  dismissGroup: () => undefined,
  clearAll: () => undefined,
};
const SignalsContext = createContext<Signals>(quiet);
export const SignalsProvider = SignalsContext.Provider;
export const useSignals = () => useContext(SignalsContext);

const DOWNLOAD_POLL_ACTIVE_MS = 4_000;
const DOWNLOAD_POLL_IDLE_MS = 20_000;

/** Download jobs, light enough to poll: id, repo, state. null when the engine has no route. */
function useDownloadFacts(
  connection: Connection,
  enabled: boolean,
): readonly DownloadFact[] | null {
  const [facts, setFacts] = useScopedState<readonly DownloadFact[] | null>(
    connectionScope(connection),
    null,
  );
  const keyEpoch = useAdminKeyEpoch();
  useEffect(() => {
    if (!enabled) return;
    const controller = new AbortController();
    let timer: ReturnType<typeof setTimeout> | undefined;
    const tick = async (fromPush = false) => {
      let next = DOWNLOAD_POLL_IDLE_MS;
      if (
        document.visibilityState === "visible" &&
        (fromPush || !pushLive(connection, "downloads"))
      ) {
        try {
          const body = await requestJson<{ downloads?: unknown }>(
            connection,
            "/yunshu/downloads",
            { signal: controller.signal },
          );
          if (controller.signal.aborted) return;
          const rows = Array.isArray(body.downloads) ? body.downloads : [];
          const list = rows.flatMap((r: Record<string, unknown>) =>
            typeof r?.id === "string" && typeof r.state === "string"
              ? [
                  {
                    id: r.id,
                    repo: typeof r.repo === "string" ? r.repo : r.id,
                    state: r.state,
                    error: typeof r.error === "string" ? r.error : null,
                  },
                ]
              : [],
          );
          setFacts(list);
          if (list.some((d) => d.state === "queued" || d.state === "running"))
            next = DOWNLOAD_POLL_ACTIVE_MS;
        } catch (e) {
          if (controller.signal.aborted) return;
          // An older engine has no download route: stop asking.
          if (e instanceof ApiError && (e.status === 404 || e.status === 405)) {
            setFacts(null);
            return;
          }
          if (e instanceof ApiError && (e.status === 401 || e.status === 403))
            return;
        }
      }
      timer = setTimeout(() => void tick(), next);
    };
    void tick();
    const off = subscribePush(connection, "downloads", () => {
      if (timer) clearTimeout(timer);
      void tick(true);
    });
    return () => {
      off();
      controller.abort();
      if (timer) clearTimeout(timer);
    };
  }, [connection.baseUrl, connection.token, enabled, keyEpoch]);
  return facts;
}

/** The session's notifications live per service address (never per token: the token is not stored). */
const storageKey = (c: Connection) => `${STORAGE_KEY}:${c.baseUrl}`;
function readStored(c: Connection): NotifRecord[] {
  try {
    return loadNotifications(sessionStorage.getItem(storageKey(c)));
  } catch {
    return [];
  }
}

/** Growth of a rising-and-falling reading over the last `windowMs`: latest minus the lowest seen in it. */
function useGrowth(value: number | null | undefined, windowMs = 5 * 60_000) {
  const seen = useRef<{ t: number; v: number }[]>([]);
  if (typeof value === "number" && Number.isFinite(value)) {
    const now = Date.now();
    const last = seen.current.at(-1);
    if (!last || last.v !== value || now - last.t > 5000)
      seen.current.push({ t: now, v: value });
    seen.current = seen.current.filter((p) => p.t >= now - windowMs);
  }
  if (!seen.current.length || typeof value !== "number") return null;
  return Math.max(0, value - Math.min(...seen.current.map((p) => p.v)));
}

export function useShellSignals(
  engine: Engine,
  connection: Connection,
): Signals {
  const online = engine.phase === "online";
  // A routine restart / engine switch (--engine auto) is neither a health fault nor a notification.
  const calm = isCalm(engine.outage.kind);
  const healthPhase = calm ? "connecting" : engine.phase;
  const ledgerState = useMemoryLedger(connection, online, 5000);
  const ledger = ledgerState.data;
  const recent = useRecentRequests(
    connection,
    engine.status?.last?.request_id,
    // The answers come through the console process, which keeps the recorded log; a page opened
    // while the engine is away has no status yet, but the console still answers its record.
    engine.status?.console_process === true ||
      (engine.status == null &&
        engine.failures > 0 &&
        engine.phase !== "unauthorized"),
  );
  const downloads = useDownloadFacts(connection, online);
  const swapGrowth = useGrowth(ledger?.host.swap_used_gb);
  const facts = useMemo(() => factsFromRows(recent.rows), [recent.rows]);
  const verdict = useMemo(
    () =>
      healthVerdict({
        phase: healthPhase,
        status: engine.status,
        ledger: ledger
          ? {
              pressureLevel: ledger.host.pressure_level,
              swapUsedGb: ledger.host.swap_used_gb,
              swapGrowthGb: swapGrowth,
            }
          : null,
        finished: facts,
        now: Date.now(),
      }),
    [healthPhase, engine.status, ledger, facts, swapGrowth],
  );

  // The list belongs to one connection identity: switching address or token shows that
  // service's own history (empty for a token change, restored for a known address) and the
  // change tracker starts from a fresh baseline, so service B never announces service A's events.
  const scope = connectionScope(connection);
  const [held, setHeld] = useState<{
    scope: string;
    address: string;
    list: NotifRecord[];
  }>(() => ({
    scope,
    address: connection.baseUrl,
    list: readStored(connection),
  }));
  // Advance even when the new service has no events, so a quiet B does not leave A as the
  // holder (returning to A would then look like a token change). A token change on the same
  // address starts empty; a known address restores its own history.
  // (ported from consolereview e2ad881e, Codex)
  if (held.scope !== scope) {
    setHeld({
      scope,
      address: connection.baseUrl,
      list: held.address === connection.baseUrl ? [] : readStored(connection),
    });
  }
  const notifications = held.scope === scope ? held.list : [];
  const setNotifications = useCallback(
    (update: (list: NotifRecord[]) => NotifRecord[]) =>
      setHeld((h) => (h.scope === scope ? { ...h, list: update(h.list) } : h)),
    [scope],
  );
  const tracker = useRef(initialTracker());
  const trackerScope = useRef(scope);
  useEffect(() => {
    // A different service is a fresh baseline, not a restart or a recovery
    // (reset after the approach of consolereview 89403c99).
    if (trackerScope.current !== scope) {
      tracker.current = initialTracker();
      trackerScope.current = scope;
    }
    if (engine.phase === "connecting" || calm) return;
    const { state, events } = observe(tracker.current, {
      at: Date.now(),
      phase: engine.phase,
      status: engine.status,
      finished: facts,
      downloads,
    });
    tracker.current = state;
    if (!events.length) return;
    setNotifications((list) => addEvents(list, events));
    for (const e of events) {
      if (!TOAST_TONES.includes(e.tone)) continue;
      // the connection state has one place, the alert capsule: a toast would say it twice (and cover it on a phone)
      if (e.kind === "engine.offline") continue;
      const { title, body } = describeNotification(e);
      // One toast per group: a repeat replaces it instead of stacking, and it leads to what to look at.
      (e.tone === "error" ? toast.error : toast.warning)(title, body, {
        id: groupKey(e),
        action: {
          label: t("shell.notif.view"),
          onClick: () => {
            location.hash = NOTIF_HREF[e.kind].slice(1);
          },
        },
      });
    }
  }, [scope, engine.phase, calm, engine.status, facts, downloads]);
  // An outage that turns out to be routine (a pause, a restart) is already one calm banner: the "engine unreachable"
  // bell entry raised by the first failed poll, before the outage was classified, are withdrawn.
  useEffect(() => {
    if (!calm) return;
    setNotifications((list) => {
      const next = list.filter(
        (n) => !(n.kind === "engine.offline" && Date.now() - n.at < 20_000),
      );
      return next.length === list.length ? list : next;
    });
  }, [calm]);
  useEffect(() => {
    try {
      sessionStorage.setItem(
        storageKey(connection),
        JSON.stringify(notifications),
      );
    } catch {
      /* storage may be unavailable */
    }
  }, [notifications, connection.baseUrl]);

  const markRead = useCallback(
    () => setNotifications((list) => markAllRead(list)),
    [setNotifications],
  );
  const markGroup = useCallback(
    (key: string) => setNotifications((list) => markGroupRead(list, key)),
    [setNotifications],
  );
  const dismissGroup = useCallback(
    (key: string) => setNotifications((list) => removeGroup(list, key)),
    [setNotifications],
  );
  const clearAll = useCallback(
    () => setNotifications(() => []),
    [setNotifications],
  );
  return useMemo(
    () => ({
      ledger,
      ledgerState,
      address: connection.baseUrl,
      recent,
      verdict,
      notifications,
      unread: unreadCount(notifications),
      markRead,
      markGroup,
      dismissGroup,
      clearAll,
    }),
    [
      ledger,
      ledgerState,
      connection.baseUrl,
      recent,
      verdict,
      notifications,
      markRead,
      markGroup,
      dismissGroup,
      clearAll,
    ],
  );
}
