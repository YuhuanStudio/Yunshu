import { requestTime, shortCount } from "./i18n/format.ts";
import { copyLabels } from "./copy-labels.ts";
import { pairOf } from "./pair-text.ts";
import { lazyPart } from "./lazy-page";
import {
  prefixHit,
  prefixHitWindow,
  ttftSummary,
  ttftWindow,
} from "./request-kpi";
import { PageHead } from "./PageHead";
import { ModelInline } from "./ModelName";
import { ModelFilter, UnitRateText, UnitsText } from "./RequestParts";
import { pageOwnsEscape } from "./escape-guard.ts";
import { liveSlots } from "./live-slots";
import { FRESH_ROW, useFreshIds } from "./fresh-rows";
import { ErrorNote } from "./error-note";
import { Details } from "./Details";
import { SparkTip } from "./SparkTip";
import { ObservePanel } from "./ObservePanel";
import { useRequestArchive } from "./useRequestArchive";
import { ArchiveControls } from "./ArchiveControls";
import {
  Fragment,
  Suspense,
  useEffect,
  useMemo,
  useRef,
  useState,
  type ReactNode,
  useSyncExternalStore,
} from "react";
import { useFlip } from "./motion/flip";
import { useCoalescedRows } from "./motion/useCoalescedRows";
import {
  Button,
  Card,
  CustomSelect,
  Dialog,
  DialogContent,
  DialogDescription,
  DialogTitle,
  EmptyState,
  EmptyValue,
  HugWidth,
  Input,
  SegmentedTray,
  Sheet,
  StatusIndicator,
  Table,
  Tbody,
  Td,
  Th,
  Thead,
  Tooltip,
  TooltipContent,
  TooltipProvider,
  TooltipTrigger,
  Tr,
  CopyButton,
  ListItem,
} from "@yuhuanowo/yunui";
import {
  DashboardPage,
  GroupLabel,
  StatCard,
  StatGrid,
  TableState,
  WorkspaceLayout,
  Banner,
} from "@yuhuanowo/yunui/patterns";
import {
  Activity,
  Gauge,
  MoreHorizontal,
  PanelRight,
  Timer,
  X,
  Zap,
} from "lucide-react";
import { IDBadge, ModelEntity } from "@yuhuanowo/yunui/model";
import { Hanging, NUM_CELL, TABLE_CLASS } from "./table-parts";
import { StatusDot, type StatusShape, type StatusTone } from "./StatusDot";
import { UnknownModelIcon } from "./GlyphTile";
import { t } from "./i18n/index.ts";
import { rollingMedian, trendDelta } from "./analytics";
import {
  ArrowDown,
  ArrowUp,
  Download,
  MessageSquare,
  ScrollText,
  Search,
} from "lucide-react";
import {
  ApiError,
  cancelRequest,
  requestJson,
  setRequestClass,
  type Connection,
} from "./api";
import {
  causeOf,
  StageRail,
  finishedFromHistory,
  isLive,
  phaseLabel,
  prefillPercent,
  speculativeText,
  type Row,
} from "./RequestTrace";
import {
  clock,
  dateTime,
  fixed,
  isOnline,
  modelLabel,
  LocalModelIcon,
  number,
  phaseDot,
  Readout,
  relative,
  useMinWidth,
  type Engine,
  StatValue,
} from "./ui";
import type { Perform } from "./Models";
import {
  finishLabel,
  historyLimited,
  historyMissed,
  outcomeLabel,
} from "./recentRequests";
import { useSignals } from "./signals";
import { activity, waitingPart } from "./engineView";
import { isCalm } from "./outage-view";
// The breakdown, timeline and waterfall only open with a finished request in the inspector: their own chunk keeps
// them out of the Requests first load (the check-bundle budget).
// The row "..." menu loads with the first row that can be cancelled.
const RequestRowMenu = lazyPart(() => import("./RequestRowMenu"));
const RequestTraceViews = lazyPart(() => import("./RequestTraceViews"));
const SpeculationDetail = lazyPart(() =>
  import("./SpeculationDetail").then((m) => ({ default: m.SpeculationDetail })),
);
const RequestStages = lazyPart(() => import("./RequestStages"));
// The two panels under the list appear as requests finish and nothing above them moves, so they load on their own.
const LatencyDistribution = lazyPart(() =>
  import("./LatencyDistribution").then((m) => ({
    default: m.LatencyDistribution,
  })),
);
const SpeculationPanel = lazyPart(() =>
  import("./SpeculationPanel").then((m) => ({ default: m.SpeculationPanel })),
);
import {
  durationUnit,
  durationValue,
  formatMs,
  formatSeconds,
  optionalMs,
} from "./duration";
import {
  SLOW_TOTAL_MS,
  SLOW_TTFT_MS,
  isSlow,
  slowParts,
  slowRule,
  sortRows,
  stages,
  ttftCell,
  type SortKey,
  type SortState,
} from "./request-insight";
import { logsRangeHash, routeHref } from "./route";
import { LiveNumber } from "./LiveNumber";

const PAGE = 50;
/** Long ids keep both ends so ids that differ only at the tail stay distinguishable. */
const shortId = (id: string) =>
  id.length > 24 ? `${id.slice(0, 12)}…${id.slice(-8)}` : id;
/** "Can wait", and why a request is not running now: words of the lamp and of the detail, never a line of the row. */
const classWords = (row: Row) =>
  [
    row.class === "background" ? t("requests.list.classBackground") : null,
    row.phase === "queued" && row.queue_reason === "memory"
      ? t("requests.list.waitMemory")
      : null,
  ].filter((w): w is string => !!w);

/** The state of a request, the same lamp and words in the list and in the detail. */
function rowState(row: Row): {
  tone: StatusTone;
  shape?: StatusShape;
  label: string;
} {
  const say = (state: string) => [state, ...classWords(row)].join(" · ");
  const shape = row.class === "background" ? "ring" : undefined;
  if (row.phase === "complete")
    return {
      tone:
        row.outcome === "error"
          ? "failed"
          : row.outcome === "cancelled"
            ? "cancelled"
            : "done",
      shape: row.outcome === "cancelled" ? "dash" : shape,
      label: say(outcomeLabel(row.outcome ?? "completed")),
    };
  // it keeps its phase but nothing happens in it: no phase colour, a lamp that stands still, and the words say why
  if (row.queue_reason === "background")
    return {
      tone: "queued",
      shape: "paused",
      label: say(t("requests.list.waitPerson")),
    };
  return {
    tone:
      row.phase === "prefill" || row.phase === "decode" ? row.phase : "queued",
    shape:
      row.phase === "queued" && row.queue_reason === "memory"
        ? "paused"
        : shape,
    label: say(phaseLabel(row.phase)),
  };
}
function csv(rows: Row[]) {
  const keys: (keyof Row)[] = [
    "id",
    "model",
    "phase",
    "prompt_tokens",
    "cached_tokens",
    "completion_tokens",
    "ttft_ms",
    "elapsed_s",
  ];
  const quote = (v: unknown) =>
    '"' +
    String(v ?? "")
      .replace(/^[=+\-@]/, "'$&")
      .replaceAll('"', '""') +
    '"';
  const blob = new Blob(
    [
      "\uFEFF" +
        [
          keys.join(","),
          ...rows.map((row) => keys.map((k) => quote(row[k])).join(",")),
        ].join("\r\n"),
    ],
    { type: "text/csv;charset=utf-8" },
  );
  const url = URL.createObjectURL(blob),
    a = document.createElement("a");
  a.href = url;
  a.download = "yunshu-observed-requests.csv";
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
/** Relative text against the last engine poll, so rows never need their own timer. */
function relativeTime(thenMs: number, nowMs: number) {
  const s = Math.max(0, Math.round((nowMs - thenMs) / 1000));
  return s < 5 ? t("requests.time.justNow") : relative(s);
}

/** Arrival time of a row in ms (server `t0_wall`, else finish time), null when unknown. */
const rowMs = (row: Row) => {
  const v = row.t0_wall ?? row.t;
  return v != null && Number.isFinite(v) ? v * 1000 : null;
};

/** One line of readings: each is whole or not there (it wraps into the hidden second line). */
function Readings({
  items,
  className,
}: {
  items: ReactNode[];
  className: string;
}) {
  return (
    <p
      className={`mt-0.5 flex h-4 flex-wrap gap-x-2 overflow-hidden text-xs tabular-nums text-muted-foreground ${className}`}
    >
      {items.map(
        (item, i) =>
          item && (
            <span key={i} className="whitespace-nowrap">
              {item}
            </span>
          ),
      )}
    </p>
  );
}

/** Header cell that sorts: first click descending (slowest / newest first), second click reverses. */
function SortTh({
  k,
  sort,
  setSort,
  className,
  align,
  children,
}: {
  k: SortKey;
  sort: SortState;
  setSort: (s: SortState) => void;
  className?: string;
  align?: "left" | "right" | "center";
  children: ReactNode;
}) {
  const on = sort.key === k;
  return (
    <Th
      className={className}
      align={align}
      title={t("requests.list.sortHint")}
      sortDirection={on ? sort.dir : false}
      onSort={() =>
        setSort({ key: k, dir: on && sort.dir === "desc" ? "asc" : "desc" })
      }
    >
      {children}
    </Th>
  );
}

const hasTrend = (data: number[]) => data.length >= 5 && new Set(data).size > 1;

export function Requests({
  engine,
  connection,
  perform,
  busy,
}: {
  engine: Engine;
  connection: Connection;
  perform: Perform;
  busy: string | null;
}) {
  const [filterChoice, setFilterChoice] = useState<string | null>(null),
    [outcome, setOutcome] = useState("all"),
    [who, setWho] = useState("all"),
    [speed, setSpeed] = useState("all"),
    [sort, setSort] = useState<SortState>({ key: "time", dir: "desc" }),
    [limit, setLimit] = useState(PAGE),
    [query, setQuery] = useState(""),
    [modelsOn, setModelsOn] = useState<string[]>([]),
    [detail, setDetail] = useState<Row | null>(null),
    [cancel, setCancel] = useState<Row | null>(null),
    opener = useRef<HTMLButtonElement | null>(null),
    detailOpener = useRef<HTMLButtonElement | null>(null);
  // Requests whose end the detail poll found: the last sample of their phase is no longer true.
  const [over, setOver] = useState<ReadonlyMap<string, "ended" | "unknown">>(
    new Map(),
  );
  const [detailError, setDetailError] = useState<string | null>(null),
    [detailUpdated, setDetailUpdated] = useState<number | null>(null);
  useEffect(() => {
    setDetailError(null);
    setDetailUpdated(null);
    if (!detail || detail.phase === "complete") return;
    const id = detail.id,
      controller = new AbortController();
    let timer: ReturnType<typeof setTimeout> | undefined,
      ended = false;
    const poll = async () => {
      try {
        const value = await requestJson<Record<string, unknown>>(
          connection,
          `/requests/${encodeURIComponent(id)}`,
          { signal: controller.signal },
        );
        if (controller.signal.aborted) return;
        if (value.request_id !== id)
          throw Error(t("requests.detail.idMismatch"));
        // "done": finished, but the response is still draining. Nothing more will change here.
        ended = value.phase === "done";
        setDetailUpdated(Date.now());
        if (ended) {
          setOver((m) => new Map(m).set(id, "ended"));
          setDetailError(t("requests.detail.ended"));
          return;
        }
        setDetail((current) =>
          current?.id === id ? ({ ...current, ...value, id } as Row) : current,
        );
        setDetailError(null);
      } catch (e) {
        if (controller.signal.aborted) return;
        // Gone (404) and refused (401 / 403) do not change by asking again.
        ended =
          e instanceof ApiError && [401, 403, 404].includes(e.status ?? 0);
        // gone or refused: the end was not seen, so the phase is unknown
        if (ended) setOver((m) => new Map(m).set(id, "unknown"));
        setDetailError(
          e instanceof ApiError && e.status === 404
            ? t("requests.detail.ended")
            : e instanceof Error
              ? e.message
              : t("requests.detail.loadFailed"),
        );
      } finally {
        if (!controller.signal.aborted && !ended)
          timer = setTimeout(() => void poll(), 1500);
      }
    };
    void poll();
    return () => {
      controller.abort();
      if (timer) clearTimeout(timer);
    };
  }, [detail?.id, connection.baseUrl, connection.token]);
  const { recent } = useSignals();
  const sampled = useMemo(
    () =>
      finishedFromHistory(engine.history).map(
        (row) => ({ ...row, source: "sampled" as const }) satisfies Row,
      ),
    [engine.history],
  );
  // The server ring when it exists; otherwise only what this page sampled from status polls.
  const archive = useRequestArchive(connection.baseUrl, recent.rows);
  const finished = useMemo(
    () => (recent.supported ? [...archive.rows].reverse() : sampled),
    [recent.supported, archive.rows, sampled],
  );
  // The open request has finished and its record arrived: show that, not the last live sample.
  useEffect(() => {
    if (!detail || detail.phase === "complete") return;
    const record = finished.find((r) => r.id === detail.id);
    if (record) setDetail(record);
  }, [finished, detail?.id, detail?.phase]);
  // The first tab is decided once from what is running, so it never flips under the reader:
  // 進行中 when something runs, otherwise the finished requests (the thing to investigate).
  useEffect(() => {
    if (filterChoice == null && engine.status)
      setFilterChoice(
        engine.status.requests.items.length > 0 ? "active" : "complete",
      );
    // No status (the engine is away) but a recorded history: show what finished, not an empty "active" tab.
    else if (filterChoice == null && recent.rows.length > 0)
      setFilterChoice("complete");
  }, [filterChoice, engine.status, recent.rows.length]);
  // A page under load does not move: as soon as something runs the list has room for a full burst (11 concurrent
  // requests in the real-load replay), whatever the number of rows, so the footer and the panels below stay where
  // they are; it relaxes 20 s after the last one. Only a quiet page has a short list.
  const busyNow = (engine.status?.requests.active ?? 0) > 0;
  const [reserveUntil, setReserveUntil] = useState(0);
  useEffect(() => {
    if (busyNow) setReserveUntil(Date.now() + 20_000);
  }, [busyNow, engine.updatedAt]);
  const reserved = busyNow || Date.now() < reserveUntil;
  const filter = filterChoice ?? "complete",
    setFilter = setFilterChoice;
  useEffect(() => setLimit(PAGE), [filter, outcome, who, query, speed, sort]);
  const rows = useMemo(() => {
    const observed = new Map<string, Row>();
    for (const row of finished) observed.set(row.id, row);
    for (const row of engine.status?.requests.items ?? [])
      observed.set(row.request_id, {
        ...row,
        id: row.request_id,
        t0_wall: (engine.updatedAt ?? Date.now()) / 1000 - (row.elapsed_s ?? 0),
      } as Row);
    for (const [id, phase] of over) {
      const row = observed.get(id);
      if (row && row.phase !== "complete") observed.set(id, { ...row, phase });
    }
    return [...observed.values()].reverse();
  }, [finished, engine.status, engine.updatedAt, over]);
  // Outcome and speed are of finished requests: the running view shows them switched off, and they do not apply.
  const outcomeOn = filter === "active" ? "all" : outcome,
    speedOn = filter === "active" ? "all" : speed;
  const scoped = rows.filter(
    (row) =>
      (filter === "all" ||
        (filter === "active"
          ? row.phase !== "complete"
          : row.phase === "complete")) &&
      (outcomeOn === "all" ||
        (row.phase === "complete" && row.outcome === outcomeOn)) &&
      (who === "all" ||
        (row.class === "background") === (who === "background")) &&
      (modelsOn.length === 0 ||
        (!!row.model && modelsOn.includes(row.model))) &&
      `${row.id} ${row.model ?? ""} ${row.model ? modelLabel(row.model) : ""}`
        .toLowerCase()
        .includes(query.trim().toLowerCase()),
  );
  // Slow thresholds come from the finished requests of the current view (p90 from n >= 20).
  const rule = useMemo(
    () => slowRule(scoped.filter((r) => r.phase === "complete")),
    [scoped],
  );
  const bySpeed =
    speedOn === "all"
      ? scoped
      : scoped.filter((row) => {
          if (row.phase !== "complete") return false;
          const s = stages(row);
          return speedOn === "slow"
            ? isSlow(row, rule)
            : speedOn === "ttft"
              ? s.ttft != null && s.ttft > SLOW_TTFT_MS
              : s.total != null && s.total > SLOW_TOTAL_MS;
        });
  const matched = useMemo(() => {
    const sorted = sortRows(bySpeed, sort);
    // In 全部 by newest first, what still runs stands on top, however long ago it arrived: a request that has waited
    // an hour is not behind an hour of finished ones (or past the first page of them).
    if (filter !== "all" || sort.key !== "time" || sort.dir !== "desc")
      return sorted;
    return [
      ...sorted.filter((r) => r.phase !== "complete"),
      ...sorted.filter((r) => r.phase === "complete"),
    ];
  }, [bySpeed, sort, filter]);
  const shown = matched.slice(0, limit);
  const modelIds = [
    ...new Set(rows.flatMap((r) => (r.model ? [r.model] : []))),
  ];
  const recentDone = useMemo(
    () =>
      rows
        .filter((r) => r.phase === "complete")
        .sort((a, b) => (b.t ?? 0) - (a.t ?? 0))
        .slice(0, 5),
    [rows],
  );
  const lanes = useRef<(Row | null)[]>([]);
  const laneScope = `${filter}/${outcome}/${who}/${query}/${speed}/${sort.key}/${sort.dir}`;
  const previousScope = useRef(laneScope);
  if (previousScope.current !== laneScope) lanes.current = [];
  previousScope.current = laneScope;
  lanes.current = filter === "active" ? liveSlots(lanes.current, shown) : [];
  // The table takes rows arriving, leaving or re-ordering at most once per 1.5 s, in one step: a burst of
  // arrivals must not shove every row down once per request. Another filter or sort shows at once.
  const paced = useCoalescedRows(shown, laneScope);
  const displayed = filter === "active" ? lanes.current : paced;
  // Of every row, not of the view: the three views have the same column widths.
  const dated = rows.some((r) => {
    const at = rowMs(r);
    return at != null && requestTime(at).includes("/");
  });
  const listRef = useRef<HTMLDivElement>(null);
  useFlip(listRef);
  const fresh = useFreshIds(paced.map((r) => r.id));
  const restore = (e: Event) => {
    if (opener.current?.isConnected) {
      e.preventDefault();
      opener.current.focus();
    }
  };
  const status = engine.status,
    counts = status ? activity(status).counts : null;
  const activeSeries = engine.history.map(
    (p) => activity(p.status).counts.active,
  );
  const decodeSeries = engine.history.flatMap((p) => {
    const v =
      p.status.throughput.live_decode_tps ??
      p.status.throughput.window_decode_tps;
    return v == null ? [] : [v];
  });
  // The KPIs below are the text engine's: an embedding or speech request has no TTFT and no prompt to cache.
  const textFinished = finished.filter((r) => !r.modality);
  const ttft = ttftSummary(finished);
  const hits = textFinished.flatMap((r) =>
    (r.prompt_tokens ?? 0) > 0
      ? [((r.cached_tokens ?? 0) / (r.prompt_tokens ?? 1)) * 100]
      : [],
  );
  const promptSum = textFinished.reduce(
      (n, r) => n + (r.prompt_tokens ?? 0),
      0,
    ),
    cachedSum = textFinished.reduce((n, r) => n + (r.cached_tokens ?? 0), 0);
  const hit = prefixHit([...finished].sort((a, b) => (a.t ?? 0) - (b.t ?? 0)));
  const retention = {
    since: Math.min(
      ...finished.map((r) => r.t ?? Infinity).concat(Date.now() / 1000),
    ),
  };
  const liveDecode =
    status?.throughput.live_decode_tps ?? status?.throughput.window_decode_tps;
  // A routine pause or restart: tiles with no number say so in words (never a dash) and the footer is not a fault.
  const calmWord =
    engine.phase !== "online" && isCalm(engine.outage.kind)
      ? engine.outage.kind === "paused"
        ? t("requests.tile.calmPaused")
        : t("requests.tile.calmRestarting")
      : null;
  const tiles = [
    {
      label: t("requests.tile.activeLabel"),
      value: counts ? number(counts.active, 0) : "—",
      hint: status
        ? t("requests.tile.activeHint", {
            queued: number(status.requests.queued, 0),
            prefill: number(status.requests.prefill, 0),
            decode: number(status.requests.decode, 0),
          }) + waitingPart(status.requests.waiting)
        : engine.phase === "offline"
          ? t("requests.tile.activeAway")
          : undefined,
      data: activeSeries,
      tone: "accent" as const,
      name: t("requests.tile.activeName"),
      icon: Activity,
      trend: null,
    },
    {
      label: t("requests.tile.ttftLabel"),
      value: ttft.median != null ? durationValue(ttft.median) : "—",
      unit: ttft.median != null ? durationUnit(ttft.median) : undefined,
      hint: ttftWindow(ttft, recent.supported === true, formatMs),
      data: rollingMedian(ttft.values),
      tone: "accent" as const,
      name: t("requests.tile.ttftName"),
      icon: Timer,
      trend: null,
    },
    {
      label: t("requests.tile.decodeLabel"),
      value: number(liveDecode),
      unit: liveDecode == null ? undefined : "tok/s",
      hint: t("requests.tile.decodeHint"),
      data: decodeSeries,
      tone: "accent" as const,
      name: t("requests.tile.decodeName"),
      icon: Zap,
      trend: trendDelta(decodeSeries),
      // Re-read every poll: it glides to each sample; digits that roll once a second smear into ghost glyphs.
      liveValue: liveDecode ?? null,
    },
    {
      label: t("requests.tile.hitLabel"),
      value: hit.pct != null ? number(hit.pct, 0) : "—",
      unit: hit.pct != null ? "%" : undefined,
      hint: prefixHitWindow(hit, recent.supported === true),
      data: rollingMedian(hits),
      tone: "accent" as const,
      name: t("requests.tile.hitName"),
      icon: Gauge,
      trend: null,
    },
  ];
  const xl = useMinWidth(1280);
  // The inspector stands beside the list from 1440 px; on a narrower window it slides in as a Sheet. Never under the
  // list: there it is out of sight when a row is opened.
  const inline = useMinWidth(1440);
  // Beside the detail there is room for the model's name or the id, not both, below 1600 px; the detail has the full id.
  const wide = useMinWidth(1600);
  // The date of an earlier day takes the same room on a tablet.
  const tablet = useMinWidth(768);
  const showId = inline ? wide : !(dated && tablet && !xl);
  // The inspector column is not a dialog, so it handles Escape itself and gives
  // focus back to the button that opened it.
  useEffect(() => {
    if (!inline || !detail) return;
    const onKey = (e: KeyboardEvent) => {
      if (!pageOwnsEscape(e, !!document.querySelector('[role="dialog"]')))
        return;
      setDetail(null);
      detailOpener.current?.focus();
    };
    document.addEventListener("keydown", onKey);
    return () => document.removeEventListener("keydown", onKey);
  }, [inline, detail]);
  const newestFinished = useMemo(
    () =>
      finished.reduce<Row | null>(
        (a, r) => (!a || (r.t ?? 0) > (a.t ?? 0) ? r : a),
        null,
      ),
    [finished],
  );
  // While requests run, and in the short gaps between them, it stays what it was when they began (the newest of the
  // record the page opened with, or nothing): it does not change, fill or empty in the middle of a burst.
  const resting = useRef<Row | null>(null);
  const opened = useRef(false);
  if (!reserved || !opened.current) resting.current = newestFinished;
  if (recent.supported != null) opened.current = true;
  const sample =
    (detail &&
      finished.find(
        (r) =>
          r.id === detail.id &&
          (r.source === "ring" ||
            r.source === "archive" ||
            r.source === "history"),
      )) ||
    detail ||
    // Nothing chosen on a wide screen: the details column shows the newest finished request, not a blank card.
    (inline ? resting.current : null);
  const gone = sample && sample.phase !== "complete" && over.get(sample.id);
  const view = sample && gone ? { ...sample, phase: gone } : sample;
  const done = view?.phase === "complete";
  const detailBody = view ? (
    <div className="space-y-6">
      <div className="space-y-2">
        <p
          className="flex items-center gap-2 text-sm font-medium"
          data-testid="request-state"
        >
          <StatusDot {...rowState(view)} />
          {!done
            ? phaseLabel(view.phase)
            : view.outcome === "completed" && view.finish_reason
              ? finishLabel(view.finish_reason)
              : [
                  outcomeLabel(view.outcome ?? "completed"),
                  view.finish_reason && finishLabel(view.finish_reason),
                ]
                  .filter(Boolean)
                  .join(" · ")}
          {(classWords(view).length > 0 ||
            view.queue_reason === "background") && (
            <span
              className="font-normal text-muted-foreground"
              data-testid="request-class"
            >
              {[
                ...classWords(view),
                !done && view.queue_reason === "background"
                  ? t("requests.list.waitPerson")
                  : null,
              ]
                .filter(Boolean)
                .join(" · ")}
            </span>
          )}
        </p>
        <div className="flex items-center gap-2">
          {/* one line: both ends stay when it is too long, the button copies all of it */}
          <p
            className="flex min-w-0 flex-1 font-mono text-[11px]"
            title={view.id}
          >
            <span className="truncate">{view.id.slice(0, -6)}</span>
            <span className="shrink-0">{view.id.slice(-6)}</span>
          </p>
          <CopyButton
            value={view.id}
            aria-label={t("requests.detail.copyId")}
            labels={copyLabels(t("requests.detail.copy"))}
          />
        </div>
        {detailError && (
          <p role="status" className="text-xs text-warning">
            {detailError}
          </p>
        )}
        {detailUpdated && (
          <p className="text-xs text-muted-foreground">
            {t("requests.detail.liveUpdated", { time: clock(detailUpdated) })}
          </p>
        )}
      </div>
      {done && (
        <div
          className="flex flex-col items-start gap-1.5"
          data-testid="request-cause"
        >
          <p className="text-xs text-muted-foreground">
            {t("requests.detail.cause")}
          </p>
          <p className="text-sm tabular-nums">{causeOf(view)}</p>
          {view.model && !view.modality && (
            <Button size="sm" variant="ghost" asChild className="-ml-2">
              <a
                title={t("requests.detail.tryPlaygroundWhy")}
                href={routeHref("playground", {
                  action: "use",
                  model: view.model,
                })}
                data-testid="request-try-playground"
              >
                <MessageSquare size={14} />
                {t("requests.detail.tryPlayground")}
              </a>
            </Button>
          )}
          {rowMs(view) != null && (
            <Button size="sm" variant="ghost" asChild className="-ml-2">
              <a
                href={logsRangeHash(
                  rowMs(view)! / 1000 - 30,
                  (view.t ?? rowMs(view)! / 1000) + 30,
                )}
              >
                <ScrollText size={14} />
                {t("requests.detail.logs")}
              </a>
            </Button>
          )}
        </div>
      )}
      {done && (
        <section
          className="space-y-4"
          aria-label={t("requests.detail.breakdownLabel")}
        >
          <Suspense fallback={<div aria-hidden="true" className="min-h-40" />}>
            <RequestStages row={view} />
          </Suspense>
          <p className="text-xs text-muted-foreground">
            {t("requests.detail.timelineNote")}
          </p>
        </section>
      )}
      <section
        className="space-y-3"
        aria-label={t("requests.detail.stagesLabel")}
      >
        {!done && !gone && <StageRail phase={view.phase} />}
        {view.phase === "queued" && (
          <div className="grid grid-cols-2 gap-5">
            <Readout
              label={t("requests.detail.queuePosition")}
              value={number(view.queue_position, 0)}
            />
            <Readout
              label={t("requests.detail.queueWait")}
              value={optionalMs(view.queue_est_wait_ms)}
            />
          </div>
        )}
        <Suspense fallback={null}>
          <RequestTraceViews row={view} />
        </Suspense>
      </section>
      <div className="grid grid-cols-2 gap-5">
        <Readout
          label={t("requests.detail.model")}
          value={
            view.model ? (
              <ModelInline id={view.model} />
            ) : (
              t("requests.detail.notReported")
            )
          }
        />
        {!done && (
          <>
            <Readout
              label={t("requests.detail.elapsed")}
              value={formatSeconds(view.elapsed_s)}
            />
            <Readout
              label={t("requests.detail.inputTokens")}
              value={number(view.prompt_tokens, 0)}
            />
            <Readout
              label={t("requests.detail.cachedTokens")}
              value={number(view.cached_tokens, 0)}
            />
            <Readout
              label={t("requests.detail.outputTokens")}
              value={number(view.completion_tokens, 0)}
            />
            <Readout
              label={t("requests.detail.ttft")}
              value={optionalMs(view.ttft_ms)}
            />
          </>
        )}
        <Readout
          label={t("requests.detail.decode")}
          value={number(
            view.decode_tps ??
              (view.phase === "decode" ? view.tokens_per_second : null),
          )}
          unit="tok/s"
        />
        <Readout
          label={t("requests.detail.prefill")}
          value={number(
            view.prefill_tps ??
              (view.phase === "prefill" ? view.tokens_per_second : null),
          )}
          unit="tok/s"
        />
      </div>
      <Suspense fallback={null}>
        <SpeculationDetail row={view} />
      </Suspense>
    </div>
  ) : null;
  // The trend slot is reserved only once some tile has a trend to draw; before that the cards stay compact.
  const partial = useSyncExternalStore(
    historyLimited.subscribe,
    historyLimited.get,
  );
  const unrecorded = useSyncExternalStore(
    historyMissed.subscribe,
    historyMissed.get,
  );
  return (
    <DashboardPage width="7xl" data-testid="requests">
      {partial && (
        <Banner tone="warning" title={t("requests.history.limited")} />
      )}
      <PageHead
        title={t("requests.page.title")}
        description={t("requests.page.description")}
        actions={[
          {
            key: "csv",
            primary: true,
            icon: <Download size={14} />,
            label: t("requests.page.exportCsv"),
            disabled: !shown.length,
            onSelect: () => csv(shown),
          },
        ]}
      />
      <StatGrid data-stat-grid="" data-testid="request-stats">
        {tiles.map((tile) => {
          // A trend line needs a few samples that actually vary; a flat run of zeros is not data.
          const spark = hasTrend(tile.data);
          return (
            <StatCard
              wrapSubtext
              key={tile.label}
              compact
              icon={tile.icon}
              label={tile.label}
              value={
                "liveValue" in tile && !(tile.liveValue == null && calmWord) ? (
                  <HugWidth>
                    <span className="tabular-nums">
                      <LiveNumber
                        value={tile.liveValue ?? null}
                        format={(v) =>
                          tile.unit === "tok/s" ? fixed(v) : number(v)
                        }
                      />
                    </span>
                    {tile.unit && (
                      <span className="ml-1 text-xs font-normal text-muted-foreground">
                        {tile.unit}
                      </span>
                    )}
                  </HugWidth>
                ) : (tile.value === "—" || "liveValue" in tile) && calmWord ? (
                  <EmptyValue
                    className="text-base font-semibold"
                    label={<>{calmWord}</>}
                  />
                ) : (
                  <StatValue text={tile.value} unit={tile.unit} />
                )
              }
              trend={tile.trend ?? undefined}
              subtext={
                <span className="block min-w-0 space-y-1 sm:space-y-2">
                  <span className="block min-h-9 whitespace-normal">
                    {tile.hint}
                  </span>
                  {/* The trend slot keeps its height before and after samples arrive; only the line waits for data. */}
                  <span className="hidden h-7 sm:block">
                    {spark && (
                      <SparkTip
                        data={tile.data.slice(-60)}
                        tone={tile.tone}
                        area
                        height={28}
                        className="h-7 w-full"
                        label={tile.name}
                        readout={(v) =>
                          tile.unit ? `${number(v)} ${tile.unit}` : number(v)
                        }
                      />
                    )}
                  </span>
                </span>
              }
            />
          );
        })}
      </StatGrid>
      {/* One line where it fits; else the search field has a line of its own, and takes all of it. */}
      <div className="flex flex-wrap justify-between gap-3">
        <div className="w-full sm:w-auto sm:min-w-44 sm:flex-1">
          <Input
            className="w-full"
            aria-label={t("requests.list.search")}
            icon={<Search size={14} />}
            placeholder={t("requests.list.searchPlaceholder")}
            value={query}
            clearable
            clearLabel={t("requests.list.searchClear")}
            onChange={(e) => setQuery(e.target.value)}
          />
        </div>
        {/* The same controls in the same places in all three views, whatever the rows: one that does not apply is
            switched off, never taken away. */}
        <div
          className="grid w-full grid-cols-2 items-center gap-2 sm:flex sm:w-auto sm:flex-wrap"
          data-testid="requests-toolbar"
        >
          {xl && (
            <ModelFilter
              models={modelIds}
              selected={modelsOn}
              onChange={setModelsOn}
              always
            />
          )}
          <SegmentedTray
            fillOnPhone
            className="col-span-2 sm:col-auto"
            aria-label={t("requests.list.scope")}
            value={filter}
            onChange={setFilter}
            options={[
              { value: "active", label: t("requests.list.scopeActive") },
              {
                value: "complete",
                label: t("requests.list.scopeComplete"),
              },
              { value: "all", label: t("requests.list.scopeAll") },
            ]}
          />
          <CustomSelect
            className="w-full sm:w-32 [&_button]:h-8 [&_button]:text-xs"
            aria-label={t("requests.list.sortBy")}
            value={sort.key}
            onChange={(v) => setSort({ key: v as SortKey, dir: "desc" })}
            options={[
              { value: "time", label: t("requests.list.sortTime") },
              { value: "ttft", label: t("requests.list.sortTtft") },
              { value: "total", label: t("requests.list.sortTotal") },
              { value: "tps", label: t("requests.list.sortTps") },
            ]}
          />
          <CustomSelect
            className="w-full sm:w-32 [&_button]:h-8 [&_button]:text-xs"
            aria-label={t("requests.list.classAria")}
            value={who}
            onChange={setWho}
            options={[
              { value: "all", label: t("requests.list.classAll") },
              { value: "person", label: t("requests.list.classPerson") },
              {
                value: "background",
                label: t("requests.list.classBackground"),
              },
            ]}
          />
          <CustomSelect
            className="w-full sm:w-32 [&_button]:h-8 [&_button]:text-xs"
            disabled={filter === "active"}
            value={outcomeOn}
            onChange={setOutcome}
            options={[
              { value: "all", label: t("requests.list.outcomeAll") },
              {
                value: "completed",
                label: t("requests.list.outcomeCompleted"),
              },
              {
                value: "cancelled",
                label: t("requests.list.outcomeCancelled"),
              },
              {
                value: "error",
                label: t("requests.list.outcomeError"),
              },
            ]}
          />
          <CustomSelect
            className="w-full sm:w-36 [&_button]:h-8 [&_button]:text-xs"
            disabled={filter === "active"}
            aria-label={t("requests.list.speedAria")}
            value={speedOn}
            onChange={setSpeed}
            options={[
              { value: "all", label: t("requests.list.speedAll") },
              { value: "slow", label: t("requests.list.speedSlow") },
              { value: "ttft", label: t("requests.list.speedTtft") },
              {
                value: "total",
                label: t("requests.list.speedTotal"),
              },
            ]}
          />
        </div>
        {!xl && (
          <ModelFilter
            models={modelIds}
            selected={modelsOn}
            onChange={setModelsOn}
            always
            className="w-full"
          />
        )}
      </div>
      <WorkspaceLayout
        // YunUI reserves the detail column from 1280 px
        className={inline ? undefined : "xl:[&>[data-slot=detail]]:hidden!"}
        detailLabel={t("requests.detail.title")}
        list={
          <div className="space-y-5">
            <Card className="overflow-hidden">
              <div
                // below xl the list is the page's last block: it keeps the busy height idle too, or the footer and
                // whatever follows jump out of the window at the first request (CLS 0.07 at 390 and 820)
                className={`relative ${reserved ? "min-h-[42rem]" : "min-h-[11.5rem] max-xl:min-h-[42rem]"}`}
                data-live-list=""
                ref={listRef}
              >
                <TooltipProvider delayDuration={200}>
                  <Table
                    // table-fixed with a width per figure column: live digits cannot resize the table (live-jump / live-stability); the request column takes the rest.
                    // py-2: an entity row (name + id chip) must stay inside the fixed live lane height (styles.css .live-request-slot).
                    className="w-full! table-fixed [&_th]:px-2! [&_td]:px-2! [&_td]:py-1! [&_td:last-child]:px-1! [&_th:last-child]:px-1! [&_[data-state-cell]]:pr-0! [&_[data-state-cell]]:pl-4!"
                    scrollLabel={t("requests.list.tableLabel")}
                  >
                    <Thead>
                      <Tr>
                        {/* The state is a dot at the head of the row: read down the edge, no column of its own to pay for. */}
                        <Th className="w-7" data-state-cell="">
                          <span className="sr-only">
                            {t("requests.list.colStatus")}
                          </span>
                        </Th>
                        <SortTh
                          k="time"
                          sort={sort}
                          setSort={setSort}
                          // a request of an earlier day has its date before the time
                          className={`${dated ? "w-25" : "w-18"} whitespace-nowrap max-sm:hidden`}
                        >
                          {t("requests.list.colTime")}
                        </SortTh>
                        <Th className="w-auto">
                          {t("requests.list.colRequest")}
                        </Th>
                        <Th
                          align="right"
                          className="hidden w-44 min-[1040px]:table-cell"
                        >
                          {t("requests.list.colUsage")}
                        </Th>
                        <SortTh
                          k="ttft"
                          sort={sort}
                          setSort={setSort}
                          align="right"
                          className="hidden w-[4.5rem] whitespace-nowrap md:table-cell"
                        >
                          {t("requests.list.colTtft")}
                        </SortTh>
                        <SortTh
                          k="total"
                          sort={sort}
                          setSort={setSort}
                          align="right"
                          className="hidden w-18 whitespace-nowrap md:table-cell"
                        >
                          {t("requests.list.colTotal")}
                        </SortTh>
                        <SortTh
                          k="tps"
                          sort={sort}
                          setSort={setSort}
                          align="right"
                          className="hidden w-16 whitespace-nowrap md:table-cell"
                        >
                          tok/s
                        </SortTh>
                        <Th className="hidden w-28 whitespace-nowrap text-right min-[1800px]:table-cell">
                          {t("requests.list.colSpec")}
                        </Th>
                        <Th className="w-10 md:w-16">
                          <span className="sr-only">
                            {t("requests.list.colActions")}
                          </span>
                        </Th>
                      </Tr>
                    </Thead>
                    <Tbody>
                      {displayed.map((row, lane) => {
                        if (!row)
                          return (
                            <Tr
                              key={`lane-${lane}`}
                              aria-hidden="true"
                              className="request-slot live-request-slot invisible"
                            >
                              <Td data-state-cell="" />
                              <Td className="max-sm:hidden" />
                              <Td />
                              <Td className="hidden min-[1040px]:table-cell" />
                              <Td className="hidden md:table-cell" />
                              <Td className="hidden md:table-cell" />
                              <Td className="hidden md:table-cell" />
                              <Td className="hidden min-[1800px]:table-cell" />
                              <Td />
                            </Tr>
                          );
                        const percent =
                            row.phase === "prefill"
                              ? prefillPercent(row)
                              : null,
                          speedValue =
                            row.phase === "complete"
                              ? row.decode_tps
                              : row.tokens_per_second,
                          st = stages(row),
                          slowAt =
                            row.phase === "complete"
                              ? slowParts(row, rule)
                              : { ttft: false, total: false };
                        const statusNode = <StatusDot {...rowState(row)} />;
                        const when = rowMs(row),
                          now = engine.updatedAt ?? Date.now();
                        const ttftText =
                            ttftCell(row) != null
                              ? formatMs(ttftCell(row)!)
                              : "—",
                          totalText =
                            st.total != null ? formatMs(st.total) : "—";
                        const newer = displayed[lane - 1],
                          boundary =
                            filter !== "active" &&
                            sort.key === "time" &&
                            when != null &&
                            newer
                              ? engine.restarts.find(
                                  (m) =>
                                    m.at > when &&
                                    m.at <= (rowMs(newer) ?? Infinity),
                                )
                              : undefined;
                        return (
                          <Fragment
                            key={filter === "active" ? `lane-${lane}` : row.id}
                          >
                            {boundary && (
                              <Tr data-restart-boundary="">
                                {/* The same cells as a row, not one colSpan={8} cell: a fixed table makes
                                    a column for every spanned slot, and with a breakpoint-hidden column
                                    the extra one was a blank strip at the right of every row. */}
                                <Td className="py-1" data-state-cell="" />
                                <Td className="py-1 max-sm:hidden" />
                                <Td className="whitespace-nowrap py-1 text-xs text-muted-foreground">
                                  {t(
                                    boundary.kind === "switched"
                                      ? "requests.list.switched"
                                      : boundary.kind === "away"
                                        ? "requests.list.away"
                                        : "requests.list.restarted",
                                    { time: clock(boundary.at) },
                                  )}
                                </Td>
                                <Td className="hidden py-1 min-[1040px]:table-cell" />
                                <Td className="hidden py-1 md:table-cell" />
                                <Td className="hidden py-1 md:table-cell" />
                                <Td className="hidden py-1 md:table-cell" />
                                <Td className="hidden py-1 min-[1800px]:table-cell" />
                                <Td className="py-1" />
                              </Tr>
                            )}
                            <Tr
                              data-request-id={row.id}
                              data-opens=""
                              data-state={
                                view?.id === row.id ? "selected" : undefined
                              }
                              data-live-request={
                                filter === "active" ? "" : undefined
                              }
                              data-flip={
                                filter === "active" ? undefined : row.id
                              }
                              className={
                                [
                                  // one height in every view; a live lane is also counted by it
                                  filter === "active"
                                    ? "request-slot live-request-slot"
                                    : "request-slot",
                                  "cursor-pointer",
                                  fresh(row.id) ? FRESH_ROW : "",
                                ]
                                  .filter(Boolean)
                                  .join(" ") || undefined
                              }
                              // The whole row opens the detail; the button at its end stays the keyboard's way.
                              onClick={(e) => {
                                const hit = e.target as HTMLElement;
                                if (
                                  // a menu's portal bubbles here too
                                  !e.currentTarget.contains(hit) ||
                                  hit.closest(
                                    "button, a, input, [role=menuitem]",
                                  ) ||
                                  window.getSelection()?.toString()
                                )
                                  return;
                                detailOpener.current =
                                  e.currentTarget.querySelector<HTMLButtonElement>(
                                    "[data-open-detail]",
                                  );
                                setDetail(row);
                              }}
                            >
                              <Td
                                label={t("requests.list.colStatus")}
                                data-state-cell=""
                              >
                                <div className="flex">{statusNode}</div>
                              </Td>
                              <Td className="whitespace-nowrap tabular-nums max-sm:hidden">
                                {when == null ? (
                                  "—"
                                ) : (
                                  <Tooltip>
                                    <TooltipTrigger asChild>
                                      <span tabIndex={0}>
                                        {requestTime(when, now)}
                                      </span>
                                    </TooltipTrigger>
                                    <TooltipContent>
                                      {t("requests.list.clockTitle", {
                                        relative: relativeTime(when, now),
                                        date: dateTime(when),
                                      })}
                                    </TooltipContent>
                                  </Tooltip>
                                )}
                              </Td>
                              <Td
                                label={t("requests.list.colRequest")}
                                data-testid="request-identity"
                              >
                                {/* w-0 min-w-full: the cell's intrinsic width stays zero, so the column takes what the others leave
                                    instead of the name plus the id (372 px, which pushed the table 76 px past its card). */}
                                <div className="w-0 min-w-full">
                                  <div
                                    title={row.model ?? undefined}
                                    // the cell's intrinsic width stays zero, so the column takes what the others leave
                                    className="w-0 min-w-full"
                                  >
                                    <ModelEntity
                                      layout="inline"
                                      icon={
                                        row.model ? (
                                          <LocalModelIcon
                                            id={row.model}
                                            size={24}
                                          />
                                        ) : (
                                          <UnknownModelIcon size={24} />
                                        )
                                      }
                                      name={
                                        <span
                                          data-entity-name=""
                                          className="block truncate"
                                        >
                                          {row.model
                                            ? modelLabel(row.model)
                                            : t("requests.list.modelUnknown")}
                                        </span>
                                      }
                                      // one line: on a phone the figures follow it, the id is in the detail
                                      id={showId && tablet ? row.id : undefined}
                                      badges={
                                        showId && tablet ? undefined : (
                                          <span className="sr-only">
                                            {row.id}
                                          </span>
                                        )
                                      }
                                    />
                                  </div>
                                  {/* A phone's second line: whole readings only, what does not fit is left out. */}
                                  <Readings
                                    className="md:hidden"
                                    items={[
                                      // the time column is gone on phones
                                      when != null && (
                                        <span className="sm:hidden">
                                          {requestTime(when, now)}
                                        </span>
                                      ),
                                      row.phase === "complete"
                                        ? t("requests.list.totalShort", {
                                            value: totalText,
                                          })
                                        : percent != null
                                          ? t("requests.list.prefillPercent", {
                                              percent: number(percent, 0),
                                            })
                                          : formatSeconds(row.elapsed_s),
                                      speedValue != null &&
                                        `${fixed(speedValue)} tok/s`,
                                      row.phase === "complete" &&
                                        t("requests.list.ttftShort", {
                                          value: ttftText,
                                        }),
                                    ]}
                                  />
                                  {/* From 768 to 1040 px the usage column is gone and its numbers are the second line. */}
                                  <Readings
                                    className="max-md:hidden min-[1040px]:hidden"
                                    items={[
                                      t("requests.list.mobileUsage", {
                                        prompt: number(row.prompt_tokens, 0),
                                        out: number(row.completion_tokens, 0),
                                        cached: number(row.cached_tokens, 0),
                                      }),
                                    ]}
                                  />
                                </div>
                              </Td>
                              <Td
                                label={t("requests.list.colUsage")}
                                className={`hidden min-[1040px]:table-cell ${NUM_CELL}`}
                              >
                                {row.modality ? (
                                  <span className="block truncate">
                                    <UnitsText
                                      modality={row.modality}
                                      units={row.units}
                                      tokens={row.prompt_tokens}
                                    />
                                  </span>
                                ) : (
                                  <span
                                    className="block truncate"
                                    title={pairOf(
                                      (cached, prompt) =>
                                        t("requests.list.cachedOf", {
                                          cached,
                                          prompt,
                                        }),
                                      number(row.cached_tokens, 0),
                                      number(row.prompt_tokens, 0),
                                    ).concat(
                                      row.completion_tokens == null
                                        ? ""
                                        : ` · ${t("requests.detail.outputTokens")} ${number(row.completion_tokens, 0)}`,
                                    )}
                                  >
                                    {shortCount(row.prompt_tokens)} /{" "}
                                    {shortCount(row.completion_tokens)}
                                    {(row.prompt_tokens ?? 0) > 0 && (
                                      <span className="text-muted-foreground">
                                        {` · ${number(
                                          ((row.cached_tokens ?? 0) /
                                            (row.prompt_tokens ?? 1)) *
                                            100,
                                          0,
                                        )}%`}
                                      </span>
                                    )}
                                  </span>
                                )}
                              </Td>
                              <Td
                                className={`hidden md:table-cell ${NUM_CELL} ${slowAt.ttft ? "text-warning" : ""}`}
                                title={
                                  slowAt.ttft
                                    ? t("requests.list.slowMark")
                                    : undefined
                                }
                              >
                                {/* a table cell ignores min-width: these boxes keep each figure as wide as its usual reading, so a new digit or unit moves nothing */}
                                <span className="inline-block text-right min-w-[6ch]">
                                  {percent != null ? (
                                    <span>
                                      {t("requests.list.prefillPercent", {
                                        percent: number(percent, 0),
                                      })}
                                    </span>
                                  ) : (
                                    ttftText
                                  )}
                                </span>
                              </Td>
                              <Td
                                className={`hidden md:table-cell ${NUM_CELL} ${slowAt.total ? "text-warning" : ""}`}
                                title={
                                  slowAt.total
                                    ? t("requests.list.slowMark")
                                    : undefined
                                }
                              >
                                <span className="inline-block text-right min-w-[6ch]">
                                  {row.phase === "complete"
                                    ? totalText
                                    : formatSeconds(row.elapsed_s)}
                                </span>
                              </Td>
                              <Td
                                className={`hidden md:table-cell ${NUM_CELL}`}
                              >
                                <span className="inline-block text-right min-w-[5ch]">
                                  {row.modality ? (
                                    <UnitRateText
                                      modality={row.modality}
                                      units={row.units}
                                    />
                                  ) : (
                                    fixed(speedValue)
                                  )}
                                </span>
                              </Td>
                              <Td className="hidden whitespace-nowrap text-right min-[1800px]:table-cell">
                                {row.speculative ? (
                                  <span
                                    className="tabular-nums"
                                    title={speculativeText(row) ?? undefined}
                                  >
                                    <span className="text-muted-foreground">
                                      {
                                        row.speculative.mode ??
                                          "spec" /* i18n-ignore */
                                      }
                                    </span>
                                    {row.speculative.acceptance_rate != null &&
                                      ` ${number(row.speculative.acceptance_rate * 100, 0)}%`}
                                  </span>
                                ) : (
                                  <span className="text-muted-foreground">
                                    —
                                  </span>
                                )}
                              </Td>
                              <Td className="whitespace-nowrap pl-1 text-right">
                                <div className="flex items-center justify-end gap-0.5 max-md:flex-col max-md:gap-0">
                                  {/* The menu slot is always 28 px wide (a placeholder once a row completes), so the column never changes width as live rows come and go. */}
                                  {row.phase === "complete" ? (
                                    <span
                                      aria-hidden="true"
                                      className="inline-block h-7 w-7 max-md:hidden"
                                    />
                                  ) : (
                                    <Suspense
                                      fallback={
                                        <span
                                          aria-hidden="true"
                                          className="inline-block h-7 w-7"
                                        />
                                      }
                                    >
                                      <RequestRowMenu
                                        disabled={!isOnline(engine) || !!busy}
                                        waits={
                                          row.class
                                            ? row.class === "background"
                                            : undefined
                                        }
                                        onWaits={(waits) =>
                                          void perform(`class:${row.id}`, () =>
                                            setRequestClass(
                                              connection,
                                              row.id,
                                              waits
                                                ? "background"
                                                : "interactive",
                                            ),
                                          )
                                        }
                                        onCancel={() => setCancel(row)}
                                      />
                                    </Suspense>
                                  )}
                                  <Button
                                    variant="ghost"
                                    size="icon"
                                    className="h-7 w-7"
                                    data-open-detail=""
                                    aria-label={t("requests.list.details")}
                                    title={t("requests.list.details")}
                                    onClick={(e) => {
                                      e.currentTarget.focus();
                                      detailOpener.current = e.currentTarget;
                                      setDetail(row);
                                    }}
                                  >
                                    <PanelRight size={14} />
                                  </Button>
                                </div>
                              </Td>
                            </Tr>
                          </Fragment>
                        );
                      })}
                    </Tbody>
                  </Table>
                </TooltipProvider>
                {!shown.length && (
                  <TableState
                    className="absolute inset-x-0 top-12"
                    loading={!engine.status && recent.supported == null}
                  >
                    {engine.status || recent.supported != null
                      ? query
                        ? t("requests.list.noMatch")
                        : filter === "active"
                          ? engine.status?.requests.active &&
                            !engine.status.requests.items.length
                            ? t("requests.list.hiddenActive")
                            : t("requests.list.noActive")
                          : t("requests.list.noneFiltered")
                      : engine.phase === "offline"
                        ? t("requests.list.awayEmpty")
                        : t("requests.list.waiting")}
                  </TableState>
                )}
              </div>
              {filter === "active" && !reserved && recentDone.length > 0 && (
                <div
                  className="border-t px-4 py-3"
                  data-testid="recent-finished"
                >
                  <p className="mb-2 text-xs font-medium text-muted-foreground">
                    {t("requests.list.recentFinished")}
                  </p>
                  <ul className="m-0 flex list-none flex-col gap-1 p-0">
                    {recentDone.map((r) => (
                      <li key={r.id}>
                        <ListItem
                          className="justify-between gap-3 text-xs font-normal text-muted-foreground tabular-nums"
                          onClick={() => setDetail(r)}
                        >
                          <span className="min-w-0 truncate font-mono">
                            {shortId(r.id)}
                          </span>
                          <span className="shrink-0">
                            {r.ttft_ms != null ? formatMs(r.ttft_ms) : "—"} ·{" "}
                            {r.decode_tps != null
                              ? `${number(r.decode_tps)} tok/s`
                              : "—"}
                          </span>
                        </ListItem>
                      </li>
                    ))}
                  </ul>
                </div>
              )}
              {matched.length > shown.length && (
                <div className="flex justify-center py-2">
                  <Button
                    size="sm"
                    variant="ghost"
                    onClick={() => setLimit((n) => n + PAGE)}
                  >
                    {t("requests.list.showMore", {
                      count: matched.length - shown.length,
                    })}
                  </Button>
                </div>
              )}
              <div
                className="min-h-[3.25rem] space-y-1 bg-muted/30 empty:hidden px-4 py-2.5 text-xs text-muted-foreground"
                data-testid="requests-footer"
              >
                {rows.length > 0 && (
                  <p className="tabular-nums">
                    {t("requests.footer.counts", {
                      shown: shown.length,
                      matched: matched.length,
                      total: rows.length,
                    })}
                    {recent.supported && finished.length > 0
                      ? ` · ${t("requests.footer.since", {
                          time: clock(retention.since * 1000).slice(0, 5),
                          count: number(finished.length, 0),
                          prompt: number(promptSum, 0),
                          cached: number(cachedSum, 0),
                        })}`
                      : ""}
                  </p>
                )}
                {/* An engine without the record says so on an empty list too: nothing else tells why it stays empty. */}
                {recent.supported === false ? (
                  <ErrorNote
                    tone="muted"
                    className="min-w-0 max-w-3xl"
                    message={t("requests.footer.unsupported")}
                    detail={t("requests.footer.unsupportedDetail")}
                  />
                ) : (
                  rows.length > 0 &&
                  !recent.supported && <p>{t("requests.footer.loading")}</p>
                )}
                {recent.missed > 0 && (
                  <p data-testid="missed-requests">
                    {t("requests.footer.missed", {
                      count: number(recent.missed, 0),
                    })}
                  </p>
                )}
                {recent.missedUncounted && (
                  <p data-testid="missed-uncounted">
                    {t("requests.footer.missedUncounted")}
                  </p>
                )}
                {unrecorded > 0 && (
                  <p data-testid="unrecorded-requests">
                    {t("requests.footer.unrecorded", {
                      count: number(unrecorded, 0),
                    })}
                  </p>
                )}
                {recent.supported && rows.length > 0 && (
                  <Details label={t("requests.footer.about")}>
                    <p className="mt-2 mb-3 max-w-3xl">
                      {t("requests.footer.ring", {
                        capacity: number(recent.capacity, 0),
                      })}
                    </p>
                    <ArchiveControls
                      archive={archive}
                      shown={matched}
                      baseUrl={connection.baseUrl}
                    />
                  </Details>
                )}
                {speedOn !== "all" && (
                  <p data-testid="slow-rule">
                    {t(
                      rule.basis === "p90"
                        ? "requests.list.slowRuleP90"
                        : "requests.list.slowRuleFixed",
                      {
                        ttft: formatMs(rule.ttftMs),
                        total: formatMs(rule.totalMs),
                      },
                    )}
                  </p>
                )}
                {recent.error &&
                  (calmWord ? (
                    <p role="status" className="text-muted-foreground">
                      {t("requests.footer.calm", { state: calmWord })}
                    </p>
                  ) : (
                    <p role="status" className="text-warning">
                      {t("requests.footer.error", { error: recent.error })}
                    </p>
                  ))}
              </div>
            </Card>
          </div>
        }
        detail={
          inline ? (
            <Card className="sticky top-0 max-h-[calc(100dvh-8rem)] overflow-y-auto p-4">
              <GroupLabel
                className="items-center! px-0"
                title={t("requests.detail.title")}
                action={
                  detail ? (
                    <Button
                      size="sm"
                      variant="ghost"
                      onClick={() => {
                        setDetail(null);
                        detailOpener.current?.focus();
                      }}
                    >
                      {t("requests.detail.close")}
                    </Button>
                  ) : undefined
                }
              />
              {detailBody ?? (
                <EmptyState
                  size="inline"
                  title={t("requests.detail.emptyTitle")}
                  description={t("requests.detail.emptyBody")}
                />
              )}
            </Card>
          ) : null
        }
      />
      {/* Under the list: these panels appear and grow as requests come and finish, and nothing above them moves. */}
      <Suspense fallback={null}>
        {recent.supported && <LatencyDistribution rows={finished} />}
        {recent.supported && (
          <SpeculationPanel rows={finished} connection={connection} />
        )}
      </Suspense>
      {/* Last: it opens and closes with the running requests. */}
      <ObservePanel
        rows={(engine.status?.requests.items ?? []).map(
          (row) => ({ ...row, id: row.request_id }) as Row,
        )}
        connection={connection}
        observe={engine.status?.observe === true}
        updatedAt={engine.updatedAt}
      />
      {!inline && (
        <Sheet
          open={!!detail}
          onClose={() => setDetail(null)}
          title={t("requests.detail.title")}
          closeLabel={t("requests.detail.closeSheet")}
        >
          {detailBody}
        </Sheet>
      )}
      <Dialog
        open={!!cancel}
        onOpenChange={(open) => {
          if (!open) setCancel(null);
        }}
      >
        <DialogContent
          closeLabel={t("requests.cancel.closeLabel")}
          onCloseAutoFocus={restore}
        >
          <DialogTitle>{t("requests.cancel.title")}</DialogTitle>
          <DialogDescription>
            {t("requests.cancel.description", { id: cancel?.id ?? "" })}
          </DialogDescription>
          <div className="flex justify-end gap-2">
            <Button variant="secondary" onClick={() => setCancel(null)}>
              {t("requests.cancel.keep")}
            </Button>
            <Button
              onClick={() => {
                const r = cancel;
                setCancel(null);
                if (r)
                  void perform(`cancel:${r.id}`, () =>
                    cancelRequest(connection, r.id),
                  );
              }}
            >
              {t("requests.cancel.confirm")}
            </Button>
          </div>
        </DialogContent>
      </Dialog>
    </DashboardPage>
  );
}
