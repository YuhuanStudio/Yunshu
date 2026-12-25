import { ModelPicker } from "./LazyModelPicker";
import { PageHead } from "./PageHead";
import { ModelInline } from "./ModelName";
import {
  prefixHit,
  prefixHitWindow,
  ttftSummary,
  ttftWindow,
} from "./request-kpi";
import { gbTotalText } from "./byte-format";
import { LiveNumber } from "./LiveNumber";
import {
  AnimatedNumber,
  Button,
  Card,
  EmptyState,
  EmptyValue,
  HeldText,
  HugWidth,
  mayAnimate,
  MetricChartGroup,
  ScrollFade,
  SegmentedBar,
  SegmentedTray,
  Skeleton,
  SkeletonSwap,
  Sparkline,
  StatusIndicator,
  Table,
  toast,
  Tbody,
  Td,
  Th,
  Thead,
  Tr,
} from "@yuhuanowo/yunui";
import { rangeSeconds, sinceStartId, useRangeHistory } from "./useRangeHistory";
import type {
  MetricBand,
  MetricMarker,
  MetricSeries,
} from "@yuhuanowo/yunui/charts";
import { PrefillBar } from "./PrefillBar";
import { useFlip } from "./motion/flip";
import { useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import {
  ArrowRight,
  Check,
  Copy,
  Download,
  Gauge,
  HardDrive,
  Link2,
  Pause,
  Play,
  RefreshCw,
  Server,
  Stethoscope,
  Timer,
  Zap,
} from "lucide-react";
import {
  CodeBlock,
  DashboardPage,
  DetailList,
  DetailRow,
  HoverRow,
  SectionRow,
  StatCard,
  StatGrid,
} from "@yuhuanowo/yunui/patterns";
import { ChartCard, SeriesChart } from "./AnalyticsPanels";
import { has, t, tr, useLocale } from "./i18n/index.ts";
import { chartRows, windowPoints } from "./series";
import { activity, totalsFrom, waitingPart } from "./engineView";
import { isCalm } from "./outage-view";
import {
  FoldSection,
  HealthLine,
  NoValue,
  SpeedPair,
  StateStrip,
  TotalsLine,
} from "./OverviewParts";
import { ResumeServing } from "./ResumeServing";
import { useSignals } from "./signals";
import { cancelRequest, type Connection, type RequestRow } from "./api";
import {
  buildIntegrations,
  neverConfigured,
  serviceRoot,
} from "./integrations";
import {
  clock,
  elapsed,
  fixed,
  modelLabel,
  number,
  phaseDot,
  Slot,
  sizeGb,
  StaleStamp,
  supportsChat,
  runsAlone,
  type Engine,
  StatValue,
} from "./ui";
import { lazyPart } from "./lazy-page";
import { formatMs } from "./duration";
import { phaseDurations } from "./request-phases";
import { HostPanel } from "./HostPanel";
import { ModelsActivity } from "./ModelsActivity";
import { routeHref } from "./route";
import { ModelsChart } from "./ModelsChart";
import { familyOfKind, shownKind } from "./model-activity";
import { parseMemory } from "./model-activity.ts";
import { useHostTelemetry } from "./host-hook";
import { NUM_CELL, TABLE_CLASS } from "./table-classes";
import { copyText } from "./secure-context.ts";
// Color follows the entity: decode is slot 1 and prefill slot 2 on every chart of the page; context
// series (the sum, the reserve pool) are the de-emphasis gray.
const memorySeries = (): MetricSeries[] => [
  { key: "active", label: t("overview.series.active") },
  { key: "cache", label: t("overview.series.pool"), muted: true },
];
const requestSeries = (): MetricSeries[] => [
  {
    key: "decodeRequests",
    label: t("overview.series.decode"),
    color: "var(--chart-1)",
    raw: true,
  },
  {
    key: "prefillRequests",
    label: t("overview.series.prefill"),
    color: "var(--chart-2)",
    raw: true,
  },
  {
    key: "queued",
    label: t("overview.series.queued"),
    color: "var(--chart-3)",
    raw: true,
  },
  {
    key: "requests",
    label: t("overview.series.all"),
    muted: true,
    raw: true,
  },
];
const rateSeries = () => {
  const decode: MetricSeries = {
    key: "decode",
    label: t("overview.series.decodeLive"),
    color: "var(--chart-1)",
    band: { lo: "decodeLo", hi: "decodeHi" },
  };
  const prefill: MetricSeries = {
    key: "prefill",
    label: t("overview.series.prefillLive"),
    color: "var(--chart-2)",
    band: { lo: "prefillLo", hi: "prefillHi" },
  };
  return { decode: [decode], prefill: [prefill], both: [decode, prefill] };
};
const formatNumber = (value: number) => number(value);
const formatCount = (value: number) => number(value, 0);
const LANES_SHOWN = 5;
/** Room for three lanes of 4 rem (+1 px divider) and the head of a fourth, about as high as the chart beside them. It is
 *  always there; a fourth and fifth request show their head and are reached by scrolling, so a burst never moves the page. */
const LANES_ROOM = 3;
const LANE_AREA_PX = LANES_ROOM * 65 + 32;

/**
 * The lane list in start order with room for `n`: a request joins at the end, an ended one fades in
 * place for `ms` and is then removed, and the rows below glide up (FLIP, see useFlip). The area is
 * always `n` rows tall, so nothing around it moves, and a lone request is always the first row.
 */
type LaneSlot = { row: RequestRow; until: number; appear: boolean | null };
/** A lane fades in and out only while the screen is calm (BurstGovernor); in a burst it is drawn and dropped in place. */
const StarterModels = lazyPart(() => import("./StarterModels"));

function useLaneSlots(
  rows: readonly RequestRow[],
  n: number,
  ms = 260,
): ({ row: RequestRow; leaving: boolean; appear: boolean } | null)[] {
  const [, bump] = useState(0);
  const list = useRef<LaneSlot[]>([]);
  const opened = useRef(Date.now());
  const now = Date.now();
  const byId = new Map(rows.map((r) => [r.request_id, r]));
  list.current = list.current.flatMap((cur) => {
    const fresh = byId.get(cur.row.request_id);
    if (fresh) return [{ row: fresh, until: 0, appear: cur.appear }];
    if (cur.until === 0) {
      if (!mayAnimate()) return [];
      setTimeout(() => bump((x) => x + 1), ms + 20);
      return [{ row: cur.row, until: now + ms, appear: cur.appear }];
    }
    return cur.until > now ? [cur] : [];
  });
  const placed = new Set(list.current.map((x) => x.row.request_id));
  const waiting = rows
    .filter((r) => !placed.has(r.request_id))
    .sort((a, b) => b.elapsed_s - a.elapsed_s);
  for (const r of waiting)
    list.current.push({ row: r, until: 0, appear: null });
  // Decided when the lane is first drawn (a request waiting for a free lane has not appeared yet).
  // What the page opened with is the baseline, not an arrival: it neither animates nor counts as a burst.
  const baseline = Date.now() - opened.current < 2000;
  for (const x of list.current.slice(0, n))
    x.appear ??= !baseline && mayAnimate();
  const shown = list.current.slice(0, n).map((x) => ({
    row: x.row,
    leaving: x.until > 0,
    appear: x.appear === true,
  }));
  return [...shown, ...Array.from({ length: n - shown.length }, () => null)];
}

function RequestLane({
  row,
  leaving,
  appear,
  connection,
}: {
  row: RequestRow;
  connection: Connection;
  leaving?: boolean;
  appear?: boolean;
}) {
  useLocale();
  const phase = String(row.phase);
  const prompt = row.prompt_tokens ?? 0,
    cached = row.cached_tokens ?? 0;
  const spent = phase === "decode" ? phaseDurations(row as never) : null;
  const progress =
    phase === "prefill" || phase === "starting"
      ? (row.percent ??
        (prompt > 0 && row.processed_tokens != null
          ? (row.processed_tokens / prompt) * 100
          : null))
      : null;
  return (
    <li
      className="live-slot h-16"
      data-flip={row.request_id}
      data-leaving={leaving ? "" : undefined}
      aria-hidden={leaving ? true : undefined}
    >
      <div className="live-row-inner">
        <div
          className={`${appear ? "live-appear " : ""}grid h-16 grid-cols-[minmax(0,1fr)_auto] grid-rows-[1.25rem_1rem] content-center items-center gap-x-4 gap-y-1 max-sm:gap-y-2`}
        >
          <div className="flex min-w-0 items-center gap-2.5">
            <StatusIndicator className="shrink-0" status={phaseDot(phase)} />
            <Slot ch={7} className="shrink-0 text-sm font-medium">
              {/* i18n-keys: overview.phase. */}
              {has(`overview.phase.${phase}`)
                ? tr(`overview.phase.${phase}`)
                : phase}
            </Slot>
            <span
              title={row.request_id}
              className="hidden min-w-[10ch] max-w-[7rem] shrink truncate font-mono text-xs text-muted-foreground sm:block"
            >
              {row.request_id}
            </span>
            {row.model && (
              <span className="hidden min-w-[9rem] flex-1 text-xs text-muted-foreground sm:inline-flex">
                <ModelInline id={row.model} />
              </span>
            )}
          </div>
          <div className="flex shrink-0 items-center gap-2 text-xs tabular-nums text-muted-foreground sm:gap-4">
            <Slot ch={11} align="right">
              {phase === "decode" ? (
                <LiveNumber
                  value={row.completion_tokens ?? null}
                  jumpKey={row.request_id}
                />
              ) : (
                number(prompt, 0)
              )}{" "}
              tok
            </Slot>
            <span className="hidden sm:block">
              <Slot ch={13} align="right" className="text-foreground">
                {(row.tokens_per_second != null || phase === "decode") && (
                  <LiveNumber
                    value={row.tokens_per_second ?? null}
                    format={(v) => fixed(v)}
                    jumpKey={row.request_id + phase}
                  />
                )}
                {row.tokens_per_second == null
                  ? phase === "prefill" || phase === "starting"
                    ? t("overview.lane.prefilling")
                    : ""
                  : " tok/s"}
              </Slot>
            </span>
            <span className="hidden sm:block">
              <Slot ch={7} align="right">
                {elapsed(row.elapsed_s)}
              </Slot>
            </span>
            {!leaving && (
              <Button
                size="sm"
                variant="secondary"
                // on a phone the line under the row is close: the button stays within it
                className="max-sm:h-6"
                aria-label={t("overview.lane.cancel")}
                onClick={() => {
                  void cancelRequest(connection, row.request_id).then(
                    () => toast.success(t("errors.operation.cancelSent")),
                    () => toast.error(t("overview.lane.cancelFailed")),
                  );
                }}
              >
                {t("overview.lane.cancel")}
              </Button>
            )}
          </div>
          {progress != null ? (
            <div className="col-span-2 flex h-4 items-center gap-3">
              <PrefillBar row={row} className="h-1 min-w-0 flex-1" />
              <Slot
                ch={22}
                align="right"
                className="shrink-0 text-xs text-muted-foreground"
              >
                {cached > 0 && (
                  <HeldText
                    text={t("overview.prefill.cached", {
                      n: number(cached, 0),
                    })}
                  />
                )}
              </Slot>
            </div>
          ) : phase === "queued" && row.queue_position != null ? (
            <p className="col-span-2 truncate text-xs text-muted-foreground">
              {t("overview.lane.waiting", {
                ahead: number(row.queue_position, 0),
              })}
            </p>
          ) : spent ? (
            <p className="col-span-2 truncate text-xs tabular-nums text-muted-foreground">
              {t("overview.lane.phases", {
                queue: formatMs(spent.queueMs),
                prefill: formatMs(spent.prefillMs),
                cached:
                  spent.cachedPct == null
                    ? "—"
                    : `${number(spent.cachedPct, 0)}%`,
              })}
            </p>
          ) : phase !== "prefill" && cached > 0 && prompt > 0 ? (
            <p className="col-span-2 truncate text-xs tabular-nums text-muted-foreground">
              {t("overview.lane.prefixHit", {
                cached: number(cached, 0),
                prompt: number(prompt, 0),
              })}
            </p>
          ) : (
            <div className="col-span-2 h-4" />
          )}
        </div>
      </div>
    </li>
  );
}

function savedBaseUrl(): string | null {
  try {
    return localStorage.getItem("yunshu.console.url");
  } catch {
    return null;
  }
}

function QuickAction({
  icon,
  title,
  caption,
  onClick,
}: {
  icon: ReactNode;
  title: string;
  caption: string;
  onClick: () => void;
}) {
  return (
    // One outline: the row fills the card (no inner rounded fill inside the card's own border), the
    // focus ring is the card's, and a press nudges the whole card.
    <Card className="min-w-0 overflow-hidden p-0 transition-[box-shadow,transform] duration-(--dur-fast) ease-out has-[:focus-visible]:ring-2 has-[:focus-visible]:ring-(--border-strong) active:scale-[0.99] motion-reduce:transition-none motion-reduce:active:scale-100">
      <HoverRow
        onClick={onClick}
        className="flex w-full items-center gap-3 rounded-none px-4 py-4 text-left focus-visible:ring-0"
      >
        <span className="text-muted-foreground">{icon}</span>
        <span className="min-w-0 flex-1">
          <span className="block truncate text-sm font-medium">{title}</span>
          <span className="block truncate text-xs text-muted-foreground">
            {caption}
          </span>
        </span>
        <ArrowRight size={14} className="shrink-0 text-muted-foreground/60" />
      </HoverRow>
    </Card>
  );
}

export function Dashboard({
  engine,
  connection,
  navigate,
}: {
  engine: Engine;
  connection: Connection;
  navigate: (page: string, id?: string | null) => void;
}) {
  useLocale();
  const [range, setRange] = useState("15m"),
    [metric, setMetric] = useState("decode"),
    [heroMetric, setHeroMetric] = useState("decode"),
    [heroWindow, setHeroWindow] = useState("60"),
    [table, setTable] = useState(false),
    [copied, setCopied] = useState<string | null>(null);
  const status = engine.status,
    online = engine.phase === "online";
  const { verdict, recent: recentRequests } = useSignals();
  // Offline with data on screen: the numbers stop moving, so they are dimmed and stamped.
  const stale = engine.phase === "offline" && status != null;
  const dim = stale ? "opacity-60" : "";
  // "Since start" is a window as long as the engine has been up; everything else is a preset.
  const rangeId = range === "start" ? sinceStartId(status?.uptime_s) : range;
  const end = engine.updatedAt ?? Date.now(),
    start = end - rangeSeconds(rangeId) * 1000;
  // Charts read the slim series (engine history first, then live polls). The
  // window is a binary-search slice and the chart gets at most 300 rows.
  // Up to an hour the live series (backfilled from the console's history on open) is the source;
  // 6 h to 30 d come straight from the recorded history, gaps included.
  const longRange = useRangeHistory(
    connection,
    rangeId,
    engine.status?.console_process === true,
  );
  const livePoints = useMemo(
    () => windowPoints(engine.series, start, end),
    [engine.series, start, end],
  );
  const points = longRange.active ? longRange.points : livePoints;
  const rangeMs = rangeSeconds(rangeId) * 1000;
  // A line breaks where samples are further apart than a few of this range's own steps.
  const rangeGapMs = Math.max(12_000, (longRange.resolutionS ?? 0) * 3_000);
  const data = useMemo(() => chartRows(points), [points]);
  const heroSpanMs = Number(heroWindow) * 1000;
  const heroNarrow = useMemo(
    () => windowPoints(engine.series, end - Math.max(300_000, heroSpanMs), end),
    [engine.series, end, heroSpanMs],
  );
  // Right after a restart the window can hold no sample at all; the console's record is still there,
  // so show the last 15 minutes (and say so) instead of an empty chart.
  const heroWiden =
    heroNarrow.filter((p) => !p.gap).length < 2 &&
    windowPoints(engine.series, end - 900_000, end).filter((p) => !p.gap)
      .length >= 2;
  const heroPoints = useMemo(
    () =>
      heroWiden ? windowPoints(engine.series, end - 900_000, end) : heroNarrow,
    [heroWiden, heroNarrow, engine.series, end],
  );
  const heroMark = engine.restarts
    .filter((m) => m.at >= end - (heroWiden ? 900_000 : heroSpanMs))
    .at(-1);
  const rates = rateSeries();
  const throughputSeries = rates[metric as keyof typeof rates];
  const busy = (engine.status?.requests.active ?? 0) > 0;
  const last = status?.last;
  // Engine boundaries inside a window become hairlines on the charts: a restart is drawn, never bridged.
  const marksIn = (from: number, to: number): MetricMarker[] =>
    engine.restarts
      .filter((m) => m.at >= from && m.at <= to)
      .map((m) => ({
        x: m.at,
        kind:
          m.kind === "restarted"
            ? "restart"
            : m.kind === "away"
              ? "away"
              : "switch",
        label: t(
          m.kind === "restarted"
            ? "overview.chart.markRestarted"
            : m.kind === "away"
              ? "overview.chart.markAway"
              : "overview.chart.markSwitched",
        ),
      }));
  const perfMarks = marksIn(start, end);
  const memTotal = status?.memory.total_gb ?? null;
  // Thresholds are quiet background bands, shown only where the axis reaches them.
  const memBands: MetricBand[] =
    memTotal != null && memTotal > 0
      ? [
          {
            from: memTotal * 0.8,
            to: memTotal * 0.92,
            tone: "warning",
            label: t("overview.memory.warn"),
          },
          {
            from: memTotal * 0.92,
            to: memTotal,
            tone: "error",
            label: t("overview.memory.critical"),
          },
        ]
      : [];
  const items = status?.requests.items ?? [];
  const lanes = useLaneSlots(items, LANES_SHOWN);
  const laneRef = useRef<HTMLUListElement>(null);
  useFlip(laneRef);
  const hostState = useHostTelemetry(connection, online);
  const hostShown =
    !!hostState.host &&
    hostState.host !== "unsupported" &&
    !!hostState.host.telemetry;
  const memory = status?.memory;
  const loaded = (status?.models ?? []).filter((m) => m.loaded);
  // Weights of every loaded model: measured per model when the engine reports it, else the size estimate.
  const weightsGb = loaded.reduce(
    (sum, m) =>
      sum +
      ((parseMemory(m)?.weightsBytes ?? null) != null
        ? parseMemory(m)!.weightsBytes! / 2 ** 30
        : (m.size_gb ?? 0)),
    0,
  );
  // Trends compare the later half of this window's samples with the earlier half.
  const observed = useMemo(
    () => engine.finished.filter((r) => r.firstObservedAt >= start),
    [engine.finished, start],
  );
  const totals = useMemo(() => totalsFrom(engine.finished), [engine.finished]);
  // Prefix reuse: the same definition and window as the Requests page (request-kpi.ts), over the
  // finished requests the console holds, so the two pages can never show different numbers.
  const hit = useMemo(
    () =>
      prefixHit(
        [...recentRequests.rows].sort((a, b) => (a.t ?? 0) - (b.t ?? 0)),
      ),
    [recentRequests.rows],
  );
  // Same definition and rows as the Requests page, so the two pages show one number.
  const ttft = useMemo(
    () => ttftSummary(recentRequests.rows),
    [recentRequests.rows],
  );
  const heroData = useMemo(() => chartRows(heroPoints), [heroPoints]);
  /** Nothing has run and nothing runs: no lane, no finished request, no sample above zero. */
  const quiet =
    online &&
    lanes.every((l) => !l) &&
    !totals &&
    !heroData.some((p) => p.values.decode || p.values.prefill);
  // Idle sparkline only when the last five minutes actually carried decode traffic.
  const recent = heroData.some((p) => {
    const v = p.values.decode;
    return typeof v === "number" && Number.isFinite(v) && v !== 0;
  });
  const baseUrl = serviceRoot(connection.baseUrl);
  const chatLoaded = loaded.filter(supportsChat);
  const [quickChoice, setQuickChoice] = useState("");
  const quickModel =
    chatLoaded.find((m) => m.id === quickChoice)?.id ??
    (chatLoaded[0] ?? loaded[0])?.id ??
    "";
  const curl =
    buildIntegrations(baseUrl, quickModel).find((i) => i.id === "curl")?.code ??
    "";
  const copy = (id: string, text: string) => {
    void copyText(text).then(
      () => {
        setCopied(id);
        setTimeout(() => setCopied((c) => (c === id ? null : c)), 2000);
      },
      () => undefined,
    );
  };
  const chooseRange = (next: string) => setRange(next);
  function exportData() {
    const rows = engine.history.filter((s) => s.at >= start && s.at <= end);
    // The CSV writer loads on the first export, not with the page.
    void import("./observation-csv").then(({ observationCsv }) => {
      const url = URL.createObjectURL(
          new Blob([observationCsv(rows)], { type: "text/csv;charset=utf-8" }),
        ),
        a = document.createElement("a");
      a.href = url;
      a.download = `yunshu-observations-${range}.csv`;
      a.click();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
    });
  }
  // First-run onboarding only when nothing was ever configured or the token is
  // refused. A restart (502, refused, timeout) keeps the skeleton and the banner.
  // A refused token on a console that was configured keeps the page: the shell
  // shows the banner with a token prompt in place (App.tsx).
  const firstRun = neverConfigured(
    savedBaseUrl(),
    connection.baseUrl,
    location.origin,
  );
  // A console following engines (--engine auto) is always configured: its own address is the connection.
  if (
    !status &&
    firstRun &&
    engine.outage.kind === "none" &&
    (engine.phase === "unauthorized" || engine.phase === "offline")
  )
    return (
      <DashboardPage width="7xl" data-testid="overview">
        <PageHead
          title={t("overview.page.title")}
          description={t("overview.page.descConnect")}
        />
        <Card className="p-4">
          <EmptyState
            size="inline"
            icon={<Server size={22} strokeWidth={1.5} />}
            title={t("overview.connect.title")}
            description={t("overview.connect.desc")}
            action={
              <Button onClick={() => navigate("settings")}>
                {t("overview.connect.action")}
                <ArrowRight size={14} />
              </Button>
            }
          />
          <ol className="mt-4 grid gap-4 sm:grid-cols-3">
            {(["1", "2", "3"] as const).map((n) => (
              <li key={n}>
                <span className="text-xs tabular-nums text-muted-foreground">
                  {`0${n}`}
                </span>
                <h2 className="yunui-section-title mt-2 text-base font-semibold">
                  {tr(`overview.connect.step${n}.title`)}
                </h2>
                <p className="mt-1 text-caption">
                  {tr(`overview.connect.step${n}.desc`)}
                </p>
              </li>
            ))}
          </ol>
        </Card>
        <SectionRow title={t("overview.connect.curl")} />
        <CodeBlock code={curl} language="bash" filename={baseUrl} />
      </DashboardPage>
    );
  // Several loaded models are the point of the page for a multi-model engine: they sit under the live card,
  // not below the charts and the quick actions.
  const modelsFirst = (status?.models.filter((m) => m.loaded).length ?? 0) > 1;
  const modelsSection = (
    <FoldSection title={t("overview.models.title")}>
      <SectionRow
        title={t("overview.models.title")}
        action={
          <Button size="sm" variant="ghost" onClick={() => navigate("models")}>
            {t("overview.models.library")}
            <ArrowRight size={13} />
          </Button>
        }
      />
      {status?.models.some(runsAlone) ? (
        <ModelsActivity
          status={status}
          onOpen={(id) => navigate("models", id)}
          onAct={
            online
              ? (id, action) => {
                  location.hash = routeHref("models", { action, model: id });
                }
              : undefined
          }
        />
      ) : (
        <Card className="min-w-0 p-0">
          <p className="px-5 py-5 text-sm text-muted-foreground sm:px-6">
            {status
              ? t("overview.models.none")
              : t("overview.models.connectFirst")}
          </p>
        </Card>
      )}
    </FoldSection>
  );

  return (
    <DashboardPage width="7xl" data-testid="overview">
      <PageHead
        title={t("overview.page.title")}
        description={t("overview.page.desc")}
        actions={[
          {
            key: "pause",
            icon: engine.polling ? <Pause size={13} /> : <Play size={13} />,
            label: engine.polling
              ? t("overview.actions.pause")
              : t("overview.actions.resume"),
            onSelect: () => engine.setPolling(!engine.polling),
          },
          {
            key: "refresh",
            icon: <RefreshCw size={13} />,
            label: t("overview.actions.refresh"),
            onSelect: () => void engine.refresh(),
          },
          {
            key: "test",
            primary: true,
            emphasis: true,
            icon: <Play size={13} />,
            label: t("overview.actions.test"),
            disabled:
              !online ||
              !status?.models.some(
                (model) => model.loaded && supportsChat(model),
              ),
            onSelect: () => navigate("playground"),
          },
        ]}
      />
      <StaleStamp engine={engine} />
      {/* A machine with no model starts here. */}
      {online && status && !status.models.some(runsAlone) && (
        <StarterModels connection={connection} />
      )}
      {/* One status block: verdict and version on top, the phase pipeline under it. */}
      <div className={dim} data-stale={stale ? "true" : undefined}>
        <StateStrip
          status={status ?? null}
          header={
            <div className="flex flex-wrap items-center justify-between gap-x-5 gap-y-1">
              <HealthLine
                verdict={verdict}
                checking={!status}
                away={
                  online || !isCalm(engine.outage.kind)
                    ? null
                    : engine.outage.kind === "paused"
                      ? "paused"
                      : "reconnecting"
                }
                navigate={navigate}
                resume={<ResumeServing connection={connection} />}
              />
              <p className="flex flex-wrap items-center gap-x-3 gap-y-1 text-xs tabular-nums text-muted-foreground">
                {(!online || (status && status.state !== "running")) && (
                  <StatusIndicator
                    status={online ? "away" : "offline"}
                    // the health line above already says "Paused" / "Reconnecting": a phone says it once
                    className={
                      !online && isCalm(engine.outage.kind)
                        ? "max-sm:hidden"
                        : undefined
                    }
                  >
                    <span className="text-foreground">
                      {online
                        ? status && has(`diagnostics.state.${status.state}`)
                          ? // i18n-keys: diagnostics.state.
                            tr(`diagnostics.state.${status.state}`)
                          : (status?.state ?? t("overview.status.connected"))
                        : engine.phase === "connecting"
                          ? t("overview.status.connecting")
                          : engine.outage.kind === "paused"
                            ? t("overview.health.paused")
                            : isCalm(engine.outage.kind)
                              ? t("overview.health.reconnecting")
                              : t("overview.status.offline")}
                    </span>
                  </StatusIndicator>
                )}
                {status?.version && <span>Yunshu {status.version}</span>}
                {status && (
                  <span>
                    {t("overview.status.uptime", {
                      t: elapsed(status.uptime_s),
                    })}
                  </span>
                )}
                <span>
                  {engine.updatedAt
                    ? t("overview.status.updated", {
                        t: clock(engine.updatedAt),
                      })
                    : t("overview.status.waiting")}
                </span>
                {!engine.polling && <span>{t("overview.status.paused")}</span>}
              </p>
            </div>
          }
        />
      </div>

      {/* Offline or refused: the banner says why; four empty placeholder cards would only add blank space.
          While connecting, the skeleton cross-fades into the cards in the same grid cell (no pop, no shift). */}
      {status || engine.phase === "connecting" ? (
        <SkeletonSwap
          ready={status != null}
          skeleton={
            <StatGrid data-stat-grid="">
              {[0, 1, 2, 3].map((i) => (
                <Skeleton key={i} className="h-[104px] w-full rounded-lg" />
              ))}
            </StatGrid>
          }
        >
          {status && (
            <>
              {status.models.some(
                (m) => m.loaded && familyOfKind(shownKind(m)) !== "text",
              ) && (
                <p
                  className="mb-2 text-xs text-muted-foreground"
                  data-testid="stats-scope"
                >
                  {t("overview.stats.scope")}
                </p>
              )}
              <div
                className={`grid grid-cols-2 gap-2 sm:gap-3 xl:grid-cols-5 max-sm:[&>:last-child]:col-span-2 ${dim}`}
                data-testid="overview-stats"
                data-stat-grid=""
              >
                <SpeedPair status={status} />
                <StatCard
                  compact
                  valueFirst
                  icon={Timer}
                  label={t("overview.stats.ttft")}
                  value={
                    <span title={t("overview.tip.ttft")}>
                      {ttft.median == null ? (
                        <NoValue testId="ttft-none" />
                      ) : (
                        <StatValue text={formatMs(ttft.median)} />
                      )}
                    </span>
                  }
                  subtext={
                    ttft.median == null
                      ? t("overview.stats.noneYet")
                      : ttftWindow(
                          ttft,
                          recentRequests.supported === true,
                          formatMs,
                        )
                  }
                />
                <StatCard
                  compact
                  valueFirst
                  icon={Gauge}
                  label={t("overview.stats.prefixRate")}
                  value={
                    <span
                      title={
                        hit.pct === 0
                          ? `${t("overview.tip.hit")} ${t("overview.tip.hitZero")}`
                          : t("overview.tip.hit")
                      }
                    >
                      {hit.pct == null ? (
                        <NoValue testId="hit-none" />
                      ) : (
                        `${number(hit.pct, 0)}%`
                      )}
                    </span>
                  }
                  subtext={
                    hit.pct == null
                      ? t("overview.stats.noneYet")
                      : prefixHitWindow(hit, recentRequests.supported === true)
                  }
                />
                <StatCard
                  compact
                  valueFirst
                  icon={HardDrive}
                  label={t("overview.stats.metal")}
                  value={
                    <HugWidth>
                      <span
                        className="tabular-nums"
                        title={t("overview.tip.metal")}
                      >
                        <LiveNumber
                          value={memory?.active_gb ?? null}
                          digits={1}
                        />
                      </span>
                      <span className="ml-1 text-xs font-normal text-muted-foreground">
                        GB
                      </span>
                    </HugWidth>
                  }
                  subtext={t("overview.stats.metalSub", {
                    total: number(memory?.total_gb),
                    peak: number(memory?.peak_gb),
                  })}
                />
              </div>
            </>
          )}
        </SkeletonSwap>
      ) : null}

      {/* Live: what the engine is doing right now. Idle collapses to one compact card. */}
      <Card
        className={`relative grid min-w-0 overflow-hidden p-0 lg:grid-cols-[minmax(0,5fr)_minmax(0,7fr)] ${dim}`}
        data-testid="live-panel"
        data-quiet={quiet ? "true" : undefined}
      >
        {/* Before the first request both halves would say "nothing": one line says it, in the room they will need. */}
        {quiet && (
          <div className="absolute inset-0 grid place-items-center">
            <EmptyState
              size="inline"
              icon={<Zap size={22} />}
              title={t("overview.live.quiet")}
              description={t("overview.live.quietNote")}
            />
          </div>
        )}
        <div
          className={`flex min-w-0 flex-col justify-between gap-5 p-4 max-lg:order-2 ${quiet ? "invisible max-lg:hidden" : ""}`}
        >
          <div className="min-w-0">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <p className="text-xs text-muted-foreground">
                {heroMetric === "decode"
                  ? t("overview.hero.decode")
                  : t("overview.hero.prefill")}
              </p>
              <div className="flex items-center gap-2">
                <SegmentedTray
                  aria-label={t("overview.hero.window")}
                  value={heroWindow}
                  onChange={setHeroWindow}
                  options={[
                    { value: "60", label: t("overview.hero.window60") },
                    { value: "300", label: t("overview.hero.window300") },
                  ]}
                />
                <SegmentedTray
                  aria-label={t("overview.hero.metric")}
                  value={heroMetric}
                  onChange={setHeroMetric}
                  options={[
                    { value: "decode", label: t("overview.series.decode") },
                    { value: "prefill", label: t("overview.series.prefill") },
                  ]}
                />
              </div>
            </div>
            {(heroMark || heroWiden) && (
              <p
                className="mt-1 text-xs text-muted-foreground"
                data-testid="hero-boundary"
              >
                {[
                  heroWiden ? t("overview.hero.widened") : "",
                  heroMark
                    ? t(
                        heroMark.kind === "switched"
                          ? "overview.hero.switched"
                          : heroMark.kind === "away"
                            ? "overview.hero.away"
                            : "overview.hero.restarted",
                        { time: clock(heroMark.at) },
                      )
                    : "",
                ]
                  .filter(Boolean)
                  .join(" · ")}
              </p>
            )}
            <SeriesChart
              busy={busy}
              className="mt-3"
              data={heroData}
              series={rates[heroMetric as "decode" | "prefill"]}
              height={150}
              idleLabel={t("overview.chart.quiet")}
              ariaLabel={
                heroMetric === "decode"
                  ? t("overview.hero.ariaDecode")
                  : t("overview.hero.ariaPrefill")
              }
              formatX={clock}
              formatY={formatNumber}
              maxGap={12000}
              liveWindowMs={heroWiden ? 900_000 : heroSpanMs}
              smoothed
              tools={{ smooth: true }}
              markers={marksIn(end - (heroWiden ? 900_000 : heroSpanMs), end)}
            />
          </div>
        </div>
        <div
          className={`flex min-w-0 flex-col gap-3 p-4 max-lg:order-1 ${quiet ? "invisible" : ""}`}
        >
          <div className="flex items-center justify-between gap-3">
            <h2 className="yunui-section-title text-base font-semibold">
              {t("overview.active.title")}
              {status && (
                <span className="ml-2 text-muted-foreground tabular-nums">
                  {number(activity(status).counts.active, 0)}
                  {waitingPart(status.requests.waiting)}
                </span>
              )}
            </h2>
            <div className="flex items-center gap-3 text-xs text-muted-foreground">
              <Slot ch={14} align="right">
                {status
                  ? t("overview.active.window", {
                      s: number(status.throughput.window_s ?? 60, 0),
                      n: number(status.throughput.requests, 0),
                    })
                  : ""}
              </Slot>
              <Button
                size="sm"
                variant="ghost"
                onClick={() => navigate("requests")}
              >
                {t("overview.active.all")}
                <ArrowRight size={13} />
              </Button>
            </div>
          </div>
          {/* Reserved space: requests come and go inside it, nothing below moves. */}
          <ScrollFade
            className="relative overflow-y-auto"
            // offline there are no lanes to reserve room for, but the empty-state line below still needs its own row
            style={{ height: online ? LANE_AREA_PX : 44 }}
          >
            <ul
              className="divide-y divide-border/60 [&>li:has(+li[aria-hidden])]:border-b-0 [&>li[aria-hidden]]:border-0"
              data-live-list=""
              ref={laneRef}
            >
              {lanes.map((lane, i) =>
                !online && lanes.every((l) => !l) ? null : lane ? (
                  <RequestLane
                    key={`slot-${i}`}
                    row={lane.row}
                    connection={connection}
                    leaving={lane.leaving}
                    appear={lane.appear}
                  />
                ) : i < LANES_ROOM ? (
                  <li key={`slot-${i}`} className="h-16" aria-hidden />
                ) : null,
              )}
            </ul>
            {lanes.every((l) => !l) && (
              <p className="absolute inset-x-0 top-0 py-3 text-xs tabular-nums text-muted-foreground">
                {memory?.cache_gb
                  ? t("overview.active.idleDescPool", {
                      gb: number(memory.cache_gb),
                    })
                  : t("overview.active.idleDesc")}
              </p>
            )}
          </ScrollFade>
          <TotalsLine totals={totals} />
        </div>
      </Card>

      {modelsFirst && modelsSection}

      {hostShown && (
        <FoldSection title={t("overview.host.title")}>
          <HostPanel state={hostState} now={Date.now()} />
        </FoldSection>
      )}

      <FoldSection title={t("overview.quick.title")}>
        <SectionRow title={t("overview.quick.title")} />
        <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
          <QuickAction
            icon={<Play size={18} strokeWidth={1.5} />}
            title={t("overview.quick.prompt.title")}
            caption={t("overview.quick.prompt.caption")}
            onClick={() => navigate("playground")}
          />
          <QuickAction
            icon={<HardDrive size={18} strokeWidth={1.5} />}
            title={t("overview.quick.load.title")}
            caption={t("overview.quick.load.caption")}
            onClick={() => navigate("models")}
          />
          <QuickAction
            icon={
              copied === "url" ? (
                <Check size={18} strokeWidth={1.5} />
              ) : (
                <Link2 size={18} strokeWidth={1.5} />
              )
            }
            title={
              copied === "url"
                ? t("overview.quick.url.copied")
                : t("overview.quick.url.title")
            }
            caption={`${baseUrl}/v1`}
            onClick={() => copy("url", `${baseUrl}/v1`)}
          />
          <QuickAction
            icon={<Stethoscope size={18} strokeWidth={1.5} />}
            title={t("overview.quick.diag.title")}
            caption={t("overview.quick.diag.caption")}
            onClick={() => navigate("diagnostics")}
          />
        </div>
        {chatLoaded.length > 1 && (
          <div className="flex flex-wrap items-center gap-3">
            <span className="text-sm text-muted-foreground">
              {t("overview.quick.snippetModel")}
            </span>
            <ModelPicker
              label={t("overview.quick.snippetModel")}
              models={chatLoaded}
              value={quickModel}
              onChange={setQuickChoice}
              className="w-72 max-w-full"
            />
          </div>
        )}
        <CodeBlock code={curl} language="bash" filename="curl" />
      </FoldSection>

      <FoldSection title={t("overview.perf.title")}>
        {/* One crosshair, one zoom window and one time range for every chart below (hover a chart, all read that moment). */}
        <MetricChartGroup>
          <div className={`space-y-6 ${dim}`}>
            <SectionRow
              title={t("overview.perf.title")}
              action={
                <div className="flex flex-wrap items-center gap-2">
                  <SegmentedTray
                    aria-label={t("overview.perf.range")}
                    value={range}
                    onChange={chooseRange}
                    options={[
                      { value: "15m", label: t("overview.perf.range15m") },
                      { value: "1h", label: t("overview.perf.range1h") },
                      { value: "6h", label: t("overview.perf.range6h") },
                      { value: "24h", label: t("overview.perf.range24h") },
                      { value: "7d", label: t("overview.perf.range7d") },
                      { value: "30d", label: t("overview.perf.range30d") },
                      { value: "start", label: t("overview.perf.rangeStart") },
                    ]}
                  />
                  <Button
                    size="sm"
                    variant="ghost"
                    disabled={!points.length}
                    onClick={exportData}
                  >
                    <Download size={13} />
                    {t("overview.perf.export")}
                  </Button>
                </div>
              }
            />
            <div className="-mt-3 space-y-0.5 text-xs tabular-nums text-muted-foreground">
              <p>
                {engine.historyFrom != null
                  ? t("overview.perf.noteEngine", {
                      t: clock(engine.historyFrom),
                      n: points.length,
                    })
                  : t("overview.perf.noteLocal", { n: points.length })}
              </p>
              <p>{t("overview.chart.scrub")}</p>
            </div>
            <div className="grid gap-5 xl:grid-cols-[minmax(0,7fr)_minmax(0,5fr)]">
              <ChartCard
                data-testid="throughput-panel"
                title={t("overview.throughput.title")}
                description={t("overview.throughput.desc")}
                action={
                  <SegmentedTray
                    aria-label={t("overview.throughput.metric")}
                    value={metric}
                    onChange={setMetric}
                    options={[
                      { value: "decode", label: t("overview.series.decode") },
                      { value: "prefill", label: t("overview.series.prefill") },
                      {
                        value: "both",
                        label: t("overview.throughput.compare"),
                      },
                    ]}
                  />
                }
              >
                <SeriesChart
                  busy={busy}
                  data={data}
                  series={throughputSeries}
                  height={220}
                  ariaLabel={t("overview.throughput.aria")}
                  formatX={clock}
                  formatY={formatNumber}
                  maxGap={rangeGapMs}
                  liveWindowMs={longRange.active ? undefined : rangeMs}
                  refreshing={longRange.loading}
                  markers={perfMarks}
                  smoothed
                  tools={{ smooth: true, log: true, expand: true }}
                  expandTitle={t("overview.throughput.title")}
                />
                <Button
                  className="mt-2"
                  size="sm"
                  variant="ghost"
                  aria-expanded={table}
                  onClick={() => setTable(!table)}
                >
                  {table
                    ? t("overview.throughput.hideTable")
                    : t("overview.throughput.showTable")}
                </Button>
                {table && (
                  <ScrollFade className="mt-3 max-h-60 overflow-auto">
                    <Table
                      scrollLabel={t("overview.throughput.tableLabel")}
                      className={TABLE_CLASS}
                    >
                      <Thead>
                        <Tr>
                          <Th className="w-full">
                            {t("overview.throughput.colTime")}
                          </Th>
                          <Th
                            className="w-[1%] whitespace-nowrap"
                            align="right"
                          >
                            {t("overview.series.decode")}
                          </Th>
                          <Th
                            className="w-[1%] whitespace-nowrap"
                            align="right"
                          >
                            {t("overview.series.prefill")}
                          </Th>
                          <Th
                            className="w-[1%] whitespace-nowrap"
                            align="right"
                          >
                            {t("overview.models.metalGb")}
                          </Th>
                        </Tr>
                      </Thead>
                      <Tbody>
                        {points.slice(-200).map((p) => (
                          <Tr key={p.at}>
                            <Td className="w-full tabular-nums">
                              {clock(p.at)}
                            </Td>
                            <Td className={NUM_CELL}>{number(p.decode)}</Td>
                            <Td className={NUM_CELL}>{number(p.prefill)}</Td>
                            <Td className={NUM_CELL}>{number(p.memActive)}</Td>
                          </Tr>
                        ))}
                      </Tbody>
                    </Table>
                  </ScrollFade>
                )}
              </ChartCard>
              <ChartCard
                data-testid="memory-panel"
                title={t("overview.stats.metal")}
                description={t("overview.memory.source")}
                action={
                  memory && (
                    <span className="text-xs tabular-nums text-muted-foreground">
                      {t("overview.memory.physical", {
                        gb: number(memory.total_gb),
                      })}
                    </span>
                  )
                }
              >
                {!memory ? (
                  <EmptyValue
                    className="text-base font-semibold"
                    label={<>{t("overview.health.checking")}</>}
                  />
                ) : (
                  <p className="text-2xl font-semibold tabular-nums">
                    <HugWidth>
                      <span className="tabular-nums">
                        {fixed(memory?.active_gb)}
                      </span>
                      <span className="ml-1.5 text-sm font-normal text-muted-foreground">
                        {t("overview.memory.activeOf", {
                          gb:
                            memory?.total_gb != null
                              ? gbTotalText(memory.total_gb)
                              : fixed(memory?.total_gb),
                        })}
                      </span>
                    </HugWidth>
                  </p>
                )}
                {/* the legend wraps to a second line when the numbers get wider: both lines are reserved */}
                <div className="mt-4 min-h-[54px]">
                  <SegmentedBar
                    height={10}
                    total={memory?.total_gb ?? undefined}
                    label={t("overview.memory.barLabel", {
                      active: number(memory?.active_gb),
                      pool: number(memory?.cache_gb),
                    })}
                    segments={[
                      {
                        value: memory?.active_gb ?? 0,
                        tone: "accent",
                        label: t("overview.series.active"),
                      },
                      {
                        value: memory?.cache_gb ?? 0,
                        tone: "neutral",
                        label: t("overview.series.pool"),
                      },
                    ]}
                    marks={
                      memory?.peak_gb
                        ? [
                            {
                              value: memory.peak_gb,
                              label: t("overview.memory.peakMark"),
                            },
                          ]
                        : undefined
                    }
                    legend
                    formatValue={(v) => `${number(v)} GB`}
                  />
                </div>
                <DetailList className="mt-4">
                  <DetailRow
                    label={t("overview.memory.peak")}
                    value={
                      memory
                        ? `${number(memory.peak_gb)} GB`
                        : t("overview.health.checking")
                    }
                  />
                  <DetailRow
                    label={t("overview.memory.weights")}
                    value={
                      loaded.length
                        ? [
                            weightsGb > 0 ? sizeGb(weightsGb) : null,
                            t("overview.memory.weightsCount", {
                              n: loaded.length,
                            }),
                          ]
                            .filter(Boolean)
                            .join(" · ")
                        : status
                          ? "—"
                          : t("overview.health.checking")
                    }
                  />
                </DetailList>
                <SeriesChart
                  busy={busy}
                  className="mt-4"
                  data={data}
                  series={memorySeries()}
                  height={120}
                  ariaLabel={t("overview.memory.aria")}
                  formatX={clock}
                  formatY={formatNumber}
                  maxGap={rangeGapMs}
                  liveWindowMs={longRange.active ? undefined : rangeMs}
                  refreshing={longRange.loading}
                  markers={perfMarks}
                  bands={memBands}
                  tools={{ expand: true }}
                  expandTitle={t("overview.stats.metal")}
                />
              </ChartCard>
            </div>

            <ChartCard
              data-testid="concurrency-panel"
              title={t("overview.concurrency.title")}
              description={t("overview.concurrency.desc")}
            >
              <SeriesChart
                busy={busy}
                data={data}
                series={requestSeries()}
                height={180}
                ariaLabel={t("overview.concurrency.aria")}
                formatX={clock}
                formatY={formatCount}
                maxGap={rangeGapMs}
                liveWindowMs={longRange.active ? undefined : rangeMs}
                refreshing={longRange.loading}
                markers={perfMarks}
                tools={{ expand: true }}
                expandTitle={t("overview.concurrency.title")}
              />
            </ChartCard>
            <ModelsChart
              status={status}
              points={points}
              liveWindowMs={longRange.active ? undefined : rangeMs}
              maxGap={rangeGapMs}
            />
          </div>
        </MetricChartGroup>
      </FoldSection>
      {!modelsFirst && modelsSection}
    </DashboardPage>
  );
}
