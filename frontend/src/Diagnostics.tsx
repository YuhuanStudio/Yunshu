import { detailsLabels } from "./copy-labels.ts";
import { StatCard } from "@yuhuanowo/yunui/patterns";
import { SectionCard } from "@yuhuanowo/yunui/patterns";
import { createElement } from "react";
import { AdminKeyButton } from "./AdminKeyButton";
import { useAdminKeyEpoch } from "./admin-key-hook.ts";
import { activity, waitingPart } from "./engineView";
import { MemoryTakenNotice } from "./MemoryTakenNotice";
import { RestartControl } from "./Service";
import { reloadModel } from "./admin-settings-api";
import { pairText } from "./pair-text.ts";
import { EngineWaits, slowerPaths } from "./EngineWaits";
import { loadFailure } from "./load-failure.ts";
import { pauseText } from "./pause-text.ts";
import { LeaseRows } from "./LeaseRows";
import { ResumeServing } from "./ResumeServing";
import {
  Button,
  Card,
  confirm,
  SegmentedBar,
  StableHeight,
  StateMessage,
  StatusIndicator,
  NavTabs,
} from "@yuhuanowo/yunui";
import { PageHead } from "./PageHead";
import { isCalm } from "./outage-view";
import { memoryPairText } from "./byte-format";
import { MemoryLedger } from "./MemoryLedger";
import { Suspense, useEffect, useRef, useState } from "react";
import { lazyPart } from "./lazy-page";

const JsonView = lazyPart(() =>
  import("@yuhuanowo/yunui/ai").then((m) => ({ default: m.JsonView })),
);
import {
  DashboardPage,
  DataTable,
  DetailList,
  DetailRow,
  Figure,
  GroupLabel,
  SettingRow,
} from "@yuhuanowo/yunui/patterns";
import {
  Activity,
  ScrollText,
  Cpu,
  Database,
  HeartPulse,
  Layers,
  MemoryStick,
  RefreshCw,
  Server,
  Timer,
  type LucideIcon,
} from "lucide-react";
import { ApiError, type Connection, type EngineStatus } from "./api";
import { requestServerJson } from "./management-api";
import { detailText } from "./errors.ts";
import { ByteValue } from "./ByteValue";
import { ModelEntity } from "@yuhuanowo/yunui/model";
import { tableLabels } from "./data-table-labels";
import { RealtimeHealth } from "./RealtimeHealth";
import { SupportBundle } from "./SupportBundle";
import { has, t, tr } from "./i18n/index.ts";
import { list } from "./i18n/format.ts";
import {
  LocalModelIcon,
  statFigure,
  modelLabel,
  clock,
  elapsed,
  number,
  type Engine,
  TileGrid,
} from "./ui";
const groups = {
  system: [
    { key: "system", path: "/debug/system" },
    { key: "engine", path: "/debug/engine" },
  ],
  requests: [{ key: "requests", path: "/debug/requests" }],
  cache: [
    { key: "kv", path: "/debug/kv-cache" },
    { key: "ssd", path: "/debug/ssd-cache" },
  ],
  decode: [
    { key: "spec", path: "/debug/spec-decode" },
    { key: "perModel", path: "/debug/per-model" },
  ],
  memory: [
    { key: "guard", path: "/debug/memory-guard" },
    { key: "census", path: "/debug/memory-census" },
  ],
} as const;
type Group = keyof typeof groups;
const groupTitle = (key: string) => tr(`diagnostics.group.${key}`);
type Result = {
  key: string;
  path: string;
  data?: unknown;
  error?: string;
  detail?: string;
  status?: number;
};
function at(value: unknown, ...keys: string[]): unknown {
  let next = value;
  for (const key of keys) {
    if (!next || typeof next !== "object" || !Object.hasOwn(next, key))
      return undefined;
    next = (next as Record<string, unknown>)[key];
  }
  return next;
}
const metric = (value: unknown) =>
  typeof value === "number" && Number.isFinite(value) ? value : undefined;
const gb = (value: unknown) => {
  const n = metric(value);
  return n == null ? undefined : n / 2 ** 30;
};
type Health = {
  key: string;
  name: string;
  status: "online" | "offline" | "away" | "neutral";
  value: string;
  hint: string;
  /** The engine's own words behind the hint. */
  title?: string;
  /** Real proportion behind the row (loaded / registered, active / total, CPU %), when there is one. */
  bar?: {
    value: number;
    total: number;
    tone: "accent" | "warning";
  };
  /** Where the thing this row complains about is put right. */
  links?: { href: string; label: string }[];
  /** The engine is in a maintenance pause: the row offers to end it. */
  paused?: boolean;
};
const stateLabel = (state: string) =>
  has(`diagnostics.state.${state}`) ? tr(`diagnostics.state.${state}`) : state;
const groupIcon: Record<Group, LucideIcon> = {
  system: Server,
  requests: Timer,
  cache: Layers,
  decode: Cpu,
  memory: MemoryStick,
};
/** The read was refused (the credential lacks the admin scope), not broken. */
const denied = (reason: string | null | undefined) =>
  reason === "HTTP 401" || reason === "HTTP 403";

/** Health checks derived only from /yunshu/status and the /debug/system reply. */
export function healthChecks(
  status: EngineStatus | null,
  system: unknown,
  systemState: "ok" | "disabled" | "error" | "pending",
  systemReason?: string | null,
  calm?: "paused" | "waiting" | null,
): Health[] {
  const rows: Health[] = [];
  if (!status) {
    // A paused or restarting engine is one calm state, not an unreadable one.
    rows.push({
      key: "engine",
      name: t("diagnostics.health.engine.name"),
      status: calm ? "neutral" : "offline",
      value: calm
        ? t(`diagnostics.calm.${calm}.value`)
        : t("diagnostics.health.engine.unreadable"),
      hint: calm
        ? t(`diagnostics.calm.${calm}.hint`)
        : t("diagnostics.health.engine.unreachableHint"),
    });
    // The rows the page has once the engine answers are here already, empty: the list does not grow (and move everything under it)
    // the moment the engine comes back.
    for (const key of ["models", "queue", "throughput", "slower"] as const)
      rows.push({
        key,
        name: t(`diagnostics.health.${key}.name`),
        status: "neutral",
        value: "—",
        hint: t("diagnostics.health.waiting.hint"),
      });
  } else {
    const paused = status.serving_paused;
    const running = !paused && ["running", "ready"].includes(status.state);
    rows.push({
      key: "engine",
      name: t("diagnostics.health.engine.name"),
      status: status.load_error
        ? "offline"
        : running
          ? "online"
          : paused
            ? "neutral"
            : "away",
      paused: !!paused,
      value: paused
        ? t("diagnostics.health.engine.paused")
        : stateLabel(status.state),
      title: status.load_error ?? undefined,
      hint:
        (status.load_error ? loadFailure(status.load_error) : undefined) ??
        (paused ? pauseText(status) : undefined) ??
        t("diagnostics.health.engine.versionHint", {
          version: status.version,
          uptime: elapsed(status.uptime_s),
        }),
    });
    const loaded = status.models.filter((m) => m.loaded).length;
    rows.push({
      key: "models",
      name: t("diagnostics.health.models.name"),
      status: loaded > 0 ? "online" : "neutral",
      value: pairText(loaded, status.models.length),
      hint: paused
        ? t("diagnostics.health.models.hintPaused")
        : loaded > 0
          ? t("diagnostics.health.models.hintLoaded")
          : t("diagnostics.health.models.hintNone"),
      links:
        loaded > 0 || paused
          ? undefined
          : [
              {
                href: "#/models?action=load",
                label: t("diagnostics.fix.load"),
              },
            ],
    });
    rows.push({
      key: "queue",
      name: t("diagnostics.health.queue.name"),
      status: status.requests.queued > 0 ? "away" : "online",
      value:
        t("diagnostics.health.queue.value", {
          active: number(activity(status).counts.active, 0),
          queued: number(status.requests.queued, 0),
        }) + waitingPart(status.requests.waiting),
      hint:
        status.requests.queued > 0
          ? t("diagnostics.health.queue.hintQueued")
          : t("diagnostics.health.queue.hintNone"),
      links:
        status.requests.queued > 0
          ? [{ href: "#/requests", label: t("diagnostics.fix.requests") }]
          : undefined,
    });
    const tps =
      status.throughput.live_decode_tps ?? status.throughput.window_decode_tps;
    rows.push({
      key: "throughput",
      name: t("diagnostics.health.throughput.name"),
      status: tps == null ? "neutral" : "online",
      value: tps == null ? "—" : `${number(tps)} tok/s`,
      hint: t("diagnostics.health.throughput.hint", {
        window: number(status.throughput.window_s, 0),
        count: status.throughput.requests,
      }),
    });
    const slower = slowerPaths(status);
    rows.push({
      key: "slower",
      name: t("diagnostics.health.slower.name"),
      status: "neutral",
      value: slower ? number(slower.count, 0) : "—",
      hint: slower
        ? slower.areas || t("diagnostics.health.slower.none")
        : t("diagnostics.health.slower.unknown"),
      title: slower?.kinds,
    });
  }
  // Readable is what the tiles above already show; switched off is a setting with its own card. Only a failed read is a row.
  if (status && systemState === "error")
    rows.push({
      key: "debug",
      name: t("diagnostics.health.debug.name"),
      status: "neutral",
      value: t("diagnostics.health.debug.failed"),
      hint: `${t(denied(systemReason) ? "diagnostics.health.debug.hintDenied" : "diagnostics.health.debug.hintError")}${systemReason ? ` (${systemReason})` : ""}`,
    });
  const cpu = metric(at(system, "cpu", "percent"));
  if (cpu != null && cpu > 90)
    rows.push({
      key: "cpu",
      name: t("diagnostics.health.cpu.name"),
      status: "away",
      value: `${number(cpu)}%`,
      hint: t("diagnostics.health.cpu.hintHigh"),
    });
  if (status) {
    const active = status.memory.active_gb,
      total = status.memory.total_gb;
    const ratio = active != null && total ? active / total : undefined;
    // The tiles show memory and CPU: a row only where something is wrong with them, or where there are no tiles. Last in the list:
    // a fault that comes up moves no other row.
    if ((ratio ?? 0) > 0.9 || systemState === "disabled")
      rows.push({
        key: "memory",
        name: t("diagnostics.health.memory.name"),
        status: ratio == null ? "neutral" : ratio > 0.9 ? "away" : "online",
        bar:
          ratio == null || !total
            ? undefined
            : {
                value: active ?? 0,
                total,
                tone: ratio > 0.9 ? "warning" : "accent",
              },
        value: active != null && total ? memoryPairText(active, total) : "—",
        hint:
          ratio != null && ratio > 0.9
            ? t("diagnostics.health.memory.hintHigh")
            : t("diagnostics.stat.metalPeak", {
                value: number(status.memory.peak_gb),
              }),
        links:
          ratio != null && ratio > 0.9
            ? [
                { href: "#/models", label: t("diagnostics.fix.models") },
                {
                  href: "#/cache?action=clear",
                  label: t("diagnostics.fix.cache"),
                },
              ]
            : undefined,
      });
  }
  return rows;
}
export type Verdict = {
  level: "ok" | "attention" | "abnormal" | "waiting";
  /** The checks behind a non-healthy verdict, worst first. */
  reasons: Health[];
};
/**
 * One verdict over the health rows: any offline row is 異常, any away row 注意, else 健康.
 * A disabled /debug surface is a setting, not a fault, so it never counts.
 */
export function healthVerdict(
  checks: Health[],
  _systemState?: "ok" | "disabled" | "error" | "pending",
): Verdict {
  // An unreadable /debug (a read-only proxy, a missing scope) is not evidence the engine is unhealthy.
  const counted = checks.filter((c) => c.key !== "debug");
  const bad = counted.filter((c) => c.status === "offline"),
    warn = counted.filter((c) => c.status === "away");
  return bad.length
    ? { level: "abnormal", reasons: [...bad, ...warn] }
    : warn.length
      ? { level: "attention", reasons: warn }
      : { level: "ok", reasons: [] };
}
export function Diagnostics({
  connection,
  engine,
}: {
  connection: Connection;
  engine: Engine;
}) {
  const status = engine.status;
  const [repairState, setRepairState] = useState<
    "idle" | "busy" | "done" | "failed"
  >("idle");
  async function repair(id: string) {
    const sure = await confirm({
      variant: "warning",
      title: t("diagnostics.repair.title"),
      message: t("diagnostics.repair.message", { model: id }),
      confirmText: t("settings.config.reloadModel"),
      cancelText: t("settings.admin.cancel"),
    });
    if (!sure) return;
    setRepairState("busy");
    try {
      await reloadModel(connection, id);
      setRepairState("done");
      void engine.refresh();
    } catch {
      setRepairState("failed");
    }
  }
  const [group, setGroup] = useState<Group>("system"),
    [refresh, setRefresh] = useState(0),
    [results, setResults] = useState<Result[]>([]),
    [loading, setLoading] = useState(false),
    [updated, setUpdated] = useState<number | null>(null),
    [expanded, setExpanded] = useState<Record<string, boolean>>({}),
    [overviewSystem, setOverviewSystem] = useState<unknown>(undefined),
    [systemState, setSystemState] = useState<
      "ok" | "disabled" | "error" | "pending"
    >("pending"),
    [systemReason, setSystemReason] = useState<string | null>(null),
    /** The engine answered while the last read of /debug/system ran: only then does its failure say anything. */
    [readUp, setReadUp] = useState(false);
  const keyEpoch = useAdminKeyEpoch();
  useEffect(() => {
    const controller = new AbortController();
    setSystemState("pending");
    setReadUp(!!status);
    void requestServerJson(connection, "/debug/system", {
      signal: controller.signal,
    })
      .then((data) => {
        if (controller.signal.aborted) return;
        setOverviewSystem(data);
        setSystemState("ok");
      })
      .catch((e) => {
        if (controller.signal.aborted) return;
        setOverviewSystem(undefined);
        setSystemReason(e instanceof ApiError ? `HTTP ${e.status}` : null);
        setSystemState(
          e instanceof ApiError && e.status === 404 ? "disabled" : "error",
        );
      });
    return () => controller.abort();
  }, [connection.baseUrl, connection.token, refresh, keyEpoch]); // eslint-disable-line react-hooks/exhaustive-deps
  const outdated = systemState === "error" && !readUp && !!status;
  useEffect(() => {
    // the read failed while the engine was away: read again now that it is back
    if (outdated) setRefresh((n) => n + 1);
  }, [outdated]);
  useEffect(() => {
    if (systemState === "pending") return;
    if (systemState === "disabled") {
      setLoading(false);
      setResults([]);
      return;
    }
    const controller = new AbortController();
    setLoading(true);
    setResults([]);
    setExpanded({});
    setUpdated(null);
    void Promise.all(
      groups[group].map(async (endpoint) => {
        try {
          const data = await requestServerJson(connection, endpoint.path, {
            signal: controller.signal,
          });
          return {
            ...endpoint,
            data,
            error:
              typeof at(data, "error") === "string"
                ? String(at(data, "error"))
                : undefined,
          } as Result;
        } catch (e) {
          return {
            ...endpoint,
            error:
              e instanceof Error ? e.message : t("diagnostics.row.fetchFailed"),
            detail: detailText(e),
            status: e instanceof ApiError ? e.status : undefined,
          } as Result;
        }
      }),
    ).then((rows) => {
      if (!controller.signal.aborted) {
        setResults(rows);
        setUpdated(Date.now());
        setLoading(false);
      }
    });
    return () => controller.abort();
  }, [
    connection.baseUrl,
    connection.token,
    group,
    refresh,
    systemState,
    keyEpoch,
  ]);
  /** The counters of the last read, for the tabs that do not read them. */
  const lastCounters = useRef<unknown>(undefined);
  const system = overviewSystem,
    engineCounters =
      results.find((r) => r.key === "engine")?.data ?? lastCounters.current,
    request = results.find((r) => r.key === "requests")?.data;
  lastCounters.current = engineCounters;
  // A routine restart, switch or measurement pause is waiting, never a fault.
  const waiting = !status && isCalm(engine.outage.kind);
  const calm = waiting
    ? engine.outage.kind === "paused"
      ? "paused"
      : "waiting"
    : null;
  const checks = healthChecks(
    status,
    system,
    outdated ? "pending" : systemState,
    systemReason,
    calm,
  );
  // Paused on purpose: neither healthy nor a complaint.
  const paused = !!status?.serving_paused;
  const verdict: Verdict =
    waiting || paused
      ? { level: "waiting", reasons: [] }
      : healthVerdict(checks, systemState);
  const shownChecks = waiting
    ? checks.map((c) =>
        c.status === "offline" ? { ...c, status: "away" as const } : c,
      )
    : checks;
  const pageData = () =>
    JSON.stringify(
      {
        generated_at: new Date().toISOString(),
        service: connection.baseUrl,
        status,
        debug_system: system ?? null,
        group,
        endpoints: results.map(({ key, path, data, error, status: code }) => ({
          key,
          path,
          http_status: code ?? null,
          error: error ?? null,
          data: data ?? null,
        })),
      },
      null,
      2,
    );
  const debugOff = systemState === "disabled";
  // The resource tiles hold their place while /debug/system is still being read (and when the read fails): they arrived with the data
  // before and pushed the health checks 178 px down on every first load. Only a /debug that is switched off has no tiles.
  const hasSystem = system !== undefined || !debugOff;
  const refused = systemState === "error" && denied(systemReason);
  // Under a tile with no number: refused and unreadable are different answers, and neither is zero.
  const unread =
    systemState === "error"
      ? denied(systemReason)
        ? t("diagnostics.stat.denied")
        : t("diagnostics.stat.unread")
      : "—";
  return (
    <DashboardPage data-testid="diagnostics">
      <PageHead
        title={t("diagnostics.page.title")}
        description={t("diagnostics.page.description")}
        actions={[
          {
            key: "refresh",
            primary: true,
            icon: <RefreshCw size={13} />,
            label: loading
              ? t("diagnostics.action.refreshing")
              : t("diagnostics.action.refresh"),
            disabled: loading,
            onSelect: () => {
              void engine.refresh();
              setRefresh((n) => n + 1);
            },
          },
        ]}
      />
      {/* Without /debug there is one tile at most; that figure is already a health row. */}
      {hasSystem && (
        <TileGrid data-stat-grid="" data-testid="resource-readouts">
          {hasSystem && (
            <StatCard
              compact
              wrapSubtext={2}
              className="h-full"
              icon={Cpu}
              label="CPU"
              value={
                refused
                  ? t("diagnostics.stat.noAccess")
                  : statFigure(
                      number(metric(at(system, "cpu", "percent"))),
                      "%",
                    ).value
              }
              subtext={
                metric(at(system, "cpu", "logical_cores")) != null
                  ? t("diagnostics.stat.cpuCores", {
                      n: metric(at(system, "cpu", "logical_cores"))!,
                    })
                  : unread
              }
            />
          )}
          {hasSystem && (
            <StatCard
              compact
              wrapSubtext={2}
              className="h-full"
              icon={Activity}
              label={t("diagnostics.stat.unifiedMemory")}
              value={
                refused
                  ? t("diagnostics.stat.noAccess")
                  : statFigure(
                      number(metric(at(system, "memory", "percent"))),
                      "%",
                    ).value
              }
              subtext={
                gb(at(system, "memory", "used_bytes")) != null
                  ? t("diagnostics.stat.memoryUsed", {
                      value: number(gb(at(system, "memory", "used_bytes"))),
                    })
                  : unread
              }
            />
          )}
          <StatCard
            compact
            wrapSubtext={2}
            className="h-full"
            icon={Database}
            unit={
              (status?.memory.active_gb ??
                gb(at(system, "gpu", "active_bytes"))) == null
                ? undefined
                : "GB"
            }
            label={t("diagnostics.stat.metalActive")}
            value={
              statFigure(
                number(
                  status?.memory.active_gb ??
                    gb(at(system, "gpu", "active_bytes")),
                ),
              ).value
            }
            subtext={
              status
                ? t("diagnostics.stat.metalPeak", {
                    value: number(status.memory.peak_gb),
                  })
                : unread
            }
          />
          {/* always there: without it the row had a hole while the engine is away or another tab is open */}
          <StatCard
            compact
            wrapSubtext={2}
            className="h-full"
            icon={Server}
            label={t("diagnostics.stat.requestsProcessed")}
            value={number(metric(at(engineCounters, "requests_processed")), 0)}
            subtext={
              engineCounters === undefined && !status
                ? unread
                : t("diagnostics.stat.engineCounter")
            }
          />
        </TileGrid>
      )}
      {refused && <AdminKeyButton baseUrl={connection.baseUrl} />}
      <SectionCard
        icon={<HeartPulse />}
        title={t("diagnostics.health.title")}
        data-testid="health-checks"
        action={
          <div
            className="flex items-center gap-2"
            data-testid="health-verdict"
            data-level={verdict.level}
          >
            {/* The slot keeps its box while the verdict flips, so polling never moves the header. */}
            <Button
              size="sm"
              variant="ghost"
              asChild
              className={`max-sm:hidden ${verdict.level === "ok" || paused ? "invisible" : ""}`}
            >
              <a
                href="#/logs"
                tabIndex={verdict.level === "ok" || paused ? -1 : undefined}
                aria-hidden={
                  verdict.level === "ok" || paused ? true : undefined
                }
              >
                <ScrollText size={14} />
                {t("diagnostics.verdict.logs")}
              </a>
            </Button>
            <StatusIndicator
              status={
                verdict.level === "ok"
                  ? "online"
                  : verdict.level === "waiting"
                    ? "neutral"
                    : verdict.level === "attention"
                      ? "away"
                      : "busy"
              }
            >
              <span
                className={`text-xs font-medium ${verdict.level === "abnormal" ? "text-error" : "text-foreground"}`}
              >
                {t(
                  verdict.level === "ok"
                    ? "diagnostics.verdict.ok"
                    : verdict.level === "waiting"
                      ? paused
                        ? "diagnostics.health.engine.paused"
                        : "diagnostics.verdict.waiting"
                      : verdict.level === "attention"
                        ? "diagnostics.verdict.attention"
                        : "diagnostics.verdict.abnormal",
                )}
              </span>
            </StatusIndicator>
          </div>
        }
      >
        <ul>
          {shownChecks.map((check) => (
            <li
              key={check.key}
              className="[&:not(:first-child)]:border-t [&:not(:first-child)]:border-hairline"
            >
              <SettingRow
                divider={false}
                title={
                  <StatusIndicator
                    // red is YunUI's "busy"; its "offline" is a grey dot
                    status={check.status === "offline" ? "busy" : check.status}
                  >
                    <span className="text-sm font-medium text-foreground">
                      {check.name}
                    </span>
                  </StatusIndicator>
                }
                description={
                  <span className="block pl-3" title={check.title}>
                    {check.hint}
                  </span>
                }
                control={
                  <div className="flex flex-wrap items-center justify-end gap-3">
                    {/* Beside the figure: a row does not grow when its action arrives. */}
                    {(check.links || check.paused) && (
                      <div
                        className="flex flex-wrap gap-2"
                        data-testid={`fix-${check.key}`}
                      >
                        {check.paused && (
                          <ResumeServing connection={connection} />
                        )}
                        {check.links?.map((link) => (
                          <Button
                            key={link.href}
                            size="sm"
                            variant="secondary"
                            asChild
                          >
                            <a href={link.href}>{link.label}</a>
                          </Button>
                        ))}
                      </div>
                    )}
                    <span className="min-w-28 text-right text-sm tabular-nums">
                      {check.value}
                    </span>
                  </div>
                }
              />
              {check.key === "engine" &&
                status &&
                check.status === "offline" && (
                  <div className="mt-2 pl-4">
                    <RestartControl connection={connection} />
                  </div>
                )}
              {check.key === "models" &&
                status?.models
                  .filter((m) => m.error && !m.loading)
                  .map((m) => (
                    <div key={m.id} className="mt-2 pl-4">
                      <Button
                        size="sm"
                        variant="secondary"
                        disabled={repairState === "busy"}
                        onClick={() => void repair(m.id)}
                      >
                        {t("settings.config.reloadModel")}: {m.id}
                      </Button>
                    </div>
                  ))}
              {check.key === "models" &&
                status?.models
                  .filter((m) => m.memory_taken?.by)
                  .map((m) => (
                    <div key={m.id} className="mt-2 pl-4">
                      <span className="text-xs font-medium">{m.id}</span>
                      <MemoryTakenNotice model={m} />
                    </div>
                  ))}
              {check.key === "models" && repairState === "failed" && (
                <p role="alert" className="mt-2 pl-4 text-xs text-error">
                  {t("settings.config.reloadFailed")}
                </p>
              )}
              {check.key === "models" && repairState === "done" && (
                <p
                  role="status"
                  className="mt-2 pl-4 text-xs text-muted-foreground"
                >
                  {t("settings.config.reloaded")}
                </p>
              )}
              {check.bar && (
                <div className="mt-2 pl-4">
                  <SegmentedBar
                    height={10}
                    total={check.bar.total}
                    segments={[
                      { value: check.bar.value, tone: check.bar.tone },
                    ]}
                    label={`${check.name}: ${check.value}`}
                  />
                </div>
              )}
            </li>
          ))}
        </ul>
      </SectionCard>
      <EngineWaits status={status} />
      <LeaseRows connection={connection} />
      <RealtimeHealth connection={connection} />
      <SupportBundle
        connection={connection}
        endpoints={results.map((r) => r.path)}
        loading={loading}
        pageData={pageData}
      />
      {debugOff && (
        <SectionCard
          icon={<Server />}
          title={t("diagnostics.off.title")}
          description={t("diagnostics.off.description")}
          data-testid="debug-disabled"
        >
          <p className="text-sm text-muted-foreground">
            {status?.observe === true
              ? t("diagnostics.observe.unreadable")
              : t("diagnostics.off.body", {
                  flag: "YUNSHU_DEBUG_ROUTES=1",
                  authFlag: "YUNSHU_AUTH_DISABLED",
                })}
          </p>
        </SectionCard>
      )}
      {!debugOff && (
        <>
          <GroupLabel
            as="h2"
            title={t("diagnostics.items.title")}
            action={
              <p className="text-xs text-muted-foreground">
                {status?.observe === true && (
                  <span
                    data-testid="observe-badge-diag"
                    title={t("diagnostics.observe.badge")}
                  >
                    {t("diagnostics.observe.short")}
                    {" · "}
                  </span>
                )}
                {updated
                  ? t("diagnostics.items.updated", { time: clock(updated) })
                  : t("diagnostics.items.notLoaded")}
              </p>
            }
          />
          <div>
            <NavTabs
              ariaLabel={t("diagnostics.tabs.aria")}
              activeKey={group}
              onChange={(value) => {
                // The panel is short for an instant while it changes. Safari pulls the page up at once, and StableHeight
                // takes that for the reader scrolling and lets its height go: the page keeps its height until the new
                // panel stands.
                const held = document.querySelector<HTMLElement>(
                  "[data-testid=page-scroll] > *",
                );
                if (held) held.style.minHeight = `${held.offsetHeight}px`;
                setGroup(value as Group);
                requestAnimationFrame(() =>
                  requestAnimationFrame(() => {
                    if (held) held.style.minHeight = "";
                  }),
                );
              }}
              tabs={[
                {
                  key: "system",
                  label: (
                    <>
                      <Server size={14} />
                      {t("diagnostics.tabs.system")}
                    </>
                  ),
                },
                {
                  key: "requests",
                  label: (
                    <>
                      <Activity size={14} />
                      {t("diagnostics.tabs.requests")}
                    </>
                  ),
                },
                {
                  key: "cache",
                  label: (
                    <>
                      <Database size={14} />
                      {t("diagnostics.tabs.cache")}
                    </>
                  ),
                },
                {
                  key: "decode",
                  label: (
                    <>
                      <Cpu size={14} />
                      {t("diagnostics.tabs.decode")}
                    </>
                  ),
                },
                {
                  key: "memory",
                  label: (
                    <>
                      <Database size={14} />
                      {t("diagnostics.tabs.memory")}
                    </>
                  ),
                },
              ]}
            />
          </div>
          <StableHeight watch={group} panelsClassName="space-y-6">
            {loading && (
              <Card>
                <StateMessage
                  size="panel"
                  status="loading"
                  role="status"
                  title={t("diagnostics.loading", {
                    items: list(
                      groups[group].map((item) => groupTitle(item.key)),
                    ),
                  })}
                />
              </Card>
            )}
            {group === "requests" && request !== undefined && (
              <SectionCard
                icon={<Timer />}
                title={t("diagnostics.latency.title")}
                description={t("diagnostics.latency.description")}
              >
                <div className="grid grid-cols-2 gap-4 sm:grid-cols-4">
                  {["p50", "p90", "p95", "p99"].map((key) => (
                    <Figure
                      key={key}
                      label={key}
                      value={number(
                        metric(at(request, "latency_percentiles", key)),
                      )}
                      unit="ms"
                    />
                  ))}
                </div>
              </SectionCard>
            )}
            {group === "memory" && (
              <SectionCard
                icon={<MemoryStick />}
                title={t("models.detail.holders.title")}
                description={t("models.detail.holders.description")}
              >
                <MemoryLedger />
              </SectionCard>
            )}
            {results.map((row) => (
              <SectionCard
                key={row.key}
                icon={createElement(groupIcon[group])}
                title={groupTitle(row.key)}
                description={<span className="font-mono">{row.path}</span>}
                className="min-w-0"
                action={
                  <StatusIndicator
                    className="text-muted-foreground"
                    status={row.error ? (calm ? "neutral" : "away") : "online"}
                  >
                    {row.error
                      ? calm
                        ? t(`diagnostics.calm.${calm}.value`)
                        : row.status === 404
                          ? t("diagnostics.row.disabled")
                          : row.status === 401 || row.status === 403
                            ? t("diagnostics.row.unauthorized")
                            : t("diagnostics.row.failed")
                      : t("diagnostics.row.ok")}
                  </StatusIndicator>
                }
              >
                {row.error ? (
                  <StateMessage
                    size="line"
                    role="status"
                    title={
                      calm ? t(`diagnostics.calm.${calm}.hint`) : row.error
                    }
                    details={calm ? undefined : row.detail}
                    detailsLabels={detailsLabels()}
                  />
                ) : (
                  <div className="space-y-4">
                    <DetailList className="grid gap-x-8 sm:grid-cols-2">
                      {Object.entries(
                        row.data && typeof row.data === "object"
                          ? row.data
                          : {},
                      )
                        .filter(
                          ([, value]) =>
                            typeof value === "number" ||
                            typeof value === "boolean" ||
                            typeof value === "string",
                        )
                        .slice(0, 12)
                        .map(([key, value]) => (
                          <DetailRow
                            key={key}
                            labels={{
                              showAll: t("diagnostics.row.showAll"),
                              showLess: t("diagnostics.row.showLess"),
                            }}
                            label={key}
                            value={
                              typeof value === "number" && key !== "pid"
                                ? number(value, 2)
                                : String(value)
                            }
                          />
                        ))}
                    </DetailList>
                    {Array.isArray(at(row.data, "caches")) && (
                      <DataTable
                        label={t("diagnostics.cache.scroll")}
                        labels={tableLabels()}
                        columnMenu={false}
                        responsive
                        rows={(at(row.data, "caches") as unknown[]).map(
                          (cache, index) => ({
                            key: String(index),
                            model: String(at(cache, "model_id") ?? ""),
                            hit: metric(at(cache, "apc", "token_hit_rate")),
                            resident: metric(
                              at(cache, "apc", "resident_bytes"),
                            ),
                            disk: metric(at(cache, "apc", "disk_bytes")),
                          }),
                        )}
                        rowId={(c) => c.key}
                        rowLabel={(c) => c.model}
                        emptyState={
                          <StateMessage
                            size="line"
                            title={t("models.table.empty")}
                          />
                        }
                        columns={[
                          {
                            id: "model",
                            header: t("diagnostics.cache.model"),
                            minWidth: 96,
                            sortable: true,
                            cell: (c) =>
                              c.model ? (
                                <div className="w-0 min-w-full" title={c.model}>
                                  <ModelEntity
                                    icon={
                                      <LocalModelIcon id={c.model} size={20} />
                                    }
                                    name={modelLabel(c.model)}
                                  />
                                </div>
                              ) : (
                                <span className="text-muted-foreground">—</span>
                              ),
                          },
                          {
                            id: "hit",
                            header: t("diagnostics.cache.prefixHit"),
                            align: "right",
                            width: "content",
                            sortable: true,
                            cell: (c) =>
                              c.hit == null ? "—" : `${number(c.hit * 100)}%`,
                          },
                          {
                            id: "resident",
                            header: t("diagnostics.cache.resident"),
                            align: "right",
                            width: "content",
                            sortable: true,
                            cell: (c) => <ByteValue bytes={c.resident} />,
                          },
                          {
                            id: "disk",
                            header: "SSD",
                            align: "right",
                            width: "content",
                            sortable: true,
                            cell: (c) => <ByteValue bytes={c.disk} />,
                          },
                        ]}
                      />
                    )}
                    <Button
                      size="sm"
                      variant="ghost"
                      className="-ml-3"
                      aria-expanded={!!expanded[row.key]}
                      onClick={() =>
                        setExpanded((current) => ({
                          ...current,
                          [row.key]: !current[row.key],
                        }))
                      }
                    >
                      {expanded[row.key]
                        ? t("diagnostics.raw.hide")
                        : t("diagnostics.raw.show")}
                    </Button>
                    {expanded[row.key] && (
                      <Suspense fallback={null}>
                        <JsonView
                          value={row.data ?? null}
                          defaultDepth={3}
                          labels={{
                            copy: t("diagnostics.action.copy"),
                            copied: t("diagnostics.action.copied"),
                            expandAll: t("diagnostics.raw.expandAll"),
                            collapseAll: t("diagnostics.raw.collapseAll"),
                            items: (count) =>
                              t("diagnostics.raw.items", { count }),
                          }}
                        />
                      </Suspense>
                    )}
                  </div>
                )}
              </SectionCard>
            ))}
          </StableHeight>
        </>
      )}
    </DashboardPage>
  );
}
