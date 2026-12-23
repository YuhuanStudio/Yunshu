import { MemoryTakenNotice } from "./MemoryTakenNotice";
import { RestartControl } from "./Service";
import { reloadModel } from "./admin-settings-api";
import { pairText } from "./pair-text.ts";
import { EngineWaits } from "./EngineWaits";
import { LeaseRows } from "./LeaseRows";
import { ResumeServing } from "./ResumeServing";
import { ScrollTabs } from "./ScrollTabs";
import {
  Button,
  Card,
  ConfirmModal,
  EmptyState,
  SegmentedBar,
  StableHeight,
  StatusIndicator,
  Table,
  Tbody,
  Td,
  Th,
  Thead,
  Tr,
} from "@yuhuanowo/yunui";
import { PageHead } from "./PageHead";
import { isCalm } from "./outage-view";
import { memoryPairText } from "./byte-format";
import { MemoryLedger } from "./MemoryLedger";
import { Suspense, useEffect, useState } from "react";
import { lazyPart } from "./lazy-page";
import { CodeBlock } from "./LazyCodeBlock";
import {
  DashboardPage,
  DetailList,
  DetailRow,
  SectionRow,
  StatCard,
  StatGrid,
} from "@yuhuanowo/yunui/patterns";
import {
  Activity,
  Check,
  Download,
  ScrollText,
  Copy,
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
import { downloadBundle } from "./admin-logs-api";
import { detailText } from "./errors.ts";
import { ErrorNote } from "./error-note";
import { ByteValue } from "./ByteValue";
import { Entity, ENTITY_CELL, NUM_CELL, TABLE_CLASS } from "./table-parts";
import { RealtimeHealth } from "./RealtimeHealth";
import { SupportBundlePreview } from "./SupportBundlePreview";
import { has, t, tr } from "./i18n/index.ts";
import { list } from "./i18n/format.ts";
import {
  LocalModelIcon,
  SectionCard,
  StatValue,
  modelLabel,
  clock,
  elapsed,
  number,
  type Engine,
} from "./ui";
import { copyText } from "./secure-context.ts";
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
    for (const key of ["models", "memory", "queue", "throughput"] as const)
      rows.push({
        key,
        name: t(`diagnostics.health.${key}.name`),
        status: "neutral",
        value: "—",
        hint: t("diagnostics.health.waiting.hint"),
        bar:
          key === "memory" ? { value: 0, total: 1, tone: "accent" } : undefined,
      });
  } else {
    const paused = status.serving_paused;
    const running = !paused && ["running", "ready"].includes(status.state);
    rows.push({
      key: "engine",
      name: t("diagnostics.health.engine.name"),
      status: status.load_error ? "offline" : running ? "online" : "away",
      paused: !!paused,
      value: paused
        ? t("diagnostics.health.engine.paused")
        : stateLabel(status.state),
      hint:
        status.load_error ??
        (paused
          ? t("diagnostics.health.engine.pausedHint", { reason: paused.reason })
          : undefined) ??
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
    const active = status.memory.active_gb,
      total = status.memory.total_gb;
    const ratio = active != null && total ? active / total : undefined;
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
          : t("diagnostics.health.memory.hintOk"),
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
    rows.push({
      key: "queue",
      name: t("diagnostics.health.queue.name"),
      status: status.requests.queued > 0 ? "away" : "online",
      value: t("diagnostics.health.queue.value", {
        active: number(status.requests.active, 0),
        queued: number(status.requests.queued, 0),
      }),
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
  }
  // A /debug that is switched off is a setting, not a fault: its own card explains it, so no row and no verdict.
  if (systemState !== "disabled")
    rows.push({
      key: "debug",
      name: t("diagnostics.health.debug.name"),
      status: systemState === "ok" ? "online" : "neutral",
      value:
        systemState === "ok"
          ? t("diagnostics.health.debug.ok")
          : systemState === "pending"
            ? t("diagnostics.health.debug.pending")
            : calm
              ? t(`diagnostics.calm.${calm}.value`)
              : t("diagnostics.health.debug.failed"),
      hint:
        systemState === "error" && calm
          ? t(`diagnostics.calm.${calm}.hint`)
          : systemState === "error" && denied(systemReason)
            ? `${t("diagnostics.health.debug.hintDenied")} (${systemReason})`
            : systemState === "error"
              ? t("diagnostics.health.debug.hintError") +
                (systemReason ? ` (${systemReason})` : "")
              : t("diagnostics.health.debug.hintOk"),
    });
  const cpu = metric(at(system, "cpu", "percent"));
  // The CPU row arrives with /debug/system, after the page is already on screen: its place is held until then (and when the read fails)
  // so the checks do not grow by a row (and push everything under them down) on every first load.
  if (cpu == null && systemState !== "disabled")
    rows.push({
      key: "cpu",
      name: t("diagnostics.health.cpu.name"),
      status: "neutral",
      value: "—",
      hint: t("diagnostics.health.waiting.hint"),
      bar: { value: 0, total: 1, tone: "accent" },
    });
  if (cpu != null)
    rows.push({
      key: "cpu",
      name: t("diagnostics.health.cpu.name"),
      status: cpu > 90 ? "away" : "online",
      value: `${number(cpu)}%`,
      bar: { value: cpu, total: 100, tone: cpu > 90 ? "warning" : "accent" },
      hint:
        metric(at(system, "cpu", "logical_cores")) == null
          ? ""
          : t("diagnostics.health.cpu.hint", {
              n: metric(at(system, "cpu", "logical_cores"))!,
            }),
    });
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
  const [repairModel, setRepairModel] = useState<string | null>(null);
  const [repairState, setRepairState] = useState<
    "idle" | "busy" | "done" | "failed"
  >("idle");
  async function repair() {
    if (!repairModel) return;
    const id = repairModel;
    setRepairModel(null);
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
    [copied, setCopied] = useState<"idle" | "done" | "failed">("idle"),
    [bundle, setBundle] = useState<{
      state: "idle" | "busy" | "done" | "missing" | "denied" | "failed";
      name?: string;
    }>({ state: "idle" });
  useEffect(() => {
    const controller = new AbortController();
    setSystemState("pending");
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
  }, [connection.baseUrl, connection.token, refresh]);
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
  }, [connection.baseUrl, connection.token, group, refresh, systemState]);
  const system = overviewSystem,
    engineCounters = results.find((r) => r.key === "engine")?.data,
    request = results.find((r) => r.key === "requests")?.data;
  // A routine restart, switch or measurement pause is waiting, never a fault.
  const waiting = !status && isCalm(engine.outage.kind);
  const calm = waiting
    ? engine.outage.kind === "paused"
      ? "paused"
      : "waiting"
    : null;
  const checks = healthChecks(status, system, systemState, systemReason, calm);
  const verdict: Verdict = waiting
    ? { level: "waiting", reasons: [] }
    : healthVerdict(checks, systemState);
  const shownChecks = waiting
    ? checks.map((c) =>
        c.status === "offline" ? { ...c, status: "away" as const } : c,
      )
    : checks;
  async function saveBundle() {
    setBundle({ state: "busy" });
    try {
      const name = await downloadBundle(connection);
      setBundle({ state: "done", name });
    } catch (e) {
      const code = e instanceof ApiError ? e.status : undefined;
      setBundle({
        state:
          code === 404 || code === 405
            ? "missing"
            : code === 401 || code === 403
              ? "denied"
              : "failed",
      });
    }
  }
  async function copyBundle() {
    const bundle = JSON.stringify(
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
    try {
      await copyText(bundle);
      setCopied("done");
    } catch {
      setCopied("failed");
    }
    setTimeout(() => setCopied("idle"), 2500);
  }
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
            key: "copy",
            primary: true,
            icon: copied === "done" ? <Check size={13} /> : <Copy size={13} />,
            label:
              copied === "done"
                ? t("diagnostics.action.copied")
                : copied === "failed"
                  ? t("diagnostics.action.copyFailed")
                  : t("diagnostics.action.copy"),
            disabled: loading,
            onSelect: () => void copyBundle(),
          },
          {
            key: "bundle",
            icon: <Download size={13} />,
            label:
              bundle.state === "busy"
                ? t("diagnostics.action.bundling")
                : t("diagnostics.action.bundle"),
            disabled: bundle.state === "busy",
            onSelect: () => void saveBundle(),
          },
          {
            key: "refresh",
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
      <ConfirmModal
        isOpen={repairModel !== null}
        variant="warning"
        title={t("diagnostics.repair.title")}
        message={t("diagnostics.repair.message", { model: repairModel ?? "" })}
        confirmText={t("settings.config.reloadModel")}
        cancelText={t("settings.admin.cancel")}
        onConfirm={() => void repair()}
        onClose={() => setRepairModel(null)}
      />
      <RealtimeHealth connection={connection} />
      <EngineWaits status={status} />
      <LeaseRows connection={connection} />
      <SupportBundlePreview endpoints={results.map((r) => r.path)} />
      {bundle.state !== "idle" && bundle.state !== "busy" && (
        <p
          role="status"
          data-testid="bundle-note"
          className={`text-xs ${bundle.state === "done" ? "text-muted-foreground" : "text-warning"}`}
        >
          {bundle.state === "done"
            ? t("diagnostics.bundle.done", { name: bundle.name ?? "" })
            : bundle.state === "missing"
              ? t("diagnostics.bundle.missing")
              : bundle.state === "denied"
                ? t("diagnostics.bundle.denied")
                : t("diagnostics.bundle.failed")}
        </p>
      )}
      {/* Without /debug there is one tile at most; that figure is already a health row. */}
      {hasSystem && (
        <StatGrid data-stat-grid="" data-testid="resource-readouts">
          {hasSystem && (
            <StatCard
              compact
              icon={Cpu}
              label="CPU"
              value={
                refused ? (
                  t("diagnostics.stat.noAccess")
                ) : (
                  <StatValue
                    text={number(metric(at(system, "cpu", "percent")))}
                    unit="%"
                  />
                )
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
              icon={Activity}
              label={t("diagnostics.stat.unifiedMemory")}
              value={
                refused ? (
                  t("diagnostics.stat.noAccess")
                ) : (
                  <StatValue
                    text={number(metric(at(system, "memory", "percent")))}
                    unit="%"
                  />
                )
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
            icon={Database}
            label={t("diagnostics.stat.metalActive")}
            value={
              <StatValue
                text={number(
                  status?.memory.active_gb ??
                    gb(at(system, "gpu", "active_bytes")),
                )}
                unit="GB"
              />
            }
            subtext={t("diagnostics.stat.metalPeak", {
              value: number(status?.memory.peak_gb),
            })}
          />
          {engineCounters !== undefined && (
            <StatCard
              compact
              icon={Server}
              label={t("diagnostics.stat.requestsProcessed")}
              value={number(
                metric(at(engineCounters, "requests_processed")),
                0,
              )}
              subtext={t("diagnostics.stat.engineCounter")}
            />
          )}
        </StatGrid>
      )}
      <SectionCard
        icon={HeartPulse}
        title={t("diagnostics.health.title")}
        description={t("diagnostics.health.description")}
        data-testid="health-checks"
        action={
          <div
            className="flex items-center gap-2"
            data-testid="health-verdict"
            data-level={verdict.level}
          >
            <StatusIndicator
              status={
                verdict.level === "ok"
                  ? "online"
                  : verdict.level === "waiting"
                    ? "neutral"
                    : verdict.level === "attention"
                      ? "away"
                      : "offline"
              }
            >
              <span
                className={`text-xs font-medium ${verdict.level === "abnormal" ? "text-error" : "text-foreground"}`}
              >
                {t(
                  verdict.level === "ok"
                    ? "diagnostics.verdict.ok"
                    : verdict.level === "waiting"
                      ? "diagnostics.verdict.waiting"
                      : verdict.level === "attention"
                        ? "diagnostics.verdict.attention"
                        : "diagnostics.verdict.abnormal",
                )}
              </span>
            </StatusIndicator>
            {/* The slot keeps its box while the verdict flips, so polling never moves the header. */}
            <Button
              size="sm"
              variant="ghost"
              asChild
              className={verdict.level === "ok" ? "invisible" : undefined}
            >
              <a
                href="#/logs"
                tabIndex={verdict.level === "ok" ? -1 : undefined}
                aria-hidden={verdict.level === "ok" ? true : undefined}
              >
                <ScrollText size={14} />
                {t("diagnostics.verdict.logs")}
              </a>
            </Button>
          </div>
        }
      >
        <ul className="-my-2">
          {shownChecks.map((check) => (
            <li key={check.key} className="py-3">
              <div className="grid grid-cols-[minmax(0,1fr)_auto] items-center gap-x-4 gap-y-1">
                <div className="min-w-0">
                  <StatusIndicator status={check.status}>
                    <span className="text-sm font-medium text-foreground">
                      {check.name}
                    </span>
                  </StatusIndicator>
                  <p className="mt-0.5 pl-4 text-xs text-muted-foreground">
                    {check.hint}
                  </p>
                </div>
                <span className="min-w-28 text-right text-sm tabular-nums">
                  {check.value}
                </span>
              </div>
              {(check.links || check.paused) && (
                <div
                  className="mt-2 flex flex-wrap gap-2 pl-4"
                  data-testid={`fix-${check.key}`}
                >
                  {check.paused && <ResumeServing connection={connection} />}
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
                        onClick={() => setRepairModel(m.id)}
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
                <p role="alert">{t("settings.config.reloadFailed")}</p>
              )}
              {check.key === "models" && repairState === "done" && (
                <p role="status">{t("settings.config.reloaded")}</p>
              )}
              {check.bar && (
                <SegmentedBar
                  className="mt-2 pl-4"
                  height={6}
                  total={check.bar.total}
                  segments={[{ value: check.bar.value, tone: check.bar.tone }]}
                  label={`${check.name}: ${check.value}`}
                />
              )}
            </li>
          ))}
        </ul>
      </SectionCard>
      {status?.observe === true && (
        <p
          data-testid="observe-badge-diag"
          role="status"
          className={`text-sm ${systemState === "error" ? "text-warning" : "text-muted-foreground"}`}
        >
          {systemState === "error"
            ? t("diagnostics.observe.unreadable")
            : t("diagnostics.observe.badge")}
        </p>
      )}
      {debugOff && (
        <SectionCard
          icon={Server}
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
          <SectionRow
            title={t("diagnostics.items.title")}
            action={
              <p className="text-xs text-muted-foreground">
                {updated
                  ? t("diagnostics.items.updated", { time: clock(updated) })
                  : t("diagnostics.items.notLoaded")}
              </p>
            }
          />
          <div>
            <ScrollTabs
              ariaLabel={t("diagnostics.tabs.aria")}
              activeKey={group}
              onChange={(value) => setGroup(value as Group)}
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
              <Card className="p-4 text-sm text-muted-foreground" role="status">
                {t("diagnostics.loading", {
                  items: list(
                    groups[group].map((item) => groupTitle(item.key)),
                  ),
                })}
              </Card>
            )}
            {group === "requests" && request !== undefined && (
              <SectionCard
                icon={Timer}
                title={t("diagnostics.latency.title")}
                description={t("diagnostics.latency.description")}
              >
                <div className="grid grid-cols-2 gap-4 sm:grid-cols-4">
                  {["p50", "p90", "p95", "p99"].map((key) => (
                    <div key={key}>
                      <p className="text-xs text-muted-foreground">{key}</p>
                      <p className="mt-2 text-2xl font-semibold tabular-nums">
                        {number(
                          metric(at(request, "latency_percentiles", key)),
                        )}{" "}
                        <span className="text-xs">ms</span>
                      </p>
                    </div>
                  ))}
                </div>
              </SectionCard>
            )}
            {group === "memory" && (
              <SectionCard
                icon={MemoryStick}
                title={t("models.detail.holders.title")}
                description={t("models.detail.holders.description")}
              >
                <MemoryLedger />
              </SectionCard>
            )}
            {results.map((row) => (
              <SectionCard
                key={row.key}
                icon={groupIcon[group]}
                title={groupTitle(row.key)}
                description={<span className="font-mono">{row.path}</span>}
                className="min-w-0"
                action={
                  <StatusIndicator
                    className="gap-1.5 text-xs text-muted-foreground"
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
                  <ErrorNote
                    tone="muted"
                    message={
                      calm ? t(`diagnostics.calm.${calm}.hint`) : row.error
                    }
                    detail={calm ? undefined : row.detail}
                    className="text-sm"
                  />
                ) : (
                  <div className="space-y-4">
                    <DetailList className="grid gap-x-8 gap-y-2 sm:grid-cols-2">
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
                            label={key}
                            value={
                              typeof value === "number"
                                ? number(value, 2)
                                : String(value)
                            }
                          />
                        ))}
                    </DetailList>
                    {Array.isArray(at(row.data, "caches")) && (
                      <Table
                        scrollLabel={t("diagnostics.cache.scroll")}
                        className={TABLE_CLASS}
                      >
                        <Thead>
                          <Tr>
                            <Th className="w-full">
                              {t("diagnostics.cache.model")}
                            </Th>
                            <Th
                              className="w-[1%] whitespace-nowrap"
                              align="right"
                            >
                              {t("diagnostics.cache.prefixHit")}
                            </Th>
                            <Th
                              className="w-[1%] whitespace-nowrap"
                              align="right"
                            >
                              {t("diagnostics.cache.resident")}
                            </Th>
                            <Th
                              className="w-[1%] whitespace-nowrap"
                              align="right"
                            >
                              SSD
                            </Th>
                          </Tr>
                        </Thead>
                        <Tbody>
                          {(at(row.data, "caches") as unknown[]).map(
                            (cache, index) => {
                              const id = String(at(cache, "model_id") ?? "");
                              const hit = metric(
                                at(cache, "apc", "token_hit_rate"),
                              );
                              const resident = metric(
                                at(cache, "apc", "resident_bytes"),
                              );
                              const disk = metric(
                                at(cache, "apc", "disk_bytes"),
                              );
                              return (
                                <Tr key={index}>
                                  <Td
                                    label={t("diagnostics.cache.model")}
                                    className={ENTITY_CELL}
                                  >
                                    {id ? (
                                      <Entity
                                        icon={
                                          <LocalModelIcon id={id} size={28} />
                                        }
                                        name={modelLabel(id)}
                                        title={id}
                                      />
                                    ) : (
                                      <span className="text-muted-foreground">
                                        —
                                      </span>
                                    )}
                                  </Td>
                                  <Td
                                    label={t("diagnostics.cache.prefixHit")}
                                    className={NUM_CELL}
                                  >
                                    {hit == null
                                      ? "—"
                                      : `${number(hit * 100)}%`}
                                  </Td>
                                  <Td
                                    label={t("diagnostics.cache.resident")}
                                    className={NUM_CELL}
                                  >
                                    <ByteValue bytes={resident} />
                                  </Td>
                                  <Td label="SSD" className={NUM_CELL}>
                                    <ByteValue bytes={disk} />
                                  </Td>
                                </Tr>
                              );
                            },
                          )}
                        </Tbody>
                      </Table>
                    )}
                    <Button
                      size="sm"
                      variant="ghost"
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
                      <CodeBlock language="json">
                        {JSON.stringify(row.data, null, 2) ?? "null"}
                      </CodeBlock>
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
