import { Tile } from "./ui";
import { AdminKeyButton } from "./AdminKeyButton";
import { pairText } from "./pair-text.ts";
import {
  Gauge,
  SegmentedBar,
  StateMessage,
  StatusIndicator,
} from "@yuhuanowo/yunui";
import { DataTable } from "@yuhuanowo/yunui/patterns";
import type { BarMark, BarSegment, SegmentTone } from "@yuhuanowo/yunui";
import { bytesText } from "./byte-format.ts";
import { dateTime, gb, number } from "./i18n/format.ts";
import { has, t, tr, useLocale } from "./i18n/index.ts";
import type { MemoryLedgerData, MemoryOwner } from "./memory-api";
import { useSignals } from "./signals.tsx";
import { tableLabels } from "./data-table-labels";

/** Capacity tones, as in Strata: warning from 80%, danger above 92% of unified memory. */
export const LEDGER_WARN = 0.8,
  LEDGER_DANGER = 0.92;

const KIND_TONE: Record<string, SegmentTone> = {
  weights: "accent",
  apc_ram: "info",
  apc_warm: "info",
  live_kv: "success",
  mlx_cache: "neutral",
  other: "warning",
};

const gbText = (v: number | null, digits = 1) =>
  v == null ? t("overview.ledger.unknown") : gb(v, digits);

export function ownerLabel(o: MemoryOwner) {
  const key = `overview.ledger.kind.${o.kind}`;
  // i18n-keys: overview.ledger.kind.
  const base = has(key) ? tr(key) : o.kind;
  return o.id ? `${base} · ${o.id.split("/").pop()}` : base;
}

/** Fraction of unified memory held by MLX; null when either number is unknown. */
export function ledgerUsage(d: MemoryLedgerData): number | null {
  const a = d.mlx.active_gb,
    t = d.total_gb;
  return a != null && t != null && t > 0 ? a / t : null;
}

export function ledgerTone(usage: number | null): SegmentTone {
  if (usage == null) return "neutral";
  return usage > LEDGER_DANGER
    ? "error"
    : usage > LEDGER_WARN
      ? "warning"
      : "accent";
}

function ledgerBar(d: MemoryLedgerData) {
  const segments: BarSegment[] = d.owners
    .filter((o) => o.gb != null && o.gb > 0)
    .map((o) => ({
      value: o.gb as number,
      tone: KIND_TONE[o.kind] ?? "neutral",
      label: `${ownerLabel(o)}${o.estimated ? t("overview.ledger.estimated") : ""}`,
    }));
  const marks: BarMark[] = [];
  if (d.mlx.peak_gb != null)
    marks.push({
      value: d.mlx.peak_gb,
      label: t("overview.ledger.peakMark", { gb: gbText(d.mlx.peak_gb) }),
    });
  if (d.mlx.recommended_working_set_gb != null)
    marks.push({
      value: d.mlx.recommended_working_set_gb,
      tone: "warning",
      label: t("overview.ledger.recommendedMark", {
        gb: gbText(d.mlx.recommended_working_set_gb),
      }),
    });
  if (d.host.wired_limit_gb != null)
    marks.push({
      value: d.host.wired_limit_gb,
      tone: "error",
      label: t("overview.ledger.wiredMark", {
        gb: gbText(d.host.wired_limit_gb),
      }),
    });
  return { segments, marks };
}

/** One labelled counter; the cell keeps its size whatever the value, so a poll never shifts the layout. */
function Stat({
  label,
  value,
  tone,
  testid,
  title,
}: {
  label: string;
  value: string;
  tone?: "warning" | "error";
  testid: string;
  title?: string;
}) {
  return (
    <div className="min-w-0" title={title}>
      <Tile
        compact
        className="h-full"
        label={label}
        tone={tone}
        value={<span data-testid={testid}>{value}</span>}
      />
    </div>
  );
}

/**
 * What admission and idle return did, from the counters the engine keeps: verdicts per request,
 * 503 `memory_busy` refusals with the last wording, KV admitted but not yet materialized, the
 * restore pool against its limit, and idle trims. A counter the server did not send shows a dash.
 */
export function AdmissionPanel({ data }: { data: MemoryLedgerData }) {
  useLocale();
  const a = data.admission,
    busy = data.memoryBusy,
    idle = data.idle;
  if (!a && !busy && data.unmaterializedKvGb == null && !idle) return null;
  const n = (v: number | null | undefined) =>
    v == null ? t("overview.ledger.unknown") : number(v, 0);
  const pool = data.owners.find((o) => o.kind === "apc_restore_buffers");
  return (
    <section
      className="space-y-3"
      data-testid="memory-admission"
      aria-label={t("overview.admission.title")}
    >
      <h3 className="text-ui font-medium">{t("overview.admission.title")}</h3>
      <div className="grid grid-cols-2 gap-2 sm:grid-cols-3 @min-[42rem]/page:grid-cols-6">
        <Stat
          label={t("overview.admission.admit")}
          value={n(a?.admit)}
          testid="admission-admit"
        />
        <Stat
          label={t("overview.admission.hold")}
          value={n(a?.hold)}
          tone={a && a.hold > 0 ? "warning" : undefined}
          testid="admission-hold"
          title={t("overview.admission.holdTip")}
        />
        <Stat
          label={t("overview.admission.refuse")}
          value={n(a?.refuse)}
          tone={a && a.refuse > 0 ? "error" : undefined}
          testid="admission-refuse"
        />
        <Stat
          label={t("overview.admission.busy")}
          value={n(busy?.count)}
          tone={busy && busy.count > 0 ? "error" : undefined}
          testid="admission-busy"
          title={t("overview.admission.busyTip")}
        />
        <Stat
          label={t("overview.admission.unmaterialized")}
          value={gbText(data.unmaterializedKvGb, 2)}
          testid="admission-unmaterialized"
          title={t("overview.admission.unmaterializedTip")}
        />
        <Stat
          label={t("overview.admission.restorePool")}
          value={
            pool?.bytes == null
              ? t("overview.ledger.unknown")
              : data.limits.restore_pool_gb
                ? pairText(
                    bytesText(pool.bytes),
                    gbText(data.limits.restore_pool_gb, 1),
                  )
                : bytesText(pool.bytes)
          }
          testid="admission-restore-pool"
          title={t("overview.admission.restorePoolTip")}
        />
      </div>
      <p
        className="min-h-4 truncate text-xs text-muted-foreground"
        data-testid="admission-busy-last"
        title={busy?.lastReason ?? undefined}
      >
        {busy?.lastReason
          ? t("overview.admission.busyLast", {
              when: busy.lastT != null ? dateTime(busy.lastT * 1000) : "—",
              reason: busy.lastReason,
            })
          : t("overview.admission.busyNone")}
      </p>
      {idle && (
        <p
          className="text-xs text-muted-foreground tabular-nums"
          data-testid="memory-idle"
        >
          {t("overview.admission.idle", {
            collections: number(idle.collections, 0),
            trims: number(idle.trims, 0),
            beats: number(idle.beats, 0),
          })}
          {idle.releasers.length > 0 &&
            " · " +
              idle.releasers
                .map(
                  (r) =>
                    t("overview.admission.releaser", {
                      name: r.name.split("/").pop() ?? r.name,
                      count: number(r.count, 0),
                      size: bytesText(r.bytes),
                    }) +
                    (r.failures > 0
                      ? t("overview.admission.releaserFailed", {
                          n: number(r.failures, 0),
                        })
                      : ""),
                )
                .join(" · ")}
        </p>
      )}
    </section>
  );
}

/** Compact ledger: usage gauge, one bar by owner, one summary line. Safe to embed on the overview. */
export function MemoryLedgerView({
  data,
  compact = false,
}: {
  data: MemoryLedgerData;
  compact?: boolean;
}) {
  useLocale();
  const usage = ledgerUsage(data),
    tone = ledgerTone(usage);
  const { segments, marks } = ledgerBar(data);
  const unknownOwners = data.owners.filter((o) => o.gb == null);
  return (
    <div className="space-y-4" data-testid="memory-ledger">
      <div className="flex flex-wrap items-center gap-5">
        {usage == null ? (
          <p className="text-sm text-muted-foreground">
            {t("overview.ledger.metalUnknown")}
          </p>
        ) : (
          <Gauge
            value={usage * 100}
            size={compact ? 72 : 96}
            thickness={compact ? 7 : 8}
            tone={tone}
            label={`${number(usage * 100, 0)}%`}
            ariaLabel={t("overview.ledger.gaugeAria", {
              pct: number(usage * 100, 0),
            })}
          />
        )}
        <div className="min-w-0 flex-1 basis-56 space-y-1 text-sm tabular-nums">
          <p>
            {t("overview.ledger.usage", { used: gbText(data.mlx.active_gb) })}
            <span className="text-muted-foreground">
              {" "}
              {t("overview.ledger.ofTotal", {
                total: gbText(data.total_gb, 0),
              })}
            </span>
            {tone === "error" && (
              <StatusIndicator
                status="offline"
                className="ml-2 gap-1.5 text-xs text-muted-foreground"
              >
                {t("overview.ledger.nearLimit")}
              </StatusIndicator>
            )}
          </p>
          <p className="text-xs text-muted-foreground">
            {t("overview.ledger.free", {
              gb: gbText(data.free_gb),
              peak: gbText(data.mlx.peak_gb),
            })}
            {data.host.pressure_level
              ? t("overview.ledger.pressure", {
                  level: data.host.pressure_level,
                })
              : ""}
            {data.host.swap_used_gb != null
              ? t("overview.ledger.swap", {
                  gb: gbText(data.host.swap_used_gb, 2),
                })
              : ""}
          </p>
        </div>
      </div>
      {data.total_gb != null && data.total_gb > 0 && segments.length > 0 ? (
        <SegmentedBar
          segments={segments}
          marks={marks}
          total={data.total_gb}
          legend={!compact}
          height={10}
          formatValue={(v) => gb(v, 1)}
          label={t("overview.ledger.barLabel")}
        />
      ) : (
        <p className="text-xs text-muted-foreground">
          {t("overview.ledger.noOwners")}
        </p>
      )}
      {data.attribution_overshoot_gb != null && (
        <p className="text-xs text-muted-foreground">
          {t("overview.ledger.overshoot", {
            gb: gbText(data.attribution_overshoot_gb, 2),
          })}
        </p>
      )}
      {!compact && (
        <DataTable
          responsive
          label={t("overview.ledger.tableAria")}
          labels={tableLabels()}
          columnMenu={false}
          rows={data.owners.map((o, i) => ({
            ...o,
            key: `${o.kind}-${o.id}-${i}`,
          }))}
          rowId={(o) => o.key}
          rowLabel={ownerLabel}
          emptyState={
            <StateMessage size="line" title={t("overview.ledger.noOwners")} />
          }
          columns={[
            {
              id: "owner",
              header: t("overview.ledger.colOwner"),
              minWidth: 96,
              sortable: true,
              sortValue: ownerLabel,
              cell: (o) => (
                <span
                  className="block truncate font-medium"
                  title={ownerLabel(o)}
                >
                  {ownerLabel(o)}
                </span>
              ),
            },
            {
              id: "size",
              header: t("overview.ledger.colSize"),
              align: "right",
              width: "content",
              sortable: true,
              sortValue: (o) => o.gb,
              cell: (o) => (
                <span title={o.source ?? t("overview.ledger.noCounter")}>
                  {o.gb == null ? (
                    t("overview.ledger.unknown")
                  ) : (
                    <>
                      {o.estimated ? "≈ " : ""}
                      {gb(o.gb, 2)}
                      {o.estimated && (
                        <span className="ml-1 text-xs text-muted-foreground">
                          {t("overview.ledger.estimatedShort")}
                        </span>
                      )}
                    </>
                  )}
                </span>
              ),
            },
            {
              id: "reclaimable",
              header: t("overview.ledger.colReclaimable"),
              align: "center",
              width: "content",
              sortable: true,
              sortValue: (o) => o.reclaimable,
              cell: (o) => (
                <span className="text-xs text-muted-foreground">
                  {o.reclaimable
                    ? t("overview.ledger.reclaimable")
                    : t("overview.ledger.notReclaimable")}
                </span>
              ),
            },
          ]}
          footer={
            unknownOwners.length > 0 ? (
              <p className="px-3 py-2 text-xs text-muted-foreground">
                {t("overview.ledger.unknownNote")}
              </p>
            ) : undefined
          }
        />
      )}
      {!compact && <AdmissionPanel data={data} />}
      {data.owners.some((o) => o.kind.startsWith("apc")) && (
        <a
          className="inline-block text-xs underline underline-offset-2"
          href="#/cache"
          data-testid="ledger-cache-link"
        >
          {t("cache.ledgerLink")}
        </a>
      )}
    </div>
  );
}

/**
 * Renders the ledger the shell already polls (`useSignals().ledgerState`; a second poll here would
 * double the requests); an older server without the route gets a one-line note.
 */
export function MemoryLedger({ compact = false }: { compact?: boolean }) {
  useLocale();
  const { ledgerState, address } = useSignals();
  const { data, unsupported, error, denied } = ledgerState;
  if (unsupported)
    return (
      <StateMessage
        size="line"
        data-testid="memory-ledger-unsupported"
        title={t("overview.ledger.unsupported")}
      />
    );
  if (!data)
    return (
      <StateMessage
        size="panel"
        status={error ? "error" : "loading"}
        role="status"
        title={
          error
            ? t("overview.ledger.error", { error })
            : t("overview.ledger.loading")
        }
        action={denied ? <AdminKeyButton baseUrl={address} /> : undefined}
      />
    );
  return <MemoryLedgerView data={data} compact={compact} />;
}
