import { StatCard } from "@yuhuanowo/yunui/patterns";
import {
  MetricBar,
  GroupLabel,
  DataTable,
  type DataTableColumn,
  DisclosureCard,
} from "@yuhuanowo/yunui/patterns";
import { useMemo, useState, type ReactNode } from "react";
import {
  AreaChart,
  Button,
  EmptyValue,
  SegmentedBar,
  Tag,
  Alert,
  StateMessage,
  Card,
  Collapsible,
  CollapsibleContent,
  CollapsibleTrigger,
} from "@yuhuanowo/yunui";
import {
  Activity,
  ChevronDown,
  Database,
  FastForward,
  HardDrive,
  Layers,
  MemoryStick,
  Timer,
  Zap,
  type LucideIcon,
} from "lucide-react";
import { ByteValue } from "./ByteValue";
import type { EngineModelStatus } from "./api";
import { CodeBlock } from "./LazyCodeBlock";
import { durationUnit, durationValue, formatMs } from "./duration";
import { relative } from "./i18n/format.ts";
import { has, t, tr } from "./i18n/index.ts";
import { parseMemory, parseActivity, type RateView } from "./model-activity";
import {
  cacheHitShare,
  lastRate,
  modelRows,
  prefillOnly,
  rowSpeed,
  when,
} from "./model-live";
import type { Profile } from "./model-profile";
import type { Chip } from "./model-chips.ts";
import { outcomeLabel } from "./recentRequests";
import { UnitRateText, UnitsText } from "./RequestParts";
import { unitLabel } from "./unit-label";
import type { Row } from "./RequestTrace";
import { useSignals } from "./signals";
import { number, useNow } from "./ui";
import { tableLabels } from "./data-table-labels";

/** A section of a page: YunUI's SectionRow with a one-line hint under it. */
export function Section({
  title,
  hint,
  meta,
  children,
  ...props
}: {
  title: ReactNode;
  hint?: ReactNode;
  meta?: ReactNode;
  children?: ReactNode;
  "data-testid"?: string;
}) {
  return (
    <section {...props}>
      <GroupLabel
        as="h2"
        title={title}
        description={hint}
        action={
          meta && <span className="text-xs text-muted-foreground">{meta}</span>
        }
      />
      {children}
    </section>
  );
}

/** One figure of a model: YunUI's StatCard; the value also takes a node for "not measured". */
function MetricCard({
  icon: Icon,
  label,
  value,
  unit,
  sub,
  tone = "neutral",
  ...props
}: {
  icon: LucideIcon;
  label: string;
  value: ReactNode;
  unit?: string;
  sub?: string;
  tone?: "accent" | "good" | "neutral";
  "data-testid"?: string;
}) {
  return (
    <div {...props}>
      <StatCard
        compact
        wrapSubtext={2}
        className="h-full"
        icon={Icon}
        label={label}
        tone={tone === "accent" ? "accent" : undefined}
        value={<>{value}</>}
        unit={unit}
        subtext={sub}
      />
    </div>
  );
}

const rateName = (id: string) =>
  has(`models.rate.${id}`) ? tr(`models.rate.${id}`) : id;

/** A card nothing has measured: says so in words, the reason on hover; never a bare dash. */
function NotMeasuredValue({ id }: { id: string }) {
  const known = has(`models.rate.empty.${id}`);
  return (
    <EmptyValue
      label={t("models.detail.perf.notMeasured")}
      why={
        known
          ? tr(`models.rate.why.${id}`)
          : t("models.detail.perf.notMeasuredWhy")
      }
    />
  );
}

interface Stat {
  key: string;
  icon: LucideIcon;
  label: string;
  value: string | null;
  unit?: string;
  sub?: string;
  tone?: "accent" | "good" | "neutral";
}

/** The model page's Performance section: stat cards, then the live trend. */
export function ModelPerformance({
  model,
  layer,
}: {
  model: EngineModelStatus;
  /** The serving layer the card reports (generic, packed ...), when loaded. */
  layer?: string | null;
}) {
  const { recent } = useSignals();
  const rows = useMemo(
    () => modelRows(recent.rows, model.id),
    [recent.rows, model.id],
  );
  const now = useNow(rows.length > 0);
  const view = parseActivity(model);
  const age = (at: number) => relative(Math.max(0, now / 1000 - at));
  const windowS = Math.round(view?.windowS ?? 60);
  const live = (r: RateView | undefined) => (r?.value != null ? r : null);

  /** One rate: the window value, else the newest measurement from the ring with its age. */
  const rate = (r: RateView): Pick<Stat, "value" | "unit" | "sub"> => {
    const w = live(r);
    if (w)
      return {
        value: number(w.value ?? 0, w.digits),
        unit: unitLabel(w.unit),
        sub:
          r.id === "prefill_tps"
            ? t("models.detail.perf.subCold", { s: windowS })
            : t("models.detail.perf.subWindow", { s: windowS }),
      };
    if (r.id === "decode_tps" || r.id === "prefill_tps") {
      const last = lastRate(recent.rows, model.id, r.id);
      if (last)
        return {
          value: number(last.value, r.digits),
          unit: unitLabel(r.unit),
          sub: t("models.detail.perf.subLast", { age: age(last.t) }),
        };
    } else if (r.id === "ttft_p50_ms") {
      const row = rows.find((x) => x.ttft_ms != null && x.ttft_ms > 0);
      const at = row ? when(row) : null;
      if (row && at != null)
        return {
          value: durationValue(row.ttft_ms as number),
          unit: durationUnit(row.ttft_ms as number),
          sub: t("models.detail.perf.subLast", { age: age(at) }),
        };
    } else if (r === view?.rates[0]) {
      const row = rows.find((x) => rowSpeed(x));
      const sp = row ? rowSpeed(row) : null;
      const at = row ? when(row) : null;
      if (sp && at != null)
        return {
          value: number(sp.value, sp.digits),
          unit: unitLabel(sp.unit),
          sub: t("models.detail.perf.subLast", { age: age(at) }),
        };
    }
    return { value: null };
  };

  const stats: Stat[] = [];
  const text = !view || view.modality === "text";
  const rateIcon: Record<string, LucideIcon> = {
    decode_tps: Zap,
    prefill_tps: FastForward,
    ttft_p50_ms: Timer,
  };
  const rates: RateView[] = view
    ? view.rates
    : (["decode_tps", "prefill_tps", "ttft_p50_ms"] as const).map((id) => ({
        id,
        unit: id === "ttft_p50_ms" ? "ms" : "tps",
        digits: id === "decode_tps" ? 1 : 0,
        value: null,
      }));
  rates.forEach((r, i) => {
    const label =
      r.id === "decode_tps"
        ? t("models.detail.perf.decode")
        : r.id === "prefill_tps"
          ? t("models.detail.perf.prefill")
          : r.id === "ttft_p50_ms"
            ? t("models.detail.perf.ttft")
            : rateName(r.id);
    stats.push({
      key: r.id,
      icon: rateIcon[r.id] ?? Activity,
      label,
      tone: i === 0 ? "accent" : "neutral",
      ...rate(r),
    });
  });
  if (text) {
    const hit = cacheHitShare(rows);
    stats.push({
      key: "cache_hit",
      icon: Database,
      label: t("models.detail.perf.cacheHit"),
      value: hit ? number(hit.share * 100, 0) : null,
      unit: hit ? "%" : undefined,
      // 0 % on a generic-layer model whose prompts are all shorter than the 2,048-token cache block is the engine's
      // known limit, not a miss to chase: say so instead of a bare 0.
      sub: hit
        ? hit.share === 0 &&
          /generic/i.test(layer ?? "") &&
          rows.slice(0, 20).every((r) => (r.prompt_tokens ?? 0) < 2048)
          ? t("models.detail.perf.subCacheGrid")
          : t("models.detail.perf.subCache", { n: hit.n })
        : undefined,
    });
  }
  stats.push({
    key: "requests",
    icon: Layers,
    label: t("models.detail.perf.requests"),
    value: number(view ? view.requests : rows.length, 0),
    sub: t("models.detail.perf.subRequests", {
      s: windowS,
      n: number(view ? view.totalRequests : rows.length, 0),
    }),
    tone: "good",
  });

  const chrono = rows.slice(0, 30).reverse();
  const point = (r: Row, value: number) => ({
    value,
    label: new Date((when(r) ?? 0) * 1000).toTimeString().slice(0, 8),
  });
  const speeds = chrono.flatMap((r) => {
    const s = rowSpeed(r);
    return s ? [{ r, s }] : [];
  });
  const ttfts = chrono.flatMap((r) =>
    r.ttft_ms != null && r.ttft_ms > 0 ? [{ r, v: r.ttft_ms }] : [],
  );
  return (
    <>
      <Section
        title={t("models.detail.perf.title")}
        hint={t("models.detail.perf.hint")}
        data-testid="model-performance"
      >
        <div className="grid grid-cols-2 gap-2 @min-[34rem]/main:grid-cols-3 @min-[52rem]/main:grid-cols-5">
          {stats.map((s) => (
            <MetricCard
              key={s.key}
              icon={s.icon}
              label={s.label}
              tone={s.tone}
              value={s.value ?? <NotMeasuredValue id={s.key} />}
              unit={s.value != null ? s.unit : undefined}
              sub={s.sub}
              data-testid={`stat-${s.key}`}
            />
          ))}
        </div>
      </Section>
      <Section
        title={t("models.detail.trend.title")}
        hint={t("models.detail.trend.hint")}
        data-testid="model-trend"
      >
        {speeds.length > 1 || ttfts.length > 1 ? (
          <div className="grid gap-3 sm:grid-cols-2">
            {speeds.length > 1 && (
              <Card className="overflow-hidden" data-testid="model-spark">
                <div className="p-4">
                  <div className="mb-2 text-xs font-medium text-muted-foreground">
                    {t("models.detail.live.sparkSpeed", { n: speeds.length })}
                  </div>
                  <AreaChart
                    data={speeds.map(({ r, s }) => point(r, s.value))}
                    height={110}
                    showXAxis
                    formatValue={(v: number) =>
                      `${number(v, speeds[0].s.digits)} ${unitLabel(speeds[0].s.unit)}`
                    }
                    ariaLabel={t("models.detail.live.sparkSpeed", {
                      n: speeds.length,
                    })}
                  />
                </div>
              </Card>
            )}
            {ttfts.length > 1 && (
              <Card className="overflow-hidden" data-testid="model-spark">
                <div className="p-4">
                  <div className="mb-2 text-xs font-medium text-muted-foreground">
                    {t("models.detail.live.sparkTtft", { n: ttfts.length })}
                  </div>
                  <AreaChart
                    data={ttfts.map(({ r, v }) => point(r, v))}
                    tone="success"
                    height={110}
                    showXAxis
                    formatValue={(v: number) => formatMs(v)}
                    ariaLabel={t("models.detail.live.sparkTtft", {
                      n: ttfts.length,
                    })}
                  />
                </div>
              </Card>
            )}
          </div>
        ) : (
          <Card>
            <div className="p-4">
              {/* one finished request is not none: a line needs two points */}
              <EmptyValue
                label={t(
                  speeds.length || ttfts.length
                    ? "models.detail.live.oneRequest"
                    : "models.detail.live.noRequests",
                )}
                why={t(
                  speeds.length || ttfts.length
                    ? "models.detail.live.oneRequestWhy"
                    : "models.detail.live.noRequestsWhy",
                )}
              />
            </div>
          </Card>
        )}
      </Section>
    </>
  );
}

/** Yunxin's price-compare rows: icon + label, a SegmentedBar scaled to the model's own total, a mono value. */
export function ModelMemory({
  model,
  totalGb,
  children,
}: {
  model: EngineModelStatus;
  /** Unified memory of the Mac, GB. */
  totalGb?: number | null;
  /** The memory holders (the engine-wide ledger), shown under the bars. */
  children?: ReactNode;
}) {
  const memory = model.loaded ? parseMemory(model) : null;
  type Part = { key: string; label: string; icon: LucideIcon; bytes: number };
  const parts: Part[] = [];
  let total = 0;
  if (memory) {
    const known = (
      [
        ["weights", memory.weightsBytes, HardDrive],
        ["apc", memory.apcBytes, Database],
        ["kv", memory.kvBytes, Layers],
      ] as const
    ).flatMap(([k, b, icon]) =>
      b != null
        ? [
            {
              key: k,
              label: t(`models.detail.memory.part.${k}`),
              icon,
              bytes: b,
            },
          ]
        : [],
    );
    const sum = known.reduce((a, p) => a + p.bytes, 0);
    total = memory.totalBytes ?? sum;
    parts.push(...known);
    if (memory.totalBytes != null && memory.totalBytes - sum > 2 ** 20)
      parts.push({
        key: "other",
        label: t("models.detail.mem.other"),
        icon: MemoryStick,
        bytes: memory.totalBytes - sum,
      });
  } else if (model.size_gb && model.size_gb > 0) {
    total = model.size_gb * 2 ** 30;
    parts.push({
      key: "weights",
      label: t("models.detail.mem.weightsIfLoaded"),
      icon: HardDrive,
      bytes: total,
    });
  }
  const unified = totalGb ? totalGb * 2 ** 30 : null;
  return (
    <Section
      title={t("models.detail.memory.title")}
      hint={t("models.detail.mem.hint")}
      data-testid="model-memory-section"
    >
      {parts.length === 0 ? (
        <Card>
          <div className="p-4">
            <p className="text-sm text-muted-foreground">
              {t("models.detail.memory.unknown")}
            </p>
          </div>
        </Card>
      ) : (
        <Card data-testid="model-memory-parts">
          <div className="space-y-3 p-4">
            {parts.map((p) => (
              <MemoryRow
                key={p.key}
                icon={p.icon}
                label={p.label}
                bytes={p.bytes}
                total={total}
                testId={`mem-${p.key}`}
              />
            ))}
            {unified != null && total > 0 && (
              <MemoryRow
                icon={MemoryStick}
                label={t("models.detail.mem.unified")}
                bytes={total}
                total={unified}
                percent
              />
            )}
          </div>
        </Card>
      )}
      {children && <div className="mt-3">{children}</div>}
    </Section>
  );
}

function MemoryRow({
  icon: Icon,
  label,
  bytes,
  total,
  percent = false,
  testId,
}: {
  icon: LucideIcon;
  label: string;
  bytes: number;
  total: number;
  percent?: boolean;
  testId?: string;
}) {
  return (
    <div data-testid={testId}>
      <MetricBar
        icon={<Icon size={16} aria-hidden />}
        label={label}
        percentage={(bytes / total) * 100}
        value={
          percent ? (
            `${number((bytes / total) * 100, bytes / total < 0.1 ? 1 : 0)}%`
          ) : (
            <ByteValue bytes={bytes} />
          )
        }
      />
    </div>
  );
}

const LIST = 10;

/** The model's newest requests in YunUI's DataTable: sortable, one card per request on a phone. */
export function ModelRecent({ model }: { model: EngineModelStatus }) {
  const { recent } = useSignals();
  const rows = useMemo(
    () => modelRows(recent.rows, model.id).slice(0, LIST),
    [recent.rows, model.id],
  );
  const now = useNow(rows.length > 0);
  const NotMeasured = () => (
    <EmptyValue
      label={t("models.detail.live.notMeasured")}
      why={t("models.detail.live.notMeasuredWhy")}
    />
  );
  const figure = (
    id: "tokens" | "ttft" | "speed",
    value: (r: Row) => number,
    cell: (r: Row) => ReactNode,
  ): DataTableColumn<Row> => ({
    id,
    header: t(`models.detail.live.col.${id}`),
    align: "right",
    width: "content",
    sortable: true,
    sortValue: value,
    card: "field",
    cell: (r) => (
      <span className="whitespace-nowrap font-mono tabular-nums">
        {cell(r)}
      </span>
    ),
  });
  const columns: DataTableColumn<Row>[] = [
    {
      id: "when",
      header: t("models.detail.live.col.when"),
      resizable: false,
      minWidth: 80,
      sortable: true,
      sortValue: (r) => when(r) ?? -1,
      card: "title",
      cell: (r) => {
        const at = when(r);
        return (
          <span className="whitespace-nowrap font-medium">
            {at != null ? (
              relative(Math.max(0, now / 1000 - at))
            ) : (
              <NotMeasured />
            )}
          </span>
        );
      },
    },
    {
      id: "outcome",
      header: t("models.detail.live.col.outcome"),
      width: "content",
      card: "aside",
      cell: (r) => (r.outcome ? outcomeLabel(r.outcome) : <NotMeasured />),
    },
    figure(
      "tokens",
      (r) => r.completion_tokens ?? -1,
      (r) =>
        r.modality ? (
          <UnitsText modality={r.modality} units={r.units} />
        ) : r.completion_tokens != null ? (
          `${number(r.prompt_tokens ?? 0, 0)} → ${number(r.completion_tokens, 0)}`
        ) : (
          <NotMeasured />
        ),
    ),
    figure(
      "ttft",
      (r) => r.ttft_ms ?? -1,
      (r) => (r.ttft_ms != null ? formatMs(r.ttft_ms) : <NotMeasured />),
    ),
    figure(
      "speed",
      (r) => rowSpeed(r)?.value ?? r.prefill_tps ?? -1,
      (r) => {
        if (r.modality)
          return <UnitRateText modality={r.modality} units={r.units} />;
        if (prefillOnly(r))
          return `${t("models.detail.live.prefillOnly")} · ${number(r.prefill_tps ?? 0, 0)} ${unitLabel("tps")}`;
        const speed = rowSpeed(r);
        return speed ? (
          `${number(speed.value, speed.digits)} ${unitLabel(speed.unit)}`
        ) : (
          <NotMeasured />
        );
      },
    ),
  ];
  return (
    <Section
      title={t("models.detail.live.recentTitle")}
      hint={t("models.detail.recent.hint")}
      meta={
        <a
          className="underline underline-offset-2"
          href="#/requests"
          data-testid="model-all-requests"
        >
          {t("models.detail.live.allRequests")}
        </a>
      }
      data-testid="model-recent-section"
    >
      {rows.length === 0 ? (
        <Card>
          <div className="p-4">
            <EmptyValue
              label={t("models.detail.live.noRequests")}
              why={t("models.detail.live.noRequestsWhy")}
            />
          </div>
        </Card>
      ) : (
        <div data-testid="model-live">
          <div data-testid="model-recent">
            <DataTable
              label={t("models.detail.live.recentTitle")}
              labels={tableLabels()}
              columnMenu={false}
              responsive
              defaultSort={{ column: "when", direction: "desc" }}
              columns={columns}
              rows={rows}
              rowId={(r) => String(r.id)}
              rowProps={() => ({ "data-testid": "model-recent-row" })}
            />
          </div>
        </div>
      )}
    </Section>
  );
}

/** Yunxin's chip rows in a card; each chip's reason is its title. */
export function ModelChips({ chips }: { chips: Chip[] }) {
  if (chips.length === 0)
    return (
      <p className="text-sm text-muted-foreground">
        {t("models.detail.caps.none")}
      </p>
    );
  return (
    <div className="flex flex-wrap gap-1.5" data-testid="engine-chips">
      {chips.map((c) => (
        <Tag key={c.key} title={c.why}>
          {c.label}
        </Tag>
      ))}
    </div>
  );
}

/** The raw card the server answers with, folded in YunUI's DisclosureCard (its code block copies it). */
export function ModelCardRaw({
  card,
  error,
  online,
}: {
  card: unknown;
  error: string;
  online: boolean;
}) {
  const text = card ? JSON.stringify(card, null, 2) : "";
  return (
    <Section
      title={t("models.detail.card.title")}
      hint={t("models.detail.card.description")}
      data-testid="model-card-section"
    >
      <DisclosureCard title={t("models.detail.card.show")}>
        {error ? (
          <Alert variant="error">{error}</Alert>
        ) : card ? (
          <CodeBlock language="json">{text}</CodeBlock>
        ) : (
          <StateMessage
            size="line"
            status={online ? "loading" : "empty"}
            title={
              online
                ? t("models.detail.card.loading")
                : t("models.detail.card.offline")
            }
          />
        )}
      </DisclosureCard>
    </Section>
  );
}

/** Yunxin's ghost "show more" disclosure around dense detail: collapsed by default. */
export function Disclosure({
  label,
  hideLabel,
  children,
  ...props
}: {
  label: string;
  hideLabel: string;
  children: ReactNode;
  "data-testid"?: string;
}) {
  const [open, setOpen] = useState(false);
  return (
    <Collapsible open={open} onOpenChange={setOpen} {...props}>
      <CollapsibleTrigger asChild>
        <Button variant="ghost" size="sm">
          {open ? hideLabel : label}
          <ChevronDown
            size={14}
            className={`transition-transform ${open ? "rotate-180" : ""}`}
          />
        </Button>
      </CollapsibleTrigger>
      <CollapsibleContent>
        <div className="mt-3 space-y-3">{children}</div>
      </CollapsibleContent>
    </Collapsible>
  );
}
