import { useMemo, useState, type ReactNode } from "react";
import {
  AreaChart,
  Button,
  EmptyValue,
  SegmentedBar,
  Table,
  Tbody,
  Td,
  Th,
  Thead,
  Tr,
  Tag,
} from "@yuhuanowo/yunui";
import {
  Activity,
  Check,
  ChevronDown,
  Copy,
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
import { outcomeLabel } from "./recentRequests";
import { UnitRateText, UnitsText } from "./RequestParts";
import { unitLabel } from "./unit-label";
import type { Row } from "./RequestTrace";
import { useSignals } from "./signals";
import { number, useNow } from "./ui";

/** Yunxin's section heading: h2 + a one-line muted hint, optional right-aligned meta. */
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
      <div className="mb-1 flex items-baseline justify-between gap-3">
        <h2 className="heading-md">{title}</h2>
        {meta && <span className="text-sm text-muted-foreground">{meta}</span>}
      </div>
      {hint && (
        <p className="mb-4 max-w-2xl text-sm text-muted-foreground">{hint}</p>
      )}
      {children}
    </section>
  );
}

/** Yunxin's MetricCard (model-detail-view.tsx), the value slot also takes a node for "not measured". */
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
  const toneClass =
    tone === "accent"
      ? "text-primary"
      : tone === "good"
        ? "text-emerald-500"
        : "text-muted-foreground";
  return (
    <div className="card flex flex-col gap-1 p-4" {...props}>
      <div className="flex items-center gap-1.5 text-xs font-medium text-muted-foreground">
        <Icon size={14} className={toneClass} /> {label}
      </div>
      <div className="text-2xl font-semibold tracking-tight tabular-nums">
        {value}
        {unit && (
          <span className="ml-1 text-xs font-normal text-muted-foreground">
            {unit}
          </span>
        )}
      </div>
      {sub && <div className="text-xs text-muted-foreground">{sub}</div>}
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
      className="text-sm font-normal"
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
        <div className="grid grid-cols-2 gap-3 md:grid-cols-3 xl:grid-cols-5">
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
              <div
                className="card overflow-hidden p-4"
                data-testid="model-spark"
              >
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
            )}
            {ttfts.length > 1 && (
              <div
                className="card overflow-hidden p-4"
                data-testid="model-spark"
              >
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
            )}
          </div>
        ) : (
          <div className="card p-5">
            <EmptyValue
              label={t("models.detail.live.noRequests")}
              why={t("models.detail.live.noRequestsWhy")}
              className="text-sm"
            />
          </div>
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
        <div className="card p-5">
          <p className="text-sm text-muted-foreground">
            {t("models.detail.memory.unknown")}
          </p>
        </div>
      ) : (
        <div className="card space-y-3 p-5" data-testid="model-memory-parts">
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
    <div className="flex items-center gap-3" data-testid={testId}>
      <div className="flex w-32 shrink-0 items-center gap-2 sm:w-40">
        <Icon
          size={16}
          className="shrink-0 text-muted-foreground"
          aria-hidden
        />
        <span className="truncate text-sm">{label}</span>
      </div>
      <SegmentedBar
        className="flex-1"
        height={8}
        total={total}
        segments={[{ value: bytes, tone: "neutral" }]}
        label={label}
      />
      <div className="w-24 shrink-0 text-right font-mono text-xs tabular-nums">
        {percent ? (
          `${number((bytes / total) * 100, bytes / total < 0.1 ? 1 : 0)}%`
        ) : (
          <ByteValue bytes={bytes} />
        )}
      </div>
    </div>
  );
}

type SortKey = "when" | "tokens" | "ttft" | "speed";
const LIST = 10;

/** Yunxin's provider-table: a rounded card holding a sortable table; the entity cell is the request's time. */
export function ModelRecent({ model }: { model: EngineModelStatus }) {
  const { recent } = useSignals();
  const rows = useMemo(
    () => modelRows(recent.rows, model.id),
    [recent.rows, model.id],
  );
  const now = useNow(rows.length > 0);
  const [sort, setSort] = useState<{ key: SortKey; dir: "asc" | "desc" }>({
    key: "when",
    dir: "desc",
  });
  const toggle = (key: SortKey) =>
    setSort((s) =>
      s.key === key
        ? { key, dir: s.dir === "desc" ? "asc" : "desc" }
        : { key, dir: "desc" },
    );
  const dir = (key: SortKey) => (sort.key === key ? sort.dir : false);
  const shown = useMemo(() => {
    const value = (r: Row): number =>
      sort.key === "when"
        ? (when(r) ?? -1)
        : sort.key === "tokens"
          ? (r.completion_tokens ?? -1)
          : sort.key === "ttft"
            ? (r.ttft_ms ?? -1)
            : (rowSpeed(r)?.value ?? r.prefill_tps ?? -1);
    return rows
      .slice(0, LIST)
      .sort((a, b) =>
        sort.dir === "asc" ? value(a) - value(b) : value(b) - value(a),
      );
  }, [rows, sort]);
  const NotMeasured = () => (
    <EmptyValue
      label={t("models.detail.live.notMeasured")}
      why={t("models.detail.live.notMeasuredWhy")}
      className="text-xs"
    />
  );
  const cellsOf = (r: Row) => {
    const at = when(r);
    const speed = rowSpeed(r);
    return {
      when:
        at != null ? relative(Math.max(0, now / 1000 - at)) : <NotMeasured />,
      outcome: r.outcome ? outcomeLabel(r.outcome) : <NotMeasured />,
      tokens: r.modality ? (
        <UnitsText modality={r.modality} units={r.units} />
      ) : r.completion_tokens != null ? (
        `${number(r.prompt_tokens ?? 0, 0)} → ${number(r.completion_tokens, 0)}`
      ) : (
        <NotMeasured />
      ),
      ttft: r.ttft_ms != null ? formatMs(r.ttft_ms) : <NotMeasured />,
      speed: r.modality ? (
        <UnitRateText modality={r.modality} units={r.units} />
      ) : prefillOnly(r) ? (
        `${t("models.detail.live.prefillOnly")} · ${number(r.prefill_tps ?? 0, 0)} ${unitLabel("tps")}`
      ) : speed ? (
        `${number(speed.value, speed.digits)} ${unitLabel(speed.unit)}`
      ) : (
        <NotMeasured />
      ),
    };
  };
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
        <div className="card p-5">
          <EmptyValue
            label={t("models.detail.live.noRequests")}
            why={t("models.detail.live.noRequestsWhy")}
            className="text-sm"
          />
        </div>
      ) : (
        <div
          className="card hidden overflow-hidden p-0 md:block"
          data-testid="model-live"
        >
          <Table
            scrollLabel={t("models.detail.live.recentTitle")}
            className="min-w-[560px] [&_td]:px-3 [&_th]:px-3"
            data-testid="model-recent"
          >
            <Thead>
              <Tr>
                <Th onSort={() => toggle("when")} sortDirection={dir("when")}>
                  {t("models.detail.live.col.when")}
                </Th>
                <Th>{t("models.detail.live.col.outcome")}</Th>
                <Th
                  className="w-[1%] whitespace-nowrap"
                  align="right"
                  onSort={() => toggle("tokens")}
                  sortDirection={dir("tokens")}
                >
                  {t("models.detail.live.col.tokens")}
                </Th>
                <Th
                  className="w-[1%] whitespace-nowrap"
                  align="right"
                  onSort={() => toggle("ttft")}
                  sortDirection={dir("ttft")}
                >
                  {t("models.detail.live.col.ttft")}
                </Th>
                <Th
                  className="w-[1%] whitespace-nowrap"
                  align="right"
                  onSort={() => toggle("speed")}
                  sortDirection={dir("speed")}
                >
                  {t("models.detail.live.col.speed")}
                </Th>
              </Tr>
            </Thead>
            <Tbody>
              {shown.map((r) => {
                const c = cellsOf(r);
                return (
                  <Tr key={r.id} data-testid="model-recent-row">
                    <Td className="whitespace-nowrap font-medium">{c.when}</Td>
                    <Td>{c.outcome}</Td>
                    <Td className="whitespace-nowrap text-right font-mono tabular-nums">
                      {c.tokens}
                    </Td>
                    <Td className="whitespace-nowrap text-right font-mono tabular-nums">
                      {c.ttft}
                    </Td>
                    <Td className="whitespace-nowrap text-right font-mono tabular-nums">
                      {c.speed}
                    </Td>
                  </Tr>
                );
              })}
            </Tbody>
          </Table>
        </div>
      )}
      {rows.length > 0 && (
        // Yunxin's phone pattern for its provider table: compact cards, a fixed 3-up grid of mono values.
        <div className="space-y-2 md:hidden" data-testid="model-recent-cards">
          {shown.map((r) => {
            const c = cellsOf(r);
            return (
              <div
                key={r.id}
                className="overflow-hidden rounded-xl border border-border p-3"
                data-testid="model-recent-card"
              >
                <div className="flex items-center justify-between gap-2 text-sm">
                  <span className="font-medium">{c.when}</span>
                  <span className="text-muted-foreground">{c.outcome}</span>
                </div>
                <div className="mt-3 grid grid-cols-3 gap-x-3 gap-y-2">
                  {(
                    [
                      ["tokens", c.tokens],
                      ["ttft", c.ttft],
                      ["speed", c.speed],
                    ] as const
                  ).map(([k, v]) => (
                    <div key={k} className="flex min-w-0 flex-col gap-0.5">
                      <span className="truncate text-[10px] uppercase tracking-wide text-muted-foreground">
                        {t(`models.detail.live.col.${k}`)}
                      </span>
                      <span className="break-words font-mono text-sm tabular-nums">
                        {v}
                      </span>
                    </div>
                  ))}
                </div>
              </div>
            );
          })}
        </div>
      )}
    </Section>
  );
}

export interface Chip {
  key: string;
  label: string;
  why: string;
}

/** What the engine runs (loaded) or would run (not loaded) for this checkpoint, from the model card's own blocks. */
export function engineChips(p: Profile | null, loaded: boolean): Chip[] {
  if (!p) return [];
  const chips: Chip[] = [];
  const s = loaded ? p.serving : null;
  if (s?.layer)
    chips.push({
      key: "layer",
      label: s.layer,
      why: t("models.detail.caps.why.layer"),
    });
  if (s?.drafter?.inUse)
    chips.push({
      key: "drafter",
      label: t("models.detail.facts.drafter", { kind: s.drafter.kind ?? "" }),
      why: p.drafter?.reason ?? t("models.detail.caps.why.drafter"),
    });
  else if (!loaded && p.drafter && p.drafter.kind !== "none")
    chips.push({
      key: "drafter",
      label: t("models.detail.facts.drafter", { kind: p.drafter.kind }),
      why: p.drafter.reason ?? t("models.detail.caps.why.drafterPlan"),
    });
  if (p.prefixCache?.supported)
    chips.push({
      key: "prefix",
      label: t("models.detail.facts.prefix"),
      why: p.prefixCache.reason ?? t("models.detail.caps.why.prefix"),
    });
  if (s?.expertStreaming?.active)
    chips.push({
      key: "streaming",
      label: t("models.detail.facts.streaming"),
      why: t("models.detail.caps.why.streaming"),
    });
  if (p.support?.label)
    chips.push({
      key: "tier",
      label: p.support.label,
      why: t("models.detail.caps.why.tier"),
    });
  return chips;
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

/** The raw card, collapsed behind Yunxin's ghost "show more" disclosure, with a copy button. */
export function ModelCardRaw({
  card,
  error,
  online,
}: {
  card: unknown;
  error: string;
  online: boolean;
}) {
  const [open, setOpen] = useState(false);
  const [copied, setCopied] = useState(false);
  const text = card ? JSON.stringify(card, null, 2) : "";
  return (
    <Section
      title={t("models.detail.card.title")}
      hint={t("models.detail.card.description")}
      data-testid="model-card-section"
    >
      <div className="flex flex-wrap items-center gap-2">
        <Button
          variant="ghost"
          size="sm"
          className="h-auto px-1 text-primary"
          aria-expanded={open}
          onClick={() => setOpen((o) => !o)}
        >
          {open ? t("models.detail.card.hide") : t("models.detail.card.show")}
          <ChevronDown
            size={14}
            className={`transition-transform ${open ? "rotate-180" : ""}`}
          />
        </Button>
        {open && text && (
          <Button
            variant="ghost"
            size="sm"
            className="h-auto px-1"
            onClick={() => {
              void navigator.clipboard?.writeText(text).then(() => {
                setCopied(true);
                setTimeout(() => setCopied(false), 1500);
              });
            }}
          >
            {copied ? <Check size={14} /> : <Copy size={14} />}
            {copied
              ? t("models.detail.card.copied")
              : t("models.detail.card.copy")}
          </Button>
        )}
      </div>
      {open && (
        <div className="mt-3">
          {error ? (
            <p role="alert" className="text-sm text-error">
              {error}
            </p>
          ) : card ? (
            <CodeBlock language="json">{text}</CodeBlock>
          ) : (
            <p role="status" className="text-sm text-muted-foreground">
              {online
                ? t("models.detail.card.loading")
                : t("models.detail.card.offline")}
            </p>
          )}
        </div>
      )}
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
    <div {...props}>
      <Button
        variant="ghost"
        size="sm"
        className="h-auto px-1 text-primary"
        aria-expanded={open}
        onClick={() => setOpen((o) => !o)}
      >
        {open ? hideLabel : label}
        <ChevronDown
          size={14}
          className={`transition-transform ${open ? "rotate-180" : ""}`}
        />
      </Button>
      {open && <div className="mt-3 space-y-3">{children}</div>}
    </div>
  );
}
