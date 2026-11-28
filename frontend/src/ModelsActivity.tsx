import { EmptyValue } from "@yuhuanowo/yunui";
import { ModelName } from "./ModelName";
import { ModelMultiPicker } from "./LazyModelPicker";
import { identityOf } from "./model-directory";
import { useMemo, useState } from "react";
import { Card, StatusIndicator } from "@yuhuanowo/yunui";
import type { MetricSeries } from "@yuhuanowo/yunui/charts";
import { ChartCard, SeriesChart } from "./AnalyticsPanels";
import { SegmentedTray } from "./SegmentedTray";
import { ByteValue } from "./ByteValue";
import type { EngineModelStatus, EngineStatus } from "./api";
import { has, t, tr } from "./i18n/index.ts";
import {
  UNIT_KEYS,
  unitRate,
  modelSeriesData,
  type ChartMetric as Metric,
  orderModels,
  parseActivity,
  parseMemory,
  type ActivityView,
  type RateView,
} from "./model-activity.ts";
import type { SeriesPoint } from "./series";
import { relative } from "./i18n/format.ts";
import { lastRate, shortReply } from "./model-live";
import { useSignals } from "./signals";
import { clock, elapsed, modelLabel, number, sizeGb } from "./ui";

/** The label of a rate or unit; an id the console has no wording for shows as its own name. */
const rateLabel = (id: string) =>
  has(`models.rate.${id}`) ? tr(`models.rate.${id}`) : id;
const unitLabel = (id: string) =>
  has(`models.unit.${id}`) ? tr(`models.unit.${id}`) : id;

/** A rate with its unit, "—" when the engine measured nothing in the window (unknown is not 0). */
export function rateText(r: RateView): string {
  if (r.value == null) return "—";
  return `${number(r.value, r.digits)} ${unitLabel(r.unit)}`;
}

/** A rate nothing has measured yet: says what is missing and why, never a bare dash. */
function EmptyRate({
  id,
  view,
  modelId,
}: {
  id: string;
  view?: ActivityView;
  modelId?: string;
}) {
  const { recent } = useSignals();
  // A model whose requests only prefill (max_tokens 1) has no decode speed to show: its prefill speed stands in,
  // named as such, so the row never reads as "nothing measured".
  const last =
    modelId && (id === "decode_tps" || id === "prefill_tps")
      ? (lastRate(recent.rows, modelId, id) ??
        (id === "decode_tps"
          ? lastRate(recent.rows, modelId, "prefill_tps")
          : null))
      : null;
  if (last && view && view.requests === 0)
    return (
      <span
        title={t("models.rate.whyLast", { s: Math.round(view.windowS) })}
        data-testid="rate-last-known"
        className="text-xs"
      >
        {t("models.rate.lastKnown", {
          value: `${last.id === id ? "" : `${rateLabel(last.id)} `}${number(last.value, last.id === "decode_tps" ? 1 : 0)} ${unitLabel("tps")}${shortReply(last) ? ` (${t("models.rate.shortReply", { n: last.tokens ?? 0 })})` : ""}`,
          age: relative(Math.max(0, Date.now() / 1000 - last.t)),
        })}
      </span>
    );
  // A model that served requests, just not in the window, is not "never decoded": say the window.
  if (view && view.requests === 0 && view.totalRequests > 0) {
    const s = Math.round(view.windowS);
    return (
      <EmptyValue
        label={t("models.rate.emptyWindow", { s })}
        why={t("models.rate.whyWindow", { n: view.totalRequests, s })}
        className="text-xs"
      />
    );
  }
  const known = has(`models.rate.empty.${id}`);
  return (
    <EmptyValue
      label={tr(
        known ? `models.rate.empty.${id}` : "models.rate.empty.generic",
      )}
      why={tr(known ? `models.rate.why.${id}` : "models.rate.why.generic")}
      className="text-xs"
    />
  );
}

export function RateList({
  view,
  max = 3,
  testId,
  modelId,
}: {
  view: ActivityView;
  max?: number;
  testId?: string;
  modelId?: string;
}) {
  return (
    <dl
      className="grid grid-cols-[auto_1fr] gap-x-3 gap-y-0.5 text-xs"
      data-testid={testId}
    >
      {view.rates.slice(0, max).map((r) => (
        <div key={r.id} className="contents">
          <dt className="text-muted-foreground">{rateLabel(r.id)}</dt>
          <dd className="text-right tabular-nums" data-rate={r.id}>
            {r.value == null ? (
              <EmptyRate id={r.id} view={view} modelId={modelId} />
            ) : (
              rateText(r)
            )}
          </dd>
        </div>
      ))}
    </dl>
  );
}

/** One loaded model: what it holds and what it is doing, in the unit of its own modality. */
export function ModelCard({
  model,
  onOpen,
}: {
  model: EngineModelStatus;
  onOpen: (id: string) => void;
}) {
  const activity = parseActivity(model);
  const memory = parseMemory(model);
  return (
    <Card
      className="relative min-w-0 p-4 transition-colors hover:bg-muted/30"
      data-testid={`model-card-${model.id}`}
    >
      <ModelName
        id={model.id}
        size="card"
        link
        stretch
        modalities
        meta={
          <StatusIndicator
            status={
              model.loading ? "away" : model.loaded ? "online" : "neutral"
            }
          />
        }
      />
      <div>
        <div className="mt-2 flex items-baseline justify-between gap-2 text-xs text-muted-foreground">
          <span>
            {model.loaded && !model.loading
              ? [
                  model.expires_in_s != null
                    ? t("overview.models.unloadIn", {
                        t: elapsed(model.expires_in_s),
                      })
                    : model.pinned
                      ? t("overview.models.pinned")
                      : t("overview.models.loaded"),
                  activity && activity.active > 0
                    ? t("overview.models.inFlight", { n: activity.active })
                    : t("overview.models.idle"),
                ].join(" · ")
              : model.loading
                ? t("overview.models.loading")
                : t("overview.models.notLoaded")}
          </span>
          <span className="tabular-nums" data-testid="model-memory">
            {memory?.totalBytes != null ? (
              <ByteValue bytes={memory.totalBytes} />
            ) : (
              sizeGb(model.size_gb)
            )}
            {memory?.weightsEstimated
              ? ` ${t("overview.models.estimate")}`
              : ""}
          </span>
        </div>
        {model.loaded && activity && (
          <div className="mt-2 border-t border-border/60 pt-2">
            <RateList view={activity} modelId={model.id} />
            <p className="mt-1 text-xs text-muted-foreground">
              {activity.requests > 0
                ? t("overview.models.windowRequests", {
                    n: activity.requests,
                    s: Math.round(activity.windowS),
                  })
                : t("overview.models.noRecent", {
                    n: activity.totalRequests,
                  })}
            </p>
          </div>
        )}
        {model.loaded && !activity && (
          <p className="mt-2 text-xs text-muted-foreground">
            {t("overview.models.noActivity")}
          </p>
        )}
      </div>
    </Card>
  );
}

/** A loaded model's live line for a list row: in flight, its headline rate, the memory it holds. */
export function ModelActivityCell({ model }: { model: EngineModelStatus }) {
  if (!model.loaded) return <span className="text-muted-foreground">—</span>;
  const activity = parseActivity(model);
  const head = activity?.rates[0];
  return (
    <div
      className="space-y-0.5 text-xs tabular-nums"
      data-testid="model-activity-cell"
    >
      <div className="truncate">
        {activity && activity.active > 0
          ? t("overview.models.inFlight", { n: activity.active })
          : t("overview.models.idle")}
        {head && (
          <span className="text-muted-foreground">
            {" · "}
            {head.value == null ? (
              <EmptyRate id={head.id} view={activity} modelId={model.id} />
            ) : (
              `${rateLabel(head.id)} ${rateText(head)}`
            )}
          </span>
        )}
      </div>
    </div>
  );
}

/** Every model at once: a card per model (the per-model chart is :func:`ModelsChart`, in the Performance section). */
export function ModelsActivity({
  status,
  onOpen,
  max = 12,
}: {
  status: EngineStatus | null;
  onOpen: (id: string) => void;
  max?: number;
}) {
  const models = useMemo(
    () => orderModels(status?.models ?? []).slice(0, max),
    [status?.models, max],
  );
  if (!status || models.length === 0) return null;
  return (
    <div className="space-y-4" data-testid="models-activity">
      <div
        className="grid gap-3 sm:grid-cols-2 xl:grid-cols-3"
        data-testid="model-cards"
      >
        {models.map((m) => (
          <ModelCard key={m.id} model={m} onOpen={onOpen} />
        ))}
      </div>
    </div>
  );
}

/**
 * One line per loaded model over the page's time range (the recorded per-model series from the console, so it is
 * full on load and works for every range). A model can be taken off the chart (and put back) with its chip.
 */
export function ModelsChart({
  status,
  points,
  liveWindowMs,
  maxGap,
  max = 12,
}: {
  status: EngineStatus | null;
  points: readonly SeriesPoint[];
  liveWindowMs?: number;
  maxGap: number;
  max?: number;
}) {
  const [metric, setMetric] = useState<Metric>("requests");
  const [hidden, setHidden] = useState<string[]>([]);
  const models = useMemo(
    () => orderModels(status?.models ?? []).slice(0, max),
    [status?.models, max],
  );
  const loaded = models.filter((m) => m.loaded);
  const shown = loaded.map((m) => m.id).filter((id) => !hidden.includes(id));
  const data = useMemo(
    () => modelSeriesData(points, shown, metric),
    [points, shown, metric],
  );
  const series: MetricSeries[] = shown.map((id) => ({
    key: id,
    label: modelLabel(id),
    raw: metric !== "memory",
  }));
  const busy = loaded.some((m) => (parseActivity(m)?.active ?? 0) > 0);
  if (!status || loaded.length === 0) return null;
  return (
    <ChartCard
      data-testid="models-chart"
      title={t("overview.models.chartTitle")}
      description={t("overview.models.chartDesc")}
      action={
        <SegmentedTray
          aria-label={t("overview.models.metric")}
          value={metric}
          onChange={setMetric}
          options={[
            { value: "requests", label: t("overview.models.mRequests") },
            { value: "active", label: t("overview.models.mActive") },
            { value: "memory", label: t("overview.models.mMemory") },
          ]}
        />
      }
    >
      <div
        className="mb-2 flex flex-wrap gap-1.5"
        role="group"
        aria-label={t("overview.models.pick")}
      >
        {loaded.map((m) => {
          const on = !hidden.includes(m.id);
          return (
            <button
              key={m.id}
              type="button"
              aria-pressed={on}
              data-testid={`model-chip-${m.id}`}
              onClick={() =>
                setHidden((h) =>
                  on ? [...h, m.id] : h.filter((x) => x !== m.id),
                )
              }
              className={`rounded-full border px-2.5 py-0.5 text-xs transition-colors ${
                on
                  ? "border-foreground/40 bg-muted text-foreground"
                  : "border-border text-muted-foreground"
              }`}
            >
              {modelLabel(m.id)}
            </button>
          );
        })}
      </div>
      <SeriesChart
        busy={busy}
        data={data}
        series={series}
        height={200}
        ariaLabel={t("overview.models.chartAria")}
        formatX={clock}
        formatY={(v: number) => number(v, metric === "memory" ? 1 : 0)}
        maxGap={maxGap}
        liveWindowMs={liveWindowMs}
        tools={{ expand: true }}
        expandTitle={t("overview.models.chartTitle")}
      />
    </ChartCard>
  );
}

/** The model detail page's activity block: every rate of its family, what it holds, how much it has done. */
export function ModelActivityBlock({
  model,
  bare = false,
}: {
  model: EngineModelStatus;
  /** The Live tab: no memory list (it has its own strip), and an idle window shows one line, not empty rates. */
  bare?: boolean;
}) {
  const activity = parseActivity(model);
  const memory = bare ? null : parseMemory(model);
  if (!model.loaded) return null;
  return (
    <div className="space-y-3" data-testid="model-activity">
      {activity ? (
        <>
          {(!bare || activity.requests > 0) && (
            <RateList
              view={activity}
              max={6}
              testId="model-activity-rates"
              modelId={model.id}
            />
          )}
          <p className="text-xs text-muted-foreground">
            {activity.requests > 0
              ? t("overview.models.windowRequests", {
                  n: activity.requests,
                  s: Math.round(activity.windowS),
                })
              : t("overview.models.noRecent", { n: activity.totalRequests })}
            {activity.active > 0
              ? ` · ${t("overview.models.inFlight", { n: activity.active })}`
              : ""}
          </p>
        </>
      ) : (
        <p className="text-sm text-muted-foreground">
          {t("overview.models.noActivity")}
        </p>
      )}
      {memory && (
        <dl
          className="grid grid-cols-[auto_1fr] gap-x-3 gap-y-0.5 border-t border-border/60 pt-2 text-xs"
          data-testid="model-memory-parts"
        >
          {(
            [
              ["weights", memory.weightsBytes],
              ["apc", memory.apcBytes],
              ["kv", memory.kvBytes],
            ] as const
          )
            .filter(([part, bytes]) => part === "weights" || bytes != null)
            .map(([part, bytes]) => (
              <div key={part} className="contents">
                <dt className="text-muted-foreground">
                  {t(`models.detail.memory.part.${part}`)}
                </dt>
                <dd className="text-right tabular-nums">
                  {bytes != null ? <ByteValue bytes={bytes} /> : "—"}
                  {part === "weights" && memory.weightsEstimated
                    ? ` ${t("overview.models.estimate")}`
                    : ""}
                </dd>
              </div>
            ))}
        </dl>
      )}
    </div>
  );
}

// i18n-keys: requests.unit.
const unitCountLabel = (id: string, n: number) =>
  has(`requests.unit.${id}`)
    ? tr(`requests.unit.${id}`, { n: number(n, id === "audio_s" ? 1 : 0) })
    : `${n} ${id}`;

/** What a non-text request measured ("32 items", "120 chars · 8.0 s audio"): the usage column of a request row. */
export function UnitsText({
  modality,
  units,
  tokens,
}: {
  modality?: string;
  units?: Record<string, number>;
  tokens?: number;
}) {
  if (!modality || !units) return null;
  const parts = UNIT_KEYS.filter((k) => units[k] != null && units[k] > 0).map(
    (k) => unitCountLabel(k, units[k]),
  );
  if (tokens) parts.push(unitCountLabel("tokens", tokens));
  return (
    <span data-testid="request-units" data-modality={modality}>
      {parts.length ? parts.join(" · ") : "—"}
    </span>
  );
}

/** The request's own speed in its family's unit, "—" when it could not be told. */
export function UnitRateText({
  modality,
  units,
}: {
  modality?: string;
  units?: Record<string, number>;
}) {
  const r = unitRate(modality, units);
  return (
    <span data-testid="request-unit-rate">
      {r ? `${number(r.value, r.digits)} ${unitLabel(r.unit)}` : "—"}
    </span>
  );
}

/** Models to show in a list: pick one or several from a searchable picker; nothing picked shows every model. Hidden with one model. */
const kindOf = (id: string): string => identityOf(id).kind ?? "";

export function ModelFilter({
  models,
  selected,
  onChange,
  className = "",
  reserve = false,
}: {
  models: readonly string[];
  selected: readonly string[];
  onChange: (next: string[]) => void;
  className?: string;
  /** Hold the filter's row while there is nothing to pick (it has a row of its own). */
  reserve?: boolean;
}) {
  // On a row of its own the row is held while there is nothing to pick, so the filter arriving with the second
  // model's first request does not push the list down.
  if (models.length < 2)
    return reserve ? (
      <div
        aria-hidden="true"
        className={`h-9 ${className}`}
        data-testid="request-model-filter-slot"
      />
    ) : null;
  return (
    <div
      className={`flex flex-wrap items-center gap-1.5 ${className}`}
      data-testid="request-model-filter"
    >
      <ModelMultiPicker
        label={t("requests.list.modelFilter")}
        models={models.map((id) => ({ id, kind: kindOf(id) }))}
        value={[...selected]}
        onChange={onChange}
        className="w-full sm:w-72"
      />
    </div>
  );
}
