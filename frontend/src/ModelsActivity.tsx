import { useMemo, useState } from "react";
import { Card, StatusIndicator } from "@yuhuanowo/yunui";
import { HoverRow } from "@yuhuanowo/yunui/patterns";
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
  shownKind,
  type ActivityView,
  type RateView,
} from "./model-activity.ts";
import type { SeriesPoint } from "./series";
import { clock, elapsed, modelLabel, number, sizeGb } from "./ui";

/** The label of a rate or unit; an id the console has no wording for shows as its own name. */
const rateLabel = (id: string) =>
  has(`models.rate.${id}`) ? tr(`models.rate.${id}`) : id;
const unitLabel = (id: string) =>
  has(`models.unit.${id}`) ? tr(`models.unit.${id}`) : id;
const kindLabel = (id: string) =>
  has(`models.kind.${id}`) ? tr(`models.kind.${id}`) : id;

/** A rate with its unit, "—" when the engine measured nothing in the window (unknown is not 0). */
export function rateText(r: RateView): string {
  if (r.value == null) return "—";
  return `${number(r.value, r.digits)} ${unitLabel(r.unit)}`;
}

export function RateList({
  view,
  max = 3,
  testId,
}: {
  view: ActivityView;
  max?: number;
  testId?: string;
}) {
  return (
    <dl
      className="grid grid-cols-[auto_1fr] gap-x-3 gap-y-0.5 text-xs"
      data-testid={testId}
    >
      {view.rates.slice(0, max).map((r) => (
        <div key={r.id} className="contents">
          <dt className="text-muted-foreground">
            {rateLabel(r.id)}
          </dt>
          <dd className="text-right tabular-nums" data-rate={r.id}>
            {rateText(r)}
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
    <Card className="min-w-0 p-0" data-testid={`model-card-${model.id}`}>
      <HoverRow
        onClick={() => onOpen(model.id)}
        aria-label={t("overview.models.open", { name: modelLabel(model.id) })}
        className="block w-full px-4 py-3"
      >
        <div className="flex items-center gap-2">
          <StatusIndicator
            status={
              model.loading ? "away" : model.loaded ? "online" : "neutral"
            }
          />
          <span className="min-w-0 flex-1 truncate text-sm font-medium">
            {modelLabel(model.id)}
          </span>
          <span className="text-xs text-muted-foreground">
            {kindLabel(shownKind(model))}
          </span>
        </div>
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
            {memory?.weightsEstimated ? ` ${t("overview.models.estimate")}` : ""}
          </span>
        </div>
        {model.loaded && activity && (
          <div className="mt-2 border-t border-border/60 pt-2">
            <RateList view={activity} />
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
      </HoverRow>
    </Card>
  );
}

/** A loaded model's live line for a list row: in flight, its headline rate, the memory it holds. */
export function ModelActivityCell({ model }: { model: EngineModelStatus }) {
  if (!model.loaded) return <span className="text-muted-foreground">—</span>;
  const activity = parseActivity(model);
  const head = activity?.rates[0];
  return (
    <div className="space-y-0.5 text-xs tabular-nums" data-testid="model-activity-cell">
      <div>
        {activity && activity.active > 0
          ? t("overview.models.inFlight", { n: activity.active })
          : t("overview.models.idle")}
        {head && (
          <span className="text-muted-foreground">
            {" · "}
            {rateLabel(head.id)} {rateText(head)}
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
export function ModelActivityBlock({ model }: { model: EngineModelStatus }) {
  const activity = parseActivity(model);
  const memory = parseMemory(model);
  if (!model.loaded) return null;
  return (
    <div className="space-y-3" data-testid="model-activity">
      {activity ? (
        <>
          <RateList view={activity} max={6} testId="model-activity-rates" />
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
        <dl className="grid grid-cols-[auto_1fr] gap-x-3 gap-y-0.5 border-t border-border/60 pt-2 text-xs" data-testid="model-memory-parts">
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
  has(`requests.unit.${id}`) ? tr(`requests.unit.${id}`, { n: number(n, id === "audio_s" ? 1 : 0) }) : `${n} ${id}`;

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

/** Models to show in a list: every model that has a row is a chip; click one to take it off (and back). Hidden with one model. */
export function ModelFilter({
  models,
  off,
  setOff,
}: {
  models: readonly string[];
  off: readonly string[];
  setOff: (next: string[]) => void;
}) {
  if (models.length < 2) return null;
  return (
    <div
      className="flex flex-wrap items-center gap-1.5"
      role="group"
      aria-label={t("requests.list.modelFilter")}
      data-testid="request-model-filter"
    >
      {models.map((m) => {
        const on = !off.includes(m);
        return (
          <button
            key={m}
            type="button"
            aria-pressed={on}
            data-testid={`request-model-chip-${m}`}
            onClick={() => setOff(on ? [...off, m] : off.filter((x) => x !== m))}
            className={`rounded-full border px-2.5 py-0.5 text-xs transition-colors ${
              on
                ? "border-foreground/40 bg-muted text-foreground"
                : "border-border text-muted-foreground"
            }`}
          >
            {modelLabel(m)}
          </button>
        );
      })}
    </div>
  );
}
