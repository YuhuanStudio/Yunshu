import { useMemo, useState } from "react";
import type { MetricSeries } from "@yuhuanowo/yunui/charts";
import { ChartCard, SeriesChart } from "./AnalyticsPanels";
import { SegmentedTray } from "./SegmentedTray";
import type { EngineStatus } from "./api";
import { t } from "./i18n/index.ts";
import {
  modelSeriesData,
  type ChartMetric as Metric,
  orderModels,
  parseActivity,
} from "./model-activity.ts";
import type { SeriesPoint } from "./series";
import { clock, modelLabel, number } from "./ui";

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
