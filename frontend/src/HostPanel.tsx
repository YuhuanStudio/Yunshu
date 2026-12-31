import { rowLabels } from "./copy-labels.ts";
import { StatCard } from "@yuhuanowo/yunui/patterns";
import { useState } from "react";
import {
  Button,
  Collapsible,
  CollapsibleContent,
  CollapsibleTrigger,
  Alert,
} from "@yuhuanowo/yunui";
import { DetailList, DetailRow, GroupLabel } from "@yuhuanowo/yunui/patterns";
import { Activity, ChevronDown, Cpu, Thermometer, Zap } from "lucide-react";
import { ChartCard, SeriesChart } from "./AnalyticsPanels";
import type { HostTelemetry, HostSystem } from "./host-api";
import type { HostState } from "./host-hook";
import { has, t, tr, useLocale } from "./i18n/index.ts";
import { clock, fixed, number } from "./ui";

/** A sample older than this is stale: the values stay (dimmed) and the age says so. */
export const HOST_STALE_S = 6;

const dash = "—";
const reasonOf = (r: Record<string, string>, ...keys: string[]) =>
  keys.map((k) => r[k]).find(Boolean) ?? undefined;

/** Value + unit, or an em dash that carries the engine's reason as its tooltip. */
function Reading({
  v,
  u,
  digits = 0,
  reason,
}: {
  v: number | null;
  /** Where there is no stat card to hold it. */
  u?: string;
  digits?: number;
  reason?: string;
}) {
  if (v == null)
    return <span title={reason ?? t("overview.host.unknownTip")}>{dash}</span>;
  return (
    <>
      {digits > 0 ? fixed(v, digits) : number(v, 0)}
      {u && <span className="ms-1 text-muted-foreground">{u}</span>}
    </>
  );
}

const pressureWord = (s: HostSystem["pressure"]["state"]) =>
  s === "unknown"
    ? dash
    : tr(`shell.footer.pressure.${s === "warning" ? "warn" : s}`);

/**
 * Host power, GPU clock and activity, die temperature, OS thermal limit and memory pressure from
 * the engine's own 1 Hz sampler. Every number carries its source and age; nothing the engine did
 * not report is drawn as 0. An engine without the telemetry section shows nothing at all.
 */
export function HostPanel({
  state,
  now,
}: {
  state: HostState;
  /** Injected so the age label is testable. */
  now: number;
}) {
  useLocale();
  const [open, setOpen] = useState(false);
  if (!state.host || state.host === "unsupported") return null;
  const { telemetry, system } = state.host;
  if (!telemetry) return null;
  const tm: HostTelemetry = telemetry;
  const ageS =
    tm.sampledAt == null
      ? null
      : Math.max(0, (now - tm.sampledAt * 1000) / 1000);
  const stale = ageS != null && ageS > HOST_STALE_S;
  const unknown = tm.state === "unknown";
  const r = tm.reasons;
  const rows = state.history.map((p) => ({
    x: p.at * 1000,
    values: { gpu: p.gpuW, domainsSum: p.domainsSumW } as Record<
      string,
      number | null
    >,
  }));
  return (
    <section
      className="space-y-3 [&>:first-child]:mb-0"
      data-testid="host-panel"
      data-state={tm.state}
      data-stale={stale ? "true" : undefined}
    >
      <GroupLabel
        as="h2"
        title={t("overview.host.title")}
        action={
          <span
            className="text-xs tabular-nums text-muted-foreground"
            title={t("overview.host.sourceTip")}
          >
            {ageS == null
              ? t("overview.host.noSample")
              : stale
                ? t("overview.host.stale", { n: number(ageS, 0) })
                : t("overview.host.age", { n: number(ageS, 0) })}
          </span>
        }
      />
      {unknown ? (
        <Alert variant="neutral" data-testid="host-unavailable">
          {t("overview.host.unavailable")}
          {tm.reason &&
            (has(`overview.host.reason.${tm.reason}`) ? (
              <span className="ml-2">
                {tr(`overview.host.reason.${tm.reason}`)}
              </span>
            ) : (
              <span className="ml-2 text-xs">
                {t("overview.host.reasonPrefix")}
                <span className="font-mono">{tm.reason}</span>
              </span>
            ))}
        </Alert>
      ) : (
        <>
          <div
            className={`grid grid-cols-2 gap-2 sm:gap-3 @min-[60rem]/page:grid-cols-4 ${stale ? "opacity-60" : ""}`}
            data-stat-grid=""
            data-testid="host-stats"
          >
            <StatCard
              compact
              wrapSubtext={2}
              className="h-full"
              icon={Zap}
              label={t("overview.host.gpuPower")}
              unit={tm.watts.gpu == null ? undefined : "W"}
              value={
                <Reading
                  v={tm.watts.gpu}
                  digits={1}
                  reason={reasonOf(r, "watts.gpu", "watts")}
                />
              }
              subtext={
                tm.watts.domainsSum != null
                  ? t("overview.host.domainsSumSub", {
                      w: number(tm.watts.domainsSum, 1),
                    })
                  : t("overview.host.domainsSumUnknown")
              }
            />
            <StatCard
              compact
              wrapSubtext={2}
              className="h-full"
              icon={Activity}
              label={t("overview.host.gpuClock")}
              unit={tm.gpu.frequencyMhz == null ? undefined : "MHz"}
              value={
                <Reading
                  v={tm.gpu.frequencyMhz}
                  reason={reasonOf(r, "gpu.frequency_mhz", "gpu")}
                />
              }
              subtext={
                tm.gpu.activeRatio != null
                  ? t("overview.host.activeSub", {
                      pct: number(tm.gpu.activeRatio * 100, 0),
                    })
                  : t("overview.host.activeUnknown")
              }
            />
            <StatCard
              compact
              wrapSubtext={2}
              className="h-full"
              icon={Thermometer}
              label={t("overview.host.die")}
              unit={tm.temperature.dieMaxC == null ? undefined : "°C"}
              value={
                <Reading
                  v={tm.temperature.dieMaxC}
                  reason={reasonOf(r, "temperature.die_max_c", "temperature")}
                />
              }
              subtext={
                tm.temperature.dieMeanC != null
                  ? t("overview.host.dieMean", {
                      c: number(tm.temperature.dieMeanC, 0),
                    })
                  : t("overview.host.dieMax")
              }
            />
            <StatCard
              compact
              wrapSubtext={2}
              className="h-full"
              icon={Cpu}
              label={t("overview.host.thermal")}
              value={
                system.thermal.state === "unknown"
                  ? dash
                  : system.thermal.state === "normal"
                    ? t("overview.host.thermalNormal")
                    : system.thermal.speedLimitPercent != null
                      ? t("overview.host.thermalLimited", {
                          pct: number(system.thermal.speedLimitPercent, 0),
                        })
                      : t("overview.host.thermalLimitedPlain")
              }
              subtext={t("overview.host.pressureSub", {
                level: pressureWord(system.pressure.state),
              })}
            />
          </div>
          {rows.length >= 1 && (
            <ChartCard
              title={t("overview.host.chartTitle")}
              description={t("overview.host.chartDesc")}
              data-testid="host-chart"
            >
              <SeriesChart
                busy={false}
                data={rows}
                series={[
                  { key: "gpu", label: t("overview.host.seriesGpu") },
                  {
                    key: "domainsSum",
                    label: t("overview.host.seriesDomainsSum"),
                    muted: true,
                  },
                ]}
                height={120}
                ariaLabel={t("overview.host.chartAria")}
                formatX={clock}
                formatY={(v) => `${number(v, 0)} W`}
                maxGap={6000}
                tools={{ expand: true }}
                expandTitle={t("overview.host.chartTitle")}
              />
            </ChartCard>
          )}
        </>
      )}
      <Collapsible open={open} onOpenChange={setOpen}>
        <CollapsibleTrigger asChild>
          <Button variant="ghost" size="sm" className="-ml-2">
            {t("overview.host.details")}
            <ChevronDown
              size={14}
              className={`transition-transform duration-(--dur-fast) ${open ? "rotate-180" : ""}`}
            />
          </Button>
        </CollapsibleTrigger>
        <CollapsibleContent>
          <div data-testid="host-details">
            <DetailList className="mt-2">
              <DetailRow
                label={t("overview.host.cpuPower")}
                value={
                  <Reading
                    v={tm.watts.cpu}
                    u="W"
                    digits={1}
                    reason={reasonOf(r, "watts.cpu")}
                  />
                }
                labels={rowLabels()}
              />
              <DetailRow
                label={t("overview.host.anePower")}
                value={
                  <Reading
                    v={tm.watts.ane}
                    u="W"
                    digits={1}
                    reason={reasonOf(r, "watts.ane")}
                  />
                }
                labels={rowLabels()}
              />
              <DetailRow
                label={t("overview.host.dramPower")}
                value={
                  <Reading
                    v={tm.watts.dram}
                    u="W"
                    digits={1}
                    reason={reasonOf(r, "watts.dram")}
                  />
                }
                labels={rowLabels()}
              />
              <DetailRow
                label={t("overview.host.powerSource")}
                value={
                  system.power.source === "unknown"
                    ? dash
                    : system.power.source === "ac"
                      ? t("overview.host.sourceAc")
                      : system.power.batteryPercent != null
                        ? t("overview.host.sourceBatteryPct", {
                            pct: number(system.power.batteryPercent, 0),
                          })
                        : t("overview.host.sourceBattery")
                }
                labels={rowLabels()}
              />
              <DetailRow
                label={t("overview.host.interval")}
                value={
                  tm.intervalS != null ? `${number(tm.intervalS, 1)} s` : dash
                }
                labels={rowLabels()}
              />
              <DetailRow
                label={t("overview.host.sampledAt")}
                value={tm.sampledAt != null ? clock(tm.sampledAt * 1000) : dash}
                labels={rowLabels()}
              />
            </DetailList>
          </div>
          <p className="mt-2 text-xs text-muted-foreground">
            {t("overview.host.honesty")}
          </p>
          {Object.keys(r).length > 0 && (
            <div data-testid="host-reasons">
              <DetailList className="mt-2">
                {Object.entries(r).map(([k, v]) => (
                  <DetailRow
                    key={k}
                    label={<span className="font-mono">{k}</span>}
                    value={
                      has(`overview.host.reason.${v}`)
                        ? tr(`overview.host.reason.${v}`)
                        : v
                    }
                    mono={false}
                    maxLines={6}
                    labels={rowLabels()}
                  />
                ))}
              </DetailList>
            </div>
          )}
        </CollapsibleContent>
      </Collapsible>
    </section>
  );
}
