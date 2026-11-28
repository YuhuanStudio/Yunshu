import { useMemo } from "react";
import { EmptyValue, Table, Tbody, Td, Th, Thead, Tr } from "@yuhuanowo/yunui";
import { Activity, History } from "lucide-react";
import { SparkTip } from "./SparkTip";
import { ByteValue } from "./ByteValue";
import type { EngineModelStatus } from "./api";
import { relative } from "./i18n/format.ts";
import { formatMs } from "./duration";
import { has, t, tr } from "./i18n/index.ts";
import { ModelActivityBlock } from "./ModelsActivity";
import { UnitRateText, UnitsText } from "./RequestParts";
import { parseMemory } from "./model-activity";
import {
  lastRate,
  modelRows,
  shortReply,
  prefillOnly,
  rowSpeed,
  when,
} from "./model-live";
import { outcomeLabel } from "./recentRequests";
import type { Row } from "./RequestTrace";
import { useSignals } from "./signals";
import { SectionCard, number, useNow } from "./ui";

const LIST = 10;
const SPARK = 60;

const unitLabel = (id: string) =>
  has(`models.unit.${id}`) ? tr(`models.unit.${id}`) : id;

/** A table cell nothing measured: a short word, the reason on hover. */
const NotMeasured = () => (
  <EmptyValue
    label={t("models.detail.live.notMeasured")}
    why={t("models.detail.live.notMeasuredWhy")}
    className="text-xs"
  />
);

function Spark({
  label,
  values,
  unit,
  digits,
}: {
  label: string;
  values: number[];
  unit: string;
  digits: number;
}) {
  const last = values.length ? values[values.length - 1] : null;
  return (
    <div className="min-w-0" data-testid="model-spark">
      <div className="flex items-baseline justify-between gap-2 text-xs">
        <span className="text-muted-foreground">{label}</span>
        <span className="tabular-nums">
          {last != null ? `${number(last, digits)} ${unit}` : ""}
        </span>
      </div>
      <SparkTip
        data={values}
        tone="accent"
        area
        height={32}
        className="mt-1 h-8 w-full"
        label={label}
        readout={(v: number) => `${number(v, digits)} ${unit}`}
      />
    </div>
  );
}

/** Weights, prefix cache and KV on one line. */
function MemoryStrip({ model }: { model: EngineModelStatus }) {
  const memory = parseMemory(model);
  if (!memory) return null;
  const parts = (
    [
      ["weights", memory.weightsBytes],
      ["apc", memory.apcBytes],
      ["kv", memory.kvBytes],
    ] as const
  ).filter(([part, bytes]) => part === "weights" || bytes != null);
  return (
    <dl
      className="flex flex-wrap gap-x-6 gap-y-1 text-sm"
      data-testid="model-memory-parts"
    >
      {parts.map(([part, bytes]) => (
        <div key={part} className="flex items-baseline gap-2">
          <dt className="text-xs text-muted-foreground">
            {t(`models.detail.memory.part.${part}`)}
          </dt>
          <dd className="tabular-nums">
            {bytes != null ? <ByteValue bytes={bytes} /> : "—"}
            {part === "weights" && memory.weightsEstimated
              ? ` ${t("overview.models.estimate")}`
              : ""}
          </dd>
        </div>
      ))}
    </dl>
  );
}

/** The model page's Live tab: what it is doing now, how it has been doing, and its last requests. */
export function ModelLive({ model }: { model: EngineModelStatus }) {
  const { recent } = useSignals();
  const rows = useMemo(
    () => modelRows(recent.rows, model.id),
    [recent.rows, model.id],
  );
  const now = useNow(rows.length > 0);
  const chrono = useMemo(() => rows.slice(0, SPARK).reverse(), [rows]);
  const speeds = chrono.flatMap((r) => {
    const s = rowSpeed(r);
    return s ? [s] : [];
  });
  const ttfts = chrono.flatMap((r) =>
    r.ttft_ms != null && r.ttft_ms > 0 ? [r.ttft_ms] : [],
  );
  // The activity window only holds requests that finished in the last minute. A request that runs longer (a 73 s
  // prefill) leaves it empty, so the last measurement comes from the ring, per rate, with its age.
  const known = (["decode_tps", "prefill_tps"] as const).flatMap((rate) => {
    const v = lastRate(rows, model.id, rate);
    return v ? [v] : [];
  });
  const rateName = (id: string) =>
    has(`models.rate.${id}`) ? tr(`models.rate.${id}`) : id;
  return (
    <div className="space-y-6" data-testid="model-live">
      <SectionCard
        icon={Activity}
        title={t("models.detail.activity.title")}
        description={t("models.detail.activity.description")}
      >
        <div className="space-y-4">
          <ModelActivityBlock model={model} bare />
          {known.length > 0 && (
            <p
              className="text-xs text-muted-foreground"
              data-testid="model-last-known"
            >
              {t("models.detail.live.lastKnown", {
                value: known
                  .map(
                    (v) =>
                      `${rateName(v.id)} ${number(v.value, v.id === "decode_tps" ? 1 : 0)} ${unitLabel("tps")}${shortReply(v) ? ` (${t("models.rate.shortReply", { n: v.tokens ?? 0 })})` : ""}, ${relative(Math.max(0, now / 1000 - v.t))}`,
                  )
                  .join(" · "),
              })}
            </p>
          )}
          {(speeds.length > 1 || ttfts.length > 1) && (
            <div className="grid gap-4 sm:grid-cols-2">
              {speeds.length > 1 && (
                <Spark
                  label={t("models.detail.live.sparkSpeed", {
                    n: speeds.length,
                  })}
                  values={speeds.map((s) => s.value)}
                  unit={unitLabel(speeds[0].unit)}
                  digits={speeds[0].digits}
                />
              )}
              {ttfts.length > 1 && (
                <Spark
                  label={t("models.detail.live.sparkTtft", { n: ttfts.length })}
                  values={ttfts}
                  unit="ms"
                  digits={0}
                />
              )}
            </div>
          )}
          <div className="border-t border-border/60 pt-3">
            <MemoryStrip model={model} />
          </div>
        </div>
      </SectionCard>
      <SectionCard
        icon={History}
        title={t("models.detail.live.recentTitle")}
        description={t("models.detail.live.recentDescription", {
          n: LIST,
        })}
      >
        {rows.length === 0 ? (
          <EmptyValue
            label={t("models.detail.live.noRequests")}
            why={t("models.detail.live.noRequestsWhy")}
            className="text-sm"
          />
        ) : (
          <>
            <Table
              scrollLabel={t("models.detail.live.recentTitle")}
              className="min-w-[560px]"
              data-testid="model-recent"
            >
              <Thead>
                <Tr>
                  <Th>{t("models.detail.live.col.when")}</Th>
                  <Th>{t("models.detail.live.col.outcome")}</Th>
                  <Th className="text-right">
                    {t("models.detail.live.col.tokens")}
                  </Th>
                  <Th className="text-right">
                    {t("models.detail.live.col.ttft")}
                  </Th>
                  <Th className="text-right">
                    {t("models.detail.live.col.speed")}
                  </Th>
                </Tr>
              </Thead>
              <Tbody>
                {rows.slice(0, LIST).map((r) => {
                  const at = when(r);
                  const speed = rowSpeed(r);
                  return (
                    <Tr key={r.id} data-testid="model-recent-row">
                      <Td className="whitespace-nowrap text-muted-foreground">
                        {at != null ? (
                          relative(Math.max(0, now / 1000 - at))
                        ) : (
                          <NotMeasured />
                        )}
                      </Td>
                      <Td>
                        {r.outcome ? outcomeLabel(r.outcome) : <NotMeasured />}
                      </Td>
                      <Td className="text-right tabular-nums">
                        {r.modality ? (
                          <UnitsText modality={r.modality} units={r.units} />
                        ) : r.completion_tokens != null ? (
                          `${number(r.prompt_tokens ?? 0, 0)} → ${number(r.completion_tokens, 0)}`
                        ) : (
                          <NotMeasured />
                        )}
                      </Td>
                      <Td className="text-right tabular-nums">
                        {r.ttft_ms != null ? (
                          formatMs(r.ttft_ms)
                        ) : (
                          <NotMeasured />
                        )}
                      </Td>
                      <Td className="text-right tabular-nums">
                        {r.modality ? (
                          <UnitRateText modality={r.modality} units={r.units} />
                        ) : prefillOnly(r) ? (
                          `${t("models.detail.live.prefillOnly")} · ${number(r.prefill_tps ?? 0, 0)} ${unitLabel("tps")}`
                        ) : speed ? (
                          `${number(speed.value, speed.digits)} ${unitLabel(speed.unit)}`
                        ) : (
                          <NotMeasured />
                        )}
                      </Td>
                    </Tr>
                  );
                })}
              </Tbody>
            </Table>
            <p className="mt-3 text-xs">
              <a
                className="underline underline-offset-2"
                href="#/requests"
                data-testid="model-all-requests"
              >
                {t("models.detail.live.allRequests")}
              </a>
            </p>
          </>
        )}
      </SectionCard>
    </div>
  );
}
