import { FishAudioNotice } from "./FishAudioNotice";
import { Button, Card, EmptyValue, StatusIndicator } from "@yuhuanowo/yunui";
import { Play, Square } from "lucide-react";
import { DetailList, DetailRow } from "@yuhuanowo/yunui/patterns";
import { ModelName } from "./ModelName";
import { useMemo, useState } from "react";
import { ByteValue } from "./ByteValue";
import type { EngineModelStatus, EngineStatus } from "./api";
import { has, t, tr } from "./i18n/index.ts";
import {
  unitRate,
  orderModels,
  parseActivity,
  parseMemory,
  type ActivityView,
  type RateView,
} from "./model-activity.ts";
import { relative } from "./i18n/format.ts";
import { lastRate, shortReply } from "./model-live";
import { useSignals } from "./signals";
import { clock, elapsed, modelLabel, number, sizeGb } from "./ui";
import { unitLabel } from "./unit-label";

/** The label of a rate or unit; an id the console has no wording for shows as its own name. */
const rateLabel = (id: string) =>
  has(`models.rate.${id}`) ? tr(`models.rate.${id}`) : id;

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
    <div data-testid={testId}>
      <DetailList className="gap-0.5">
        {view.rates.slice(0, max).map((r) => (
          <DetailRow
            key={r.id}
            label={rateLabel(r.id)}
            value={
              <span data-rate={r.id}>
                {r.value == null ? (
                  <EmptyRate id={r.id} view={view} modelId={modelId} />
                ) : (
                  rateText(r)
                )}
              </span>
            }
          />
        ))}
      </DetailList>
    </div>
  );
}

/** One loaded model: what it holds and what it is doing, in the unit of its own modality. */
export function ModelCard({
  model,
  onOpen,
  onAct,
}: {
  model: EngineModelStatus;
  onOpen: (id: string) => void;
  /** Load or unload from the card: the Models page answers it (an unload asks first and says what it would interrupt). */
  onAct?: (id: string, action: "load" | "unload") => void;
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
      <FishAudioNotice model={model} />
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
        {onAct && (
          <div className="relative z-10 mt-3 flex justify-end">
            <Button
              size="sm"
              variant="secondary"
              data-testid={`model-act-${model.loaded ? "unload" : "load"}`}
              disabled={model.loading || (model.loaded && model.pinned)}
              title={
                model.loaded && model.pinned
                  ? t("models.actions.pinnedReason")
                  : undefined
              }
              onClick={() => onAct(model.id, model.loaded ? "unload" : "load")}
            >
              {model.loaded ? <Square size={12} /> : <Play size={12} />}
              {model.loaded
                ? t("models.actions.unload")
                : t("models.actions.load")}
            </Button>
          </div>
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
  onAct,
  max = 12,
}: {
  status: EngineStatus | null;
  onOpen: (id: string) => void;
  onAct?: (id: string, action: "load" | "unload") => void;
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
          <ModelCard key={m.id} model={m} onOpen={onOpen} onAct={onAct} />
        ))}
      </div>
    </div>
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
        <div
          className="border-t border-border/60 pt-2"
          data-testid="model-memory-parts"
        >
          <DetailList className="gap-0.5">
            {(
              [
                ["weights", memory.weightsBytes],
                ["apc", memory.apcBytes],
                ["kv", memory.kvBytes],
              ] as const
            )
              .filter(([part, bytes]) => part === "weights" || bytes != null)
              .map(([part, bytes]) => (
                <DetailRow
                  key={part}
                  label={t(`models.detail.memory.part.${part}`)}
                  value={
                    <>
                      {bytes != null ? <ByteValue bytes={bytes} /> : "—"}
                      {part === "weights" && memory.weightsEstimated
                        ? ` ${t("overview.models.estimate")}`
                        : ""}
                    </>
                  }
                />
              ))}
          </DetailList>
        </div>
      )}
    </div>
  );
}
