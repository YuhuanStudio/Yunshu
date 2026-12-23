import { PrefillBar } from "./PrefillBar";
import { prefillSplit } from "./prefill-split";
import { SegmentedBar, StatusIndicator } from "@yuhuanowo/yunui";
import { has, t, tr, useLocale } from "./i18n/index.ts";
import type { EngineHistoryPoint } from "./useEngine";
import { number, phaseDot, Readout } from "./ui";
import {
  cacheStory,
  itlStory,
  memoryWaitMs,
  paceStory,
  turnStages,
} from "./request-story";
import { diagnose, type Cause } from "./request-insight";
import { formatMs } from "./duration";
import type { RequestEnergy, RequestLatency } from "./latency-api";

/** One request as the console sees it: a live item, a detail poll or a `last` record. */
export type Row = {
  id: string;
  phase: string;
  model?: string;
  /** Family of a non-text request (embedding, asr, tts, image, rerank, ocr); absent for text. */
  modality?: string;
  /** Our own probe: listed, left out of latency and hit rate figures. */
  internal?: boolean;
  /** What that request measured: items, chars, audio_s, steps, images, docs, pages, and its duration_s. */
  units?: Record<string, number>;
  elapsed_s?: number;
  prompt_tokens?: number;
  cached_tokens?: number;
  processed_tokens?: number;
  completion_tokens?: number;
  percent?: number;
  tokens_per_second?: number | null;
  eta_s?: number | null;
  queue_position?: number;
  queue_est_wait_ms?: number;
  /** "interactive" (a person waits for it) or "background". */
  class?: string;
  /** Why a queued request waits: "memory" or "background". */
  queue_reason?: string;
  ttft_ms?: number | null;
  decode_tps?: number | null;
  prefill_tps?: number | null;
  speculative?: {
    mode?: string;
    acceptance_rate?: number | null;
    rounds?: number;
    drafted?: number | null;
    accepted?: number | null;
    copy?: { rounds?: number; tokens?: number } | null;
    /** Per draft depth (1st drafted token first): how many were drafted and accepted. */
    block_size?: number | null;
    per_depth?: { drafted?: number; accepted?: number }[] | null;
  } | null;
  /** Host stages before the first token, ms by engine stage name; null = no token yet, undefined = older engine. */
  turn_stages_ms?: Record<string, number | null> | null;
  /** Gaps between this request's tokens; p95 is a histogram bucket edge, max is exact. */
  itl_ms?: {
    max?: number | null;
    p95?: number | null;
    n?: number | null;
  } | null;
  /** Why the engine did what it did (`x_yunshu.reasons`): cache hit or miss, speculation, memory queue. */
  reasons?: {
    cache?: string | null;
    spec?: string | null;
    queue?: { reason?: string; waited_ms?: number } | null;
  } | null;
  t?: number;
  path?: string;
  /** Finished-request ring fields (`GET /v1/yunshu/requests/recent`). */
  outcome?: Outcome;
  status_code?: number | null;
  finish_reason?: string | null;
  offsets_ms?: Offsets | null;
  cache?: {
    tier?: string | null;
    reload_ms?: number | null;
    device?: string | null;
  } | null;
  queue_wait_ms?: number | null;
  stream?: boolean | null;
  /** Epoch seconds the request arrived. */
  t0_wall?: number | null;
  /** Stage latency and host energy of a ring row; undefined = the engine sent no such field, null = sent but unusable. */
  latency?: RequestLatency | null;
  energy?: RequestEnergy | null;
  /** Where a finished row came from: the server ring or the page's own status samples. */
  source?: "ring" | "sampled" | "archive" | "history";
};
export type Offsets = {
  arrive?: number | null;
  admit?: number | null;
  /** The request's own first prefill atom began (queued until here). Older servers send only `admit`. */
  prefill_start?: number | null;
  first_token?: number | null;
  last_token?: number | null;
  done?: number | null;
};
export type Outcome = "completed" | "cancelled" | "error";

/** Label for a reported phase; an unknown phase is shown as reported. */
export const phaseLabel = (phase: string): string =>
  phase === "queued"
    ? t("requests.phase.queued")
    : phase === "starting"
      ? t("requests.phase.starting")
      : phase === "prefill"
        ? t("requests.phase.prefill")
        : phase === "decode"
          ? t("requests.phase.decode")
          : phase === "complete"
            ? t("requests.phase.complete")
            : phase === "ended"
              ? t("requests.phase.ended")
              : phase === "unknown"
                ? t("requests.phase.unknown")
                : phase;
export const isLive = (phase: string) =>
  phase === "decode" || phase === "prefill" || phase === "starting";

/** Prefill progress in percent, from what the API actually reports. */
export function prefillPercent(row: Row): number | null {
  // Progress of the part that has to be computed: a cache hit is not progress.
  return prefillSplit(row)?.percentOfComputed ?? null;
}

/** Distinct finished requests in the sampled history, oldest first (dedup by id). */
export function finishedFromHistory(
  history: readonly EngineHistoryPoint[],
): Row[] {
  const seen = new Map<string, Row>();
  for (const sample of history) {
    const last = sample.status.last;
    if (last && !seen.has(last.request_id))
      seen.set(last.request_id, {
        ...last,
        id: last.request_id,
        phase: "complete",
      } as Row);
  }
  return [...seen.values()];
}

export function median(values: number[]): number | null {
  if (!values.length) return null;
  const sorted = [...values].sort((a, b) => a - b),
    mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
}

export const speculativeText = (row: Row) => {
  const spec = row.speculative;
  if (!spec) return null;
  const rate =
    spec.acceptance_rate == null
      ? null
      : `${number(spec.acceptance_rate * 100, 0)}%`;
  return [
    spec.mode ?? "speculative", // i18n-ignore
    rate && t("requests.trace.speculativeAccept", { rate }),
  ]
    .filter(Boolean)
    .join(" · ");
};

const stages = ["queued", "prefill", "decode"] as const;
const stageIndex = (phase: string) =>
  phase === "queued"
    ? 0
    : phase === "starting" || phase === "prefill"
      ? 1
      : phase === "decode"
        ? 2
        : phase === "complete"
          ? 3
          : -1;

/** Queue → prefill → decode, marked done / current / pending from the reported phase only. */
export function StageRail({ phase }: { phase: string }) {
  const at = stageIndex(phase);
  return (
    <ol
      className="flex flex-wrap items-center gap-x-5 gap-y-2 text-xs"
      aria-label={t("requests.trace.stagesLabel")}
    >
      {stages.map((stage, index) => {
        const state =
          at < 0
            ? "pending"
            : index < at
              ? "done"
              : index === at
                ? "current"
                : "pending";
        return (
          <li
            key={stage}
            aria-current={state === "current" ? "step" : undefined}
          >
            <StatusIndicator
              status={
                state === "done"
                  ? "online"
                  : state === "current"
                    ? phaseDot(phase)
                    : "neutral"
              }
            >
              <span
                className={
                  state === "pending"
                    ? "text-muted-foreground"
                    : "text-foreground"
                }
              >
                {phaseLabel(stage)}
                {state === "current" && phase === "starting"
                  ? t("requests.trace.startingNote")
                  : ""}
              </span>
            </StatusIndicator>
          </li>
        );
      })}
    </ol>
  );
}

/** 41,000 reads as "41K" above ten thousand, so a long prompt is one glance. */
const tokens = (n: number) =>
  n >= 10_000 ? `${number(n / 1000, 0)}K` : number(n, 0);

/** The one-sentence cause of a finished request; rules and thresholds live in request-insight.ts. */
export function causeText(cause: Cause): string {
  switch (cause.kind) {
    case "unknown":
      return t("requests.cause.unknown");
    case "error":
      return t("requests.cause.error", {
        code: cause.code ?? "—",
        reason: cause.reason ?? "—",
      });
    case "cancelled":
      return cause.totalMs == null
        ? t("requests.cause.cancelledNoTime")
        : t("requests.cause.cancelled", { total: formatMs(cause.totalMs) });
    case "fast":
      return t("requests.cause.fast", { total: formatMs(cause.totalMs) });
    case "queue":
      return t("requests.cause.queue", {
        wait: formatMs(cause.ms),
        share: number(cause.share * 100, 0),
      });
    case "prefillMiss":
      return t("requests.cause.prefillMiss", {
        fresh: tokens(cause.fresh),
        hit: number(cause.hitPercent, 0),
        time: formatMs(cause.ms),
      });
    case "prefillReload":
      return t("requests.cause.prefillReload", {
        reload: formatMs(cause.reloadMs),
        tier: cause.tier ?? "—",
        time: formatMs(cause.ms),
      });
    case "prefill":
      return t("requests.cause.prefill", {
        fresh: tokens(cause.fresh),
        time: formatMs(cause.ms),
      });
    case "decodeSpec":
      return t("requests.cause.decodeSpec", {
        rate: number(cause.acceptPercent, 0),
        time: formatMs(cause.ms),
      });
    case "decodeSlow":
      return t("requests.cause.decodeSlow", {
        tps: number(cause.tps),
        time: formatMs(cause.ms),
      });
    case "decodeLong":
      return t("requests.cause.decodeLong", {
        tokens: tokens(cause.tokens),
        time: formatMs(cause.ms),
      });
    case "balanced":
      return t("requests.cause.balanced", { total: formatMs(cause.totalMs) });
  }
}

/** The cause sentence for a finished row, with the dominant-stage wording or an honest "unknown". */
export const causeOf = (row: Row) => causeText(diagnose(row));
