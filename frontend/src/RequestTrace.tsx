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
import { formatMs } from "./RequestTimeline";
import type { RequestEnergy, RequestLatency } from "./latency-api";

/** One request as the console sees it: a live item, a detail poll or a `last` record. */
export type Row = {
  id: string;
  phase: string;
  model?: string;
  /** Family of a non-text request (embedding, asr, tts, image, rerank, ocr); absent for text. */
  modality?: string;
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

/**
 * Token proportions of one request: cache-hit prompt, newly computed prompt,
 * generated output. Proportions are token counts; the API gives no per-phase
 * durations, so this is deliberately not a time axis.
 */
export function TokenTrace({ row }: { row: Row }) {
  const prompt = row.prompt_tokens,
    cached = Math.min(row.cached_tokens ?? 0, prompt ?? 0),
    output = row.completion_tokens ?? 0;
  if (prompt == null || prompt <= 0)
    return (
      <p className="text-xs text-muted-foreground">
        {t("requests.trace.noPromptTokens")}
      </p>
    );
  const computed = prompt - cached;
  return (
    <div className="space-y-2">
      <SegmentedBar
        label={t("requests.trace.compositionLabel", {
          cached,
          computed,
          output,
        })}
        height={10}
        legend
        formatValue={(value) => `${number(value, 0)} tok`}
        segments={[
          { value: cached, tone: "info", label: t("requests.trace.segCached") },
          {
            value: computed,
            tone: "neutral",
            label: t("requests.trace.segComputed"),
          },
          {
            value: output,
            tone: "success",
            label: t("requests.trace.segOutput"),
          },
        ]}
      />
      <p className="text-xs text-muted-foreground">
        {t("requests.trace.proportionNote")}
      </p>
    </div>
  );
}

// i18n-keys: requests.cache.tier.
const tierLabel = (tier: string | null) =>
  tier === "ram" || tier === "ssd" || tier === "none"
    ? tr(`requests.cache.tier.${tier}`)
    : (tier ?? "—");
// i18n-keys: requests.cache.reason.
const reasonLabel = (reason: string) =>
  has(`requests.cache.reason.${reason}`)
    ? tr(`requests.cache.reason.${reason}`)
    : reason;

/** Cached vs prefilled prompt tokens, which tier served the hit and what it cost to reload. */
export function CacheRead({ row }: { row: Row }) {
  useLocale();
  const c = cacheStory(row);
  if (!c) return null;
  const wait = memoryWaitMs(row);
  return (
    <div className="space-y-1 text-xs" data-testid="request-cache">
      <p className="tabular-nums">
        {t("requests.cache.summary", {
          hit: number(c.hit, 0),
          pct: number(c.hitPercent, 0),
          fresh: number(c.fresh, 0),
        })}
      </p>
      <p className="text-muted-foreground tabular-nums">
        {[
          t("requests.cache.tierIs", { tier: tierLabel(c.tier) }),
          c.device,
          c.reloadMs != null &&
            t("requests.cache.reload", { time: formatMs(c.reloadMs) }),
          c.reason && reasonLabel(c.reason),
        ]
          .filter(Boolean)
          .join(" · ")}
      </p>
      {wait != null && wait > 0 && (
        <p className="text-muted-foreground tabular-nums">
          {t("requests.cache.memoryWait", { time: formatMs(wait) })}
        </p>
      )}
    </div>
  );
}

/** Pace of the stream: the mean gap, plus the longest and p95 gap when the engine records them. */
export function StreamPace({ row }: { row: Row }) {
  useLocale();
  if (row.phase !== "complete") return null;
  const p = paceStory(row),
    itl = itlStory(row);
  return (
    <div className="space-y-1 text-xs" data-testid="request-pace">
      <p className="tabular-nums">
        {p
          ? t("requests.pace.mean", {
              gap: formatMs(p.meanGapMs),
              tokens: number(p.tokens, 0),
            })
          : t("requests.pace.none")}
      </p>
      {itl ? (
        <p className="tabular-nums" data-testid="request-itl">
          {t("requests.pace.longest", { gap: formatMs(itl.maxMs) })}
          {itl.p95Ms != null && (
            <span className="text-muted-foreground">
              {" · "}
              {t("requests.pace.p95", { gap: formatMs(itl.p95Ms) })}
            </span>
          )}
        </p>
      ) : (
        <p className="text-muted-foreground">
          {t("requests.pace.maxUnreported")}
        </p>
      )}
    </div>
  );
}

// i18n-keys: requests.stage.
const stageName = (name: string) =>
  has(`requests.stage.${name}`) ? tr(`requests.stage.${name}`) : name;

/** The engine's host stages before the first token; hidden for an engine that sends none. */
export function TurnStages({ row }: { row: Row }) {
  useLocale();
  if (row.phase !== "complete") return null;
  const s = turnStages(row);
  if (!s)
    return (
      <p
        className="text-xs text-muted-foreground"
        data-testid="turn-stages-none"
      >
        {t("requests.stage.none")}
      </p>
    );
  return (
    <div className="space-y-1" data-testid="turn-stages">
      <p className="text-xs text-muted-foreground">
        {t("requests.stage.title")}
      </p>
      <ul className="grid grid-cols-[1fr_auto] gap-x-4 text-xs tabular-nums">
        {s.rows.map((r) => (
          <li key={r.name} className="contents">
            <span
              className={r.inside ? "pl-4 text-muted-foreground" : undefined}
            >
              {stageName(r.name)}
            </span>
            <span className="text-right">{formatMs(r.ms)}</span>
          </li>
        ))}
      </ul>
      {s.totalMs != null && (
        <p className="text-xs text-muted-foreground tabular-nums">
          {t("requests.stage.total", { time: formatMs(s.totalMs) })}
        </p>
      )}
      <p className="text-xs text-muted-foreground">
        {t("requests.stage.note")}
      </p>
    </div>
  );
}

export function PrefillMeter({ row }: { row: Row }) {
  const percent = prefillPercent(row);
  if (percent == null) return null;
  return (
    <div className="space-y-1.5">
      <div className="flex justify-between text-xs">
        <span className="text-muted-foreground">
          {t("requests.trace.prefillProgress")}
        </span>
        <span className="tabular-nums">
          {number(percent)}%
          {row.eta_s != null && (
            <span className="ml-2 text-muted-foreground">
              {t("requests.trace.eta", { value: number(row.eta_s) })}
            </span>
          )}
        </span>
      </div>
      <PrefillBar row={row} height={6} caption />
    </div>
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
