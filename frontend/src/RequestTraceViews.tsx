import { PrefillBar } from "./PrefillBar";
import { prefillSplit } from "./prefill-split";
import { SegmentedBar } from "@yuhuanowo/yunui";
import { has, t, tr, useLocale } from "./i18n/index.ts";
import { number, Readout } from "./ui";
import {
  cacheStory,
  itlStory,
  memoryWaitMs,
  paceStory,
  turnStages,
} from "./request-story";
import { formatMs } from "./duration";
import { prefillPercent, type Row } from "./RequestTrace";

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

/** The live and finished-request meters of the inspector, loaded with the first request that is opened. */
export default function RequestTraceViews({ row }: { row: Row }) {
  return (
    <>
      <PrefillMeter row={row} />
      <TokenTrace row={row} />
      <CacheRead row={row} />
      <StreamPace row={row} />
      <TurnStages row={row} />
    </>
  );
}
