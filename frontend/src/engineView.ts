import type { EngineStatus, RequestRow } from "./api";
import { prefillSplit } from "./prefill-split.ts";
import { connectionTone } from "./connection-tone.ts";
import { t } from "./i18n/index.ts";
import { elapsed, fixed, number } from "./i18n/format.ts";

/**
 * What the engine is doing right now, and which speed figure means what.
 * One place decides the wording, so the top bar, the overview strip, the cards
 * and the CSV cannot disagree. Glossary terms (AUDIT section 8):
 *   即時合計  sum over requests decoding right now
 *   近 N 秒均值  mean per finished request over the engine's window
 *   最近一筆  the last finished request
 */
export type ActivityPhase = "idle" | "queued" | "prefill" | "decode";

// Getters, not strings: the table is read at render time, so a language switch shows at once.
export const phaseLabels: Record<ActivityPhase, string> = {
  get idle() {
    return t("shell.engine.phase.idle");
  },
  get queued() {
    return t("shell.engine.phase.queued");
  },
  get prefill() {
    return t("shell.engine.phase.prefill");
  },
  get decode() {
    return t("shell.engine.phase.decode");
  },
};

export const speedTerms = {
  get live() {
    return t("shell.engine.speed.live");
  },
  get last() {
    return t("shell.engine.speed.last");
  },
  window: (windowS: number) =>
    t("shell.engine.speed.window", { seconds: Math.round(windowS) }),
};

const finite = (v: unknown): v is number =>
  typeof v === "number" && Number.isFinite(v);

export const windowSeconds = (status: EngineStatus | null | undefined) =>
  finite(status?.throughput.window_s) && status!.throughput.window_s > 0
    ? status!.throughput.window_s
    : 60;

/** "近 60 秒", from the engine's own `throughput.window_s`; never a guess. */
export const windowLabel = (status: EngineStatus | null | undefined) =>
  t("shell.engine.window.label", {
    seconds: Math.round(windowSeconds(status)),
  });

const isPrefillRow = (row: RequestRow) =>
  row.phase === "prefill" || row.phase === "starting";

/** Seconds at 0 processed tokens after which a prefill's progress counts as unknown. */
const STUCK_PREFILL_S = 5;

export function prefillPercent(row: RequestRow): number | null {
  // Progress of the part that has to be computed; the cache hit is separate (prefill-split.ts).
  // 0 is "the engine reported no chunk progress yet" (a single-chunk prefill stays at 0 until it ends), not
  // "0 % done": after a few seconds it is unknown and the callers show the elapsed time instead of a stuck 0 %.
  // The first seconds of a normal prefill still read 0 %, so the pill does not flip between a time and a
  // percentage on every request that starts. Every surface reads this through prefillProgressText.
  const pct = prefillSplit(row)?.percentOfComputed ?? null;
  return pct === 0 && (row.elapsed_s ?? 0) >= STUCK_PREFILL_S ? null : pct;
}

/**
 * How far a prefill is, as one short text: a percentage once the engine reports chunk progress, else the
 * seconds it has run; null while the request is only being prepared or nothing is known. The top pill, the
 * status band and the phone pill all use it.
 */
export function prefillProgressText(a: Activity): string | null {
  if (a.progress != null) return `${number(a.progress, 0)}%`;
  if (a.preparing || a.prefillElapsedS == null) return null;
  return t("shell.engine.live.seconds", { n: number(a.prefillElapsedS, 0) });
}

export interface Activity {
  /** The phase that leads the display. */
  phase: ActivityPhase;
  /** Every phase that has requests right now, so the strip can light them all. */
  lit: ActivityPhase[];
  /** `active` runs or waits its turn; `waiting` stands still for others and is not in it. */
  counts: {
    queued: number;
    prefill: number;
    decode: number;
    active: number;
    waiting: number;
  };
  /** The request whose progress is shown (first one prefilling). */
  prefilling: RequestRow | null;
  /** True when the prefilling request is still `starting` (準備中). */
  preparing: boolean;
  /** 0-100 for the prefilling request; null when the engine did not report it. */
  progress: number | null;
  /** Seconds the prefilling request has run; what the display shows while `progress` is unknown. */
  prefillElapsedS: number | null;
  /** 即時合計 decode tok/s, null while nothing decodes. */
  decodeNow: number | null;
  /** Tokens written so far by the first decoding request. */
  generated: number | null;
}

/** " · 等待 2" behind the other counts; nothing while no request waits for others. */
export const waitingPart = (n: number): string =>
  n > 0 ? t("shell.waitingPart", { n }) : "";

export function activity(status: EngineStatus): Activity {
  const { queued, prefill, decode } = status.requests;
  const waiting = status.requests.waiting ?? 0;
  const active = Math.max(0, status.requests.active - waiting);
  const items = status.requests.items;
  const prefilling = items.find(isPrefillRow) ?? null;
  const decoding = items.find((r) => r.phase === "decode");
  // Counts drive the phase; rows only add detail. A status with active > 0 but
  // no phase counts (older engines) is shown as decoding, not as idle.
  const known = queued + prefill + decode;
  const nDecode = decode + (known === 0 && active > 0 ? active : 0);
  const lit: ActivityPhase[] = [];
  if (queued > 0) lit.push("queued");
  if (prefill > 0 || (prefilling && prefill === 0 && known === 0))
    lit.push("prefill");
  if (nDecode > 0) lit.push("decode");
  if (!lit.length) lit.push("idle");
  // A prompt being read leads: it is what delays the first token.
  const rawPhase: ActivityPhase = lit.includes("prefill")
    ? "prefill"
    : lit.includes("decode")
      ? "decode"
      : lit.includes("queued")
        ? "queued"
        : "idle";
  // The console's steady phase (a brief prefill between two decodes, or the gap between two requests,
  // does not flash) replaces the latest sample's when the status comes from useEngine.
  const steady = status.console_live;
  const phase: ActivityPhase = steady ? steady.phase : rawPhase;
  return {
    phase,
    lit,
    counts: { queued, prefill, decode: nDecode, active, waiting },
    prefilling,
    preparing: prefilling?.phase === "starting",
    progress: prefilling ? prefillPercent(prefilling) : null,
    prefillElapsedS:
      prefilling && finite(prefilling.elapsed_s) ? prefilling.elapsed_s : null,
    decodeNow: steady
      ? steady.tps
      : finite(status.throughput.live_decode_tps)
        ? status.throughput.live_decode_tps
        : null,
    generated: finite(decoding?.completion_tokens)
      ? decoding!.completion_tokens!
      : null,
  };
}

/** The three decode figures, each kept apart. */
export interface DecodeFigures {
  /** 即時合計 */
  live: number | null;
  /** 近 N 秒均值 (per finished request) */
  windowMean: number | null;
  /** 最近一筆 */
  last: number | null;
  windowS: number;
}

export function decodeFigures(status: EngineStatus): DecodeFigures {
  const n = (v: unknown) => (finite(v) ? v : null);
  return {
    live: n(status.throughput.live_decode_tps),
    windowMean: n(status.throughput.window_decode_tps),
    last: n(status.last?.decode_tps),
    windowS: windowSeconds(status),
  };
}

export interface Headline {
  /** Which of the three figures (or none) the value is. */
  kind: "live" | "last" | "none";
  value: number | null;
  /** The label that must sit with the number. */
  label: string;
  /** One honest sentence about the state. */
  note: string;
  /** One-line variant of the note (the note itself goes to the tooltip). */
  short?: string;
}

/** Decode headline: live while decoding, otherwise the last request, labelled so. */
export function decodeHeadline(status: EngineStatus): Headline {
  const a = activity(status);
  const f = decodeFigures(status);
  if (f.live != null && a.counts.decode > 0)
    return {
      kind: "live",
      value: f.live,
      label: speedTerms.live,
      note: t("shell.engine.headline.decoding", { count: a.counts.decode }),
    };
  if (a.counts.active > 0) {
    // Busy but not decoding: say which phase, never "閒置".
    const [why, short] =
      a.phase === "queued"
        ? [
            t("shell.engine.headline.whyQueued"),
            t("shell.engine.headline.shortQueued"),
          ]
        : a.preparing
          ? [
              t("shell.engine.headline.whyStarting"),
              t("shell.engine.headline.shortStarting"),
            ]
          : [
              t("shell.engine.headline.whyPrefill"),
              t("shell.engine.headline.shortPrefill"),
            ];
    return f.last != null
      ? {
          kind: "last",
          value: f.last,
          label: speedTerms.last,
          note: why,
          short,
        }
      : { kind: "none", value: null, label: speedTerms.live, note: why, short };
  }
  return f.last != null
    ? {
        kind: "last",
        value: f.last,
        label: speedTerms.last,
        note: t("shell.engine.headline.idle"),
      }
    : {
        kind: "none",
        value: null,
        label: speedTerms.last,
        note: t("shell.engine.headline.none"),
      };
}

/** Fewer computed prompt tokens than this is not a prefill worth a speed. */
const MIN_REAL_PREFILL_TOKENS = 256;

/** Prefill headline, same rules as decode. */
export function prefillHeadline(
  status: EngineStatus,
  liveTps: number | null,
): Headline {
  const a = activity(status);
  if (liveTps != null && a.counts.prefill > 0)
    return {
      kind: "live",
      value: liveTps,
      label: speedTerms.live,
      note: t("shell.engine.headline.prefilling", { count: a.counts.prefill }),
    };
  // A request whose prompt was (nearly) all served from the prefix cache computed almost nothing:
  // its tok/s is a number near zero that says nothing about prefill speed, so it is not a speed.
  const computed =
    (status.last?.prompt_tokens ?? 0) - (status.last?.cached_tokens ?? 0);
  const real = computed >= MIN_REAL_PREFILL_TOKENS;
  const last =
    real && finite(status.last?.prefill_tps) ? status.last!.prefill_tps : null;
  if (a.counts.prefill > 0)
    return {
      kind: last != null ? "last" : "none",
      value: last,
      label: last != null ? speedTerms.last : speedTerms.live,
      note: t("shell.engine.headline.prefillNoSpeed"),
      short: t("shell.engine.headline.shortPrefill"),
    };
  return last != null
    ? {
        kind: "last",
        value: last,
        label: speedTerms.last,
        note: a.counts.active > 0 ? "" : t("shell.engine.headline.idle"),
      }
    : {
        kind: "none",
        value: null,
        label: speedTerms.last,
        note: status.last
          ? t("shell.engine.headline.prefillCached")
          : t("shell.engine.headline.none"),
        // The card's subtext is one short line: a whole sentence there was cut off mid-word.
        short: status.last
          ? t("shell.engine.headline.shortCached")
          : t("shell.engine.headline.none"),
      };
}

export interface LivePill {
  /** Short phase word, always one of the glossary terms or a connection state. */
  phase: string;
  /** Number or progress that goes with it; "" when there is none. */
  detail: string;
  tone: "online" | "away" | "error" | "neutral";
}

const fix1 = (v: number) => fixed(v, 1);
const fix0 = (v: number) => number(v, 0);

/**
 * The always-visible live pill. Idle says 閒置 (the last request lives in the
 * overview, labelled 最近一筆); busy says the phase. A bare tok/s that is not
 * live never appears here.
 */
/**
 * What an idle engine can still say: its last finished decode and how long ago it ended, so "idle" is
 * never a bare word or an empty value. `short` is for the narrow footer pill. Null when nothing finished yet.
 */
export function idleDetail(
  status: Pick<EngineStatus, "last">,
  now: number,
  short = false,
): string | null {
  const last = status.last;
  if (!last || !finite(last.decode_tps) || !finite(last.t)) return null;
  const age = elapsed(Math.max(0, now / 1000 - last.t));
  return t(short ? "shell.engine.live.lastShort" : "shell.engine.live.last", {
    tps: fix0(last.decode_tps),
    age,
  });
}

/** YunUI StatusIndicator name for a pill tone (red is its "busy"). */
export const liveDot = (tone: LivePill["tone"]) =>
  tone === "error" ? "busy" : tone;

/** The pill's dot for a connection state, from the one shared tone. */
const liveTone = (
  connection: "connecting" | "online" | "offline" | "unauthorized",
  outage?: "restarting" | "switching" | "paused" | "down" | "none",
): LivePill["tone"] => {
  const tone = connectionTone(connection, outage);
  return tone === "neutral" ? "neutral" : tone === "warning" ? "away" : "error";
};

export function livePill(
  connection: "connecting" | "online" | "offline" | "unauthorized",
  status: EngineStatus | null,
  outage?: "restarting" | "switching" | "paused" | "down" | "none",
  now: number = Date.now(),
): LivePill {
  if (
    connection === "offline" &&
    (outage === "restarting" || outage === "switching" || outage === "paused")
  )
    return {
      phase:
        outage === "restarting"
          ? t("shell.engine.live.restarting")
          : outage === "paused"
            ? t("shell.engine.live.paused")
            : t("shell.engine.live.switching"),
      detail: "",
      tone: liveTone(connection, outage),
    };
  if (connection === "offline")
    return {
      phase: t("shell.engine.live.offline"),
      detail: "",
      tone: liveTone(connection, outage),
    };
  if (connection === "unauthorized")
    return {
      phase: t("shell.engine.live.unauthorized"),
      detail: "",
      tone: liveTone(connection, outage),
    };
  if (!status)
    return {
      phase: t("shell.engine.live.connecting"),
      detail: "",
      tone: liveTone("connecting", outage),
    };
  const a = activity(status);
  // Nothing is loaded in a pause: "idle" would read as ready.
  if (status.serving_paused && a.phase === "idle")
    return {
      phase: t("shell.engine.live.paused"),
      detail: "",
      tone: "neutral",
    };
  // A model that is loading is work the engine is doing: never "idle".
  const loading = status.models.find((m) => m.loading);
  if (a.phase === "idle" && loading)
    return {
      phase: t("shell.engine.live.loading"),
      detail: loading.id.split("/").filter(Boolean).at(-1) ?? loading.id,
      tone: "away",
    };
  // The steady phase holds "decode" for a moment after the last request ends; with nothing decoding and
  // no speed to show it reads as idle, never as a bare "Decode".
  if (
    a.phase === "idle" ||
    (a.phase === "decode" && a.decodeNow == null && a.counts.active === 0)
  )
    return {
      phase: phaseLabels.idle,
      detail: idleDetail(status, now) ?? "",
      tone: "neutral",
    };
  if (a.phase === "queued")
    return {
      phase: phaseLabels.queued,
      detail: t("shell.engine.live.queued", { count: a.counts.queued }),
      tone: "away",
    };
  if (a.phase === "prefill") {
    const pct = prefillProgressText(a) ?? "";
    const decode =
      a.counts.decode > 0 && a.decodeNow != null
        ? t("shell.engine.live.decode", { tps: fix1(a.decodeNow) })
        : "";
    return {
      phase: a.preparing
        ? t("shell.engine.phase.starting")
        : phaseLabels.prefill,
      detail: [pct, decode].filter(Boolean).join(" · "),
      tone: "away",
    };
  }
  return {
    phase: phaseLabels.decode,
    detail: a.decodeNow != null ? `${fix1(a.decodeNow)} tok/s` : "",
    tone: "online",
  };
}

/** Tab title: only a live figure ever goes in it. */
export function tabTitle(status: EngineStatus | null, page: string): string {
  if (status) {
    const a = activity(status);
    if (a.phase === "decode" && a.decodeNow != null)
      return t("shell.engine.tab.decode", {
        tps: fix1(a.decodeNow),
        brand: t("shell.brand.name"),
      });
    if (a.phase === "prefill")
      return a.progress != null
        ? t("shell.engine.tab.prefillPct", {
            pct: fix0(a.progress),
            brand: t("shell.brand.name"),
          })
        : t("shell.engine.tab.prefill", { brand: t("shell.brand.name") });
  }
  return t("shell.engine.tab.page", { page, brand: t("shell.brand.name") });
}

/** Smallest prefill that is a speed and not a cache restore (mirrors modality_metrics.ColdPrefill.MIN_FRESH). */
const COLD_PREFILL_MIN_FRESH = 512;

/** A request counts for the prefill rate when it prefilled at least 512 uncached tokens and at least as many as it
 * restored: a mostly cached turn's prefill time is the restore, not compute. */
export function isColdPrefill(fresh: number, cached: number): boolean {
  return fresh >= COLD_PREFILL_MIN_FRESH && fresh >= cached;
}

export interface Totals {
  since: number;
  requests: number;
  promptTokens: number;
  cachedTokens: number;
  completionTokens: number;
  /** Cold prefill, token-weighted: uncached tokens / prefill seconds over the requests with a real prefill. */
  prefillTps: number | null;
  /** Tokens written per second over requests that reported a decode speed. */
  decodeTps: number | null;
}

/**
 * The cumulative line behind "自 HH:MM 起 N 筆請求…": totals over the finished
 * requests this page has observed, so it is a count of what was seen, not of
 * what the engine served. Rates are token-weighted (tokens / summed time), not
 * a mean of per-request rates.
 */
export function totalsFrom(
  finished: readonly {
    prompt_tokens: number;
    cached_tokens: number;
    completion_tokens: number;
    prefill_tps: number | null;
    decode_tps: number | null;
    firstObservedAt: number;
  }[],
): Totals | null {
  if (!finished.length) return null;
  let promptTokens = 0,
    cachedTokens = 0,
    completionTokens = 0,
    readTokens = 0,
    readSeconds = 0,
    writeTokens = 0,
    writeSeconds = 0;
  for (const r of finished) {
    promptTokens += r.prompt_tokens;
    cachedTokens += r.cached_tokens;
    completionTokens += r.completion_tokens;
    const fresh = r.prompt_tokens - r.cached_tokens;
    if (
      finite(r.prefill_tps) &&
      r.prefill_tps > 0 &&
      isColdPrefill(fresh, r.cached_tokens)
    ) {
      readTokens += fresh;
      readSeconds += fresh / r.prefill_tps;
    }
    if (finite(r.decode_tps) && r.decode_tps > 0 && r.completion_tokens > 0) {
      writeTokens += r.completion_tokens;
      writeSeconds += r.completion_tokens / r.decode_tps;
    }
  }
  return {
    since: finished[0].firstObservedAt,
    requests: finished.length,
    promptTokens,
    cachedTokens,
    completionTokens,
    prefillTps: readSeconds > 0 ? readTokens / readSeconds : null,
    decodeTps: writeSeconds > 0 ? writeTokens / writeSeconds : null,
  };
}
