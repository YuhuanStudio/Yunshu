import { pairOf } from "./pair-text.ts";
import {
  Button,
  Card,
  Collapsible,
  CollapsibleContent,
  CollapsibleTrigger,
  HeldText,
  HugWidth,
  StatusIndicator,
  Badge,
} from "@yuhuanowo/yunui";
import {} from "@yuhuanowo/yunui/patterns";
import { ArrowRight, BookOpenText, ChevronDown, Zap } from "lucide-react";
import { useState, type ReactNode } from "react";
import type { EngineStatus } from "./api";
import {
  activity,
  decodeFigures,
  decodeHeadline,
  prefillHeadline,
  type ActivityPhase,
  type Headline,
  type Totals,
} from "./engineView";
import { LiveNumber } from "./LiveNumber";
import { livePrefillTps } from "./series";
import { t, tr, useLocale } from "./i18n/index.ts";
import { loadFailure } from "./load-failure.ts";
import { clock, elapsed, fixed, number, Slot, useMinWidth, Tile } from "./ui";
import { HEALTH_TARGET, type Verdict } from "./health";

// Idle is the absence of a lit phase, never a pill of its own: the top pill and the status band already say it.
const order: Exclude<ActivityPhase, "idle">[] = ["queued", "prefill", "decode"];
const dot = (phase: ActivityPhase, lit: boolean) =>
  !lit
    ? "neutral"
    : phase === "decode"
      ? "online"
      : phase === "idle"
        ? "neutral"
        : "away";

/**
 * Every phase is always on screen and the active ones are lit, so a request
 * moving from queue to prefill to decode changes emphasis, never layout. One
 * progress bar follows the prompt being read.
 */
export function StateStrip({
  status,
  header,
}: {
  status: EngineStatus | null;
  /** The verdict / version row that shares this block, so the page header is one status block. */
  header?: ReactNode;
}) {
  useLocale();
  const a = status ? activity(status) : null;
  const last = status?.last ?? null;
  const countOf = (id: "queued" | "prefill" | "decode") =>
    !a ? 0 : a.counts[id];
  let left = t("overview.strip.waitingEngine");
  let right = "";
  let progress: number | null = null;
  if (status && a) {
    if (status.serving_paused && a.phase === "idle") {
      left = ""; // the verdict line above says why; "waiting for requests" would be false
    } else if (a.phase === "idle") {
      left = last
        ? t("overview.strip.idleLast", {
            t: clock(last.t * 1000),
            input: number(last.prompt_tokens, 0),
            output: number(last.completion_tokens, 0),
          })
        : t("overview.strip.waitingRequest");
    } else if (a.phase === "queued") {
      left = t("overview.strip.queued", { n: a.counts.queued });
    } else if (a.phase === "prefill") {
      const row = a.prefilling;
      progress = a.progress;
      left = a.preparing
        ? t("overview.strip.preparing")
        : a.progress == null
          ? t("overview.strip.prefillWorking", {
              total: number(row?.prompt_tokens, 0),
              time:
                a.prefillElapsedS != null ? elapsed(a.prefillElapsedS) : "…",
            })
          : pairOf(
              (done, total) =>
                t("overview.strip.prefill", {
                  pct: number(a.progress, 0) + "%",
                  done,
                  total,
                }),
              number(row?.processed_tokens, 0),
              number(row?.prompt_tokens, 0),
            );
      right =
        row?.tokens_per_second != null
          ? row.eta_s != null
            ? t("overview.strip.prefillRate", {
                tps: number(row.tokens_per_second, 0),
                eta: elapsed(row.eta_s),
              })
            : t("overview.strip.prefillRateOnly", {
                tps: number(row.tokens_per_second, 0),
              })
          : "";
    } else {
      left =
        a.generated != null
          ? t("overview.strip.decodingN", { n: number(a.generated, 0) })
          : t("overview.strip.decoding");
      right =
        a.decodeNow != null
          ? t("overview.strip.decodeLive", {
              tps: fixed(a.decodeNow),
              live: t("overview.speed.live"),
            })
          : "";
    }
  }
  return (
    <Card className="relative overflow-hidden p-0" data-testid="state-strip">
      <div className="flex flex-col gap-0.5 px-4 py-3">
        {header}
        {/* A pause is told by the line above: nothing is left to say here. */}
        <div
          className={`flex flex-wrap items-center gap-x-4 gap-y-1 ${status?.serving_paused && a?.phase === "idle" ? "hidden" : ""}`}
        >
          <p
            className="min-h-6 min-w-0 flex-1 truncate text-ui text-muted-foreground tabular-nums max-sm:h-auto max-sm:min-h-10 max-sm:basis-full max-sm:whitespace-normal max-sm:[display:-webkit-box] max-sm:[-webkit-box-orient:vertical] max-sm:[-webkit-line-clamp:2]"
            data-testid="state-strip-detail"
          >
            {left}
          </p>
          <Slot
            ch={22}
            align="right"
            className="min-w-0 truncate text-xs text-muted-foreground max-sm:hidden"
          >
            <HeldText text={right} />
          </Slot>
          <ul
            // the place is kept: a request that starts moves nothing. On a phone the sentence alone says the phase.
            className={`-mr-2 flex shrink-0 items-center gap-0.5 max-sm:hidden ${a && a.phase !== "idle" ? "" : "invisible"}`}
            aria-label={t("overview.strip.aria")}
          >
            {order.map((id) => {
              const lit = !!a && a.lit.includes(id);
              return (
                <li
                  key={id}
                  data-phase={id}
                  data-lit={lit ? "true" : "false"}
                  aria-current={a?.phase === id ? "true" : undefined}
                >
                  <Badge
                    size="md"
                    className={
                      lit ? undefined : "border-transparent opacity-50"
                    }
                    variant={lit ? "secondary" : "outline"}
                    icon={<StatusIndicator status={dot(id, lit)} />}
                  >
                    {tr(`overview.phase.${id}`)}
                    <Slot ch={2} align="right" className="tabular-nums">
                      {lit ? countOf(id) : ""}
                    </Slot>
                  </Badge>
                </li>
              );
            })}
          </ul>
        </div>
      </div>
    </Card>
  );
}

/** A figure nobody measured yet: a quiet dash; the card's second line gives the reason. */
export function NoValue({ testId }: { testId: string }) {
  return (
    <span className="text-muted-foreground" data-testid={testId}>
      —
    </span>
  );
}

/**
 * Decode and prefill as two stat cards of the same grid. Each number carries its
 * own label (即時合計 / 最近一筆); the window mean is a separate, labelled line.
 */
export function SpeedPair({ status }: { status: EngineStatus }) {
  useLocale();
  const f = decodeFigures(status);
  const decode = decodeHeadline(status);
  const prefill = prefillHeadline(status, livePrefillTps(status));
  const windowText = t("overview.speed.window", { s: Math.round(f.windowS) });
  const card = (
    term: string,
    icon: typeof Zap,
    headline: Headline,
    windowMean: number | null,
    testId: string,
    tip: string,
  ) => (
    <div className="contents" data-testid={testId} title={tip}>
      <Tile
        wrapSubtext
        compact
        icon={icon}
        label={term}
        value={
          headline.value == null ? (
            // The same quiet dash in every card; the line below says why.
            <NoValue testId={testId + "-none"} />
          ) : (
            <HugWidth>
              <span className="tabular-nums">
                <LiveNumber
                  value={headline.value}
                  format={(v) => fixed(v)}
                  jumpKey={headline.kind}
                />
              </span>
              <span className="ml-1 text-xs font-normal text-muted-foreground">
                tok/s
              </span>
            </HugWidth>
          )
        }
        subtext={
          <>
            {/* one text node and two lines held for it: nothing is cut, and the card keeps its
                height and its boxes while the words change. keep-all breaks CJK only between terms */}
            <div
              className="min-h-[2lh] break-keep [overflow-wrap:anywhere]"
              data-testid={testId + "-label"}
              title={headline.note || headline.label || undefined}
            >
              {headline.value == null
                ? headline.short || headline.note
                : [
                    headline.label,
                    headline.kind === "last" && status.last
                      ? t("overview.stats.ageShort", {
                          age: elapsed(
                            Math.max(0, Date.now() / 1000 - status.last.t),
                          ),
                        })
                      : null,
                    headline.kind === "last" && status.requests.active > 0
                      ? (headline.short ?? headline.note)
                      : null,
                  ]
                    .filter(Boolean)
                    .join(" · ")}
            </div>
            {testId === "speed-decode" && (
              <div className="break-keep [overflow-wrap:anywhere]">
                {windowMean == null
                  ? "\u00a0"
                  : `${windowText} ${fixed(windowMean)}`}
              </div>
            )}
          </>
        }
      />
    </div>
  );
  return (
    <div className="contents" data-testid="speed-pair">
      {card(
        t("overview.speed.decodeTitle"),
        Zap,
        decode,
        f.windowMean,
        "speed-decode",
        t("overview.tip.decode"),
      )}
      {card(
        t("overview.speed.prefillTitle"),
        BookOpenText,
        prefill,
        null,
        "speed-prefill",
        t("overview.tip.prefill"),
      )}
    </div>
  );
}

const compact = (n: number) =>
  n >= 1_000_000
    ? `${number(n / 1_000_000, 1)}M`
    : n >= 10_000
      ? `${number(n / 1000, 0)}k`
      : number(n, 0);

/** What this page has seen finish, as labelled figures instead of one long sentence. */
export function TotalsLine({ totals }: { totals: Totals | null }) {
  useLocale();
  const items: [string, string][] = totals
    ? [
        [
          t("overview.totals.requests"),
          t("overview.totals.since", {
            n: totals.requests,
            t: clock(totals.since),
          }),
        ],
        [
          t("overview.totals.input"),
          t("overview.totals.inputValue", {
            n: compact(totals.promptTokens),
            cached: compact(totals.cachedTokens),
          }),
        ],
        [t("overview.totals.output"), compact(totals.completionTokens)],
        [
          t("overview.totals.prefill"),
          totals.prefillTps != null
            ? `${number(totals.prefillTps, 0)} tok/s`
            : t("models.rate.empty.prefill_tps"),
        ],
        [
          t("overview.totals.decode"),
          totals.decodeTps != null
            ? `${fixed(totals.decodeTps)} tok/s`
            : t("models.rate.empty.decode_tps"),
        ],
      ]
    : [];
  return (
    <p
      className="flex flex-wrap gap-x-5 gap-y-1 text-xs tabular-nums text-muted-foreground"
      data-testid="totals-line"
      title={t("overview.totals.hint")}
    >
      {totals
        ? items.map(([k, v]) => (
            <span key={k}>
              {k} <span className="text-foreground">{v}</span>
            </span>
          ))
        : t("overview.totals.none")}
    </p>
  );
}

/**
 * The overview verdict, one line: 健康 / 注意 / 異常 and the reasons, worst
 * first (thresholds live in health.ts). A reason links to the page that fixes it.
 */
export function HealthLine({
  verdict,
  checking,
  away = null,
  navigate,
  resume,
}: {
  /** The control that ends a maintenance pause; shown in place of "View" while one is in force. */
  resume?: ReactNode;
  verdict: Verdict;
  /** The engine is not answering: "paused" (a measurement) or "reconnecting". The last verdict is stale, so it is not shown. */
  away?: "paused" | "reconnecting" | null;
  /** No status yet: say nothing about health rather than guess. */
  checking: boolean;
  navigate: (page: string) => void;
}) {
  useLocale();
  const { level, reasons } = verdict;
  const shown = reasons.slice(0, 3);
  const more = reasons.length - shown.length;
  const text = away
    ? t(`overview.health.${away}Detail`)
    : checking
      ? ""
      : level === "ok"
        ? t("overview.health.okDetail")
        : shown
            // i18n-keys: overview.health.reason.
            .map((r) =>
              tr(
                `overview.health.reason.${r.code}`,
                r.code === "loadError"
                  ? { error: loadFailure(String(r.vars.error)) }
                  : r.vars,
              ),
            )
            .join(t("overview.health.sep")) +
          (more > 0 ? t("overview.health.more", { n: more }) : "");
  const servingPaused =
    !away &&
    !checking &&
    reasons.some((r) => r.code === "servingPaused" || r.code === "servingLent");
  const target = reasons[0] ? HEALTH_TARGET[reasons[0].code] : null;
  return (
    <div
      role="status"
      data-testid="health-verdict"
      data-level={away ? "away" : checking ? "checking" : level}
      className={`flex min-h-8 min-w-0 flex-nowrap items-center gap-x-3 text-sm ${servingPaused ? "max-sm:mb-2 max-sm:flex-wrap max-sm:gap-y-2" : ""}`}
    >
      <StatusIndicator
        status={
          away
            ? "away"
            : checking || level === "ok"
              ? checking
                ? "neutral"
                : "online"
              : level === "watch"
                ? servingPaused
                  ? "neutral"
                  : "away"
                : "offline"
        }
      />
      <span
        className={`text-ui font-medium ${level === "bad" && !checking && !away ? "text-error" : ""}`}
      >
        {/* i18n-keys: overview.health. */}
        {away
          ? t(`overview.health.${away}`)
          : checking
            ? t("overview.health.checking")
            : servingPaused
              ? t("overview.health.paused")
              : tr(`overview.health.${level}`)}
      </span>
      {/* The action sits before the truncating reason text: placed after it, the button rode the
          width of the uptime/clock text beside this line and moved under live load. */}
      {!checking && !away && !servingPaused && level !== "ok" && target && (
        <Button
          className="w-20 shrink-0"
          size="sm"
          variant="ghost"
          onClick={() => navigate(target)}
        >
          {t("overview.health.open")}
          <ArrowRight size={13} />
        </Button>
      )}
      <span
        className="min-w-0 flex-1 text-muted-foreground max-sm:line-clamp-2 sm:truncate"
        title={text}
      >
        <HeldText text={text} />
      </span>
      {servingPaused && (
        <div className="shrink-0 max-sm:basis-full">{resume}</div>
      )}
    </div>
  );
}

/**
 * A group of overview sections. From 768 px up it is plain content; below, it
 * folds behind one header row so the phone page is the verdict, the live state
 * and the stat grid first, with the rest a tap away.
 */
export function FoldSection({
  title,
  children,
}: {
  title: string;
  children: ReactNode;
}) {
  const wide = useMinWidth(768);
  const [open, setOpen] = useState(false);
  if (wide) return <>{children}</>;
  return (
    <Collapsible open={open} onOpenChange={setOpen}>
      <CollapsibleTrigger asChild>
        <Button
          variant="outline"
          size="lg"
          className="w-full justify-between px-4"
        >
          {title}
          <ChevronDown
            size={15}
            className={`text-muted-foreground transition-transform duration-(--dur-fast) ${open ? "rotate-180" : ""}`}
          />
        </Button>
      </CollapsibleTrigger>
      <CollapsibleContent>
        <div className="space-y-5 pt-5">{children}</div>
      </CollapsibleContent>
    </Collapsible>
  );
}
