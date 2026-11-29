import { useState, type ReactNode } from "react";
import {
  Popover,
  PopoverContent,
  PopoverTrigger,
  Spinner,
} from "@yuhuanowo/yunui";
import { StatusPill } from "@yuhuanowo/yunui/patterns";
import { X } from "lucide-react";
import { age, clock } from "./i18n/format.ts";
import { t } from "./i18n/index.ts";
import { offlineCause } from "./errors";
import { uptimeText } from "./footer-status";
import { isCalm } from "./outage-view";
import {
  ISLAND_CAPSULE,
  TokenPrompt,
  elapsed,
  useNow,
  type Engine,
} from "./ui.tsx";

/** One inline text action of a capsule: a click handler, or a panel (a Popover anchored to the action) opened by it. */
export interface CapsuleAction {
  key: string;
  label: ReactNode;
  onClick?: () => void;
  /** Rendered in a Popover under the action; `close` shuts it. */
  panel?: (close: () => void) => ReactNode;
  testid?: string;
}

const ACTION =
  "relative inline-flex shrink-0 cursor-pointer items-center whitespace-nowrap border-0 bg-transparent p-0 font-medium leading-none text-foreground underline-offset-2 hover:underline focus-visible:underline " +
  // a 11 px line is a small target: grow the hit area without growing the capsule
  "after:absolute after:-inset-x-1.5 after:-inset-y-2 after:content-['']";

function Action({ action }: { action: CapsuleAction }) {
  const [open, setOpen] = useState(false);
  if (action.panel)
    return (
      <Popover open={open} onOpenChange={setOpen}>
        <PopoverTrigger asChild>
          <button
            type="button"
            className={ACTION}
            data-testid={action.testid}
            data-capsule-action=""
          >
            {action.label}
          </button>
        </PopoverTrigger>
        <PopoverContent align="end" className="w-auto max-w-[min(24rem,90vw)]">
          {action.panel(() => setOpen(false))}
        </PopoverContent>
      </Popover>
    );
  return (
    <button
      type="button"
      className={ACTION}
      data-testid={action.testid}
      data-capsule-action=""
      onClick={action.onClick}
    >
      {action.label}
    </button>
  );
}

/**
 * Every alert the shell raises is one of these: the status band's own capsule (YunUI StatusPill with ISLAND_CAPSULE), a tone dot
 * (a spinner while something is in flight), the title, at most one short muted phrase, then text actions on the same line
 * separated by "·" and a small ✕ when it can be dismissed. Anything longer goes to the tooltip and to screen readers
 * (`tip`), never into the capsule, so every alert has the band capsules' exact height.
 */
export function AlertCapsule({
  tone = "neutral",
  busy = false,
  title,
  phrase,
  phraseTestId,
  tip,
  actions = [],
  onDismiss,
  dismissLabel,
  role = "status",
  testid,
  kind,
}: {
  tone?: "neutral" | "warning" | "danger";
  busy?: boolean;
  title: ReactNode;
  phrase?: ReactNode;
  phraseTestId?: string;
  tip?: string;
  actions?: CapsuleAction[];
  onDismiss?: () => void;
  dismissLabel?: string;
  role?: "status" | "alert";
  testid?: string;
  kind?: string;
}) {
  return (
    <div
      role={role}
      data-testid={testid}
      data-alert-capsule=""
      data-kind={kind}
      data-tone={tone}
      title={tip}
      className="!w-fit max-w-full self-end"
    >
      <StatusPill
        tone={tone}
        dot={!busy}
        icon={busy ? <Spinner size="sm" /> : undefined}
        label={
          <span className="flex min-w-0 items-center gap-1.5 whitespace-nowrap">
            <span
              className={`text-foreground ${phrase ? "shrink-0" : "min-w-0 truncate"}`}
            >
              {title}
            </span>
            {phrase ? (
              <span
                data-testid={phraseTestId}
                className="min-w-0 truncate tabular-nums text-muted-foreground"
              >
                {phrase}
              </span>
            ) : null}
            {tip ? <span className="sr-only">{tip}</span> : null}
            {actions.map((a) => (
              <span key={a.key} className="flex shrink-0 items-center gap-1.5">
                <span aria-hidden className="text-muted-foreground">
                  ·
                </span>
                <Action action={a} />
              </span>
            ))}
            {onDismiss ? (
              <button
                type="button"
                aria-label={dismissLabel}
                data-capsule-dismiss=""
                onClick={onDismiss}
                className="relative ml-0.5 inline-flex size-[11px] shrink-0 cursor-pointer items-center justify-center border-0 bg-transparent p-0 text-muted-foreground hover:text-foreground after:absolute after:-inset-2 after:content-['']"
              >
                <X size={11} aria-hidden />
              </button>
            ) : null}
          </span>
        }
        className={`${ISLAND_CAPSULE} max-w-full [&>span]:min-w-0`}
      />
    </div>
  );
}

/** The capsule for a connection that is not online: connecting, away on purpose, no engine, offline, refused token. */
export function ConnectionCapsule({
  engine,
  configure,
  onToken,
  note,
  stale = null,
}: {
  engine: Engine;
  configure: () => void;
  /** Set when the console can take a token in place. */
  onToken?: (token: string, remember: boolean) => void;
  /** The age of the data the page still shows, as a short phrase: folded into a calm capsule. */
  note?: string;
  /** Seconds the page's data is old while the engine is away (offline / down): part of this capsule's tooltip. */
  stale?: number | null;
}) {
  const offline = engine.phase === "offline";
  const now = useNow(offline);
  if (engine.phase === "online") return null;
  const outage = engine.outage;
  const gap = t("common.sentenceGap");
  const staleNote =
    stale != null ? t("shell.stale.note", { age: elapsed(stale) }) : "";
  const retry: CapsuleAction = {
    key: "retry",
    label: t("common.retry"),
    onClick: () => void engine.refresh(),
  };
  const config: CapsuleAction = {
    key: "configure",
    label: t("common.configure"),
    onClick: configure,
  };
  // With --engine auto a restart is routine: a calm, neutral state with the facts, not a red alarm.
  if (isCalm(outage.kind)) {
    const title =
      outage.kind === "restarting"
        ? t("common.outage.restarting")
        : outage.kind === "paused"
          ? t("common.outage.paused")
          : t("common.outage.switching", {
              engine:
                outage.kind === "switching" && outage.port != null
                  ? `:${outage.port}`
                  : outage.kind === "switching"
                    ? outage.to
                    : "",
            });
    const facts =
      outage.kind === "restarting"
        ? [
            outage.wasUpS != null
              ? t("common.outage.wasUp", { up: uptimeText(outage.wasUpS) })
              : "",
            outage.usualS != null
              ? outage.usualS > outage.downS
                ? t("common.outage.backIn", {
                    s: elapsed(Math.max(1, outage.usualS - outage.downS)),
                  })
                : t("common.outage.longer", { usual: elapsed(outage.usualS) })
              : t("common.outage.waiting", { s: elapsed(outage.downS) }),
          ]
        : outage.kind === "paused"
          ? [t("common.outage.pausedWhy", { reason: outage.reason || "—" })]
          : [t("common.outage.following")];
    // a capsule holds a phrase, not a sentence: no closing full stop
    const phrase = (
      outage.kind === "restarting" ? facts.filter(Boolean).at(-1) : note
    )?.replace(/[。.]$/, "");
    return (
      <AlertCapsule
        testid="outage-calm"
        // the band's engine capsule reads a routine pause / restart amber ("away"): one state, one colour
        tone="warning"
        kind={outage.kind}
        title={title}
        phrase={phrase}
        tip={[...facts, note].filter(Boolean).join(gap)}
      />
    );
  }
  if (outage.kind === "down") {
    return (
      <AlertCapsule
        testid="outage-down"
        tone="danger"
        title={t("common.outage.downTitle", { s: age(outage.downS) })}
        tip={[
          outage.engines.length
            ? t("common.outage.downEngines", {
                engines: outage.engines
                  .map(
                    (e) =>
                      `:${e.port ?? e.url} ${e.state ?? t("common.outage.unknownState")}`,
                  )
                  .join(", "),
              })
            : t("common.outage.downNone"),
          staleNote,
        ]
          .filter(Boolean)
          .join(gap)}
        actions={[retry, config]}
      />
    );
  }
  const cause = offlineCause(engine.phase, engine.errorStatus);
  const since = engine.offlineSince ?? engine.updatedAt ?? now;
  const tip = [
    cause.hint,
    // A reachable gateway that answers with an error says what it said (a 502 / 504 is the console
    // process or a proxy saying the engine is not there: that is "offline", not an engine message).
    offline &&
    engine.errorStatus != null &&
    engine.errorStatus !== 502 &&
    engine.errorStatus !== 504 &&
    engine.error
      ? t("common.engineMessage", { message: engine.error })
      : "",
    offline
      ? t("common.offlineSince", {
          time: clock(since),
          t: elapsed(Math.max(0, (now - since) / 1000)),
        })
      : "",
    engine.updatedAt
      ? t("common.lastOk", { time: clock(engine.updatedAt) })
      : "",
    staleNote,
  ]
    .filter(Boolean)
    .join(gap);
  // the offline facts in one phrase: for how long, and when the next try is
  const phrase = offline
    ? [
        t("common.capsule.offline", {
          t: age(Math.max(0, (now - since) / 1000)),
        }),
        engine.nextRetryAt != null
          ? engine.nextRetryAt - now > 500
            ? t("common.capsule.retryIn", {
                s: Math.max(1, Math.ceil((engine.nextRetryAt - now) / 1000)),
              })
            : t("common.capsule.retryNow")
          : "",
      ]
        .filter(Boolean)
        .join(" · ")
    : undefined;
  const unlock: CapsuleAction | null =
    engine.phase === "unauthorized" && onToken
      ? {
          key: "token",
          label: t("common.capsule.enterToken"),
          testid: "capsule-token",
          panel: (close) => (
            <TokenPrompt
              onToken={(token, remember) => {
                onToken(token, remember);
                close();
              }}
            />
          ),
        }
      : null;
  return (
    <AlertCapsule
      testid="connection-state"
      kind={engine.phase}
      // the band's tone for the same state: connecting is neutral, offline is red, a refused token is amber
      tone={
        engine.phase === "connecting"
          ? "neutral"
          : engine.phase === "offline"
            ? "danger"
            : "warning"
      }
      title={cause.title}
      phrase={phrase}
      phraseTestId={offline ? "offline-line" : undefined}
      tip={tip}
      actions={unlock ? [unlock, config] : [retry, config]}
    />
  );
}
