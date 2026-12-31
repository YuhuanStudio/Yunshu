import { useEffect, useRef, useState, type ReactNode } from "react";
import {
  Button,
  Popover,
  PopoverContent,
  PopoverTrigger,
  Spinner,
} from "@yuhuanowo/yunui";
import { NoticeStack, type Notice } from "@yuhuanowo/yunui/patterns";
import { t, tr, useLocale } from "./i18n/index.ts";
import { age, clock } from "./i18n/format.ts";
import { loadFailure } from "./load-failure.ts";
import { connectionTone } from "./connection-tone.ts";
import { offlineCause } from "./errors";
import { uptimeText } from "./footer-status";
import { isCalm } from "./outage-view";
import { TokenPrompt, elapsed, useNow, type Engine } from "./ui.tsx";

/**
 * What the shell says while it is still so, as YunUI's NoticeStack: the engine is away, a model failed, the host is
 * degrading, an operation is in flight. The most urgent is on top; one-off events go to the bell and, when they need
 * attention, a toast. It takes its room under the page, so it covers nothing of it.
 */
export interface AlertNotice {
  error: boolean;
  text: string;
}

/** How long a success notice stays. */
const NOTICE_MS = 6000;
/** How long the engine must stay unanswered on first load before the connecting notice shows. */
const CONNECTING_MS = 3000;

/** The two engine-side watches the console process raises (python/yunshu_console/poller.py), by their exact text. */
const WATCH: Record<string, { key: string; href: string }> = {
  "Footprint growth exceeds 1 GiB/h over the last 15–30 minutes": {
    key: "footprint",
    href: "#/diagnostics",
  },
  "Request error rate is at least 5% over the last minute": {
    key: "errors",
    href: "#/requests",
  },
};
export function describeWatch(message: string): {
  title: string;
  why: string;
  action: string;
  href: string | null;
} {
  const known = WATCH[message];
  if (!known) return { title: message, why: "", action: "", href: null };
  return {
    // i18n-keys: shell.alert.watch.
    title: tr(`shell.alert.watch.${known.key}.title`),
    // i18n-keys: shell.alert.watch.
    why: tr(`shell.alert.watch.${known.key}.why`),
    // i18n-keys: shell.alert.watch.
    action: tr(`shell.alert.watch.${known.key}.action`),
    href: known.href,
  };
}

/** A set of dismissed alert keys that forgets a key once its alert is gone, so a returning alert shows again. */
function useDismissed(active: readonly string[]) {
  const [dismissed, setDismissed] = useState<ReadonlySet<string>>(new Set());
  const signature = active.join("\n");
  useEffect(() => {
    setDismissed((d) => {
      const keep = new Set([...d].filter((k) => active.includes(k)));
      return keep.size === d.size ? d : keep;
    });
  }, [signature]);
  return {
    isDismissed: (key: string) => dismissed.has(key),
    dismiss: (key: string) => setDismissed((d) => new Set(d).add(key)),
  };
}

/** The quiet second line: a short phrase, the whole of it for the pointer and a screen reader. `data-notice` names
 *  the state (styles and tests tell the notices apart by it). */
function detail(
  name: string,
  phrase: string | undefined,
  tip?: string,
  kind?: string,
  phraseTestId?: string,
): ReactNode {
  return (
    <span data-notice={name} data-kind={kind} title={tip}>
      {phrase ? (
        <>
          <span data-testid={phraseTestId}>{phrase}</span>
          {tip && <span className="sr-only">{tip}</span>}
        </>
      ) : (
        tip
      )}
    </span>
  );
}

const act = (label: string, onClick: () => void) => (
  <Button key={label} size="xs" variant="ghost" onClick={onClick}>
    {label}
  </Button>
);

/** A token taken in place: a panel under its button. */
function TokenAction({
  onToken,
}: {
  onToken: (token: string, remember: boolean) => void;
}) {
  const [open, setOpen] = useState(false);
  return (
    <Popover open={open} onOpenChange={setOpen}>
      <PopoverTrigger asChild>
        <Button size="xs" variant="ghost" data-testid="capsule-token">
          {t("common.capsule.enterToken")}
        </Button>
      </PopoverTrigger>
      <PopoverContent align="end" className="w-auto max-w-[min(24rem,90vw)]">
        <TokenPrompt
          onToken={(token, remember) => {
            onToken(token, remember);
            setOpen(false);
          }}
        />
      </PopoverContent>
    </Popover>
  );
}

/** The notice for a connection that is not online: connecting, away on purpose, no engine, offline, refused token. */
function connectionNotice(
  engine: Engine,
  now: number,
  stale: number | null,
  configure: () => void,
  onToken: (token: string, remember: boolean) => void,
): Notice {
  const outage = engine.outage;
  const gap = t("common.sentenceGap");
  const toneOf = () => {
    const tone = connectionTone(engine.phase, outage.kind);
    return tone === "danger" ? "error" : tone;
  };
  const retry = act(t("common.retry"), () => void engine.refresh());
  const config = act(t("common.configure"), configure);
  const age_ =
    stale != null ? t("shell.stale.short", { age: age(stale) }) : undefined;
  // With --engine auto a restart is routine: a calm state with the facts, not a red alarm.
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
    // a phrase, not a sentence: no closing full stop
    const phrase = (
      outage.kind === "restarting" ? facts.filter(Boolean).at(-1) : age_
    )?.replace(/[。.]$/, "");
    return {
      id: "connection",
      tone: toneOf(),
      title,
      detail: detail(
        "outage-calm",
        phrase,
        [...facts, age_].filter(Boolean).join(gap),
        outage.kind,
      ),
    };
  }
  const staleNote =
    stale != null ? t("shell.stale.note", { age: elapsed(stale) }) : "";
  if (outage.kind === "down")
    return {
      id: "connection",
      tone: toneOf(),
      title: t("common.outage.downTitle", { s: age(outage.downS) }),
      detail: detail(
        "outage-down",
        undefined,
        [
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
          .join(gap),
      ),
      action: (
        <>
          {retry}
          {config}
        </>
      ),
    };
  const offline = engine.phase === "offline";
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
  return {
    id: "connection",
    tone: toneOf(),
    title: cause.title,
    detail: detail(
      "connection-state",
      phrase,
      tip,
      engine.phase,
      offline ? "offline-line" : undefined,
    ),
    action: (
      <>
        {engine.phase === "unauthorized" ? (
          <TokenAction onToken={onToken} />
        ) : (
          retry
        )}
        {config}
      </>
    ),
  };
}

export default function AlertLayer({
  engine,
  showConnection,
  busyText,
  notice,
  onDismissNotice,
  onConfigure,
  onToken,
  onLoadAnother,
  stale,
}: {
  engine: Engine;
  /** False on pages that never need the engine (the docs): a notice about it would only be in their way. */
  showConnection: boolean;
  /** What the shell is waiting on ("Loading the model"), or null. */
  busyText: string | null;
  notice: AlertNotice | null;
  onDismissNotice: () => void;
  onConfigure: () => void;
  onToken: (token: string, remember: boolean) => void;
  /** Null on the Models page, where loading another model is already in reach. */
  onLoadAnother: (() => void) | null;
  /** The page needs the engine and shows old data: how old, in seconds; null when it does not apply. */
  stale: number | null;
}) {
  useLocale();
  const status = engine.status;
  const loadError =
    engine.phase === "online" && status?.load_error ? status.load_error : null;
  const watches =
    engine.phase === "online" ? (status?.deployment_alerts ?? []) : [];
  const { isDismissed, dismiss } = useDismissed([
    ...(loadError ? [`load:${loadError}`] : []),
    ...watches.map((m) => `watch:${m}`),
    ...(engine.newConsoleBuild ? ["build:new"] : []),
    ...(engine.staleConsoleBuild ? ["build:stale"] : []),
  ]);
  // A cold page load is "connecting" for a moment: the notice shows only once that has lasted, so it never flashes.
  const connecting = engine.phase === "connecting";
  const [connectingLong, setConnectingLong] = useState(false);
  useEffect(() => {
    if (!connecting) return setConnectingLong(false);
    const id = setTimeout(() => setConnectingLong(true), CONNECTING_MS);
    return () => clearTimeout(id);
  }, [connecting]);
  const now = useNow(engine.phase === "offline");
  // App re-renders on every poll and hands a new callback each time: the timer must not restart with it
  const gone = useRef(onDismissNotice);
  gone.current = onDismissNotice;
  useEffect(() => {
    if (!notice || notice.error) return;
    const id = setTimeout(() => gone.current(), NOTICE_MS);
    return () => clearTimeout(id);
  }, [notice]);

  // most urgent first
  const items: Notice[] = [];
  if (
    showConnection &&
    engine.phase !== "online" &&
    (!connecting || connectingLong)
  )
    items.push(
      connectionNotice(
        engine,
        now,
        // the age of the data the page still shows belongs to the offline state, not to a notice of its own
        stale,
        onConfigure,
        onToken,
      ),
    );
  const said: Notice | null = notice && {
    id: "notice",
    tone: notice.error ? "error" : "neutral",
    title: notice.text,
    detail: <span data-notice="notice" />,
    onDismiss: onDismissNotice,
  };
  if (said && notice?.error) items.push(said);
  if (loadError && !isDismissed(`load:${loadError}`))
    items.push({
      id: "load",
      tone: "warning",
      title: t("shell.loadError.title"),
      detail: detail(
        "load-error",
        loadFailure(loadError).replace(/[。.]$/, ""),
        loadError,
      ),
      action: onLoadAnother && act(t("shell.loadError.action"), onLoadAnother),
      onDismiss: () => dismiss(`load:${loadError}`),
    });
  for (const message of watches) {
    if (isDismissed(`watch:${message}`)) continue;
    const w = describeWatch(message);
    items.push({
      id: `watch:${message}`,
      tone: "warning",
      title: w.title,
      detail: detail("watch-alert", undefined, w.why || undefined),
      action:
        w.href &&
        act(w.action, () => {
          location.hash = w.href!.slice(1);
        }),
      onDismiss: () => dismiss(`watch:${message}`),
    });
  }
  const build = engine.newConsoleBuild
    ? "new"
    : engine.staleConsoleBuild
      ? "stale"
      : null;
  // (the dev server is always newer than the build behind the proxy)
  if (build && !import.meta.env.DEV && !isDismissed(`build:${build}`))
    items.push({
      id: "build",
      title: t(build === "new" ? "shell.newVersion" : "shell.staleBuild"),
      detail: <span data-notice="console-build" />,
      action:
        build === "new"
          ? act(t("shell.reload"), () => location.reload())
          : null,
      onDismiss: () => dismiss(`build:${build}`),
    });
  if (said && !notice?.error) items.push(said);
  if (busyText)
    items.push({
      id: "busy",
      title: `${busyText}…`,
      detail: detail(
        "busy",
        t("shell.busy.short"),
        t("shell.busy.waiting", { action: busyText }),
      ),
      action: <Spinner size="xs" />,
    });
  return (
    // in the column under the page: above the status islands on an engine page, and the safe area on a phone
    <div className="shrink-0 px-3 pt-2 pb-[calc(var(--island-clear)+max(0.75rem,env(safe-area-inset-bottom)))] [&:has(>[data-yunui=notice-stack].hidden)]:hidden">
      <NoticeStack
        // the stack puts the last given on top among equals
        notices={items.reverse()}
        labels={{
          region: t("shell.alert.region"),
          dismiss: t("shell.busy.dismiss"),
          more: (n) => t("shell.alert.more", { n }),
          less: t("shell.alert.less"),
        }}
      />
    </div>
  );
}
