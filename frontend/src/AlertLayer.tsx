import { useEffect, useRef, useState, type ReactNode } from "react";
import { t, tr, useLocale } from "./i18n/index.ts";
import { age } from "./i18n/format.ts";
import { loadFailure } from "./load-failure.ts";
import { isCalm } from "./outage-view";
import { Pressable } from "@yuhuanowo/yunui";
import { StatusPill } from "@yuhuanowo/yunui/patterns";
import { AlertCapsule, ConnectionCapsule } from "./AlertCapsule.tsx";
import { ISLAND_CAPSULE, useMinWidth, type Engine } from "./ui.tsx";

/**
 * Every alert the shell shows is a capsule (AlertCapsule: the status band's own YunUI StatusPill) in one right-aligned stack anchored on the
 * island row: the most urgent sits on the row itself, the others stack upward, two at most and then a "+N" capsule. On a phone the same stack
 * floats above the bottom island. It floats over the page instead of pushing it and lets the page scroll and click around it. What is here is
 * a state the person can act on (the engine is away, a model failed, the host is degrading) or an operation in flight; one-off events go to the
 * bell and, when they need attention, a toast.
 */
export interface AlertNotice {
  error: boolean;
  text: string;
}

/** The two engine-side watches the console process raises (python/yunshu_console/poller.py), by their exact text. */
const MAX_SHOWN = 2;
/** How long a success notice stays. */
/** Gap above the bottom edge off the island row: the safe area on a phone (which has no bottom island), a little air above the island on a tablet. */
const EDGE = "max(0.75rem, env(safe-area-inset-bottom))";
const NOTICE_MS = 6000;
/** How long the engine must stay unanswered on first load before the connecting capsule shows. */
const CONNECTING_MS = 3000;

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

export function AlertLayer({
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
  /** False on pages that never need the engine (the docs): a banner about it would only cover them. */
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
  // The alerts, most urgent first: the first sits on the island row, the rest stack upward; more than two fold behind a "+N" capsule.
  // A cold page load is "connecting" for a moment: the capsule shows only once that has lasted, so it never flashes.
  const connecting = engine.phase === "connecting";
  const [connectingLong, setConnectingLong] = useState(false);
  useEffect(() => {
    if (!connecting) return setConnectingLong(false);
    const id = setTimeout(() => setConnectingLong(true), CONNECTING_MS);
    return () => clearTimeout(id);
  }, [connecting]);
  const items: ReactNode[] = [];
  const calmOutage = engine.phase !== "online" && isCalm(engine.outage.kind);
  if (
    showConnection &&
    engine.phase !== "online" &&
    (engine.phase !== "connecting" || connectingLong)
  )
    items.push(
      <ConnectionCapsule
        key="connection"
        engine={engine}
        configure={onConfigure}
        onToken={onToken}
        note={
          calmOutage && stale != null
            ? t("shell.stale.short", { age: age(stale) })
            : undefined
        }
        // the age of the data the page still shows belongs to the offline state, not to a capsule of its own
        stale={!calmOutage ? stale : null}
      />,
    );
  if (notice?.error)
    items.push(
      <NoticeCapsule
        key="notice"
        notice={notice}
        onDismiss={onDismissNotice}
      />,
    );
  if (loadError && !isDismissed(`load:${loadError}`))
    items.push(
      <AlertCapsule
        key="load"
        testid="load-error"
        role="alert"
        tone="warning"
        title={t("shell.loadError.title")}
        phrase={loadFailure(loadError).replace(/[。.]$/, "")}
        tip={loadError}
        actions={
          onLoadAnother
            ? [
                {
                  key: "another",
                  label: t("shell.loadError.action"),
                  onClick: onLoadAnother,
                },
              ]
            : []
        }
        onDismiss={() => dismiss(`load:${loadError}`)}
        dismissLabel={t("shell.busy.dismiss")}
      />,
    );
  for (const message of watches) {
    if (isDismissed(`watch:${message}`)) continue;
    const w = describeWatch(message);
    items.push(
      <AlertCapsule
        key={message}
        testid="watch-alert"
        role="alert"
        tone="warning"
        title={w.title}
        tip={w.why || undefined}
        actions={
          w.href
            ? [
                {
                  key: "go",
                  label: w.action,
                  onClick: () => {
                    location.hash = w.href!.slice(1);
                  },
                },
              ]
            : []
        }
        onDismiss={() => dismiss(`watch:${message}`)}
        dismissLabel={t("shell.busy.dismiss")}
      />,
    );
  }
  const build = engine.newConsoleBuild
    ? "new"
    : engine.staleConsoleBuild
      ? "stale"
      : null;
  // (the dev server is always newer than the build behind the proxy)
  if (build && !import.meta.env.DEV && !isDismissed(`build:${build}`))
    items.push(
      <AlertCapsule
        key="build"
        testid="console-build"
        tone="neutral"
        title={t(build === "new" ? "shell.newVersion" : "shell.staleBuild")}
        actions={
          build === "new"
            ? [
                {
                  key: "reload",
                  label: t("shell.reload"),
                  onClick: () => location.reload(),
                },
              ]
            : []
        }
        onDismiss={() => dismiss(`build:${build}`)}
        dismissLabel={t("shell.busy.dismiss")}
      />,
    );
  if (notice && !notice.error)
    items.push(
      <NoticeCapsule
        key="notice"
        notice={notice}
        onDismiss={onDismissNotice}
      />,
    );
  if (busyText)
    items.push(
      <AlertCapsule
        key="busy"
        busy
        title={`${busyText}…`}
        phrase={t("shell.busy.short")}
        tip={t("shell.busy.waiting", { action: busyText })}
      />,
    );
  const [all, setAll] = useState(false);
  const wide = useMinWidth(640);
  // The page ends above this layer (--alert-reserve on the shell column), so no card is ever hidden behind it.
  const layer = useRef<HTMLDivElement>(null);
  // The most urgent capsule sits on the island row when it fits beside the band's capsules; on a narrower column the whole stack floats above the row.
  const [fits, setFits] = useState(true);
  const onRow = wide && fits;
  useEffect(() => {
    const el = layer.current;
    const column = el?.parentElement;
    if (!el || !column || typeof ResizeObserver === "undefined") return;
    const measure = () => {
      const first = el.firstElementChild as HTMLElement | null;
      const pills = column.querySelectorAll<HTMLElement>(
        '[data-testid="status-band"] li',
      );
      if (!first || pills.length === 0) return setFits(true);
      const left = column.getBoundingClientRect().left;
      const bandRight =
        Math.max(...[...pills].map((p) => p.getBoundingClientRect().right)) -
        left;
      const pad = parseFloat(getComputedStyle(el).paddingRight) || 0;
      setFits(bandRight + 8 + first.offsetWidth + pad <= column.clientWidth);
    };
    // setFits changes this observed layer's width (on the row vs full column).
    // Let the current delivery finish before changing its layout.
    let frame = 0;
    const observer = new ResizeObserver(() => {
      cancelAnimationFrame(frame);
      frame = requestAnimationFrame(measure);
    });
    observer.observe(el);
    observer.observe(column);
    const band = column.querySelector('[data-testid="status-band"]');
    if (band) observer.observe(band);
    measure();
    return () => {
      observer.disconnect();
      cancelAnimationFrame(frame);
    };
  }, [wide, items.length]);
  useEffect(() => {
    const el = layer.current;
    const column = el?.parentElement;
    if (!el || !column || typeof ResizeObserver === "undefined") return;
    // While alerts are shown the scroll area ends above them (--alert-reserve), so they never sit over page content.
    // When the first capsule is on the island row, which the page already clears, only the stack above it reserves room.
    const measure = () => {
      const h = el.offsetHeight;
      const reserve =
        h <= 0
          ? "0px"
          : onRow
            ? `max(0px, calc(${h}px - var(--island-clear)))`
            : `calc(${h}px + var(--island-clear) + ${EDGE})`;
      if (column.style.getPropertyValue("--alert-reserve") !== reserve)
        column.style.setProperty("--alert-reserve", reserve);
    };
    // This property resizes the shell's scroll area, also watched by the
    // page and its controls. Write it outside ResizeObserver delivery.
    let frame = 0;
    const observer = new ResizeObserver(() => {
      cancelAnimationFrame(frame);
      frame = requestAnimationFrame(measure);
    });
    observer.observe(el);
    measure();
    return () => {
      observer.disconnect();
      cancelAnimationFrame(frame);
      column.style.removeProperty("--alert-reserve");
    };
  }, [onRow]);
  const shown = all ? items : items.slice(0, MAX_SHOWN);
  const hidden = items.length - shown.length;
  return (
    <div
      ref={layer}
      data-testid="alert-layer"
      className={`pointer-events-none absolute z-40 flex max-w-full flex-col-reverse items-end gap-2 px-4 lg:px-6 [&>*]:pointer-events-auto ${onRow ? "bottom-0 right-0 pb-3 lg:bottom-2 lg:right-2" : "inset-x-0"}`}
      style={
        onRow ? undefined : { bottom: `calc(var(--island-clear) + ${EDGE})` }
      }
    >
      {shown}
      {hidden > 0 && (
        <StatusPill
          asChild
          dot={false}
          label={
            <span className="font-medium text-foreground">
              {t("shell.alert.more", { n: hidden })}
            </span>
          }
          className={ISLAND_CAPSULE}
        >
          {/* unstyled: the pill is the look, and a Button's border and padding made the chip taller than a capsule */}
          <Pressable data-testid="alerts-more" onClick={() => setAll(true)} />
        </StatusPill>
      )}
    </div>
  );
}

/** The result of what the person just did: an error stays until dismissed, a success fades after a few seconds. */
function NoticeCapsule({
  notice,
  onDismiss,
}: {
  notice: AlertNotice;
  onDismiss: () => void;
}) {
  // App re-renders on every poll and hands a new callback each time: the timer must not restart with it
  const dismiss = useRef(onDismiss);
  dismiss.current = onDismiss;
  useEffect(() => {
    if (notice.error) return;
    const id = setTimeout(() => dismiss.current(), NOTICE_MS);
    return () => clearTimeout(id);
  }, [notice]);
  return (
    <AlertCapsule
      testid="notice"
      role={notice.error ? "alert" : "status"}
      tone={notice.error ? "danger" : "neutral"}
      title={notice.text}
      tip={notice.text}
      onDismiss={onDismiss}
      dismissLabel={t("shell.busy.dismiss")}
    />
  );
}
