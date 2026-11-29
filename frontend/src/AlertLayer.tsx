import { useEffect, useRef, useState, type ReactNode } from "react";
import { Button, Spinner } from "@yuhuanowo/yunui";
import { Banner } from "@yuhuanowo/yunui/patterns";
import { t, tr, useLocale } from "./i18n/index.ts";
import { age, elapsed } from "./i18n/format.ts";
import { isCalm } from "./outage-view";
import {
  ConnectionState,
  OfflineLine,
  useMinWidth,
  type Engine,
} from "./ui.tsx";

/**
 * Every alert the shell shows, as one layer at the bottom right, above the status capsules: it floats over the page instead of pushing it, and
 * lets the page scroll and click around it. Each alert is YunUI's own Banner as its site renders it, on a solid page-colour plate so the content
 * scrolling under it does not show through its tint. It sits at the bottom so a persistent state never covers the controls at the top of a page. What is here is a state the person
 * can act on (the engine is away, a model failed, the host is degrading) or an operation in flight;
 * one-off events go to the bell and, when they need attention, a toast.
 */
export interface AlertNotice {
  error: boolean;
  text: string;
}

/** The two engine-side watches the console process raises (python/yunshu_console/poller.py), by their exact text. */
const MAX_SHOWN = 2;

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

/** The plate under one alert: the Banner's tint is translucent, so a floating alert needs its own opaque base. */
function Plate({ children }: { children: ReactNode }) {
  return <div className="rounded-[20px] bg-(--bg-window)">{children}</div>;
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
  ]);
  // The actionable alerts, most urgent first; more than two fold behind a chip so a phone is never covered.
  const items: ReactNode[] = [];
  if (loadError && !isDismissed(`load:${loadError}`))
    items.push(
      <div
        key="load"
        data-testid="load-error"
        role="alert"
        className="rounded-[20px] bg-(--bg-window)"
      >
        <Banner
          tone="warning"
          title={t("shell.loadError.title")}
          description={loadError}
          dismissible
          dismissLabel={t("shell.busy.dismiss")}
          onDismiss={() => dismiss(`load:${loadError}`)}
          actions={
            onLoadAnother ? (
              <Button size="sm" variant="secondary" onClick={onLoadAnother}>
                {t("shell.loadError.action")}
              </Button>
            ) : undefined
          }
        />
      </div>,
    );
  for (const message of watches) {
    if (isDismissed(`watch:${message}`)) continue;
    const w = describeWatch(message);
    items.push(
      <div
        key={message}
        role="alert"
        data-testid="watch-alert"
        className="rounded-[20px] bg-(--bg-window)"
      >
        <Banner
          tone="warning"
          title={w.title}
          description={w.why || undefined}
          dismissible
          dismissLabel={t("shell.busy.dismiss")}
          onDismiss={() => dismiss(`watch:${message}`)}
          actions={
            w.href ? (
              <Button
                size="sm"
                variant="secondary"
                onClick={() => {
                  location.hash = w.href!.slice(1);
                }}
              >
                {w.action}
              </Button>
            ) : undefined
          }
        />
      </div>,
    );
  }
  const [all, setAll] = useState(false);
  // A routine pause or restart is one small line: the age of the data the page still shows is part of it, not a bar under it.
  const calmOutage = engine.phase !== "online" && isCalm(engine.outage.kind);
  // The page ends above this layer (--alert-reserve on the shell column), so no card is ever hidden behind it.
  const layer = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const el = layer.current;
    const column = el?.parentElement;
    if (!el || !column || typeof ResizeObserver === "undefined") return;
    // While alerts are shown the scroll area ends above them (--alert-reserve), so they never sit over page content.
    const observer = new ResizeObserver(() => {
      const h = el.offsetHeight;
      column.style.setProperty(
        "--alert-reserve",
        h > 0 ? `calc(${h}px + var(--island-clear) + 0.25rem)` : "0px",
      );
    });
    observer.observe(el);
    return () => {
      observer.disconnect();
      column.style.removeProperty("--alert-reserve");
    };
  }, []);
  const wide = useMinWidth(640);
  const calmPill = showConnection &&
    engine.phase !== "online" &&
    calmOutage && (
      <ConnectionState
        engine={engine}
        configure={onConfigure}
        note={
          stale != null
            ? t("shell.stale.short", { age: age(stale) })
            : undefined
        }
      />
    );
  const shown = all ? items : items.slice(0, MAX_SHOWN);
  const hidden = items.length - shown.length;
  return (
    <>
      {wide && calmPill && (
        // the island row's right end: the footer's padding (px-4 lg:px-6, pb-3), so its bottom and height match the capsules
        <div className="pointer-events-none absolute bottom-0 right-0 z-30 flex px-4 pb-3 lg:px-6 [&>*]:pointer-events-auto">
          {calmPill}
        </div>
      )}
      <div
        ref={layer}
        data-testid="alert-layer"
        className="pointer-events-none absolute inset-x-0 z-40 flex flex-col items-end gap-2 px-4 lg:px-6 [&>*]:pointer-events-auto [&>*]:w-full [&>*]:max-w-2xl"
        style={{ bottom: "calc(var(--island-clear) + 0.25rem)" }}
      >
        {busyText && (
          <div role="status" className="rounded-[20px] bg-(--bg-window)">
            <Banner
              tone="neutral"
              icon={<Spinner size="sm" />}
              title={t("shell.busy.waiting", { action: busyText })}
            />
          </div>
        )}
        {notice && (
          <div
            role={notice.error ? "alert" : "status"}
            className="rounded-[20px] bg-(--bg-window)"
          >
            <Banner
              tone={notice.error ? "critical" : "info"}
              title={notice.text}
              dismissible
              dismissLabel={t("shell.busy.dismiss")}
              onDismiss={onDismissNotice}
            />
          </div>
        )}
        {showConnection && (
          <>
            {engine.phase !== "online" &&
              (calmOutage ? (
                // wide: on the island row itself (below), same capsule, same baseline; phone: here, above the island
                !wide && calmPill
              ) : (
                <Plate>
                  <ConnectionState
                    engine={engine}
                    configure={onConfigure}
                    onToken={onToken}
                  />
                </Plate>
              ))}
            <OfflineLine engine={engine} />
          </>
        )}
        {stale != null && !calmOutage && (
          <p
            className="card w-fit max-w-full px-3 py-1.5 text-xs tabular-nums text-muted-foreground"
            data-testid="engine-needed"
            role="status"
          >
            {t("shell.stale.note", { age: elapsed(stale) })}
          </p>
        )}
        {shown}
        {hidden > 0 && (
          <Button
            size="sm"
            variant="secondary"
            className="card rounded-full"
            data-testid="alerts-more"
            onClick={() => setAll(true)}
          >
            {t("shell.alert.more", { n: hidden })}
          </Button>
        )}
      </div>
    </>
  );
}
