import { useEffect, useState, type ReactNode } from "react";
import { Button, Spinner } from "@yuhuanowo/yunui";
import { AlertStack, Banner } from "@yuhuanowo/yunui/patterns";
import { t, tr, useLocale } from "./i18n/index.ts";
import { elapsed } from "./i18n/format.ts";
import { ConnectionState, OfflineLine, type Engine } from "./ui.tsx";

/**
 * Every alert the shell shows, as one floating layer at the bottom right, above the status capsules: it takes no page space and lets the page scroll
 * and click around it. It sits at the bottom so a persistent state never covers the controls at the top of a page. What is here is a state the person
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
      <div key="load" data-testid="load-error" role="alert">
        <Banner
          floating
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
      <div key={message} role="alert" data-testid="watch-alert">
        <Banner
          floating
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
  const shown = all ? items : items.slice(0, MAX_SHOWN);
  const hidden = items.length - shown.length;
  return (
    <AlertStack bottom="calc(var(--island-clear) + 0.25rem)">
      {busyText && (
        <div role="status">
          <Banner
            floating
            tone="neutral"
            icon={<Spinner size="sm" />}
            title={t("shell.busy.waiting", { action: busyText })}
          />
        </div>
      )}
      {notice && (
        <div role={notice.error ? "alert" : "status"}>
          <Banner
            floating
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
          <ConnectionState
            engine={engine}
            configure={onConfigure}
            onToken={onToken}
          />
          <OfflineLine engine={engine} />
        </>
      )}
      {stale != null && (
        <p
          className="card w-fit max-w-full self-center bg-popover px-3 py-1.5 text-xs tabular-nums text-muted-foreground shadow-md"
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
          className="card rounded-full bg-popover shadow-md"
          data-testid="alerts-more"
          onClick={() => setAll(true)}
        >
          {t("shell.alert.more", { n: hidden })}
        </Button>
      )}
    </AlertStack>
  );
}
