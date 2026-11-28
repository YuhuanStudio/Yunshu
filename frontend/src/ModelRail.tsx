import { useEffect } from "react";
import { StatusIndicator } from "@yuhuanowo/yunui";
import { t } from "./i18n/index.ts";
import { ModelInline } from "./ModelName";
import { parseActivity } from "./model-activity";
import { routeHref } from "./route";
import type { Model } from "./ui";

/**
 * The sidebar's loaded models: one row per model (icon, display name), a dot that says whether it is working right
 * now, each a link to that model's page. Replaces a stack of bare ids inside a button.
 */
const COUNT_KEY = "yunshu.console.rail.count";
const lastCount = (): number => {
  try {
    const n = Number(localStorage.getItem(COUNT_KEY));
    return Number.isInteger(n) && n > 0 ? Math.min(n, 8) : 0;
  } catch {
    return 0;
  }
};

export function ModelRail({
  models,
  pending = false,
  note = null,
}: {
  models: Model[];
  /** No status yet: hold the room the last visit's rows took, so what sits below the rail does not jump. */
  pending?: boolean;
  /** The engine is away: these rows are what it last reported, so no dot claims work in progress. */
  note?: string | null;
}) {
  const shown = models.slice(0, 8);
  useEffect(() => {
    if (pending) return;
    try {
      localStorage.setItem(COUNT_KEY, String(shown.length));
    } catch {
      /* a private window keeps no count */
    }
  }, [pending, shown.length]);
  if (pending) {
    const rows = lastCount();
    if (!rows) return null;
    return (
      <div
        aria-hidden="true"
        data-testid="model-rail-reserve"
        className="mb-3 rounded-[20px] border border-border bg-(--bg-card) p-1.5"
        style={{ height: rows * 30 + 8 }}
      />
    );
  }
  if (!shown.length) return null;
  return (
    <div
      role="group"
      aria-label={t("shell.side.railAria")}
      className="mb-2 space-y-0 rounded-2xl border border-border bg-(--bg-card) p-1"
      data-testid="model-rail"
    >
      {shown.map((m) => {
        const working = !note && (parseActivity(m)?.active ?? 0) > 0;
        return (
          <a
            key={m.id}
            href={routeHref("models", undefined, m.id)}
            data-testid="side-loaded-model"
            className="flex min-w-0 items-center gap-2 rounded-lg px-2 py-1 text-[13px] font-medium outline-offset-2 hover:bg-(--bg-elevated)"
          >
            <ModelInline id={m.id} className="flex-1" />
            <StatusIndicator
              status={working ? "online" : "neutral"}
              aria-label={
                working ? t("shell.side.railWorking") : t("shell.side.railIdle")
              }
            />
          </a>
        );
      })}
      {note && (
        <p
          className="px-2 py-1 text-xs text-muted-foreground"
          data-testid="model-rail-note"
        >
          {note}
        </p>
      )}
      {models.length > shown.length && (
        <a
          href={routeHref("models")}
          className="block px-2 py-1 text-xs text-muted-foreground hover:underline"
        >
          {t("shell.side.railMore", { n: models.length - shown.length })}
        </a>
      )}
    </div>
  );
}
