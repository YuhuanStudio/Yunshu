import { rowLabels } from "./copy-labels.ts";
import { DetailList, DetailRow, GroupLabel } from "@yuhuanowo/yunui/patterns";
import { useEffect, useState } from "react";
import { Card } from "@yuhuanowo/yunui";
import type { Connection } from "./api";
import { bytesText } from "./byte-format";
import {
  parseLifecycle,
  requestHitRate,
  type LifecycleModel,
  type Stage,
} from "./cache-lifecycle";
import { t, tr, useLocale } from "./i18n/index.ts";
import { number, percent } from "./i18n/format";
import { requestServerJson } from "./management-api";
import { modelLabel } from "./ui";

const STAGES: Stage[] = ["admission", "movement", "removal", "hits"];
const POLL_MS = 8000;

function useLifecycle(connection: Connection, enabled: boolean) {
  const [data, setData] = useState<LifecycleModel[] | null | "unavailable">(
    null,
  );
  useEffect(() => {
    if (!enabled) return;
    let stop = false;
    let timer: ReturnType<typeof setTimeout> | undefined;
    const c = new AbortController();
    const tick = async () => {
      try {
        const raw = await requestServerJson(connection, "/debug/kv-cache", {
          signal: c.signal,
        });
        if (!stop) setData(parseLifecycle(raw));
      } catch {
        if (!stop) setData((d) => (d === null ? "unavailable" : d));
      }
      if (!stop) timer = setTimeout(() => void tick(), POLL_MS);
    };
    void tick();
    return () => {
      stop = true;
      c.abort();
      if (timer) clearTimeout(timer);
    };
  }, [connection.baseUrl, connection.token, enabled]);
  return data;
}

/**
 * How the prefix cache has behaved since the engine started: counters grouped by what happened
 * (admitted, moved, removed, hit). Hit requests and cached tokens are separate lines, and the
 * warm tier's uncompressed size is marked as an estimate.
 */
export function CacheLifecyclePanel({
  connection,
  enabled,
}: {
  connection: Connection;
  enabled: boolean;
}) {
  useLocale();
  const data = useLifecycle(connection, enabled);
  if (!enabled || data === null) return null;
  if (data === "unavailable" || data.length === 0)
    return (
      <p
        className="text-xs text-muted-foreground"
        data-testid="cache-lifecycle-unavailable"
      >
        {t("cache.life.unavailable")}
      </p>
    );
  return (
    <div
      className="space-y-2 [&>:first-child]:mb-0"
      data-testid="cache-lifecycle"
    >
      <GroupLabel
        as="h2"
        title={t("cache.life.title")}
        description={t("cache.life.desc")}
      />
      {data.map((m) => {
        const rate = requestHitRate(m);
        const bytes = [
          m.bytes.ram != null &&
            t("cache.life.bytes.ram", { size: bytesText(m.bytes.ram) }),
          m.bytes.warm != null &&
            t("cache.life.bytes.warm", { size: bytesText(m.bytes.warm) }) +
              (m.bytes.warmRatio != null && m.bytes.warmRatio > 1
                ? " " +
                  t("cache.life.bytes.warmRaw", {
                    size: bytesText(m.bytes.warm * m.bytes.warmRatio),
                  })
                : ""),
          m.bytes.ssd != null &&
            t("cache.life.bytes.ssd", { size: bytesText(m.bytes.ssd) }),
          m.bytes.anchors != null &&
            (m.bytes.anchorBudget
              ? t("cache.life.bytes.anchorsOf", {
                  size: bytesText(m.bytes.anchors),
                  budget: bytesText(m.bytes.anchorBudget),
                })
              : t("cache.life.bytes.anchors", {
                  size: bytesText(m.bytes.anchors),
                })),
          m.entries != null &&
            t("cache.life.entries", { n: number(m.entries, 0) }),
        ].filter(Boolean);
        return (
          <Card key={m.model} className="min-w-0" data-model={m.model}>
            <div className="space-y-3 p-4">
              <div className="min-w-0">
                <h3 className="truncate text-sm font-semibold" title={m.model}>
                  {t("cache.life.model", { model: modelLabel(m.model) })}
                </h3>
                {bytes.length > 0 && (
                  <p className="mt-1 text-xs text-muted-foreground">
                    {bytes.join(" · ")}
                  </p>
                )}
              </div>
              {m.counters.length === 0 ? (
                <p className="text-xs text-muted-foreground">
                  {t("cache.life.empty")}
                </p>
              ) : (
                <div className="grid gap-4 sm:grid-cols-2 @min-[60rem]/page:grid-cols-4">
                  {STAGES.map((stage) => {
                    const rows = m.counters.filter((c) => c.stage === stage);
                    if (rows.length === 0) return null;
                    return (
                      <section
                        key={stage}
                        data-stage={stage}
                        className="min-w-0"
                      >
                        <h4 className="text-xs font-semibold text-muted-foreground">
                          {/* i18n-keys: cache.life.stage. */}
                          {tr(`cache.life.stage.${stage}`)}
                        </h4>
                        <DetailList
                          className="mt-1"
                          ariaLabel={tr(`cache.life.stage.${stage}`)}
                        >
                          {rows.map((c) => (
                            <DetailRow
                              key={c.id}
                              // i18n-keys: cache.life.counter.
                              label={tr(`cache.life.counter.${c.id}`)}
                              value={
                                <span data-counter={c.id}>
                                  {number(c.value, 0)}
                                </span>
                              }
                              labels={rowLabels()}
                            />
                          ))}
                          {stage === "hits" && rate != null && (
                            <div className="text-xs text-muted-foreground">
                              {t("cache.life.hitRate", {
                                pct: percent(rate, 1),
                              })}
                            </div>
                          )}
                        </DetailList>
                      </section>
                    );
                  })}
                </div>
              )}
            </div>
          </Card>
        );
      })}
    </div>
  );
}
