import { pairText } from "./pair-text.ts";
import { useEffect, useMemo, useState } from "react";
import { StateMessage } from "@yuhuanowo/yunui";
import { DataTable } from "@yuhuanowo/yunui/patterns";
import { ChartCard } from "./AnalyticsPanels";
import { t, useLocale } from "./i18n/index.ts";
import type { Row } from "./RequestTrace";
import {
  parseSpecCounters,
  summarizeSpeculation,
  type EngineSpecCounters,
} from "./speculation";
import { requestServerJson } from "./management-api";
import { ApiError, type Connection } from "./api";
import { number } from "./ui";
import { ModelName } from "./ModelName";
import { tableLabels } from "./data-table-labels";
import { DepthBars } from "./SpeculationDetail";

/** Engines whose debug routes are off (404): asked once, not again with every finished request, which filled their log. */
const noCounters = new Set<string>();

/**
 * What speculation actually did for the engine's recent finished requests: the mode each request
 * reported, token-weighted acceptance with its drafted/accepted denominators, and rounds. Nothing
 * is inferred from configuration, and per-depth acceptance is stated as not reported.
 */
export function SpeculationPanel({
  rows,
  connection,
}: {
  rows: readonly Row[];
  connection: Connection;
}) {
  useLocale();
  const [counters, setCounters] = useState<EngineSpecCounters[] | null>(null);
  const finishedCount = rows.length;
  useEffect(() => {
    if (!finishedCount || noCounters.has(connection.baseUrl)) return;
    const c = new AbortController();
    requestServerJson(connection, "/debug/spec-decode", { signal: c.signal })
      .then((raw) => !c.signal.aborted && setCounters(parseSpecCounters(raw)))
      .catch((e) => {
        if (e instanceof ApiError && e.status === 404)
          noCounters.add(connection.baseUrl);
        if (!c.signal.aborted) setCounters([]);
      });
    return () => c.abort();
    // finishedCount: re-read the totals when a request finishes.
  }, [connection.baseUrl, connection.token, finishedCount]);
  const s = useMemo(() => summarizeSpeculation(rows), [rows]);
  if (s.total === 0) return null;
  return (
    <ChartCard
      data-testid="speculation-panel"
      title={t("requests.spec.title")}
      description={
        <span className="tabular-nums">
          {t("requests.spec.desc", {
            n: number(s.total, 0),
            engaged: number(s.engaged, 0),
          })}
        </span>
      }
    >
      {s.modes.length === 0 ? (
        <StateMessage size="line" title={t("requests.spec.none")} />
      ) : (
        <DataTable
          responsive
          label={t("requests.spec.title")}
          labels={tableLabels()}
          columnMenu={false}
          rows={s.modes}
          rowId={(m) => m.mode}
          rowProps={(m) => ({ "data-mode": m.mode })}
          columns={[
            {
              id: "mode",
              header: t("requests.spec.col.mode"),
              minWidth: 72,
              sortable: true,
              cell: (m) => (
                <span className="block truncate font-mono text-xs">
                  {m.mode}
                </span>
              ),
            },
            {
              id: "requests",
              header: t("requests.spec.col.requests"),
              align: "right",
              width: "content",
              sortable: true,
              cell: (m) => number(m.requests, 0),
            },
            {
              id: "acceptance",
              header: (
                <span title={t("requests.spec.acceptHelp")}>
                  {t("requests.spec.col.accept")}
                </span>
              ),
              label: t("requests.spec.col.accept"),
              align: "right",
              width: "content",
              sortable: true,
              cell: (m) => (
                <span title={t("requests.spec.acceptHelp")}>
                  {m.acceptance == null
                    ? "—"
                    : `${number(m.acceptance * 100, 1)}%`}
                </span>
              ),
            },
            {
              id: "drafted",
              header: t("requests.spec.col.tokens"),
              align: "right",
              width: "content",
              hideBelow: 480,
              sortable: true,
              cell: (m) =>
                m.counted === 0
                  ? "—"
                  : pairText(number(m.accepted, 0), number(m.drafted, 0)),
            },
            {
              id: "rounds",
              header: t("requests.spec.col.rounds"),
              align: "right",
              width: "content",
              sortable: true,
              cell: (m) => (
                <span
                  title={
                    m.copyRounds > 0
                      ? t("requests.spec.copy", {
                          rounds: number(m.copyRounds, 0),
                          tokens: number(m.copyTokens, 0),
                        })
                      : undefined
                  }
                >
                  {m.roundsReported === 0 ? "—" : number(m.rounds, 0)}
                </span>
              ),
            },
          ]}
        />
      )}
      <div className="mt-3 space-y-1 text-xs leading-5 text-muted-foreground">
        {s.plain > 0 && s.engaged > 0 && (
          <p>{t("requests.spec.plain", { n: number(s.plain, 0) })}</p>
        )}
        {s.unattributed > 0 && (
          <p>
            {t("requests.spec.unattributed", { n: number(s.unattributed, 0) })}
          </p>
        )}
        {s.modes.every((m) => m.depths.length === 0) && (
          <p>{t("requests.spec.depth")}</p>
        )}
      </div>
      {s.modes
        .filter((m) => m.depths.length > 0)
        .map((m) => (
          <div
            key={m.mode}
            className="mt-3 space-y-1.5"
            data-testid="spec-mode-depth"
          >
            <p className="text-xs text-muted-foreground">
              {t("requests.spec.depthMode", { mode: m.mode })}
            </p>
            <DepthBars depths={m.depths} testId="spec-mode-depth-bars" />
          </div>
        ))}
      <div className="mt-4" data-testid="spec-counters">
        {counters && counters.length > 0 ? (
          <>
            <h3 className="text-ui font-medium">
              {t("requests.spec.counters.title")}
            </h3>
            <p className="mt-1 text-xs text-muted-foreground">
              {t("requests.spec.counters.desc")}
            </p>
            <DataTable
              className="mt-2"
              responsive
              label={t("requests.spec.counters.title")}
              labels={tableLabels()}
              columnMenu={false}
              rows={counters}
              rowId={(c) => c.model}
              columns={[
                {
                  id: "model",
                  header: t("requests.spec.counters.model"),
                  minWidth: 96,
                  sortable: true,
                  sortValue: (c) => c.model,
                  cell: (c) => (
                    <div className="w-0 min-w-full" title={c.model}>
                      <ModelName id={c.model} />
                    </div>
                  ),
                },
                ...(["cycles", "accepts", "rejects"] as const).map((key) => ({
                  id: key,
                  header: t(`requests.spec.counters.${key}`),
                  align: "right" as const,
                  width: "content" as const,
                  sortable: true,
                  sortValue: (c: EngineSpecCounters) => c.mtp?.[key],
                  cell: (c: EngineSpecCounters) =>
                    c.mtp ? number(c.mtp[key], 0) : "—",
                })),
                {
                  id: "adaptive",
                  header: t("requests.spec.counters.adaptive"),
                  align: "right",
                  width: "content",
                  hideBelow: 560,
                  cell: (c) =>
                    c.adaptive
                      ? t("requests.spec.counters.adaptiveValue", {
                          accepted: number(c.adaptive.accepted, 0),
                          drafted: number(c.adaptive.drafted, 0),
                          k:
                            c.adaptive.currentK == null
                              ? "—"
                              : number(c.adaptive.currentK, 0),
                        })
                      : "—",
                },
              ]}
            />
          </>
        ) : counters ? (
          <StateMessage
            size="line"
            title={t("requests.spec.counters.unavailable")}
          />
        ) : null}
      </div>
    </ChartCard>
  );
}
