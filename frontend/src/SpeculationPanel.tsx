import { useEffect, useMemo, useState } from "react";
import { Table, Tbody, Td, Th, Thead, Tr } from "@yuhuanowo/yunui";
import { ChartCard } from "./AnalyticsPanels";
import { t, useLocale } from "./i18n/index.ts";
import type { Row } from "./RequestTrace";
import {
  parseSpecCounters,
  summarizeSpeculation,
  type EngineSpecCounters,
} from "./speculation";
import { requestServerJson } from "./management-api";
import type { Connection } from "./api";
import { number } from "./ui";
import { DepthBars } from "./SpeculationDetail";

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
    const c = new AbortController();
    requestServerJson(connection, "/debug/spec-decode", { signal: c.signal })
      .then((raw) => !c.signal.aborted && setCounters(parseSpecCounters(raw)))
      .catch(() => !c.signal.aborted && setCounters([]));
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
        <p className="text-sm text-muted-foreground">
          {t("requests.spec.none")}
        </p>
      ) : (
        <Table scrollLabel={t("requests.spec.title")}>
          <Thead>
            <Tr>
              <Th>{t("requests.spec.col.mode")}</Th>
              <Th>{t("requests.spec.col.requests")}</Th>
              <Th title={t("requests.spec.acceptHelp")}>
                {t("requests.spec.col.accept")}
              </Th>
              <Th>{t("requests.spec.col.tokens")}</Th>
              <Th>{t("requests.spec.col.rounds")}</Th>
            </Tr>
          </Thead>
          <Tbody>
            {s.modes.map((m) => (
              <Tr key={m.mode} data-mode={m.mode}>
                <Td className="font-mono text-xs">{m.mode}</Td>
                <Td className="tabular-nums">{number(m.requests, 0)}</Td>
                <Td
                  className="whitespace-nowrap tabular-nums"
                  title={t("requests.spec.acceptHelp")}
                >
                  {m.acceptance == null
                    ? "—"
                    : `${number(m.acceptance * 100, 1)}%`}
                </Td>
                <Td className="whitespace-nowrap tabular-nums">
                  {m.counted === 0
                    ? "—"
                    : `${number(m.accepted, 0)} / ${number(m.drafted, 0)}`}
                </Td>
                <Td
                  className="whitespace-nowrap tabular-nums"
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
                </Td>
              </Tr>
            ))}
          </Tbody>
        </Table>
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
            <h3 className="text-sm font-semibold">
              {t("requests.spec.counters.title")}
            </h3>
            <p className="mt-1 text-xs text-muted-foreground">
              {t("requests.spec.counters.desc")}
            </p>
            <Table
              scrollLabel={t("requests.spec.counters.title")}
              className="mt-2"
            >
              <Thead>
                <Tr>
                  <Th>{t("requests.spec.counters.model")}</Th>
                  <Th>{t("requests.spec.counters.cycles")}</Th>
                  <Th>{t("requests.spec.counters.accepts")}</Th>
                  <Th>{t("requests.spec.counters.rejects")}</Th>
                  <Th>{t("requests.spec.counters.adaptive")}</Th>
                </Tr>
              </Thead>
              <Tbody>
                {counters.map((c) => (
                  <Tr key={c.model}>
                    <Td className="max-w-40 truncate text-sm" title={c.model}>
                      {c.model.split("/").filter(Boolean).at(-1) ?? "—"}
                    </Td>
                    <Td className="tabular-nums">
                      {c.mtp ? number(c.mtp.cycles, 0) : "—"}
                    </Td>
                    <Td className="tabular-nums">
                      {c.mtp ? number(c.mtp.accepts, 0) : "—"}
                    </Td>
                    <Td className="tabular-nums">
                      {c.mtp ? number(c.mtp.rejects, 0) : "—"}
                    </Td>
                    <Td className="whitespace-nowrap tabular-nums">
                      {c.adaptive
                        ? t("requests.spec.counters.adaptiveValue", {
                            accepted: number(c.adaptive.accepted, 0),
                            drafted: number(c.adaptive.drafted, 0),
                            k:
                              c.adaptive.currentK == null
                                ? "—"
                                : number(c.adaptive.currentK, 0),
                          })
                        : "—"}
                    </Td>
                  </Tr>
                ))}
              </Tbody>
            </Table>
          </>
        ) : counters ? (
          <p className="text-xs text-muted-foreground">
            {t("requests.spec.counters.unavailable")}
          </p>
        ) : null}
      </div>
    </ChartCard>
  );
}
