import { useState } from "react";
import {
  Card,
  EmptyState,
  StatusIndicator,
  Table,
  Tbody,
  Td,
  Th,
  Thead,
  Tr,
} from "@yuhuanowo/yunui";
import {
  DashboardPage,
  PageHeader,
  StatCard,
  StatGrid,
} from "@yuhuanowo/yunui/patterns";
import { ClipboardCheck, Layers, ListChecks, Timer } from "lucide-react";
import type { Connection } from "./api";
import {
  GREEN,
  greenShare,
  isGreen,
  trendDelta,
  worstStatus,
  type QaRun,
} from "./admin-qa-api";
import { useQaCells, useQaCoverage, useQaRuns, useQaTrends } from "./admin-hooks";
import { dateTime, number, percent } from "./i18n/format";
import { has, t, tr } from "./i18n/index.ts";
import { SectionCard, UnavailableNotice } from "./ui";

const tone = (status: string | null) =>
  status == null
    ? "away"
    : isGreen(status)
      ? "online"
      : status === "FAIL" || status === "INFRA"
        ? "offline"
        : "away";

/** A verdict word in the user's language; an unknown one is shown as the server wrote it. */
const statusText = (status: string | null) =>
  status == null
    ? t("qa.running")
    : // i18n-keys: qa.status.
      has(`qa.status.${status}`)
      ? tr(`qa.status.${status}`)
      : status;

function Verdict({ status }: { status: string | null }) {
  return (
    <StatusIndicator status={tone(status)}>
      <span className="text-sm">{statusText(status)}</span>
    </StatusIndicator>
  );
}

function cellCounts(run: QaRun) {
  const total = Object.values(run.cells).reduce((a, b) => a + b, 0);
  const green = GREEN.reduce((a, s) => a + (run.cells[s] ?? 0), 0);
  return t("qa.runs.cells", {
    green: number(green, 0),
    total: number(total, 0),
  });
}

export default function Qa({ connection }: { connection: Connection }) {
  const runs = useQaRuns(connection, true);
  const coverage = useQaCoverage(connection, true);
  const trends = useQaTrends(connection, true);
  const [picked, setPicked] = useState("");
  const list = runs.data ?? [];
  const selected = picked || list[0]?.id || "";
  const cells = useQaCells(connection, selected, list.length > 0);
  const header = (
    <PageHeader title={t("qa.title")} description={t("qa.description")} />
  );
  if (runs.unsupported)
    return (
      <DashboardPage data-testid="qa">
        {header}
        <UnavailableNotice
          data-testid="qa-unsupported"
          title={t("qa.unsupportedTitle")}
          description={t("qa.unsupportedDescription")}
        />
      </DashboardPage>
    );
  if (!runs.data)
    return (
      <DashboardPage data-testid="qa">
        {header}
        <Card className="p-2">
          <EmptyState
            size="inline"
            icon={<ClipboardCheck size={22} />}
            title={runs.error ? t("qa.error") : t("qa.loading")}
            description={runs.error || undefined}
          />
        </Card>
      </DashboardPage>
    );
  const latest = list[0];
  const totals = coverage.data?.totals ?? {};
  const failing = (cells.data ?? []).filter((c) => !isGreen(c.status));
  return (
    <DashboardPage data-testid="qa">
      {header}
      {latest && (
        <StatGrid>
          <StatCard
            icon={ClipboardCheck}
            label={t("qa.stat.latest")}
            value={statusText(latest.verdict)}
            subtext={latest.tier ?? undefined}
          />
          <StatCard
            icon={Layers}
            label={t("qa.stat.runs")}
            value={number(list.length, 0)}
          />
          <StatCard
            icon={ListChecks}
            label={t("qa.stat.coverage")}
            value={coverage.data ? percent(greenShare(totals), 1) : "—"}
            subtext={
              coverage.data
                ? t("qa.stat.items", { count: number(coverage.data.items, 0) })
                : undefined
            }
          />
          <StatCard
            icon={Timer}
            label={t("qa.stat.wall")}
            value={
              latest.wallS == null
                ? "—"
                : t("qa.seconds", { n: number(latest.wallS, 1) })
            }
          />
        </StatGrid>
      )}
      <SectionCard
        icon={ClipboardCheck}
        title={t("qa.runs.title")}
        description={t("qa.runs.description")}
      >
        {list.length === 0 ? (
          <p className="text-sm text-muted-foreground" data-testid="qa-no-runs">
            {t("qa.runs.none")}
          </p>
        ) : (
          <Table scrollLabel={t("qa.runs.title")} className="min-w-[640px]">
            <Thead>
              <Tr>
                <Th>{t("qa.runs.run")}</Th>
                <Th>{t("qa.runs.tier")}</Th>
                <Th>{t("qa.runs.device")}</Th>
                <Th>{t("qa.runs.verdict")}</Th>
                <Th className="text-right">{t("qa.runs.cellsHead")}</Th>
                <Th className="text-right">{t("qa.runs.started")}</Th>
              </Tr>
            </Thead>
            <Tbody>
              {list.map((r) => (
                <Tr
                  key={r.id}
                  data-testid="qa-run"
                  data-selected={r.id === selected ? "true" : undefined}
                  className="cursor-pointer"
                  onClick={() => setPicked(r.id)}
                >
                  <Td className="font-mono text-xs">
                    {r.commit ? r.commit.slice(0, 8) : r.id}
                  </Td>
                  <Td>{r.tier ?? "—"}</Td>
                  <Td>{r.device ?? "—"}</Td>
                  <Td>
                    <Verdict status={r.verdict} />
                  </Td>
                  <Td className="text-right tabular-nums">{cellCounts(r)}</Td>
                  <Td className="text-right tabular-nums text-muted-foreground">
                    {r.startedAt == null ? "—" : dateTime(r.startedAt)}
                  </Td>
                </Tr>
              ))}
            </Tbody>
          </Table>
        )}
      </SectionCard>
      {selected && (
        <SectionCard
          icon={ListChecks}
          title={t("qa.cells.title", { run: selected })}
          description={t("qa.cells.description")}
        >
          {cells.data == null ? (
            <p className="text-sm text-muted-foreground">{t("qa.loading")}</p>
          ) : failing.length === 0 ? (
            <p className="text-sm text-muted-foreground" data-testid="qa-green">
              {t("qa.cells.allGreen", { count: number(cells.data.length, 0) })}
            </p>
          ) : (
            <ul className="space-y-2" data-testid="qa-failing">
              {failing.map((c) => (
                <li key={`${c.model}:${c.id}`} className="text-sm">
                  <Verdict status={c.status} />
                  <span className="ml-2 font-mono text-xs">{c.id}</span>
                  {c.model && (
                    <span className="ml-2 text-xs text-muted-foreground">
                      {c.model}
                    </span>
                  )}
                  {c.reasons.map((r) => (
                    <p
                      key={r}
                      className="ml-6 break-words text-xs text-muted-foreground"
                    >
                      {r}
                    </p>
                  ))}
                </li>
              ))}
            </ul>
          )}
        </SectionCard>
      )}
      {trends.data && trends.data.length > 0 && (
        <SectionCard
          icon={Timer}
          title={t("qa.trends.title")}
          description={t("qa.trends.description")}
        >
          <Table scrollLabel={t("qa.trends.title")} className="min-w-[560px]">
            <Thead>
              <Tr>
                <Th>{t("qa.trends.metric")}</Th>
                <Th>{t("qa.trends.model")}</Th>
                <Th className="text-right">{t("qa.trends.latest")}</Th>
                <Th className="text-right">{t("qa.trends.change")}</Th>
                <Th className="text-right">{t("qa.trends.runs")}</Th>
              </Tr>
            </Thead>
            <Tbody>
              {trends.data.slice(0, 40).map((s) => {
                const d = trendDelta(s.values);
                return (
                  <Tr key={`${s.model}:${s.cell}:${s.metric}`} data-testid="qa-trend">
                    <Td className="font-mono text-xs">
                      {s.cell} / {s.metric}
                    </Td>
                    <Td className="text-xs text-muted-foreground">{s.model || "—"}</Td>
                    <Td className="text-right tabular-nums">
                      {number(s.values[s.values.length - 1], 3)} {s.unit}
                    </Td>
                    <Td className="text-right tabular-nums text-muted-foreground">
                      {d == null ? "—" : percent(d, 1)}
                    </Td>
                    <Td className="text-right tabular-nums">{number(s.values.length, 0)}</Td>
                  </Tr>
                );
              })}
            </Tbody>
          </Table>
        </SectionCard>
      )}
      {coverage.data && Object.keys(coverage.data.byKind).length > 0 && (
        <SectionCard
          icon={Layers}
          title={t("qa.coverage.title")}
          description={t("qa.coverage.description", {
            runs: number(coverage.data.runs, 0),
          })}
        >
          <Table scrollLabel={t("qa.coverage.title")} className="min-w-[480px]">
            <Thead>
              <Tr>
                <Th>{t("qa.coverage.kind")}</Th>
                <Th className="text-right">{t("qa.coverage.items")}</Th>
                <Th className="text-right">{t("qa.coverage.green")}</Th>
                <Th>{t("qa.coverage.worst")}</Th>
              </Tr>
            </Thead>
            <Tbody>
              {Object.entries(coverage.data.byKind)
                .sort(([a], [b]) => a.localeCompare(b))
                .map(([kind, row]) => (
                  <Tr key={kind} data-testid="qa-coverage-kind">
                    <Td className="font-mono text-xs">{kind}</Td>
                    <Td className="text-right tabular-nums">
                      {number(
                        Object.values(row).reduce((a, b) => a + b, 0),
                        0,
                      )}
                    </Td>
                    <Td className="text-right tabular-nums">
                      {percent(greenShare(row), 0)}
                    </Td>
                    <Td>
                      <Verdict status={worstStatus(row)} />
                    </Td>
                  </Tr>
                ))}
            </Tbody>
          </Table>
        </SectionCard>
      )}
    </DashboardPage>
  );
}
