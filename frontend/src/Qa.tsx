import { useState } from "react";
import { PageHead } from "./PageHead";
import {
  Card,
  EmptyState,
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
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
  StatCard,
  StatGrid,
} from "@yuhuanowo/yunui/patterns";
import { ClipboardCheck, Layers, ListChecks, Timer } from "lucide-react";
import type { Connection } from "./api";
import {
  GREEN,
  coverageStatuses,
  greenShare,
  isGreen,
  trendDelta,
  worstStatus,
  type QaCell,
  type QaCoverageRun,
  type QaRun,
  type QaTrend,
} from "./admin-qa-api";
import {
  useQaAb,
  useQaCells,
  useQaCoverage,
  useQaCoverageTrend,
  useQaRuns,
  useQaTrend,
  useQaTrends,
} from "./admin-hooks";
import { dateTime, number, percent } from "./i18n/format";
import { has, t, tr } from "./i18n/index.ts";
import QaLine from "./QaLine";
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

const short = (commit: string | null, fallback: string) =>
  commit ? commit.slice(0, 8) : fallback;

/** An A/B run: the two commits, the suite, the GPU time, and per stage the paired change and noise of each metric. */
function AbSection({
  connection,
  runId,
}: {
  connection: Connection;
  runId: string;
}) {
  const ab = useQaAb(connection, runId, true);
  const d = ab.data;
  return (
    <div data-testid="qa-ab">
      <SectionCard
        icon={Layers}
        title={t("qa.ab.title")}
        description={t("qa.ab.description")}
      >
        {!d ? (
          <p className="text-sm text-muted-foreground">{t("qa.loading")}</p>
        ) : (
          <div className="space-y-5">
            <dl className="grid grid-cols-2 gap-x-6 gap-y-3 text-sm sm:grid-cols-3">
              <div>
                <dt className="text-xs text-muted-foreground">
                  {t("qa.ab.base")}
                </dt>
                <dd className="font-mono text-xs" data-testid="qa-ab-base">
                  {d.base ? d.base.slice(0, 8) : t("qa.ab.unknownBase")}
                </dd>
              </div>
              <div>
                <dt className="text-xs text-muted-foreground">
                  {t("qa.ab.candidate")}
                </dt>
                <dd className="font-mono text-xs">
                  {short(d.candidate, d.runId)}
                </dd>
              </div>
              <div>
                <dt className="text-xs text-muted-foreground">
                  {t("qa.ab.suite")}
                </dt>
                <dd>{d.suite ?? "—"}</dd>
              </div>
              <div>
                <dt className="text-xs text-muted-foreground">
                  {t("qa.ab.label")}
                </dt>
                <dd>{d.label ?? "—"}</dd>
              </div>
              <div>
                <dt className="text-xs text-muted-foreground">
                  {t("qa.ab.gpu")}
                </dt>
                <dd className="tabular-nums">
                  {d.gpuS == null
                    ? "—"
                    : t("qa.ab.minutes", { n: number(d.gpuS / 60, 1) })}
                </dd>
              </div>
              <div>
                <dt className="text-xs text-muted-foreground">
                  {t("qa.ab.loads")}
                </dt>
                <dd className="tabular-nums">
                  {d.loads == null ? "—" : number(d.loads, 0)}
                </dd>
              </div>
            </dl>
            {d.comparison.map((st) => (
              <div
                key={st.stage}
                className="space-y-2"
                data-testid="qa-ab-stage"
              >
                <div className="flex flex-wrap items-center gap-2">
                  <span className="font-mono text-xs">{st.stage}</span>
                  <Verdict status={st.status} />
                </div>
                {st.reasons.map((r) => (
                  <p
                    key={r}
                    className="break-words text-xs text-muted-foreground"
                  >
                    {r}
                  </p>
                ))}
                {st.rows.length === 0 ? (
                  <p className="text-xs text-muted-foreground">
                    {t("qa.ab.noRows")}
                  </p>
                ) : (
                  <Table
                    scrollLabel={`${t("qa.ab.title")} ${st.stage}`}
                    className="min-w-[480px]"
                  >
                    <Thead>
                      <Tr>
                        <Th>{t("qa.ab.metric")}</Th>
                        <Th className="text-right">{t("qa.ab.context")}</Th>
                        <Th className="text-right">{t("qa.ab.delta")}</Th>
                        <Th className="text-right">{t("qa.ab.noise")}</Th>
                        <Th className="text-right">{t("qa.ab.samples")}</Th>
                      </Tr>
                    </Thead>
                    <Tbody>
                      {st.rows.map((r) => (
                        <Tr
                          key={`${r.metric}@${r.ctx ?? ""}`}
                          data-testid="qa-ab-row"
                        >
                          <Td className="font-mono text-xs">{r.metric}</Td>
                          <Td className="text-right tabular-nums">
                            {r.ctx ?? "—"}
                          </Td>
                          <Td className="text-right tabular-nums">
                            {r.deltaPct == null
                              ? "—"
                              : `${number(r.deltaPct, 2)} %`}
                          </Td>
                          <Td className="text-right tabular-nums text-muted-foreground">
                            {r.noisePct == null
                              ? "—"
                              : `±${number(r.noisePct, 2)} %`}
                          </Td>
                          <Td className="text-right tabular-nums">
                            {r.n == null ? "—" : number(r.n, 0)}
                          </Td>
                        </Tr>
                      ))}
                    </Tbody>
                  </Table>
                )}
              </div>
            ))}
            {d.arms.length > 0 && (
              <div className="space-y-2">
                <h3 className="text-sm font-medium">{t("qa.ab.arms")}</h3>
                <Table scrollLabel={t("qa.ab.arms")} className="min-w-[480px]">
                  <Thead>
                    <Tr>
                      <Th>{t("qa.ab.arm")}</Th>
                      <Th className="text-right">{t("qa.ab.round")}</Th>
                      <Th>{t("qa.ab.cell")}</Th>
                      <Th>{t("qa.runs.verdict")}</Th>
                      <Th className="text-right">{t("qa.ab.wall")}</Th>
                    </Tr>
                  </Thead>
                  <Tbody>
                    {d.arms.map((a, i) => (
                      <Tr
                        key={`${a.arm}.${a.round}.${a.cell}.${i}`}
                        data-testid="qa-ab-arm"
                      >
                        <Td className="font-mono text-xs">{a.arm}</Td>
                        <Td className="text-right tabular-nums">
                          {a.round ?? "—"}
                        </Td>
                        <Td className="font-mono text-xs">{a.cell}</Td>
                        <Td>
                          <Verdict status={a.status} />
                        </Td>
                        <Td className="text-right tabular-nums">
                          {a.wallS == null ? "—" : number(a.wallS, 1)}
                        </Td>
                      </Tr>
                    ))}
                  </Tbody>
                </Table>
              </div>
            )}
          </div>
        )}
      </SectionCard>
    </div>
  );
}

/** Every cell of the run with its verdict and reasons; the raw probe summary is collapsed under each cell. */
function Receipts({ cells }: { cells: QaCell[] }) {
  return (
    <SectionCard
      icon={ClipboardCheck}
      title={t("qa.receipts.title")}
      description={t("qa.receipts.description")}
    >
      {cells.length === 0 ? (
        <p className="text-sm text-muted-foreground">{t("qa.receipts.none")}</p>
      ) : (
        <ul className="divide-y divide-border" data-testid="qa-receipts">
          {cells.map((c, i) => (
            <li
              key={`${c.id}.${c.model}.${c.variant}.${i}`}
              className="space-y-1 py-2 text-sm"
              data-testid="qa-receipt"
            >
              <div className="flex flex-wrap items-center gap-2">
                <Verdict status={c.status} />
                <span className="font-mono text-xs">{c.id}</span>
                {c.model && (
                  <span className="text-xs text-muted-foreground">
                    {c.model}
                  </span>
                )}
                {c.variant && c.variant !== "default" && (
                  <span className="font-mono text-xs text-muted-foreground">
                    {c.variant}
                  </span>
                )}
                {c.wallS != null && (
                  <span className="text-xs tabular-nums text-muted-foreground">
                    {t("qa.seconds", { n: number(c.wallS, 2) })}
                  </span>
                )}
              </div>
              {c.reasons.length > 0 && (
                <ul className="ml-6 list-disc space-y-0.5 text-xs text-muted-foreground">
                  {c.reasons.map((r, j) => (
                    <li key={j} className="break-words">
                      {r}
                    </li>
                  ))}
                </ul>
              )}
              {c.probes != null && (
                <details className="ml-6 text-xs">
                  <summary className="cursor-pointer text-muted-foreground">
                    {t("qa.receipts.probes")}
                  </summary>
                  <pre className="mt-1 max-h-64 overflow-auto rounded bg-muted p-2 font-mono text-[11px]">
                    {JSON.stringify(c.probes, null, 2)}
                  </pre>
                </details>
              )}
            </li>
          ))}
        </ul>
      )}
    </SectionCard>
  );
}

/** One metric over the recent runs as a line; the series and (when there are several) the context length are picked. */
function TrendChart({
  connection,
  series,
}: {
  connection: Connection;
  series: QaTrend[];
}) {
  const [pick, setPick] = useState(0);
  const [ctxPick, setCtxPick] = useState<number | null>(null);
  const current = series[Math.min(pick, series.length - 1)];
  const trend = useQaTrend(
    connection,
    current
      ? { cell: current.cell, metric: current.metric, model: current.model }
      : null,
  );
  const data = trend.data;
  const contexts = data?.contexts ?? [];
  const ctx =
    ctxPick != null && contexts.includes(ctxPick)
      ? ctxPick
      : (contexts[0] ?? null);
  const points = (data?.points ?? []).filter(
    (p) => ctx == null || p.ctx == null || p.ctx === ctx,
  );
  const label = (p: {
    commit: string | null;
    runId: string;
    time: number | null;
    value: number;
    noise: number | null;
  }) =>
    `${short(p.commit, p.runId)} · ${p.time == null ? "—" : dateTime(p.time)} · ${number(p.value, 3)}${data?.unit ? ` ${data.unit}` : ""}`;
  const last = points[points.length - 1];
  return (
    <SectionCard
      icon={Timer}
      title={t("qa.chart.title")}
      description={t("qa.chart.description")}
    >
      <div className="mb-3 flex flex-wrap gap-4 text-xs">
        <label className="flex items-center gap-2">
          <span className="text-muted-foreground">{t("qa.chart.series")}</span>
          <Select
            value={String(Math.min(pick, series.length - 1))}
            onValueChange={(v) => {
              setPick(Number(v));
              setCtxPick(null);
            }}
          >
            <SelectTrigger
              aria-label={t("qa.chart.series")}
              className="h-8 font-mono"
            >
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              {series.map((s, i) => (
                <SelectItem
                  key={`${s.model}.${s.cell}.${s.metric}`}
                  value={String(i)}
                >
                  {s.cell} / {s.metric}
                  {s.model ? ` · ${s.model}` : ""}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
        </label>
        {contexts.length > 1 && (
          <label className="flex items-center gap-2">
            <span className="text-muted-foreground">
              {t("qa.chart.context")}
            </span>
            <Select
              value={String(ctx ?? "")}
              onValueChange={(v) => setCtxPick(Number(v))}
            >
              <SelectTrigger
                aria-label={t("qa.chart.context")}
                className="h-8 tabular-nums"
              >
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                {contexts.map((c) => (
                  <SelectItem key={c} value={String(c)}>
                    {c}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          </label>
        )}
      </div>
      {!data ? (
        <p className="text-sm text-muted-foreground">{t("qa.loading")}</p>
      ) : points.length === 0 ? (
        <p
          className="text-sm text-muted-foreground"
          data-testid="qa-chart-empty"
        >
          {t("qa.chart.empty")}
        </p>
      ) : (
        <div className="space-y-3" data-testid="qa-chart">
          <QaLine
            values={points.map((p) => p.value)}
            labels={points.map(label)}
            ariaLabel={t("qa.chart.aria", {
              series: `${current?.cell ?? ""} / ${current?.metric ?? ""}`,
              n: number(points.length, 0),
              value: number(last?.value ?? 0, 3),
            })}
            format={(v) => number(v, 3)}
          />
          <details className="text-xs">
            <summary className="cursor-pointer text-muted-foreground">
              {t("qa.chart.table")}
            </summary>
            <Table
              scrollLabel={t("qa.chart.table")}
              className="mt-2 min-w-[480px]"
            >
              <Thead>
                <Tr>
                  <Th>{t("qa.chart.commit")}</Th>
                  <Th>{t("qa.chart.time")}</Th>
                  <Th className="text-right">{t("qa.chart.value")}</Th>
                  <Th className="text-right">{t("qa.chart.noise")}</Th>
                </Tr>
              </Thead>
              <Tbody>
                {points.map((p, i) => (
                  <Tr key={`${p.runId}.${p.ctx ?? ""}.${i}`}>
                    <Td className="font-mono">{short(p.commit, p.runId)}</Td>
                    <Td className="tabular-nums text-muted-foreground">
                      {p.time == null ? "—" : dateTime(p.time)}
                    </Td>
                    <Td className="text-right tabular-nums">
                      {number(p.value, 3)}
                    </Td>
                    <Td className="text-right tabular-nums">
                      {p.noise == null ? "—" : number(p.noise, 3)}
                    </Td>
                  </Tr>
                ))}
              </Tbody>
            </Table>
          </details>
        </div>
      )}
    </SectionCard>
  );
}

/** Items by status for each of the recent runs: a table of counts and the green share as a line. */
function CoverageTrend({ runs }: { runs: QaCoverageRun[] }) {
  const statuses = coverageStatuses(runs);
  const label = (r: QaCoverageRun) =>
    `${short(r.commit, r.runId)} · ${r.startedAt == null ? "—" : dateTime(r.startedAt)} · ${percent(greenShare(r.counts), 0)}`;
  return (
    <SectionCard
      icon={Layers}
      title={t("qa.covTrend.title")}
      description={t("qa.covTrend.description", {
        runs: number(runs.length, 0),
      })}
    >
      <div className="space-y-3" data-testid="qa-coverage-trend">
        <QaLine
          values={runs.map((r) => greenShare(r.counts))}
          labels={runs.map(label)}
          ariaLabel={t("qa.covTrend.share")}
          format={(v) => percent(v, 0)}
        />
        <Table scrollLabel={t("qa.covTrend.title")} className="min-w-[560px]">
          <Thead>
            <Tr>
              <Th>{t("qa.covTrend.run")}</Th>
              <Th className="text-right">{t("qa.coverage.items")}</Th>
              {statuses.map((s) => (
                <Th key={s} className="text-right">
                  {statusText(s)}
                </Th>
              ))}
            </Tr>
          </Thead>
          <Tbody>
            {runs.map((r) => (
              <Tr key={r.runId} data-testid="qa-coverage-run">
                <Td className="font-mono text-xs">
                  {short(r.commit, r.runId)}
                </Td>
                <Td className="text-right tabular-nums">
                  {number(r.items, 0)}
                </Td>
                {statuses.map((s) => (
                  <Td key={s} className="text-right tabular-nums">
                    {number(r.counts[s] ?? 0, 0)}
                  </Td>
                ))}
              </Tr>
            ))}
          </Tbody>
        </Table>
      </div>
    </SectionCard>
  );
}

export default function Qa({ connection }: { connection: Connection }) {
  const runs = useQaRuns(connection, true);
  const coverage = useQaCoverage(connection, true);
  const coverageTrend = useQaCoverageTrend(connection, true);
  const trends = useQaTrends(connection, true);
  const [picked, setPicked] = useState("");
  const list = runs.data ?? [];
  const selected = picked || list[0]?.id || "";
  const selectedRun = list.find((r) => r.id === selected);
  const cells = useQaCells(connection, selected, list.length > 0);
  const header = (
    <PageHead title={t("qa.title")} description={t("qa.description")} />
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
      {selectedRun?.tier === "ab" && (
        <AbSection connection={connection} runId={selected} />
      )}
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
      {cells.data && selected && <Receipts cells={cells.data} />}
      {trends.data && trends.data.length > 0 && (
        <TrendChart connection={connection} series={trends.data} />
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
                  <Tr
                    key={`${s.model}:${s.cell}:${s.metric}`}
                    data-testid="qa-trend"
                  >
                    <Td className="font-mono text-xs">
                      {s.cell} / {s.metric}
                    </Td>
                    <Td className="text-xs text-muted-foreground">
                      {s.model || "—"}
                    </Td>
                    <Td className="text-right tabular-nums">
                      {number(s.values[s.values.length - 1], 3)} {s.unit}
                    </Td>
                    <Td className="text-right tabular-nums text-muted-foreground">
                      {d == null ? "—" : percent(d, 1)}
                    </Td>
                    <Td className="text-right tabular-nums">
                      {number(s.values.length, 0)}
                    </Td>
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
      {coverageTrend.data && coverageTrend.data.length > 0 && (
        <CoverageTrend runs={coverageTrend.data} />
      )}
    </DashboardPage>
  );
}
