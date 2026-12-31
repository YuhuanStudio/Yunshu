import { rowLabels } from "./copy-labels.ts";
import { StatCard } from "@yuhuanowo/yunui/patterns";
import { SectionCard } from "@yuhuanowo/yunui/patterns";
import { CodeBlock } from "./LazyCodeBlock";
import Quality from "./Quality";
import { pairText } from "./pair-text.ts";
import { useState, type ReactNode } from "react";
import { PageHead } from "./PageHead";
import { Card, StateMessage, StatusIndicator, Field } from "@yuhuanowo/yunui";
import {
  DashboardPage,
  DataTable,
  type DataTableColumn,
  DetailList,
  DetailRow,
  DisclosureCard,
  GroupLabel,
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
  type QaAb,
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
import { nameOf } from "./model-directory";
import { SmallSelect, TileGrid } from "./ui";
import { tableLabels } from "./data-table-labels";
import { Details } from "./Details";
import { StatusDot } from "./StatusDot";
import { ModelInline } from "./ModelName";

const tone = (status: string | null) =>
  status == null
    ? "away"
    : isGreen(status)
      ? "online"
      : status === "FAIL" || status === "INFRA"
        ? "busy"
        : "away";

/** A verdict word in the user's language; an unknown one is shown as the server wrote it. */
const statusText = (status: string | null) =>
  status == null
    ? t("qa.running")
    : // i18n-keys: qa.status.
      has(`qa.status.${status}`)
      ? tr(`qa.status.${status}`)
      : status;

/** A verdict in a table cell: a coloured dot, the word in its aria-label and tooltip. */
function VerdictDot({ status }: { status: string | null }) {
  const t = tone(status);
  return (
    <StatusDot
      tone={
        t === "online"
          ? "done"
          : t === "busy"
            ? "failed"
            : status == null
              ? "queued"
              : "prefill"
      }
      label={statusText(status)}
    />
  );
}

function Verdict({ status }: { status: string | null }) {
  return (
    <StatusIndicator className="whitespace-nowrap" status={tone(status)}>
      <span className="whitespace-nowrap text-sm">{statusText(status)}</span>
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

const Mono = ({ children }: { children: ReactNode }) => (
  <span className="font-mono text-xs">{children}</span>
);

/** A numeric column: right-aligned mono figures, as wide as its widest value. */
function figure<Row>(
  id: string,
  header: string,
  cell: (row: Row) => ReactNode,
  more: Partial<DataTableColumn<Row>> = {},
): DataTableColumn<Row> {
  return {
    id,
    header,
    align: "right",
    width: "content",
    cell: (row) => (
      <span className="whitespace-nowrap font-mono tabular-nums">
        {cell(row)}
      </span>
    ),
    ...more,
  };
}

/** The column that names the row: it takes the room the figures leave. */
function named<Row>(
  id: string,
  header: string,
  text: (row: Row) => ReactNode,
): DataTableColumn<Row> {
  return {
    id,
    header,
    minWidth: 120,
    resizable: false,
    cell: (row) => <Mono>{text(row)}</Mono>,
  };
}

/** One verified item: its verdict and name on the header, the reasons (and the raw probe summary) inside. */
function CellCard({ cell: c, probes }: { cell: QaCell; probes?: boolean }) {
  const facts = [
    c.model ? nameOf(c.model) : null,
    c.variant && c.variant !== "default" ? c.variant : null,
    c.wallS != null ? t("qa.seconds", { n: number(c.wallS, 2) }) : null,
  ]
    .filter(Boolean)
    .join(" · ");
  return (
    <DisclosureCard
      title={
        <span className="inline-flex max-w-full items-center gap-2">
          <StatusIndicator status={tone(c.status)}>
            {statusText(c.status)}
          </StatusIndicator>
          <Mono>{c.id}</Mono>
        </span>
      }
      summary={facts}
      defaultOpen={!isGreen(c.status)}
    >
      <div className="space-y-1 text-xs text-muted-foreground">
        {facts && <p className="break-words">{facts}</p>}
        {c.reasons.map((r, j) => (
          <p key={j} className="break-words">
            {r}
          </p>
        ))}
        {probes && c.probes != null && (
          <Details label={t("qa.receipts.probes")}>
            <CodeBlock language="json">
              {JSON.stringify(c.probes, null, 2)}
            </CodeBlock>
          </Details>
        )}
      </div>
    </DisclosureCard>
  );
}

const Loading = () => (
  <StateMessage status="loading" size="line" title={t("qa.loading")} />
);

type Row = QaAb["comparison"][number]["rows"][number];
type Arm = QaAb["arms"][number];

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
        icon={<Layers />}
        title={t("qa.ab.title")}
        description={t("qa.ab.description")}
      >
        {!d ? (
          <Loading />
        ) : (
          <div className="space-y-5 py-2">
            <DetailList ariaLabel={t("qa.ab.title")}>
              <DetailRow
                label={t("qa.ab.base")}
                value={
                  <span data-testid="qa-ab-base">
                    {d.base ? d.base.slice(0, 8) : t("qa.ab.unknownBase")}
                  </span>
                }
                labels={rowLabels()}
              />
              <DetailRow
                label={t("qa.ab.candidate")}
                value={short(d.candidate, d.runId)}
                labels={rowLabels()}
              />
              <DetailRow
                label={t("qa.ab.suite")}
                value={d.suite ?? "—"}
                labels={rowLabels()}
              />
              <DetailRow
                label={t("qa.ab.label")}
                value={d.label ?? "—"}
                labels={rowLabels()}
              />
              <DetailRow
                label={t("qa.ab.gpu")}
                value={
                  d.gpuS == null
                    ? "—"
                    : t("qa.ab.minutes", { n: number(d.gpuS / 60, 1) })
                }
                labels={rowLabels()}
              />
              <DetailRow
                label={t("qa.ab.loads")}
                value={d.loads == null ? "—" : number(d.loads, 0)}
                labels={rowLabels()}
              />
            </DetailList>
            {d.comparison.map((st) => (
              <div
                key={st.stage}
                className="space-y-2"
                data-testid="qa-ab-stage"
              >
                <div className="flex flex-wrap items-center gap-2">
                  <Mono>{st.stage}</Mono>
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
                  <StateMessage size="line" title={t("qa.ab.noRows")} />
                ) : (
                  <DataTable
                    label={`${t("qa.ab.title")} ${st.stage}`}
                    labels={tableLabels()}
                    columnMenu={false}
                    rows={st.rows}
                    rowId={(r) => `${r.metric}@${r.ctx ?? ""}`}
                    rowProps={() => ({ "data-testid": "qa-ab-row" })}
                    columns={[
                      named("metric", t("qa.ab.metric"), (r: Row) => r.metric),
                      figure(
                        "context",
                        t("qa.ab.context"),
                        (r: Row) => r.ctx ?? "—",
                      ),
                      figure("delta", t("qa.ab.delta"), (r: Row) =>
                        r.deltaPct == null ? "—" : `${number(r.deltaPct, 2)} %`,
                      ),
                      figure("noise", t("qa.ab.noise"), (r: Row) =>
                        r.noisePct == null
                          ? "—"
                          : `±${number(r.noisePct, 2)} %`,
                      ),
                      figure("samples", t("qa.ab.samples"), (r: Row) =>
                        r.n == null ? "—" : number(r.n, 0),
                      ),
                    ]}
                  />
                )}
              </div>
            ))}
            {d.arms.length > 0 && (
              <div className="space-y-2">
                <h3 className="text-sm font-medium">{t("qa.ab.arms")}</h3>
                <DataTable
                  label={t("qa.ab.arms")}
                  labels={tableLabels()}
                  columnMenu={false}
                  rows={d.arms.map((a, i) => ({
                    ...a,
                    key: `${a.arm}.${a.round}.${a.cell}.${i}`,
                  }))}
                  rowId={(a) => a.key}
                  rowProps={() => ({ "data-testid": "qa-ab-arm" })}
                  columns={[
                    named("arm", t("qa.ab.arm"), (a: Arm) => a.arm),
                    figure(
                      "round",
                      t("qa.ab.round"),
                      (a: Arm) => a.round ?? "—",
                    ),
                    {
                      id: "cell",
                      header: t("qa.ab.cell"),
                      width: "content",
                      cell: (a: Arm) => <Mono>{a.cell}</Mono>,
                    },
                    {
                      id: "verdict",
                      header: t("qa.runs.verdict"),
                      width: "content",
                      align: "center",
                      cell: (a: Arm) => <VerdictDot status={a.status} />,
                    },
                    figure("wall", t("qa.ab.wall"), (a: Arm) =>
                      a.wallS == null ? "—" : number(a.wallS, 1),
                    ),
                  ]}
                />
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
    <section>
      <GroupLabel
        as="h2"
        title={t("qa.receipts.title")}
        description={t("qa.receipts.description")}
      />
      {cells.length === 0 ? (
        <StateMessage size="line" title={t("qa.receipts.none")} />
      ) : (
        <div className="space-y-2" data-testid="qa-receipts">
          {cells.map((c, i) => (
            <div
              key={`${c.id}.${c.model}.${c.variant}.${i}`}
              data-testid="qa-receipt"
            >
              <CellCard cell={c} probes />
            </div>
          ))}
        </div>
      )}
    </section>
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
    `${short(p.commit, p.runId)} · ${p.time == null ? "—" : dateTime(p.time * 1000)} · ${number(p.value, 3)}${data?.unit ? ` ${data.unit}` : ""}`;
  const last = points[points.length - 1];
  return (
    <SectionCard
      icon={<Timer />}
      title={t("qa.chart.title")}
      description={t("qa.chart.description")}
    >
      <div className="mb-3 flex flex-wrap gap-4 text-xs">
        <Field layout="row" label={t("qa.chart.series")} className="w-auto">
          <div>
            <SmallSelect
              aria-label={t("qa.chart.series")}
              value={String(Math.min(pick, series.length - 1))}
              onChange={(v) => {
                setPick(Number(v));
                setCtxPick(null);
              }}
              options={series.map((s, i) => ({
                value: String(i),
                label: `${s.cell} / ${s.metric}${s.model ? ` · ${nameOf(s.model)}` : ""}`,
              }))}
            />
          </div>
        </Field>
        {contexts.length > 1 && (
          <Field layout="row" label={t("qa.chart.context")} className="w-auto">
            <div>
              <SmallSelect
                aria-label={t("qa.chart.context")}
                value={String(ctx ?? "")}
                onChange={(v) => setCtxPick(Number(v))}
                options={contexts.map((c) => ({
                  value: String(c),
                  label: String(c),
                }))}
              />
            </div>
          </Field>
        )}
      </div>
      {!data ? (
        <Loading />
      ) : points.length === 0 ? (
        <div data-testid="qa-chart-empty">
          <StateMessage size="line" title={t("qa.chart.empty")} />
        </div>
      ) : (
        <div className="space-y-3" data-testid="qa-chart">
          <QaLine
            values={points.map((p) => p.value)}
            labels={points.map(label)}
            ariaLabel={t("qa.chart.aria", {
              series: pairText(current?.cell, current?.metric),
              n: number(points.length, 0),
              value: number(last?.value ?? 0, 3),
            })}
            format={(v) => number(v, 3)}
          />
          <Details className="" label={t("qa.chart.table")}>
            <DataTable
              className="mt-2"
              label={t("qa.chart.table")}
              labels={tableLabels()}
              columnMenu={false}
              maxHeight={320}
              rows={points.map((p, i) => ({
                ...p,
                key: `${p.runId}.${p.ctx ?? ""}.${i}`,
              }))}
              rowId={(p) => p.key}
              columns={[
                named(
                  "commit",
                  t("qa.chart.commit"),
                  (p: (typeof points)[number]) => short(p.commit, p.runId),
                ),
                {
                  id: "time",
                  header: t("qa.chart.time"),
                  width: "content",
                  cell: (p: (typeof points)[number]) =>
                    p.time == null ? "—" : dateTime(p.time * 1000),
                },
                figure(
                  "value",
                  t("qa.chart.value"),
                  (p: (typeof points)[number]) => number(p.value, 3),
                ),
                figure(
                  "noise",
                  t("qa.chart.noise"),
                  (p: (typeof points)[number]) =>
                    p.noise == null ? "—" : number(p.noise, 3),
                ),
              ]}
            />
          </Details>
        </div>
      )}
    </SectionCard>
  );
}

/** Items by status for each of the recent runs: a table of counts and the green share as a line. */
function CoverageTrend({ runs }: { runs: QaCoverageRun[] }) {
  const statuses = coverageStatuses(runs);
  const label = (r: QaCoverageRun) =>
    `${short(r.commit, r.runId)} · ${r.startedAt == null ? "—" : dateTime(r.startedAt * 1000)} · ${percent(greenShare(r.counts), 0)}`;
  return (
    <section>
      <GroupLabel
        as="h2"
        title={t("qa.covTrend.title")}
        description={t("qa.covTrend.description", {
          runs: number(runs.length, 0),
        })}
      />
      <div className="space-y-3" data-testid="qa-coverage-trend">
        <QaLine
          values={runs.map((r) => greenShare(r.counts))}
          labels={runs.map(label)}
          ariaLabel={t("qa.covTrend.share")}
          format={(v) => percent(v, 0)}
        />
        <DataTable
          label={t("qa.covTrend.title")}
          labels={tableLabels()}
          columnMenu={false}
          rows={runs}
          rowId={(r) => r.runId}
          rowProps={() => ({ "data-testid": "qa-coverage-run" })}
          columns={[
            named("run", t("qa.covTrend.run"), (r: QaCoverageRun) =>
              short(r.commit, r.runId),
            ),
            figure("items", t("qa.coverage.items"), (r: QaCoverageRun) =>
              number(r.items, 0),
            ),
            ...statuses.map((s) =>
              figure(s, statusText(s), (r: QaCoverageRun) =>
                number(r.counts[s] ?? 0, 0),
              ),
            ),
          ]}
        />
      </div>
    </section>
  );
}

type Kind = { kind: string; row: Record<string, number> };

/** The engine's own verification: the latest runs, their failing cells, trends and coverage. */
function Verification({ connection }: { connection: Connection }) {
  const runs = useQaRuns(connection, true);
  const coverage = useQaCoverage(connection, true);
  const coverageTrend = useQaCoverageTrend(connection, true);
  const trends = useQaTrends(connection, true);
  const [picked, setPicked] = useState("");
  const list = runs.data ?? [];
  const selected = picked || list[0]?.id || "";
  const selectedRun = list.find((r) => r.id === selected);
  const cells = useQaCells(connection, selected, list.length > 0);
  // Only a developer's engine keeps these results: without them (or before they are read) there is nothing to say.
  if (!runs.data)
    return !runs.error || runs.unsupported ? null : (
      <Card>
        <StateMessage
          status="error"
          size="panel"
          title={t("qa.error")}
          description={runs.error}
          onRetry={runs.refresh}
          retryLabel={t("models.table.retry")}
        />
      </Card>
    );
  const latest = list[0];
  const totals = coverage.data?.totals ?? {};
  const failing = (cells.data ?? []).filter((c) => !isGreen(c.status));
  return (
    <>
      <GroupLabel as="h2" title={t("qa.engine")} />
      {latest && (
        <TileGrid>
          <StatCard
            compact
            wrapSubtext={2}
            className="h-full"
            icon={ClipboardCheck}
            label={t("qa.stat.latest")}
            value={statusText(latest.verdict)}
            subtext={latest.tier ?? undefined}
          />
          <StatCard
            compact
            wrapSubtext={2}
            className="h-full"
            icon={Layers}
            label={t("qa.stat.runs")}
            value={number(list.length, 0)}
          />
          <StatCard
            compact
            wrapSubtext={2}
            className="h-full"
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
            compact
            wrapSubtext={2}
            className="h-full"
            icon={Timer}
            label={t("qa.stat.wall")}
            value={
              latest.wallS == null
                ? "—"
                : t("qa.seconds", { n: number(latest.wallS, 1) })
            }
          />
        </TileGrid>
      )}
      <section>
        <GroupLabel
          as="h2"
          title={t("qa.runs.title")}
          description={t("qa.runs.description")}
        />
        <DataTable
          label={t("qa.runs.title")}
          labels={tableLabels()}
          columnMenu={false}
          rows={list}
          rowId={(r) => r.id}
          activeRow={selected}
          onRowClick={(r) => setPicked(r.id)}
          rowProps={() => ({ "data-testid": "qa-run" })}
          emptyState={
            <div data-testid="qa-no-runs">
              <StateMessage size="panel" title={t("qa.runs.none")} />
            </div>
          }
          columns={[
            named("run", t("qa.runs.run"), (r: QaRun) => short(r.commit, r.id)),
            {
              id: "tier",
              header: t("qa.runs.tier"),
              width: "content",
              cell: (r: QaRun) => r.tier ?? "—",
            },
            {
              id: "device",
              header: t("qa.runs.device"),
              width: "content",
              hideBelow: 640,
              cell: (r: QaRun) => r.device ?? "—",
            },
            {
              id: "verdict",
              header: t("qa.runs.verdict"),
              width: "content",
              align: "center",
              cell: (r: QaRun) => <VerdictDot status={r.verdict} />,
            },
            figure("cells", t("qa.runs.cellsHead"), cellCounts),
            figure(
              "started",
              t("qa.runs.started"),
              (r: QaRun) =>
                r.startedAt == null ? "—" : dateTime(r.startedAt * 1000),
              { hideBelow: 640 },
            ),
          ]}
        />
      </section>
      {selectedRun?.tier === "ab" && (
        <AbSection connection={connection} runId={selected} />
      )}
      {selected && (
        <section>
          <GroupLabel
            as="h2"
            title={t("qa.cells.title")}
            description={t("qa.cells.description", { run: selected })}
          />
          {cells.data == null ? (
            <Loading />
          ) : cells.data.length === 0 ? (
            <div data-testid="qa-no-cells">
              <StateMessage size="line" title={t("qa.cells.none")} />
            </div>
          ) : failing.length === 0 ? (
            <div data-testid="qa-green">
              <StateMessage
                size="line"
                title={t("qa.cells.allGreen", {
                  count: number(cells.data.length, 0),
                })}
              />
            </div>
          ) : (
            <div className="space-y-2" data-testid="qa-failing">
              {failing.map((c) => (
                <CellCard key={`${c.model}:${c.id}`} cell={c} />
              ))}
            </div>
          )}
        </section>
      )}
      {cells.data && selected && <Receipts cells={cells.data} />}
      {trends.data && trends.data.length > 0 && (
        <TrendChart connection={connection} series={trends.data} />
      )}
      {trends.data && trends.data.length > 0 && (
        <section>
          <GroupLabel
            as="h2"
            title={t("qa.trends.title")}
            description={t("qa.trends.description")}
          />
          <DataTable
            label={t("qa.trends.title")}
            labels={tableLabels()}
            columnMenu={false}
            maxHeight={480}
            rows={trends.data.slice(0, 40)}
            rowId={(s) => `${s.model}:${s.cell}:${s.metric}`}
            rowProps={() => ({ "data-testid": "qa-trend" })}
            columns={[
              named(
                "metric",
                t("qa.trends.metric"),
                (s: QaTrend) => `${s.cell} / ${s.metric}`,
              ),
              {
                id: "model",
                header: t("qa.trends.model"),
                width: "content",
                hideBelow: 560,
                cell: (s: QaTrend) =>
                  s.model ? <ModelInline id={s.model} /> : "—",
              },
              figure(
                "latest",
                t("qa.trends.latest"),
                (s: QaTrend) =>
                  `${number(s.values[s.values.length - 1], 3)} ${s.unit}`,
              ),
              figure("change", t("qa.trends.change"), (s: QaTrend) => {
                const d = trendDelta(s.values);
                return d == null ? "—" : percent(d, 1);
              }),
              figure("runs", t("qa.trends.runs"), (s: QaTrend) =>
                number(s.values.length, 0),
              ),
            ]}
          />
        </section>
      )}
      {coverage.data && Object.keys(coverage.data.byKind).length > 0 && (
        <section>
          <GroupLabel
            as="h2"
            title={t("qa.coverage.title")}
            description={t("qa.coverage.description", {
              runs: number(coverage.data.runs, 0),
            })}
          />
          <DataTable
            label={t("qa.coverage.title")}
            labels={tableLabels()}
            columnMenu={false}
            rows={Object.entries(coverage.data.byKind)
              .sort(([a], [b]) => a.localeCompare(b))
              .map(([kind, row]): Kind => ({ kind, row }))}
            rowId={(x) => x.kind}
            rowProps={() => ({ "data-testid": "qa-coverage-kind" })}
            columns={[
              named("kind", t("qa.coverage.kind"), (x: Kind) => x.kind),
              figure("items", t("qa.coverage.items"), (x: Kind) =>
                number(
                  Object.values(x.row).reduce((a, b) => a + b, 0),
                  0,
                ),
              ),
              figure("green", t("qa.coverage.green"), (x: Kind) =>
                percent(greenShare(x.row), 0),
              ),
              {
                id: "worst",
                header: t("qa.coverage.worst"),
                width: "content",
                align: "center",
                cell: (x: Kind) => <VerdictDot status={worstStatus(x.row)} />,
              },
            ]}
          />
        </section>
      )}
      {coverageTrend.data && coverageTrend.data.length > 0 && (
        <CoverageTrend runs={coverageTrend.data} />
      )}
    </>
  );
}

export default function Qa({ connection }: { connection: Connection }) {
  return (
    <DashboardPage data-testid="qa">
      <PageHead title={t("qa.title")} description={t("qa.description")} />
      <Quality connection={connection} />
      <Verification connection={connection} />
    </DashboardPage>
  );
}
