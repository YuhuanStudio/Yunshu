import {
  useState,
  type Dispatch,
  type ReactNode,
  type SetStateAction,
} from "react";
import {
  Button,
  Card,
  IconButton,
  SegmentedTray,
  StatusIndicator,
  Table,
  Tbody,
  Td,
  Th,
  Thead,
  Tr,
  Field,
} from "@yuhuanowo/yunui";
import {
  AgentCompare,
  type AgentCompareColumn,
  type AgentReplyProps,
} from "@yuhuanowo/yunui/ai";
import { ModelSelect } from "@yuhuanowo/yunui/pickers";
import { ChevronDown, Plus, X } from "lucide-react";
import type { EngineModelStatus } from "./api";
import { selectModelOptions } from "./chat/model-items";
import { t } from "./i18n/index.ts";
import type { Pair, Run } from "./Playground";
import { compareOutputs, runStats } from "./playground-metrics";
import { Entity, ENTITY_CELL, NUM_CELL, TABLE_CLASS } from "./table-parts";
import { LocalModelIcon, modelLabel, number, supportsChat } from "./ui";

// Compare mode of the Playground: two to four columns, their model menus and the table of their numbers. Its own file,
// so a chat does not load it.

/** A, B, C, D: the label of compare column `i`. */
const columnLetter = (i: number) => String.fromCharCode(65 + i);
const signed = (v: number, digits: number) =>
  `${v > 0 ? "+" : v < 0 ? "−" : ""}${number(Math.abs(v), digits)}`;

const MAX_COLUMNS = 4;

export interface ColumnProps {
  /** Column 0 is the chat's model. */
  colModels: readonly string[];
  setModel: (id: string) => void;
  setExtraModels: Dispatch<SetStateAction<readonly string[]>>;
  tempMode: readonly string[];
  setTempMode: Dispatch<SetStateAction<readonly string[]>>;
  setPair: Dispatch<SetStateAction<Pair>>;
  models: readonly EngineModelStatus[];
  loading: boolean;
  loadingModels: ReadonlySet<string>;
  pickModel: (id: string) => void;
  temperature: number;
}

function columnControls({
  colModels,
  setExtraModels,
  setTempMode,
  setPair,
  models,
  loading,
  loadingModels,
  pickModel,
}: ColumnProps) {
  const model = colModels[0];
  const modelOptions = selectModelOptions(models, loadingModels);
  /** A compare column's model menu: YunUI's ModelSelect on the same rows as the composer's model menu. */
  const modelSelect = (
    value: string,
    onChange: (v: string) => void,
    label: string,
    fill = false,
  ) => (
    <div
      className={`${fill ? "w-full" : "max-sm:w-full"} ${loading ? "pointer-events-none opacity-60" : ""}`}
      role="group"
      aria-label={label}
    >
      <ModelSelect
        options={modelOptions}
        value={value}
        onChange={(id) => {
          onChange(id);
          pickModel(id);
        }}
        align={fill ? "end" : "start"}
        className={fill ? "w-full" : "w-60 max-sm:w-full"}
        labels={{
          placeholder: label,
          search: t("models.picker.search"),
          clearSearch: t("models.picker.clearSearch"),
          noResults: t("models.picker.noResults"),
        }}
      />
    </div>
  );
  const addColumn = () => {
    if (colModels.length >= MAX_COLUMNS || loading) return;
    const free =
      models.find(
        (m) => m.loaded && supportsChat(m) && !colModels.includes(m.id),
      )?.id ?? model;
    setExtraModels((p) => [...p, free]);
    setTempMode((m) => [
      ...colModels.map((_, j) => m[j] ?? "shared"),
      "shared",
    ]);
  };
  const removeColumn = (i: number) => {
    if (colModels.length <= 2 || loading) return;
    setExtraModels((p) => p.filter((_, j) => j !== i - 1));
    setTempMode((m) =>
      colModels
        .filter((_, j) => j !== i)
        .map((_, j) => m[j >= i ? j + 1 : j] ?? "shared"),
    );
    setPair((p) => p.filter((_, j) => j !== i));
  };
  /** The model picker of compare column `i` (1 and up), with a remove button once there are more than two. */
  const extraSelect = (i: number, fill: boolean) => (
    <div
      key={i}
      className={`flex items-center gap-1 ${fill ? "w-full" : "max-sm:w-full"}`}
    >
      {modelSelect(
        colModels[i],
        (v) => setExtraModels((p) => p.map((x, j) => (j === i - 1 ? v : x))),
        i === 1
          ? t("playground.model.compareModel")
          : t("playground.compare.column", { side: columnLetter(i) }),
        fill,
      )}
      {colModels.length > 2 && (
        <IconButton
          icon={<X size={14} />}
          label={t("playground.compare.removeColumn", {
            side: columnLetter(i),
          })}
          disabled={loading}
          onClick={() => removeColumn(i)}
        />
      )}
    </div>
  );
  const addColumnButton = colModels.length < MAX_COLUMNS && (
    <Button
      size="sm"
      variant="outline"
      disabled={loading}
      onClick={addColumn}
      data-testid="compare-add-column"
    >
      <Plus size={14} />
      {t("playground.compare.addColumn")}
    </Button>
  );
  return { modelSelect, extraSelect, addColumnButton };
}

/** The column menus in the header, off the wide layout; a phone folds them behind one button. */
export function CompareHeader(props: ColumnProps & { phone: boolean }) {
  const { colModels, setModel, tempMode, phone } = props;
  const model = colModels[0];
  const [colsOpen, setColsOpen] = useState(false);
  const { modelSelect, extraSelect, addColumnButton } = columnControls(props);
  return (
    <>
      {phone && (
        <div
          className="flex w-full min-w-0 flex-col gap-2"
          data-testid="compare-columns"
        >
          <div className="flex min-w-0 items-center gap-2">
            <Button
              variant="outline"
              size="sm"
              className="min-w-0 flex-1 justify-start"
              aria-expanded={colsOpen}
              aria-label={t("playground.compare.editColumns")}
              data-testid="compare-columns-toggle"
              onClick={() => setColsOpen((o) => !o)}
            >
              <span className="min-w-0 flex-1 truncate">
                {colModels
                  .map(
                    (id, i) =>
                      `${columnLetter(i)} ${modelLabel(id)}${tempMode[i] === "greedy" ? " · T=0" : ""}`,
                  )
                  .join(" · ")}
              </span>
              <ChevronDown
                size={14}
                className={`shrink-0 transition-transform ${colsOpen ? "rotate-180" : ""}`}
              />
            </Button>
            {addColumnButton}
          </div>
          {colsOpen && (
            <div className="flex flex-col gap-2">
              {modelSelect(model, setModel, t("playground.model.testModel"))}
              {colModels.slice(1).map((_, k) => extraSelect(k + 1, false))}
              <CompareSampling {...props} />
            </div>
          )}
        </div>
      )}
      {!phone && (
        <div
          className="flex min-w-0 flex-1 flex-wrap items-center gap-2 max-sm:flex-col max-sm:items-stretch sm:basis-auto"
          data-testid="playground-pickers"
        >
          {modelSelect(model, setModel, t("playground.model.testModel"))}
          {colModels.slice(1).map((_, k) => extraSelect(k + 1, false))}
          {addColumnButton}
        </div>
      )}
    </>
  );
}

/** The column menus at the head of the side panel on a wide screen. */
export function CompareSide(props: ColumnProps) {
  const { colModels, setModel } = props;
  const { modelSelect, extraSelect, addColumnButton } = columnControls(props);
  return (
    <>
      {modelSelect(
        colModels[0],
        setModel,
        t("playground.model.testModel"),
        true,
      )}
      {colModels.slice(1).map((_, k) => extraSelect(k + 1, true))}
      {addColumnButton}
    </>
  );
}

export function CompareSampling({
  colModels,
  tempMode,
  setTempMode,
  loading,
  temperature,
}: ColumnProps) {
  return (
    <div className="space-y-2 text-xs text-muted-foreground">
      {colModels.map((_, i) => (
        <Field
          key={i}
          layout="row"
          label={t("playground.compare.sampling", { side: columnLetter(i) })}
        >
          <SegmentedTray
            aria-label={t("playground.compare.samplingLabel", {
              side: columnLetter(i),
            })}
            value={tempMode[i] ?? "shared"}
            onChange={(v) =>
              !loading &&
              setTempMode((m) =>
                colModels.map((_, j) => (j === i ? v : (m[j] ?? "shared"))),
              )
            }
            options={[
              {
                value: "shared",
                label: t("playground.compare.shared", {
                  t: number(temperature, 1),
                }),
              },
              { value: "greedy", label: t("playground.compare.greedy") },
            ]}
          />
        </Field>
      ))}
    </div>
  );
}

export function CompareTranscript({
  colModels,
  pair,
  loading,
  now,
  phone,
  columnTemp,
  prompt,
  stats,
  reply,
}: {
  colModels: readonly string[];
  pair: Pair;
  loading: boolean;
  now: number;
  phone: boolean;
  columnTemp: (i: number) => number;
  prompt: ReactNode;
  stats: (run: Run) => ReactNode;
  reply: (run: Run, streaming: boolean) => AgentReplyProps;
}) {
  const verdict = (() => {
    const [a, b] = pair;
    if (loading || !a?.timing?.endAt || !b?.timing?.endAt) return null;
    if (a.incomplete || b.incomplete || !a.content || !b.content) return null;
    return compareOutputs(
      { text: a.content, temperature: a.temperature },
      { text: b.content, temperature: b.temperature },
    );
  })();
  const deltas = (() => {
    const [a, b] = pair;
    if (loading || !a?.timing?.endAt || !b?.timing?.endAt) return null;
    const sa = runStats(a.timing, now),
      sb = runStats(b.timing, now);
    return {
      tps:
        sa.tokensPerSecond !== undefined && sb.tokensPerSecond !== undefined
          ? sb.tokensPerSecond - sa.tokensPerSecond
          : undefined,
      ttft:
        sa.ttftMs !== undefined && sb.ttftMs !== undefined
          ? sb.ttftMs - sa.ttftMs
          : undefined,
    };
  })();
  const compareColumns: AgentCompareColumn[] = colModels.map((_, i) => {
    const run = pair[i] ?? null;
    return {
      id: String(i),
      "data-testid": `compare-col-${columnLetter(i).toLowerCase()}`,
      tag: columnLetter(i),
      title: modelLabel(colModels[i]),
      meta: (
        <>
          <span className="text-xs tabular-nums text-muted-foreground">
            T={number(run?.temperature ?? columnTemp(i), 1)}
          </span>
          {run && stats(run)}
          {colModels.length > 2 &&
            i > 0 &&
            (() => {
              const a = pair[0];
              if (
                loading ||
                !a?.timing?.endAt ||
                !run?.timing?.endAt ||
                a.incomplete ||
                run.incomplete ||
                !a.content ||
                !run.content
              )
                return null;
              const v = compareOutputs(
                { text: a.content, temperature: a.temperature },
                { text: run.content, temperature: run.temperature },
              );
              return (
                <span
                  className="text-xs text-muted-foreground"
                  data-testid={`compare-verdict-${columnLetter(i).toLowerCase()}`}
                >
                  {v.kind === "identical"
                    ? t("playground.compare.sameAs", { side: "A" })
                    : t("playground.compare.differsFrom", {
                        side: "A",
                        offset: number(v.offset, 0),
                      })}
                </span>
              );
            })()}
        </>
      ),
      reply: run ? reply(run, loading && !run.timing?.endAt) : undefined,
      placeholder: loading
        ? t("playground.compare.queued")
        : t("playground.compare.notRun"),
    };
  });
  return (
    <div className="space-y-4" data-testid="compare">
      {prompt}
      <AgentCompare columns={compareColumns}>
        {colModels.length === 2 && (deltas || verdict) && (
          <Card
            className="flex flex-wrap items-center gap-2 p-3 tabular-nums"
            data-testid="compare-delta"
          >
            <span className="text-xs text-muted-foreground">
              {t("playground.compare.bVsA")}
            </span>
            {deltas?.tps !== undefined && (
              <span className="text-xs text-muted-foreground">
                Δ tok/s {signed(deltas.tps, 1)}
              </span>
            )}
            {deltas?.ttft !== undefined && (
              <span className="text-xs text-muted-foreground">
                {t("playground.compare.deltaTtft", {
                  value: signed(deltas.ttft, 0),
                })}
              </span>
            )}
            {verdict?.kind === "identical" &&
              (verdict.greedy ? (
                <StatusIndicator
                  status="online"
                  className="gap-1.5 text-xs text-muted-foreground"
                >
                  {t("playground.compare.identical")}
                </StatusIndicator>
              ) : (
                <span className="text-xs text-muted-foreground">
                  {t("playground.compare.sameText")}
                </span>
              ))}
            {verdict?.kind === "diverged" && (
              <StatusIndicator
                status="away"
                className="gap-1.5 text-xs text-muted-foreground"
              >
                {t("playground.compare.diverged", {
                  offset: number(verdict.offset, 0),
                })}
              </StatusIndicator>
            )}
          </Card>
        )}
        {colModels.length > 2 &&
          !loading &&
          pair.length === colModels.length &&
          pair.every((r) => r?.timing?.endAt) && (
            <Card
              className="space-y-2 overflow-hidden p-0"
              data-testid="compare-table"
            >
              {phone ? (
                <div className="space-y-2 px-3 pt-3">
                  {pair.map((run, i) => {
                    const st = run?.timing ? runStats(run.timing, now) : null;
                    const first = pair[0]?.timing
                      ? runStats(pair[0].timing, now)
                      : null;
                    const delta = (v?: number, base?: number, d = 0) =>
                      i > 0 && v !== undefined && base !== undefined ? (
                        <span className="ml-1 text-xs text-muted-foreground">
                          {signed(v - base, d)}
                        </span>
                      ) : null;
                    const cell = (label: string, value: ReactNode) => (
                      <div className="min-w-0">
                        <dt className="text-xs text-muted-foreground">
                          {label}
                        </dt>
                        <dd className="font-mono text-sm tabular-nums">
                          {value}
                        </dd>
                      </div>
                    );
                    return (
                      <div
                        key={i}
                        className="rounded-xl border border-border p-3"
                        data-testid={`compare-row-${columnLetter(i).toLowerCase()}`}
                      >
                        <p className="mb-2 truncate text-sm">
                          <span className="text-xs font-medium text-muted-foreground">
                            {columnLetter(i)}
                          </span>{" "}
                          {modelLabel(colModels[i])}{" "}
                          <span className="text-xs text-muted-foreground">
                            {t("playground.compare.order", { n: i + 1 })}
                          </span>
                        </p>
                        <dl className="grid grid-cols-2 gap-x-3 gap-y-2">
                          {cell(
                            t("playground.compare.col.ttft"),
                            <>
                              {st?.ttftMs !== undefined
                                ? `${number(st.ttftMs, 0)} ms`
                                : "—"}
                              {delta(st?.ttftMs, first?.ttftMs)}
                            </>,
                          )}
                          {cell(
                            t("playground.compare.col.tps"),
                            <>
                              {st?.tokensPerSecond !== undefined
                                ? number(st.tokensPerSecond, 1)
                                : "—"}
                              {delta(
                                st?.tokensPerSecond,
                                first?.tokensPerSecond,
                                1,
                              )}
                            </>,
                          )}
                          {cell(
                            t("playground.compare.col.tokens"),
                            st ? number(st.tokens, 0) : "—",
                          )}
                          {cell(
                            t("playground.compare.col.cached"),
                            st?.cachedTokens !== undefined
                              ? number(st.cachedTokens, 0)
                              : "—",
                          )}
                          {cell(
                            t("playground.compare.col.finish"),
                            run?.finishReason ?? "—",
                          )}
                        </dl>
                      </div>
                    );
                  })}
                </div>
              ) : (
                <Table
                  scrollLabel={t("playground.compare.tableAria")}
                  className={TABLE_CLASS}
                >
                  <Thead>
                    <Tr>
                      <Th className="w-full">
                        {t("playground.compare.col.run")}
                      </Th>
                      <Th className="w-[1%] whitespace-nowrap" align="right">
                        {t("playground.compare.col.ttft")}
                      </Th>
                      <Th className="w-[1%] whitespace-nowrap" align="right">
                        {t("playground.compare.col.tps")}
                      </Th>
                      <Th className="w-[1%] whitespace-nowrap" align="right">
                        {t("playground.compare.col.tokens")}
                      </Th>
                      <Th className="w-[1%] whitespace-nowrap" align="right">
                        {t("playground.compare.col.cached")}
                      </Th>
                      <Th className="text-center w-[1%] whitespace-nowrap">
                        {t("playground.compare.col.finish")}
                      </Th>
                    </Tr>
                  </Thead>
                  <Tbody>
                    {pair.map((run, i) => {
                      const st = run?.timing ? runStats(run.timing, now) : null;
                      const first = pair[0]?.timing
                        ? runStats(pair[0].timing, now)
                        : null;
                      const delta = (v?: number, base?: number, d = 0) =>
                        i > 0 && v !== undefined && base !== undefined
                          ? signed(v - base, d)
                          : undefined;
                      return (
                        <Tr
                          key={i}
                          data-testid={`compare-row-${columnLetter(i).toLowerCase()}`}
                        >
                          <Td
                            label={t("playground.compare.col.run")}
                            className={ENTITY_CELL}
                          >
                            <Entity
                              icon={
                                <LocalModelIcon id={colModels[i]} size={28} />
                              }
                              name={modelLabel(colModels[i])}
                              title={colModels[i]}
                              badges={
                                <span className="shrink-0 whitespace-nowrap text-xs font-normal text-muted-foreground">
                                  {columnLetter(i)} ·{" "}
                                  {t("playground.compare.order", {
                                    n: i + 1,
                                  })}
                                </span>
                              }
                            />
                          </Td>
                          <Td
                            label={t("playground.compare.col.ttft")}
                            className={NUM_CELL}
                          >
                            <span>
                              {st?.ttftMs !== undefined
                                ? `${number(st.ttftMs, 0)} ms`
                                : "—"}
                              {delta(st?.ttftMs, first?.ttftMs) && (
                                <span className="ml-1 text-xs text-muted-foreground">
                                  {delta(st?.ttftMs, first?.ttftMs)}
                                </span>
                              )}
                            </span>
                          </Td>
                          <Td
                            label={t("playground.compare.col.tps")}
                            className={NUM_CELL}
                          >
                            <span>
                              {st?.tokensPerSecond !== undefined
                                ? number(st.tokensPerSecond, 1)
                                : "—"}
                              {delta(
                                st?.tokensPerSecond,
                                first?.tokensPerSecond,
                                1,
                              ) && (
                                <span className="ml-1 text-xs text-muted-foreground">
                                  {delta(
                                    st?.tokensPerSecond,
                                    first?.tokensPerSecond,
                                    1,
                                  )}
                                </span>
                              )}
                            </span>
                          </Td>
                          <Td
                            label={t("playground.compare.col.tokens")}
                            className={NUM_CELL}
                          >
                            {st ? number(st.tokens, 0) : "—"}
                          </Td>
                          <Td
                            label={t("playground.compare.col.cached")}
                            className={NUM_CELL}
                          >
                            {st?.cachedTokens !== undefined
                              ? number(st.cachedTokens, 0)
                              : "—"}
                          </Td>
                          <Td
                            label={t("playground.compare.col.finish")}
                            className="whitespace-nowrap text-center text-xs text-muted-foreground"
                          >
                            {run?.finishReason ?? "—"}
                          </Td>
                        </Tr>
                      );
                    })}
                  </Tbody>
                </Table>
              )}
              <p
                className="px-4 pb-3 text-xs text-muted-foreground"
                data-testid="compare-honesty"
              >
                {t("playground.compare.honesty")}
              </p>
            </Card>
          )}
      </AgentCompare>
    </div>
  );
}
