import { RecordList, RecordRow } from "@yuhuanowo/yunui/patterns";
import { SectionCard, GroupLabel } from "@yuhuanowo/yunui/patterns";
import { useEffect, useState, type ReactNode } from "react";
import {
  Alert,
  Button,
  confirm,
  Dialog,
  DialogContent,
  DialogDescription,
  DialogTitle,
  DropdownMenuItem,
  EmptyState,
  FileDropzone,
  IconButton,
  SegmentedBar,
  StateMessage,
} from "@yuhuanowo/yunui";
import { IDBadge } from "@yuhuanowo/yunui/model";
import {
  DataTable,
  type DataTableColumn,
  DetailList,
  DetailRow,
} from "@yuhuanowo/yunui/patterns";
import {
  ArrowLeft,
  FlaskConical,
  ListChecks,
  Plus,
  RefreshCw,
} from "lucide-react";
import { requestJsonAsCaller, type Connection } from "./api";
import { has, t, tr } from "./i18n/index.ts";
import { dateTime, number, requestTime } from "./i18n/format.ts";
import {
  listQuality,
  qualityFileErrors,
  type QualityRow as Row,
} from "./quality-api.ts";
import { StatusDot, type StatusTone } from "./StatusDot";
import { tableLabels } from "./data-table-labels";

const TONES: Record<string, StatusTone> = {
  queued: "queued",
  in_progress: "running",
  completed: "done",
  pass: "done",
  canceled: "cancelled",
  error: "prefill",
};
function Status({ status }: { status?: string }) {
  if (!status) return <span className="text-muted-foreground">—</span>;
  // i18n-keys: qa.eval.status.
  const word = has(`qa.eval.status.${status}`)
    ? tr(`qa.eval.status.${status}`)
    : status;
  return (
    <span className="inline-flex items-center gap-2 whitespace-nowrap text-sm">
      <StatusDot tone={TONES[status] ?? "failed"} label={word} />
      {word}
    </span>
  );
}
const display = (value: unknown): string => {
  if (typeof value === "string") return value;
  if (value == null) return "—";
  if (
    Array.isArray(value) &&
    value.every(
      (part) =>
        part && typeof part === "object" && typeof part.content === "string",
    )
  )
    return value.map((part) => part.content).join("\n\n");
  return JSON.stringify(value, null, 2);
};
const message = (e: unknown) => (e instanceof Error ? e.message : String(e));
const at = (id: string, runId?: string) =>
  `/evals/${encodeURIComponent(id)}${runId ? `/runs/${encodeURIComponent(runId)}` : ""}`;
/** The columns of both lists: an evaluation's runs, or the evaluations. */
function columns({
  runs,
  name,
  status,
  figure,
}: {
  runs: boolean;
  name: (row: Row) => string;
  status: (row: Row) => string | undefined;
  figure: (row: Row) => ReactNode;
}): DataTableColumn<Row>[] {
  return [
    {
      id: "name",
      header: t("qa.eval.name"),
      resizable: false,
      minWidth: 100,
      cell: (row) => (
        <span className="block truncate font-medium" title={name(row)}>
          {name(row)}
        </span>
      ),
    },
    {
      id: "status",
      header: t(runs ? "qa.eval.state" : "qa.eval.latest"),
      width: "content",
      cell: (row) => <Status status={status(row)} />,
    },
    {
      id: "figure",
      header: t(runs ? "qa.eval.passed" : "qa.eval.runs"),
      width: "content",
      align: "right",
      // a phone gives the room to the name of an evaluation
      hideBelow: runs ? undefined : 480,
      cell: (row) => (
        <span className="font-mono tabular-nums">{figure(row)}</span>
      ),
    },
    {
      id: "created",
      header: t("qa.eval.created"),
      width: "content",
      align: "right",
      hideBelow: 640,
      cell: (row) =>
        typeof row.created_at === "number" ? (
          <span
            className="whitespace-nowrap tabular-nums text-muted-foreground"
            title={dateTime(row.created_at * 1000)}
          >
            {requestTime(row.created_at * 1000)}
          </span>
        ) : (
          "—"
        ),
    },
  ];
}

/** Create an evaluation, or start a run of one, from a JSON file that is checked before it is sent. */
function Upload({
  path,
  connection,
  onSent,
  onClose,
  run,
}: {
  path: string;
  connection: Connection;
  onSent: () => void;
  onClose: () => void;
  run: boolean;
}) {
  const [file, setFile] = useState<File>(),
    [body, setBody] = useState<Record<string, unknown>>(),
    [error, setError] = useState(""),
    [sending, setSending] = useState(false);
  async function choose(f?: File) {
    if (!f) return;
    setFile(f);
    setBody(undefined);
    setError("");
    try {
      const value: unknown = JSON.parse(await f.text());
      if (!value || typeof value !== "object" || Array.isArray(value))
        return setError(t("qa.eval.notObject"));
      const obj = value as Record<string, unknown>,
        problems = qualityFileErrors(obj, run);
      if (problems.length)
        setError(t("qa.eval.invalid", { fields: problems.join(", ") }));
      else setBody(obj);
    } catch (e) {
      setError(message(e));
    }
  }
  async function send() {
    setSending(true);
    try {
      await requestJsonAsCaller(connection, path, { method: "POST", body });
      onSent();
    } catch (e) {
      setError(message(e));
      setSending(false);
    }
  }
  return (
    <Dialog open onOpenChange={(open) => !open && onClose()}>
      <DialogContent className="max-w-lg" data-testid="eval-upload">
        <DialogTitle>
          {t(run ? "qa.eval.runNew" : "qa.eval.create")}
        </DialogTitle>
        <DialogDescription>
          {t(run ? "qa.eval.runHint" : "qa.eval.createHint")}
        </DialogDescription>
        <div className="mt-4 space-y-4">
          <FileDropzone
            accept="application/json,.json"
            onFiles={(files) => void choose(files[0])}
            label={
              <span className="break-all">
                {file ? file.name : t("qa.eval.choose")}
              </span>
            }
            hint={
              body
                ? t("qa.eval.valid")
                : file
                  ? undefined
                  : t(run ? "qa.eval.runFields" : "qa.eval.createFields")
            }
          />
          {error && <Alert variant="error">{error}</Alert>}
          <div className="flex flex-wrap items-center justify-end gap-2">
            <Button size="sm" variant="ghost" className="-ml-3 mr-auto" asChild>
              <a
                href="/console/#/docs/api/evals"
                target="_blank"
                rel="noreferrer"
              >
                {t("qa.eval.guide")}
              </a>
            </Button>
            <Button size="sm" variant="secondary" onClick={onClose}>
              {t("settings.admin.cancel")}
            </Button>
            <Button
              size="sm"
              disabled={!body || sending}
              onClick={() => void send()}
            >
              {t("qa.eval.send")}
            </Button>
          </div>
        </div>
      </DialogContent>
    </Dialog>
  );
}

/** One part of an answer (question, expected, got): a long one is cut until it is opened. */
function Part({ label, value }: { label: string; value: unknown }) {
  return (
    <DetailRow
      mono={false}
      label={label}
      value={<span className="whitespace-pre-wrap">{display(value)}</span>}
      maxLines={4}
      title={display(value)}
      labels={{
        showAll: t("qa.eval.more"),
        showLess: t("qa.eval.less"),
      }}
    />
  );
}

/** What one run answered: the counts, and every answer that did not pass. */
function Results({
  run,
  items,
  failed,
}: {
  run: Row;
  items: Row[] | null;
  /** The answers could not be read: the page says why above. */
  failed: boolean;
}) {
  const counts = run.result_counts ?? {},
    wrong = items?.filter((i) => i.status !== "pass");
  return (
    <SectionCard
      icon={<ListChecks />}
      title={t("qa.eval.results")}
      description={run.name || run.id}
      data-testid="quality-results"
    >
      <SegmentedBar
        legend
        height={6}
        label={t("qa.eval.results")}
        formatValue={(v) => number(v, 0)}
        segments={(
          [
            ["pass", "passed", "success"],
            ["fail", "failed", "error"],
            ["error", "errored", "warning"],
          ] as const
        ).map(([key, count, tone]) => ({
          label: tr(`qa.eval.status.${key}`),
          value: counts[count] ?? 0,
          tone,
        }))}
      />
      {!wrong ? (
        failed ? null : (
          <StateMessage status="loading" size="line" title={t("qa.loading")} />
        )
      ) : (
        <RecordList className="-mx-3 mt-2">
          {wrong.map((i) => {
            const sample = (i.sample ?? {}) as Record<string, unknown>,
              row = (i.datasource_item ?? {}) as Record<string, unknown>;
            return (
              <RecordRow
                key={i.id}
                title={<span className="font-mono">{i.id}</span>}
                badges={<Status status={i.status} />}
                defaultOpen
                detail={
                  <DetailList className="min-w-0">
                    <Part
                      label={t("qa.eval.input")}
                      value={sample.input ?? row.input ?? row.question}
                    />
                    <Part
                      label={t("qa.eval.expected")}
                      value={row.expected ?? row.reference ?? row.answer}
                    />
                    <Part
                      label={t("qa.eval.got")}
                      value={sample.output ?? sample.error}
                    />
                  </DetailList>
                }
              />
            );
          })}
        </RecordList>
      )}
    </SectionCard>
  );
}

/** Evaluations of the OpenAI Evals API: the list, one evaluation with its runs, and what a run answered. */
export default function Quality({ connection }: { connection: Connection }) {
  const [evals, setEvals] = useState<Row[]>([]),
    [summaries, setSummaries] = useState<Record<string, Row[]>>({}),
    [items, setItems] = useState<Row[] | null>(null),
    [selected, setSelected] = useState<string | null>(null),
    [run, setRun] = useState<string | null>(null),
    [error, setError] = useState(""),
    [loading, setLoading] = useState(true),
    [version, setVersion] = useState(0),
    [uploading, setUploading] = useState(false);
  const refresh = () => setVersion((n) => n + 1),
    fail = (e: unknown) => setError(message(e));
  useEffect(() => {
    setSelected(null);
    setRun(null);
    setEvals([]);
    setSummaries({});
  }, [connection.baseUrl, connection.token]);
  useEffect(() => {
    let live = true;
    setLoading(true);
    setError("");
    listQuality(connection, "/evals")
      .then(async (rows) => {
        const pairs = await Promise.all(
          rows.map(
            async (e) =>
              [
                e.id,
                (await listQuality(connection, `${at(e.id)}/runs`)).sort(
                  (a, b) =>
                    Number(b.created_at ?? 0) - Number(a.created_at ?? 0),
                ),
              ] as const,
          ),
        );
        if (live) {
          setEvals(rows);
          setSummaries(Object.fromEntries(pairs));
        }
      })
      .catch((e) => {
        if (live) fail(e);
      })
      .finally(() => {
        if (live) setLoading(false);
      });
    return () => {
      live = false;
    };
  }, [connection.baseUrl, connection.token, version]);
  useEffect(() => {
    let live = true;
    setItems(null);
    if (selected && run)
      listQuality(connection, `${at(selected, run)}/output_items`)
        .then((r) => {
          if (live) setItems(r);
        })
        .catch((e) => {
          if (live) fail(e);
        });
    return () => {
      live = false;
    };
  }, [connection.baseUrl, connection.token, selected, run, version]);
  async function act(path: string, method: "POST" | "DELETE") {
    const stop = method === "POST";
    const sure = await confirm({
      variant: "warning",
      title: t(stop ? "qa.eval.confirmCancel" : "qa.eval.confirmDelete"),
      message: t(stop ? "qa.eval.cancelNote" : "qa.eval.deleteNote"),
      confirmText: t(stop ? "qa.eval.cancel" : "qa.eval.delete"),
      cancelText: t("settings.admin.cancel"),
    });
    if (!sure) return;
    try {
      await requestJsonAsCaller(connection, path, { method });
      if (method === "DELETE" && selected) {
        if (path === at(selected)) setSelected(null);
        if (path === at(selected) || (run && path === at(selected, run)))
          setRun(null);
      }
      setError("");
      refresh();
    } catch (e) {
      fail(e);
    }
  }
  const rowName = (row: Row) =>
      row.name || (selected ? row.id : t("qa.eval.unnamed")),
    current = evals.find((e) => e.id === selected),
    runs = selected ? (summaries[selected] ?? []) : [],
    shownRun = runs.find((r) => r.id === run),
    empty = !(selected ? runs : evals).length,
    add = (
      <Button size="sm" onClick={() => setUploading(true)}>
        <Plus size={14} />
        {t(selected ? "qa.eval.runNew" : "qa.eval.create")}
      </Button>
    );
  return (
    <div className="space-y-6" data-testid="quality-page">
      {uploading && (
        <Upload
          connection={connection}
          path={selected ? `${at(selected)}/runs` : "/evals"}
          run={!!selected}
          onClose={() => setUploading(false)}
          onSent={() => {
            setUploading(false);
            refresh();
          }}
        />
      )}
      <section>
        <GroupLabel
          as="h2"
          title={
            selected
              ? current?.name || t("qa.eval.unnamed")
              : t("qa.eval.title")
          }
          description={
            selected ? <IDBadge text={selected} /> : t("qa.eval.description")
          }
          action={
            <div className="flex items-center gap-2">
              {selected && (
                <Button
                  size="sm"
                  variant="ghost"
                  onClick={() => {
                    setSelected(null);
                    setRun(null);
                  }}
                >
                  <ArrowLeft size={14} />
                  {t("qa.eval.back")}
                </Button>
              )}
              <IconButton
                size="sm"
                label={t("diagnostics.action.refresh")}
                icon={<RefreshCw />}
                disabled={loading}
                onClick={refresh}
              />
              {!empty && add}
            </div>
          }
        />
        {error ? (
          <Alert variant="error">{error}</Alert>
        ) : empty ? (
          loading ? (
            <StateMessage
              status="loading"
              size="line"
              title={t("qa.loading")}
            />
          ) : (
            <EmptyState
              size="inline"
              title={t(selected ? "qa.eval.noRuns" : "qa.eval.empty")}
              action={add}
            />
          )
        ) : (
          <DataTable
            label={t(selected ? "qa.eval.runs" : "qa.eval.title")}
            labels={tableLabels()}
            columnMenu={false}
            rows={selected ? runs : evals}
            rowId={(row) => row.id}
            rowLabel={rowName}
            activeRow={run ?? undefined}
            onRowClick={(row) =>
              selected ? setRun(row.id) : setSelected(row.id)
            }
            columns={columns({
              runs: !!selected,
              name: rowName,
              status: (row) =>
                selected ? row.status : summaries[row.id]?.[0]?.status,
              figure: (row) => {
                if (!selected) return number(summaries[row.id]?.length ?? 0, 0);
                const c = row.result_counts ?? {},
                  total = (c.passed ?? 0) + (c.failed ?? 0) + (c.errored ?? 0);
                return total
                  ? `${number(c.passed ?? 0, 0)} / ${number(total, 0)}`
                  : "—";
              },
            })}
            rowMenu={(row) => (
              <>
                {selected &&
                  ["queued", "in_progress"].includes(row.status ?? "") && (
                    <DropdownMenuItem
                      onSelect={() =>
                        void act(`${at(selected, row.id)}/cancel`, "POST")
                      }
                    >
                      {t("qa.eval.cancel")}
                    </DropdownMenuItem>
                  )}
                <DropdownMenuItem
                  className="text-error"
                  onSelect={() =>
                    void act(
                      selected ? at(selected, row.id) : at(row.id),
                      "DELETE",
                    )
                  }
                >
                  {t("qa.eval.delete")}
                </DropdownMenuItem>
              </>
            )}
          />
        )}
      </section>
      {shownRun && <Results run={shownRun} items={items} failed={!!error} />}
    </div>
  );
}
