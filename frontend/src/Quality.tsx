import { useEffect, useState, type ReactNode } from "react";
import {
  Alert,
  Button,
  ConfirmModal,
  Dialog,
  DialogContent,
  DialogDescription,
  DialogTitle,
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuTrigger,
  EmptyState,
  FileDropzone,
  SegmentedBar,
  Table,
  Tbody,
  Td,
  Th,
  Thead,
  Tr,
} from "@yuhuanowo/yunui";
import { IDBadge } from "@yuhuanowo/yunui/model";
import {
  ArrowLeft,
  FlaskConical,
  ListChecks,
  MoreHorizontal,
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
import { ENTITY_CELL, NUM_CELL, TABLE_CLASS } from "./table-parts";
import { SectionCard } from "./ui";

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
const HEAD = "w-[1%] whitespace-nowrap";

/** One row of either list: the name opens it, the menu at its end cancels or deletes. */
function ItemRow({
  row,
  name,
  selected,
  status,
  figure,
  wideFigure,
  onOpen,
  onCancel,
  onDelete,
}: {
  row: Row;
  name: string;
  selected?: boolean;
  status?: string;
  figure: ReactNode;
  /** A phone leaves the figure out where the name needs the room. */
  wideFigure?: boolean;
  onOpen: () => void;
  onCancel?: () => void;
  onDelete: () => void;
}) {
  return (
    <Tr
      className="cursor-pointer"
      data-state={selected ? "selected" : undefined}
      onClick={onOpen}
    >
      <Td className={ENTITY_CELL}>
        <Button
          variant="link"
          className="h-auto w-full min-w-0 justify-start p-0 text-sm font-medium bg-none! hover:no-underline!"
          title={name}
        >
          <span className="text-left max-sm:line-clamp-2 max-sm:whitespace-normal sm:truncate">
            {name}
          </span>
        </Button>
      </Td>
      <Td>
        <Status status={status} />
      </Td>
      <Td className={`${NUM_CELL} ${wideFigure ? "max-sm:hidden" : ""}`}>
        {figure}
      </Td>
      <Td className="hidden whitespace-nowrap text-right tabular-nums text-muted-foreground md:table-cell">
        {typeof row.created_at === "number" ? (
          <span title={dateTime(row.created_at * 1000)}>
            {requestTime(row.created_at * 1000)}
          </span>
        ) : (
          "—"
        )}
      </Td>
      <Td className="w-px" onClick={(e) => e.stopPropagation()}>
        <DropdownMenu>
          <DropdownMenuTrigger asChild>
            <Button
              variant="ghost"
              size="icon"
              className="h-8 w-8"
              aria-label={t("requests.list.moreActions")}
            >
              <MoreHorizontal size={16} />
            </Button>
          </DropdownMenuTrigger>
          <DropdownMenuContent align="end">
            {onCancel && (
              <DropdownMenuItem onSelect={onCancel}>
                {t("qa.eval.cancel")}
              </DropdownMenuItem>
            )}
            <DropdownMenuItem className="text-error" onSelect={onDelete}>
              {t("qa.eval.delete")}
            </DropdownMenuItem>
          </DropdownMenuContent>
        </DropdownMenu>
      </Td>
    </Tr>
  );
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
            <Button
              size="sm"
              variant="ghost"
              className="-ml-3 mr-auto min-h-[34px]"
              asChild
            >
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

/** One part of an answer (question, expected, got): a long one shows its beginning until it is opened. */
function Part({ label, value }: { label: string; value: unknown }) {
  const [open, setOpen] = useState(false);
  const text = display(value),
    long = text.length > 300;
  return (
    <div className="grid gap-x-4 sm:grid-cols-[4.5rem_minmax(0,1fr)]">
      <dt className="text-xs leading-5 text-muted-foreground">{label}</dt>
      <dd className="min-w-0">
        <p className="whitespace-pre-wrap break-words">
          {long && !open ? `${text.slice(0, 300)}…` : text}
        </p>
        {long && (
          <Button
            variant="link"
            className="h-auto p-0 text-xs text-muted-foreground bg-none!"
            aria-expanded={open}
            onClick={() => setOpen((v) => !v)}
          >
            {t(open ? "qa.eval.less" : "qa.eval.more")}
          </Button>
        )}
      </dd>
    </div>
  );
}

/** What one run answered: the counts, and every answer that did not pass. */
function Results({ run, items }: { run: Row; items: Row[] | null }) {
  const counts = run.result_counts ?? {},
    wrong = items?.filter((i) => i.status !== "pass");
  return (
    <SectionCard
      icon={ListChecks}
      title={t("qa.eval.results")}
      description={run.name || run.id}
      data-testid="quality-results"
    >
      <SegmentedBar
        legend
        className="[&_.yunui-legend-value]:min-w-0!"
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
        <p role="status" className="pt-4 text-sm text-muted-foreground">
          {t("qa.loading")}
        </p>
      ) : (
        <ul className="mt-2 divide-y divide-border">
          {wrong.map((i) => {
            const sample = (i.sample ?? {}) as Record<string, unknown>,
              row = (i.datasource_item ?? {}) as Record<string, unknown>;
            return (
              <li
                key={i.id}
                className="gap-4 space-y-2 py-4 text-sm last:pb-0 sm:flex sm:space-y-0"
              >
                <div className="sm:w-20">
                  <Status status={i.status} />
                </div>
                <dl className="min-w-0 flex-1 space-y-2">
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
                </dl>
              </li>
            );
          })}
        </ul>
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
    [uploading, setUploading] = useState(false),
    [confirm, setConfirm] = useState<{
      path: string;
      method: "POST" | "DELETE";
    } | null>(null);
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
  async function act() {
    if (!confirm) return;
    const { path, method } = confirm;
    setConfirm(null);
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
  const current = evals.find((e) => e.id === selected),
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
      <ConfirmModal
        isOpen={confirm !== null}
        variant="warning"
        title={t(
          confirm?.method === "POST"
            ? "qa.eval.confirmCancel"
            : "qa.eval.confirmDelete",
        )}
        message={t(
          confirm?.method === "POST"
            ? "qa.eval.cancelNote"
            : "qa.eval.deleteNote",
        )}
        confirmText={t(
          confirm?.method === "POST" ? "qa.eval.cancel" : "qa.eval.delete",
        )}
        cancelText={t("settings.admin.cancel")}
        onConfirm={() => void act()}
        onClose={() => setConfirm(null)}
      />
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
      <SectionCard
        icon={FlaskConical}
        title={
          selected ? current?.name || t("qa.eval.unnamed") : t("qa.eval.title")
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
            <Button
              size="icon"
              variant="ghost"
              className="h-8 w-8"
              aria-label={t("diagnostics.action.refresh")}
              title={t("diagnostics.action.refresh")}
              disabled={loading}
              onClick={refresh}
            >
              <RefreshCw size={14} />
            </Button>
            {!empty && add}
          </div>
        }
      >
        {error ? (
          <Alert variant="error">{error}</Alert>
        ) : empty ? (
          loading ? (
            <p role="status" className="text-sm text-muted-foreground">
              {t("qa.loading")}
            </p>
          ) : (
            <EmptyState
              size="inline"
              title={t(selected ? "qa.eval.noRuns" : "qa.eval.empty")}
              action={add}
            />
          )
        ) : (
          <Table
            scrollLabel={t(selected ? "qa.eval.runs" : "qa.eval.title")}
            className={TABLE_CLASS}
          >
            <Thead>
              <Tr>
                <Th className="w-full">{t("qa.eval.name")}</Th>
                <Th className={HEAD}>
                  {t(selected ? "qa.eval.state" : "qa.eval.latest")}
                </Th>
                <Th
                  className={`${HEAD} ${selected ? "" : "max-sm:hidden"}`}
                  align="right"
                >
                  {t(selected ? "qa.eval.passed" : "qa.eval.runs")}
                </Th>
                <Th className={`${HEAD} hidden md:table-cell`} align="right">
                  {t("qa.eval.created")}
                </Th>
                <Th className="w-px" />
              </Tr>
            </Thead>
            <Tbody>
              {selected
                ? runs.map((r) => {
                    const c = r.result_counts ?? {},
                      total =
                        (c.passed ?? 0) + (c.failed ?? 0) + (c.errored ?? 0);
                    return (
                      <ItemRow
                        key={r.id}
                        row={r}
                        name={r.name || r.id}
                        selected={r.id === run}
                        status={r.status}
                        figure={
                          total
                            ? `${number(c.passed ?? 0, 0)} / ${number(total, 0)}`
                            : "—"
                        }
                        onOpen={() => setRun(r.id)}
                        onCancel={
                          ["queued", "in_progress"].includes(r.status ?? "")
                            ? () =>
                                setConfirm({
                                  path: `${at(selected, r.id)}/cancel`,
                                  method: "POST",
                                })
                            : undefined
                        }
                        onDelete={() =>
                          setConfirm({
                            path: at(selected, r.id),
                            method: "DELETE",
                          })
                        }
                      />
                    );
                  })
                : evals.map((e) => (
                    <ItemRow
                      key={e.id}
                      row={e}
                      name={e.name || t("qa.eval.unnamed")}
                      status={summaries[e.id]?.[0]?.status}
                      wideFigure
                      figure={number(summaries[e.id]?.length ?? 0, 0)}
                      onOpen={() => setSelected(e.id)}
                      onDelete={() =>
                        setConfirm({ path: at(e.id), method: "DELETE" })
                      }
                    />
                  ))}
            </Tbody>
          </Table>
        )}
      </SectionCard>
      {shownRun && <Results run={shownRun} items={items} />}
    </div>
  );
}
