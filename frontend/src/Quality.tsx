import { useEffect, useState } from "react";
import {
  Badge,
  Button,
  Card,
  ConfirmModal,
  FileDropzone,
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuTrigger,
} from "@yuhuanowo/yunui";
import { MoreHorizontal } from "lucide-react";
import { requestJsonAsCaller, type Connection } from "./api";
import { has, t, tr } from "./i18n/index.ts";
import { dateTime } from "./i18n/format.ts";
import {
  listQuality,
  qualityFileErrors,
  type QualityRow as Row,
} from "./quality-api.ts";

const statusLabel = (status?: string) =>
  status && has(`diagnostics.quality.status.${status}`)
    ? tr(`diagnostics.quality.status.${status}`)
    : (status ?? "—");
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
const date = (value: unknown) =>
  typeof value === "number" ? dateTime(value * 1000) : "—";
function Menu({
  onDelete,
  onCancel,
}: {
  onDelete: () => void;
  onCancel?: () => void;
}) {
  return (
    <DropdownMenu>
      <DropdownMenuTrigger asChild>
        <Button
          variant="ghost"
          size="icon"
          aria-label={t("requests.list.moreActions")}
        >
          <MoreHorizontal size={16} />
        </Button>
      </DropdownMenuTrigger>
      <DropdownMenuContent align="end">
        {onCancel && (
          <DropdownMenuItem onSelect={onCancel}>
            {t("diagnostics.quality.cancel")}
          </DropdownMenuItem>
        )}
        <DropdownMenuItem className="text-error" onSelect={onDelete}>
          {t("diagnostics.quality.delete")}
        </DropdownMenuItem>
      </DropdownMenuContent>
    </DropdownMenu>
  );
}
function Upload({
  path,
  connection,
  refresh,
  run,
}: {
  path: string;
  connection: Connection;
  refresh: () => void;
  run?: boolean;
}) {
  const [file, setFile] = useState<File>(),
    [body, setBody] = useState<Record<string, unknown>>(),
    [errors, setErrors] = useState<string[]>([]),
    [sending, setSending] = useState(false);
  async function choose(f?: File) {
    setFile(f);
    setBody(undefined);
    setErrors([]);
    if (!f) return;
    try {
      const value: unknown = JSON.parse(await f.text());
      if (!value || typeof value !== "object" || Array.isArray(value))
        throw new Error("JSON: expected an object");
      const obj = value as Record<string, unknown>,
        problems = qualityFileErrors(obj, !!run);
      setErrors(problems);
      if (!problems.length) setBody(obj);
    } catch (e) {
      setErrors([e instanceof Error ? e.message : String(e)]);
    }
  }
  async function send() {
    if (!body) return;
    setSending(true);
    try {
      await requestJsonAsCaller(connection, path, { method: "POST", body });
      setFile(undefined);
      setBody(undefined);
      refresh();
    } catch (e) {
      setErrors([e instanceof Error ? e.message : String(e)]);
    } finally {
      setSending(false);
    }
  }
  return (
    <div
      className="rounded-lg border border-dashed border-[var(--border-hairline)] p-4 space-y-2"
      onDragOver={(e) => e.preventDefault()}
      onDrop={(e) => {
        e.preventDefault();
        void choose(e.dataTransfer.files[0]);
      }}
    >
      <p className="text-sm font-medium">
        {t(
          run
            ? "diagnostics.quality.runFile"
            : "diagnostics.quality.createFile",
        )}
      </p>
      <p className="text-xs text-muted-foreground">
        {t(
          run
            ? "diagnostics.quality.runHint"
            : "diagnostics.quality.createHint",
        )}
      </p>
      <div className="flex flex-wrap items-center gap-2">
        <FileDropzone
          accept="application/json,.json"
          onFiles={(files) => void choose(files[0])}
          className="w-auto min-h-0 flex-row !border-solid !border-[var(--border-hairline)] px-3 py-1 text-sm"
        >
          {t("diagnostics.quality.choose")}
        </FileDropzone>
        {file && (
          <span className="text-xs text-muted-foreground">
            {file.name} · {(file.size / 1024).toFixed(1)} KB
          </span>
        )}
        {body && (
          <span className="text-xs text-success">
            ✓ {t("diagnostics.quality.valid")}
          </span>
        )}
        {body && (
          <Button size="sm" disabled={sending} onClick={() => void send()}>
            {t("diagnostics.quality.send")}
          </Button>
        )}
      </div>
      {errors.map((e) => (
        <p key={e} role="alert" className="text-xs text-error">
          {e}: {t("diagnostics.quality.invalid")}
        </p>
      ))}
      <a
        className="text-xs text-primary underline"
        href="/console/#/docs/api/evals"
        target="_blank"
        rel="noreferrer"
      >
        {t("diagnostics.quality.guide")}
      </a>
    </div>
  );
}
export default function Quality({ connection }: { connection: Connection }) {
  const [evals, setEvals] = useState<Row[]>([]),
    [summaries, setSummaries] = useState<Record<string, Row[]>>({}),
    [items, setItems] = useState<Row[]>([]),
    [selected, setSelected] = useState<string | null>(null),
    [run, setRun] = useState<string | null>(null),
    [error, setError] = useState(""),
    [loading, setLoading] = useState(true),
    [version, setVersion] = useState(0),
    [confirm, setConfirm] = useState<{
      path: string;
      method: "POST" | "DELETE";
    } | null>(null);
  const refresh = () => setVersion((n) => n + 1),
    fail = (e: unknown) => setError(e instanceof Error ? e.message : String(e));
  useEffect(() => {
    setSelected(null);
    setRun(null);
    setEvals([]);
    setSummaries({});
    setItems([]);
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
                (
                  await listQuality(
                    connection,
                    `/evals/${encodeURIComponent(e.id)}/runs`,
                  )
                ).sort(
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
    setItems([]);
    if (selected && run)
      listQuality(
        connection,
        `/evals/${encodeURIComponent(selected)}/runs/${encodeURIComponent(run)}/output_items`,
      )
        .then((r) => {
          if (live) setItems(r);
        })
        .catch(fail);
    return () => {
      live = false;
    };
  }, [connection.baseUrl, connection.token, selected, run, version]);
  async function act() {
    if (!confirm) return;
    const action = confirm;
    setConfirm(null);
    try {
      await requestJsonAsCaller(connection, action.path, {
        method: action.method,
      });
      if (action.method === "DELETE") {
        if (
          selected &&
          action.path === `/evals/${encodeURIComponent(selected)}`
        ) {
          setSelected(null);
          setRun(null);
        } else if (
          selected &&
          run &&
          action.path ===
            `/evals/${encodeURIComponent(selected)}/runs/${encodeURIComponent(run)}`
        )
          setRun(null);
      }
      setError("");
      refresh();
    } catch (e) {
      fail(e);
    }
  }
  const base = selected ? `/evals/${encodeURIComponent(selected)}` : "",
    runs = selected ? (summaries[selected] ?? []) : [],
    current = runs.find((r) => r.id === run),
    counts = current?.result_counts,
    total =
      (counts?.passed ?? 0) + (counts?.failed ?? 0) + (counts?.errored ?? 0);
  return (
    <div className="space-y-4" data-testid="quality-page">
      <ConfirmModal
        isOpen={confirm !== null}
        variant="warning"
        title={t("diagnostics.quality.confirmTitle")}
        message={t(
          confirm?.method === "POST"
            ? "diagnostics.quality.confirmCancel"
            : "diagnostics.quality.confirmDelete",
        )}
        confirmText={t("diagnostics.quality.confirm")}
        cancelText={t("settings.admin.cancel")}
        onConfirm={() => void act()}
        onClose={() => setConfirm(null)}
      />
      <Card className="space-y-4 p-4">
        <div className="flex items-center justify-between">
          <h3>{t("diagnostics.quality.evaluations")}</h3>
          <Button onClick={refresh}>{t("diagnostics.action.refresh")}</Button>
        </div>
        <Upload connection={connection} path="/evals" refresh={refresh} />
        {error && (
          <p role="alert" className="text-sm text-error">
            {error}
          </p>
        )}
        {loading && (
          <p role="status" className="text-sm text-muted-foreground">
            {t("qa.loading")}
          </p>
        )}
        {!loading && !error && !evals.length && (
          <p className="text-sm text-muted-foreground">
            {t("diagnostics.quality.empty")}
          </p>
        )}
        <ul className="divide-y divide-[var(--border-hairline)]">
          {evals.map((e) => {
            const rs = summaries[e.id] ?? [];
            return (
              <li key={e.id} className="flex items-center gap-2 py-3">
                <Button
                  className="min-w-0 flex-1 text-left"
                  onClick={() => {
                    setSelected(e.id);
                    setRun(null);
                  }}
                >
                  <span className="block truncate text-sm font-medium">
                    {e.name || t("diagnostics.quality.unnamed")}
                  </span>
                  <span className="block text-xs text-muted-foreground">
                    {date(e.created_at)} ·{" "}
                    {t("diagnostics.quality.runCount", { count: rs.length })} ·{" "}
                    {statusLabel(rs[0]?.status)}
                  </span>
                </Button>
                <Menu
                  onDelete={() =>
                    setConfirm({
                      path: `/evals/${encodeURIComponent(e.id)}`,
                      method: "DELETE",
                    })
                  }
                />
              </li>
            );
          })}
        </ul>
      </Card>
      {selected && (
        <Card className="space-y-3 p-4">
          <h3>
            {evals.find((e) => e.id === selected)?.name ||
              t("diagnostics.quality.runs")}
          </h3>
          <p className="break-all text-xs text-muted-foreground">
            {selected}{" "}
            <Button
              variant="link"
              className="h-auto p-0 text-xs font-normal underline"
              onClick={() => void navigator.clipboard.writeText(selected)}
            >
              {t("diagnostics.quality.copy")}
            </Button>
          </p>
          <Upload
            connection={connection}
            path={`${base}/runs`}
            refresh={refresh}
            run
          />
          <ul className="divide-y divide-[var(--border-hairline)]">
            {runs.map((r) => (
              <li key={r.id} className="flex items-center gap-2 py-3">
                <Button
                  variant="ghost"
                  className="h-auto min-w-0 flex-1 justify-start whitespace-normal px-0 text-left text-sm font-normal"
                  onClick={() => setRun(r.id)}
                >
                  {r.name || date(r.created_at)}
                </Button>
                <Badge>{statusLabel(r.status)}</Badge>
                <Menu
                  onDelete={() =>
                    setConfirm({
                      path: `${base}/runs/${encodeURIComponent(r.id)}`,
                      method: "DELETE",
                    })
                  }
                  onCancel={
                    ["queued", "in_progress"].includes(r.status ?? "")
                      ? () =>
                          setConfirm({
                            path: `${base}/runs/${encodeURIComponent(r.id)}/cancel`,
                            method: "POST",
                          })
                      : undefined
                  }
                />
              </li>
            ))}
          </ul>
        </Card>
      )}
      {run && (
        <Card className="space-y-3 p-4" data-testid="quality-results">
          <div className="flex items-center gap-2">
            <h3>{t("diagnostics.quality.results")}</h3>
            <Badge>{statusLabel(current?.status)}</Badge>
          </div>
          <p className="text-sm">
            {t("diagnostics.quality.counts", {
              passed: counts?.passed ?? 0,
              failed: counts?.failed ?? 0,
              errors: counts?.errored ?? 0,
            })}
          </p>
          <div className="flex h-2 overflow-hidden rounded-full bg-muted">
            {total > 0 && (
              <>
                <div
                  style={{
                    backgroundColor: "var(--success)",
                    width: `${(100 * (counts?.passed ?? 0)) / total}%`,
                  }}
                />
                <div
                  style={{
                    backgroundColor: "var(--error)",
                    width: `${(100 * (counts?.failed ?? 0)) / total}%`,
                  }}
                />
                <div
                  style={{
                    backgroundColor: "var(--warning)",
                    width: `${(100 * (counts?.errored ?? 0)) / total}%`,
                  }}
                />
              </>
            )}
          </div>
          {items
            .filter((i) => i.status !== "pass")
            .map((i) => {
              const sample = (i.sample ?? {}) as Record<string, unknown>,
                row = (i.datasource_item ?? {}) as Record<string, unknown>;
              return (
                <div
                  key={i.id}
                  className="rounded-lg border border-[var(--border-hairline)] p-3"
                >
                  <Badge variant={i.status === "error" ? "warning" : "error"}>
                    {statusLabel(i.status)}
                  </Badge>
                  {[
                    ["input", sample.input ?? row.input ?? row.question],
                    ["expected", row.expected ?? row.reference ?? row.answer],
                    ["got", sample.output ?? sample.error],
                  ].map(([key, value]) => {
                    const text = display(value);
                    return (
                      <div key={String(key)} className="mt-2 text-sm">
                        <strong>{tr(`diagnostics.quality.${key}`)}</strong>
                        {text.length > 300 ? (
                          <details>
                            <summary className="cursor-pointer whitespace-pre-wrap break-words text-xs">
                              {text.slice(0, 300)}…
                            </summary>
                            <pre className="whitespace-pre-wrap break-words text-xs">
                              {text}
                            </pre>
                          </details>
                        ) : (
                          <pre className="whitespace-pre-wrap break-words text-xs">
                            {text}
                          </pre>
                        )}
                      </div>
                    );
                  })}
                </div>
              );
            })}
        </Card>
      )}
    </div>
  );
}
