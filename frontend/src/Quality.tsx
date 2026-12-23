import { useEffect, useState } from "react";
import { Button, Card, ConfirmModal, Input } from "@yuhuanowo/yunui";
import { requestJsonAsCaller, type Connection } from "./api";
import { has, t, tr } from "./i18n/index.ts";
const statusLabel = (status: string | undefined) =>
  status && has(`diagnostics.quality.status.${status}`)
    ? tr(`diagnostics.quality.status.${status}`)
    : (status ?? "—");

import { listQuality, type QualityRow as Row } from "./quality-api.ts";

export default function Quality({ connection }: { connection: Connection }) {
  const [evals, setEvals] = useState<Row[]>([]),
    [runs, setRuns] = useState<Row[]>([]),
    [items, setItems] = useState<Row[]>([]);
  const [selected, setSelected] = useState<string | null>(null),
    [run, setRun] = useState<string | null>(null);
  const [error, setError] = useState(""),
    [version, setVersion] = useState(0);
  const [confirm, setConfirm] = useState<{
    path: string;
    method: "POST" | "DELETE";
  } | null>(null);
  const refresh = () => setVersion((n) => n + 1);
  const fail = (e: unknown) =>
    setError(e instanceof Error ? e.message : String(e));
  useEffect(() => {
    let live = true;
    setError("");
    listQuality(connection, "/evals")
      .then((r) => {
        if (live) setEvals(r);
      })
      .catch((e) => {
        if (live) fail(e);
      });
    return () => {
      live = false;
    };
  }, [connection.baseUrl, connection.token, version]);
  useEffect(() => {
    let live = true;
    setRuns([]);
    setRun(null);
    setItems([]);
    if (selected)
      listQuality(connection, `/evals/${encodeURIComponent(selected)}/runs`)
        .then((r) => {
          if (live) setRuns(r);
        })
        .catch((e) => {
          if (live) fail(e);
        });
    return () => {
      live = false;
    };
  }, [connection.baseUrl, connection.token, selected, version]);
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
        .catch((e) => {
          if (live) fail(e);
        });
    return () => {
      live = false;
    };
  }, [connection.baseUrl, connection.token, selected, run, version]);
  async function upload(file: File | undefined, path: string) {
    if (!file) return;
    try {
      const body: unknown = JSON.parse(await file.text());
      await requestJsonAsCaller(connection, path, { method: "POST", body });
      setError("");
      refresh();
    } catch (e) {
      fail(e);
    }
  }
  async function act() {
    if (!confirm) return;
    const action = confirm;
    setConfirm(null);
    try {
      await requestJsonAsCaller(connection, action.path, {
        method: action.method,
      });
      setError("");
      refresh();
    } catch (e) {
      fail(e);
    }
  }
  const base = selected ? `/evals/${encodeURIComponent(selected)}` : "";
  const runBase = run ? `${base}/runs/${encodeURIComponent(run)}` : "";
  const current = runs.find((r) => r.id === run);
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
      {error && (
        <p role="alert" className="text-sm text-warning">
          {error}
        </p>
      )}
      <Card className="space-y-3 p-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h3>{t("diagnostics.quality.evaluations")}</h3>
          <Button onClick={refresh}>{t("diagnostics.action.refresh")}</Button>
        </div>
        <label className="block text-sm">
          {t("diagnostics.quality.createFile")}
          <span className="block text-xs text-muted-foreground">
            {t("diagnostics.quality.createHint")}
          </span>
          <Input
            type="file"
            accept="application/json,.json"
            onChange={(e) => {
              void upload(e.target.files?.[0], "/evals");
              e.target.value = "";
            }}
          />
        </label>
        {evals.map((e) => (
          <div key={e.id} className="flex flex-wrap items-center gap-2">
            <Button onClick={() => setSelected(e.id)}>{e.name || e.id}</Button>
            <span className="break-all text-xs text-muted-foreground">
              {e.id}
            </span>
            <Button
              onClick={() =>
                setConfirm({
                  path: `/evals/${encodeURIComponent(e.id)}`,
                  method: "DELETE",
                })
              }
            >
              {t("diagnostics.quality.delete")}
            </Button>
          </div>
        ))}
        {!evals.length && (
          <p className="text-sm text-muted-foreground">
            {t("diagnostics.quality.empty")}
          </p>
        )}
      </Card>
      {selected && (
        <Card className="space-y-3 p-4">
          <h3>{t("diagnostics.quality.runs")}</h3>
          <label className="block text-sm">
            {t("diagnostics.quality.runFile")}
            <span className="block text-xs text-muted-foreground">
              {t("diagnostics.quality.runHint")}
            </span>
            <Input
              type="file"
              accept="application/json,.json"
              onChange={(e) => {
                void upload(e.target.files?.[0], `${base}/runs`);
                e.target.value = "";
              }}
            />
          </label>
          {runs.map((r) => (
            <div key={r.id} className="flex flex-wrap items-center gap-2">
              <Button onClick={() => setRun(r.id)}>{r.name || r.id}</Button>
              <span>{statusLabel(r.status)}</span>
              {["queued", "in_progress"].includes(r.status ?? "") && (
                <Button
                  onClick={() =>
                    setConfirm({
                      path: `${base}/runs/${encodeURIComponent(r.id)}/cancel`,
                      method: "POST",
                    })
                  }
                >
                  {t("diagnostics.quality.cancel")}
                </Button>
              )}
              <Button
                onClick={() =>
                  setConfirm({
                    path: `${base}/runs/${encodeURIComponent(r.id)}`,
                    method: "DELETE",
                  })
                }
              >
                {t("diagnostics.quality.delete")}
              </Button>
            </div>
          ))}
        </Card>
      )}
      {run && (
        <Card className="space-y-3 p-4">
          <h3>{t("diagnostics.quality.results")}</h3>
          <p>
            {t("diagnostics.quality.counts", {
              passed: current?.result_counts?.passed ?? "—",
              failed: current?.result_counts?.failed ?? "—",
              errors: current?.result_counts?.errored ?? "—",
            })}
          </p>
          {items
            .filter((i) => i.status !== "pass")
            .map((i) => (
              <details key={i.id}>
                <summary className="break-all">
                  {statusLabel(i.status)}: {i.id}
                </summary>
                <pre className="overflow-auto whitespace-pre-wrap break-words text-xs">
                  {JSON.stringify(i, null, 2)}
                </pre>
              </details>
            ))}
        </Card>
      )}
    </div>
  );
}
