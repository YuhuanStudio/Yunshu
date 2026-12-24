import { useEffect, useState } from "react";
import { Alert, ConfirmModal, EmptyState } from "@yuhuanowo/yunui";
import { requestJsonAsCaller, type Connection } from "./api.ts";
import { t } from "./i18n/index.ts";
import { dateTime, relative } from "./i18n/format.ts";
import { LibraryRow } from "./LibraryRow.tsx";
import { modelLabel } from "./ui.tsx";
import type { HistoryEntry } from "./playground-library.ts";
import { storedEntry, storedList } from "./stored-chats.ts";

export default function StoredChats({
  connection,
  onResume,
}: {
  connection: Connection;
  onResume: (entry: HistoryEntry) => void;
}) {
  const [rows, setRows] = useState<Record<string, unknown>[]>([]),
    [error, setError] = useState(""),
    [loading, setLoading] = useState(true),
    [admin, setAdmin] = useState(false),
    [version, setVersion] = useState(0),
    [deleting, setDeleting] = useState<string | null>(null);
  const fail = (e: unknown) =>
    setError(e instanceof Error ? e.message : String(e));
  useEffect(() => {
    let live = true;
    setLoading(true);
    setRows([]);
    setError("");
    setAdmin(false);
    requestJsonAsCaller(connection, "/yunshu/keys")
      .then(() => {
        if (live) setAdmin(true);
      })
      .catch(() => {});
    storedList(connection, "/chat/completions")
      .then(async (r) => {
        const enriched = await Promise.all(
          r.map(async (row) => {
            try {
              const messages = await storedList(
                connection,
                `/chat/completions/${encodeURIComponent(String(row.id))}/messages`,
              );
              return {
                ...row,
                title: messages.find((m) => m.role === "user")?.content,
              };
            } catch {
              return row;
            }
          }),
        );
        if (live) setRows(enriched);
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
  async function open(id: string) {
    try {
      const path = `/chat/completions/${encodeURIComponent(id)}`;
      const [completion, messages] = await Promise.all([
        requestJsonAsCaller<Record<string, unknown>>(connection, path),
        storedList(connection, `${path}/messages`),
      ]);
      onResume(storedEntry(completion, messages));
    } catch (e) {
      fail(e);
    }
  }
  async function remove() {
    if (!deleting) return;
    try {
      await requestJsonAsCaller(
        connection,
        `/chat/completions/${encodeURIComponent(deleting)}`,
        { method: "DELETE" },
      );
      setDeleting(null);
      setVersion((v) => v + 1);
    } catch (e) {
      setDeleting(null);
      fail(e);
    }
  }
  return (
    <div className="space-y-2" data-testid="stored-chats">
      <ConfirmModal
        isOpen={deleting !== null}
        variant="warning"
        title={t("playground.server.confirm")}
        message={t("playground.server.confirmDelete")}
        confirmText={t("playground.server.delete")}
        cancelText={t("settings.admin.cancel")}
        onConfirm={() => void remove()}
        onClose={() => setDeleting(null)}
      />
      {error ? (
        <Alert variant="error">{error}</Alert>
      ) : loading ? (
        <p role="status" className="text-xs text-muted-foreground">
          {t("playground.server.loading")}
        </p>
      ) : !rows.length ? (
        <EmptyState size="inline" title={t("playground.server.empty")} />
      ) : (
        <ul className="[&>li:first-child]:pt-0">
          {rows.map((row) => (
            <LibraryRow
              key={String(row.id)}
              title={
                (typeof row.title === "string" && row.title) ||
                t("playground.library.history.untitled")
              }
              meta={
                <>
                  {row.model ? modelLabel(String(row.model)) : "—"}
                  {typeof row.created === "number" && (
                    <span title={dateTime(row.created * 1000)}>
                      {" · "}
                      {relative(Date.now() / 1000 - row.created)}
                    </span>
                  )}
                </>
              }
              action={t("playground.library.history.resume")}
              onAction={() => void open(String(row.id))}
              menu={[
                {
                  label: t("playground.server.delete"),
                  danger: true,
                  onSelect: () => setDeleting(String(row.id)),
                },
              ]}
            />
          ))}
        </ul>
      )}
      {admin && rows.length > 0 && (
        <p className="pt-2 text-xs text-muted-foreground">
          {t("playground.server.scope")}
        </p>
      )}
    </div>
  );
}
