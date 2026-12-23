import { useEffect, useState } from "react";
import { Button, ConfirmModal } from "@yuhuanowo/yunui";
import { requestJsonAsCaller, type Connection } from "./api.ts";
import { t } from "./i18n/index.ts";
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
    [version, setVersion] = useState(0),
    [deleting, setDeleting] = useState<string | null>(null);
  const fail = (e: unknown) =>
    setError(e instanceof Error ? e.message : String(e));
  useEffect(() => {
    let live = true;
    storedList(connection, "/chat/completions")
      .then((r) => {
        if (live) setRows(r);
      })
      .catch((e) => {
        if (live) fail(e);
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
      <p className="text-xs text-muted-foreground">
        {t("playground.server.scope")}
      </p>
      {error && <p role="alert">{error}</p>}
      {rows.map((row) => (
        <div className="flex flex-wrap gap-2" key={String(row.id)}>
          <Button onClick={() => void open(String(row.id))}>
            {String(row.model || row.id)} · {String(row.id)}
          </Button>
          <Button onClick={() => setDeleting(String(row.id))}>
            {t("playground.server.delete")}
          </Button>
        </div>
      ))}
      {!rows.length && <p>{t("playground.server.empty")}</p>}
    </div>
  );
}
