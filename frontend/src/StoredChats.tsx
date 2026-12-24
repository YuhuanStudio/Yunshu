import { MoreHorizontal } from "lucide-react";
import { useEffect, useState } from "react";
import {
  Button,
  ConfirmModal,
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuTrigger,
} from "@yuhuanowo/yunui";
import { requestJsonAsCaller, type Connection } from "./api.ts";
import { t } from "./i18n/index.ts";
import { dateTime } from "./i18n/format.ts";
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
      {admin && (
        <p className="text-xs text-muted-foreground">
          {t("playground.server.scope")}
        </p>
      )}
      {error && (
        <p role="alert" className="text-sm text-error">
          {error}
        </p>
      )}
      {loading && (
        <p role="status" className="text-xs text-muted-foreground">
          {t("qa.loading")}
        </p>
      )}
      <ul className="space-y-1">
        {rows.map((row) => (
          <li
            className="flex items-center gap-2 rounded-lg px-2 py-2"
            key={String(row.id)}
          >
            <Button
              variant="ghost"
              className="block h-auto min-w-0 flex-1 px-0 py-0 text-left font-normal"
              onClick={() => void open(String(row.id))}
            >
              <span className="block truncate text-sm">
                {(typeof row.title === "string" && row.title) ||
                  t("playground.library.history.untitled")}
              </span>
              <span className="block truncate text-xs text-muted-foreground">
                {String(row.model || "—")} ·{" "}
                {typeof row.created === "number"
                  ? dateTime(row.created * 1000)
                  : "—"}
              </span>
            </Button>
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
                <DropdownMenuItem
                  className="text-error"
                  onSelect={() => setDeleting(String(row.id))}
                >
                  {t("playground.server.delete")}
                </DropdownMenuItem>
              </DropdownMenuContent>
            </DropdownMenu>
          </li>
        ))}
      </ul>
      {!loading && !error && !rows.length && (
        <p className="text-xs text-muted-foreground">
          {t("playground.library.history.noMatch")}
        </p>
      )}
    </div>
  );
}
