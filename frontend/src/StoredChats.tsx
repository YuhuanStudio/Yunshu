import { useEffect, useState } from "react";
import { confirm } from "@yuhuanowo/yunui";
import { requestJsonAsCaller, type Connection } from "./api.ts";
import { t, useLocale } from "./i18n/index.ts";
import { conversationLabels } from "./conversation-labels.ts";
import { ConversationList } from "@yuhuanowo/yunui/conversations";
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
    [version, setVersion] = useState(0);
  const locale = useLocale();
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
  async function remove(id: string) {
    const sure = await confirm({
      variant: "warning",
      title: t("playground.server.confirm"),
      message: t("playground.server.confirmDelete"),
      confirmText: t("playground.server.delete"),
      cancelText: t("settings.admin.cancel"),
    });
    if (!sure) return;
    try {
      await requestJsonAsCaller(
        connection,
        `/chat/completions/${encodeURIComponent(id)}`,
        { method: "DELETE" },
      );
      setVersion((v) => v + 1);
    } catch (e) {
      fail(e);
    }
  }
  return (
    <div className="space-y-2" data-testid="stored-chats">
      {/* the server's chats, newest first; deleting one there asks first, it cannot be undone */}
      <ConversationList
        items={rows.map((row) => ({
          id: String(row.id),
          title:
            (typeof row.title === "string" && row.title) ||
            t("playground.library.history.untitled"),
          text: [row.title, row.model && modelLabel(String(row.model))]
            .filter((x) => typeof x === "string")
            .join(" "),
          meta: row.model ? modelLabel(String(row.model)) : undefined,
          updatedAt:
            typeof row.created === "number" ? row.created * 1000 : undefined,
        }))}
        locale={locale}
        searchable
        loading={loading}
        error={error || undefined}
        onRetry={() => setVersion((v) => v + 1)}
        onSelect={(id) => void open(id)}
        onDelete={(id) => void remove(id)}
        labels={{
          ...conversationLabels(),
          list: t("playground.server.title"),
          empty: t("playground.server.empty"),
        }}
      />
      {admin && rows.length > 0 && (
        <p className="pt-2 text-xs text-muted-foreground">
          {t("playground.server.scope")}
        </p>
      )}
    </div>
  );
}
