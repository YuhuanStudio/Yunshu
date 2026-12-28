import { ConversationList } from "@yuhuanowo/yunui/conversations";
import { t, useLocale } from "./i18n/index.ts";
import { modelLabel } from "./ui";
import { conversationLabels } from "./conversation-labels.ts";
import type { HistoryEntry } from "./playground-library.ts";

/** YunUI's conversation list beside the chat (a sheet below lg). State and storage stay with the page. */
export default function PlaygroundHistory({
  history,
  activeId,
  running,
  onOpen,
  onRename,
  onPin,
  onDelete,
  onRestore,
  onBranch,
  onExport,
}: {
  history: readonly HistoryEntry[];
  activeId: string;
  /** A reply is being written in the open conversation. */
  running: boolean;
  onOpen: (entry: HistoryEntry) => void;
  onRename: (id: string, title: string) => void;
  onPin: (id: string, pinned: boolean) => void;
  onDelete: (id: string) => void;
  onRestore: (id: string) => void;
  onBranch: (entry: HistoryEntry) => void;
  onExport: (entry: HistoryEntry, format: "md" | "json") => void;
}) {
  const locale = useLocale();
  const find = (id: string) => history.find((h) => h.id === id);
  return (
    <div className="h-full" data-testid="history-list">
      <ConversationList
        items={history.map((h) => ({
          id: h.id,
          title: h.title || t("playground.library.history.untitled"),
          updatedAt: h.at,
          pinned: h.pinned,
          running: running && h.id === activeId,
          text: h.messages.map((m) => m.content).join("\n"),
          meta: [
            h.model ? modelLabel(h.model) : null,
            t("playground.library.history.messages", {
              count: h.messages.length,
            }),
          ]
            .filter(Boolean)
            .join(" · "),
        }))}
        activeId={activeId}
        locale={locale}
        searchable
        labels={conversationLabels()}
        onSelect={(id) => {
          const entry = find(id);
          if (entry) onOpen(entry);
        }}
        onRename={onRename}
        onPin={onPin}
        onDelete={onDelete}
        onRestore={onRestore}
        actions={(row) => {
          const entry = find(row.id)!;
          return [
            {
              id: "branch",
              label: t("playground.library.history.branch"),
              onSelect: () => onBranch(entry),
            },
            ...(["md", "json"] as const).map((format) => ({
              id: format,
              label: t("playground.library.history.export", {
                format: format === "md" ? "Markdown" : "JSON",
              }),
              onSelect: () => onExport(entry, format),
            })),
          ];
        }}
      />
    </div>
  );
}
