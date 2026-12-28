import { Sheet } from "@yuhuanowo/yunui";
import { ConversationList } from "@yuhuanowo/yunui/conversations";
import { t, useLocale } from "./i18n/index.ts";
import { conversationLabels } from "./conversation-labels.ts";
import type { SessionSummary } from "./agent/api.ts";

/** The Agent page's left column: its sessions, as the workspace lists conversations. */
/** The same list in a sheet, on a window too narrow for the column. */
export function AgentSessionsSheet({
  open,
  onDismiss,
  ...list
}: Parameters<typeof AgentSessions>[0] & {
  open: boolean;
  onDismiss: () => void;
}) {
  return (
    <Sheet
      open={open}
      onClose={onDismiss}
      title={t("agent.sessions")}
      closeLabel={t("playground.params.close")}
    >
      <div className="h-[70dvh]">
        <AgentSessions {...list} />
      </div>
    </Sheet>
  );
}

export default function AgentSessions({
  sessions,
  activeId,
  running,
  labelOf,
  onOpen,
  onClose,
}: {
  sessions: readonly (SessionSummary & { created?: number })[];
  activeId?: string;
  running: boolean;
  labelOf: (harness: string) => string;
  onOpen: (session: SessionSummary) => void;
  onClose: (id: string) => void;
}) {
  const locale = useLocale();
  return (
    <div className="h-full" data-testid="agent-sessions">
      <ConversationList
        items={sessions.map((s) => ({
          id: s.id,
          title: `${s.project.split("/").pop() || s.project} · ${labelOf(s.harness)}`,
          updatedAt: (s.created ?? 0) * 1000 || Date.now(),
          running:
            s.id === activeId
              ? running
              : s.state === "running" || s.state === "waiting_approval",
        }))}
        activeId={activeId}
        searchable={sessions.length > 1}
        locale={locale}
        onSelect={(id) => {
          const s = sessions.find((x) => x.id === id);
          if (s) onOpen(s);
        }}
        actions={(row) => [
          {
            id: "close",
            label: t("agent.close"),
            onSelect: () => onClose(row.id),
          },
        ]}
        labels={conversationLabels()}
      />
    </div>
  );
}
