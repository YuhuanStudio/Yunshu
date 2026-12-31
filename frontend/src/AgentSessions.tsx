import {
  ContextMenu,
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuTrigger,
  IconButton,
  NavItem,
  StatusIndicator,
} from "@yuhuanowo/yunui";
import { Copy, Ellipsis, MessageSquare, X } from "lucide-react";
import { t, tr, useLocale } from "./i18n/index.ts";
import type { SessionSummary } from "./agent/api.ts";
import { datedChats } from "./chat-notes.ts";
import { copyText } from "./secure-context.ts";
import { SidebarSection } from "@yuhuanowo/yunui/patterns";

/** The agent's sessions, in the sidebar where the conversations stand on the other pages: the same rows. */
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
  useLocale();
  const row = (s: SessionSummary) => {
    const menu = (
      <>
        <DropdownMenuItem onSelect={() => onOpen(s)}>
          <MessageSquare size={14} />
          {t("work.side.open")}
        </DropdownMenuItem>
        <DropdownMenuItem onSelect={() => void copyText(s.project)}>
          <Copy size={14} />
          {t("agent.copyPath")}
        </DropdownMenuItem>
        <DropdownMenuItem className="text-error" onSelect={() => onClose(s.id)}>
          <X size={14} />
          {t("agent.close")}
        </DropdownMenuItem>
      </>
    );
    return (
      <ContextMenu key={s.id} menu={menu}>
        <div data-id={s.id} data-row="" title={s.project}>
          <NavItem
            label={`${s.project.split("/").pop() || s.project} · ${labelOf(s.harness)}`}
            active={s.id === activeId}
            running={
              s.id === activeId
                ? running
                : s.state === "running" || s.state === "waiting_approval"
            }
            runningLabel={t("work.side.running")}
            chevron={
              s.state === "waiting_approval" ? (
                <StatusIndicator
                  status="away"
                  label={t("agent.status.waiting")}
                />
              ) : s.state === "error" ? (
                <StatusIndicator status="busy" label={s.error ?? undefined} />
              ) : undefined
            }
            onClick={() => onOpen(s)}
            action={
              <DropdownMenu>
                <DropdownMenuTrigger asChild>
                  <IconButton
                    size="sm"
                    label={t("work.side.more")}
                    icon={<Ellipsis />}
                  />
                </DropdownMenuTrigger>
                <DropdownMenuContent align="start">{menu}</DropdownMenuContent>
              </DropdownMenu>
            }
          />
        </div>
      </ContextMenu>
    );
  };
  return (
    <div className="h-full" data-testid="agent-sessions">
      {sessions.length ? (
        datedChats(
          sessions.map((s) => ({
            at: (s.created ?? 0) * 1000 || Date.now(),
            session: s,
          })),
        ).map((g) => (
          <SidebarSection
            key={g.span}
            // i18n-keys: work.side.
            title={tr(`work.side.${g.span}`)}
          >
            {g.rows.map((x) => row(x.session))}
          </SidebarSection>
        ))
      ) : (
        <SidebarSection
          title={t("agent.sessions")}
          empty={t("agent.noSessions")}
        />
      )}
    </div>
  );
}
