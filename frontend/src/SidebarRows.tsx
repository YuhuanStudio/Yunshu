import { memo, type ReactNode } from "react";
import {
  Button,
  Checkbox,
  ContextMenu,
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
  IconButton,
  NavItem,
  StateMessage,
} from "@yuhuanowo/yunui";
import { SessionItem } from "@yuhuanowo/yunui/patterns";
import {
  BookOpen,
  Check,
  Code,
  Copy,
  Download,
  Ellipsis,
  Folder,
  FolderMinus,
  GitBranch,
  MessageSquare,
  Pencil,
  Pin,
  PinOff,
  Trash2,
} from "lucide-react";
import {
  chooseChats,
  setChatProject,
  type ChatActions,
  type ChatName,
} from "./chat-notes.ts";
import { copyText } from "./secure-context.ts";
import { t } from "./i18n/index.ts";
import type { Project } from "./project-store.ts";

/** A section's heading, with its button at the end. */
export const Head = ({
  title,
  action,
}: {
  title: string;
  action?: ReactNode;
}) => (
  <div className="nav-section pt-2! pr-1! pb-1! pl-(--row-x)!">
    <span className="min-w-0 truncate">{title}</span>
    <span className="nav-section-end -my-1 flex shrink-0 items-center">
      {action}
    </span>
  </div>
);
export const Empty = ({
  children,
  depth,
}: {
  children: string;
  depth?: boolean;
}) => (
  <StateMessage
    size="line"
    title={children}
    className={`justify-start py-1.5 pr-3 text-left [&_div]:text-xs ${depth ? "pl-11" : "pl-(--row-x)"}`}
  />
);

export interface RowTools {
  actions: ChatActions | null;
  open: (id: string) => void;
  rename: (chat: ChatName) => void;
  running: string | null;
  active: string | null;
  chosen: ReadonlySet<string> | null;
  projects: readonly Project[];
  placed: Readonly<Record<string, string>>;
}
const nameOf = (c: ChatName) => c.title || t("shell.nav.newChat");

/** What can be done with one conversation, in one order wherever its menu opens. */
export function ChatMenu({ chat, tools }: { chat: ChatName; tools: RowTools }) {
  const { actions, projects, placed } = tools;
  const home = projects.find((p) => p.id === placed[chat.id]);
  return (
    <>
      <DropdownMenuItem onSelect={() => tools.open(chat.id)}>
        <MessageSquare size={14} />
        {t("work.side.open")}
      </DropdownMenuItem>
      {actions && (
        <>
          <DropdownMenuItem onSelect={() => actions.pin(chat.id, !chat.pinned)}>
            {chat.pinned ? <PinOff size={14} /> : <Pin size={14} />}
            {t(chat.pinned ? "work.side.unpin" : "work.side.pin")}
          </DropdownMenuItem>
          <DropdownMenuItem onSelect={() => tools.rename(chat)}>
            <Pencil size={14} />
            {t("work.side.rename")}
          </DropdownMenuItem>
          <DropdownMenuItem onSelect={() => actions.branch(chat.id)}>
            <GitBranch size={14} />
            {t("work.side.branch")}
          </DropdownMenuItem>
        </>
      )}
      <DropdownMenuSeparator />
      {projects
        .filter((p) => p !== home)
        .map((p) => (
          <DropdownMenuItem
            key={p.id}
            onSelect={() => setChatProject(chat.id, p.id)}
          >
            <Folder size={14} />
            {t("work.side.move", { name: p.name })}
          </DropdownMenuItem>
        ))}
      {home && (
        <DropdownMenuItem onSelect={() => setChatProject(chat.id, null)}>
          <FolderMinus size={14} />
          {t("work.side.leaveProject", { name: home.name })}
        </DropdownMenuItem>
      )}
      <DropdownMenuItem onSelect={() => void copyText(chat.id)}>
        <Copy size={14} />
        {t("work.side.copyId")}
      </DropdownMenuItem>
      {actions && (
        <>
          <DropdownMenuItem onSelect={() => actions.saveNote(chat.id)}>
            <BookOpen size={14} />
            {t("work.side.saveNote")}
          </DropdownMenuItem>
          <DropdownMenuItem onSelect={() => actions.export(chat.id, "md")}>
            <Download size={14} />
            {t("work.side.exportMd")}
          </DropdownMenuItem>
          <DropdownMenuItem onSelect={() => actions.export(chat.id, "json")}>
            <Code size={14} />
            {t("work.side.exportJson")}
          </DropdownMenuItem>
          <DropdownMenuSeparator />
          <DropdownMenuItem onSelect={() => chooseChats(new Set([chat.id]))}>
            <Check size={14} />
            {t("work.side.select")}
          </DropdownMenuItem>
          <DropdownMenuItem
            className="text-error"
            onSelect={() => actions.remove([chat.id])}
          >
            <Trash2 size={14} />
            {t("work.side.delete")}
          </DropdownMenuItem>
        </>
      )}
    </>
  );
}
export const ChatMore = ({
  chat,
  tools,
}: {
  chat: ChatName;
  tools: RowTools;
}) => (
  <DropdownMenu>
    <DropdownMenuTrigger asChild>
      <IconButton
        size="sm"
        label={t("work.side.more")}
        icon={<Ellipsis />}
        data-testid="sidebar-row-more"
      />
    </DropdownMenuTrigger>
    <DropdownMenuContent align="start">
      <ChatMenu chat={chat} tools={tools} />
    </DropdownMenuContent>
  </DropdownMenu>
);

/** One conversation; while choosing, a box to tick. */
export const ChatRow = memo(function ChatRow({
  chat,
  tools,
}: {
  chat: ChatName;
  tools: RowTools;
}) {
  const busy = tools.running === chat.id;
  if (tools.chosen)
    return (
      <label
        data-id={chat.id}
        title={busy ? t("work.side.running") : nameOf(chat)}
        className="block cursor-pointer py-0.5"
      >
        <SessionItem
          variant="row"
          icon={
            <Checkbox
              checked={tools.chosen.has(chat.id)}
              disabled={busy}
              aria-label={nameOf(chat)}
              onCheckedChange={() => {
                const next = new Set(tools.chosen);
                if (!next.delete(chat.id)) next.add(chat.id);
                chooseChats(next);
              }}
            />
          }
          name={nameOf(chat)}
          running={busy}
          labels={{ running: t("work.side.running") }}
        />
      </label>
    );
  return (
    <ContextMenu menu={<ChatMenu chat={chat} tools={tools} />}>
      <div data-id={chat.id} data-row="">
        <NavItem
          label={nameOf(chat)}
          active={tools.active === chat.id}
          running={busy}
          runningLabel={t("work.side.running")}
          onClick={() => tools.open(chat.id)}
          action={<ChatMore chat={chat} tools={tools} />}
        />
      </div>
    </ContextMenu>
  );
});
export const ChatRows = ({
  chats,
  tools,
}: {
  chats: readonly ChatName[];
  tools: RowTools;
}) => (
  <div className="flex flex-col gap-0.5">
    {chats.map((c) => (
      <ChatRow key={c.id} chat={c} tools={tools} />
    ))}
  </div>
);

/** All of one run; the one a reply is being written in cannot be chosen. */
export function SelectAll({
  chats,
  tools,
}: {
  chats: readonly ChatName[];
  tools: RowTools;
}) {
  const ids = chats.filter((c) => c.id !== tools.running).map((c) => c.id);
  const chosen = tools.chosen;
  if (!chosen || !ids.length) return null;
  const all = ids.every((id) => chosen.has(id));
  return (
    <Button
      variant="ghost"
      size="xs"
      onClick={() => {
        const next = new Set(chosen);
        for (const id of ids)
          if (all) next.delete(id);
          else next.add(id);
        chooseChats(next);
      }}
    >
      {t(all ? "work.side.selectNone" : "work.side.selectAll")}
    </Button>
  );
}
export const SelectBar = ({ tools }: { tools: RowTools }) => {
  const ids = [...(tools.chosen ?? [])];
  return (
    <div
      className="flex shrink-0 items-center gap-1 border-t border-hairline py-2"
      role="toolbar"
      aria-label={t("work.side.pickChats")}
      data-testid="select-bar"
    >
      <span
        className="min-w-0 flex-1 truncate pl-(--row-x) text-xs text-muted-foreground"
        data-testid="select-count"
      >
        {t("work.side.selected", { n: ids.length })}
      </span>
      <Button
        variant="ghost"
        size="sm"
        className="text-error"
        disabled={!ids.length || !tools.actions}
        data-testid="select-delete"
        onClick={() => {
          tools.actions?.remove(ids);
          chooseChats(null);
        }}
      >
        <Trash2 size={14} />
        {t("work.side.delete")}
      </Button>
      <Button
        variant="secondary"
        size="sm"
        data-testid="select-done"
        onClick={() => chooseChats(null)}
      >
        {t("work.side.done")}
      </Button>
    </div>
  );
};
