import {
  ContextMenu,
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuTrigger,
  IconButton,
  NavTabs,
} from "@yuhuanowo/yunui";
import {
  ChevronLeft,
  FileText,
  MoreHorizontal,
  PanelRight,
  Plus,
  Waypoints,
} from "lucide-react";
import { t } from "./i18n/index.ts";
import { noteName } from "./noteActions.ts";
import { NoteMenu, TabMenu } from "./NoteMenu.tsx";
import {
  closeNote,
  EMPTY_TAB,
  GRAPH_TAB,
  notesKept,
  openNote,
  type Note,
  type Notebook,
  type NoteDesk,
} from "./noteStore.ts";

/** The open notes, and what stands beside their names. */
export function NoteBar({
  book,
  desk,
  note,
  side,
  onSide,
  onBack,
}: {
  book: Notebook;
  desk: NoteDesk;
  note?: Note;
  side: boolean;
  onSide: () => void;
  onBack: () => void;
}) {
  const find = (id: string) => book.notes.find((n) => n.id === id);
  const name = (id: string) => {
    if (id === GRAPH_TAB) return t("work.notes.viewGraph");
    if (id === EMPTY_TAB) return t("notes.newTab");
    const there = find(id);
    return there ? noteName(there) : "";
  };
  const kept = !note || notesKept();
  return (
    <div className="flex items-center gap-1 border-b border-border px-2 py-1">
      <IconButton
        size="sm"
        className="@2xl/notes:hidden"
        label={t("notes.back")}
        icon={<ChevronLeft size={16} />}
        onClick={onBack}
      />
      <NavTabs
        className="min-w-0"
        ariaLabel={t("notes.openTabs")}
        activeKey={desk.active ?? ""}
        onChange={openNote}
        onClose={(key) => closeNote(key)}
        closeLabel={(key) => t("notes.closeTab", { name: name(key) })}
        tabs={desk.open.map((id) => ({
          key: id,
          label: (
            <ContextMenu menu={<TabMenu id={id} note={find(id)} desk={desk} />}>
              <span className="flex max-w-48 items-center gap-1.5">
                {id === GRAPH_TAB ? (
                  <Waypoints size={14} />
                ) : (
                  <FileText size={14} />
                )}
                <span className="truncate">{name(id)}</span>
              </span>
            </ContextMenu>
          ),
        }))}
      />
      <IconButton
        size="sm"
        label={t("notes.newTab")}
        icon={<Plus size={16} />}
        onClick={() => openNote(EMPTY_TAB, { newTab: true })}
      />
      <span className="ml-auto flex shrink-0 items-center gap-1">
        {note && (
          <>
            <span
              role="status"
              className={`px-1.5 text-xs ${kept ? "text-muted-foreground @max-2xl/notes:sr-only" : "text-error"}`}
            >
              {kept ? t("notes.savedShort") : t("notes.notSaved")}
            </span>
            <DropdownMenu>
              <DropdownMenuTrigger asChild>
                <IconButton
                  size="sm"
                  tooltip={false}
                  label={t("notes.more")}
                  icon={<MoreHorizontal size={16} />}
                />
              </DropdownMenuTrigger>
              <DropdownMenuContent align="end">
                <NoteMenu note={note} desk={desk} />
              </DropdownMenuContent>
            </DropdownMenu>
            <IconButton
              size="sm"
              label={t("notes.side")}
              pressed={side}
              icon={<PanelRight size={16} />}
              onClick={onSide}
            />
          </>
        )}
      </span>
    </div>
  );
}
