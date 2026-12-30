import { DropdownMenuItem, DropdownMenuSeparator } from "@yuhuanowo/yunui";
import {
  Copy,
  Download,
  Folder,
  FolderPlus,
  History,
  MessageSquare,
  Pencil,
  Plus,
  SquarePen,
  Trash2,
  X,
} from "lucide-react";
import { t } from "./i18n/index.ts";
import {
  askAboutNote,
  copyMarkdown,
  linkable,
  deleteFolder,
  deleteNote,
  exportNote,
  newNote,
} from "./noteActions.ts";
import { noteDialog } from "./noteDialog.ts";
import {
  closeNote,
  closeOthers,
  openNote,
  type Note,
  type NoteDesk,
  type NoteFolder,
} from "./noteStore.ts";

/** The rows of a note's menu: on its row, on its tab and above the open note. */
export function NoteMenu({ note, desk }: { note: Note; desk: NoteDesk }) {
  return (
    <>
      {!desk.open.includes(note.id) && (
        <>
          <DropdownMenuItem
            onSelect={() => openNote(note.id, { newTab: true })}
          >
            <Plus size={14} />
            {t("notes.openInTab")}
          </DropdownMenuItem>
          <DropdownMenuSeparator />
        </>
      )}
      <DropdownMenuItem
        onSelect={() => noteDialog.set({ kind: "rename", id: note.id })}
      >
        <Pencil size={14} />
        {t("notes.rename")}
      </DropdownMenuItem>
      <DropdownMenuItem
        onSelect={() => noteDialog.set({ kind: "move", id: note.id })}
      >
        <Folder size={14} />
        {t("notes.moveTo")}
      </DropdownMenuItem>
      {linkable(note) && (
        <DropdownMenuItem onSelect={() => askAboutNote(note)}>
          <MessageSquare size={14} />
          {t("notes.ask")}
        </DropdownMenuItem>
      )}
      {desk.active === note.id && (
        <DropdownMenuItem
          onSelect={() => noteDialog.set({ kind: "history", id: note.id })}
        >
          <History size={14} />
          {t("notes.history.title")}
        </DropdownMenuItem>
      )}
      <DropdownMenuSeparator />
      <DropdownMenuItem onSelect={() => void copyMarkdown(note)}>
        <Copy size={14} />
        {t("notes.copy")}
      </DropdownMenuItem>
      <DropdownMenuItem onSelect={() => exportNote(note)}>
        <Download size={14} />
        {t("notes.export")}
      </DropdownMenuItem>
      <DropdownMenuSeparator />
      <DropdownMenuItem
        className="text-error"
        onSelect={() => void deleteNote(note)}
      >
        <Trash2 size={14} />
        {t("notes.delete")}
      </DropdownMenuItem>
    </>
  );
}

/** Something new, at the top or in a folder. */
export function AddMenu({ folder }: { folder: string | null }) {
  return (
    <>
      <DropdownMenuItem onSelect={() => newNote(folder)}>
        <SquarePen size={14} />
        {t("work.notes.new")}
      </DropdownMenuItem>
      {folder === null && (
        <DropdownMenuItem
          onSelect={() => noteDialog.set({ kind: "newFolder" })}
        >
          <FolderPlus size={14} />
          {t("work.notes.newFolder")}
        </DropdownMenuItem>
      )}
    </>
  );
}

export function FolderMenu({ folder }: { folder: NoteFolder }) {
  return (
    <>
      <AddMenu folder={folder.id} />
      <DropdownMenuSeparator />
      <DropdownMenuItem
        onSelect={() => noteDialog.set({ kind: "renameFolder", id: folder.id })}
      >
        <Pencil size={14} />
        {t("notes.rename")}
      </DropdownMenuItem>
      <DropdownMenuSeparator />
      <DropdownMenuItem
        className="text-error"
        onSelect={() => void deleteFolder(folder)}
      >
        <Trash2 size={14} />
        {t("notes.delete")}
      </DropdownMenuItem>
    </>
  );
}

export function TabMenu({
  id,
  note,
  desk,
}: {
  id: string;
  note?: Note;
  desk: NoteDesk;
}) {
  return (
    <>
      <DropdownMenuItem onSelect={() => closeNote(id)}>
        <X size={14} />
        {t("notes.close")}
      </DropdownMenuItem>
      {desk.open.length > 1 && (
        <DropdownMenuItem onSelect={() => closeOthers(id)}>
          <X size={14} />
          {t("notes.closeOthers")}
        </DropdownMenuItem>
      )}
      {note && (
        <>
          <DropdownMenuSeparator />
          <NoteMenu note={note} desk={desk} />
        </>
      )}
    </>
  );
}
