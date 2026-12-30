import { confirm, copyToClipboard, toast } from "@yuhuanowo/yunui";
import { NEW_CHAT, readDraft, writeDraft } from "./chat-notes.ts";
import { t } from "./i18n/index.ts";
import { routeHref } from "./route.ts";
import { saveBlob } from "./save-blob.ts";
import {
  addNote,
  changeNote,
  freeTitle,
  noteStore,
  openNote,
  removeFolder,
  removeNote,
  type Note,
  type NoteFolder,
} from "./noteStore.ts";
import { propsOf } from "./noteProps.ts";
import { fromMarkdownFile, toMarkdownFile } from "./noteText.ts";

/** What the list and the editor both offer on a note or a folder. */

export function newNote(folder: string | null = null, title?: string) {
  const { notes } = noteStore.get();
  const note = addNote(
    title ?? freeTitle(notes, t("work.notes.titlePlaceholder")),
    {
      folder,
    },
  );
  openNote(note.id, { newTab: true });
  return note;
}

export const noteName = (note: Pick<Note, "title">) =>
  note.title.trim() || t("work.notes.titlePlaceholder");

export function exportNote(note: Note) {
  const name = noteName(note).replace(/[\\/:*?"<>|]/g, "-");
  saveBlob(
    `${name}.md`,
    new Blob([toMarkdownFile(note.tags, note.body, propsOf(note))], {
      type: "text/markdown",
    }),
  );
}

export async function importNotes(files: Iterable<File>) {
  let last: Note | undefined;
  for (const file of files) {
    const { tags, body, properties } = fromMarkdownFile(await file.text());
    const base = file.name.replace(/\.(md|markdown|txt)$/i, "");
    last = addNote(freeTitle(noteStore.get().notes, base), {
      body,
      tags,
      properties,
    });
  }
  if (last) openNote(last.id, { newTab: true });
}

export async function deleteNote(note: Note) {
  const sure = await confirm({
    variant: "danger",
    title: t("notes.deleteTitle", { name: noteName(note) }),
    message: t("notes.deleteBody"),
    confirmText: t("notes.delete"),
    cancelText: t("notes.cancel"),
  });
  if (sure) removeNote(note.id);
}

export async function deleteFolder(folder: NoteFolder) {
  const sure = await confirm({
    variant: "danger",
    title: t("notes.deleteFolderTitle", { name: folder.name }),
    message: t("notes.deleteFolderBody"),
    confirmText: t("notes.delete"),
    cancelText: t("notes.cancel"),
  });
  if (sure) removeFolder(folder.id);
}

/** Put a note in a folder (null: none), saying so with a way back. */
export function moveNote(id: string, folder: string | null) {
  const { notes, folders } = noteStore.get();
  const from = notes.find((n) => n.id === id)?.folder ?? null;
  if (from === folder) return;
  changeNote(id, { folder });
  const dir = folders.find((f) => f.id === folder)?.name ?? t("notes.topLevel");
  toast.undo(
    t("notes.movedTo", { dir }),
    () => changeNote(id, { folder: from }),
    { label: t("notes.undo") },
  );
}

export async function copyMarkdown(note: Note) {
  const text = toMarkdownFile(note.tags, note.body, propsOf(note));
  if (await copyToClipboard(text)) toast.success(t("notes.copied"));
  else toast.error(t("notes.copyFailed"));
}

/** Whether `[[title]]` can name this note. */
export const linkable = (note: Pick<Note, "title">) =>
  !!note.title.trim() && !/[[\]|#\n]/.test(note.title);

/** A new conversation with the note linked in the box, to be finished and sent by hand. */
export function askAboutNote(note: Note) {
  const link = `[[${note.title.trim()}]]`;
  const typed = readDraft(NEW_CHAT);
  if (!typed.includes(link)) writeDraft(NEW_CHAT, `${link} ${typed}`);
  location.hash = routeHref("playground", { action: "new" });
}
