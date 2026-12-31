import { useState } from "react";
import { CommandPalette, Kbd } from "@yuhuanowo/yunui";
import { FileText } from "lucide-react";
import { t } from "./i18n/index.ts";
import { noteName } from "./noteActions.ts";
import { quickFind } from "./noteFind.ts";
import type { Note, Notebook } from "./noteStore.ts";

/** Jump to a note by its title or words in its text. */
export default function NoteQuickOpen({
  book,
  recent,
  onClose,
  onOpen,
}: {
  book: Notebook;
  recent: readonly string[];
  onClose: () => void;
  onOpen: (id: string) => void;
}) {
  const [query, setQuery] = useState("");
  const item = ({ note, line }: { note: Note; line: string }) => ({
    id: note.id,
    title: noteName(note),
    description: line || book.folders.find((f) => f.id === note.folder)?.name,
    icon: <FileText aria-hidden className="size-4" />,
    onSelect: () => {
      onClose();
      onOpen(note.id);
    },
  });
  return (
    <CommandPalette
      open
      onClose={onClose}
      query={query}
      onQueryChange={setQuery}
      items={quickFind(query, book.notes, recent).map(item)}
      empty={t("notes.noMatch")}
      footer={
        <span className="flex w-full min-w-0 items-center gap-3.5">
          {(
            [
              ["↑↓", t("notes.keyMove")],
              ["↵", t("notes.keyOpen")],
              ["esc", t("notes.close")],
            ] as const
          ).map(([key, words]) => (
            <span key={key} className="flex items-center gap-1.5">
              <Kbd>{key}</Kbd>
              {words}
            </span>
          ))}
        </span>
      }
      labels={{
        title: t("notes.quickOpen"),
        placeholder: t("work.notes.search"),
        close: t("notes.close"),
      }}
    />
  );
}
