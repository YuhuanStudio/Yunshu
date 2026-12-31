import { useState } from "react";
import {
  Button,
  Dialog,
  DialogContent,
  DialogFooter,
  DialogHeader,
  DialogTitle,
  Input,
  ListItem,
} from "@yuhuanowo/yunui";
import { CodeBlock } from "@yuhuanowo/yunui/patterns";
import { Folder } from "lucide-react";
import { getLocale, t } from "./i18n/index.ts";
import { keepVersion, versionOf, versionsOf } from "./noteHistory.ts";
import { moveNote, noteName } from "./noteActions.ts";
import type { NoteAsk } from "./noteDialog.ts";
import { propertyLines } from "./noteProps.ts";
import {
  addFolder,
  changeNote,
  followRename,
  noteStore,
  renameFolder,
  type Note,
  type Notebook,
} from "./noteStore.ts";

function Frame({
  title,
  wide,
  testid,
  onClose,
  children,
}: {
  title: string;
  wide?: boolean;
  testid: string;
  onClose: () => void;
  children: React.ReactNode;
}) {
  return (
    <Dialog open onOpenChange={(open) => !open && onClose()}>
      <DialogContent
        aria-describedby={undefined}
        closeLabel={t("notes.close")}
        className={wide ? "max-w-2xl" : undefined}
        data-testid={testid}
      >
        <DialogHeader>
          <DialogTitle>{title}</DialogTitle>
        </DialogHeader>
        {children}
      </DialogContent>
    </Dialog>
  );
}

/** Ask for one name. */
function Name({
  title,
  value,
  confirm,
  onDone,
  onClose,
}: {
  title: string;
  value: string;
  confirm: string;
  onDone: (name: string) => void;
  onClose: () => void;
}) {
  const [name, setName] = useState(value);
  return (
    <Frame title={title} testid="note-name" onClose={onClose}>
      <form
        onSubmit={(e) => {
          e.preventDefault();
          if (name.trim()) onDone(name.trim());
          onClose();
        }}
      >
        <Input
          autoFocus
          aria-label={title}
          value={name}
          onFocus={(e) => e.target.select()}
          onChange={(e) => setName(e.target.value)}
        />
        <DialogFooter className="mt-4">
          <Button type="button" variant="ghost" size="sm" onClick={onClose}>
            {t("notes.cancel")}
          </Button>
          <Button type="submit" size="sm">
            {confirm}
          </Button>
        </DialogFooter>
      </form>
    </Frame>
  );
}

/** The earlier versions of one note: pick one, read it, put it back. */
function Versions({ note, onClose }: { note: Note; onClose: () => void }) {
  const [versions] = useState(() => versionsOf(note.id).reverse());
  const [picked, setPicked] = useState(0);
  const version = versions[picked];
  const time = new Intl.DateTimeFormat(getLocale(), {
    dateStyle: "medium",
    timeStyle: "short",
  });
  const putBack = () => {
    const now = noteStore.get().notes.find((n) => n.id === note.id);
    if (!version || !now) return onClose();
    keepVersion(note.id, versionOf(now, Date.now()));
    const { title, body, tags, properties } = version;
    changeNote(note.id, { title, body, tags, properties });
    followRename(note.id, now.title);
    onClose();
  };
  const text = version
    ? [
        version.title,
        version.tags.map((tag) => `#${tag}`).join(" "),
        ...propertyLines(version.properties),
        "",
        version.body,
      ]
        .filter((line, i) => i !== 1 || line)
        .join("\n")
    : "";
  return (
    <Frame
      title={t("notes.history.title")}
      wide
      testid="note-history"
      onClose={onClose}
    >
      {version ? (
        <div className="flex h-80 min-h-0 gap-3 max-sm:flex-col">
          <ul
            aria-label={t("notes.history.list")}
            className="w-52 shrink-0 overflow-y-auto max-sm:h-24 max-sm:w-full"
          >
            {versions.map((v, i) => (
              <li key={v.at}>
                <ListItem
                  selected={i === picked}
                  aria-pressed={i === picked}
                  onClick={() => setPicked(i)}
                >
                  <span className="truncate tabular-nums">
                    {time.format(v.at)}
                  </span>
                </ListItem>
              </li>
            ))}
          </ul>
          <div
            role="region"
            aria-label={t("notes.history.preview")}
            tabIndex={0}
            className="min-h-0 min-w-0 flex-1 overflow-auto"
          >
            <CodeBlock code={text} language="markdown" wrap />
          </div>
        </div>
      ) : (
        <p className="text-ui text-muted-foreground">
          {t("notes.history.help")}
        </p>
      )}
      <DialogFooter>
        <Button variant="ghost" size="sm" onClick={onClose}>
          {t("notes.close")}
        </Button>
        {version && (
          <Button size="sm" onClick={putBack}>
            {t("notes.history.restore")}
          </Button>
        )}
      </DialogFooter>
    </Frame>
  );
}

export default function NoteDialogs({
  ask,
  book,
  onClose,
}: {
  ask: NonNullable<NoteAsk>;
  book: Notebook;
  onClose: () => void;
}) {
  if (ask.kind === "newFolder")
    return (
      <Name
        title={t("work.notes.newFolder")}
        value={t("notes.folderName")}
        confirm={t("notes.create")}
        onDone={addFolder}
        onClose={onClose}
      />
    );
  if (ask.kind === "renameFolder") {
    const folder = book.folders.find((f) => f.id === ask.id);
    return folder ? (
      <Name
        title={t("notes.rename")}
        value={folder.name}
        confirm={t("notes.rename")}
        onDone={(name) => renameFolder(folder.id, name)}
        onClose={onClose}
      />
    ) : null;
  }
  const note = book.notes.find((n) => n.id === ask.id);
  if (!note) return null;
  if (ask.kind === "history") return <Versions note={note} onClose={onClose} />;
  if (ask.kind === "rename")
    return (
      <Name
        title={t("notes.rename")}
        value={noteName(note)}
        confirm={t("notes.rename")}
        onDone={(title) => {
          changeNote(note.id, { title });
          followRename(note.id, note.title);
        }}
        onClose={onClose}
      />
    );
  const places = [{ id: null, name: t("notes.topLevel") }, ...book.folders];
  return (
    <Frame title={t("notes.moveTo")} testid="note-move" onClose={onClose}>
      <ul className="max-h-72 overflow-y-auto">
        {places
          .filter((p) => p.id !== (note.folder ?? null))
          .map((p) => (
            <li key={p.id ?? ""}>
              <ListItem
                onClick={() => {
                  onClose();
                  moveNote(note.id, p.id);
                }}
              >
                <Folder size={14} />
                <span className="truncate">{p.name}</span>
              </ListItem>
            </li>
          ))}
      </ul>
    </Frame>
  );
}
