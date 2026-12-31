import {
  useRef,
  useState,
  type KeyboardEvent,
  type MouseEvent,
  type ReactNode,
} from "react";
import {
  ContextMenu,
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuTrigger,
  EmptyState,
  IconButton,
  ListItem,
  SearchInput,
  Tree,
  type TreeLabels,
  type TreeNode,
} from "@yuhuanowo/yunui";
import { GroupLabel, SidebarSection } from "@yuhuanowo/yunui/patterns";
import {
  Command,
  FileText,
  Folder,
  FolderPlus,
  MoreHorizontal,
  SquarePen,
  Upload,
  Waypoints,
} from "lucide-react";
import { t } from "./i18n/index.ts";
import {
  deleteFolder,
  deleteNote,
  importNotes,
  moveNote,
  newNote,
  noteName,
} from "./noteActions.ts";
import { noteDialog } from "./noteDialog.ts";
import { quickFind } from "./noteFind.ts";
import { AddMenu, FolderMenu, NoteMenu } from "./NoteMenu.tsx";
import {
  changeNote,
  followRename,
  GRAPH_TAB,
  noteDesk,
  openNote,
  renameFolder,
  type Note,
  type Notebook,
  type NoteDesk,
} from "./noteStore.ts";

/** What was looked for, said heavier inside a title or a line. */
function marked(text: string, query: string): ReactNode {
  const words = query.split(/\s+/).filter(Boolean);
  if (!words.length) return text;
  const find = new RegExp(
    `(${words.map((w) => w.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")).join("|")})`,
    "gi",
  );
  return text.split(find).map((part, i) =>
    i % 2 ? (
      <mark key={i} className="bg-transparent font-semibold text-inherit">
        {part}
      </mark>
    ) : (
      part
    ),
  );
}

const treeLabels = (): TreeLabels => ({
  empty: t("work.notes.empty"),
  emptyFolder: t("notes.emptyFolder"),
  rename: (name) => t("notes.tree.rename", { name }),
  move: (name) => t("notes.tree.move", { name }),
  holds: (count) => t("notes.tree.holds", { count }),
  moved: (name, folder) =>
    t("notes.movedTo", { dir: folder ?? t("notes.topLevel") }) + ` (${name})`,
  menu: t("notes.more"),
});

export function NoteList({
  book,
  desk,
  onOpen,
  onQuickOpen,
  className,
  side = false,
  query: asked = "",
}: {
  /** It stands in the sidebar, under a heading like the other lists there. */
  side?: boolean;
  /** What the search box starts with. */
  query?: string;
  book: Notebook;
  desk: NoteDesk;
  onOpen: () => void;
  onQuickOpen: () => void;
  className?: string;
}) {
  const [query, setQuery] = useState(asked);
  const picker = useRef<HTMLInputElement>(null);
  /** Whether the press that opens a row asks for a new tab. */
  const mod = useRef(false);
  const rows = useRef<HTMLDivElement>(null);
  const open = (id: string, newTab = false) => {
    openNote(id, { newTab });
    onOpen();
  };
  const byName = (a: string, b: string) =>
    a.localeCompare(b, undefined, { numeric: true });
  const noteOf = (id?: string) => book.notes.find((n) => n.id === id);
  const folderOf = (id?: string) => book.folders.find((f) => f.id === id);
  /** The row's menu as a button too: a right click alone is not found. */
  const more = (menu: ReactNode) => (
    <span
      className="inline-flex"
      onClick={(e) => e.stopPropagation()}
      onPointerDown={(e) => e.stopPropagation()}
    >
      <DropdownMenu>
        <DropdownMenuTrigger asChild>
          <IconButton
            size="sm"
            tabIndex={-1}
            tooltip={false}
            className="-my-1.5"
            label={t("notes.more")}
            icon={<MoreHorizontal size={14} />}
          />
        </DropdownMenuTrigger>
        <DropdownMenuContent align="end">{menu}</DropdownMenuContent>
      </DropdownMenu>
    </span>
  );
  const leaf = (n: Note): TreeNode => ({
    id: n.id,
    label: noteName(n),
    icon: <FileText size={14} />,
    meta: more(<NoteMenu note={n} desk={desk} />),
  });
  const leaves = (folder: string | null) =>
    book.notes
      .filter((n) => (n.folder ?? null) === folder)
      .sort((a, b) => byName(a.title, b.title))
      .map(leaf);
  const nodes: TreeNode[] = [
    ...[...book.folders]
      .sort((a, b) => byName(a.name, b.name))
      .map((f) => {
        const children = leaves(f.id);
        return {
          id: f.id,
          label: f.name,
          icon: <Folder size={14} />,
          meta: (
            <span className="inline-flex items-center gap-1">
              {children.length || null}
              {more(<FolderMenu folder={f} />)}
            </span>
          ),
          children,
        };
      }),
    ...leaves(null),
  ];
  const recent = (desk.recent ?? [])
    .flatMap((id) => noteOf(id) ?? [])
    .slice(0, 5);
  const found = quickFind(query, book.notes, desk.recent);
  const rowId = (target: EventTarget) =>
    (target as HTMLElement).closest<HTMLElement>("[role=treeitem]")?.dataset.id;
  const tree = {
    selected: desk.active ? [desk.active] : [],
    labels: treeLabels(),
    onActivate: (node: TreeNode) => {
      if (noteOf(node.id)) open(node.id, mod.current);
    },
    onClickCapture: (e: MouseEvent) => (mod.current = e.metaKey || e.ctrlKey),
    onAuxClick: (e: MouseEvent) => {
      const id = e.button === 1 ? noteOf(rowId(e.target))?.id : undefined;
      if (id) open(id, true);
    },
    onKeyDown: (e: KeyboardEvent) => {
      if (e.key !== "Delete" && !(e.key === "Backspace" && e.metaKey)) return;
      const id = rowId(e.target);
      const note = noteOf(id);
      const folder = folderOf(id);
      if (note) void deleteNote(note);
      else if (folder) void deleteFolder(folder);
      else return;
      e.preventDefault();
    },
    onRename: (id: string, name: string) => {
      const note = noteOf(id);
      if (!note) return renameFolder(id, name);
      changeNote(id, { title: name });
      followRename(id, note.title);
    },
    menu: (node: TreeNode) => {
      const note = noteOf(node.id);
      const folder = folderOf(node.id);
      return note ? (
        <NoteMenu note={note} desk={desk} />
      ) : folder ? (
        <FolderMenu folder={folder} />
      ) : null;
    },
  };
  const section = (label: string, inside: ReactNode) =>
    side ? (
      <SidebarSection title={label}>{inside}</SidebarSection>
    ) : (
      <section className="flex flex-col gap-0.5" aria-label={label}>
        <GroupLabel title={label} />
        {inside}
      </section>
    );

  const buttons = (
    <>
      <IconButton
        size="sm"
        label={t("work.notes.viewGraph")}
        pressed={desk.active === GRAPH_TAB}
        icon={<Waypoints size={16} />}
        onClick={() => open(GRAPH_TAB)}
      />
      <IconButton
        size="sm"
        label={t("work.notes.new")}
        icon={<SquarePen size={16} />}
        onClick={() => {
          newNote();
          onOpen();
        }}
      />
      <IconButton
        size="sm"
        label={t("work.notes.newFolder")}
        icon={<FolderPlus size={16} />}
        onClick={() => noteDialog.set({ kind: "newFolder" })}
      />
      <DropdownMenu>
        <DropdownMenuTrigger asChild>
          <IconButton
            size="sm"
            tooltip={false}
            label={t("notes.listMore")}
            icon={<MoreHorizontal size={16} />}
          />
        </DropdownMenuTrigger>
        <DropdownMenuContent align="end">
          <DropdownMenuItem onSelect={onQuickOpen}>
            <Command size={14} />
            {t("notes.quickOpenKey", {
              key: /Mac|iP(hone|ad)/.test(navigator.platform) ? "⌘O" : "Ctrl+O",
            })}
          </DropdownMenuItem>
          <DropdownMenuItem onSelect={() => picker.current?.click()}>
            <Upload size={14} />
            {t("notes.import")}
          </DropdownMenuItem>
        </DropdownMenuContent>
      </DropdownMenu>
    </>
  );
  return (
    <section className={className} aria-label={t("notes.list")}>
      {side ? (
        <SidebarSection title={t("notes.title")} action={buttons} />
      ) : (
        <div className="flex items-center gap-0.5 px-3 pt-2 pb-1">
          <h2 className="min-w-0 flex-1 truncate text-base font-semibold">
            {t("notes.title")}
          </h2>
          {buttons}
        </div>
      )}
      <input
        ref={picker}
        type="file"
        accept=".md,.markdown,.txt,text/markdown,text/plain"
        multiple
        hidden
        data-testid="note-import"
        onChange={(e) => {
          const files = [...(e.target.files ?? [])];
          e.target.value = "";
          if (files.length) void importNotes(files).then(onOpen);
        }}
      />
      <div className={`pb-1 ${side ? "px-1" : "px-3"}`}>
        <SearchInput
          size="sm"
          value={query}
          onChange={setQuery}
          placeholder={t("work.notes.search")}
          aria-label={t("work.notes.search")}
          clearLabel={t("notes.clear")}
          spellCheck={false}
          onKeyDown={(e) => {
            if (e.nativeEvent.isComposing) return;
            const first = rows.current?.querySelector<HTMLElement>(
              "[data-note-hit], [role=treeitem]",
            );
            if (e.key === "Escape" && query) {
              e.preventDefault();
              setQuery("");
            } else if (e.key === "Enter" && query.trim()) first?.click();
            else if (e.key === "ArrowDown") {
              e.preventDefault();
              first?.focus();
            }
          }}
        />
      </div>
      <ContextMenu menu={<AddMenu folder={null} />}>
        <div
          ref={rows}
          className={`flex min-h-0 flex-1 flex-col gap-2 overflow-y-auto pb-2 ${side ? "" : "px-2"}`}
        >
          {query.trim() ? (
            found.length ? (
              <ul className="m-0 flex list-none flex-col gap-0.5 p-0">
                {found.map(({ note, line }) => (
                  <li key={note.id}>
                    <ListItem
                      data-note-hit
                      data-lines={line ? "2" : undefined}
                      selected={desk.active === note.id}
                      onClick={(e) => open(note.id, e.metaKey || e.ctrlKey)}
                    >
                      <FileText
                        size={14}
                        className="shrink-0 text-muted-foreground"
                      />
                      <span className="flex min-w-0 flex-1 flex-col">
                        <span className="truncate text-ui font-medium">
                          {marked(noteName(note), query)}
                        </span>
                        {line && (
                          <span className="line-clamp-2 text-xs text-muted-foreground">
                            {marked(line, query)}
                          </span>
                        )}
                      </span>
                    </ListItem>
                  </li>
                ))}
              </ul>
            ) : (
              <div className={side ? "px-(--row-x)" : "px-3"}>
                <EmptyState size="line" title={t("notes.noMatch")} />
              </div>
            )
          ) : book.notes.length || book.folders.length ? (
            <>
              {recent.length > 0 &&
                section(
                  t("notes.recent"),
                  <Tree
                    {...tree}
                    aria-label={t("notes.recent")}
                    nodes={recent.map(leaf)}
                  />,
                )}
              {section(
                t(book.folders.length ? "notes.folders" : "notes.all"),
                <Tree
                  {...tree}
                  aria-label={t("notes.list")}
                  nodes={nodes}
                  expanded={desk.expanded}
                  onExpandedChange={(expanded) =>
                    noteDesk.set((d) => ({ ...d, expanded }))
                  }
                  canMove={(move) =>
                    (move.parentId === null || !!folderOf(move.parentId)) &&
                    move.ids.every((id) => !!noteOf(id))
                  }
                  onMove={(move) =>
                    move.ids.forEach((id) => moveNote(id, move.parentId))
                  }
                />,
              )}
            </>
          ) : (
            <div className={side ? "px-(--row-x)" : "px-3"}>
              <EmptyState size="line" title={t("work.notes.empty")} />
            </div>
          )}
        </div>
      </ContextMenu>
      <p
        className={`shrink-0 text-xs text-muted-foreground ${side ? "px-(--row-x) pt-2" : "border-t border-border px-4 py-3"}`}
      >
        {t("notes.kept", { count: book.notes.length })}
      </p>
    </section>
  );
}
