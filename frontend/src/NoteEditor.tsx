import {
  Suspense,
  useCallback,
  useRef,
  type MouseEvent,
  type RefObject,
} from "react";
import { IconButton, Input, SegmentedTray, Textarea } from "@yuhuanowo/yunui";
import {
  CheckSquare,
  Code,
  Heading,
  ImageIcon,
  Link2,
  List,
  Table,
} from "lucide-react";
import { t } from "./i18n/index.ts";
import { lazyPart } from "./lazy-page.ts";
import { newNote } from "./noteActions.ts";
import { NoteLinks } from "./NoteLinks.tsx";
import { NoteProperties } from "./NoteProperties.tsx";
import {
  changeNote,
  EMPTY_TAB,
  followRename,
  GRAPH_TAB,
  noteByTitle,
  noteDesk,
  openNote,
  type Note,
  type Notebook,
  type NoteDesk,
} from "./noteStore.ts";
import { countWords, toggleTask } from "./noteText.ts";

const NoteMarkdown = lazyPart(() => import("./NoteMarkdown.tsx"));

export type NoteView = "write" | "read";

const TOOLS = [
  ["heading", Heading],
  ["list", List],
  ["check", CheckSquare],
  ["link", Link2],
  ["table", Table],
  ["code", Code],
  ["image", ImageIcon],
] as const;
type Tool = (typeof TOOLS)[number][0];

/** What a tool writes around the selection `sel`: [before, inside, after]. */
function mark(tool: Tool, sel: string): [string, string, string] {
  const words = sel || t("notes.sample");
  const lines = (prefix: string) =>
    words
      .split("\n")
      .map((l) => prefix + l)
      .join("\n");
  switch (tool) {
    case "heading":
      return ["## ", words, ""];
    case "list":
      return ["", lines("- "), ""];
    case "check":
      return ["", lines("- [ ] "), ""];
    case "link":
      return ["[[", words, "]]"];
    case "table":
      return [`| ${words} | |\n| --- | --- |\n| `, "", " | |"];
    case "code":
      return ["```\n", words, "\n```"];
    case "image":
      return ["![", words, "](https://)"];
  }
}

function apply(area: HTMLTextAreaElement, tool: Tool, id: string) {
  const { value, selectionStart: from, selectionEnd: to } = area;
  let [before, inside, after] = mark(tool, value.slice(from, to));
  // block marks start on a line of their own
  if (
    tool !== "link" &&
    tool !== "image" &&
    from > 0 &&
    value[from - 1] !== "\n"
  )
    before = `\n${before}`;
  changeNote(id, {
    body: value.slice(0, from) + before + inside + after + value.slice(to),
  });
  requestAnimationFrame(() => {
    area.focus();
    area.setSelectionRange(
      from + before.length,
      from + before.length + inside.length,
    );
  });
}

export function NoteEditor({
  book,
  desk,
  note,
  view,
  setView,
  area,
  page,
  onTag,
  onHeading,
}: {
  book: Notebook;
  desk: NoteDesk;
  note: Note;
  view: NoteView;
  setView: (view: NoteView) => void;
  area: RefObject<HTMLTextAreaElement | null>;
  page: (el: HTMLDivElement | null) => void;
  onTag: (tag: string) => void;
  /** A link named a heading of the note it opened. */
  onHeading: (heading: string) => void;
}) {
  const before = useRef(note.title);
  const folder = book.folders.find((f) => f.id === note.folder);
  const words = countWords(note.body);
  const pressed = useRef(false);
  const link = (title: string, heading?: string) => {
    const there = noteByTitle(book.notes, title);
    if (!there) return void newNote(note.folder, title);
    openNote(there.id, { newTab: pressed.current });
    if (heading) onHeading(heading);
  };
  /**
   * The reading view draws its task boxes as pictures (no pointer, no focus, hidden from
   * screen readers), and it arrives after this component (it loads lazily), so they are made
   * into controls as they appear.
   */
  const tasks = useCallback((el: HTMLDivElement | null) => {
    if (!el) return;
    const enable = () =>
      el
        .querySelectorAll<HTMLInputElement>(
          'input[type=checkbox][tabindex="-1"]',
        )
        .forEach((box) => {
          box.tabIndex = 0;
          box.disabled = false;
          box.parentElement?.removeAttribute("aria-hidden");
          box.classList.remove("pointer-events-none");
          box.classList.add("cursor-pointer");
          box.setAttribute(
            "aria-label",
            box.closest("li")?.textContent?.trim() ?? "",
          );
        });
    enable();
    const seen = new MutationObserver(enable);
    seen.observe(el, {
      subtree: true,
      childList: true,
      attributeFilter: ["tabindex"],
    });
    return () => seen.disconnect();
  }, []);
  const tick = (e: MouseEvent<HTMLDivElement>) => {
    const boxes = [
      ...e.currentTarget.querySelectorAll<HTMLInputElement>(
        "input[type=checkbox]",
      ),
    ];
    const at = boxes.indexOf(e.target as HTMLInputElement);
    if (at >= 0) changeNote(note.id, { body: toggleTask(note.body, at) });
  };
  return (
    <>
      <div className="flex min-h-10 flex-wrap items-center gap-1 px-3 pt-2">
        <SegmentedTray<NoteView>
          aria-label={t("work.notes.view")}
          value={view}
          options={[
            { value: "write", label: t("work.notes.viewWrite") },
            { value: "read", label: t("notes.read") },
          ]}
          onChange={setView}
        />
        {view === "write" && (
          <span className="flex flex-wrap items-center">
            {TOOLS.map(([id, Icon]) => (
              <IconButton
                key={id}
                size="sm"
                // i18n-keys: work.notes.tool.
                label={t(`work.notes.tool.${id}`)}
                icon={<Icon size={16} />}
                onClick={() => {
                  if (area.current) apply(area.current, id, note.id);
                }}
              />
            ))}
          </span>
        )}
      </div>
      <div
        ref={page}
        className="min-h-0 flex-1 overflow-y-auto"
        // the empty part of the sheet belongs to the text
        onClick={(e) => {
          const target = e.target as HTMLElement;
          if (target.dataset.sheet !== undefined) area.current?.focus();
        }}
      >
        <div
          data-sheet
          className="mx-auto flex min-h-full w-full max-w-3xl flex-col gap-3 px-6 py-6 @max-2xl/notes:px-4"
        >
          {folder && (
            <p className="truncate text-xs text-muted-foreground">
              {folder.name}
            </p>
          )}
          <Input
            aria-label={t("work.notes.title")}
            placeholder={t("work.notes.titlePlaceholder")}
            // written on the page like the text below it: no frame, also while it has the caret
            className="h-auto rounded-none border-transparent! bg-transparent px-0 py-0 text-2xl font-semibold shadow-none! outline-none! ring-0! md:text-2xl"
            value={note.title}
            onFocus={() => (before.current = note.title)}
            onBlur={() => followRename(note.id, before.current)}
            onChange={(e) => changeNote(note.id, { title: e.target.value })}
            onKeyDown={(e) => {
              if (e.nativeEvent.isComposing) return;
              const end =
                e.currentTarget.selectionStart === e.currentTarget.value.length;
              if (e.key === "Enter" || (e.key === "ArrowDown" && end)) {
                e.preventDefault();
                area.current?.focus();
              } else if (e.key === "Escape") {
                changeNote(note.id, { title: before.current });
                requestAnimationFrame(() => area.current?.focus());
              }
            }}
          />
          <NoteProperties
            key={`props-${note.id}`}
            note={note}
            notes={book.notes}
            desk={desk}
            onTag={onTag}
          />
          {view === "write" ? (
            <Textarea
              key={`body-${note.id}`}
              ref={area}
              aria-label={t("work.notes.body")}
              placeholder={t("work.notes.bodyPlaceholder")}
              autoGrow
              rows={10}
              maxRows={100000}
              // the page is the field: a caret says where you write, a frame around the whole note would only be in the way
              className="resize-none border-transparent! bg-transparent px-0 text-base leading-7 shadow-none! outline-none! ring-0! md:text-base"
              value={note.body}
              onChange={(e) => changeNote(note.id, { body: e.target.value })}
            />
          ) : note.body.trim() ? (
            <div
              ref={tasks}
              data-testid="note-reading"
              className="min-w-0"
              onClickCapture={(e) => (pressed.current = e.metaKey || e.ctrlKey)}
              onClick={tick}
            >
              <Suspense
                fallback={<p className="whitespace-pre-wrap">{note.body}</p>}
              >
                <NoteMarkdown
                  body={note.body}
                  known={(title) => !!noteByTitle(book.notes, title)}
                  onLink={link}
                />
              </Suspense>
            </div>
          ) : (
            <p className="text-sm text-muted-foreground">
              {t("notes.emptyNote")}
            </p>
          )}
          <NoteLinks key={`links-${note.id}`} notes={book.notes} note={note} />
        </div>
      </div>
      <p className="px-4 py-2 text-right text-xs text-muted-foreground tabular-nums">
        {t("notes.words", { count: words })}
      </p>
    </>
  );
}

/** Forget open tabs whose note is gone (deleted in another tab of the browser). */
export function pruneDesk(book: Notebook) {
  noteDesk.set((d) => {
    const open = d.open.filter(
      (id) =>
        id === EMPTY_TAB ||
        id === GRAPH_TAB ||
        book.notes.some((n) => n.id === id),
    );
    const active =
      d.active !== null && open.includes(d.active)
        ? d.active
        : (open.at(-1) ?? null);
    return open.length === d.open.length && active === d.active
      ? d
      : { ...d, open, active };
  });
}
