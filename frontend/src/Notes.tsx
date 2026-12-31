import { createPortal } from "react-dom";
import { Suspense, useEffect, useRef, useState } from "react";
import { Button, EmptyState, Sheet } from "@yuhuanowo/yunui";
import { BookOpen, Plus } from "lucide-react";
import { t, useLocale } from "./i18n/index.ts";
import { lazyPart } from "./lazy-page.ts";
import { useLocalStore } from "./local-store.ts";
import { newNote } from "./noteActions.ts";
import { NoteBar } from "./NoteBar.tsx";
import { noteDialog } from "./noteDialog.ts";
import { NoteEditor, pruneDesk, type NoteView } from "./NoteEditor.tsx";
import { NoteGraph } from "./NoteGraph.tsx";
import { useNoteVersions } from "./noteKeeper.ts";
import { NoteList } from "./NoteList.tsx";
import { NoteMenu } from "./NoteMenu.tsx";
import { NoteSide, setSide, sideOf } from "./NoteSide.tsx";
import { GRAPH_TAB, noteDesk, noteStore, openNote } from "./noteStore.ts";
import { noteHeadings, type NoteHeading } from "./noteText.ts";

const NoteDialogs = lazyPart(() => import("./NoteDialogs.tsx"));
const NoteQuickOpen = lazyPart(() => import("./NoteQuickOpen.tsx"));

/** How far down a textarea the character at `offset` stands. */
function heightAt(area: HTMLTextAreaElement, offset: number) {
  const probe = area.cloneNode() as HTMLTextAreaElement;
  probe.value = area.value.slice(0, offset);
  probe.rows = 1;
  Object.assign(probe.style, {
    position: "absolute",
    visibility: "hidden",
    height: "0px",
    minHeight: "0px",
    width: `${area.offsetWidth}px`,
  });
  area.after(probe);
  const height = probe.scrollHeight;
  probe.remove();
  return offset ? height : 0;
}

const wideNow = (el: HTMLElement | null) => (el?.clientWidth ?? 0) >= 896;

/** Notes: linked Markdown notes kept in this browser. */
export default function Notes({
  slot,
  drawer,
  onNavigate,
}: {
  /** The sidebar, where the notes are listed while it stands open beside the page. */
  slot?: HTMLElement | null;
  /** The open drawer of a narrow screen: the same list, beside the one the page keeps. */
  drawer?: HTMLElement | null;
  onNavigate?: () => void;
}) {
  useLocale();
  const book = useLocalStore(noteStore);
  const desk = useLocalStore(noteDesk);
  const ask = useLocalStore(noteDialog);
  const [view, setView] = useState<NoteView>("write");
  /** On a narrow screen one column shows at a time. */
  const [reading, setReading] = useState(false);
  const [sheet, setSheet] = useState(false);
  const [wide, setWide] = useState(true);
  const [quick, setQuick] = useState(false);
  /** A heading to go to once the note that holds it is on screen. */
  const [wanted, setWanted] = useState<string | null>(null);
  const [page, setPage] = useState<HTMLDivElement | null>(null);
  const [tag, setTag] = useState({ tag: "", at: 0 });
  const root = useRef<HTMLDivElement>(null);
  const area = useRef<HTMLTextAreaElement>(null);
  const note = book.notes.find((n) => n.id === desk.active);
  const graph = desk.active === GRAPH_TAB;
  const side = sideOf(desk);
  useNoteVersions(note);

  useEffect(() => pruneDesk(book), [book]);
  useEffect(() => {
    const seen = new ResizeObserver(() => setWide(wideNow(root.current)));
    seen.observe(root.current!);
    return () => {
      seen.disconnect();
      noteDialog.set(null);
    };
  }, []);
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (!(e.metaKey || e.ctrlKey) || e.altKey || e.shiftKey) return;
      const key = e.key.toLowerCase();
      // everything is saved as it is typed: ⌘S must not save the web page instead
      if (key === "s") return e.preventDefault();
      if (key !== "o") return;
      e.preventDefault();
      setQuick((open) => !open);
    };
    addEventListener("keydown", onKey);
    return () => removeEventListener("keydown", onKey);
  }, []);

  const headingAt = (heading: NoteHeading, index: number) => {
    if (view === "read")
      return (
        page
          ?.querySelectorAll(
            "[data-testid=note-reading] :is(h1,h2,h3,h4,h5,h6)",
          )
          [index]?.getBoundingClientRect().top ?? Infinity
      );
    const field = area.current;
    return field
      ? field.getBoundingClientRect().top + heightAt(field, heading.offset)
      : Infinity;
  };
  const jump = (heading: NoteHeading, index: number) => {
    setSheet(false);
    // after the sheet has given the focus back
    setTimeout(
      () => {
        if (!page) return;
        if (view === "write") {
          area.current?.focus({ preventScroll: true });
          area.current?.setSelectionRange(heading.offset, heading.offset);
        }
        page.scrollTop +=
          headingAt(heading, index) - page.getBoundingClientRect().top - 40;
      },
      wide ? 0 : 250,
    );
  };
  useEffect(() => {
    if (wanted === null || !note || !page) return;
    const headings = noteHeadings(note.body);
    const at = headings.findIndex(
      (h) => h.text.toLowerCase() === wanted.toLowerCase(),
    );
    // the reading view draws its headings a moment after the note changes
    const timer = setTimeout(() => {
      if (at >= 0) jump(headings[at]!, at);
      setWanted(null);
    }, 100);
    return () => clearTimeout(timer);
  }, [wanted, note?.id, page]); // eslint-disable-line react-hooks/exhaustive-deps
  const show = (id: string) => {
    openNote(id);
    setReading(true);
  };
  const beside = note && (
    <NoteSide
      notes={book.notes}
      note={note}
      desk={desk}
      page={page}
      where={headingAt}
      onJump={jump}
      onOpen={() => setSheet(false)}
      onWholeGraph={() => {
        setSheet(false);
        show(GRAPH_TAB);
      }}
    />
  );

  const list = (className: string, side = !!slot) => (
    <NoteList
      // a tag that was pressed starts the list's search afresh
      key={tag.at}
      query={tag.tag && `#${tag.tag}`}
      book={book}
      desk={desk}
      onOpen={() => {
        setReading(true);
        onNavigate?.();
      }}
      onQuickOpen={() => {
        setQuick(true);
        onNavigate?.();
      }}
      className={className}
      side={side}
    />
  );
  return (
    <div
      ref={root}
      className="@container/notes flex min-h-0 flex-1 text-left"
      data-testid="notes"
    >
      {drawer &&
        createPortal(list("flex h-full min-h-0 flex-col", true), drawer)}
      {slot
        ? createPortal(list("flex h-full min-h-0 flex-col"), slot)
        : list(
            `flex w-60 shrink-0 flex-col border-r border-border @max-2xl/notes:w-full @max-2xl/notes:border-r-0 ${reading ? "@max-2xl/notes:hidden" : ""}`,
          )}
      <div
        className={`flex min-w-0 flex-1 ${reading ? "" : "@max-2xl/notes:hidden"}`}
      >
        <section className="flex min-w-0 flex-1 flex-col">
          {desk.open.length > 0 && (
            <NoteBar
              book={book}
              desk={desk}
              note={note}
              side={wide ? side.open : sheet}
              onSide={() =>
                wide ? setSide({ open: !side.open }) : setSheet(true)
              }
              onBack={() => setReading(false)}
            />
          )}
          {graph ? (
            <NoteGraph
              notes={book.notes}
              active={null}
              onOpen={show}
              menu={(n) => <NoteMenu note={n} desk={desk} />}
            />
          ) : note ? (
            <NoteEditor
              book={book}
              desk={desk}
              note={note}
              view={view}
              setView={setView}
              area={area}
              page={setPage}
              onTag={(name) => {
                setTag({ tag: name, at: tag.at + 1 });
                setReading(false);
              }}
              onHeading={setWanted}
            />
          ) : (
            <div className="flex flex-1 items-center justify-center p-4">
              <EmptyState
                icon={<BookOpen />}
                title={t("notes.pick")}
                description={t("notes.keptHelp")}
                action={
                  <span className="flex flex-wrap justify-center gap-2">
                    <Button
                      size="sm"
                      onClick={() => {
                        newNote();
                        setReading(true);
                      }}
                    >
                      <Plus size={14} />
                      {t("work.notes.new")}
                    </Button>
                    <Button
                      size="sm"
                      variant="secondary"
                      className="@2xl/notes:hidden"
                      onClick={() => setReading(false)}
                    >
                      {t("notes.back")}
                    </Button>
                  </span>
                }
              />
            </div>
          )}
        </section>
        {note && wide && side.open && (
          <aside
            aria-label={t("notes.side")}
            className="flex w-64 shrink-0 flex-col border-l border-border"
          >
            {beside}
          </aside>
        )}
      </div>
      {note && !wide && (
        <Sheet
          open={sheet}
          onClose={() => setSheet(false)}
          title={t("notes.side")}
          closeLabel={t("notes.close")}
        >
          <div className="flex h-96 flex-col">{beside}</div>
        </Sheet>
      )}
      <Suspense fallback={null}>
        {ask && (
          <NoteDialogs
            ask={ask}
            book={book}
            onClose={() => noteDialog.set(null)}
          />
        )}
        {quick && (
          <NoteQuickOpen
            book={book}
            recent={desk.recent ?? []}
            onClose={() => setQuick(false)}
            onOpen={show}
          />
        )}
      </Suspense>
    </div>
  );
}
