import { useEffect, useState, type KeyboardEvent } from "react";
import { Button, NavItem, Segmented } from "@yuhuanowo/yunui";
import { t } from "./i18n/index.ts";
import { NoteGraph } from "./NoteGraph.tsx";
import { NoteMenu } from "./NoteMenu.tsx";
import { neighbourhood } from "./noteLayout.ts";
import {
  noteDesk,
  noteEdges,
  openNote,
  type Note,
  type NoteDesk,
} from "./noteStore.ts";
import { noteHeadings, type NoteHeading } from "./noteText.ts";

export const sideOf = (desk: NoteDesk) => ({
  open: true,
  tab: "outline" as const,
  far: 1,
  ...desk.side,
});

export const setSide = (patch: Partial<ReturnType<typeof sideOf>>) =>
  noteDesk.set((d) => ({ ...d, side: { ...sideOf(d), ...patch } }));

/** Up and Down walk the headings. */
function walk(e: KeyboardEvent<HTMLUListElement>) {
  if (e.key !== "ArrowDown" && e.key !== "ArrowUp") return;
  const rows = [...e.currentTarget.querySelectorAll<HTMLElement>("button")];
  const at = rows.indexOf(e.target as HTMLElement);
  e.preventDefault();
  rows[at + (e.key === "ArrowUp" ? -1 : 1)]?.focus();
}

/** Which heading is at the top of what is being read. */
function useReading(
  headings: NoteHeading[],
  page: HTMLElement | null,
  where: (heading: NoteHeading, index: number) => number,
) {
  const [current, setCurrent] = useState(-1);
  useEffect(() => {
    if (!page) return;
    let frame = 0;
    const look = () => {
      frame = 0;
      const top = page.getBoundingClientRect().top + 48;
      let now = -1;
      for (let i = 0; i < headings.length; i++) {
        if (where(headings[i]!, i) > top) break;
        now = i;
      }
      setCurrent(now);
    };
    const scrolled = () => {
      frame ||= requestAnimationFrame(look);
    };
    scrolled();
    page.addEventListener("scroll", scrolled, { passive: true });
    return () => {
      cancelAnimationFrame(frame);
      page.removeEventListener("scroll", scrolled);
    };
  });
  return current;
}

/** Beside the open note: its outline, or the graph around it. */
export function NoteSide({
  notes,
  note,
  desk,
  page,
  where,
  onJump,
  onOpen,
  onWholeGraph,
}: {
  notes: readonly Note[];
  note: Note;
  desk: NoteDesk;
  page: HTMLElement | null;
  /** The height on screen of a heading. */
  where: (heading: NoteHeading, index: number) => number;
  onJump: (heading: NoteHeading, index: number) => void;
  onOpen?: () => void;
  onWholeGraph: () => void;
}) {
  const { tab, far } = sideOf(desk);
  const headings = noteHeadings(note.body);
  const current = useReading(headings, page, where);
  const top = Math.min(...headings.map((h) => h.level));
  const near =
    tab === "graph" ? neighbourhood(note.id, noteEdges(notes), far) : null;
  return (
    <div className="flex min-h-0 flex-1 flex-col">
      <div className="flex justify-center px-3 py-1.5">
        <Segmented
          aria-label={t("notes.side")}
          value={tab}
          onChange={(value) => setSide({ tab: value as "outline" | "graph" })}
          options={[
            { value: "outline", label: t("work.notes.side.outline") },
            { value: "graph", label: t("work.notes.viewGraph") },
          ]}
        />
      </div>
      {near ? (
        <>
          <NoteGraph
            notes={notes.filter((n) => near.has(n.id))}
            active={note.id}
            menu={(n) => <NoteMenu note={n} desk={desk} />}
            alone={t("work.notes.side.backlinksEmpty")}
            onOpen={(id) => {
              openNote(id);
              onOpen?.();
            }}
          />
          <div className="flex items-center gap-2 px-3 py-2">
            <span aria-hidden className="text-xs text-muted-foreground">
              {t("notes.distance")}
            </span>
            <Segmented
              aria-label={t("notes.distance")}
              value={String(far)}
              options={["1", "2", "3"].map((d) => ({ value: d, label: d }))}
              onChange={(d) => setSide({ far: Number(d) })}
            />
            <span className="flex-1" />
            <Button size="sm" variant="ghost" onClick={onWholeGraph}>
              {t("notes.wholeGraph")}
            </Button>
          </div>
        </>
      ) : headings.length ? (
        <ul
          className="min-h-0 flex-1 space-y-0.5 overflow-y-auto px-2 pb-2"
          onKeyDown={walk}
        >
          {headings.map((h, i) => (
            <li key={h.offset}>
              <NavItem
                depth={h.level - top}
                label={h.text || "—"}
                title={h.text}
                active={i === current}
                aria-current={i === current || undefined}
                onClick={() => onJump(h, i)}
              />
            </li>
          ))}
        </ul>
      ) : (
        <p className="p-3 text-ui text-muted-foreground">
          {t("work.notes.side.outlineEmpty")}
        </p>
      )}
    </div>
  );
}
