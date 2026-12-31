import { useState } from "react";
import {
  Button,
  Collapsible,
  CollapsibleContent,
  CollapsibleTrigger,
  ListItem,
  Separator,
} from "@yuhuanowo/yunui";
import { GroupLabel } from "@yuhuanowo/yunui/patterns";
import { ChevronDown, ChevronRight, FileText } from "lucide-react";
import { t } from "./i18n/index.ts";
import { noteName } from "./noteActions.ts";
import { backlinks, openNote, type Note } from "./noteStore.ts";
import { linkLine, mentionLine } from "./noteText.ts";

/** Under a note: what links to it, and what names it without linking. */
export function NoteLinks({
  notes,
  note,
}: {
  notes: readonly Note[];
  note: Note;
}) {
  const [named, setNamed] = useState(false);
  const back = backlinks(notes, note);
  const mentions = notes
    .filter((n) => n.id !== note.id && !back.includes(n))
    .map((n) => ({ n, line: mentionLine(n.body, note.title) }))
    .filter((x) => x.line !== null);
  if (!back.length && !mentions.length) return null;
  const rows = (list: { n: Note; line: string | null }[]) => (
    <ul className="flex flex-col gap-0.5">
      {list.map(({ n, line }) => (
        <li key={n.id}>
          <ListItem
            data-lines={line ? "2" : undefined}
            onClick={(e) => openNote(n.id, { newTab: e.metaKey || e.ctrlKey })}
          >
            <FileText size={16} className="shrink-0 text-muted-foreground" />
            <span className="flex min-w-0 flex-1 flex-col">
              <span className="truncate text-ui font-medium">
                {noteName(n)}
              </span>
              {line && (
                <span className="truncate text-2xs text-muted-foreground">
                  {line.replace(/^[#>\s-]+/, "")}
                </span>
              )}
            </span>
          </ListItem>
        </li>
      ))}
    </ul>
  );
  return (
    <div className="flex flex-col gap-3 pt-8" data-testid="note-links">
      <Separator />
      {back.length > 0 && (
        <section className="flex flex-col gap-1.5">
          <GroupLabel title={t("work.notes.side.backlinks")} />
          {rows(back.map((n) => ({ n, line: linkLine(n.body, note.title) })))}
        </section>
      )}
      {mentions.length > 0 && (
        <Collapsible open={named} onOpenChange={setNamed}>
          <CollapsibleTrigger asChild>
            <Button size="sm" variant="ghost" className="-ml-2">
              {named ? <ChevronDown size={14} /> : <ChevronRight size={14} />}
              {t("notes.mentions", { count: mentions.length })}
            </Button>
          </CollapsibleTrigger>
          <CollapsibleContent>{rows(mentions)}</CollapsibleContent>
        </Collapsible>
      )}
    </div>
  );
}
