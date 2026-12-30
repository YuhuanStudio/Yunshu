import { Button } from "@yuhuanowo/yunui";
import { MarkdownRenderer } from "@yuhuanowo/yunui/content";
import { t } from "./i18n/index.ts";
import { linkNotes, linkTarget, NOTE_HREF } from "./noteText.ts";

/** A note as it reads: Markdown, with `[[links]]` that open the note they name. */
export default function NoteMarkdown({
  body,
  known,
  onLink,
}: {
  body: string;
  known: (title: string) => boolean;
  /** Absent in a preview, where links only read. */
  onLink?: (title: string, heading?: string) => void;
}) {
  return (
    <MarkdownRenderer
      blockRemoteImages
      content={linkNotes(body)}
      renderLink={({ href, children }) => {
        if (!href?.startsWith(NOTE_HREF)) return undefined;
        const { title, heading } = linkTarget(href);
        const there = known(title);
        return (
          <Button
            variant="link"
            className={`h-auto p-0 align-baseline text-[length:inherit] underline underline-offset-4 ${there ? "" : "text-muted-foreground decoration-dashed"}`}
            title={there ? undefined : t("notes.createFromLink", { title })}
            onClick={() => onLink?.(title, heading)}
          >
            {children}
          </Button>
        );
      }}
    />
  );
}
